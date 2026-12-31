"""Evaluate material histories and calibration quality metrics."""

from __future__ import annotations

import csv
import json
import warnings
from argparse import Namespace
from collections.abc import Callable, Hashable, Iterable, Sequence
from copy import copy, deepcopy
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, Literal, overload
from zipfile import ZipFile

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from j2rin.common import misc
from j2rin.common.command import command
from j2rin.common.parameters import get_paramdict
from j2rin.common.parse import sim_space
from j2rin.model import mat
from j2rin.model.errors import f_objective
from j2rin.model.main import simulate_histories

if TYPE_CHECKING:
    from j2rin.calibration.metrics import OptimizerMetrics
    from j2rin.common.reader import History
    from j2rin.model.main import Simulator

# Report paths and precision
LOG_DIRECTORY = "_simulator_log"
LOG_ARCHIVE = "dataframes.zip"
HISTORY_CSV = "{key}.csv"
CURVE_NAME = "{key}_e-s_dsd={dsd}_sfx={suffix}.csv"
SPECTRUM_JSON = "{group}.json"
SLOPPY_SUFFIX = "_sloppy"
PARAMETER_SUFFIX = "_identifiability"
PAIR_SUFFIX = "_parameter_pairs"
RECORD_SUFFIX = "_identifiability.jsonl"
FULL_PRECISION = "%.17g"
DISPLAY_PRECISION = "%.5g"


def machine_values(value: object) -> object:
    """Convert arrays without rounding; preserve nonfinite diagnostics explicitly."""
    if isinstance(value, np.ndarray):
        return machine_values(value.tolist())
    if isinstance(value, np.generic):
        return machine_values(value.item())
    if isinstance(value, dict):
        return {str(key): machine_values(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [machine_values(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return "NaN" if np.isnan(value) else "Infinity" if value > 0 else "-Infinity"
    return value


def write_spectral_output(args: Namespace, record: dict[str, Any]) -> None:
    """Write one UTF-8 JSON spectral record with explicit nonfinite values."""
    destination = getattr(args, "spectral_output", None)
    if destination is None:
        return
    directory = Path(destination)
    directory.mkdir(parents=True, exist_ok=True)
    group = args.param_suffix.lstrip(".") or "default"
    if Path(group).name != group or "/" in group or "\\" in group:
        raise ValueError("Spectral output group must be a filename without directories")
    record = {"nonfinite_encoding": "Explicit strings NaN, Infinity, -Infinity", **record}
    (directory / SPECTRUM_JSON.format(group=group)).write_text(
        json.dumps(machine_values(record), ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def csv_precision(args: Namespace) -> str:
    """Select lossless binary64 round-trip or concise report formatting."""
    return FULL_PRECISION if getattr(args, "full_precision", False) else DISPLAY_PRECISION


def check_simulations(simulations: Sequence[Simulator]) -> None:
    """CLI reports must not present failed or unscored measured histories as successful."""
    failed = [simulation.H.key for simulation in simulations if not simulation.simulated]
    if failed:
        raise RuntimeError(f"Material simulations failed: {', '.join(failed)}")
    unscored = [
        simulation.H.key
        for simulation in simulations
        if not simulation.H.dummy_history and not simulation.error_mask.any()
    ]
    if unscored:
        raise ValueError(f"No observations remain in the error calculation: {', '.join(unscored)}")
    invalid = [
        sim.H.key for sim in simulations if not sim.H.dummy_history and not np.isfinite(sim.error)
    ]
    if invalid:
        raise ValueError(f"Nonfinite normalized score for measured histories: {', '.join(invalid)}")


def log_simulator_dataframes(args: Namespace, simulations: Sequence[Simulator]) -> None:
    """Write aligned experimental and simulated histories in one archive."""
    destination = Path(args.logloc) / LOG_DIRECTORY
    destination.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination / LOG_ARCHIVE, "w") as archive:
        for simulation in simulations:
            frame = simulation.dataframe_1()
            frame["|diff|"] = (frame["s"] - frame["s_sim"]).abs()
            frame = frame[["e", "s", "s_sim", "elastic", "|diff|", "r"]].copy()
            frame["e"] *= 100
            frame.rename(columns={"e": "e (%)"}, inplace=True)
            archive.writestr(
                HISTORY_CSV.format(key=simulation.H.key),
                frame.to_csv(index=False, float_format=csv_precision(args)),
            )
    print(f"Simulation data: {destination / LOG_ARCHIVE}")


def _check_columns(path: Path, columns: Iterable[Hashable]) -> None:
    """Reject incompatible CSV layouts before appending any rows."""
    if path.exists() and path.stat().st_size:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            current = next(csv.reader(stream), [])
        if current != list(columns):
            raise ValueError(
                f"Diagnostic CSV schema differs: {path}. Use a fresh --metrics_table path."
            )


def write_metrics_table(args: Namespace, frame: pd.DataFrame) -> None:
    """Print a summary and optionally append the group row to a matching CSV."""
    destination = Path(args.metrics_table) if args.metrics_table else None
    header = args.force_metrics_header or destination is None
    if destination is not None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        _check_columns(destination, [frame.index.name or "", *frame.columns])
        header = header or not destination.exists() or destination.stat().st_size == 0
        frame.to_csv(
            destination, mode="a", header=header, float_format=csv_precision(args), encoding="utf-8"
        )
    print(frame.to_csv(header=header, float_format=DISPLAY_PRECISION, lineterminator="\n"), end="")


def write_sloppy_mode_diagnostics(
    args: Namespace, metrics: OptimizerMetrics, frame: pd.DataFrame | None = None
) -> None:
    """Append sensitivity diagnostics next to an explicit metrics CSV.

    Args:
        args: Evaluation settings, including the destination and group suffix.
        metrics: Completed optimizer metrics with optional identifiability data.
        frame: Precomputed mode table. If omitted, compute it from the metrics.
    """
    if not args.metrics_table:
        return
    table = Path(args.metrics_table)
    destination = table.with_stem(table.stem + SLOPPY_SUFFIX)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame = metrics.sloppy_mode_diagnostics() if frame is None else frame
    group = args.param_suffix.replace(".", "")
    frames = {destination: frame.copy()}
    report = getattr(metrics, "identifiability", None)
    stem = table.stem
    if report is not None:
        frames[destination.with_stem(stem + PARAMETER_SUFFIX)] = pd.DataFrame(report["parameters"])
        frames[destination.with_stem(stem + PAIR_SUFFIX)] = pd.DataFrame(
            report["pairs"],
            columns=[
                "parameter_1",
                "parameter_2",
                "sensitivity_cosine",
                "absolute_sensitivity_cosine",
                "profile_correlation",
                "compensation_slope_q2_per_q1",
                "compensation_slope_physical_2_per_1",
                "pair_min_eigenvalue",
                "pair_eigenvalue_ratio",
                "status",
            ],
        )
    # Validate every existing header before any append. Older two-mode tables
    # cannot share a file with this schema; ask the caller for a fresh output.
    for path, table_frame in frames.items():
        table_frame.insert(0, "Group", group)
        _check_columns(path, table_frame.columns)
    for path, table_frame in frames.items():
        header = not path.exists() or path.stat().st_size == 0
        table_frame.to_csv(
            path,
            mode="a",
            header=header,
            index=False,
            float_format=FULL_PRECISION,
            encoding="utf-8",
        )
    if report is not None:
        json_path = destination.with_name(stem + RECORD_SUFFIX)
        with json_path.open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    machine_values({"Group": group, **report}), ensure_ascii=False, allow_nan=False
                )
                + "\n"
            )
        summary = report["summary"]
        print(
            f"Identifiability ({group}): rank {summary['numerical_rank']}/"
            f"{summary['parameter_count']}, {summary['nullity']} null and "
            f"{summary['weak_mode_count']} weak modes. Tables: {destination.parent / stem}_*.csv"
        )


@overload
def compute_metrics(
    args: Namespace,
    histories: Sequence[History],
    extra_error_metric: dict[str, float | None] | None = None,
    ignore_stiff_mode_threshold: bool = False,
    *,
    defer_output: Literal[False] = False,
) -> tuple[bool, float]: ...


@overload
def compute_metrics(
    args: Namespace,
    histories: Sequence[History],
    extra_error_metric: dict[str, float | None] | None = None,
    ignore_stiff_mode_threshold: bool = False,
    *,
    defer_output: Literal[True],
) -> tuple[bool, float, Callable[..., None]]: ...


def compute_metrics(
    args: Namespace,
    histories: Sequence[History],
    extra_error_metric: dict[str, float | None] | None = None,
    ignore_stiff_mode_threshold: bool = False,
    *,
    defer_output: bool = False,
) -> tuple[bool, float] | tuple[bool, float, Callable[..., None]]:
    """Compute metrics; deferred calls return a callback that publishes the retained result."""
    from j2rin.calibration.metrics import OptimizerMetrics

    start = perf_counter()
    metrics = None
    try:
        metrics = OptimizerMetrics(args, histories, init_jacs=True)
        mode_distance, retry, stiff_modes, corrected = metrics.stiff_mode_distance(
            return_m_stiff=True
        )
        if retry and not ignore_stiff_mode_threshold and not defer_output:
            return retry, mode_distance
        mode_frame = metrics.sloppy_mode_diagnostics()
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
        write_spectral_output(
            args,
            {
                "schema": "j2rin-spectral-v2",
                "group": args.param_suffix.lstrip("."),
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
                "settings": vars(args),
                "matrix": getattr(metrics, "hessian", None),
                "derivatives": getattr(metrics, "derivative_records", None),
            },
        )
        raise

    def publish(verified: bool = False) -> None:
        write_metric_result(
            args,
            metrics,
            mode_distance,
            retry,
            stiff_modes,
            corrected,
            mode_frame,
            start,
            extra_error_metric,
            verified=verified,
        )
        if getattr(args, "plot", False) or getattr(args, "write_curves", False):
            _export_responses(args, metrics.sims, reported_errors(metrics.sims))

    if defer_output:
        return retry, mode_distance, publish
    publish()
    return retry, mode_distance


def write_metric_result(
    args: Namespace,
    metrics: OptimizerMetrics,
    mode_distance: float,
    retry: bool,
    stiff_modes: int,
    corrected: bool,
    mode_frame: pd.DataFrame | None,
    start: float,
    extra_error_metric: dict[str, float | None] | None,
    *,
    verified: bool = False,
) -> None:
    """Publish the retained evaluation once, after numerical verification."""
    fixed_protocol = getattr(args, "fixed_protocol", False) or getattr(args, "cutback", True)
    values: dict[str, float | np.floating | str | None] = {"φ": metrics.phi()}
    values.update(extra_error_metric or {})
    values["relative_parameter_distance"] = metrics.relative_parameter_distance()
    values["parameter_distance_normalization"] = "symmetric-max-v1"
    if not args.metrics3:
        values["baseline_curvature_distance"] = metrics.curvature_distance(base_hessian=True)
        values["current_curvature_distance"] = metrics.curvature_distance(base_hessian=False)
        values["relative_stress_distance"] = metrics.relative_stress_distance()
        values["linearized_rms_stress_change"] = metrics.linearized_rms_stress_change()
    values.update(
        {
            "stiff_mode_distance": mode_distance,
            "m(eig)": stiff_modes,
            "m(eig)_corrected": int(corrected),
            "eps": args.eps,
            "dsd": args.dsd,
            "t(s)": perf_counter() - start,
        }
    )
    if fixed_protocol:
        selection_status = getattr(metrics, "spectral", {}).get("selection", {}).get("status", "ok")
        values["numerical_status"] = (
            selection_status
            if selection_status != "ok"
            else "distance_threshold_exceeded"
            if retry and not verified
            else "ok"
        )
        values["protocol_id"] = getattr(args, "protocol_id", None)
        values["reference_id"] = getattr(args, "reference_id", None)
    if getattr(args, "spectral_output", None) is not None:
        record = metrics.spectral_record()
        record["metrics"] = values
        write_spectral_output(args, record)
    frame = pd.DataFrame([values], index=[args.param_suffix.replace(".", "")])
    frame.index.name = "Group"
    if args.metrics_table:
        _check_columns(Path(args.metrics_table), [frame.index.name, *frame.columns])
    write_sloppy_mode_diagnostics(args, metrics, mode_frame)
    write_metrics_table(args, frame)


def reported_errors(simulations: Sequence[Simulator]) -> dict[str, float | None]:
    """Return labeled material errors for a plot or evaluation summary.

    Args:
        simulations: Ordered simulations, including any strain-only protocols.

    Returns:
        History keys and the aggregate φ. A protocol without measured
        stress and any aggregate containing it have no score (None).

    Raises:
        ValueError: A measured response cannot be scored or a name collides.
        RuntimeError: A material simulation failed.
    """
    check_simulations(simulations)
    errors = {sim.H.key: None if sim.H.dummy_history else sim.error for sim in simulations}
    if "φ" in errors or len(errors) != len(simulations):
        raise ValueError("Use unique material history names distinct from the aggregate φ")
    total = None
    if all(value is not None for value in errors.values()):
        total = f_objective(simulations)
        if not np.isfinite(total):
            raise ValueError(
                "Combined material objective overflowed. Check stress magnitudes and units."
            )
    errors["φ"] = total
    return errors


def true_to_eng(
    frame: pd.DataFrame, eng_labels: tuple[str, str], true_labels: tuple[str, str]
) -> pd.DataFrame:
    """Convert logarithmic strain and Cauchy stress to engineering measures."""
    result = frame.copy()
    true_strain, true_stress = true_labels
    engineering_strain, engineering_stress = eng_labels
    stretch = np.exp(result[true_strain])
    result[engineering_strain] = np.expm1(result[true_strain])
    result[engineering_stress] = result[true_stress] / stretch
    return result


def write_curves(args: Namespace, simulations: Sequence[Simulator], directory: Path) -> None:
    """Write aligned true and engineering responses, preserving existing exports."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for simulation in simulations:
        experimental, predicted = simulation.dataframes_exp_and_sim()
        experimental_strain, experimental_stress = (
            experimental["simulated"][["e", "s"]].to_numpy().T
        )
        predicted_strain, predicted_stress = predicted["all"].to_numpy().T
        if experimental_strain.shape != predicted_strain.shape or not np.allclose(
            experimental_strain,
            predicted_strain,
            atol=1e-4,
            rtol=0,
        ):
            raise ValueError(
                f"Experimental and simulated strains do not align for {simulation.H.key}"
            )
        frame = pd.DataFrame(
            {"e": predicted_strain, "s.exp": experimental_stress, "s.sim": predicted_stress}
        )
        frame = true_to_eng(frame, ("eeng", "seng.sim"), ("e", "s.sim"))
        destination = misc.uniquify(
            directory
            / CURVE_NAME.format(key=simulation.H.key, dsd=args.dsd, suffix=args.param_suffix)
        )
        frame.to_csv(destination, index=False, float_format="%.6g")
        print(f"Curve data: {destination}")


def _export_responses(
    args: Namespace, simulations: Sequence[Simulator], errors: dict[str, float | None]
) -> None:
    """Publish requested outputs from the same predictions used for scoring."""
    if args.write_curves:
        write_curves(args, simulations, args.fig_directory)
    if args.plot:
        from j2rin.visualization.material import plot_material_curves

        plot_material_curves(args, simulations, errors)


def compute_standard_minimal(
    args: Namespace, histories: Sequence[History], key_suffix: str = ""
) -> dict[str, float | None]:
    """Score a second selection without writing its curves."""
    material = mat.make_material(args.mknb, args.params)
    simulations = simulate_histories(material, histories, args)
    total = reported_errors(simulations)["φ"]
    if total is None:
        raise ValueError("A comparison score requires measured stress for every history")
    return {"φ" + key_suffix: total}


def compute_standard(args: Namespace, histories: Sequence[History]) -> list[Simulator]:
    """Return ordered simulations and print individual and aggregate errors."""
    material = mat.make_material(args.mknb, args.params)
    start = perf_counter()
    simulations = simulate_histories(material, histories, args)
    errors = reported_errors(simulations)
    values = pd.Series(errors, dtype=float)
    summary = values.to_string(name=False, na_rep="not scored")
    print(f"Runtime: {perf_counter() - start:.1f} s\n{summary}")
    if args.log_simulator_dataframes:
        log_simulator_dataframes(args, simulations)
    _export_responses(args, simulations, errors)
    return simulations


def main(
    args: Namespace,
    histories: Sequence[History],
    extra_error_metric: dict[str, float | None] | None = None,
) -> list[Simulator] | None:
    """Run material evaluation or local sensitivity analysis.

    Args:
        args: Parsed evaluation options and physical coefficients.
        histories: Selected experimental histories. Temporary sampling changes
            for sensitivity checks are restored before returning.
        extra_error_metric: Optional additional score columns for the metrics table.

    Returns:
        Ordered simulation results for a standard run. Metrics runs publish
        a single retained result to configured outputs and return None.
    """
    if not (args.metrics or args.metrics3):
        return compute_standard(args, histories)

    initial_eps, initial_dsd = args.eps, args.dsd
    revised_eps = (
        1e-7
        if initial_eps <= 1e-8 or initial_eps >= 1e-6
        else max((1e-8, 1e-6), key=lambda value: abs(value - initial_eps))
    )
    initial_pairs = [
        (initial_eps, initial_dsd),
        (revised_eps, initial_dsd),
        (initial_eps, 1.33 * initial_dsd),
    ]
    fallback_pairs = [
        (eps, factor * initial_dsd)
        for eps in (1e-6, 1e-7, 1e-8)
        for factor in (1.0, 1.33)
        if (eps, factor * initial_dsd) not in initial_pairs
    ]
    current_dsd = initial_dsd
    evaluations = []
    # Re-sampling at the original density cannot recreate unsampled input points.
    # Verify on copies in that case so publication retains the original histories.
    scoring_histories = deepcopy(histories) if getattr(args, "no_sample", False) else histories

    def evaluate_pair(pair: tuple[float, float]) -> tuple[bool, float, Callable[..., None]]:
        nonlocal current_dsd
        eps, dsd = pair
        if dsd != current_dsd:
            # Mark the change before resampling so partial failures also restore it.
            current_dsd = dsd
            for history in scoring_histories:
                history.revise_sample(dsd)
        working_args = copy(args)
        working_args.eps, working_args.dsd = eps, dsd
        result = compute_metrics(
            working_args,
            scoring_histories,
            extra_error_metric,
            defer_output=True,
        )
        evaluations.append(result[1])
        return result

    try:
        retry, _, publish = evaluate_pair(initial_pairs[0])
        if not retry:
            publish()
            return
        for pair in initial_pairs[1:]:
            print(f"Re-evaluating stiff_mode_distance: eps={pair[0]:.8g}, dsd={pair[1]:.8g}.")
            evaluate_pair(pair)
        verified = metric_values_consistent(evaluations)
        if not verified:
            for pair in fallback_pairs:
                print(f"Re-evaluating stiff_mode_distance: eps={pair[0]:.8g}, dsd={pair[1]:.8g}.")
                evaluate_pair(pair)
        if current_dsd != initial_dsd:
            for history in scoring_histories:
                history.revise_sample(initial_dsd)
            current_dsd = initial_dsd
        publish(verified=verified)
        if not verified:
            warnings.warn(
                "Metric evaluations are inconsistent across eps/dsd settings: "
                f"stiff_mode_distance={evaluations!r}. Original values were written "
                f"(eps={initial_eps:.8g}, dsd={initial_dsd:.8g}); review numerical sensitivity.",
                stacklevel=2,
            )
    finally:
        if current_dsd != initial_dsd:
            for history in scoring_histories:
                history.revise_sample(initial_dsd)


def metric_values_consistent(values: ArrayLike, relative_tolerance: float = 0.05) -> bool:
    """Require finite values with at most 5% spread relative to their maximum magnitude."""
    values = np.asarray(values, dtype=float)
    return bool(
        np.all(np.isfinite(values))
        and np.ptp(values) <= relative_tolerance * np.max(np.abs(values))
    )


@command
def cli(argv: Sequence[str] | None = None) -> int:
    """Run `j2rin evaluate material` and return the process exit code.

    Args:
        argv: Workflow options after the subcommand. Defaults to the command line.
    """
    args = sim_space(argv)
    histories = misc.get_histories(args, silent=args.silent_reader)
    args.params = get_paramdict(args, calibration=False, silent=args.silent_reader)["parameters"]
    extra_error_metric = None
    if args.hk2:
        other_args = copy(args)
        other_args.hk = args.hk2
        other_histories = misc.get_histories(other_args, silent=True)
        extra_error_metric = compute_standard_minimal(other_args, other_histories, "(cal)")
    main(args, histories, extra_error_metric)
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
