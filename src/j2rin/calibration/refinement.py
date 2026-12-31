"""Explicit, endpoint-only refinement of an existing material calibration.

The least-squares residual has exactly the norm of the existing equal-history
material objective. No histories other than ``calibration.histories`` are read.
Optimizer termination and first-order stationarity are reported separately from
successful completion of this workflow.
"""

from __future__ import annotations

import inspect
import json
import time
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from scipy import optimize

from j2rin.common import misc
from j2rin.common.parameters import split_parameter_metadata
from j2rin.model.errors import path_weights, rms_error

from .optimizer import STOP_FILE, difference_gradient, difference_points

if TYPE_CHECKING:
    from .optimizer import Calibration

REFINEMENT_DIR = "refinement"
REPORT_NAME = "refinement.json"
CHECKPOINT_NAME = "evaluation_checkpoint.json"
STAGE_PATTERN = "stage-{number:03}.json"
CHECKPOINT_INTERVAL = 25
PROGRESS_INTERVAL = 200


class RefinementStopped(RuntimeError):
    """An explicit termination request or actual-evaluation limit was reached."""


def _json_value(value: object) -> object:
    """Convert nested NumPy values to JSON, using null for open bounds."""
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, np.ndarray) and value.ndim == 0:
        return _json_value(value.item())
    if isinstance(value, (tuple, list, np.ndarray)):
        return [_json_value(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def _write(path: Path, value: object) -> None:
    misc._write_parameter_file(
        Path(path), json.dumps(_json_value(value), indent=2, allow_nan=False) + "\n"
    )


def material_residual(
    calibration: Calibration, x: np.ndarray, *, expected_lengths: Sequence[int] | None = None
) -> NDArray[np.float64]:
    """Simulate the current calibration histories and return their exact residual.

    Masks may change with the parameters when elastic observations are omitted.
    Integrate *after* masking, just as Simulator._score does, then scatter into
    fixed full-history slots so scipy's residual dimension does not change.

    Args:
        calibration: Material-only calibration with a fixed set of histories.
        x: Active optimizer coordinates.
        expected_lengths: Optional original history lengths for consistency checks.

    Returns:
        Concatenated dimensionless residuals in history order. The Euclidean
        norm equals the original scalar objective to quadrature roundoff.

    Raises:
        ValueError: A history changed, a simulation failed, or normalization
            is undefined or inconsistent with the scalar objective.
    """
    histories = calibration.histories
    if not histories:
        raise ValueError("Material refinement requires at least one calibration history")
    simulations = calibration._simulations(calibration.parameters(x))
    parts, errors = [], []
    for index, (history, simulation) in enumerate(zip(histories, simulations, strict=True)):
        scored_history = getattr(simulation, "H", history)
        if not scored_history.df_slimmer.equals(history.df_slimmer) or any(
            not np.array_equal(
                np.asarray(getattr(scored_history, name)),
                np.asarray(getattr(history, name)),
                equal_nan=True,
            )
            for name in ("idxr_error", "weight_array", "ignore_weights")
            if hasattr(history, name)
        ):
            raise ValueError(
                f"Simulator resampled or reweighted the scoring history: {history.key}"
            )
        size = len(history.df_slimmer)
        if expected_lengths is not None and size != expected_lengths[index]:
            raise ValueError(f"History sampling changed during refinement: {history.key}")
        if not simulation.simulated or not np.isfinite(simulation.error):
            raise ValueError(f"Invalid or incomplete refinement simulation: {history.key}")
        mask = np.asarray(simulation.error_mask, dtype=bool)
        arrays = [
            np.asarray(getattr(simulation, field), dtype=float)
            for field in ("e11", "s11_exp", "s11", "point_weights")
        ]
        if mask.shape != (size,) or any(a.shape != (size,) for a in arrays):
            raise ValueError(f"Incomplete or misaligned simulation arrays: {history.key}")
        coordinate, observed, predicted, weights = [a[mask] for a in arrays]
        if not all(
            np.isfinite(a).all() for a in (coordinate, observed, predicted, weights)
        ) or np.any(weights < 0):
            raise ValueError(f"Invalid scored observations or weights: {history.key}")
        ramps = history.df_slimmer["r"].to_numpy()[mask]
        quadrature = path_weights(coordinate, ramps) * weights
        denominator = float(np.dot(quadrature, observed**2))
        if not np.isfinite(denominator) or denominator <= 0:
            raise ValueError(f"Nonpositive measured energy: {history.key}")
        residual = np.zeros(size)
        residual[mask] = (predicted - observed) * np.sqrt(
            quadrature / (denominator * len(histories))
        )
        parts.append(residual)
        errors.append(simulation.error)
    residual = np.concatenate(parts)
    if not np.isfinite(residual).all():
        raise ValueError("Refinement residual is non-finite")
    original = rms_error(errors)
    if not np.isclose(np.linalg.norm(residual), original, rtol=2e-12, atol=2e-14):
        raise ValueError("Refinement residual disagrees with the original material objective")
    return residual


def _seed_vector(calibration: Calibration, record: dict[str, Any]) -> np.ndarray:
    parameters, _ = split_parameter_metadata(record)
    flat = calibration.space.flatten(parameters)
    if not np.isfinite(flat).all():
        raise ValueError("Refinement seed parameters must be finite")
    mask = calibration.space.mask
    if not np.array_equal(flat[~mask], calibration.space.initial[~mask]):
        raise ValueError("Refinement seeds must preserve the calibration's fixed parameters")
    bounds = calibration.space.bounds
    physical = flat[mask]
    if np.any(physical < bounds[:, 0]) or np.any(physical > bounds[:, 1]):
        raise ValueError("Refinement seed parameters must remain within the original bounds")
    return calibration.space.scale(physical)


def run_refinement(
    calibration: Calibration,
    *,
    seeds: Sequence[tuple[str, dict[str, Any]]] = (),
    steps: Sequence[float] = (1e-5, 1e-6),
    max_nfev: int = 200,
    lbfgsb_maxiter: int = 100,
) -> optimize.OptimizeResult:
    """Refine material-only fits, retaining only validated optimizer endpoints.

    Each seed starts at the first TRF step. Later stages polish the best
    independently validated endpoint. Probes and intermediate iterates
    cannot become the published parameter set.

    Args:
        calibration: Material-only calibration. Its evaluation count and
            metadata are updated. The configured evaluation limit counts
            probes and independent validation of endpoints.
        seeds: Additional (name, full parameter record) pairs.
        steps: Positive relative finite-difference steps for TRF stages.
        max_nfev: SciPy function evaluation limit per TRF stage.
        lbfgsb_maxiter: Iteration limit for optional final bounded L-BFGS-B
            minimization of the original scalar objective. Zero disables it.

    Returns:
        SciPy OptimizeResult with the selected ``x`` and ``fun``. Workflow
        completion (``success``), optimizer status (``optimizer_success``) and
        first-order stationarity (``stationarity_met``) are separate checks.
    """
    cal, args = calibration, calibration.args
    if any(getattr(args, flag, False) for flag in ("component", "hybrid", "nested")):
        raise ValueError("Refinement currently supports material-only, non-nested calibration")
    if getattr(args, "con0", None) is not None:
        raise ValueError("Refinement does not support saturated-stress constraints (con0)")
    if (
        not getattr(args, "cutback", True)
        and not getattr(args, "no_sample", False)
        and not getattr(args, "fixed_protocol", False)
    ):
        raise ValueError(
            "Refinement requires a fixed observation grid; enable cutback or "
            "disable legacy resampling with --no_sample"
        )
    if not cal.histories or not cal.space.mask.any():
        raise ValueError("Refinement requires histories and active material parameters")
    steps = tuple(float(step) for step in steps)
    if not steps or any(not np.isfinite(step) or step <= 0 for step in steps):
        raise ValueError("Refinement finite-difference steps must be finite and positive")
    if int(max_nfev) != max_nfev or max_nfev < 1:
        raise ValueError("Refinement max_nfev must be a positive integer")
    if int(lbfgsb_maxiter) != lbfgsb_maxiter or lbfgsb_maxiter < 0:
        raise ValueError("Refinement lbfgsb_maxiter must be a nonnegative integer")
    if lbfgsb_maxiter and (not np.isfinite(args.eps) or args.eps <= 0):
        raise ValueError("L-BFGS-B absolute finite-difference eps must be finite and positive")
    starts = [("initial", np.asarray(cal.space.x0, dtype=float).copy())]
    initial_record = deepcopy(cal.parameters(starts[0][1]))
    if cal.source_metadata:
        initial_record["_meta"] = deepcopy(cal.source_metadata)
    seed_records = [{"name": "initial", "parameter_record": initial_record}]
    names = {"initial"}
    for name, record in seeds:
        name = str(name)
        if not name or name in names:
            raise ValueError("Refinement seed names must be nonempty and unique")
        names.add(name)
        starts.append((name, _seed_vector(cal, record)))
        seed_records.append({"name": name, "parameter_record": deepcopy(record)})
    # Validate the baseline too, including external callers' modified spaces.
    _seed_vector(cal, cal.parameters(starts[0][1]))
    lengths = tuple(len(history.df_slimmer) for history in cal.histories)
    history_snapshots = [
        (
            history.df_slimmer.copy(deep=True),
            {
                name: np.asarray(getattr(history, name)).copy()
                for name in ("idxr_error", "weight_array", "ignore_weights")
                if hasattr(history, name)
            },
        )
        for history in cal.histories
    ]
    directory = cal.directory / REFINEMENT_DIR
    directory.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    actual_calls, stopped = 0, None
    stages, current_stage = [], None
    report = {
        "schema_version": 1,
        "method": "material_endpoint_refinement",
        "objective": "equal-history RMS of normalized strain-path integral errors",
        "selection": "lowest independently validated final calibration endpoint; baseline retained",
        "tie_selection": "within 1e-12 + 1e-10*abs(objective), prefer optimizer success then "
        "first-order stationarity; equal baseline endpoints are not improvements",
        "histories": [h.key for h in cal.histories],
        "history_lengths": lengths,
        "variable_labels": cal.space.variable_labels,
        "physical_bounds": cal.space.bounds,
        "scaled_bounds": cal.space.scaled_bounds,
        "fixed_parameters": {
            str(label): float(value)
            for label, value in zip(
                cal.space.labels[~cal.space.mask], cal.space.initial[~cal.space.mask]
            )
        },
        "steps": steps,
        "max_nfev_per_trf_stage": int(max_nfev),
        "lbfgsb_maxiter": int(lbfgsb_maxiter),
        "actual_evaluation_limit": args.fev_lim,
        "optimizer_tolerances": {
            "trf": {"gtol": 1e-8, "ftol": 1e-11, "xtol": 1e-10},
            "lbfgsb": {"gtol": 1e-8, "ftol": 1e-13, "maxls": 40, "maxcor": 15},
            "source": "dedicated refinement preset; regular gtol/ftol/xtol are not used",
        },
        "finite_differences": {
            "trf": {
                "scheme": "3-point",
                "step_kind": "relative_scaled",
                "steps": steps,
                "x_scale": "jac",
            },
            "lbfgsb": {
                "scheme": "bounded central, one-sided at a bound",
                "step_kind": "absolute_scaled",
                "step": getattr(args, "eps", None),
            },
        },
        "seed_names": [name for name, _ in starts],
        "seeds": seed_records,
        "stages": stages,
        "least_squares_callback_supported": "callback"
        in inspect.signature(optimize.least_squares).parameters,
        "integration_substeps": getattr(args, "integration_substeps", None),
        "omit_elastic_from_error": getattr(args, "omit_elastic_from_error", False),
    }

    def check_histories() -> None:
        for history, (frame, fields) in zip(cal.histories, history_snapshots):
            if not history.df_slimmer.equals(frame) or any(
                not np.array_equal(np.asarray(getattr(history, field)), value, equal_nan=True)
                for field, value in fields.items()
            ):
                raise RefinementStopped(
                    f"Calibration observation grid, masks or weights changed: {history.key}"
                )

    def guard() -> None:
        nonlocal actual_calls
        check_histories()
        if (cal.directory / STOP_FILE).exists():
            raise RefinementStopped("_terminate requested")
        if args.fev_lim is not None and cal.nfev >= args.fev_lim:
            raise RefinementStopped("actual objective evaluation limit reached")
        actual_calls += 1
        if actual_calls % PROGRESS_INTERVAL == 0:
            print(
                f"refinement stage={current_stage} actual_evaluations={actual_calls} "
                f"elapsed_seconds={time.monotonic() - started:.1f}",
                flush=True,
            )

    def evaluate(x: np.ndarray) -> np.ndarray:
        guard()
        cal.nfev += 1
        values = material_residual(cal, x, expected_lengths=lengths)
        check_histories()
        if current_stage is not None and actual_calls % CHECKPOINT_INTERVAL == 0:
            _write(
                directory / CHECKPOINT_NAME,
                {
                    "stage": current_stage,
                    "actual_evaluations": actual_calls,
                    "scaled_x": x,
                    "calibration_objective": np.linalg.norm(values),
                    "candidate_eligible": False,
                    "role": "evaluation (possibly a finite-difference probe)",
                },
            )
        return values

    def scalar(x: np.ndarray) -> float:
        guard()
        # Calibration.objective increments its own counter and uses fresh simulations.
        before = cal.nfev
        try:
            value = float(cal.objective(x))
        finally:
            # Failed simulations are still actual evaluations for budget purposes.
            if cal.nfev == before:
                cal.nfev += 1
        check_histories()
        if not np.isfinite(value):
            raise ValueError("Non-finite original scalar calibration objective")
        return value

    def validate(x: np.ndarray) -> float:
        x = np.asarray(x, dtype=float).copy()
        lo, hi = cal.space.scaled_bounds.T
        if x.shape != cal.space.x0.shape or not np.isfinite(x).all():
            raise ValueError("Invalid optimizer endpoint coordinates")
        if np.any(x < lo) or np.any(x > hi):
            raise ValueError("Optimizer endpoint violates original parameter bounds")
        residual_value = float(np.linalg.norm(evaluate(x)))
        scalar_value = scalar(x)
        if not np.isclose(residual_value, scalar_value, rtol=2e-12, atol=2e-14):
            raise ValueError("Fresh endpoint residual and scalar evaluations disagree")
        return scalar_value

    baseline_value = validate(starts[0][1])
    best = {
        "stage": "baseline",
        "x": starts[0][1],
        "fun": baseline_value,
        "optimizer_success": None,
        "message": "Initial parameters retained",
        "status": None,
        "optimality": None,
        "stationarity_met": False,
    }
    report["baseline_calibration_objective"] = baseline_value

    def save_report() -> None:
        report.update(
            actual_objective_evaluations=actual_calls,
            total_calibration_evaluations=cal.nfev,
            elapsed_seconds=time.monotonic() - started,
            selected_stage=best["stage"],
            selected_calibration_objective=best["fun"],
            stopped=stopped,
        )
        _write(cal.directory / REPORT_NAME, report)

    def run_stage(name: str, x0: np.ndarray, step: float, method: str) -> None:
        nonlocal current_stage, best, stopped
        current_stage = name
        stage_path = directory / STAGE_PATTERN.format(number=len(stages) + 1)
        initial_calls = actual_calls
        row = {
            "name": name,
            "method": method,
            "step": step,
            "initial_scaled_x": x0,
            "step_kind": "relative_scaled" if method == "trf" else "absolute_scaled",
            "trajectory": [],
            "status": "running",
            "candidate_eligible": False,
        }
        stages.append(row)
        print(
            f"refinement start stage={name} method={method} step={step:.6g} "
            f"step_kind={row['step_kind']}",
            flush=True,
        )

        def record(x: np.ndarray, value: float | np.floating, label: str) -> None:
            row["trajectory"].append(
                {
                    "label": label,
                    "scaled_x": np.asarray(x).copy(),
                    "calibration_objective": float(value),
                    "actual_evaluations": actual_calls,
                }
            )
            _write(stage_path, row)

        def trf_callback(intermediate_result: optimize.OptimizeResult) -> None:
            record(intermediate_result.x, np.linalg.norm(intermediate_result.fun), "accepted")

        last_fg = [None, None]

        def fg(x: np.ndarray) -> tuple[float, np.ndarray]:
            value = scalar(x)
            points, stencils = difference_points(x, cal.space.scaled_bounds, step, central=True)
            values = [scalar(point) for point in points]
            gradient = difference_gradient(value, values, stencils)
            last_fg[:] = [np.asarray(x).copy(), value]
            return value, gradient

        def lb_callback(xk: np.ndarray) -> None:
            # SciPy L-BFGS-B calls with its accepted x; avoid another evaluation.
            if last_fg[0] is not None and np.array_equal(xk, last_fg[0]):
                record(xk, last_fg[1], "accepted")

        try:
            if method == "trf":
                kwargs = {}
                if report["least_squares_callback_supported"]:
                    kwargs["callback"] = trf_callback
                result = optimize.least_squares(
                    evaluate,
                    np.asarray(x0).copy(),
                    bounds=cal.space.scaled_bounds.T,
                    method="trf",
                    jac="3-point",
                    diff_step=step,
                    x_scale="jac",
                    ftol=1e-11,
                    xtol=1e-10,
                    gtol=1e-8,
                    max_nfev=int(max_nfev),
                    **kwargs,
                )
                optimality = float(result.optimality)
            else:
                result = optimize.minimize(
                    fg,
                    np.asarray(x0).copy(),
                    jac=True,
                    method="L-BFGS-B",
                    bounds=cal.space.scaled_bounds,
                    callback=lb_callback,
                    options={
                        "maxiter": int(lbfgsb_maxiter),
                        "maxfun": int(lbfgsb_maxiter) * 40,
                        "maxls": 40,
                        "gtol": 1e-8,
                        "ftol": 1e-13,
                        "maxcor": 15,
                    },
                )
                gradient = np.asarray(result.jac).copy()
                lo, hi = cal.space.scaled_bounds.T
                gradient[(result.x <= lo) & (gradient > 0)] = 0
                gradient[(result.x >= hi) & (gradient < 0)] = 0
                optimality = float(np.linalg.norm(gradient, ord=np.inf))
            value = validate(result.x)
            candidate = {
                "stage": name,
                "x": np.asarray(result.x).copy(),
                "fun": value,
                "optimizer_success": bool(result.success),
                "status": int(result.status),
                "message": str(result.message),
                "optimality": optimality,
                "stationarity_met": bool(result.success and optimality <= 1e-8),
            }
            row.update(
                status="validated_endpoint",
                candidate_eligible=True,
                final_parameters=cal.parameters(result.x),
                final_scaled_x=result.x,
                final_calibration_objective=value,
                optimizer_success=bool(result.success),
                optimizer_status=int(result.status),
                optimizer_message=str(result.message),
                optimality=optimality,
                stationarity_met=candidate["stationarity_met"],
                nfev=int(result.nfev),
                nit=int(getattr(result, "nit", 0)),
            )
            record(result.x, value, "final_endpoint")
            tolerance = 1e-12 + 1e-10 * abs(best["fun"])
            candidate_rank = (bool(candidate["optimizer_success"]), candidate["stationarity_met"])
            best_rank = (bool(best["optimizer_success"]), best["stationarity_met"])
            prefer_tied_endpoint = (
                best["stage"] != "baseline"
                and abs(value - best["fun"]) <= tolerance
                and candidate_rank > best_rank
                and value < baseline_value - (1e-12 + 1e-10 * abs(baseline_value))
            )
            if value < best["fun"] - tolerance or prefer_tied_endpoint:
                best = candidate
        except RefinementStopped as error:
            stopped = str(error)
            row.update(status="stopped_without_validated_endpoint", failure=str(error))
        except (ValueError, FloatingPointError, ArithmeticError) as error:
            row.update(status="quarantined", failure=f"{type(error).__name__}: {error}")
        finally:
            row["actual_objective_evaluations"] = actual_calls - initial_calls
            _write(stage_path, row)
            save_report()
            print(
                f"refinement finish stage={name} status={row['status']} "
                f"calibration={row.get('final_calibration_objective')} "
                f"optimizer_success={row.get('optimizer_success')} "
                f"optimality={row.get('optimality')} "
                f"actual_evaluations={row['actual_objective_evaluations']}",
                flush=True,
            )

    save_report()
    for name, x0 in starts:
        run_stage(f"trf-start:{name}", x0, steps[0], "trf")
        if stopped:
            break
    if not stopped:
        for index, step in enumerate(steps[1:], start=1):
            run_stage(f"trf-polish:{index}", best["x"], step, "trf")
            if stopped:
                break
    if not stopped and lbfgsb_maxiter:
        run_stage("lbfgsb-confirmation", best["x"], args.eps, "lbfgsb")
    completed = any(row["candidate_eligible"] for row in stages)
    success = bool(completed and not stopped)
    improved = best["stage"] != "baseline"
    message = (
        f"{best['stage']}: {best['message']}; "
        f"first-order stationarity {'met' if best['stationarity_met'] else 'not established'}"
    )
    if stopped:
        message += f"; workflow stopped: {stopped}"
    if not completed:
        message += "; no optimizer endpoint passed independent validation"
    report.update(
        success=success,
        improved=improved,
        message=message,
        selected_optimizer_success=best["optimizer_success"],
        selected_optimality=best["optimality"],
        selected_stationarity_met=best["stationarity_met"],
        final_parameters=cal.parameters(best["x"]),
        final_scaled_x=best["x"],
    )
    successful_endpoints = [
        row
        for row in stages
        if row["candidate_eligible"]
        and row["optimizer_success"]
        and row["final_calibration_objective"] < baseline_value
    ]
    report["best_optimizer_successful_endpoint"] = None
    if successful_endpoints:
        row = min(successful_endpoints, key=lambda item: item["final_calibration_objective"])
        report["best_optimizer_successful_endpoint"] = {
            key: deepcopy(row[key])
            for key in (
                "name",
                "final_scaled_x",
                "final_parameters",
                "final_calibration_objective",
                "optimizer_status",
                "optimizer_message",
                "optimality",
                "stationarity_met",
            )
        }
    save_report()
    metadata = deepcopy(cal.source_metadata)
    calibration_metadata = {
        "method": "material_endpoint_refinement",
        "run_id": cal.run_id,
        "started_at": cal.started_at,
        "mode": "material",
        "histories": report["histories"],
        "nfev": cal.nfev,
        "active_parameter_bounds": {
            str(label): _json_value(bounds)
            for label, bounds in zip(cal.space.variable_labels, cal.space.bounds)
        },
        "success": success,
        "message": message,
        "improved": improved,
        "selected_stage": best["stage"],
        "optimizer_success": best["optimizer_success"],
        "stationarity_met": best["stationarity_met"],
        "optimality": best["optimality"],
        "refinement_report": REPORT_NAME,
    }
    for field in ("data_folder", "mknb", "param_suffix"):
        if hasattr(args, field):
            calibration_metadata[field] = getattr(args, field)
    cal.metadata = misc.write_parameter_result(
        cal.parameterfile,
        cal.parameters(best["x"]),
        metadata=metadata,
        error=best["fun"],
        calibration=calibration_metadata,
    )
    print(
        f"refinement selected={best['stage']} calibration_before={baseline_value:.12g} "
        f"calibration_after={best['fun']:.12g} improved={improved} "
        f"workflow_success={success} stationarity_met={best['stationarity_met']}",
        flush=True,
    )
    return optimize.OptimizeResult(
        x=best["x"].copy(),
        fun=best["fun"],
        success=success,
        message=message,
        improved=improved,
        selected_stage=best["stage"],
        report=_json_value(report),
        nfev=actual_calls,
        objective_evaluations=cal.nfev,
        optimizer_success=best["optimizer_success"],
        stationarity_met=best["stationarity_met"],
    )
