"""Calibrate material histories, component responses, or a nested combination."""

from __future__ import annotations

import csv
import multiprocessing as mp
import os
import pprint
import re
import sys
import time
import warnings
from argparse import Namespace
from collections.abc import Collection, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import optimize

from j2rin.calibration.optimizer import COMPONENT_DIR
from j2rin.calibration.optimizer import Calibration as _Calibration
from j2rin.calibration.records import write_configuration
from j2rin.common import misc
from j2rin.common.command import command
from j2rin.common.parameters import get_paramdict
from j2rin.common.parse import calibrate_space
from j2rin.config import INNER_OBJECTIVE_RTOL, INNER_REFERENCE_COUNT
from j2rin.model.mat import saturated_stress

if TYPE_CHECKING:
    from scipy.optimize import OptimizeResult

    from j2rin.calibration.optimizer import ObjectiveParts
    from j2rin.common.reader import History

# Calibration and nested component outputs
OUTER_TRACK = "_track.csv"
OUTER_STOP = "_terminate_outer"
OUTER_PARAMETERS = "parameters.json"
_ANSI_STYLE = re.compile(r"\x1b\[[0-9;]*m")


def _styled(text: str, color: str) -> str:
    return f"\033[{color}m{text}\033[0m"


class Calibration(_Calibration):
    """Add the CLI progress display without changing the optimizer's decisions."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Set up the optimizer and defer progress headings until the first row."""
        super().__init__(*args, **kwargs)
        self._progress_columns = None
        self._progress_rows = 0
        self._show_initial = False

    def _log(self, message: str, *, level: int = 1) -> None:
        """Persist plain text and reserve ANSI styling for an interactive terminal."""
        plain = _ANSI_STYLE.sub("", message)
        misc.print2(plain, self.logfile, console=False)
        if getattr(self.args, "verbosity", 3) < level:
            return
        use_color = (
            "NO_COLOR" not in os.environ
            and os.environ.get("TERM") != "dumb"
            and getattr(sys.stdout, "isatty", lambda: False)()
        )
        print(message if use_color else plain, flush=True)

    def _write_setup(self) -> None:
        """Log coordinate units, active bounds and objective before the first solve."""
        self._log("Output directory: " + _styled(str(self.directory), "1;35"), level=0)
        self._log("Calibration method: " + self.args.method)
        coordinates = (
            "physical parameters"
            if self.args.feature_range is None
            else str(self.args.feature_range)
        )
        self._log("Optimizer coordinates: " + coordinates)
        self._log("\nActive parameters and bounds:")
        width = max(len("parameter"), *(len(name) for name in self.space.variable_labels))
        self._log(
            _styled(f"{'parameter':>{width}} {'initial':>12} {'lower':>12} {'upper':>12}", "1;36")
        )
        for name, value, (lower, upper) in zip(
            self.space.variable_labels, self.space.initial[self.space.mask], self.space.bounds
        ):
            self._log(f"{name:>{width}} {value:12.6g} {lower:12.6g} {upper:12.6g}")
        objective = (
            "material + component"
            if self.args.hybrid
            else ("component" if self.args.component else "material")
        )
        self._log("\nObjective: " + objective)
        if self.args.con0 is not None:
            self._log(f"Saturated-stress constraint: {self.args.con0}")

    def _print_progress(self, x: np.ndarray, parts: ObjectiveParts, stage: str) -> None:
        """Show physical/scaled values, marking only finite optimization bounds."""
        if self._progress_columns is None:
            columns = [("step", 5), ("nfev", 6), ("t[min]", 6), ("error", 8)]
            if self.args.hybrid:
                columns.extend((("material", 8), ("component", 9)))
            columns.append(("s11_sat", 7))
            columns.extend((name, 7) for name in self.space.variable_labels)
            columns.append(("stage", 5))
            self._progress_columns = [(name, max(width, len(name))) for name, width in columns]

        def compact(cell: object, width: int) -> str:
            if isinstance(cell, str):
                return cell
            if isinstance(cell, int) and len(str(cell)) <= width:
                return str(cell)
            for precision in range(4, 0, -1):
                text = f"{cell:.{precision}g}"
                if len(text) <= width:
                    return text
            return text

        def line(cells: Sequence[object], highlighted: Collection[int] = ()) -> str:
            return " ".join(
                _styled(f"{compact(cell, width):>{width}}", "1;31")
                if index in highlighted
                else f"{compact(cell, width):>{width}}"
                for index, (cell, (_, width)) in enumerate(zip(cells, self._progress_columns))
            )

        def log_row(text: str) -> None:
            self._log(text, level=2)

        if self._progress_rows % 25 == 0:
            if self._progress_rows == 0:
                log_row(
                    "\nParameter second row: reference coordinates in "
                    f"{self.args.feature_range or (0.0, 1.0)}; "
                    "-=near/beyond an unbounded side. "
                    "Red: within 1% of a finite bound (or beyond)."
                )
            log_row("")
            log_row(_styled(line([name for name, _ in self._progress_columns]), "1;36"))
            log_row(" ".join("-" * width for _, width in self._progress_columns))
        elapsed = (time.monotonic() - self.started) / 60
        minutes = f"{elapsed:.1f}"
        if len(minutes) > 6:
            minutes = compact(elapsed, 6)
        saturation = self.saturated_stress(x)
        values = self.space.flatten(self.parameters(x))[self.space.mask]
        cells = [self.step, self.nfev, minutes, parts[-1]]
        if self.args.hybrid:
            cells.extend(parts[:2])
        cells.append("n/a" if saturation is None else saturation)
        parameter_start = len(cells)
        cells.extend(values)
        cells.append(stage)
        relative = (values - self.space.reference_bounds[:, 0]) / np.diff(
            self.space.reference_bounds, axis=1
        ).ravel()
        finite = np.isfinite(self.space.bounds)
        near_lower = relative <= 0.01
        near_upper = relative >= 0.99
        highlighted = {
            parameter_start + index
            for index in range(len(values))
            if (finite[index, 0] and near_lower[index]) or (finite[index, 1] and near_upper[index])
        }
        low, high = self.args.feature_range or (0.0, 1.0)
        scaled = [
            "-"
            if (not finite[i, 0] and near_lower[i]) or (not finite[i, 1] and near_upper[i])
            else low + position * (high - low)
            for i, position in enumerate(relative)
        ]
        log_row(line(cells, highlighted))
        log_row(line([""] * parameter_start + scaled + [""], highlighted))
        self._progress_rows += 1

    def objective(self, x: np.ndarray) -> float:
        """Evaluate the objective and print the initial physical parameters once."""
        value = super().objective(x)
        if self._show_initial:
            self._show_initial = False
            self._print_progress(x, self.last_parts, "init")
        return value

    def _log_record(self, parts: ObjectiveParts, saturation: float | None) -> None:
        """The interactive progress table already covers each checkpoint."""

    def callback(self, intermediate_result: OptimizeResult) -> None:
        """Record the solver step and display its status, including a requested stop."""
        try:
            super().callback(intermediate_result)
        except StopIteration:
            self._print_progress(
                intermediate_result.x, self._parts_at(intermediate_result.x), "step"
            )
            raise
        self._print_progress(intermediate_result.x, self._parts_at(intermediate_result.x), "step")

    def run(self) -> OptimizeResult:
        """Return the optimizer result with a final progress row and stop reason."""
        self._write_setup()
        self._show_initial = True
        try:
            result = super().run()
        finally:
            self._show_initial = False
        self._print_progress(result.x, self._parts_at(result.x), "final")
        self._log(
            f"Finished: {result.message} (success={result.success}, f={result.fun:.8g})", level=0
        )
        return result


@dataclass(frozen=True)
class _Trial:
    """Keep a target's objective values, physical coefficients and provenance together."""

    component_error: float
    material_error: float
    parameters: dict
    metadata: dict
    inner_success: bool | None
    inner_message: str
    inner_check: str
    inner_limit: float | None


class Outer:
    """Fit component response by varying a constrained material saturation stress.

    Args:
        args: Parsed nested calibration options with an existing run directory.
        histories: Ordered material histories for each constrained inner fit.
        userdict: Component settings and measured curves keyed by specimen.
        resolved_fit: Starting coefficients and complete fit settings, if already read.

    Attributes:
        bounds: Physical lower and upper limits on the saturation target.
        evaluations: One independent snapshot per scored target. Repeated
            requests restore the cached coefficients and their provenance.

    Raises:
        ValueError: The selected material has no finite saturation stress or
            the optimizer or search bounds are invalid.
    """

    def __init__(
        self,
        args: Namespace,
        histories: Sequence[History],
        userdict: dict[str, Any],
        *,
        resolved_fit: dict[str, Any] | None = None,
    ) -> None:
        """Resolve zero bounds and score the starting material only when requested."""
        if args.method != "trust_constr":
            raise ValueError("Nested calibration requires --method trust_constr")
        self.args = args
        self.histories = histories
        self.userdict = userdict
        if resolved_fit is None:
            resolved_fit = get_paramdict(args, calibration=True, arrays=True)
        self.resolved_fit = resolved_fit
        self.parameters = resolved_fit["parameters"]
        self.metadata = deepcopy(resolved_fit.get("metadata", {}))
        self.run_id = args.stream_directory.name + "_outer"
        self.started_at = misc.generate_timestamp()
        initial_stress = saturated_stress(self.parameters, args.mkg)
        if initial_stress is None or not np.isfinite(initial_stress):
            raise ValueError("Nested calibration requires a model with finite saturated stress")
        self.bounds = tuple(initial_stress if value == 0 else value for value in args.ssbounds)
        if not np.isfinite(self.bounds).all() or self.bounds[0] >= self.bounds[1]:
            raise ValueError("Saturation bounds must be finite and increasing")
        self.inner_rtol = getattr(args, "inner_objective_rtol", None)
        if self.inner_rtol is None:
            self.inner_rtol = INNER_OBJECTIVE_RTOL
        if not np.isfinite(self.inner_rtol) or self.inner_rtol < 0:
            raise ValueError("Inner objective tolerance must be a finite nonnegative fraction")
        self.evaluations: dict[float, _Trial] = {}
        self.started = time.monotonic()
        self.trackfile = args.stream_directory / OUTER_TRACK
        self.columns = [
            key if np.ndim(value) == 0 else f"{key}_{i + 1}"
            for key, value in self.parameters.items()
            for i in range(np.size(value))
        ]
        with self.trackfile.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(
                [
                    "nfev",
                    "t(min)",
                    "x",
                    "f",
                    "f.inner",
                    *self.columns,
                    "inner_success",
                    "inner_check",
                    "inner_limit",
                ]
            )
        if 0 in args.ssbounds:
            inner = Calibration(
                histories,
                userdict,
                args,
                resolved_fit=self.resolved_fit,
                initial_parameters=self.parameters,
                initial_metadata=self.metadata,
            )
            material_error = inner.objective(inner.space.x0)
            self._evaluate_component(initial_stress, material_error, self.parameters, self.metadata)

    def _check_inner(
        self, stress: float, value: float, success: bool | None
    ) -> tuple[str, float | None]:
        """Compare completed inner fits in evaluation order, excluding the initial seed.

        A suspect value never raises its own recovery limit. A cache hit neither
        consumes the pending comparison nor contributes a second reference value.
        """
        if not np.isfinite(value):
            raise ValueError(f"Non-finite inner objective at saturation target {stress:g}")
        if success is None:
            return "initial", None
        previous = []
        for target, trial in reversed(self.evaluations.items()):
            if trial.inner_success is None:
                continue
            if trial.inner_check == "suspect":
                if previous:
                    continue
                if value >= trial.material_error or value > trial.inner_limit:
                    raise ValueError(
                        f"Inner objective did not recover after {trial.material_error:.10g} "
                        f"at saturation target {target:g}. The next solve returned "
                        f"{value:.10g} at {stress:g}. Expected a smaller value at or below "
                        f"{trial.inner_limit:.10g}."
                    )
                return "recovered", trial.inner_limit
            previous.append(trial.material_error)
            if len(previous) == INNER_REFERENCE_COUNT:
                break
        if not previous:
            return "first", None
        limit = median(previous) * (1.0 + self.inner_rtol)
        if not np.isfinite(limit):
            raise ValueError("Inner objective limit overflowed. Check --inner-objective-rtol.")
        if not success and value > limit:
            return "suspect", limit
        return ("converged" if success else "consistent"), limit

    def _evaluate_component(
        self,
        stress: float,
        material_error: float,
        parameters: dict[str, Any],
        metadata: dict[str, Any],
        inner_result: OptimizeResult | None = None,
    ) -> float:
        """Validate a new endpoint before starting a job or changing the warm start."""
        from j2rin.abq.cpy_main import force_displ_objective

        success = None if inner_result is None else bool(inner_result.success)
        check, limit = self._check_inner(stress, float(material_error), success)
        if check in {"suspect", "recovered"}:
            misc.print2(
                f"Inner objective {check} at saturation target {stress:g}. "
                f"Value {material_error:.10g}, limit {limit:.10g}.",
                self.args.log_wrapper,
                console=True,
            )
        component_error = float(
            force_displ_objective(
                parameters,
                self.args.mknb,
                self.userdict,
                analysis_dir=self.args.stream_directory / COMPONENT_DIR,
                silent=True,
                nfev=len(self.evaluations),
                logfile=self.args.log_wrapper,
            )
        )
        if not np.isfinite(component_error):
            raise ValueError("Component objective returned a non-finite value")
        self.parameters = parameters
        self.metadata = metadata
        self.evaluations[stress] = _Trial(
            component_error,
            float(material_error),
            deepcopy(parameters),
            deepcopy(metadata),
            success,
            "Initial parameters evaluated without an inner solve"
            if inner_result is None
            else str(inner_result.message),
            check,
            limit,
        )
        with self.trackfile.open("a", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(
                [
                    len(self.evaluations),
                    (time.monotonic() - self.started) / 60,
                    stress,
                    component_error,
                    material_error,
                    *np.hstack(list(parameters.values())),
                    success,
                    check,
                    limit,
                ]
            )
        return component_error

    def _restore_trial(self, stress: float) -> _Trial:
        """Restore the warm start and provenance of a cached or selected target."""
        trial = self.evaluations[stress]
        self.parameters = deepcopy(trial.parameters)
        self.metadata = deepcopy(trial.metadata)
        return trial

    def objective(self, stress: float) -> float:
        """Return component error for the material fit at a trial saturation stress.

        Args:
            stress: Physical saturation target in the material stress units.

        Raises:
            StopIteration: The outer budget or user termination file requests a stop.
            ValueError: The inner solution is infeasible, the objective is
                nonfinite, or a pending inner objective fails to recover.
        """
        if stress in self.evaluations:
            return self._restore_trial(stress).component_error
        if (self.args.stream_directory / OUTER_STOP).exists():
            raise StopIteration("Nested calibration terminated by _terminate_outer")
        if self.args.fev_lim_outer is not None and len(self.evaluations) >= self.args.fev_lim_outer:
            raise StopIteration("Outer evaluation limit reached")
        inner_args = deepcopy(self.args)
        inner_args.con0 = (stress - self.args.conoff, stress + self.args.conoff)
        inner = Calibration(
            self.histories,
            self.userdict,
            inner_args,
            resolved_fit=self.resolved_fit,
            initial_parameters=self.parameters,
            initial_metadata=self.metadata,
            outer_index=len(self.evaluations),
        )
        result = inner.run()
        if not inner.feasible(result.x):
            raise ValueError(f"Inner calibration did not reach saturation stress {stress:g}")
        return self._evaluate_component(
            stress, result.fun, inner.parameters(result.x), inner.metadata, result
        )

    def run(self) -> OptimizeResult:
        """Fit the outer target and publish the selected inner endpoint and its provenance."""
        try:
            result = optimize.minimize_scalar(
                self.objective,
                bounds=self.bounds,
                method="bounded",
                options={"maxiter": self.args.iter_lim_outer},
            )
        except StopIteration as error:
            if not self.evaluations:
                raise ValueError(f"{error} before any component evaluation") from error
            stress = min(self.evaluations, key=lambda x: self.evaluations[x].component_error)
            result = optimize.OptimizeResult(
                x=stress,
                fun=self.evaluations[stress].component_error,
                success=False,
                message=str(error),
            )
        last_target = next(reversed(self.evaluations))
        last_trial = self.evaluations[last_target]
        result.inner_recovery_pending = last_trial.inner_check == "suspect"
        result.unresolved_inner = None
        if result.inner_recovery_pending:
            result.unresolved_inner = {
                "saturation_target": float(last_target),
                "f_inner": last_trial.material_error,
                "inner_limit": last_trial.inner_limit,
                "inner_message": last_trial.inner_message,
            }
            warnings.warn(
                f"Inner objective {last_trial.material_error:.10g} at saturation target "
                f"{last_target:g} exceeded {last_trial.inner_limit:.10g}. The outer search "
                "ended before a new inner solve could check recovery.",
                stacklevel=2,
            )
        trial = self._restore_trial(result.x)
        result.inner_check = trial.inner_check
        result.inner_limit = trial.inner_limit
        result.fun = trial.component_error
        result.f_inner = trial.material_error
        result.nfev = len(self.evaluations)
        result.outer_success = bool(result.success)
        result.inner_success = trial.inner_success
        result.inner_message = trial.inner_message
        self.metadata = misc.write_parameter_result(
            self.args.stream_directory / OUTER_PARAMETERS,
            trial.parameters,
            metadata=self.metadata,
            error=trial.component_error,
            calibration={
                "method": "nested",
                "run_id": self.run_id,
                "started_at": self.started_at,
                "step": result.nfev,
                "nfev": result.nfev,
                "f_inner": trial.material_error,
                "outer_success": result.outer_success,
                "inner_success": result.inner_success,
                "inner_message": result.inner_message,
                "inner_check": result.inner_check,
                "inner_limit": result.inner_limit,
                "inner_objective_rtol": self.inner_rtol,
                "inner_recovery_pending": result.inner_recovery_pending,
                "unresolved_inner": result.unresolved_inner,
                "saturation_target": float(result.x),
                "component_histories": sorted(self.userdict.get("dfd_exp", {})),
                "s11_sat": saturated_stress(trial.parameters, self.args.mkg),
                "success": bool(result.success),
                "message": str(result.message),
                "data_folder": self.args.data_folder,
                "mknb": self.args.mknb,
                "param_suffix": self.args.param_suffix,
            },
        )
        misc.print2(
            pprint.pformat(result),
            self.args.log_wrapper,
            console=getattr(self.args, "verbosity", 3) >= 3,
        )
        misc.print2(
            f"Nested fit finished: {result.message} (success={result.success}, "
            f"f={result.fun:.8g}, inner_success={result.inner_success}, check={result.inner_check})",
            self.args.log_wrapper,
        )
        return result


def main(argv: Sequence[str] | None = None) -> OptimizeResult:
    """Calibrate histories using the same arguments as `j2rin calibrate`.

    Args:
        argv: Calibration strategy (material, component, hybrid or nested)
            followed by options such as -df, -mknb and -md. Defaults to
            the process arguments.

    Returns:
        A SciPy OptimizeResult with objective fun, optimizer coordinates x,
        success flag and message. For nested fits x is a saturation stress.
        Inspect outer_success and the selected endpoint's inner_success and
        inner_check separately. inner_recovery_pending reports whether the
        search ended before the required next comparison.
        For refinement, success means the workflow completed. Inspect
        optimizer_success and stationarity_met separately. Physical coefficients
        and provenance are written to parameters.json in the run directory.

    Raises:
        SystemExit: The CLI parser rejects the supplied options or prints help.
        ValueError: Inputs, objectives or saturation constraints are invalid.
        OSError: A required file cannot be read or output cannot be written.
    """
    tokens = list(sys.argv[1:] if argv is None else argv)
    args = calibrate_space(argv=tokens, silent=True)
    seeds = []
    if args.refine:
        # Load the fixed roster before creating output. Only the current group's
        # histories enter the objective, irrespective of a seed's fit provenance.
        for suffix in args.refine_seed_suffixes:
            seed_args = deepcopy(args)
            seed_args.param_suffix = suffix
            if args.refine_seed_file is not None:
                seed_args.param_file = args.refine_seed_file
                seed_args.param_dict_from_paramtxt = None
            settings = get_paramdict(seed_args, calibration=True, arrays=True, silent=True)
            seeds.append(
                (
                    suffix,
                    misc.parameter_record(settings["parameters"], settings.get("metadata", {})),
                )
            )
    histories = [] if args.component else misc.get_histories(args, silent=args.silent_reader)
    userdict = {}
    if not args.material:
        from j2rin.abq.cpy_reader import read_component_settings, read_exp_csvs, select_specimens

        userdict = read_component_settings(args.data_folder, args.component_settings)
        if userdict.get("read_existing_odbs", False):
            raise ValueError(
                "Component calibration requires a new response at each trial point. "
                "Disable read_existing_odbs or use j2rin evaluate component --run for extraction."
            )
        experiments = read_exp_csvs(userdict, args)
        if args.component:
            experiments = select_specimens(experiments, args.hk, args.hko)
            args.hk = list(experiments)
        userdict["dfd_exp"] = experiments
        userdict["analysis_dir"] = args.stream_directory / COMPONENT_DIR
        template = Path(userdict["template_dir"].replace("{mknb}", args.mknb))
        if not template.is_dir():
            raise ValueError(f"Abaqus template directory does not exist: {template}")
        userdict["template_dir"] = template.resolve()
    fit = get_paramdict(args, calibration=True, arrays=True)
    args.stream_directory.mkdir(parents=True, exist_ok=False)
    write_configuration(args, fit, histories, userdict, seeds)
    show_options = args.verbosity >= 3 and not args.silent_parser
    misc.print2(
        misc.argv_cmd_to_string(["j2rin", "calibrate", *tokens]),
        args.log_wrapper,
        console=show_options,
    )
    misc.print2(misc.namespace_to_string(args), args.log_wrapper, console=show_options)
    optimizer = (
        Outer(args, histories, userdict, resolved_fit=fit)
        if args.nested
        else Calibration(histories, userdict, args, resolved_fit=fit)
    )
    if args.refine:
        from j2rin.calibration.refinement import run_refinement

        return run_refinement(
            optimizer,
            seeds=seeds,
            steps=args.refine_steps,
            max_nfev=args.refine_max_nfev,
            lbfgsb_maxiter=args.refine_lbfgsb_maxiter,
        )
    return optimizer.run()


@command
def cli(argv: Sequence[str] | None = None) -> int:
    """Run `j2rin calibrate` and return the process exit code.

    Args:
        argv: Strategy and options after `calibrate`. Defaults to the command line.
    """
    mp.freeze_support()
    return 0 if main(argv).success else 1


if __name__ == "__main__":
    raise SystemExit(cli())
