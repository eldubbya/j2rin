"""Material and component calibration with bounded local optimizers."""

from __future__ import annotations

import csv
import multiprocessing as mp
import pprint
import time
from argparse import Namespace
from collections.abc import Callable, Iterator, Sequence
from copy import copy, deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar

import numpy as np
from numpy.typing import ArrayLike
from scipy import optimize

from j2rin.common import misc
from j2rin.common.parameters import get_paramdict, split_parameter_metadata
from j2rin.model import mat
from j2rin.model.errors import f_objective
from j2rin.model.main import Simulator
from j2rin.model.mat import saturated_stress

from .parameters import ParameterSpace

if TYPE_CHECKING:
    from j2rin.common.reader import History

ResultT = TypeVar("ResultT")
ObjectiveParts = tuple[float, float, float]

TRACK_NAME = "track{suffix}.csv"
PARAMETER_NAME = "parameters{suffix}.json"
LOG_NAME = "console{suffix}.log"
COMPONENT_DIR = "abq"
STOP_FILE = "_terminate"


class _Score(NamedTuple):
    """Only scalar results and failure context need to cross process boundaries."""

    error: float
    failure: str | None


def _score(simulation: Simulator) -> _Score:
    """A partial material response cannot qualify even if it has a finite error."""
    if simulation.simulated and np.isfinite(simulation.error):
        return _Score(simulation.error, None)
    history = simulation.H
    status = (
        "simulation completed but scored data are unusable"
        if simulation.simulated
        else "simulation did not complete"
    )
    detail = (
        f"history {history.key!r}: {status} "
        f"({simulation.ns}/{len(history.df_slimmer)} points completed)"
    )
    if simulation.failure_reason:
        detail += f"; {simulation.failure_reason}"
    return _Score(np.inf, detail)


def _score_history(material: mat.NLK, history: History, args: Namespace) -> _Score:
    """Run one history without sending the optimizer or its output files to workers."""
    return _score(Simulator(material, history, args, autoex=True, silent=True))


def _material_error(scores: Sequence[_Score]) -> float:
    value = float(f_objective(scores))
    if not np.isfinite(value):
        failures = [score.failure for score in scores if score.failure]
        detail = "; ".join(failures) or "combined material-history error is non-finite"
        raise ValueError(f"Calibration objective returned a non-finite value: {detail}")
    return value


def _score_probe(material: mat.NLK, histories: Sequence[History], args: Namespace) -> float:
    """Keep the inner history loop serial when probes run concurrently."""
    return _material_error([_score_history(material, h, args) for h in histories])


def difference_points(
    x: ArrayLike, bounds: ArrayLike, eps: float, central: bool = False
) -> tuple[list[np.ndarray], list[list[tuple[int, float]]]]:
    """Construct finite-difference probes within the optimizer bounds.

    Args:
        x: Finite vector of active optimizer coordinates.
        bounds: Lower and upper limits with shape (len(x), 2) in the same
            coordinates. Infinite endpoints denote open bounds.
        eps: Positive absolute step in optimizer coordinates.
        central: Request a symmetric pair where both full steps are feasible.

    Returns:
        Probe vectors and per-variable lists of (probe index, actual step).
        A one-sided difference uses the available side near a bound.
    """
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    x, bounds = np.asarray(x, dtype=float), np.asarray(bounds, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Finite differences require a nonempty finite vector")
    if bounds.shape != (len(x), 2) or np.isnan(bounds).any():
        raise ValueError("Finite differences require one lower and upper bound per variable")
    if np.any(x < bounds[:, 0]) or np.any(x > bounds[:, 1]):
        raise ValueError("Finite-difference center is outside the optimizer bounds")
    points, stencils = [], []
    for i, value in enumerate(x):
        left, right = value - bounds[i, 0], bounds[i, 1] - value
        if central and left >= eps and right >= eps:
            offsets = (-eps, eps)
        else:
            offsets = (min(eps, right),) if right >= min(eps, left) else (-min(eps, left),)
        if any(offset == 0 for offset in offsets):
            raise ValueError("Cannot differentiate a variable with zero available step")
        indices = []
        for offset in offsets:
            point = x.copy()
            point[i] += offset
            actual_step = point[i] - value
            if not np.isfinite(actual_step) or actual_step == 0:
                raise ValueError(
                    "eps is too small for the parameter magnitude; use scaling or a larger eps"
                )
            indices.append((len(points), actual_step))
            points.append(point)
        stencils.append(indices)
    return points, stencils


def difference_gradient(
    value: float, values: Sequence[float], stencils: Sequence[Sequence[tuple[int, float]]]
) -> np.ndarray:
    """Assemble an objective gradient from :func:`difference_points` stencils.

    Args:
        value: Scalar objective at the center.
        values: Scalar objective values in probe order.
        stencils: Probe indices and signed steps in optimizer coordinates.

    Returns:
        Gradient in active optimizer order, accounting for represented steps.
    """
    gradient = np.empty(len(stencils))
    for i, stencil in enumerate(stencils):
        if len(stencil) == 1:
            index, step = stencil[0]
            gradient[i] = (values[index] - value) / step
        else:
            (minus, low), (plus, high) = stencil
            gradient[i] = (values[plus] - values[minus]) / (high - low)
    if not np.isfinite(gradient).all():
        raise ValueError("Finite-difference gradient contains nonfinite values")
    return gradient


class Calibration:
    """Fit physical parameters to material histories or component responses.

    Args:
        histories: Ordered sampled histories for material or hybrid fits.
        userdict: Abaqus job settings, or an empty mapping for material fits.
        args: Parsed calibration options. A shallow copy is retained.
        initial_parameters: Optional complete physical parameter record
            replacing the selected preset. Switches and bounds still apply.
        outer_index: Optional index separating outputs of nested fits.
        initial_metadata: Optional provenance overriding the source metadata.
        resolved_fit: Settings already loaded for this run. Inner solves use
            the same switches and bounds throughout a nested search.

    Attributes:
        space: Mapping between physical parameters and active coordinates.
        nfev: Count of successful objective evaluations including probes.
        step: Number of optimizer callbacks processed.
        parameterfile: JSON checkpoint containing the latest recorded point.
        trackfile: CSV progress log of improvements and the final endpoint.
    """

    def __init__(
        self,
        histories: Sequence[History],
        userdict: dict[str, Any],
        args: Namespace,
        initial_parameters: dict[str, Any] | None = None,
        outer_index: int | None = None,
        initial_metadata: dict[str, Any] | None = None,
        resolved_fit: dict[str, Any] | None = None,
    ) -> None:
        """Validate the starting point and bounds before creating fit outputs."""
        self.args = copy(args)
        self._pool = None
        self._stop_reason = None
        self.histories = histories
        self.userdict = userdict
        settings = resolved_fit
        if settings is None:
            settings = get_paramdict(args, calibration=True, arrays=True)
        if initial_parameters is None:
            parameters = settings["parameters"]
            metadata = settings.get("metadata", {})
        else:
            parameters, metadata = split_parameter_metadata(initial_parameters)
        self.model_type = type(mat.make_material(args.mknb, parameters))
        self.source_metadata = deepcopy(metadata if initial_metadata is None else initial_metadata)
        self.metadata = deepcopy(self.source_metadata)
        self.space = ParameterSpace(
            parameters,
            settings["switches"],
            settings[f"boundaries{args.bsfx}"],
            args.feature_range,
        )
        physical = self.space.initial[self.space.mask]
        if np.any(physical < self.space.bounds[:, 0]) or np.any(physical > self.space.bounds[:, 1]):
            raise ValueError("Initial parameters must be within their calibration bounds")
        if args.method not in ("lbfgsb", "trust_constr", "nelder_mead"):
            raise ValueError(f"Unsupported calibration method: {args.method}")
        if args.con0 is not None and args.method != "trust_constr":
            raise ValueError("Saturated-stress constraints require --method trust_constr")
        if args.con0 is not None:
            stress = self.saturated_stress(self.space.x0)
            if stress is None or not np.isfinite(stress):
                raise ValueError(
                    "A saturation constraint requires a model with finite saturated stress"
                )
        if args.n_cpu < 1 or args.n_cpu_grad < 1:
            raise ValueError("Worker counts must be positive")
        for name in ("iter_lim", "fev_lim"):
            value = getattr(args, name)
            if value is not None and value < 1:
                raise ValueError(f"{name} must be positive")
        if not np.isfinite(args.eps) or args.eps <= 0:
            raise ValueError("eps must be finite and positive")
        self.directory = Path(args.stream_directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        suffix = "" if outer_index is None else f"_{outer_index:03}"
        self.run_id = self.directory.name + suffix
        self.started_at = misc.generate_timestamp()
        self.logfile = (
            args.log_wrapper
            if outer_index is None
            else self.directory / LOG_NAME.format(suffix=suffix)
        )
        self.trackfile = self.directory / TRACK_NAME.format(suffix=suffix)
        self.parameterfile = self.directory / PARAMETER_NAME.format(suffix=suffix)
        self.nfev = 0
        self.step = 0
        self.best_error = np.inf
        self.last_x = None
        self.last_parts = None
        self.best_evaluation = None
        self.recorded_x = None
        self.started = time.monotonic()

    def parameters(self, x: np.ndarray) -> dict[str, Any]:
        """Decode active coordinates into independent physical parameters."""
        return self.space.unpack(x)

    def saturated_stress(self, x: np.ndarray) -> float | None:
        """Return the monotonic saturation estimate for active coordinates."""
        return saturated_stress(self.parameters(x), self.args.mkg)

    def _simulations(self, parameters: dict[str, Any]) -> Iterator[Simulator]:
        """Share one read-only material while streaming independent histories."""
        material = self.model_type(parameters)
        for history in self.histories:
            yield Simulator(material, history, self.args, autoex=True, silent=True)

    def _parallel_map(
        self, worker: Callable[..., ResultT], tasks: Sequence[tuple[Any, ...]], limit: int
    ) -> list[ResultT]:
        """Use the fit's pool, or a temporary pool for a standalone evaluation."""
        if self._pool is None:
            with mp.get_context("spawn").Pool(min(limit, len(tasks))) as pool:
                return pool.starmap(worker, tasks)
        # One pool handles histories and probes. Respect each phase's worker cap.
        chunk_size = (len(tasks) + limit - 1) // limit
        return self._pool.starmap(worker, tasks, chunksize=chunk_size)

    def _evaluate_parts(self, x: np.ndarray, history_workers: int | None = None) -> ObjectiveParts:
        """Return material, component and combined errors at one point."""
        parameters = self.parameters(x)
        material_error = 0.0
        if not self.args.component:
            workers = self.args.n_cpu if history_workers is None else history_workers
            if workers > 1 and len(self.histories) > 1:
                material = self.model_type(parameters)
                tasks = [(material, h, self.args) for h in self.histories]
                scores = self._parallel_map(_score_history, tasks, workers)
            else:
                scores = [_score(simulation) for simulation in self._simulations(parameters)]
            material_error = _material_error(scores)
        component_error = 0.0
        if self.args.component or self.args.hybrid:
            from j2rin.abq.cpy_main import force_displ_objective

            component_error = float(
                force_displ_objective(
                    parameters,
                    self.args.mknb,
                    self.userdict,
                    analysis_dir=self.directory / COMPONENT_DIR,
                    silent=True,
                    nfev=self.nfev,
                    logfile=self.logfile,
                )
            )
        parts = (material_error, component_error, material_error + component_error)
        if not np.isfinite(parts).all():
            detail = (
                f"component force-displacement error is non-finite; "
                f"inspect component outputs in {self.directory / COMPONENT_DIR}"
                if not np.isfinite(component_error)
                else "sum of material and component errors is non-finite"
            )
            raise ValueError(f"Calibration objective returned a non-finite value: {detail}")
        return parts

    def objective(self, x: np.ndarray) -> float:
        """Evaluate one optimizer point and cache its component errors.

        Raises:
            ValueError: A material or component response cannot be scored.
        """
        parts = self._evaluate_parts(x)
        self.nfev += 1
        self.last_x = np.asarray(x).copy()
        self.last_parts = parts
        if self.best_evaluation is None or parts[-1] < self.best_evaluation[1][-1]:
            self.best_evaluation = (self.last_x.copy(), parts)
        return parts[-1]

    def _gradient_value(self, x: np.ndarray) -> float:
        return self._evaluate_parts(x, history_workers=1)[-1]

    def objective_and_gradient(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        """Return the objective and its bounded finite-difference gradient.

        Both inputs and derivatives use active optimizer coordinates. Only
        the center updates the cache used by progress callbacks.
        """
        value = self.objective(x)
        points, stencils = difference_points(
            x, self.space.scaled_bounds, self.args.eps, self.args.central_diff
        )
        # Abaqus uses one analysis directory, so its evaluations must be serial.
        workers = self.args.n_cpu_grad if self.args.material or self.args.nested else 1
        if workers > 1 and len(points) > 1:
            tasks = [
                (self.model_type(self.parameters(point)), self.histories, self.args)
                for point in points
            ]
            values = self._parallel_map(_score_probe, tasks, workers)
            self.nfev += len(points)
        else:
            values = []
            for point in points:
                values.append(self._gradient_value(point))
                self.nfev += 1
        return value, difference_gradient(value, values, stencils)

    def feasible(self, x: np.ndarray) -> bool:
        """Check saturation against the optional interval and stress tolerance."""
        if self.args.con0 is None:
            return True
        low, high = self.args.con0
        stress = self.saturated_stress(x)
        return stress is not None and low - self.args.ctol <= stress <= high + self.args.ctol

    def _parts_at(self, x: np.ndarray) -> ObjectiveParts:
        # Nelder-Mead callbacks return the best simplex vertex, often not the
        # last point evaluated. Reuse its result, especially for Abaqus jobs.
        if self.best_evaluation is not None and np.array_equal(x, self.best_evaluation[0]):
            return self.best_evaluation[1]
        if self.last_x is None or not np.array_equal(x, self.last_x):
            self.objective(x)
        return self.last_parts

    def _record(self, x: np.ndarray, parts: ObjectiveParts) -> None:
        """Write one full-precision progress row and a matching JSON checkpoint."""
        self.recorded_x = np.asarray(x).copy()
        parameters = self.parameters(x)
        elapsed = (time.monotonic() - self.started) / 60
        saturation = self.saturated_stress(x)
        errors = (
            list(parts) if self.args.hybrid else [parts[1] if self.args.component else parts[0]]
        )
        with self.trackfile.open("a", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(
                [
                    self.step,
                    self.nfev,
                    elapsed,
                    *errors,
                    saturation,
                    *self.space.flatten(parameters),
                ]
            )
        self._save_parameters(parameters, parts[-1], saturation)
        self._log_record(parts, saturation)

    def _log_record(self, parts: ObjectiveParts, saturation: float | None) -> None:
        """Report an accepted point unless a caller provides its own display."""
        saturation_text = "n/a" if saturation is None else f"{saturation:.6g}"
        misc.print2(
            f"step={self.step} nfev={self.nfev} f={parts[-1]:.6g} s11_sat={saturation_text}",
            self.logfile,
            console=self.args.verbosity >= 2,
        )

    def _save_parameters(
        self,
        parameters: dict[str, Any],
        error: float | None,
        saturation: float | None,
        result: optimize.OptimizeResult | None = None,
    ) -> None:
        """Publish a reusable physical parameter record and fit provenance."""
        calibration = {
            "method": self.args.method,
            "run_id": self.run_id,
            "started_at": self.started_at,
            "step": self.step,
            "nfev": self.nfev,
            "active_parameter_bounds": {
                str(label): [float(limit) if np.isfinite(limit) else None for limit in limits]
                for label, limits in zip(self.space.variable_labels, self.space.bounds)
            },
            "s11_sat": saturation,
            "mode": "hybrid"
            if self.args.hybrid
            else ("component" if self.args.component else "material"),
        }
        if hasattr(self.args, "hk"):
            calibration["histories"] = list(self.args.hk)
        if self.args.component or self.args.hybrid:
            calibration["component_histories"] = sorted(self.userdict["dfd_exp"])
        for field in ("data_folder", "mknb", "param_suffix"):
            if hasattr(self.args, field):
                calibration[field] = getattr(self.args, field)
        if result is not None:
            calibration.update(success=bool(result.success), message=str(result.message))
        self.metadata = misc.write_parameter_result(
            self.parameterfile,
            parameters,
            metadata=self.source_metadata,
            error=error,
            calibration=calibration,
        )

    def callback(self, intermediate_result: optimize.OptimizeResult) -> None:
        """Save the current SciPy iterate and check termination requests.

        The evaluation budget is tested at callback boundaries. A gradient
        or line search may already have consumed several evaluations.
        """
        self.step += 1
        x = intermediate_result.x
        parts = self._parts_at(x)
        if self.feasible(x) and parts[-1] < self.best_error:
            self.best_error = parts[-1]
            self._record(x, parts)
        else:
            self._save_parameters(self.parameters(x), parts[-1], self.saturated_stress(x))
        terminator = self.directory / STOP_FILE
        if terminator.exists():
            if self.args.nested:
                terminator.unlink()
            self._stop_reason = f"Termination requested by {STOP_FILE}"
            raise StopIteration(self._stop_reason)
        if self.args.fev_lim is not None and self.nfev >= self.args.fev_lim:
            self._stop_reason = (
                f"Objective evaluation limit reached ({self.nfev} evaluations, "
                f"limit {self.args.fev_lim})"
            )
            raise StopIteration(self._stop_reason)

    def run(self) -> optimize.OptimizeResult:
        """Run the configured bounded optimizer and save its endpoint.

        Returns:
            A SciPy OptimizeResult with active coordinates ``x``, final
            objective ``fun``, and ``objective_evaluations`` including finite
            differences. Inspect ``success`` and ``message`` for convergence.
        """
        workers = min(self.args.n_cpu, len(self.histories))
        if self.args.method != "nelder_mead" and (self.args.material or self.args.nested):
            probes = len(self.space.x0) * (2 if self.args.central_diff else 1)
            workers = max(workers, min(self.args.n_cpu_grad, probes))
        if workers < 2:
            return self._minimize()
        # Process startup and loading Numba kernels are paid once per fit.
        with mp.get_context("spawn").Pool(workers) as pool:
            self._pool = pool
            try:
                return self._minimize()
            finally:
                self._pool = None

    def _minimize(self) -> optimize.OptimizeResult:
        """Execute SciPy and publish its final point while workers remain available."""
        errors = (
            ["material", "component", "combined"]
            if self.args.hybrid
            else ["component" if self.args.component else "material"]
        )
        with self.trackfile.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(
                ["step", "nfev", "t", *errors, "s11_sat", *self.space.labels]
            )
        self._save_parameters(
            self.parameters(self.space.x0), None, self.saturated_stress(self.space.x0)
        )
        options = {}
        if self.args.iter_lim is not None:
            options["maxiter"] = self.args.iter_lim
        kwargs = {"jac": True, "callback": self.callback, "options": options}
        objective = self.objective_and_gradient
        if self.args.method == "lbfgsb":
            kwargs.update(method="L-BFGS-B", bounds=self.space.scaled_bounds)
            for name in ("gtol", "ftol"):
                if getattr(self.args, f"{name}_explicit", False):
                    options[name] = getattr(self.args, name)
            if self.args.fev_lim is not None:
                options["maxfun"] = self.args.fev_lim
        elif self.args.method == "nelder_mead":
            objective = self.objective
            kwargs.update(method="Nelder-Mead", jac=False, bounds=self.space.scaled_bounds)
            options.update(adaptive=True, xatol=self.args.xtol, fatol=self.args.ftol)
            if self.args.fev_lim is not None:
                options["maxfev"] = self.args.fev_lim
        else:
            kwargs.update(
                method="trust-constr",
                hess=optimize.SR1(),
                bounds=optimize.Bounds(*self.space.scaled_bounds.T, keep_feasible=True),
            )
            # Calibration callbacks own progress output; suppress SciPy's second table.
            options.update(gtol=self.args.gtol, xtol=self.args.xtol, verbose=0)
            if self.args.con0 is not None:
                kwargs["constraints"] = [
                    optimize.NonlinearConstraint(
                        self.saturated_stress,
                        *self.args.con0,
                        jac="3-point",
                        hess=optimize.BFGS(),
                    )
                ]
        self._stop_reason = None
        result = optimize.minimize(objective, self.space.x0.copy(), **kwargs)
        # SciPy catches StopIteration and replaces its text with a generic message.
        if self._stop_reason is not None:
            result.message = self._stop_reason
        parts = self._parts_at(result.x)
        result.fun = parts[-1]
        result.objective_evaluations = self.nfev
        if not self.feasible(result.x):
            result.success = False
            result.message = f"{result.message}; saturated-stress constraint not satisfied"
        if self.recorded_x is None or not np.array_equal(result.x, self.recorded_x):
            self._record(result.x, parts)
        # The final record includes optimizer status even when its endpoint was
        # already saved by a callback. The scoring/track history is unchanged.
        self._save_parameters(
            self.parameters(result.x), parts[-1], self.saturated_stress(result.x), result
        )
        misc.print2(
            pprint.pformat(result, width=100), self.logfile, console=self.args.verbosity >= 3
        )
        return result
