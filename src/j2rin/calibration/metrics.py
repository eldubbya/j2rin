"""Response sensitivity and parameter-identifiability metrics."""

from __future__ import annotations

import warnings
from argparse import Namespace
from collections.abc import Mapping, Sequence
from copy import copy
from itertools import combinations
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from j2rin.common.parameters import get_paramdict
from j2rin.model import mat
from j2rin.model.cutback import cutback_settings
from j2rin.model.errors import f_objective, path_weights
from j2rin.model.main import Simulator

from .parameters import ParameterSpace, fixed_nu_controls

if TYPE_CHECKING:
    from j2rin.common.reader import History

STIFF_MODE_WARNING_THRESHOLD = 1.5


def identifiability_report(
    matrix: ArrayLike,
    labels: Sequence[str] | np.ndarray,
    scales: ArrayLike,
    *,
    rcond: float | None = None,
    weak_ratio: float = 1e-6,
) -> dict[str, Any]:
    """Analyze a dimensionless response Gram matrix, without a noise model.

    Coordinates are q_j = delta(theta_j)/scales_j. ``matrix`` is H_q,
    not H_theta. Radii refer to q.T H_q q <= 1; they are sensitivity
    radii, not standard errors. A pseudoinverse is used only on the
    identifiable subspace: participation in a numerical null direction
    makes the corresponding unrestricted profile radius infinite.

    Args:
        matrix: Finite symmetric positive-semidefinite matrix of shape (n, n).
        labels: Unique labels in row and column order.
        scales: Positive physical parameter scales of shape (n,).
        rcond: Relative eigenvalue cutoff for numerical null modes. The
            default is 64 times the matrix size times machine epsilon.
        weak_ratio: Relative threshold for weak directions, at least rcond.

    Returns:
        Diagnostics with coordinate definitions, numerical rank, modes,
        parameter profiles, pairwise measures and interpretation limits.
    """
    labels = [str(label) for label in labels]
    n = len(labels)
    scales = np.asarray(scales, dtype=float)
    matrix = np.asarray(matrix, dtype=float)
    if not n or len(set(labels)) != n:
        raise ValueError("Diagnostic labels must be nonempty and unique")
    if scales.shape != (n,) or not np.all(np.isfinite(scales) & (scales > 0)):
        raise ValueError("Parameter scales must be finite, positive and match the labels")
    if matrix.shape != (n, n) or not np.isfinite(matrix).all():
        raise ValueError("Diagnostic matrix must be finite and square in parameter-label order")
    numerical_relative = 64 * n * np.finfo(float).eps
    rcond = numerical_relative if rcond is None else float(rcond)
    if not np.isfinite(rcond) or not 0 < rcond < 1:
        raise ValueError("rcond must be finite and strictly between zero and one")
    if not np.isfinite(weak_ratio) or not rcond <= weak_ratio < 1:
        raise ValueError("weak_ratio must be finite, at least rcond and less than one")
    matrix_scale = float(np.max(np.abs(matrix)))
    if np.max(np.abs(matrix - matrix.T)) > numerical_relative * matrix_scale:
        raise ValueError("Diagnostic matrix must be symmetric")
    matrix = matrix / 2 + matrix.T / 2
    raw_values, vectors = np.linalg.eigh(matrix)
    if not np.isfinite(raw_values).all():
        raise ValueError("Diagnostic eigenspectrum contains nonfinite values")
    spectral_scale = float(np.max(np.abs(raw_values)))
    # A user-selected truncation must never excuse a non-PSD matrix.
    if np.any(raw_values < -numerical_relative * spectral_scale):
        raise ValueError("Significant negative eigenvalues in diagnostic sensitivity matrix")
    tolerance = rcond * spectral_scale
    values = np.where(raw_values > tolerance, raw_values, 0.0)
    positive = values > 0
    weak = values <= weak_ratio * spectral_scale
    rank = int(positive.sum())
    # Eigenvector signs are arbitrary; make the largest loading positive.
    for vector in vectors.T:
        if vector[np.argmax(np.abs(vector))] < 0:
            vector *= -1
    null_weights = np.sum(vectors[:, ~positive] ** 2, axis=1)
    weak_weights = np.sum(vectors[:, weak] ** 2, axis=1)
    estimable = null_weights <= numerical_relative
    inverse = (vectors[:, positive] / values[positive]) @ vectors[:, positive].T
    diagonal = np.maximum(np.diag(matrix), 0.0)
    inv_diagonal = np.maximum(np.diag(inverse), 0.0)
    parameters = []
    for i, label in enumerate(labels):
        profile = 1 / inv_diagonal[i] if estimable[i] and inv_diagonal[i] > 0 else 0.0
        conditional_radius = 1 / np.sqrt(diagonal[i]) if diagonal[i] > 0 else np.inf
        profile_radius = np.sqrt(inv_diagonal[i]) if estimable[i] else np.inf
        status = (
            "insensitive"
            if diagonal[i] <= tolerance
            else "null_confounded"
            if not estimable[i]
            else "weakly_identified"
            if profile <= weak_ratio * spectral_scale
            else "locally_identified"
        )
        parameters.append(
            {
                "parameter": label,
                "scale": float(scales[i]),
                "status": status,
                "conditional_curvature": float(diagonal[i]),
                "profile_curvature": float(profile),
                "profile_relative_to_max": float(profile / spectral_scale)
                if spectral_scale
                else 0.0,
                "retained_sensitivity_fraction": float(np.clip(profile / diagonal[i], 0, 1))
                if diagonal[i]
                else 0.0,
                "variance_inflation": float(diagonal[i] * inv_diagonal[i])
                if estimable[i]
                else np.inf,
                "conditional_radius": float(conditional_radius),
                "profile_radius": float(profile_radius),
                "profile_radius_physical": float(profile_radius * scales[i]),
                "null_participation": float(null_weights[i]),
                "weak_participation": float(weak_weights[i]),
            }
        )
    pair_rows = []
    for i, j in combinations(range(n), 2):
        cosine = (
            float(np.clip(matrix[i, j] / np.sqrt(diagonal[i]) / np.sqrt(diagonal[j]), -1, 1))
            if diagonal[i] > 0 and diagonal[j] > 0
            else np.nan
        )
        correlation = (
            float(
                np.clip(inverse[i, j] / np.sqrt(inv_diagonal[i]) / np.sqrt(inv_diagonal[j]), -1, 1)
            )
            if estimable[i] and estimable[j] and inv_diagonal[i] > 0 and inv_diagonal[j] > 0
            else np.nan
        )
        pair_values = np.maximum(np.linalg.eigvalsh(matrix[np.ix_([i, j], [i, j])]), 0)
        slope = -matrix[i, j] / diagonal[j] if diagonal[j] else np.nan
        pair_rows.append(
            {
                "parameter_1": labels[i],
                "parameter_2": labels[j],
                "sensitivity_cosine": cosine,
                "absolute_sensitivity_cosine": abs(cosine),
                "profile_correlation": correlation,
                "compensation_slope_q2_per_q1": float(slope),
                "compensation_slope_physical_2_per_1": float(slope * scales[j] / scales[i]),
                "pair_min_eigenvalue": float(pair_values[0]),
                "pair_eigenvalue_ratio": float(pair_values[0] / pair_values[1])
                if pair_values[1]
                else 0.0,
                "status": "insensitive_member"
                if min(diagonal[i], diagonal[j]) <= tolerance
                else "nearly_collinear"
                if abs(cosine) >= 0.95
                else "distinct_pair_sensitivities",
            }
        )
    modes = []
    for k, (value, vector) in enumerate(zip(values, vectors.T)):
        order = np.argsort(-np.abs(vector), kind="stable")
        pair_order = sorted(
            combinations(range(n), 2),
            key=lambda pair: -(vector[pair[0]] ** 2 + vector[pair[1]] ** 2),
        )
        terms = " ".join(
            f"{vector[i]:+.6g}*q[{labels[i]}]"
            for i in order
            if abs(vector[i]) > np.sqrt(numerical_relative)
        )
        degenerate = bool(
            np.count_nonzero(
                np.abs(raw_values - raw_values[k]) <= numerical_relative * spectral_scale
            )
            > 1
        )
        row = {
            "k": k,
            "λ": float(value),
            "eigenvalue_raw": float(raw_values[k]),
            "relative_eigenvalue": float(value / spectral_scale) if spectral_scale else 0.0,
            "status": "numerical_null" if not positive[k] else "weak" if weak[k] else "sensitive",
            "radius": float(1 / np.sqrt(value)) if value else np.inf,
            "dominant": "(" + ", ".join(labels[i] for i in order[:4]) + ")",
            "combination": terms,
            "effective_parameter_count": float(1 / np.sum(vector**4)),
            "degenerate": degenerate,
            "top_pair": "",
            "pair_01": "",
            "pair_01_scores": "",
            "pair_02": "",
            "pair_02_scores": "",
        }
        for pair_rank, (i, j) in enumerate(pair_order[:3]):
            name = f"({labels[i]}, {labels[j]})"
            if pair_rank == 0:
                row["top_pair"] = name
            else:
                row[f"pair_{pair_rank:02}"] = name
                # Participation is a loading summary, not evidence of pairwise confounding.
                row[f"pair_{pair_rank:02}_scores"] = f"{vector[i] ** 2 + vector[j] ** 2:.6g}"
        for i, label in enumerate(labels):
            row[f"loading[{label}]"] = float(vector[i])
            row[f"participation[{label}]"] = float(vector[i] ** 2)
            row[f"physical_step[{label}]"] = float(scales[i] * vector[i])
        modes.append(row)
    return {
        "schema": "j2rin-identifiability-v1",
        "interpretation": "Local unconstrained response sensitivity; no statistical noise model",
        "coordinates": {
            "equation": "q_j = delta(theta_j)/scale_j",
            "labels": labels,
            "scales": scales,
            "units": "dimensionless",
        },
        "summary": {
            "parameter_count": n,
            "numerical_rank": rank,
            "nullity": n - rank,
            "weak_mode_count": int(np.count_nonzero(weak & positive)),
            "condition_number": float(values[-1] / values[0]) if rank == n else np.inf,
            "positive_subspace_condition_number": float(values[-1] / values[positive][0])
            if rank
            else np.inf,
            "rcond": rcond,
            "zero_tolerance": tolerance,
            "weak_ratio": float(weak_ratio),
            "null_projection_tolerance": numerical_relative,
            "pair_collinearity_threshold": 0.95,
            "status": "all_numerically_null"
            if not rank
            else "rank_deficient"
            if rank < n
            else "full_rank",
        },
        "matrix": matrix,
        "eigenvalues": values,
        "eigenvectors_columns": vectors,
        "identifiable_subspace_inverse": inverse,
        "parameters": parameters,
        "pairs": pair_rows,
        "modes": modes,
        "limitations": [
            "Radii use q.T H q <= 1 and are not confidence intervals or standard errors.",
            "Weak classification is relative to the largest eigenvalue and the recorded weak_ratio.",
            "Numerical rank depends on finite differences, histories, scales and rcond.",
            "Degenerate eigenvectors are not unique; interpret their subspace participation.",
            "Calibration bounds and nonlinear/global identifiability are not imposed or established.",
        ],
    }


def select_eigenmodes(values: ArrayLike, min_modes: int = 2) -> dict[str, Any]:
    """Select a prefix of a descending positive-semidefinite spectrum.

    Values within ``64*n*eps*max(abs(values))`` of zero are numerical nulls;
    more negative values are an error. Only gaps between numerical-positive
    eigenvalues are eligible. A gap after zero-based index i retains i+1
    modes. The minimum-count heuristic excludes earlier gaps, but never adds
    null modes. Largest log gaps win; ties (within 64*n*eps in log space)
    select the earliest eligible gap. Flat spectra retain every positive mode.
    All-null spectra retain none and have an explicit diagnostic status.
    This is a numerical convention, not an identifiability theorem.

    Args:
        values: Descending finite eigenvalues as a one-dimensional array.
        min_modes: Positive minimum mode count limited by numerical rank.

    Returns:
        Selection record with the cleaned spectrum, indices, gaps and status.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Eigenvalues must be a nonempty finite vector")
    if not isinstance(min_modes, (int, np.integer)) or min_modes < 1:
        raise ValueError("min_modes must be a positive integer")
    if np.any(np.diff(values) > 0):
        raise ValueError("Eigenvalues must be in descending order")
    relative_tolerance = 64 * len(values) * np.finfo(float).eps
    zero_tolerance = relative_tolerance * float(np.max(np.abs(values)))
    if np.any(values < -zero_tolerance):
        raise ValueError("Significant negative eigenvalues in sensitivity matrix")
    cleaned = np.where(values > zero_tolerance, values, 0.0)
    positive_count = int(np.count_nonzero(cleaned))
    gaps = (
        np.log(cleaned[: positive_count - 1]) - np.log(cleaned[1:positive_count])
        if positive_count > 1
        else np.empty(0)
    )
    eligible = np.arange(min_modes - 1, max(0, positive_count - 1), dtype=int)
    modes = positive_count
    split = None
    if len(eligible):
        largest = float(np.max(gaps[eligible]))
        if largest > relative_tolerance:
            split = int(eligible[np.flatnonzero(gaps[eligible] >= largest - relative_tolerance)[0]])
            modes = split + 1
    return {
        "algorithm": "verified-positive-log-gap-v1",
        "eigenvalues": cleaned,
        "selected_indices": list(range(modes)),
        "selected_count": modes,
        "gap_after_index": split,
        "eligible_gap_indices": eligible.tolist(),
        "positive_log_gaps": gaps,
        "positive_count": positive_count,
        "minimum_modes_heuristic": int(min_modes),
        "minimum_limited_by_positive_rank": positive_count < min_modes,
        "zero_tolerance": zero_tolerance,
        "tie_log_tolerance": relative_tolerance,
        "status": "all_numerically_null" if positive_count == 0 else "ok",
    }


def strain_weights(simulation: Simulator) -> NDArray[np.float64]:
    """Trapezoidal point weights without bridging separate loading ramps."""
    mask = simulation.error_mask
    strain = simulation.e11[mask]
    ramps = simulation.H.df_slimmer["r"].to_numpy()[: len(mask)][mask]
    return path_weights(strain, ramps)


def _normalized_gram(
    simulations: Sequence[Simulator], jacobians: Sequence[np.ndarray], phi: float
) -> np.ndarray:
    """Accumulate normalized response curvature in the Jacobians' coordinates."""
    if not np.isfinite(phi) or phi <= 0:
        raise ValueError(
            "The Hessian of the root error is undefined at an exact fit or invalid score"
        )
    if not simulations or jacobians is None or len(jacobians) != len(simulations):
        raise ValueError("Sensitivity metrics require one stress Jacobian per history")
    n = jacobians[0].shape[1]
    matrix = np.zeros((n, n))
    for simulation, jacobian in zip(simulations, jacobians):
        mask = simulation.error_mask
        weights = strain_weights(simulation) * simulation.point_weights[mask]
        reference_energy = np.dot(weights, simulation.s11_exp[mask] ** 2)
        if not np.isfinite(reference_energy) or reference_energy <= 0:
            raise ValueError("Integral metrics require a nonzero measured stress path")
        # Weight the rows directly to avoid an n_points by n_points array.
        matrix += jacobian.T @ (weights[:, None] * jacobian) / reference_energy
    matrix /= len(simulations) * phi
    if not np.isfinite(matrix).all():
        raise ValueError("Sensitivity matrix contains nonfinite values")
    return matrix


class OptimizerMetrics:
    """Compare a fitted material to a baseline on the same sampled histories.

    Args:
        args: Evaluation options with model, baseline suffix, difference
            step and scaling settings. The model key `mknb` can specify a
            component count. For a family name alone (`mkg`), the coefficient
            vectors determine the count. Reduced metrics skip baseline solves.
        Hobjs: Ordered sampled material histories.
        params: Complete physical parameter mapping, or None to load a preset.
        param_toggles: Matching active switches when supplying parameters.
        param_bounds: Matching physical bounds for parameter scaling.
        init_jacs: Compute stress Jacobians immediately when true.

    Attributes:
        sims: Current simulations in history order.
        jacs_h: One stress Jacobian per history when requested.
        derivative_records: Represented differences for reproducibility.

    Raises:
        ValueError: The material, switches, bounds or baseline are incompatible.
        RuntimeError: A history cannot be completed for a sensitivity calculation.
    """

    def __init__(
        self,
        args: Namespace,
        Hobjs: Sequence[History],
        params: dict[str, Any] | None = None,
        param_toggles: dict[str, Any] | None = None,
        param_bounds: dict[str, Any] | None = None,
        *,
        init_jacs: bool = True,
    ) -> None:
        """Simulate the selected fit and, when requested, its reference on identical grids."""
        self.args = args
        self.Hobjs = Hobjs
        supplied = (
            params is not None,
            param_toggles is not None,
            param_bounds is not None,
        )
        if any(supplied) and not all(supplied):
            raise ValueError("Supply parameters, switches and bounds together")
        if params is None:
            settings = get_paramdict(args, calibration=True, arrays=True)
            params, param_toggles, param_bounds = (
                settings["parameters"],
                settings["switches"],
                settings[f"boundaries{getattr(args, 'bsfx', '')}"],
            )
        # Check the requested component count for both presets and supplied
        # fits. Programmatic callers may specify only the model family.
        self.model_type = (
            type(mat.make_material(args.mknb, params))
            if getattr(args, "mknb", None) is not None
            else mat.resolve_model(args.mkg)
        )
        self.params = params
        self.param_toggles, self.param_bounds = fixed_nu_controls(
            params, param_toggles, param_bounds
        )
        self.space = ParameterSpace(
            params, param_toggles, param_bounds, args.feature_range, stable_reference=True
        )
        base_args = copy(args)
        base_args.param_suffix = args.base_suffix
        try:
            self.params_base = get_paramdict(base_args, calibration=True, arrays=True)["parameters"]
        except KeyError as error:
            raise ValueError(f"Metrics require baseline parameters{args.base_suffix}") from error
        self.x = self.space.initial[self.space.mask]
        self.x_base = self.space.flatten(self.params_base)[self.space.mask]
        self.x_scaled = self.space.scale(self.x)
        self.x_base_scaled = self.space.scale(self.x_base)
        self.keys_v = self.space.variable_labels
        self.derivative_records = []
        self.sims = [self._simulate(params, history) for history in Hobjs]
        same_baseline = np.array_equal(self.space.initial, self.space.flatten(self.params_base))
        # Reduced metrics compare parameters only; baseline simulations are unnecessary.
        self.sims_base = (
            None
            if args.metrics3
            else self.sims
            if same_baseline
            else [self._simulate(self.params_base, history) for history in Hobjs]
        )
        central = getattr(args, "central_diff", False)
        self.jacs_h = self.jacobians_of_sig_pred_wrt_u(central_diff=central) if init_jacs else None
        self.jacs_h_base = (
            (
                self.jacs_h
                if same_baseline
                else self.jacobians_of_sig_pred_wrt_u(base=True, central_diff=central)
            )
            if init_jacs and self.sims_base is not None
            else None
        )
        self.hessian = None

    def _simulate(self, parameters: dict[str, Any], history: History) -> Simulator:
        simulation = Simulator(
            self.model_type(parameters), history, self.args, silent=True, autoex=True
        )
        if not getattr(simulation, "simulated", True):
            raise RuntimeError(
                f"Stress sensitivity simulation failed: {getattr(history, 'key', '?')}"
                f" ({getattr(simulation, 'failure_reason', 'unspecified failure')})"
            )
        if (
            not np.any(simulation.error_mask)
            or not np.isfinite(simulation.s11[simulation.error_mask]).all()
        ):
            raise ValueError("Stress sensitivity requires finite scored predictions")
        return simulation

    def _stress_column(
        self,
        simulation: Simulator,
        physical: np.ndarray,
        position: int,
        factor: float,
        central: bool,
    ) -> tuple[np.ndarray, float, float]:
        """Differentiate one component while holding the scoring grid fixed.

        The signed denominator reflects the actual representable change in
        physical coordinates, converted back using the coordinate slope.
        Sensitivity probes are independent of the bounds used in calibration.
        """
        mask = simulation.error_mask
        label = self.space.labels[position]
        original = physical[position]

        def probe(step: float) -> tuple[np.ndarray, float]:
            values = physical.copy()
            values[position] += step / factor
            actual = (values[position] - original) * factor
            if not np.isfinite(actual) or actual == 0:
                raise ValueError(f"eps does not give a representable parameter step: {label}")
            response = self._simulate(self.space.restore(values), simulation.H)
            if not np.array_equal(response.error_mask, mask):
                raise ValueError(
                    "Stress sensitivity is undefined when perturbations change the error mask"
                )
            if not np.array_equal(response.e11, simulation.e11):
                raise ValueError(
                    "Stress sensitivity is undefined when perturbations change the strain grid"
                )
            return response.s11[mask], actual

        plus, high = probe(self.args.eps)
        minus, low = probe(-self.args.eps) if central else (simulation.s11[mask], 0.0)
        difference = high - low
        if not np.isfinite(difference):
            raise ValueError(f"Nonfinite finite-difference interval for {label}")
        derivative = (plus - minus) / difference
        if not np.isfinite(derivative).all():
            raise ValueError(f"Nonfinite stress derivative for {label}")
        return derivative, low, high

    def jacobians_of_sig_pred_wrt_u(
        self, base: bool = False, central_diff: bool = False
    ) -> list[np.ndarray]:
        """Differentiate masked stress predictions in optimizer coordinates.

        Args:
            base: Use the reference parameters and histories when true.
            central_diff: Use paired steps instead of a forward step. These
                diagnostic probes can cross optimization bounds.

        Returns:
            A list of arrays with shape (n_scored, n_active), containing
            stress derivatives per optimizer unit for each history.

        Raises:
            ValueError: A step is unrepresentable, changes the scoring mask
                or strain grid, or requires unavailable baseline simulations.
            RuntimeError: A simulation does not complete.
        """
        simulations = self.sims_base if base else self.sims
        if simulations is None:
            raise ValueError("Baseline simulations are unavailable in reduced metrics mode")
        parameters = self.params_base if base else self.params
        x = self.x_base_scaled if base else self.x_scaled
        eps = self.args.eps
        if not np.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and positive")
        physical = self.space.flatten(parameters)
        positions = np.flatnonzero(self.space.mask)
        jacobians = []
        for simulation in simulations:
            jacobian = np.empty((np.count_nonzero(simulation.error_mask), len(x)))
            for i, position in enumerate(positions):
                jacobian[:, i], low, high = self._stress_column(
                    simulation, physical, position, self.space.factor[i], central_diff
                )
                self.derivative_records.append(
                    {
                        "history": getattr(simulation.H, "key", str(len(jacobians))),
                        "base": bool(base),
                        "parameter": str(self.keys_v[i]),
                        "scheme": "central" if central_diff else "forward",
                        "minus": float(x[i] + low),
                        "plus": float(x[i] + high),
                        "denominator": float(high - low),
                    }
                )
            jacobians.append(jacobian)
        return jacobians

    def phi(self, base: bool = False) -> float:
        """Return the root mean square history error at the current or baseline point."""
        return f_objective(self.sims_base if base else self.sims)

    def phi_hessian(self, base: bool = False) -> np.ndarray:
        """Objective-normalized Gauss-Newton approximation, not an exact Hessian.

        H = sum_h(J_h.T W_h J_h / measured_energy_h)/(n_histories*phi).
        W uses ramp-aware strain quadrature times observation weights. Terms
        from constitutive second derivatives and the outer square root are
        omitted. At phi=0 or zero measured energy this matrix is undefined.
        """
        simulations = self.sims_base if base else self.sims
        jacobians = self.jacs_h_base if base else self.jacs_h
        return _normalized_gram(simulations, jacobians, self.phi(base))

    def relative_parameter_distance(self) -> np.floating:
        """Symmetric, unit-invariant relative distance; zero/zero contributes zero.

        Normalize each component by max(abs(current), abs(reference)). Divide
        before subtracting to avoid overflow for large opposite-sign values.
        """
        scale = np.maximum(np.abs(self.x), np.abs(self.x_base))
        current = np.divide(self.x, scale, out=np.zeros_like(self.x), where=scale != 0)
        reference = np.divide(self.x_base, scale, out=np.zeros_like(self.x_base), where=scale != 0)
        return np.linalg.norm(current - reference)

    def curvature_distance(self, base_hessian: bool = True) -> np.floating:
        """Measure the parameter difference in the normalized curvature metric."""
        distance = self.x_scaled - self.x_base_scaled
        quadratic = distance @ self.phi_hessian(base=base_hessian) @ distance
        if not np.isfinite(quadratic):
            raise ValueError("Nonfinite parameter distance in the curvature metric")
        return np.sqrt(max(0.0, quadratic))

    def relative_stress_distance(self) -> np.floating | None:
        """Compare stress curves using ramp lengths and baseline response energy.

        Returns:
            Dimensionless RMS distance or None if scoring grids differ.
            This comparison uses path lengths without observation weights.
        """
        if self.sims_base is None:
            raise ValueError("Baseline simulations are unavailable in reduced metrics mode")
        terms = []
        for current, baseline in zip(self.sims, self.sims_base):
            if not (
                np.array_equal(current.e11, baseline.e11)
                and np.array_equal(current.error_mask, baseline.error_mask)
            ):
                warnings.warn(
                    "Baseline and current stress grids differ; response distance is unavailable",
                    stacklevel=2,
                )
                return None
            mask = current.error_mask
            weights = strain_weights(baseline)
            reference = np.dot(weights, baseline.s11[mask] ** 2)
            if not np.isfinite(reference) or reference <= 0:
                raise ValueError("Response distance requires a nonzero baseline stress path")
            terms.append(np.dot(weights, (current.s11[mask] - baseline.s11[mask]) ** 2) / reference)
        return np.sqrt(np.mean(terms))

    def linearized_rms_stress_change(self) -> np.floating:
        """Return linearized unweighted RMS response distance in stress units."""
        if not self.jacs_h or any(not len(jac) for jac in self.jacs_h):
            raise ValueError("Fisher distance requires a nonempty Jacobian for each history")
        distance = self.x_scaled - self.x_base_scaled
        fisher = sum(jac.T @ jac / len(jac) for jac in self.jacs_h) / len(self.jacs_h)
        quadratic = distance @ fisher @ distance
        if not np.isfinite(quadratic):
            raise ValueError("Nonfinite parameter distance in the Fisher metric")
        return np.sqrt(max(0.0, quadratic))

    @overload
    def stiff_mode_distance(self, return_m_stiff: Literal[False] = False) -> tuple[float, bool]: ...

    @overload
    def stiff_mode_distance(
        self, return_m_stiff: Literal[True]
    ) -> tuple[float, bool, int, bool]: ...

    def stiff_mode_distance(
        self, return_m_stiff: bool = False
    ) -> tuple[float, bool] | tuple[float, bool, int, bool]:
        """Parameter distance projected onto modes above the largest spectral gap."""
        self.hessian = self.phi_hessian()
        values, vectors = np.linalg.eigh(self.hessian)
        raw_values, vectors = values[::-1], vectors[:, ::-1]
        values = np.maximum(raw_values, 0)
        count = len(values)
        corrected = False
        verified = getattr(self.args, "eigen_selection", "legacy") == "verified"
        if verified:
            selection = select_eigenmodes(raw_values, getattr(self.args, "eigen_min_modes", 2))
            values = selection["eigenvalues"]
            modes = selection["selected_count"]
            unrestrained = select_eigenmodes(raw_values, 1)
            corrected = modes != unrestrained["selected_count"]
        elif count < 3:
            modes = count
        else:
            floor = max(values[0] * np.finfo(float).eps, np.finfo(float).tiny)
            gaps = np.diff(-np.log(np.maximum(values, floor)))
            split = int(np.argmax(gaps))
            # Preserve the established minimum of two stiff modes, but the gap
            # after index i retains i + 1 eigenvectors (indices are zero-based).
            corrected = split == 0
            if corrected:
                split = int(np.argmax(gaps[1:])) + 1
            modes = split + 1
        if not verified:
            selection = {
                "algorithm": "legacy-minimum-two-gap",
                "selected_count": modes,
                "selected_indices": list(range(modes)),
                "status": "legacy_unverified",
                "minimum_modes_heuristic": 2,
            }
        distance = self.x_scaled - self.x_base_scaled
        value = np.sqrt(np.sum(values[:modes] * (vectors[:, :modes].T @ distance) ** 2))
        self.spectral = {
            "matrix": self.hessian.copy(),
            "eigenvalues_raw": raw_values,
            "eigenvalues": values,
            "eigenvectors_columns": vectors,
            "selection": selection,
            "delta_coordinates": distance,
            "stiff_mode_distance": float(value),
            "full_quadratic_form": float(distance @ self.hessian @ distance),
            "warning_threshold_exceeded": bool(value > STIFF_MODE_WARNING_THRESHOLD),
        }
        if self.args.plot_eigenvalues:
            from j2rin.visualization.metrics import plot_eigenvalues

            plot_eigenvalues(self.args, values, modes)
        result = (value, value > STIFF_MODE_WARNING_THRESHOLD)
        return (*result, modes, corrected) if return_m_stiff else result

    def spectral_record(self, include_responses: bool = True) -> dict[str, Any]:
        """Full-precision, self-contained arrays for independent recomputation.

        Numeric arrays are returned as NumPy values; the evaluator converts
        them to JSON lists without display rounding. Null/nonfinite handling
        is explicit in its writer. Eigenvectors are columns in label order.
        """
        if not hasattr(self, "spectral"):
            raise ValueError("Compute the spectral metric before requesting its record")
        settings = {
            key: getattr(self.args, key, None)
            for key in (
                "dsd",
                "eps",
                "central_diff",
                "bounded_diff",
                "fixed_protocol",
                "no_sample",
                "ignore_weights",
                "ignore_exclusions",
                "omit_elastic_from_error",
                "feature_range",
                "eigen_selection",
                "eigen_min_modes",
                "mknb",
                "mkg",
                "solver_rtol",
                "solver_atol",
                "solver_max_iter",
                "solver_step_max",
                "j_iter_tol",
                "k_iter_tol",
                "surf_tol",
                "j_iter_max",
                "k_iter_max",
                "integration_substeps",
                "protocol_id",
                "reference_id",
            )
        }
        settings["bounded_diff"] = False  # Legacy flag never constrains metrics perturbations.
        settings.update(cutback_settings(self.args))
        record = {
            "schema": "j2rin-spectral-v2",
            "status": self.spectral["selection"]["status"],
            "group": self.args.param_suffix.lstrip("."),
            "reference_suffix": self.args.base_suffix,
            "matrix_definition": "sum_h(J_h.T W_h J_h / measured_energy_h)/(n_histories*phi)",
            "matrix_kind": "objective-normalized Gauss-Newton approximation; not exact Hessian",
            "matrix_evaluation_point": "group parameters",
            "matrix_history_scope": [
                getattr(history, "key", str(i)) for i, history in enumerate(self.Hobjs)
            ],
            "coordinates": {
                "kind": "physical" if self.args.feature_range is None else "bounds_affine",
                "units": "physical parameter units"
                if self.args.feature_range is None
                else "dimensionless",
                "labels": self.keys_v,
                "equation": "u = factor * theta + offset",
                "factor": self.space.factor,
                "offset": self.space.offset,
                "physical_bounds": self.space.bounds,
                "coordinate_bounds": self.space.scaled_bounds,
                "point_physical": self.x,
                "point": self.x_scaled,
                "reference_physical": self.x_base,
                "reference": self.x_base_scaled,
            },
            "parameters": self.params,
            "reference_parameters": self.params_base,
            "parameter_switches": self.param_toggles,
            "parameter_bounds": self.param_bounds,
            "physical_parameter_units": getattr(
                self.args, "parameter_units", "see protocol manifest"
            ),
            "all_parameter_labels": self.space.labels,
            "active_mask": self.space.mask,
            "settings": settings,
            "derivatives": self.derivative_records,
            "phi": self.phi(),
            "relative_parameter_distance": self.relative_parameter_distance(),
            "parameter_distance_normalization": "symmetric-max-v1",
            "parameter_distance_zero_rule": "Two zero values contribute zero. A single zero gives a unit absolute difference.",
            **self.spectral,
        }
        for key, simulations in (
            ("cutback_diagnostics", self.sims),
            ("reference_cutback_diagnostics", self.sims_base),
        ):
            diagnostics = [
                {
                    "key": getattr(simulation.H, "key", "?"),
                    "diagnostics": simulation.cutback_diagnostics,
                }
                for simulation in (simulations if simulations is not None else [])
                if hasattr(simulation, "cutback_diagnostics")
            ]
            if diagnostics:
                record[key] = diagnostics
        if include_responses:
            record["histories"] = []
            for simulation, jacobian in zip(self.sims, self.jacs_h):
                mask = simulation.error_mask
                weights = strain_weights(simulation) * simulation.point_weights[mask]
                record["histories"].append(
                    {
                        "key": getattr(simulation.H, "key", "?"),
                        "strain": simulation.e11,
                        "predicted": simulation.s11,
                        "measured": simulation.s11_exp,
                        "mask": mask,
                        "ramps": simulation.H.df_slimmer["r"].to_numpy()[: len(mask)],
                        "point_weights": simulation.point_weights,
                        "quadrature_weights_masked": weights,
                        "measured_energy": float(np.dot(weights, simulation.s11_exp[mask] ** 2)),
                        "jacobian_masked": jacobian,
                        "error": float(simulation.error),
                        **(
                            {"cutback_diagnostics": simulation.cutback_diagnostics}
                            if hasattr(simulation, "cutback_diagnostics")
                            else {}
                        ),
                    }
                )
        if hasattr(self, "identifiability"):
            record["identifiability"] = self.identifiability
        return record

    def _all_parameter_diagnostic_matrix(self, scales: np.ndarray) -> np.ndarray:
        """Reuse active derivatives and differentiate switch-off components in q units."""
        if self.jacs_h is None:
            raise ValueError("All-parameter diagnostics require stress Jacobians")
        if not self.sims or len(self.jacs_h) != len(self.sims):
            raise ValueError("All-parameter diagnostics require one Jacobian per history")
        eps = self.args.eps
        if not np.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and positive")
        central = getattr(self.args, "central_diff", False)
        physical = self.space.flatten(self.params)
        jacobians = []
        for simulation, active_jacobian in zip(self.sims, self.jacs_h):
            mask = simulation.error_mask
            if active_jacobian.shape != (np.count_nonzero(mask), int(self.space.mask.sum())):
                raise ValueError(
                    "Stress Jacobian shape differs from scored points or fitted parameters"
                )
            jacobian = np.empty((np.count_nonzero(mask), len(scales)))
            jacobian[:, self.space.mask] = active_jacobian * (
                self.space.factor * scales[self.space.mask]
            )
            for position in np.flatnonzero(~self.space.mask):
                label = str(self.space.labels[position])
                jacobian[:, position], minus_step, plus_step = self._stress_column(
                    simulation, physical, position, 1 / scales[position], central
                )
                denominator = plus_step - minus_step
                self.derivative_records.append(
                    {
                        "history": getattr(simulation.H, "key", "?"),
                        "base": False,
                        "parameter": label,
                        "scheme": "central" if central else "forward",
                        "coordinate_kind": "diagnostic_dimensionless",
                        "physical_scale": float(scales[position]),
                        "minus": float(minus_step),
                        "plus": float(plus_step),
                        "denominator": float(denominator),
                        "calibrated": False,
                    }
                )
            jacobians.append(jacobian)
        return _normalized_gram(self.sims, jacobians, self.phi())

    def identifiability_diagnostics(
        self,
        hessian: np.ndarray | None = None,
        *,
        parameter_scales: Mapping[str, float] | ArrayLike | None = None,
        include_fixed: bool = True,
        rcond: float | None = None,
        weak_ratio: float = 1e-6,
    ) -> dict[str, Any]:
        """Report every parameter, all pairs and all local response modes.

        Default scales are max(abs(current), abs(reference)); a zero/zero
        component uses its finite bound width, otherwise one physical unit.
        Positive explicit scales may be a label-keyed dict or ordered vector.
        q = delta(theta)/scale, H_q = diag(factor*scale) H_u diag(factor*scale).

        With no supplied Hessian, switch-off parameters receive additional
        stress derivatives by default. ``include_fixed=False`` limits the
        analysis to fitted components. A supplied Hessian always describes
        the fitted components in optimizer coordinates; other components
        are labelled not_assessed, never assigned fictitious sensitivities.
        The result contains full-precision arrays and record lists.
        """
        supplied = hessian is not None
        hessian = self.hessian if not supplied else hessian
        if hessian is None:
            raise ValueError("Compute the Hessian before requesting sloppy mode diagnostics")
        space = getattr(self, "space", None)
        if space is None:
            labels = np.asarray(self.keys_v)
            current = np.asarray(getattr(self, "x", np.ones(len(labels))))
            reference = np.asarray(getattr(self, "x_base", current))
            calibrated = np.ones(len(labels), dtype=bool)
            bounds = np.tile([-np.inf, np.inf], (len(labels), 1))
        else:
            labels = space.labels
            current = space.flatten(self.params) if hasattr(self, "params") else space.initial
            reference = space.flatten(self.params_base) if hasattr(self, "params_base") else current
            calibrated = space.mask
            bounds = (
                np.concatenate(
                    [
                        np.asarray(self.param_bounds[key], dtype=float).reshape(-1, 2)
                        for key in space.parameters
                    ]
                )
                if hasattr(self, "param_bounds")
                else np.tile([-np.inf, np.inf], (len(labels), 1))
            )
            bounds[:, 0] = np.where(np.isnan(bounds[:, 0]), -np.inf, bounds[:, 0])
            bounds[:, 1] = np.where(np.isnan(bounds[:, 1]), np.inf, bounds[:, 1])
        assess_all = include_fixed and not supplied
        assessed = np.ones(len(labels), bool) if assess_all else calibrated.copy()
        selected_labels = labels[assessed]
        scales = np.maximum(np.abs(current[assessed]), np.abs(reference[assessed]))
        sources = np.full(len(scales), "current_or_reference_magnitude", dtype=object)
        for i in np.flatnonzero(scales == 0):
            lower, upper = bounds[assessed][i]
            width = upper - lower
            if np.isfinite(width) and width > 0:
                scales[i], sources[i] = width, "finite_bound_width_at_zero"
            else:
                scales[i], sources[i] = 1.0, "one_physical_unit_at_zero"
        if parameter_scales is not None:
            if isinstance(parameter_scales, dict):
                if set(parameter_scales) != set(selected_labels):
                    raise ValueError(
                        "Parameter-scale keys must match the assessed parameter labels"
                    )
                scales = np.array(
                    [parameter_scales[label] for label in selected_labels], dtype=float
                )
            else:
                scales = np.asarray(parameter_scales, dtype=float)
            sources[:] = "explicit"
        if scales.shape != (len(selected_labels),) or not np.all(
            np.isfinite(scales) & (scales > 0)
        ):
            raise ValueError("Parameter scales must be finite, positive and match the labels")
        if assess_all and not calibrated.all():
            matrix = self._all_parameter_diagnostic_matrix(scales)
        else:
            factors = (
                space.factor
                if space is not None and self.args.feature_range is not None
                else np.ones(len(selected_labels))
            ) * scales
            hessian = np.asarray(hessian, dtype=float)
            if hessian.shape != (len(selected_labels), len(selected_labels)):
                raise ValueError("Hessian shape must match the fitted parameter labels")
            matrix = factors[:, None] * hessian * factors[None, :]
        report = identifiability_report(
            matrix, selected_labels, scales, rcond=rcond, weak_ratio=weak_ratio
        )
        report["coordinates"]["scale_sources"] = sources.tolist()
        report["coordinates"]["point_physical"] = current[assessed]
        report["coordinates"]["reference_physical"] = reference[assessed]
        report["matrix_definition"] = (
            "sum_h(J_q_h.T W_h J_q_h / measured_energy_h)/(n_histories*phi)"
        )
        report["matrix_kind"] = "objective-normalized Gauss-Newton approximation; not exact Hessian"
        report["parameter_scope"] = "all_material_parameters" if assess_all else "fitted_parameters"
        report["matrix_source"] = (
            "supplied_fitted_parameter_matrix"
            if supplied
            else "stress_jacobians_including_fixed_parameters"
            if assess_all and not calibrated.all()
            else "cached_fitted_parameter_matrix"
        )
        report["phi"] = float(self.phi()) if hasattr(self, "sims") else None
        report["settings"] = {
            key: getattr(self.args, key, None)
            for key in (
                "eps",
                "central_diff",
                "feature_range",
                "dsd",
                "cutback",
                "fixed_protocol",
                "no_sample",
                "ignore_weights",
                "ignore_exclusions",
                "omit_elastic_from_error",
            )
        }
        by_label = {row["parameter"]: row for row in report["parameters"]}
        scale_sources = dict(zip(map(str, selected_labels), sources))
        rows = []
        for i, label in enumerate(labels):
            row = by_label.get(str(label), {"parameter": str(label), "status": "not_assessed"})
            lower, upper = bounds[i]
            bound_tolerance = (
                64
                * np.finfo(float).eps
                * max(
                    1.0,
                    abs(current[i]),
                    abs(lower) if np.isfinite(lower) else 0,
                    abs(upper) if np.isfinite(upper) else 0,
                )
            )
            bound_status = (
                "outside_lower"
                if current[i] < lower - bound_tolerance
                else "outside_upper"
                if current[i] > upper + bound_tolerance
                else "at_lower"
                if np.isfinite(lower) and abs(current[i] - lower) <= bound_tolerance
                else "at_upper"
                if np.isfinite(upper) and abs(current[i] - upper) <= bound_tolerance
                else "unbounded"
                if not np.isfinite([lower, upper]).any()
                else "interior"
            )
            row.update(
                {
                    "value": float(current[i]),
                    "reference_value": float(reference[i]),
                    "scale_source": scale_sources.get(str(label), "not_assessed"),
                    "calibrated": bool(calibrated[i]),
                    "assessed": bool(assessed[i]),
                    "lower_bound": float(lower),
                    "upper_bound": float(upper),
                    "bound_status": bound_status,
                }
            )
            rows.append(row)
        report["parameters"] = rows
        report["summary"]["unassessed_parameter_count"] = int(np.count_nonzero(~assessed))
        report["history_scope"] = [
            getattr(h, "key", str(i)) for i, h in enumerate(getattr(self, "Hobjs", []))
        ]
        report["derivatives"] = (
            self.derivative_records.copy() if hasattr(self, "derivative_records") else []
        )
        self.identifiability = report
        return report

    def sloppy_mode_diagnostics(
        self, hessian: np.ndarray | None = None, **options: Any
    ) -> pd.DataFrame:
        """Return all modes, least sensitive first; cache the full identifiability report.

        ``self.identifiability`` contains individual parameters, every pair,
        the dimensionless matrix, scales, rank and interpretation metadata.
        Keyword options are those of :meth:`identifiability_diagnostics`.
        """
        report = self.identifiability_diagnostics(hessian, **options)
        return pd.DataFrame(report["modes"])
