"""Shared error metrics for material histories and component curves."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal, Protocol, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray


class _HistoryScore(Protocol):
    @property
    def error(self) -> float: ...


def path_weights(coordinate: np.ndarray, ramps: np.ndarray) -> NDArray[np.float64]:
    """Return nodal trapezoid coefficients for a masked strain path.

    Args:
        coordinate: One-dimensional coordinates in acquisition order.
        ramps: Ramp identifiers aligned with the retained observations.

    Returns:
        An array in coordinate units, before applying observation weights.
        Isolated points receive zero weight. A reversal within a ramp
        contributes the absolute length of each segment.
    """
    weights = np.zeros(len(coordinate))
    for ramp in np.unique(ramps):
        indices = np.flatnonzero(ramps == ramp)
        steps = np.abs(np.diff(coordinate[indices])) / 2
        weights[indices[:-1]] += steps
        weights[indices[1:]] += steps
    return weights


def normalized_integral_error(
    coordinate: ArrayLike,
    observed: ArrayLike,
    predicted: ArrayLike,
    ramps: ArrayLike | None = None,
    weights: ArrayLike | None = None,
) -> float:
    """Return the square root of residual energy divided by measured energy.

    Args:
        coordinate: Strain or displacement vector in acquisition order.
        observed: Measured stress or force at the retained points.
        predicted: Predicted response in the same units as observations.
        ramps: Optional aligned labels. Each ramp has its own absolute path.
        weights: Nonnegative weights on squared responses and residuals.
            The default gives every point unit weight.

    Returns:
        Dimensionless error, or infinity for zero measured energy, empty
        paths, nonfinite inputs, or unrepresentable quadrature results.

    Raises:
        ValueError: Inputs are misaligned or a weight is negative.
    """
    coordinate, observed, predicted = (
        np.asarray(values, dtype=float) for values in (coordinate, observed, predicted)
    )
    weights = np.ones(coordinate.shape) if weights is None else np.asarray(weights, dtype=float)
    ramps = np.zeros(coordinate.shape, dtype=int) if ramps is None else np.asarray(ramps)
    if coordinate.ndim != 1 or any(
        values.shape != coordinate.shape for values in (observed, predicted, ramps, weights)
    ):
        raise ValueError("Integral error requires aligned one-dimensional arrays")
    if np.any(weights < 0):
        raise ValueError("Integral error weights must be nonnegative")
    if not weights.any():
        return np.inf
    if ramps.dtype.kind in "fc" and not np.all(np.isfinite(ramps)):
        return np.inf
    if not all(np.all(np.isfinite(a)) for a in (coordinate, observed, predicted, weights)):
        return np.inf
    # Reject overflow in either integral. A finite numerator divided by an
    # infinite measured energy would otherwise be reported as a perfect fit.
    with np.errstate(over="ignore", invalid="ignore"):
        residual = observed - predicted
        numerator = denominator = 0.0
        for ramp in np.unique(ramps):
            selected = ramps == ramp
            path = np.concatenate(([0.0], np.cumsum(np.abs(np.diff(coordinate[selected])))))
            numerator += np.trapezoid(weights[selected] * residual[selected] ** 2, path)
            denominator += np.trapezoid(weights[selected] * observed[selected] ** 2, path)
        if not np.isfinite(denominator) or denominator <= 0:
            return np.inf
        value = np.sqrt(numerator / denominator)
    return float(value) if np.isfinite(value) else np.inf


def rms_error(terms: ArrayLike) -> float:
    """Combine dimensionless history errors with equal weight.

    Args:
        terms: Nonempty vector of individual normalized errors.

    Returns:
        Root mean square, or infinity if any error or its accumulated square
        is nonfinite. The caller decides how to report an unusable objective.
    """
    values = np.asarray(terms, dtype=float)
    if values.ndim != 1 or not values.size:
        raise ValueError("At least one history is required to calculate an objective")
    if not np.isfinite(values).all():
        return np.inf
    with np.errstate(over="ignore"):
        return float(np.sqrt(np.mean(np.square(values))))


@overload
def f_objective(sims: Iterable[_HistoryScore], return_terms: Literal[False] = False) -> float: ...


@overload
def f_objective(
    sims: Iterable[_HistoryScore], return_terms: Literal[True]
) -> tuple[float, NDArray[np.float64]]: ...


def f_objective(
    sims: Iterable[_HistoryScore], return_terms: bool = False
) -> float | tuple[float, NDArray[np.float64]]:
    """Compute the root mean square of scalar history errors.

    Args:
        sims: Nonempty sequence of simulations with scalar ``error`` values.
        return_terms: If true, also return an error vector in input order.

    Returns:
        Scalar objective or ``(objective, errors)``. Any failed history
        produces an infinite objective.
    """
    terms = np.array(
        [sim.error if getattr(sim, "simulated", True) else np.inf for sim in sims], dtype=float
    )
    value = rms_error(terms)
    return (value, terms) if return_terms else value
