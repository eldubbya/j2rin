"""Compare component curves on the simulated displacement grid, ramp by ramp."""

import warnings
from collections.abc import Mapping
from typing import Literal, overload

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.signal import find_peaks

from j2rin.model.errors import normalized_integral_error, rms_error

from .cpy_reader import validate_curve

# Minimum peak prominence in the displacement units of the specimen data.
REVERSAL_PROMINENCE = 0.001


def interpolate_ramp(experiment: pd.DataFrame, simulation: pd.DataFrame, ramp: int) -> pd.DataFrame:
    """Interpolate measured force at simulated displacements in one ramp.

    Args:
        experiment: Measured displacement, force and ramp index columns.
        simulation: Computed curve with inferred ramp labels.
        ramp: Zero-based integer ramp identifier.

    Returns:
        A DataFrame of simulated displacement, simulated force and observed
        force. Observed force uses the nearest endpoint outside the measured
        displacement interval. The interpolant retains only samples at the
        running displacement extreme in the ramp direction, including ties.
    """
    observed = experiment.loc[experiment["r"].eq(ramp)]
    predicted = simulation.loc[simulation["r"].eq(ramp)]
    if len(observed) < 2:
        raise ValueError(f"Experimental component ramp {ramp} needs at least two samples")
    direction = np.sign(observed["displ"].iloc[-1] - observed["displ"].iloc[0])
    if direction == 0:
        raise ValueError(f"Experimental component ramp {ramp} has equal endpoint displacements")
    # Remove small acquisition reversals without reordering the loading path.
    coordinate = direction * observed["displ"].to_numpy()
    retained = coordinate >= np.maximum.accumulate(coordinate)
    observed = observed.loc[retained]
    force = np.interp(
        direction * predicted["displ"].to_numpy(),
        direction * observed["displ"].to_numpy(),
        observed["force"].to_numpy(),
    )
    return pd.DataFrame(
        {
            "u": predicted["displ"].to_numpy(),
            "f.sim": predicted["force"].to_numpy(),
            "f.exp": force,
        }
    )


def _coverage_bounds(curve: pd.DataFrame) -> NDArray[np.float64]:
    """Find the physical extent of each ramp, including both turning points."""
    groups = curve.groupby("r", sort=False)["displ"].agg(["first", "min", "max"])
    bounds = groups[["min", "max"]].to_numpy(dtype=float, copy=True)
    # A reversal starts the next scoring group but ends the preceding load ramp.
    ends = groups["first"].to_numpy()[1:]
    bounds[:-1, 0] = np.minimum(bounds[:-1, 0], ends)
    bounds[:-1, 1] = np.maximum(bounds[:-1, 1], ends)
    # Abaqus can store U2 in single precision. A difference unresolvable in
    # that field is not evidence of a missing segment. Keep all quadrature
    # data at input precision and avoid saturating extreme coordinate values.
    precision = np.finfo(np.float32)
    normal = (np.abs(bounds) >= precision.tiny) & (np.abs(bounds) <= precision.max)
    bounds[normal] = bounds[normal].astype(np.float32)
    return bounds


def _warn_coverage(
    experiment: pd.DataFrame, simulation: pd.DataFrame, specimen: str | None
) -> tuple[str, ...]:
    """Flag unrepresented measured displacements without changing the quadrature."""
    measured = _coverage_bounds(experiment)
    predicted = _coverage_bounds(simulation)
    issues = []
    if len(predicted) < len(measured):
        issues.append(f"only {len(predicted)} of {len(measured)} measured ramps are represented")
    # Both sequences have contiguous ramp IDs starting at zero.
    measured = measured[: len(predicted)]
    gaps = (predicted[:, 0] > measured[:, 0]) | (predicted[:, 1] < measured[:, 1])
    if gaps.any():
        missing = np.flatnonzero(gaps).tolist()
        issues.append(f"measured displacement range not covered on ramps {missing}")
    if issues:
        label = f"Component {specimen!r}" if specimen else "Component"
        warnings.warn(
            f"{label} score uses the simulated path only ({', '.join(issues)}). "
            "Check completion and reversal alignment before comparing scores.",
            stacklevel=3,
        )
    return tuple(issues)


def aggregate_error(errors: Mapping[str, float]) -> float:
    """Return the component RMS for a complete mapping of normalized scores.

    Args:
        errors: Nonempty mapping from specimen names to force errors.

    Raises:
        ValueError: A specimen or the combined objective has no finite score.
    """
    for name, error in errors.items():
        if not np.isfinite(error):
            raise ValueError(f"Component {name!r} has no finite normalized score")
    objective = rms_error(list(errors.values()))
    if not np.isfinite(objective):
        raise ValueError(
            "Combined component objective overflowed. Check force magnitudes and units."
        )
    return objective


@overload
def main(
    experiment: pd.DataFrame,
    simulation: pd.DataFrame,
    *,
    return_merged_df: Literal[False] = False,
    specimen: str | None = None,
) -> float: ...


@overload
def main(
    experiment: pd.DataFrame,
    simulation: pd.DataFrame,
    *,
    return_merged_df: Literal[True],
    specimen: str | None = None,
) -> tuple[float, pd.DataFrame]: ...


def main(
    experiment: pd.DataFrame,
    simulation: pd.DataFrame,
    *,
    return_merged_df: bool = False,
    specimen: str | None = None,
) -> float | tuple[float, pd.DataFrame]:
    """Compute the normalized integral force error for one specimen.

    Args:
        experiment: Measured ``displ``, ``force`` and ``r`` columns in acquisition order.
        simulation: Simulated ``displ`` and ``force`` in the corresponding units.
            A private copy receives a ramp label at each detected reversal.
        return_merged_df: Also return the aligned force-displacement samples.
            The frame's `attrs["coverage_issues"]` lists any missing ranges.
        specimen: Optional specimen name for diagnostics.

    Warns:
        UserWarning: A measured ramp or part of its displacement range is absent
            from the simulated samples. No missing segment is imputed.

    Returns:
        Dimensionless error, or a pair of error and DataFrame. Zero measured
        energy returns infinity. The integral spans the simulated path.
    """
    validate_curve(experiment, label="Experimental component", experimental=True)
    validate_curve(simulation, label="Component simulation", experimental=False)
    simulation = simulation.copy()
    displacement = simulation["displ"].to_numpy()
    # Prominence rejects solver-scale jitter while retaining loading reversals.
    maxima, _ = find_peaks(displacement, prominence=REVERSAL_PROMINENCE)
    minima, _ = find_peaks(-displacement, prominence=REVERSAL_PROMINENCE)
    reversals = np.sort(np.concatenate((maxima, minima)))
    ramps = np.zeros(len(simulation), dtype=int)
    ramps[reversals] = 1
    simulation["r"] = ramps.cumsum()
    merged = pd.concat(
        [interpolate_ramp(experiment, simulation, ramp) for ramp in pd.unique(simulation["r"])],
        ignore_index=True,
    )
    merged.attrs["coverage_issues"] = _warn_coverage(experiment, simulation, specimen)
    error = normalized_integral_error(merged["u"], merged["f.exp"], merged["f.sim"])
    return (error, merged) if return_merged_df else error
