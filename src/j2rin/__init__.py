"""Strain-controlled uniaxial J2 simulation and material calibration."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["simulate"]


def simulate(
    strain: ArrayLike, *, model: str, parameters: Mapping[str, ArrayLike]
) -> NDArray[np.float64]:
    """Predict axial true stress at every prescribed strain, starting from rest.

    Args:
        strain: Finite vector of true axial strains of shape (n,), starting
            at zero. Strains are fractions, positive in tension. The sequence
            is used as given, including reversals and repeated values.
        model: Case-sensitive key such as ``LK``, ``NLK2p`` or ``NLK2p_NLIpq_YP``,
            or an alias such as ``CV2`` or ``YPB2``. The number counts backstress
            components. Expanded keys can infer it from the coefficients.
        parameters: Physical coefficients for this model. Use one consistent
            stress unit for the modulus, yield stress and hardening moduli.
            Poisson's ratio ``nu`` is dimensionless and defaults to 0.3.
            Supply a scalar with ``-1 < nu < 0.5``. Inputs are never modified.

    Returns:
        A new array of shape (n,) containing true stress in the chosen stress
        unit. The transverse stresses are constrained to zero. Local cutbacks
        use the Python solver defaults without resampling the supplied grid.

    Raises:
        ValueError: The strain grid, material name or coefficients are invalid.
        RuntimeError: Integration fails or yields an incomplete or nonfinite state.

    Example:
        >>> parameters = {"E": 28500.0, "nu": 0.3, "syo": 40.0, "C": 1000.0}
        >>> simulate([0, 0.001], model="LK", parameters=parameters).round(2).tolist()
        [0.0, 28.5]
    """
    from .model.cutback import solve
    from .model.mat import make_material

    if not isinstance(parameters, Mapping):
        raise ValueError("Material parameters must be a mapping of coefficient names to values")
    material = make_material(model, dict(parameters))
    result, diagnostics = solve(material, strain, None)
    ok, completed, strains, stress, _, recovery, _, _ = result
    if (
        not ok
        or completed + 1 != diagnostics["driver_grid_points"]
        or not all(np.isfinite(values).all() for values in (strains, stress, recovery))
    ):
        raise RuntimeError(
            f"{model} failed after {completed} increments "
            f"(cutback status: {diagnostics['termination']}). Check strain spacing and coefficients."
        )
    return stress[:, 0].copy()
