"""Explicit conversion between material parameters and optimizer coordinates."""

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from j2rin.model.mat import DEFAULT_NU, numeric_parameter


def fixed_nu_controls(
    parameters: dict[str, Any], switches: dict[str, Any], bounds: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Supply omitted controls for the material's fixed Poisson's ratio.

    Explicit controls take precedence so invalid entries still reach validation.
    Keep legacy records without ``nu`` in their original coordinate space.
    """
    if "nu" not in parameters:
        return switches, bounds
    nu = float(numeric_parameter("nu", parameters["nu"]))
    switches, bounds = dict(switches), dict(bounds)
    switches.setdefault("nu", False)
    bounds.setdefault("nu", [nu, nu])
    return switches, bounds


class ParameterSpace:
    """Map ordered material parameters to an optimizer vector.

    Args:
        parameters: Initial physical scalars or one-dimensional arrays.
            Insertion order determines the full vector and label order.
        switches: Matching booleans or binary indicators. True selects a
            fitted component and false holds it constant. Poisson's ratio
            ``nu`` is fixed and its switch and bounds may be omitted.
        bounds: Matching lower and upper pairs for each scalar component.
            None denotes an open end. Fixed components may have equal bounds.
        feature_range: Optional pair of increasing coordinates for the
            finite reference interval. None preserves physical units.
        stable_reference: Use a magnitude-based reference for metrics at a
            one-sided bound within eight floating-point spacings.

    Attributes:
        initial: Independent vector of all physical parameter components.
        mask: Boolean mask selecting variables in the full parameter vector.
        x0: Active initial values in optimizer coordinates.
        scaled_bounds: Array of shape (n_active, 2), retaining open bounds.
        factor: Slope of the map from physical to optimizer coordinates.
        offset: Intercept of the map.
    """

    def __init__(
        self,
        parameters: dict[str, Any],
        switches: dict[str, Any],
        bounds: dict[str, Any],
        feature_range: Sequence[float] | None = None,
        *,
        stable_reference: bool = False,
    ) -> None:
        """Index scalar and vector coefficients in insertion order and fix the scaling map."""
        switches, bounds = fixed_nu_controls(parameters, switches, bounds)
        if set(parameters) != set(switches) or set(parameters) != set(bounds):
            raise ValueError("Parameters, switches and bounds must have the same keys")
        self.parameters = {
            key: np.asarray(value, dtype=float).copy() for key, value in parameters.items()
        }
        self.slices = {}
        labels, masks, limits = [], [], []
        offset = 0
        for key, value in self.parameters.items():
            if value.ndim > 1 or not value.size:
                raise ValueError(f"Parameter {key!r} must be a scalar or nonempty vector")
            switch = np.asarray(switches[key])
            if switch.dtype.kind not in "buif" or not np.all((switch == 0) | (switch == 1)):
                raise ValueError(f"Switches for {key!r} must be booleans or 0/1 indicators")
            limit = np.asarray(bounds[key], dtype=float)
            if switch.shape != value.shape or limit.shape != value.shape + (2,):
                raise ValueError(f"Inconsistent parameter, switch or bounds shape for {key}")
            if key == "nu" and switch.item():
                raise ValueError("Poisson's ratio 'nu' is fixed. Set switches.nu to false.")
            size = value.size
            self.slices[key] = slice(offset, offset + size)
            offset += size
            labels.extend([key] if value.ndim == 0 else [f"{key}_{i + 1}" for i in range(size)])
            masks.extend(switch.ravel())
            limits.extend(limit.reshape(-1, 2))
        self.mask = np.asarray(masks, dtype=bool)
        if not self.mask.any():
            raise ValueError("At least one parameter must be selected for calibration")
        if len(set(labels)) != len(labels):
            raise ValueError("Parameter names must produce unique component labels")
        self.labels = np.asarray(labels)
        self.variable_labels = self.labels[self.mask]
        self.initial = self.flatten(self.parameters)
        if not np.all(np.isfinite(self.initial)):
            raise ValueError("Initial parameters must be finite")
        self.bounds = np.asarray(limits, dtype=float)[self.mask]
        self.bounds[:, 0] = np.where(np.isnan(self.bounds[:, 0]), -np.inf, self.bounds[:, 0])
        self.bounds[:, 1] = np.where(np.isnan(self.bounds[:, 1]), np.inf, self.bounds[:, 1])
        if np.any(self.bounds[:, 0] >= self.bounds[:, 1]):
            raise ValueError(
                "Variable bounds must have positive width; fix constants with switches"
            )
        self.offset = np.zeros(self.mask.sum())
        self.factor = np.ones(self.mask.sum())
        # Metrics may request stable reference widths at near-bound endpoints;
        # calibration retains its existing coordinate construction.
        # Reference intervals define units, not admissible optimizer bounds.
        # For an open side, put the initial value at the reference midpoint.
        # If it starts on the finite bound, use its magnitude (or one at zero).
        self.reference_bounds = self.bounds.copy()
        for i, (value, (lower, upper)) in enumerate(zip(self.initial[self.mask], self.bounds)):
            if np.isfinite(lower) and np.isfinite(upper):
                continue
            fallback = abs(value) or 1.0
            if np.isfinite(lower):
                half_width = abs(value - lower) or fallback
                if stable_reference and half_width <= 8 * np.spacing(
                    max(1.0, abs(value), abs(lower))
                ):
                    half_width = fallback
                self.reference_bounds[i] = lower, lower + 2 * half_width
            elif np.isfinite(upper):
                half_width = abs(upper - value) or fallback
                if stable_reference and half_width <= 8 * np.spacing(
                    max(1.0, abs(value), abs(upper))
                ):
                    half_width = fallback
                self.reference_bounds[i] = upper - 2 * half_width, upper
            else:
                self.reference_bounds[i] = value - fallback, value + fallback
        if feature_range is not None:
            low, high = feature_range
            if not np.isfinite([low, high]).all() or low >= high:
                raise ValueError("feature_range must contain two finite increasing values")
            widths = np.diff(self.reference_bounds, axis=1).ravel()
            if not np.isfinite(self.reference_bounds).all() or not np.all(
                np.isfinite(widths) & (widths > 0)
            ):
                raise ValueError(
                    "Cannot construct finite scaling reference intervals; use --no_scale"
                )
            with np.errstate(over="ignore", invalid="ignore"):
                self.factor = (high - low) / widths
                self.offset = low - self.reference_bounds[:, 0] * self.factor
            if not np.all(np.isfinite(self.factor) & (self.factor > 0) & np.isfinite(self.offset)):
                raise ValueError("Scaling coefficients are not representable; use --no_scale")
        self.scaled_bounds = self.bounds * self.factor[:, None] + self.offset[:, None]
        self.x0 = self.scale(self.initial[self.mask])

    def flatten(self, parameters: dict[str, Any]) -> NDArray[np.float64]:
        """Copy all physical components into a vector in template order."""
        # A legacy seed or comparison record implicitly used the default ratio.
        if "nu" in self.parameters and "nu" not in parameters:
            parameters = {**parameters, "nu": DEFAULT_NU}
        elif "nu" in parameters and "nu" not in self.parameters:
            if float(numeric_parameter("nu", parameters["nu"])) != DEFAULT_NU:
                raise ValueError(
                    "Specify 'nu' in both parameter sets when using a nondefault ratio"
                )
            parameters = parameters.copy()
            del parameters["nu"]
        if set(parameters) != set(self.parameters):
            raise ValueError("Parameter sets must have the same keys")
        values = []
        for key, template in self.parameters.items():
            value = np.asarray(parameters[key], dtype=float)
            if value.shape != template.shape:
                raise ValueError(f"Inconsistent parameter shape for {key}")
            values.extend(value.ravel())
        return np.asarray(values, dtype=float)

    def _active_vector(self, values: ArrayLike) -> NDArray[np.float64]:
        """Prevent accidental broadcasting across independent variables."""
        vector = np.atleast_1d(np.asarray(values, dtype=float))
        if vector.shape != self.factor.shape:
            raise ValueError(
                f"Expected {self.factor.size} active coordinates as a vector, got shape {vector.shape}"
            )
        if not np.isfinite(vector).all():
            raise ValueError("Active parameter coordinates must be finite")
        return vector

    def scale(self, physical: ArrayLike) -> NDArray[np.float64]:
        """Map an active physical vector to optimizer coordinates without clipping."""
        return self._active_vector(physical) * self.factor + self.offset

    def unscale(self, scaled: ArrayLike) -> NDArray[np.float64]:
        """Map an active optimizer vector back to physical parameter units."""
        return (self._active_vector(scaled) - self.offset) / self.factor

    def unpack(self, scaled: ArrayLike, base: dict[str, Any] | None = None) -> dict[str, Any]:
        """Construct an independent material parameter dictionary.

        Args:
            scaled: Active coordinates in optimizer order.
            base: Optional physical parameter dictionary supplying the fixed
                components. Omit it to use the initial fixed values.

        Returns:
            A new dictionary with the scalar and vector shapes of the template.
        """
        values = self.initial.copy() if base is None else self.flatten(base)
        values[self.mask] = self.unscale(scaled)
        return self.restore(values)

    def restore(self, values: ArrayLike) -> dict[str, Any]:
        """Reconstruct scalar and vector parameters from a full physical vector."""
        values = np.asarray(values, dtype=float)
        if values.shape != self.initial.shape:
            raise ValueError(f"Expected a physical parameter vector of shape {self.initial.shape}")
        return {
            key: float(values[part][0]) if self.parameters[key].ndim == 0 else values[part].copy()
            for key, part in self.slices.items()
        }
