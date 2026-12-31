"""Load and validate the selected dataset's simulation and scoring rules."""

import math
from collections.abc import Collection
from pathlib import Path
from typing import Any

from j2rin.common.mappings import load_json_object, require_jsonc


def _mapping(
    value: object, label: str | Path, keys: Collection[str] | None = None
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    if keys is not None and (unknown := value.keys() - keys):
        raise ValueError(f"{label} has unknown settings: {sorted(unknown)}")
    return value


def _indices(values: object, label: str) -> None:
    if not isinstance(values, list) or any(type(i) is not int or i < 0 for i in values):
        raise ValueError(f"{label} requires a list of nonnegative integer indices")


def load_controls(path: Path | None, dataset: str, model: str, extra_ramps: int = 0) -> dict:
    """Read independent weights, simulation limits and scoring exclusions.

    Args:
        path: JSONC file. None selects unit weights and no exclusions.
        dataset: Exact dataset name.
        model: Expanded model key for control selection. Keys containing q
            select the memory family.
        extra_ramps: Signed offset to apply to nonfixed inclusive ramp limits.

    Returns:
        The selected dataset's rules keyed by original specimen name within
        each section. An unlisted dataset has no special rules.

    Raises:
        ValueError: The selected settings have unknown fields or invalid values.
        OSError: The specified file cannot be read.
    """
    if path is None:
        return {}
    require_jsonc(path, "--controls")
    families = _mapping(load_json_object(path), path, {"memory", "standard"})
    family = "memory" if "q" in model else "standard"
    datasets = _mapping(families.get(family, {}), f"{path}: {family}")
    label = f"{path}: {family}.{dataset}"
    rules = _mapping(datasets.get(dataset, {}), label, {"weights", "exclusions"})
    weights = _mapping(rules.get("weights", {}), f"{label}.weights")
    for name, entry in weights.items():
        where = f"{label}.weights.{name}"
        _mapping(entry, where, {"r", "w"})
        ramps, values = entry.get("r"), entry.get("w")
        _indices(ramps, f"{where}.r")
        if (
            not isinstance(values, list)
            or len(values) != len(ramps)
            or len(set(ramps)) != len(ramps)
        ):
            raise ValueError(f"{where} requires one weight per distinct ramp")
        if any(type(w) not in (int, float) or not math.isfinite(w) or w < 0 for w in values):
            raise ValueError(f"{where}.w requires finite nonnegative weights")
    exclusions = _mapping(rules.get("exclusions", {}), f"{label}.exclusions")
    for name, entry in exclusions.items():
        where = f"{label}.exclusions.{name}"
        _mapping(entry, where, {"sim", "err"})
        limits, errors = entry.get("sim"), entry.get("err")
        if limits is not None:
            _mapping(limits, f"{where}.sim", {"rmax", "Nmax", "fixed_rmax"})
            for key in ("rmax", "Nmax"):
                value = limits.get(key)
                if value is not None and (type(value) is not int or value < 0):
                    raise ValueError(f"{where}.sim.{key} must be a nonnegative integer or null")
            fixed = limits.pop("fixed_rmax", False)
            if not isinstance(fixed, bool):
                raise ValueError(f"{where}.sim.fixed_rmax must be true or false")
            if not fixed and limits.get("rmax") is not None:
                limits["rmax"] += extra_ramps
        if errors is not None:
            _mapping(errors, f"{where}.err", {"r", "N"})
            for key, indices in errors.items():
                if indices is not None:
                    _indices(indices, f"{where}.err.{key}")
    return rules
