"""Capture resolved calibration inputs before the optimizer starts."""

from __future__ import annotations

import json
from argparse import Namespace
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy

from j2rin import config
from j2rin.common.mappings import CONFIGURATION_FILE
from j2rin.common.parameters import parameter_record
from j2rin.model.mat import saturated_stress

if TYPE_CHECKING:
    from j2rin.common.reader import History


def _history_record(history: History) -> dict[str, Any]:
    """Report actual retained ramps and scoring weights after all CLI overrides."""
    ramps, first = np.unique(history.df_slimmer["r"].to_numpy(), return_index=True)
    # Within a ramp, both the assigned weight and its pre-simulation mask are constant.
    # Elastic points can be omitted later as a function of the trial coefficients.
    limits = {}
    if not history.ignore_exclusions:
        if history.r_max is not None:
            limits["rmax"] = history.r_max
        elif history.N_max is not None:
            limits["Nmax"] = history.N_max
    return {
        "source": history.source[0],
        "archive_member": history.source[1],
        "control_key": history.control_key,
        "controls_model": history.mknb,
        "simulation_limit": limits,
        "simulation_points": len(history.df_slimmer),
        "weights": {"r": ramps.tolist(), "w": history.weight_array[first].tolist()},
        "excluded_ramps": ramps[~history.idxr_error[first]].tolist(),
        "error_exclusions": {} if history.ignore_exclusions else history.no_errors or {},
    }


def _options(args: Namespace, parameters: dict[str, Any]) -> dict[str, Any]:
    """Include runtime defaults that the argument parser deliberately leaves unset."""
    options = {
        "integration_substeps": 1,
        "j_iter_max": config.J_ITER_MAX,
        "j_iter_tol": config.J_ITER_TOL,
        "k_iter_max": config.K_ITER_MAX,
        "k_iter_tol": config.K_ITER_TOL,
        "surf_tol": config.SURF_TOL,
        **vars(args),
    }
    if args.param_file:
        options["param_file"] = Path(args.param_file).resolve()
    if args.method == "lbfgsb":
        for key in ("gtol", "ftol"):
            if not options[f"{key}_explicit"]:
                options[key] = None  # The recorded SciPy version supplies its own defaults.
    if args.nested and 0 in args.ssbounds:
        stress = saturated_stress(parameters, args.mkg)
        options["ssbounds"] = [stress if value == 0 else value for value in args.ssbounds]
        options["score_initial_saturation"] = True
    return options


def _path_string(value: object) -> str:
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported calibration setting of type {type(value).__name__}")


def write_configuration(
    args: Namespace,
    fit: dict[str, Any],
    histories: Sequence[History],
    components: dict[str, Any],
    seeds: Sequence[tuple[str, dict[str, Any]]],
) -> None:
    """Save only selected settings, without embedding the study's other datasets.

    Args:
        args: Parsed CLI options with a newly created run directory.
        fit: Resolved physical coefficients, switches and selected bounds.
        histories: Ordered material histories on the starting simulation grid.
        components: Resolved job settings and selected experiments, or an empty mapping.
        seeds: Additional refinement starts as suffix and parameter-record pairs.
    """
    record = {
        "parameters": parameter_record(fit["parameters"], fit.get("metadata")),
        "switches": fit["switches"],
        "boundaries": fit[f"boundaries{args.bsfx}"],
        "options": _options(args, fit["parameters"]),
        "histories": {history.key: _history_record(history) for history in histories},
        "refinement_seeds": dict(seeds),
        "scipy_version": scipy.__version__,
    }
    if components:
        record["components"] = {k: v for k, v in components.items() if k != "dfd_exp"}
        record["specimens"] = list(components["dfd_exp"])
    data = json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False, default=_path_string)
    with (args.stream_directory / CONFIGURATION_FILE).open("x", encoding="utf-8") as stream:
        stream.write(data + "\n")
