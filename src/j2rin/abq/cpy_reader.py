"""Load component datasets, their experimental histories and Abaqus response curves."""

from __future__ import annotations

import re
from argparse import Namespace
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from j2rin.common.mappings import load_json_object, require_jsonc
from j2rin.common.reader import read_curve_csv

if TYPE_CHECKING:
    import pandas as pd

CURVE_SUFFIX = "_force_displ.csv"
HISTORY_SUFFIXES = (".zip", ".csv")
PATH_FIELDS = ("template_dir", "exp_dir")
REQUIRED_TEXT = (*PATH_FIELDS, "xlbl", "ylbl", "glob_pattern", "abaqus_set")
IDENTIFIER = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")


def validate_identifier(name: str) -> str:
    """Check a component identifier before using it in a job or file name.

    Windows may launch Abaqus through a batch file even for an argument
    vector. Restrict identifiers at the boundary rather than quoting user text.
    """
    if (
        not isinstance(name, str)
        or not IDENTIFIER.fullmatch(name)
        or name.endswith(".")
        or re.fullmatch(r"CON|PRN|AUX|NUL|(?:COM|LPT)[1-9]", name.split(".")[0], re.I)
    ):
        raise ValueError(
            f"Invalid Abaqus identifier {name!r}. Use letters, digits, underscores, "
            "hyphens or dots, starting with a letter, digit or underscore. "
            "Avoid trailing dots and reserved Windows device names."
        )
    return name


def read_component_settings(data_folder: str, path: str | Path | None) -> dict:
    """Load and validate one component dataset.

    Args:
        data_folder: Exact top-level dataset key in the settings mapping.
        path: JSONC component settings. Relative paths use the file's parent.

    Returns:
        A fresh mapping with absolute experiment and template paths. The
        optional ``{mknb}`` template placeholder is retained for model selection.

    Raises:
        ValueError: The input, selected dataset or required fields are invalid.
        OSError: The configuration file cannot be read.
    """
    if path is None:
        raise ValueError(
            f"Supply --component-settings or configure project components for {data_folder!r}."
        )
    config = Path(path).expanduser().resolve()
    require_jsonc(config, "--component-settings")
    datasets = load_json_object(config)
    if not isinstance(datasets.get(data_folder), dict):
        raise ValueError(f"No component settings configured for {data_folder!r} in {config}")
    settings = datasets[data_folder]
    for key in REQUIRED_TEXT:
        if not isinstance(settings.get(key), str) or not settings[key].strip():
            raise ValueError(f"{config}: {data_folder}.{key} must be a nonempty string")
    if len({settings["xlbl"], settings["ylbl"], "r"}) != 3:
        raise ValueError(f"{config}: xlbl, ylbl and the ramp column r must be distinct")
    if re.search(r"[{}]", settings["template_dir"].replace("{mknb}", "")):
        raise ValueError(f"{config}: template_dir only supports the {{mknb}} placeholder")
    for key in PATH_FIELDS:
        settings[key] = str(config.parent / Path(settings[key]).expanduser())
    for key in ("excludes", "excludes_nested"):
        values = settings.setdefault(key, [])
        if not isinstance(values, list) or not all(isinstance(v, str) and v for v in values):
            raise ValueError(f"{config}: {data_folder}.{key} must be a list of nonempty strings")
    settings.setdefault("read_existing_odbs", False)
    for key in ("symmetry", "axisymmetric", "read_existing_odbs"):
        if not isinstance(settings.get(key), bool):
            raise ValueError(f"{config}: {data_folder}.{key} must be true or false")
    workers = settings.get("job_queue_limit")
    if type(workers) is not int or workers < 1:
        raise ValueError(f"{config}: {data_folder}.job_queue_limit must be a positive integer")
    if not isinstance(settings.get("job_file_suffix"), str):
        raise ValueError(f"{config}: {data_folder}.job_file_suffix must be a string")
    try:
        validate_identifier("job" + settings["job_file_suffix"])
        validate_identifier(settings["abaqus_set"])
    except ValueError as error:
        raise ValueError(f"{config}: {data_folder}: {error}") from error
    return settings


def validate_curve(frame: pd.DataFrame, *, label: str | Path, experimental: bool) -> None:
    """Require finite curves and contiguous, zero-based experimental ramps.

    The loading template uses the first sample of every new ramp as a
    reversal. Missing or fractional identifiers would change the imposed path.
    """
    required = ("displ", "force", "r") if experimental else ("displ", "force")
    if len(frame) < 2:
        raise ValueError(f"{label} needs at least two samples")
    for column in required:
        if list(frame.columns).count(column) != 1:
            raise ValueError(f"{label} requires exactly one {column!r} column")
        series = frame[column]
        if series.dtype.kind not in "iuf" or not np.isfinite(series.to_numpy()).all():
            raise ValueError(f"{label} column {column!r} must contain finite numeric values")
    if experimental:
        ramps = frame["r"].to_numpy(dtype=float)
        if ramps[0] != 0 or not np.isin(np.diff(ramps), (0, 1)).all():
            raise ValueError(f"{label} ramp IDs must start at zero and increase by one per ramp")
        if np.min(np.unique(ramps, return_counts=True)[1]) < 2:
            raise ValueError(f"{label} needs at least two samples per ramp")


def read_sim_csvs(
    working_names: Sequence[str],
    names: Sequence[str],
    settings: Mapping[str, Any],
    directory: Path = Path("."),
) -> dict[str, pd.DataFrame]:
    """Load extracted nodal curves and apply the configured specimen symmetry.

    Args:
        working_names: Job stems including the configured suffix.
        names: Corresponding specimen names in the same order.
        settings: Boolean ``symmetry`` and ``axisymmetric`` settings.
        directory: Folder holding the extracted CSV files.

    Returns:
        A mapping of specimen names to DataFrames containing ``displ`` and
        ``force`` in model units. Symmetry doubles displacement and, for
        non-axisymmetric models, multiplies force by four.
    """
    frames = {}
    for working_name, name in zip(working_names, names, strict=True):
        path = Path(directory) / f"{validate_identifier(working_name)}{CURVE_SUFFIX}"
        if name in frames:
            raise ValueError(f"Duplicate component specimen {name!r}")
        frame = read_curve_csv(path)
        displacement = [column for column in frame if column.upper().startswith("U")]
        force = [column for column in frame if column.upper().startswith("RF")]
        if len(displacement) != 1 or len(force) != 1:
            raise ValueError(f"Expected one displacement and one reaction-force column in {path}")
        frame = frame.rename(columns={displacement[0]: "displ", force[0]: "force"})
        validate_curve(frame, label=path, experimental=False)
        if settings["symmetry"]:
            frame["displ"] = frame["displ"].astype(float) * 2
            if not settings["axisymmetric"]:
                frame["force"] = frame["force"].astype(float) * 4
            validate_curve(frame, label=path, experimental=False)
        frames[name] = frame
    return frames


def read_exp_csvs(settings: Mapping[str, Any], args: Namespace) -> dict[str, pd.DataFrame]:
    """Read measured force-displacement histories without resampling them.

    Args:
        settings: Dataset mapping from ``read_component_settings``. CSV files can be
            plain or ZIP-compressed with one member.
        args: Options whose ``nested`` flag selects the exclusion list.

    Returns:
        Specimen names mapped to DataFrames in acquisition order. The columns
        ``displ`` and ``force`` retain the input units, and ``r`` labels ramps.

    Raises:
        FileNotFoundError: No matching histories remain after exclusions.
        ValueError: A history has invalid columns, ramps or duplicate names.
    """
    directory = Path(settings["exp_dir"]).resolve()
    exclusions = settings["excludes_nested" if getattr(args, "nested", False) else "excludes"]
    frames = {}
    seen = set()
    for path in sorted(directory.glob(settings["glob_pattern"])):
        if not path.is_file() or any(exclusion in path.stem for exclusion in exclusions):
            continue
        name = path.name
        for suffix in HISTORY_SUFFIXES:
            name = name.removesuffix(suffix)
        validate_identifier(name)
        if name.casefold() in seen:
            raise ValueError(f"Duplicate component specimen {name!r} in {directory}")
        seen.add(name.casefold())
        frame = read_curve_csv(path)
        # Processed histories may already use the canonical column names.
        for key, canonical in (("xlbl", "displ"), ("ylbl", "force")):
            if settings[key] not in frame.columns and canonical not in frame.columns:
                raise ValueError(f"{path} requires column {settings[key]!r} or {canonical!r}")
        frame = frame.rename(columns={settings["xlbl"]: "displ", settings["ylbl"]: "force"})
        validate_curve(frame, label=path, experimental=True)
        frames[name] = frame
    if not frames:
        raise FileNotFoundError(f"No experimental component histories found in {directory}")
    return frames


def select_specimens(
    experiments: dict[str, pd.DataFrame],
    include: Sequence[str] | None = (),
    omit: Sequence[str] | None = (),
) -> dict[str, pd.DataFrame]:
    """Select exact, eligible component specimen names for calibration or replay.

    Args:
        experiments: Mapping from name to curve after applying specimen exclusions.
        include: Optional names in the desired reporting order.
        omit: Optional names to drop. Use only without include.

    Returns:
        A nonempty mapping sharing the original curve frames.

    Raises:
        ValueError: A name is missing, repeated, or the selection is empty or ambiguous.
    """
    if include and omit:
        raise ValueError("Specify either -hk or -hko for component histories")
    requested = include or omit or ()
    if len(requested) != len(set(requested)):
        raise ValueError("Component history keys must be distinct")
    missing = set(requested) - experiments.keys()
    if missing:
        raise ValueError(f"Unknown component histories: {', '.join(sorted(missing))}")
    names = include or [name for name in experiments if name not in requested]
    if not names:
        raise ValueError("No component histories selected")
    return {name: experiments[name] for name in names}
