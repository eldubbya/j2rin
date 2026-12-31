"""Mapping loaders that reject repeated settings before values are overwritten."""

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import jstyleson

# JSONC is the study format. Generated parameter records use plain JSON.
JSONC_SUFFIX = ".jsonc"
JSON_SUFFIXES = (JSONC_SUFFIX, ".json")
CONFIGURATION_FILE = "configuration.json"


class ParameterLookupError(KeyError):
    """A requested parameter set is absent from the selected source."""


def require_jsonc(path: Path, label: str) -> None:
    """Check study settings filenames without opening unused workflow inputs."""
    if path.suffix.lower() != JSONC_SUFFIX:
        raise ValueError(f"{label} requires a {JSONC_SUFFIX} file. Convert {path} to JSONC.")


def validate_fit_settings_path(path: Path) -> None:
    """Check the filename of study settings or a saved calibration snapshot.

    Args:
        path: Resolved input for ``--fit-settings``.

    Raises:
        ValueError: The filename does not identify a supported fit settings file.
    """
    if path.suffix.lower() != JSONC_SUFFIX and path.name.lower() != CONFIGURATION_FILE:
        raise ValueError(
            f"--fit-settings requires a {JSONC_SUFFIX} file or a saved {CONFIGURATION_FILE}. "
            f"Got {path}"
        )


def unique_mapping(pairs: Iterable[tuple[str, Any]]) -> dict[str, Any]:
    """Build a JSON mapping and report the first duplicate key."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate key {key!r}")
        result[key] = value
    return result


def load_json_object(path: Path) -> dict:
    """Read a JSON/JSONC mapping and preserve the input file in parse errors."""
    return parse_json_object(path.read_bytes(), path)


def parse_json_object(data: bytes, source: str | Path) -> dict:
    """Read a JSONC object from a file or a ZIP member.

    Args:
        data: UTF-8 file contents with an optional byte order mark.
        source: File path or archive and member name for format checks and errors.

    Raises:
        ValueError: The extension, encoding or mapping is invalid, or keys repeat.
    """
    if Path(source).suffix.lower() not in JSON_SUFFIXES:
        raise ValueError(f"Expected a JSONC or JSON file: {source}")
    try:
        result = jstyleson.loads(data.decode("utf-8-sig"), object_pairs_hook=unique_mapping)
    except ValueError as error:
        raise ValueError(f"Invalid JSON in {source}: {error}") from error
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object in {source}")
    return result
