"""Small I/O helpers shared by command-line workflows."""

import csv
import json
import os
import pprint
import shlex
import subprocess
import sys
import tempfile
import time
from argparse import Namespace
from collections.abc import Mapping, Sequence
from copy import copy, deepcopy
from datetime import datetime
from io import StringIO
from itertools import count
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from j2rin.common.controls import load_controls
from j2rin.common.parameters import parameter_record, split_parameter_metadata
from j2rin.common.reader import History, history_sources
from j2rin.model.mat import saturated_stress

# Checkpoint naming
CHECKPOINT_TEMP_SUFFIX = ".tmp"
CHECKPOINT_CSV_SUFFIX = ".csv"
CHECKPOINT_JSON_SUFFIX = ".json"


def get_histories(args: Namespace, *, silent: bool = False) -> list[History]:
    """Read the requested histories in selection order.

    Args:
        args: Resolved workflow namespace including dataset, model and ``hk``.
        silent: Suppress progress messages while preserving input warnings.

    Returns:
        Independent histories with original-specimen sampling controls applied.

    Raises:
        ValueError: A history is absent or cannot be sampled.
    """
    sources = history_sources(args.data_folder_path, getattr(args, "history_aliases", None))
    reader_args = args
    controls_model = getattr(args, "history_controls_model", None)
    if controls_model is not None:
        reader_args = copy(args)
        reader_args.mknb = controls_model

    missing = set(args.hk) - sources.keys()
    if missing:
        raise ValueError(f"Unknown history keys: {', '.join(sorted(missing))}")
    controls = load_controls(
        getattr(args, "controls", None), args.data_folder, reader_args.mknb, args.extra_ramps
    )
    return [
        History(key, reader_args, i, source=sources[key], controls=controls, silent=silent)
        for i, key in enumerate(args.hk)
    ]


def print2(
    text: str,
    file: str | Path | TextIO | None = None,
    *,
    console: bool = True,
    silent: bool = False,
) -> None:
    """Append text to a path or stream and optionally echo it to the console."""
    if file is not None:
        if hasattr(file, "write"):
            file.write(str(text).rstrip() + "\n")
        else:
            with Path(file).open("a", encoding="utf-8") as stream:
                stream.write(str(text).rstrip() + "\n")
    if console and not silent:
        print(text)


def namespace_to_string(args: Namespace) -> str:
    """Format the resolved options in namespace order for a run log."""
    return "\nArguments:\n" + "\n".join(
        f"    {key:24} = {value}" for key, value in vars(args).items()
    )


def argv_cmd_to_string(argv: Sequence[str] | None = None) -> str:
    """Display the actual invocation, preserving boundaries between arguments.

    Args:
        argv: Program name and exact argument tokens. Defaults to the process
            invocation. This text is for the run log and is never executed.
    """
    tokens = sys.argv if argv is None else list(map(str, argv))
    command = subprocess.list2cmdline(tokens) if os.name == "nt" else shlex.join(tokens)
    return "\nCommand line:\n" + command + "\n"


def generate_timestamp() -> str:
    """Return a local ISO timestamp safe to use as a Windows directory name."""
    return datetime.now().isoformat(sep="_", timespec="microseconds").replace(":", ".")


def parameter_result(
    parameters: dict[str, Any],
    mkg: str | None = None,
    *,
    metadata: dict[str, Any] | None = None,
    error: float | None = None,
    calibration: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an independent, reusable parameter record with calibration provenance.

    Args:
        parameters: Physical scalar or vector parameters, optionally with ``_meta``.
        mkg: Internal material class key for calculating tensile saturation.
        metadata: Optional replacement for the embedded provenance.
        error: Dimensionless objective value for the current fit.
        calibration: Fields identifying the current fit and optimizer outcome.

    Returns:
        JSON-compatible record. A new run moves any prior calibration to history.
        Nonfinite objective or saturation values are stored as null with status.
    """
    values = parameter_record(parameters, metadata)
    numeric, meta = split_parameter_metadata(values)
    current = deepcopy(calibration) if calibration is not None else {}
    if error is not None:
        current["f"] = float(error)
    if mkg is not None:
        stress = saturated_stress(numeric, mkg)
        if stress is not None:
            current["s11_sat"] = float(stress)
    for name in ("f", "s11_sat"):
        value = current.get(name)
        if value is not None:
            current[name] = float(value)
            if not np.isfinite(current[name]):
                current[name] = None
                current[f"{name}_status"] = "nonfinite"
    if current:
        previous = meta.get("calibration")
        same_run = current.get("run_id") is not None and (
            current.get("run_id") == (previous or {}).get("run_id")
        )
        if previous and previous != current and not same_run:
            meta.setdefault("history", []).append(deepcopy(previous))
        meta["calibration"] = current
    return parameter_record(numeric, meta)


def parameter_table_string(
    parameters: dict[str, Any],
    mkg: str | None = None,
    *,
    error: float | None = None,
    calibration: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> str:
    """Format a Python-literal checkpoint with commented provenance and full precision."""
    # Full precision makes saved calibration parameters safe to reuse.
    record = parameter_result(
        parameters, mkg, metadata=metadata, error=error, calibration=calibration
    )
    numeric, meta = split_parameter_metadata(record)
    values = {
        key: tuple(value) if isinstance(value, list) else value for key, value in numeric.items()
    }
    if meta:
        values["_meta"] = meta
    text = "'parameters': " + pprint.pformat(values, sort_dicts=False) + ","
    details = [
        f"{key}={value:.12g}" if isinstance(value, float) else f"{key}={value}"
        for key, value in meta.get("calibration", {}).items()
    ]
    # Keep user-authored newlines inside comments, never executable Python text.
    suffix = "; ".join(details).replace("\r", " ").replace("\n", " ")
    text += ("  # " + suffix if suffix else "") + "\n"
    if meta.get("note"):
        text += "# Source note: " + "\n# ".join(meta["note"].splitlines()) + "\n"
    return text


def parameter_json_string(value: object, level: int = 0) -> str:
    """Indent JSON objects while keeping every array on one line."""
    if not isinstance(value, dict) or not value:
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    indent = "  " * (level + 1)
    entries = [
        indent + json.dumps(key, ensure_ascii=False) + ": " + parameter_json_string(item, level + 1)
        for key, item in value.items()
    ]
    return "{\n" + ",\n".join(entries) + "\n" + "  " * level + "}"


def _replace_parameter_file(temporary: Path, path: Path, *, timeout: float = 10.0) -> None:
    """Keep atomic publication while waiting out Windows reader/scanner locks."""
    deadline = time.monotonic() + timeout
    delay = 0.02
    retries = 0
    while True:
        try:
            temporary.replace(path)
            if retries:
                print(
                    f"Checkpoint replacement recovered after {retries} retries: {path}", flush=True
                )
            return
        except OSError as error:
            remaining = deadline - time.monotonic()
            retryable = isinstance(error, PermissionError) or getattr(error, "winerror", None) in {
                5,
                32,
                33,
            }
            if not retryable or remaining <= 0:
                error.add_note(f"Complete checkpoint retained at {temporary}; destination: {path}")
                raise
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, 1.0)
            retries += 1


def _write_parameter_file(path: Path, payload: str, *, newline: str | None = None) -> None:
    """Stage once, close before replacement, and retain a complete failed publication."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline=newline,
            dir=path.parent,
            prefix=path.name + ".",
            suffix=CHECKPOINT_TEMP_SUFFIX,
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
    except BaseException:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass  # Cleanup must not conceal the original staging failure.
        raise
    _replace_parameter_file(temporary, path)


def write_parameter_csv(path: str | Path, records: Mapping[str, dict[str, Any]]) -> None:
    """Write suffix-indexed parameter rows, keeping vectors in JSON-formatted cells."""
    path = Path(path).with_suffix(CHECKPOINT_CSV_SUFFIX)
    rows = {
        key.removeprefix("parameters.") if key != "parameters" else "": {
            name: json.dumps(value, ensure_ascii=False, allow_nan=False)
            if isinstance(value, (list, dict))
            else value
            for name, value in record.items()
            if name != "_meta"
        }
        for key, record in records.items()
        if key != "_meta"
    }
    columns = list(dict.fromkeys(name for row in rows.values() for name in row))
    stream = StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["", *columns])
    for suffix, row in rows.items():
        writer.writerow([suffix, *(row.get(name, "") for name in columns)])
    _write_parameter_file(path, stream.getvalue(), newline="")


def write_parameter_result(
    path: str | Path,
    parameters: dict[str, Any],
    *,
    metadata: dict[str, Any] | None = None,
    error: float | None = None,
    calibration: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Publish a full-precision JSON checkpoint and a tabular CSV companion.

    Args:
        path: File path in an existing directory. Each export replaces its suffix.
        parameters: Physical coefficients in model input order.
        metadata: Optional replacement metadata for the parameter record.
        error: Optional dimensionless objective value.
        calibration: Optional provenance and optimizer outcome for this fit.

    Returns:
        The metadata saved in the JSON file.

    Raises:
        OSError: A file could not be staged or replaced. Each replacement is
            atomic, but a failed CSV write can leave the JSON file newer.
        ValueError: A coefficient or metadata value cannot be serialized.
    """
    path = Path(path)
    record = parameter_result(parameters, metadata=metadata, error=error, calibration=calibration)
    payload = parameter_json_string({"parameters": record})
    _write_parameter_file(path.with_suffix(CHECKPOINT_JSON_SUFFIX), payload + "\n")
    write_parameter_csv(path, {"parameters": record})
    return record.get("_meta", {})


def uniquify(path: Path) -> Path:
    """Return the first unused numbered path without reserving or creating it."""
    path = Path(path)
    if not path.exists():
        return path
    for index in count(1):
        candidate = path.with_name(f"{path.stem} ({index}){path.suffix}")
        if not candidate.exists():
            return candidate
