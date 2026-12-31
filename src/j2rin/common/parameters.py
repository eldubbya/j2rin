"""Load material parameters, defaults, and saved calibration results."""

import ast
import json
import math
import re
import tokenize
from argparse import Namespace
from copy import deepcopy
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np

from j2rin.calibration.parameters import fixed_nu_controls
from j2rin.common.mappings import (
    JSON_SUFFIXES,
    ParameterLookupError,
    load_json_object,
    require_jsonc,
    unique_mapping,
    validate_fit_settings_path,
)
from j2rin.model.mat import DEFAULT_NU, MODEL_ALIAS_MAP, numeric_parameter

# External parameter and checkpoint files
JSON_SUFFIX = ".json"
PYTHON_SUFFIX = ".py"
CHECKPOINT_JSON = "parameters.json"
CHECKPOINT_TEXT = "parameters.txt"


def _validated_metadata(metadata: object) -> dict[str, Any]:
    """Check provenance fields and return a detached, finite JSON-compatible copy."""
    if not isinstance(metadata, dict):
        raise ValueError("Parameter _meta must be a JSON object")
    for field, expected in (
        ("note", str),
        ("source", dict),
        ("calibration", dict),
        ("history", list),
    ):
        if field in metadata and not isinstance(metadata[field], expected):
            raise ValueError(f"Parameter _meta.{field} must be a {expected.__name__}")
    if "history" in metadata and any(not isinstance(item, dict) for item in metadata["history"]):
        raise ValueError("Parameter _meta.history must contain objects")

    def check_keys(value: object) -> None:
        if isinstance(value, dict):
            if any(not isinstance(key, str) for key in value):
                raise ValueError("Parameter _meta object keys must be strings")
            for item in value.values():
                check_keys(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                check_keys(item)

    try:
        check_keys(metadata)
        # Reject unsupported objects and non-finite values, including nested ones.
        json.dumps(metadata, allow_nan=False)
    except (TypeError, ValueError, OverflowError, RecursionError) as error:
        raise ValueError(
            f"Parameter _meta must contain finite JSON-compatible values: {error}"
        ) from error
    return deepcopy(metadata)


def split_parameter_metadata(parameters: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Copy a parameter set and separate its reserved ``_meta`` object.

    Args:
        parameters: Dictionary of physical parameters with optional metadata.

    Returns:
        Independent parameter and metadata dictionaries. The latter is empty
        when no metadata was supplied.

    Raises:
        ValueError: The metadata contains unsupported or nonfinite values.
    """
    if not isinstance(parameters, dict):
        raise ValueError("Parameters must be a dictionary")
    numeric = {name: deepcopy(value) for name, value in parameters.items() if name != "_meta"}
    metadata = _validated_metadata(parameters.get("_meta", {}))
    return numeric, metadata


def parameter_record(
    parameters: dict[str, Any], metadata: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Build a JSON-compatible record without rounding numerical parameters.

    Omitted metadata preserves an embedded ``_meta`` object; explicit metadata
    replaces it. Numerical values and metadata are independent of the inputs.
    """
    parameters, embedded = split_parameter_metadata(parameters)
    metadata = embedded if metadata is None else _validated_metadata(metadata)
    record = {}
    for name, value in parameters.items():
        record[name] = numeric_parameter(name, value).tolist()
        try:
            json.dumps(record[name], allow_nan=False)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(
                f"Parameter {name!r} cannot be represented as a JSON number"
            ) from error
    if metadata:
        # JSON round-tripping converts accepted tuples to JSON arrays and retains
        # all metadata fields, while ensuring the returned record is independent.
        record["_meta"] = json.loads(json.dumps(metadata, allow_nan=False))
    return record


def _literal_parameters(path: Path) -> dict:
    """Read a legacy dictionary or a single literal assignment without executing code."""
    message = (
        f"Expected a dictionary literal or a single 'master = {{...}}' assignment in {path}. "
        "Convert computed settings to JSONC before loading."
    )
    try:
        body = ast.parse(path.read_text(encoding="utf-8-sig")).body
        match body:
            case (
                [ast.Expr(value=ast.Dict() as node)]
                | [ast.Assign(targets=[ast.Name(id="master")], value=ast.Dict() as node)]
                | [ast.AnnAssign(target=ast.Name(id="master"), value=ast.Dict() as node)]
            ):
                # literal_eval uses ordinary dictionary construction, which
                # would silently keep only the last repeated coefficient.
                for mapping in ast.walk(node):
                    if isinstance(mapping, ast.Dict):
                        unique_mapping((ast.literal_eval(k), None) for k in mapping.keys)
                return ast.literal_eval(node)
            case _:
                raise ValueError("Unsupported Python statement")
    except (ValueError, SyntaxError, TypeError) as error:
        raise ValueError(f"{message} {error}") from error


def _model_entry(models: dict[str, Any], model: str, path: Path) -> dict[str, Any]:
    """Allow either the CLI alias or the expanded model key, never both."""
    if not isinstance(models, dict):
        raise ValueError(f"Expected a mapping of material models in {path}")
    # A legacy bank may also contain opaque study labels. Match only names
    # for the requested model, without parsing other entries as model keys.
    count = re.search(r"\d+", model)
    names = [model]
    for alias, template in MODEL_ALIAS_MAP.items():
        if "{nb}" in template:
            if count and template.format(nb=count[0]) == model:
                names.append(alias + count[0])
        elif template == model:
            names.append(alias)
    keys = [key for key in names if key in models]
    if len(keys) > 1:
        raise ValueError(f"Conflicting names for {model} in {path}: {keys}")
    if not keys:
        return {}
    record = models[keys[0]]
    if not isinstance(record, dict):
        raise ValueError(f"Expected a model dictionary for {model} in {path}")
    return record


def _catalog_entries(path: Path, args: Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """Select just this dataset's preset and its model-wide calibration defaults."""
    path = Path(path)
    require_jsonc(path, "--materials")
    catalog = load_json_object(path)
    sections = {"master", "calibration_defaults"}
    if not catalog or catalog.keys() - sections:
        raise ValueError(f"{path}: expected 'master' and/or 'calibration_defaults' objects")
    master = catalog.get("master", {})
    if not isinstance(master, dict):
        raise ValueError(f"{path}: expected an object for master")
    preset = _model_entry(master.get(args.data_folder, {}), args.mknb, path)
    defaults = _model_entry(catalog.get("calibration_defaults", {}), args.mknb, path)
    return preset, defaults


def _external_parameters(path: Path, args: Namespace) -> dict[str, Any]:
    """Select the named record from a direct parameter bank or nested master mapping."""
    path = Path(path)
    if path.suffix.lower() in JSON_SUFFIXES:
        data = load_json_object(path)
    elif path.suffix.lower() == PYTHON_SUFFIX:
        data = _literal_parameters(path)
    else:
        raise ValueError(f"Unsupported parameter file: {path}")
    data = data.get("master", data)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a master dictionary in {path}")
    if args.data_folder in data:
        dataset = data[args.data_folder]
        data = _model_entry(dataset, args.mknb, path)
        if not data:
            raise ValueError(
                f"Missing model dictionary for {args.data_folder}/{args.mknb} in {path}"
            )
    key = f"parameters{args.param_suffix}"
    if key not in data:
        raise ParameterLookupError(
            f"{path} does not contain {key!r} for {args.data_folder}/{args.mknb}"
        )
    return data[key]


def _fit_settings(
    path: Path | None,
    settings: dict[str, Any],
    parameters: dict[str, Any],
    bounds_key: str,
    *,
    catalog: bool = False,
) -> dict[str, Any]:
    """Validate selected entries and normalize legacy catalog switches for JSON replay."""
    for key in ("switches", bounds_key):
        table = settings.get(key)
        if not isinstance(table, dict):
            raise ValueError(f"Expected a {key!r} object in {path}")
    if "nu" in settings["switches"] or "nu" in settings[bounds_key]:
        parameters.setdefault("nu", DEFAULT_NU)
    switches, bounds = fixed_nu_controls(parameters, settings["switches"], settings[bounds_key])
    for key, table in (("switches", switches), (bounds_key, bounds)):
        if table.keys() != parameters.keys():
            missing = sorted(parameters.keys() - table.keys())
            extra = sorted(table.keys() - parameters.keys())
            raise ValueError(f"Invalid {key} in {path}: missing {missing}, unexpected {extra}")
    for name, value in parameters.items():
        shape = np.shape(value)
        switch = np.asarray(switches[name], dtype=object)
        limit = np.asarray(bounds[name], dtype=object)
        if switch.shape != shape or not all(
            isinstance(x, bool) or (catalog and type(x) in (int, float) and x in (0, 1))
            for x in switch.flat
        ):
            raise ValueError(f"Expected one boolean per coefficient in switches.{name} in {path}")
        switches[name] = switch.astype(bool).tolist()
        if name == "nu" and switches[name]:
            raise ValueError(f"Poisson's ratio 'nu' is fixed. Set switches.nu to false in {path}")
        try:
            valid_limits = limit.shape == (*shape, 2) and all(
                x is None or (type(x) in (int, float) and math.isfinite(x)) for x in limit.flat
            )
        except OverflowError:
            valid_limits = False
        if not valid_limits:
            raise ValueError(
                f"Expected a [lower, upper] pair of finite numbers or null per coefficient "
                f"in {bounds_key}.{name} in {path}"
            )
    return {"switches": switches, bounds_key: bounds}


def get_paramdict(
    args: Namespace, calibration: bool = False, arrays: bool = True, silent: bool = False
) -> dict[str, Any]:
    """Load one parameter set with optional calibration controls.

    Args:
        args: Namespace with dataset (``data_folder``), resolved model (``mknb``)
            and ``param_suffix``. Supply ``param_file`` or ``param_dict_from_paramtxt``
            to replace the ``materials`` catalog preset. A ``fit_settings`` path replaces
            switches and bounds when calibration controls are requested.
        calibration: Include switches and physical bounds for all parameters.
            A supplied ``nu`` defaults to a false switch and equal bounds.
        arrays: Convert vectors to independent float arrays in coefficient order.
        silent: Accepted for compatibility. Loading never prints progress.

    Returns:
        Dictionary with ``parameters``, optional ``metadata``, and, for calibration,
        ``switches`` and ``boundaries<bsfx>``. Values are independent of the input.

    Raises:
        KeyError: No parameter set matches the selection.
        ValueError: Values, provenance, or controls are malformed.
    """
    alternate = getattr(args, "param_dict_from_paramtxt", None)
    file = getattr(args, "param_file", None)
    fit_settings = getattr(args, "fit_settings", None)
    catalog = getattr(args, "materials", None)
    if file is not None and alternate is not None:
        raise ValueError("Choose either a parameter file or a saved calibration")
    preset, defaults = {}, {}
    if catalog and ((file is None and alternate is None) or (calibration and fit_settings is None)):
        preset, defaults = _catalog_entries(catalog, args)
    key = f"parameters{args.param_suffix}"
    if file is not None:
        parameters = _external_parameters(file, args)
    elif alternate is not None:
        parameters = alternate.get(key, alternate)
    else:
        if key not in preset:
            raise ParameterLookupError(
                f"No {key!r} for {args.data_folder}/{args.mknb}. "
                "Supply --param_file, a materials catalog or a saved fit."
            )
        parameters = preset[key]
    parameters, metadata = split_parameter_metadata(parameters)
    source_model = metadata.get("calibration", {}).get("mknb")
    if file is None and alternate is None and source_model and source_model != args.mknb:
        raise ValueError(
            f"Catalog {key!r} for {args.data_folder}/{args.mknb} records a fit for "
            f"{source_model}. Supply a compatible --param_file."
        )
    if not parameters:
        raise ValueError(f"Empty {key!r} for {args.data_folder}/{args.mknb}")
    declared_count = re.match(r"NLK([0-9]+)", args.mknb)
    for name, value in parameters.items():
        numeric = numeric_parameter(name, value)
        if declared_count and name in {"C", "go"} and numeric.size != int(declared_count[1]):
            raise ValueError(
                f"{args.mknb} requires {declared_count[1]} backstress components, "
                f"but {key}.{name} has {numeric.size}"
            )
        if arrays and numeric.ndim == 1:
            parameters[name] = numeric.astype(float, copy=False)
    result = {"parameters": parameters}
    if metadata:
        result["metadata"] = metadata
    if calibration:
        bounds_key = f"boundaries{getattr(args, 'bsfx', '')}"
        if fit_settings is not None:
            path = Path(fit_settings)
            validate_fit_settings_path(path)
            result.update(_fit_settings(path, load_json_object(path), parameters, bounds_key))
            return result
        if not defaults and not preset:
            raise ValueError(
                f"No fit settings for {args.data_folder}/{args.mknb}. "
                f"Supply --fit-settings with switches and {bounds_key}."
            )
        selected = {}
        for name in ("switches", bounds_key):
            fallback = defaults.get("boundaries" if name == bounds_key else name, {})
            overrides = preset.get(name, {})
            if not isinstance(fallback, dict) or not isinstance(overrides, dict):
                raise ValueError(f"{catalog}: expected an object for {name}")
            merged = {**fallback, **overrides}
            missing = parameters.keys() - merged.keys() - {"nu"}
            if missing:
                raise ValueError(
                    f"Missing {name} for parameters: {', '.join(sorted(missing))}. "
                    "Supply --fit-settings or complete the materials catalog."
                )
            selected[name] = {
                key: value for key, value in merged.items() if key in parameters or key == "nu"
            }
        result.update(_fit_settings(catalog, selected, parameters, bounds_key, catalog=True))
    return result


def saved_parameter_path(folder: str | Path) -> Path:
    """Prefer the current JSON checkpoint; retain text-only archive support."""
    path = Path(folder) / CHECKPOINT_JSON
    return path if path.is_file() else Path(folder) / CHECKPOINT_TEXT


def param_dict_from_parameters_dot_txt(folder: str | Path) -> dict[str, Any]:
    """Load the latest JSON checkpoint, falling back to legacy text-only runs."""
    path = saved_parameter_path(folder)
    if path.suffix == JSON_SUFFIX:
        data = load_json_object(path)
        if "parameters" not in data:
            raise ValueError(f"Missing 'parameters' object in {path}")
        return parameter_record(data["parameters"])

    text = path.read_text(encoding="utf-8-sig")
    starts = list(re.finditer(r"(?m)^\s*(?:[\'\"]parameters[\'\"]\s*:\s*)?\{", text))
    last_complete = None
    consumed_until = 0
    for match in starts:
        start = match.end() - 1
        if start < consumed_until:
            continue
        fragment = text[start:]
        lines = fragment.splitlines(keepends=True)
        depth = 0
        try:
            for token in tokenize.generate_tokens(StringIO(fragment).readline):
                if token.type != tokenize.OP:
                    continue
                if token.string == "{":
                    depth += 1
                elif token.string == "}":
                    depth -= 1
                    if depth == 0:
                        row, col = token.end
                        literal = "".join(lines[: row - 1]) + lines[row - 1][:col]
                        consumed_until = start + len(literal)
                        dictionary = ast.literal_eval(literal)
                        if isinstance(dictionary, dict) and dictionary:
                            last_complete = dictionary
                        break
        except (tokenize.TokenError, SyntaxError, ValueError):
            if depth:
                # A truncated outer record may contain complete nested metadata
                # dictionaries; these are not later parameter records.
                break
            continue
    if last_complete is not None:
        return last_complete
    raise ValueError(f"No complete parameter dictionary in {path}")
