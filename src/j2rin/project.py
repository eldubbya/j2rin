"""Resolve study paths for a single invocation without changing process state."""

from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path

from j2rin.common.mappings import JSONC_SUFFIX, load_json_object, require_jsonc

# Project layout and allowed settings
PROJECT_FILE = f"j2rin{JSONC_SUFFIX}"
LEGACY_PROJECT_FILE = "j2rin.toml"
DATA_DIRECTORY = "data"
OUTPUT_DIRECTORY = "out"
SECTIONS = {
    "paths": {"data", "results"},
    "configuration": {"materials", "controls", "components"},
}


@dataclass(frozen=True)
class Project:
    """Absolute paths for one study. Absent optional inputs have value None."""

    file: Path | None
    root: Path
    data: Path
    results: Path
    materials: Path | None = None
    controls: Path | None = None
    components: Path | None = None

    def histories(self, dataset: str, directory: Path | None = None) -> Path:
        """Find a dataset or its selected subdirectory in CLI search order."""
        base = self.data / dataset
        if directory is None:
            return base
        if directory.is_absolute():
            return directory
        candidates = (base / directory, self.data / directory, self.root / directory)
        return next((path for path in candidates if path.is_dir()), candidates[0])


def load_project(path: str | Path | None = None, *, disabled: bool = False) -> Project:
    """Read one project description, deferring study inputs to their consumers.

    Args:
        path: Explicit JSONC project file. Otherwise, check only the working
            directory for j2rin.jsonc.
        disabled: Skip discovery and use working-directory defaults.

    Returns:
        Resolved project paths. No directories are created.

    Raises:
        ValueError: Conflicting options, malformed settings or invalid paths.
        OSError: The selected project file cannot be read.
    """
    if disabled and path is not None:
        raise ValueError("Choose either --project or --no-project")
    cwd = Path.cwd()
    file = cwd / PROJECT_FILE if path is None else Path(path).expanduser().resolve()
    if disabled or (path is None and not file.exists()):
        legacy = cwd / LEGACY_PROJECT_FILE
        if not disabled and legacy.is_file():
            raise ValueError(
                f"Found {legacy}. Convert its paths and configuration sections to JSONC "
                f"objects in {PROJECT_FILE}, or use --no-project to skip discovery."
            )
        return Project(None, cwd, cwd / DATA_DIRECTORY, cwd / OUTPUT_DIRECTORY)
    require_jsonc(file, "--project")
    document = load_json_object(file)
    root = file.parent
    for section, values in document.items():
        if section not in SECTIONS:
            raise ValueError(f"{file}: expected 'paths' or 'configuration', got {section!r}")
        if not isinstance(values, dict):
            raise ValueError(f"{file}: {section!r} must be an object of named paths")
        for key, value in values.items():
            if key not in SECTIONS[section]:
                raise ValueError(f"{file}: unknown setting {section}.{key}")
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{file}: {section}.{key} requires a nonempty path string")
            target = (root / Path(value).expanduser()).resolve()
            if section == "configuration":
                require_jsonc(target, f"{file}: {section}.{key}")
            values[key] = target
    paths = document.get("paths", {})
    return Project(
        file,
        root,
        paths.get("data", root / DATA_DIRECTORY),
        paths.get("results", root / OUTPUT_DIRECTORY),
        **document.get("configuration", {}),
    )


def resolve_project_options(args: Namespace) -> Project:
    """Apply the project to a command namespace, retaining explicit file overrides."""
    project = load_project(args.project, disabled=args.no_project)
    args.project = project.file
    for option, default in (
        ("materials", project.materials),
        ("controls", project.controls),
        ("component_settings", project.components),
    ):
        if not hasattr(args, option):
            continue
        if option == "component_settings" and getattr(args, "material", False):
            continue
        value = getattr(args, option)
        if value is None:
            setattr(args, option, default)
        else:
            target = Path(value).expanduser().resolve()
            require_jsonc(target, "--" + option.replace("_", "-"))
            setattr(args, option, target)
    return project
