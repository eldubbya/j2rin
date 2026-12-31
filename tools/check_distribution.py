"""Check a local build against the package data and source manifest before release."""

import argparse
import shutil
import tarfile
import tomllib
import zipfile
from collections.abc import Collection
from configparser import ConfigParser
from email.parser import BytesParser
from email.utils import formataddr
from pathlib import Path

# Build inputs and generated distribution names
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"
DIST = ROOT / "dist"
MANIFEST = ROOT / "MANIFEST.in"
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
PACKAGE = PROJECT["name"]
RELEASE = f"{PACKAGE}-{PROJECT['version']}"
WHEEL = DIST / f"{RELEASE}-py3-none-any.whl"
SDIST = DIST / f"{RELEASE}.tar.gz"
PYTHON_FILES = "**/*.py"
TYPE_MARKER = f"{PACKAGE}/py.typed"

# Install the modules and their type marker. Study inputs stay local.
WHEEL_METADATA = {
    "METADATA",
    "WHEEL",
    "entry_points.txt",
    "top_level.txt",
    "RECORD",
}
SOURCE_METADATA = {
    "PKG-INFO",
    "SOURCES.txt",
    "dependency_links.txt",
    "entry_points.txt",
    "requires.txt",
    "top_level.txt",
}
PROJECT_FILES = {"README.md", "MANIFEST.in", "pyproject.toml"}
# The Abaqus user subroutine ships with the repository only.
REPOSITORY_FILES = {".gitignore", ".github/workflows/verify.yml", "abaqus/cm2.f90"}
EXCLUDED_DIRECTORIES = {".git", "tests"}
GENERATED_FILES = {"PKG-INFO", "setup.cfg"}


def _check_members(path: Path, names: Collection[str], expected: set[str]) -> None:
    """Reject missing files, extra payloads and duplicate archive entries."""
    actual = set(names)
    if len(actual) != len(names) or actual != expected:
        raise ValueError(
            f"{path.name}: missing {sorted(expected - actual)}, "
            f"unexpected {sorted(actual - expected)}, duplicates {len(names) - len(actual)}"
        )


def _source_files() -> set[str]:
    """Expand the explicit source includes, independently of setuptools discovery."""
    files = PROJECT_FILES.copy()
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        if line.startswith("include "):
            for pattern in line.split()[1:]:
                matched = list(ROOT.glob(pattern))
                if not matched:
                    raise FileNotFoundError(f"No files match {pattern!r} in {MANIFEST}")
                files.update(path.relative_to(ROOT).as_posix() for path in matched)
    return files


def _check_metadata(data: bytes) -> None:
    """Ensure both distributions credit the authors and describe the same release."""
    metadata = BytesParser().parsebytes(data)
    expected = {
        "Name": PROJECT["name"],
        "Version": PROJECT["version"],
        "Author-email": ", ".join(
            formataddr((author["name"], author["email"])) for author in PROJECT["authors"]
        ),
        "Summary": PROJECT["description"],
    }
    for field, value in expected.items():
        if metadata.get(field) != value:
            raise ValueError(f"Incorrect distribution metadata for {field}")
    if set(map(str.strip, metadata.get("Keywords", "").split(","))) != set(PROJECT["keywords"]):
        raise ValueError("Distribution keywords differ from pyproject.toml")
    if set(metadata.get_all("Classifier", [])) != set(PROJECT["classifiers"]):
        raise ValueError("Distribution classifiers differ from pyproject.toml")


def _check_commands(data: bytes) -> None:
    """Catch stale launchers in the generated package metadata."""
    entries = ConfigParser(interpolation=None)
    entries.optionxform = str
    entries.read_string(data.decode("utf-8"))
    if (
        entries.sections() != ["console_scripts"]
        or dict(entries["console_scripts"]) != PROJECT["scripts"]
    ):
        raise ValueError("Installed commands differ from pyproject.toml")


def _export_repository(destination: Path, source_inputs: set[str]) -> None:
    """Copy verified build inputs and repository-only files to a new directory."""
    destination.mkdir(parents=True, exist_ok=False)
    for name in sorted(source_inputs | REPOSITORY_FILES):
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    print(f"Exported repository files to {destination.resolve()}")


def main(github_dir: Path | None = None) -> None:
    """Check the built archives and optionally export a standalone repository tree."""
    package = SOURCE / PACKAGE
    files = {path.relative_to(SOURCE).as_posix() for path in package.glob(PYTHON_FILES)}
    files.add(TYPE_MARKER)
    wheel_files = files | {f"{RELEASE}.dist-info/{name}" for name in WHEEL_METADATA}
    source_inputs = _source_files() | {f"src/{name}" for name in files}
    inputs = source_inputs if github_dir is None else source_inputs | REPOSITORY_FILES
    for name in inputs:
        path = ROOT / name
        if EXCLUDED_DIRECTORIES.intersection(name.casefold().split("/")) or path.resolve() != path:
            raise ValueError(f"Excluded directory or linked input: {name}")
        if not path.is_file():
            raise FileNotFoundError(path)
    private_resources = {
        name
        for name in source_inputs
        if name.startswith("src/") and not name.endswith(".py") and name != f"src/{TYPE_MARKER}"
    }
    if private_resources:
        raise ValueError(f"Unexpected package resources: {sorted(private_resources)}")
    source_files = source_inputs | GENERATED_FILES
    source_files.update(f"src/{PACKAGE}.egg-info/{name}" for name in SOURCE_METADATA)

    with zipfile.ZipFile(WHEEL) as wheel, tarfile.open(SDIST) as source:
        _check_members(WHEEL, wheel.namelist(), wheel_files)
        members = [item for item in source if not item.isdir()]
        if any(not item.isfile() for item in members):
            raise ValueError(f"{SDIST.name} contains a link or special file")
        _check_members(
            SDIST, [item.name for item in members], {f"{RELEASE}/{n}" for n in source_files}
        )
        _check_metadata(wheel.read(f"{RELEASE}.dist-info/METADATA"))
        _check_commands(wheel.read(f"{RELEASE}.dist-info/entry_points.txt"))
        with source.extractfile(f"{RELEASE}/src/{PACKAGE}.egg-info/entry_points.txt") as commands:
            _check_commands(commands.read())
        with source.extractfile(f"{RELEASE}/PKG-INFO") as metadata:
            _check_metadata(metadata.read())
        for name in sorted(source_inputs):
            with source.extractfile(f"{RELEASE}/{name}") as stream:
                if stream.read() != (ROOT / name).read_bytes():
                    raise ValueError(f"{SDIST.name} differs from the checkout for {name}")
        for name in sorted(files):
            if wheel.read(name) != (SOURCE / name).read_bytes():
                raise ValueError(f"{WHEEL.name} differs from the checkout for {name}")
    print(f"Checked {len(wheel_files)} wheel files and {len(source_files)} source files.")
    if github_dir is not None:
        _export_repository(github_dir, source_inputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--github-dir",
        type=Path,
        help="Copy checked sources and repository-only files to a new directory.",
    )
    main(parser.parse_args().github_dir)
