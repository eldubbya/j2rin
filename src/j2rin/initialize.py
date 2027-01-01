"""Create an editable, self-contained example without writing to the installation."""

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

from cyclopts import Parameter

from j2rin.common.command import CommandSpec, command
from j2rin.common.mappings import JSONC_SUFFIX
from j2rin.model.mat import DEFAULT_NU
from j2rin.project import DATA_DIRECTORY, PROJECT_FILE

# Starter project layout
RESULTS_DIRECTORY = "results"
MATERIALS_FILE = f"materials{JSONC_SUFFIX}"
CONTROLS_FILE = f"controls{JSONC_SUFFIX}"
COMPONENTS_FILE = f"components{JSONC_SUFFIX}"
DATASET = "synthetic"
HISTORY = "tension"
HISTORY_FILE = f"{HISTORY}.csv"
EXAMPLE = f"j2rin calibrate material -df {DATASET} -mknb LK -md nm -ns -xtol 1e-10 -ftol 1e-12"

# Ten uniaxial observations from the analytical LK solution, in ksi.
STRAINS = (0, 0.0005, 0.001, 0.0015, 0.002, 0.003, 0.004, 0.006, 0.008, 0.01)
E, YIELD_STRESS, HARDENING = 28500, 40, 1000
STARTING_HARDENING = 600

PROJECT = f'''{{
  // Run from this directory with the following command.
  // {EXAMPLE}
  // Paths are relative to this file. Remove optional entries you do not use.
  "paths": {{
    "data": "{DATA_DIRECTORY}",
    "results": "{RESULTS_DIRECTORY}"
  }},
  "configuration": {{
    "materials": "{MATERIALS_FILE}",
    "controls": "{CONTROLS_FILE}",
    // Only component workflows need this file. Supply your own experiments and templates.
    "components": "{COMPONENTS_FILE}"
  }}
}}
'''

MATERIALS = f'''{{
  // Each dataset can define several models. The LK example fits only C (ksi).
  "master": {{
    "{DATASET}": {{
      "LK": {{
        // Poisson's ratio nu is dimensionless and stays fixed during calibration.
        "parameters": {{"E": {E}, "nu": {DEFAULT_NU}, "syo": {YIELD_STRESS}, "C": {STARTING_HARDENING}}},
        // A true switch activates a coefficient. Use null for an open bound.
        "switches": {{"E": false, "syo": false, "C": true}},
        "boundaries": {{"E": [{E}, {E}], "syo": [{YIELD_STRESS}, {YIELD_STRESS}], "C": [0, 2000]}}
      }}
    }}
  }}
}}
'''

CONTROLS = f'''{{
  // Use the CSV filename stem. Ramp and cycle indices start at zero.
  // Unlisted ramps have weight 1. A null limit retains the entire history.
  "standard": {{
    "{DATASET}": {{
      "weights": {{"{HISTORY}": {{"r": [0], "w": [1]}}}},
      "exclusions": {{"{HISTORY}": {{"sim": {{"rmax": null}}, "err": {{"r": []}}}}}}
    }}
  }},
  // Expanded model keys containing q use this section by default.
  "memory": {{}}
}}
'''

COMPONENTS = """{
  // Optional example for a separate force-displacement dataset.
  // Directories are relative to this file. Replace the paths and column names.
  "coupon": {
    "template_dir": "cae/coupon/{mknb}",
    "exp_dir": "data/coupon/component",
    "glob_pattern": "*.csv",
    "xlbl": "displ",
    "ylbl": "force",
    "symmetry": false,
    "axisymmetric": false,
    "excludes": [],
    "excludes_nested": [],
    "job_file_suffix": "_op",
    "abaqus_set": "SET-LOADINGEDGE",
    "job_queue_limit": 1,
    "read_existing_odbs": false
  }
}
"""


def create_project(directory: Path) -> Path:
    """Write a project into a new or empty directory and return its JSONC path.

    Args:
        directory: User-owned destination. Missing parents are created.

    Raises:
        FileExistsError: The destination is occupied.
        OSError: The example cannot be written.
    """
    root = directory.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f"Choose a new or empty project directory. {root} is not empty.")
    dataset = root / DATA_DIRECTORY / DATASET
    dataset.mkdir(parents=True)
    (root / RESULTS_DIRECTORY).mkdir()
    rows = ["e,s,r"]
    for strain in STRAINS:
        stress = min(E * strain, (YIELD_STRESS + HARDENING * strain) / (1 + HARDENING / E))
        rows.append(f"{strain},{stress:.15g},0")
    for path, content in (
        (dataset / HISTORY_FILE, "\n".join(rows) + "\n"),
        (root / MATERIALS_FILE, MATERIALS),
        (root / CONTROLS_FILE, CONTROLS),
        (root / COMPONENTS_FILE, COMPONENTS),
        (root / PROJECT_FILE, PROJECT),
    ):
        with path.open("x", encoding="utf-8") as stream:
            stream.write(content)
    return root / PROJECT_FILE


def _initialize(
    directory: Annotated[Path, Parameter(help="New or empty directory for the project.")], /
) -> int:
    """Create the starter files and show the command for the first calibration."""
    project = create_project(directory)
    print(f"Created {project}\nRun in {project.parent}\n  {EXAMPLE}\nExpected C ≈ {HARDENING} ksi.")
    return 0


INIT = CommandSpec(
    "init",
    _initialize,
    "Create a study with editable JSONC settings and a synthetic tensile CSV. "
    "Print the calibration command without running it.\n\nExample\n\nj2rin init my-study",
)


@command
def cli(argv: Sequence[str] | None = None) -> int:
    """Create a starter study from the arguments following `j2rin init`."""
    return INIT.parse(argv)
