# j2rin

`j2rin` simulates the uniaxial stress response of metals to monotonic and cyclic
strain histories. The Python package calibrates J2 plasticity models against
one or more experiments, with optional weights for individual loading ramps.
The suffix `rin` stands for *rate independent*.

## Cyclic response of structural steel

[![True stress plotted against strain and time for eight cycles of increasing amplitude. The CM2 response is superimposed on measurements from coupon SRC37.](docs/cyclic-fit.svg)](docs/cyclic-fit.pdf)

The `CM2` model combines two backstress components with plastic strain memory.
For coupon `SRC37`, cut from the flat wall of an ASTM A500 Grade C hollow
structural section, the mean absolute stress difference was **0.94 ksi**
across the 492 points used for calibration.

The fit covers two cycles at each nominal strain amplitude of ±1%, ±2%, ±3%
and ±4%. Young’s modulus was fixed at 28,500 ksi and Poisson’s ratio at 0.3.

[Reproduce the calibration](docs/WORKFLOWS.md#reproduce-the-cyclic-fit) · [Model parameters](examples/hss/fit.jsonc) · [Figure PDF](docs/cyclic-fit.pdf)

Measurements sampled from [Morrison and Wilson (2026)](https://doi.org/10.5281/zenodo.22087404)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Installation

Use Python 3.12 or later. Clone the repository or download and extract its
ZIP archive. From the directory containing `pyproject.toml`, run

```sh
python -m pip install .
```

The package includes the Python API, the `j2rin` command and plotting tools.
With the installation environment active, run `j2rin --help` from any
directory. If the command is missing from `PATH`, use `python -m j2rin --help`
with the same Python interpreter. Numba compiles the numerical routines on
first use.

## Simulate the stress response to cyclic strain

The following example loads a material in tension, reverses into compression
and reloads it in tension using linear kinematic hardening.

```python
from j2rin import simulate

strain = [0.0, 0.001, 0.002, 0.0, -0.002, 0.0, 0.002]
stress = simulate(
    strain,
    model="LK",
    parameters={"E": 28500.0, "nu": 0.3, "syo": 40.0, "C": 1000.0},
)
print(stress.round(2).tolist())
# [0.0, 28.5, 40.58, -16.42, -40.58, 16.42, 40.58]
```

Supply true strain as a fraction, starting at zero, with tension positive.
The returned true stress has one value per strain point. Here Young’s modulus
(`E`), initial yield stress (`syo`) and kinematic hardening modulus (`C`)
are in ksi, so the stress output is also in ksi. Poisson’s ratio (`nu`) is
dimensionless and defaults to 0.3.

## Example study with `j2rin init`

The optional `j2rin init` command creates a self-contained study with
synthetic tensile data, editable settings and a directory for results.

```sh
j2rin init my-study
```

The command creates `my-study/` or uses an existing empty directory.
It leaves an occupied directory untouched. The settings use JSON with
comments (JSONC).

```text
my-study/
├── j2rin.jsonc                 Data, settings and output paths
├── materials.jsonc             Parameters, switches and bounds
├── controls.jsonc              Ramp weights and exclusions
├── components.jsonc            Template for component analyses
├── data/synthetic/tension.csv  Synthetic tensile data
└── results/                    Empty until the first run
```

### Run the example calibration

`j2rin init` prints the calibration command without running it. The example
estimates the kinematic hardening modulus `C` from ten synthetic tensile
observations, starting at 600 ksi.

```sh
cd my-study
j2rin calibrate material -df synthetic -mknb LK -md nm -ns -xtol 1e-10 -ftol 1e-12
```

From `my-study/`, `j2rin` reads `j2rin.jsonc` automatically. The command
selects the `synthetic` dataset (`-df`) and linear kinematic model (`-mknb LK`).
The Nelder–Mead optimizer (`-md nm`) varies only `C`. Young’s modulus,
Poisson’s ratio and the initial yield stress remain fixed.
The `-ns` option retains all ten observations on their original strain grid.

### Inspect the results

The fit recovers **`C` ≈ 1,000 ksi**. Each run creates a directory under
`results/synthetic/LK/nelder_mead/` containing the starting configuration
(`configuration.json`) and the calibrated parameters and convergence status
(`parameters.json`). In `parameters.json`, check that
`parameters._meta.calibration.success` is `true` before using `parameters.C`.

To plot the fit, replace `RUN` below with the name of the timestamped
directory. Run this command from `my-study/`.

```sh
j2rin evaluate material -df synthetic -mknb LK -ns -cfp results/synthetic/LK/nelder_mead/RUN --plot --write_curves
```

The PDF and CSV appear beside `parameters.json`. This replays the calibration
data. To assess predictive accuracy, select a separate history with `-hk`.

From another directory, pass `--project path/to/my-study/j2rin.jsonc`.
To skip `init` entirely, [supply the data and fit settings directly](docs/WORKFLOWS.md#define-a-fit-and-run-it)
with `--no-project`.

## Prepare experimental data

Use one CSV per specimen, with a header and at least two numeric rows in
acquisition order. The first four observations in the [example file](examples/tension.csv)
illustrate the short column names.

```csv
e,s,r
0,0,0
0.0005,14.25,0
0.001,28.5,0
0.0015,40.093220338983,0
```

| Quantity | Accepted headers | Input convention |
| --- | --- | --- |
| Axial true strain | `etrue` or `e` | Required. Use a fraction, so 1% strain is `0.01`. |
| Axial true stress | `strue(ksi)`, `s`, `s_ksi` or `strue_ksi` | Required for calibration and error calculation. Use ksi. |
| Loading ramp | `r` | Optional. Start at `0` and increment by one at each strain reversal. If omitted, `j2rin` infers ramps from peaks and troughs. |
| Elapsed time | `t(s)`, `t` or `t_sec` | Optional. Use seconds. If omitted, `j2rin` uses the row index. |

Tension is positive. Convert engineering strain and stress to true measures
before importing. Start at zero strain and stress. If the first observation
is offset, the command-line solver warns and uses zero for that point,
leaving subsequent observations unchanged.

For a file at `data/steel/S01.csv`, use `-df steel -hk S01`. The directory
names the dataset and the filename without `.csv` identifies the history.
For a project-based calibration, define the model under `master` → `steel`
in `materials.jsonc`. Use `S01` in `controls.jsonc` for specimen-specific
weights or exclusions.

See [preparing material histories](docs/WORKFLOWS.md#prepare-material-histories)
for strain-only simulations, ramp detection and ZIP archives.

## Constitutive models

| Model | Hardening behavior |
| --- | --- |
| `LK` | Linear kinematic hardening |
| `LV` | Linear kinematic and nonlinear isotropic hardening |
| `CV2` | Nonlinear kinematic and isotropic hardening |
| `CM2` | Kinematic and isotropic hardening with plastic strain memory |
| `CMA2`, `CMB2` | Reduced forms of the memory-dependent kinematic hardening law |
| `YP2`, `YPB2` | Memory-dependent hardening with an initial yield plateau |

The numeric suffix specifies the number of backstress components.
The [material parameter guide](docs/WORKFLOWS.md#choose-a-material)
lists the required coefficients for each model family.

## Workflows

Browse the [workflow guide](docs/WORKFLOWS.md) on GitHub. For a searchable
offline reference, open [`docs/index.html`](docs/index.html) from your local
copy in a browser.

Choose a calibration strategy after `j2rin calibrate` (`material`, `component`,
`hybrid` or `nested`). For any fitted parameter set, use `j2rin evaluate material`
for stress–strain histories or `j2rin evaluate component` for force–displacement
curves. Add `--plot` for a PDF report, `--write_curves` for aligned CSV
files, or both. Append `--help` to a command for its options.

The [component workflow](docs/WORKFLOWS.md#component-replay-and-calibration)
reads exported displacement and reaction force histories from CSV files
without launching Abaqus. Running a new analysis requires a licensed Abaqus
installation and [compatible input files](docs/WORKFLOWS.md#abaqus-input-requirements).
For `CM2`, the GitHub repository includes an [Abaqus/Standard UMAT](abaqus/cm2.f90).
Copy it alongside the `.inp` files in the model’s template directory.

## Citation and related research

Please cite the [software version](CHANGELOG.md) used in your work.
GitHub’s **Cite this repository** menu uses [`CITATION.cff`](CITATION.cff).

The following study compares structural steel component experiments with
finite-element simulations. Its data and results are separate from the
`SRC37` coupon calibration shown above.

Wilson, L., and Morrison, M. (2024).
[A Critical Evaluation of Some Constitutive Models for Finite-Element Simulation of Structural Steel Components](https://doi.org/10.1061/JENMDT.EMENG-7249).
*Journal of Engineering Mechanics*, 150(1), 04023107.
[Experimental data and simulation results on DesignSafe](https://doi.org/10.17603/ds2-gepe-4224)

## License

No software license has been designated for `j2rin` or the accompanying UMAT.
For permission to reuse the software, [contact the author](mailto:generic.ravine674@passmail.net).
The experimental measurements in the cyclic response figure are available
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
