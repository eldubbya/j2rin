# j2rin

`j2rin` simulates uniaxial stress responses, calibrates constitutive model parameters, and visualizes predicted and experimental responses for pressure-insensitive materials under prescribed axial strain histories. The name combines $J_2$, the pressure-independent second invariant of deviatoric stress tensor, with `rin` for *rate independent*.

**[Command reference and workflow guide](https://eldubbya.github.io/j2rin/)**

## Example calibration under cyclic loading

[![ASTM A992 coupon CP8. Measured true stress and the YPB2 fit versus true strain and cycle count, with the engineering strain history below. Ramp spacing is proportional to the strain change.](docs/cyclic-fit.svg)](docs/cyclic-fit.pdf)

Coupon `CP8`, machined from the flange of an ASTM A992 W30×148 section and subjected to five cycles at each nominal engineering strain amplitude of ±1%, ±2%, ±3% and ±4%, is simulated using the `YPB2` model, which captures the initial yield plateau and uses plastic strain memory to capture strain amplitude-dependent cyclic hardening through evolution of the first dynamic recovery coefficient and the saturation value of the isotropic hardening variable.

[Reproduce the calibration](docs/WORKFLOWS.md#reproduce-the-cyclic-fit) · [Coupon data](examples/a992/CP8.csv) · [Model parameters](examples/a992/fit.jsonc) · [Figure PDF](docs/cyclic-fit.pdf)

CP8 measurements adapted from [Lucas Wilson and Machel Morrison’s 2024 DesignSafe dataset](https://doi.org/10.17603/ds2-gepe-4224) ([ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/)).

## Installation

Use Python 3.12 or later. Clone the repository or download and extract its ZIP archive. From the directory containing `pyproject.toml`, run

```sh
python -m pip install .
```

The package includes the Python API, the `j2rin` command and plotting tools. With the installation environment active, run `j2rin --help` from any directory. If the command is missing from `PATH`, use `python -m j2rin --help` with the same Python interpreter. Numba compiles the numerical routines on first use.

## Simulate the stress response to cyclic strain

This example uses a Python script instead of the CLI to simulate tension–compression–tension loading with a linear kinematic hardening model. Units are kips, inches.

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

## Example study with `j2rin init`

The optional `j2rin init` command creates a self-contained study with synthetic tensile data, editable settings and a directory for results.

```sh
j2rin init my-study
```

The command creates `my-study/` or uses an existing empty directory. It leaves an occupied directory untouched. The settings use JSON with comments (JSONC).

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

`j2rin init` prints the calibration command without running it. The example estimates the kinematic hardening modulus `C` from ten synthetic tensile observations, starting at 600 ksi.

```sh
cd my-study
j2rin calibrate material -df synthetic -mknb LK -md nm -ns -xtol 1e-10 -ftol 1e-12
```

From `my-study/`, `j2rin` reads `j2rin.jsonc` automatically. The command selects the `synthetic` dataset (`-df`) and linear kinematic model (`-mknb LK`). The Nelder–Mead optimizer (`-md nm`) varies only `C`. Young’s modulus, Poisson’s ratio and the initial yield stress remain fixed. The `-ns` option retains all ten observations on their original strain grid.

### Inspect the results

The fit recovers **`C` ≈ 1,000 ksi**. Each run creates a directory under `results/synthetic/LK/nelder_mead/` containing the starting configuration (`configuration.json`) and the calibrated parameters and convergence status (`parameters.json`). In `parameters.json`, check that `parameters._meta.calibration.success` is `true` before using `parameters.C`.

To plot the fit, replace `RUN` below with the name of the timestamped directory. Run this command from `my-study/`.

```sh
j2rin evaluate material -df synthetic -mknb LK -ns -cfp results/synthetic/LK/nelder_mead/RUN --plot --write_curves
```

The PDF and CSV appear beside `parameters.json`. This replays the calibration data. To assess predictive accuracy, select a separate history with `-hk`.

From another directory, pass `--project path/to/my-study/j2rin.jsonc`. To skip `init` entirely, [supply the data and fit settings directly](docs/WORKFLOWS.md#define-a-fit-and-run-it) with `--no-project`.

## Prepare experimental data

Use one CSV per specimen, with a header and at least two numeric rows in acquisition order. The first four observations in [`tension.csv`](examples/tension/tension.csv) illustrate the short column names.

```csv
e,s,r
0,0,0
0.0005,14.25,0
0.001,28.5,0
0.0015,40.093220338983,0
```

| Quantity          | Accepted headers                          | Input convention                                                                                                              |
|-------------------|-------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------|
| Axial true strain | `etrue` or `e`                            | Required. Use a fraction, so 1% strain is `0.01`.                                                                             |
| Axial true stress | `strue(ksi)`, `s`, `s_ksi` or `strue_ksi` | Required for calibration and error calculation. Use ksi.                                                                      |
| Loading ramp      | `r`                                       | Optional. Start at `0` and increment by one at each strain reversal. If omitted, `j2rin` will infer the ramp index.           |
| Elapsed time      | `t(s)`, `t` or `t_sec`                    | Optional. Use seconds. If omitted, `j2rin` uses the row index.                                                                |

Tension is positive. Convert engineering strain and stress to true measures before importing. Start at zero strain and stress. If the first observation is offset, the command-line solver warns and uses zero for that point, leaving subsequent observations unchanged.

For a file at `data/steel/S01.csv`, use `-df steel -hk S01`. The directory names the dataset and the filename without `.csv` identifies the history. For a project-based calibration, define the model under `master` → `steel` in `materials.jsonc`. Use `S01` in `controls.jsonc` for specimen-specific weights or exclusions.

See [preparing material histories](docs/WORKFLOWS.md#prepare-material-histories) for strain-only simulations, ramp detection and ZIP archives.

## Constitutive models

Use an expanded key or its alias for `simulate(model=...)` and `-mknb`. The table lists all material models. Names are case-sensitive. Replace `n` with the number of backstress components, for example `YPB2` for `NLK2Bpq_NLIpq_YP`. A dash means the model has no alias.

| Expanded key       | Alias  | Hardening behavior                                                                             |
|--------------------|--------|------------------------------------------------------------------------------------------------|
| `LK`               | —      | Linear kinematic hardening                                                                     |
| `LK_NLIp`          | `LV`   | Linear kinematic and nonlinear isotropic hardening                                             |
| `NLKn`             | —      | Nonlinear kinematic hardening with constant recovery rates                                     |
| `NLKnp`            | —      | Kinematic hardening only, with recovery rates that evolve with accumulated plastic strain      |
| `NLKnpq`           | —      | Kinematic hardening only, with recovery rates that also depend on plastic strain memory        |
| `NLKn_NLIp`        | `CVn`  | Constant recovery rates and nonlinear isotropic hardening                                      |
| `NLKnp_NLIp`       | —      | Recovery rates and isotropic hardening depend on accumulated plastic strain                    |
| `NLKnpq_NLIp`      | —      | Plastic strain memory affects recovery rates only                                              |
| `NLKnApq_NLIp`     | `CMAn` | `NLKnpq_NLIp` with the initial recovery targets fixed at the initial rates                     |
| `NLKnBpq_NLIp`     | `CMBn` | `CMAn` with evolving recovery only for the first backstress component                          |
| `NLKn_NLIpq`       | —      | Constant recovery rates and isotropic hardening with plastic strain memory                     |
| `NLKnp_NLIpq`      | —      | Recovery rates evolve with accumulated plastic strain. Memory affects isotropic hardening only |
| `NLKnpq_NLIpq`     | `CMn`  | Plastic strain memory affects both recovery rates and isotropic hardening                      |
| `NLKn_NLIp_YP`     | —      | Initial yield plateau followed by `CVn` hardening                                              |
| `NLKnp_NLIp_YP`    | —      | Initial yield plateau followed by `NLKnp_NLIp` hardening                                       |
| `NLKnpq_NLIp_YP`   | —      | Initial yield plateau followed by `NLKnpq_NLIp` hardening                                      |
| `NLKn_NLIpq_YP`    | —      | Initial yield plateau followed by `NLKn_NLIpq` hardening                                       |
| `NLKnp_NLIpq_YP`   | —      | Initial yield plateau followed by `NLKnp_NLIpq` hardening                                      |
| `NLKnpq_NLIpq_YP`  | `YPn`  | Initial yield plateau followed by `CMn` hardening                                              |
| `NLKnBpq_NLIpq_YP` | `YPBn` | `YPn` with the same recovery restrictions as `CMBn`                                            |

Use a positive integer for `n`. The two B variants require at least two components. Expanded keys can omit the count when the coefficients supply it. See the [model keys and aliases](docs/WORKFLOWS.md#model-keys-and-aliases) for two-component examples, required coefficients and unsupported combinations.

## Workflows

Browse the [workflow guide](docs/WORKFLOWS.md) on GitHub. For a searchable offline reference, open `docs/index.html` from your local copy in a browser.

Choose a calibration strategy after `j2rin calibrate` (`material`, `component`, `hybrid` or `nested`). For any fitted parameter set, use `j2rin evaluate material` for stress–strain histories or `j2rin evaluate component` for force–displacement curves. Add `--plot` for a PDF report, `--write_curves` for aligned CSV files, or both. Append `--help` to a command for its options.

You can [evaluate component results from CSV files](docs/WORKFLOWS.md#component-replay-and-calibration) without Abaqus. New analyses require a licensed Abaqus/Standard installation, material parameters and [one `.inp` file per specimen](docs/WORKFLOWS.md#abaqus-input-requirements). Models that use a UMAT require a configured Fortran compiler and a compatible source file. For `CM2`, use [`abaqus/cm2.f90`](abaqus/cm2.f90).

## Citation and related research

Please cite the [software version](CHANGELOG.md) used in your work. GitHub’s **Cite this repository** menu uses [`CITATION.cff`](CITATION.cff).

**ASTM A992 structural steel.** The study used multiple coupon histories for calibration and compared finite-element simulations with component tests. The example above uses `CP8` alone.

Wilson, L., and Morrison, M. (2024). [A Critical Evaluation of Some Constitutive Models for Finite-Element Simulation of Structural Steel Components](https://doi.org/10.1061/JENMDT.EMENG-7249). *Journal of Engineering Mechanics*, 150(1), 04023107. [Experimental data and simulation results on DesignSafe](https://doi.org/10.17603/ds2-gepe-4224)

**Cold-formed hollow structural sections.** The Zenodo dataset includes cyclic test histories for 55 specimens, including coupons machined from the walls and corners of hollow sections.

Morrison, M., and Wilson, L. (2026). [Cyclic Behavior and Constitutive Modeling of Cold-Formed Structural Steel Used in Hollow Structural Sections — Experimental Dataset](https://doi.org/10.5281/zenodo.22087404). Version 1. Zenodo.

## License

No software license has been designated for `j2rin` or the accompanying UMAT. The `CP8` data are adapted from a database available under the [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/).
