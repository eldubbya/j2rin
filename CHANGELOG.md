# Changelog

## 0.1.0 (unreleased)

This first release covers uniaxial simulation, material and component
calibration, and evaluation against measured stress–strain and
force–displacement histories.

### Included workflows

- Use `j2rin.simulate` in Python to compute axial stress on a prescribed
  strain grid. The [example study](README.md#example-study-with-j2rin-init)
  uses synthetic tensile data and needs no external solver.
- The [model key reference](docs/WORKFLOWS.md#model-keys-and-aliases) lists
  20 material families. Three additional models support evolving recovery
  with a fixed yield radius or memory-dependent isotropic hardening. Five
  additional yield-plateau models use the same transition rule with different
  combinations of recovery and isotropic hardening.
- [Replay the YPB2 fit](docs/WORKFLOWS.md#reproduce-the-cyclic-fit) to 20
  cycles of ASTM A992 coupon `CP8`. The saved fit holds Young’s modulus at
  28,550 ksi and Poisson’s ratio at 0.3.
- Inspect sampling with `j2rin sample`. Both evaluation commands support
  PDF reports with `--plot` and CSV exports with `--write_curves`.
- [Evaluate component curves](docs/WORKFLOWS.md#component-replay-and-calibration)
  from CSV files or run new Abaqus analyses. The GitHub repository includes
  the CM2 user material in `abaqus/cm2.f90`.

### Migration from development builds

The package installs a single `j2rin` executable. Replace the hyphenated
launchers with the corresponding subcommands.

- For material fits, replace `j2rin calibrate` with `j2rin calibrate material`.
  For other fits, replace the `--component`, `--hybrid` or `--nested` flag
  with `component`, `hybrid` or `nested` immediately after `j2rin calibrate`,
  before any options.
- Replace `j2rin evaluate` with `j2rin evaluate material` and
  `j2rin component` with `j2rin evaluate component`. Either command can
  evaluate coefficients from any of the four calibration strategies.
- Replace `j2rin plot` with `j2rin evaluate material --plot`. For a
  component report, use `j2rin evaluate component --plot`. Both commands
  now omit figures by default. Remove `--no_plot`, `--no_hysteresis` or
  `-nh` from existing commands and omit `--plot` to skip figures.

The optional `j2rin init` creates a standalone study. Workflows read `j2rin.jsonc` from the
working directory or accept `--project FILE`. Use `--no-project` to disable
discovery. Use [JSONC study files](docs/WORKFLOWS.md#project-files) for the
project, materials, controls, component settings and history aliases. Keep
original archives intact and put converted alias maps beside them. Calibrations
save resolved inputs in `configuration.json` beside the parameter checkpoints.

#### Package layout

In scripts that import internal modules, replace `j2rin.cal` with
`j2rin.calibration` and `j2rin.plotting` with `j2rin.visualization`.
`j2rin.evaluation` and the `j2rin.calibrate` command module retain their names.
Import the sampling figure generators `cycle_figures`, `history_figures` and
`subplots_figures` from `j2rin.visualization.sampling`. The `j2rin sample`
command and `j2rin.sampling.main` keep their existing interfaces.

Import package-wide defaults with `from j2rin import config`. Scripts that
imported the study readers directly should use `j2rin.common.controls` and
`j2rin.common.parameters`. The former `j2rin.user` package has been removed.
Existing JSONC files and command lines require no changes for this move.

#### Material parameters

Set Poisson’s ratio with `"nu": 0.3` in each material’s `parameters`
dictionary. If you previously changed `POISSONS_RATIO` in `config.py`,
copy that value into each affected material and any saved parameter sets
you intend to replay. Omitted values default to 0.3. Calibration keeps
`nu` fixed.

### Numerical changes

This version establishes the reference for future comparisons.

- **Integration.** The default solver can subdivide a failed strain increment.
  Record the strain grid, cutback settings and solver tolerances.
- **Memory models.** When a plastic strain increment crosses the memory
  surface, only the distance beyond it drives the memory update. This
  distinction affects coarse increments after a reversal.
- **Yield plateau.** The default solver locates the transition to long-term
  hardening within an increment. It retains the attained isotropic stress
  offset and resets the memory radius and long-stage plastic strain.
- **Scoring.** Component errors use the simulated displacement path. Incomplete
  coverage triggers a warning and leaves the score unchanged.
- **Nested calibration.** A nonconverged inner fit more than 10% above the
  median of the last three accepted objectives triggers a recovery check.
  The next new fit must improve and return within the original limit. Otherwise
  the search stops with an error. If the search ends first, the unresolved
  check is recorded with a warning.

See the [workflow guide](docs/WORKFLOWS.md) for input conventions and run diagnostics.
