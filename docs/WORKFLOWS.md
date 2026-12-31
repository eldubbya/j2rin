# From a strain history to a fitted material

## Plan a reproducible comparison

Keep the original data, controls, parameter file and run command together. Record
the code revision, Python and library versions, and thread counts. Pick calibration
and validation histories before tuning the model. Comparisons require the same
specimens, retained ramps, weights, integration settings and objective definition.

Run `j2rin --help` to list the subcommands. Use `j2rin init my-study` for a
runnable example in a new or empty directory. To see options for a workflow,
append `--help` to the full command, as in `j2rin calibrate material --help`.
Open the [command reference](index.html) from a local copy to search options
by task. The [installation instructions](../README.md#installation) and
examples below assume a checkout or extracted source archive.

After `j2rin calibrate`, choose `material` for stress–strain histories or
[`component`, `hybrid` or `nested`](#component-and-nested-calibration) for
fits that use force–displacement data. After `j2rin evaluate`, choose the
response to compare, either `material` or `component`. Put options after
the selection.

The analysis workflows share a dataset key (`-df`) and a case-sensitive
model (`-mknb`). By default they look for `j2rin.jsonc` in the working directory.
Use `--project` to choose another file or `--no-project` to skip discovery.
The project root is the directory containing the selected file, or the working
directory when no file is selected.

Material histories default to `<data>/<dataset>`, where `<data>` is the project's
data directory (default `data/`). Relative `-dfp` paths are tried under that
dataset, then the data directory, then the project root. Absolute paths avoid
ambiguity. Parameter files and explicit output paths can be relative to the
current working directory.

## Reproduce the cyclic fit

The [README figure](../README.md#j2rin) shows the full `CM2` model with
plastic strain memory fitted to a coupon from the flat wall of an ASTM A500
Grade C hollow structural section. Run the commands from the source root.

Download `archive.zip` from [Morrison and Wilson, version 1](https://doi.org/10.5281/zenodo.22087404)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Extract
`experimental/data/MC-W/5x5x38-NHT/SRC37.csv` to `examples/hss/SRC37.csv`.
The [history controls](../examples/hss/controls.jsonc) retain ramps 0 through
15, covering two cycles each at nominal amplitudes of ±1%, ±2%, ±3% and ±4%.
Ramp 16 begins a separate excursion to over 10% tensile strain.

### Inspect the sampling

```sh
j2rin sample --no-project -df HSS -dfp examples/hss -mknb CM2 -hk SRC37 --controls examples/hss/controls.jsonc
```

Open `out/HSS/sampling dsd=1.pdf`. Each page overlays the retained points
on one cycle of the interpolated measurements. Check the reversals and the
transition from elastic to plastic loading. This command uses the model key
to select history controls and runs no material simulation.

### Replay the fitted response

Use `-px .fitted` to select `parameters.fitted` from the
[example file](../examples/hss/fit.jsonc). This generates the standard PDF
report and exports the aligned curves without running the optimizer.

```sh
j2rin evaluate material --plot --no-project -df HSS -dfp examples/hss -mknb CM2 -hk SRC37 -pf examples/hss/fit.jsonc -px .fitted --controls examples/hss/controls.jsonc --write_curves
```

Find the PDF and CSV in `out/HSS/NLK2pq_NLIpq/_figs/`. The PDF contains
a parameter summary and a stress–strain overlay with strain as a fraction.
The README figure shows the same fitted response against strain in percent
and against elapsed time.

Expect a warning about the first observation (strain −0.000017, stress
−0.320028 ksi). Simulation and scoring start at zero. The CSV preserves
the measured stress in `s.exp`, so its first three entries are
`0,-0.320028,0`.

The dimensionless [material error](#interpret-material-errors) is **0.01731**.
Across the 492 resampled points, the mean and maximum absolute differences
between the recorded and simulated stress are **0.94 ksi** and **5.49 ksi**.
These are calibration results. Use a separate history to assess predictive
accuracy.

### Repeat the optimization

The same file contains starting values in `parameters`, active coefficients
in `switches` and physical bounds in `boundaries`. The fit estimates 18 scalar
coefficients using L-BFGS-B and central differences. Young’s modulus (`E`)
is fixed at 28,500 ksi and Poisson’s ratio (`nu`) at 0.3.

```sh
j2rin calibrate material --no-project -df HSS -dfp examples/hss -mknb CM2 -hk SRC37 -pf examples/hss/fit.jsonc --fit-settings examples/hss/fit.jsonc --controls examples/hss/controls.jsonc -md lbfgsb --central_diff --eps 1e-7 --gtol 1e-6 -ftol 1e-11
```

Open the timestamped directory under `out/HSS/NLK2pq_NLIpq/lbfgsb/` and
check `parameters.json` for convergence and the final objective. Four fitted
coefficients reached their bounds. Compare the response and objective when
repeating the fit, since similar curves can come from different coefficients.

## Project files

Keep each study’s paths, materials, history controls and component settings in
its JSONC files. You can run a study without editing Python source.

In an editable installation, [`j2rin/config.py`](../src/j2rin/config.py)
sets package-wide defaults for history column names, integration tolerances,
iteration limits and nested calibration checks. Changes apply to every study
using that installation. Restart Python after editing these defaults.

Run `j2rin init my-study` once for a new study. It refuses to write into an
occupied directory. From the parent directory, the following command reads
the generated project and uses its output location.

```sh
j2rin calibrate material --project my-study/j2rin.jsonc -df synthetic -mknb LK -md nm -ns
```

For existing data, write a `j2rin.jsonc` beside the study directories. All
entries are optional. The example below uses the layout created by `init`.

```jsonc
{
  // Paths are relative to this file.
  "paths": {"data": "data", "results": "results"},
  "configuration": {
    "materials": "materials.jsonc",
    "controls": "controls.jsonc",
    "components": "components.jsonc"
  }
}
```

Use JSON with comments (`.jsonc`) for all editable study settings. Use double
quotes for keys and paths, forward slashes for Windows paths and `//` for
comments. Keep keys unique within each object. Omitted directories default
to `data/` and `out/`. Omit configuration entries you do not need. Each command
reads only the study files its workflow uses.

- Explicit command options override the corresponding project settings.
  `--project FILE` selects one file, without merging in any other project.
  Discovery checks only the working directory. Use `--no-project` for a
  standalone invocation. The Python function `simulate` never reads a project.
- `--materials FILE` selects a JSONC catalog. Under `master`, use a
  dataset key, then a model name such as `CV2`, then the fields described
  under [Define a fit](#define-a-fit-and-run-it). An expanded model key is
  also valid. Specify just one spelling for a given model in each mapping.
  Optional `calibration_defaults` entries are keyed by model and supply
  `switches` and `boundaries` shared across datasets. Dataset-specific
  values override these defaults by coefficient. A selected bounds suffix
  uses the corresponding dataset entry over the model's default bounds.
- `-pf` overrides coefficients independently of fit settings. For
  material evaluation, `-cfp` can instead load a saved run. Use
  `--fit-settings` for a complete replacement of the switches and bounds.
  To fit without a catalog, provide both `-pf` and `--fit-settings`.
- `--controls FILE` selects the history rules below. It works with sampling,
  material evaluation and material histories in calibration.
- `--component-settings FILE` selects a JSONC component mapping.
  Paths inside that mapping use its own directory. The generated `coupon`
  entry illustrates the required fields. Component work requires separate
  experimental data and, for new jobs, compatible solver inputs.

### Migrate an existing study

Create `j2rin.jsonc` using the example above. Copy the path values from the
former TOML sections into the corresponding objects. Set `"results": "out"`
to keep the previous output location. An existing JSON catalog can simply
use the `.jsonc` extension. Keep any existing `controls.jsonc`.

Convert YAML component and alias mappings to JSON objects, preserving each
key, value and data type. Renaming YAML files alone will fail. Check paths in
the component file relative to its new location. Keep original ZIPs intact
and place the converted alias maps beside them. Update any scripts that pass
paths explicitly. Discovery reports a legacy `j2rin.toml` if no `j2rin.jsonc`
is present. Use `--no-project` to bypass discovery.

## Prepare material histories

Use a CSV with a header for each specimen. The filename stem is the history
key. ZIP files may contain multiple CSV members. Give every specimen a distinct
key. A loose CSV and a byte-identical archived copy count once. Conflicting
copies are rejected. ZIP members in `_origin_audit/` are ignored. Use distinct
column names. A second column named `s`, for example, is ambiguous. Numeric
columns must contain numbers, and the data must match the header width.

- Supply true axial strain `etrue` (or `e`) as a fraction and true stress
  `strue(ksi)` (or `s`, `s_ksi`, `strue_ksi`). Tension is positive. Use ksi for
  the CLI examples and plots. No conversion from engineering measures or percent is
  performed. `simulate` can use another consistent stress unit.
- Start with the virgin origin. The CLI sets the first strain and stress on
  its working arrays to zero, including with `-ns`. A preloaded first row
  therefore cannot represent an initial state. An offset produces a warning
  with the history name and initial values. Later points retain their values.
  The Python API requires zero initial strain and returns predictions
  without altering the input.
- Optional time `t(s)`, `t` or `t_sec` is shifted to start at zero. Repeated
  timestamps keep their first observation. Decreasing times retain acquisition
  order for measurements. Both cases emit warnings. Review the source before
  relying on such data. Without time, row order supplies the index. This
  constitutive model is rate independent.
- Supply nonnegative nondecreasing integer ramp labels `r` starting at zero.
  These IDs select the scoring groups and any dataset-specific exclusions.
  Two successive ramps form one cycle. When `r` is absent peaks and troughs
  are inferred with strain prominence 0.002. Inspect them with `j2rin sample`.
- A strain-only turning-point protocol can produce curves. Give consecutive
  ramp IDs and increasing times, repeat the final ramp ID at its endpoint,
  and allow interpolation. Constant or absent stress is treated as a dummy
  history and cannot be calibrated. Material evaluation marks it
  `not scored`. If your selection mixes protocols and measured histories,
  individual measured scores are available but the aggregate is unscored.
  Select just the measured histories for a combined score.

Use `-hk` followed by one or more exact keys. Omit the selection to load
eligible histories. To select by label, supply a JSONC object mapping each
original key to a distinct alias, for example `{"F01": "A", "F02": "B"}`.
With `--alias-file labels.jsonc -hk A`, the command reads `F01.csv`.

`--alias` searches for `*aliases.jsonc` inside history ZIPs, then in the
dataset directory, then in the selected history directory (`-dfp`).
The first location containing a map wins. Multiple matches there require
`--alias-file`. For an archived study, pass its specific map explicitly,
for example `--alias-file trial-1-aliases.jsonc` beside `trial-1.zip`.
Keep that map with the results. An alias can refer to a different history
in a later study.

### Sampling measured ramps

By default, `j2rin` drops ramps with only one point or equal initial and final
strains. Within each remaining ramp it skips local backtracking until strain
reaches the previous extreme. It then interpolates stress and time onto a
uniform strain grid and samples by arc length in scaled strain–stress
coordinates. A sampled point can therefore lie between recorded rows.
Use `-ns` to keep the measured grid or `j2rin sample` to
[inspect the retained points](#inspect-the-sampling).

For strain range `d` in percentage points the nominal target is
`max(2, int((41.523 - 29.344 exp(-0.150 d)) × dsd × factor))`. Above 10,
5.7 and 3.8 percentage points, respectively, the first applicable pair of
stress-axis span and density factor is (0.4, 1.4), (0.5, 1.25) or (0.6, 1.15).
Otherwise the span is 1 and the factor is 1, reduced to 0.8 on later ramps
below 0.9 percentage points. The first point, extremes, duplicate indices and
reversal proximity affect the final count. `-d` sets `dsd` (default 1).
`-ns` or `--no_sample` bypasses measured-history resampling. Time handling,
simulation cutoffs and scoring masks still apply.

### History controls

The default is unit weight on every ramp with no exclusions. The following
JSONC file changes the treatment of `A.csv` for a dataset named `steel`.

```jsonc
{
  "standard": {
    "steel": {
      "weights": {"A": {"r": [2, 3], "w": [2, 2]}},
      "exclusions": {"A": {"sim": {"rmax": 5}, "err": {"r": [0]}}}
    }
  },
  "memory": {}
}
```

Use original filename stems, even when selecting histories by alias. LK, LV
and CV models use `standard`. CM, CMA, CMB, YP and YPB use `memory`.
`--history_controls_model` selects a different model's rules while retaining
the simulated model. Unlisted datasets, specimens and ramps keep the defaults.

Supply equal-length lists of distinct zero-based ramps and finite nonnegative
weights. Here ramps 2 and 3 receive weight 2. The solver retains ramps 0
through 5 and omits ramp 0 from scoring. In `sim`, a non-null `rmax` takes
precedence over `Nmax` (inclusive zero-based cycle limit). `--extra_ramps`
offsets `rmax` unless `fixed_rmax` is true. In `err`, the `r` and `N` lists
both exclude points from scoring. Use `--ignore_exclusions` to bypass
simulation and scoring exclusions or `--ignore_weights` for unit weights.

## Choose a material

Give every model a positive Young’s modulus `E` and initial yield stress `syo`.
Use finite numeric coefficients. `Rinf`, `Qo` and `Qinf` specify isotropic
hardening in terms of the yield surface radius. They have stress units and
are distinct from the axial saturation stress used by `--con0`. Strain,
memory radius and their increments use fractions. Rates act per unit of
their respective strain measures.

Set Poisson’s ratio in the material’s `parameters` dictionary, for example
`{"E": 28500, "nu": 0.27, "syo": 40, "C": 600}` for `LK`. Every model
accepts a dimensionless scalar satisfying `-1 < nu < 0.5`. If omitted,
`nu` defaults to 0.3. The standalone solver and Abaqus material definitions
use the same value. A saved fit retains any explicit `nu`.

| Model | Coefficients in addition to E and syo |
| --- | --- |
| `LK` | One kinematic modulus `C`. An alternative post-yield tangent `tm` gives `C = tm/(1 - tm/E)`. |
| `LV` | LK plus isotropic saturation `Rinf` and rate `b`. |
| `CVn` | `n` moduli `C` and initial recovery rates `go`, plus `Rinf` and `b`. |
| `CMn` | `C`, `go`, initial and limiting recovery targets `Do` and `Dinf`, rates `a` and `cinf`, memory partition `eta`, initial and limiting isotropic targets `Qo` and `Qinf` and rates `b` and `c`. |
| `CMAn` | CM recovery with `Do = go`. Supply `C`, `go`, `Dinf`, `a`, `cinf`, `eta`, `Rinf` and `b`. |
| `CMBn` | CMA with evolving recovery only on the first component. Supply one value each for `Dinf`, `a` and `cinf`. |
| `YPn` | CM plus softening fraction `cR`, short-stage rate `b_st` and transition radius `q_tr`. |
| `YPBn` | YP with `Do = go` and evolving recovery only on the first component. Supply one value each for `Dinf`, `a` and `cinf`. |

Replace `n` by a positive count, e.g. `CV2`. The B variants require at least
two components. Use one entry per component in each recovery vector unless a
reduction is specified. `go` is nonnegative. The full recovery parameterization
also accepts `ainf = Dinf` and `binf = Do - Dinf` together. Choose one
representation for a fit. Supply either `C` or `tm` for the linear models.
Material construction rejects unknown coefficients and mixed parameterizations
before simulation or calibration. Remove the matching
switches and bounds when removing a coefficient. Keep descriptive fields under
`_meta` inside each parameter record. See
[`response.py`](../benchmarks/response.py) for examples of four model families.

## Define a fit and run it

[`fit.jsonc`](../examples/fit.jsonc) defines the material coefficients in
`parameters`, a Boolean `switches` mapping and physical `boundaries`.
Use `-px .fitted` to select `parameters.fitted` in the
[cyclic example](#replay-the-fitted-response). Supply starting values with
`-pf` or use a dataset preset in a materials catalog. `-pf` also accepts
saved JSON records and legacy Python dictionary literals.

`--fit-settings` replaces the complete set of switches and bounds with those
from a JSONC file or a saved `configuration.json`. It can refer to the same
file as `-pf`. Use `true` to activate a scalar, or a vector of Booleans
matching a vector coefficient.

Give each scalar a pair `[lower, upper]` and each vector a list of pairs.
Fix a value with its switch. Active bounds must have positive width and
contain the initial value. Use `null` at either end for an open bound.
`-bsfx .wide` selects `boundaries.wide`. Calibration requires complete
settings from the selected catalog or `--fit-settings`.

The axial stress–strain curve alone cannot identify Poisson’s ratio.
Calibration therefore holds `nu` fixed. You can omit its switch and bounds.
If specified, set `switches.nu` to `false`. The saved configuration fills
in missing bounds with `[nu, nu]` for an explicitly supplied ratio.

Active components follow parameter insertion order and then vector index.
Finite limits map affinely to `--feature_range`, default `0.1 1.1`. A single
finite limit gives a reference width twice the initial distance to the limit.
If the distance vanishes, the half-width is the initial magnitude or one
at zero. Two open sides use that half-width about the initial value. The
reference remains fixed and imposes no extra limit. `--no_scale` keeps
physical coordinates.

From the source root, run

```sh
j2rin calibrate material --no-project -df synthetic -dfp examples -mknb LK -pf examples/fit.jsonc --fit-settings examples/fit.jsonc -hk tension -ns -md nm -xtol 1e-10 -ftol 1e-12
```

For the analytical tension example, the expected stress at 1% strain is
48.30508475 ksi. Starting at 600 ksi, the free modulus should approach
1,000 ksi within 0.000001 ksi. The example checks parameter scaling, fitting
and reload without rounding the generated observations to plotting precision.

The required `-md` selects a SciPy optimizer.

- `nm` or `nelder_mead` uses a bounded adaptive simplex. `-xtol` and `-ftol`
  control coordinate and objective spreads (both default to `1e-8`).
- `lbfgsb` uses L-BFGS-B. SciPy's projected-gradient and relative-reduction
  defaults apply unless `-gtol` or `-ftol` is given.
- `tco` or `trust_constr` uses trust-constr with an SR1 Hessian approximation.
  Defaults are `-gtol 1e-10` and `-xtol 1e-8` for optimality and trust radius.
  `--con0` accepts two saturation stress limits or one target with a symmetric
  offset (`--conoff`, default 0.5 stress units). Final feasibility allows
  `-ctol`, default 0.001 stress units. Use a model with finite saturation.
  For YP this constraint uses a virgin continuous-threshold estimate.

Gradient-based fits perturb active coordinates by `--eps` (default `1e-7`).
`--central_diff` requests two-sided probes where feasible. The code falls
back to a feasible one-sided stencil near bounds. `-nc` distributes histories
and `-ng` distributes gradient probes. Each defaults to one. A fit reuses
a worker pool across evaluations. Each parallel gradient probe processes
its histories serially. For short histories, process startup and loading
compiled kernels can dominate elapsed time. Start with one worker and
benchmark the intended workload. Limit threaded BLAS inside workers.
Component probes share a job directory and run serially. `-il` and `-fl` limit iterations and objective
calls. A regular fit can finish a gradient or line search before the callback
observes the budget. Check actual evaluations in the record. To stop an
ordinary fit, create an empty `_terminate` file in its run directory. The
next optimizer callback saves the current iterate and requests termination.
The returned message and final checkpoint distinguish this request from
exhausting the evaluation budget. Neither stop certifies convergence.

### Read the outcome

By default a run writes `<results>/<dataset>/<model>/<method>/<timestamp>/`.
`<results>` is `results/` in a new project or `out/` without a configured root.
The run's `configuration.json` captures its starting coefficients, switches,
selected bounds, options, refinement seeds, specimen selection and component
settings when applicable. Each history records the original file and archive
member, simulation cutoff, retained ramps, weights and excluded ramps on
the initial sampled grid. Trial-dependent elastic masks and later recovery
grids are determined by the solver. A null L-BFGS-B tolerance delegates to
the recorded SciPy version.

Choose the inputs for a repeat run according to what you want to reproduce.
Replace `RUN` with the path to the calibration directory.

- To repeat the fit from its original starting point, use
  `-pf RUN/configuration.json --fit-settings RUN/configuration.json`.
- To start a new fit from the saved coefficients with the same switches and
  bounds, use `-pf RUN/parameters.json --fit-settings RUN/configuration.json`.
- To evaluate the saved coefficients without optimizing, use
  `j2rin evaluate material` with `-cfp RUN`. Only this command accepts `-cfp`.

Omit parameter and bounds suffixes for these records. Specify the remaining
options again and keep the original CSVs, controls, aliases and solver inputs.
The configuration can contain local paths and metadata.

`-sd` replaces the output root. The log `wrapper.log` records the actual
argument tokens and resolved options. In ordinary and nested fits `-vb 0`
prints output paths and final summaries, `-vb 1` adds setup, `-vb 2`
(the default) adds progress tables and `-vb 3` adds full optimizer results
and command options. Use `-sp` to omit the option listing at level 3.
Use `-sr` to silence reader messages. Refinement reports stages separately.
`track.csv` records step, evaluation count, elapsed minutes, errors, saturation
and physical parameters. `parameters.csv` is the latest table. For reuse, read
`parameters.json`, which is replaced atomically. Its `_meta.calibration`
contains fit provenance, error and, on finalization, success and message.
A checkpoint alone does not certify convergence. Inherited calibration details
are retained in `_meta.history`. Use only finite JSON-compatible metadata.

For validation choose held-out keys with `-hk` and pass the run directory via
`-cfp` to `j2rin evaluate material`. This loads JSON first and supports
the last complete record in a legacy `parameters.txt` if JSON is absent.
Do not combine `-cfp` with `-pf`. Inspect individual histories, especially
reversals and omitted ramps.

Hybrid and nested fits each yield one selected set of coefficients. Use
`j2rin evaluate material` as above to check the stress–strain response.
To check force–displacement curves for the same coefficients, use
[`j2rin evaluate component`](#component-replay-and-calibration). For CSV
replay, point `-sd` to the matching results and omit `--run` and `-pf`.

**Verify which coefficients produced the component curves.** Calibration
trials share the `abq/` directory inside the run. Its last CSVs and output
databases can come from a different trial or a finite-difference probe.
To check the selected fit, use `j2rin evaluate component` with
`--run -pf RUN/parameters.json`, set `"read_existing_odbs": false` and
choose a fresh working directory with `-sd`.

The programmatic entry point `j2rin.calibrate.main(argv)` takes the strategy
as the first token of `argv` and returns an OptimizeResult. Its `x` is in
optimizer coordinates for an ordinary fit. Read physical values from the
checkpoint. Use a main guard for scripts that start worker processes.

### Plot and export material responses

By default, `j2rin evaluate material` reports scores without creating
figures. Both output options use the evaluated histories. Request either
option or combine them as in the [cyclic example](#replay-the-fitted-response).

- `--plot` writes a PDF with a summary page and a stress–strain plot for
  each history. With `--plot`, use `--skip_first_page` to omit the summary,
  `--markers` to mark simulated points, `--svgs` to save individual figures
  or `--qt_windows` to display the figures instead of writing the PDF.
- `--write_curves` writes one CSV per history with true strain (`e`), measured
  and simulated true stress (`s.exp`, `s.sim`), engineering strain (`eeng`)
  and simulated engineering stress (`seng.sim`). Values are rounded to six
  significant digits. Rounding and the first-point adjustment can affect
  scores recomputed from this CSV. Export
  requires the measured and simulated strains to agree within `0.0001`.

Use `-fd DIRECTORY` to choose the output directory. The default is the
selected calibration directory when loading a saved run, otherwise
`<results>/<dataset>/<model>/_figs/`.

### Optional local refinement

Add `--refine` to a material fit without `--con0`. Parameter bounds remain
active. The command still requires `-md`, but refinement replaces the regular
optimizer with trust-region reflective least squares. Keep the default
cutbacks or pair `--no-cutback` with `-ns` to fix the observation grid.

The initial parameter set is always included. Use `--refine-seed-suffixes`
to add records from the parameter file. For starts in a separate file, give
both `--refine-seed-file` and `--refine-seed-suffixes`. For example, append
`--refine --refine-seed-suffixes .reference` to the synthetic fit command
to try starting values of 600 and 900 ksi for `C`.

The default relative steps are `1e-5` and `1e-6`, in that order.
The first stage tries each start. Subsequent stages polish the best
calibration endpoint. `--refine-max-nfev` limits SciPy evaluations per stage
(default 200, excluding derivative probes). `--refine-lbfgsb-maxiter` sets
the confirmation budget (100, zero disables it). Consult `refinement.json`.
Workflow success means the search completed. Check `optimizer_success` and
`stationarity_met` separately. The latter requires solver success and reported
optimality at most `1e-8`. Selection uses the calibration histories alone.

## Interpret material errors

For each material history the score is the square root of the ratio of
integrated squared stress error to integrated squared measured stress.
Both integrals use the same observation weights and absolute strain increments
within each retained ramp. The reported material objective is the root mean
square of the history scores, giving each history equal weight.

The integrals use trapezoids on retained observations without bridging ramps.
`--omit_elastic_from_error` further restricts this mask. A singleton ramp adds
no length. Zero measured energy or a nonfinite result makes the score unusable.
Calibration stops on a failed evaluation. Avoid comparing archived errors
computed with different quadrature, masks or weights.

Local cutbacks retry a failed increment in smaller steps. The defaults
allow 40 consecutive subdivisions and 4,096 attempts per original interval.
Use `--integration_substeps` to test finer increments while keeping the same
scoring points. The default is one. `--no-cutback` selects the earlier path,
which may resample a history on failure.

## Component replay and calibration

`j2rin evaluate component` reads existing solver CSVs by default.
The following complete example uses three points and requires no solver.
Save this JSONC file as `specimens.jsonc` with `measured` and `results` beside it.

```jsonc
{
  "coupon": {
    "template_dir": "templates/{mknb}",
    "exp_dir": "measured",
    "glob_pattern": "*.csv",
    "xlbl": "displ",
    "ylbl": "force",
    "symmetry": false,
    "axisymmetric": true,
    "job_queue_limit": 1,
    "job_file_suffix": "_op",
    "abaqus_set": "PART-1.LOAD"
  }
}
```

Save `measured/sample.csv` as

```csv
displ,force,r
0,0,0
0.1,1,0
0.2,2,0
```

Save `results/sample_op_force_displ.csv` as

```csv
U2,RF2
0,0
0.1,1
0.2,2
```

```sh
j2rin evaluate component --no-project -sd results -df coupon -mknb CV2 --component-settings specimens.jsonc --header
```

The specimen error (`sample`) and overall error (`φ`) should both be zero.
Add `--plot` to write `component curves.pdf`
in the `-sd` directory. Use `-pn NAME.pdf` to change the report filename.
With or without a plot, `--write_curves` saves `<specimen>_curve_data.csv`
with aligned displacement (`u`), simulated force (`f.sim`) and interpolated
measured force (`f.exp`).

### Prepare component data

Paths inside the component settings file are relative to that file.
Use consistent displacement and force units across both data sources.

- **Measurements.** Supply one file per specimen in `exp_dir`. Map the
  displacement and force headers with `xlbl` and `ylbl`. The ramp column
  must be named `r`. Start at zero and increment by one at each reversal.
  Put the turning point at the start of the new ramp. Each ramp needs at
  least two samples with different first and last displacements.
- **Solver output.** In the `-sd` directory, supply one
  `<specimen><job_file_suffix>_force_displ.csv` per measured file. Include
  exactly one displacement column starting with `U` and one reaction force
  column starting with `RF`. Use distinct specimen names and avoid the
  reserved score headers `Data`, `Parameters` and `φ`.
- **Symmetry.** Setting `symmetry` to `true` doubles the simulated displacement
  and, for non-axisymmetric models, quadruples the simulated force.

### Interpret component errors

For each specimen, divide the integral of squared force differences by the
integral of squared interpolated measured force. The specimen error is the
square root of this ratio. Both integrals use absolute increments of simulated
displacement. The overall error `φ` is the root mean square of the specimen
errors, with equal weight per specimen.

The scorer detects simulated reversals with prominence 0.001 in the supplied displacement unit,
interpolates measured force ramp by ramp, holds endpoint forces outside the
experimental range, then integrates over the concatenated simulated path.
Within each measured ramp the direction follows its endpoints. Interpolation
keeps samples at the running displacement maximum in that direction, including
ties. A small retreat is skipped until the previous extreme is reached again.
A noisy measured trace used as its own simulation can therefore score above
zero. Inspect the ramp labels, repeated displacements and reversals before
interpreting small differences between fits.

**Check coverage before comparing scores.** The scorer warns when the
simulation omits a measured ramp or does not span its measured displacement
range. For this diagnostic each turning point belongs to both adjacent
ramps. Bounds that round to the same normal single-precision value are
indistinguishable in an Abaqus single-precision displacement field. The
integral retains the original input precision and ramp assignments.
If the computed curve above stops after `0.1,1`, the reported error is still
zero. The last half of the measured displacement range contributed nothing.
With `--plot`, the PDF flags affected specimens on the summary and curve pages. When
calling `j2rin.evaluation.component.main` in Python, inspect
`scores.attrs["coverage_issues"]` on the returned score Series. The CSV
score columns stay the same.
Coverage checks cannot certify that reversals refer to the same physical
events. Inspect the curves and the job status, even for a zero score.

### Abaqus input requirements

CSV replay needs no Abaqus installation. For a new job, supply a trusted
Abaqus input deck (the text `.inp` file containing the mesh, sections,
constraints, step and output requests). The model key expands in
`template_dir`. Use one `*<specimen>.inp` per selected specimen and a
separate work directory for each independent run. For memory models, place
exactly one compatible `.for` or `.f90` source file in the template directory.

For `CM2`, copy `abaqus/cm2.f90` from the GitHub repository into the same
directory as the input decks. With `"template_dir": "templates/{mknb}"`,
this is `templates/NLK2pq_NLIpq/`. The Python distributions omit the Fortran
source. Abaqus/Standard needs a configured Fortran compiler to build it.

The supplied UMAT uses two backstresses. The input writer supplies 20 material
constants, 28 state variables and two user output variables. Use elements with
three direct stress components and either one or three shear components.
The routine uses Windows paths for its diagnostic logs.

**Match the material definition to the source file.** The repository’s
`cm2.f90` expects `Do` and `Dinf`. The `numerical/CM.f90` file in the
[coupon archive](https://doi.org/10.5281/zenodo.22087404) uses `ainf` and
`binf` in those positions and requires 33 state variables. Regenerate the
material definition if you switch routines. Do not reuse the same
`*User Material` and `*Depvar` blocks.

For other memory models, supply a compatible CM or YP routine with the
correct backstress count and property layout. `LV` and `CVn` use Abaqus
combined hardening. Their generated material cards specify `*Density` as
`2.836e-04`. Verify the unit system before using density-dependent loads.
The input writer has no mapping for `LK`.

- Use one material, a single named `*Amplitude,` and a single `*Step,`.
  The writer replaces the material data, amplitude values and static step
  settings in a copy, using `nlgeom=YES`. Preserve the `**` comment separators
  after the material and static step data.
- The amplitude starts at zero, passes through the displacement at the start
  of each new ramp and ends at the last measured displacement. `symmetry`
  halves these prescribed displacements.
- Apply the amplitude to axial displacement with a unit multiplier. For
  example, `*Boundary, amplitude=PullHistory` followed by
  `Set-LoadingEdge, 2, 2, 1.` directly prescribes U2 on that edge.
  The template defines the restraints and connects the amplitude to the
  boundary. The program leaves those definitions in place.
- For generalized axisymmetric elements such as `CGAX8R`, twist uses
  [degree of freedom 5](https://docs.software.vt.edu/abaqusv2026/English/SIMACAEELMRefMap/simaelm-r-axisymelem.htm).
  Check that the restraints remove rigid rotation while allowing the intended
  deformation. Inspect the job diagnostics for inactive degrees of freedom
  and singularities even if the analysis completes.
- Set `abaqus_set` to the assembly node set or `INSTANCE.SET` carrying
  the reaction. Request nodal **field** outputs `U` and `RF`. The reader takes
  U2 from the first node and sums RF2 over the set. Verify uniform U2 and
  use only the nodes that carry the reaction. If a coupling transfers the
  load to a reference point, check the output on that point.
- For a new job supply `-pf` or a material preset for the dataset and model.
  The command saves the coefficients after scoring the new curves.
  `--field_output` replaces the entire block from `** OUTPUT REQUESTS`
  through `*End Step` in the working copy. To retain custom requests,
  include the required nodal fields in the template and omit this flag.
- With `"read_existing_odbs": true`, `--run` uses Abaqus to extract existing
  databases. This mode rejects `-pf` and `--field_output` and leaves any
  saved parameter record intact. Verify the original inputs separately
  before attributing these curves to a saved fit. New jobs and extractions fail if the
  expected output still has the previous file identity, size and timestamp.
- The YP serializer checks array sizes and coefficient order. Some external
  routines set a bounding modulus `Hbsurf` or a separate reversal rate
  `b_short` in the source. Recognized declarations produce a warning.
  The Python model uses a flat plateau and the same `b_st` through the short stage. Compare
  the equations and units before using one fit with a different routine.

### Component and nested calibration

Each calibration trial requires a new parameter-dependent response.
Disable `read_existing_odbs` for `j2rin calibrate`. The optional component fields
`excludes` and `excludes_nested` list substrings to omit from specimen names.
Supply the component file in the project or via `--component-settings`.
For hybrid and nested fits, `-df` selects both the component settings key
and the material dataset. `-dfp` changes only the material history directory.

The calibration help examples assume a configured Abaqus study. Supply
your own `cv2.jsonc` with `CV2` parameters, switches and bounds, and replace
the replay example’s paths and node set in `specimens.jsonc` with values for
your model. The supplied `examples/fit.jsonc` is for `LK`.

- `j2rin calibrate component` minimizes the RMS of specimen force errors. `-hk` and
  `-hko` include or omit exact component specimen names after configured exclusions.
  Material aliases do not apply.
- `j2rin calibrate hybrid` minimizes the sum of material and component errors.
  `-hk` and `-hko` select material histories. The component file controls
  specimen selection.
- `j2rin calibrate nested` minimizes component error in a bounded search
  over saturation stress. A constrained material fit supplies each new
  trial's parameters. Select material histories as for hybrid calibration.
  Nested calibration uses `excludes_nested`.

Nested fits require `-md tco` and `--ssbounds LOWER UPPER`. A zero
bound uses the starting material's saturated stress and scores those
coefficients before optimization. The bounds must then be finite and
increasing. The inner constraint at target `x` is the interval
`[x - conoff, x + conoff]`. Omit `--con0`, which would supply a second
target. The bounded scalar search compares component scores. A repeated
target reuses the original score, coefficients and fit provenance.

Use `-il` and `-fl` for each inner fit. `-ilo` controls the outer search
(default 100) and `-flo` limits distinct scored targets, including a starting
point requested by a zero bound. An empty `_terminate` file stops only the
current inner solve at its next callback and is consumed. An empty
`_terminate_outer` stops the search before the next new target. On an outer
budget or file stop the best scored target is saved with `success=false`.
Stopping before any scored target produces an error.

**Nested consistency check.** If an inner solve has not converged, compare
its final material objective with the median of the last three accepted
inner objectives, using however many are available. A rise of **more than
10%** triggers a recovery check. A converged fit can legitimately have a
higher material error at another saturation target, so it never starts
this check. To change the allowed rise, supply `--inner-objective-rtol`
as a nonnegative fraction (default `0.1`).

- The first feasible inner solve supplies the initial reference. Cached
  targets and the unoptimized starting point do not enter the comparison.
- A nonconverged endpoint at or below the limit qualifies. A larger one
  is flagged `suspect` and excluded from the reference. The limit remains
  fixed for the next new solve, even if a cached stress intervenes.
- That next objective must be smaller than the suspect value and at or
  below the limit, regardless of optimizer status. Otherwise the search
  raises an error before starting another component job. If the search
  ends first, a warning and `inner_recovery_pending=true` identify the
  unresolved comparison. `unresolved_inner` records the last target, error,
  limit and termination message even if the search selected an earlier target.
  A zero reference permits only a zero objective for the consistency check.
- The check never replaces an objective or reorders component scores.
  A recovered search can still select the earlier flagged target. Review
  `inner_check` and `inner_limit` for that target even if the search succeeds.

`_track.csv` lists component error `f` and material error `f.inner` at
each scored target. Inner solves have indexed tracks, logs and parameter
files. The index starts at zero and includes any starting point in the
count. The starting point itself has no inner fit files. Inspect
`parameters.json` for the selected material, `saturation_target`, `f_inner`,
`outer_success`, `inner_success` and `inner_message` under
`parameters._meta.calibration`. An unevaluated inner optimizer has
`inner_success=null`. An infeasible or nonfinite material endpoint stops
the search before a new component job. Review each inner fit as well as the
selected target. Component and nested fits require independently verified
solver templates, model mappings and boundary conditions.

## Troubleshooting

- For missing histories check the resolved path, filename case, ZIP members
  and selected alias file. Avoid using a dataset name with unintended controls.
- For a failed return map inspect input units, admissible rates, transitions
  and the strain spacing. Refine increments on the same history before changing
  tolerances. Never compare a partial curve to a complete measured test.
- For an invalid score check nonzero measured energy, exclusions, weights and
  remaining ramp lengths. For unstable derivatives compare several perturbation
  sizes away from yield and reversal events.
- An invalid command returns a nonzero status. Review the error and the saved
  optimizer message even if output files exist. Use `--help` on the relevant
  command for all option names, accepted values and defaults.
