"""Cyclopts command-line inputs and path resolution for supported workflows."""

import math
import os
import re
from argparse import Namespace
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal
from zipfile import BadZipFile, ZipFile

from cyclopts import Group, Parameter, Token, convert, validators

from j2rin import config
from j2rin.common import misc
from j2rin.common.command import CommandSpec, cli_error, select_workflow
from j2rin.common.history_aliases import ALIAS_PATTERN, load_aliases
from j2rin.common.mappings import (
    CONFIGURATION_FILE,
    JSONC_SUFFIX,
    require_jsonc,
    validate_fit_settings_path,
)
from j2rin.common.parameters import param_dict_from_parameters_dot_txt
from j2rin.common.reader import ARCHIVE_SUFFIX, TEMPORARY_PREFIX, history_sources
from j2rin.model.mat import resolve_model, resolve_model_key
from j2rin.project import PROJECT_FILE, resolve_project_options

# Relative input and output paths
LOG_DIRECTORY = "_logs"
FIGURE_DIRECTORY = "_figs"
CONSOLE_LOG = "console.log"
WRAPPER_LOG = "wrapper.log"
EXAMPLE_DIRECTORY = Path("examples") / "tension"
EXAMPLE_PARAMETERS = (EXAMPLE_DIRECTORY / "fit.jsonc").as_posix()
EXAMPLE_INPUTS = (
    f"--no-project -df synthetic -dfp {EXAMPLE_DIRECTORY.as_posix()} -mknb LK -hk tension"
)
EXAMPLE_SIMULATION = f"{EXAMPLE_INPUTS} -ns -pf {EXAMPLE_PARAMETERS}"

# Command-line aliases
METHOD_ALIASES = {"tco": "trust_constr", "nm": "nelder_mead"}


def _integer(type_: type, tokens: Sequence[Token]) -> int:
    # Cyclopts accepts fractional tokens for int. Solver counts must stay exact integers.
    return convert(type_, [str(int(tokens[0].value))])


def _last_sequence(type_: type, tokens: Sequence[Token]) -> list[str] | list[float]:
    # Repeating a history/constraint option replaces its previous values.
    start = max(index for index, token in enumerate(tokens) if token.index == 0)
    return convert(type_, tokens[start:])


Integer = Annotated[int, Parameter(converter=_integer)]
PositiveFloat = Annotated[float, Parameter(validator=validators.Number(gt=0, lt=float("inf")))]
PositiveInt = Annotated[Integer, Parameter(validator=validators.Number(gte=1))]
FloatPair = tuple[float, float]
HistoryKeys = Annotated[
    list[str],
    Parameter(consume_multiple=(1, None), converter=_last_sequence),
]

DATA_OPTIONS = Group("Data and model", sort_key=10)
_HISTORY_OPTIONS = Group("History selection and sampling", sort_key=20)
_WORKFLOW_OPTIONS = Group("Calibration workflow", sort_key=30)
# Existing comparison workflows remain callable but are omitted from public help.
_METRIC_OPTIONS = Group("Metrics", show=False)
_PARAMETER_OPTIONS = Group("Parameters and scaling", sort_key=40)
_OPTIMIZER_OPTIONS = Group("Optimization and differences", sort_key=50)
_CONSTRAINT_OPTIONS = Group("Saturation constraints and nesting", sort_key=60)
_SIMULATION_OPTIONS = Group("Simulation and recovery", sort_key=70)
_PLOT_OPTIONS = Group("Plotting and export", sort_key=80)
_OUTPUT_OPTIONS = Group("Output", sort_key=90)
_LOGGING_OPTIONS = Group("Logging and verbosity", sort_key=100)

# Validation groups are independent of the visible help sections.
_HISTORY_SELECTION = Group(validator=validators.mutually_exclusive)
_RECOVERY = Group(validator=validators.mutually_exclusive)
_PARAMETER_SOURCE = Group(validator=validators.mutually_exclusive)
_METRICS = Group(validator=validators.mutually_exclusive)
_STREAM_LAYOUT = Group(validator=validators.mutually_exclusive)
_SOLVER_OVERRIDES = (
    "integration_substeps",
    "j_iter_max",
    "k_iter_max",
    "j_iter_tol",
    "k_iter_tol",
    "surf_tol",
)


def _column_names(*names: str) -> str:
    """Mark each configured CSV column as a separate literal in help text."""
    return ", ".join(f"`{name}`" for name in names)


@dataclass(kw_only=True)
class ProjectOptions:
    """Select a JSONC study file or bypass project discovery."""

    project: Annotated[
        Path | None,
        Parameter(
            help=f"Project file. Defaults to `{PROJECT_FILE}` in the working directory. "
            "Paths inside the file use its directory. Explicit options override project settings.",
            group=DATA_OPTIONS,
        ),
    ] = None
    no_project: Annotated[
        bool,
        Parameter(
            name="--no-project",
            help="Skip project discovery. Incompatible with `--project`.",
            group=DATA_OPTIONS,
        ),
    ] = False


@dataclass(kw_only=True)
class _CommonOptions(ProjectOptions):
    """Select the dataset, retained histories and loading protocol."""

    controls: Annotated[
        Path | None,
        Parameter(
            help="JSONC history limits, exclusions and weights. Overrides project controls. "
            "Defaults to unit weights and no exclusions without a controls file.",
            group=_HISTORY_OPTIONS,
        ),
    ] = None
    alias: Annotated[
        bool,
        Parameter(
            name="--alias",
            help="Treat `-hk` values as aliases, skipping the initial raw-history-key check. "
            f"Use `-af` if supplied. Otherwise discover `{ALIAS_PATTERN}` in history ZIPs, "
            "then `data/<-df>`, then `-dfp`. Requires an alias file to be found.",
            group=_HISTORY_OPTIONS,
        ),
    ] = False
    history_aliases: Annotated[
        Path | None,
        Parameter(
            name="--alias-file",
            alias=("-af", "--history_aliases"),
            help="JSONC mapping of original history keys to aliases. Select aliases with "
            "`-hk`/`-hko` while reading original files and retaining their history controls. "
            "Absolute paths are used directly. Relative paths are tried under `-dfp`, "
            "then `data/<-df>`, then the project root.",
            group=_HISTORY_OPTIONS,
        ),
    ] = None
    # Keep runtime namespace/record keys stable while naming the public CLI explicitly.
    data_folder: Annotated[
        str,
        Parameter(
            name="--data_folder_name",
            alias="-df",
            help="Dataset name used for presets and output. Histories default to `data/<name>` "
            "under the working directory or `<project data>/<name>` with a project.",
            group=DATA_OPTIONS,
        ),
    ]

    data_folder_path: Annotated[
        Path | None,
        Parameter(
            alias="-dfp",
            help="Directory of CSV or ZIP histories. "
            f"True strain as a fraction ({_column_names(config.XC, *config.XC_FALLBACKS)}), "
            f"true stress in ksi ({_column_names(config.YC, *config.YC_FALLBACKS)}), "
            f"optional ramp index (`{config.RC}`) and time in seconds "
            f"({_column_names(config.TC, *config.TC_FALLBACKS)}). "
            "Relative paths are tried under `data/<-df>`, then `data`, then the project root.",
            group=DATA_OPTIONS,
        ),
    ] = None

    mknb: Annotated[
        str,
        Parameter(
            alias="-mknb",
            help="Case-sensitive model key or alias, e.g. `NLK2p`, `CV2`, `YPB2`. "
            "See Model keys and aliases in the workflow guide.",
            group=DATA_OPTIONS,
        ),
    ]

    history_controls_model: Annotated[
        str | None,
        Parameter(
            help="Use this model's history exclusions/weights without changing the material model.",
            group=DATA_OPTIONS,
        ),
    ] = None

    hk: Annotated[
        HistoryKeys,
        Parameter(
            name="-hk",
            group=(_HISTORY_OPTIONS, _HISTORY_SELECTION),
            help="History keys to include in the supplied order. With `-af` or `--alias`, use aliases. "
            f"Without either option, missing keys trigger a search for `{ALIAS_PATTERN}` in history ZIPs, "
            "then `data/<-df>`, then `-dfp`. Defaults to all histories except `-hko`.",
        ),
    ] = field(default_factory=list)

    hko: Annotated[
        HistoryKeys,
        Parameter(
            name="-hko",
            group=(_HISTORY_OPTIONS, _HISTORY_SELECTION),
            help="History keys to omit (aliases when `-af` or `--alias` is supplied). Mutually exclusive "
            "with `-hk`. Without `--alias`, automatic alias discovery applies only to `-hk`.",
        ),
    ] = field(default_factory=list)

    dsd: Annotated[
        PositiveFloat,
        Parameter(
            name="--dsd",
            alias="-d",
            help="Down-sampling density multiplier. Larger values use more points.",
            group=_HISTORY_OPTIONS,
        ),
    ] = 1.0

    extra_ramps: Annotated[
        Integer,
        Parameter(
            alias="-xr",
            help="Offset added to configured simulation ramp limits. Fixed limits are unchanged.",
            group=_HISTORY_OPTIONS,
        ),
    ] = 0

    no_sample: Annotated[
        bool,
        Parameter(
            alias="-ns",
            help="Skip interpolation and density selection for measured histories. "
            "Repeated timestamps and configured exclusions are still filtered.",
            group=_HISTORY_OPTIONS,
        ),
    ] = False

    ignore_exclusions: Annotated[
        bool,
        Parameter(
            alias="-ix",
            help="Ignore configured history exclusions from simulation and error scoring.",
            group=_HISTORY_OPTIONS,
        ),
    ] = False

    ignore_weights: Annotated[
        bool,
        Parameter(
            alias="-iw",
            help="Use unit error weights for every history point, ignoring configured ramp weights.",
            group=_HISTORY_OPTIONS,
        ),
    ] = False

    silent_parser: Annotated[
        bool,
        Parameter(
            alias="-sp",
            help="Suppress printing the resolved command-line arguments.",
            group=_LOGGING_OPTIONS,
        ),
    ] = False

    silent_reader: Annotated[
        bool,
        Parameter(
            alias="-sr",
            help="Suppress history-loading and sampling progress. Data warnings remain visible.",
            group=_LOGGING_OPTIONS,
        ),
    ] = False


DifferenceStep = Annotated[
    PositiveFloat,
    Parameter(
        alias="-e",
        help="Finite-difference step in optimization coordinates.",
        group=_OPTIMIZER_OPTIONS,
    ),
]


@dataclass(kw_only=True)
class _SimulationOptions(_CommonOptions):
    """Add physical coefficients and constitutive integration controls."""

    materials: Annotated[
        Path | None,
        Parameter(
            help="JSONC catalog of dataset and model presets and calibration defaults. "
            "Overrides project materials. `-pf` overrides just the starting parameters.",
            group=_PARAMETER_OPTIONS,
        ),
    ] = None
    param_suffix: Annotated[
        str,
        Parameter(
            alias="-px",
            help="Parameter record suffix, including any leading period. "
            "For example, `.G1` reads `parameters.G1`. Defaults to `parameters`.",
            group=_PARAMETER_OPTIONS,
        ),
    ] = ""

    param_file: Annotated[
        str | None,
        Parameter(
            alias="-pf",
            help="JSONC or JSON parameter file keyed by `parameters<suffix>`. "
            "Legacy `.py` inputs must contain a literal dictionary or a single "
            "`master` assignment. Python code is never executed.",
            group=_PARAMETER_OPTIONS,
        ),
    ] = None

    silent_simulator: Annotated[
        bool,
        Parameter(
            alias="-ss",
            help="Suppress per-history simulation progress and error summaries.",
            group=_LOGGING_OPTIONS,
        ),
    ] = False

    n_cpu: Annotated[
        PositiveInt,
        Parameter(
            alias="-nc",
            help="Worker processes for independent material-history simulations.",
            group=_SIMULATION_OPTIONS,
        ),
    ] = 1

    eps: DifferenceStep = 1e-7

    omit_elastic_from_error: Annotated[
        bool,
        Parameter(
            help="Exclude points classified as elastic from the objective error.",
            group=_HISTORY_OPTIONS,
        ),
    ] = False

    integration_substeps: Annotated[
        PositiveInt | None,
        Parameter(
            help="Integration subdivisions per scoring interval (runtime default `1`).",
            group=_SIMULATION_OPTIONS,
        ),
    ] = None

    j_iter_max: Annotated[
        PositiveInt | None,
        Parameter(
            help=f"Transverse equilibrium iteration limit (runtime default `{config.J_ITER_MAX}`).",
            group=_SIMULATION_OPTIONS,
        ),
    ] = None

    j_iter_tol: Annotated[
        PositiveFloat | None,
        Parameter(
            help=f"Transverse equilibrium residual tolerance (runtime default `{config.J_ITER_TOL:g}`).",
            group=_SIMULATION_OPTIONS,
        ),
    ] = None

    k_iter_max: Annotated[
        PositiveInt | None,
        Parameter(
            help=f"Return map iteration limit (runtime default `{config.K_ITER_MAX}`).",
            group=_SIMULATION_OPTIONS,
        ),
    ] = None

    k_iter_tol: Annotated[
        PositiveFloat | None,
        Parameter(
            help=f"Return map residual tolerance (runtime default `{config.K_ITER_TOL:g}`).",
            group=_SIMULATION_OPTIONS,
        ),
    ] = None

    surf_tol: Annotated[
        PositiveFloat | None,
        Parameter(
            help=f"Memory-radius tolerance for the YP transition (runtime default `{config.SURF_TOL:g}`).",
            group=_SIMULATION_OPTIONS,
        ),
    ] = None

    cutback: Annotated[
        bool,
        Parameter(
            group=(_SIMULATION_OPTIONS, _RECOVERY),
            help="Bisect failed increments and localize YP transitions by default "
            "on a private integration grid. Preserve scoring nodes during solver recovery.",
        ),
    ] = True

    no_cutback: Annotated[
        bool,
        Parameter(
            name=("--no-cutback", "--no_cutback"),
            group=(_SIMULATION_OPTIONS, _RECOVERY),
            help="Use legacy integration and history-resampling recovery instead of local cutbacks.",
        ),
    ] = False

    cutback_max_depth: Annotated[
        PositiveInt,
        Parameter(
            name=("--cutback_max_repeats", "--cutback-max-repeats"),
            validator=validators.Number(gte=1, lte=60),
            help="Limit on consecutive subdivisions of an increment (integer 1 to 60). "
            "Each failure retry halves the increment (0.5). Also caps YP event-search refinements.",
            group=_SIMULATION_OPTIONS,
        ),
    ] = 40

    cutback_max_steps: Annotated[
        PositiveInt,
        Parameter(
            name=("--cutback_max_steps", "--cutback-max-steps"),
            help="Total solve-attempt budget per original strain interval (positive integer), "
            "counting accepted steps, failed trials, and YP event-search probes.",
            group=_SIMULATION_OPTIONS,
        ),
    ] = 4096

    cutback_min_fraction: Annotated[
        PositiveFloat,
        Parameter(
            name=("--cutback_min_fraction", "--cutback-min-fraction"),
            validator=validators.Number(gt=0, lt=1),
            help="Minimum failed-step retry size divided by the original strain increment "
            "(`0 < fraction < 1`). Also sets the minimum YP search-bracket width fraction. "
            "YP searches use variable reductions, so the repeat limit does not replace this floor. "
            "Always active. Event steps may be smaller.",
            group=_SIMULATION_OPTIONS,
        ),
    ] = 2.0**-60

    cutback_event_tol: Annotated[
        PositiveFloat,
        Parameter(
            name=("--cutback_event_tol", "--cutback-event-tol"),
            help="YP models only: maximum accepted overshoot `q - (q_tr + surf_tol)` before "
            "the short-to-long transition is committed. Positive tolerance in memory-radius "
            "units. Smaller values require a finer event search.",
            group=_SIMULATION_OPTIONS,
        ),
    ] = 1e-12


FitSettings = Annotated[
    Path | None,
    Parameter(
        name="--fit-settings",
        help=f"Fit settings (`{JSONC_SUFFIX}`) or a saved `{CONFIGURATION_FILE}`. "
        "Include `switches` and `boundaries`. Provide a boolean and `[lower, upper]` pair per "
        "coefficient. Use `null` for an open bound. Overrides catalog settings. "
        "Required without catalog fit settings. May reference the same file as `--param_file`.",
        group=_PARAMETER_OPTIONS,
    ),
]


@dataclass(kw_only=True)
class _EvaluateOptions(_SimulationOptions):
    """Select material coefficients, curve outputs and sensitivity diagnostics."""

    logloc: Annotated[
        Path | None,
        Parameter(
            help="Simulation log directory. Defaults to `<results>/<dataset>/<model>/_logs`.",
            group=_OUTPUT_OPTIONS,
        ),
    ] = None
    calibration_folder_path: Annotated[
        Path | None,
        Parameter(
            alias="-cfp",
            group=(_PARAMETER_OPTIONS, _PARAMETER_SOURCE),
            help="Load the latest `parameters.json` (or legacy `parameters.txt`) from this calibration directory. Excludes `--param_file`.",
        ),
    ] = None
    calibration_folder_name: Annotated[
        str | None,
        Parameter(
            alias="-cfn",
            group=(_PARAMETER_OPTIONS, _PARAMETER_SOURCE),
            help="Find a uniquely named run under the results directory and load its `parameters.json` (or legacy `parameters.txt`).",
        ),
    ] = None
    fig_directory: Annotated[
        Path | None,
        Parameter(
            alias="-fd",
            help="Write figures and exported curves here. Defaults to the workflow output folder.",
            group=_OUTPUT_OPTIONS,
        ),
    ] = None
    plot: Annotated[
        bool,
        Parameter(
            help="Plot evaluated stress-strain histories in a PDF report. Use `--write_curves` independently for CSV output.",
            group=_PLOT_OPTIONS,
        ),
    ] = False
    skip_first_page: Annotated[
        bool,
        Parameter(
            help="Omit the parameter, error, and history-weight summary page from the plots.",
            group=_PLOT_OPTIONS,
        ),
    ] = False
    markers: Annotated[
        bool, Parameter(help="Draw markers at simulated stress-strain points.", group=_PLOT_OPTIONS)
    ] = False
    marker_size: Annotated[
        PositiveFloat | None,
        Parameter(
            help="Set the simulation marker size in points and enable markers (default `1.5`).",
            group=_PLOT_OPTIONS,
        ),
    ] = None
    svgs: Annotated[
        bool,
        Parameter(
            help="Also save each plot as an SVG in a subdirectory of the figure directory.",
            group=_PLOT_OPTIONS,
        ),
    ] = False
    write_curves: Annotated[
        bool,
        Parameter(
            alias="-wc",
            help="Export aligned experimental and simulated curves, including engineering measures, to CSV files.",
            group=_PLOT_OPTIONS,
        ),
    ] = False
    qt_windows: Annotated[
        bool,
        Parameter(
            alias="-qt",
            help="Display figures in interactive windows instead of writing the PDF report.",
            group=_PLOT_OPTIONS,
        ),
    ] = False
    fit_settings: Annotated[FitSettings, Parameter(show=False)] = None
    eps: Annotated[DifferenceStep, Parameter(show=False)] = _SimulationOptions.eps
    log_simulator_dataframes: Annotated[
        bool,
        Parameter(
            alias="-lsdf",
            help="Save aligned experimental/simulated histories to `<logloc>/_simulator_log/dataframes.zip` during ordinary evaluation.",
            group=_OUTPUT_OPTIONS,
        ),
    ] = False
    metrics: Annotated[
        bool,
        Parameter(
            group=(_METRIC_OPTIONS, _METRICS),
            help="Compare two parameter sets on the same histories. Report the material error, "
            "parameter distances, stress differences and sensitivity diagnostics. "
            "Select the reference record with `--base_suffix`.",
        ),
    ] = False
    metrics3: Annotated[
        bool,
        Parameter(
            group=(_METRIC_OPTIONS, _METRICS),
            help="Report the material error, `relative_parameter_distance` and `stiff_mode_distance` "
            "without simulating the reference response.",
        ),
    ] = False
    metrics_table: Annotated[
        Path | None,
        Parameter(
            help="Append metrics rows to this CSV file. Metrics are also printed to the console.",
            group=_METRIC_OPTIONS,
        ),
    ] = None
    fixed_protocol: Annotated[
        bool,
        Parameter(
            help="Record protocol diagnostics. Large spectral distances are verified across finite-difference `eps` and scoring density. Use `--no_sample` to keep supplied points fixed.",
            group=_METRIC_OPTIONS,
        ),
    ] = False
    full_precision: Annotated[
        bool,
        Parameter(
            help="Write 17 significant digits to numeric CSV outputs.", group=_OUTPUT_OPTIONS
        ),
    ] = False
    spectral_output: Annotated[
        Path | None,
        Parameter(
            help="Directory for per-group full-precision spectral JSON records.",
            group=_METRIC_OPTIONS,
        ),
    ] = None
    bounded_diff: Annotated[
        bool,
        Parameter(
            help="Legacy compatibility option. Metrics perturbations no longer enforce calibration bounds.",
            group=_METRIC_OPTIONS,
        ),
    ] = False
    eigen_selection: Annotated[
        Literal["legacy", "verified"],
        Parameter(
            help="Stiff-mode selection for spectral metrics: `legacy` heuristic or `verified` positive-spectrum log-gap selector.",
            group=_METRIC_OPTIONS,
        ),
    ] = "legacy"
    eigen_min_modes: Annotated[
        PositiveInt,
        Parameter(
            help="Verified selector minimum-mode heuristic (limited by positive rank).",
            group=_METRIC_OPTIONS,
        ),
    ] = 2
    protocol_id: Annotated[
        str | None,
        Parameter(help="Identifier of the frozen study protocol.", group=_METRIC_OPTIONS),
    ] = None
    reference_id: Annotated[
        str | None,
        Parameter(help="Identifier of the frozen reference manifest.", group=_METRIC_OPTIONS),
    ] = None
    hk2: Annotated[
        HistoryKeys | None,
        Parameter(
            alias="-hk2",
            help="Additional history keys to score as `φ(cal)` in the metrics table without changing the primary history selection.",
            group=_METRIC_OPTIONS,
        ),
    ] = None
    force_metrics_header: Annotated[
        bool,
        Parameter(
            help="Write a metrics CSV header even when appending to a nonempty table.",
            group=_METRIC_OPTIONS,
        ),
    ] = False
    plot_eigenvalues: Annotated[
        bool,
        Parameter(
            help="Save a PDF of the sensitivity-matrix eigenvalues and selected mode cutoff when computing metrics.",
            group=_METRIC_OPTIONS,
        ),
    ] = False
    base_suffix: Annotated[
        str,
        Parameter(
            help="Parameter-key suffix for the reference set used by metrics, e.g. `.G1` selects `parameters.G1`.",
            group=_METRIC_OPTIONS,
        ),
    ] = ".G1"
    feature_range: Annotated[
        FloatPair | None,
        Parameter(
            alias="-fr",
            help="Lower/upper coordinates for scaling parameter bounds in sensitivity metrics. Defaults to physical coordinates.",
            group=_METRIC_OPTIONS,
        ),
    ] = None
    central_diff: Annotated[
        bool,
        Parameter(
            alias="-cdiff",
            help="Use central finite differences for response sensitivities instead of forward differences.",
            group=_METRIC_OPTIONS,
        ),
    ] = False


@dataclass(kw_only=True)
class _SampleOptions(_CommonOptions):
    """Inspect history sampling without integrating a material response."""

    mknb: Annotated[
        str,
        Parameter(
            alias="-mknb",
            help="Model key or alias (e.g. `CV2`, `CMB2`) used to select model-specific history "
            "exclusions and weights for sampling, so no simulation is run.",
            group=DATA_OPTIONS,
        ),
    ]
    history_controls_model: Annotated[
        str | None,
        Parameter(
            help="Override the model-specific history exclusions and weights selected by "
            "`--mknb` for sampling, so no simulation is run.",
            group=DATA_OPTIONS,
        ),
    ] = None
    constant_width: Annotated[
        bool,
        Parameter(
            alias="-cw",
            help="Use a fixed 4-inch width per figure or subplot instead of sizing it by the plotted strain range.",
            group=_PLOT_OPTIONS,
        ),
    ] = False
    one_curve_color: Annotated[
        bool,
        Parameter(
            alias="-occ",
            help="In the per-cycle layout, use one color for the whole cycle instead of a separate color for each loading ramp.",
            group=_PLOT_OPTIONS,
        ),
    ] = False
    one_page_per_history: Annotated[
        bool,
        Parameter(
            alias="-opp",
            help="Plot one PDF page per history, overlaying the full cycles within the "
            "configured ramp cutoffs as separate lines without markers. Histories with many "
            "cycles use a cycle-number colorbar.",
            group=_PLOT_OPTIONS,
        ),
    ] = False
    subplots: Annotated[
        bool,
        Parameter(
            help="Plot all histories in one figure/PDF page with one subplot per history "
            "and separate cycle lines without markers. Can be used alone and takes "
            "precedence over `--one_page_per_history`/`-opp`.",
            group=_PLOT_OPTIONS,
        ),
    ] = False
    sharex: Annotated[
        bool,
        Parameter(
            help="Use common strain (x-axis) limits across all histories and cycle plots.",
            group=_PLOT_OPTIONS,
        ),
    ] = False
    sharey: Annotated[
        bool,
        Parameter(
            help="Use common stress (y-axis) limits across all histories and cycle plots.",
            group=_PLOT_OPTIONS,
        ),
    ] = False
    qt_windows: Annotated[
        bool,
        Parameter(
            alias="-qt",
            help="Display sampling figures in interactive windows instead of writing a PDF.",
            group=_PLOT_OPTIONS,
        ),
    ] = False
    fig_directory: Annotated[
        Path | None,
        Parameter(
            alias="-fd",
            help="Directory for sampling PDFs. Defaults to `<results>/<dataset>`.",
            group=_OUTPUT_OPTIONS,
        ),
    ] = None


@dataclass(kw_only=True)
class _CalibrateOptions(_SimulationOptions):
    """Define the fit, its constraints and the destination for checkpoints."""

    fit_settings: FitSettings = None
    method: Annotated[
        Literal["lbfgsb", "trust_constr", "tco", "nelder_mead", "nm"],
        Parameter(
            alias="-md",
            help="Select the optimizer. Use `tco` for `trust_constr` or `nm` for `nelder_mead`.",
            group=_WORKFLOW_OPTIONS,
        ),
    ]
    bsfx: Annotated[
        str,
        Parameter(
            name="-bsfx",
            alias=("-bx", "--boundary-suffix"),
            help="Suffix selecting `boundaries<suffix>` calibration bounds in material settings.",
            group=_PARAMETER_OPTIONS,
        ),
    ] = ""
    feature_range: Annotated[
        FloatPair,
        Parameter(
            alias="-fr",
            help="Map finite parameter bounds to this optimizer range. Unbounded sides use fixed references derived from initial values without restricting optimization.",
            group=_PARAMETER_OPTIONS,
        ),
    ] = (0.1, 1.1)
    no_scale: Annotated[
        bool,
        Parameter(
            help="Optimize in physical parameter coordinates without bound scaling.",
            group=_PARAMETER_OPTIONS,
        ),
    ] = False
    central_diff: Annotated[
        bool,
        Parameter(
            alias="-cdiff",
            help="Use central finite differences where parameter bounds permit, falling back to one-sided differences.",
            group=_OPTIMIZER_OPTIONS,
        ),
    ] = False
    n_cpu_grad: Annotated[
        PositiveInt,
        Parameter(
            alias="-ng",
            help="Parallel finite-difference workers for material and nested calibration. Component/hybrid gradients run serially.",
            group=_OPTIMIZER_OPTIONS,
        ),
    ] = 1
    fev_lim: Annotated[
        PositiveInt | None,
        Parameter(
            alias="-fl",
            help="Objective evaluation limit, including finite-difference evaluations, checked at optimizer callbacks.",
            group=_OPTIMIZER_OPTIONS,
        ),
    ] = None
    iter_lim: Annotated[
        PositiveInt | None,
        Parameter(
            alias="-il",
            help="Optimizer iteration limit. In nested calibration this limits the inner fit.",
            group=_OPTIMIZER_OPTIONS,
        ),
    ] = None
    gtol: Annotated[
        PositiveFloat | None,
        Parameter(
            alias="-gtol",
            help="Gradient tolerance. Defaults to `1e-10` for `trust_constr` and SciPy's default for L-BFGS-B.",
            group=_OPTIMIZER_OPTIONS,
        ),
    ] = None
    xtol: Annotated[
        PositiveFloat,
        Parameter(
            name="-xtol",
            help="Parameter tolerance for Nelder-Mead and trust-region radius tolerance for `trust_constr`.",
            group=_OPTIMIZER_OPTIONS,
        ),
    ] = 1e-8
    ftol: Annotated[
        PositiveFloat | None,
        Parameter(
            alias="-ftol",
            help="Absolute objective tolerance for Nelder-Mead (default `1e-8`) or relative "
            "tolerance for L-BFGS-B (SciPy default).",
            group=_OPTIMIZER_OPTIONS,
        ),
    ] = None
    con0: Annotated[
        list[float] | None,
        Parameter(
            alias="-c",
            consume_multiple=(1, None),
            converter=_last_sequence,
            help="Saturated stress target or lower/upper limits in ksi. Requires `trust_constr`.",
            group=_CONSTRAINT_OPTIONS,
        ),
    ] = None
    conoff: Annotated[
        float,
        Parameter(
            alias="-co",
            help="Half-width in ksi around the specified or optimized saturation stress.",
            group=_CONSTRAINT_OPTIONS,
        ),
    ] = 0.5
    ctol: Annotated[
        float,
        Parameter(
            name="-ctol",
            help="Maximum saturated-stress constraint violation in ksi for accepting a fit.",
            group=_CONSTRAINT_OPTIONS,
        ),
    ] = 1e-3
    verbosity: Annotated[
        Literal[0, 1, 2, 3],
        Parameter(
            alias="-vb",
            converter=_integer,
            help="Console detail for ordinary and nested optimizers. `0` shows results and "
            "output paths, `1` adds setup, `2` adds progress tables, `3` adds resolved options "
            "and full optimizer results. Detailed logs are always saved.",
            group=_LOGGING_OPTIONS,
        ),
    ] = 2
    stream_directory: Annotated[
        Path | None,
        Parameter(
            alias="-sd",
            help="Override the project results directory (default `out/` when unspecified).",
            group=_OUTPUT_OPTIONS,
        ),
    ] = None
    stream_flat: Annotated[
        bool,
        Parameter(
            group=(_OUTPUT_OPTIONS, _STREAM_LAYOUT),
            help="Use one `data_folder_name_model_method_timestamp` directory beneath the output root.",
        ),
    ] = False
    stream_simple: Annotated[
        bool,
        Parameter(
            group=(_OUTPUT_OPTIONS, _STREAM_LAYOUT),
            help="Use only a timestamp directory beneath the output root.",
        ),
    ] = False
    timestamp_prefix: Annotated[
        str,
        Parameter(
            help="Text prepended to the calibration output timestamp.", group=_OUTPUT_OPTIONS
        ),
    ] = ""
    timestamp_suffix: Annotated[
        str,
        Parameter(help="Text appended to the calibration output timestamp.", group=_OUTPUT_OPTIONS),
    ] = ""


@dataclass(kw_only=True)
class _MaterialFitOptions(_CalibrateOptions):
    """Allow multistart refinement only for a material fit."""

    refine: Annotated[
        bool,
        Parameter(
            name="--refine",
            help="Refine the supplied material fit with multistart residual TRF and optional "
            "L-BFGS-B confirmation instead of the regular optimizer. Selection uses only "
            "the calibration histories.",
            group=_WORKFLOW_OPTIONS,
        ),
    ] = False
    refine_seed_file: Annotated[
        Path | None,
        Parameter(
            name="--refine-seed-file",
            help="Read the records selected by `--refine-seed-suffixes` from this JSONC or "
            "JSON file. Requires `--refine-seed-suffixes`. Defaults to `--param_file`.",
            group=_PARAMETER_OPTIONS,
        ),
    ] = None
    refine_seed_suffixes: Annotated[
        list[str],
        Parameter(
            name="--refine-seed-suffixes",
            consume_multiple=(1, None),
            converter=_last_sequence,
            help="Additional parameter record suffixes, e.g. `.G1 .G8 .G37`. The selected "
            "initial fit is always included. Fix this roster before running a comparison.",
            group=_PARAMETER_OPTIONS,
        ),
    ] = field(default_factory=list)
    refine_steps: Annotated[
        list[PositiveFloat],
        Parameter(
            name="--refine-steps",
            consume_multiple=(1, None),
            converter=_last_sequence,
            help="Relative TRF finite-difference steps: first step for each start, then "
            "polish the best calibration endpoint at the remaining steps. These do not "
            "change the absolute `--eps` used by L-BFGS-B.",
            group=_OPTIMIZER_OPTIONS,
        ),
    ] = field(default_factory=lambda: [1e-5, 1e-6])
    refine_max_nfev: Annotated[
        PositiveInt,
        Parameter(
            name="--refine-max-nfev",
            help="Maximum SciPy residual evaluations per TRF stage (excluding its "
            "finite-difference probes). The `--fev_lim` option caps total actual evaluations.",
            group=_OPTIMIZER_OPTIONS,
        ),
    ] = 200
    refine_lbfgsb_maxiter: Annotated[
        Integer,
        Parameter(
            name="--refine-lbfgsb-maxiter",
            validator=validators.Number(gte=0),
            help="L-BFGS-B confirmation iteration limit after TRF. Zero disables it.",
            group=_OPTIMIZER_OPTIONS,
        ),
    ] = 100


@dataclass(kw_only=True)
class _ComponentFitOptions(_CalibrateOptions):
    """Select the experiments and solver configuration for component responses."""

    component_settings: Annotated[
        Path | None,
        Parameter(
            name="--component-settings",
            help="JSONC file mapping dataset names to component settings. "
            "Overrides project components.",
            group=_WORKFLOW_OPTIONS,
        ),
    ] = None


@dataclass(kw_only=True)
class _NestedFitOptions(_ComponentFitOptions):
    """Control the outer saturation-stress search and inner objective check."""

    # The outer search supplies the target for each inner solve.
    con0: Annotated[list[float] | None, Parameter(parse=False)] = None
    ssbounds: Annotated[
        FloatPair,
        Parameter(
            alias="-ssb",
            help="Lower/upper saturation stresses in ksi for nested calibration. "
            "Zero selects the initial saturated stress.",
            group=_CONSTRAINT_OPTIONS,
        ),
    ]
    inner_objective_rtol: Annotated[
        float | None,
        Parameter(
            name="--inner-objective-rtol",
            help="For nested calibration, allowed fractional rise after nonconvergence "
            f"(default `{config.INNER_OBJECTIVE_RTOL:g}`). Compare with the median of the last "
            f"{config.INNER_REFERENCE_COUNT} accepted inner objectives. An excess requires a "
            "smaller, consistent value at the next solve.",
            group=_CONSTRAINT_OPTIONS,
        ),
    ] = None
    fev_lim_outer: Annotated[
        PositiveInt | None,
        Parameter(
            alias="-flo",
            help="Maximum distinct component evaluations in nested calibration.",
            group=_CONSTRAINT_OPTIONS,
        ),
    ] = None
    iter_lim_outer: Annotated[
        PositiveInt,
        Parameter(
            alias="-ilo",
            help="Iteration limit for the bounded outer saturation-stress search in nested calibration.",
            group=_CONSTRAINT_OPTIONS,
        ),
    ] = 100


_STRATEGIES = {
    "material": "Fit uniaxial stress-strain histories.",
    "component": "Fit Abaqus force-displacement responses. Use exact specimen names with `-hk` or `-hko`.",
    "hybrid": "Minimize the sum of the material and component errors.",
    "nested": "Fit components by varying saturation stress around inner material fits. "
    "Requires `trust_constr` and `--ssbounds`.",
}
_COMPONENT_EXAMPLE = (
    "-df coupon -mknb CV2 --component-settings specimens.jsonc "
    "-pf cv2.jsonc --fit-settings cv2.jsonc"
)
_FIT_SIGNATURES = {
    "material": (
        _MaterialFitOptions,
        f"{EXAMPLE_SIMULATION} --fit-settings {EXAMPLE_PARAMETERS} -md nm",
    ),
    "component": (_ComponentFitOptions, f"{_COMPONENT_EXAMPLE} -md nm"),
    "hybrid": (_ComponentFitOptions, f"{_COMPONENT_EXAMPLE} -md lbfgsb"),
    "nested": (_NestedFitOptions, f"{_COMPONENT_EXAMPLE} -md tco --ssbounds 50 100"),
}
FIT_COMMANDS = {
    strategy: CommandSpec(
        f"calibrate {strategy}",
        options,
        f"{_STRATEGIES[strategy]} Example\n\nj2rin calibrate {strategy} {example}",
    )
    for strategy, (options, example) in _FIT_SIGNATURES.items()
}
EVALUATE_MATERIAL = CommandSpec(
    "evaluate material",
    _EvaluateOptions,
    "Simulate stress-strain histories and report errors. Add `--plot` for figures or "
    "`--write_curves` for CSV files. Example from the checkout\n\n"
    f"j2rin evaluate material {EXAMPLE_SIMULATION} --plot",
)
SAMPLE = CommandSpec(
    "sample",
    _SampleOptions,
    "Inspect retained points on each loading cycle without running a simulation. "
    "Example from the checkout\n\n"
    f"j2rin sample {EXAMPLE_INPUTS}",
)


def parse_namespace(spec: CommandSpec, argv: Sequence[str] | None) -> Namespace:
    """Resolve Cyclopts values into the flat namespace expected by workflow code."""
    options = spec.parse(argv)
    values = vars(options)
    if isinstance(options, _SimulationOptions):
        if values.pop("no_cutback"):
            values["cutback"] = False
        values["param_dict_from_paramtxt"] = None
        # Absence is significant: the runtime supplies configured defaults.
        for name in _SOLVER_OVERRIDES:
            if values[name] is None:
                del values[name]
    if values.get("ssbounds") is not None:
        values["ssbounds"] = list(values["ssbounds"])
    return Namespace(**values)


def _path(value: str | Path) -> Path:
    """Expand native and Windows-style variables in portable workflow files."""
    text = os.environ.get(str(value), str(value))
    if os.name != "nt":
        text = re.sub(r"%([A-Za-z_]\w*)%", lambda m: os.environ.get(m[1], m[0]), text)
    return Path(os.path.expandvars(text)).expanduser()


def _resolve_alias_file(value: str | Path, data_path: Path, dataset_path: Path, root: Path) -> Path:
    path = _path(value)
    require_jsonc(path, "--alias-file")
    candidates = (
        [path] if path.is_absolute() else [data_path / path, dataset_path / path, root / path]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise ValueError("alias file not found; tried: " + ", ".join(map(str, candidates)))


def _discover_alias_file(data_path: Path, dataset_path: Path) -> Path | tuple[Path, str] | None:
    """Search each location in priority order, rejecting ambiguous mappings."""
    matches = []
    for path in sorted(data_path.iterdir()):
        if (
            path.is_file()
            and path.suffix.lower() == ARCHIVE_SUFFIX
            and not path.name.startswith(TEMPORARY_PREFIX)
        ):
            with ZipFile(path) as archive:
                matches.extend(
                    (path, name)
                    for name in archive.namelist()
                    if not name.endswith("/") and Path(name).match(ALIAS_PATTERN)
                )
    for location in (None, dataset_path, data_path):
        if location is not None:
            matches = sorted(p for p in location.glob(ALIAS_PATTERN) if p.is_file())
        if len(matches) > 1:
            raise ValueError(
                "multiple alias files found; choose one with --alias-file: "
                + ", ".join(map(str, matches))
            )
        if matches:
            return matches[0]
    return None


def _select_histories(args: Namespace, dataset_path: Path, root: Path) -> None:
    """Resolve aliases and reject ambiguous selections before any simulation."""
    folder = args.data_folder_path
    if not folder.is_dir():
        raise ValueError(f"data directory does not exist: {folder}")
    sources = None
    if args.history_aliases is not None:
        args.history_aliases = _resolve_alias_file(args.history_aliases, folder, dataset_path, root)
    elif args.alias:
        args.history_aliases = _discover_alias_file(folder, dataset_path)
        if args.history_aliases is None:
            raise ValueError(
                f"--alias requires an alias file: no {ALIAS_PATTERN} found in history ZIPs, "
                "data/<-df>, or -dfp; specify --alias-file"
            )
    else:
        sources = history_sources(folder)
        if args.hk and set(args.hk) - sources.keys():
            args.history_aliases = _discover_alias_file(folder, dataset_path)
            if args.history_aliases is not None:
                aliases = load_aliases(args.history_aliases)
                args.hk = [aliases.get(key, key) for key in args.hk]
                if getattr(args, "hk2", None):
                    args.hk2 = [aliases.get(key, key) for key in args.hk2]
    if args.history_aliases is not None:
        sources = history_sources(folder, args.history_aliases)
    for keys in (args.hk, args.hko, getattr(args, "hk2", None) or []):
        missing = set(keys) - sources.keys()
        if missing:
            raise ValueError(f"unknown history keys: {', '.join(sorted(missing))}")
        if len(set(keys)) != len(keys):
            raise ValueError("history keys must be distinct within each selection")
    args.hk = args.hk or [key for key in sources if key not in args.hko]
    if not args.hk:
        raise ValueError("no histories selected")


def _check_name(value: str, option: str) -> None:
    """Keep dataset and generated output identifiers within their parent paths."""
    if not value or value in {".", ".."} or re.search(r'[<>:"/\\|?*\x00-\x1f]', value):
        cli_error(f"{option} must be a single filename component, got {value!r}")


def _resolve(args: Namespace) -> Namespace:
    """Resolve data, models, and shared controls without creating output directories."""
    _check_name(args.data_folder, "--data_folder_name")
    if getattr(args, "param_suffix", None):
        _check_name(args.param_suffix, "--param_suffix")
    try:
        args.mknb = resolve_model_key(args.mknb)
        args.mkg = re.sub(r"\d+", "", args.mknb)
        resolve_model(args.mkg)
        if args.history_controls_model is not None:
            args.history_controls_model = resolve_model_key(args.history_controls_model)
            resolve_model(re.sub(r"\d+", "", args.history_controls_model))
    except ValueError as error:
        cli_error(str(error))
    try:
        project = resolve_project_options(args)
    except (OSError, ValueError) as error:
        cli_error(str(error))
    args.results_root = project.results
    dataset_path = project.data / args.data_folder
    path = _path(args.data_folder_path) if args.data_folder_path else None
    args.data_folder_path = project.histories(args.data_folder, path)
    if not getattr(args, "component", False):
        try:
            _select_histories(args, dataset_path, project.root)
        except (OSError, ValueError, BadZipFile) as error:
            cli_error(str(error))
    if getattr(args, "fit_settings", None) is not None:
        if not (args.calibration_mode or args.metrics or args.metrics3):
            cli_error("--fit-settings requires calibration, --metrics, or --metrics3")
        args.fit_settings = _path(args.fit_settings).resolve()
        try:
            validate_fit_settings_path(args.fit_settings)
        except ValueError as error:
            cli_error(str(error))
        if not args.fit_settings.is_file():
            cli_error(f"--fit-settings file does not exist: {args.fit_settings}")
    if getattr(args, "feature_range", None) is not None:
        low, high = args.feature_range
        if not float("-inf") < low < high < float("inf"):
            cli_error("feature_range must contain two finite increasing values")
        args.feature_range = (low, high)
    return args


def sim_space(argv: Sequence[str] | None = None, *, silent: bool = False) -> Namespace:
    """Resolve input data, parameters, and destinations for evaluation or plotting.

    Args:
        argv: Argument tokens excluding the program name. Defaults to the command line.
        silent: Suppress the resolved options summary.

    Returns:
        Workflow namespace. Directory creation is deferred until output is written.

    Raises:
        SystemExit: Status 0 for help or 2 for invalid input.
    """
    args = parse_namespace(EVALUATE_MATERIAL, argv)
    if args.marker_size is None:
        args.marker_size = 1.5
    else:
        args.markers = True
    if not args.plot and (args.markers or args.svgs or args.qt_windows or args.skip_first_page):
        cli_error(
            "--markers, --marker_size, --svgs, --qt_windows and --skip_first_page require --plot"
        )
    args.calibration_mode = False
    _resolve(args)
    output_root = args.results_root
    if args.calibration_folder_name:
        _check_name(args.calibration_folder_name, "--calibration_folder_name")
        matches = [p for p in output_root.rglob(args.calibration_folder_name) if p.is_dir()]
        if len(matches) != 1:
            cli_error("calibration_folder_name must match exactly one output directory")
        args.calibration_folder_path = matches[0]
    if args.calibration_folder_path:
        if args.param_file:
            cli_error("choose a parameter file or a calibration directory")
        args.calibration_folder_path = _path(args.calibration_folder_path)
        try:
            args.param_dict_from_paramtxt = param_dict_from_parameters_dot_txt(
                args.calibration_folder_path
            )
        except (OSError, ValueError) as error:
            cli_error(str(error))
        args.fig_directory = args.fig_directory or args.calibration_folder_path
    output = output_root / args.data_folder / args.mknb
    args.logloc = _path(args.logloc) if args.logloc else output / LOG_DIRECTORY
    if args.plot or args.write_curves:
        args.fig_directory = (
            _path(args.fig_directory) if args.fig_directory else output / FIGURE_DIRECTORY
        )
    if not silent and not args.silent_parser:
        print(misc.namespace_to_string(args))
    return args


def no_sim_space(argv: Sequence[str] | None = None, *, silent: bool = False) -> Namespace:
    """Resolve sampling and plotting controls without simulating a material.

    Args:
        argv: Argument tokens excluding the program name. Defaults to the command line.
        silent: Suppress the resolved options summary.

    Returns:
        Workflow namespace with the selected history keys and figure directory.

    Raises:
        SystemExit: Status 0 for help or 2 for invalid input.
    """
    args = parse_namespace(SAMPLE, argv)
    args.calibration_mode = False
    _resolve(args)
    args.fig_directory = (
        _path(args.fig_directory) if args.fig_directory else args.results_root / args.data_folder
    )
    args.save_plot = not args.qt_windows
    if not silent and not args.silent_parser:
        print(misc.namespace_to_string(args))
    return args


def _validate_refinement(args: Namespace) -> None:
    """Validate optional multistart seeds before any output is created."""
    if args.refine and args.con0 is not None:
        cli_error("--refine supports unconstrained material-history calibration only")
    if not args.refine and (args.refine_seed_file or args.refine_seed_suffixes):
        cli_error("refinement seeds require --refine")
    if args.refine_seed_file is not None and not args.refine_seed_suffixes:
        cli_error("--refine-seed-file requires --refine-seed-suffixes")
    if len(set(args.refine_seed_suffixes)) != len(args.refine_seed_suffixes):
        cli_error("--refine-seed-suffixes must be distinct")
    if args.refine_seed_file is not None:
        args.refine_seed_file = _path(args.refine_seed_file).resolve()
        if not args.refine_seed_file.is_file():
            cli_error(f"Refinement seed file does not exist: {args.refine_seed_file}")


def calibrate_space(argv: Sequence[str] | None = None, *, silent: bool = False) -> Namespace:
    """Resolve material and component calibration arguments.

    Args:
        argv: Required strategy followed by options. Defaults to the command line.
        silent: Suppress the resolved options summary.

    Returns:
        Namespace with canonical method and model names, selected inputs, and
        the planned run directory. No files or directories are created.

    Raises:
        SystemExit: Status 0 for help or 2 for invalid input.
    """
    strategy, tokens = select_workflow(
        argv, group="calibrate", selector="strategy", choices=_STRATEGIES
    )
    args = parse_namespace(FIT_COMMANDS[strategy], tokens)
    # Optimizers and saved configurations use the same mutually exclusive indicators.
    for name in _STRATEGIES:
        setattr(args, name, name == strategy)
    args.gtol_explicit = args.gtol is not None
    args.ftol_explicit = args.ftol is not None
    # Preserve the established trust-constr/Nelder-Mead namespace defaults.
    # The explicitness markers prevent changing unrequested L-BFGS-B defaults.
    if args.gtol is None:
        args.gtol = 1e-10
    if args.ftol is None:
        args.ftol = 1e-8
    args.method = METHOD_ALIASES.get(args.method, args.method)
    args.calibration_mode = True
    if not args.material and args.component_settings is not None:
        args.component_settings = _path(args.component_settings).resolve()
        if not args.component_settings.is_file():
            cli_error(f"--component-settings file does not exist: {args.component_settings}")
    if args.component and (args.alias or args.history_aliases is not None):
        cli_error("Component fits require exact specimen names, without material history aliases")
    if args.material:
        _validate_refinement(args)
    else:
        args.refine = False
    if args.no_scale:
        args.feature_range = None
    if args.nested:
        if not all(map(math.isfinite, args.ssbounds)):
            cli_error("--ssbounds requires finite saturation stresses")
        if args.inner_objective_rtol is None:
            args.inner_objective_rtol = config.INNER_OBJECTIVE_RTOL
        elif not math.isfinite(args.inner_objective_rtol) or args.inner_objective_rtol < 0:
            cli_error("--inner-objective-rtol must be a finite nonnegative fraction")
    if not all(math.isfinite(x) and x >= 0 for x in (args.conoff, args.ctol)):
        cli_error("constraint offset and tolerance must be finite and nonnegative")
    if args.con0 is not None:
        if len(args.con0) == 1:
            args.con0 = (args.con0[0] - args.conoff, args.con0[0] + args.conoff)
        elif len(args.con0) != 2 or args.con0[0] > args.con0[1]:
            cli_error("--con0 requires a target or two increasing limits")
        if not all(map(math.isfinite, args.con0)):
            cli_error("--con0 requires finite saturation stresses")
    if (args.con0 or args.nested) and args.method != "trust_constr":
        cli_error("saturation constraints require trust_constr")
    _resolve(args)
    stamp = f"{args.timestamp_prefix}{misc.generate_timestamp()}{args.timestamp_suffix}"
    _check_name(stamp, "--timestamp_prefix and --timestamp_suffix")
    parts = (args.data_folder, args.mknb, args.method, stamp)
    subpath = (
        Path(stamp)
        if args.stream_simple
        else Path("_".join(parts))
        if args.stream_flat
        else Path(*parts)
    )
    root = _path(args.stream_directory) if args.stream_directory else args.results_root
    args.stream_directory = root / subpath
    args.fp_console = args.stream_directory / CONSOLE_LOG
    args.log_wrapper = args.stream_directory / WRAPPER_LOG
    if not silent and not args.silent_parser:
        print(misc.namespace_to_string(args))
    return args
