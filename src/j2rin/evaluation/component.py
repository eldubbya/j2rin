"""Evaluate existing component results or explicitly run configured Abaqus jobs."""

import re
from argparse import Namespace
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
from cyclopts import Group, Parameter

from j2rin.abq import cpy_error, cpy_main, cpy_reader
from j2rin.common.command import CommandSpec, cli_error, command
from j2rin.common.misc import parameter_table_string, write_parameter_result
from j2rin.common.parameters import (
    get_paramdict,
    param_dict_from_parameters_dot_txt,
    saved_parameter_path,
    split_parameter_metadata,
)
from j2rin.common.parse import DATA_OPTIONS, HistoryKeys, ProjectOptions, parse_namespace
from j2rin.model.mat import resolve_model, resolve_model_key
from j2rin.project import resolve_project_options

PDF_NAME = "component curves.pdf"
CURVE_FILE = "{name}_curve_data.csv"
FORCE_FILE = "{name}_force_displ.csv"
PARAMETER_FILE = "parameters.txt"


_RESPONSE = Group("Component response", sort_key=20)
_JOBS = Group("Abaqus jobs", sort_key=30)
_OUTPUT = Group("Plotting and export", sort_key=80)


@dataclass(kw_only=True)
class _ComponentOptions(ProjectOptions):
    """Select existing response files or request a new solver run."""

    simdir: Annotated[
        Path,
        Parameter(
            alias="-sd",
            help="Directory of `*_force_displ.csv` results or working directory for `--run`.",
            group=_RESPONSE,
        ),
    ]
    data_folder: Annotated[
        str,
        Parameter(
            name="--data_folder_name",
            alias="-df",
            help="Exact dataset key in the component settings file.",
            group=DATA_OPTIONS,
        ),
    ]
    mknb: Annotated[
        str,
        Parameter(
            name="-mknb",
            help="Model alias or expanded key, e.g. `CV2` or `CMB2`.",
            group=DATA_OPTIONS,
        ),
    ]
    component_settings: Annotated[
        Path | None,
        Parameter(
            name="--component-settings",
            help="JSONC settings overriding project components. Paths are relative to this file.",
            group=_RESPONSE,
        ),
    ] = None
    hk: Annotated[
        HistoryKeys | None,
        Parameter(
            name="-hk",
            help="Specimen filename stems. Defaults to all eligible specimens.",
            group=_RESPONSE,
        ),
    ] = None
    param_suffix: Annotated[
        str,
        Parameter(
            alias=("-sfx", "-px"),
            help="Parameter record suffix for `--run` or label for existing results.",
            group=_RESPONSE,
        ),
    ] = ""
    run: Annotated[
        bool,
        Parameter(
            help="Run licensed Abaqus jobs or extract existing ODBs as configured.",
            group=_JOBS,
        ),
    ] = False
    materials: Annotated[
        Path | None,
        Parameter(help="Override the project's JSONC materials catalog.", group=_JOBS),
    ] = None
    param_file: Annotated[
        Path | None,
        Parameter(
            alias="-pf",
            help="JSONC or JSON parameters for new jobs with `--run`. Defaults to the dataset preset.",
            group=_JOBS,
        ),
    ] = None
    field_output: Annotated[
        bool,
        Parameter(
            alias="-fo",
            help="Replace the output requests in each working input deck with the standard "
            "field outputs, including `U` and `RF`. Requires `--run` with new jobs.",
            group=_JOBS,
        ),
    ] = False
    plot: Annotated[
        bool, Parameter(help="Write a PDF summary and force-displacement plots.", group=_OUTPUT)
    ] = False
    pdf_name: Annotated[
        str | None,
        Parameter(
            alias="-pn",
            help=f"PDF filename in `--simdir` with `--plot` (default `{PDF_NAME}`).",
            group=_OUTPUT,
        ),
    ] = None
    write_curves: Annotated[
        bool,
        Parameter(
            alias="-wc",
            help="Write aligned displacements and forces in input units to one CSV per specimen.",
            group=_OUTPUT,
        ),
    ] = False
    header: Annotated[
        bool, Parameter(help="Print the CSV column names before scores.", group=_OUTPUT)
    ] = False


EVALUATE_COMPONENT = CommandSpec(
    "evaluate component",
    _ComponentOptions,
    "Score existing force-displacement curves. Add `--run` to launch Abaqus or extract ODBs."
    "\n\nExample\n\nj2rin evaluate component --no-project -sd results -df coupon -mknb CV2 "
    "--component-settings specimens.jsonc --plot --header",
)


def parse_args(argv: Sequence[str] | None = None) -> Namespace:
    """Resolve component inputs without reading curves or starting a solver."""
    args = parse_namespace(EVALUATE_COMPONENT, argv)
    if not args.run and (args.param_file or args.field_output):
        cli_error("--param_file and --field_output require --run")
    if args.pdf_name is None:
        args.pdf_name = PDF_NAME
    elif not args.plot:
        cli_error("--pdf_name requires --plot")
    if Path(args.pdf_name).name != args.pdf_name or not args.pdf_name.lower().endswith(".pdf"):
        cli_error("--pdf_name must be a PDF filename without directories")
    try:
        resolve_project_options(args)
        args.mknb = resolve_model_key(args.mknb)
        args.mkg = re.sub(r"\d+", "", args.mknb)
        resolve_model(args.mkg)
    except (ValueError, OSError) as error:
        cli_error(str(error))
    args.simdir = args.simdir.resolve()
    return args


def load_simulations(
    directory: Path, experiments: dict[str, pd.DataFrame], settings: Mapping[str, Any]
) -> dict[str, pd.DataFrame]:
    """Match output files by exact specimen name and configured job suffix."""
    names = list(experiments)
    working_names = [name + settings["job_file_suffix"] for name in names]
    missing = [
        name
        for name, working_name in zip(names, working_names)
        if not (directory / FORCE_FILE.format(name=working_name)).is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Missing component results in {directory}: {', '.join(missing)}")
    return cpy_reader.read_sim_csvs(working_names, names, settings, directory)


def main(args: Namespace) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], pd.Series]:
    """Score aligned experimental and computed component curves.

    Args:
        args: Parsed component arguments. Solver execution requires explicit --run.

    Returns:
        Simulations, experiments and a Series of individual and aggregate errors.
        Its `attrs["coverage_issues"]` maps incomplete specimens to diagnostics.
    """
    settings = cpy_reader.read_component_settings(args.data_folder, args.component_settings)
    experiments = cpy_reader.select_specimens(cpy_reader.read_exp_csvs(settings, args), args.hk)
    reserved = {"Data", "Parameters", "φ"}.intersection(experiments)
    if reserved:
        raise ValueError(f"Specimen names conflict with score columns: {sorted(reserved)}")
    extract_only = args.run and settings.get("read_existing_odbs", False)
    if extract_only and (args.param_file or args.field_output):
        raise ValueError(
            "Existing ODBs cannot use --param_file or --field_output. "
            "Disable read_existing_odbs to generate new jobs."
        )
    parameters = metadata = None
    if args.run:
        if not extract_only:
            parameter_settings = get_paramdict(args)
            parameters = parameter_settings["parameters"]
            metadata = parameter_settings.get("metadata")
        args.simdir.mkdir(parents=True, exist_ok=True)
        settings.update(
            dfd_exp=experiments, analysis_dir=args.simdir, field_output=args.field_output
        )
        simulations = cpy_main.simulate_components(
            parameters, args.mknb, settings, args.simdir, nfev=1
        )
    else:
        simulations = load_simulations(args.simdir, experiments, settings)
    # Extraction cannot establish which coefficients were used to build an ODB.
    if parameters is None and saved_parameter_path(args.simdir).is_file():
        parameters, _ = split_parameter_metadata(param_dict_from_parameters_dot_txt(args.simdir))

    errors = {}
    curves = {}
    incomplete = {}
    for name, predicted in simulations.items():
        errors[name], merged = cpy_error.main(
            experiments[name], predicted, return_merged_df=True, specimen=name
        )
        if merged.attrs["coverage_issues"]:
            incomplete[name] = merged.attrs["coverage_issues"]
        if args.write_curves:
            curves[name] = merged
    errors["φ"] = cpy_error.aggregate_error(errors)
    for name, curve in curves.items():
        curve.to_csv(args.simdir / CURVE_FILE.format(name=name), index=False)
    if args.run and not extract_only:
        write_parameter_result(args.simdir / PARAMETER_FILE, parameters, metadata=metadata)
        (args.simdir / PARAMETER_FILE).write_text(
            parameter_table_string(parameters, metadata=metadata), encoding="utf-8"
        )
    frame = pd.DataFrame(
        [{"Data": args.data_folder, "Parameters": args.param_suffix.replace(".", ""), **errors}]
    )
    print(
        frame.to_csv(index=False, header=args.header, float_format="%.5g", lineterminator="\n"),
        end="",
    )
    if args.plot:
        from j2rin.visualization.component import plot_component_curves

        plot_component_curves(
            args, experiments, simulations, parameters, errors, incomplete=incomplete
        )
    scores = pd.Series(errors)
    scores.attrs["coverage_issues"] = incomplete
    return simulations, experiments, scores


@command
def cli(argv: Sequence[str] | None = None) -> int:
    """Run `j2rin evaluate component` and return the process exit code.

    Args:
        argv: Workflow options after the subcommand. Defaults to the command line.
    """
    main(parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
