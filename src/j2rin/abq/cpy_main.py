"""Run Abaqus jobs, extract force-displacement curves, and evaluate their error."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from contextlib import chdir
from pathlib import Path
from subprocess import CompletedProcess
from time import perf_counter
from typing import TYPE_CHECKING, Any, TextIO

from j2rin.common.misc import print2

from . import cpy_error, cpy_jobops
from .cpy_reader import CURVE_SUFFIX, read_sim_csvs, validate_identifier

if TYPE_CHECKING:
    import pandas as pd

ODB_READER = Path(__file__).with_name("abqpy_reader.py")
ODB_SUFFIX = ".odb"
WALLCLOCK_LOG = "wallclock_times.log"
PROCESS_LOG = "{stream}_{stage}.log"
BUILD_DIAGNOSTIC = re.compile(r"\b(?:fatal )?error\s+(?:LNK\d+|#\d+):", re.IGNORECASE)


def _record_processes(
    directory: Path, stage: str, outputs: Sequence[CompletedProcess[str]]
) -> None:
    """Preserve diagnostics for every job before reporting the first failure."""
    for stream in ("stdout", "stderr"):
        path = directory / PROCESS_LOG.format(stream=stream, stage=stage)
        with path.open("a", encoding="utf-8") as log:
            for output in outputs:
                log.write(getattr(output, stream) or "")


def _job_error(name: str, output: CompletedProcess[str], directory: Path) -> RuntimeError:
    """Preserve the first compiler/linker diagnostic even for a zero launcher exit."""
    lines = (output.stdout or "").splitlines() + (output.stderr or "").splitlines()
    detail = next((line.strip() for line in lines if BUILD_DIAGNOSTIC.search(line)), "")
    stdout = PROCESS_LOG.format(stream="stdout", stage="jobs")
    stderr = PROCESS_LOG.format(stream="stderr", stage="jobs")
    message = f"Abaqus job {name} did not complete (exit {output.returncode}). "
    if detail:
        message += detail + " "
    return RuntimeError(f"{message}Inspect {stdout} and {stderr} in {directory}.")


def _file_version(path: Path) -> tuple[int, int, int] | None:
    """Identify a previous output even when the replacement has the same length."""
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return info.st_ino, info.st_size, info.st_mtime_ns


def _verify_refresh(previous: Mapping[Path, tuple[int, int, int] | None], stage: str) -> None:
    """Reject old results left by a launcher that returned a successful exit code."""
    for path, version in previous.items():
        if version is not None and _file_version(path) == version:
            raise RuntimeError(
                f"{stage} did not refresh {path}. Refusing to score a previous result."
            )


def simulate_components(
    params: dict[str, Any] | None,
    mknb: str,
    userdict: dict[str, Any],
    analysis_dir: str | Path | None = None,
    *,
    nfev: int | None = None,
) -> dict[str, pd.DataFrame]:
    """Run the requested jobs or extract existing databases once, without scoring.

    Args:
        params: Physical coefficients, or None when reading existing databases.
        mknb: Expanded material key used to find the job templates.
        userdict: Component settings with measured histories in `dfd_exp`.
        analysis_dir: Working directory for solver files, logs and curves.
        nfev: Evaluation number. The first new job records elapsed solver times.

    Returns:
        Simulated displacement and force frames by specimen, with the configured
        symmetry factors applied.

    Raises:
        RuntimeError: A job or extraction fails or leaves a previous result in place.
        OSError: A required input or output file cannot be read.
    """
    directory = Path(analysis_dir or userdict.get("analysis_dir", Path.cwd())).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    settings = dict(userdict, analysis_dir=directory)
    template = Path(str(settings["template_dir"]).replace("{mknb}", mknb))
    settings["template_dir"] = template.resolve()
    experiments = settings["dfd_exp"]
    names = sorted(experiments)
    if not names:
        raise ValueError("No component histories were selected")
    working_names = cpy_jobops.job_names(names, settings["job_file_suffix"])

    databases = [f"{name}{ODB_SUFFIX}" for name in working_names]
    # Abaqus input editing and execution use relative job filenames. Restore
    # the caller's directory even when a job or extraction command fails.
    with chdir(directory):
        if not settings["read_existing_odbs"]:
            working_names = cpy_jobops.duplicate(names, settings, mknb)
            cpy_jobops.modify_history(working_names, experiments, settings, mknb)
            cpy_jobops.modify_material(working_names, params, mknb)
            if settings.get("field_output", False):
                cpy_jobops.modify_output(working_names, settings["abaqus_set"])
            previous = {path: _file_version(path) for path in map(Path, databases)}
            outputs = cpy_jobops.execute_jobs(
                working_names, settings["job_queue_limit"], umat=cpy_jobops.requires_umat(mknb)
            )
            _record_processes(directory, "jobs", outputs)
            for name, output in zip(working_names, outputs, strict=True):
                if output.returncode or f"Abaqus JOB {name} COMPLETED" not in output.stdout:
                    raise _job_error(name, output, directory)
            cpy_jobops.verify_jobs(working_names)
            _verify_refresh(previous, "Abaqus job")

        missing = [database for database in databases if not (directory / database).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing Abaqus output databases: {', '.join(missing)}")
        node_set = validate_identifier(settings["abaqus_set"])
        curves = [Path(f"{name}{CURVE_SUFFIX}") for name in working_names]
        previous = {path: _file_version(path) for path in curves}
        output = cpy_jobops.run_abaqus(
            ["python", str(ODB_READER), "-o", *databases, "-s", node_set]
        )
        _record_processes(directory, "odb", [output])
        if output.returncode:
            raise RuntimeError(
                f"Abaqus ODB extraction failed (exit {output.returncode}). Inspect logs in {directory}."
            )
        _verify_refresh(previous, "ODB extraction")
        simulations = read_sim_csvs(working_names, names, settings, directory)
        if nfev == 1 and not settings["read_existing_odbs"]:
            times = cpy_jobops.get_job_wallclock_times(working_names)
            with (directory / WALLCLOCK_LOG).open("w", encoding="utf-8") as log:
                for name, seconds in times.items():
                    log.write(f"{name}: {seconds} s\n")
    return simulations


def force_displ_objective(
    params: dict[str, Any] | None,
    mknb: str,
    userdict: dict[str, Any],
    analysis_dir: str | Path | None = None,
    return_history_errors: bool = False,
    nfev: int | None = None,
    logfile: str | Path | TextIO | None = None,
    silent: bool = True,
) -> float | tuple[float, dict[str, float]]:
    """Evaluate the component objective from completed Abaqus histories.

    This operation temporarily changes the process working directory. Use
    separate processes and analysis directories for concurrent evaluations.

    Args:
        params: Physical parameters matching the template stress units, or None
            when extracting an existing database.
        mknb: Expanded model key.
        userdict: Component settings and ``dfd_exp`` mapping each specimen to
            measured displacement, force and ramp indices.
        analysis_dir: Folder for working inputs, solver files, logs and curves.
        return_history_errors: Include per-specimen errors in the result.
        nfev: Evaluation index. Record wall-clock times on the first solve.
        logfile: Optional path or writable stream for the objective summary.
        silent: Suppress console output.

    Returns:
        Dimensionless root mean square of normalized force errors, optionally
        paired with a dictionary of individual errors by specimen.

    Raises:
        ValueError: Inputs or selected histories are invalid.
        OSError: A required template, executable or database is missing.
        RuntimeError: A solver or extraction process fails.
    """
    start = perf_counter()
    experiments = userdict["dfd_exp"]
    simulations = simulate_components(params, mknb, userdict, analysis_dir, nfev=nfev)
    errors = {
        name: cpy_error.main(experiments[name], simulations[name], specimen=name)
        for name in simulations
    }
    objective = cpy_error.aggregate_error(errors)
    print2(
        f"Component objective {objective:.6g} in {perf_counter() - start:.1f} s",
        logfile,
        console=not silent,
    )
    if return_history_errors:
        return objective, errors
    return objective
