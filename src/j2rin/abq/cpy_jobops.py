"""Prepare single-step Abaqus templates and submit independent jobs."""

from __future__ import annotations

import re
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
from pathlib import Path
from shutil import copyfile, which
from subprocess import CompletedProcess
from typing import TYPE_CHECKING, Any

import numpy as np

from j2rin.model import mat

from .cpy_reader import validate_curve, validate_identifier
from .cpy_umats import UserMat

if TYPE_CHECKING:
    import pandas as pd

ABAQUS = "abaqus"
UMAT_EXTENSIONS = (".for", ".f90")
INPUT_SUFFIX = ".inp"
STATUS_SUFFIX = ".sta"
REPORT_SUFFIX = ".dat"
SUCCESS_MESSAGE = "THE ANALYSIS HAS COMPLETED SUCCESSFULLY"
LOADING_SET = "Set-LoadingEdge"
REDUCED_CM_MODELS = ("NLK2Apq_NLIp", "NLK2Bpq_NLIp")
SPECIAL_INCREMENT_SPECIMEN = "CNT_NHT9_C"

FIELD_OUTPUT = """** OUTPUT REQUESTS
*Restart, write, frequency=0
*Output, field
*Element Output, directions=YES
LE, PE, PEEQ, PEMAG, S, UVARM
*Node Output
RF, U
*Node Output, nset={node_set}
RF, U
*Output, history, frequency=0
*End Step
"""


def _umat_sources(directory: str | Path) -> list[Path]:
    """Discover fixed- and free-form sources without silently choosing a layout."""
    return [
        path
        for path in Path(directory).iterdir()
        if path.is_file() and path.suffix.lower() in UMAT_EXTENSIONS
    ]


def job_names(names: Iterable[str], suffix: str) -> list[str]:
    """Create distinct portable job stems for a set of specimens.

    Args:
        names: Experimental specimen identifiers.
        suffix: String appended to each identifier before file extensions.

    Returns:
        Validated job names in input order.

    Raises:
        ValueError: Names are invalid or collide on a case-insensitive filesystem.
    """
    jobs = [validate_identifier(validate_identifier(name) + suffix) for name in names]
    if len({name.casefold() for name in jobs}) != len(jobs):
        raise ValueError("Abaqus job names must be distinct even when ignoring case")
    return jobs


def requires_umat(model_key: str) -> bool:
    """Identify models with the CM or YP property layout, including reductions."""
    family = re.sub(r"\d+", "", mat.resolve_model_key(model_key))
    return issubclass(mat.resolve_model(family), mat.NLKpq_NLIpq)


def duplicate(names: Sequence[str], settings: Mapping[str, Any], model_key: str) -> list[str]:
    """Copy one input per specimen and, where needed, a single UMAT source.

    Args:
        names: Specimen stems matching the ends of input filenames.
        settings: Template and analysis directories plus the job suffix.
        model_key: Expanded model key identifying whether a UMAT is needed.

    Returns:
        Job stems in specimen order, including the configured suffix.
    """
    source = Path(settings["template_dir"])
    destination = Path(settings["analysis_dir"])
    working_names = job_names(names, settings["job_file_suffix"])
    templates = []
    for name in names:
        matches = [path for path in source.glob(f"*{name}{INPUT_SUFFIX}") if path.is_file()]
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected one template for {name}, found {len(matches)} in {source}"
            )
        templates.append(matches[0])
    routine = None
    if requires_umat(model_key):
        routines = _umat_sources(source)
        if len(routines) != 1:
            raise FileNotFoundError(
                f"Expected one .for or .f90 UMAT source in {source}; "
                "precompiled layouts cannot be verified"
            )
        routine = routines[0]
        validate_identifier(routine.name)
    for template, name in zip(templates, working_names, strict=True):
        copyfile(template, destination / f"{name}{INPUT_SUFFIX}")
    if routine is not None:
        copyfile(routine, destination / routine.name)
    return working_names


def material_definition(parameters: dict[str, Any], model_key: str) -> str:
    """Serialize one material into Abaqus keyword lines.

    Args:
        parameters: Physical material constants in the template's stress units.
            Both material layouts use the model's dimensionless Poisson's ratio
            (``nu``).
        model_key: Expanded model key. The CM and YP layouts require a matching
            UMAT source in the current analysis directory.

    Returns:
        A newline-terminated definition for a single material. The built-in
        model converts isotropic saturation from deviatoric to axial stress.
    """
    if requires_umat(model_key):
        routines = _umat_sources(Path.cwd())
        if len(routines) != 1:
            raise ValueError("Material preparation requires exactly one .for or .f90 UMAT source")
        material = UserMat(model_key, parameters, routines[0])
        constants = [
            ", ".join(map(str, material.constants[index : index + 8]))
            for index in range(0, len(material.constants), 8)
        ]
        return (
            "\n".join(
                [
                    "*Depvar",
                    f"{material.n_state_vars},",
                    f"*User Material, constants={len(material.constants)}, unsymm",
                    *constants,
                    "*User Output Variables",
                    f"{material.n_uout_vars},",
                ]
            )
            + "\n"
        )
    # Older combined-hardening records used Qinf for the same input radius.
    if "Rinf" not in parameters and "Qinf" in parameters:
        parameters = dict(parameters)
        parameters["Rinf"] = parameters.pop("Qinf")
    model = mat.make_material(model_key, parameters)
    if not isinstance(model, (mat.NLK_NLIp, mat.LK_NLIp)):
        raise ValueError(f"No built-in Abaqus combined-hardening mapping for {model_key}")
    saturation = model.Qinf * np.sqrt(1.5)
    if not np.isfinite(saturation):
        raise ValueError("Abaqus saturation stress must be finite")
    backstresses = np.column_stack((model.afc, model.afgo)).ravel()
    return (
        "\n".join(
            [
                "*Density",
                "2.836e-04,",
                "*Elastic",
                f"{model.youngs}, {model.nu}",
                f"*Plastic, hardening=COMBINED, datatype=PARAMETERS, number backstresses={model.nb}",
                ", ".join(map(str, [model.syo, *backstresses])),
                "*Cyclic Hardening, parameters",
                f"{model.syo}, {saturation}, {model.b}",
            ]
        )
        + "\n"
    )


def modify_material(
    working_names: Sequence[str], parameters: dict[str, Any], model_key: str
) -> None:
    """Replace material blocks in the working input copies in place.

    Args:
        working_names: Input stems in the current analysis directory.
        parameters: Physical material coefficients in consistent stress units.
        model_key: Expanded key selecting the Abaqus material representation.
    """
    definition = material_definition(parameters, model_key)
    for name in working_names:
        path = Path(f"{validate_identifier(name)}{INPUT_SUFFIX}")
        lines = path.read_text().splitlines(keepends=True)
        starts = [
            index for index, line in enumerate(lines) if line.lower().startswith("*material,")
        ]
        if not starts:
            raise ValueError(f"No material definition in {path}")
        for start in reversed(starts):
            end = next(
                (
                    index
                    for index in range(start + 1, len(lines))
                    if lines[index].startswith("**")
                    or lines[index].lower().startswith("*material,")
                ),
                None,
            )
            if end is None:
                raise ValueError(f"Missing material block terminator in {path}")
            lines[start + 1 : end] = [definition]
        path.write_text("".join(lines))


def _single_keyword(lines: Sequence[str], keyword: str) -> int:
    matches = [
        index for index, line in enumerate(lines) if line.lower().startswith(keyword.lower())
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one {keyword!r} block, found {len(matches)}")
    return matches[0]


def modify_output(working_names: Sequence[str], node_set: str = LOADING_SET) -> None:
    """Request field output on the configured loading set.

    Args:
        working_names: Input stems of working copies to update in place.
        node_set: Assembly set name or instance-qualified node set.
    """
    validate_identifier(node_set)
    for name in working_names:
        path = Path(f"{validate_identifier(name)}{INPUT_SUFFIX}")
        lines = path.read_text().splitlines(keepends=True)
        start = _single_keyword(lines, "** OUTPUT REQUESTS")
        end = _single_keyword(lines, "*End Step")
        if end <= start:
            raise ValueError(f"Output block follows end of step in {path}")
        lines[start : end + 1] = [FIELD_OUTPUT.format(node_set=node_set)]
        path.write_text("".join(lines))


def modify_history(
    working_names: Sequence[str],
    experiments: dict[str, pd.DataFrame],
    settings: Mapping[str, Any],
    model_key: str,
) -> None:
    """Write displacement amplitudes and static stepping into the input copies.

    Args:
        working_names: Input stems of working copies to update in place.
        experiments: Specimens mapped to measured curves, with zero-based
            ramp IDs and displacement in model length units.
        settings: Job suffix and symmetry settings. Symmetry halves the
            prescribed displacement.
        model_key: Expanded model key selecting the increment size.
    """
    for name in working_names:
        specimen = name.removesuffix(settings["job_file_suffix"])
        history = experiments[specimen]
        validate_curve(history, label=specimen, experimental=True)
        peaks = history.loc[history["r"].diff().eq(1), "displ"].to_numpy()
        displacement = np.r_[0.0, peaks, history["displ"].iloc[-1]]
        if settings["symmetry"]:
            displacement /= 2
        cyclic = history["r"].nunique() > 1
        interval = 0.1 if cyclic else 1.0
        increment = 0.002 if cyclic else 0.0025
        if model_key in REDUCED_CM_MODELS:
            increment = 0.001
        if specimen == SPECIAL_INCREMENT_SPECIMEN:
            increment *= 1.2
        total_time = (len(displacement) - 1) * interval
        amplitude = [
            ", ".join(map(str, displacement[index : index + 8])) + "\n"
            for index in range(0, len(displacement), 8)
        ]
        path = Path(f"{validate_identifier(name)}{INPUT_SUFFIX}")
        lines = path.read_text().splitlines(keepends=True)
        start = _single_keyword(lines, "*Amplitude,")
        end = _next_section(lines, start, "*", path)
        amplitude_names = [
            item.strip()
            for item in lines[start].split(",")
            if item.strip().lower().startswith("name=")
        ]
        if len(amplitude_names) != 1 or not amplitude_names[0].split("=", 1)[1].strip():
            raise ValueError(f"Expected one nonempty amplitude name in {path}")
        lines[start:end] = [
            f"*Amplitude, {amplitude_names[0]}, definition=EQUALLY SPACED, fixed interval={interval}\n",
            *amplitude,
        ]
        start = _single_keyword(lines, "*Step,")
        end = _next_section(lines, start, "**", path)
        lines[start:end] = [
            "*Step, name=Pull, nlgeom=YES, inc=10000\n",
            "*Static\n",
            f"{increment}, {total_time}, 5e-07, {increment}\n",
        ]
        path.write_text("".join(lines))


def _next_section(lines: Sequence[str], start: int, prefix: str, path: Path) -> int:
    """Find the template boundary without overwriting a malformed input."""
    for index in range(start + 1, len(lines)):
        if lines[index].startswith(prefix):
            return index
    raise ValueError(f"Missing {prefix!r} boundary after line {start + 1} in {path}")


def verify_jobs(working_names: Sequence[str]) -> None:
    """Require a successful completion marker in every job status file.

    Args:
        working_names: Completed job stems in the current analysis directory.

    Raises:
        RuntimeError: The solver status does not confirm completion.
    """
    for name in working_names:
        path = Path(f"{validate_identifier(name)}{STATUS_SUFFIX}")
        if SUCCESS_MESSAGE not in path.read_text():
            raise RuntimeError(f"Abaqus job {name} failed according to {path}")


def get_job_wallclock_times(working_names: Sequence[str]) -> dict[str, float]:
    """Read the final elapsed time from each available solver report.

    Args:
        working_names: Job stems in the current analysis directory.

    Returns:
        Recorded wall-clock times in seconds, keyed by job stem.
    """
    times = {}
    for name in working_names:
        path = Path(f"{validate_identifier(name)}{REPORT_SUFFIX}")
        for line in reversed(path.read_text().splitlines()):
            if "WALLCLOCK TIME (SEC)" in line:
                times[name] = float(line.split("=")[1].strip())
                break
    return times


def run_abaqus(arguments: Sequence[str]) -> CompletedProcess[str]:
    """Run a validated Abaqus command in the current analysis directory.

    Args:
        arguments: Individual Abaqus arguments, excluding the executable.

    Returns:
        Completed process with captured standard output and error streams.

    Raises:
        FileNotFoundError: The Abaqus launcher could not be resolved on PATH.
        ValueError: An argument could be reinterpreted by a Windows batch file.
    """
    launcher = which(ABAQUS)
    if launcher is None:
        raise FileNotFoundError("Abaqus launcher unavailable. Add its commands directory to PATH.")
    command = [launcher, *arguments]
    # Windows can execute .bat launchers through cmd.exe even with shell=False.
    if Path(launcher).suffix.lower() in {".bat", ".cmd"}:
        for token in command:
            if any(ch in token for ch in '\r\n"%!^&|<>'):
                raise ValueError(f"Unsafe Windows batch argument for Abaqus: {token!r}")
    return subprocess.run(command, shell=False, capture_output=True, text=True, check=False)


def _job_process(name: str, umat: bool) -> CompletedProcess[str]:
    command = ["interactive", f"job={validate_identifier(name)}"]
    if umat:
        routines = _umat_sources(Path.cwd())
        if len(routines) != 1:
            raise ValueError(
                "Abaqus UMAT jobs require exactly one verified .for or .f90 source file"
            )
        command.append(f"user={validate_identifier(routines[0].name)}")
    return run_abaqus(command)


def execute_jobs(
    working_names: Sequence[str], n_workers: int = 1, umat: bool = False
) -> list[CompletedProcess[str]]:
    """Submit independent jobs and wait for all launched processes.

    Args:
        working_names: Distinct, validated input stems.
        n_workers: Positive maximum number of concurrent solver processes.
        umat: Attach the sole local Fortran routine to each job.

    Returns:
        Completed processes in input order. Callers check solver and process
        completion before reading the output databases.
    """
    if type(n_workers) is not int or n_workers < 1:
        raise ValueError("Abaqus worker count must be positive")
    working_names = job_names(working_names, "")
    if n_workers == 1:
        return [_job_process(name, umat) for name in working_names]
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        return list(executor.map(_job_process, working_names, repeat(umat)))
