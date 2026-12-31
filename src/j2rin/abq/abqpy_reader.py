"""Extract nodal force-displacement curves inside the Abaqus Python runtime."""

from __future__ import annotations

import argparse
import csv
import math
import os
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

# This script is launched by Abaqus Python without the installed package.
ODB_SUFFIX = ".odb"
CURVE_SUFFIX = "_force_displ.csv"
TEMP_SUFFIX = ".tmp"


def force_displacement(database: Any, set_name: str) -> Iterator[tuple[float, float]]:
    """Read nodal fields from the loaded edge.

    Args:
        database: An open, read-only Abaqus ODB.
        set_name: Assembly or instance-qualified node set with uniform U2.

    Yields:
        One displacement and total reaction pair per frame in model units.

    Raises:
        ValueError: The set, its requested fields or finite values are absent.
    """
    from abaqusConstants import DOUBLE_PRECISION

    def component_2(value: Any) -> float:
        """Read the second vector component at the field's stored precision."""
        data = value.dataDouble if value.precision == DOUBLE_PRECISION else value.data
        return data[1]

    assembly = database.rootAssembly
    key = set_name.upper()
    if key in assembly.nodeSets:
        region = assembly.nodeSets[key]
    else:
        instance, _, key = key.rpartition(".")
        if (
            not instance
            or instance not in assembly.instances
            or key not in assembly.instances[instance].nodeSets
        ):
            raise ValueError("Unknown Abaqus node set " + set_name)
        region = assembly.instances[instance].nodeSets[key]
    for step in database.steps.values():
        for frame in step.frames:
            if "U" not in frame.fieldOutputs or "RF" not in frame.fieldOutputs:
                raise ValueError("Expected nodal U and RF output for node set " + set_name)
            displacement = frame.fieldOutputs["U"].getSubset(region=region).values
            force = frame.fieldOutputs["RF"].getSubset(region=region).values
            if not displacement or not force:
                raise ValueError("No U/RF output for node set " + set_name)
            u = component_2(displacement[0])
            rf = sum(component_2(value) for value in force)
            if not math.isfinite(u) or not math.isfinite(rf):
                raise ValueError("Nonfinite U2 or RF2 output for node set " + set_name)
            yield u, rf


def _write_curve(destination: Path, rows: Iterable[tuple[float, float]]) -> None:
    """Publish a curve only after all frames have been extracted successfully."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", newline="", dir=destination.parent, suffix=TEMP_SUFFIX, delete=False
        ) as stream:
            temporary = Path(stream.name)
            writer = csv.writer(stream)
            writer.writerow(("U2", "RF2"))
            count = 0
            for count, row in enumerate(rows, start=1):
                writer.writerow(row)
            if count < 2:
                raise ValueError(f"Expected at least two output frames for {destination}")
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> None:
    """Extract one CSV per ODB from within the Abaqus Python interpreter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-o",
        "--odb_names",
        nargs="+",
        required=True,
        help="One or more databases. Writes <stem>_force_displ.csv alongside each.",
    )
    parser.add_argument(
        "-s",
        "--node_set",
        required=True,
        help="Assembly set or INSTANCE.SET with uniform U2 and field output RF2.",
    )
    args = parser.parse_args()
    from odbAccess import openOdb

    for name in args.odb_names:
        source = Path(name).with_suffix(ODB_SUFFIX)
        database = openOdb(str(source), readOnly=True)
        try:
            destination = source.with_name(source.stem + CURVE_SUFFIX)
            _write_curve(destination, force_displacement(database, args.node_set))
        finally:
            database.close()


if __name__ == "__main__":
    main()
