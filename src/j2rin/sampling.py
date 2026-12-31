"""Inspect the retained samples in experimental loading cycles."""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from j2rin.common import misc, parse
from j2rin.common.command import command

if TYPE_CHECKING:
    from j2rin.common.reader import History

SAMPLING_PDF = "sampling dsd={dsd:g}.pdf"


def main(args: Namespace, histories: Iterable[History]) -> Path | None:
    """Plot the selected histories and close each saved figure.

    Args:
        args: Parsed sampling options controlling density, layout and output.
        histories: Iterable of measured histories in report order.

    Returns:
        Path to the saved PDF, or None for interactive display.
    """
    from j2rin.visualization.sampling import plot_sampling

    destination = None
    if not args.qt_windows:
        directory = Path(args.fig_directory)
        directory.mkdir(parents=True, exist_ok=True)
        destination = misc.uniquify(directory / SAMPLING_PDF.format(dsd=args.dsd))

    plot_sampling(args, histories, destination)
    if destination is not None:
        print(f"Sampling plots: {destination}")
    return destination


@command
def cli(argv: Sequence[str] | None = None) -> int:
    """Run `j2rin sample` and return the process exit code.

    Args:
        argv: Workflow options after the subcommand. Defaults to the command line.
    """
    args = parse.no_sim_space(argv)
    histories = misc.get_histories(args, silent=args.silent_reader)
    main(args, histories)
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
