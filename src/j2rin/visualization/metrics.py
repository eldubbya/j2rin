"""Plot the Gauss–Newton eigenvalue spectrum without loading pyplot."""

from argparse import Namespace
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

EIGENVALUE_DIR = Path("_figs", "eigenvalue_plots")
EIGENVALUE_NAME = "{group}_eigenvalues.pdf"


def plot_eigenvalues(args: Namespace, values: np.ndarray, modes: int) -> None:
    """Write the spectrum and selected mode cutoff to a vector PDF.

    Args:
        args: Output directory, log location and parameter group options.
        values: Nonnegative eigenvalues ordered from largest to smallest.
        modes: Number of retained modes.
    """
    destination = getattr(args, "fig_directory", None) or (
        Path(args.logloc).parent / EIGENVALUE_DIR
    )
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    group = args.param_suffix.lstrip(".")
    figure = Figure(figsize=(4, 3), layout="constrained")
    axis = figure.subplots()
    axis.semilogy(
        np.arange(1, len(values) + 1),
        np.maximum(values, np.finfo(float).tiny),
        marker="o",
    )
    axis.axvline(modes + 0.5, linestyle="--")
    axis.set(xlabel="Mode", ylabel="Gauss–Newton eigenvalue", title=group)
    figure.savefig(destination / EIGENVALUE_NAME.format(group=group))
