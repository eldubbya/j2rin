"""Render scored force-displacement curves and coverage diagnostics."""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Collection
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages


def plot_component_curves(
    args: Namespace,
    experiments: dict[str, pd.DataFrame],
    simulations: dict[str, pd.DataFrame],
    parameters: dict[str, Any] | None,
    errors: dict[str, float],
    *,
    incomplete: Collection[str] = (),
) -> None:
    """Export scores and curves, marking any incomplete specimen on both pages.

    Args:
        args: Parsed output directory and PDF name.
        experiments: Observed displacement and force by specimen.
        simulations: Predictions in the same units and order as the experiments.
        parameters: Physical parameters recorded for these curves, if known.
        errors: Specimen scores and their aggregate.
        incomplete: Specimen names with incomplete measured-path coverage.
    """
    destination = args.simdir / args.pdf_name
    with PdfPages(destination) as pdf:
        summary = pd.Series(errors).to_string(float_format="{:.6g}".format)
        if incomplete:
            summary += "\n\nIncomplete coverage\n" + "\n".join(incomplete)
            summary += "\nScores include only the simulated path."
        if parameters is not None:
            summary += "\n\n" + pd.Series(parameters).to_string(float_format="{:.6g}".format)
        figure, axes = plt.subplots(layout="constrained")
        lines = summary.splitlines()
        figure.set_size_inches(
            max(figure.get_figwidth(), 1.0 + max(map(len, lines)) * 0.09),
            max(figure.get_figheight(), 1.0 + len(lines) * 0.2),
        )
        axes.axis("off")
        axes.set_title("Component force-displacement curves")
        axes.text(0.05, 0.95, summary, va="top", fontfamily="monospace", fontsize="small")
        pdf.savefig(figure)
        plt.close(figure)
        for name, predicted in simulations.items():
            observed = experiments[name]
            figure, axes = plt.subplots(layout="constrained")
            axes.plot(observed["displ"], observed["force"], label="EXP")
            axes.plot(predicted["displ"], predicted["force"], label="SIM")
            title = f"{name}: error={errors[name]:.4g}"
            if name in incomplete:
                title += "\nIncomplete coverage of the measured path"
            axes.set(xlabel="Displacement", ylabel="Force", title=title)
            axes.legend()
            pdf.savefig(figure)
            plt.close(figure)
    print(f"Plots: {destination}")
