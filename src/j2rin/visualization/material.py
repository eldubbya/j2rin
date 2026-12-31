"""Plot evaluated material histories and their error summaries."""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from j2rin.common import misc
from j2rin.model.mat import saturated_stress

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from j2rin.model.main import Simulator
    from j2rin.model.mat import NLK

REPORT_NAME = "{model} material curves dsd{dsd}.pdf"
SVG_NAME = "{name}.svg"


def first_page_figure(
    simulations: Sequence[Simulator],
    parameters: dict[str, Any],
    material: NLK,
    args: Namespace,
    errors: dict[str, float | None],
) -> Figure:
    """Summarize coefficients, weights and scores on a separate page."""
    # Formatting belongs at the output boundary: material parameters retain
    # their full precision throughout simulation and in the caller's mapping.
    parameter_text = pd.Series(parameters).to_string(float_format="{:.6g}".format)
    saturation = saturated_stress(parameters, args.mkg)
    if saturation is not None:
        parameter_text += f"\nsigsat={saturation:.6g}"
    transformed_text = "Transformed parameters:\n" + pd.Series(material.params).to_string(
        float_format="{:.6g}".format
    )
    error_text = pd.Series(errors, dtype=float).to_string(
        float_format="{:.6g}".format, na_rep="not scored"
    )
    left_text = "Parameters:\n" + parameter_text + "\n\nErrors:\n" + error_text
    weights = [
        (simulation.H.key, ramp, weight)
        for simulation in simulations
        if simulation.H.weights is not None
        for ramp, weight in zip(simulation.H.weights["r"], simulation.H.weights["w"])
    ]
    if weights:
        text = pd.DataFrame(weights, columns=["History", "Ramp", "Weight"]).to_string(index=False)
        transformed_text += "\n\nHistory weights:\n" + text
    lines = max(len(left_text.splitlines()), len(transformed_text.splitlines()))
    figure, axes = plt.subplots(figsize=(8, max(4.5, lines * 0.15 + 0.6)), layout="constrained")
    axes.axis("off")
    font = {"fontfamily": "monospace", "fontsize": 8}
    axes.text(0.02, 0.98, left_text, va="top", transform=axes.transAxes, **font)
    axes.text(0.53, 0.98, transformed_text, va="top", transform=axes.transAxes, **font)
    return figure


def stress_strain_figure(
    simulation: Simulator, errors: dict[str, float | None], args: Namespace
) -> Figure:
    """Overlay the simulated curve on the full observed stress–strain history."""
    history = simulation.H
    figure, axes = plt.subplots(layout="constrained")
    if not history.dummy_history:
        if not history.df_full[["e", "s"]].equals(history.df_slimmer[["e", "s"]]):
            axes.plot(
                history.df_full["e"],
                history.df_full["s"],
                alpha=0.4,
                linewidth=0.7,
                label="EXP (full)",
            )
        axes.plot(history.df_slimmer["e"], history.df_slimmer["s"], linewidth=1.0, label="EXP")
        for frames, label, marker in (
            (history.dfd_no_err, "EXP (excluded from error)", "s"),
            (history.dfd_wt, "EXP (weighted)", "."),
        ):
            for index, frame in enumerate((frames or {}).values()):
                axes.plot(
                    frame["e"],
                    frame["s"],
                    linestyle="none",
                    marker=marker,
                    markersize=3,
                    alpha=0.6,
                    label=label if index == 0 else "_hidden",
                )
    marker_options = (
        {"marker": "o", "markersize": args.marker_size, "markerfacecolor": "none"}
        if args.markers
        else {}
    )
    axes.plot(simulation.e11, simulation.s11, linewidth=1.0, label="SIM", **marker_options)
    axes.set_xlabel(r"$\varepsilon_{true}$")
    axes.set_ylabel(r"$\sigma_{true}$")
    axes.legend(fontsize="small")
    axes.set_title(f"{history.key}: {len(simulation.e11)} points", loc="left", fontsize="small")
    if not history.dummy_history:
        axes.set_title(rf"$\phi={errors[history.key]:.4g}$", loc="right", fontsize="small")
    return figure


def plot_material_curves(
    args: Namespace, simulations: Sequence[Simulator], errors: dict[str, float | None]
) -> None:
    """Render the evaluated histories without solving them again.

    Args:
        args: Resolved output directory, model and figure options.
        simulations: Completed material simulations in report order.
        errors: Per-history and aggregate scores for these simulations.
    """
    material = simulations[0].M
    parameters = material.params_nosubs
    directory = Path(args.fig_directory)
    directory.mkdir(parents=True, exist_ok=True)
    destination = misc.uniquify(directory / REPORT_NAME.format(model=args.mknb, dsd=args.dsd))
    svg_directory = destination.with_suffix("") if args.svgs else None
    if svg_directory is not None:
        svg_directory.mkdir(parents=True, exist_ok=True)

    def figures() -> Iterator[tuple[str, Figure]]:
        if not args.skip_first_page:
            yield "00", first_page_figure(simulations, parameters, material, args, errors)
        for simulation in simulations:
            yield simulation.H.key, stress_strain_figure(simulation, errors, args)

    if args.qt_windows:
        for name, figure in figures():
            if svg_directory is not None:
                figure.savefig(svg_directory / SVG_NAME.format(name=name))
    else:
        with PdfPages(destination) as pdf:
            for name, figure in figures():
                pdf.savefig(figure)
                if svg_directory is not None:
                    figure.savefig(svg_directory / SVG_NAME.format(name=name))
                plt.close(figure)
        print(f"Plots: {destination}")
    if args.qt_windows:
        plt.show()
