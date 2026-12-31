"""Draw sampling reports for individual cycles, histories or shared panels."""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from j2rin.common.reader import History

AxisLimits = dict[str, tuple[float, float]]

MIN_PANEL_WIDTH = 4.0
MAX_PANEL_WIDTH = 8.0
INCHES_PER_PERCENT_STRAIN = 2.0


def _plot_data(history: History, args: Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    full = history.df_full
    sampled = history.df_slim if args.ignore_exclusions else history.df_slimmer
    if not args.ignore_exclusions:
        # Use the reader's effective cutoffs, including --extra_ramps and --no_sample.
        # Error-scoring exclusions deliberately remain visible.
        full = full.loc[full["r"].isin(sampled["r"])]
    return full, sampled


def _selected_cycles(history: History, args: Namespace) -> np.ndarray:
    full, _ = _plot_data(history, args)
    return pd.unique(full["N"])


def _cycle_data(
    history: History, args: Namespace
) -> Iterator[tuple[int, pd.DataFrame, pd.DataFrame]]:
    full, sampled = _plot_data(history, args)
    for cycle in pd.unique(full["N"]):
        original = full.loc[full["N"].eq(cycle)]
        retained = sampled.loc[sampled["N"].eq(cycle)]
        yield cycle, original, retained


def _shared_axis_limits(histories: Iterable[History], args: Namespace) -> AxisLimits:
    """Use the report selection and Matplotlib margins to scale shared axes."""
    sharex, sharey = getattr(args, "sharex", False), getattr(args, "sharey", False)
    if not (sharex or sharey):
        return {}
    # Scan the plotted data without keeping every report figure in memory.
    figure, axes = plt.subplots()
    try:
        for history in histories:
            for _, original, retained in _cycle_data(history, args):
                if getattr(args, "one_page_per_history", False) or getattr(args, "subplots", False):
                    frames = (original,)
                else:
                    if not args.one_curve_color:
                        original = original.loc[original["r"].isin(retained["r"])]
                    frames = (original, retained)
                for frame in frames:
                    axes.update_datalim(frame[["e", "s"]].to_numpy())
        # Matplotlib supplies its normal margins and handles constant/empty ranges.
        axes.autoscale_view()
        limits = {}
        if sharex:
            limits["xlim"] = axes.get_xlim()
        if sharey:
            limits["ylim"] = axes.get_ylim()
        return limits
    finally:
        plt.close(figure)


def _panel_width(frame: pd.DataFrame, args: Namespace) -> float:
    """Keep room for the legend even on short excursions."""
    if args.constant_width:
        return MIN_PANEL_WIDTH
    width = np.ptp(frame["e"]) * 100 * INCHES_PER_PERCENT_STRAIN
    return np.clip(width, MIN_PANEL_WIDTH, MAX_PANEL_WIDTH)


def cycle_figures(
    history: History, args: Namespace, *, limits: AxisLimits | None = None
) -> Iterator[Figure]:
    """Yield one figure per cycle, overlaying the retained points on each ramp."""
    for cycle, original, retained in _cycle_data(history, args):
        width = _panel_width(retained, args)
        figure, axes = plt.subplots(figsize=(width, 3), layout="constrained")
        ramps = pd.unique(retained["r"])
        for ramp in [None] if args.one_curve_color else ramps:
            original_ramp = original if ramp is None else original.loc[original["r"].eq(ramp)]
            retained_ramp = retained if ramp is None else retained.loc[retained["r"].eq(ramp)]
            (line,) = axes.plot(
                original_ramp["e"], original_ramp["s"], label=f"Full: {len(original_ramp)}"
            )
            axes.plot(
                retained_ramp["e"],
                retained_ramp["s"],
                linestyle="none",
                marker="o",
                markersize=3,
                markerfacecolor=axes.get_facecolor(),
                color=line.get_color(),
                label=f"Sampled: {len(retained_ramp)}",
            )
        axes.set_xlabel(r"$\varepsilon_{true}$")
        axes.set_ylabel(r"$\sigma_{true}$")
        axes.set_title(f"{history.key}, cycle {cycle}, dsd={args.dsd:g}", fontsize="small")
        label = "Ramp" if len(ramps) == 1 else "Ramps"
        axes.legend(fontsize="small", title=f"{label} {', '.join(map(str, ramps))}")
        if limits:
            axes.set(**limits)
        yield figure


def _history_width(history: History, args: Namespace) -> float:
    full, _ = _plot_data(history, args)
    return _panel_width(full, args)


def _cycle_summary(full: pd.DataFrame) -> str:
    ramps_per_cycle = full.groupby("N")["r"].nunique()
    complete = int(ramps_per_cycle.eq(2).sum())
    partial = int(ramps_per_cycle.eq(1).sum())
    summary = f"{complete} {'cycle' if complete == 1 else 'cycles'}"
    if partial:
        summary += f" + {partial} {'ramp' if partial == 1 else 'ramps'}"
    return summary


def _draw_history(
    history: History, args: Namespace, axes: Axes, *, limits: AxisLimits | None = None
) -> None:
    """Draw complete retained ramps, with a legend or integer cycle color scale."""
    cmap = plt.get_cmap()
    full, _ = _plot_data(history, args)
    cycles = pd.unique(full["N"])
    low, high = min(cycles), max(cycles)
    norm = Normalize(
        vmin=low if low != high else low - 0.5, vmax=high if low != high else high + 0.5
    )
    for cycle, original, _ in _cycle_data(history, args):
        axes.plot(
            original["e"],
            original["s"],
            linestyle="-",
            marker="",
            color=cmap(norm(cycle)),
            label=str(int(cycle)),
        )
    axes.set_xlabel(r"$\varepsilon_{true}$")
    axes.set_ylabel(r"$\sigma_{true}$")
    axes.set_title(f"{history.key}; {_cycle_summary(full)}", fontsize="small")
    if len(cycles) <= 10:
        axes.legend(title="Cycles", fontsize="small", ncols=2 if len(cycles) > 5 else 1)
    else:
        colorbar = axes.figure.colorbar(
            ScalarMappable(norm=norm, cmap=cmap), ax=axes, label="Cycles"
        )
        colorbar.locator = MaxNLocator(nbins=6, integer=True)
        colorbar.update_ticks()
    if limits:
        axes.set(**limits)


def history_figures(
    history: History, args: Namespace, *, limits: AxisLimits | None = None
) -> Iterator[Figure]:
    """Yield one cycle-colored figure for a nonempty history."""
    if not len(_selected_cycles(history, args)):
        return
    figure, axes = plt.subplots(figsize=(_history_width(history, args), 3.2), layout="constrained")
    _draw_history(history, args, axes, limits=limits)
    yield figure


def subplots_figures(
    histories: Iterable[History], args: Namespace, *, limits: AxisLimits | None = None
) -> Iterator[Figure]:
    """Yield a shared page with one panel per nonempty history."""
    histories = [history for history in histories if len(_selected_cycles(history, args))]
    if not histories:
        return
    columns = int(np.ceil(np.sqrt(len(histories))))
    rows = int(np.ceil(len(histories) / columns))
    width = max(_history_width(history, args) for history in histories)
    figure, axes = plt.subplots(
        rows, columns, figsize=(width * columns, 3.2 * rows), squeeze=False, layout="constrained"
    )
    for index, (history, panel) in enumerate(zip(histories, axes.flat)):
        _draw_history(history, args, panel, limits=limits)
        if index + columns < len(histories):
            panel.set_xlabel("")
        if index % columns:
            panel.set_ylabel("")
    for panel in axes.flat[len(histories) :]:
        figure.delaxes(panel)
    yield figure


def plot_sampling(args: Namespace, histories: Iterable[History], destination: Path | None) -> None:
    """Display sampling figures or write one PDF, closing each saved page.

    Args:
        args: Sampling, layout and axis-sharing options.
        histories: Measured histories in report order.
        destination: Output PDF path or None for interactive display.
    """
    if getattr(args, "sharex", False) or getattr(args, "sharey", False):
        histories = list(histories)
    limits = _shared_axis_limits(histories, args)
    if getattr(args, "subplots", False):
        figures = subplots_figures(histories, args, limits=limits)
    else:
        layout = history_figures if getattr(args, "one_page_per_history", False) else cycle_figures
        figures = (
            figure for history in histories for figure in layout(history, args, limits=limits)
        )
    if destination is None:
        for _ in figures:
            pass
        plt.show()
        return
    with PdfPages(destination) as pdf:
        for figure in figures:
            pdf.savefig(figure)
            plt.close(figure)
