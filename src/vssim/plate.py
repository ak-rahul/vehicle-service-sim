"""A printed plate of one day: every vehicle, from arrival to leaving, in both models.

Static (matplotlib), for the README and for ``vssim plate``. Each vehicle is one
thread, read left to right in time, stacked in order of arrival:

* a solid thread that ends in a dot: served and driven home;
* a thread that ends in a bar: gave up in a queue;
* a lone ring at its arrival: saw the queue and drove on;
* a faint thread running off the right edge: still inside at closing time.

The shaded columns are the rush hours, darker where the arrival rate is higher;
hatched columns are hours that take no new vehicles.

Shape carries the outcome as well as colour, so the plate reads in greyscale.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from vssim.engine import Run

PAPER = "#f6f1e7"
INK = "#2b2a27"
INK_2 = "#77736a"
RULE = "#d8d0c0"
RUSH = "#e9dfcb"
# The dashboard's outcome hues, stepped for paper: the three pass the dataviz
# validator's all-pairs checks on PAPER (colour-blind ΔE ≥ 8, normal ≥ 15, ≥ 3:1).
COLOURS = {
    "completed": "#13997a",
    "balked": "#a6860e",
    "reneged": "#9a4680",
    "in_system": "#9a968c",
}
SERIF = ["Georgia", "DejaVu Serif", "serif"]


def draw(runs: Sequence[Run], path: str | Path, caption: str | None = None) -> Path:
    """Render ``runs`` (one panel each) to ``path``; the format follows the suffix."""
    if not runs:
        raise ValueError("nothing to draw")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    end = max(r.closed_at for r in runs)
    n = max(len(r.visits) for r in runs)

    with mpl.rc_context(
        {
            "font.family": "serif",
            "font.serif": SERIF,
            "text.color": INK,
            "axes.edgecolor": RULE,
            "axes.labelcolor": INK_2,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
        }
    ):
        fig, axes = plt.subplots(
            1, len(runs), figsize=(6.2 * len(runs), 7.2), sharey=True, facecolor=PAPER
        )
        try:
            _compose(fig, [axes] if len(runs) == 1 else list(axes), runs, end, n, caption)
            fig.savefig(path, dpi=200, facecolor=PAPER)
        finally:  # an unknown suffix raises in savefig: never leave the figure open
            plt.close(fig)
    return path


def _compose(
    fig: Figure, axes: list[Axes], runs: Sequence[Run], end: float, n: int, caption: str | None
) -> None:
    """Every panel, the shared legend and the caption."""
    for ax, run in zip(axes, runs, strict=True):
        _panel(ax, run, end, n)
    axes[0].set_ylabel("vehicles, in order of arrival", fontstyle="italic")
    handles = [
        Line2D([], [], color=COLOURS["completed"], lw=1.4, marker="o", ms=4, label="served"),
        Line2D(
            [],
            [],
            color=COLOURS["reneged"],
            lw=1.4,
            marker="|",
            ms=8,
            mew=1.6,
            label="gave up waiting",
        ),
        Line2D(
            [],
            [],
            color=COLOURS["balked"],
            lw=0,
            marker="o",
            ms=5,
            mfc="none",
            mew=1.2,
            label="drove past",
        ),
        Line2D([], [], color=COLOURS["in_system"], lw=1.0, alpha=0.7, label="inside at close"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.0),
        prop={"style": "italic", "size": 10},
    )
    if caption:
        fig.suptitle(caption, fontstyle="italic", fontsize=13, color=INK, y=0.985)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96 if caption else 1))


def _panel(ax: Axes, run: Run, end: float, n: int) -> None:
    ax.set_facecolor(PAPER)
    rush = [w for w in run.params.arrivals.rush if w[2] > 1]
    peak = max((m for _, _, m in rush), default=1.0)
    hours = run.horizon / 60
    for start, stop, multiple in rush:  # the rush hours, darker where busier
        if start < hours:
            alpha = (multiple - 1) / (peak - 1) if peak > 1 else 1.0
            ax.axvspan(
                start,
                min(stop, hours),
                color=RUSH,
                alpha=0.35 + 0.65 * alpha,
                lw=0,
                zorder=0,
            )
    for start, stop, multiple in run.params.arrivals.rush:  # no new vehicles
        if multiple == 0 and start < hours:
            ax.axvspan(
                start,
                min(stop, hours),
                facecolor="none",
                edgecolor=RULE,
                hatch="////",
                lw=0,
                zorder=0,
            )
    ax.axvline(run.horizon / 60, color=INK_2, lw=0.8, ls=(0, (2, 3)), zorder=1)

    v = run.visits
    for y, arrived, left, outcome in zip(
        v["vehicle"].tolist(),
        v["arrived"].tolist(),
        v["left"].tolist(),
        v["outcome"].tolist(),
        strict=True,
    ):
        t0 = arrived / 60
        colour = COLOURS[outcome]
        if outcome == "balked":
            ax.plot(t0, y, marker="o", ms=3.2, mfc="none", mec=colour, mew=0.9, zorder=3)
            continue
        if outcome == "in_system":
            ax.plot([t0, run.closed_at / 60], [y, y], color=colour, lw=0.8, alpha=0.7, zorder=2)
            continue
        t1 = left / 60
        ax.plot([t0, t1], [y, y], color=colour, lw=0.9, solid_capstyle="butt", zorder=2)
        if outcome == "completed":
            ax.plot(t1, y, marker="o", ms=2.4, color=colour, zorder=3)
        else:
            ax.plot(t1, y, marker="|", ms=4.5, mew=1.1, color=colour, zorder=3)

    counts = v["outcome"].value_counts()
    ax.set_title(
        f"{run.name}\n",
        loc="left",
        fontsize=14,
        fontstyle="italic",
        color=INK,
        pad=2,
    )
    ax.text(
        0,
        1.012,
        f"{len(v)} arrived · {counts.get('completed', 0)} served · "
        f"{counts.get('reneged', 0)} gave up · {counts.get('balked', 0)} drove past",
        transform=ax.transAxes,
        fontsize=9.5,
        color=INK_2,
        fontstyle="italic",
        va="bottom",
    )
    ax.set_xlim(0, end / 60 + 0.1)
    ax.set_ylim(n + 2, -1)
    ax.set_xlabel("hours since the doors opened", fontstyle="italic")
    ax.set_xticks(range(int(end // 60) + 1))
    ax.tick_params(length=0, labelsize=9)
    ax.grid(axis="x", color=RULE, lw=0.5)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
