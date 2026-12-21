"""Interactive figures for the dashboard (Plotly).

One palette for everything, checked for colour-blind separation on the
dashboard's dark surface. DES is always blue and the hybrid always vermilion;
outcomes and personalities keep their colours in every chart.

Every set of colours that shares a chart passes the dataviz validator's
all-pairs checks on ``SURFACE`` (OKLab ΔE ≥ 8 under protanopia and
deuteranopia, ≥ 15 for normal vision, ≥ 3:1 contrast): the two models; the
three outcomes; the personality ramp (ordinal). Across charts no outcome can
pass for a model at a glance (normal-vision ΔE ≥ 15). The grey for vehicles
still inside is context, not a category, and is kept out of the check.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from vssim import params as p
from vssim.engine import OUTCOMES, STAGES, Run
from vssim.kpis import KPI

# ─── Palette ───────────────────────────────────────────────────────────────────

SURFACE = "#11151f"
INK = "#ece6d8"
INK_2 = "#9aa0ab"
GRID = "#262b36"
AXIS = "#3a404c"

MODEL_COLOURS = {"DES": "#5b8fe0", "Hybrid": "#e05a3a"}
OUTCOME_COLOURS = {
    "completed": "#1ab28c",
    "balked": "#bc9a1a",
    "reneged": "#a85186",
    "in_system": "#5d6472",
}
OUTCOME_LABELS = {
    "completed": "Completed",
    "balked": "Balked",
    "reneged": "Reneged",
    "in_system": "Still inside",
}
# Personalities are ordered (most to least patient by default), so they get one hue,
# light to deep, kept apart from the outcome colours they appear beside.
PERSONALITY_RAMP = {
    1: ("#9a80e6",),
    2: ("#c4b3f2", "#6a46d6"),
    3: ("#d6c9f5", "#9a80e6", "#6a46d6"),
    4: ("#e3dafa", "#b39ced", "#8462df", "#5a36c4"),
}
# Sensitivity: the assumption turned down, and turned up (validated on SURFACE).
TURN_COLOURS = {"low": "#2a9fd0", "high": "#c98a1a"}


FACILITY_FIELDS = (
    "advisors",
    "inspection_bays",
    "general_bays",
    "express_bays",
    "mechanics",
    "juniors",
)

PERSONALITY_SYMBOLS = ("circle", "diamond", "square", "triangle-up")
"""A second cue beside the ramp's lightness, which is close between neighbours."""


def _luminance(colour: str) -> float:
    def channel(c: int) -> float:
        x = c / 255
        return x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4

    r, g, b = (channel(int(colour[i : i + 2], 16)) for i in (1, 3, 5))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    """WCAG contrast ratio of two ``#rrggbb`` colours."""
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def ink_on(fill: str) -> str:
    """The text colour, dark or white, that reads best on ``fill``."""
    return max((SURFACE, "#ffffff"), key=lambda ink: contrast(ink, fill))


def personality_colours(params: p.Params) -> dict[str, str]:
    names = params.customers.names
    return dict(zip(names, PERSONALITY_RAMP[len(names)], strict=True))


FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'


TITLE_BAND = 36
"""Pixels at the top for a chart's title."""
LEGEND_BAND = 26
"""Pixels for one row of legend, just under the title."""
PANEL_BAND = 22
"""Pixels for the title of the first panel in a chart made of panels."""


def _style(
    fig: go.Figure,
    title: str = "",
    height: int = 380,
    legend: bool = True,
    panels: bool = False,
) -> go.Figure:
    """The dashboard's look, and a layout that holds at any width.

    The title sits at the top left and the legend starts on the line below it,
    so a legend that wraps in a narrow column grows downwards, pushing the plot
    down (plotly widens the top margin), never up into the title.
    """
    top = (TITLE_BAND if title else 12) + (LEGEND_BAND if legend else 0)
    fig.update_layout(
        title={
            "text": title,
            "x": 0,
            "xanchor": "left",
            "yref": "container",
            "y": 1,
            "yanchor": "top",
            "pad": {"t": 12},
            "font": {"size": 15, "color": INK},
        },
        height=height,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font={"family": FONT, "color": INK_2, "size": 12},
        margin={"l": 8, "r": 16, "t": top + (PANEL_BAND if panels else 0), "b": 8},
        showlegend=legend,
        legend={
            "orientation": "h",
            "yref": "container",
            "yanchor": "top",
            "y": 1 - (TITLE_BAND if title else 8) / height,
            "xanchor": "left",
            "x": 0,
            "font": {"color": INK_2},
            "bgcolor": "rgba(0,0,0,0)",
            "traceorder": "normal",
        },
        hoverlabel={
            "bgcolor": "#1b2130",
            "bordercolor": AXIS,
            "font": {"family": FONT, "color": INK},
        },
        bargap=0.35,
        bargroupgap=0.08,
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS, tickfont={"color": INK_2})
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS, tickfont={"color": INK_2})
    return fig


# ─── One day ───────────────────────────────────────────────────────────────────


def outcomes(runs: Sequence[Run]) -> go.Figure:
    """Where every arrival ended up: one stacked bar per model."""
    fig = go.Figure()
    names = [r.name for r in runs]
    counts = {r.name: r.visits["outcome"].value_counts() for r in runs}
    for outcome in OUTCOMES:
        values = [int(counts[n].get(outcome, 0)) for n in names]
        fig.add_bar(
            name=OUTCOME_LABELS[outcome],
            y=names,
            x=values,
            orientation="h",
            marker={"color": OUTCOME_COLOURS[outcome], "line": {"color": SURFACE, "width": 2}},
            text=[str(v) if v else "" for v in values],
            textposition="inside",
            insidetextanchor="middle",
            textfont={"color": ink_on(OUTCOME_COLOURS[outcome])},
            hovertemplate=f"%{{y}} · {OUTCOME_LABELS[outcome]}: %{{x}} vehicles<extra></extra>",
        )
    fig.update_layout(barmode="stack")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title_text="vehicles")
    return _style(fig, "Where every arrival ended up", height=240)


def queues(runs: Sequence[Run]) -> go.Figure:
    """Queue length at each stage through the day, one small panel per stage."""
    titles = {
        "Advisor": "waiting for an advisor",
        "Inspection": "waiting for inspection",
        "General": "waiting for a general bay",
        "Express": "waiting for an express bay",
        "Mechanic": "in a bay, waiting for a mechanic",
    }  # an express job waiting for a junior is counted once, with the mechanics
    # A stage the centre has, or one somebody queued for: a desk whose only advisor is
    # off sick has nobody on duty all day, and that is where the queue builds.
    stages = [
        s
        for s in STAGES
        if s in titles and any(r.trace[f"on_{s}"].any() or r.trace[f"q_{s}"].any() for r in runs)
    ] or ["Advisor"]
    fig = make_subplots(
        rows=len(stages),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=[titles[s] for s in stages],
    )
    for i, stage in enumerate(stages, start=1):
        for run in runs:
            fig.add_scatter(
                row=i,
                col=1,
                x=run.trace["time"] / 60.0,
                y=run.trace[f"q_{stage}"],
                mode="lines",
                line={"color": MODEL_COLOURS[run.name], "width": 2, "shape": "hv"},
                name=run.name,
                legendgroup=run.name,
                showlegend=i == 1,
                hovertemplate=f"{run.name} · hour %{{x:.1f}}: %{{y}} waiting<extra></extra>",
            )
    fig.update_xaxes(title_text="hours since opening", row=len(stages), col=1)
    fig.update_annotations(font={"color": INK_2, "size": 12}, x=0, xanchor="left")
    fig.update_layout(hovermode="x unified")
    return _style(fig, "Queues through the day", height=150 + 130 * len(stages), panels=True)


def waits(runs: Sequence[Run]) -> go.Figure:
    """Distribution of each stage's waits, among vehicles served there."""
    fig = go.Figure()
    for run in runs:
        v = run.visits
        for stage, column in (
            ("Advisor", "wait_advisor"),
            ("Inspection", "wait_inspection"),
            ("Bay", "wait_bay"),
            ("Mechanic", "wait_mechanic"),
        ):
            if v[column].isna().all():
                continue
            values = v[column].dropna().astype(float)
            fig.add_box(
                x=values,
                y=[stage] * len(values),
                name=run.name,
                legendgroup=run.name,
                showlegend=stage == "Advisor",
                orientation="h",
                marker={"color": MODEL_COLOURS[run.name], "size": 5, "opacity": 0.6},
                line={"color": MODEL_COLOURS[run.name], "width": 1.5},
                fillcolor="rgba(0,0,0,0)",
                boxpoints="all",
                jitter=0.4,
                pointpos=0,
                hovertemplate=f"{run.name} · %{{y}}: %{{x:.1f}} min<extra></extra>",
            )
    fig.update_layout(boxmode="group")
    fig.update_yaxes(
        categoryorder="array",
        categoryarray=["Mechanic", "Bay", "Inspection", "Advisor"],
        showgrid=False,
    )
    fig.update_xaxes(
        title_text="minutes queued (vehicles served at that stage)", rangemode="tozero"
    )
    return _style(fig, "How long the queues were", height=380)


def utilisation(table: pd.DataFrame) -> go.Figure:
    """Share of each resource in use, from :func:`vssim.experiment.compare`'s output."""
    keys = [
        "util_advisor",
        "util_inspection",
        "util_general",
        "util_express",
        "util_mechanic",
        "util_junior",
    ]
    labels = ["Advisors", "Inspection", "General bays", "Express bays", "Mechanics", "Juniors"]
    return _paired_bars(
        table, keys, labels, "How busy each resource was", "% of on-duty time in use"
    )


def stage_waits(table: pd.DataFrame) -> go.Figure:
    keys = [
        "wait_advisor",
        "wait_inspection",
        "wait_bay",
        "wait_mechanic",
        "wait_total",
        "wait_entered",
    ]
    labels = [
        "Advisor",
        "Inspection",
        "Bay",
        "Mechanic",
        "Total per completed visit",
        "Per vehicle that came in",
    ]
    return _paired_bars(table, keys, labels, "Mean wait, with 95% confidence intervals", "minutes")


def money(table: pd.DataFrame) -> go.Figure:
    keys = ["revenue", "wages", "bay_costs", "net_profit", "goodwill", "net_value"]
    labels = [
        "Revenue",
        "Wages",
        "Bay running costs",
        "Net profit",
        "Future margin lost",
        "Profit after goodwill",
    ]
    return _paired_bars(
        table, keys, labels, "The day in dollars, with 95% confidence intervals", "$"
    )


def _paired_bars(
    table: pd.DataFrame, keys: list[str], labels: list[str], title: str, axis: str
) -> go.Figure:
    fig = go.Figure()
    present = [
        (k, lab)
        for k, lab in zip(keys, labels, strict=True)
        if k in table.index
        and table.loc[k, ["des", "hybrid"]].notna().any()
        and table.loc[k, ["des", "hybrid"]].astype(float).abs().sum() > 0
    ]
    for column, name in (("des", "DES"), ("hybrid", "Hybrid")):
        rows = table.loc[[k for k, _ in present]]
        means = rows[column].astype(float).tolist()
        cis = rows[f"{column}_ci"].astype(float).tolist()
        fig.add_bar(
            name=name,
            y=[lab for _, lab in present],
            x=means,
            orientation="h",
            marker={"color": MODEL_COLOURS[name], "line": {"color": SURFACE, "width": 2}},
            error_x={
                "type": "data",
                "array": [0 if math.isnan(c) else c for c in cis],
                "color": INK_2,
                "thickness": 1.2,
                "width": 4,
            },
            customdata=[
                [KPI[k].format(m), KPI[k].format(c) if not math.isnan(c) else "—"]
                for (k, _), m, c in zip(present, means, cis, strict=True)
            ],
            hovertemplate=f"{name} · %{{y}}: %{{customdata[0]}} ± %{{customdata[1]}}<extra></extra>",
        )
    fig.update_layout(barmode="group")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title_text=axis)
    return _style(fig, title, height=110 + 70 * len(present))


def by_personality(runs: Sequence[Run]) -> go.Figure:
    """Outcome shares for each personality, side by side for each model."""
    fig = make_subplots(
        rows=1,
        cols=len(runs),
        shared_yaxes=True,
        horizontal_spacing=0.1,
    )
    for col, run in enumerate(runs, start=1):
        share = (
            pd.crosstab(
                run.visits["personality"], run.visits["outcome"], normalize="index"
            ).reindex(
                index=list(run.params.customers.names), columns=list(OUTCOMES), fill_value=0.0
            )
            * 100
        )
        for outcome in OUTCOMES:
            fig.add_bar(
                row=1,
                col=col,
                y=share.index,
                x=share[outcome],
                orientation="h",
                name=OUTCOME_LABELS[outcome],
                legendgroup=outcome,
                showlegend=col == 1,
                marker={"color": OUTCOME_COLOURS[outcome], "line": {"color": SURFACE, "width": 2}},
                text=[f"{v:.0f}%" if v >= 8 else "" for v in share[outcome]],
                textposition="inside",
                textangle=0,
                insidetextanchor="middle",
                textfont={"color": ink_on(OUTCOME_COLOURS[outcome])},
                hovertemplate=f"{run.name} · %{{y}} · {OUTCOME_LABELS[outcome]}: %{{x:.1f}}%<extra></extra>",
            )
    fig.update_layout(barmode="stack", uniformtext={"minsize": 10, "mode": "hide"})
    fig.update_yaxes(autorange="reversed", showgrid=False)
    for col, run in enumerate(runs, start=1):
        # the model's name under its panel: above, it would meet a wrapped legend
        fig.update_xaxes(range=[0, 100], title_text=f"{run.name}: % of arrivals", row=1, col=col)
        came = run.visits["personality"].value_counts()
        for name in run.params.customers.names:
            if not came.get(name, 0):  # an empty row would read as a missing bar
                fig.add_annotation(
                    row=1,
                    col=col,
                    x=50,
                    y=name,
                    text="none arrived",
                    showarrow=False,
                    font={"color": INK_2, "size": 11},
                )
    return _style(fig, "Who walked out", height=340)


def moods(run: Run) -> go.Figure:
    """How each personality's mood moved from arrival to departure (hybrid only)."""
    fig = go.Figure()
    v = run.visits.dropna(subset=["mood_start", "mood_end"])
    colours = personality_colours(run.params)
    upset = run.params.customers.upset_below
    for name, symbol in zip(run.params.customers.names, PERSONALITY_SYMBOLS, strict=False):
        sub = v[v["personality"] == name]
        fig.add_scatter(
            x=sub["mood_start"],
            y=sub["mood_end"],
            mode="markers",
            name=name,
            marker={
                "color": colours[name],
                "symbol": symbol,
                "size": 8,
                "opacity": 0.85,
                "line": {"color": SURFACE, "width": 1},
            },
            customdata=sub[["vehicle", "outcome"]],
            hovertemplate="vehicle %{customdata[0]} · %{customdata[1]}<br>mood %{x:.2f} → %{y:.2f}<extra>"
            + name
            + "</extra>",
        )
    fig.add_scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        line={"color": AXIS, "width": 1, "dash": "dot"},
        hoverinfo="skip",
        showlegend=False,
    )
    fig.add_hline(y=upset, line={"color": AXIS, "width": 1})
    fig.add_annotation(
        x=0.02,
        y=upset,
        text="upset: balks sooner",
        showarrow=False,
        yanchor="bottom",
        xanchor="left",
        font={"color": INK_2, "size": 11},
    )
    fig.update_xaxes(title_text="mood on arrival", range=[0, 1.02])
    fig.update_yaxes(title_text="mood on leaving", range=[0, 1.02])
    return _style(fig, "Waiting wears moods down", height=420)


def hourly(runs: Sequence[Run]) -> go.Figure:
    """Arrivals and completions per hour."""
    fig = go.Figure()
    hours = int(max(r.closed_at for r in runs) // 60) + 1
    arrivals = (runs[0].visits["arrived"] // 60).value_counts().reindex(range(hours), fill_value=0)
    fig.add_bar(
        x=list(range(hours)),
        y=arrivals.values,
        name="Arrivals",
        marker={"color": "#3a4152"},
        hovertemplate="hour %{x}: %{y} arrivals<extra></extra>",
    )
    for run in runs:
        done = run.visits[run.visits["outcome"] == "completed"]
        per_hour = (done["left"] // 60).value_counts().reindex(range(hours), fill_value=0)
        fig.add_scatter(
            x=list(range(hours)),
            y=per_hour.values,
            mode="lines+markers",
            name=f"{run.name} completions",
            line={"color": MODEL_COLOURS[run.name], "width": 2},
            marker={"size": 8, "line": {"color": SURFACE, "width": 2}},
            hovertemplate=f"{run.name} · hour %{{x}}: %{{y}} completed<extra></extra>",
        )
    fig.add_vline(x=runs[0].horizon / 60 - 0.5, line={"color": INK_2, "width": 1, "dash": "dot"})
    fig.update_xaxes(title_text="hour since opening", tickformat="d")
    fig.update_yaxes(title_text="vehicles")
    return _style(fig, "Arrivals and completions by the hour", height=380)


# ─── The sweep ─────────────────────────────────────────────────────────────────


CONTENDER = "#c9c3b5"
"""Facilities the data cannot tell from the best: a light ink, not a model colour."""
RULED_OUT = "#4a5160"
"""Facilities shown to be worse: recede towards the surface."""


def frontier(results: pd.DataFrame, kpi: str, current: p.Facility | None = None) -> go.Figure:
    """Every facility tried: head-count against the objective, best marked.

    Contenders (statistically tied with the best) are drawn in light ink, the
    rest recede; the best is a star and today's set-up a ring. Shape and the
    legend carry each role as well as colour.
    """
    fig = go.Figure()
    label = KPI[kpi].label
    tied = (
        results["contender"].astype(bool)
        if "contender" in results
        else pd.Series(True, index=results.index)
    )
    hover = (
        "%{customdata[0]} adv · %{customdata[1]} insp · %{customdata[2]} gen · "
        "%{customdata[3]} exp · %{customdata[4]} mech (0: one per bay) · %{customdata[5]} jr<br>"
        + label
        + ": %{customdata[6]}<extra>%{fullData.name}</extra>"
    )
    for name, rows, colour in (
        ("worse than the best", results[~tied], RULED_OUT),
        ("contender", results[tied], CONTENDER),
    ):
        if rows.empty:
            continue
        custom = [
            [
                *(int(r.get(field, 0) or 0) for field in FACILITY_FIELDS),
                KPI[kpi].format_ci(r[kpi], r[f"{kpi}_ci"]),
            ]
            for _, r in rows.iterrows()
        ]
        fig.add_scatter(
            x=rows["staff"],
            y=rows[kpi],
            mode="markers",
            name=name,
            marker={
                "color": colour,
                "size": 9,
                "line": {"color": SURFACE, "width": 1.5},
            },
            error_y={
                "type": "data",
                "array": rows[f"{kpi}_ci"].fillna(0),
                "color": colour,
                "thickness": 1,
                "width": 0,
            },
            customdata=custom,
            hovertemplate=hover,
        )
    best = results.iloc[0]
    fig.add_scatter(
        x=[best["staff"]],
        y=[best[kpi]],
        mode="markers",
        name="best",
        marker={
            "color": INK,
            "size": 16,
            "symbol": "star",
            "line": {"color": SURFACE, "width": 1.5},
        },
        hoverinfo="skip",
    )
    if current is not None:
        match = results[
            (results["advisors"] == current.advisors)
            & (results["inspection_bays"] == current.inspection_bays)
            & (results["general_bays"] == current.general_bays)
            & (results["express_bays"] == current.express_bays)
            & (results["mechanics"] == (current.mechanics or 0))
            & (results.get("juniors", 0) == current.juniors)
        ]
        if not match.empty:
            fig.add_scatter(
                x=match["staff"],
                y=match[kpi],
                mode="markers",
                name="today's set-up",
                marker={"color": INK, "size": 16, "symbol": "circle-open", "line": {"width": 2}},
                hoverinfo="skip",
            )
    fig.update_xaxes(title_text="staff on shift", dtick=1)
    fig.update_yaxes(title_text=label)
    return _style(fig, f"{label} against head-count", height=420)


# ─── Sensitivity ───────────────────────────────────────────────────────────────


def tornado(table: pd.DataFrame) -> go.Figure:
    """How far the KPI moves when each assumption is turned down and up.

    ``table`` is :func:`vssim.experiment.sensitivity`'s output, biggest swing first.
    """
    kpi = KPI[table.attrs["kpi"]]
    pct = round(100 * table.attrs["change"])
    fig = go.Figure()
    for side, sign in (("low", "−"), ("high", "+")):
        values = table[side].astype(float)
        cis = table[f"{side}_ci"].astype(float).fillna(0.0)
        fig.add_bar(
            name=f"assumption {sign}{pct}%",
            y=table["label"],
            x=values,
            orientation="h",
            marker={"color": TURN_COLOURS[side], "line": {"color": SURFACE, "width": 2}},
            error_x={"type": "data", "array": cis, "color": INK_2, "thickness": 1.2, "width": 4},
            customdata=[[kpi.format_ci(v, c)] for v, c in zip(values, cis, strict=True)],
            hovertemplate=f"%{{y}} {sign}{pct}%: %{{customdata[0]}}<extra></extra>",
        )
    fig.add_vline(x=0, line={"color": AXIS, "width": 1})
    fig.update_layout(barmode="group")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title_text=f"change in {kpi.label.lower()} ({kpi.unit or 'count'})")
    return _style(
        fig,
        f"What moves {kpi.label.lower()}: each assumption ±{pct}%",
        height=120 + 46 * len(table),
    )


MORRIS_COLOURS = {"size": "#c98a1a", "spread": "#2a9fd0"}


def morris(table: pd.DataFrame) -> go.Figure:
    """Each assumption's typical effect and how much it varies, from Morris screening.

    ``table`` is :func:`vssim.experiment.morris`'s output, biggest effect first.
    """
    kpi = KPI[table.attrs["kpi"]]
    pct = round(100 * table.attrs["change"])
    size = table["mu_star"].astype(float)
    cis = table["mu_star_ci"].astype(float).fillna(0.0)
    spread = table["sigma"].astype(float)
    push = table["mu"].astype(float)
    fig = go.Figure()
    fig.add_bar(
        name="size of effect (μ*)",
        y=table["label"],
        x=size,
        orientation="h",
        marker={"color": MORRIS_COLOURS["size"], "line": {"color": SURFACE, "width": 2}},
        error_x={"type": "data", "array": cis, "color": INK_2, "thickness": 1.2, "width": 4},
        customdata=[
            [kpi.format_ci(m, c), kpi.format_delta(d)]
            for m, c, d in zip(size, cis, push, strict=True)
        ],
        hovertemplate="%{y}: %{customdata[0]}, on average %{customdata[1]}<extra></extra>",
    )
    fig.add_bar(
        name="spread (σ): depends on the others",
        y=table["label"],
        x=spread,
        orientation="h",
        marker={"color": MORRIS_COLOURS["spread"], "line": {"color": SURFACE, "width": 2}},
        customdata=[[kpi.format(v)] for v in spread],
        hovertemplate="%{y}: spread %{customdata[0]}<extra></extra>",
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(
        title_text=f"change in {kpi.label.lower()} from −{pct}% to +{pct}% ({kpi.unit or 'count'})",
        rangemode="tozero",
    )
    return _style(
        fig,
        f"What moves {kpi.label.lower()}, with every assumption moving at once",
        height=120 + 46 * len(table),
    )


# ─── Under pressure ────────────────────────────────────────────────────────────


def _rgba(colour: str, alpha: float) -> str:
    r, g, b = (int(colour[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


def stress(table: pd.DataFrame, kpi: str) -> go.Figure:
    """One KPI for both models across demand levels, with 95 % bands.

    ``table`` is :func:`vssim.experiment.stress`'s output.
    """
    k = KPI[kpi]
    rows = table[table["kpi"] == kpi].sort_values("demand")
    x = rows["demand"].astype(float).tolist()
    fig = go.Figure()
    for column, name in (("des", "DES"), ("hybrid", "Hybrid")):
        mean = rows[column].astype(float)
        half = rows[f"{column}_ci"].astype(float).fillna(0.0)
        colour = MODEL_COLOURS[name]
        fig.add_scatter(
            x=x + x[::-1],
            y=(mean + half).tolist() + (mean - half).tolist()[::-1],
            mode="lines",
            fill="toself",
            fillcolor=_rgba(colour, 0.16),
            line={"width": 0},
            hoverinfo="skip",
            showlegend=False,
        )
        fig.add_scatter(
            x=x,
            y=mean,
            name=name,
            mode="lines+markers",
            line={"color": colour, "width": 2},
            marker={"size": 8, "line": {"color": SURFACE, "width": 2}},
            customdata=[[k.format_ci(m, h)] for m, h in zip(mean, half, strict=True)],
            hovertemplate=f"{name} at demand ×%{{x:g}}: %{{customdata[0]}}<extra></extra>",
        )
    fig.update_xaxes(
        title_text="demand (× the usual arrival rate)",
        tickvals=x,
        ticktext=[f"×{d:g}" for d in x],
    )
    fig.update_yaxes(title_text=f"{k.label} ({k.unit})" if k.unit else k.label)
    return _style(fig, f"{k.label} as demand rises", height=360)
