"""Interactive figures for the dashboard (Plotly).

One palette for everything, checked for colour-blind separation on the
dashboard's dark surface. DES is always blue and the hybrid always orange;
outcomes and personalities keep their colours in every chart.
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

MODEL_COLOURS = {"DES": "#5b8fe0", "Hybrid": "#e2643a"}
OUTCOME_COLOURS = {
    "completed": "#14ae8a",
    "balked": "#cf8c12",
    "reneged": "#e04a6e",
    "in_system": "#5d6472",
}
OUTCOME_LABELS = {
    "completed": "Completed",
    "balked": "Balked",
    "reneged": "Reneged",
    "in_system": "Still inside",
}
# Personalities are ordered (most to least patient), so they get one hue, light to deep,
# kept apart from the outcome colours they appear beside.
PERSONALITY_COLOURS = dict(zip(p.PERSONALITY_NAMES, ("#d6c9f5", "#9a80e6", "#6a46d6"), strict=True))

FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'


def _style(fig: go.Figure, title: str = "", height: int = 380, legend: bool = True) -> go.Figure:
    fig.update_layout(
        title={"text": title, "x": 0, "xanchor": "left", "font": {"size": 15, "color": INK}},
        height=height,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font={"family": FONT, "color": INK_2, "size": 12},
        margin={"l": 8, "r": 16, "t": 48 if title else 16, "b": 8},
        showlegend=legend,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.0,
            "xanchor": "right",
            "x": 1,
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
            textfont={"color": "#ffffff"},
            hovertemplate=f"%{{y}} · {OUTCOME_LABELS[outcome]}: %{{x}} vehicles<extra></extra>",
        )
    fig.update_layout(barmode="stack")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title_text="vehicles")
    return _style(fig, "Where every arrival ended up", height=240)


def queues(runs: Sequence[Run]) -> go.Figure:
    """Queue length at each stage through the day, one small panel per stage."""
    stages = [s for s in STAGES if s != "Express" or all(r.facility.express_bays for r in runs)]
    fig = make_subplots(
        rows=len(stages),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=[
            f"waiting for {s.lower()}" + (" bay" if s in ("General", "Express") else "")
            for s in stages
        ],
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
    return _style(fig, "Queues through the day", height=150 + 130 * len(stages))


def waits(runs: Sequence[Run]) -> go.Figure:
    """Distribution of each stage's waits, among vehicles served there."""
    fig = go.Figure()
    for run in runs:
        v = run.visits
        for stage, column in (
            ("Advisor", "wait_advisor"),
            ("Inspection", "wait_inspection"),
            ("Bay", "wait_bay"),
        ):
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
        categoryorder="array", categoryarray=["Bay", "Inspection", "Advisor"], showgrid=False
    )
    fig.update_xaxes(
        title_text="minutes queued (vehicles served at that stage)", rangemode="tozero"
    )
    return _style(fig, "How long the queues were", height=380)


def utilisation(table: pd.DataFrame) -> go.Figure:
    """Share of each resource in use, from :func:`vssim.experiment.compare`'s output."""
    keys = ["util_advisor", "util_inspection", "util_general", "util_express"]
    labels = ["Advisors", "Inspection", "General bays", "Express bays"]
    return _paired_bars(table, keys, labels, "How busy each resource was", "% of the day in use")


def stage_waits(table: pd.DataFrame) -> go.Figure:
    keys = ["wait_advisor", "wait_inspection", "wait_bay", "wait_total"]
    labels = ["Advisor", "Inspection", "Bay", "Total per completed visit"]
    return _paired_bars(table, keys, labels, "Mean wait, with 95% confidence intervals", "minutes")


def money(table: pd.DataFrame) -> go.Figure:
    keys = ["revenue", "wages", "net_profit", "lost_revenue"]
    labels = ["Revenue", "Wages", "Net profit", "Lost to walk-outs"]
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
        if k in table.index and table.loc[k, ["des", "hybrid"]].notna().any()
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
        subplot_titles=[r.name for r in runs],
        horizontal_spacing=0.04,
    )
    for col, run in enumerate(runs, start=1):
        share = (
            pd.crosstab(
                run.visits["personality"], run.visits["outcome"], normalize="index"
            ).reindex(index=list(p.PERSONALITY_NAMES), columns=list(OUTCOMES), fill_value=0.0)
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
                insidetextanchor="middle",
                textfont={"color": "#ffffff"},
                hovertemplate=f"{run.name} · %{{y}} · {OUTCOME_LABELS[outcome]}: %{{x:.1f}}%<extra></extra>",
            )
    fig.update_layout(barmode="stack")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(range=[0, 100], title_text="% of that personality's arrivals")
    fig.update_annotations(font={"color": INK, "size": 13})
    _style(fig, "Who walked out", height=340)
    fig.update_layout(
        legend={"yanchor": "top", "y": -0.28, "xanchor": "left", "x": 0}, margin={"b": 40}
    )
    return fig


def moods(run: Run) -> go.Figure:
    """How each personality's mood moved from arrival to departure (hybrid only)."""
    fig = go.Figure()
    v = run.visits.dropna(subset=["mood_start", "mood_end"])
    for name in p.PERSONALITY_NAMES:
        sub = v[v["personality"] == name]
        fig.add_scatter(
            x=sub["mood_start"],
            y=sub["mood_end"],
            mode="markers",
            name=name,
            marker={
                "color": PERSONALITY_COLOURS[name],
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
    fig.add_hline(y=p.UPSET_BELOW, line={"color": AXIS, "width": 1})
    fig.add_annotation(
        x=0.02,
        y=p.UPSET_BELOW,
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
    fig.update_xaxes(title_text="hour since opening", dtick=1)
    fig.update_yaxes(title_text="vehicles")
    return _style(fig, "Arrivals and completions by the hour", height=340)


# ─── The sweep ─────────────────────────────────────────────────────────────────


def frontier(results: pd.DataFrame, kpi: str, current: p.Facility | None = None) -> go.Figure:
    """Every facility tried: head-count against the objective, best marked."""
    fig = go.Figure()
    label = KPI[kpi].label
    custom = results[["advisors", "inspection_bays", "general_bays", "express_bays"]].to_numpy()
    fig.add_scatter(
        x=results["staff"],
        y=results[kpi],
        mode="markers",
        name="facility tried",
        marker={
            "color": MODEL_COLOURS["DES"],
            "size": 9,
            "opacity": 0.75,
            "line": {"color": SURFACE, "width": 1.5},
        },
        error_y={
            "type": "data",
            "array": results[f"{kpi}_ci"].fillna(0),
            "color": GRID,
            "thickness": 1,
            "width": 0,
        },
        customdata=custom,
        hovertemplate="%{customdata[0]} adv · %{customdata[1]} insp · %{customdata[2]} gen · %{customdata[3]} exp<br>"
        + label
        + ": %{y:,.1f}<extra></extra>",
    )
    best = results.iloc[0]
    fig.add_scatter(
        x=[best["staff"]],
        y=[best[kpi]],
        mode="markers",
        name="best",
        marker={
            "color": MODEL_COLOURS["Hybrid"],
            "size": 14,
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
        ]
        if not match.empty:
            fig.add_scatter(
                x=match["staff"],
                y=match[kpi],
                mode="markers",
                name="today's set-up",
                marker={"color": INK, "size": 14, "symbol": "circle-open", "line": {"width": 2}},
                hoverinfo="skip",
            )
    fig.update_xaxes(title_text="staff on shift", dtick=1)
    fig.update_yaxes(title_text=label)
    return _style(fig, f"{label} against head-count", height=420)
