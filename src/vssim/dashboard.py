"""The dashboard. Start it with ``vssim app`` (or ``streamlit run app.py``).

Everything runs inside :func:`main`, behind a ``__name__`` guard: Streamlit
registers the page script as ``__main__``, so the sweep's worker processes
import it on start-up and must not redraw the dashboard when they do.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, TypeVar

import pandas as pd
import streamlit as st
from streamlit import runtime

from vssim import charts
from vssim import params as p
from vssim.engine import MODEL_NAMES, MODELS, Run, Scenario, simulate
from vssim.experiment import OBJECTIVES, compare, grid, sweep
from vssim.kpis import KPI, KPIS

THEME = {
    "theme.base": "dark",
    "theme.primaryColor": "#e2643a",
    "theme.backgroundColor": "#0b0e15",
    "theme.secondaryBackgroundColor": "#11151f",
    "theme.textColor": "#ece6d8",
}
"""Also in ``.streamlit/config.toml``; ``vssim app`` passes it on the command line."""

CSS = """
<style>
  .block-container { padding-top: 2.2rem; max-width: 1400px; }
  h1, h1 span { font-family: Georgia, "Times New Roman", serif !important; font-style: italic; font-weight: 400 !important; }
  .lede { color: #9aa0ab; font-style: italic; margin-top: -0.6rem; }
  [data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }
</style>
"""

FACILITY_KEYS = ("advisors", "inspection_bays", "general_bays", "express_bays")
F = TypeVar("F", bound=Callable[..., Any])

HEADLINE = ("completion_rate", "renege_rate", "wait_total", "net_profit")


def _cache(max_entries: int) -> Callable[[F], F]:
    """``st.cache_data`` inside a running app; a no-op elsewhere.

    The sweep's worker processes import this module without a Streamlit runtime,
    where the real decorator would only log warnings.
    """
    if runtime.exists():
        return st.cache_data(show_spinner=False, max_entries=max_entries)  # type: ignore[return-value]
    return lambda function: function


@_cache(max_entries=64)
def _day(model: str, scenario: Scenario, seed: int) -> Run:
    return simulate(model, scenario, seed)  # type: ignore[arg-type]


@_cache(max_entries=32)
def _across_days(scenario: Scenario, seed: int, reps: int) -> pd.DataFrame:
    return compare(scenario, seed, reps)


def _sidebar() -> tuple[Scenario, int, int]:
    default = p.Facility()
    for key in FACILITY_KEYS:
        st.session_state.setdefault(key, getattr(default, key))

    with st.sidebar:
        st.markdown("### The centre")
        c1, c2 = st.columns(2)
        c1.number_input("Advisors", 1, 12, key="advisors", help="Desks booking vehicles in.")
        c2.number_input(
            "Inspection", 1, 12, key="inspection_bays", help="Bays for the first inspection."
        )
        c1.number_input("General bays", 1, 30, key="general_bays", help="Bays for full repairs.")
        c2.number_input(
            "Express bays",
            0,
            12,
            key="express_bays",
            help="Bays for small jobs. With none, small jobs queue for a general bay.",
        )

        st.markdown("### The day")
        hours = st.slider(
            "Hours open",
            2,
            24,
            int(p.HORIZON // 60),
            key="hours",
            help="The doors close after this.",
        )
        demand = st.slider(
            "Demand",
            0.25,
            3.0,
            1.0,
            0.05,
            key="demand",
            format="×%.2f",
            help="Scales the arrival rate at every hour. ×1.2 is a day 20% busier than usual.",
        )
        overtime = st.toggle(
            "Finish the work inside after closing",
            help="Staff stay, and are paid, until the last vehicle leaves.",
        )
        seed = int(
            st.number_input(
                "Seed", 0, 2**31 - 1, p.SEED, help="Same seed, same day. Both models share it."
            )
        )
        reps = int(
            st.slider(
                "Days to average over",
                2,
                60,
                20,
                key="reps",
                help="Replications for the confidence intervals.",
            )
        )

    facility = p.Facility(**{k: int(st.session_state[k]) for k in FACILITY_KEYS})
    return Scenario(facility, hours * 60.0, demand, overtime), seed, reps


def _tile(
    column: st.delta_generator.DeltaGenerator, key: str, row: dict[str, float], reps: int
) -> None:
    """A headline KPI: the hybrid's mean over the replications, and how far DES differs."""
    k = KPI[key]
    diff, significant = row["diff"], bool(row["significant"])
    unit = "" if k.unit in ("", "$") else f" {k.unit}"
    delta = (
        None
        if math.isnan(diff)
        else f"{diff:+,.1f}{unit} vs DES" + ("" if significant else " (n.s.)")
    )
    column.metric(
        k.label,
        k.format_ci(row["hybrid"], row["hybrid_ci"]),
        delta,
        delta_color="off" if not significant else ("normal" if k.better == "higher" else "inverse"),
        help=f"Hybrid mean over {reps} days, ± 95% CI. DES: {k.format_ci(row['des'], row['des_ci'])}.",
    )


def _comparison_table(rec: dict[str, dict[str, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "KPI": [k.label for k in KPIS],
            "DES": [k.format_ci(rec[k.key]["des"], rec[k.key]["des_ci"]) for k in KPIS],
            "Hybrid": [k.format_ci(rec[k.key]["hybrid"], rec[k.key]["hybrid_ci"]) for k in KPIS],
            "Hybrid − DES": [
                "—" if math.isnan(rec[k.key]["diff"]) else f"{rec[k.key]['diff']:+,.1f}"
                for k in KPIS
            ],
            "Significant": [bool(rec[k.key]["significant"]) for k in KPIS],
        }
    )


def _search(scenario: Scenario, seed: int) -> None:
    st.markdown(
        "Try every combination of the counts below over the same days, and rank them. "
        "A *contender* cannot be told apart from the best with this many days."
    )
    with st.form("sweep_form"):
        c = st.columns(4)
        adv = c[0].slider("Advisors", 1, 6, (1, 3), key="sweep_advisors")
        insp = c[1].slider("Inspection bays", 1, 6, (1, 3), key="sweep_inspection")
        gen = c[2].slider("General bays", 1, 16, (4, 8), key="sweep_general")
        exp = c[3].slider("Express bays", 0, 6, (0, 2), key="sweep_express")
        c = st.columns(4)
        objective = c[0].selectbox(
            "Best means", list(OBJECTIVES), format_func=lambda o: OBJECTIVES[o].label
        )
        model = c[1].selectbox("Model", MODELS, index=1, format_func=MODEL_NAMES.__getitem__)
        reps = c[2].slider("Days per facility", 2, 30, 5, key="sweep_reps")
        c[3].caption("Each facility is simulated on the same days, so the ranking is fair.")
        go = st.form_submit_button("Search", type="primary", width="stretch")

    if go:
        candidates = grid(*(range(lo, hi + 1) for lo, hi in (adv, insp, gen, exp)))
        bar = st.progress(0.0, f"Searching {len(candidates)} facilities…")

        def tick(done: int, total: int) -> None:
            bar.progress(done / total, f"{done} of {total} facilities")

        results = sweep(candidates, model, scenario, seed, reps, objective, progress=tick)
        st.session_state["sweep_result"] = (objective, results)
        bar.empty()

    if "sweep_result" not in st.session_state:
        return
    objective, results = st.session_state["sweep_result"]
    goal = OBJECTIVES[objective]
    best = results.iloc[0]
    best_facility = p.Facility(*(int(best[k]) for k in FACILITY_KEYS))

    left, right = st.columns([2, 3])
    with left:
        st.markdown(f"#### Best for {goal.label.lower()}")
        st.markdown(f"**{best_facility.label()}**, {best_facility.staff} staff")
        others = " · ".join(
            f"{KPI[k].label.lower()} {KPI[k].format(best[k])}" for k in HEADLINE if k != goal.kpi
        )
        st.markdown(
            f"{goal.label}: **{KPI[goal.kpi].format_ci(best[goal.kpi], best[f'{goal.kpi}_ci'])}**  \n{others}"
        )
        tied = int(results["contender"].sum())
        if tied > 1:
            st.info(
                f"{tied} facilities are statistical contenders. More days per facility would narrow the field."
            )

        def use_best() -> None:
            for key in FACILITY_KEYS:
                st.session_state[key] = int(best[key])

        st.button("Use this set-up", on_click=use_best)
    right.plotly_chart(charts.frontier(results, goal.kpi, scenario.facility), width="stretch")
    shown = [
        *FACILITY_KEYS,
        "staff",
        goal.kpi,
        "net_profit",
        "wait_total",
        "completion_rate",
        "renege_rate",
        "contender",
    ]
    st.dataframe(results[list(dict.fromkeys(shown))], hide_index=True, width="stretch")


def _downloads(runs: list[Run], table: pd.DataFrame, seed: int, reps: int) -> None:
    st.markdown("Every vehicle, every minute of the queues, and the replication table, as CSV.")
    columns = st.columns(3)
    for run, column in zip(runs, columns, strict=False):
        column.download_button(
            f"{run.name} visits",
            run.visits.to_csv(index=False),
            f"{run.model}_visits_seed{seed}.csv",
            "text/csv",
            width="stretch",
        )
        column.download_button(
            f"{run.name} queue trace",
            run.trace.to_csv(index=False),
            f"{run.model}_trace_seed{seed}.csv",
            "text/csv",
            width="stretch",
        )
    columns[2].download_button(
        "Comparison table", table.to_csv(), f"compare_{reps}days.csv", "text/csv", width="stretch"
    )
    st.dataframe(runs[1].visits, hide_index=True, width="stretch", height=360)


def main() -> None:
    st.set_page_config(
        page_title="Vehicle Service Centre · vssim",
        page_icon="🔧",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CSS, unsafe_allow_html=True)
    scenario, seed, reps = _sidebar()

    st.title("A day at the service centre")
    st.markdown(
        "<p class='lede'>The same day, twice: once as a pure queueing network (DES), once with "
        "customers whose patience wears thin as they wait (hybrid DES + agents).</p>",
        unsafe_allow_html=True,
    )

    with st.spinner("Simulating…"):
        runs = [_day(m, scenario, seed) for m in MODELS]
        table = _across_days(scenario, seed, reps)
    rec: dict[str, dict[str, float]] = table.to_dict("index")  # type: ignore[assignment]

    for column, key in zip(st.columns(4), HEADLINE, strict=True):
        _tile(column, key, rec[key], reps)
    st.caption(
        f"{scenario.facility.label()} · {scenario.horizon / 60:g} hours · demand ×{scenario.demand:g} · "
        f"mean of {reps} days from seed {seed}. n.s.: the paired difference is not significant at 95%."
    )

    one_day, people, many_days, search, data = st.tabs(
        ["One day", "The customers", f"Across {reps} days", "Find a better set-up", "Data"]
    )
    with one_day:
        st.caption(f"Seed {seed}. Both models see exactly the same arrivals and jobs.")
        st.plotly_chart(charts.outcomes(runs), width="stretch")
        left, right = st.columns([3, 2])
        left.plotly_chart(charts.queues(runs), width="stretch")
        right.plotly_chart(charts.hourly(runs), width="stretch")
        right.plotly_chart(charts.waits(runs), width="stretch")
    with people:
        left, right = st.columns([3, 2])
        left.plotly_chart(charts.by_personality(runs), width="stretch")
        right.plotly_chart(charts.moods(runs[1]), width="stretch")
        st.markdown(
            "Each customer is **Conservative** (20%), **Steady** (50%) or **Aggressive** (30%), which sets "
            "their patience and the longest queue they will join. In the hybrid model their mood also "
            "decays while they queue, `E(t) = E₀·e^(−αt)`, and their patience shrinks with it. "
            "Points below the dotted line left less happy than they came."
        )
    with many_days:
        left, right = st.columns(2)
        left.plotly_chart(charts.stage_waits(table), width="stretch")
        right.plotly_chart(charts.utilisation(table), width="stretch")
        st.plotly_chart(charts.money(table), width="stretch")
        st.dataframe(_comparison_table(rec), hide_index=True, width="stretch")
    with search:
        _search(scenario, seed)
    with data:
        _downloads(runs, table, seed, reps)


if __name__ == "__main__":
    main()
