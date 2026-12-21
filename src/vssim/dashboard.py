"""The dashboard. Start it with ``vssim app`` (or ``streamlit run app.py``).

Everything runs inside :func:`main`, behind a ``__name__`` guard: Streamlit
registers the page script as ``__main__``, so the sweep's worker processes
import it on start-up and must not redraw the dashboard when they do.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any, TypeVar

import pandas as pd
import streamlit as st
from streamlit import runtime
from streamlit.components import v1 as components

from vssim import charts, replay
from vssim import config as cfg
from vssim import params as p
from vssim.engine import MODEL_NAMES, MODELS, Run, Scenario, simulate
from vssim.experiment import (
    DEMANDS,
    METHODS,
    OBJECTIVES,
    Method,
    compare,
    facility_of,
    grid,
    morris,
    sensitivity,
    stress,
    sweep,
)
from vssim.kpis import KPI, KPIS

# Also in .streamlit/config.toml, for `streamlit run app.py`; `vssim app` passes
# them on the command line. A comment, not a docstring: with magic on, Streamlit
# would print a bare string in the page script onto the page.
SETTINGS = {
    "theme.base": "dark",
    "theme.primaryColor": "#e05a3a",
    "theme.backgroundColor": "#0b0e15",
    "theme.secondaryBackgroundColor": "#11151f",
    "theme.textColor": "#ece6d8",
    "theme.font": "sans serif",
    "browser.gatherUsageStats": "false",
    "runner.magicEnabled": "false",
    "client.toolbarMode": "minimal",
}

CSS = """
<style>
  .block-container { padding-top: 2.2rem; max-width: 1400px; }
  h1, h1 span { font-family: Georgia, "Times New Roman", serif !important; font-style: italic; font-weight: 400 !important; }
  .lede { color: #9aa0ab; font-style: italic; margin-top: -0.6rem; }
  [data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; font-size: clamp(1.5rem, 2.4vw, 2.25rem); }
  /* side-by-side charts: one under the other when each would be squeezed */
  [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] [data-testid="stPlotlyChart"]) { flex-wrap: wrap; }
  [data-testid="stColumn"]:has([data-testid="stPlotlyChart"]) { min-width: min(360px, 100%); }
  /* the four headline tiles: two to a row when four would not fit */
  .st-key-headline [data-testid="stHorizontalBlock"] { flex-wrap: wrap; row-gap: 1rem; }
  .st-key-headline [data-testid="stColumn"] { flex: 1 1 200px !important; min-width: 200px; }
  /* wide enough for the shift table on a big screen; Streamlit's own width elsewhere.
     Only while open: a minimum width on a collapsed sidebar leaves a strip of it on
     screen and pushes the page right. */
  @media (min-width: 1200px) {
    section[data-testid="stSidebar"][data-collapsed="false"] { min-width: 400px; }
  }
</style>
"""

FACILITY_KEYS = (
    "advisors",
    "inspection_bays",
    "general_bays",
    "express_bays",
    "mechanics",
    "juniors",
)
# The range of each sidebar widget. A loaded centre file is held to them.
LIMITS: dict[str, tuple[float, float]] = {
    "advisors": (1, 12),
    "inspection_bays": (1, 12),
    "general_bays": (1, 30),
    "express_bays": (0, 12),
    "mechanics": (0, 40),
    "juniors": (0, 12),
    "hours": (2, 24),
    "demand": (0.25, 3.0),
    "bookings_per_day": (0, 40),
    "bookings_no_show": (0.0, 0.5),
    "parts_share": (0.0, 0.5),
    "parts_wait": (10, 480),
    "absence_rate": (0.0, 0.3),
}
# Sidebar widgets for settings that live in Params, read from a Params here...
EXTRAS: dict[str, Callable[[p.Params], float]] = {
    "bookings_per_day": lambda q: q.bookings.per_day,
    "bookings_no_show": lambda q: q.bookings.no_show,
    "parts_share": lambda q: q.jobs.parts_wait_share,
    "parts_wait": lambda q: q.times.parts_wait.mean,
    "absence_rate": lambda q: q.absences.rate,
}
F = TypeVar("F", bound=Callable[..., Any])

HEADLINE = ("completion_rate", "renege_rate", "wait_entered", "net_profit")
SHORT = {
    "wait_entered": "Queueing per visit"
}  # headline labels that must fit a quarter of a laptop
REPLAY_HEIGHT = 745  # pixels for the replay on a Streamlit without st.iframe; the player then fits
SHIFT_COLUMNS = ("resource", "from", "to", "count")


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


def _shift_table(shifts: tuple[p.Shift, ...]) -> pd.DataFrame:
    return pd.DataFrame(
        [(x.resource, x.start, x.end, x.count) for x in shifts], columns=list(SHIFT_COLUMNS)
    ).astype({"resource": "string", "from": float, "to": float, "count": "Int64"})


def _fit(key: str, value: float) -> float:
    low, high = LIMITS[key]
    return min(high, max(low, value))


def _with_extras(params: p.Params, state: Any) -> p.Params:
    """...and written back into one here."""
    parts = params.times.parts_wait
    wait = float(state["parts_wait"])
    return replace(
        params,
        bookings=replace(
            params.bookings,
            per_day=int(state["bookings_per_day"]),
            no_show=float(state["bookings_no_show"]),
            first_in_line=bool(state["bookings_first"]),
        ),
        jobs=replace(params.jobs, parts_wait_share=float(state["parts_share"])),
        times=replace(
            params.times,
            parts_wait=parts if wait == parts.mean else parts.scaled(wait / parts.mean),
        ),
        absences=replace(params.absences, rate=float(state["absence_rate"])),
    )


def _load_centre(scenario: Scenario) -> list[str]:
    """Put a centre file's values into the sidebar's widgets.

    Returns what had to change to fit them: a value outside a widget's range
    would otherwise stop the page.
    """
    f = scenario.facility
    wanted: dict[str, float] = {key: getattr(f, key) or 0 for key in FACILITY_KEYS}
    wanted["hours"] = scenario.horizon / 60
    wanted["demand"] = scenario.demand
    wanted.update({key: get(scenario.params) for key, get in EXTRAS.items()})
    changed = []
    for key, value in wanted.items():
        whole = isinstance(LIMITS[key][0], int)
        fitted = _fit(key, round(value) if whole else value)
        if fitted != value:
            changed.append(f"{key.replace('_', ' ')} {value:g} → {fitted:g}")
        st.session_state[key] = int(fitted) if whole else float(fitted)
    st.session_state["bookings_first"] = scenario.params.bookings.first_in_line
    st.session_state["overtime"] = scenario.overtime
    st.session_state["shift_rows"] = _shift_table(scenario.shifts)
    st.session_state.pop("shifts", None)  # the editor's own edits belong to the old table
    st.session_state["params"] = scenario.params
    return changed


def _centre_file() -> None:
    upload = st.file_uploader(
        "Centre file",
        type=["toml"],
        help="A file from `vssim config` or `vssim fit`. Its numbers replace the built-in ones.",
    )
    if upload is None:
        return
    digest = hashlib.sha256(upload.getvalue()).hexdigest()
    if st.session_state.get("centre_digest") != digest:
        try:
            scenario = cfg.loads(upload.getvalue().decode("utf-8"))
        except (cfg.ConfigError, UnicodeDecodeError) as exc:
            st.error(f"{upload.name}: {exc}")
            return
        st.session_state["centre_digest"] = digest
        changed = _load_centre(scenario)
        st.session_state["centre_note"] = (
            f"{upload.name}: outside the sidebar's range, so changed: {'; '.join(changed)}."
            if changed
            else None
        )
        st.toast(f"Loaded {upload.name}")
    if st.session_state.get("centre_note"):
        st.warning(st.session_state["centre_note"])


def _ints(key: str) -> tuple[int, int]:
    low, high = LIMITS[key]
    return int(low), int(high)


def _shifts(rows: pd.DataFrame) -> tuple[p.Shift, ...]:
    shifts = []
    for i, row in enumerate(rows.dropna(how="all").itertuples(index=False), start=1):
        try:
            shifts.append(p.Shift(str(row[0]), float(row[1]), float(row[2]), int(row[3])))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"shift {i}: {exc}") from exc
    return tuple(shifts)


def _sidebar() -> tuple[Scenario, int, int]:
    default = p.Facility()
    for key in FACILITY_KEYS:
        st.session_state.setdefault(key, getattr(default, key) or 0)
    st.session_state.setdefault("shift_rows", _shift_table(()))
    st.session_state.setdefault("params", p.DEFAULT)
    st.session_state.setdefault("hours", int(p.HORIZON // 60))
    st.session_state.setdefault("demand", 1.0)
    for key, get in EXTRAS.items():
        st.session_state.setdefault(key, get(st.session_state["params"]))
    st.session_state.setdefault("bookings_first", st.session_state["params"].bookings.first_in_line)

    with st.sidebar:
        _centre_file()
        st.markdown("### The centre")
        # one row per pair, so a narrow screen stacks them in reading order
        left, right = st.columns(2)
        left.number_input(
            "Advisors", *_ints("advisors"), key="advisors", help="Desks booking vehicles in."
        )
        right.number_input(
            "Inspection bays",
            *_ints("inspection_bays"),
            key="inspection_bays",
            help="Bays for the first inspection.",
        )
        left, right = st.columns(2)
        left.number_input(
            "General bays",
            *_ints("general_bays"),
            key="general_bays",
            help="Bays for full repairs.",
        )
        right.number_input(
            "Express bays",
            *_ints("express_bays"),
            key="express_bays",
            help="Bays for small jobs. With none, small jobs queue for a general bay.",
        )
        left, right = st.columns(2)
        left.number_input(
            "Mechanics",
            *_ints("mechanics"),
            key="mechanics",
            help="A pool shared by every bay. 0: one mechanic per bay, bay and mechanic act as one.",
        )
        right.number_input(
            "Juniors",
            *_ints("juniors"),
            key="juniors",
            disabled=not st.session_state["mechanics"],
            help="Junior mechanics, for express jobs only, beside a pool of mechanics.",
        )

        st.markdown("### The day")
        hours = st.slider(
            "Hours open",
            *_ints("hours"),
            key="hours",
            help="The doors close after this.",
        )
        demand = st.slider(
            "Demand",
            *LIMITS["demand"],
            step=0.05,
            key="demand",
            format="×%.2f",
            help="Scales the arrival rate at every hour. ×1.2 is a day 20% busier than usual.",
        )
        overtime = st.toggle(
            "Finish the work inside after closing",
            key="overtime",
            help="Staff stay, and are paid, until the last vehicle leaves.",
        )
        with st.expander("Shifts and breaks"):
            st.caption(
                "For part of the day, a different number on duty. Hours count from opening. "
                "Staff going off duty finish the job in hand."
            )
            rows = st.data_editor(
                st.session_state["shift_rows"],
                key="shifts",
                num_rows="dynamic",
                hide_index=True,
                width="stretch",
                column_config={
                    "resource": st.column_config.SelectboxColumn(
                        "Who", options=list(p.RESOURCES), required=True
                    ),
                    "from": st.column_config.NumberColumn(
                        "From", min_value=0.0, step=0.5, help="hour"
                    ),
                    "to": st.column_config.NumberColumn("To", min_value=0.0, step=0.5, help="hour"),
                    "count": st.column_config.NumberColumn(
                        "On", min_value=0, step=1, help="how many on duty"
                    ),
                },
            )
        with st.expander("Bookings, parts and absences"):
            left, right = st.columns(2)
            left.number_input(
                "Bookings a day",
                *_ints("bookings_per_day"),
                key="bookings_per_day",
                help="Booked customers on top of walk-ins, spread over the day. "
                "They never drive past a queue.",
            )
            booked = bool(st.session_state["bookings_per_day"])
            right.slider(
                "No-shows",
                *LIMITS["bookings_no_show"],
                step=0.05,
                key="bookings_no_show",
                format="%.2f",
                disabled=not booked,
                help="The share of bookings that never turn up.",
            )
            st.toggle(
                "Booked customers go first",
                key="bookings_first",
                disabled=not booked,
                help="Served ahead of walk-ins at every queue.",
            )
            left, right = st.columns(2)
            left.slider(
                "Jobs waiting for parts",
                *LIMITS["parts_share"],
                step=0.05,
                key="parts_share",
                format="%.2f",
                help="The share of jobs that stop halfway for a part not in stock. "
                "The car keeps its bay; a pooled mechanic works elsewhere meanwhile.",
            )
            right.slider(
                "Part takes (min)",
                *_ints("parts_wait"),
                step=10,
                key="parts_wait",
                disabled=not st.session_state["parts_share"],
                help="How long a part takes to arrive, on average.",
            )
            st.slider(
                "Off sick",
                *LIMITS["absence_rate"],
                step=0.01,
                key="absence_rate",
                format="%.2f",
                help="The chance each member of staff is off for the day. "
                "Both models lose the same people; nobody off is paid.",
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

    counts: dict[str, float] = {k: int(st.session_state[k]) for k in FACILITY_KEYS}
    if not counts["mechanics"]:
        counts["juniors"] = 0  # juniors work beside a pool; with none they are not there
    facility = facility_of(counts)
    params = _with_extras(st.session_state["params"], st.session_state)
    try:
        scenario = Scenario(facility, hours * 60.0, demand, overtime, params=params)
    except ValueError as exc:  # a centre file's rate, say, that is too much at these hours
        st.error(f"This day cannot be simulated: {exc}")
        st.stop()
    try:
        scenario = replace(scenario, shifts=_shifts(rows))
    except ValueError as exc:
        st.sidebar.error(f"Shifts ignored: {exc}")
    with st.sidebar:
        st.download_button(
            "Download this centre",
            cfg.dumps(scenario),
            "centre.toml",
            "application/toml",
            width="stretch",
            help="Every number behind this run, as a file for `vssim -c` or for upload here.",
        )
    return scenario, seed, reps


def _tile(
    column: st.delta_generator.DeltaGenerator, key: str, row: dict[str, float], reps: int
) -> None:
    """A headline KPI: the hybrid's mean over the replications, and how far DES differs."""
    k = KPI[key]
    diff, significant = row["diff"], bool(row["significant"])
    delta = (
        None
        if math.isnan(diff)
        else f"{k.format_delta(diff)} vs DES" + ("" if significant else " (n.s.)")
    )
    column.metric(
        SHORT.get(key, k.label),
        k.format_ci(row["hybrid"], row["hybrid_ci"]),
        delta,
        delta_color="off" if not significant else ("normal" if k.better == "higher" else "inverse"),
        help=(f"{k.label}. " if key in SHORT else "")
        + f"Hybrid mean over {reps} days, ± 95% CI. DES: {k.format_ci(row['des'], row['des_ci'])}.",
    )


def _comparison_table(rec: dict[str, dict[str, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "KPI": [k.label for k in KPIS],
            "DES": [k.format_ci(rec[k.key]["des"], rec[k.key]["des_ci"]) for k in KPIS],
            "Hybrid": [k.format_ci(rec[k.key]["hybrid"], rec[k.key]["hybrid_ci"]) for k in KPIS],
            "Hybrid − DES": [k.format_delta(rec[k.key]["diff"]) for k in KPIS],
            "Significant": [bool(rec[k.key]["significant"]) for k in KPIS],
        }
    )


SWEEP_METHODS = {"full": "Every day", "race": "Race", "ocba": "OCBA"}
# The most set-ups one search may try. The sliders allow over 100,000, which at
# about 25 ms a day would keep the page busy for a day or more.
MAX_SEARCH = 2000


def _search(scenario: Scenario, seed: int) -> None:
    st.markdown(
        "Try every combination of the counts below over the same days, and rank them. "
        "A *contender* cannot be told apart from the best with this many days."
    )
    with st.form("sweep_form"):
        c = st.columns(5)
        adv = c[0].slider("Advisors", 1, 6, (1, 3), key="sweep_advisors")
        insp = c[1].slider("Inspection bays", 1, 6, (1, 3), key="sweep_inspection")
        gen = c[2].slider("General bays", 1, 16, (4, 8), key="sweep_general")
        exp = c[3].slider("Express bays", 0, 6, (0, 2), key="sweep_express")
        mech = c[4].slider(
            "Mechanics",
            0,
            30,
            (0, 0),
            key="sweep_mechanics",
            help="Pool sizes to try. 0 to 0: one mechanic per bay.",
        )
        row = st.columns(4)
        objective = row[0].selectbox(
            "Best means", list(OBJECTIVES), format_func=lambda o: OBJECTIVES[o].label
        )
        model = row[1].selectbox("Model", MODELS, index=1, format_func=MODEL_NAMES.__getitem__)
        reps = row[2].slider("Days per facility", 2, 30, 6, key="sweep_reps")
        method: Method = row[3].selectbox(
            "Spend the days",
            METHODS,
            index=METHODS.index("race"),
            format_func=SWEEP_METHODS.__getitem__,
            key="sweep_method",
            help="Every day: every set-up gets them all. Race: drop set-ups clearly worse than "
            "the leader as you go. OCBA: half the days, spent on the closest calls.",
        )
        go = st.form_submit_button("Search", type="primary", width="stretch", key="sweep_run")

    if go:
        pools = None if mech == (0, 0) else range(max(1, mech[0]), max(1, mech[1]) + 1)
        try:
            a, i, g, e = (range(lo, hi + 1) for lo, hi in (adv, insp, gen, exp))
            juniors = (scenario.facility.juniors,) if pools else (0,)
            candidates = grid(a, i, g, e, pools, juniors)
            if len(candidates) > MAX_SEARCH:
                raise ValueError(
                    f"{len(candidates):,} set-ups is too many to search here (at most "
                    f"{MAX_SEARCH:,}). Narrow a range, or run `vssim sweep` from a terminal."
                )
            bar = st.progress(0.0, f"Searching {len(candidates)} facilities…")

            def tick(done: int, total: int) -> None:
                bar.progress(done / total, f"{done} of {total} facility-days")

            results = sweep(
                candidates, model, scenario, seed, reps, objective, progress=tick, method=method
            )
        except ValueError as exc:
            st.error(str(exc))
            return
        st.session_state["sweep_result"] = (objective, results)
        bar.empty()

    if "sweep_result" not in st.session_state:
        return
    objective, results = st.session_state["sweep_result"]
    goal = OBJECTIVES[objective]
    best = results.iloc[0]
    best_facility = facility_of(best)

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
        used = int(results["days"].sum())
        possible = len(results) * int(results["days"].max())
        st.caption(f"Simulated {used:,} of {possible:,} facility-days.")

        def use_best() -> None:
            for key in FACILITY_KEYS:
                st.session_state[key] = int(best[key])

        st.button("Use this set-up", on_click=use_best, key="use_best")
    right.plotly_chart(charts.frontier(results, goal.kpi, scenario.facility), width="stretch")
    shown = [
        *FACILITY_KEYS,
        "staff",
        goal.kpi,
        "net_profit",
        "wait_entered",
        "completion_rate",
        "renege_rate",
        "days",
        "contender",
    ]
    st.dataframe(results[list(dict.fromkeys(shown))], hide_index=True, width="stretch")


def _what_matters(scenario: Scenario, seed: int) -> None:
    st.markdown(
        "Every number in the model is an assumption. Turn each one down and up, replay the "
        "same days, and see which ones the answer hangs on. Those are the ones worth measuring."
    )
    how = st.radio(
        "How",
        ("tornado", "morris"),
        format_func={
            "tornado": "One at a time",
            "morris": "All at once (Morris): shows interactions",
        }.__getitem__,
        horizontal=True,
        key="sens_method",
    )
    with st.form("sens_form"):
        c = st.columns(5 if how == "morris" else 4)
        paths = (
            c[4].slider(
                "Paths",
                4,
                30,
                8,
                key="sens_paths",
                help="Random walks through the assumptions. More paths, firmer answers.",
            )
            if how == "morris"
            else 8
        )
        objective = c[0].selectbox(
            "Watch", list(OBJECTIVES), format_func=lambda o: OBJECTIVES[o].label, key="sens_kpi"
        )
        change = c[1].slider("Turn each by", 0.05, 0.5, 0.2, 0.05, format="±%.2f", key="sens_x")
        model = c[2].selectbox(
            "Model", MODELS, index=1, format_func=MODEL_NAMES.__getitem__, key="sens_model"
        )
        reps = c[3].slider("Days per variant", 2, 30, 8, key="sens_reps")
        go = st.form_submit_button("Run", type="primary", width="stretch", key="sens_run")
    if go:
        bar = st.progress(0.0, "Turning the knobs…")

        def tick(done: int, total: int) -> None:
            bar.progress(done / total, f"{done} of {total} runs")

        kpi = OBJECTIVES[objective].kpi
        try:
            if how == "morris":
                st.session_state["morris_result"] = morris(
                    scenario, model, kpi, change, seed, reps, paths, progress=tick
                )
            else:
                st.session_state["sens_result"] = sensitivity(
                    scenario, model, kpi, change, seed, reps, progress=tick
                )
        except ValueError as exc:  # an assumption that cannot be turned that far
            bar.empty()
            st.error(str(exc))
            return
        st.session_state["sens_shown"] = how
        bar.empty()
    shown = st.session_state.get("sens_shown")
    if shown == "morris":
        table: pd.DataFrame = st.session_state["morris_result"]
        st.plotly_chart(charts.morris(table), width="stretch")
        st.caption(
            f"Every assumption moves at once along {table.attrs['trajectories']} random paths. "
            "Amber: how much each one moves the result, typically, with a 95% interval. "
            "Blue: how much that varies with the others. Blue as long as amber means it "
            "interacts with them: measure it together with the ones it depends on."
        )
    elif shown == "tornado":
        table = st.session_state["sens_result"]
        k = KPI[table.attrs["kpi"]]
        st.markdown(f"{k.label} as assumed: **{k.format(table.attrs['base'])}**")
        st.plotly_chart(charts.tornado(table), width="stretch")
        st.caption(
            "Bars are paired differences from the base case, with 95% intervals. "
            "One assumption moves at a time; for interactions, choose *All at once*."
        )


STRESS_SHOWN = ("completion_rate", "balk_rate", "renege_rate", "wait_entered")
STRESS_LEVELS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)


def _under_pressure(scenario: Scenario, seed: int) -> None:
    st.markdown(
        "On a quiet day nobody waits, so how customers feel about waiting hardly matters. "
        "Raise demand and replay the same days in both models, to see where they part company."
    )
    with st.form("stress_form"):
        c = st.columns([3, 1])
        levels = c[0].multiselect(
            "Demand levels (× the usual arrival rate)",
            STRESS_LEVELS,
            default=list(DEMANDS),
            format_func=lambda d: f"×{d:g}",
            key="stress_levels",
        )
        reps = c[1].slider("Days per level", 2, 30, 8, key="stress_reps")
        go = st.form_submit_button("Run", type="primary", width="stretch", key="stress_run")
    if go:
        if not levels:
            st.warning("Choose at least one demand level.")
            return
        bar = st.progress(0.0, "Raising demand…")

        def tick(done: int, total: int) -> None:
            bar.progress(done / total, f"{done} of {total} model-levels")

        try:
            st.session_state["stress_result"] = stress(scenario, levels, seed, reps, progress=tick)
        except ValueError as exc:  # a level too busy to simulate
            bar.empty()
            st.error(str(exc))
            return
        bar.empty()
    if "stress_result" not in st.session_state:
        return
    table: pd.DataFrame = st.session_state["stress_result"]
    for pair in (STRESS_SHOWN[:2], STRESS_SHOWN[2:]):
        for column, key in zip(st.columns(2), pair, strict=True):
            column.plotly_chart(charts.stress(table, key), width="stretch")
    st.caption(
        "Lines are means over the same days in both models; bands are 95% intervals. "
        "Demand ×1 is the arrival profile as set; the other settings stay as they are."
    )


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

    with st.container(key="headline"):
        for column, key in zip(st.columns(4), HEADLINE, strict=True):
            _tile(column, key, rec[key], reps)
    st.caption(
        f"{scenario.facility.label()} · {scenario.horizon / 60:g} hours · demand ×{scenario.demand:g} · "
        + (f"{len(scenario.shifts)} shift change(s) · " if scenario.shifts else "")
        + f"mean of {reps} days from seed {seed}. n.s.: the paired difference is not significant at 95%."
    )

    one_day, watch, people, many_days, pressure, search, matters, data = st.tabs(
        [
            "One day",
            "Watch the day",
            "The customers",
            f"Across {reps} days",
            "Under pressure",
            "Find a better set-up",
            "What matters",
            "Data",
        ]
    )
    with one_day:
        st.caption(f"Seed {seed}. Both models see exactly the same arrivals and jobs.")
        st.plotly_chart(charts.outcomes(runs), width="stretch")
        left, right = st.columns([3, 2])
        left.plotly_chart(charts.queues(runs), width="stretch")
        right.plotly_chart(charts.hourly(runs), width="stretch")
        right.plotly_chart(charts.waits(runs), width="stretch")
    with watch:
        st.caption(
            f"Seed {seed}, replayed in both models: the same cars arrive at the same moments. "
            "Press play, or drag the slider to any minute."
        )
        page = replay.html(runs)
        if hasattr(st, "iframe"):  # Streamlit 1.5x and later; sizes itself to the player
            st.iframe(page, height="content")
        else:
            components.html(page, height=REPLAY_HEIGHT)
    with people:
        left, right = st.columns([3, 2])
        left.plotly_chart(charts.by_personality(runs), width="stretch")
        right.plotly_chart(charts.moods(runs[1]), width="stretch")
        kinds = " or ".join(
            f"**{q.name}** ({q.share:.0%})" for q in scenario.params.customers.personalities
        )
        st.markdown(
            f"Each customer is {kinds}, which sets their patience and the longest queue they "
            "will join. In the hybrid model their mood also decays while they queue, "
            "`E(t) = E₀·e^(−αt)`, and their patience shrinks with it. "
            "Points below the dotted line left less happy than they came."
        )
    with many_days:
        left, right = st.columns(2)
        left.plotly_chart(charts.stage_waits(table), width="stretch")
        right.plotly_chart(charts.utilisation(table), width="stretch")
        st.plotly_chart(charts.money(table), width="stretch")
        st.dataframe(_comparison_table(rec), hide_index=True, width="stretch")
    with pressure:
        _under_pressure(scenario, seed)
    with search:
        _search(scenario, seed)
    with matters:
        _what_matters(scenario, seed)
    with data:
        _downloads(runs, table, seed, reps)


if __name__ == "__main__":
    main()
