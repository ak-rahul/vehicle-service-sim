"""Experiments: replications with confidence intervals, and a search over facilities.

One simulated day is one draw from a noisy process; two days with different
seeds can disagree by more than two models do. So comparisons here are made over
*replications* (independent days, seeds ``seed, seed+1, …``) and reported as a
mean with a 95 % Student-t confidence interval.

Because both models replay the same arrivals and jobs for a given seed (common
random numbers), the hybrid-minus-DES *difference* is computed day by day. Its
interval is usually far narrower than either model's own: the shared noise
cancels.
"""

from __future__ import annotations

import concurrent.futures as cf
import itertools
import logging
import math
import os
import pickle
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import TypeVar

import numpy as np
import pandas as pd
from scipy import stats

from vssim import params as p
from vssim.engine import MODELS, Model, Scenario, simulate
from vssim.kpis import KPI, KPIS, kpis

log = logging.getLogger(__name__)


def _check_reps(reps: int) -> None:
    if not isinstance(reps, int) or isinstance(reps, bool) or reps < 1:
        raise ValueError(f"reps must be a whole number of at least 1, got {reps!r}")


def replicate(
    model: Model,
    scenario: Scenario | None = None,
    seed: int = p.SEED,
    reps: int = 10,
) -> pd.DataFrame:
    """One row of KPIs per replication (seeds ``seed … seed + reps − 1``), indexed by seed."""
    _check_reps(reps)
    rows = {s: kpis(simulate(model, scenario, s)) for s in range(seed, seed + reps)}
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "seed"
    return frame


def interval(
    values: Sequence[float] | pd.Series | np.ndarray, level: float = 0.95
) -> tuple[float, float]:
    """Mean and Student-t interval half-width at ``level`` (95 % by default), ignoring NaNs.

    The half-width is NaN when fewer than two values remain.
    """
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return math.nan, math.nan
    mean = float(x.mean())
    if len(x) < 2:
        return mean, math.nan
    half = float(stats.t.ppf(0.5 + level / 2, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))
    return mean, half


def compare(
    scenario: Scenario | None = None,
    seed: int = p.SEED,
    reps: int = 10,
) -> pd.DataFrame:
    """DES and hybrid side by side over ``reps`` paired days, with their paired difference.

    One row per KPI. Columns: ``des``, ``des_ci``, ``hybrid``, ``hybrid_ci``,
    ``diff`` (hybrid − DES), ``diff_ci``, and ``significant``: True when the
    difference's 95 % interval excludes zero.
    """
    des = replicate("des", scenario, seed, reps)
    hyb = replicate("hybrid", scenario, seed, reps)
    return pd.DataFrame([_paired(k.key, des, hyb) for k in KPIS]).set_index("kpi")


def _paired(key: str, des: pd.DataFrame, hyb: pd.DataFrame) -> dict[str, object]:
    d_mean, d_ci = interval(des[key])
    h_mean, h_ci = interval(hyb[key])
    diff_mean, diff_ci = interval(hyb[key] - des[key])
    return {
        "kpi": key,
        "des": d_mean,
        "des_ci": d_ci,
        "hybrid": h_mean,
        "hybrid_ci": h_ci,
        "diff": diff_mean,
        "diff_ci": diff_ci,
        "significant": bool(not math.isnan(diff_ci) and abs(diff_mean) > diff_ci),
    }


# ─── Running many evaluations ──────────────────────────────────────────────────

T = TypeVar("T")
R = TypeVar("R")


def _map(
    job: Callable[[T], R],
    items: Sequence[T],
    workers: int | None,
    done: Callable[[R], None] | None = None,
) -> list[R]:
    """``[job(x) for x in items]``, spread over a process pool, results in order.

    ``workers=1`` runs inline, as does any call whose pool cannot start (a
    frozen interpreter, a sandbox, a script read from stdin). ``done`` sees each
    result as it arrives.
    """
    workers = max(1, min(workers or os.cpu_count() or 1, len(items)))
    results: list[R] = []
    if workers > 1:
        try:
            with cf.ProcessPoolExecutor(max_workers=workers) as pool:
                for result in pool.map(job, items):
                    results.append(result)
                    if done:
                        done(result)
                return results
        except (cf.process.BrokenProcessPool, OSError, pickle.PicklingError) as exc:
            log.warning("process pool unavailable (%s); running inline", exc)
    results = []
    for item in items:
        results.append(job(item))
        if done:
            done(results[-1])
    return results


def _days(task: tuple[Scenario, int, int], model: Model) -> pd.DataFrame:
    scenario, first, reps = task
    return replicate(model, scenario, first, reps)


# ─── Under pressure ────────────────────────────────────────────────────────────

DEMANDS: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
"""Demand levels :func:`stress` tries by default: half to four times the usual."""


def _stress_days(
    task: tuple[float, Model], scenario: Scenario, seed: int, reps: int
) -> pd.DataFrame:
    demand, model = task
    return replicate(model, replace(scenario, demand=demand), seed, reps)


def stress(
    scenario: Scenario | None = None,
    demands: Sequence[float] = DEMANDS,
    seed: int = p.SEED,
    reps: int = 10,
    workers: int | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """Both models at each demand level, over the same ``reps`` days.

    Shows where the two models part company: at light load customers rarely
    wait, so how they feel about waiting hardly matters. One row per demand
    level and KPI, with :func:`compare`'s columns plus ``demand``. The demand
    levels replace the scenario's own; 1 is the arrival profile as written.
    """
    _check_reps(reps)
    levels = sorted({float(d) for d in demands})
    if not levels or levels[0] <= 0:
        raise ValueError(f"demand levels must be positive, got {list(demands)!r}")
    scenario = scenario or Scenario()
    tasks = [(d, m) for d in levels for m in MODELS]
    count = 0

    def tick(_: pd.DataFrame) -> None:
        nonlocal count
        count += 1
        if progress is not None:
            progress(count, len(tasks))

    job = partial(_stress_days, scenario=scenario, seed=seed, reps=reps)
    days = dict(zip(tasks, _map(job, tasks, workers, tick), strict=True))
    rows = [
        {"demand": d, **_paired(k.key, days[d, "des"], days[d, "hybrid"])}
        for d in levels
        for k in KPIS
    ]
    return pd.DataFrame(rows)


# ─── Searching for the best facility ───────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class Objective:
    kpi: str
    maximise: bool

    @property
    def label(self) -> str:
        return KPI[self.kpi].label


OBJECTIVES: dict[str, Objective] = {
    "profit": Objective("net_profit", maximise=True),
    "value": Objective("net_value", maximise=True),
    "wait": Objective("wait_entered", maximise=False),
    "completion": Objective("completion_rate", maximise=True),
}

FACILITY_COLUMNS = ("advisors", "inspection_bays", "general_bays", "express_bays", "mechanics")


def grid(
    advisors: Iterable[int],
    inspection_bays: Iterable[int],
    general_bays: Iterable[int],
    express_bays: Iterable[int],
    mechanics: Iterable[int] | None = None,
) -> list[p.Facility]:
    """Every combination of the given counts, each validated as a :class:`Facility`.

    ``mechanics=None`` keeps one mechanic per bay; otherwise mechanics are a
    shared pool of each given size.
    """
    axes = [sorted(set(a)) for a in (advisors, inspection_bays, general_bays, express_bays)]
    crews: list[int | None] = [None]
    if mechanics is not None:
        crews = [*sorted(set(mechanics))]
    if not all(axes) or not crews:
        raise ValueError("every resource needs at least one value to try")
    return [p.Facility(a, i, g, e, m) for a, i, g, e in itertools.product(*axes) for m in crews]


def facility_of(row: pd.Series | dict[str, float]) -> p.Facility:
    """The facility a sweep row describes (``mechanics`` 0 means one per bay)."""
    mechanics = int(row.get("mechanics", 0) or 0)
    return p.Facility(
        int(row["advisors"]),
        int(row["inspection_bays"]),
        int(row["general_bays"]),
        int(row["express_bays"]),
        mechanics or None,
    )


def _summary(facility: p.Facility, days: pd.DataFrame) -> dict[str, float]:
    row: dict[str, float] = {
        "advisors": facility.advisors,
        "inspection_bays": facility.inspection_bays,
        "general_bays": facility.general_bays,
        "express_bays": facility.express_bays,
        "mechanics": facility.mechanics or 0,
        "staff": facility.staff,
        "days": len(days),
    }
    for key in days.columns:
        mean, half = interval(days[key])
        row[key] = mean
        row[f"{key}_ci"] = half
    return row


def _p_worse(diffs: np.ndarray) -> float:
    """Two-sided paired-t p-value that the mean of ``diffs`` (leader − rival) is zero.

    1 when the rival is no worse on average or the data cannot say.
    """
    x = diffs[~np.isnan(diffs)]
    if len(x) < 2 or not x.mean() > 0:
        return 1.0
    sd = float(x.std(ddof=1))
    if sd == 0.0:
        return 0.0  # worse on every single day, by the same amount
    t = float(x.mean()) / (sd / math.sqrt(len(x)))
    return float(2.0 * stats.t.sf(t, len(x) - 1))


def holm(p_values: Sequence[float], alpha: float = 0.05) -> list[bool]:
    """Holm's step-down test: which hypotheses to reject, family-wise error ≤ ``alpha``.

    As safe as Bonferroni and never less powerful: the smallest p-value faces
    alpha/m, the next alpha/(m − 1), and so on, stopping at the first that fails.
    """
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    reject = [False] * len(p_values)
    for rank, i in enumerate(order):
        if p_values[i] > alpha / (len(p_values) - rank):
            break
        reject[i] = True
    return reject


def _excluded(gap: float, half: float) -> bool:
    """Is this facility significantly worse than the best?"""
    return not math.isnan(half) and gap > half


def sweep(
    facilities: Sequence[p.Facility],
    model: Model = "hybrid",
    scenario: Scenario | None = None,
    seed: int = p.SEED,
    reps: int = 5,
    objective: str = "profit",
    workers: int | None = None,
    progress: Callable[[int, int], None] | None = None,
    screen: bool = False,
) -> pd.DataFrame:
    """Evaluate every facility over the same ``reps`` days, best first.

    Each facility sees identical arrivals and jobs (common random numbers), so the
    ranking reflects the facility and not the luck of its draws. Ties go to the
    smaller head-count. Work is spread over ``workers`` processes (default: every
    core). ``progress(done, total)`` counts simulated facility-days.

    Each row carries every KPI's mean and ``<kpi>_ci``; ``gap``: how far its
    objective falls short of the best facility's, paired day by day, with
    ``gap_ci``; ``contender``: True when the data cannot tell it from the best;
    and ``days``, the days it was simulated.

    With ``screen=True`` the sweep races the facilities instead: every one gets
    a few days, those already significantly worse than the leader drop out, and
    the days double for the rest until ``reps`` is reached or one is left. Most
    of a large grid is usually settled within the first round, so this costs a
    fraction of the full sweep; dropped facilities keep their shorter record.
    Each round compares every survivor with the leader at once, so the drop
    test is corrected for multiple comparisons (Holm's step-down): the chance
    of wrongly dropping any facility as good as the leader stays at most 5 %
    per round.
    """
    if not facilities:
        raise ValueError("nothing to sweep: no facilities given")
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {sorted(OBJECTIVES)}, got {objective!r}")
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")
    _check_reps(reps)
    scenario = scenario or Scenario()
    goal = OBJECTIVES[objective]
    sign = 1.0 if goal.maximise else -1.0  # sign * objective: bigger is always better
    total = len(facilities) * reps
    simulated = 0

    def tick(frame: pd.DataFrame) -> None:
        nonlocal simulated
        simulated += len(frame)
        if progress is not None:
            progress(simulated, total)

    days: list[pd.DataFrame] = [pd.DataFrame() for _ in facilities]
    alive = list(range(len(facilities)))
    have = 0
    batch = min(reps, 3) if screen else reps
    while alive and have < reps:
        batch = min(batch, reps - have)
        tasks = [(scenario.with_facility(facilities[i]), seed + have, batch) for i in alive]
        new = _map(partial(_days, model=model), tasks, workers, tick)
        for i, frame in zip(alive, new, strict=True):
            days[i] = pd.concat([days[i], frame])
        have += batch
        batch = have  # double the days each round
        if not screen or len(alive) == 1:
            continue
        scores = np.array([sign * days[i][goal.kpi].to_numpy(float) for i in alive])
        leader = int(np.nanargmax(np.nanmean(scores, axis=1))) if not np.isnan(scores).all() else 0
        rivals = [j for j in range(len(alive)) if j != leader]
        worse = holm([_p_worse(scores[leader] - scores[j]) for j in rivals])
        dropped = {alive[j] for j, w in zip(rivals, worse, strict=True) if w}
        alive = [i for i in alive if i not in dropped]
    if progress is not None and simulated < total:  # racing finished early
        progress(total, total)

    frame = pd.DataFrame([_summary(f, d) for f, d in zip(facilities, days, strict=True)])
    for col in (*FACILITY_COLUMNS, "staff", "days"):
        frame[col] = frame[col].astype(int)
    frame["_score"] = sign * frame[goal.kpi]
    order = frame.sort_values(
        ["days", "_score", "staff"], ascending=[False, False, True], na_position="last"
    ).index.to_list()
    frame = frame.loc[order].drop(columns="_score").reset_index(drop=True)
    days = [days[i] for i in order]

    best = sign * days[0][goal.kpi].to_numpy(float)
    gaps = []
    for d in days:
        n = len(d)
        gaps.append(interval(best[:n] - sign * d[goal.kpi].to_numpy(float)))
    frame["gap"] = [g for g, _ in gaps]
    frame["gap_ci"] = [h for _, h in gaps]
    full = len(days[0])  # a facility raced out early was already shown to be worse
    frame["contender"] = [
        i == 0 or (len(d) == full and not _excluded(g, h))
        for i, (d, (g, h)) in enumerate(zip(days, gaps, strict=True))
    ]
    return frame


# ─── Which assumption matters? ─────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class Knob:
    """One assumption that sensitivity analysis can turn up or down."""

    key: str
    label: str
    turn: Callable[[Scenario, float], Scenario]
    """The scenario with this assumption multiplied by a factor."""


def _params(scenario: Scenario, **sections: object) -> Scenario:
    return replace(scenario, params=replace(scenario.params, **sections))  # type: ignore[arg-type]


def _times(scenario: Scenario, name: str, factor: float) -> Scenario:
    times = scenario.params.times
    value = getattr(times, name)
    scaled = value.scaled(factor) if isinstance(value, p.LogNormal) else value * factor
    return _params(scenario, times=replace(times, **{name: scaled}))  # type: ignore[arg-type]


def _people(scenario: Scenario, **scale: float) -> Scenario:
    c = scenario.params.customers
    return _params(
        scenario,
        customers=replace(c, personalities=tuple(q.scaled(**scale) for q in c.personalities)),
    )


def _money(scenario: Scenario, factor: float, *names: str) -> Scenario:
    m = scenario.params.money
    return _params(scenario, money=replace(m, **{n: getattr(m, n) * factor for n in names}))


KNOBS: tuple[Knob, ...] = (
    Knob("demand", "Arrivals", lambda s, f: replace(s, demand=s.demand * f)),
    Knob("repair_general", "General repair time", lambda s, f: _times(s, "repair_general", f)),
    Knob("repair_express", "Express repair time", lambda s, f: _times(s, "repair_express", f)),
    Knob("inspection", "Inspection time", lambda s, f: _times(s, "inspection", f)),
    Knob("advisor", "Booking-in time", lambda s, f: _times(s, "advisor", f)),
    Knob("fetch_parts", "Fetching parts", lambda s, f: _times(s, "fetch_parts", f)),
    Knob("patience", "Customer patience", lambda s, f: _people(s, patience=f)),
    Knob("decay", "Mood decay (hybrid)", lambda s, f: _people(s, decay=f)),
    Knob(
        "express_share",
        "Share of express jobs",
        lambda s, f: _params(
            s,
            jobs=replace(s.params.jobs, express_share=min(1.0, s.params.jobs.express_share * f)),
        ),
    ),
    Knob(
        "prices",
        "Prices",
        lambda s, f: _money(s, f, "price_general_base", "price_general_hourly", "price_express"),
    ),
    Knob(
        "wages",
        "Wages",
        lambda s, f: _money(s, f, "wage_advisor", "wage_inspector", "wage_mechanic"),
    ),
    Knob(
        "lifetime_value",
        "Customer lifetime value",
        lambda s, f: _params(
            s,
            goodwill=replace(
                s.params.goodwill, lifetime_value=s.params.goodwill.lifetime_value * f
            ),
        ),
    ),
)
KNOB: dict[str, Knob] = {k.key: k for k in KNOBS}
GOODWILL_KPIS = ("customers_lost", "goodwill", "net_value")


def _knob_days(
    task: tuple[str, float], scenario: Scenario, model: Model, seed: int, reps: int
) -> pd.DataFrame:
    key, factor = task
    turned = scenario if key == "" else KNOB[key].turn(scenario, factor)
    return replicate(model, turned, seed, reps)


def sensitivity(
    scenario: Scenario | None = None,
    model: Model = "hybrid",
    kpi: str = "net_profit",
    change: float = 0.2,
    seed: int = p.SEED,
    reps: int = 10,
    knobs: Sequence[str] | None = None,
    workers: int | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """Turn each assumption down and up by ``change`` (0.2: ±20 %) and see what moves ``kpi``.

    One-at-a-time sensitivity, as in a tornado diagram. Every variant replays the
    same ``reps`` days as the base case, so each effect is a paired difference
    with a 95 % interval. Rows are sorted by swing (the larger of the two
    effects), biggest first. Columns: ``label``, ``low`` and ``high`` (change in
    ``kpi``), ``low_ci``, ``high_ci``, ``swing``; the base value is in
    ``frame.attrs["base"]``. By default every :data:`KNOBS` entry is tried, bar
    lifetime value unless ``kpi`` depends on it.
    """
    if kpi not in KPI:
        raise ValueError(f"unknown KPI {kpi!r}")
    if not 0 < change < 1:
        raise ValueError(f"change must be between 0 and 1, got {change!r}")
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")
    _check_reps(reps)
    scenario = scenario or Scenario()
    if knobs is None:  # lifetime value only matters to the goodwill figures
        keys = [k.key for k in KNOBS if k.key != "lifetime_value" or kpi in GOODWILL_KPIS]
    else:
        keys = list(knobs)
    unknown = sorted(set(keys) - set(KNOB))
    if unknown:
        raise ValueError(f"unknown assumptions {unknown}; choose from {sorted(KNOB)}")
    tasks = [("", 1.0)] + [(k, f) for k in keys for f in (1.0 - change, 1.0 + change)]
    count = 0

    def tick(_: pd.DataFrame) -> None:
        nonlocal count
        count += 1
        if progress is not None:
            progress(count, len(tasks))

    job = partial(_knob_days, scenario=scenario, model=model, seed=seed, reps=reps)
    results = _map(job, tasks, workers, tick)
    base = results[0][kpi].to_numpy(float)
    rows = []
    for i, key in enumerate(keys):
        low = interval(results[1 + 2 * i][kpi].to_numpy(float) - base)
        high = interval(results[2 + 2 * i][kpi].to_numpy(float) - base)
        rows.append(
            {
                "knob": key,
                "label": KNOB[key].label,
                "low": low[0],
                "low_ci": low[1],
                "high": high[0],
                "high_ci": high[1],
                "swing": max(abs(low[0]), abs(high[0])),
            }
        )
    frame = pd.DataFrame(rows).sort_values("swing", ascending=False, na_position="last")
    frame = frame.reset_index(drop=True)
    frame.attrs.update(base=float(np.nanmean(base)), kpi=kpi, change=change)
    return frame
