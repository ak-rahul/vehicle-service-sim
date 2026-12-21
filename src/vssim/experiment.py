"""Experiments: replications with confidence intervals, and a search over facilities.

One simulated day is one draw from a noisy process; two days with different
seeds can disagree by more than two models do. So comparisons here are made over
*replications* (independent days, seeds ``seed, seed+1, …``) and reported as a
mean with a 95 % Student-t confidence interval.

Because both models replay the same arrivals and jobs for a given seed (common
random numbers), the hybrid-minus-DES *difference* is computed day by day. Its
interval is usually far narrower than either model's own: the shared noise
cancels.

Much of what is left is how many vehicles happened to turn up. That number's
mean is known exactly (:meth:`~vssim.engine.Scenario.expected_arrivals`), so
it serves as a *control variate*: each KPI is regressed on the day's arrivals
and read off at the expected count, which removes the part of its noise that
the arrival count explains (Lavenberg & Welch, 1981). From
:data:`CONTROL_FROM` days on, every mean and interval here is controlled.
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
from typing import Literal, TypeVar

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


Values = Sequence[float] | pd.Series | np.ndarray

CONTROL_FROM = 8
"""Days needed before a control variate is used. It costs a degree of freedom,
which a handful of days cannot spare."""


def interval(
    values: Values,
    level: float = 0.95,
    control: Values | None = None,
    expected: float | None = None,
) -> tuple[float, float]:
    """Mean and Student-t interval half-width at ``level`` (95 % by default), ignoring NaNs.

    Given a ``control`` measured on the same days and its ``expected`` value,
    the mean is adjusted by regression on it (see :func:`moments`). The
    half-width is NaN when fewer than two values remain.
    """
    mean, se, df = moments(values, control, expected)
    if math.isnan(se):
        return mean, math.nan
    return mean, float(stats.t.ppf(0.5 + level / 2, df) * se)


def moments(
    values: Values, control: Values | None = None, expected: float | None = None
) -> tuple[float, float, int]:
    """Mean, its standard error and the degrees of freedom, ignoring NaN values.

    With a control variate C of known mean μ, and at least :data:`CONTROL_FROM`
    days, the estimate is the regression of the values on C read off at μ::

        ȳ − b (C̄ − μ),   b = Σ(y − ȳ)(C − C̄) / Σ(C − C̄)²

    with the standard error of a regression prediction on n − 2 degrees of
    freedom. Otherwise it is the plain mean on n − 1.
    """
    y = np.asarray(values, dtype=float)
    c = None if control is None else np.asarray(control, dtype=float)
    keep = ~np.isnan(y)
    y = y[keep]
    n = len(y)
    if n == 0:
        return math.nan, math.nan, 0
    if n < 2:
        return float(y.mean()), math.nan, 0
    if c is not None and expected is not None and n >= CONTROL_FROM:
        c = c[keep]
        spread = float(((c - c.mean()) ** 2).sum())
        if spread > 0:
            slope = float(((y - y.mean()) * (c - c.mean())).sum()) / spread
            mean = float(y.mean() - slope * (c.mean() - expected))
            residual = y - y.mean() - slope * (c - c.mean())
            s2 = float((residual**2).sum()) / (n - 2)
            se = math.sqrt(s2 * (1.0 / n + (c.mean() - expected) ** 2 / spread))
            return mean, se, n - 2
    return float(y.mean()), float(y.std(ddof=1)) / math.sqrt(n), n - 1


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
    scenario = scenario or Scenario()
    des = replicate("des", scenario, seed, reps)
    hyb = replicate("hybrid", scenario, seed, reps)
    expected = scenario.expected_arrivals()
    return pd.DataFrame([_paired(k.key, des, hyb, expected) for k in KPIS]).set_index("kpi")


def _paired(
    key: str, des: pd.DataFrame, hyb: pd.DataFrame, expected: float | None = None
) -> dict[str, object]:
    # Both models see the same arrivals, so either frame's count is the control;
    # the arrivals themselves are left as they were counted.
    control = None if key == "arrivals" else des["arrivals"]
    d_mean, d_ci = interval(des[key], control=control, expected=expected)
    h_mean, h_ci = interval(hyb[key], control=control, expected=expected)
    diff_mean, diff_ci = interval(hyb[key] - des[key], control=control, expected=expected)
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
    frozen interpreter, a sandbox, a script read from stdin). If the pool breaks
    part-way, the items it did not finish run inline. ``done`` sees each result
    once, as it arrives.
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
    # Results arrive in order, so those already in hand are a prefix: keep them, and
    # do not report them twice (a sweep counts its budget of days from ``done``).
    for item in items[len(results) :]:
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
    if not levels or not all(math.isfinite(d) and d > 0 for d in levels):
        raise ValueError(f"demand levels must be positive, got {list(demands)!r}")
    scenario = scenario or Scenario()
    # Every level is a valid scenario, or the error is raised now, before any day runs.
    expected = {d: replace(scenario, demand=d).expected_arrivals() for d in levels}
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
        {"demand": d, **_paired(k.key, days[d, "des"], days[d, "hybrid"], expected[d])}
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

FACILITY_COLUMNS = (
    "advisors",
    "inspection_bays",
    "general_bays",
    "express_bays",
    "mechanics",
    "juniors",
)


def grid(
    advisors: Iterable[int],
    inspection_bays: Iterable[int],
    general_bays: Iterable[int],
    express_bays: Iterable[int],
    mechanics: Iterable[int] | None = None,
    juniors: Iterable[int] = (0,),
) -> list[p.Facility]:
    """Every combination of the given counts, each validated as a :class:`Facility`.

    ``mechanics=None`` keeps one mechanic per bay; otherwise mechanics are a
    shared pool of each given size, beside each given number of ``juniors``.
    """
    axes = [sorted(set(a)) for a in (advisors, inspection_bays, general_bays, express_bays)]
    crews: list[int | None] = [None]
    if mechanics is not None:
        crews = [*sorted(set(mechanics))]
    youth = sorted(set(juniors))
    if not all(axes) or not crews or not youth:
        raise ValueError("every resource needs at least one value to try")
    if mechanics is None and any(youth):
        raise ValueError("junior mechanics need a shared pool: give mechanics counts too")
    return [
        p.Facility(a, i, g, e, m, j)
        for a, i, g, e in itertools.product(*axes)
        for m in crews
        for j in youth
    ]


def facility_of(row: pd.Series | dict[str, float]) -> p.Facility:
    """The facility a sweep row describes (``mechanics`` 0 means one per bay)."""
    mechanics = int(row.get("mechanics", 0) or 0)
    return p.Facility(
        int(row["advisors"]),
        int(row["inspection_bays"]),
        int(row["general_bays"]),
        int(row["express_bays"]),
        mechanics or None,
        int(row.get("juniors", 0) or 0),
    )


def _summary(facility: p.Facility, days: pd.DataFrame, expected: float) -> dict[str, float]:
    row: dict[str, float] = {
        "advisors": facility.advisors,
        "inspection_bays": facility.inspection_bays,
        "general_bays": facility.general_bays,
        "express_bays": facility.express_bays,
        "mechanics": facility.mechanics or 0,
        "juniors": facility.juniors,
        "staff": facility.staff,
        "days": len(days),
    }
    for key in days.columns:
        control = None if key == "arrivals" else days["arrivals"]
        mean, half = interval(days[key], control=control, expected=expected)
        row[key] = mean
        row[f"{key}_ci"] = half
    return row


def _p_worse(
    diffs: np.ndarray, control: np.ndarray | None = None, expected: float | None = None
) -> float:
    """Two-sided paired-t p-value that the mean of ``diffs`` (leader − rival) is zero.

    1 when the rival is no worse on average or the data cannot say.
    """
    mean, se, df = moments(diffs, control, expected)
    if math.isnan(mean) or math.isnan(se) or not mean > 0:
        return 1.0
    if se == 0.0:
        return 0.0  # worse on every single day, by the same amount
    return float(2.0 * stats.t.sf(mean / se, df))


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


Method = Literal["full", "race", "ocba"]
METHODS: tuple[Method, ...] = ("full", "race", "ocba")
FIRST_ROUND = 3
"""Days every facility gets before racing or OCBA starts to choose."""


def ocba(means: np.ndarray, spreads: np.ndarray, leader: int) -> np.ndarray:
    """Optimal computing budget allocation (Chen et al., 2000): the share of further
    days each facility should have.

    ``means`` are scores (bigger is better) and ``spreads`` the standard
    deviation of each facility's day-by-day difference from the ``leader``.
    A rival's share grows with (spread / gap)²: close calls on noisy days need
    the most days. With common random numbers the leader is compared on paired
    days, so it gets as many as the busiest rival, not the usual formula's more.

    When the leader has no score at all (its objective was NaN on every day,
    say a completion rate on days nobody came), there is nothing to compare,
    and every facility gets an equal share.
    """
    if not np.isfinite(means[leader]):
        return np.full(len(means), 1.0 / len(means))
    gaps = np.maximum(means[leader] - means, 1e-9 * (1.0 + abs(means[leader])))
    weights = (np.maximum(spreads, 1e-12) / gaps) ** 2
    weights[leader] = 0.0
    weights[leader] = weights.max() if len(weights) > 1 else 1.0
    share: np.ndarray = weights / weights.sum()
    return share


def _spread(leader: np.ndarray, rival: np.ndarray) -> float:
    """Standard deviation of the day-by-day difference, over the days both have."""
    n = min(len(leader), len(rival))
    if n < 2:
        return 0.0
    diff = leader[:n] - rival[:n]
    diff = diff[~np.isnan(diff)]
    return float(diff.std(ddof=1)) if len(diff) > 1 else 0.0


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
    method: Method | None = None,
    budget: int | None = None,
) -> pd.DataFrame:
    """Evaluate every facility over the same days, best first.

    Each facility sees identical arrivals and jobs (common random numbers), so the
    ranking reflects the facility and not the luck of its draws. Ties go to the
    smaller head-count. Work is spread over ``workers`` processes (default: every
    core). ``progress(done, total)`` counts simulated facility-days.

    Each row carries every KPI's mean and ``<kpi>_ci``; ``gap``: how far its
    objective falls short of the best facility's, paired day by day, with
    ``gap_ci``; ``contender``: True when the data cannot tell it from the best;
    and ``days``, the days it was simulated.

    ``method`` chooses how the days are spent; ``screen=True`` is ``"race"``.

    * ``"full"``: every facility gets ``reps`` days.
    * ``"race"``: every facility gets a few days, those already significantly
      worse than the leader drop out, and the days double for the rest until
      ``reps`` is reached or one is left. Each round compares every survivor
      with the leader at once, so the drop test is corrected for multiple
      comparisons (Holm's step-down): the chance of wrongly dropping any
      facility as good as the leader stays at most 5 % per round.
    * ``"ocba"``: every facility gets a few days, then ``budget`` facility-days
      in all (default: half the full sweep) are handed out a round at a time
      by :func:`ocba`, to the facilities whose comparison with the leader is
      closest and noisiest, never more than ``reps`` to one facility.
    """
    if not facilities:
        raise ValueError("nothing to sweep: no facilities given")
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {sorted(OBJECTIVES)}, got {objective!r}")
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")
    method = method or ("race" if screen else "full")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    _check_reps(reps)
    scenario = scenario or Scenario()
    expected = scenario.expected_arrivals()
    goal = OBJECTIVES[objective]
    sign = 1.0 if goal.maximise else -1.0  # sign * objective: bigger is always better
    count = len(facilities)
    total = count * reps
    if method == "ocba":
        first = min(reps, FIRST_ROUND)
        budget = total // 2 if budget is None else budget
        if not isinstance(budget, int) or budget < 1:
            raise ValueError(f"budget must be a whole number of days, got {budget!r}")
        total = min(total, max(budget, count * first))
    simulated = 0

    def tick(frame: pd.DataFrame) -> None:
        nonlocal simulated
        simulated += len(frame)
        if progress is not None:
            progress(min(simulated, total), total)

    days: list[pd.DataFrame] = [pd.DataFrame() for _ in facilities]

    def run(more: dict[int, int]) -> None:
        """Give facility i ``more[i]`` further days, the next seeds in line."""
        order = [i for i, n in more.items() if n > 0]
        tasks = [
            (scenario.with_facility(facilities[i]), seed + len(days[i]), more[i]) for i in order
        ]
        for i, frame in zip(
            order, _map(partial(_days, model=model), tasks, workers, tick), strict=True
        ):
            days[i] = pd.concat([days[i], frame])

    def score(i: int) -> np.ndarray:
        values: np.ndarray = sign * days[i][goal.kpi].to_numpy(float)
        return values

    def mean_score(i: int) -> float:
        """Mean score over the days with one; NaN (and no warning) when there are none."""
        values = score(i)
        values = values[~np.isnan(values)]
        return float(values.mean()) if len(values) else math.nan

    def leader_of(alive: Sequence[int]) -> int:
        means = [mean_score(i) for i in alive]
        return alive[int(np.nanargmax(means))] if not np.isnan(means).all() else alive[0]

    if method == "ocba":
        run(dict.fromkeys(range(count), min(reps, FIRST_ROUND)))
        step = max(count, total // 10)
        while simulated < total:
            leader = leader_of(range(count))
            n = np.array([len(d) for d in days])
            means = np.array([mean_score(i) for i in range(count)])
            spreads = np.array([_spread(score(leader), score(i)) for i in range(count)])
            share = ocba(np.nan_to_num(means, nan=-np.inf), spreads, leader)
            room = reps - n
            if not room.any():
                break
            want = share * (n.sum() + min(step, total - simulated)) - n
            more: dict[int, int] = {}
            left = min(step, total - simulated)
            for i in np.argsort(-want):
                if left <= 0:
                    break
                give = int(min(room[i], left, max(1, math.ceil(want[i]))))
                if give > 0 and want[i] > 0:
                    more[int(i)] = give
                    left -= give
            if not more:  # every shortfall is filled: top up wherever there is room
                i = int(np.argmax(room))
                more[i] = int(min(room[i], left))
            run(more)
    else:
        alive = list(range(count))
        have = 0
        batch = min(reps, FIRST_ROUND) if method == "race" else reps
        while alive and have < reps:
            batch = min(batch, reps - have)
            run(dict.fromkeys(alive, batch))
            have += batch
            batch = have  # double the days each round
            if method != "race" or len(alive) == 1:
                continue
            leader = leader_of(alive)
            control = days[leader]["arrivals"].to_numpy(float)
            rivals = [i for i in alive if i != leader]
            worse = holm([_p_worse(score(leader) - score(i), control, expected) for i in rivals])
            dropped = {i for i, w in zip(rivals, worse, strict=True) if w}
            alive = [i for i in alive if i not in dropped]
    if progress is not None and simulated < total:  # finished early
        progress(total, total)

    frame = pd.DataFrame([_summary(f, d, expected) for f, d in zip(facilities, days, strict=True)])
    for col in (*FACILITY_COLUMNS, "staff", "days"):
        frame[col] = frame[col].astype(int)
    frame["_score"] = sign * frame[goal.kpi]
    keys = ["days", "_score", "staff"] if method == "race" else ["_score", "staff"]
    order = frame.sort_values(
        keys, ascending=[k == "staff" for k in keys], na_position="last"
    ).index.to_list()
    frame = frame.loc[order].drop(columns="_score").reset_index(drop=True)
    days = [days[i] for i in order]

    best = sign * days[0][goal.kpi].to_numpy(float)
    control = days[0]["arrivals"].to_numpy(float)
    gaps = []
    for d in days:
        both = min(len(d), len(best))  # paired on the days both have
        gaps.append(
            interval(
                best[:both] - sign * d[goal.kpi].to_numpy(float)[:both],
                control=control[:both],
                expected=expected,
            )
        )
    frame["gap"] = [g for g, _ in gaps]
    frame["gap_ci"] = [h for _, h in gaps]
    full = len(days[0])  # a facility raced out early was already shown to be worse
    frame["contender"] = [
        i == 0 or ((method != "race" or len(d) == full) and not _excluded(g, h))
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
        lambda s, f: _money(s, f, "wage_advisor", "wage_inspector", "wage_mechanic", "wage_junior"),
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


def _check_turns(scenario: Scenario, keys: Sequence[str], change: float) -> None:
    """Turn each assumption to both ends of its range now, so one that cannot go
    that far (a decay pushed past its limit, say) fails before any day runs."""
    for key in keys:
        for factor in (1.0 - change, 1.0 + change):
            try:
                KNOB[key].turn(scenario, factor)
            except ValueError as exc:
                raise ValueError(f"{KNOB[key].label} ×{factor:g}: {exc}") from exc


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
    _check_turns(scenario, keys, change)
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


# ─── Interactions too: Morris screening ────────────────────────────────────────

MORRIS_LEVELS = 4
"""Grid points per assumption, from ``1 − change`` to ``1 + change``."""


def _morris_days(
    task: tuple[tuple[str, float], ...], scenario: Scenario, model: Model, seed: int, reps: int
) -> pd.DataFrame:
    turned = scenario
    for key, factor in task:
        if factor != 1.0:
            turned = KNOB[key].turn(turned, factor)
    return replicate(model, turned, seed, reps)


def morris(
    scenario: Scenario | None = None,
    model: Model = "hybrid",
    kpi: str = "net_profit",
    change: float = 0.2,
    seed: int = p.SEED,
    reps: int = 5,
    trajectories: int = 10,
    knobs: Sequence[str] | None = None,
    workers: int | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """Elementary-effects screening (Morris, 1991), with every assumption moving at once.

    One-at-a-time sensitivity (:func:`sensitivity`) turns each assumption from
    the base case alone, so it cannot see interactions: longer repairs may
    matter little at today's demand and a lot at double it. Morris walks
    ``trajectories`` random paths through the ±``change`` box. Each path starts
    at a random corner of a :data:`MORRIS_LEVELS`-point grid and moves one
    assumption at a time, in random order, by two thirds of its range; the
    change in ``kpi`` per step, scaled to the full range, is one *elementary
    effect* of that assumption, measured with the others somewhere else.

    Columns: ``knob``, ``label``; ``mu_star``, the mean absolute effect (how
    much it matters), with ``mu_star_ci``, a 95 % interval over paths; ``mu``,
    the signed mean (which way it pushes); and ``sigma``, the spread of the
    effects. A ``sigma`` as large as ``mu_star`` means the effect depends on
    where the other assumptions are: an interaction, or a curve. Effects are
    in ``kpi``'s units, for moving from ``1 − change`` to ``1 + change``, so
    they compare with :func:`sensitivity`'s ``high − low``. Every point replays
    the same ``reps`` days, so steps are paired. Costs ``trajectories × (k+1)
    × reps`` days for ``k`` assumptions. Sorted by ``mu_star``.
    """
    if kpi not in KPI:
        raise ValueError(f"unknown KPI {kpi!r}")
    if not 0 < change < 1:
        raise ValueError(f"change must be between 0 and 1, got {change!r}")
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")
    _check_reps(reps)
    if not isinstance(trajectories, int) or isinstance(trajectories, bool) or trajectories < 2:
        raise ValueError(f"trajectories must be a whole number of at least 2, got {trajectories!r}")
    scenario = scenario or Scenario()
    if knobs is None:
        keys = [k.key for k in KNOBS if k.key != "lifetime_value" or kpi in GOODWILL_KPIS]
    else:
        keys = list(dict.fromkeys(knobs))
    unknown = sorted(set(keys) - set(KNOB))
    if unknown:
        raise ValueError(f"unknown assumptions {unknown}; choose from {sorted(KNOB)}")
    if not keys:
        raise ValueError("no assumptions to screen")
    _check_turns(scenario, keys, change)

    rng = np.random.default_rng([seed, 0x6D6F7272])  # the design has a stream of its own
    step = MORRIS_LEVELS / (2 * (MORRIS_LEVELS - 1))  # 2/3 of the range: every level is used
    starts = np.arange(MORRIS_LEVELS // 2) / (MORRIS_LEVELS - 1)  # 0, 1/3: room to step up
    paths: list[list[tuple[int, float]]] = []  # per path: (knob moved, signed step) per move
    points: list[np.ndarray] = []
    for _ in range(trajectories):
        x = rng.choice(starts, size=len(keys))
        up = rng.random(len(keys)) < 0.5
        x = np.where(up, x, x + step)  # going down starts high
        points.append(x.copy())
        moves = []
        for i in rng.permutation(len(keys)):
            delta = step if up[i] else -step
            x[i] += delta
            points.append(x.copy())
            moves.append((int(i), delta))
        paths.append(moves)

    def factors(x: np.ndarray) -> tuple[tuple[str, float], ...]:
        return tuple(
            (key, float(1.0 - change + 2.0 * change * level))
            for key, level in zip(keys, x, strict=True)
        )

    tasks = [factors(x) for x in points]
    count = 0

    def tick(_: pd.DataFrame) -> None:
        nonlocal count
        count += 1
        if progress is not None:
            progress(count, len(tasks))

    job = partial(_morris_days, scenario=scenario, model=model, seed=seed, reps=reps)
    results = [frame[kpi].to_numpy(float) for frame in _map(job, tasks, workers, tick)]

    effects: list[list[float]] = [[] for _ in keys]
    at = 0
    for moves in paths:
        for i, delta in moves:
            before, after = results[at], results[at + 1]
            effects[i].append(float(np.nanmean(after - before)) / delta)
            at += 1
        at += 1  # the next path starts afresh
    rows = []
    for key, ee in zip(keys, effects, strict=True):
        e = np.asarray(ee)
        mu_star, mu_star_ci = interval(np.abs(e))
        rows.append(
            {
                "knob": key,
                "label": KNOB[key].label,
                "mu_star": mu_star,
                "mu_star_ci": mu_star_ci,
                "mu": float(np.nanmean(e)),
                "sigma": float(np.nanstd(e, ddof=1)) if np.isfinite(e).sum() > 1 else math.nan,
            }
        )
    frame = pd.DataFrame(rows).sort_values("mu_star", ascending=False, na_position="last")
    frame = frame.reset_index(drop=True)
    frame.attrs.update(
        base=float(np.nanmean(results[0])), kpi=kpi, change=change, trajectories=trajectories
    )
    return frame
