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
from dataclasses import dataclass
from functools import partial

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
    """One row of KPIs per replication, indexed by seed."""
    _check_reps(reps)
    rows = {s: kpis(simulate(model, scenario, s)) for s in range(seed, seed + reps)}
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "seed"
    return frame


def interval(values: Sequence[float] | pd.Series | np.ndarray) -> tuple[float, float]:
    """Mean and 95 % t-interval half-width, ignoring NaNs.

    The half-width is NaN when fewer than two values remain.
    """
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return math.nan, math.nan
    mean = float(x.mean())
    if len(x) < 2:
        return mean, math.nan
    half = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))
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
    rows = []
    for k in KPIS:
        d_mean, d_ci = interval(des[k.key])
        h_mean, h_ci = interval(hyb[k.key])
        diff_mean, diff_ci = interval(hyb[k.key] - des[k.key])
        rows.append(
            {
                "kpi": k.key,
                "des": d_mean,
                "des_ci": d_ci,
                "hybrid": h_mean,
                "hybrid_ci": h_ci,
                "diff": diff_mean,
                "diff_ci": diff_ci,
                "significant": bool(not math.isnan(diff_ci) and abs(diff_mean) > diff_ci),
            }
        )
    return pd.DataFrame(rows).set_index("kpi")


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
    "wait": Objective("wait_total", maximise=False),
    "completion": Objective("completion_rate", maximise=True),
}


def grid(
    advisors: Iterable[int],
    inspection_bays: Iterable[int],
    general_bays: Iterable[int],
    express_bays: Iterable[int],
) -> list[p.Facility]:
    """Every combination of the given counts, each validated as a :class:`Facility`."""
    axes = [sorted(set(a)) for a in (advisors, inspection_bays, general_bays, express_bays)]
    if not all(axes):
        raise ValueError("every resource needs at least one value to try")
    return [p.Facility(*combo) for combo in itertools.product(*axes)]


def _evaluate(
    facility: p.Facility, model: Model, scenario: Scenario, seed: int, reps: int, kpi: str
) -> tuple[dict[str, float], list[float]]:
    """Mean and CI of every KPI for one facility, plus the objective day by day."""
    days = replicate(model, scenario.with_facility(facility), seed, reps)
    row: dict[str, float] = {
        "advisors": facility.advisors,
        "inspection_bays": facility.inspection_bays,
        "general_bays": facility.general_bays,
        "express_bays": facility.express_bays,
        "staff": facility.staff,
    }
    for key in days.columns:
        mean, half = interval(days[key])
        row[key] = mean
        row[f"{key}_ci"] = half
    return row, days[kpi].astype(float).tolist()


def sweep(
    facilities: Sequence[p.Facility],
    model: Model = "hybrid",
    scenario: Scenario | None = None,
    seed: int = p.SEED,
    reps: int = 5,
    objective: str = "profit",
    workers: int | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """Evaluate every facility over the same ``reps`` days, best first.

    Each facility sees identical arrivals and jobs (common random numbers), so the
    ranking reflects the facility and not the luck of its draws. Ties go to the
    smaller head-count. Work is spread over ``workers`` processes (default: every
    core); ``workers=1`` runs inline, as does any sweep whose process pool cannot
    start. ``progress(done, total)`` is called as results come in.

    Besides every KPI's mean and ``<kpi>_ci``, each row carries ``gap``: how far
    its objective falls short of the best facility's, paired day by day, with
    ``gap_ci``; and ``contender``: True when that gap is not significant at 95 %,
    i.e. the data cannot tell this facility from the best. Run more ``reps`` to
    narrow the field.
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
    job = partial(_evaluate, model=model, scenario=scenario, seed=seed, reps=reps, kpi=goal.kpi)
    total = len(facilities)
    workers = max(1, min(workers or os.cpu_count() or 1, total))

    def report(done: int) -> None:
        if progress is not None:
            progress(done, total)

    results: list[tuple[dict[str, float], list[float]]] = []
    if workers > 1:
        try:
            with cf.ProcessPoolExecutor(max_workers=workers) as pool:
                for row in pool.map(job, facilities):
                    results.append(row)
                    report(len(results))
        except (cf.process.BrokenProcessPool, OSError, pickle.PicklingError) as exc:
            log.warning("process pool unavailable (%s); sweeping inline", exc)
            results = []
    if not results:
        for facility in facilities:
            results.append(job(facility))
            report(len(results))

    frame = pd.DataFrame([row for row, _ in results])
    for col in ("advisors", "inspection_bays", "general_bays", "express_bays", "staff"):
        frame[col] = frame[col].astype(int)
    daily = np.array([d for _, d in results], dtype=float)  # facilities × days

    order = frame.sort_values(
        [goal.kpi, "staff"], ascending=[not goal.maximise, True], na_position="last"
    ).index.to_numpy()
    frame, daily = frame.loc[order].reset_index(drop=True), daily[order]

    sign = 1.0 if goal.maximise else -1.0  # a positive gap is always "worse than the best"
    gaps = [interval(sign * (daily[0] - d)) for d in daily]
    frame["gap"] = [g for g, _ in gaps]
    frame["gap_ci"] = [h for _, h in gaps]
    frame["contender"] = [
        i == 0 or (not math.isnan(h) and abs(g) <= h) for i, (g, h) in enumerate(gaps)
    ]
    return frame
