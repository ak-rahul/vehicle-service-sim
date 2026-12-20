"""Fit a centre to real records: ``vssim fit visits.csv``.

No open dataset of service-centre visits records arrivals, queue waits and
walk-outs together (see ``docs/how-it-works.md``), so the model ships with
assumptions. A centre's own job cards usually do record when each vehicle
arrived and, often, when work on it started and finished. From those this
module estimates:

* **opening hours**: the hours of the day that see at least 1 % of arrivals;
* **the arrival profile**: mean arrivals per hour of the day, over the days in
  the data, as a base rate and a multiple for every hour that differs from it;
* **general repair time**: a lognormal with the mean and spread of
  ``finished − started``, when both columns are given.

Everything else keeps its current value. The result is a scenario, written out
as a centre file by :func:`vssim.config.dumps`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from vssim import params as p
from vssim.engine import Scenario

MIN_SHARE = 0.01
"""An hour of the day counts as open if it sees at least this share of arrivals."""
MAX_REPAIR = 24 * 60.0
"""Repairs longer than a day are treated as vehicles left overnight, not as work."""


@dataclass(frozen=True, slots=True)
class Fit:
    scenario: Scenario
    days: int
    """Distinct dates the arrivals cover."""
    visits: int
    """Rows with a usable arrival time."""
    opens: int
    """Hour of the day the centre opens (0–23)."""
    repairs: int
    """Rows with a usable repair time (0 if none were given)."""

    def summary(self) -> str:
        a = self.scenario.params.arrivals
        hours = self.scenario.horizon / 60
        lines = [
            f"{self.visits} visits over {self.days} days",
            f"open {self.opens:02d}:00 for {hours:g} hours, "
            f"{a.per_hour:.2f} arrivals an hour at the base rate",
        ]
        if self.repairs:
            r = self.scenario.params.times.repair_general
            lines.append(f"{self.repairs} repairs: {r.mean:.1f} ± {r.std:.1f} min")
        return "\n".join(lines)


def _times(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        raise ValueError(
            f"no column {column!r}; the file has: {', '.join(map(str, frame.columns))}"
        )
    return pd.to_datetime(frame[column], errors="coerce")


def fit(
    frame: pd.DataFrame,
    arrived: str = "arrived",
    started: str | None = None,
    finished: str | None = None,
    base: Scenario | None = None,
) -> Fit:
    """Estimate arrivals (and repair times, if given) from one row per visit."""
    base = base or Scenario()
    when = _times(frame, arrived).dropna()
    if len(when) < 20:
        raise ValueError(f"need at least 20 usable arrival times, found {len(when)}")
    days = int(when.dt.normalize().nunique())
    by_hour = when.dt.hour.value_counts().reindex(range(24), fill_value=0)
    open_hours = by_hour[by_hour >= MIN_SHARE * len(when)].index
    opens, closes = int(open_hours.min()), int(open_hours.max()) + 1
    rate = by_hour.loc[opens : closes - 1].to_numpy(float) / days  # vehicles an hour
    per_hour = float(np.median(rate[rate > 0])) if (rate > 0).any() else float(rate.mean())
    rush = tuple(
        (float(h), float(h + 1), round(float(r / per_hour), 3))
        for h, r in enumerate(rate)
        if abs(r / per_hour - 1.0) > 0.05
    )
    params = replace(base.params, arrivals=p.Arrivals(round(per_hour, 3), rush))

    repairs = 0
    if started and finished:
        minutes = (_times(frame, finished) - _times(frame, started)).dt.total_seconds() / 60.0
        minutes = minutes[(minutes > 0) & (minutes <= MAX_REPAIR)].dropna()
        repairs = len(minutes)
        if repairs >= 2:
            fitted = p.LogNormal(round(float(minutes.mean()), 2), round(float(minutes.std()), 2))
            params = replace(params, times=replace(params.times, repair_general=fitted))
    elif started or finished:
        raise ValueError("give both --started and --finished, or neither")

    scenario = replace(base, horizon=float(closes - opens) * 60.0, params=params)
    return Fit(scenario=scenario, days=days, visits=len(when), opens=opens, repairs=repairs)
