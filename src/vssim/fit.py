"""Fit a centre to real records: ``vssim fit visits.csv``.

No open dataset of service-centre visits records arrivals, queue waits and
walk-outs together (see ``docs/how-it-works.md``), so the model ships with
assumptions. A centre's own job cards usually do record when each vehicle
arrived and, often, when work on it started and finished. From those this
module estimates:

* **opening hours**: the hours of the day that see at least 1 % of arrivals,
  read round the clock, so a centre open across midnight is fitted too;
* **the arrival profile**: mean arrivals per hour of the day, over the days in
  the data, as a base rate and a multiple for every hour that differs from it;
* **general repair time**: a lognormal with the mean and spread of
  ``finished − started``, when both columns are given;
* **patience**: how long customers will queue at the front desk, from when
  each was seen (``seen``) or, for those who gave up, when they left
  (``gave_up``). A served customer's wait is a lower bound on their patience,
  not a measurement of it: the data are *right-censored*. Dropping those rows,
  or treating their waits as patience, would both bias the answer low. The
  fit is maximum likelihood over both kinds of row, with the personalities'
  mixture of patience scaled by one factor, so their relative patience is kept.

Everything else keeps its current value. The result is a scenario, written out
as a centre file by :func:`vssim.config.dumps`.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy import optimize, stats

from vssim import params as p
from vssim.engine import Scenario

MIN_SHARE = 0.01
"""An hour of the day counts as open if it sees at least this share of arrivals."""
MAX_REPAIR = 24 * 60.0
"""Repairs longer than a day are treated as vehicles left overnight, not as work."""
FACTOR_RANGE = (0.01, 100.0)
"""The patience factors the fit searches between."""


def _tidy(value: float, places: int = 2) -> float:
    """``value`` rounded for a centre file: to ``places`` decimals, but never to fewer
    than four significant digits, so a small number is never rounded away to 0."""
    if value == 0.0 or not math.isfinite(value):
        return value
    return round(value, max(places, 3 - math.floor(math.log10(abs(value)))))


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
    patience: Patience | None = None
    """The patience fit, if the columns for it were given."""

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
        if self.patience is not None:
            lines.append(self.patience.summary())
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class Patience:
    """Patience fitted to waits at the front desk, some of them cut short by service."""

    factor: float
    """What every personality's patience was multiplied by."""
    low: float
    high: float
    """95 % interval for the factor, from the profile likelihood."""
    gave_up: int
    served: int
    mean: float
    """Mean patience of the fitted mixture, minutes."""

    def summary(self) -> str:
        return (
            f"{self.gave_up + self.served} front-desk waits, {self.gave_up} of them given up: "
            f"patience ×{self.factor:.2f} (95% {self.low:.2f}–{self.high:.2f}), "
            f"{self.mean:.0f} min on average"
        )


def _log_likelihood(
    log_factor: float, gave_up: np.ndarray, served: np.ndarray, customers: p.Customers
) -> float:
    """Log-likelihood of the waits when every patience is scaled by exp(log_factor)."""
    density = np.zeros_like(gave_up)
    survival = np.zeros_like(served)
    for q in customers.personalities:
        shape, scale = q.patience.sigma, math.exp(q.patience.mu + log_factor)
        if shape == 0.0:  # no spread: everyone of this kind leaves at exactly one time
            density += q.share * np.isclose(gave_up, scale)
            survival += q.share * (served < scale)
            continue
        density += q.share * stats.lognorm.pdf(gave_up, shape, scale=scale)
        survival += q.share * stats.lognorm.sf(served, shape, scale=scale)
    with np.errstate(divide="ignore"):
        return float(np.log(density).sum() + np.log(survival).sum())


def fit_patience(
    gave_up: np.ndarray | pd.Series, served: np.ndarray | pd.Series, customers: p.Customers
) -> tuple[p.Customers, Patience]:
    """Scale the customers' patience to waits that ended in giving up or in being served.

    ``gave_up``: minutes each customer who gave up had waited (their patience).
    ``served``: minutes each customer who was served had waited (less than
    their patience). Returns the customers with every personality's patience
    multiplied by the maximum-likelihood factor, and the fit.
    """
    left = np.asarray(gave_up, dtype=float)
    stayed = np.asarray(served, dtype=float)
    left, stayed = left[np.isfinite(left) & (left > 0)], stayed[np.isfinite(stayed) & (stayed >= 0)]
    if len(left) < 5:
        raise ValueError(
            f"need at least 5 customers who gave up to fit patience, found {len(left)}"
        )
    bounds = (math.log(FACTOR_RANGE[0]), math.log(FACTOR_RANGE[1]))

    def cost(x: float) -> float:
        value = _log_likelihood(x, left, stayed, customers)
        return -value if math.isfinite(value) else 1e300

    best = optimize.minimize_scalar(cost, bounds=bounds, method="bounded", options={"xatol": 1e-6})
    peak = -float(best.fun)
    # At the edge of the search, or where no factor gives the data any chance at all,
    # the "best" factor is an artefact of the search, not an estimate.
    if peak <= -1e300 or min(abs(best.x - b) for b in bounds) < 1e-3:
        raise ValueError(
            "no patience factor between "
            f"×{FACTOR_RANGE[0]:g} and ×{FACTOR_RANGE[1]:g} fits these waits: check that the "
            "times are right and that the seen and gave-up columns are the right way round"
        )
    # profile-likelihood interval: where the log-likelihood is within χ²₁(0.95)/2 of its peak
    drop = float(stats.chi2.ppf(0.95, 1)) / 2.0

    def edge(x: float) -> float:
        return -cost(x) - (peak - drop)

    low = optimize.brentq(edge, bounds[0], best.x) if edge(bounds[0]) < 0 else bounds[0]
    high = optimize.brentq(edge, best.x, bounds[1]) if edge(bounds[1]) < 0 else bounds[1]
    factor = math.exp(float(best.x))
    scaled = tuple(
        replace(
            q,
            patience=p.LogNormal(_tidy(q.patience.mean * factor), _tidy(q.patience.std * factor)),
        )
        for q in customers.personalities
    )
    fitted = replace(customers, personalities=scaled)
    mean = sum(q.share * q.patience.mean for q in scaled)
    return fitted, Patience(factor, math.exp(low), math.exp(high), len(left), len(stayed), mean)


def opening_hours(counts: np.ndarray, least: float) -> tuple[int, int]:
    """The hour of the day a centre opens and how many hours it stays open.

    ``counts`` are arrivals in each hour of the day, 0–23. An hour is busy if
    it sees at least ``least``; the centre is closed during the longest run of
    quiet hours, counted round the clock, so a centre open from 20:00 to 04:00
    opens at 20 for 8 hours rather than at 0 for 24. Quiet hours between busy
    ones (a lunch break) stay inside the day.
    """
    busy = np.asarray(counts) >= least
    if busy.all():
        return 0, 24
    if not busy.any():
        raise ValueError("no hour of the day sees enough arrivals to count as open")
    longest, end, run = 0, 0, 0
    for hour in range(48):  # twice round, so a quiet run across midnight is seen whole
        run = 0 if busy[hour % 24] else run + 1
        if run > longest:
            longest, end = run, hour % 24
    return (end + 1) % 24, 24 - longest


def _read(text: pd.Series, dayfirst: bool) -> pd.Series:
    with warnings.catch_warnings():  # pandas' doubts about the day order: settled by the caller
        warnings.simplefilter("ignore", UserWarning)
        return pd.to_datetime(text, errors="coerce", dayfirst=dayfirst)


def _times(frame: pd.DataFrame, column: str, dayfirst: bool | None = None) -> pd.Series:
    """The column as date-times; blank cells are NaT.

    Year-first dates (ISO 8601) have one reading and ignore ``dayfirst``. Others
    are read day first or month first as ``dayfirst`` says; with ``None``, the
    reading that fits every value, and an error if both do and they disagree
    (5/3 is 5 March or 3 May, and the data cannot say which). A value that is
    not a date-time is an error, not a row quietly dropped.
    """
    if column not in frame:
        raise ValueError(
            f"no column {column!r}; the file has: {', '.join(map(str, frame.columns))}"
        )
    values = frame[column]
    if pd.api.types.is_datetime64_any_dtype(values):
        return values
    text = values.astype("string").str.strip()
    text = text.mask(text == "")
    given = text.notna()
    iso: pd.Series = pd.to_datetime(text, format="ISO8601", errors="coerce")
    if iso[given].notna().all():
        return iso
    if dayfirst is None:
        months, days = _read(text, dayfirst=False), _read(text, dayfirst=True)
        whole_months, whole_days = months[given].notna().all(), days[given].notna().all()
        differ = given & (months != days)
        if whole_months and whole_days and differ.any():
            first = int(np.flatnonzero(differ.to_numpy(dtype=bool))[0])
            raise ValueError(
                f"{column!r} reads two ways: {text.iloc[first]!r} is "
                f"{days.iloc[first]:%d %B %Y} day first, {months.iloc[first]:%d %B %Y} month "
                "first; say which with --dayfirst or --no-dayfirst"
            )
        parsed = days if whole_days and not whole_months else months
    else:
        parsed = _read(text, dayfirst)
    bad = given & parsed.isna()
    if bad.any():
        hint = "" if dayfirst else "; if the dates are day first, pass --dayfirst"
        raise ValueError(
            f"{int(bad.sum())} of {int(given.sum())} values in {column!r} are not "
            f"date-times, such as {text[bad].iloc[0]!r}{hint}"
        )
    return parsed


def fit(
    frame: pd.DataFrame,
    arrived: str = "arrived",
    started: str | None = None,
    finished: str | None = None,
    base: Scenario | None = None,
    seen: str | None = None,
    gave_up: str | None = None,
    dayfirst: bool | None = None,
) -> Fit:
    """Estimate arrivals (and repair times and patience, if given) from one row per visit.

    ``seen``: when the front desk started on the vehicle, blank if it never
    did. ``gave_up``: when a customer who was never seen left. Rows with
    neither (drove past, or not recorded) are left out of the patience fit.
    ``dayfirst``: read 5/3 as 5 March (True) or 3 May (False); ``None`` works
    it out, and asks when the dates read both ways. Year-first dates ignore it.
    """
    base = base or Scenario()

    def times(column: str) -> pd.Series:
        return _times(frame, column, dayfirst)

    when = times(arrived).dropna()
    if len(when) < 20:
        raise ValueError(f"need at least 20 usable arrival times, found {len(when)}")
    by_hour = when.dt.hour.value_counts().reindex(range(24), fill_value=0)
    opens, length = opening_hours(by_hour.to_numpy(), MIN_SHARE * len(when))
    # A working day runs from opening, so a night shift's small hours count with the
    # evening before: shift every time back by the opening hour before taking the date.
    days = int((when - pd.to_timedelta(opens, unit="h")).dt.normalize().nunique())
    hours_open = [(opens + k) % 24 for k in range(length)]
    rate = by_hour.loc[hours_open].to_numpy(float) / days  # vehicles an hour, from opening
    per_hour = float(np.median(rate[rate > 0])) if (rate > 0).any() else float(rate.mean())
    rush = tuple(
        (float(h), float(h + 1), round(float(r / per_hour), 3))
        for h, r in enumerate(rate)
        if abs(r / per_hour - 1.0) > 0.05
    )
    params = replace(base.params, arrivals=p.Arrivals(_tidy(per_hour, 3), rush))

    repairs = 0
    if started and finished:
        minutes = (times(finished) - times(started)).dt.total_seconds() / 60.0
        minutes = minutes[(minutes > 0) & (minutes <= MAX_REPAIR)].dropna()
        repairs = len(minutes)
        if repairs >= 2:
            fitted = p.LogNormal(_tidy(float(minutes.mean())), _tidy(float(minutes.std())))
            params = replace(params, times=replace(params.times, repair_general=fitted))
    elif started or finished:
        raise ValueError("give both --started and --finished, or neither")

    patience = None
    if seen and gave_up:
        start = times(arrived)
        served = (times(seen) - start).dt.total_seconds() / 60.0
        left = (times(gave_up) - start).dt.total_seconds() / 60.0
        left = left[served.isna()]  # seen in the end: the wait was not given up
        customers, patience = fit_patience(left.dropna(), served.dropna(), params.customers)
        params = replace(params, customers=customers)
    elif seen or gave_up:
        raise ValueError("give both --seen and --gave-up, or neither")

    scenario = replace(base, horizon=float(length) * 60.0, params=params)
    return Fit(
        scenario=scenario,
        days=days,
        visits=len(when),
        opens=opens,
        repairs=repairs,
        patience=patience,
    )
