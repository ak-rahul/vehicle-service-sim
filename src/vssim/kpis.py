"""From a day's visits to the numbers a manager reads.

Every KPI is defined once, here, with its unit and which direction is better, so
the CLI, the dashboard and the sweep all agree on what a number means.

Conventions
-----------
* Rates are percentages of **arrivals** (every vehicle that turned up, balkers
  included). ``completed + balked + reneged + in_system == arrivals``.
* Stage waits average over the vehicles **served** at that stage. A customer who
  gives up is not averaged in: their wait is cut short, not finished.
* ``wait_total`` and the time-in-system figures cover **completed** visits only,
  so a centre can flatter them by losing its impatient customers.
  ``wait_entered`` cannot be flattered that way: it averages every minute queued
  by every vehicle that came in, including waits cut short by giving up or by
  closing time.
* Utilisation is the share of on-duty resource-minutes in use (snapshots once a
  minute). NaN for a resource the centre does not have.
* Revenue is booked when a repair finishes. Wages are paid for every hour on
  duty, including any overtime, but not to staff off sick; bays cost
  ``bay_per_hour`` while open.
  ``net_profit = revenue − wages − bay_costs``.
* ``goodwill`` is the expected future margin lost to customers who walked out or
  waited long (:class:`~vssim.params.Goodwill`). It is reported beside profit;
  ``net_value = net_profit − goodwill`` charges it.
* A mean over nobody is NaN, not zero, so "no data" is never mistaken for "no wait".
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from vssim import params as p
from vssim.engine import Run


@dataclass(frozen=True, slots=True)
class Kpi:
    key: str
    label: str
    unit: Literal["", "%", "min", "$"]
    better: Literal["higher", "lower", "neither"]

    def format(self, value: float | None) -> str:
        if value is None or math.isnan(value):
            return "—"
        if self.unit == "$":
            return f"${value:,.0f}" if value >= 0 else f"-${-value:,.0f}"
        if self.unit == "%":
            return f"{value:.1f}%"
        if self.unit == "min":
            return f"{value:.1f} min"
        return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.1f}"

    def format_delta(self, value: float | None) -> str:
        """A signed difference, e.g. ``+$1,204``, ``-3.5 min`` or ``+2.1 pp``.

        A difference of two percentages is in percentage points, not percent.
        """
        if value is None or math.isnan(value):
            return "—"
        sign = "+" if value >= 0 else "-"
        size = abs(value)
        if self.unit == "$":
            return f"{sign}${size:,.0f}"
        if self.unit == "%":
            return f"{sign}{size:.1f} pp"
        if self.unit == "min":
            return f"{sign}{size:.1f} min"
        return f"{sign}{size:,.1f}"

    def format_ci(self, mean: float | None, half: float | None) -> str:
        """``mean ± half`` with the unit once, e.g. ``41.6 ± 5.0 min`` or ``$1,529 ± 283``."""
        if half is None or math.isnan(half) or half == 0 or mean is None or math.isnan(mean):
            return self.format(mean)
        if self.unit == "$":
            return f"{self.format(mean)} ± {half:,.0f}"
        if self.unit == "%":
            return f"{mean:.1f} ± {half:.1f}%"
        if self.unit == "min":
            return f"{mean:.1f} ± {half:.1f} min"
        return f"{mean:,.1f} ± {half:,.1f}"


KPIS: tuple[Kpi, ...] = (
    Kpi("arrivals", "Arrivals", "", "neither"),
    Kpi("completed", "Completed", "", "higher"),
    Kpi("balked", "Balked", "", "lower"),
    Kpi("reneged", "Reneged", "", "lower"),
    Kpi("in_system", "Still inside at close", "", "neither"),
    Kpi("booked", "Booked arrivals", "", "neither"),
    Kpi("absent", "Staff off sick", "", "lower"),
    Kpi("repaired", "Repaired", "", "higher"),
    Kpi("unrepairable", "Turned away at triage", "", "neither"),
    Kpi("completion_rate", "Completion rate", "%", "higher"),
    Kpi("balk_rate", "Balk rate", "%", "lower"),
    Kpi("renege_rate", "Renege rate", "%", "lower"),
    Kpi("wait_advisor", "Wait for an advisor", "min", "lower"),
    Kpi("wait_inspection", "Wait for inspection", "min", "lower"),
    Kpi("wait_bay", "Wait for a bay", "min", "lower"),
    Kpi("wait_mechanic", "Wait in the bay for a mechanic", "min", "lower"),
    Kpi("wait_total", "Total wait per completed visit", "min", "lower"),
    Kpi("wait_entered", "Queueing per vehicle that came in", "min", "lower"),
    Kpi("time_in_system", "Time in system", "min", "lower"),
    Kpi("time_in_system_p95", "Time in system, 95th percentile", "min", "lower"),
    Kpi("util_advisor", "Advisors busy", "%", "neither"),
    Kpi("util_inspection", "Inspection bays busy", "%", "neither"),
    Kpi("util_general", "General bays busy", "%", "neither"),
    Kpi("util_express", "Express bays busy", "%", "neither"),
    Kpi("util_mechanic", "Mechanics busy", "%", "neither"),
    Kpi("util_junior", "Junior mechanics busy", "%", "neither"),
    Kpi("overtime", "Overtime", "min", "lower"),
    Kpi("revenue", "Revenue", "$", "higher"),
    Kpi("wages", "Wages", "$", "lower"),
    Kpi("bay_costs", "Bay running costs", "$", "lower"),
    Kpi("net_profit", "Net profit", "$", "higher"),
    Kpi("customers_lost", "Customers lost for good", "", "lower"),
    Kpi("goodwill", "Future margin lost", "$", "lower"),
    Kpi("net_value", "Profit after lost goodwill", "$", "higher"),
)
KPI: dict[str, Kpi] = {k.key: k for k in KPIS}

LEFT_THE_BAY = ("Paperwork", "Exit")
"""Where a vehicle is once its work in the bay is over (see ``Visit.stage``)."""


def _mean(series: pd.Series) -> float:
    series = series.dropna()
    return float(series.mean()) if len(series) else math.nan


def kpis(run: Run) -> dict[str, float]:
    """Every KPI of one run, keyed as in :data:`KPIS`."""
    v = run.visits
    outcome = v["outcome"]
    arrivals = len(v)
    counts = {o: int((outcome == o).sum()) for o in ("completed", "balked", "reneged", "in_system")}
    done = v[outcome == "completed"]

    def rate(n: int) -> float:
        return 100.0 * n / arrivals if arrivals else math.nan

    # One column per wait, so a row sums to the visit's total: the mechanic wait
    # (NaN with one mechanic per bay) is one more term, not added to each stage.
    waits = done[["wait_advisor", "wait_inspection", "wait_bay"]].astype(float)
    waits = waits.assign(wait_mechanic=done["wait_mechanic"].astype(float).fillna(0.0))
    time_in_system = (done["left"] - done["arrived"]).astype(float)
    revenue = float(v["revenue"].sum())
    scenario, params = run.scenario, run.params
    wages = sum(
        scenario.staffed_minutes(r, run.closed_at, run.off_sick.get(r, ()))
        / 60.0
        * params.money.wage(r, run.facility)
        for r in p.RESOURCES
    )
    bays = scenario.capacity("general_bays") + scenario.capacity("express_bays")
    bay_costs = params.money.bay_per_hour * bays * run.closed_at / 60.0

    def utilisation(stage: str) -> float:
        if run.trace.empty or f"on_{stage}" not in run.trace:
            return math.nan
        on = float(run.trace[f"on_{stage}"].sum())
        return 100.0 * float(run.trace[f"busy_{stage}"].sum()) / on if on else math.nan

    g = params.goodwill
    lost = (
        counts["balked"] * g.lost_if_balked
        + counts["reneged"] * g.lost_if_reneged
        + float(np.minimum(1.0, done["queued"].astype(float) / 60.0 * g.lost_per_hour_waited).sum())
    )
    entered = v[outcome != "balked"]

    return {
        "arrivals": float(arrivals),
        **{k: float(n) for k, n in counts.items()},
        # NaN, not 0, when the centre takes no bookings or nobody is ever off sick
        "booked": float(v["booked"].sum()) if params.bookings.per_day else math.nan,
        "absent": float(sum(run.absent.values())) if params.absences.rate else math.nan,
        "repaired": float(v["repaired"].sum()),
        # Out of the bay, triaged as beyond the centre: the same moment ``repaired``
        # is set for the others. A vehicle still in its bay at closing is neither.
        "unrepairable": float(((~v["repairable"]) & v["stage"].isin(LEFT_THE_BAY)).sum()),
        "completion_rate": rate(counts["completed"]),
        "balk_rate": rate(counts["balked"]),
        "renege_rate": rate(counts["reneged"]),
        "wait_advisor": _mean(v["wait_advisor"].astype(float)),
        "wait_inspection": _mean(v["wait_inspection"].astype(float)),
        "wait_bay": _mean(v["wait_bay"].astype(float)),
        "wait_mechanic": _mean(v["wait_mechanic"].astype(float)),
        "wait_total": _mean(waits.sum(axis=1, min_count=4)),
        "wait_entered": _mean(entered["queued"].astype(float)),
        "time_in_system": _mean(time_in_system),
        "time_in_system_p95": float(time_in_system.quantile(0.95)) if len(done) else math.nan,
        "util_advisor": utilisation("Advisor"),
        "util_inspection": utilisation("Inspection"),
        "util_general": utilisation("General"),
        "util_express": utilisation("Express"),
        "util_mechanic": utilisation("Mechanic"),
        "util_junior": utilisation("Junior"),
        "overtime": run.overtime,
        "revenue": revenue,
        "wages": wages,
        "bay_costs": bay_costs,
        "net_profit": revenue - wages - bay_costs,
        "customers_lost": lost,
        "goodwill": lost * g.lifetime_value,
        "net_value": revenue - wages - bay_costs - lost * g.lifetime_value,
    }
