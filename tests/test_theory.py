"""The engine against queueing theory.

With patience switched off and every downstream stage roomy, the advisor desk
is a textbook queue fed by Poisson arrivals: M/G/1 with one advisor, whose mean
wait is the Pollaczek–Khinchine formula for any service-time distribution, and
M/M/c with several advisors and exponential service, whose mean wait follows
from Erlang's C formula. Both are exact in steady state, so a long simulated
run must land on them, and Little's law must tie the queue the monitor sees to
the waits the vehicles report.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import pytest

from vssim import params as p
from vssim.engine import Scenario, simulate
from vssim.experiment import interval
from vssim.kpis import kpis

DAYS = 20
REPS = 4


@dataclass(frozen=True)
class Exponential:
    """An exponential service time, standing in where the model expects a lognormal."""

    mean: float

    @property
    def std(self) -> float:
        return self.mean

    def draw(self, rng: np.random.Generator) -> float:
        return float(rng.exponential(self.mean))


def _desk(advisors: int, per_hour: float, service: object) -> Scenario:
    """A centre whose only queue worth the name is the advisor desk."""
    d = p.DEFAULT
    calm = p.Personality("Calm", 1.0, p.LogNormal(1e9, 0.0), balk_at=10**9, decay=0.0)
    params = replace(
        d,
        arrivals=p.Arrivals(per_hour=per_hour, rush=()),
        times=replace(d.times, advisor=service, inspection=p.LogNormal(1.0, 0.1)),
        jobs=replace(d.jobs, express_share=0.0, repairable_share=0.0),  # a few minutes a bay
        customers=p.Customers(personalities=(calm,)),
    )
    return Scenario(
        p.Facility(advisors, inspection_bays=4, general_bays=8, express_bays=0),
        horizon=DAYS * 1440.0,
        params=params,
    )


def _erlang_c(servers: int, offered: float) -> float:
    """Probability an arrival waits in M/M/c, with ``offered`` = λ/μ erlangs."""
    top = offered**servers / math.factorial(servers) / (1.0 - offered / servers)
    bottom = sum(offered**k / math.factorial(k) for k in range(servers)) + top
    return top / bottom


def _check(scenario: Scenario, expected_wait: float, per_minute: float) -> None:
    runs = [simulate("des", scenario, seed) for seed in range(REPS)]
    waits = [kpis(r)["wait_advisor"] for r in runs]
    mean, half = interval(waits)
    # within the replication interval, or 5 % for the start-up bias of a run that begins empty
    assert abs(mean - expected_wait) <= max(half, 0.05 * expected_wait), (mean, half, expected_wait)
    for run in runs:  # Little's law: L = λW, from two independent records of the same day
        served = run.visits["wait_advisor"].dropna()
        queue = float(run.trace["q_Advisor"].mean())
        assert queue == pytest.approx(per_minute * served.mean(), rel=0.08)
    assert all(r.visits["outcome"].isin(["completed", "in_system"]).all() for r in runs)


@pytest.mark.slow
def test_one_advisor_matches_pollaczek_khinchine() -> None:
    service = p.LogNormal(5.0, 3.0)
    per_minute = 0.14  # ρ = 0.7
    second_moment = service.std**2 + service.mean**2
    rho = per_minute * service.mean
    expected = per_minute * second_moment / (2.0 * (1.0 - rho))
    _check(_desk(1, per_minute * 60.0, service), expected, per_minute)


@pytest.mark.slow
def test_three_advisors_match_erlang_c() -> None:
    mean, servers, per_minute = 5.0, 3, 0.42  # ρ = 0.7
    offered = per_minute * mean
    expected = _erlang_c(servers, offered) * mean / (servers - offered)
    _check(_desk(servers, per_minute * 60.0, Exponential(mean)), expected, per_minute)


def test_erlang_c_is_right() -> None:
    # M/M/1: P(wait) is the utilisation
    assert _erlang_c(1, 0.7) == pytest.approx(0.7)
    # a textbook value: 2 servers, 1 erlang offered
    assert _erlang_c(2, 1.0) == pytest.approx(1 / 3)


def test_expected_arrivals_is_the_integral_of_the_rate() -> None:
    s = Scenario()
    # 2 h at 1.5×, 2 h at 1×, 1 h at 1.25×, 3 h at 1×, 2 h at 0× of 2.5 an hour
    assert s.expected_arrivals() == pytest.approx(2.5 * (3.0 + 2.0 + 1.25 + 3.0))
    busy = replace(s, demand=1.5, horizon=1440.0 * 2)
    assert busy.expected_arrivals() == pytest.approx(
        1.5 * 2 * 2.5 * (3.0 + 2.0 + 1.25 + 3.0 + 14.0)
    )
    booked = replace(s, params=replace(s.params, bookings=p.Bookings(per_day=8, no_show=0.25)))
    assert booked.expected_arrivals() == pytest.approx(s.expected_arrivals() + 6.0)


@pytest.mark.slow
def test_arrival_counts_average_to_the_expected_count() -> None:
    s = replace(Scenario(), params=replace(p.DEFAULT, bookings=p.Bookings(per_day=6)))
    counts = [len(simulate("des", s, seed).visits) for seed in range(200)]
    mean, half = interval(counts, level=0.999)
    assert abs(mean - s.expected_arrivals()) < half
