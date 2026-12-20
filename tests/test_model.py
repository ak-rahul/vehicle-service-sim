"""The building blocks: parameters, distributions, customers."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vssim import params as p
from vssim.customers import Job, MoodyCustomer, PlainCustomer, renege_time


class TestFacility:
    def test_defaults_and_staff(self) -> None:
        f = p.Facility()
        assert f.staff == f.advisors + f.inspection_bays + f.general_bays + f.express_bays

    def test_express_may_be_zero(self) -> None:
        assert p.Facility(express_bays=0).express_bays == 0

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"advisors": 0},
            {"inspection_bays": 0},
            {"general_bays": -1},
            {"express_bays": -1},
            {"advisors": 1.5},
            {"general_bays": True},
        ],
    )
    def test_rejects_impossible_counts(self, kwargs: dict[str, object]) -> None:
        with pytest.raises(ValueError):
            p.Facility(**kwargs)  # type: ignore[arg-type]

    def test_wage_bill_scales_with_hours(self) -> None:
        f = p.Facility(1, 1, 1, 0)
        hourly = p.WAGE_ADVISOR + p.WAGE_INSPECTOR + p.WAGE_MECHANIC
        assert p.wage_bill(f, 120) == pytest.approx(2 * hourly)


class TestLogNormal:
    @pytest.mark.parametrize("dist", [p.ADVISOR, p.INSPECTION, p.REPAIR_GENERAL, p.REPAIR_EXPRESS])
    def test_draws_match_the_stated_mean_and_spread(self, dist: p.LogNormal) -> None:
        rng = np.random.default_rng(0)
        x = np.array([dist.draw(rng) for _ in range(40_000)])
        assert x.mean() == pytest.approx(dist.mean, rel=0.02)
        assert x.std() == pytest.approx(dist.std, rel=0.05)
        assert (x > 0).all()

    def test_rejects_bad_parameters(self) -> None:
        with pytest.raises(ValueError):
            p.LogNormal(0, 1)


class TestArrivalRate:
    def test_peak_bounds_the_rate_everywhere(self) -> None:
        rates = [p.arrival_rate(t) for t in np.arange(0, 2880, 0.5)]
        assert max(rates) == pytest.approx(p.LAMBDA_MAX)
        assert min(rates) == pytest.approx(p.LAMBDA_BASE)

    def test_rush_hours_and_daily_repeat(self) -> None:
        assert p.arrival_rate(60) == pytest.approx(3 * p.LAMBDA_BASE)
        assert p.arrival_rate(150) == pytest.approx(1.5 * p.LAMBDA_BASE)
        assert p.arrival_rate(200) == pytest.approx(p.LAMBDA_BASE)
        assert p.arrival_rate(60 + 1440) == p.arrival_rate(60)


class TestJob:
    def test_same_vehicle_same_job(self) -> None:
        assert Job.draw(7, seed=1) == Job.draw(7, seed=1)

    def test_vehicles_and_seeds_differ(self) -> None:
        assert Job.draw(7, seed=1) != Job.draw(8, seed=1)
        assert Job.draw(7, seed=1) != Job.draw(7, seed=2)

    def test_mix_matches_parameters(self) -> None:
        jobs = [Job.draw(v, seed=3) for v in range(1, 6001)]
        express = np.mean([j.express for j in jobs])
        repairable = np.mean([j.repairable for j in jobs])
        assert express == pytest.approx(p.P_EXPRESS, abs=0.02)
        assert repairable == pytest.approx(p.P_REPAIRABLE, abs=0.01)
        for personality in p.PERSONALITIES:
            share = np.mean([j.personality.name == personality.name for j in jobs])
            assert share == pytest.approx(personality.share, abs=0.02)
        assert all(p.EMOTION_FLOOR <= j.mood <= 1.0 for j in jobs)

    def test_unrepairable_jobs_only_pay_for_triage_and_earn_nothing(self) -> None:
        job = next(j for v in range(1, 500) if not (j := Job.draw(v, seed=0)).repairable)
        assert job.bay_time == pytest.approx(job.drive + job.clarify)
        assert job.price == 0.0

    def test_pricing(self) -> None:
        jobs = [Job.draw(v, seed=0) for v in range(1, 300)]
        express = next(j for j in jobs if j.express and j.repairable)
        general = next(j for j in jobs if not j.express and j.repairable)
        assert express.price == p.PRICE_EXPRESS
        assert general.price == pytest.approx(
            p.PRICE_GENERAL_BASE + p.PRICE_GENERAL_HOURLY * general.bay_time / 60
        )


class TestRenegeTime:
    @pytest.mark.parametrize(
        ("patience", "mood", "decay"),
        [(90, 0.8, 0.005), (67.5, 0.6, 0.01), (30, 0.9, 0.02), (300, 1.0, 0.05), (5, 0.1, 0.02)],
    )
    def test_solves_the_patience_equation(self, patience: float, mood: float, decay: float) -> None:
        t = renege_time(patience, mood, decay)
        assert t == pytest.approx(patience * mood * math.exp(-decay * t), rel=1e-9)
        assert 0 < t <= patience * mood

    def test_no_decay_means_fixed_patience(self) -> None:
        assert renege_time(40, 0.5, 0.0) == 20


class TestCustomers:
    def _job(self, name: str, mood: float = 0.8, patience: float = 60.0) -> Job:
        base = Job.draw(1, seed=0)
        personality = next(x for x in p.PERSONALITIES if x.name == name)
        return Job(
            **{
                **{f: getattr(base, f) for f in Job.__dataclass_fields__},
                "personality": personality,
                "mood": mood,
                "patience": patience,
            }
        )

    def test_plain_customer_is_static(self) -> None:
        c = PlainCustomer(self._job("Steady", patience=50))
        assert c.mood is None
        assert c.gives_up_after() == 50
        c.waited(1000)
        assert c.gives_up_after() == 50
        assert c.priority() == 1
        assert not c.balks(5) and c.balks(6)

    def test_patience_floor(self) -> None:
        assert PlainCustomer(self._job("Steady", patience=0.5)).gives_up_after() == p.PATIENCE_FLOOR
        assert (
            MoodyCustomer(self._job("Aggressive", mood=0.1, patience=1)).gives_up_after()
            == p.PATIENCE_FLOOR
        )

    def test_mood_decays_exactly_once_per_wait(self) -> None:
        c = MoodyCustomer(self._job("Steady", mood=0.8))
        c.waited(10)
        c.waited(10)
        assert c.mood == pytest.approx(0.8 * math.exp(-0.01 * 20))

    def test_waiting_shortens_patience_at_the_next_queue(self) -> None:
        c = MoodyCustomer(self._job("Steady", mood=0.8))
        first = c.gives_up_after()
        c.waited(30)
        assert c.gives_up_after() < first

    def test_upset_customers_balk_sooner(self) -> None:
        calm = MoodyCustomer(self._job("Steady", mood=0.9))
        upset = MoodyCustomer(self._job("Steady", mood=0.4))
        assert not calm.balks(5)
        assert upset.balks(int(6 * p.UPSET_BALK_FACTOR))

    def test_only_furious_aggressive_customers_jump_the_queue(self) -> None:
        assert MoodyCustomer(self._job("Aggressive", mood=0.3)).priority() == 0
        assert MoodyCustomer(self._job("Aggressive", mood=0.5)).priority() == 1
        assert MoodyCustomer(self._job("Steady", mood=0.1)).priority() == 1
