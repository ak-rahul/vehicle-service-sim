"""The simulation: reproducibility, conservation, and the queueing it claims to do."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vssim import params as p
from vssim.engine import (
    MAX_HORIZON,
    MODELS,
    NUMERIC_VISIT_COLUMNS,
    OUTCOMES,
    Scenario,
    simulate,
)
from vssim.kpis import kpis

D = p.DEFAULT


@pytest.fixture(scope="module", params=MODELS)
def run(request: pytest.FixtureRequest):  # type: ignore[no-untyped-def]
    return simulate(request.param, Scenario(), seed=11)


def test_same_seed_same_day() -> None:
    a, b = simulate("hybrid", seed=5), simulate("hybrid", seed=5)
    pd.testing.assert_frame_equal(a.visits, b.visits)
    pd.testing.assert_frame_equal(a.trace, b.trace)


def test_different_seeds_differ() -> None:
    assert not simulate("des", seed=1).visits.equals(simulate("des", seed=2).visits)


def test_both_models_see_the_same_arrivals_and_jobs() -> None:
    des, hyb = simulate("des", seed=9).visits, simulate("hybrid", seed=9).visits
    cols = ["vehicle", "arrived", "personality", "express", "repairable", "patience"]
    pd.testing.assert_frame_equal(des[cols], hyb[cols])


def test_every_arrival_has_exactly_one_outcome(run) -> None:  # type: ignore[no-untyped-def]
    v = run.visits
    assert set(v["outcome"]) <= set(OUTCOMES)
    assert v["vehicle"].is_unique
    k = kpis(run)
    assert k["completed"] + k["balked"] + k["reneged"] + k["in_system"] == k["arrivals"]


def test_timelines_are_consistent(run) -> None:  # type: ignore[no-untyped-def]
    v = run.visits
    left = v[v["outcome"] != "in_system"]
    assert (left["left"] >= left["arrived"]).all()
    assert (left["left"] <= run.horizon).all()
    assert v.loc[v["outcome"] == "in_system", "left"].isna().all()
    balked = v[v["outcome"] == "balked"]
    assert (balked["left"] == balked["arrived"]).all()
    done = v[v["outcome"] == "completed"]
    assert done[["wait_advisor", "wait_inspection", "wait_bay"]].notna().all().all()
    assert (done[["wait_advisor", "wait_inspection", "wait_bay"]] >= 0).all().all()
    reneged = v[v["outcome"] == "reneged"]
    assert reneged["gave_up_after"].notna().all()
    assert reneged["stage"].isin(["Advisor", "Inspection", "General", "Express"]).all()


def test_revenue_only_for_finished_repairs(run) -> None:  # type: ignore[no-untyped-def]
    v = run.visits
    assert (v.loc[~v["repaired"], "revenue"] == 0).all()
    assert (v.loc[v["repaired"], "revenue"] > 0).all()


def test_capacity_is_never_exceeded(run) -> None:  # type: ignore[no-untyped-def]
    f = run.facility
    caps = {
        "Advisor": f.advisors,
        "Inspection": f.inspection_bays,
        "General": f.general_bays,
        "Express": f.express_bays,
    }
    for stage, cap in caps.items():
        assert run.trace[f"busy_{stage}"].max() <= cap
        assert (run.trace[f"q_{stage}"] >= 0).all()


def test_des_customers_give_up_exactly_when_patience_runs_out() -> None:
    v = simulate("des", seed=3).visits
    r = v[v["outcome"] == "reneged"]
    assert len(r) > 0
    expected = np.maximum(r["patience"], D.customers.patience_floor)
    np.testing.assert_allclose(r["gave_up_after"], expected, rtol=1e-9)


def test_hybrid_customers_are_never_more_patient_than_des_ones() -> None:
    v = simulate("hybrid", seed=3).visits
    r = v[v["outcome"] == "reneged"]
    assert len(r) > 0
    assert (
        r["gave_up_after"] <= np.maximum(r["patience"], D.customers.patience_floor) + 1e-9
    ).all()
    assert (r["mood_end"] <= r["mood_start"]).all()


def test_no_express_bays_routes_small_jobs_to_general_bays() -> None:
    run = simulate("hybrid", Scenario(facility=p.Facility(express_bays=0)), seed=4)
    v = run.visits
    assert v["express"].any()
    assert set(v["bay"].dropna()) == {"General"}
    assert run.trace["busy_Express"].eq(0).all()
    assert np.isnan(kpis(run)["util_express"])


def test_overtime_empties_the_building_and_pays_for_it() -> None:
    normal = simulate("des", Scenario(), seed=2)
    late = simulate("des", Scenario(overtime=True), seed=2)
    assert (late.visits["outcome"] != "in_system").all()
    assert late.closed_at >= late.horizon
    assert kpis(late)["overtime"] == pytest.approx(late.closed_at - late.horizon)
    assert kpis(late)["wages"] > kpis(normal)["wages"]
    # Arrivals stop at closing either way.
    assert late.visits["arrived"].max() < late.horizon
    assert len(late.visits) == len(normal.visits)


def test_overtime_on_an_empty_building_closes_on_time() -> None:
    quiet = Scenario(facility=p.Facility(5, 5, 30, 5), horizon=60, demand=0.05, overtime=True)
    run = simulate("des", quiet, seed=0)
    assert run.closed_at >= 60


def test_arrivals_follow_the_rate_profile() -> None:
    """Mean arrivals over many days ≈ ∫λ(t)dt, within sampling error."""
    horizon = 600
    expected = sum(D.arrivals.rate(t + 0.5) for t in range(horizon))
    counts = [len(simulate("des", Scenario(horizon=horizon), seed=s).visits) for s in range(60)]
    assert np.mean(counts) == pytest.approx(expected, rel=0.05)


def test_demand_scales_arrivals() -> None:
    def mean_arrivals(demand: float) -> float:
        return float(
            np.mean(
                [len(simulate("des", Scenario(demand=demand), seed=s).visits) for s in range(20)]
            )
        )

    assert mean_arrivals(2.0) / mean_arrivals(1.0) == pytest.approx(2.0, rel=0.1)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"model": "abm"}, ValueError),
        ({"seed": -1}, ValueError),
        ({"seed": 1.5}, ValueError),
        ({"seed": True}, ValueError),
        ({"seed": "2"}, ValueError),
    ],
)
def test_rejects_bad_arguments(kwargs: dict[str, object], error: type[Exception]) -> None:
    with pytest.raises(error):
        simulate(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("kwargs", [{"horizon": 0}, {"demand": 0}, {"demand": -1}])
def test_scenario_validation(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        Scenario(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        # Finite, but a day that would never finish: refused up front, not left to hang.
        ({"demand": 1e308, "horizon": 0.6}, "arrive"),
        ({"demand": 1e5}, "arrive"),
        ({"params": p.Params(arrivals=p.Arrivals(per_hour=1e300))}, "arrive"),
        # A brief, enormous rush is proposed at its rate all day: that is the work to bound.
        ({"params": p.Params(arrivals=p.Arrivals(rush=((0.0, 1e-6, 1e9),)))}, "arrive"),
        ({"horizon": MAX_HORIZON + 1.0}, "horizon"),
        ({"horizon": 1e300}, "horizon"),
    ],
)
def test_scenario_refuses_a_day_too_big_to_simulate(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Scenario(**kwargs)  # type: ignore[arg-type]


def test_bookings_are_bounded() -> None:
    with pytest.raises(ValueError, match="per_day"):
        p.Bookings(per_day=10**9)


def test_the_largest_allowed_day_is_accepted() -> None:
    Scenario(horizon=MAX_HORIZON, demand=1.0)


def test_numeric_visit_columns_are_floats(run) -> None:  # type: ignore[no-untyped-def]
    # Missing values are NaN, not None, so describe() and numpy see every column.
    for column in NUMERIC_VISIT_COLUMNS:
        assert run.visits[column].dtype == float, column
    assert set(NUMERIC_VISIT_COLUMNS) <= set(run.visits.describe().columns)


def test_bay_is_chosen_when_the_vehicle_reaches_the_bays() -> None:
    # The only express bay is staffed for the first quarter hour. Vehicles that
    # reach the bays after that must use a general bay, not wait for an express
    # bay nobody will ever staff again.
    scenario = Scenario(
        facility=p.Facility(express_bays=0),
        demand=4.0,
        shifts=(p.Shift("express_bays", 0, 0.25, 1),),
    )
    early_express = 0
    for seed in range(8):
        v = simulate("des", scenario, seed=seed).visits
        early_express += int((v["express"] & (v["arrived"] < 15)).sum())
        stuck = (v["stage"] == "Express") & v["outcome"].isin(["reneged", "in_system"])
        assert not stuck.any(), v[stuck]
    assert early_express > 0  # the test exercised the case it is about


def test_a_wait_granted_as_patience_runs_out_is_served_not_leaked() -> None:
    import simpy

    from vssim.engine import Visit, _queue

    class OnTheDot:
        mood = None

        def priority(self) -> int:
            return 1

        def gives_up_after(self) -> float:
            return 5.0

        def waited(self, minutes: float) -> None:
            pass

    env = simpy.Environment()
    bay = simpy.PriorityResource(env, capacity=1)
    outcome: list[object] = []

    def holder():  # type: ignore[no-untyped-def]
        with bay.request(priority=1) as req:
            yield req
            yield env.timeout(5.5)  # frees the bay the instant the customer gives up

    def customer():  # type: ignore[no-untyped-def]
        yield env.timeout(0.5)  # joins after the holder, so the release is processed first
        visit = Visit(1, 0.5, "x", False, True, 5.0, None)
        request, _ = yield from _queue(env, bay, OnTheDot(), visit)  # type: ignore[arg-type]
        outcome.append(request)
        if request is not None:
            bay.release(request)

    env.process(holder())
    env.process(customer())
    env.run()
    assert outcome and outcome[0] is not None
    assert bay.count == 0  # nothing left holding the bay


def test_personality_shares_need_not_sum_to_one_exactly() -> None:
    from dataclasses import replace

    from vssim.customers import Job

    third = 0.3333333  # sums to 0.9999999: accepted by Customers, refused by numpy
    people = tuple(replace(q, share=third) for q in D.customers.personalities)
    params = replace(D, customers=replace(D.customers, personalities=people))
    Job.draw(1, 0, params)


def test_overtime_stops_when_the_work_can_never_finish() -> None:
    """With the only mechanic off sick, cars in the bays wait for ever. Overtime
    used to wait for them too, sampling the queues every minute until memory ran
    out, then for the 24 h backstop, paying everyone else to stand around."""
    from dataclasses import replace

    facility = p.Facility(
        advisors=3, inspection_bays=3, general_bays=4, express_bays=1, mechanics=1, juniors=0
    )
    scenario = Scenario(facility, overtime=True, params=replace(D, absences=p.Absences(0.5)))
    run = simulate("hybrid", scenario, seed=2)
    assert run.absent.get("mechanics") == 1
    stuck = run.visits[run.visits["outcome"] == "in_system"]
    assert len(stuck) > 0
    assert run.overtime < 3 * 60  # the last queue gives up, then the day is over
    last = max(run.events["time"].max(), scenario.horizon)
    assert run.closed_at - last <= 1.0  # within a snapshot of the last thing that could happen
    assert set(run.events.groupby("vehicle")["state"].last()[stuck["vehicle"]]) <= {"wait"}


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_overtime_that_can_finish_is_unchanged(seed: int) -> None:
    """Detecting a stuck day must not cut short one where work is still going on."""
    scenario = Scenario(overtime=True, demand=1.5)
    run = simulate("hybrid", scenario, seed=seed)
    assert (run.visits["outcome"] != "in_system").all()
    assert run.closed_at == pytest.approx(run.events["time"].max())


def test_a_numpy_seed_is_the_same_day_as_a_python_one() -> None:
    a = simulate("des", Scenario(horizon=120.0), seed=np.int64(7))  # type: ignore[arg-type]
    b = simulate("des", Scenario(horizon=120.0), seed=7)
    assert a.seed == 7 and isinstance(a.seed, int)
    pd.testing.assert_frame_equal(a.visits, b.visits)
