"""Properties that hold for every centre, checked on centres Hypothesis makes up.

Each example is a whole random scenario (facility, rotas, bookings, parts,
absences, demand) run in both models. The checks are bookkeeping that must
never fail: every arrival is accounted for exactly once, time runs forwards,
nobody is served by staff who are not there, a seed always gives the same day,
and both models see the same vehicles.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from vssim import config as cfg
from vssim import params as p
from vssim.customers import renege_time
from vssim.engine import OUTCOMES, OVERTIME_LIMIT, STAGES, Scenario, simulate
from vssim.experiment import holm
from vssim.kpis import LEFT_THE_BAY, kpis

SETTINGS = settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@st.composite
def scenarios(draw: st.DrawFn) -> Scenario:
    pooled = draw(st.booleans())
    mechanics = draw(st.integers(1, 6)) if pooled else None
    facility = p.Facility(
        advisors=draw(st.integers(1, 3)),
        inspection_bays=draw(st.integers(1, 3)),
        general_bays=draw(st.integers(1, 6)),
        express_bays=draw(st.integers(0, 2)),
        mechanics=mechanics,
        juniors=draw(st.integers(0, 2)) if pooled else 0,
    )
    hours = draw(st.integers(1, 8))
    resources = [r for r in p.RESOURCES if pooled or r not in ("mechanics", "juniors")]
    shifts = []
    for resource in draw(st.lists(st.sampled_from(resources), max_size=3, unique=True)):
        start = draw(st.integers(0, hours - 1))
        end = draw(st.integers(start + 1, hours + 1))
        shifts.append(p.Shift(resource, float(start), float(end), draw(st.integers(0, 3))))
    d = p.DEFAULT
    params = replace(
        d,
        jobs=replace(d.jobs, parts_wait_share=draw(st.sampled_from([0.0, 0.3, 1.0]))),
        bookings=p.Bookings(
            per_day=draw(st.integers(0, 8)),
            last=float(hours),
            first_in_line=draw(st.booleans()),
        ),
        absences=p.Absences(draw(st.sampled_from([0.0, 0.2, 0.6]))),
    )
    return Scenario(
        facility,
        horizon=hours * 60.0,
        demand=draw(st.sampled_from([0.5, 1.0, 2.0, 4.0])),
        overtime=draw(st.booleans()),
        shifts=tuple(shifts),
        params=params,
    )


@SETTINGS
@given(scenarios(), st.integers(0, 10_000))
def test_every_day_balances_its_books(scenario: Scenario, seed: int) -> None:
    runs = [simulate(m, scenario, seed) for m in ("des", "hybrid")]
    for run in runs:
        v, k = run.visits, kpis(run)
        assert v["outcome"].isin(OUTCOMES).all()
        assert sum(k[o] for o in OUTCOMES) == k["arrivals"] == len(v)
        assert v["vehicle"].tolist() == list(range(1, len(v) + 1))
        assert (v["arrived"].diff().dropna() >= 0).all()
        gone = v[v["outcome"] != "in_system"]
        assert (gone["left"] >= gone["arrived"] - 1e-9).all()
        assert v.loc[v["outcome"] == "in_system", "left"].isna().all()
        if scenario.overtime and k["in_system"] and run.overtime < OVERTIME_LIMIT:
            # Overtime ended early with vehicles inside: only because each waits for
            # staff who are not there (off sick), so nothing more could happen.
            last = run.trace.iloc[-1]
            for _, visit in v[v["outcome"] == "in_system"].iterrows():
                stages = [visit["stage"]]
                if visit["stage"] == "Mechanic" and visit["express"] and "on_Junior" in last:
                    stages.append("Junior")  # an express job would take a junior too
                assert all(last[f"on_{s}"] == 0 for s in stages), visit.to_dict()
        stage_waits = v[["wait_advisor", "wait_inspection", "wait_bay", "wait_mechanic"]].astype(
            float
        )
        assert (stage_waits.fillna(0.0) >= 0).all().all()
        assert (v["queued"] + 1e-9 >= stage_waits.fillna(0.0).sum(axis=1)).all()
        assert not v.loc[v["booked"] & (v["outcome"] == "balked")].shape[0]
        # every vehicle out of its bay was either repaired or turned away, and no other
        out_of_bay = int(v["stage"].isin(LEFT_THE_BAY).sum())
        assert k["repaired"] + k["unrepairable"] == out_of_bay
        assert k["completed"] <= out_of_bay
        assert (v.loc[v["parts_delay"] > 0, "repairable"]).all()
        juniors = v[v["crew"] == "Junior"]
        assert juniors["express"].all()
        for stage in STAGES:
            busy, on = run.trace[f"busy_{stage}"], run.trace[f"on_{stage}"]
            assert (busy >= 0).all() and (busy <= on).all()  # nobody works who is not there
        assert k["wages"] >= 0
        # the replay's log tells the same story as the visits
        events = run.events
        assert (events.groupby("vehicle")["time"].diff().dropna() >= 0).all()
        first = events.groupby("vehicle")["state"].first()
        assert (first == "arrive").all() and len(first) == len(v)
        last = events.groupby("vehicle")["state"].last().reindex(v["vehicle"]).to_numpy()
        ends = {"completed": "done", "balked": "balk", "reneged": "renege"}
        for outcome, state in zip(v["outcome"], last, strict=True):
            assert state == ends.get(outcome, state) and (outcome in ends) == (
                state in ends.values()
            )
    des, hyb = runs
    # common random numbers: the same vehicles turn up in both models
    assert des.visits["arrived"].tolist() == hyb.visits["arrived"].tolist()
    assert des.visits["personality"].tolist() == hyb.visits["personality"].tolist()
    assert des.absent == hyb.absent


@settings(max_examples=15, deadline=None)
@given(scenarios(), st.integers(0, 10_000), st.sampled_from(["des", "hybrid"]))
def test_a_seed_is_always_the_same_day(scenario: Scenario, seed: int, model: str) -> None:
    first = simulate(model, scenario, seed)  # type: ignore[arg-type]
    again = simulate(model, scenario, seed)  # type: ignore[arg-type]
    pd.testing.assert_frame_equal(first.visits, again.visits)
    pd.testing.assert_frame_equal(first.trace, again.trace)


@SETTINGS
@given(scenarios())
def test_every_centre_survives_a_round_trip_through_a_file(scenario: Scenario) -> None:
    assert cfg.loads(cfg.dumps(scenario)) == scenario


@settings(max_examples=200, deadline=None)
@given(
    st.floats(0.1, 1e4),
    st.floats(0.01, 1.0),
    st.floats(0.0, 1.0),
)
def test_renege_time_solves_its_equation(patience: float, mood: float, decay: float) -> None:
    t = renege_time(patience, mood, decay)
    assert 0 <= t <= patience * mood * (1 + 1e-12)
    assert t == pytest.approx(patience * mood * np.exp(-decay * t), rel=1e-9, abs=1e-9)


@settings(max_examples=200, deadline=None)
@given(st.lists(st.floats(0.0, 1.0), min_size=1, max_size=30), st.sampled_from([0.01, 0.05]))
def test_holm_rejects_a_prefix_and_never_less_than_bonferroni(
    values: list[float], alpha: float
) -> None:
    reject = holm(values, alpha)
    ranked = [reject[i] for i in sorted(range(len(values)), key=lambda i: values[i])]
    assert ranked == sorted(ranked, reverse=True)  # all the rejections come first
    bonferroni = [v <= alpha / len(values) for v in values]
    assert all(r or not b for r, b in zip(reject, bonferroni, strict=True))
