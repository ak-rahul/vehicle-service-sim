"""The replay: the engine's log of every move, and the page that animates it."""

from __future__ import annotations

import json
import re
from dataclasses import replace

import pytest

from vssim import params as p
from vssim.engine import Scenario, simulate
from vssim.replay import html, payload

D = p.DEFAULT
BUSY = Scenario(
    p.Facility(mechanics=3, juniors=1),
    demand=2.0,
    params=replace(D, jobs=replace(D.jobs, parts_wait_share=0.5), bookings=p.Bookings(per_day=4)),
)


@pytest.fixture(scope="module")
def runs():  # type: ignore[no-untyped-def]
    return [simulate(m, BUSY, seed=8) for m in ("des", "hybrid")]


def test_every_move_is_a_known_state(runs) -> None:  # type: ignore[no-untyped-def]
    known = re.compile(
        r"arrive|balk|renege|pay|done|wait|work|parts|[qs]:(Advisor|Inspection|General|Express)$"
    )
    for run in runs:
        assert run.events["state"].map(lambda s: bool(known.fullmatch(s))).all()


def test_a_served_stage_follows_its_queue(runs) -> None:  # type: ignore[no-untyped-def]
    for run in runs:
        for _, moves in run.events.groupby("vehicle"):
            states = moves["state"].tolist()
            for i, state in enumerate(states):
                if state.startswith("s:"):
                    assert states[i - 1] == "q:" + state[2:]


def test_moods_only_in_the_hybrid(runs) -> None:  # type: ignore[no-untyped-def]
    des, hyb = runs
    assert des.events["mood"].isna().all()
    assert hyb.events["mood"].between(0, 1).all()
    # mood never rises within a visit
    for _, moves in hyb.events.groupby("vehicle"):
        assert (moves["mood"].diff().dropna() <= 1e-12).all()


def test_busy_day_uses_every_kind_of_move(runs) -> None:  # type: ignore[no-untyped-def]
    seen = set(runs[1].events["state"])
    assert {"wait", "work", "parts", "renege", "done", "pay"} <= seen


def test_logging_draws_nothing_random() -> None:
    a, b = simulate("hybrid", BUSY, 3), simulate("hybrid", BUSY, 3)
    assert a.events.equals(b.events)


def test_payload_carries_both_lanes(runs) -> None:  # type: ignore[no-untyped-def]
    data = payload(runs)
    assert [lane["name"] for lane in data["lanes"]] == ["DES", "Hybrid"]
    assert data["capacity"]["Mechanic"] == 3 and data["capacity"]["Junior"] == 1
    for lane, run in zip(data["lanes"], runs, strict=True):
        assert len(lane["cars"]) == len(run.visits)
        assert sum(len(c["ev"]) for c in lane["cars"]) == len(run.events)
        assert len(lane["onDuty"]["General"]) == len(run.trace)
    json.dumps(data, allow_nan=False)


def test_page_embeds_the_data(runs) -> None:  # type: ignore[no-untyped-def]
    page = html(runs)
    assert "__PAYLOAD__" not in page and "</script>" in page
    data = re.search(r"const D = (\{.*?\});\n", page, re.S)
    assert data and json.loads(data.group(1).replace("<\\/", "</"))["seed"] == 8


def test_nothing_to_replay() -> None:
    with pytest.raises(ValueError, match="nothing"):
        payload([])


def test_charts_handle_juniors(runs) -> None:  # type: ignore[no-untyped-def]
    """Juniors used to crash the dashboard's queue chart (no panel title for them)."""
    from vssim import charts
    from vssim.experiment import compare

    titles = [a.text for a in charts.queues(runs).layout.annotations]
    assert not any("junior" in t for t in titles)  # their queue is counted with the mechanics
    table = compare(BUSY, reps=2, seed=8)
    names = {name for trace in charts.utilisation(table).data for name in trace.y}
    assert "Juniors" in names


def test_names_from_a_centre_file_are_escaped_in_the_tooltip() -> None:
    page = html([simulate(m, Scenario(), seed=1) for m in ("des", "hybrid")])
    assert "${esc(hit.car.kind)}" in page
