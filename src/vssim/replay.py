"""An animated replay of one day, both models at once, for the dashboard.

:func:`payload` turns two runs into a small JSON-able dict: every vehicle's
moves (from :attr:`~vssim.engine.Run.events`) and the staff on duty minute by
minute. :func:`html` wraps it in a self-contained page whose canvas player
(``replay.html`` beside this file) animates it in the browser, so playing,
pausing and scrubbing never rerun the simulation.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from importlib import resources
from typing import Any

from vssim.charts import FONT, INK, INK_2, MODEL_COLOURS, SURFACE
from vssim.engine import STAGES, Run

STATIONS = ("Advisor", "Inspection", "General", "Express", "Mechanic", "Junior")
"""Resources the player draws or counts; the same names as the engine's stages."""


def _number(value: Any, places: int = 2) -> float | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return round(float(value), places)


def _lane(run: Run) -> dict[str, Any]:
    events = run.events
    visits = run.visits.set_index("vehicle")
    cars = []
    for vehicle, moves in events.groupby("vehicle", sort=True):
        visit = visits.loc[vehicle]
        cars.append(
            {
                "id": int(vehicle),  # type: ignore[arg-type]
                "kind": str(visit["personality"]),
                "booked": bool(visit["booked"]),
                "express": bool(visit["express"]),
                "revenue": _number(visit["revenue"]) or 0.0,
                "ev": [
                    [_number(t), str(state), _number(mood, 3)]
                    for t, state, mood in zip(
                        moves["time"], moves["state"], moves["mood"], strict=True
                    )
                ],
            }
        )
    trace = run.trace
    on_duty = {s: trace[f"on_{s}"].astype(int).tolist() for s in STAGES if f"on_{s}" in trace}
    busy = {s: trace[f"busy_{s}"].astype(int).tolist() for s in ("Mechanic", "Junior")}
    return {
        "name": run.name,
        "moody": run.model == "hybrid",
        "colour": MODEL_COLOURS[run.name],
        "closed": _number(run.closed_at),
        "cars": cars,
        "onDuty": on_duty,
        "busy": busy,
        "absent": run.absent,
    }


def payload(runs: Sequence[Run]) -> dict[str, Any]:
    """Everything the player needs to replay ``runs`` (the same day in each model)."""
    if not runs:
        raise ValueError("nothing to replay")
    scenario = runs[0].scenario
    return {
        "horizon": scenario.horizon,
        "end": max(r.closed_at for r in runs),
        "seed": runs[0].seed,
        "capacity": {
            "Advisor": scenario.capacity("advisors"),
            "Inspection": scenario.capacity("inspection_bays"),
            "General": scenario.capacity("general_bays"),
            "Express": scenario.capacity("express_bays"),
            # the largest of the day, as for the bays: a shift can add juniors to a centre with none
            "Mechanic": scenario.capacity("mechanics"),
            "Junior": scenario.capacity("juniors"),
        },
        "lanes": [_lane(r) for r in runs],
        "style": {
            "surface": SURFACE,
            "ink": INK,
            "ink2": INK_2,
            "font": FONT,
        },
    }


def html(runs: Sequence[Run]) -> str:
    """A self-contained page that replays ``runs``."""
    page = resources.files("vssim").joinpath("replay.html").read_text(encoding="utf-8")
    data = json.dumps(payload(runs), separators=(",", ":"), allow_nan=False)
    return page.replace("__PAYLOAD__", data.replace("</", "<\\/"))
