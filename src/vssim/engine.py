"""The service centre itself: resources, the route a vehicle takes, and the clock.

One engine runs both models. They share arrivals, jobs and routing; they differ
only in the :class:`~vssim.customers.Customer` policy plugged in. A vehicle:

1. arrives and looks at the queue for repair bays; if it is too long, it *balks*;
2. queues for a **service advisor**, then is booked in;
3. queues for an **inspection bay**, then is inspected;
4. queues for a **repair bay** (express if the job is small and the centre has
   one, general otherwise), is driven in, triaged and, if the work can be done,
   repaired and checked;
5. settles the paperwork and leaves.

At each of the three queues the customer may run out of patience and *renege*.

The doors close at the horizon. By default the day simply stops there and
whatever is still inside is reported as ``in_system``. With ``overtime=True``
the staff stay until the last vehicle inside has left, and are paid for it.
"""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal

import pandas as pd
import simpy
from simpy.resources.resource import PriorityRequest

from vssim import params as p
from vssim.customers import Customer, Job, MoodyCustomer, PlainCustomer, arrival_stream

Model = Literal["des", "hybrid"]
MODELS: tuple[Model, ...] = ("des", "hybrid")
MODEL_NAMES: dict[Model, str] = {"des": "DES", "hybrid": "Hybrid"}

Outcome = Literal["completed", "balked", "reneged", "in_system"]
OUTCOMES: tuple[Outcome, ...] = ("completed", "balked", "reneged", "in_system")

STAGES: tuple[str, ...] = ("Advisor", "Inspection", "General", "Express")
"""The four queues, in the order a vehicle meets them."""

SAMPLE_EVERY = 1.0
"""Minutes between snapshots of the queues and the busy resources."""

Process = Generator[simpy.Event, Any, None]


@dataclass(frozen=True, slots=True)
class Scenario:
    """Everything about a day except its seed."""

    facility: p.Facility = field(default_factory=p.Facility)
    horizon: float = p.HORIZON
    """Minutes the doors are open."""
    demand: float = 1.0
    """Multiplies the arrival rate at every hour: 1.2 is a day 20 % busier than usual."""
    overtime: bool = False
    """Keep working after closing until everyone inside has left."""

    def __post_init__(self) -> None:
        if not isinstance(self.facility, p.Facility):
            raise TypeError("facility must be a Facility")
        if not self.horizon > 0:
            raise ValueError(f"horizon must be positive, got {self.horizon!r}")
        if not self.demand > 0:
            raise ValueError(f"demand must be positive, got {self.demand!r}")

    def with_facility(self, facility: p.Facility) -> Scenario:
        return replace(self, facility=facility)


class Centre:
    """The physical resources, each a priority queue, and a head-count of vehicles inside."""

    def __init__(self, env: simpy.Environment, facility: p.Facility) -> None:
        self.env = env
        self.resources: dict[str, simpy.PriorityResource] = {
            "Advisor": simpy.PriorityResource(env, capacity=facility.advisors),
            "Inspection": simpy.PriorityResource(env, capacity=facility.inspection_bays),
            "General": simpy.PriorityResource(env, capacity=facility.general_bays),
        }
        if facility.express_bays:
            self.resources["Express"] = simpy.PriorityResource(env, capacity=facility.express_bays)
        self.inside = 0
        self.doors_closed = False
        self.empty = env.event()
        """Fires once the doors are closed and the last vehicle has left."""

    def bay_for(self, job: Job) -> str:
        """Express jobs go to an express bay when there is one, otherwise to a general bay."""
        return "Express" if job.express and "Express" in self.resources else "General"

    def bay_queue(self) -> int:
        """Vehicles visibly waiting for a bay: what an arriving customer sees from the lot."""
        return sum(
            len(self.resources[s].queue) for s in ("General", "Express") if s in self.resources
        )

    def enter(self) -> None:
        self.inside += 1

    def exit(self) -> None:
        self.inside -= 1
        self._check_empty()

    def close(self) -> None:
        self.doors_closed = True
        self._check_empty()

    def _check_empty(self) -> None:
        if self.doors_closed and self.inside == 0 and not self.empty.triggered:
            self.empty.succeed()


@dataclass(slots=True)
class Visit:
    """What happened to one vehicle. One row of a run's ``visits``."""

    vehicle: int
    arrived: float
    personality: str
    express: bool
    repairable: bool
    patience: float
    mood_start: float | None
    outcome: Outcome = "in_system"
    stage: str = "Entry"
    """Where the vehicle is, or where it was when it left."""
    left: float | None = None
    """When it left: departure, renege or (for a balk) arrival. None if still inside."""
    wait_advisor: float | None = None
    wait_inspection: float | None = None
    wait_bay: float | None = None
    """Minutes queued at each stage the vehicle was served at."""
    gave_up_after: float | None = None
    """For a renege: minutes queued at ``stage`` before giving up."""
    bay: str | None = None
    repaired: bool = False
    revenue: float = 0.0
    mood_end: float | None = None


@dataclass(frozen=True, slots=True)
class Run:
    """One simulated day: what happened, and the settings that made it happen."""

    model: Model
    scenario: Scenario
    seed: int
    closed_at: float
    """When work stopped: the horizon, or later if the staff stayed on."""
    visits: pd.DataFrame = field(repr=False)
    """One row per vehicle: see :class:`Visit`."""
    trace: pd.DataFrame = field(repr=False)
    """One row per minute: queue lengths ``q_<stage>`` and resources in use ``busy_<stage>``."""

    @property
    def name(self) -> str:
        return MODEL_NAMES[self.model]

    @property
    def facility(self) -> p.Facility:
        return self.scenario.facility

    @property
    def horizon(self) -> float:
        return self.scenario.horizon

    @property
    def overtime(self) -> float:
        return max(0.0, self.closed_at - self.scenario.horizon)


def _queue(
    env: simpy.Environment, resource: simpy.PriorityResource, customer: Customer
) -> Generator[simpy.Event, Any, tuple[PriorityRequest | None, float]]:
    """Join a queue. Returns the granted request (or None if they gave up) and the wait."""
    request = resource.request(priority=customer.priority())
    joined = env.now
    fired = yield request | env.timeout(customer.gives_up_after())
    wait = env.now - joined
    customer.waited(wait)
    if request in fired:
        return request, wait
    request.cancel()
    return None, wait


def _vehicle(
    env: simpy.Environment, centre: Centre, job: Job, customer: Customer, visit: Visit
) -> Process:
    def leave(outcome: Outcome) -> None:
        visit.outcome = outcome
        visit.left = env.now
        visit.mood_end = customer.mood

    if customer.balks(centre.bay_queue()):
        leave("balked")
        return

    centre.enter()
    try:
        bay = centre.bay_for(job)
        visit.bay = bay
        route = (
            ("Advisor", "wait_advisor", job.advisor),
            ("Inspection", "wait_inspection", job.inspection),
            (bay, "wait_bay", job.bay_time),
        )
        for stage, wait_field, service in route:
            visit.stage = stage
            resource = centre.resources[stage]
            request, wait = yield from _queue(env, resource, customer)
            if request is None:
                visit.gave_up_after = wait
                leave("reneged")
                return
            setattr(visit, wait_field, wait)
            try:
                yield env.timeout(service)
            finally:
                resource.release(request)

        visit.repaired = job.repairable
        visit.revenue = job.price
        visit.stage = "Paperwork"
        yield env.timeout(job.paperwork)
        visit.stage = "Exit"
        leave("completed")
    finally:
        centre.exit()


def _arrivals(
    env: simpy.Environment,
    centre: Centre,
    model: Model,
    scenario: Scenario,
    seed: int,
    visits: list[tuple[Visit, Customer]],
) -> Process:
    """A non-homogeneous Poisson process, sampled by thinning (Lewis & Shedler, 1979).

    Candidates arrive at the peak rate; each is kept with probability λ(t)/λ_max.
    The arrival stream depends only on the seed and demand, never on the model.
    """
    rng = arrival_stream(seed)
    peak = p.LAMBDA_MAX * scenario.demand
    vid = 0
    while True:
        gap = float(rng.exponential(1.0 / peak))
        if env.now + gap >= scenario.horizon:
            yield env.timeout(scenario.horizon - env.now)
            centre.close()
            return
        yield env.timeout(gap)
        if rng.random() * p.LAMBDA_MAX > p.arrival_rate(env.now):
            continue
        vid += 1
        job = Job.draw(vid, seed)
        customer: Customer = PlainCustomer(job) if model == "des" else MoodyCustomer(job)
        visit = Visit(
            vehicle=vid,
            arrived=env.now,
            personality=job.personality.name,
            express=job.express,
            repairable=job.repairable,
            patience=job.patience,
            mood_start=customer.mood,
        )
        visits.append((visit, customer))
        env.process(_vehicle(env, centre, job, customer, visit))


def _monitor(env: simpy.Environment, centre: Centre, rows: list[dict[str, float]]) -> Process:
    """Snapshot every queue and every busy resource once a minute."""
    while True:
        row = {"time": env.now}
        for stage in STAGES:
            resource = centre.resources.get(stage)
            row[f"q_{stage}"] = len(resource.queue) if resource else 0
            row[f"busy_{stage}"] = resource.count if resource else 0
        rows.append(row)
        yield env.timeout(SAMPLE_EVERY)


def simulate(
    model: Model = "hybrid",
    scenario: Scenario | None = None,
    seed: int = p.SEED,
) -> Run:
    """Simulate one day of the centre and return what happened to every vehicle."""
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    scenario = scenario or Scenario()

    env = simpy.Environment()
    centre = Centre(env, scenario.facility)
    visits: list[tuple[Visit, Customer]] = []
    samples: list[dict[str, float]] = []
    env.process(_arrivals(env, centre, model, scenario, seed, visits))
    env.process(_monitor(env, centre, samples))

    env.run(until=scenario.horizon)
    if scenario.overtime and not centre.empty.triggered:
        env.run(until=centre.empty)
    closed_at = env.now

    for visit, customer in visits:
        if visit.outcome == "in_system":
            visit.mood_end = customer.mood  # as of the start of any wait still running
    frame = pd.DataFrame(
        [asdict(visit) for visit, _ in visits], columns=list(Visit.__dataclass_fields__)
    )
    trace = pd.DataFrame(samples)
    trace = trace[trace["time"] < closed_at].reset_index(drop=True)
    return Run(
        model=model, scenario=scenario, seed=seed, closed_at=closed_at, visits=frame, trace=trace
    )
