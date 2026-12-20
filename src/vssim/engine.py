"""The service centre itself: resources, staff rotas, the route a vehicle takes, and the clock.

One engine runs both models. They share arrivals, jobs and routing; they differ
only in the :class:`~vssim.customers.Customer` policy plugged in. A vehicle:

1. arrives and looks at the queue for repair bays; if it is too long, it *balks*;
2. queues for a **service advisor**, then is booked in;
3. queues for an **inspection bay**, then is inspected;
4. queues for a **repair bay** (express if the job is small and an express bay
   is staffed, general otherwise), and, if mechanics are a separate pool, waits
   in the bay for a **mechanic**; it is then driven in, triaged and, if the work
   can be done, repaired and checked;
5. settles the paperwork and leaves.

At each of the three queues outside the bays the customer may run out of
patience and *renege*. Once in a bay they stay.

Staff rotas (:class:`~vssim.params.Shift`) change how many of a resource are on
duty. A resource is built at its largest size of the day; the units off duty
are held by high-priority "staff" requests, so a mechanic going on a break
finishes the job in hand first, and nobody starts a new job on an empty desk.

The doors close at the horizon. By default the day simply stops there and
whatever is still inside is reported as ``in_system``. With ``overtime=True``
the facility's own crew stays until the last vehicle inside has left, and is
paid for it.
"""

from __future__ import annotations

import itertools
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

STAGES: tuple[str, ...] = ("Advisor", "Inspection", "General", "Express", "Mechanic")
"""The resources, in the order a vehicle meets them."""

STAGE_OF: dict[str, str] = dict(zip(p.RESOURCES, STAGES, strict=True))
"""Facility field → stage name: ``advisors`` → ``Advisor`` and so on."""

STAFF_PRIORITY = -1
"""Staff going off duty outrank every customer, escalated or not."""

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
    shifts: tuple[p.Shift, ...] = ()
    """Changes to the number on duty during the day."""
    params: p.Params = p.DEFAULT
    """Every other assumption: arrivals, times, customers, money."""

    def __post_init__(self) -> None:
        if not isinstance(self.facility, p.Facility):
            raise TypeError("facility must be a Facility")
        if not isinstance(self.params, p.Params):
            raise TypeError("params must be a Params")
        if not self.horizon > 0:
            raise ValueError(f"horizon must be positive, got {self.horizon!r}")
        if not self.demand > 0:
            raise ValueError(f"demand must be positive, got {self.demand!r}")
        object.__setattr__(self, "shifts", tuple(self.shifts))
        by_resource: dict[str, list[p.Shift]] = {}
        for shift in self.shifts:
            if not isinstance(shift, p.Shift):
                raise TypeError("shifts must be Shift objects")
            if shift.resource == "mechanics" and self.facility.mechanics is None:
                raise ValueError(
                    "a mechanics shift needs a separate pool of mechanics; with one mechanic "
                    "per bay, put the shift on general_bays or express_bays"
                )
            by_resource.setdefault(shift.resource, []).append(shift)
        for resource, shifts in by_resource.items():
            shifts.sort(key=lambda s: s.start)
            for before, after in itertools.pairwise(shifts):
                if after.start < before.end:
                    raise ValueError(
                        f"{resource} shifts overlap: {before.label()}, {after.label()}"
                    )

    def with_facility(self, facility: p.Facility) -> Scenario:
        return replace(self, facility=facility)

    def capacity(self, resource: str) -> int:
        """The most of ``resource`` there will ever be: the size to build it."""
        counts = [s.count for s in self.shifts if s.resource == resource]
        return max([self.facility.count(resource), *counts])

    def rota(self, resource: str) -> list[tuple[float, int]]:
        """``(minute, on duty)`` from opening to closing, one entry per change.

        From the horizon on (overtime), the facility's own count applies.
        """
        base = self.facility.count(resource)
        level: dict[float, int] = {0.0: base}
        for shift in sorted(
            (s for s in self.shifts if s.resource == resource), key=lambda s: s.start
        ):
            start, end = shift.start * 60.0, shift.end * 60.0
            if start >= self.horizon:
                continue
            if end < self.horizon:
                level.setdefault(end, base)
            level[start] = shift.count
        level[self.horizon] = base
        points, last = [], None
        for t in sorted(level):
            if level[t] != last:
                points.append((t, level[t]))
                last = level[t]
        return points

    def staffed_minutes(self, resource: str, closed_at: float) -> float:
        """Unit-minutes of ``resource`` on duty from opening until ``closed_at``."""
        points = self.rota(resource)
        total = 0.0
        for (t, level), (t_next, _) in zip(points, [*points[1:], (closed_at, 0)], strict=True):
            total += level * max(0.0, min(t_next, closed_at) - t)
        return total


class Centre:
    """The physical resources, each a priority queue, and a head-count of vehicles inside."""

    def __init__(self, env: simpy.Environment, scenario: Scenario) -> None:
        self.env = env
        self.resources: dict[str, simpy.PriorityResource] = {}
        self.on_duty: dict[str, int] = {}
        self.held: dict[str, list[PriorityRequest]] = {}
        """Per stage, the requests standing in for staff who are off duty."""
        for resource, stage in STAGE_OF.items():
            size = scenario.capacity(resource)
            if size:
                self.resources[stage] = simpy.PriorityResource(env, capacity=size)
                self.on_duty[stage] = size
                self.held[stage] = []
        self.inside = 0
        self.doors_closed = False
        self.empty = env.event()
        """Fires once the doors are closed and the last vehicle has left."""

    def bay_for(self, job: Job) -> str:
        """Express jobs go to an express bay when one is staffed, otherwise to a general bay."""
        return "Express" if job.express and self.on_duty.get("Express", 0) > 0 else "General"

    def waiting(self, stage: str) -> int:
        """Customers queueing for ``stage`` (staff requests are not customers)."""
        resource = self.resources.get(stage)
        if resource is None:
            return 0
        return sum(1 for request in resource.queue if request.priority != STAFF_PRIORITY)

    def busy(self, stage: str) -> int:
        """Units of ``stage`` serving a customer right now."""
        resource = self.resources.get(stage)
        if resource is None:
            return 0
        return resource.count - sum(1 for r in self.held[stage] if r.triggered)

    def working(self, stage: str) -> int:
        """Units of ``stage`` on duty right now: idle, busy, or finishing before a break."""
        resource = self.resources.get(stage)
        if resource is None:
            return 0
        return int(resource.capacity) - sum(1 for r in self.held[stage] if r.triggered)

    def bay_queue(self) -> int:
        """Vehicles visibly waiting for a bay: what an arriving customer sees from the lot."""
        return self.waiting("General") + self.waiting("Express")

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
    wait_mechanic: float | None = None
    """Minutes queued at each stage the vehicle was served at."""
    queued: float = 0.0
    """Every minute spent queueing, including a wait cut short by giving up or by closing."""
    queue_joined: float | None = None
    """When the wait now running began; None when not queueing."""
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
    """One row per minute: per stage, customers queueing ``q_``, units serving
    ``busy_`` and units on duty ``on_``."""

    @property
    def name(self) -> str:
        return MODEL_NAMES[self.model]

    @property
    def facility(self) -> p.Facility:
        return self.scenario.facility

    @property
    def params(self) -> p.Params:
        return self.scenario.params

    @property
    def horizon(self) -> float:
        return self.scenario.horizon

    @property
    def overtime(self) -> float:
        return max(0.0, self.closed_at - self.scenario.horizon)


def _queue(
    env: simpy.Environment,
    resource: simpy.PriorityResource,
    customer: Customer,
    visit: Visit,
    patient: bool = False,
) -> Generator[simpy.Event, Any, tuple[PriorityRequest | None, float]]:
    """Join a queue. Returns the granted request (or None if they gave up) and the wait.

    A ``patient`` wait (for a mechanic, already in the bay) cannot be abandoned.
    """
    request = resource.request(priority=customer.priority())
    joined = visit.queue_joined = env.now
    if patient:
        yield request
        fired: Any = (request,)
    else:
        fired = yield request | env.timeout(customer.gives_up_after())
    wait = env.now - joined
    visit.queued += wait
    visit.queue_joined = None
    customer.waited(wait)
    # ``triggered`` as well as ``in fired``: a unit freed at the very instant
    # patience runs out is already granted, and cancel() would not hand it back.
    if request in fired or request.triggered:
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
        for stage, wait_field, service in (
            ("Advisor", "wait_advisor", job.advisor),
            ("Inspection", "wait_inspection", job.inspection),
            ("Bay", "wait_bay", job.bay_time),
        ):
            if stage == "Bay":  # chosen on reaching the bays: rotas may have changed since
                stage = centre.bay_for(job)
            visit.stage = stage
            resource = centre.resources[stage]
            request, wait = yield from _queue(env, resource, customer, visit)
            if request is None:
                visit.gave_up_after = wait
                leave("reneged")
                return
            setattr(visit, wait_field, wait)
            if wait_field == "wait_bay":
                visit.bay = stage
            try:
                if wait_field == "wait_bay" and "Mechanic" in centre.resources:
                    yield from _repair(env, centre, customer, visit, service)
                else:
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


def _repair(
    env: simpy.Environment, centre: Centre, customer: Customer, visit: Visit, minutes: float
) -> Process:
    """In the bay, wait for a free mechanic from the shared pool, then do the work."""
    mechanics = centre.resources["Mechanic"]
    visit.stage = "Mechanic"
    request, wait = yield from _queue(env, mechanics, customer, visit, patient=True)
    assert request is not None
    visit.wait_mechanic = wait
    try:
        yield env.timeout(minutes)
    finally:
        mechanics.release(request)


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
    arrivals = scenario.params.arrivals
    peak = arrivals.peak * scenario.demand
    vid = 0
    while True:
        gap = float(rng.exponential(1.0 / peak))
        if env.now + gap >= scenario.horizon:
            yield env.timeout(scenario.horizon - env.now)
            centre.close()
            return
        yield env.timeout(gap)
        if rng.random() * arrivals.peak > arrivals.rate(env.now):
            continue
        vid += 1
        job = Job.draw(vid, seed, scenario.params)
        rules = scenario.params.customers
        customer: Customer = (
            PlainCustomer(job, rules) if model == "des" else MoodyCustomer(job, rules)
        )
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


def _rota(
    env: simpy.Environment, centre: Centre, stage: str, rota: list[tuple[float, int]]
) -> Process:
    """Take staff off duty and put them back, following the rota."""
    resource = centre.resources[stage]
    held = centre.held[stage]
    for time, level in rota:
        if time > env.now:
            yield env.timeout(time - env.now)
        centre.on_duty[stage] = level
        off = resource.capacity - level
        while len(held) < off:
            held.append(resource.request(priority=STAFF_PRIORITY))
        while len(held) > off:
            request = held.pop()  # the latest first: still waiting, if any are
            if request.triggered:
                resource.release(request)
            else:
                request.cancel()


def _monitor(env: simpy.Environment, centre: Centre, rows: list[dict[str, float]]) -> Process:
    """Snapshot every queue and every resource once a minute."""
    while True:
        row = {"time": env.now}
        for stage in STAGES:
            row[f"q_{stage}"] = centre.waiting(stage)
            row[f"busy_{stage}"] = centre.busy(stage)
            row[f"on_{stage}"] = centre.working(stage)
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
    centre = Centre(env, scenario)
    visits: list[tuple[Visit, Customer]] = []
    samples: list[dict[str, float]] = []
    for resource, stage in STAGE_OF.items():
        rota = scenario.rota(resource)
        if stage in centre.resources and rota != [(0.0, centre.resources[stage].capacity)]:
            env.process(_rota(env, centre, stage, rota))
    env.process(_arrivals(env, centre, model, scenario, seed, visits))
    env.process(_monitor(env, centre, samples))

    env.run(until=scenario.horizon)
    if scenario.overtime and not centre.empty.triggered:
        env.run(until=centre.empty)
    closed_at = env.now

    for visit, customer in visits:
        if visit.outcome == "in_system":
            visit.mood_end = customer.mood  # as of the start of any wait still running
            if visit.queue_joined is not None:
                visit.queued += closed_at - visit.queue_joined
    frame = pd.DataFrame(
        [asdict(visit) for visit, _ in visits], columns=list(Visit.__dataclass_fields__)
    ).drop(columns="queue_joined")
    trace = pd.DataFrame(samples)
    trace = trace[trace["time"] < closed_at].reset_index(drop=True)
    return Run(
        model=model, scenario=scenario, seed=seed, closed_at=closed_at, visits=frame, trace=trace
    )
