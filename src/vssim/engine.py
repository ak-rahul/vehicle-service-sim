"""The service centre itself: resources, staff rotas, the route a vehicle takes, and the clock.

One engine runs both models. They share arrivals, jobs and routing; they differ
only in the :class:`~vssim.customers.Customer` policy plugged in. A vehicle:

1. arrives and looks at the queue for repair bays; if it is too long, it *balks*;
2. queues for a **service advisor**, then is booked in;
3. queues for an **inspection bay**, then is inspected;
4. queues for a **repair bay** (express if the job is small and an express bay
   is staffed, general otherwise), and, if mechanics are a separate pool, waits
   in the bay for a **mechanic** (an express job takes a junior or a mechanic,
   whichever is free first); it is then driven in, triaged and, if the work
   can be done, repaired and checked, perhaps after waiting in the bay for a
   part that was not in stock;
5. settles the paperwork and leaves.

At each of the three queues outside the bays the customer may run out of
patience and *renege*. Once in a bay they stay. Customers who booked ahead
arrive near their slot instead of at random, never drive past a queue and,
by default, are served before walk-ins.

Staff rotas (:class:`~vssim.params.Shift`) change how many of a resource are on
duty. A resource is built at its largest size of the day; the units off duty
are held by high-priority "staff" requests, so a mechanic going on a break
finishes the job in hand first, and nobody starts a new job on an empty desk.

The doors close at the horizon. By default the day simply stops there and
whatever is still inside is reported as ``in_system``. With ``overtime=True``
the facility's own crew stays until the last vehicle inside has left, and is
paid for it. If the rest can never leave (the only mechanic is off sick, say),
overtime ends as soon as nothing more can happen; :data:`OVERTIME_LIMIT` is a
backstop.
"""

from __future__ import annotations

import itertools
import math
import operator
from collections.abc import Collection, Generator
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal

import pandas as pd
import simpy
from simpy.resources.resource import PriorityRequest

from vssim import params as p
from vssim.customers import (
    Customer,
    Job,
    MoodyCustomer,
    PlainCustomer,
    arrival_stream,
    booking_stream,
    staff_stream,
)

Model = Literal["des", "hybrid"]
MODELS: tuple[Model, ...] = ("des", "hybrid")
MODEL_NAMES: dict[Model, str] = {"des": "DES", "hybrid": "Hybrid"}

Outcome = Literal["completed", "balked", "reneged", "in_system"]
OUTCOMES: tuple[Outcome, ...] = ("completed", "balked", "reneged", "in_system")

STAGES: tuple[str, ...] = ("Advisor", "Inspection", "General", "Express", "Mechanic", "Junior")
"""The resources, in the order a vehicle meets them."""

STAGE_OF: dict[str, str] = dict(zip(p.RESOURCES, STAGES, strict=True))
"""Facility field → stage name: ``advisors`` → ``Advisor`` and so on."""

STAFF_PRIORITY = -1
"""Staff going off duty outrank every customer, escalated or not."""

SAMPLE_EVERY = 1.0
"""Minutes between snapshots of the queues and the busy resources."""

OVERTIME_LIMIT = 24 * 60.0
"""The longest the crew stays on after closing, in minutes: a backstop."""

MAX_HORIZON = 366 * 1440.0
"""The longest day a scenario may simulate, in minutes: a year. The queues are
sampled every minute, so a longer one fills memory before it finishes."""

MAX_ARRIVALS = 1_000_000
"""The most arrivals a scenario may propose: walk-ins at the day's peak rate
for the whole horizon, plus every booking. A bound on the work, far above any
real centre, so a mistyped demand or rate is refused instead of running forever."""

NUMERIC_VISIT_COLUMNS: tuple[str, ...] = (
    "mood_start",
    "left",
    "wait_advisor",
    "wait_inspection",
    "wait_bay",
    "wait_mechanic",
    "gave_up_after",
    "mood_end",
)
"""Columns of ``Run.visits`` that may be missing: floats, with NaN for missing."""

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
        # Finite as well as positive: an endless day, or endless arrivals, never finishes.
        for name in ("horizon", "demand"):
            value = getattr(self, name)
            number = isinstance(value, int | float) and not isinstance(value, bool)
            if not number or not math.isfinite(value) or not value > 0:
                raise ValueError(f"{name} must be a positive number, got {value!r}")
        if self.horizon > MAX_HORIZON:
            raise ValueError(
                f"horizon must be at most {MAX_HORIZON:g} minutes ({MAX_HORIZON / 60:g} hours, a "
                f"year), got {self.horizon!r}"
            )
        if not isinstance(self.overtime, bool):
            raise TypeError(f"overtime must be True or False, got {self.overtime!r}")
        object.__setattr__(self, "shifts", tuple(self.shifts))
        by_resource: dict[str, list[p.Shift]] = {}
        for shift in self.shifts:
            if not isinstance(shift, p.Shift):
                raise TypeError("shifts must be Shift objects")
            if shift.resource in ("mechanics", "juniors") and self.facility.mechanics is None:
                raise ValueError(
                    f"a {shift.resource} shift needs a separate pool of mechanics; with one "
                    "mechanic per bay, put the shift on general_bays or express_bays"
                )
            by_resource.setdefault(shift.resource, []).append(shift)
        for resource, shifts in by_resource.items():
            shifts.sort(key=lambda s: s.start)
            for before, after in itertools.pairwise(shifts):
                if after.start < before.end:
                    raise ValueError(
                        f"{resource} shifts overlap: {before.label()}, {after.label()}"
                    )
        # Finite is not enough: demand 1e308 is finite, and its day never ends.
        proposed = self.params.arrivals.peak * self.demand * self.horizon + len(
            self.params.bookings.slots(self.horizon)
        )
        if not proposed <= MAX_ARRIVALS:
            many = f"{proposed:,.0f}" if proposed < 1e12 else f"{proposed:.2g}"
            raise ValueError(
                f"up to {many} vehicles could arrive, more than the "
                f"{MAX_ARRIVALS:,} one run can simulate: lower the demand, the arrival "
                "rate or its busiest rush, or the hours"
            )

    def with_facility(self, facility: p.Facility) -> Scenario:
        return replace(self, facility=facility)

    def capacity(self, resource: str) -> int:
        """The most of ``resource`` there will ever be: the size to build it."""
        counts = [s.count for s in self.shifts if s.resource == resource]
        return max([self.facility.count(resource), *counts])

    def rota(self, resource: str, off_sick: Collection[int] = ()) -> list[tuple[float, int]]:
        """``(minute, on duty)`` from opening to closing, one entry per change.

        From the horizon on (overtime), the facility's own count applies.
        ``off_sick`` lists who is absent, as positions on the rota: with ``n`` on
        duty, people ``0`` to ``n - 1`` are in, so someone who works only on a
        shift that raises the level is missed during that shift and not before.
        """

        def present(n: int) -> int:
            return n - sum(1 for k in off_sick if k < n)

        base = present(self.facility.count(resource))
        level: dict[float, int] = {0.0: base}
        for shift in sorted(
            (s for s in self.shifts if s.resource == resource), key=lambda s: s.start
        ):
            start, end = shift.start * 60.0, shift.end * 60.0
            if start >= self.horizon:
                continue
            if end < self.horizon:
                level.setdefault(end, base)
            level[start] = present(shift.count)
        level[self.horizon] = base
        points, last = [], None
        for t in sorted(level):
            if level[t] != last:
                points.append((t, level[t]))
                last = level[t]
        return points

    def staffed_minutes(
        self, resource: str, closed_at: float, off_sick: Collection[int] = ()
    ) -> float:
        """Unit-minutes of ``resource`` on duty from opening until ``closed_at``."""
        points = self.rota(resource, off_sick)
        total = 0.0
        for (t, level), (t_next, _) in zip(points, [*points[1:], (closed_at, 0)], strict=True):
            total += level * max(0.0, min(t_next, closed_at) - t)
        return total

    def expected_arrivals(self) -> float:
        """The mean number of arrivals in a day: walk-ins plus booked customers who show.

        Exact, not simulated: the integral of the arrival rate over the opening
        hours, which is piecewise constant, plus the expected bookings. The
        experiments use it as a control variate.
        """
        a = self.params.arrivals
        cuts = {0.0, self.horizon}
        for day in range(int(self.horizon // 1440.0) + 1):
            for start, end, _ in a.rush:
                for hour in (start, end):
                    t = day * 1440.0 + hour * 60.0
                    if 0.0 < t < self.horizon:
                        cuts.add(t)
        points = sorted(cuts)
        walk_ins = sum(a.rate((t0 + t1) / 2.0) * (t1 - t0) for t0, t1 in itertools.pairwise(points))
        b = self.params.bookings
        return self.demand * walk_ins + len(b.slots(self.horizon)) * (1.0 - b.no_show)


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
        self.twins: set[PriorityRequest] = set()
        """Requests that shadow another: an express job waiting for a mechanic
        of either kind is counted once, in the mechanics' queue."""
        self.inside = 0
        self.arrived = 0
        self.log: list[tuple[int, float, str, float | None]] = []
        """Every move each vehicle made: (vehicle, time, state, mood), for the replay."""
        self.doors_closed = False
        self.empty = env.event()
        """Fires once the doors are closed and the last vehicle has left."""
        self.stuck = env.event()
        """Fires in overtime once nothing more can happen (nothing is scheduled, so
        whoever is still inside waits for staff who will never come), or at the backstop."""
        self.overtime_from: float | None = None

    def note(self, visit: Visit, customer: Customer, state: str) -> None:
        """Record that ``visit`` moved to ``state`` now. Draws nothing random."""
        self.log.append((visit.vehicle, self.env.now, state, customer.mood))

    def bay_for(self, job: Job) -> str:
        """Express jobs go to an express bay when one is staffed, otherwise to a general bay."""
        return "Express" if job.express and self.on_duty.get("Express", 0) > 0 else "General"

    def waiting(self, stage: str) -> int:
        """Customers queueing for ``stage`` (staff requests are not customers)."""
        resource = self.resources.get(stage)
        if resource is None:
            return 0
        return sum(
            1
            for request in resource.queue
            if request.priority != STAFF_PRIORITY and request not in self.twins
        )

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
    booked: bool = False
    parts_delay: float = 0.0
    """Minutes spent in the bay waiting for a part (0: none needed)."""
    crew: str | None = None
    """Who did the work: ``Mechanic`` or ``Junior`` (None with one mechanic per bay)."""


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
    off_sick: dict[str, tuple[int, ...]] = field(default_factory=dict)
    """Who is off sick that day, by resource, as positions on its rota."""
    log: tuple[tuple[int, float, str, float | None], ...] = field(default=(), repr=False)
    """Every move each vehicle made, in order: see :attr:`events`."""

    @property
    def events(self) -> pd.DataFrame:
        """One row per move: ``vehicle``, ``time``, ``state`` and the customer's
        ``mood`` at that moment (None under DES). States, in the order a vehicle
        meets them: ``arrive``; ``balk``; ``q:<stage>`` queueing and ``s:<stage>``
        served at Advisor, Inspection, General or Express; in a bay with a
        mechanics' pool, ``wait`` for a mechanic and ``work``; ``parts`` waiting
        for a part, then ``work`` again; ``renege``; ``pay``; ``done``."""
        return pd.DataFrame(list(self.log), columns=["vehicle", "time", "state", "mood"])

    @property
    def absent(self) -> dict[str, int]:
        """How many are off sick that day, by resource."""
        return {r: len(who) for r, who in self.off_sick.items()}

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

    centre.note(visit, customer, "arrive")
    if not job.booked and customer.balks(centre.bay_queue()):
        leave("balked")
        centre.note(visit, customer, "balk")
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
            centre.note(visit, customer, f"q:{stage}")
            request, wait = yield from _queue(env, resource, customer, visit)
            if request is None:
                visit.gave_up_after = wait
                leave("reneged")
                centre.note(visit, customer, "renege")
                return
            centre.note(visit, customer, f"s:{stage}")
            setattr(visit, wait_field, wait)
            if wait_field == "wait_bay":
                visit.bay = stage
            try:
                if wait_field == "wait_bay":
                    yield from _in_bay(env, centre, job, customer, visit)
                else:
                    yield env.timeout(service)
            finally:
                resource.release(request)

        visit.repaired = job.repairable
        visit.revenue = job.price
        visit.stage = "Paperwork"
        centre.note(visit, customer, "pay")
        yield env.timeout(job.paperwork)
        visit.stage = "Exit"
        leave("completed")
        centre.note(visit, customer, "done")
    finally:
        centre.exit()


def _in_bay(
    env: simpy.Environment, centre: Centre, job: Job, customer: Customer, visit: Visit
) -> Process:
    """The work in the bay, with a wait for a part in the middle if one is not in stock."""
    pooled = "Mechanic" in centre.resources
    if job.parts_delay <= 0.0:
        if pooled:
            yield from _work(env, centre, job, customer, visit, job.bay_time)
        else:
            yield env.timeout(job.bay_time)
        return
    for minutes in (job.before_parts, None, job.after_parts):
        if minutes is None:
            visit.stage = "Parts"
            visit.parts_delay = job.parts_delay
            centre.note(visit, customer, "parts")
            yield env.timeout(job.parts_delay)  # the bay stays taken; a pooled mechanic does not
            visit.stage = str(visit.bay)
        elif pooled:
            yield from _work(env, centre, job, customer, visit, minutes)
        else:
            if visit.parts_delay:  # back to work once the part is in
                centre.note(visit, customer, "work")
            yield env.timeout(minutes)


def _work(
    env: simpy.Environment,
    centre: Centre,
    job: Job,
    customer: Customer,
    visit: Visit,
    minutes: float,
) -> Process:
    """In the bay, wait for a free mechanic from the shared pool, then do ``minutes`` of work."""
    visit.stage = "Mechanic"
    centre.note(visit, customer, "wait")
    resource, request, wait = yield from _crew(env, centre, job, customer, visit)
    visit.wait_mechanic = wait if visit.wait_mechanic is None else visit.wait_mechanic + wait
    visit.crew = "Junior" if resource is centre.resources.get("Junior") else "Mechanic"
    centre.note(visit, customer, "work")
    try:
        yield env.timeout(minutes)
    finally:
        resource.release(request)


def _crew(
    env: simpy.Environment, centre: Centre, job: Job, customer: Customer, visit: Visit
) -> Generator[simpy.Event, Any, tuple[simpy.PriorityResource, PriorityRequest, float]]:
    """A mechanic for this job. An express job asks juniors and mechanics at once
    and takes whichever is free first, a junior if both are."""
    mechanics = centre.resources["Mechanic"]
    juniors = centre.resources.get("Junior")
    if juniors is None or not job.express:
        request, wait = yield from _queue(env, mechanics, customer, visit, patient=True)
        assert request is not None
        return mechanics, request, wait
    priority = customer.priority()
    junior = juniors.request(priority=priority)
    senior = mechanics.request(priority=priority)
    centre.twins.add(junior)
    joined = visit.queue_joined = env.now
    try:
        yield junior | senior
    finally:
        centre.twins.discard(junior)
    wait = env.now - joined
    visit.queued += wait
    visit.queue_joined = None
    customer.waited(wait)
    # Both may be granted in the same instant; hand back the one not used.
    if junior.triggered:
        if senior.triggered:
            mechanics.release(senior)
        else:
            senior.cancel()
        return juniors, junior, wait
    junior.cancel()
    return mechanics, senior, wait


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
        _admit(env, centre, model, scenario, Job.draw(vid, seed, scenario.params), visits)


def _bookings(
    env: simpy.Environment,
    centre: Centre,
    model: Model,
    scenario: Scenario,
    seed: int,
    visits: list[tuple[Visit, Customer]],
) -> Process:
    """Booked customers: each slot shows up or not, early or late, from a stream of its own."""
    rules = scenario.params.bookings
    rng = booking_stream(seed)
    last = math.nextafter(scenario.horizon, 0.0)  # anyone due after closing arrives just before
    due = []
    for k, slot in enumerate(rules.slots(scenario.horizon), start=1):
        shows = bool(rng.random() >= rules.no_show)
        offset = float(rng.normal(0.0, rules.spread))  # drawn either way: no-shows move nobody
        if shows:
            due.append((min(max(slot + offset, 0.0), last), k))
    for when, k in sorted(due):
        if when > env.now:
            yield env.timeout(when - env.now)
        job = Job.draw(k, seed, scenario.params, booked=True)
        _admit(env, centre, model, scenario, job, visits)


def _admit(
    env: simpy.Environment,
    centre: Centre,
    model: Model,
    scenario: Scenario,
    job: Job,
    visits: list[tuple[Visit, Customer]],
) -> None:
    """A vehicle pulls in: its customer, its record, and its way through the centre."""
    rules = scenario.params.customers
    ahead = job.booked and scenario.params.bookings.first_in_line
    customer: Customer = (
        PlainCustomer(job, rules, ahead) if model == "des" else MoodyCustomer(job, rules, ahead)
    )
    centre.arrived += 1
    visit = Visit(
        vehicle=centre.arrived,
        arrived=env.now,
        personality=job.personality.name,
        express=job.express,
        repairable=job.repairable,
        patience=job.patience,
        mood_start=customer.mood,
        booked=job.booked,
    )
    visits.append((visit, customer))
    env.process(_vehicle(env, centre, job, customer, visit))


def absences(scenario: Scenario, seed: int) -> dict[str, tuple[int, ...]]:
    """Who of each resource's staff is off sick on the day ``seed``, as positions
    on its rota (see :meth:`Scenario.rota`).

    The same for both models and for every facility tried: person k of a
    resource is absent when the k-th number of its stream falls below the rate.
    """
    rate = scenario.params.absences.rate
    if rate <= 0.0:
        return {}
    absent = {}
    for index, resource in enumerate(p.RESOURCES):
        people = scenario.capacity(resource)
        if not people or not scenario.facility.staffed(resource):
            continue
        draws = staff_stream(seed, index).random(people)
        who = tuple(k for k, u in enumerate(draws) if u < rate)
        if who:
            absent[resource] = who
    return absent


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
        if centre.overtime_from is not None and not centre.stuck.triggered:
            # SimPy changes nothing between events, so an empty schedule is final.
            nothing_left = env.peek() == math.inf
            if nothing_left or env.now - centre.overtime_from >= OVERTIME_LIMIT:
                centre.stuck.succeed()
        yield env.timeout(SAMPLE_EVERY)


def simulate(
    model: Model = "hybrid",
    scenario: Scenario | None = None,
    seed: int = p.SEED,
) -> Run:
    """Simulate one day of the centre and return what happened to every vehicle."""
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")
    # Any whole number will do, a numpy one included; True, 2.0 and "2" will not.
    try:
        whole = None if isinstance(seed, bool) else operator.index(seed)
    except TypeError:
        whole = None
    if whole is None or whole < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    seed = whole
    scenario = scenario or Scenario()

    env = simpy.Environment()
    centre = Centre(env, scenario)
    visits: list[tuple[Visit, Customer]] = []
    samples: list[dict[str, float]] = []
    absent = absences(scenario, seed)
    for resource, stage in STAGE_OF.items():
        rota = scenario.rota(resource, absent.get(resource, ()))
        if stage in centre.resources and rota != [(0.0, centre.resources[stage].capacity)]:
            env.process(_rota(env, centre, stage, rota))
    env.process(_arrivals(env, centre, model, scenario, seed, visits))
    if scenario.params.bookings.per_day:
        env.process(_bookings(env, centre, model, scenario, seed, visits))
    env.process(_monitor(env, centre, samples))

    env.run(until=scenario.horizon)
    if scenario.overtime and not centre.empty.triggered:
        centre.overtime_from = env.now
        env.run(until=centre.empty | centre.stuck)
    closed_at = env.now

    for visit, customer in visits:
        if visit.outcome == "in_system":
            visit.mood_end = customer.mood  # as of the start of any wait still running
            if visit.queue_joined is not None:
                visit.queued += closed_at - visit.queue_joined
    frame = pd.DataFrame(
        [asdict(visit) for visit, _ in visits], columns=list(Visit.__dataclass_fields__)
    ).drop(columns="queue_joined")
    frame = frame.astype(dict.fromkeys(NUMERIC_VISIT_COLUMNS, float))
    trace = pd.DataFrame(samples)
    trace = trace[trace["time"] < closed_at].reset_index(drop=True)
    return Run(
        model=model,
        scenario=scenario,
        seed=seed,
        closed_at=closed_at,
        visits=frame,
        trace=trace,
        off_sick=absent,
        log=tuple(centre.log),
    )
