"""The vehicles that arrive, and the people who bring them.

A :class:`Job` holds everything random about one visit. It is drawn the moment
the vehicle arrives, from a random stream of its own, so vehicle 17 brings the
same driver, the same fault and the same repair time to both models and to every
facility tried in a sweep. That is the method of *common random numbers*: when
two runs differ, the difference comes from the model, not from the dice.

What the customer *does* with that job is a policy:

* :class:`PlainCustomer` (pure DES) has fixed patience at every stage.
* :class:`MoodyCustomer` (hybrid DES + agents) carries a mood that waiting wears
  down; a worse mood means less patience, quicker balking and, for customers
  who escalate, a push to the front of the queue.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.special import lambertw

from vssim import params as p

STREAM_ARRIVALS = 0
STREAM_JOBS = 1
STREAM_BOOKINGS = 2
STREAM_BOOKED_JOBS = 3
STREAM_STAFF = 4


def arrival_stream(seed: int) -> np.random.Generator:
    return np.random.default_rng((seed, STREAM_ARRIVALS, 0))


def job_stream(seed: int, vid: int, booked: bool = False) -> np.random.Generator:
    # Every key has the same length, so no two streams can alias.
    return np.random.default_rng((seed, STREAM_BOOKED_JOBS if booked else STREAM_JOBS, vid))


def booking_stream(seed: int) -> np.random.Generator:
    """Who of the booked customers shows up, and how early or late."""
    return np.random.default_rng((seed, STREAM_BOOKINGS, 0))


def staff_stream(seed: int, resource: int) -> np.random.Generator:
    """Who of one resource's staff is off sick. Person k draws the k-th number,
    so a centre with one more person on the books keeps everyone else's luck."""
    return np.random.default_rng((seed, STREAM_STAFF, resource))


@dataclass(frozen=True, slots=True)
class Job:
    vid: int
    personality: p.Personality
    mood: float
    """Mood on arrival, in [0.1, 1]."""
    patience: float
    """Minutes this customer would queue at one stage when perfectly content."""
    express: bool
    repairable: bool
    advisor: float
    inspection: float
    drive: float
    clarify: float
    order: float
    parts: float
    repair: float
    check: float
    paperwork: float

    price: float
    """What the centre bills once the repair is done (nothing if it cannot be)."""
    booked: bool = False
    parts_delay: float = 0.0
    """Minutes the job waits in its bay for a part not in stock (0: none needed)."""

    @classmethod
    def draw(cls, vid: int, seed: int, params: p.Params = p.DEFAULT, booked: bool = False) -> Job:
        """Draw every random attribute of vehicle ``vid``, always in the same order.

        Booked and walk-in vehicles are numbered separately, each from a stream
        of its own.
        """
        rng = job_stream(seed, vid, booked)
        c, t, money = params.customers, params.times, params.money
        shares = np.asarray(c.shares, dtype=float)
        # Customers accepts shares within 1e-6 of one; numpy wants them exact.
        personality = c.personalities[int(rng.choice(len(shares), p=shares / shares.sum()))]
        mood = float(np.clip(rng.normal(c.mood_mean, c.mood_std), c.mood_floor, 1.0))
        patience = personality.patience.draw(rng)
        express = bool(rng.random() < params.jobs.express_share)
        repairable = bool(rng.random() < params.jobs.repairable_share)
        advisor = t.advisor.draw(rng)
        inspection = t.inspection.draw(rng)
        drive = p.jitter(rng, t.drive_to_bay, t.noise)
        clarify = p.jitter(rng, t.clarify_scope, t.noise)
        order = p.jitter(rng, t.order_repair, t.noise)
        parts = p.jitter(rng, t.fetch_parts, t.noise)
        repair = (t.repair_express if express else t.repair_general).draw(rng)
        check = p.jitter(rng, t.final_check, t.noise)
        paperwork = p.jitter(rng, t.paperwork, t.noise)
        # Drawn last, so turning parts waits on leaves every earlier draw alone.
        needs_part = bool(rng.random() < params.jobs.parts_wait_share)
        part_wait = t.parts_wait.draw(rng)
        bay = drive + clarify + (order + parts + repair + check if repairable else 0.0)
        if not repairable:
            price = 0.0
        elif express:
            price = money.price_express
        else:
            price = money.price_general_base + money.price_general_hourly * bay / 60.0
        return cls(
            vid=vid,
            personality=personality,
            mood=mood,
            patience=patience,
            express=express,
            repairable=repairable,
            advisor=advisor,
            inspection=inspection,
            drive=drive,
            clarify=clarify,
            order=order,
            parts=parts,
            repair=repair,
            check=check,
            paperwork=paperwork,
            price=price,
            booked=booked,
            parts_delay=part_wait if needs_part and repairable else 0.0,
        )

    @property
    def bay_time(self) -> float:
        """Minutes of work in the bay: the whole repair, or just the triage if it fails.

        Waiting for a part is not work, is not billed, and is not counted here.
        """
        triage = self.drive + self.clarify
        if not self.repairable:
            return triage
        return triage + self.order + self.parts + self.repair + self.check

    @property
    def before_parts(self) -> float:
        """Work up to ordering the parts: driving in, triage and, if it can be done, the order."""
        triage = self.drive + self.clarify
        return triage + self.order if self.repairable else triage

    @property
    def after_parts(self) -> float:
        """Work once the parts are to hand: fetching them, the repair and the final check."""
        return self.parts + self.repair + self.check if self.repairable else 0.0


class Customer(Protocol):
    """How a customer behaves in the queues. The only thing the two models disagree on."""

    @property
    def mood(self) -> float | None: ...

    def balks(self, visible_queue: int) -> bool:
        """Seeing ``visible_queue`` vehicles waiting for a bay, do they drive on?"""
        ...

    def priority(self) -> int:
        """Queue priority for the next request: 0 jumps ahead of 1."""
        ...

    def gives_up_after(self) -> float:
        """Minutes they will wait in the queue they are about to join."""
        ...

    def waited(self, minutes: float) -> None:
        """They have just spent ``minutes`` in a queue."""
        ...


class PlainCustomer:
    """Pure DES: patience is a fixed timeout, the same at every stage."""

    __slots__ = ("ahead", "job", "rules")

    def __init__(
        self, job: Job, rules: p.Customers = p.DEFAULT.customers, ahead: bool = False
    ) -> None:
        self.job = job
        self.rules = rules
        self.ahead = ahead
        """Served before customers without it: a booking that comes first in line."""

    @property
    def mood(self) -> float | None:
        return None

    def balks(self, visible_queue: int) -> bool:
        return visible_queue >= self.job.personality.balk_at

    def priority(self) -> int:
        return 0 if self.ahead else 1

    def gives_up_after(self) -> float:
        return max(self.rules.patience_floor, self.job.patience)

    def waited(self, minutes: float) -> None:
        pass


class MoodyCustomer:
    """Hybrid: an agent whose mood decays while it queues.

    Mood falls exponentially with time spent waiting, at a rate α set by
    personality, and carries over from one queue to the next::

        E(t) = E₀ · exp(−α t)

    Patience scales with mood. At a queue joined in mood E, the customer gives
    up once the wait t reaches their current patience B · E(t), where B is
    their patience when content. The wait at which they leave solves
    ``t = B · E · exp(−α t)``, whose root is the Lambert W function::

        t* = W(α B E) / α

    so the departure is scheduled exactly, with no polling.
    """

    __slots__ = ("_mood", "ahead", "job", "rules")

    def __init__(
        self, job: Job, rules: p.Customers = p.DEFAULT.customers, ahead: bool = False
    ) -> None:
        self.job = job
        self.rules = rules
        self.ahead = ahead
        self._mood = job.mood

    @property
    def mood(self) -> float:
        return self._mood

    def balks(self, visible_queue: int) -> bool:
        threshold = self.job.personality.balk_at
        if self._mood < self.rules.upset_below:
            threshold = max(1, int(threshold * self.rules.upset_balk_factor))
        return visible_queue >= threshold

    def priority(self) -> int:
        escalates = self.job.personality.escalates and self._mood < self.rules.escalate_below
        return 0 if escalates or self.ahead else 1

    def gives_up_after(self) -> float:
        return max(
            self.rules.patience_floor,
            renege_time(self.job.patience, self._mood, self.job.personality.decay),
        )

    def waited(self, minutes: float) -> None:
        self._mood *= math.exp(-self.job.personality.decay * minutes)


def renege_time(patience: float, mood: float, decay: float) -> float:
    """The wait t at which t = patience · mood · exp(−decay · t)."""
    budget = patience * mood
    if decay <= 0.0:
        return budget
    x = decay * budget
    if x < 1e-6:  # W(x)/decay loses every digit as decay → 0; W(x) = x − x² + 1.5x³ − …
        return budget * (1.0 - x + 1.5 * x * x)
    return float(lambertw(x).real) / decay
