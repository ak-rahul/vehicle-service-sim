"""Every number the model runs on, in one place.

Times are in minutes unless a name says hours; money is in dollars. The numbers
are grouped into small frozen dataclasses and bundled as a :class:`Params`.
:data:`DEFAULT` holds the built-in assumptions; a centre file
(:mod:`vssim.config`) replaces any of them without touching code.

What an experiment varies (how many people and bays, how long the doors are
open, how busy the day is) lives in :class:`Facility` and
:class:`~vssim.engine.Scenario`, not here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Final

import numpy as np

# ─── Run defaults ──────────────────────────────────────────────────────────────

HORIZON: Final = 600.0
"""Minutes simulated: one ten-hour working day."""

SEED: Final = 42

RESOURCES: Final = ("advisors", "inspection_bays", "general_bays", "express_bays", "mechanics")
"""What a :class:`Facility` counts, and what a :class:`Shift` can change."""


def _whole(name: str, value: object, least: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < least:
        raise ValueError(f"{name} must be a whole number of at least {least}, got {value!r}")


def _number(name: str, value: object, *, low: float = 0.0, high: float = math.inf) -> None:
    ok = isinstance(value, int | float) and not isinstance(value, bool)
    if not ok or not low <= float(value) <= high:  # type: ignore[arg-type]
        raise ValueError(f"{name} must be a number in [{low:g}, {high:g}], got {value!r}")


# ─── The facility ──────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class Facility:
    """How many of each resource the centre has. The thing an experiment varies."""

    advisors: int = 2
    inspection_bays: int = 2
    general_bays: int = 5
    express_bays: int = 1
    mechanics: int | None = None
    """Mechanics shared by every repair bay. ``None``: one per bay, so bay and
    mechanic act as one resource."""

    def __post_init__(self) -> None:
        for name in ("advisors", "inspection_bays", "general_bays"):
            _whole(name, getattr(self, name), 1)
        _whole("express_bays", self.express_bays, 0)
        if self.mechanics is not None:
            _whole("mechanics", self.mechanics, 1)

    @property
    def bays(self) -> int:
        return self.general_bays + self.express_bays

    @property
    def crew(self) -> int:
        """Mechanics on the books: the shared pool, or one per bay."""
        return self.bays if self.mechanics is None else self.mechanics

    @property
    def staff(self) -> int:
        """Headcount: advisors, one inspector per inspection bay, and the mechanics."""
        return self.advisors + self.inspection_bays + self.crew

    def count(self, resource: str) -> int:
        """How many of ``resource`` the centre has; 0 mechanics means "one per bay"."""
        if resource not in RESOURCES:
            raise ValueError(f"unknown resource {resource!r}; expected one of {RESOURCES}")
        value: int | None = getattr(self, resource)
        return value or 0

    def label(self) -> str:
        """E.g. ``1 advisor · 2 inspection · 5 general · 1 express``."""
        advisors = f"{self.advisors} advisor" + ("" if self.advisors == 1 else "s")
        text = (
            f"{advisors} · {self.inspection_bays} inspection · "
            f"{self.general_bays} general · {self.express_bays} express"
        )
        if self.mechanics is not None:
            text += f" · {self.mechanics} mechanic" + ("" if self.mechanics == 1 else "s")
        return text


@dataclass(frozen=True, slots=True)
class Shift:
    """For part of the day, a different number of one resource on duty.

    ``Shift("advisors", 0, 2, 3)`` puts a third advisor on for the first two
    hours; ``Shift("mechanics", 4, 5, 3)`` is a lunch hour with three mechanics
    on instead of the usual crew. Outside its window the facility's own count
    applies. Staff going off duty finish the job in hand first.
    """

    resource: str
    start: float
    """Hours after opening."""
    end: float
    count: int

    def __post_init__(self) -> None:
        if self.resource not in RESOURCES:
            raise ValueError(
                f"a shift's resource must be one of {RESOURCES}, got {self.resource!r}"
            )
        _number("a shift's start", self.start)
        _number("a shift's end", self.end, low=0.0)
        if not self.end > self.start:
            raise ValueError(f"a shift must end after it starts, got {self.start:g}–{self.end:g} h")
        _whole("a shift's count", self.count, 0)

    def label(self) -> str:
        return f"{self.count} {self.resource.replace('_', ' ')} {self.start:g}–{self.end:g} h"


# ─── Distributions ─────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class LogNormal:
    """A lognormal given by the mean and standard deviation of the times themselves.

    Service times are positive and right-skewed: most jobs are routine, a few run
    long. The lognormal has exactly that shape, and parameterising it by its own
    mean and spread keeps the numbers readable.
    """

    mean: float
    std: float

    def __post_init__(self) -> None:
        if not (isinstance(self.mean, int | float) and isinstance(self.std, int | float)):
            raise ValueError("a lognormal needs a numeric mean and std")
        if not (self.mean > 0 and self.std >= 0 and math.isfinite(self.mean + self.std)):
            raise ValueError(
                f"a lognormal needs mean > 0 and std >= 0, got {self.mean}, {self.std}"
            )

    @property
    def sigma(self) -> float:
        return math.sqrt(math.log1p((self.std / self.mean) ** 2))

    @property
    def mu(self) -> float:
        return math.log(self.mean) - self.sigma**2 / 2

    def scaled(self, factor: float) -> LogNormal:
        """The same shape, every time multiplied by ``factor``."""
        return LogNormal(self.mean * factor, self.std * factor)

    def draw(self, rng: np.random.Generator) -> float:
        return float(rng.lognormal(self.mu, self.sigma))


def jitter(rng: np.random.Generator, minutes: float, cv: float = 0.10) -> float:
    """A short fixed task with ±``cv`` noise, never shorter than six seconds."""
    return max(0.1, float(rng.normal(minutes, minutes * cv)))


# ─── Arrivals: a non-homogeneous Poisson process ───────────────────────────────


@dataclass(frozen=True, slots=True)
class Arrivals:
    per_hour: float = 2.5
    """Vehicles an hour outside the rush."""
    rush: tuple[tuple[float, float, float], ...] = (
        # (from hour, to hour, multiple of per_hour), counted from opening
        (0.0, 2.0, 1.5),  # morning drop-off
        (4.0, 5.0, 1.25),  # lunch hour
        (8.0, 10.0, 0.0),  # last drop-off two hours before closing
    )

    def __post_init__(self) -> None:
        _number("arrivals.per_hour", self.per_hour, low=1e-9)
        last_end = -math.inf
        for window in sorted(self.rush):
            if len(window) != 3:
                raise ValueError(f"a rush window is [from hour, to hour, multiple], got {window!r}")
            start, end, multiple = window
            _number("a rush window's start", start)
            _number("a rush window's multiple", multiple)
            if not end > start:
                raise ValueError(f"a rush window must end after it starts, got {window!r}")
            if start < last_end:
                raise ValueError("rush windows must not overlap")
            last_end = end

    @property
    def peak(self) -> float:
        """The highest rate of the day, per minute: the ceiling thinning proposes at."""
        return self.per_hour / 60.0 * max([1.0, *(m for _, _, m in self.rush)])

    def rate(self, t: float) -> float:
        """λ(t): vehicles per minute at minute ``t`` after opening, repeating daily."""
        hour = (t % 1440.0) / 60.0
        for start, end, multiple in self.rush:
            if start <= hour < end:
                return self.per_hour * multiple / 60.0
        return self.per_hour / 60.0


# ─── Service times ─────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class Times:
    advisor: LogNormal = LogNormal(5.0, 1.5)
    inspection: LogNormal = LogNormal(10.0, 2.0)
    repair_general: LogNormal = LogNormal(120.0, 20.0)
    repair_express: LogNormal = LogNormal(30.0, 5.0)
    drive_to_bay: float = 1.0
    clarify_scope: float = 3.0
    order_repair: float = 2.0
    fetch_parts: float = 10.0
    final_check: float = 5.0
    paperwork: float = 5.0
    noise: float = 0.10
    """Coefficient of variation of the short fixed tasks above."""

    def __post_init__(self) -> None:
        for name in (
            "drive_to_bay",
            "clarify_scope",
            "order_repair",
            "fetch_parts",
            "final_check",
            "paperwork",
        ):
            _number(f"times.{name}", getattr(self, name), low=0.0, high=1440.0)
        _number("times.noise", self.noise, high=1.0)


@dataclass(frozen=True, slots=True)
class Jobs:
    express_share: float = 0.20
    """Share of jobs small enough for an express bay."""
    repairable_share: float = 0.95
    """Share of jobs the centre can do (the rest lack parts or tooling)."""

    def __post_init__(self) -> None:
        _number("jobs.express_share", self.express_share, high=1.0)
        _number("jobs.repairable_share", self.repairable_share, high=1.0)


# ─── Customers ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class Personality:
    name: str
    share: float
    patience: LogNormal
    """Minutes the customer will queue at one stage when perfectly content."""
    balk_at: int
    """Length of the visible bay queue at which they drive straight past."""
    decay: float
    """α: rate at which waiting erodes their mood, per minute (hybrid model only)."""
    escalates: bool = False
    """When upset enough, do they get pushed to the front of the queue? (hybrid only)"""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("a personality needs a name")
        _number(f"{self.name}.share", self.share, high=1.0)
        _whole(f"{self.name}.balk_at", self.balk_at, 1)
        _number(f"{self.name}.decay", self.decay, high=1.0)
        if not isinstance(self.escalates, bool):
            raise ValueError(f"{self.name}.escalates must be true or false")

    def scaled(self, *, patience: float = 1.0, decay: float = 1.0) -> Personality:
        return Personality(
            self.name,
            self.share,
            self.patience.scaled(patience),
            self.balk_at,
            self.decay * decay,
            self.escalates,
        )


@dataclass(frozen=True, slots=True)
class Customers:
    personalities: tuple[Personality, ...] = (
        Personality("Conservative", 0.20, LogNormal(90.0, 15.0), balk_at=10, decay=0.005),
        Personality("Steady", 0.50, LogNormal(67.5, 11.25), balk_at=6, decay=0.010),
        Personality(
            "Aggressive", 0.30, LogNormal(30.0, 7.5), balk_at=3, decay=0.020, escalates=True
        ),
    )
    mood_mean: float = 0.80
    mood_std: float = 0.10
    mood_floor: float = 0.10
    """Initial mood is Normal(mean, std), clipped to [floor, 1]. 1 is content, 0 is furious."""
    upset_below: float = 0.50
    """Below this mood a customer's balking threshold shrinks…"""
    upset_balk_factor: float = 0.60
    """…to this share of its usual value (never below one vehicle)."""
    escalate_below: float = 0.40
    """A customer who escalates does so below this mood."""
    patience_floor: float = 2.0
    """Nobody abandons a queue in under this many minutes, however cross."""

    def __post_init__(self) -> None:
        if not 1 <= len(self.personalities) <= 4:
            raise ValueError("customers need between one and four personalities")
        names = [q.name for q in self.personalities]
        if len(set(names)) != len(names):
            raise ValueError(f"personality names must be unique, got {names}")
        if not math.isclose(sum(self.shares), 1.0, abs_tol=1e-6):
            raise ValueError(f"personality shares must add up to 1, got {sum(self.shares):g}")
        for name in ("mood_mean", "mood_floor", "upset_below", "upset_balk_factor"):
            _number(f"customers.{name}", getattr(self, name), high=1.0)
        _number("customers.escalate_below", self.escalate_below, high=1.0)
        _number("customers.mood_std", self.mood_std)
        _number("customers.patience_floor", self.patience_floor)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(q.name for q in self.personalities)

    @property
    def shares(self) -> tuple[float, ...]:
        return tuple(q.share for q in self.personalities)


# ─── Money ─────────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class Money:
    wage_advisor: float = 25.0
    wage_inspector: float = 30.0
    wage_mechanic: float = 40.0
    """Hourly wages, paid for every hour on duty, busy or idle."""
    price_general_base: float = 50.0
    price_general_hourly: float = 110.0
    """A general repair is billed a call-out fee plus labour for its time in the bay."""
    price_express: float = 120.0
    """An express repair is billed at a flat rate."""
    bay_per_hour: float = 0.0
    """Running cost of one repair bay per open hour (rent, power, equipment)."""

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            _number(f"money.{name}", getattr(self, name))

    def wage(self, resource: str, facility: Facility) -> float:
        """Hourly wage of one unit of ``resource``. A bay is paid as a mechanic only
        when the bay and its mechanic are one."""
        if resource == "advisors":
            return self.wage_advisor
        if resource == "inspection_bays":
            return self.wage_inspector
        if resource == "mechanics" or facility.mechanics is None:
            return self.wage_mechanic
        return 0.0


@dataclass(frozen=True, slots=True)
class Goodwill:
    """What a lost or annoyed customer costs in visits they will not make.

    Each walk-out, and each long wait, loses the customer for good with some
    probability; a lost customer costs ``lifetime_value``. The day's figure is
    an expectation, so it adds no noise of its own.
    """

    lifetime_value: float = 400.0
    """Margin a returning customer would bring over the years."""
    lost_if_balked: float = 0.25
    lost_if_reneged: float = 0.50
    lost_per_hour_waited: float = 0.05
    """Chance a served customer never returns, per hour they queued (capped at 1)."""

    def __post_init__(self) -> None:
        _number("goodwill.lifetime_value", self.lifetime_value)
        for name in ("lost_if_balked", "lost_if_reneged", "lost_per_hour_waited"):
            _number(f"goodwill.{name}", getattr(self, name), high=1.0)


# ─── Everything ────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class Params:
    """All the assumptions of one centre."""

    arrivals: Arrivals = field(default_factory=Arrivals)
    times: Times = field(default_factory=Times)
    jobs: Jobs = field(default_factory=Jobs)
    customers: Customers = field(default_factory=Customers)
    money: Money = field(default_factory=Money)
    goodwill: Goodwill = field(default_factory=Goodwill)


DEFAULT: Final = Params()
