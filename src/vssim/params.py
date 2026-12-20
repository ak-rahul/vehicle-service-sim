"""Every number the model runs on, in one place.

Times are in minutes, money in dollars. Nothing here is mutable: an experiment
varies the facility (:class:`Facility`), the horizon and the seed, and leaves the
behavioural and economic assumptions alone so that runs stay comparable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np

# ─── Run defaults ──────────────────────────────────────────────────────────────

HORIZON: Final = 600.0
"""Minutes simulated: one ten-hour working day."""

SEED: Final = 42


# ─── The facility ──────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class Facility:
    """How many of each resource the centre has. The thing an experiment varies."""

    advisors: int = 2
    inspection_bays: int = 2
    general_bays: int = 5
    express_bays: int = 1

    def __post_init__(self) -> None:
        for name in ("advisors", "inspection_bays", "general_bays"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a whole number of at least 1, got {value!r}")
        if (
            not isinstance(self.express_bays, int)
            or isinstance(self.express_bays, bool)
            or self.express_bays < 0
        ):
            raise ValueError(
                f"express_bays must be a whole number of at least 0, got {self.express_bays!r}"
            )

    @property
    def staff(self) -> int:
        """Headcount: one advisor per desk, one inspector per bay, one mechanic per bay."""
        return self.advisors + self.inspection_bays + self.general_bays + self.express_bays

    def label(self) -> str:
        """E.g. ``1 advisor · 2 inspection · 5 general · 1 express``."""
        advisors = f"{self.advisors} advisor" + ("" if self.advisors == 1 else "s")
        return (
            f"{advisors} · {self.inspection_bays} inspection · "
            f"{self.general_bays} general · {self.express_bays} express"
        )


# ─── Distributions ─────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class LogNormal:
    """A lognormal given by the mean and standard deviation of the times themselves.

    Service times are positive and right-skewed: most jobs are routine, a few run
    long. The lognormal has exactly that shape, and parameterising it by its own
    mean and spread keeps the numbers here readable.
    """

    mean: float
    std: float

    def __post_init__(self) -> None:
        if self.mean <= 0 or self.std < 0:
            raise ValueError("a lognormal needs mean > 0 and std >= 0")

    @property
    def sigma(self) -> float:
        return math.sqrt(math.log1p((self.std / self.mean) ** 2))

    @property
    def mu(self) -> float:
        return math.log(self.mean) - self.sigma**2 / 2

    def draw(self, rng: np.random.Generator) -> float:
        return float(rng.lognormal(self.mu, self.sigma))


def jitter(rng: np.random.Generator, minutes: float, cv: float = 0.10) -> float:
    """A short fixed task with ±10 % noise, never shorter than six seconds."""
    return max(0.1, float(rng.normal(minutes, minutes * cv)))


# ─── Arrivals: a non-homogeneous Poisson process ───────────────────────────────

LAMBDA_BASE: Final = 0.10
"""Vehicles per minute outside the rush: six an hour."""

RUSH: Final[tuple[tuple[float, float, float], ...]] = (
    # (from minute, to minute, multiple of the base rate), within each day
    (0.0, 120.0, 3.0),  # morning drop-off
    (120.0, 180.0, 1.5),
    (240.0, 300.0, 1.5),
    (300.0, 420.0, 3.0),  # lunch-time drop-off
)

LAMBDA_MAX: Final = LAMBDA_BASE * max(m for _, _, m in RUSH)
"""The ceiling the thinning algorithm proposes at; must bound :func:`arrival_rate`."""


def arrival_rate(t: float) -> float:
    """λ(t): vehicles per minute at minute ``t``, repeating every 24 hours."""
    t = t % 1440.0
    for start, end, multiple in RUSH:
        if start <= t < end:
            return LAMBDA_BASE * multiple
    return LAMBDA_BASE


# ─── Service times ─────────────────────────────────────────────────────────────

ADVISOR: Final = LogNormal(5.0, 1.5)
INSPECTION: Final = LogNormal(10.0, 2.0)
REPAIR_GENERAL: Final = LogNormal(120.0, 20.0)
REPAIR_EXPRESS: Final = LogNormal(30.0, 5.0)

DRIVE_TO_BAY: Final = 1.0
CLARIFY_SCOPE: Final = 3.0
ORDER_REPAIR: Final = 2.0
FETCH_PARTS: Final = 10.0
FINAL_CHECK: Final = 5.0
PAPERWORK: Final = 5.0

P_EXPRESS: Final = 0.20
"""Share of jobs small enough for an express bay."""

P_REPAIRABLE: Final = 0.95
"""Share of jobs the centre can actually do (the rest lack parts or tooling)."""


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


PERSONALITIES: Final[tuple[Personality, ...]] = (
    Personality("Conservative", 0.20, LogNormal(90.0, 15.0), balk_at=10, decay=0.005),
    Personality("Steady", 0.50, LogNormal(67.5, 11.25), balk_at=6, decay=0.010),
    Personality("Aggressive", 0.30, LogNormal(30.0, 7.5), balk_at=3, decay=0.020),
)
PERSONALITY_NAMES: Final = tuple(p.name for p in PERSONALITIES)
PERSONALITY_SHARES: Final = tuple(p.share for p in PERSONALITIES)

EMOTION_MEAN: Final = 0.80
EMOTION_STD: Final = 0.10
EMOTION_FLOOR: Final = 0.10
"""Initial mood is Normal(0.8, 0.1), clipped to [0.1, 1]. 1 is content, 0 is furious."""

UPSET_BELOW: Final = 0.50
"""Below this mood a customer's balking threshold shrinks…"""
UPSET_BALK_FACTOR: Final = 0.60
"""…to 60 % of its usual value (never below one vehicle)."""

ESCALATE_BELOW: Final = 0.40
"""An Aggressive customer below this mood is served ahead of the queue."""

PATIENCE_FLOOR: Final = 2.0
"""Nobody abandons a queue in under two minutes, however cross."""


# ─── Money ─────────────────────────────────────────────────────────────────────

WAGE_ADVISOR: Final = 25.0
WAGE_INSPECTOR: Final = 30.0
WAGE_MECHANIC: Final = 40.0
"""Hourly wages. Staff are paid for the whole horizon, busy or idle."""

PRICE_GENERAL_BASE: Final = 50.0
PRICE_GENERAL_HOURLY: Final = 80.0
"""A general repair is billed a call-out fee plus labour for its time in the bay."""
PRICE_EXPRESS: Final = 120.0
"""An express repair is billed at a flat rate."""

LOST_PER_WALKOUT: Final = 100.0
"""Revenue forgone per balk or renege. An opportunity cost, reported but not charged."""


def wage_bill(facility: Facility, horizon: float) -> float:
    hourly = (
        facility.advisors * WAGE_ADVISOR
        + facility.inspection_bays * WAGE_INSPECTOR
        + (facility.general_bays + facility.express_bays) * WAGE_MECHANIC
    )
    return hourly * horizon / 60.0
