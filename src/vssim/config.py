"""Centre files: a whole scenario in one small TOML file.

``vssim config`` prints the built-in centre as a file to start from; ``-c FILE``
on any command runs it. Every key is optional, so a file can hold only what
differs from the defaults::

    [centre]
    general_bays = 6
    mechanics = 5

    [[shifts]]
    resource = "advisors"
    from = 0
    to = 2
    count = 3

    [money]
    price_general_hourly = 132

Unknown keys are errors, not silently ignored, so a typo cannot pass unnoticed.
Times are minutes, money is dollars, and shift and rush times are hours after
opening.
"""

from __future__ import annotations

import json
import math
import tomllib
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

from vssim import params as p
from vssim.engine import Scenario

SECTIONS: dict[str, type] = {
    "arrivals": p.Arrivals,
    "times": p.Times,
    "jobs": p.Jobs,
    "customers": p.Customers,
    "money": p.Money,
    "goodwill": p.Goodwill,
    "bookings": p.Bookings,
    "absences": p.Absences,
}

HEADER = """\
# A vssim centre file. Run it with `vssim day -c this-file.toml`.
# Every key is optional: leave one out to keep the built-in value.
# Times are minutes, money is dollars, shift and rush times are hours after opening.
"""


class ConfigError(ValueError):
    """A centre file that cannot be read or does not make sense."""


# ─── Reading ───────────────────────────────────────────────────────────────────


def _table(data: object, where: str) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ConfigError(f"[{where}] must be a table")
    return data


def _check_keys(data: dict[str, Any], allowed: set[str], where: str) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ConfigError(
            f"unknown key{'s' * (len(unknown) > 1)} in [{where}]: {', '.join(unknown)}"
        )


def _lognormal(value: object, where: str) -> p.LogNormal:
    table = _table(value, where)
    _check_keys(table, {"mean", "std"}, where)
    if set(table) != {"mean", "std"}:
        raise ConfigError(f"{where} needs both mean and std")
    return p.LogNormal(float(table["mean"]), float(table["std"]))


def _personality(value: object, where: str) -> p.Personality:
    table = _table(value, where)
    names = {f.name for f in fields(p.Personality)}
    _check_keys(table, names, where)
    missing = sorted(names - {"escalates"} - set(table))
    if missing:
        raise ConfigError(f"{where} is missing {', '.join(missing)}")
    return p.Personality(
        name=table["name"],
        share=table["share"],
        patience=_lognormal(table["patience"], f"{where}.patience"),
        balk_at=table["balk_at"],
        decay=table["decay"],
        escalates=table.get("escalates", False),
    )


def _section(cls: type, data: object, where: str) -> Any:
    table = _table(data, where)
    default = cls()
    _check_keys(table, {f.name for f in fields(cls)}, where)
    values: dict[str, Any] = {}
    for key, value in table.items():
        current = getattr(default, key)
        if isinstance(current, p.LogNormal):
            values[key] = _lognormal(value, f"{where}.{key}")
        elif key == "personalities":
            if not isinstance(value, list):
                raise ConfigError("customers.personalities must be a list of tables")
            values[key] = tuple(
                _personality(v, f"customers.personalities[{i}]") for i, v in enumerate(value)
            )
        elif key == "rush":
            if not isinstance(value, list) or not all(isinstance(w, list) for w in value):
                raise ConfigError("arrivals.rush must be a list of [from hour, to hour, multiple]")
            values[key] = tuple(tuple(float(x) for x in w) for w in value)
        else:
            values[key] = value
    return replace(default, **values)


def _shift(value: object, i: int) -> p.Shift:
    where = f"shifts[{i}]"
    table = _table(value, where)
    _check_keys(table, {"resource", "from", "to", "count"}, where)
    missing = sorted({"resource", "from", "to", "count"} - set(table))
    if missing:
        raise ConfigError(f"{where} is missing {', '.join(missing)}")
    return p.Shift(table["resource"], table["from"], table["to"], table["count"])


def parse(data: dict[str, Any]) -> Scenario:
    """Build a scenario from an already-parsed TOML document."""
    _check_keys(data, {"centre", "day", "shifts", *SECTIONS}, "top level")
    try:
        centre = _table(data.get("centre", {}), "centre")
        _check_keys(centre, set(p.RESOURCES), "centre")
        facility = replace(p.Facility(), **centre)
        day = _table(data.get("day", {}), "day")
        _check_keys(day, {"hours", "demand", "overtime"}, "day")
        hours = day.get("hours", p.HORIZON / 60)
        number = isinstance(hours, int | float) and not isinstance(hours, bool)
        if not number or not math.isfinite(hours) or not hours > 0:
            raise ConfigError(f"day.hours must be a positive number, got {hours!r}")
        overtime = day.get("overtime", False)
        if not isinstance(overtime, bool):
            raise ConfigError(f"day.overtime must be true or false, got {overtime!r}")
        shifts = data.get("shifts", [])
        if not isinstance(shifts, list):
            raise ConfigError("shifts must be a list of [[shifts]] tables")
        params = p.Params(
            **{name: _section(cls, data.get(name, {}), name) for name, cls in SECTIONS.items()}
        )
        return Scenario(
            facility=facility,
            horizon=float(hours) * 60.0,
            demand=day.get("demand", 1.0),
            overtime=overtime,
            shifts=tuple(_shift(s, i) for i, s in enumerate(shifts)),
            params=params,
        )
    except ConfigError:
        raise
    except (TypeError, ValueError) as exc:
        raise ConfigError(str(exc)) from exc


def loads(text: str) -> Scenario:
    """Read a centre file from a string."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"not valid TOML: {exc}") from exc
    return parse(data)


def load(path: str | Path) -> Scenario:
    """Read a centre file."""
    path = Path(path)
    try:
        return loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc.strerror or exc}") from exc
    except ConfigError as exc:
        raise ConfigError(f"{path}: {exc}") from exc


# ─── Writing ───────────────────────────────────────────────────────────────────


def _value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"cannot write {value!r} to TOML")
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, p.LogNormal):
        return f"{{ mean = {_value(float(value.mean))}, std = {_value(float(value.std))} }}"
    if isinstance(value, tuple):
        return "[" + ", ".join(_value(v) for v in value) + "]"
    raise TypeError(f"cannot write {type(value).__name__} to TOML")


def dumps(scenario: Scenario) -> str:
    """The scenario as a centre file that :func:`loads` reads back to an equal scenario."""
    f = scenario.facility
    lines = [HEADER, "[centre]"]
    for name in p.RESOURCES:
        value = getattr(f, name)
        if value is None:
            lines.append(f"# {name} = {f.bays}  # a shared pool; leave out for one per bay")
        else:
            lines.append(f"{name} = {value}")
    lines += [
        "",
        "[day]",
        f"hours = {_value(float(scenario.horizon / 60))}",
        f"demand = {_value(float(scenario.demand))}",
        f"overtime = {_value(scenario.overtime)}",
    ]
    for shift in scenario.shifts:
        lines += [
            "",
            "[[shifts]]",
            f"resource = {_value(shift.resource)}",
            f"from = {_value(float(shift.start))}",
            f"to = {_value(float(shift.end))}",
            f"count = {shift.count}",
        ]
    for name, cls in SECTIONS.items():
        section = getattr(scenario.params, name)
        default = cls()
        lines += ["", f"[{name}]"]
        for fld in fields(section):
            if fld.name == "personalities":
                continue
            value = getattr(section, fld.name)
            if fld.name == "rush":
                value = tuple(tuple(float(x) for x in w) for w in value)
            elif isinstance(getattr(default, fld.name), float):
                value = float(value)  # 3 is read back as 3, a float field written as 3.0
            lines.append(f"{fld.name} = {_value(value)}")
        if name == "customers":
            for q in section.personalities:
                lines += [
                    "",
                    "[[customers.personalities]]",
                    f"name = {_value(q.name)}",
                    f"share = {_value(float(q.share))}",
                    f"patience = {_value(q.patience)}",
                    f"balk_at = {q.balk_at}",
                    f"decay = {_value(float(q.decay))}",
                    f"escalates = {_value(q.escalates)}",
                ]
    return "\n".join(lines) + "\n"


def save(scenario: Scenario, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps(scenario), encoding="utf-8")
    return path
