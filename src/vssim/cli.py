"""``vssim``: run the simulation from a terminal.

vssim day                     one day, both models, every KPI
vssim compare -r 30           DES against hybrid over 30 paired days, with 95 % CIs
vssim stress                  where the two models part company as demand rises
vssim sweep -g 4-8 -f         search set-ups for the best one, dropping clear losers early
vssim sens                    which assumption moves profit the most
vssim config > centre.toml    the built-in centre as a file; run it with -c centre.toml
vssim fit visits.csv          fit arrivals, repair times and patience to your own records
vssim plate docs/img/plate.png
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

import pandas as pd

from vssim import __version__
from vssim import config as cfg
from vssim import params as p
from vssim.engine import MODEL_NAMES, MODELS, Run, Scenario, simulate
from vssim.experiment import (
    DEMANDS,
    METHODS,
    OBJECTIVES,
    Method,
    compare,
    grid,
    morris,
    sensitivity,
    stress,
    sweep,
)
from vssim.kpis import KPI, KPIS, Kpi, kpis

log = logging.getLogger("vssim")


# ─── Arguments ─────────────────────────────────────────────────────────────────


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def _count(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be at least 0, got {value}")
    return value


def _positive_float(text: str) -> float:
    value = float(text)
    if not value > 0 or math.isinf(value):
        raise argparse.ArgumentTypeError(f"must be a positive number, got {text}")
    return value


def counts(text: str) -> list[int]:
    """Parse ``"1,2,5-7"`` into ``[1, 2, 5, 6, 7]``."""
    values: set[int] = set()
    try:
        for part in text.split(","):
            part = part.strip()
            if "-" in part:
                lo, hi = (int(x) for x in part.split("-", 1))
                if lo > hi:
                    raise argparse.ArgumentTypeError(f"empty range {part!r}")
                values.update(range(lo, hi + 1))
            elif part:
                values.add(int(part))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected counts like 1,2,4-6, got {text!r}") from exc
    if not values or min(values) < 0:
        raise argparse.ArgumentTypeError(f"expected non-negative counts, got {text!r}")
    return sorted(values)


def levels(text: str) -> list[float]:
    """Parse ``"0.5,1,2"`` into ``[0.5, 1.0, 2.0]``."""
    try:
        values = sorted({float(x) for x in text.split(",") if x.strip()})
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected numbers like 0.5,1,2, got {text!r}") from exc
    if not values or values[0] <= 0 or math.isinf(values[-1]):
        raise argparse.ArgumentTypeError(f"expected positive numbers, got {text!r}")
    return values


def kpi_list(text: str) -> list[str]:
    """Parse ``"completion_rate,net_profit"``, checking each is a KPI."""
    keys = [x.strip() for x in text.split(",") if x.strip()]
    unknown = [k for k in keys if k not in KPI]
    if not keys or unknown:
        raise argparse.ArgumentTypeError(
            f"unknown KPI {', '.join(unknown) or text!r}; choose from {', '.join(KPI)}"
        )
    return keys


STRESS_KPIS = ["completion_rate", "balk_rate", "renege_rate", "wait_entered", "net_profit"]


def _scenario_args(parser: argparse.ArgumentParser, facility: bool = True) -> None:
    """Options that describe the day. Each overrides the centre file, if one is given."""
    group = parser.add_argument_group("the day (each overrides the centre file)")
    group.add_argument(
        "-c", "--config", type=Path, metavar="FILE", help="a centre file (see `vssim config`)"
    )
    if facility:
        d = p.Facility()
        for short, long, kind, default, text in (
            ("-a", "--advisors", _positive_int, d.advisors, "service advisors"),
            ("-i", "--inspection", _positive_int, d.inspection_bays, "inspection bays"),
            ("-g", "--general", _positive_int, d.general_bays, "general repair bays"),
            ("-e", "--express", _count, d.express_bays, "express bays, 0 allowed"),
        ):
            group.add_argument(short, long, type=kind, metavar="N", help=f"{text} ({default})")
        group.add_argument(
            "-M",
            "--mechanics",
            type=_count,
            metavar="N",
            help="a shared pool of mechanics; 0 for one per bay (0)",
        )
        group.add_argument(
            "-J",
            "--juniors",
            type=_count,
            metavar="N",
            help="junior mechanics for express jobs, beside a pool set with -M (0)",
        )
    group.add_argument(
        "-H",
        "--hours",
        type=_positive_float,
        metavar="H",
        help=f"hours the doors are open ({p.HORIZON / 60:g})",
    )
    group.add_argument(
        "-d",
        "--demand",
        type=_positive_float,
        metavar="X",
        help="arrival-rate multiplier: 1.2 is a busy day (1)",
    )
    group.add_argument(
        "-o",
        "--overtime",
        action="store_const",
        const=True,
        help="after closing, finish the work already inside",
    )
    group.add_argument("-s", "--seed", type=_count, default=p.SEED, help=f"random seed ({p.SEED})")


def _scenario(args: argparse.Namespace, facility: bool = True) -> Scenario:
    """The centre file (or the built-in centre), with any options given applied on top."""
    base = cfg.load(args.config) if args.config else Scenario()
    f = base.facility
    if facility:
        mechanics = f.mechanics if args.mechanics is None else (args.mechanics or None)
        f = replace(
            f,
            advisors=f.advisors if args.advisors is None else args.advisors,
            inspection_bays=f.inspection_bays if args.inspection is None else args.inspection,
            general_bays=f.general_bays if args.general is None else args.general,
            express_bays=f.express_bays if args.express is None else args.express,
            mechanics=mechanics,
            juniors=f.juniors if args.juniors is None else args.juniors,
        )
    return replace(
        base,
        facility=f,
        horizon=base.horizon if args.hours is None else args.hours * 60,
        demand=base.demand if args.demand is None else args.demand,
        overtime=base.overtime if args.overtime is None else args.overtime,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vssim",
        description="A vehicle service centre, simulated as a queueing network (DES) and with impatient customers (hybrid).",
        epilog="Run `vssim <command> -h` for a command's options.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="log progress")
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")

    app = sub.add_parser("app", help="open the dashboard in your browser")
    app.add_argument(
        "-p", "--port", type=_positive_int, default=8501, help="port to serve on (8501)"
    )
    app.add_argument("--headless", action="store_true", help="serve without opening a browser")

    day = sub.add_parser("day", help="simulate one day and print every KPI")
    day.add_argument("-m", "--model", choices=[*MODELS, "both"], default="both")
    _scenario_args(day)
    day.add_argument(
        "--save", type=Path, metavar="DIR", help="write visits, queue traces, KPIs and a plate here"
    )

    cmp = sub.add_parser(
        "compare", help="DES against hybrid over many paired days, with 95%% intervals"
    )
    _scenario_args(cmp)
    cmp.add_argument("-r", "--reps", type=_positive_int, default=20, help="days to simulate (20)")
    cmp.add_argument("--save", type=Path, metavar="DIR", help="write the table here as CSV")

    st = sub.add_parser("stress", help="both models as demand rises: where do they part company?")
    st.add_argument(
        "-x",
        "--levels",
        type=levels,
        default=list(DEMANDS),
        metavar="LIST",
        help="demand levels to try (" + ",".join(f"{d:g}" for d in DEMANDS) + ")",
    )
    st.add_argument(
        "-k",
        "--kpis",
        type=kpi_list,
        default=STRESS_KPIS,
        metavar="LIST",
        help="KPIs to show (" + ",".join(STRESS_KPIS) + ")",
    )
    st.add_argument("-r", "--reps", type=_positive_int, default=10, help="days per level (10)")
    st.add_argument("-j", "--jobs", type=_positive_int, help="processes to use (every core)")
    _scenario_args(st)
    st.add_argument("--save", type=Path, metavar="DIR", help="write the table here as CSV")

    sw = sub.add_parser("sweep", help="try many set-ups and rank them")
    for short, long, default, text in (
        ("-a", "--advisors", [1, 2, 3], "advisor counts to try, e.g. 1,2 or 1-3 (1-3)"),
        ("-i", "--inspection", [1, 2, 3], "(1-3)"),
        ("-g", "--general", [4, 5, 6, 7, 8], "(4-8)"),
        ("-e", "--express", [0, 1, 2], "(0-2)"),
    ):
        sw.add_argument(short, long, type=counts, default=default, metavar="LIST", help=text)
    sw.add_argument(
        "-M",
        "--mechanics",
        type=counts,
        metavar="LIST",
        help="pool sizes to try; leave out for one mechanic per bay",
    )
    sw.add_argument(
        "-J",
        "--juniors",
        type=counts,
        default=[0],
        metavar="LIST",
        help="junior mechanic counts to try, beside a pool set with -M (0)",
    )
    sw.add_argument(
        "-b", "--best", choices=list(OBJECTIVES), default="profit", help="what best means (profit)"
    )
    sw.add_argument("-m", "--model", choices=MODELS, default="hybrid")
    sw.add_argument("-r", "--reps", type=_positive_int, default=5, help="days per set-up (5)")
    sw.add_argument(
        "-f",
        "--fast",
        action="store_true",
        help="race: drop set-ups clearly worse than the leader early (same as --method race)",
    )
    sw.add_argument(
        "--method",
        choices=METHODS,
        help="full: every set-up gets every day; race: drop clear losers; "
        "ocba: spend days on the close calls (full)",
    )
    sw.add_argument(
        "--budget",
        type=_positive_int,
        metavar="DAYS",
        help="facility-days in all for --method ocba (half the full sweep)",
    )
    sw.add_argument("-j", "--jobs", type=_positive_int, help="processes to use (every core)")
    sw.add_argument("-n", "--top", type=_positive_int, default=10, help="rows to print (10)")
    _scenario_args(sw, facility=False)
    sw.add_argument("--save", type=Path, metavar="DIR", help="write every result here as CSV")

    se = sub.add_parser(
        "sens", aliases=["sensitivity"], help="which assumption moves the result most"
    )
    se.add_argument(
        "-k", "--kpi", choices=list(OBJECTIVES), default="profit", help="what to watch (profit)"
    )
    se.add_argument("-x", "--change", type=float, default=0.2, help="how far to turn each (0.2)")
    se.add_argument("-m", "--model", choices=MODELS, default="hybrid")
    se.add_argument("-r", "--reps", type=_positive_int, default=10, help="days per variant (10)")
    se.add_argument(
        "--morris",
        type=_positive_int,
        metavar="PATHS",
        help="screen with this many Morris paths instead: moves every assumption at once, "
        "so it sees interactions (try 10)",
    )
    se.add_argument("-j", "--jobs", type=_positive_int, help="processes to use (every core)")
    _scenario_args(se)
    se.add_argument("--save", type=Path, metavar="DIR", help="write the table here as CSV")

    co = sub.add_parser("config", help="print the centre as a file to edit and run with -c")
    co.add_argument("path", type=Path, nargs="?", help="write here instead of printing")
    _scenario_args(co)

    fi = sub.add_parser("fit", help="fit arrivals, repair times and patience to your records")
    fi.add_argument("data", type=Path, help="a CSV with one row per visit")
    fi.add_argument("-o", "--out", type=Path, metavar="FILE", help="write the centre file here")
    fi.add_argument("--arrived", default="arrived", metavar="COL", help="arrival time (arrived)")
    fi.add_argument("--started", metavar="COL", help="when work started")
    fi.add_argument("--finished", metavar="COL", help="when work finished")
    fi.add_argument("--seen", metavar="COL", help="when the front desk started; blank if never")
    fi.add_argument(
        "--gave-up", metavar="COL", help="when a customer never seen left; fits patience"
    )
    fi.add_argument(
        "--dayfirst",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="read 5/3 as 5 March, or with --no-dayfirst as 3 May (default: work it out, "
        "and ask when the dates read both ways; year-first dates need neither)",
    )
    fi.add_argument("-c", "--config", type=Path, metavar="FILE", help="start from this centre")

    pl = sub.add_parser("plate", help="draw one day, both models, as a printed plate")
    pl.add_argument(
        "path",
        type=Path,
        nargs="?",
        default=Path("plate.png"),
        help="output file: .png, .svg or .pdf (plate.png)",
    )
    pl.add_argument("--caption", help="a line of italic text above the plate")
    _scenario_args(pl)
    return parser


# ─── Commands ──────────────────────────────────────────────────────────────────


def _kpi_table(results: dict[str, dict[str, float]]) -> str:
    rows = [
        [k.label, *(k.format(r[k.key]) for r in results.values())]
        for k in KPIS
        if not all(math.isnan(r[k.key]) for r in results.values())
    ]
    frame = pd.DataFrame(rows, columns=["", *results.keys()]).set_index("")
    return frame.to_string()


def _describe(scenario: Scenario, demand: bool = True) -> str:
    text = f"{scenario.facility.label()} · {scenario.horizon / 60:g} h"
    if demand:
        text += f" · demand ×{scenario.demand:g}"
    if scenario.shifts:
        text += " · shifts: " + ", ".join(s.label() for s in scenario.shifts)
    return text


def _write_run(run: Run, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    stem = run.model
    run.visits.to_csv(out / f"{stem}_visits.csv", index=False)
    run.trace.to_csv(out / f"{stem}_trace.csv", index=False)


def cmd_day(args: argparse.Namespace) -> int:
    scenario = _scenario(args)
    models = MODELS if args.model == "both" else (args.model,)
    runs = [simulate(m, scenario, args.seed) for m in models]
    results = {r.name: kpis(r) for r in runs}
    print(f"\n{_describe(scenario)} · seed {args.seed}\n")
    print(_kpi_table(results))
    if args.save:
        for run in runs:
            _write_run(run, args.save)
        (args.save / "kpis.json").write_text(
            json.dumps(results, indent=2, allow_nan=True) + "\n", encoding="utf-8"
        )
        cfg.save(scenario, args.save / "centre.toml")
        from vssim.plate import draw

        draw(runs, args.save / "plate.png")
        print(f"\nwrote {args.save}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    scenario = _scenario(args)
    table = compare(scenario, args.seed, args.reps)
    print(
        f"\n{_describe(scenario)} · {args.reps} paired days from seed {args.seed} · mean ± 95% CI\n"
    )
    rows = []
    records: dict[str, dict[str, float]] = table.to_dict("index")  # type: ignore[assignment]
    for k in KPIS:
        r = records[k.key]
        if math.isnan(r["des"]) and math.isnan(r["hybrid"]):
            continue
        rows.append(
            [
                k.label,
                k.format_ci(r["des"], r["des_ci"]),
                k.format_ci(r["hybrid"], r["hybrid_ci"]),
                _diff(k, r),
            ]
        )
    print(
        pd.DataFrame(rows, columns=["", "DES", "Hybrid", "Hybrid - DES"]).set_index("").to_string()
    )
    print("\n* the paired 95% interval for the difference excludes zero")
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.save / "compare.csv")
        print(f"wrote {args.save / 'compare.csv'}")
    return 0


def _diff(k: Kpi, r: dict[str, float]) -> str:
    if math.isnan(r["diff"]):
        return ""
    return k.format_delta(r["diff"]) + (" *" if r["significant"] else "")


def cmd_stress(args: argparse.Namespace) -> int:
    scenario = _scenario(args)
    table = stress(
        scenario,
        args.levels,
        args.seed,
        args.reps,
        workers=args.jobs,
        progress=_progress(args, "model-levels"),
    )
    print(
        f"\n{_describe(scenario, demand=False)} · {args.reps} paired days per level from seed {args.seed}"
        " · mean ± 95% CI"
    )
    for key in args.kpis:
        k = KPI[key]
        rows = [
            [
                f"×{r['demand']:g}",
                k.format_ci(r["des"], r["des_ci"]),
                k.format_ci(r["hybrid"], r["hybrid_ci"]),
                _diff(k, r),
            ]
            for r in table[table["kpi"] == key].to_dict("records")
        ]
        frame = pd.DataFrame(rows, columns=["demand", "DES", "Hybrid", "Hybrid - DES"])
        print(f"\n{k.label}\n{frame.set_index('demand').to_string()}")
    print("\n* the paired 95% interval for the difference excludes zero")
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.save / "stress.csv", index=False)
        print(f"wrote {args.save / 'stress.csv'}")
    return 0


def _progress(args: argparse.Namespace, what: str) -> Callable[[int, int], None]:
    def report(done: int, total: int) -> None:
        if args.verbose:
            log.info("%d/%d %s", done, total, what)

    return report


def cmd_sweep(args: argparse.Namespace) -> int:
    for name in ("advisors", "inspection", "general"):
        if min(getattr(args, name)) < 1:
            raise SystemExit(f"vssim sweep: --{name} needs counts of at least 1")
    if args.mechanics is not None and min(args.mechanics) < 1:
        raise SystemExit("vssim sweep: --mechanics needs pool sizes of at least 1")
    if args.mechanics is None and any(args.juniors):
        raise SystemExit("vssim sweep: --juniors work beside a pool; give --mechanics too")
    if args.fast and args.method not in (None, "race"):
        raise SystemExit(f"vssim sweep: --fast races; it cannot go with --method {args.method}")
    method: Method = "race" if args.fast else (args.method or "full")
    if args.budget is not None and method != "ocba":
        raise SystemExit("vssim sweep: --budget is for --method ocba")
    facilities = grid(
        args.advisors, args.inspection, args.general, args.express, args.mechanics, args.juniors
    )
    scenario = _scenario(args, facility=False)
    goal = OBJECTIVES[args.best]
    how = {"full": "", "race": ", racing", "ocba": ", OCBA"}[method]
    print(
        f"\nsweeping {len(facilities)} set-ups × up to {args.reps} days "
        f"({MODEL_NAMES[args.model]}{how}), best {goal.label.lower()} first\n"
    )
    results = sweep(
        facilities,
        args.model,
        scenario,
        args.seed,
        args.reps,
        args.best,
        args.jobs,
        _progress(args, "facility-days"),
        method=method,
        budget=args.budget,
    )
    show = [
        "advisors",
        "inspection_bays",
        "general_bays",
        "express_bays",
        *(["mechanics"] if args.mechanics else []),
        *(["juniors"] if any(args.juniors) else []),
        "staff",
        goal.kpi,
        f"{goal.kpi}_ci",
        "net_profit",
        "wait_entered",
        "completion_rate",
        *(["days"] if method != "full" else []),
        "contender",
    ]
    show = list(dict.fromkeys(show))
    print(results[show].head(args.top).round(2).to_string())
    tied = int(results["contender"].sum())
    print(
        f"\n{tied} of {len(results)} set-ups cannot be told apart from the best at 95%."
        + (" Raise --reps to narrow the field." if tied > 1 else "")
    )
    if method != "full":
        used, full = int(results["days"].sum()), len(results) * args.reps
        name = "Racing" if method == "race" else "OCBA"
        print(f"{name} simulated {used} of {full} facility-days ({100 * used / full:.0f}%).")
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        results.to_csv(args.save / "sweep.csv", index=False)
        print(f"\nwrote {args.save / 'sweep.csv'}")
    return 0


def cmd_sens(args: argparse.Namespace) -> int:
    if args.morris is not None:
        return _cmd_morris(args)
    scenario = _scenario(args)
    kpi = OBJECTIVES[args.kpi].kpi
    table = sensitivity(
        scenario,
        args.model,
        kpi,
        args.change,
        args.seed,
        args.reps,
        workers=args.jobs,
        progress=_progress(args, "variants"),
    )
    k = KPI[kpi]
    pct = f"{100 * args.change:g}%"
    print(
        f"\n{_describe(scenario)} · {MODEL_NAMES[args.model]} · {args.reps} paired days\n"
        f"{k.label}: {k.format(table.attrs['base'])} as assumed. Change when each assumption is:\n"
    )
    rows = [
        [label, k.format_ci(lo, lo_ci), k.format_ci(hi, hi_ci)]
        for label, lo, lo_ci, hi, hi_ci in zip(
            table["label"],
            table["low"].astype(float).tolist(),
            table["low_ci"].astype(float).tolist(),
            table["high"].astype(float).tolist(),
            table["high_ci"].astype(float).tolist(),
            strict=True,
        )
    ]
    print(pd.DataFrame(rows, columns=["", f"down {pct}", f"up {pct}"]).set_index("").to_string())
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.save / "sensitivity.csv", index=False)
        print(f"\nwrote {args.save / 'sensitivity.csv'}")
    return 0


def _cmd_morris(args: argparse.Namespace) -> int:
    if args.morris < 2:
        raise SystemExit("vssim sens: --morris needs at least 2 paths")
    scenario = _scenario(args)
    kpi = OBJECTIVES[args.kpi].kpi
    table = morris(
        scenario,
        args.model,
        kpi,
        args.change,
        args.seed,
        args.reps,
        args.morris,
        workers=args.jobs,
        progress=_progress(args, "points"),
    )
    k = KPI[kpi]
    pct = f"{100 * args.change:g}%"
    print(
        f"\n{_describe(scenario)} · {MODEL_NAMES[args.model]} · Morris, {args.morris} paths"
        f" × {args.reps} paired days\n"
        f"Change in {k.label.lower()} when each assumption goes from -{pct} to +{pct},"
        " with the others anywhere in that range:\n"
    )
    rows = [
        [label, k.format_ci(m, ci), k.format_delta(mu), k.format(sd)]
        for label, m, ci, mu, sd in zip(
            table["label"],
            table["mu_star"].astype(float).tolist(),
            table["mu_star_ci"].astype(float).tolist(),
            table["mu"].astype(float).tolist(),
            table["sigma"].astype(float).tolist(),
            strict=True,
        )
    ]
    print(
        pd.DataFrame(rows, columns=["", "size (mu*)", "direction (mu)", "spread (sigma)"])
        .set_index("")
        .to_string()
    )
    print(
        "\nA spread as big as the size: the effect depends on the other assumptions"
        " (an interaction or a curve)."
    )
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.save / "morris.csv", index=False)
        print(f"\nwrote {args.save / 'morris.csv'}")
    return 0


def cmd_config(args: argparse.Namespace) -> int:
    text = cfg.dumps(_scenario(args))
    if args.path:
        args.path.parent.mkdir(parents=True, exist_ok=True)
        args.path.write_text(text, encoding="utf-8")
        print(f"wrote {args.path}")
    else:
        sys.stdout.write(text)
    return 0


def cmd_fit(args: argparse.Namespace) -> int:
    from vssim.fit import fit

    try:
        frame = pd.read_csv(args.data)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError(f"cannot read {args.data}: {exc}") from exc
    base = cfg.load(args.config) if args.config else None
    result = fit(
        frame,
        args.arrived,
        args.started,
        args.finished,
        base,
        args.seen,
        args.gave_up,
        dayfirst=args.dayfirst,
    )
    print(result.summary(), file=sys.stderr if not args.out else sys.stdout)
    text = cfg.dumps(result.scenario)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        sys.stdout.write(text)
    return 0


def cmd_plate(args: argparse.Namespace) -> int:
    from vssim.plate import draw

    scenario = _scenario(args)
    path = draw([simulate(m, scenario, args.seed) for m in MODELS], args.path, args.caption)
    print(f"wrote {path}")
    return 0


def cmd_app(args: argparse.Namespace) -> int:
    import subprocess

    from vssim import dashboard

    settings = [f"--{key}={value}" for key, value in dashboard.SETTINGS.items()]
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        dashboard.__file__,
        *settings,
        f"--server.port={args.port}",
        f"--server.headless={str(args.headless).lower()}",
    ]
    try:
        return subprocess.call(command)
    except KeyboardInterrupt:
        return 0


COMMANDS = {
    "app": cmd_app,
    "day": cmd_day,
    "compare": cmd_compare,
    "stress": cmd_stress,
    "sweep": cmd_sweep,
    "sens": cmd_sens,
    "sensitivity": cmd_sens,
    "config": cmd_config,
    "fit": cmd_fit,
    "plate": cmd_plate,
}


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):  # Windows pipes default to a legacy code page
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        return COMMANDS[args.command](args)
    except ValueError as exc:  # includes ConfigError
        print(f"vssim: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:  # --save or --out somewhere that cannot be written
        print(f"vssim: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("vssim: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
