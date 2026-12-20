"""``vssim``: run the simulation from a terminal.

vssim day                     one day, both models, every KPI
vssim compare --reps 30       DES against hybrid over 30 paired days, with 95 % CIs
vssim sweep --general 4-8     search facilities for the best set-up
vssim plate docs/img/plate.png
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from vssim import __version__
from vssim import params as p
from vssim.engine import MODEL_NAMES, MODELS, Run, Scenario, simulate
from vssim.experiment import OBJECTIVES, compare, grid, sweep
from vssim.kpis import KPI, KPIS, kpis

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


def _scenario_args(parser: argparse.ArgumentParser, facility: bool = True) -> None:
    group = parser.add_argument_group("the day")
    if facility:
        d = p.Facility()
        group.add_argument(
            "-a",
            "--advisors",
            type=_positive_int,
            default=d.advisors,
            metavar="N",
            help=f"service advisors ({d.advisors})",
        )
        group.add_argument(
            "-i",
            "--inspection",
            type=_positive_int,
            default=d.inspection_bays,
            metavar="N",
            help=f"inspection bays ({d.inspection_bays})",
        )
        group.add_argument(
            "-g",
            "--general",
            type=_positive_int,
            default=d.general_bays,
            metavar="N",
            help=f"general repair bays ({d.general_bays})",
        )
        group.add_argument(
            "-e",
            "--express",
            type=_count,
            default=d.express_bays,
            metavar="N",
            help=f"express bays, 0 allowed ({d.express_bays})",
        )
    group.add_argument(
        "-H",
        "--hours",
        type=_positive_float,
        default=p.HORIZON / 60,
        metavar="H",
        help=f"hours the doors are open ({p.HORIZON / 60:g})",
    )
    group.add_argument(
        "-d",
        "--demand",
        type=_positive_float,
        default=1.0,
        metavar="X",
        help="arrival-rate multiplier: 1.2 is a busy day (1)",
    )
    group.add_argument(
        "-o",
        "--overtime",
        action="store_true",
        help="after closing, finish the work already inside",
    )
    group.add_argument("-s", "--seed", type=_count, default=p.SEED, help=f"random seed ({p.SEED})")


def _scenario(args: argparse.Namespace, facility: p.Facility | None = None) -> Scenario:
    facility = facility or p.Facility(args.advisors, args.inspection, args.general, args.express)
    return Scenario(
        facility=facility, horizon=args.hours * 60, demand=args.demand, overtime=args.overtime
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

    sw = sub.add_parser("sweep", help="try many set-ups and rank them")
    sw.add_argument(
        "-a",
        "--advisors",
        type=counts,
        default=[1, 2, 3],
        metavar="LIST",
        help="counts to try, e.g. 1,2 or 1-3 (1-3)",
    )
    sw.add_argument(
        "-i", "--inspection", type=counts, default=[1, 2, 3], metavar="LIST", help="(1-3)"
    )
    sw.add_argument(
        "-g", "--general", type=counts, default=[4, 5, 6, 7, 8], metavar="LIST", help="(4-8)"
    )
    sw.add_argument("-e", "--express", type=counts, default=[0, 1, 2], metavar="LIST", help="(0-2)")
    sw.add_argument(
        "-b",
        "--best",
        choices=sorted(OBJECTIVES),
        default="profit",
        help="what best means (profit)",
    )
    sw.add_argument("-m", "--model", choices=MODELS, default="hybrid")
    sw.add_argument("-r", "--reps", type=_positive_int, default=5, help="days per set-up (5)")
    sw.add_argument("-j", "--jobs", type=_positive_int, help="processes to use (every core)")
    sw.add_argument("-n", "--top", type=_positive_int, default=10, help="rows to print (10)")
    _scenario_args(sw, facility=False)
    sw.add_argument("--save", type=Path, metavar="DIR", help="write every result here as CSV")

    pl = sub.add_parser("plate", help="draw one day, both models, as a printed plate")
    pl.add_argument(
        "path",
        type=Path,
        nargs="?",
        default=Path("plate.png"),
        help="output file: .png, .svg or .pdf (plate.png)",
    )
    pl.add_argument("-c", "--caption", help="a line of italic text above the plate")
    _scenario_args(pl)
    return parser


# ─── Commands ──────────────────────────────────────────────────────────────────


def _kpi_table(results: dict[str, dict[str, float]]) -> str:
    rows = [[k.label, *(k.format(r[k.key]) for r in results.values())] for k in KPIS]
    frame = pd.DataFrame(rows, columns=["", *results.keys()]).set_index("")
    return frame.to_string()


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
    print(
        f"\n{scenario.facility.label()} · {scenario.horizon / 60:g} h · demand ×{scenario.demand:g} · seed {args.seed}\n"
    )
    print(_kpi_table(results))
    if args.save:
        for run in runs:
            _write_run(run, args.save)
        (args.save / "kpis.json").write_text(
            json.dumps(results, indent=2, allow_nan=True) + "\n", encoding="utf-8"
        )
        from vssim.plate import draw

        draw(runs, args.save / "plate.png")
        print(f"\nwrote {args.save}")
    return 0


def _pm(kpi: str, mean: float, half: float) -> str:
    return KPI[kpi].format_ci(mean, half)


def cmd_compare(args: argparse.Namespace) -> int:
    scenario = _scenario(args)
    table = compare(scenario, args.seed, args.reps)
    print(
        f"\n{scenario.facility.label()} · {args.reps} paired days from seed {args.seed} · mean ± 95% CI\n"
    )
    rows = []
    records: dict[str, dict[str, float]] = table.to_dict("index")  # type: ignore[assignment]
    for k in KPIS:
        r = records[k.key]
        sign = "+" if r["diff"] > 0 else ""
        diff = (
            ""
            if math.isnan(r["diff"])
            else f"{sign}{r['diff']:,.1f}" + (" *" if r["significant"] else "")
        )
        rows.append(
            [
                k.label,
                _pm(k.key, r["des"], r["des_ci"]),
                _pm(k.key, r["hybrid"], r["hybrid_ci"]),
                diff,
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


def cmd_sweep(args: argparse.Namespace) -> int:
    for name in ("advisors", "inspection", "general"):
        if min(getattr(args, name)) < 1:
            raise SystemExit(f"vssim sweep: --{name} needs counts of at least 1")
    facilities = grid(args.advisors, args.inspection, args.general, args.express)
    scenario = Scenario(horizon=args.hours * 60, demand=args.demand, overtime=args.overtime)
    goal = OBJECTIVES[args.best]
    print(
        f"\nsweeping {len(facilities)} facilities × {args.reps} days ({MODEL_NAMES[args.model]}), best {goal.label.lower()} first\n"
    )

    def progress(done: int, total: int) -> None:
        if args.verbose:
            log.info("%d/%d facilities", done, total)

    results = sweep(
        facilities,
        args.model,
        scenario,
        args.seed,
        args.reps,
        args.best,
        args.jobs,
        progress,
    )
    show = [
        "advisors",
        "inspection_bays",
        "general_bays",
        "express_bays",
        "staff",
        goal.kpi,
        f"{goal.kpi}_ci",
        "net_profit",
        "wait_total",
        "completion_rate",
        "renege_rate",
        "contender",
    ]
    show = list(dict.fromkeys(show))
    print(results[show].head(args.top).round(2).to_string())
    tied = int(results["contender"].sum())
    print(
        f"\n{tied} of {len(results)} facilities cannot be told apart from the best at 95% "
        f"(paired over {args.reps} days)."
        + (" Raise --reps to narrow the field." if tied > 1 else "")
    )
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        results.to_csv(args.save / "sweep.csv", index=False)
        print(f"\nwrote {args.save / 'sweep.csv'}")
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

    theme = [f"--{key}={value}" for key, value in dashboard.THEME.items()]
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        dashboard.__file__,
        *theme,
        f"--server.port={args.port}",
        f"--server.headless={str(args.headless).lower()}",
        "--browser.gatherUsageStats=false",
    ]
    try:
        return subprocess.call(command)
    except KeyboardInterrupt:
        return 0


COMMANDS = {
    "app": cmd_app,
    "day": cmd_day,
    "compare": cmd_compare,
    "sweep": cmd_sweep,
    "plate": cmd_plate,
}


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):  # legacy Windows consoles: never crash on "±"
            stream.reconfigure(errors="replace")
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        return COMMANDS[args.command](args)
    except ValueError as exc:
        print(f"vssim: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
