"""KPIs, replications, the sweep, the CLI and the dashboard."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from vssim import params as p
from vssim.cli import counts, main
from vssim.engine import Scenario, simulate
from vssim.experiment import compare, grid, interval, replicate, sweep
from vssim.kpis import KPI, KPIS, kpis

D = p.DEFAULT

SMALL = Scenario(horizon=240)


class TestKpis:
    def test_every_kpi_is_reported(self) -> None:
        assert set(kpis(simulate("hybrid", SMALL))) == {k.key for k in KPIS}

    def test_rates_are_shares_of_arrivals(self) -> None:
        k = kpis(simulate("des", SMALL, seed=4))
        assert k["completion_rate"] == pytest.approx(100 * k["completed"] / k["arrivals"])
        assert k["net_profit"] == pytest.approx(k["revenue"] - k["wages"] - k["bay_costs"])
        assert k["net_value"] == pytest.approx(k["net_profit"] - k["goodwill"])

    def test_goodwill_prices_walkouts_and_long_waits(self) -> None:
        run = simulate("des", SMALL, seed=4)
        k, g = kpis(run), D.goodwill
        done = run.visits[run.visits["outcome"] == "completed"]
        waited = np.minimum(1, done["queued"] / 60 * g.lost_per_hour_waited).sum()
        expected = k["balked"] * g.lost_if_balked + k["reneged"] * g.lost_if_reneged + waited
        assert k["customers_lost"] == pytest.approx(expected)
        assert k["goodwill"] == pytest.approx(expected * g.lifetime_value)

    def test_wait_entered_counts_everyone_who_came_in(self) -> None:
        run = simulate("hybrid", seed=3)
        v = run.visits
        entered = v[v["outcome"] != "balked"]
        assert kpis(run)["wait_entered"] == pytest.approx(entered["queued"].mean())
        gave_up = v[v["outcome"] == "reneged"]
        served = gave_up[["wait_advisor", "wait_inspection"]].fillna(0).sum(axis=1)
        np.testing.assert_allclose(gave_up["queued"], served + gave_up["gave_up_after"])

    def test_wages_and_bay_costs_follow_the_clock(self) -> None:
        params = replace(D, money=replace(D.money, bay_per_hour=10.0))
        run = simulate("des", Scenario(p.Facility(1, 1, 2, 1), horizon=120, params=params))
        k = kpis(run)
        m = D.money
        assert k["wages"] == pytest.approx(
            2 * (m.wage_advisor + m.wage_inspector + 3 * m.wage_mechanic)
        )
        assert k["bay_costs"] == pytest.approx(2 * 10.0 * 3)

    def test_total_wait_is_per_visit(self) -> None:
        run = simulate("des", seed=8)
        done = run.visits[run.visits["outcome"] == "completed"]
        expected = (done["wait_advisor"] + done["wait_inspection"] + done["wait_bay"]).mean()
        assert kpis(run)["wait_total"] == pytest.approx(expected)

    def test_total_wait_counts_the_mechanic_wait_once(self) -> None:
        """With a pool, the wait for a mechanic used to be added to all three stage
        waits before they were summed, so it counted three times."""
        run = simulate("des", Scenario(p.Facility(2, 2, 5, 1, mechanics=3)), seed=1)
        done = run.visits[run.visits["outcome"] == "completed"]
        assert done["wait_mechanic"].fillna(0.0).mean() > 1.0  # the case in question
        stages = done[["wait_advisor", "wait_inspection", "wait_bay", "wait_mechanic"]]
        expected = stages.fillna({"wait_mechanic": 0.0}).sum(axis=1).mean()
        assert kpis(run)["wait_total"] == pytest.approx(expected)

    def test_an_empty_day_reports_nan_not_zero(self) -> None:
        k = kpis(simulate("des", Scenario(horizon=0.5), seed=0))
        assert k["arrivals"] == 0
        assert math.isnan(k["wait_total"]) and math.isnan(k["completion_rate"])

    def test_formatting(self) -> None:
        assert KPI["net_profit"].format(-1234.4) == "-$1,234"
        assert KPI["completion_rate"].format(12.345) == "12.3%"
        assert KPI["wait_bay"].format(float("nan")) == "—"
        assert KPI["wait_bay"].format_ci(10, 1.25) == "10.0 ± 1.2 min"
        assert KPI["wages"].format_ci(3500, 0) == "$3,500"


class TestStatistics:
    def test_interval_matches_scipy(self) -> None:
        x = np.array([3.0, 5.0, 4.0, 6.0, 7.0])
        mean, half = interval(x)
        lo, hi = stats.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=stats.sem(x))
        assert mean == pytest.approx(x.mean())
        assert half == pytest.approx((hi - lo) / 2)

    @pytest.mark.parametrize("level", [0.8, 0.99, 0.995])
    def test_interval_at_other_levels_matches_scipy(self, level: float) -> None:
        x = np.array([3.0, 5.0, 4.0, 6.0, 7.0])
        _, half = interval(x, level)
        lo, hi = stats.t.interval(level, len(x) - 1, loc=x.mean(), scale=stats.sem(x))
        assert half == pytest.approx((hi - lo) / 2)

    def test_holm_steps_down(self) -> None:
        from vssim.experiment import holm

        # sorted: .005 <= .05/4, .01 <= .05/3, .03 > .05/2: stop there
        assert holm([0.01, 0.04, 0.03, 0.005]) == [True, False, False, True]
        assert holm([0.2, 0.3]) == [False, False]
        assert holm([]) == []

    def test_p_worse_is_the_paired_t_test(self) -> None:
        from vssim.experiment import _p_worse

        x = np.array([3.0, 5.0, 4.0, 6.0, 7.0])
        assert _p_worse(x) == pytest.approx(stats.ttest_1samp(x, 0.0).pvalue)
        assert _p_worse(-x) == 1.0  # the rival is better: never "worse"
        assert _p_worse(np.array([2.0, 2.0, 2.0])) == 0.0
        assert _p_worse(np.array([1.0])) == 1.0

    def test_interval_edge_cases(self) -> None:
        assert all(math.isnan(v) for v in interval([]))
        assert interval([2.0])[0] == 2.0 and math.isnan(interval([2.0])[1])
        assert interval([1.0, math.nan, 3.0])[0] == 2.0

    def test_replications_are_indexed_by_seed(self) -> None:
        days = replicate("des", SMALL, seed=10, reps=3)
        assert list(days.index) == [10, 11, 12]
        with pytest.raises(ValueError):
            replicate("des", SMALL, reps=0)

    def test_compare_pairs_the_models(self) -> None:
        table = compare(SMALL, seed=1, reps=4)
        assert list(table.index) == [k.key for k in KPIS]
        # Same arrivals in both models, so the paired difference is exactly zero.
        assert table.loc["arrivals", "diff"] == 0
        assert not table.loc["arrivals", "significant"]


class TestSweep:
    def test_grid(self) -> None:
        assert len(grid([1, 2], [1], [4, 5, 6], [0, 1])) == 12
        with pytest.raises(ValueError):
            grid([], [1], [1], [1])
        with pytest.raises(ValueError):
            grid([0], [1], [1], [1])

    def test_ranks_best_first_and_flags_contenders(self) -> None:
        facilities = grid([1, 2], [2], [4, 7], [1])
        out = sweep(facilities, "des", SMALL, reps=3, objective="completion", workers=1)
        assert len(out) == 4
        assert out["completion_rate"].is_monotonic_decreasing
        assert out.loc[0, "contender"] and out.loc[0, "gap"] == 0
        assert (out["gap"].dropna() >= -1e-9).all()

    def test_minimising_objective(self) -> None:
        out = sweep(
            grid([1, 3], [1, 3], [5], [1]), "hybrid", SMALL, reps=2, objective="wait", workers=1
        )
        assert out["wait_entered"].is_monotonic_increasing

    def test_processes_and_inline_agree(self) -> None:
        facilities = grid([1, 2], [1], [5], [0])
        inline = sweep(facilities, "des", SMALL, reps=2, workers=1)
        pooled = sweep(facilities, "des", SMALL, reps=2, workers=2)
        pd.testing.assert_frame_equal(inline, pooled)

    def test_progress_and_errors(self) -> None:
        seen: list[tuple[int, int]] = []
        sweep(
            grid([1], [1], [5], [0, 1]),
            "des",
            SMALL,
            reps=1,
            workers=1,
            progress=lambda d, t: seen.append((d, t)),
        )
        assert seen == [(1, 2), (2, 2)]
        with pytest.raises(ValueError):
            sweep([], "des")
        with pytest.raises(ValueError):
            sweep(grid([1], [1], [5], [0]), objective="speed")


class TestCli:
    def test_counts(self) -> None:
        assert counts("1,3-5, 8") == [1, 3, 4, 5, 8]
        for bad in ("", "a", "5-3", "-1"):
            with pytest.raises(Exception):  # noqa: B017 - argparse raises its own type
                counts(bad)

    def test_day_writes_everything(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert main(["day", "--hours", "3", "--express", "0", "--save", str(tmp_path)]) == 0
        assert "Completion rate" in capsys.readouterr().out
        for name in ("des_visits.csv", "hybrid_trace.csv", "kpis.json", "plate.png"):
            assert (tmp_path / name).stat().st_size > 0
        assert set(json.loads((tmp_path / "kpis.json").read_text())) == {"DES", "Hybrid"}

    def test_compare_and_sweep(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(["compare", "--reps", "3", "--hours", "3", "--save", str(tmp_path)]) == 0
        assert (
            main(
                [
                    "sweep",
                    "--advisors",
                    "1-2",
                    "--inspection",
                    "1",
                    "--general",
                    "5",
                    "--express",
                    "1",
                    "--reps",
                    "2",
                    "--hours",
                    "3",
                    "--jobs",
                    "1",
                    "--save",
                    str(tmp_path),
                ]
            )
            == 0
        )
        out = capsys.readouterr().out
        assert "Hybrid - DES" in out and "cannot be told apart" in out
        assert (tmp_path / "compare.csv").exists() and (tmp_path / "sweep.csv").exists()

    def test_plate(self, tmp_path: Path) -> None:
        assert main(["plate", str(tmp_path / "p.svg"), "--hours", "2", "--caption", "a test"]) == 0
        assert (tmp_path / "p.svg").read_text(encoding="utf-8").startswith("<?xml")

    def test_a_plate_in_an_unknown_format_fails_cleanly(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        import matplotlib.pyplot as plt

        before = len(plt.get_fignums())
        assert main(["plate", str(tmp_path / "p.xyz"), "--hours", "2"]) == 2
        assert "xyz" in capsys.readouterr().err
        assert len(plt.get_fignums()) == before  # the figure was closed, not leaked

    def test_short_flags(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert (
            main(
                [
                    "day",
                    "-a",
                    "3",
                    "-g",
                    "6",
                    "-e",
                    "0",
                    "-H",
                    "2",
                    "-d",
                    "0.5",
                    "-o",
                    "-s",
                    "7",
                    "-m",
                    "des",
                ]
            )
            == 0
        )
        assert "3 advisors" in capsys.readouterr().out

    def test_bad_input_exits_cleanly(self) -> None:
        with pytest.raises(SystemExit):
            main(["day", "--advisors", "0"])
        with pytest.raises(SystemExit):
            main(["sweep", "--advisors", "0"])


def test_dashboard_renders() -> None:
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=180)
    app.run()
    assert not app.exception, app.exception
    assert len(app.tabs) == 8 and len(app.metric) == 4

    app.slider(key="hours").set_value(4)
    app.slider(key="reps").set_value(3)
    app.number_input(key="express_bays").set_value(0)
    app.run()
    assert not app.exception, app.exception

    for key, value in (
        ("sweep_advisors", (1, 2)),
        ("sweep_inspection", (1, 1)),
        ("sweep_general", (4, 5)),
        ("sweep_express", (0, 1)),
        ("sweep_reps", 2),
    ):
        app.slider(key=key).set_value(value)
    app.button(key="sweep_run").click().run()
    assert not app.exception, app.exception
    objective, results = app.session_state["sweep_result"]
    assert objective == "profit" and len(results) == 8

    app.button(key="use_best").click().run()
    assert not app.exception, app.exception
    assert app.session_state["advisors"] == int(results.iloc[0]["advisors"])

    app.number_input(key="mechanics").set_value(4)
    app.run()
    assert not app.exception, app.exception
    assert "4 mechanics" in " ".join(c.value for c in app.caption)

    app.slider(key="sens_reps").set_value(2)
    app.button(key="sens_run").click().run()
    assert not app.exception, app.exception
    assert app.session_state["sens_result"].attrs["kpi"] == "net_profit"

    app.multiselect(key="stress_levels").set_value([0.5, 2.0])
    app.slider(key="stress_reps").set_value(2)
    app.button(key="stress_run").click().run()
    assert not app.exception, app.exception
    assert sorted(app.session_state["stress_result"]["demand"].unique()) == [0.5, 2.0]


def test_app_settings_match_the_config_file() -> None:
    """`vssim app` and `streamlit run app.py` must start the same dashboard."""
    import tomllib

    from vssim.dashboard import SETTINGS

    root = Path(__file__).parents[1]
    config = tomllib.loads((root / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    flat = {
        f"{section}.{key}": str(value).lower() if isinstance(value, bool) else str(value)
        for section, values in config.items()
        for key, value in values.items()
    }
    assert flat == SETTINGS


def test_page_script_prints_nothing_by_accident() -> None:
    """With Streamlit's magic, a bare string in the page script lands on the page."""
    import ast

    from vssim import dashboard

    tree = ast.parse(Path(dashboard.__file__).read_text(encoding="utf-8"))
    strays = [
        node.lineno
        for node in tree.body[1:]  # the module docstring is the one string allowed
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
    ]
    assert strays == []


@pytest.mark.parametrize(
    ("key", "value", "text"),
    [
        ("net_profit", 1204.4, "+$1,204"),
        ("net_profit", -50.0, "-$50"),
        ("renege_rate", 2.06, "+2.1 pp"),
        ("wait_bay", -3.54, "-3.5 min"),
        ("completed", 0.0, "+0.0"),
        ("completed", math.nan, "—"),
    ],
)
def test_differences_carry_their_unit(key: str, value: float, text: str) -> None:
    assert KPI[key].format_delta(value) == text


def test_app_starts_streamlit_with_the_dashboard_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess

    from vssim.cli import main
    from vssim.dashboard import SETTINGS

    seen: list[list[str]] = []
    monkeypatch.setattr(subprocess, "call", lambda command: seen.append(command) or 0)
    assert main(["app", "-p", "8600", "--headless"]) == 0
    (command,) = seen
    assert command[1:4] == ["-m", "streamlit", "run"]
    assert command[4].endswith("dashboard.py")
    assert "--server.port=8600" in command and "--server.headless=true" in command
    assert all(f"--{k}={v}" in command for k, v in SETTINGS.items())


@pytest.mark.slow
def test_a_centre_file_beyond_the_sidebar_is_fitted_not_fatal() -> None:
    from streamlit.testing.v1 import AppTest

    def page() -> None:
        import streamlit as st

        from vssim import params as p
        from vssim.dashboard import _load_centre
        from vssim.engine import Scenario

        if "loaded" not in st.session_state:
            big = Scenario(p.Facility(general_bays=40), horizon=90.0, demand=5.0)
            st.session_state["loaded"] = _load_centre(big)
        st.number_input("General bays", 1, 30, key="general_bays")
        st.slider("Hours open", 2, 24, key="hours")
        st.slider("Demand", 0.25, 3.0, key="demand")

    app = AppTest.from_function(page, default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    assert app.session_state["general_bays"] == 30
    assert app.session_state["hours"] == 2
    assert app.session_state["demand"] == 3.0
    notes = app.session_state["loaded"]
    assert any("general bays 40 → 30" in n for n in notes)
    assert any("demand 5 → 3" in n for n in notes)


@pytest.mark.slow
def test_a_day_too_big_to_simulate_is_reported_not_fatal() -> None:
    """A centre file's rate that is fine as written, but too much at 24 hours and ×3."""
    from streamlit.testing.v1 import AppTest

    def page() -> None:
        import streamlit as st

        from vssim import params as p
        from vssim.dashboard import _sidebar

        st.session_state.setdefault("params", p.Params(arrivals=p.Arrivals(per_hour=10_000)))
        st.session_state.setdefault("hours", 24)
        st.session_state.setdefault("demand", 3.0)
        _sidebar()
        st.session_state["reached"] = True

    app = AppTest.from_function(page, default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    assert any("could arrive" in e.value for e in app.error)
    assert "reached" not in app.session_state  # the page stops rather than simulate


@pytest.mark.slow
@pytest.mark.parametrize("tab", ["matters", "pressure"])
def test_an_analysis_that_cannot_run_is_reported_not_fatal(tab: str) -> None:
    from streamlit.testing.v1 import AppTest

    def page(tab: str) -> None:
        from dataclasses import replace

        from vssim import params as p
        from vssim.dashboard import _under_pressure, _what_matters
        from vssim.engine import Scenario

        d = p.DEFAULT
        # Valid as it stands, but decay ×1.5 passes its limit of 1, and demand ×4 puts
        # 1.2 million arrivals through four hours. Both are found before anything runs.
        cross = tuple(replace(q, decay=0.9) for q in d.customers.personalities)
        params = replace(
            d,
            customers=replace(d.customers, personalities=cross),
            arrivals=p.Arrivals(per_hour=50_000.0),
        )
        scenario = Scenario(horizon=240.0, params=params)
        if tab == "matters":
            _what_matters(scenario, 1)
        else:
            _under_pressure(scenario, 1)

    app = AppTest.from_function(page, default_timeout=60, kwargs={"tab": tab})
    app.run()
    assert not app.exception, app.exception
    if tab == "matters":
        app.slider(key="sens_x").set_value(0.5)
        app.button(key="sens_run").click().run()
    else:
        app.multiselect(key="stress_levels").set_value([1.0, 4.0])
        app.button(key="stress_run").click().run()
    assert not app.exception, app.exception
    assert app.error, "the reason should be shown"


def test_a_pool_that_breaks_part_way_finishes_inline_without_repeating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Results already in hand are kept and reported once: a sweep counts its
    budget of days from them, so reporting twice would end it early."""
    import concurrent.futures as cf

    from vssim import experiment

    class Breaks:
        def __init__(self, max_workers: int) -> None:
            pass

        def __enter__(self) -> Breaks:
            return self

        def __exit__(self, *exc: object) -> None:
            pass

        def map(self, job, items):  # type: ignore[no-untyped-def]
            yield job(items[0])
            yield job(items[1])
            raise cf.process.BrokenProcessPool("a worker died")

    monkeypatch.setattr(experiment.cf, "ProcessPoolExecutor", Breaks)
    calls: list[int] = []
    seen: list[int] = []

    def square(x: int) -> int:
        calls.append(x)
        return x * x

    assert experiment._map(square, [1, 2, 3, 4], workers=4, done=seen.append) == [1, 4, 9, 16]
    assert calls == [1, 2, 3, 4]
    assert seen == [1, 4, 9, 16]
