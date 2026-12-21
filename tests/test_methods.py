"""The statistical methods and the newer model features: control variates, OCBA,
Morris screening, the patience fit, bookings and waits for parts."""

from __future__ import annotations

import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from vssim import params as p
from vssim.cli import main
from vssim.engine import Scenario, simulate
from vssim.experiment import (
    CONTROL_FROM,
    KNOB,
    grid,
    interval,
    moments,
    morris,
    ocba,
    replicate,
    sweep,
)
from vssim.fit import fit_patience

D = p.DEFAULT
SMALL = Scenario(horizon=240)


class TestControlVariates:
    def test_a_known_driver_is_regressed_out(self) -> None:
        rng = np.random.default_rng(3)
        control = rng.poisson(20, 40).astype(float)
        values = 5.0 + 3.0 * control + rng.normal(0, 0.5, 40)
        _, plain_half = interval(values)
        mean, half = interval(values, control=control, expected=20.0)
        assert mean == pytest.approx(65.0, abs=0.5)  # read off at the known mean
        assert half < plain_half / 5

    def test_too_few_days_use_the_plain_mean(self) -> None:
        values = np.arange(CONTROL_FROM - 1, dtype=float)
        assert moments(values, values, 100.0) == moments(values)

    def test_a_constant_control_changes_nothing(self) -> None:
        values = np.arange(10, dtype=float)
        assert moments(values, np.ones(10), 1.0) == moments(values)


class TestOcba:
    def test_close_noisy_rivals_get_the_most(self) -> None:
        means = np.array([10.0, 9.0, 5.0, 9.0])
        spreads = np.array([0.0, 1.0, 1.0, 2.0])
        share = ocba(means, spreads, leader=0)
        assert share.sum() == pytest.approx(1.0)
        assert share[3] > share[1] > share[2]  # noisier, then closer, then far behind
        assert share[0] == pytest.approx(share.max())  # the leader keeps up with the busiest

    def test_sweep_spends_no_more_than_its_budget(self) -> None:
        facilities = grid([1, 2], [1], [3, 5], [0])
        result = sweep(facilities, "des", SMALL, reps=6, workers=1, method="ocba", budget=16)
        assert result["days"].sum() <= 16
        assert result["days"].between(3, 6).all()
        assert result.loc[0, "contender"]

    def test_finds_the_same_winner_as_the_full_sweep(self) -> None:
        facilities = grid([2], [2], [1, 6], [1])  # one bay or six: no contest
        full = sweep(facilities, "des", SMALL, reps=4, workers=1)
        smart = sweep(facilities, "des", SMALL, reps=4, workers=1, method="ocba")
        assert full.loc[0, "general_bays"] == smart.loc[0, "general_bays"]

    def test_an_objective_with_no_data_anywhere_spends_the_budget(self) -> None:
        # Nobody arrives, so every completion rate is NaN: nothing to rank on, no crash.
        nobody = Scenario(horizon=60.0, params=replace(D, arrivals=p.Arrivals(per_hour=1e-6)))
        facilities = [p.Facility(general_bays=g) for g in (1, 2, 3)]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = sweep(
                facilities,
                "des",
                nobody,
                reps=10,
                objective="completion",
                workers=1,
                method="ocba",
                budget=25,
            )
        assert result["days"].sum() == 25
        assert result["contender"].all()

    def test_no_data_shares_the_days_evenly(self) -> None:
        share = ocba(np.full(3, -np.inf), np.zeros(3), leader=0)
        np.testing.assert_allclose(share, 1 / 3)

    def test_bad_budget(self) -> None:
        with pytest.raises(ValueError, match="budget"):
            sweep(grid([1], [1], [3], [0]), reps=3, workers=1, method="ocba", budget=0)
        with pytest.raises(ValueError, match="method"):
            sweep(grid([1], [1], [3], [0]), reps=3, workers=1, method="best")  # type: ignore[arg-type]


class TestMorris:
    def test_a_linear_assumption_has_no_spread(self) -> None:
        """Profit falls one for one with wages, wherever the other assumptions are."""
        table = morris(
            SMALL,
            "des",
            "net_profit",
            0.2,
            reps=2,
            trajectories=3,
            knobs=["wages", "demand"],
            workers=1,
        )
        wages = table.set_index("knob").loc["wages"]
        bill = replicate("des", SMALL, reps=2)["wages"].mean()
        assert wages["mu"] == pytest.approx(-0.4 * bill, rel=1e-6)
        assert wages["mu_star"] == pytest.approx(0.4 * bill, rel=1e-6)
        assert wages["sigma"] == pytest.approx(0.0, abs=1e-6)
        assert table["mu_star"].is_monotonic_decreasing

    def test_costs_one_point_per_move_plus_one_per_path(self) -> None:
        calls: list[int] = []
        morris(
            SMALL,
            "des",
            reps=1,
            trajectories=2,
            knobs=["wages", "prices", "demand"],
            workers=1,
            progress=lambda done, total: calls.append(total),
        )
        assert calls[-1] == 2 * (3 + 1)

    def test_the_same_seed_gives_the_same_screen(self) -> None:
        def run() -> object:
            return morris(SMALL, "des", reps=1, trajectories=2, knobs=["demand"], workers=1)

        assert run().equals(run())  # type: ignore[attr-defined]

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"trajectories": 1}, "trajectories"),
            ({"knobs": ["nonsense"]}, "unknown"),
            ({"knobs": []}, "no assumptions"),
            ({"change": 1.5}, "change"),
            ({"kpi": "nonsense"}, "KPI"),
        ],
    )
    def test_bad_arguments(self, kwargs: dict[str, object], match: str) -> None:
        with pytest.raises(ValueError, match=match):
            morris(SMALL, reps=1, workers=1, **kwargs)  # type: ignore[arg-type]


class TestPatienceFit:
    @pytest.mark.parametrize("truth", [0.5, 2.0])
    def test_recovers_a_known_factor(self, truth: float) -> None:
        c = D.customers
        rng = np.random.default_rng(int(truth * 10))
        kinds = rng.choice(len(c.personalities), 800, p=c.shares)
        patience = np.array([c.personalities[k].patience.draw(rng) * truth for k in kinds])
        wait = rng.exponential(45.0, len(patience))
        fitted, result = fit_patience(patience[patience < wait], wait[patience >= wait], c)
        assert result.low <= truth <= result.high
        assert result.factor == pytest.approx(truth, rel=0.1)
        assert fitted.personalities[0].patience.mean == pytest.approx(
            c.personalities[0].patience.mean * result.factor, abs=0.01
        )

    def test_needs_some_who_gave_up(self) -> None:
        with pytest.raises(ValueError, match="at least 5"):
            fit_patience(np.array([3.0]), np.array([1.0, 2.0]), D.customers)

    def test_waits_no_factor_can_explain_are_refused(self) -> None:
        """Waits of years: the fit used to stop at the search's edge, ×100, and report it."""
        with pytest.raises(ValueError, match="×100"):
            fit_patience(np.full(10, 1e7), np.full(10, 5.0), D.customers)

    def test_very_short_patience_keeps_its_size(self) -> None:
        quick = p.Customers(
            personalities=(p.Personality("Quick", 1.0, p.LogNormal(0.3, 0.1), 3, 0.01),)
        )
        rng = np.random.default_rng(3)
        gave_up = np.array([quick.personalities[0].patience.draw(rng) / 50 for _ in range(40)])
        fitted, result = fit_patience(gave_up, gave_up / 2, quick)
        assert fitted.personalities[0].patience.mean == pytest.approx(0.3 * result.factor, rel=1e-3)


class TestBookingsAndParts:
    def test_booked_customers_turn_up_and_never_drive_past(self) -> None:
        params = replace(D, bookings=p.Bookings(per_day=8, no_show=0.0))
        v = simulate("hybrid", Scenario(demand=4.0, params=params), seed=4).visits
        booked = v[v["booked"]]
        assert len(booked) == 8
        assert not (booked["outcome"] == "balked").any()

    def test_no_show_rate_is_honoured_on_average(self) -> None:
        params = replace(D, bookings=p.Bookings(per_day=10, no_show=0.5))
        shown = [
            simulate("des", Scenario(params=params), seed=s).visits["booked"].sum()
            for s in range(30)
        ]
        assert np.mean(shown) == pytest.approx(5.0, abs=1.0)

    def test_parts_waits_follow_their_share(self) -> None:
        def delays(share: float) -> np.ndarray:
            params = replace(D, jobs=replace(D.jobs, parts_wait_share=share))
            return simulate("des", Scenario(params=params), seed=1).visits["parts_delay"].to_numpy()

        assert (delays(0.0) == 0).all()
        assert (delays(1.0) > 0).any()

    def test_waiting_for_parts_holds_the_bay(self) -> None:
        def done(share: float) -> int:
            params = replace(D, jobs=replace(D.jobs, parts_wait_share=share))
            run = simulate("des", Scenario(params=params), seed=2)
            return int((run.visits["outcome"] == "completed").sum())

        assert done(1.0) < done(0.0)


class TestCli:
    def test_sweep_with_ocba(self, capsys: pytest.CaptureFixture[str]) -> None:
        argv = ["sweep", "-a", "1", "-i", "1", "-g", "3,4", "-e", "0", "-r", "4", "-j", "1"]
        assert main([*argv, "--method", "ocba", "--hours", "4"]) == 0
        assert "OCBA simulated" in capsys.readouterr().out

    def test_sweep_refuses_mixed_methods(self) -> None:
        with pytest.raises(SystemExit, match="cannot go with"):
            main(["sweep", "--fast", "--method", "ocba"])
        with pytest.raises(SystemExit, match="budget"):
            main(["sweep", "--budget", "5"])

    def test_sens_with_morris(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(["sens", "--morris", "2", "-r", "1", "-j", "1", "--hours", "4"]) == 0
        out = capsys.readouterr().out
        assert "Morris, 2 paths" in out and KNOB["wages"].label in out

    def test_juniors_from_a_file_survive_the_options(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        centre = tmp_path / "centre.toml"
        centre.write_text("[centre]\nmechanics = 4\njuniors = 1\n", encoding="utf-8")
        assert main(["day", "-c", str(centre), "-g", "6"]) == 0
        assert "4 mechanics · 1 junior" in capsys.readouterr().out
        assert main(["day", "-M", "3", "-J", "2"]) == 0
        assert "3 mechanics · 2 juniors" in capsys.readouterr().out

    def test_sweep_tries_juniors(self, capsys: pytest.CaptureFixture[str]) -> None:
        argv = ["sweep", "-a", "1", "-i", "1", "-g", "3", "-e", "1", "-r", "1", "-j", "1"]
        assert main([*argv, "-M", "2", "-J", "0-1", "--hours", "4"]) == 0
        assert "juniors" in capsys.readouterr().out
        with pytest.raises(SystemExit, match="beside a pool"):
            main([*argv, "-J", "1"])


class TestDashboard:
    @pytest.mark.slow
    def test_new_controls_run(self) -> None:
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=240)
        app.run()
        assert not app.exception, app.exception
        app.slider(key="hours").set_value(4)
        app.slider(key="reps").set_value(2)
        app.number_input(key="bookings_per_day").set_value(4)
        app.slider(key="parts_share").set_value(0.3)
        app.slider(key="absence_rate").set_value(0.1)
        app.run()
        assert not app.exception, app.exception

        for key, value in (
            ("sweep_advisors", (1, 2)),
            ("sweep_inspection", (1, 1)),
            ("sweep_general", (4, 5)),
            ("sweep_express", (0, 1)),
            ("sweep_reps", 4),
        ):
            app.slider(key=key).set_value(value)
        app.selectbox(key="sweep_method").set_value("ocba")
        app.button(key="sweep_run").click().run()
        assert not app.exception, app.exception
        _, results = app.session_state["sweep_result"]
        assert results["days"].sum() <= len(results) * 3  # half of 8 × 4 is the first round

        app.radio(key="sens_method").set_value("morris").run()
        app.slider(key="sens_paths").set_value(4)
        app.slider(key="sens_reps").set_value(2)
        app.button(key="sens_run").click().run()
        assert not app.exception, app.exception
        assert app.session_state["morris_result"].attrs["trajectories"] == 4

    @pytest.mark.slow
    def test_a_centre_file_fills_the_new_controls(self) -> None:
        from streamlit.testing.v1 import AppTest

        def page() -> None:
            from dataclasses import replace

            import streamlit as st

            from vssim import params as p
            from vssim.dashboard import _load_centre, _with_extras
            from vssim.engine import Scenario

            d = p.DEFAULT
            params = replace(
                d,
                bookings=p.Bookings(per_day=6, no_show=0.2, first_in_line=False),
                jobs=replace(d.jobs, parts_wait_share=0.25),
                times=replace(d.times, parts_wait=p.LogNormal(60.0, 45.0)),
                absences=p.Absences(0.05),
            )
            _load_centre(Scenario(params=params))
            st.session_state["back"] = _with_extras(d, st.session_state) == params

        app = AppTest.from_function(page, default_timeout=60)
        app.run()
        assert not app.exception, app.exception
        assert app.session_state["back"]
        assert app.session_state["bookings_per_day"] == 6
        assert app.session_state["absence_rate"] == 0.05
