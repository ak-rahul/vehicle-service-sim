"""Shifts, the mechanic pool, centre files, fitting to data, racing, sensitivity, stress."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vssim import config as cfg
from vssim import params as p
from vssim.cli import main
from vssim.engine import Scenario, absences, simulate
from vssim.experiment import KNOB, KNOBS, facility_of, grid, sensitivity, stress, sweep
from vssim.fit import fit
from vssim.kpis import kpis

D = p.DEFAULT
SMALL = Scenario(horizon=240)
EXAMPLES = Path(__file__).parents[1] / "examples"


class TestShifts:
    def test_rota_lists_every_change(self) -> None:
        s = Scenario(shifts=(p.Shift("advisors", 0, 2, 3), p.Shift("advisors", 2, 3, 1)))
        assert s.rota("advisors") == [(0.0, 3), (120.0, 1), (180.0, 2)]
        assert s.capacity("advisors") == 3
        assert s.rota("general_bays") == [(0.0, 5)]

    def test_someone_off_sick_is_missed_only_while_on_the_rota(self) -> None:
        """Person k is on duty whenever more than k are. Someone who works only on
        a shift used to be taken off the regular level for the whole day too."""
        s = Scenario(p.Facility(advisors=1), shifts=(p.Shift("advisors", 0, 2, 3),))
        assert s.rota("advisors", off_sick=(2,)) == [(0.0, 2), (120.0, 1)]
        assert s.rota("advisors", off_sick=(0,)) == [(0.0, 2), (120.0, 0)]
        assert s.rota("advisors", off_sick=(1, 2)) == [(0.0, 1)]
        assert s.staffed_minutes("advisors", s.horizon, off_sick=(2,)) == pytest.approx(
            2 * 120.0 + (s.horizon - 120.0)
        )

    def test_a_shift_does_not_change_who_of_the_regulars_is_off(self) -> None:
        """Absences were drawn over the most ever on duty and all taken off the
        regulars, so a short peak shift made the rest of the day worse."""
        params = replace(D, absences=p.Absences(0.2))
        pool = p.Facility(mechanics=2)
        plain = Scenario(pool, params=params)
        peak = Scenario(pool, params=params, shifts=(p.Shift("mechanics", 3, 4, 6),))
        for seed in range(200):
            regulars = [k for k in absences(peak, seed).get("mechanics", ()) if k < 2]
            assert regulars == list(absences(plain, seed).get("mechanics", ()))
            assert peak.rota("mechanics", absences(peak, seed).get("mechanics", ()))[0] == (
                0.0,
                2 - len(regulars),
            )

    def test_overlapping_shifts_are_refused(self) -> None:
        with pytest.raises(ValueError, match="overlap"):
            Scenario(shifts=(p.Shift("advisors", 0, 2, 3), p.Shift("advisors", 1, 3, 1)))

    def test_a_mechanics_shift_needs_a_pool(self) -> None:
        with pytest.raises(ValueError, match="separate pool"):
            Scenario(shifts=(p.Shift("mechanics", 0, 1, 1),))

    def test_staff_on_duty_follow_the_rota(self) -> None:
        s = Scenario(horizon=240, shifts=(p.Shift("advisors", 1, 2, 4),))
        trace = simulate("des", s, seed=1).trace.set_index("time")
        assert (trace.loc[:59, "on_Advisor"] == 2).all()
        assert (trace.loc[60:119, "on_Advisor"] == 4).all()
        assert (trace.loc[:, "busy_Advisor"] <= trace.loc[:, "on_Advisor"]).all()

    def test_staff_finish_the_job_in_hand_before_a_break(self) -> None:
        # Every general bay is busy with a two-hour repair when the break starts,
        # so nobody can actually leave until a repair finishes.
        s = Scenario(horizon=300, shifts=(p.Shift("general_bays", 2, 2.5, 1),))
        trace = simulate("des", s, seed=0).trace.set_index("time")
        window = trace.loc[120:149]
        assert (window["busy_General"] <= window["on_General"]).all()
        assert window["on_General"].iloc[0] > 1  # still at work on the first minute

    def test_a_closed_desk_serves_nobody(self) -> None:
        s = Scenario(horizon=180, shifts=(p.Shift("advisors", 0, 1, 0),))
        run = simulate("des", s, seed=2)
        served = run.visits.dropna(subset=["wait_advisor"])
        starts = served["arrived"] + served["wait_advisor"]
        assert (starts >= 60 - 1e-9).all()

    def test_wages_are_paid_for_hours_on_duty(self) -> None:
        extra = Scenario(horizon=120, shifts=(p.Shift("advisors", 0, 1, 3),))
        k = kpis(simulate("des", extra, seed=0))
        base = kpis(simulate("des", replace(extra, shifts=()), seed=0))
        assert k["wages"] - base["wages"] == pytest.approx(D.money.wage_advisor)

    def test_an_express_bay_off_duty_sends_small_jobs_to_general(self) -> None:
        s = Scenario(horizon=240, shifts=(p.Shift("express_bays", 0, 4, 0),))
        v = simulate("des", s, seed=5).visits
        assert not (v["bay"] == "Express").any()
        assert (v.loc[v["express"], "bay"].dropna() == "General").all()


class TestMechanics:
    def test_bays_wait_for_a_mechanic(self) -> None:
        tight = Scenario(p.Facility(general_bays=6, mechanics=2), horizon=300)
        run = simulate("des", tight, seed=3)
        k = kpis(run)
        assert k["wait_mechanic"] > 0
        assert run.trace["busy_Mechanic"].max() <= 2
        assert k["wages"] == pytest.approx(
            5 * (2 * D.money.wage_advisor + 2 * D.money.wage_inspector + 2 * D.money.wage_mechanic)
        )

    def test_a_mechanic_per_bay_matches_the_merged_model(self) -> None:
        # With as many mechanics as bays, no bay ever waits for one.
        f = p.Facility()
        pooled = simulate("des", Scenario(replace(f, mechanics=f.bays), horizon=300), seed=4)
        merged = simulate("des", Scenario(f, horizon=300), seed=4)
        assert pooled.visits["wait_mechanic"].fillna(0).max() == 0
        cols = ["outcome", "wait_advisor", "wait_inspection", "wait_bay"]
        pd.testing.assert_frame_equal(pooled.visits[cols], merged.visits[cols])

    def test_nobody_leaves_a_bay_once_in_it(self) -> None:
        run = simulate("hybrid", Scenario(p.Facility(mechanics=1), horizon=300), seed=6)
        assert not (run.visits.query("outcome == 'reneged'")["stage"] == "Mechanic").any()


class TestCentreFile:
    def test_round_trip(self) -> None:
        s = Scenario(
            p.Facility(3, 1, 6, 0, mechanics=5),
            horizon=480,
            demand=1.3,
            overtime=True,
            shifts=(p.Shift("mechanics", 4, 5, 3),),
            params=replace(D, money=replace(D.money, price_general_hourly=132.0)),
        )
        assert cfg.loads(cfg.dumps(s)) == s
        assert cfg.loads(cfg.dumps(Scenario())) == Scenario()

    def test_a_partial_file_keeps_the_defaults(self) -> None:
        s = cfg.loads("[centre]\ngeneral_bays = 7\n[money]\nwage_mechanic = 35\n")
        assert s.facility == p.Facility(general_bays=7)
        assert s.params.money.wage_mechanic == 35
        assert s.params.times == D.times

    def test_custom_personalities(self) -> None:
        s = cfg.loads(
            """
            [[customers.personalities]]
            name = "Everyone"
            share = 1
            patience = { mean = 40, std = 5 }
            balk_at = 4
            decay = 0.01
            """
        )
        assert s.params.customers.names == ("Everyone",)
        run = simulate("hybrid", replace(s, horizon=120), seed=1)
        assert set(run.visits["personality"]) == {"Everyone"}

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("[centre]\nadvisor = 3", "unknown key"),
            ("[centre]\nadvisors = 0", "at least 1"),
            ("[times]\nadvisor = 5", "must be a table"),
            ("[times.advisor]\nmean = 5", "both mean and std"),
            ("[[shifts]]\nresource = 'advisors'\nfrom = 1", "missing"),
            ("[arrivals]\nrush = [[0, 1]]", "rush window"),
            ("[day]\nhours = -1", "positive"),
            ("[wages]\nx = 1", "unknown key"),
            ("not toml", "not valid TOML"),
            # infinities used to be accepted, and the day then never ended
            ("[day]\nhours = inf", "positive"),
            ("[day]\ndemand = inf", "positive"),
            ("[arrivals]\nper_hour = inf", "per_hour"),
            ("[arrivals]\nrush = [[0, 1, inf]]", "multiple"),
            ("[arrivals]\nrush = [[25, 26, 2]]", "start"),
            ("[times]\npaperwork = nan", "paperwork"),
            # a string used to read as true
            ("[day]\novertime = 'no'", "true or false"),
        ],
    )
    def test_mistakes_are_explained(self, text: str, message: str) -> None:
        with pytest.raises(cfg.ConfigError, match=message):
            cfg.loads(text)

    def test_load_names_the_file(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.toml"
        path.write_text("[centre]\nbays = 1\n", encoding="utf-8")
        with pytest.raises(cfg.ConfigError, match=r"bad\.toml"):
            cfg.load(path)
        with pytest.raises(cfg.ConfigError, match="cannot read"):
            cfg.load(tmp_path / "missing.toml")

    @pytest.mark.parametrize("name", sorted(p.name for p in EXAMPLES.glob("*.toml")))
    def test_the_example_centres_run(self, name: str) -> None:
        s = cfg.load(EXAMPLES / name)
        assert kpis(simulate("des", replace(s, horizon=120), seed=0))["arrivals"] > 0

    def test_the_overloaded_example_is_the_original_centre(self) -> None:
        run = kpis(simulate("des", cfg.load(EXAMPLES / "overloaded.toml"), seed=p.SEED))
        assert run["arrivals"] == 114 and run["balked"] == 50


def _records(days: int = 20, seed: int = 0) -> pd.DataFrame:
    """Synthetic job cards: open 08:00–17:00, a morning peak, ~90-minute repairs."""
    rng = np.random.default_rng(seed)
    arrived: list[float] = []  # minutes since the first midnight
    for day in range(days):
        for hour in range(8, 17):
            n = rng.poisson(8 if hour < 10 else 4)
            arrived += list(1440 * day + 60 * hour + rng.uniform(0, 60, n))
    a = np.array(arrived)
    start = a + rng.uniform(5, 30, len(a))
    end = start + rng.lognormal(np.log(90) - 0.02, 0.2, len(a))
    origin = pd.Timestamp("2025-03-03")
    return pd.DataFrame(
        {
            name: origin + pd.to_timedelta(np.round(x * 60), unit="s")
            for name, x in (("arrived", a), ("started", start), ("finished", end))
        }
    )


class TestFit:
    def test_recovers_hours_profile_and_repair_time(self) -> None:
        result = fit(_records(), started="started", finished="finished")
        a = result.scenario.params.arrivals
        assert result.opens == 8 and result.scenario.horizon == 9 * 60
        assert a.per_hour == pytest.approx(4, rel=0.15)
        assert a.rate(30) * 60 == pytest.approx(8, rel=0.15)  # the morning peak
        assert result.scenario.params.times.repair_general.mean == pytest.approx(90, rel=0.05)
        assert "visits over 20 days" in result.summary()

    def test_arrivals_alone_keep_the_repair_time(self) -> None:
        result = fit(_records())
        assert result.repairs == 0
        assert result.scenario.params.times == D.times

    def test_a_night_shift_opens_in_the_evening(self) -> None:
        """Open 20:00–04:00: it used to come out as open all 24 hours from midnight."""
        night = _records()
        night["arrived"] += pd.to_timedelta(12, unit="h")  # 08:00–17:00 becomes 20:00–05:00
        result = fit(night)
        assert result.opens == 20 and result.scenario.horizon == 9 * 60
        assert result.days == 20  # each night counted once, not once per date it touches
        assert result.scenario.params.arrivals.rate(30) * 60 == pytest.approx(8, rel=0.15)

    @pytest.mark.parametrize(
        ("busy", "expected"),
        [
            (range(8, 17), (8, 9)),
            ([*range(20, 24), *range(4)], (20, 8)),
            ([*range(8, 12), *range(13, 17)], (8, 9)),  # a lunch break stays inside the day
            (range(24), (0, 24)),
            ([0], (0, 1)),
        ],
    )
    def test_opening_hours(self, busy: list[int], expected: tuple[int, int]) -> None:
        from vssim.fit import opening_hours

        counts = np.zeros(24)
        counts[list(busy)] = 10
        assert opening_hours(counts, 1) == expected

    @staticmethod
    def _written(frame: pd.DataFrame, format: str) -> pd.DataFrame:
        return frame.apply(lambda column: column.dt.strftime(format))

    def test_day_first_dates_are_read_day_first(self) -> None:
        """13/03 can only be day first: it used to read month first, and drop as NaT
        every date whose day is past the 12th, without a word."""
        truth = fit(_records(), started="started", finished="finished")
        text = self._written(_records(), "%d/%m/%Y %H:%M:%S")
        result = fit(text, started="started", finished="finished")
        assert result.visits == truth.visits and result.days == truth.days
        assert result.scenario == truth.scenario

    def test_dates_that_read_both_ways_need_telling(self) -> None:
        records = _records(days=10)
        records = records.apply(
            lambda c: c - np.timedelta64(2, "D")
        )  # 1-10 March: all could be months
        text = self._written(records, "%d/%m/%Y %H:%M:%S")
        with pytest.raises(ValueError, match="dayfirst"):
            fit(text, started="started", finished="finished")
        result = fit(text, started="started", finished="finished", dayfirst=True)
        assert result.scenario == fit(records, started="started", finished="finished").scenario
        fit(text, started="started", finished="finished", dayfirst=False)  # the user's call

    def test_iso_dates_ignore_dayfirst(self) -> None:
        """Year first has one reading; pandas would read 2025-03-05 as 3 May given dayfirst."""
        truth = fit(_records(), started="started", finished="finished")
        text = self._written(_records(), "%Y-%m-%d %H:%M:%S")
        result = fit(text, started="started", finished="finished", dayfirst=True)
        assert result.days == truth.days and result.scenario == truth.scenario

    def test_a_value_that_is_not_a_date_is_reported(self) -> None:
        text = self._written(_records(), "%Y-%m-%d %H:%M:%S")
        text.loc[5, "arrived"] = "closed"
        with pytest.raises(ValueError, match=r"1 of .* 'arrived' .*'closed'"):
            fit(text)

    def test_dayfirst_on_the_command_line(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        records = _records(days=10).apply(lambda c: c - np.timedelta64(2, "D"))
        data = tmp_path / "visits.csv"
        self._written(records, "%d/%m/%Y %H:%M").to_csv(data, index=False)
        assert main(["fit", str(data)]) == 2
        assert "--dayfirst" in capsys.readouterr().err
        assert main(["fit", str(data), "--dayfirst"]) == 0
        printed = capsys.readouterr()
        assert "visits over 10 days" in printed.out + printed.err
        assert main(["fit", str(data), "--no-dayfirst"]) == 0

    def test_very_short_repairs_keep_their_size(self) -> None:
        """Rounding to hundredths of a minute used to make a 0.003-minute repair 0, and crash."""
        quick = _records()
        quick["finished"] = quick["started"] + pd.to_timedelta(0.2, unit="s")
        result = fit(quick, started="started", finished="finished")
        assert result.scenario.params.times.repair_general.mean == pytest.approx(0.2 / 60, rel=1e-3)

    def test_bad_input(self) -> None:
        with pytest.raises(ValueError, match="no column"):
            fit(_records(), arrived="when")
        with pytest.raises(ValueError, match="at least 20"):
            fit(_records().head(5))
        with pytest.raises(ValueError, match="both"):
            fit(_records(), started="started")


class TestRacing:
    def test_racing_keeps_the_winner_and_saves_days(self) -> None:
        facilities = grid([1, 2], [2], [3, 6], [1])
        full = sweep(facilities, "des", SMALL, reps=6, workers=1)
        raced = sweep(facilities, "des", SMALL, reps=6, workers=1, screen=True)
        assert facility_of(raced.iloc[0]) == facility_of(full.iloc[0])
        assert raced["days"].sum() < full["days"].sum()
        assert not raced.loc[raced["days"] < 6, "contender"].any()

    def test_a_mechanic_pool_is_swept(self) -> None:
        facilities = grid([2], [2], [6], [1], mechanics=[3, 6])
        out = sweep(facilities, "des", SMALL, reps=2, workers=1)
        assert sorted(out["mechanics"]) == [3, 6]
        assert facility_of(out.iloc[0]).mechanics in (3, 6)


class TestSensitivity:
    def test_paired_effects_point_the_right_way(self) -> None:
        table = sensitivity(
            SMALL, "des", "net_profit", 0.2, reps=3, knobs=["prices", "wages"], workers=1
        )
        rows = table.set_index("knob")
        assert rows.loc["prices", "high"] > 0 > rows.loc["prices", "low"]
        assert rows.loc["wages", "high"] < 0 < rows.loc["wages", "low"]
        assert table.attrs["kpi"] == "net_profit" and table["swing"].is_monotonic_decreasing

    def test_every_knob_changes_its_assumption(self) -> None:
        for knob in KNOBS:
            assert knob.turn(Scenario(), 1.2) != Scenario(), knob.key

    def test_bad_requests(self) -> None:
        with pytest.raises(ValueError, match="unknown assumptions"):
            sensitivity(SMALL, knobs=["moon"], reps=2)
        with pytest.raises(ValueError, match="change"):
            sensitivity(SMALL, change=1.5, reps=2)
        assert "lifetime_value" in KNOB


class TestStress:
    def test_one_row_per_level_and_kpi(self) -> None:
        table = stress(SMALL, [2.0, 0.5], reps=2, workers=1)
        assert sorted(table["demand"].unique()) == [0.5, 2.0]
        assert len(table) == 2 * table["kpi"].nunique()
        assert {"des", "hybrid", "diff", "diff_ci", "significant"} <= set(table.columns)

    def test_more_demand_more_arrivals_and_queueing(self) -> None:
        table = stress(Scenario(), [0.5, 3.0], reps=3, workers=1).set_index(["kpi", "demand"])
        for model in ("des", "hybrid"):
            assert table.loc[("arrivals", 3.0), model] > table.loc[("arrivals", 0.5), model]
            assert table.loc[("wait_entered", 3.0), model] > table.loc[("wait_entered", 0.5), model]

    def test_models_see_the_same_arrivals(self) -> None:
        table = stress(SMALL, [1.0, 2.0], reps=2, workers=1)
        arrivals = table[table["kpi"] == "arrivals"]
        assert (arrivals["diff"] == 0).all()

    def test_bad_levels(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            stress(SMALL, [0.0, 1.0], reps=2)
        with pytest.raises(ValueError, match="positive"):
            stress(SMALL, [], reps=2)
        for bad in (float("inf"), float("nan")):
            with pytest.raises(ValueError, match="positive"):
                stress(SMALL, [1.0, bad], reps=2)

    def test_from_the_cli(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        args = ["stress", "-H", "3", "-x", "0.5,2", "-r", "2", "-j", "1", "-k", "renege_rate"]
        assert main([*args, "--save", str(tmp_path)]) == 0
        out = capsys.readouterr().out
        assert "Renege rate" in out and "×2" in out and "Completion rate" not in out
        assert (tmp_path / "stress.csv").exists()
        with pytest.raises(SystemExit):
            main(["stress", "-k", "moon"])
        with pytest.raises(SystemExit):
            main(["stress", "-x", "0,1"])


class TestNewCommands:
    def test_config_writes_a_file_that_runs(self, tmp_path: Path) -> None:
        path = tmp_path / "c.toml"
        assert main(["config", str(path), "-g", "6", "-M", "4"]) == 0
        s = cfg.load(path)
        assert s.facility == p.Facility(general_bays=6, mechanics=4)
        assert main(["day", "-c", str(path), "-H", "2", "-m", "des"]) == 0

    def test_options_override_the_file(self, tmp_path: Path) -> None:
        path = tmp_path / "c.toml"
        path.write_text("[centre]\ngeneral_bays = 7\n[day]\nhours = 3\n", encoding="utf-8")
        assert main(["config", str(tmp_path / "out.toml"), "-c", str(path), "-g", "4"]) == 0
        s = cfg.load(tmp_path / "out.toml")
        assert s.facility.general_bays == 4 and s.horizon == 180

    def test_config_errors_exit_cleanly(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        path = tmp_path / "bad.toml"
        path.write_text("[centre]\nbays = 3\n", encoding="utf-8")
        assert main(["day", "-c", str(path)]) == 2
        assert "unknown key" in capsys.readouterr().err

    def test_fit_and_sens(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        data = tmp_path / "visits.csv"
        _records(days=5).to_csv(data, index=False)
        out = tmp_path / "fitted.toml"
        assert (
            main(
                ["fit", str(data), "-o", str(out), "--started", "started", "--finished", "finished"]
            )
            == 0
        )
        assert cfg.load(out).horizon == 9 * 60
        assert (
            main(["sens", "-c", str(out), "-H", "2", "-r", "2", "-j", "1", "--save", str(tmp_path)])
            == 0
        )
        assert (tmp_path / "sensitivity.csv").exists()
        assert "as assumed" in capsys.readouterr().out

    def test_racing_sweep_from_the_cli(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert (
            main(
                [
                    "sweep",
                    "-a",
                    "1-2",
                    "-i",
                    "2",
                    "-g",
                    "4,6",
                    "-e",
                    "1",
                    "-M",
                    "4",
                    "-r",
                    "4",
                    "-f",
                    "-H",
                    "3",
                    "-j",
                    "1",
                ]
            )
            == 0
        )
        assert "facility-days" in capsys.readouterr().out


def test_the_wages_knob_turns_every_wage() -> None:
    """Juniors' pay used to stay put when wages were turned up or down."""
    money = KNOB["wages"].turn(Scenario(), 2.0).params.money
    base = p.DEFAULT.money
    for name in ("wage_advisor", "wage_inspector", "wage_mechanic", "wage_junior"):
        assert getattr(money, name) == 2 * getattr(base, name)


@pytest.mark.parametrize(
    "bad",
    [
        {"horizon": float("inf")},
        {"demand": float("inf")},
        {"demand": float("nan")},
        {"overtime": "no"},
    ],
)
def test_a_scenario_that_could_never_finish_is_refused(bad: dict[str, object]) -> None:
    with pytest.raises((ValueError, TypeError)):
        Scenario(**bad)  # type: ignore[arg-type]


def test_distributions_must_be_lognormals() -> None:
    with pytest.raises(ValueError, match="LogNormal"):
        p.Times(advisor=5.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="LogNormal"):
        p.Personality("X", 1.0, 30.0, balk_at=3, decay=0.01)  # type: ignore[arg-type]
