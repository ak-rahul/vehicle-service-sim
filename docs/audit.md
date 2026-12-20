# The audit

A review of the project as it stood at commit `749a646`, what was wrong with it, and what replaced it. Findings marked *reproduced* were confirmed by running the original code.

---

## Contents

1. [Summary](#summary)
2. [The model](#the-model)
3. [The statistics](#the-statistics)
4. [The dashboard](#the-dashboard)
5. [The project](#the-project)
6. [What was kept](#what-was-kept)

---

## Summary

The original combined a SimPy queueing model with customer agents and a Streamlit dashboard. The idea was sound; the execution had errors that changed the answers:

- the hybrid customers' moods decayed far faster than the stated formula (*reproduced*);
- the two models did not, as claimed, see the same customers (*reproduced*);
- reneging was approximated by polling, with a race that could interrupt a vehicle already being served;
- every comparison was a single day, with no measure of noise;
- a dashboard input crashed the app (*reproduced*), and one chart showed the wrong data.

The code was rewritten around one engine with two customer policies, exact reneging, common random numbers and replicated experiments, with tests for each claim. Details below; the new design is in [how-it-works.md](how-it-works.md).

| severity | count |
| --- | --- |
| wrong results | 8 |
| crash or broken feature | 3 |
| misleading | 5 |
| engineering | 3, one a table of eight |

---

## The model

**1. Mood decayed super-exponentially.** *Wrong results; reproduced.*
The patience monitor woke repeatedly and each time called `update_emotion_from_wait(env.now - queue_start)`, which multiplied the mood by e^(−α·elapsed), where *elapsed* was the total wait so far. Waking at 10, 20 and 30 minutes applied e^(−α·60), not e^(−α·30): a Steady customer at mood 0.8 fell to 0.44 after 30 minutes instead of 0.59. The more often the monitor woke, the faster moods fell. (`src/agents.py:54`, `src/hybrid_model.py:45`)
*Now:* the mood is updated once per wait, by the length of that wait: `MoodyCustomer.waited()`. Tested to match E₀·e^(−αt) exactly.

**2. Reneging was polled, late and racy.** *Wrong results; could crash.*
A monitor process slept for max(0.5, time-left/2), recomputed, and interrupted the vehicle once patience ran out, so customers left up to half a minute late, and the result depended on the polling schedule. If the monitor fired in the same instant the resource was granted, the vehicle could catch the interrupt while already being served, or call `interrupt()` on a monitor that had finished, which SimPy rejects. (`src/hybrid_model.py:26-48`)
*Now:* the moment a customer gives up solves t = B·E·e^(−αt) in closed form, t* = W(αBE)/α, and the request simply races a timeout. No monitor, no interrupts. Tested to 1e-9.

**3. The models did not share customers.** *Wrong results; reproduced.*
Both models seeded the same three streams and the docs promised "100% identical arrival times and baseline attributes". Arrivals did match; customers did not. Per vehicle, DES drew a personality and a patience from the agent stream, while the hybrid drew a personality, an initial mood and a patience, so the streams fell out of step after the first vehicle (5 of the first 10 personalities matched). Service times came from one shared stream in event order, so they differed as soon as the two days diverged. Every DES-versus-hybrid difference mixed behaviour with luck. (`src/des_model.py:27-31`, `src/agents.py:28-38`)
*Now:* every vehicle has its own stream, keyed by (seed, vehicle), and everything random about it is drawn on arrival in a fixed order. Tested: both models' vehicles are identical.

**4. Escalation never happened.** *Wrong results.*
An Aggressive customer was to be served first once their mood fell below 0.4, but priority was fixed on arrival, when the mood is Normal(0.8, 0.1): below 0.4 about three times in 100,000. (`src/hybrid_model.py:63`)
*Now:* priority is decided at each queue from the current mood.

**5. Repairs that failed counted as completions.** *Wrong results.*
A vehicle the centre could not repair still reached `Departed`, so it counted toward throughput. (`src/analysis.py:58`)
*Now:* *completed*, *repaired* and *turned away at triage* are reported separately.

**6. Vehicles still inside counted as failures.** *Wrong results.*
Throughput was departures over arrivals; vehicles mid-service at closing time were silently counted against it, with no category of their own. (`src/analysis.py:55-86`)
*Now:* *still inside at close* is its own outcome, and the four outcomes sum to arrivals. An optional *overtime* mode finishes the work and pays for it.

**7. "Total wait" added means over different people.** *Wrong results.*
`avg_wait_all_stages` summed the mean advisor wait, the mean inspection wait and the mean bay wait, each over a different set of vehicles. (`src/analysis.py:95`)
*Now:* each completed visit's waits are added, then averaged.

**8. No express bays crashed the app.** *Crash; reproduced.*
The dashboard allowed zero express bays, and SimPy refuses a resource of capacity zero: `ValueError: "capacity" must be > 0`. (`app.py:105`, `src/environment.py:29`)
*Now:* with no express bays, small jobs queue for a general bay. Inputs are validated everywhere (`Facility`, `Scenario`, the CLI).

## The statistics

**9. One day decided everything.** *Wrong results.*
DES and the hybrid were compared on a single seed, and the optimiser ranked set-ups on the mean of two days, with no notion of noise. On the original centre, one day's net profit has a standard deviation of about $340; the differences being compared were often smaller.
*Now:* `compare` reports 95% intervals over N days and the paired hybrid-minus-DES difference, with a significance flag. `sweep` reports each set-up's paired gap to the best and flags *contenders* that cannot be told apart from it.

**10. The optimiser could be gamed.** *Misleading.*
Ranking by total wait favours set-ups that lose impatient customers, because waits are only measured for those who stay. This was not mentioned.
*Now:* the sweep's `wait` objective is *queueing per vehicle that came in*, which counts waits cut short by giving up or by closing, so losing customers no longer looks fast. The guide gives each objective's blind spot.

## The dashboard

**11. The bay-wait chart showed only the customers who gave up.** *Broken feature.*
It filtered on `AdvisorDone`, `InspectionDone`, `Departed` and `Reneged`, but bay waits were recorded on `RepairDone` and `RepairFailed`, so for the General and Express stages only reneges matched. (`src/analysis.py:235-238`)
*Now:* waits come from one row per vehicle, so there is nothing to filter wrongly.

**12. An empty range broke the optimiser.** *Crash.*
Clearing a multiselect gave an empty grid, and sorting the empty result raised a `KeyError`. (`app.py:217`, `src/analysis.py:186`)
*Now:* ranges are sliders that cannot be empty; `grid()` and `sweep()` reject empty input with a clear message.

**13. The process pool and the page.** *Engineering.*
Streamlit registers the page script as `__main__`, so on Windows (and macOS) each worker process re-ran the page script when it started. The original then relied on a broad `except Exception` to fall back to threads, which give no speed-up for pure-Python simulation.
*Now:* the dashboard lives in a module that does nothing on import, the page runs behind a `__name__` guard, and the pool falls back only on the specific errors that mean it cannot start. Verified in a real browser: a 135-set-up sweep runs on every core.

**14. Styling broke icons and phoned home.** *Engineering.*
`* { font-family: 'Outfit' }` overrode Streamlit's icon font, and the font was fetched from Google on every load. `use_container_width`, used throughout, is deprecated.
*Now:* a theme in `.streamlit/config.toml`, one scoped style for the title, no external requests, `width="stretch"`.

Also replaced: a radar chart normalised to the baseline (hard to read, impossible to compare), donut charts, and charts with neither hover detail nor intervals. Every chart now uses one palette, checked for colour-blind separation, with direct labels where it matters.

## The project

**15. Mesa was claimed but not used.** *Misleading.*
The README credited Mesa for the agent layer and `requirements.txt` installed it, but `agents.py` said "independent of Mesa" and never imported it. `openpyxl` was installed and unused; `scipy` was installed and unused.
*Now:* dependencies are exactly what the code imports. (SciPy now earns its place: Lambert W and the t distribution.)

**16. An attribution that could not be traced.** *Misleading.*
The decay rule was presented as "the Liu-Zhen continuous emotional decay model". No such model could be found in the literature.
*Now:* the rule is described as what it is, an assumption of this project, with a pointer to published work on modelling dissatisfaction in queues.

**17. The docs described another program.** *Misleading.*
`docs/` referred to `simulation.py`, `reneging_timer`, an "Unstable" emotional state and a project called OptiBay, none of which existed.
*Now:* [guide.md](guide.md), [how-it-works.md](how-it-works.md) and this audit, written against the code.

**18. A results table that would date.** *Misleading.*
The README listed a "typical optimal setup" without the objective, the number of days or the uncertainty behind it.
*Now:* removed; the sweep reports its own uncertainty.

**19. Engineering.**

| before | after |
| --- | --- |
| a package named `src` (`from src import config`), not installable | `vssim`, a src-layout package with a `vssim` command |
| `pip` and an unpinned `requirements.txt` | `uv`, `pyproject.toml`, a lock file |
| no tests | about 130 tests, including the dashboard |
| no lint, no types | `ruff`, `mypy --strict` |
| no CI | GitHub Actions on Linux and Windows, Python 3.11–3.13, plus a dependency audit |
| two near-identical engines, 90% duplicated | one engine, two customer policies |
| configuration as loose dicts | `Facility` and `Scenario`, validated dataclasses |
| unused imports, a duplicated `reset_index`, an unused `agent.status` | gone |

## What was kept

The flowchart of the centre, its stages and its service-time assumptions; the personalities and their parameters; the exponential mood decay; the thinning sampler; the wages; the idea of comparing a plain queueing model with an agent-based one on the same day. All are now in one file, [`params.py`](../src/vssim/params.py), where they can be read and changed.

Two assumptions changed. The original centre was four times overloaded: about 114 vehicles a day for five general bays doing two-hour repairs, so its general bays were busy 94% of the day and nearly half the customers drove past. Every set-up looked like a crisis, and a first-time user saw a failing centre. The default is now a centre that is busy but copes (about 25 vehicles a day, a morning and a lunch rush, the last drop-off two hours before closing), and the general labour rate is $110 an hour rather than $80, inside the range US shops post. The original centre is kept, unchanged, as [`examples/overloaded.toml`](../examples/overloaded.toml).
