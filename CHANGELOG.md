# Changelog

## 1.0.0 (2026-12-20)

A rewrite. What was wrong with the previous version, and why each change was made, is in [docs/audit.md](docs/audit.md).

### The model

- One engine runs both models; they differ only in how customers behave.
- Hybrid reneging is exact: the moment a customer gives up is solved with the Lambert W function, not polled.
- Mood decays by the stated formula, once per wait (it previously compounded).
- Escalation of furious Aggressive customers is decided at each queue, from their current mood.
- Common random numbers: each vehicle has its own random stream, so both models, and every set-up in a sweep, see the same customers.
- Zero express bays is allowed: small jobs then use general bays.
- Scenario settings: demand multiplier, hours open, and overtime (finish the work inside after closing, and pay for it).
- **A default centre that copes.** The original was four times overloaded; the default is now busy but coping (about 25 vehicles a day, the last drop-off two hours before closing, $110 an hour for general labour). The original is kept as `examples/overloaded.toml`.
- **Bookings.** A centre can take booked customers on top of walk-ins (`[bookings]`): slots spread over the day, a no-show rate, arrivals early or late, served ahead of walk-ins if wanted. Booked customers never drive past.
- **Waiting for parts.** A share of jobs stop halfway for a part (`jobs.parts_wait_share`, `times.parts_wait`). The vehicle keeps its bay; a pooled mechanic works elsewhere meanwhile.
- **Absences.** Each member of staff can be off sick for the day (`[absences] rate`), the same people in both models and every set-up. Whoever is off is not paid.
- **Junior mechanics.** A pool can have juniors (`juniors`, `-J`) who do express jobs only, for less pay. An express job takes whichever kind is free first.
- Infinity is refused wherever a number is read (`hours`, `demand`, `per_hour`, a rush multiple, any time or price). A centre file with `demand = inf` used to load, and the day then never ended. `overtime` must be `true` or `false`; the string `"no"` used to read as true.
- A day too big to finish is refused too, though every number in it is finite. `--demand 1e308` used to hang. A scenario may run for at most a year and propose at most a million arrivals (walk-ins at the day's peak rate for the whole horizon, plus bookings), and a day may have at most 10,000 booking slots.
- In `Run.visits`, the columns that can be missing (`left`, the stage waits, `gave_up_after`, the moods) are floats with NaN for missing values. They used to be objects holding `None`, so `describe()` left them out.
- A time or patience that is not a distribution (a bare number, say) is refused where it is set, not when the first vehicle draws from it.
- `vssim` reports a `--save` or `--out` it cannot write, and Ctrl-C, in one line instead of a traceback.
- *Turned away at triage* counts vehicles triaged and out of their bay, as *repaired* does. A vehicle still in its bay at closing used to count as turned away.
- Rush windows are hours of the day, 0 to 24: one past 24 never matched and was silently ignored.
- A seed may be any whole number, a numpy one included.
- Absences fall on people, not on a head count. Someone who works only on an extra shift is missed during that shift; the regulars used to lose a person for the whole day instead. And since absences were drawn over the most staff ever on duty and all taken off the regulars, adding a short peak shift used to make the rest of the day worse. `Run.off_sick` says who is off; `Run.absent` still gives how many.
- Overtime ends once nothing more can happen. A day whose only mechanic was off sick used to never end, its trace growing until memory ran out; then it ran to a 24-hour cap, paying everyone else overtime to wait. The cap stays as a backstop.

### Your own centre

- **Centre files.** Every assumption (arrivals, service times, customers, wages, prices) lives in one `Params` object and can be set from a small TOML file: `vssim config` writes one, `-c FILE` runs it on any command, and the dashboard uploads and downloads them. Unknown keys are errors.
- **Shifts and breaks.** A shift sets how many of a resource are on duty for part of the day. Staff going off duty finish the job in hand. Wages follow hours on duty.
- **Mechanics apart from bays.** An optional shared pool of mechanics: a vehicle takes a bay, then waits in it for a mechanic. Bays can carry a running cost.
- **`vssim fit`** estimates opening hours, the hourly arrival profile and the general repair time from a centre's own visit records.
- **Examples**: `us-shop.toml`, with wages and labour rates from published US figures (BLS, 2024; PartsTech, 2025; Tekmetric, 2026), and `overloaded.toml`, the original centre.

### Numbers

- Outcomes: *still inside at close*, *repaired*, *turned away at triage*, utilisation (busy time over on-duty time), overtime.
- **Queueing per vehicle that came in**: every minute queued by everyone who did not drive past, including waits cut short by giving up or by closing. Unlike stage waits, it cannot be flattered by losing impatient customers; the sweep's `wait` objective uses it.
- **Goodwill**: an expected number of customers lost for good (from balks, reneges and long waits) times a lifetime value, and *profit after lost goodwill*, a sweep objective (`value`).
- *Total wait per completed visit* counts the wait for a pooled mechanic once. It was added to each of the three stage waits, so it counted three times.

### Experiments

- `compare`: both models over N paired days, with 95% intervals and a paired difference.
- **`stress`** and the dashboard's *Under pressure* tab: both models across demand levels, to show where they part company.
- `sweep`: every combination of counts over the same days, ranked by profit, value, wait or completion, with each set-up's paired gap to the best and a *contender* flag.
- **Racing sweep** (`-f`): set-ups clearly worse than the leader drop out early. Each round's drops are corrected for multiple comparisons (Holm), so a set-up as good as the leader is dropped in at most 5% of rounds; on the default grid it keeps every contender the full sweep finds.
- **`sens`** and the dashboard's *What matters* tab: one-at-a-time sensitivity analysis with paired intervals, drawn as a tornado diagram.
- Parallel across cores, falling back to one process where a pool cannot start.

### Statistics

- **Control variates.** From eight days on, every mean and interval is adjusted for the day's arrival count, whose expected value is known exactly. Intervals narrow for the same days.
- **OCBA** (`vssim sweep --method ocba`, `--budget`): a fixed budget of facility-days, spent on the close and noisy comparisons with the leader.
- **Morris screening** (`vssim sens --morris N`): elementary effects with every assumption moving at once, so interactions show up as spread.
- **Patience from data** (`vssim fit --seen … --gave-up …`): one patience factor, fitted by maximum likelihood to waits that ended in giving up or in being served, with a profile-likelihood interval.
- `stress` refuses an infinite, NaN or too-busy demand level up front, before any day runs. Sensitivity and Morris turn every assumption to both ends first, so one that cannot go that far (a decay past 1, say) is refused at once, by name. It used to fail part-way, in a worker process.
- `vssim fit --dayfirst` (or `--no-dayfirst`) says how to read 5/3/2025. Without either, `fit` takes the reading that fits every row and asks when both do. Year-first dates ignore the option; pandas would have read 2025-03-05 as 3 May given it. A cell that is not a date-time is reported by column and value. Day-first dates used to be read month first, and every row past the 12th of a month dropped without a word.
- `vssim fit` keeps at least four significant digits, so a very short repair or patience is no longer rounded to 0 and refused. A patience fit that ends at the edge of its search (×0.01 or ×100) is refused, not reported as an estimate.
- An OCBA sweep whose objective is missing for every set-up (a completion rate on days nobody came) shares its budget evenly. It used to crash with `cannot convert float NaN to integer`. Sweeps no longer print `Mean of empty slice` warnings either.
- `vssim fit` finds the opening hours of a centre open across midnight (20:00 to 04:00, say), and counts each night once. It used to report such a centre open all day from midnight.
- The *Wages* assumption in sensitivity and Morris turns juniors' pay too; it used to leave it out.
- If the process pool breaks part-way, only the unfinished work runs inline. It all used to run again, and its progress was counted twice, so an OCBA sweep could stop short of its budget.

### Interfaces

- `vssim` command: `app`, `day`, `compare`, `stress`, `sweep`, `sens`, `config`, `fit`, `plate`, with short flags.
- A rebuilt dashboard: headline numbers with intervals, seven tabs, a sweep that can apply its result, CSV downloads.
- The dashboard holds its layout at any width: the sidebar is wide only on big screens, its inputs stack in reading order on a phone, the headline tiles go two to a row instead of truncating, and side-by-side charts stack when either would be squeezed. Chart legends sit under the title and grow downwards, so they never cover it. Streamlit's magic is off, so no stray string in the page script can be printed onto the page, and `vssim app` and `.streamlit/config.toml` use the same settings (a test keeps them in step).
- Printed plates of a day, for reports and the README.
- One palette, checked with a colour-vision validator: every set of colours sharing a chart stays apart under protanopia and deuteranopia, labels inside bars take whichever ink reads best on their fill, and no outcome colour can pass for a model colour. Differences carry their unit: `+$1,204`, `-3.5 min`, `+2.1 pp` (a difference of rates is in percentage points).

### Dashboard

- **Watch the day**: a new tab that replays the day as an animation, both models at once, with play, speed, a time slider and hover details. On a phone it switches to a compact layout that fits the screen, and its frame fits the player, with no gap below. The engine now logs every move (`Run.events`), without drawing any random numbers.
- Sidebar: juniors, and a *Bookings, parts and absences* section; a centre file fills them and *Download this centre* saves them.
- *Find a better set-up*: choose every day, racing or OCBA.
- *What matters*: one at a time (tornado) or all at once (Morris), with a chart of each assumption's size of effect and its spread. *Paths* shows only for Morris.
- The sidebar collapses fully on a wide screen. It used to leave a 100 px strip behind and keep the page pushed right.
- Juniors no longer crash the *One day* tab; the utilisation chart shows them.
- The replay uses `st.iframe` where Streamlit has it (`components.v1.html` is deprecated), and escapes personality names from a centre file in its tooltip.
- *Find a better set-up* refuses a search of more than 2,000 set-ups. The sliders allowed over 100,000, a day or more of work.
- *Queues through the day* keeps a stage's panel when nobody is on duty there but people are queueing, as when the only advisor is off sick. It used to hide exactly that queue.
- The search chart shows juniors in its hover text, and rings today's set-up only, not every set-up with the same counts but different juniors.
- `vssim plate` closes its figure when the file cannot be written (an unknown suffix, say).
- A day the sidebar cannot simulate (a centre file's arrival rate that is too much at 24 hours and ×3, say) is reported in one line and the page stops. *Under pressure* and *What matters* report an analysis that cannot run the same way, such as a demand level too busy to simulate or a mood decay turned past its limit, instead of failing with a traceback.
- The replay draws juniors (and mechanics) that a shift brings in, not only the centre's own count.
- The third headline number reads *Queueing per visit*, so it fits on a laptop; its `?` gives the full name.

### Tests

- Queueing theory: an M/G/1 desk against Pollaczek–Khinchine, an M/M/3 desk against Erlang C, expected arrivals against the integral of the rate.
- Property-based tests (Hypothesis) on random centres: every arrival accounted for once, nobody served by absent staff, a seed is always the same day, files round-trip.
- The renege time is now right for a vanishingly small mood decay (such as 5e-324), where it returned nonsense.
- `vssim` options no longer drop a centre file's juniors.
- The property test for overtime now matches the engine: a day may end with vehicles inside only when each waits for staff who are off sick.

### The project

- `uv`, `pyproject.toml` and a lock file replace `pip` and `requirements.txt`; the package is `vssim`.
- Tests, `ruff`, `mypy --strict`, CI on Linux and Windows, Dependabot.
- Mesa, openpyxl and seaborn removed: they were unused.
- `app.py` also runs where the project itself is not installed; the guide explains deploying to Streamlit Community Cloud.
- Documentation: the guide, how it works (including the research into open data for calibration), the audit.
