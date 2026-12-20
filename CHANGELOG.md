# Changelog

## Unreleased

### The model

- **Bookings.** A centre can take booked customers on top of walk-ins (`[bookings]`): slots spread over the day, a no-show rate, arrivals early or late, served ahead of walk-ins if wanted. Booked customers never drive past.
- **Waiting for parts.** A share of jobs stop halfway for a part (`jobs.parts_wait_share`, `times.parts_wait`). The vehicle keeps its bay; a pooled mechanic works elsewhere meanwhile.
- **Absences.** Each member of staff can be off sick for the day (`[absences] rate`), the same people in both models and every set-up. Whoever is off is not paid.
- **Junior mechanics.** A pool can have juniors (`juniors`, `-J`) who do express jobs only, for less pay. An express job takes whichever kind is free first.
- Overtime ends once nothing more can happen. A day whose only mechanic was off sick used to never end, its trace growing until memory ran out; then it ran to a 24-hour cap, paying everyone else overtime to wait. The cap stays as a backstop.

### Statistics

- **Control variates.** From eight days on, every mean and interval is adjusted for the day's arrival count, whose expected value is known exactly. Intervals narrow for the same days.
- **OCBA** (`vssim sweep --method ocba`, `--budget`): a fixed budget of facility-days, spent on the close and noisy comparisons with the leader.
- **Morris screening** (`vssim sens --morris N`): elementary effects with every assumption moving at once, so interactions show up as spread.
- **Patience from data** (`vssim fit --seen … --gave-up …`): one patience factor, fitted by maximum likelihood to waits that ended in giving up or in being served, with a profile-likelihood interval.

### Dashboard

- **Watch the day**: a new tab that replays the day as an animation, both models at once, with play, speed, a time slider and hover details. On a phone it switches to a compact layout that fits the screen, and its frame fits the player, with no gap below. The engine now logs every move (`Run.events`), without drawing any random numbers.
- Sidebar: juniors, and a *Bookings, parts and absences* section; a centre file fills them and *Download this centre* saves them.
- *Find a better set-up*: choose every day, racing or OCBA.
- *What matters*: one at a time (tornado) or all at once (Morris), with a chart of each assumption's size of effect and its spread. *Paths* shows only for Morris.
- The sidebar collapses fully on a wide screen. It used to leave a 100 px strip behind and keep the page pushed right.
- Juniors no longer crash the *One day* tab; the utilisation chart shows them.
- The replay uses `st.iframe` where Streamlit has it (`components.v1.html` is deprecated), and escapes personality names from a centre file in its tooltip.
- The third headline number reads *Queueing per visit*, so it fits on a laptop; its `?` gives the full name.

### Tests

- Queueing theory: an M/G/1 desk against Pollaczek–Khinchine, an M/M/3 desk against Erlang C, expected arrivals against the integral of the rate.
- Property-based tests (Hypothesis) on random centres: every arrival accounted for once, nobody served by absent staff, a seed is always the same day, files round-trip.
- The renege time is now right for a vanishingly small mood decay (such as 5e-324), where it returned nonsense.
- `vssim` options no longer drop a centre file's juniors.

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

### Experiments

- `compare`: both models over N paired days, with 95% intervals and a paired difference.
- **`stress`** and the dashboard's *Under pressure* tab: both models across demand levels, to show where they part company.
- `sweep`: every combination of counts over the same days, ranked by profit, value, wait or completion, with each set-up's paired gap to the best and a *contender* flag.
- **Racing sweep** (`-f`): set-ups clearly worse than the leader drop out early. Each round's drops are corrected for multiple comparisons (Holm), so a set-up as good as the leader is dropped in at most 5% of rounds; on the default grid it keeps every contender the full sweep finds.
- **`sens`** and the dashboard's *What matters* tab: one-at-a-time sensitivity analysis with paired intervals, drawn as a tornado diagram.
- Parallel across cores, falling back to one process where a pool cannot start.

### Interfaces

- `vssim` command: `app`, `day`, `compare`, `stress`, `sweep`, `sens`, `config`, `fit`, `plate`, with short flags.
- A rebuilt dashboard: headline numbers with intervals, seven tabs, a sweep that can apply its result, CSV downloads.
- The dashboard holds its layout at any width: the sidebar is wide only on big screens, its inputs stack in reading order on a phone, the headline tiles go two to a row instead of truncating, and side-by-side charts stack when either would be squeezed. Chart legends sit under the title and grow downwards, so they never cover it. Streamlit's magic is off, so no stray string in the page script can be printed onto the page, and `vssim app` and `.streamlit/config.toml` use the same settings (a test keeps them in step).
- Printed plates of a day, for reports and the README.
- One palette, checked with a colour-vision validator: every set of colours sharing a chart stays apart under protanopia and deuteranopia, labels inside bars take whichever ink reads best on their fill, and no outcome colour can pass for a model colour. Differences carry their unit: `+$1,204`, `-3.5 min`, `+2.1 pp` (a difference of rates is in percentage points).

### The project

- `uv`, `pyproject.toml` and a lock file replace `pip` and `requirements.txt`; the package is `vssim`.
- Tests, `ruff`, `mypy --strict`, CI on Linux and Windows, Dependabot.
- Mesa, openpyxl and seaborn removed: they were unused.
- `app.py` also runs where the project itself is not installed; the guide explains deploying to Streamlit Community Cloud.
- Documentation: the guide, how it works (including the research into open data for calibration), the audit.
