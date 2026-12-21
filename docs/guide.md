# The guide

How to run vssim, what each command does, and how to read what it tells you. For the model itself (the queues, the moods, the statistics) see [how-it-works.md](how-it-works.md).

---

## Contents

1. [Installing](#installing)
2. [Commands](#commands)
3. [Your own centre](#your-own-centre)
4. [The dashboard](#the-dashboard)
5. [Reading the numbers](#reading-the-numbers)
6. [Under pressure](#under-pressure)
7. [Find a better set-up](#find-a-better-set-up)
8. [What matters](#what-matters)
9. [Plates](#plates)
10. [Recipes](#recipes)
11. [Put it online](#put-it-online)
12. [Questions](#questions)

---

## Installing

vssim needs Python 3.11 or later and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/ak-rahul/vehicle-service-sim.git
cd vehicle-service-sim
uv sync
```

`uv sync` makes a `.venv` with exactly the versions in `uv.lock`. Every command below runs through `uv run`, so there is nothing to activate.

---

## Commands

Nine commands. Each has `-h` for its options.

| command | what it does |
| --- | --- |
| `vssim app` | opens the dashboard in your browser |
| `vssim day` | simulates one day under both models and prints every KPI |
| `vssim compare` | runs both models over many paired days and prints means with 95% intervals |
| `vssim stress` | runs both models as demand rises, to show where they part company |
| `vssim sweep` | tries many set-ups, ranks them, and flags those it cannot tell from the best |
| `vssim sens` | turns each assumption down and up, and shows which ones move the result |
| `vssim config` | writes the centre as a file you can edit and run |
| `vssim fit` | fits arrivals and repair times to your own visit records |
| `vssim plate` | draws one day as a printed plate (PNG, SVG or PDF) |

### The day: options every command shares

| short | long | default | meaning |
| --- | --- | --- | --- |
| `-c` | `--config` | | a [centre file](#your-own-centre); the options below override it |
| `-a` | `--advisors` | 2 | service advisors booking vehicles in |
| `-i` | `--inspection` | 2 | inspection bays |
| `-g` | `--general` | 5 | general repair bays |
| `-e` | `--express` | 1 | express bays for small jobs; `0` sends small jobs to general bays |
| `-M` | `--mechanics` | 0 | a pool of mechanics shared by every bay; `0` means one per bay |
| `-J` | `--juniors` | 0 | junior mechanics for express jobs only, beside a pool set with `-M` |
| `-H` | `--hours` | 10 | hours the doors are open |
| `-d` | `--demand` | 1 | multiplies the arrival rate at every hour; `1.2` is a day 20% busier |
| `-o` | `--overtime` | off | after closing, keep working until everyone inside has left (and pay for it) |
| `-s` | `--seed` | 42 | the random seed; same seed, same day |

`vssim sweep` takes lists instead of single counts for `-a -i -g -e -M` (see [below](#find-a-better-set-up)).

### `vssim app`

```bash
uv run vssim app              # opens http://localhost:8501
uv run vssim app -p 8600      # another port
uv run vssim app --headless   # serve without opening a browser
```

`uv run streamlit run app.py` works too; `app.py` is there for hosts like Streamlit Community Cloud.

### `vssim day`

```bash
uv run vssim day                          # both models, the default centre
uv run vssim day -m hybrid -g 7 -e 2      # only the hybrid, two more bays
uv run vssim day --save outputs/monday    # also write CSVs, KPIs and a plate
```

`--save DIR` writes `des_visits.csv`, `hybrid_visits.csv` (one row per vehicle), `des_trace.csv`, `hybrid_trace.csv` (one row per minute: queue lengths, resources in use and staff on duty), `kpis.json`, `plate.png`, and `centre.toml`, the exact centre that produced them.

### `vssim compare`

```bash
uv run vssim compare            # 20 paired days
uv run vssim compare -r 50      # 50, for tighter intervals
```

Each row is `mean ± half-width` of a 95% interval. The last column is the hybrid minus DES, computed day by day; a `*` means its interval excludes zero, so the models really do disagree on that KPI. `--save DIR` writes the table as `compare.csv`.

### `vssim stress`

```bash
uv run vssim stress                    # demand ×0.5 to ×4, 10 days each
uv run vssim stress -x 1,1.5,2 -r 30   # your own levels, more days
uv run vssim stress -k renege_rate     # one KPI
```

| short | long | default | meaning |
| --- | --- | --- | --- |
| `-x` | `--levels` | `0.5,1,1.5,2,3,4` | demand levels; they replace `-d` |
| `-k` | `--kpis` | completion, balk and renege rates, queueing, profit | KPIs to print, by key (`completion_rate,net_profit`) |
| `-r` | `--reps` | 10 | days per level |
| `-j` | `--jobs` | every core | processes to spread the work over |
| | `--save DIR` | | write every KPI at every level as `stress.csv` |

See [under pressure](#under-pressure).

### `vssim sweep`

```bash
uv run vssim sweep                          # 135 set-ups, best profit first
uv run vssim sweep -r 20 -f                 # up to 20 days each, racing out clear losers
uv run vssim sweep -r 20 --method ocba      # half the days, spent on the close calls
uv run vssim sweep -g 6-10 -e 0,2 -b wait   # your own ranges; least queueing first
uv run vssim sweep -g 8 -M 4-8              # how many mechanics for eight bays?
```

| short | long | default | meaning |
| --- | --- | --- | --- |
| `-a -i -g -e` | | `1-3`, `1-3`, `4-8`, `0-2` | counts to try: `1,2,3`, `1-3` or a mix like `1,4-6` |
| `-M` | `--mechanics` | one per bay | pool sizes to try |
| `-J` | `--juniors` | 0 | junior counts to try, beside `-M` |
| `-b` | `--best` | `profit` | what best means: `profit`, `value`, `wait` or `completion` |
| `-m` | `--model` | `hybrid` | which model to rank with |
| `-r` | `--reps` | 5 | days per set-up |
| `-f` | `--fast` | off | race: drop set-ups already clearly worse than the leader (`--method race`) |
| | `--method` | `full` | `full`, `race` or `ocba`: how the days are spent ([below](#find-a-better-set-up)) |
| | `--budget DAYS` | half the full sweep | facility-days in all, for `--method ocba` |
| `-j` | `--jobs` | every core | processes to spread the work over |
| `-n` | `--top` | 10 | rows to print |
| | `--save DIR` | | write every result as `sweep.csv` |

### `vssim sens`

```bash
uv run vssim sens                 # what moves profit, each assumption ±20%
uv run vssim sens -k wait -x 0.3  # what moves queueing, each ±30%
uv run vssim sens --morris 10 -r 5  # every assumption moving at once: interactions too
```

`-k` is `profit`, `value`, `wait` or `completion`; `-r` days per variant (10); `--morris PATHS` screens with that many Morris paths instead; `--save DIR` writes `sensitivity.csv` (or `morris.csv`). See [what matters](#what-matters).

### `vssim config` and `vssim fit`

```bash
uv run vssim config centre.toml            # the built-in centre, as a file
uv run vssim config big.toml -g 8 -M 6     # with changes
uv run vssim day -c examples/overloaded.toml   # one of the examples
uv run vssim fit visits.csv -o centre.toml --started work_start --finished work_end
uv run vssim fit visits.csv -o centre.toml --seen desk_start --gave-up left_at
uv run vssim fit visits.csv -o centre.toml --dayfirst   # dates written 5/3/2025 for 5 March
```

See [your own centre](#your-own-centre). `vssim config` with no path prints to the terminal. In Windows PowerShell 5, give a path rather than redirecting with `>`, which saves the file as UTF-16.

### `vssim plate`

```bash
uv run vssim plate                                         # plate.png, the default day
uv run vssim plate busy.svg -d 1.5 --caption "A busy Friday"
```

### Short tasks for development

```bash
uv run poe            # lists them
uv run poe test       # the tests
uv run poe check      # lint, types and tests: everything CI runs
uv run poe fmt        # format and auto-fix
uv run poe plate      # redraw the README's plate
```

---

## Your own centre

Every number the model runs on (arrival rates, service times, customer behaviour, wages, prices) has a built-in value. A **centre file** replaces any of them, without touching code.

```bash
uv run vssim config centre.toml     # write every value out, then edit it
uv run vssim day -c centre.toml     # run it; any option still overrides the file
```

Every key is optional, so a file can hold only what differs:

```toml
[centre]
general_bays = 6
mechanics = 5            # a shared pool; leave out for one mechanic per bay

[day]
hours = 9

[[shifts]]               # a third advisor for the morning rush
resource = "advisors"
from = 0                 # hours after opening
to = 2
count = 3

[[shifts]]               # lunch: two of the five mechanics on a break
resource = "mechanics"
from = 4
to = 5
count = 3

[money]
price_general_hourly = 132
```

A typo is an error, never silently ignored. Two examples come with the project: [`examples/us-shop.toml`](../examples/us-shop.toml) sets wages and labour rates from published US figures, with sources, and [`examples/overloaded.toml`](../examples/overloaded.toml) is the centre this project started from, with four times the demand its bays can take.

**Shifts and breaks.** A shift sets how many of one resource are on duty for part of the day: `advisors`, `inspection_bays`, `general_bays`, `express_bays` or `mechanics`. Outside its window the centre's own count applies. Someone going off duty finishes the job in hand first, so a break that starts while every mechanic is mid-repair begins only as each repair ends. Wages are paid for hours on duty. With overtime, the centre's own crew stays after closing.

**Mechanics.** By default each repair bay has its own mechanic, and the two act as one. Set `mechanics` (or `-M`) to make them a separate pool: a vehicle then takes a bay and waits in it for a free mechanic. More bays than mechanics lets vehicles be booked into bays while the work queues. The bays themselves can cost money too: `bay_per_hour` in `[money]`. A pool can also have `juniors` (in `[centre]`, or `-J`): cheaper (`wage_junior`, $28 an hour) and able to do express jobs only. An express job takes a junior or a mechanic, whichever is free first.

**Bookings, parts and absences.** These are off by default and set in a centre file:

```toml
[bookings]
per_day = 8            # slots spread evenly from `first` to `last` hours after opening
first = 0
last = 7
no_show = 0.1          # one booking in ten never turns up
spread = 10            # minutes early or late, standard deviation
first_in_line = true   # booked customers are served ahead of walk-ins

[jobs]
parts_wait_share = 0.15   # jobs that wait for a part; they keep the bay meanwhile

[times]
parts_wait = { mean = 120, std = 90 }

[absences]
rate = 0.05            # each person is off sick on a given day with this chance
```

Booked customers never drive past a queue, and `--demand` scales walk-ins only. A sweep over a few centre files with different `per_day` shows how many slots you can promise before walk-ins start giving up. While a part is on its way, the vehicle keeps its bay but a pooled mechanic works elsewhere, so parts waits call for more bays rather than more mechanics. With absences, both models and every set-up in a sweep lose the same people on the same day; whoever is off is not paid.

**Fitting to your records.** `vssim fit` reads a CSV with one row per visit and estimates, from the arrival times, the opening hours (a night shift across midnight included) and the arrival rate hour by hour; given when work started and finished, it also fits the general repair time. It writes a centre file with everything else unchanged:

```bash
uv run vssim fit visits.csv -o centre.toml --arrived checked_in --started work_start --finished work_end
```

Any date-time format pandas can read works. Year-first dates (`2025-03-05 09:15`) have one reading. For others, `vssim fit` reads 5/3 as 5 March or 3 May, whichever fits every row; when both do, as in a file that never reaches the 13th, it stops and asks you to say which with `--dayfirst` (5 March) or `--no-dayfirst` (3 May). A cell that is not a date-time stops the fit and is named, rather than being dropped quietly; blank cells are fine. Repairs longer than a day are dropped as vehicles left overnight. The fit needs at least 20 visits, and a few weeks of data give a steady hourly profile.

**Fitting patience.** If you also record when the front desk started on each vehicle (blank if it never did) and when customers who were never seen left, `--seen` and `--gave-up` fit patience too. Customers who were served still count: their wait shows their patience was at least that long. The fit scales every personality's patience by one factor and prints it with a 95% interval; it needs at least five customers who gave up, and a few dozen make the interval useful. Without these columns patience keeps its assumed value: [what matters](#what-matters) shows whether your conclusions depend on it.

---

## The dashboard

`uv run vssim app`. The sidebar sets the day; everything on the page follows it.

<img src="img/dashboard.png" alt="The dashboard: a sidebar of counts and sliders, four headline numbers with their difference from DES, and the One day tab with a stacked bar of outcomes and queue traces." width="860">

**The sidebar.** A centre file to upload (its values fill the sidebar), then the centre (advisors, three kinds of bay, mechanics, juniors) and the day: hours open, demand, overtime, *shifts and breaks* (a small table you can edit), *bookings, parts and absences* (bookings a day, no-shows, whether booked customers go first, the share of jobs waiting for parts and how long a part takes, the chance each person is off sick), the seed, and how many days to average over. *Download this centre* saves exactly what is on screen as a centre file.

**The four headline numbers** are the hybrid's means over those days, each with its 95% interval. Under each is how far DES differs, coloured only when the difference is significant; `(n.s.)` marks one that is not. Hover the `?` for the DES figure.

**The tabs.**

| tab | what it shows |
| --- | --- |
| _One day_ | where every arrival ended up, the four queues minute by minute, arrivals and completions by the hour, and each stage's waits |
| _Watch the day_ | the same day replayed as an animation, DES above and hybrid below: cars queue, take desks and bays, sour (hybrid) and leave. Play, pause, change speed or drag to any minute; hover a car to see who it is and what it is waiting for |
| _The customers_ | outcomes for each personality, and every hybrid customer's mood on arrival against their mood on leaving |
| _Across N days_ | mean waits, resource utilisation and money for both models, with intervals, and the full table |
| _Under pressure_ | both models as demand rises (below) |
| _Find a better set-up_ | the sweep (below): every day, racing (the default) or OCBA |
| _What matters_ | the sensitivity analysis (below): one at a time as a tornado chart, or all at once (Morris) to show interactions |
| _Data_ | downloads: both models' visits and queue traces, and the comparison table |

Every chart has hover detail. Results are cached, so moving a slider back is instant.

### Watch the day

<img src="img/replay.png" alt="The Watch the day tab five hours into the day: DES above, hybrid below, each a row of advisor desks, inspection bays and repair bays with cars as dots in the bays and two waiting in front, and running totals of served, drove past, gave up and money taken." width="860">

Each dot is a car. DES cars are blue; hybrid cars start cream and redden as their mood drops, so you can watch a queue turn and someone give up. A hollow dot is a car in a bay waiting for a mechanic, an amber ring one waiting for a part, a white ring a booked customer. On a narrow screen the arrive and pay columns fold away and the totals move under each lane's name. The player runs in your browser, so playing, pausing and dragging never rerun the simulation; change a setting in the sidebar and the next replay follows it.

---

## Reading the numbers

Every KPI, as defined in [`kpis.py`](../src/vssim/kpis.py):

| KPI | meaning |
| --- | --- |
| Arrivals | vehicles that turned up, including those that drove past |
| Completed | served and driven home |
| Balked | saw the bay queue from the lot and drove past |
| Reneged | joined a queue and gave up waiting |
| Still inside at close | in a queue or a bay when the doors shut (zero with overtime, unless they wait for staff who are off sick) |
| Repaired | jobs finished in a bay |
| Turned away at triage | triaged in a bay and out again: the centre could not do the work (5% of jobs) |
| Completion, balk, renege rate | each as a share of arrivals; with *still inside* they sum to 100% |
| Wait for an advisor, inspection, a bay | mean minutes queued, over the vehicles served at that stage |
| Wait in the bay for a mechanic | the same, with a separate pool of mechanics |
| Total wait per completed visit | the waits added up, per completed visit |
| Queueing per vehicle that came in | every minute queued by everyone who did not drive past, including waits cut short by giving up or by closing |
| Time in system (and 95th percentile) | arrival to departure, completed visits only |
| Advisors, inspection, general, express, mechanics busy | share of on-duty time each resource was in use |
| Overtime | minutes worked after closing |
| Revenue | billed for finished repairs: $120 flat for express, $50 plus $110 an hour for general |
| Wages | everyone on duty, for every hour on duty, including overtime |
| Bay running costs | `bay_per_hour` for every bay while open; $0 unless set |
| Net profit | revenue minus wages minus bay costs |
| Customers lost for good | the expected number who will not come back: 25% of those who drove past, 50% of those who gave up, and 5% per hour queued of those served |
| Future margin lost | customers lost for good × $400, the margin a returning customer would bring |
| Profit after lost goodwill | net profit minus the future margin lost |

Three things to keep in mind:

- **Most waits are among those who stayed.** A customer who gives up is not averaged into a stage wait or the total per completed visit, so a centre that loses impatient people looks *faster*. *Queueing per vehicle that came in* does not have this flaw; the sweep's `wait` objective uses it.
- **A blank is "no data", not zero.** With no express bays, express utilisation is blank; on a day nobody finished, mean waits are blank.
- **One day is noisy.** Two seeds can differ by more than two models. Use `vssim compare`, or the dashboard's *Across N days* tab, before drawing conclusions.

---

## Under pressure

`vssim stress`, or the dashboard's *Under pressure* tab, runs both models at several demand levels over the same days, and shows each KPI against demand with 95% bands.

On a quiet day nobody waits, so it hardly matters how customers feel about waiting: the two models agree. As demand rises they part company, not on how many vehicles get done (the bays decide that) but on how the rest are lost. In the plain queue they see the line and drive past; with moods, they join and give up. On the default centre (20 days per level) the two already differ at ×1, where about 5 points more customers give up with moods, and the gap keeps widening: by ×3 DES turns away 12 points more at the gate and the hybrid loses 14 points more in the queue, while completions stay within a point of each other from ×1.5.

Use it to decide whether the choice of model matters for *your* centre. If your days sit where the lines overlap, either model will do. If they sit where the lines part, which model you trust changes what you would expect to see, and patience is worth measuring.

---

## Find a better set-up

`vssim sweep` or the dashboard's *Find a better set-up* tab. Every combination of the counts you give is simulated over the same days: the same arrivals, the same customers, the same faults. The ranking is then about the set-up, not the luck of its draws. Ties go to the smaller head-count.

The result says, for each set-up, how far it falls short of the best (`gap`), with a 95% interval paired day by day, and whether it is a **contender**: a set-up the data cannot tell apart from the best. With few days there will be many contenders. Raise `-r` and the field narrows.

What *best* means is your choice, and each choice has a blind spot:

| `-b` | ranks by | watch out for |
| --- | --- | --- |
| `profit` | net profit | it ignores the customers turned away; a cheap centre can win by losing people |
| `value` | profit after lost goodwill | it is only as good as the goodwill assumptions; check them with `vssim sens -k value` |
| `wait` | queueing per vehicle that came in | it ignores cost, and drivers who never came in |
| `completion` | share of arrivals served | it ignores cost; it will happily hire everyone |

If the best set-up sits at the edge of a range (for example the most general bays you allowed), the true best is probably outside it: widen the range.

**Racing** (`-f`, on by default in the dashboard). A large grid is mostly set-ups that are plainly worse. Racing gives every set-up three days, drops those already significantly worse than the leader, then doubles the days for the rest, until `-r` days or one set-up is left. Each round's drops are corrected for making many comparisons at once (Holm's method), so a set-up as good as the leader is rarely dropped. On the default 135-set-up grid with `-r 10` it simulates 66–91% of the facility-days, finds the same best and keeps the same contenders as the full sweep. A set-up raced out early keeps its shorter record (the `days` column) and is never a contender.

**OCBA** (`--method ocba`). Racing only stops spending on losers. OCBA gives every set-up three days, then spends a fixed budget (`--budget`, half the full sweep by default) a round at a time on the set-ups whose comparison with the leader is closest and noisiest, never more than `-r` days to one. Use it when the grid has a handful of close contenders and you want the most certainty about them for the days you can afford.

Means and intervals over eight days or more are adjusted for how many vehicles happened to arrive each day (a *control variate*): a quiet day's low revenue is not held against a set-up. It narrows the intervals for nothing.

---

## What matters

Every number in the model is an assumption, so the useful question is which ones the answer hangs on. `vssim sens` (or the dashboard's *What matters* tab) turns each assumption down and up by 20%, one at a time, replays the same days, and reports how far the chosen KPI moves, with a 95% interval for each paired difference.

| assumption | what is scaled |
| --- | --- |
| Arrivals | the arrival rate at every hour |
| General repair time, express repair time, inspection time, booking-in time | the mean and spread of that time |
| Fetching parts | the fixed parts run |
| Customer patience | every personality's patience |
| Mood decay | how fast waiting sours a mood (hybrid only) |
| Share of express jobs | the share of small jobs |
| Prices, wages | every price, every wage |
| Customer lifetime value | the goodwill figures (only for `-k value`) |

The longest bars are the numbers worth measuring at your own centre. The analysis moves one assumption at a time, so effects that only appear together are not captured.

**Interactions.** `vssim sens --morris 10` moves every assumption at once along ten random paths and reports, for each, its typical *size* of effect (μ*), its *direction* (μ) and its *spread* (σ). A spread near zero means the effect is the same however the others are set; a spread as big as the size means it depends on them, so measure that assumption together with the ones it interacts with. It costs about as many points as five tornados; `-r 5` days per point is usually enough.

---

## Plates

`vssim plate` draws one day, both models side by side. Each vehicle is a thread from arrival to leaving, stacked in order of arrival:

- a solid teal thread ending in a dot: served;
- a plum thread ending in a bar: gave up waiting;
- a lone mustard ring: drove past;
- a faint thread running to the edge: still inside at closing time.

The shaded columns are the rush hours, darker where busier; hatched columns take no new vehicles. The format follows the file name: `.png`, `.svg` or `.pdf`.

---

## Recipes

**Is a second express bay worth it?**

```bash
uv run vssim compare -e 1 -r 40
uv run vssim compare -e 2 -r 40
```

Or rank both directly: `uv run vssim sweep -a 2 -i 2 -g 5 -e 1,2 -r 40`.

**What does a 30% busier day do?** `uv run vssim compare -d 1.3`

**At what demand does the centre break?** `uv run vssim stress -x 1,1.25,1.5,1.75,2 -k completion_rate,wait_entered`

**Should we finish the work after closing?** `uv run vssim compare -o` and compare *Overtime*, *Wages* and *Completed* against a run without `-o`.

**Would a third advisor in the morning rush pay?** Add the shift to a centre file and `vssim compare -c centre.toml`, then without it.

**Bays or mechanics?** `uv run vssim sweep -a 2 -i 2 -g 5-9 -e 1 -M 4-8 -f -r 20`

**Get the raw data into a notebook.**

```python
from vssim import Facility, Scenario, Shift, simulate, compare, load

run = simulate("hybrid", Scenario(facility=Facility(general_bays=7)), seed=1)
run.visits  # one row per vehicle
run.trace  # one row per minute
compare(Scenario(demand=1.2), reps=30)
morning = Scenario(shifts=(Shift("advisors", 0, 2, 3),))
mine = load("centre.toml")  # a centre file, as a Scenario
```

---

## Put it online

The dashboard runs on [Streamlit Community Cloud](https://streamlit.io/cloud) for free, straight from the repository:

1. Push the repository to GitHub.
2. At [share.streamlit.io](https://share.streamlit.io), choose *Create app*, then this repository, the branch, and `app.py` as the main file.
3. Under *Advanced settings*, pick Python 3.12, and deploy.

Community Cloud installs from `uv.lock`, so the app runs the same versions as your machine. A free app sleeps after a while without visitors and wakes on the next visit. The sweep and the sensitivity analysis use every core the host gives them, which on the free tier is few: keep the grids small there.

---

## Questions

**Why do DES and the hybrid have the same arrivals?** On purpose. Both replay the same day, so any difference between them comes from how customers behave, not from luck. See [common random numbers](how-it-works.md#the-same-day-twice-common-random-numbers).

**Why does the hybrid have fewer balks but more reneges?** Its customers are never more patient than DES ones, so they abandon queues sooner. That keeps the bay queues shorter, so fewer arrivals see a long queue and drive past. They join instead, and some of them give up.

**Why do the two models agree so closely on the default centre?** It is busy but coping, so queues are short and moods barely move. Try `vssim compare -c examples/overloaded.toml`, the centre this project started from, or `vssim stress`.

**The sweep printed a warning about a process pool.** Some environments cannot start worker processes. The sweep then runs in one process; the results are identical, only slower.

**Can I change the costs, prices or behaviour?** Yes, with a [centre file](#your-own-centre); the defaults are in [`params.py`](../src/vssim/params.py).

**Is there real data behind the defaults?** Mostly not: no open dataset records service-centre arrivals, waits and walk-outs together. [How it works](how-it-works.md#where-the-numbers-come-from) lists what does exist; `vssim fit` is the way to bring your own.
