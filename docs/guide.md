# The guide

How to run vssim, what each command does, and how to read what it tells you. For the model itself (the queues, the moods, the statistics) see [how-it-works.md](how-it-works.md).

---

## Contents

1. [Installing](#installing)
2. [Commands](#commands)
3. [The dashboard](#the-dashboard)
4. [Reading the numbers](#reading-the-numbers)
5. [Find a better set-up](#find-a-better-set-up)
6. [Plates](#plates)
7. [Recipes](#recipes)
8. [Questions](#questions)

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

Five commands. Each has `-h` for its options.

| command | what it does |
| --- | --- |
| `vssim app` | opens the dashboard in your browser |
| `vssim day` | simulates one day under both models and prints every KPI |
| `vssim compare` | runs both models over many paired days and prints means with 95% intervals |
| `vssim sweep` | tries many set-ups, ranks them, and flags those it cannot tell from the best |
| `vssim plate` | draws one day as a printed plate (PNG, SVG or PDF) |

### The day: options every command shares

| short | long | default | meaning |
| --- | --- | --- | --- |
| `-a` | `--advisors` | 2 | service advisors booking vehicles in |
| `-i` | `--inspection` | 2 | inspection bays |
| `-g` | `--general` | 5 | general repair bays |
| `-e` | `--express` | 1 | express bays for small jobs; `0` sends small jobs to general bays |
| `-H` | `--hours` | 10 | hours the doors are open |
| `-d` | `--demand` | 1 | multiplies the arrival rate at every hour; `1.2` is a day 20% busier |
| `-o` | `--overtime` | off | after closing, keep working until everyone inside has left (and pay for it) |
| `-s` | `--seed` | 42 | the random seed; same seed, same day |

`vssim sweep` takes lists instead of single counts for `-a -i -g -e` (see [below](#find-a-better-set-up)).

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

`--save DIR` writes `des_visits.csv`, `hybrid_visits.csv` (one row per vehicle), `des_trace.csv`, `hybrid_trace.csv` (one row per minute: queue lengths and resources in use), `kpis.json` and `plate.png`.

### `vssim compare`

```bash
uv run vssim compare            # 20 paired days
uv run vssim compare -r 50      # 50, for tighter intervals
```

Each row is `mean ± half-width` of a 95% interval. The last column is the hybrid minus DES, computed day by day; a `*` means its interval excludes zero, so the models really do disagree on that KPI. `--save DIR` writes the table as `compare.csv`.

### `vssim sweep`

```bash
uv run vssim sweep                          # 135 set-ups, best profit first
uv run vssim sweep -g 6-10 -e 0,2 -b wait   # your own ranges; fastest service first
uv run vssim sweep -r 20 -j 4               # 20 days per set-up, on 4 processes
```

| short | long | default | meaning |
| --- | --- | --- | --- |
| `-a -i -g -e` | | `1-3`, `1-3`, `4-8`, `0-2` | counts to try: `1,2,3`, `1-3` or a mix like `1,4-6` |
| `-b` | `--best` | `profit` | what best means: `profit`, `wait` or `completion` |
| `-m` | `--model` | `hybrid` | which model to rank with |
| `-r` | `--reps` | 5 | days per set-up |
| `-j` | `--jobs` | every core | processes to spread the work over |
| `-n` | `--top` | 10 | rows to print |
| | `--save DIR` | | write every result as `sweep.csv` |

### `vssim plate`

```bash
uv run vssim plate                                   # plate.png, the default day
uv run vssim plate busy.svg -d 1.5 -c "A busy Friday"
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

## The dashboard

`uv run vssim app`. The sidebar sets the day; everything on the page follows it.

<img src="img/dashboard.png" alt="The dashboard: a sidebar of counts and sliders, four headline numbers with their difference from DES, and the One day tab with a stacked bar of outcomes and queue traces." width="860">

**The sidebar.** The centre (advisors and three kinds of bay), then the day: hours open, demand, overtime, the seed, and how many days to average over.

**The four headline numbers** are the hybrid's means over those days, each with its 95% interval. Under each is how far DES differs, coloured only when the difference is significant; `(n.s.)` marks one that is not. Hover the `?` for the DES figure.

**The tabs.**

| tab | what it shows |
| --- | --- |
| _One day_ | where every arrival ended up, the four queues minute by minute, arrivals and completions by the hour, and each stage's waits |
| _The customers_ | outcomes for each personality, and every hybrid customer's mood on arrival against their mood on leaving |
| _Across N days_ | mean waits, resource utilisation and money for both models, with intervals, and the full table |
| _Find a better set-up_ | the sweep (below) |
| _Data_ | downloads: both models' visits and queue traces, and the comparison table |

Every chart has hover detail. Results are cached, so moving a slider back is instant.

---

## Reading the numbers

Every KPI, as defined in [`kpis.py`](../src/vssim/kpis.py):

| KPI | meaning |
| --- | --- |
| Arrivals | vehicles that turned up, including those that drove past |
| Completed | served and driven home |
| Balked | saw the bay queue from the lot and drove past |
| Reneged | joined a queue and gave up waiting |
| Still inside at close | in a queue or a bay when the doors shut (zero with overtime) |
| Repaired | jobs finished in a bay |
| Turned away at triage | reached a bay, but the centre could not do the work (5% of jobs) |
| Completion, balk, renege rate | each as a share of arrivals; with *still inside* they sum to 100% |
| Wait for an advisor, inspection, a bay | mean minutes queued, over the vehicles served at that stage |
| Total wait per completed visit | the three waits added up, per completed visit |
| Time in system (and 95th percentile) | arrival to departure, completed visits only |
| Advisors, inspection, general, express busy | share of the day each resource was in use |
| Overtime | minutes worked after closing |
| Revenue | billed for finished repairs: $120 flat for express, $50 plus $80 an hour for general |
| Wages | every staff member, for the whole day including overtime |
| Net profit | revenue minus wages |
| Revenue lost to walk-outs | $100 per balk or renege: an estimate of business lost, shown beside profit, not taken from it |

Three things to keep in mind:

- **Waits are among those who stayed.** A customer who gives up is not averaged into a wait, so a centre that loses impatient people looks *faster*. Read waits beside the renege rate.
- **A blank is "no data", not zero.** With no express bays, express utilisation is blank; on a day nobody finished, mean waits are blank.
- **One day is noisy.** Two seeds can differ by more than two models. Use `vssim compare`, or the dashboard's *Across N days* tab, before drawing conclusions.

---

## Find a better set-up

`vssim sweep` or the dashboard's fourth tab. Every combination of the counts you give is simulated over the same days: the same arrivals, the same customers, the same faults. The ranking is then about the set-up, not the luck of its draws. Ties go to the smaller head-count.

The result says, for each set-up, how far it falls short of the best (`gap`), with a 95% interval paired day by day, and whether it is a **contender**: a set-up the data cannot tell apart from the best. With few days there will be many contenders. Raise `-r` and the field narrows.

What *best* means is your choice, and each choice has a blind spot:

| `-b` | ranks by | watch out for |
| --- | --- | --- |
| `profit` | net profit | it ignores the customers turned away; a cheap centre can win by losing people |
| `wait` | total wait per completed visit | it can be won by losing the impatient (see above); check the renege rate |
| `completion` | share of arrivals served | it ignores cost; it will happily hire everyone |

If the best set-up sits at the edge of a range (for example the most general bays you allowed), the true best is probably outside it: widen the range.

---

## Plates

`vssim plate` draws one day, both models side by side. Each vehicle is a thread from arrival to leaving, stacked in order of arrival:

- a solid green thread ending in a dot: served;
- a red thread ending in a bar: gave up waiting;
- a lone ochre ring: drove past;
- a faint thread running to the edge: still inside at closing time.

The shaded columns are the rush hours, darker where busier. The format follows the file name: `.png`, `.svg` or `.pdf`.

---

## Recipes

**Is a second express bay worth it?**

```bash
uv run vssim compare -e 1 -r 40
uv run vssim compare -e 2 -r 40
```

Or rank both directly: `uv run vssim sweep -a 2 -i 2 -g 5 -e 1,2 -r 40`.

**What does a 30% busier day do?** `uv run vssim compare -d 1.3`

**Should we finish the work after closing?** `uv run vssim compare -o` and compare *Overtime*, *Wages* and *Completed* against a run without `-o`.

**Get the raw data into a notebook.**

```python
from vssim import Facility, Scenario, simulate, compare

run = simulate("hybrid", Scenario(facility=Facility(general_bays=7)), seed=1)
run.visits  # one row per vehicle
run.trace  # one row per minute
compare(Scenario(demand=1.2), reps=30)
```

---

## Questions

**Why do DES and the hybrid have the same arrivals?** On purpose. Both replay the same day, so any difference between them comes from how customers behave, not from luck. See [common random numbers](how-it-works.md#the-same-day-twice-common-random-numbers).

**Why does the hybrid have fewer balks but more reneges?** Its customers are never more patient than DES ones, so they abandon queues sooner. That keeps the bay queues shorter, so fewer arrivals see a long queue and drive past. They join instead, and some of them give up.

**The sweep printed a warning about a process pool.** Some environments cannot start worker processes. The sweep then runs in one process; the results are identical, only slower.

**Can I change the costs, prices or behaviour?** Yes: every assumption is a named constant in [`params.py`](../src/vssim/params.py).
