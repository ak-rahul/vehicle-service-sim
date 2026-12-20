# How vssim works

The technical side: what is simulated, the mathematics behind it, how results are made trustworthy, and how the code is laid out. For using it, see [guide.md](guide.md).

---

## Contents

1. [The shape of it](#the-shape-of-it)
2. [Two models, one day](#two-models-one-day)
3. [Arrivals](#arrivals)
4. [The route through the centre](#the-route-through-the-centre)
5. [Customers and their moods](#customers-and-their-moods)
6. [The same day twice: common random numbers](#the-same-day-twice-common-random-numbers)
7. [Money](#money)
8. [Many days, not one](#many-days-not-one)
9. [Searching for a better set-up](#searching-for-a-better-set-up)
10. [What the model leaves out](#what-the-model-leaves-out)
11. [What the tests check](#what-the-tests-check)
12. [Code layout](#code-layout)
13. [Developing](#developing)
14. [References](#references)

---

## The shape of it

A heavy-vehicle service centre over one working day. Vehicles arrive, queue for a service advisor, queue for an inspection bay, queue for a repair bay, pay and leave. At each queue the customer may lose patience. On arrival they may see the queue for bays and not stop at all.

```
            ┌── balk: the bay queue looks too long
 arrival ───┤
            └─► advisor ─► inspection ─► repair bay ─► paperwork ─► home
                  │            │          (express or general)
                  └────────────┴──────────────┴─► renege: gave up waiting
```

The engine is [SimPy](https://simpy.readthedocs.io): each vehicle is a process, each resource a priority queue, and the clock jumps from event to event. A ten-hour day of about 115 vehicles takes around 50 ms.

## Two models, one day

The point of the project is to compare two ways of modelling the same centre.

- **DES** (discrete-event simulation) treats customers as tokens with a fixed patience: each will queue for up to *B* minutes at any stage, and will not join if *k* or more vehicles are visibly waiting for a bay. *B* and *k* depend on personality, but never change.
- **Hybrid** (DES plus agents) gives each customer a mood that waiting wears down. A worse mood means less patience, a lower bar for driving past, and for the most aggressive, a push to the front of the queue. The physical centre is the same DES; the customers are agents riding on it.

Both run in one engine ([`engine.py`](../src/vssim/engine.py)). They share arrivals, jobs, routing and resources, and differ only in the `Customer` policy plugged in ([`customers.py`](../src/vssim/customers.py)): `PlainCustomer` or `MoodyCustomer`. So a difference between them is a difference in behaviour and nothing else.

## Arrivals

Arrivals follow a **non-homogeneous Poisson process**: random, but at a rate λ(t) that changes through the day ([`params.py`](../src/vssim/params.py)).

| minutes after opening | rate | vehicles an hour |
| --- | --- | --- |
| 0–120 | 3 λ | 18 (morning drop-off) |
| 120–180 | 1.5 λ | 9 |
| 180–240 | λ | 6 |
| 240–300 | 1.5 λ | 9 |
| 300–420 | 3 λ | 18 (lunch-time drop-off) |
| after 420 | λ | 6 |

with λ = 0.1 a minute, repeating every 24 hours. `--demand` multiplies the whole profile.

The process is sampled by **thinning** (Lewis and Shedler, 1979): candidates arrive as a plain Poisson process at the peak rate λ_max; each is kept with probability λ(t)/λ_max. This is exact, provided λ_max bounds λ(t) everywhere, which [`test_model.py`](../tests/test_model.py) checks. Arrivals stop when the doors close.

## The route through the centre

| stage | resource | service time (minutes) |
| --- | --- | --- |
| booking in | advisor | lognormal, mean 5, sd 1.5 |
| inspection | inspection bay | lognormal, mean 10, sd 2 |
| drive in, clarify the work | repair bay | 1 and 3, each ±10% |
| order, fetch parts | repair bay | 2 and 10, each ±10% |
| repair | repair bay | lognormal: general mean 120, sd 20; express mean 30, sd 5 |
| final check | repair bay | 5 ±10% |
| paperwork and payment | none | 5 ±10% |

Service times are **lognormal**: positive, and skewed so that most jobs are routine and a few run long. Each is specified by the mean and standard deviation of the times themselves, converted to the underlying normal's parameters by σ² = ln(1 + s²/m²) and μ = ln m − σ²/2.

20% of jobs are small enough for an **express bay**. If the centre has none, they queue for a general bay. 5% of jobs cannot be done at all (no parts or tooling): they are triaged in the bay and leave without a repair.

The vehicle holds a resource for the whole of its service there, and releases it before queueing for the next. Paperwork needs no resource.

**Closing time.** By default the day stops at the horizon and whatever is still inside is reported as *still inside*. With `--overtime`, arrivals still stop, but the staff work on until the last vehicle has left, and are paid for every minute.

## Customers and their moods

Every customer has a personality, drawn on arrival:

| personality | share | patience *B* when content (minutes) | drives past at *k* waiting | mood decay α (per minute) |
| --- | --- | --- | --- | --- |
| Conservative | 20% | lognormal, mean 90, sd 15 | 10 | 0.005 |
| Steady | 50% | lognormal, mean 67.5, sd 11.25 | 6 | 0.010 |
| Aggressive | 30% | lognormal, mean 30, sd 7.5 | 3 | 0.020 |

### In the DES model

The customer drives past if *k* or more vehicles are queueing for bays; otherwise they queue for up to *B* minutes at each stage (never less than two).

### In the hybrid model

The customer also has a **mood** E in [0, 1], drawn on arrival from Normal(0.8, 0.1) and clipped to [0.1, 1]. While they queue, it decays exponentially, and it carries over from one queue to the next:

  E(t) = E₀ · e^(−α t)

Mood changes three things.

**Patience.** At a queue joined in mood E, their patience after waiting t minutes is B · E(t). They give up when the wait catches up with their patience:

  t = B · E · e^(−α t)

That equation has a closed-form root. Multiplying both sides by α e^(αt) gives (αt) e^(αt) = α B E, which is the defining equation of the [Lambert W function](https://en.wikipedia.org/wiki/Lambert_W_function), so

  t* = W(α B E) / α

computed with `scipy.special.lambertw`. The simulation schedules the customer's departure at exactly t* (or at two minutes, if t* is shorter), racing it against the resource request. There is no polling and no interrupt: whichever event fires first wins. With α = 0 it reduces to the DES rule, t* = B·E.

Because E ≤ 1, a hybrid customer is never more patient than the same customer under DES, and each wait makes the next queue's patience shorter.

**Driving past.** A customer whose mood is below 0.5 drives past at 60% of their usual threshold (at least one vehicle).

**Escalation.** An Aggressive customer whose mood has fallen below 0.4 is served ahead of the queue (priority 0 instead of 1). Priority is decided at each queue, from the mood at that moment, so a customer can be escalated after a long first wait.

These rules are the project's assumptions, stated plainly; they are not calibrated against a particular centre's data. A field-tested psychological model of waiting-line dissatisfaction, combined with DES and agents in a similar way, is in Alvarado-Valencia, Tueti Silva and Montoya-Torres (2017).

## The same day twice: common random numbers

Comparing two models (or two set-ups) on different random days mixes the difference you care about with the difference in luck. vssim removes the luck with **common random numbers**:

- Arrival times come from one random stream, keyed by the seed alone.
- Everything random about vehicle *n* (personality, mood, patience, express or not, repairable or not, every service time) comes from *its own* stream, keyed by (seed, n), and is drawn the moment it arrives, in a fixed order, whether or not it is later used.

So vehicle 17 brings the same driver with the same fault to DES and to the hybrid, and to every set-up the sweep tries, however differently the day unfolds around it. Streams are NumPy `Generator`s seeded through `SeedSequence` with keys of equal length, so no two can alias.

## Money

| | |
| --- | --- |
| wages | advisor $25, inspector $30, mechanic $40 an hour; one per desk or bay, paid for the whole day including overtime |
| express repair | $120 flat |
| general repair | $50 plus $80 an hour of bay time |
| a walk-out | $100 of business lost (balk or renege) |

Revenue is booked when a repair finishes. **Net profit** is revenue minus wages. **Revenue lost to walk-outs** is reported beside profit but not subtracted from it: it is an estimate of business forgone, not cash spent.

## Many days, not one

A single day is one draw from a noisy process. `compare` and the dashboard's *Across N days* tab run *N* independent days (seeds *s*, *s*+1, …) and report, for every KPI, the mean and the half-width of a 95% Student-t interval:

  x̄ ± t₀.₉₇₅,ₙ₋₁ · s / √n

The **difference** between the models is computed day by day (hybrid minus DES on the same seed), and its interval is built from those *n* paired differences. Because both models see the same day, most of the day-to-day noise cancels, and the paired interval is far narrower than either model's own. A difference is marked significant when its interval excludes zero.

On the default centre over 30 days, for example:

| KPI | DES | Hybrid | Hybrid − DES |
| --- | --- | --- | --- |
| balk rate | 44.6 ± 1.9% | 30.9 ± 2.1% | −13.7 |
| renege rate | 22.7 ± 1.3% | 37.8 ± 1.6% | +15.1 |
| wait for a bay | 36.6 ± 1.7 min | 18.9 ± 1.2 min | −17.7 |
| completion rate | 24.3 ± 1.1% | 23.5 ± 1.1% | −0.7 |
| general bays busy | 94.3 ± 0.3% | 94.0 ± 0.4% | −0.4 (n.s.) |

The two models agree on throughput and disagree sharply on *how* customers are lost: the plain queue loses them at the gate, the moody one in the queue. The general bays are busy 94% of the day in both, which says where the bottleneck is.

## Searching for a better set-up

`sweep` ([`experiment.py`](../src/vssim/experiment.py)) evaluates every combination of the given counts over the same *n* days and ranks them by the chosen objective; ties go to the smaller head-count. Work is spread over a process pool (falling back to a single process where a pool cannot start).

Ranking by the mean alone overstates certainty: with few days, the top few are often indistinguishable. So for each set-up the sweep also computes its **gap** to the best, paired day by day, with a 95% interval. A set-up whose gap interval includes zero is a **contender**: the data cannot tell it from the best. This is a simple, honest form of ranking and selection; raising the number of days narrows the field.

## What the model leaves out

- **No calibration data.** Rates, times, prices and behaviours are plausible assumptions, all in [`params.py`](../src/vssim/params.py), not fitted to a real centre.
- **No staff breaks, shifts or absences.** Every resource is available all day.
- **One mechanic per bay.** Bays and mechanics are the same resource.
- **No pre-emption.** An escalated customer jumps the queue, but nobody is pulled out of service.
- **No contagion.** One customer's mood does not affect another's.
- **No return visits.** A customer who walks out is gone; their cost is the flat $100.
- **Waits are censored.** Waits are averaged over those who were served; the guide explains [why that matters](guide.md#reading-the-numbers).

## What the tests check

`uv run poe test` runs about 80 tests ([`tests/`](../tests)) in half a minute. Beyond the usual input checks, they test the claims made on this page:

- the lognormal draws have the stated means and spreads; λ_max bounds λ(t); the mean number of arrivals over 60 days matches ∫λ(t)dt within 5%; demand ×2 doubles arrivals;
- the Lambert W renege time solves t = B·E·e^(−αt) to 1e-9; DES customers give up exactly at their patience; hybrid customers never later than under DES, and leave in a worse mood;
- a seed reproduces a day exactly; both models see identical arrivals and jobs; every arrival has exactly one outcome and the outcomes add up;
- no resource is ever over capacity; with overtime nobody is left inside and wages rise;
- the t-interval matches SciPy's; the paired difference in arrivals is exactly zero; the sweep's ranking is ordered and its process pool and inline runs agree;
- every CLI command runs and writes its files, and the dashboard renders every tab, runs a sweep and applies its result.

## Code layout

```
src/vssim/
  params.py       every number the model runs on; Facility; LogNormal; λ(t)
  customers.py    Job (one vehicle's random attributes), PlainCustomer, MoodyCustomer, renege_time
  engine.py       Scenario, the Centre's resources, the vehicle's route, simulate() → Run
  kpis.py         the KPI definitions, their units and formats, kpis(run)
  experiment.py   replicate(), compare(), grid(), sweep(), interval()
  charts.py       the dashboard's Plotly figures and palette
  plate.py        the printed plate (Matplotlib)
  dashboard.py    the Streamlit app
  cli.py          the vssim command
app.py            entry point for `streamlit run` and Streamlit Community Cloud
tests/            pytest
docs/             this, the guide, the audit, images
```

A `Run` holds a day's `visits` (one row per vehicle: arrival, personality, outcome, where it left, each wait, revenue, mood) and its `trace` (one row per minute: each queue's length and each resource's use). Every KPI is computed from those two tables.

## Developing

```bash
uv sync               # the environment, including dev tools
uv run poe check      # lint (ruff), types (mypy --strict), tests: what CI runs
uv run poe fmt        # format and auto-fix
uv run poe cov        # tests with coverage
uv run poe plate      # redraw docs/img/plate.png
```

CI ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)) runs lint and types once, the tests on Python 3.11 to 3.13 on Linux and on Windows, builds the package, and audits the locked dependencies. Dependabot keeps `uv.lock` and the actions current.

To change an assumption, edit [`params.py`](../src/vssim/params.py). To add a KPI, add it to `KPIS` and to the dictionary `kpis()` returns in [`kpis.py`](../src/vssim/kpis.py); the CLI, the dashboard table and the sweep pick it up from there.

## References

- Lewis, P. A. W. and Shedler, G. S. (1979). Simulation of nonhomogeneous Poisson processes by thinning. *Naval Research Logistics Quarterly* 26(3), 403–413.
- Law, A. M. (2015). *Simulation Modeling and Analysis*, 5th ed. McGraw-Hill. Replications, confidence intervals and common random numbers.
- Corless, R. M. et al. (1996). On the Lambert W function. *Advances in Computational Mathematics* 5, 329–359.
- Alvarado-Valencia, J. A., Tueti Silva, C. and Montoya-Torres, J. R. (2017). Modeling and simulation of customer dissatisfaction in waiting lines and its effects. *Simulation* 93. [doi:10.1177/0037549716678477](https://doi.org/10.1177/0037549716678477)
