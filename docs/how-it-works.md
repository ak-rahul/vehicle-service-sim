# How vssim works

The technical side: what is simulated, the mathematics behind it, how results are made trustworthy, and how the code is laid out. For using it, see [guide.md](guide.md).

---

## Contents

1. [The shape of it](#the-shape-of-it)
2. [Two models, one day](#two-models-one-day)
3. [Arrivals](#arrivals)
4. [The route through the centre](#the-route-through-the-centre)
5. [Staff rotas](#staff-rotas)
6. [Customers and their moods](#customers-and-their-moods)
7. [The same day twice: common random numbers](#the-same-day-twice-common-random-numbers)
8. [Money and goodwill](#money-and-goodwill)
9. [Many days, not one](#many-days-not-one)
10. [Under pressure](#under-pressure)
11. [Searching for a better set-up](#searching-for-a-better-set-up)
12. [Which assumptions matter](#which-assumptions-matter)
13. [Where the numbers come from](#where-the-numbers-come-from)
14. [What the model leaves out](#what-the-model-leaves-out)
15. [What the tests check](#what-the-tests-check)
16. [Code layout](#code-layout)
17. [Developing](#developing)
18. [References](#references)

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

The engine is [SimPy](https://simpy.readthedocs.io): each vehicle is a process, each resource a priority queue, and the clock jumps from event to event. A ten-hour day takes about 30 ms at the default 25 vehicles and about 50 ms at 115.

## Two models, one day

The point of the project is to compare two ways of modelling the same centre.

- **DES** (discrete-event simulation) treats customers as tokens with a fixed patience: each will queue for up to *B* minutes at any stage, and will not join if *k* or more vehicles are visibly waiting for a bay. *B* and *k* depend on personality, but never change.
- **Hybrid** (DES plus agents) gives each customer a mood that waiting wears down. A worse mood means less patience, a lower bar for driving past, and for the most aggressive, a push to the front of the queue. The physical centre is the same DES; the customers are agents riding on it.

Both run in one engine ([`engine.py`](../src/vssim/engine.py)). They share arrivals, jobs, routing and resources, and differ only in the `Customer` policy plugged in ([`customers.py`](../src/vssim/customers.py)): `PlainCustomer` or `MoodyCustomer`. So a difference between them is a difference in behaviour and nothing else.

## Arrivals

Arrivals follow a **non-homogeneous Poisson process**: random, but at a rate λ(t) that changes through the day ([`params.py`](../src/vssim/params.py)).

| hours after opening | rate | vehicles an hour |
| --- | --- | --- |
| 0–2 | 1.5 λ | 3.75 (morning drop-off) |
| 2–4 | λ | 2.5 |
| 4–5 | 1.25 λ | 3.1 (lunch hour) |
| 5–8 | λ | 2.5 |
| 8–10 | 0 | none: the last drop-off is two hours before closing |

with λ = 2.5 an hour, repeating every 24 hours: about 25 vehicles a day. `--demand` multiplies the whole profile; a centre file can replace it, hour by hour (`[arrivals]`).

This is a busy centre that copes: its general bays are busy about three quarters of the day, and about one customer in eight gives up. The centre this project started from had λ = 6 with heavier rushes and no last drop-off, about 114 vehicles a day for the same five general bays; it is kept as [`examples/overloaded.toml`](../examples/overloaded.toml), and is where the two models disagree most.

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

**Mechanics.** By default a repair bay and its mechanic are one resource. With a separate pool (`mechanics` in a centre file, `-M` on the command line), a vehicle that gets a bay then waits in it for a free mechanic, who stays for the whole bay time. That wait cannot be abandoned (the car is already in the bay), but it still wears the hybrid customer's mood down. With as many mechanics as bays, the pooled model reproduces the merged one exactly; a test checks it.

**Junior mechanics.** A pool can also have juniors (`juniors` in a centre file), paid less ($28 an hour), who can do express jobs only. An express job asks for a junior and a mechanic at once and takes whichever is free first, a junior if both are; a general job waits for a mechanic.

**Waiting for parts.** A share of repairable jobs (`parts_wait_share`, 0 by default) need a part that is not in stock. The repair stops halfway, the part arrives after a lognormal wait (mean 120, sd 90 minutes), and the repair resumes. The vehicle keeps its bay throughout; a mechanic from a shared pool goes to work elsewhere and has to be found again when the part comes. So parts waits use up bays more than mechanics, which is what decides whether a centre needs more of one or the other.

**Booked customers.** On top of the walk-ins, a centre can take `per_day` bookings, spread evenly between two times. Each booked customer turns up with probability 1 − no-show (90% by default), up to Normal(0, 10) minutes early or late. Having booked, they never drive past, and with `first_in_line` they are served ahead of walk-ins at every queue. Bookings come from a random stream of their own, so adding them leaves the walk-ins exactly as they were, and `--demand` scales walk-ins only. A sweep over centre files with different caps shows how many slots a centre can promise before walk-ins start to suffer.

**Closing time.** By default the day stops at the horizon and whatever is still inside is reported as *still inside*. With `--overtime`, arrivals still stop, but the staff work on until the last vehicle has left, and are paid for every minute. If the work can never finish (the only mechanic is off sick, so a car in a bay would wait for ever), overtime ends as soon as nothing more can happen: once nothing is left to happen but waiting, the day is over and those cars are *still inside*. A 24-hour cap stays as a backstop.

## Staff rotas

A **shift** changes how many of one resource are on duty between two times. SimPy resources have a fixed capacity, so each is built at the largest size it will have all day, and the units off duty are taken by *staff requests* at a priority above every customer's. Going off duty is a request like any other: if every unit is busy, it waits for the first to finish. So a mechanic finishes the job in hand before a break, and nobody starts a new job on a desk that is about to close. Coming back on releases the request.

**Absences.** With `absences.rate` above 0, each member of staff is off sick on a given day with that probability, independently. Whoever is absent is missing from every shift that day and is not paid. Staff hold places on the rota: with *n* on duty, the first *n* are in, so someone who works only on a shift that brings in extra staff is missed during that shift, and the regulars are untouched. Bays count as staff only when each has its own mechanic. Who is off comes from a stream keyed by the seed and the resource, so both models, and every set-up in a sweep, lose the same people on the same day.

Queue lengths, utilisation and the balking decision count customers only, never staff requests; utilisation is busy time over on-duty time. Wages are paid per unit-hour on duty, from the rota. An express job goes to a general bay while no express bay is staffed, judged when it reaches the bays, not when it arrives. A unit freed at the very instant a customer's patience runs out serves that customer. After closing, with overtime, the centre's own counts apply until the last vehicle leaves.

**The replay.** Every move a vehicle makes is logged as it happens: `Run.events` has one row per move (arrived, queueing or served at each stage, waiting for a mechanic or a part, paying, and how it left), with the customer's mood at that moment. Logging draws no random numbers, so it changes nothing else. The dashboard's *Watch the day* tab hands both models' logs to a small canvas player in the browser ([`replay.py`](../src/vssim/replay.py), [`replay.html`](../src/vssim/replay.html)), which animates them without rerunning anything: a mood between two moves is filled in exponentially, as it decays.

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

## Money and goodwill

| | |
| --- | --- |
| wages | advisor $25, inspector $30, mechanic $40 an hour, for every hour on duty including overtime |
| bays | `bay_per_hour` each while open: $0 unless a centre file sets it |
| express repair | $120 flat |
| general repair | $50 plus $110 an hour of bay time |

Revenue is booked when a repair finishes. **Net profit** is revenue minus wages and bay costs.

A lost customer costs more than today's job: they may never come back. vssim prices this as **goodwill**. Each customer is lost for good with a probability that depends on what happened:

| what happened | chance they never return |
| --- | --- |
| drove past (balked) | 25% |
| gave up waiting (reneged) | 50% |
| served after queueing *w* hours | min(1, 0.05 · *w*) |

The day's **customers lost** is the sum of those probabilities (an expectation, so it adds no noise), and the **future margin lost** is that times a customer's lifetime value, $400. **Profit after lost goodwill** subtracts it. With these defaults a walk-out who balked costs $100 in expectation, which is what the previous flat charge assumed. Every number here is an assumption, which is why the sweep offers profit with and without it, and why [the sensitivity analysis](#which-assumptions-matter) can turn the lifetime value up and down.

## Many days, not one

A single day is one draw from a noisy process. `compare` and the dashboard's *Across N days* tab run *N* independent days (seeds *s*, *s*+1, …) and report, for every KPI, the mean and the half-width of a 95% Student-t interval:

  x̄ ± t₀.₉₇₅,ₙ₋₁ · s / √n

The **difference** between the models is computed day by day (hybrid minus DES on the same seed), and its interval is built from those *n* paired differences. Because both models see the same day, most of the day-to-day noise cancels, and the paired interval is far narrower than either model's own. A difference is marked significant when its interval excludes zero.

Over 30 days, for example, on the default centre and on the overloaded one:

| KPI | DES | Hybrid | Hybrid − DES |
| --- | --- | --- | --- |
| *default centre* | | | |
| completion rate | 79.0 ± 3.1% | 76.0 ± 3.2% | −3.0 |
| balk rate | 2.0 ± 1.2% | 0.6 ± 0.6% | −1.3 |
| renege rate | 11.6 ± 2.6% | 16.9 ± 3.2% | +5.3 |
| queueing per vehicle that came in | 14.8 ± 3.1 min | 9.2 ± 1.8 min | −5.6 |
| general bays busy | 72.8 ± 3.2% | 69.7 ± 2.8% | −3.2 |
| *overloaded centre* | | | |
| completion rate | 24.3 ± 1.1% | 23.5 ± 1.1% | −0.7 |
| balk rate | 44.6 ± 1.9% | 30.9 ± 2.1% | −13.7 |
| renege rate | 22.7 ± 1.3% | 37.8 ± 1.6% | +15.1 |
| queueing per vehicle that came in | 55.2 ± 2.6 min | 34.5 ± 1.5 min | −20.7 |
| general bays busy | 94.3 ± 0.3% | 94.0 ± 0.4% | −0.4 (n.s.) |

The two models agree closely on throughput and disagree on *how* customers are lost: the plain queue loses them at the gate, the moody one in the queue. Every paired interval here is far narrower than either model's own.

**Control variates.** Much of what noise is left comes from how many vehicles happened to turn up, and the expected number is known exactly: ∫λ(t)dt, plus the bookings that show. From eight days on, every mean and interval in `compare`, `stress` and `sweep` uses the day's arrival count *C* as a control variate (Lavenberg and Welch, 1981): the KPI is regressed on *C* and read off at its known mean μ,

  ȳ − b (C̄ − μ),   b = Σ(y − ȳ)(C − C̄) / Σ(C − C̄)²

with the standard error of a regression prediction on *n* − 2 degrees of freedom. For KPIs driven by how busy the day was, such as revenue and wages, this narrows the interval for the same number of days. Below eight days the lost degree of freedom costs more than it saves, and the plain mean is used.

## Under pressure

How much the models disagree depends on how busy the centre is. `stress()` runs both models at a list of demand levels (by default ×0.5 to ×4) over the same days at every level, and reports each KPI with its paired difference. On the default centre:

| demand | completion, DES / hybrid | balk rate, DES / hybrid | renege rate, DES / hybrid |
| --- | --- | --- | --- |
| ×0.5 | 91% / 91% | 0% / 0% | 2% / 3% (n.s.) |
| ×1 | 77% / 76% | 2% / 1% | 13% / 17% |
| ×2 | 47% / 46% | 21% / 11% | 26% / 39% |
| ×4 | 27% / 28% | 44% / 29% | 24% / 39% |

At light load nobody waits long, so how customers feel about waiting hardly matters. As demand rises the gap opens and then levels off, and throughput and profit stay statistically the same in both models throughout: the bays, not the customers, set how many vehicles get done. What the choice of model changes is *where* the lost customers are lost, and so what a manager would see: a forecourt of drive-pasts, or a waiting room that empties.

## Searching for a better set-up

`sweep` ([`experiment.py`](../src/vssim/experiment.py)) evaluates every combination of the given counts over the same *n* days and ranks them by the chosen objective; ties go to the smaller head-count. Work is spread over a process pool (falling back to a single process where a pool cannot start).

Ranking by the mean alone overstates certainty: with few days, the top few are often indistinguishable. So for each set-up the sweep also computes its **gap** to the best, paired day by day, with a 95% interval. A set-up whose gap interval includes zero is a **contender**: the data cannot tell it from the best. This is a simple, honest form of ranking and selection; raising the number of days narrows the field.

**Racing.** Spending every day on every set-up is wasteful when most are plainly worse. With `screen=True` (`-f`), the sweep races them, in the spirit of racing and sequential screening procedures for ranking and selection: every set-up gets three days; each is compared with the current leader by a paired t-test; the survivors' days double; and so on until the day budget is spent or one is left. Each round reuses the earlier days (same seeds), so comparisons stay paired. A round makes one comparison per survivor, often over a hundred at once, so the drops are corrected for multiple testing with Holm's step-down method: the strongest evidence faces α/m, the next α/(m − 1), and so on, stopping at the first that fails. The chance of dropping any set-up as good as the leader is then at most 5% per round, where testing each at 5% on its own would drop several a round by chance alone. On the default 135-set-up grid with 10 days, racing simulated 887 of 1,350 facility-days for profit and 1,222 for wait; on the overloaded centre, 1,055 and 813. Every time it returned the same best set-up as the full sweep and kept every one of its contenders. (Without the correction it used 40–55% of the days but kept only two of the full sweep's four contenders for profit.) The saving is largest when most of the grid is plainly worse.

**OCBA.** Racing only ever stops spending on a set-up. `method="ocba"` (`--method ocba`) spends a fixed budget of facility-days (half the full sweep by default) where it does most good, by optimal computing budget allocation (Chen et al., 2000): after three days each, it hands out the budget a round at a time, giving set-up *i* a share proportional to (σᵢ / δᵢ)², where δᵢ is its gap to the leader and σᵢ the spread of its day-by-day difference from the leader. Close calls on noisy days get the most days; set-ups far behind get none beyond the first three. With common random numbers the leader is compared on paired days, so it gets as many days as the busiest rival rather than the classic formula's larger share. No set-up gets more than `-r` days.

## Which assumptions matter

`sensitivity()` is one-at-a-time sensitivity analysis, drawn as a tornado diagram. Each assumption in `KNOBS` (arrival rate, the service times, patience, mood decay, the express share, prices, wages, lifetime value) is multiplied by 1 − *x* and 1 + *x* in turn, every variant replays the same days as the base case, and the effect on the chosen KPI is a paired difference with a 95% interval. Times are scaled with their spread, so their shape is kept.

The answer is a ranking of where to spend measurement effort. On the default centre and profit, prices come first, then the arrival rate and wages; the arrival rate cuts both ways, since fewer customers leave the staff idle and more of them meet a full centre. Customer patience and mood decay matter far less to profit than to waits.

**Morris screening.** One-at-a-time analysis only moves each assumption from the base case, so it misses interactions: longer repairs may matter little at today's demand and a lot at double it. `morris()` (`vssim sens --morris 10`) uses the elementary-effects method (Morris, 1991). Each of *r* paths starts at a random point of a four-level grid over the ±*x* box and moves every assumption once, in random order, by two thirds of its range; each step's change in the KPI, scaled to the full range, is one *elementary effect* of the assumption moved, measured with the others somewhere else. For each assumption it reports μ*, the mean absolute effect (how much it matters), with a 95% interval over paths; μ, the signed mean (which way it pushes); and σ, their spread. σ near zero means the effect is the same wherever the others are (wages move profit one for one); σ as large as μ* means it depends on them. It costs *r* (*k* + 1) points for *k* assumptions, a few times the tornado's 2*k* + 1, and far less than variance-based (Sobol) indices.

## Where the numbers come from

The defaults are assumptions, chosen to be plausible, not measurements. I searched for open data to replace them (December 2026):

- **Arrivals, service times and walk-outs at a service centre together**: none found. Published queueing studies of workshops report a few summary figures without the underlying records, and dealer job-card data is proprietary (a widely analysed Indian car-workshop invoice set, for one, circulates only as course material, without a licence).
- **Workshop job cards**: one open dataset is close. Santiadi (2026), *Workshop Transaction Records for Motorcycle Spare-Part Recommendation Research* (Mendeley Data, CC BY 4.0), has one row per motorcycle service visit in Indonesian workshops with job start, finish, final check and payment times. It suits `vssim fit` for repair times. It has no arrival or queue times, and it is motorcycles, not heavy vehicles.
- **Customer patience**: the best open evidence comes from call centres, notably the Technion SEE Lab's bank call-centre data, where abandonment is heavily censored (only those who give up reveal their patience). It shows that patience is real and measurable, not what it is for a customer standing in a workshop.
- **Money**: public. The US Bureau of Labor Statistics puts the median pay of automotive service technicians and mechanics at $23.88 an hour (May 2024). Surveys of posted labour rates put most US general-repair shops between $100 and $159 an hour (PartsTech, 2025), with a national average near $132 (Tekmetric, 2026). [`examples/us-shop.toml`](../examples/us-shop.toml) uses these.

So the tool is built to take a centre's own numbers: `vssim fit` estimates the arrival profile and repair times from job cards a centre already keeps, a centre file sets the rest, and the sensitivity analysis shows which of the remaining assumptions the conclusions depend on.

**Patience from data.** Patience is the hardest number to observe, because it is *censored*: a customer who gave up after 40 minutes shows their patience was 40, but one served after 40 minutes shows only that it was more than 40. Given when each customer arrived, when the front desk started on them (blank if never) and when those never seen left, `vssim fit --seen … --gave-up …` scales every personality's patience by one factor *c*, chosen by maximum likelihood over both kinds of record, as in survival analysis: each walk-out contributes the mixture density of patience at their wait, each customer served the mixture's survival function at theirs. The 95% interval for *c* is where the log-likelihood stays within χ²₁(0.95)/2 of its peak. On synthetic records with known factors of 0.5, 1 and 2 it recovers 0.49, 1.03 and 1.98, each inside its interval. The shape of the mixture (shares and spreads) is kept: one factor is what a few hundred censored waits can pin down.

## What the model leaves out

- **Calibration is up to you.** The defaults are assumptions ([above](#where-the-numbers-come-from)); `vssim fit` covers arrivals, repair times and the overall level of patience, not mood decay, prices or the shape of the personality mix.
- **Two kinds of mechanic at most.** Mechanics do every job and juniors express jobs only; there are no finer specialities.
- **Absences are whole days.** Someone is in for the day or off; nobody leaves sick at lunchtime.
- **No pre-emption.** An escalated customer jumps the queue, but nobody is pulled out of service.
- **No contagion.** One customer's mood does not affect another's.
- **Goodwill is an expectation.** Lost customers are priced, not simulated: there are no return visits within a run, and tomorrow's arrivals do not depend on today.
- **Stage waits are censored.** They average over those who were served; *queueing per vehicle that came in* does not, and the guide explains [why that matters](guide.md#reading-the-numbers).

## What the tests check

`uv run poe test` runs about 185 tests ([`tests/`](../tests)) in a minute or two. Beyond the usual input checks, they test the claims made on this page:

- **against queueing theory**: with patience, moods and balking switched off, one stage is a textbook queue with an exact answer. One advisor with Poisson arrivals and lognormal service is M/G/1, and its mean wait must match the Pollaczek–Khinchine formula; three advisors with exponential service are M/M/3 and must match Erlang C. The simulated waits (8.48 ± 1.08 against 7.93 minutes, 2.78 ± 0.48 against 2.74) land inside their intervals, and `Scenario.expected_arrivals()` matches the integral of λ(t);
- **on centres nobody wrote down** (property-based, with Hypothesis): random facilities, rotas, bookings, parts waits, absences, demand and overtime, each run in both models. Every arrival is accounted for exactly once, time runs forwards, nobody is served by staff who are not on duty, booked customers never drive past, a seed always gives the same day, both models see the same vehicles and lose the same staff, every centre survives a round trip through a file, the renege time solves its equation for any patience, mood and decay, and Holm's method never rejects less than Bonferroni's;

- the lognormal draws have the stated means and spreads; λ_max bounds λ(t); the mean number of arrivals over 60 days matches ∫λ(t)dt within 5%; demand ×2 doubles arrivals;
- the Lambert W renege time solves t = B·E·e^(−αt) to 1e-9; DES customers give up exactly at their patience; hybrid customers never later than under DES, and leave in a worse mood;
- a seed reproduces a day exactly; both models see identical arrivals and jobs; every arrival has exactly one outcome and the outcomes add up;
- no resource is ever over capacity; with overtime nobody is left inside and wages rise;
- the t-interval matches SciPy's; the paired difference in arrivals is exactly zero; the sweep's ranking is ordered and its process pool and inline runs agree;
- the rota is followed minute by minute, a break waits for the job in hand, a closed desk serves nobody, and wages follow hours on duty; a mechanic per bay reproduces the merged model exactly;
- centre files round-trip exactly, keep defaults for what they leave out, and explain every mistake; the fit recovers opening hours, the hourly profile and the repair time of synthetic job cards;
- racing finds the full sweep's best on a small grid with fewer days; OCBA keeps to its budget and finds the same winner; sensitivity effects point the right way (higher prices, more profit); Morris finds wages linear (σ = 0, μ = −0.4 × the wage bill); under stress both models see the same arrivals at every level, and more demand means more queueing;
- a control variate removes a known driver's noise and is skipped below eight days; the patience fit recovers known factors inside its interval; bookings honour their no-show rate; parts waits follow their share and cost throughput; overtime stops when the work can never finish;
- both example centres run, and the overloaded one reproduces the original centre's day exactly;
- every CLI command runs and writes its files, and the dashboard renders every tab, runs a sweep and a sensitivity analysis, and applies the sweep's result.

## Code layout

```
src/vssim/
  params.py       every assumption, as small frozen dataclasses bundled in Params; Facility; Shift
  config.py       centre files: load(), loads(), dumps()
  fit.py          fit() a centre to visit records; fit_patience() to censored waits
  customers.py    Job (one vehicle's random attributes), PlainCustomer, MoodyCustomer, renege_time
  engine.py       Scenario (and its rota), the Centre's resources, the vehicle's route, simulate() → Run
  kpis.py         the KPI definitions, their units and formats, kpis(run)
  experiment.py   replicate(), compare(), stress(), grid(), sweep() (full, racing, OCBA), sensitivity(), morris(), interval() with control variates
  charts.py       the dashboard's Plotly figures and palette
  replay.py       the day as data for the animated replay; replay.html, the canvas player
  plate.py        the printed plate (Matplotlib)
  dashboard.py    the Streamlit app
  cli.py          the vssim command
app.py            entry point for `streamlit run` and Streamlit Community Cloud
examples/         centre files
tests/            pytest
docs/             this, the guide, the audit, images
```

A `Run` holds a day's `visits` (one row per vehicle: arrival, personality, outcome, where it left, each wait, all time queued, revenue, mood) and its `trace` (one row per minute: each queue's length, each resource's use and how many are on duty). Every KPI is computed from those two tables.

## Developing

```bash
uv sync               # the environment, including dev tools
uv run poe check      # lint (ruff), types (mypy --strict), tests: what CI runs
uv run poe fmt        # format and auto-fix
uv run poe cov        # tests with coverage
uv run poe plate      # redraw docs/img/plate.png
```

CI ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)) runs lint and types once, the tests on Python 3.11 to 3.13 on Linux and on Windows, builds the package, and audits the locked dependencies. Dependabot keeps `uv.lock` and the actions current.

To change an assumption for one centre, use a centre file; to change a default, edit [`params.py`](../src/vssim/params.py). To add a KPI, add it to `KPIS` and to the dictionary `kpis()` returns in [`kpis.py`](../src/vssim/kpis.py); the CLI, the dashboard table and the sweep pick it up from there.

## References

- Lewis, P. A. W. and Shedler, G. S. (1979). Simulation of nonhomogeneous Poisson processes by thinning. *Naval Research Logistics Quarterly* 26(3), 403–413.
- Law, A. M. (2015). *Simulation Modeling and Analysis*, 5th ed. McGraw-Hill. Replications, confidence intervals and common random numbers.
- Corless, R. M. et al. (1996). On the Lambert W function. *Advances in Computational Mathematics* 5, 329–359.
- Lavenberg, S. S. and Welch, P. D. (1981). A perspective on the use of control variables to increase the efficiency of Monte Carlo simulations. *Management Science* 27(3), 322–335.
- Chen, C.-H., Lin, J., Yücesan, E. and Chick, S. E. (2000). Simulation budget allocation for further enhancing the efficiency of ordinal optimization. *Discrete Event Dynamic Systems* 10(3), 251–270.
- Chen, C.-H. and Lee, L. H. (2011). *Stochastic Simulation Optimization: An Optimal Computing Budget Allocation*. World Scientific. Spending simulation effort on the close contenders.
- Morris, M. D. (1991). Factorial sampling plans for preliminary computational experiments. *Technometrics* 33(2), 161–174.
- Saltelli, A. et al. (2008). *Global Sensitivity Analysis: The Primer*. Wiley. One-at-a-time analysis and its limits.
- Santiadi, S. (2026). Workshop Transaction Records for Motorcycle Spare-Part Recommendation Research. Mendeley Data, v1. [doi:10.17632/bwyxwynbg5.1](https://doi.org/10.17632/bwyxwynbg5.1)
- US Bureau of Labor Statistics. Occupational Outlook Handbook: [Automotive Service Technicians and Mechanics](https://www.bls.gov/ooh/installation-maintenance-and-repair/automotive-service-technicians-and-mechanics.htm). Median pay, May 2024.
- PartsTech (2025). [Revenue-related benchmark data for general auto repair shops](https://partstech.com/?p=6064); Tekmetric (2026). [Average auto repair labor rates by state](https://www.tekmetric.com/post/average-auto-repair-labor-rates-by-state).
- Alvarado-Valencia, J. A., Tueti Silva, C. and Montoya-Torres, J. R. (2017). Modeling and simulation of customer dissatisfaction in waiting lines and its effects. *Simulation* 93. [doi:10.1177/0037549716678477](https://doi.org/10.1177/0037549716678477)
