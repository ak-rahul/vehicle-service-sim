<div align="center">

<br>

# _vssim_

**a vehicle service centre, simulated twice**

<sub>ONE CENTRE &nbsp;·&nbsp; TWO MODELS &nbsp;·&nbsp; THE SAME DAY, TWICE</sub>

<br>

<img src="docs/img/plate.png" alt="Two panels, DES and Hybrid. Each of the day's 24 vehicles is a thread from arrival to departure: green ending in a dot for served, plum ending in a bar for gave up, grey running to the close for still inside. Shaded columns mark the morning and lunch rushes; the last two hours are hatched, taking no new vehicles." width="860">

_Plate I. The same ten hours, twice, at a centre that is busy but coping.
On quiet days the two models agree; push demand up and they part company._

<br>

</div>

---

<div align="center">

|                                                                      |                                                                       |
| -------------------------------------------------------------------: | :-------------------------------------------------------------------- |
|        [_the same day, twice_](docs/how-it-works.md#two-models-one-day) | a queueing network and a crowd of moody customers, on identical days |
|           [_moods that sour_](docs/how-it-works.md#customers-and-their-moods) | patience that shrinks as they wait, solved exactly, never polled      |
|             [_many days, honestly_](docs/how-it-works.md#many-days-not-one) | replications, 95% intervals, differences paired day by day           |
|                       [_under pressure_](docs/guide.md#under-pressure) | demand turned up until the two models part company                   |
|                       [_your own centre_](docs/guide.md#your-own-centre) | one small file: shifts, breaks, mechanics, prices; or fitted to your job cards |
|                       [_a better set-up_](docs/guide.md#find-a-better-set-up) | every combination of staff and bays, raced, contenders flagged       |
|                                     [_what matters_](docs/guide.md#what-matters) | each assumption turned up and down, to see which ones the answer hangs on |
|                                     [_the dashboard_](docs/guide.md#the-dashboard) | eight tabs, every chart interactive, every number downloadable        |
|                                 [_watch the day_](docs/guide.md#watch-the-day) | the day replayed as an animation, both models at once, cars souring as they wait |
|                                       [_a printed plate_](docs/guide.md#plates) | one day as a picture, like the one above                              |

<sub>[_the guide_](docs/guide.md): every command and what the numbers mean &nbsp;·&nbsp; [_how it works_](docs/how-it-works.md): the model, the maths, the code &nbsp;·&nbsp; [_the audit_](docs/audit.md): what was wrong, and what changed</sub>

</div>

---

<div align="center">

_set in motion_

</div>

```bash
uv sync
uv run vssim app        # the dashboard
uv run vssim compare    # DES against hybrid over 20 paired days
uv run vssim stress     # the same, as demand rises
uv run vssim sweep -f   # race 135 set-ups
uv run vssim sens       # which assumption moves profit most
```

<div align="center"><sub>Python 3.11+ &nbsp;·&nbsp; <a href="https://docs.astral.sh/uv/">uv</a> &nbsp;·&nbsp; <a href="docs/guide.md#commands">every command</a> &nbsp;·&nbsp; <a href="docs/how-it-works.md#developing">developing</a></sub></div>

---

<div align="center">

_with thanks to_

|                 |                                                                             |
| --------------: | :-------------------------------------------------------------------------- |
|         _clock_ | [SimPy](https://simpy.readthedocs.io), discrete-event simulation            |
|          _dice_ | [NumPy](https://numpy.org) random streams, one per vehicle                  |
|         _maths_ | [SciPy](https://scipy.org): the Lambert W function, Student's t             |
|      _arrivals_ | thinning, after P. A. W. Lewis and G. S. Shedler (1979)                     |
| _pictures_      | [Plotly](https://plotly.com/python/), [Matplotlib](https://matplotlib.org), [Streamlit](https://streamlit.io) |

<br>

<img src="docs/img/palette.svg" alt="" width="600">

<br><br>

<sub>Code under [MIT](LICENSE.md).</sub>

</div>
