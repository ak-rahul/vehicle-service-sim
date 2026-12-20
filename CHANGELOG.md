# Changelog

## 1.0.0 (2026-12-20)

A rewrite. What was wrong with the previous version, and why each change was made, is in [docs/audit.md](docs/audit.md).

### The model

- One engine runs both models; they differ only in how customers behave.
- Hybrid reneging is exact: the moment a customer gives up is solved with the Lambert W function, not polled.
- Mood decays by the stated formula, once per wait (it previously compounded).
- Escalation of furious Aggressive customers is decided at each queue, from their current mood.
- Common random numbers: each vehicle has its own random stream, so both models, and every set-up in a sweep, see the same customers.
- New outcomes and KPIs: *still inside at close*, *repaired*, *turned away at triage*, resource utilisation, overtime, total wait per completed visit.
- Zero express bays is allowed: small jobs then use general bays.
- New scenario settings: demand multiplier, hours open, and overtime (finish the work inside after closing, and pay for it).

### Experiments

- `compare`: both models over N paired days, with 95% intervals and a paired difference.
- `sweep`: every combination of counts over the same days, ranked by profit, wait or completion, with each set-up's paired gap to the best and a *contender* flag.
- Parallel across cores, falling back to one process where a pool cannot start.

### Interfaces

- `vssim` command: `app`, `day`, `compare`, `sweep`, `plate`, with short flags.
- A rebuilt dashboard: headline numbers with intervals, five tabs, a sweep that can apply its result, CSV downloads.
- Printed plates of a day, for reports and the README.

### The project

- `uv`, `pyproject.toml` and a lock file replace `pip` and `requirements.txt`; the package is `vssim`.
- Tests, `ruff`, `mypy --strict`, CI on Linux and Windows, Dependabot.
- Mesa, openpyxl and seaborn removed: they were unused.
- New documentation: the guide, how it works, the audit.
