"""vssim: a vehicle service centre, simulated as a queueing network and as a crowd of impatient people."""

from vssim.engine import MODELS, Run, Scenario, simulate
from vssim.experiment import compare, replicate, sweep
from vssim.kpis import KPIS, kpis
from vssim.params import Facility

__version__ = "1.0.0"

__all__ = [
    "KPIS",
    "MODELS",
    "Facility",
    "Run",
    "Scenario",
    "__version__",
    "compare",
    "kpis",
    "replicate",
    "simulate",
    "sweep",
]
