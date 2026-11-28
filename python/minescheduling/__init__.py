"""Open-pit and underground mine production scheduling on a pure-Rust solver core."""

import copyreg

from minescheduling import datasets
from minescheduling._containers import OpenPitScheduleResult, Table
from minescheduling._minescheduling import (
    CapacityLimit,
    DestinationRule,
    Horizon,
    PhaseDesignResult,
    __version__,
    _OpenPitSchedule,
)
from minescheduling._openpit import generate_schedule_phases, schedule_openpit_dbs, schedule_phase_benches
from minescheduling.errors import (
    InfeasibleSchedule,
    InvalidInput,
    MineschedulingError,
    MissingColumn,
    SolverError,
)

for _cls in (CapacityLimit, DestinationRule, Horizon, PhaseDesignResult, _OpenPitSchedule):
    copyreg.pickle(_cls, lambda obj, cls=_cls: (cls.from_json, (obj.to_json(),)))
del _cls

__all__ = [
    "CapacityLimit",
    "DestinationRule",
    "Horizon",
    "InfeasibleSchedule",
    "InvalidInput",
    "MineschedulingError",
    "MissingColumn",
    "OpenPitScheduleResult",
    "PhaseDesignResult",
    "SolverError",
    "Table",
    "__version__",
    "datasets",
    "generate_schedule_phases",
    "schedule_openpit_dbs",
    "schedule_phase_benches",
]
