"""Open-pit and underground mine production scheduling on a pure-Rust solver core."""

import copyreg

from minescheduling import datasets
from minescheduling._containers import OpenPitScheduleResult, Table
from minescheduling._minescheduling import (
    CapacityLimit,
    DestinationRule,
    Horizon,
    PhaseDesignResult,
    RateEntry,
    UndergroundCapacity,
    __version__,
    _OpenPitSchedule,
    _UndergroundSchedule,
)
from minescheduling._openpit import generate_schedule_phases, schedule_openpit_dbs, schedule_phase_benches
from minescheduling._underground import (
    UndergroundActivityScheduleResult,
    colour_primary_secondary_stopes,
    schedule_underground_activities,
)
from minescheduling.errors import (
    InfeasibleSchedule,
    InvalidInput,
    MineschedulingError,
    MissingColumn,
    SolverError,
)

for _cls in (
    CapacityLimit,
    DestinationRule,
    Horizon,
    PhaseDesignResult,
    RateEntry,
    UndergroundCapacity,
    _OpenPitSchedule,
    _UndergroundSchedule,
):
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
    "RateEntry",
    "SolverError",
    "Table",
    "UndergroundActivityScheduleResult",
    "UndergroundCapacity",
    "__version__",
    "colour_primary_secondary_stopes",
    "datasets",
    "generate_schedule_phases",
    "schedule_openpit_dbs",
    "schedule_phase_benches",
    "schedule_underground_activities",
]
