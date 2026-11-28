"""Open-pit and underground mine production scheduling on a pure-Rust solver core."""

import copyreg

from minescheduling import datasets
from minescheduling._containers import OpenPitScheduleResult, Table
from minescheduling._minescheduling import (
    BlendingConstraint,
    CapacityLimit,
    DestinationRule,
    Horizon,
    LaneConfig,
    LevelOpeningSpec,
    PhaseDesignResult,
    RateEntry,
    StockpileSpec,
    UndergroundCapacity,
    __version__,
    _LaneCutoffSchedule,
    _OpenPitSchedule,
    _StockpileSchedule,
    _UndergroundSchedule,
    _UndergroundStrategicSchedule,
)
from minescheduling._openpit import generate_schedule_phases, schedule_openpit_dbs, schedule_phase_benches
from minescheduling._stockpile import (
    LaneCutoffSchedule,
    StockpileScheduleResult,
    optimize_lane_cutoffs,
    schedule_openpit_stockpiles_blending,
    stockpile_bin_edges,
)
from minescheduling._strategic import UndergroundStrategicScheduleResult, schedule_underground_strategic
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
    BlendingConstraint,
    CapacityLimit,
    DestinationRule,
    Horizon,
    LaneConfig,
    LevelOpeningSpec,
    PhaseDesignResult,
    RateEntry,
    StockpileSpec,
    UndergroundCapacity,
    _LaneCutoffSchedule,
    _OpenPitSchedule,
    _StockpileSchedule,
    _UndergroundSchedule,
    _UndergroundStrategicSchedule,
):
    copyreg.pickle(_cls, lambda obj, cls=_cls: (cls.from_json, (obj.to_json(),)))
del _cls

__all__ = [
    "BlendingConstraint",
    "CapacityLimit",
    "DestinationRule",
    "Horizon",
    "InfeasibleSchedule",
    "InvalidInput",
    "LaneConfig",
    "LaneCutoffSchedule",
    "LevelOpeningSpec",
    "MineschedulingError",
    "MissingColumn",
    "OpenPitScheduleResult",
    "PhaseDesignResult",
    "RateEntry",
    "SolverError",
    "StockpileScheduleResult",
    "StockpileSpec",
    "Table",
    "UndergroundActivityScheduleResult",
    "UndergroundCapacity",
    "UndergroundStrategicScheduleResult",
    "__version__",
    "colour_primary_secondary_stopes",
    "datasets",
    "generate_schedule_phases",
    "optimize_lane_cutoffs",
    "schedule_openpit_dbs",
    "schedule_openpit_stockpiles_blending",
    "schedule_phase_benches",
    "schedule_underground_activities",
    "schedule_underground_strategic",
    "stockpile_bin_edges",
]
