"""Open-pit and underground mine production scheduling on a pure-Rust solver core."""

import copyreg

from minescheduling import _minescheduling as _ext
from minescheduling import datasets
from minescheduling._containers import OpenPitScheduleResult, Table
from minescheduling._dumps import DumpScheduleResult, schedule_waste_dumps
from minescheduling._minescheduling import (
    AvailabilityCalendar,
    BlendingConstraint,
    CapacityLimit,
    DestinationRule,
    EquipmentRateLimit,
    Horizon,
    LaneConfig,
    LevelOpeningSpec,
    ParentPeriodTarget,
    PeriodCvarConfig,
    PhaseDesignResult,
    RateEntry,
    StockpileSpec,
    TargetDeviationRow,
    UndergroundCapacity,
    __version__,
)
from minescheduling._openpit import (
    PhaseBenchmarkResult,
    benchmark_designed_phases,
    generate_schedule_phases,
    schedule_openpit_dbs,
    schedule_phase_benches,
)
from minescheduling._reblock import (
    ReblockedUnits,
    UnitRealizations,
    aggregate_smu_realizations,
    reblock_smus,
    schedule_reblocked_stochastic,
    schedule_reblocked_units,
)
from minescheduling._report import PeriodReport, activity_gantt_table, summarize_period_schedule
from minescheduling._shortterm import ShortTermScheduleResult, schedule_shortterm
from minescheduling._stochastic import (
    RealizationChunk,
    StochasticScheduleResult,
    evaluate_fixed_schedule,
    schedule_stochastic,
)
from minescheduling._stockpile import (
    LaneCutoffSchedule,
    StockpileScheduleResult,
    optimize_lane_cutoffs,
    schedule_openpit_stockpiles_blending,
    stockpile_bin_edges,
)
from minescheduling._strategic import UndergroundStrategicScheduleResult, schedule_underground_strategic
from minescheduling._transition import TransitionStudyResult, optimize_transition_depth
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

for _name, _cls in vars(_ext).items():
    if isinstance(_cls, type) and hasattr(_cls, "to_json") and hasattr(_cls, "from_json"):
        globals().setdefault(_name, _cls)
        copyreg.pickle(_cls, lambda obj, cls=_cls: (cls.from_json, (obj.to_json(),)))
del _name, _cls, _ext

__all__ = [
    "AvailabilityCalendar",
    "BlendingConstraint",
    "CapacityLimit",
    "DestinationRule",
    "DumpScheduleResult",
    "EquipmentRateLimit",
    "Horizon",
    "InfeasibleSchedule",
    "InvalidInput",
    "LaneConfig",
    "LaneCutoffSchedule",
    "LevelOpeningSpec",
    "MineschedulingError",
    "MissingColumn",
    "OpenPitScheduleResult",
    "ParentPeriodTarget",
    "PeriodCvarConfig",
    "PeriodReport",
    "PhaseBenchmarkResult",
    "PhaseDesignResult",
    "RateEntry",
    "RealizationChunk",
    "ReblockedUnits",
    "ShortTermScheduleResult",
    "SolverError",
    "StochasticScheduleResult",
    "StockpileScheduleResult",
    "StockpileSpec",
    "Table",
    "TargetDeviationRow",
    "TransitionStudyResult",
    "UndergroundActivityScheduleResult",
    "UndergroundCapacity",
    "UndergroundStrategicScheduleResult",
    "UnitRealizations",
    "__version__",
    "activity_gantt_table",
    "aggregate_smu_realizations",
    "benchmark_designed_phases",
    "colour_primary_secondary_stopes",
    "datasets",
    "evaluate_fixed_schedule",
    "generate_schedule_phases",
    "optimize_lane_cutoffs",
    "optimize_transition_depth",
    "reblock_smus",
    "schedule_openpit_dbs",
    "schedule_openpit_stockpiles_blending",
    "schedule_phase_benches",
    "schedule_reblocked_stochastic",
    "schedule_reblocked_units",
    "schedule_shortterm",
    "schedule_stochastic",
    "schedule_underground_activities",
    "schedule_underground_strategic",
    "schedule_waste_dumps",
    "stockpile_bin_edges",
    "summarize_period_schedule",
]
