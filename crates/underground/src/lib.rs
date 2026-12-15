//! Underground activity scheduling: decline, level access, and ore drive development,
//! stope production, and stope backfill as finish-to-start activities with lags, rate
//! limits, period resource capacities, and primary/secondary stope sequencing.
//!
//! The activity network follows rules P1 to P6 (decline sequence, level reached,
//! development before stope, fill after mining, neighbour waits for cure, and level
//! progression). The scheduler fixes variables before each activity's critical-path early
//! start, solves the LP relaxation with completion indicators for a certified upper bound,
//! builds integer schedules by finish-to-start constructive repair and by a seeded search over
//! the order of a serial list schedule, and improves them with branch-and-bound over the full
//! model or over two-period windows, each within a work budget.

pub mod activity;
pub mod colouring;
pub mod cpm;
mod model;
mod order;
mod plan;
pub mod rates;
mod relax;
pub mod scheduler;
pub mod strategic;

pub use activity::{
    ActivityArc, ActivityKind, ActivityNetwork, ActivityNode, DevelopmentInput, LevelProgression,
    SequenceInput, StopeInput,
};
pub use colouring::colour_primary_secondary;
pub use cpm::{EarlyTimes, backward_duration, early_times, forward_duration, late_starts};
pub use rates::{RateEntry, period_rates};
pub use scheduler::{
    ActivitySettings, StopeAttributes, UndergroundCapacity, UndergroundSchedule,
    UndergroundSummary, schedule_underground_activities,
};
pub use strategic::{
    LevelOpeningSpec, StrategicSettings, StrategicStopes, StrategicSummary,
    UndergroundStrategicSchedule, schedule_underground_strategic,
};
