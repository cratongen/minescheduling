//! Strategic open-pit scheduling: direct block scheduling (DBS), schedule-driven phase
//! generation, and phase-bench panel scheduling, all on the `minescheduling-core` engine.

pub mod dbs;
pub mod panels;
pub mod phases;

pub use dbs::{BlockInput, DbsSettings, OpenPitSchedule, schedule_openpit_dbs};
pub use panels::schedule_phase_benches;
pub use phases::{GridShape, PhaseDesign, PhaseSettings, cluster_1d, generate_schedule_phases};
