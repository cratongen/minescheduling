//! Strategic open-pit scheduling: direct block scheduling (DBS), schedule-driven phase
//! generation, phase-bench panel scheduling, Lane's cut-off policy, and multi-destination
//! routing with grade-binned stockpiles and head-grade blending, and waste dump placement after
//! a fixed pit schedule, and units reblocked from the SMUs of a selected pit, all on the
//! `minescheduling-core` engine.

pub mod benchmark;
pub mod blending;
pub mod dbs;
pub mod dumps;
pub mod lane;
mod nonfinite;
pub mod panels;
pub mod phases;
pub mod reblock;
pub mod restricted;
pub mod routing;
pub mod slp_mixing;
pub mod stockpile;

pub use benchmark::{DesignedPath, PhaseBenchmark, benchmark_designed_phases};
pub use blending::BlendingConstraint;
pub use dbs::{BlockInput, DbsSettings, OpenPitSchedule, schedule_openpit_dbs};
pub use dumps::{DumpInputs, DumpObjective, DumpSchedule, DumpSettings, schedule_waste_dumps};
pub use lane::{LaneConfig, LaneCutoffSchedule, optimize_lane_cutoffs};
pub use panels::{schedule_phase_benches, schedule_sequenced_phase_benches};
pub use phases::{
    GridShape, PhaseDesign, PhaseSettings, PhaseSource, cluster_1d, generate_schedule_phases,
};
pub use reblock::{ReblockedUnits, SmuInput, reblock_smus, schedule_reblocked_units};
pub use restricted::RestrictedMilp;
pub use routing::{StockpileSchedule, StockpileSettings, schedule_openpit_stockpiles_blending};
pub use slp_mixing::SlpSettings;
pub use stockpile::{EdgeMethod, StockpileSpec, bin_edges};
