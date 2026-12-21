//! Core of `minescheduling`: time horizons and discounting, destinations and block
//! economics, memory budgets, mass and metal balance checks, and the generic
//! precedence-constrained production scheduling engine.
//!
//! The engine solves the LP relaxation of the cumulative ("by") formulation with the
//! Bienstock-Zuckerberg decomposition (maximum-closure pricing on the time-expanded
//! precedence graph), rounds it with TopoSort thresholds and list schedules in cone order, and
//! improves the integer schedule with cone moves, seeded re-sequencing of short runs of
//! periods, and k-period window branch-and-bound under a work budget. Small instances go to
//! the full branch-and-bound MIP. The precedence graph, pseudoflow,
//! simplex, and branch-and-bound solvers come from `mineplanning-solver`.

pub mod balance;
pub mod bz;
pub mod cuts;
pub mod economics;
pub mod error;
pub mod horizon;
pub mod memory;
pub mod probe;
pub mod problem;
pub mod schedule;
pub mod search;
mod sequence;
pub mod sequenced;
pub mod toposort;

pub use balance::{PeriodSummary, summarize_periods, verify_mass_and_metal_balance};
pub use bz::{BzResult, BzSettings, solve_bz, solve_bz_contracted};
pub use economics::{
    BlockEconomics, CapacityLimit, CapacityTarget, DestinationKind, DestinationRule, capacity_rows,
    evaluate_blocks,
};
pub use error::{Result, SchedulingError};
pub use horizon::Horizon;
pub use mineplanning_core::rng::Xoshiro256PlusPlus;
pub use mineplanning_solver::PrecedenceGraph;
pub use problem::{Problem, SideRow, UNMINED, topo_order};
pub use schedule::{UnitSchedule, UnitSettings, schedule_units};
pub use sequenced::{SequencedBins, SplitContraction, schedule_sequenced_bins};
