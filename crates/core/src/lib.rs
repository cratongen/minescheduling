//! Core of `minescheduling`: time horizons and discounting, destinations and block
//! economics, memory budgets, mass and metal balance checks, and the generic
//! precedence-constrained production scheduling engine.
//!
//! The engine solves the LP relaxation of the cumulative ("by") formulation with the
//! Bienstock-Zuckerberg decomposition (maximum-closure pricing on the time-expanded
//! precedence graph), rounds it with TopoSort thresholds, and repairs and improves the
//! integer schedule with single-unit moves and k-period window branch-and-bound. Small
//! instances go to the full branch-and-bound MIP. The precedence graph, pseudoflow,
//! simplex, and branch-and-bound solvers come from `mineplanning-solver`.

pub mod balance;
pub mod bz;
pub mod economics;
pub mod error;
pub mod horizon;
pub mod memory;
pub mod probe;
pub mod problem;
pub mod schedule;
pub mod search;
pub mod toposort;

pub use balance::{PeriodSummary, summarize_periods, verify_mass_and_metal_balance};
pub use bz::{BzResult, BzSettings, solve_bz};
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
