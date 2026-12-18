//! Two-stage stochastic production scheduling for open pits and underground mines.
//!
//! The extraction sequence (first stage) is shared by every attribute realization; the
//! destination of each mined unit, the target deviations, and the period CVaR shortfalls
//! adapt per realization (second stage). The objective is the expected discounted cash flow
//! minus geological-risk-discounted deviation penalties, optionally blended with the
//! lower-tail CVaR of period cash flow (Rockafellar and Uryasev 2000). Realizations stream
//! in block-major chunks of consecutive units, so no step holds more than one chunk of them.

mod bz;
pub mod cvar;
mod eval;
mod exact;
pub mod model;
pub mod reblock;
pub mod schedule;
mod search;
mod stockpile;
pub mod store;
pub mod transition;

pub use model::{DestinationStage, PeriodCvar, TargetKind, TargetRow};
pub use reblock::{
    RealizationAggregator, SmuChunkView, UnitRealizations, schedule_reblocked_stochastic,
};
pub use schedule::{
    Provenance, StochasticSchedule, StochasticSettings, evaluate_fixed_schedule,
    schedule_stochastic,
};
pub use store::{
    ChunkedRealizationSource, DenseRealizations, RealizationChunkView, RoutedView, ScenarioSubset,
    stream,
};
pub use transition::{TransitionInputs, TransitionStudy, optimize_transition_depth};
