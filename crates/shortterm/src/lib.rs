//! Short-term scheduling of grade-control polygons, bench blocks, or underground
//! activities across discrete calendar buckets (months, weeks, shifts).
//!
//! Each bucket belongs to one long-term parent period. Units assigned to a parent period
//! are mined only inside its buckets, and under strict reconciliation they are mined out
//! by its last bucket, so bucket totals add up to the parent period's tonnes and metal.
//! Equipment and plant limits are `hours * availability * units * rate` per bucket. The
//! model is solved exactly: as an LP with the in-house simplex when units may be split
//! across buckets, or as a MIP with the in-house branch-and-bound when each unit goes to
//! one bucket.

pub mod calendar;
pub mod reconciliation;
pub mod scheduler;

pub use calendar::{AvailabilityCalendar, EquipmentRateLimit, HOURS_PER_YEAR, RateTarget};
pub use reconciliation::ParentPeriodTarget;
pub use scheduler::{ShortTermInput, ShortTermSchedule, ShortTermSettings, schedule_shortterm};
