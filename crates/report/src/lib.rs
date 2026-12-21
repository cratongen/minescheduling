//! Period summary tables and activity Gantt tables for every kind of schedule.
//!
//! A schedule is reduced to flows: tonnes and contained metal moving in a period from the
//! pit or a stockpile to a destination or a stockpile. [`summarize`] turns the flows, the
//! mined totals, the stockpile closing inventories, and the period cash flow into named
//! columns, and fails when the mined totals, the flows, and the inventories do not balance.

pub mod gantt;
pub mod table;

pub use gantt::{GanttRow, gantt_order, gantt_rows};
pub use table::{
    PeriodReport, ReportDestination, ReportInput, ReportInputView, summarize,
    summarize_openpit_slices, summarize_shortterm_slices, summarize_stockpile_slices,
    summarize_view,
};
