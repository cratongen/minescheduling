//! Coarse, always-on timers of the scheduling engines for the scale probe
//! (`crates/bench/src/bin/probe.rs`). The engines read a few `Instant`s per phase and hand
//! the readings here; they are kept only after [`enable`], so other callers pay one atomic
//! load per event. Nothing here feeds back into a schedule.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// The LP and MIP solver counters and the log of top-level solves.
pub use mineplanning_solver::stats as solver;

/// One reading: what was measured and its named numbers.
#[derive(Clone, Debug, PartialEq)]
pub struct Event {
    pub name: &'static str,
    pub fields: Vec<(&'static str, f64)>,
}

static ENABLED: AtomicBool = AtomicBool::new(false);
static EVENTS: Mutex<Vec<Event>> = Mutex::new(Vec::new());
static PHASE: Mutex<&'static str> = Mutex::new("");

/// Starts keeping events and the solver's log of top-level LP and MIP solves.
pub fn enable() {
    ENABLED.store(true, Relaxed);
    solver::set_log(true);
}

pub fn enabled() -> bool {
    ENABLED.load(Relaxed)
}

/// Names the phase the engine is in, for a probe that stops a run at its time cap.
pub fn phase(name: &'static str) {
    if enabled()
        && let Ok(mut p) = PHASE.lock()
    {
        *p = name;
    }
}

pub fn current_phase() -> &'static str {
    PHASE.lock().map_or("", |p| *p)
}

pub fn emit(name: &'static str, fields: &[(&'static str, f64)]) {
    if enabled()
        && let Ok(mut events) = EVENTS.lock()
    {
        events.push(Event {
            name,
            fields: fields.to_vec(),
        });
    }
}

/// The events kept so far.
pub fn events() -> Vec<Event> {
    EVENTS.lock().map_or_else(|_| Vec::new(), |e| e.clone())
}
