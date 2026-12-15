//! The scheduling driver: BZ relaxation, TopoSort rounding, then the exact MIP for small
//! instances or single-unit moves and window repair for large ones.

use std::time::Instant;

use crate::bz::{BzSettings, TimeExpandedGraph, solve_bz, time_expanded_size};
use crate::error::{Result, SchedulingError, invalid};
use crate::memory::ensure_budget;
use crate::probe;
use crate::problem::Problem;
use crate::search::{SearchSettings, better, exact_schedule, single_moves, window_sweep};
use crate::toposort::{clean_fractions, expected_extraction_time, toposort_round};
use mineplanning_solver::MipStatus;

#[derive(Clone, Debug, PartialEq)]
pub struct UnitSettings {
    pub bz: BzSettings,
    pub alpha_points: Vec<f64>,
    pub window_periods: usize,
    pub max_window_free_vars: usize,
    /// Units x periods at or below which the full MIP runs.
    pub exact_threshold: usize,
    pub max_memory_bytes: Option<u64>,
    pub seed: u64,
}

impl Default for UnitSettings {
    fn default() -> Self {
        Self {
            bz: BzSettings::default(),
            alpha_points: (1..10).map(|k| k as f64 / 10.0).collect(),
            window_periods: 2,
            max_window_free_vars: 2000,
            exact_threshold: 2000,
            max_memory_bytes: None,
            seed: 42,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct UnitSchedule {
    pub period: Vec<i32>,
    /// Cumulative LP fractions after projection, indexed `i * T + t`.
    pub y_lp: Vec<f64>,
    pub tbar: Vec<f64>,
    pub npv: f64,
    pub lp_upper_bound: f64,
    pub master_lower_bound: f64,
    pub bz_iterations: usize,
    pub bz_cells: usize,
    /// `"exact"`, `"exact_node_limit"`, or `"heuristic"`.
    pub method: String,
    pub mip_status: Option<String>,
    pub toposort_threshold: f64,
}

/// Peak working set of one schedule, in bytes: time-expanded pseudoflow nodes and arcs,
/// master cells, and the fraction arrays.
pub fn estimate_bytes(p: &Problem) -> u64 {
    let (nodes, arcs) = time_expanded_size(p);
    nodes * 160 + arcs * 48 + (p.n() * p.t()) as u64 * 24
}

pub fn schedule_units(p: &Problem, s: &UnitSettings) -> Result<UnitSchedule> {
    if s.alpha_points.is_empty() {
        return Err(invalid("alpha_points needs at least one threshold"));
    }
    if let Some(a) = s.alpha_points.iter().find(|a| !(**a > 0.0 && **a <= 1.0)) {
        return Err(invalid(format!("alpha_points must lie in (0, 1]; got {a}")));
    }
    if s.window_periods == 0 {
        return Err(invalid("window_periods must be at least 1"));
    }
    if s.max_window_free_vars == 0 {
        return Err(invalid("max_window_free_vars must be at least 1"));
    }
    if !p.offset.is_empty() {
        return Err(invalid(
            "schedule_units takes plain precedence only; lagged arcs need the stochastic scheduler",
        ));
    }
    ensure_budget(
        estimate_bytes(p),
        s.max_memory_bytes,
        "the time-expanded schedule",
    )?;
    let (n, tt) = (p.n(), p.t());
    let te = TimeExpandedGraph::build(p)?;
    let clock = Instant::now();
    let bz = solve_bz(p, &te, &s.bz)?;
    drop(te);
    probe::emit("bz", &[("seconds", clock.elapsed().as_secs_f64())]);
    probe::phase("toposort_rounding");
    let clock = Instant::now();
    let mut y = bz.y_lp.clone();
    clean_fractions(p, &mut y);
    let tbar = expected_extraction_time(&y, tt);
    let (mut period, beta) = toposort_round(p, &y, &tbar, &s.alpha_points);
    let mut usage = p.usage(&period);
    probe::emit(
        "toposort_rounding",
        &[
            ("seconds", clock.elapsed().as_secs_f64()),
            ("npv", p.npv(&period)),
            ("violation", p.violation(&usage)),
        ],
    );
    let search = SearchSettings {
        window_periods: s.window_periods,
        max_window_free_vars: s.max_window_free_vars,
        seed: s.seed,
        threads: rayon::current_num_threads(),
    };
    let mut method = "heuristic".to_string();
    let mut mip_status = None;
    if n * tt <= s.exact_threshold {
        probe::phase("exact_mip");
        let (best, status, _) = exact_schedule(p, &period, &search)?;
        mip_status = Some(status.as_str().to_string());
        if status == MipStatus::Infeasible {
            return Err(infeasible(p, &usage).unwrap_or_else(|| {
                SchedulingError::SolverError(
                    "branch-and-bound reports no schedule although rounding found one".into(),
                )
            }));
        }
        if let Some(cand) = best
            && p.precedence_feasible(&cand)
        {
            let cand_usage = p.usage(&cand);
            if better(
                (p.violation(&usage), p.npv(&period)),
                (p.violation(&cand_usage), p.npv(&cand)),
            ) {
                period = cand;
            }
        }
        method = if status == MipStatus::Optimal {
            "exact".into()
        } else {
            "exact_node_limit".into()
        };
    } else {
        for pass in 0..20 {
            probe::phase("single_moves");
            let clock = Instant::now();
            let moved = single_moves(p, &mut period, &mut usage);
            let moves_s = clock.elapsed().as_secs_f64();
            let after_moves = (p.npv(&period), p.violation(&usage));
            probe::phase("window_repair");
            let clock = Instant::now();
            let repaired = window_sweep(p, &mut period, &mut usage, &tbar, &search)?;
            probe::emit(
                "improvement_pass",
                &[
                    ("pass", pass as f64),
                    ("single_moves_s", moves_s),
                    ("moved", f64::from(u8::from(moved))),
                    ("npv_after_moves", after_moves.0),
                    ("violation_after_moves", after_moves.1),
                    ("window_sweep_s", clock.elapsed().as_secs_f64()),
                    ("repaired", f64::from(u8::from(repaired))),
                    ("npv", p.npv(&period)),
                    ("violation", p.violation(&usage)),
                ],
            );
            if !moved && !repaired {
                break;
            }
        }
    }
    if !p.precedence_feasible(&period) {
        return Err(SchedulingError::SolverError(
            "the integer schedule breaks precedence".into(),
        ));
    }
    let usage = p.usage(&period);
    if let Some(err) = infeasible(p, &usage) {
        return Err(err);
    }
    Ok(UnitSchedule {
        npv: p.npv(&period),
        period,
        y_lp: y,
        tbar,
        lp_upper_bound: bz.lp_upper_bound,
        master_lower_bound: bz.master_lower_bound,
        bz_iterations: bz.iterations,
        bz_cells: bz.cells,
        method,
        mip_status,
        toposort_threshold: beta,
    })
}

/// `InfeasibleSchedule` for the most violated row, if any row is violated.
fn infeasible(p: &Problem, usage: &[f64]) -> Option<SchedulingError> {
    p.worst_violation(usage)
        .map(|(r, t, amount)| SchedulingError::InfeasibleSchedule {
            period: t,
            row: p.rows[r].name.clone(),
            violation: amount,
        })
}
