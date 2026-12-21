//! The scheduling driver: BZ relaxation, the rounding portfolio, the combinatorial local
//! search, then the exact MIP for small instances or window MIPs where the windows are small.

use std::time::Instant;

use crate::bz::{BzResult, BzSettings, TimeExpandedGraph, solve_bz, time_expanded_size};
use crate::cuts::tighten;
use crate::error::{Result, SchedulingError, invalid};
use crate::memory::ensure_budget;
use crate::probe;
use crate::problem::Problem;
use crate::search::{
    SearchSettings, WindowRepair, better, cone_moves, exact_schedule_spanned, local_search,
};
use crate::toposort::{
    TopoSortVariant, candidate_bytes, clean_fractions, expected_extraction_time,
    toposort_portfolio, variant_bytes,
};
use mineplanning_solver::MipStatus;

#[derive(Clone, Debug, PartialEq)]
pub struct UnitSettings {
    pub bz: BzSettings,
    pub alpha_points: Vec<f64>,
    pub window_periods: usize,
    pub max_window_free_vars: usize,
    /// Units x periods at or below which the full MIP runs, if its work budget buys enough
    /// nodes (`search::exact_nodes`).
    pub exact_threshold: usize,
    pub max_memory_bytes: Option<u64>,
    pub seed: u64,
    /// TopoSort variants added to the rounding portfolio; none by default.
    pub toposort_variants: Vec<TopoSortVariant>,
    /// Raise the earliest periods by capacity probing before the relaxation (`cuts::tighten`).
    pub capacity_probing: bool,
    /// Add the Diamond cuts to the relaxation (`cuts::tighten`).
    pub diamond_cuts: bool,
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
            toposort_variants: Vec::new(),
            capacity_probing: false,
            diamond_cuts: false,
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

/// Peak working set of one schedule rounded at `thresholds` thresholds, in bytes: the fraction
/// arrays, and the larger of the relaxation (time-expanded pseudoflow nodes and arcs, master
/// cells), which is freed before rounding, and the candidate schedules of the integer phase.
pub fn estimate_bytes(p: &Problem, thresholds: usize) -> u64 {
    let (nodes, arcs) = time_expanded_size(p);
    let relaxation = nodes * 160 + arcs * 48;
    relaxation.max(candidate_bytes(p, thresholds)) + (p.n() * p.t()) as u64 * 24
}

pub(crate) fn validate_alphas(alphas: &[f64]) -> Result<()> {
    if alphas.is_empty() {
        return Err(invalid("alpha_points needs at least one threshold"));
    }
    if let Some(a) = alphas.iter().find(|a| !(**a > 0.0 && **a <= 1.0)) {
        return Err(invalid(format!("alpha_points must lie in (0, 1]; got {a}")));
    }
    Ok(())
}

pub(crate) fn search_settings(s: &UnitSettings) -> SearchSettings {
    SearchSettings {
        window_periods: s.window_periods,
        max_window_free_vars: s.max_window_free_vars,
        seed: s.seed,
        threads: rayon::current_num_threads(),
    }
}

pub(crate) fn try_exact_mip(
    p: &Problem,
    spans: &[(u32, u32)],
    period: &mut Vec<i32>,
    usage: &mut Vec<f64>,
    s: &UnitSettings,
    search: &SearchSettings,
    error_on_infeasible: bool,
    is_feasible: impl Fn(&[i32]) -> bool,
) -> Result<(String, Option<String>)> {
    if p.n() * p.t() > s.exact_threshold {
        return Ok(("heuristic".into(), None));
    }
    let Some((best, status)) = exact_schedule_spanned(p, spans, period, search)? else {
        return Ok(("heuristic".into(), None));
    };
    if error_on_infeasible && status == MipStatus::Infeasible {
        return Err(infeasible(p, usage).unwrap_or_else(|| {
            SchedulingError::SolverError(
                "branch-and-bound reports no schedule although rounding found one".into(),
            )
        }));
    }
    if let Some(cand) = best
        && is_feasible(&cand)
    {
        let cand_usage = p.usage(&cand);
        if better(
            (p.violation(usage), p.npv(period)),
            (p.violation(&cand_usage), p.npv(&cand)),
        ) {
            *period = cand;
            *usage = cand_usage;
        }
    }
    let method = if status == MipStatus::Optimal {
        "exact"
    } else {
        "exact_node_limit"
    };
    Ok((method.into(), Some(status.as_str().to_string())))
}

pub(crate) fn finish_schedule(
    p: &Problem,
    period: Vec<i32>,
    y_lp: Vec<f64>,
    tbar: Vec<f64>,
    bz: &BzResult,
    method: String,
    mip_status: Option<String>,
    toposort_threshold: f64,
    is_feasible: impl Fn(&[i32]) -> bool,
    feasibility_msg: &str,
) -> Result<UnitSchedule> {
    if !is_feasible(&period) {
        return Err(SchedulingError::SolverError(feasibility_msg.into()));
    }
    if let Some(err) = infeasible(p, &p.usage(&period)) {
        return Err(err);
    }
    Ok(UnitSchedule {
        npv: p.npv(&period),
        period,
        y_lp,
        tbar,
        lp_upper_bound: bz.lp_upper_bound,
        master_lower_bound: bz.master_lower_bound,
        bz_iterations: bz.iterations,
        bz_cells: bz.cells,
        method,
        mip_status,
        toposort_threshold,
    })
}

pub fn schedule_units(p: &Problem, s: &UnitSettings) -> Result<UnitSchedule> {
    validate_alphas(&s.alpha_points)?;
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
    let tightened;
    let p = if s.capacity_probing || s.diamond_cuts {
        tightened = tighten(
            p.clone(),
            s.capacity_probing,
            s.diamond_cuts,
            s.max_memory_bytes,
        )?;
        &tightened
    } else {
        p
    };
    ensure_budget(
        estimate_bytes(p, s.alpha_points.len()) + variant_bytes(p, s.toposort_variants.len()),
        s.max_memory_bytes,
        "the time-expanded schedule",
    )?;
    let tt = p.t();
    let te = TimeExpandedGraph::build(p)?;
    let timed = probe::enabled();
    let clock = timed.then(Instant::now);
    let bz = solve_bz(p, &te, &s.bz)?;
    drop(te);
    if let Some(cl) = clock {
        probe::emit("bz", &[("seconds", cl.elapsed().as_secs_f64())]);
    }
    probe::phase("toposort_rounding");
    let clock = timed.then(Instant::now);
    let mut y = bz.y_lp.clone();
    clean_fractions(p, &mut y);
    let tbar = expected_extraction_time(&y, tt);
    let (mut period, beta) =
        toposort_portfolio(p, &y, &tbar, &s.alpha_points, &s.toposort_variants);
    let mut usage = p.usage(&period);
    if let Some(cl) = clock {
        probe::emit(
            "toposort_rounding",
            &[
                ("seconds", cl.elapsed().as_secs_f64()),
                ("npv", p.npv(&period)),
                ("violation", p.violation(&usage)),
            ],
        );
    }
    let search = search_settings(s);
    probe::phase("local_search");
    local_search(p, &mut period, &mut usage, &y, &tbar, s.seed);

    probe::phase("exact_mip");
    let (method, mip_status) =
        try_exact_mip(p, &[], &mut period, &mut usage, s, &search, true, |c| {
            p.precedence_feasible(c)
        })?;
    if method != "exact" {
        probe::phase("window_repair");
        let clock = timed.then(Instant::now);
        let mut windows = WindowRepair::new(p, &search);
        while windows.sweep(p, &mut period, &mut usage, &tbar, &search)? {
            cone_moves(p, &mut period, &mut usage);
        }
        if let Some(cl) = clock {
            probe::emit(
                "window_repair",
                &[
                    ("seconds", cl.elapsed().as_secs_f64()),
                    ("npv", p.npv(&period)),
                    ("violation", p.violation(&usage)),
                ],
            );
        }
    }
    finish_schedule(
        p,
        period,
        y,
        tbar,
        &bz,
        method,
        mip_status,
        beta,
        |c| p.precedence_feasible(c),
        "the integer schedule breaks precedence",
    )
}

/// `InfeasibleSchedule` for the most violated row, if any row is violated.
pub(crate) fn infeasible(p: &Problem, usage: &[f64]) -> Option<SchedulingError> {
    p.worst_violation(usage)
        .map(|(r, t, amount)| SchedulingError::InfeasibleSchedule {
            period: t,
            row: p.rows[r].name.clone(),
            violation: amount,
        })
}
