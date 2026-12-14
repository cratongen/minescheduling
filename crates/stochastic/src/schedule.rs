//! The stochastic scheduling driver: streamed validation, the BZ relaxation, rounding, the
//! exact MIP or the move search, and the per-period, per-scenario report.

use std::collections::BTreeMap;

use mineplanning_core::NeumaierSum;
use mineplanning_solver::MipStatus;
use minescheduling_core::bz::{BzSettings, TimeExpandedGraph};
use minescheduling_core::memory::ensure_budget;
use minescheduling_core::search::better;
use minescheduling_core::toposort::{clean_fractions, threshold_round};
use minescheduling_core::{
    DestinationRule, Horizon, PrecedenceGraph, Problem, Result, SchedulingError,
};
use serde::{Deserialize, Serialize};

use crate::bz::{self, EtaBox};
use crate::eval::{PeriodEval, total};
use crate::exact;
use crate::model::{DestinationStage, Measure, Model, PeriodCvar, TargetRow, invalid};
use crate::search::{State, aggregate, improve};
use crate::store::{ChunkedRealizationSource, stream};

#[derive(Clone, Debug, PartialEq)]
pub struct StochasticSettings {
    /// Units per realization chunk of the built-in sources.
    pub chunk_units: usize,
    pub bz: BzSettings,
    pub alpha_points: Vec<f64>,
    /// Units x periods at or below which the extensive-form MIP runs.
    pub exact_threshold: usize,
    pub node_limit: u64,
    /// Seeded kicks of the move search above the exact threshold.
    pub perturbations: usize,
    pub max_memory_bytes: Option<u64>,
    pub seed: u64,
}

impl Default for StochasticSettings {
    fn default() -> Self {
        Self {
            chunk_units: 8192,
            bz: BzSettings::default(),
            alpha_points: (1..10).map(|k| k as f64 / 10.0).collect(),
            exact_threshold: 2000,
            node_limit: 20_000,
            perturbations: 8,
            max_memory_bytes: None,
            seed: 42,
        }
    }
}

/// A two-stage stochastic schedule and its per-period, per-scenario report. Arrays indexed
/// by period and scenario are `t * S + s`; by row (or destination), period, and scenario
/// `(r * T + t) * S + s`; per unit and scenario `i * S + s`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StochasticSchedule {
    pub num_units: usize,
    pub num_scenarios: usize,
    pub horizon: Horizon,
    pub destination_names: Vec<String>,
    pub destination_processing: Vec<bool>,
    pub row_names: Vec<String>,
    pub row_is_grade: Vec<bool>,
    pub probabilities: Vec<f64>,
    pub destination_stage: DestinationStage,
    pub period_cvar_config: Option<PeriodCvar>,
    pub period: Vec<i32>,
    /// Destination of each mined unit in each scenario, -1 when unmined.
    pub destination: Vec<i32>,
    /// Expected undiscounted value at the scheduling stage, with recourse, and first-stage.
    pub expected_value: Vec<f64>,
    pub recourse_value: Vec<f64>,
    pub first_stage_value: Vec<Option<f64>>,
    pub y_lp: Vec<f64>,
    pub objective: f64,
    pub expected_npv: f64,
    pub expected_deviation_penalty: f64,
    pub cvar_term: f64,
    pub period_objective: Vec<f64>,
    pub period_cash_flow: Vec<f64>,
    /// Empty without a CVaR configuration.
    pub period_cvar: Vec<f64>,
    pub period_var: Vec<f64>,
    pub mined_tonnes: Vec<f64>,
    pub destination_tonnes: Vec<f64>,
    pub destination_metal: Vec<f64>,
    pub row_a: Vec<f64>,
    pub row_b: Vec<f64>,
    pub surplus: Vec<f64>,
    pub shortfall: Vec<f64>,
    /// None for a schedule evaluated by `evaluate_fixed_schedule`, as are the master bound
    /// and the TopoSort threshold.
    pub lp_upper_bound: Option<f64>,
    pub master_lower_bound: Option<f64>,
    pub bz_iterations: usize,
    pub bz_cells: usize,
    pub value_of_recourse_information: Option<f64>,
    /// `(row, shortfall penalty, surplus penalty)` per unit of deviation.
    pub resolved_penalties: Vec<(String, f64, f64)>,
    /// `(period or -1, code, message)`.
    pub warnings: Vec<(i64, String, String)>,
    /// `"exact"`, `"exact_node_limit"`, `"heuristic"`, or `"fixed"` (evaluated, not scheduled).
    pub method: String,
    pub mip_status: Option<String>,
    pub toposort_threshold: Option<f64>,
    pub seed: u64,
}

impl StochasticSchedule {
    pub fn num_periods(&self) -> usize {
        self.horizon.num_periods()
    }

    /// NaN without an LP bound.
    pub fn gap_abs(&self) -> f64 {
        self.lp_upper_bound
            .map_or(f64::NAN, |ub| ub - self.objective)
    }

    pub fn gap_rel(&self) -> f64 {
        self.lp_upper_bound
            .map_or(f64::NAN, |ub| self.gap_abs() / ub.abs().max(1.0))
    }

    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string(self).map_err(|e| invalid(format!("schedule to_json: {e}")))
    }

    pub fn from_json(text: &str) -> Result<Self> {
        serde_json::from_str(text).map_err(|e| invalid(format!("schedule from_json: {e}")))
    }

    /// Rechecks the report: routed tonnes close on mined tonnes in every period and
    /// scenario, the period terms add up to the objective, and the objective does not
    /// exceed the LP bound when there is one. Returns the largest relative residual.
    pub fn verify(&self) -> Result<f64> {
        let (tt, s) = (self.num_periods(), self.num_scenarios);
        let nd = self.destination_names.len();
        let mut worst: f64 = 0.0;
        for t in 0..tt {
            for sc in 0..s {
                let mined = self.mined_tonnes[t * s + sc];
                let routed: f64 = (0..nd)
                    .map(|d| self.destination_tonnes[(d * tt + t) * s + sc])
                    .sum();
                worst = worst.max((routed - mined).abs() / mined.abs().max(1.0));
            }
        }
        let sum: f64 = self.period_objective.iter().sum();
        worst = worst.max((sum - self.objective).abs() / self.objective.abs().max(1.0));
        if worst > 1e-9 {
            return Err(SchedulingError::SolverError(format!(
                "the stochastic report does not balance: relative residual {worst}"
            )));
        }
        if let Some(ub) = self.lp_upper_bound
            && self.objective > ub + 1e-7 * ub.abs().max(1.0)
        {
            return Err(SchedulingError::SolverError(format!(
                "the schedule objective {} exceeds the LP upper bound {ub}",
                self.objective
            )));
        }
        Ok(worst)
    }
}

fn check_settings(s: &StochasticSettings) -> Result<()> {
    if s.chunk_units == 0 {
        return Err(invalid("chunk_blocks must be at least 1"));
    }
    if s.alpha_points.is_empty() {
        return Err(invalid("alpha_points needs at least one threshold"));
    }
    if let Some(a) = s.alpha_points.iter().find(|a| !(**a > 0.0 && **a <= 1.0)) {
        return Err(invalid(format!("alpha_points must lie in (0, 1]; got {a}")));
    }
    if !(s.bz.rel_tol.is_finite() && s.bz.rel_tol > 0.0) {
        return Err(invalid(format!(
            "bz_rel_tol must be finite and > 0; got {}",
            s.bz.rel_tol
        )));
    }
    if s.bz.max_iters == 0 {
        return Err(invalid("bz_max_iters must be at least 1"));
    }
    if s.node_limit == 0 {
        return Err(invalid("node_limit must be at least 1"));
    }
    Ok(())
}

fn probabilities(given: Option<&[f64]>, s: usize) -> Result<Vec<f64>> {
    let Some(p) = given else {
        return Ok(vec![1.0 / s as f64; s]);
    };
    if p.len() != s {
        return Err(invalid(format!(
            "scenario_probabilities has {} entries; there are {s} scenarios",
            p.len()
        )));
    }
    if let Some(k) = p.iter().position(|x| !(x.is_finite() && *x > 0.0)) {
        return Err(invalid(format!(
            "scenario_probabilities[{k}] must be finite and > 0; got {}",
            p[k]
        )));
    }
    let sum: f64 = p.iter().sum();
    if (sum - 1.0).abs() > 1e-9 {
        return Err(invalid(format!(
            "scenario_probabilities sum to {sum}; they must sum to 1 within 1e-9"
        )));
    }
    Ok(p.iter().map(|x| x / sum).collect())
}

/// Resolves automatic penalties: `c = w * rho / mean(bounds)` with
/// `rho = (0.1 / T) sum_i max(0, E[v_i])`.
fn resolve_penalties(
    m: &mut Model,
    rows: &[TargetRow],
    ev: &[f64],
) -> Result<Vec<(String, f64, f64)>> {
    let tt = m.tt;
    let mut pos = NeumaierSum::new();
    for &v in ev {
        pos.add(v.max(0.0));
    }
    let rho = 0.1 / tt as f64 * pos.total();
    let mut out = Vec::with_capacity(rows.len());
    for (r, row) in rows.iter().enumerate() {
        let grade = matches!(m.measure[r], Measure::Grade(..));
        let mut pens = [0.0; 2];
        for (side, (given, bounds)) in [
            (row.shortfall_penalty, &row.lower),
            (row.surplus_penalty, &row.upper),
        ]
        .into_iter()
        .enumerate()
        {
            let finite: Vec<f64> = bounds.iter().flatten().flatten().copied().collect();
            pens[side] = match given {
                Some(c) => c,
                None if finite.is_empty() => 0.0,
                None => {
                    let what = if side == 0 { "shortfall" } else { "surplus" };
                    if grade {
                        return Err(invalid(format!(
                            "grade target row {:?} needs an explicit {what}_penalty",
                            row.name
                        )));
                    }
                    let mean = finite.iter().sum::<f64>() / finite.len() as f64;
                    if mean <= 0.0 {
                        return Err(invalid(format!(
                            "target row {:?} has zero {what} bounds, so its penalty cannot be auto-scaled; pass {what}_penalty",
                            row.name
                        )));
                    }
                    row.auto_penalty_weight.unwrap_or(1.0) * rho / mean
                }
            };
        }
        m.c_minus[r] = pens[0];
        m.c_plus[r] = pens[1];
        out.push((row.name.clone(), pens[0], pens[1]));
    }
    Ok(out)
}

/// Peak working set in bytes: the time-expanded graph and per-node arrays when
/// `time_expanded`, one chunk of coefficient records, and the per-unit outputs.
fn estimate_bytes(m: &Model, arcs: usize, chunk: usize, time_expanded: bool) -> u64 {
    let (n, tt, s) = (m.n as u64, m.tt as u64, m.s as u64);
    let nodes = n * tt;
    let te_arcs = tt * arcs as u64 + n * tt.saturating_sub(1);
    let k = m.layout().k() as u64;
    let report = (m.dests.len() as u64 + 2 * m.nr as u64 + 2) * tt * s * 8;
    let graph = if time_expanded {
        nodes * 160 + te_arcs * 48 + nodes * 40
    } else {
        0
    };
    graph + chunk.min(m.n) as u64 * (k * 8 + s * 4) + n * s * 4 + n * 32 + report
}

pub(crate) struct Prepared {
    pub m: Model,
    pub graph: PrecedenceGraph,
    pub ev: Vec<f64>,
    pub eta: EtaBox,
    pub p: Problem,
    pub resolved_penalties: Vec<(String, f64, f64)>,
}

/// Validates the inputs, streams the realizations once (checks, expected values, and the
/// cash-flow box of eta), and resolves automatic penalties. `time_expanded` is false when no
/// time-expanded graph will be built (a fixed schedule is only evaluated).
pub(crate) fn prepare(
    source: &dyn ChunkedRealizationSource,
    scenario_probabilities: Option<&[f64]>,
    arcs: &[(u32, u32)],
    horizon: &Horizon,
    dests: &[DestinationRule],
    rows: &[TargetRow],
    period_cvar: Option<PeriodCvar>,
    stage: DestinationStage,
    domain_destinations: &BTreeMap<i32, Vec<String>>,
    settings: &StochasticSettings,
    time_expanded: bool,
) -> Result<Prepared> {
    check_settings(settings)?;
    let (n, s) = (source.num_units(), source.num_scenarios());
    if n == 0 {
        return Err(invalid("num_units must be at least 1"));
    }
    if s == 0 {
        return Err(invalid("num_scenarios must be at least 1"));
    }
    let tt = horizon.num_periods();
    if time_expanded && n.checked_mul(tt).is_none_or(|x| x > u32::MAX as usize - 1) {
        return Err(invalid(format!(
            "{n} units x {tt} periods exceed the u32 node ids of the time-expanded graph"
        )));
    }
    let probs = probabilities(scenario_probabilities, s)?;
    let names = source.attribute_names().to_vec();
    let mut m = Model::new(
        n,
        s,
        horizon,
        dests,
        &names,
        rows,
        probs,
        period_cvar,
        stage,
        domain_destinations,
    )?;
    let chunk = settings.chunk_units;
    ensure_budget(
        estimate_bytes(&m, arcs.len(), chunk, time_expanded),
        settings.max_memory_bytes,
        "the stochastic schedule",
    )?;
    let graph = PrecedenceGraph::from_arcs(n as u32, arcs.to_vec())?;
    let lay = m.layout();
    let k = lay.k();
    let nr = m.nr;

    // Pass 1: validation, expected values, and the cash-flow box of eta.
    let mut ev = vec![0.0; n];
    let mut vpos = NeumaierSum::new();
    let mut vneg = NeumaierSum::new();
    let mut dmax_up = vec![0.0; nr * tt];
    let mut dmax_lo = vec![0.0; nr * tt];
    {
        let mut coef = Vec::new();
        let mut dest = Vec::new();
        stream(source, chunk, &mut |view| {
            m.validate_chunk(&view, &names)?;
            m.chunk(&view, &mut coef, &mut dest);
            for u in 0..view.num_units {
                let rec = &coef[u * k..(u + 1) * k];
                ev[view.first_unit + u] = rec[lay.ev()];
                let v = &rec[lay.v()..lay.v() + s];
                vpos.add(v.iter().fold(0.0f64, |a, &x| a.max(x)));
                vneg.add(v.iter().fold(0.0f64, |a, &x| a.min(x)));
                for r in 0..nr {
                    for t in 0..tt {
                        let q = r * tt + t;
                        let (mut up, mut lo) = (0.0f64, 0.0f64);
                        for sc in 0..s {
                            let (a, b) = (rec[lay.a(r) + sc], rec[lay.b(r) + sc]);
                            up = up.max(a - m.gu[q] * b);
                            lo = lo.max(-(a - m.gl[q] * b));
                        }
                        dmax_up[q] += up;
                        dmax_lo[q] += lo;
                    }
                }
            }
            Ok(())
        })?;
    }
    let resolved_penalties = resolve_penalties(&mut m, rows, &ev)?;
    let (vpos, vneg) = (vpos.total(), vneg.total());
    let mut eta = EtaBox {
        lo: vec![0.0; tt],
        hi: vec![0.0; tt],
    };
    for t in 0..tt {
        let mut pen = 0.0;
        for r in 0..nr {
            let q = r * tt + t;
            pen += m.c_plus[r] * dmax_up[q] + m.c_minus[r] * (m.lc[q] + dmax_lo[q]);
        }
        eta.hi[t] = m.df[t] * vpos + 1.0;
        eta.lo[t] = m.df[t] * vneg - m.rf[t] * pen - 1.0;
    }

    let p = Problem::new(
        graph.clone(),
        vec![0.0; n],
        m.df.clone(),
        Vec::new(),
        vec![0; n],
        vec![0; n],
    )?;
    Ok(Prepared {
        m,
        graph,
        ev,
        eta,
        p,
        resolved_penalties,
    })
}

pub fn schedule_stochastic(
    source: &dyn ChunkedRealizationSource,
    scenario_probabilities: Option<&[f64]>,
    arcs: &[(u32, u32)],
    horizon: &Horizon,
    dests: &[DestinationRule],
    rows: &[TargetRow],
    period_cvar: Option<PeriodCvar>,
    stage: DestinationStage,
    domain_destinations: &BTreeMap<i32, Vec<String>>,
    settings: &StochasticSettings,
) -> Result<StochasticSchedule> {
    let Prepared {
        m,
        graph,
        ev,
        eta,
        p,
        resolved_penalties,
    } = prepare(
        source,
        scenario_probabilities,
        arcs,
        horizon,
        dests,
        rows,
        period_cvar,
        stage,
        domain_destinations,
        settings,
        true,
    )?;
    let (n, s, tt) = (m.n, m.s, m.tt);
    let chunk = settings.chunk_units;
    let te = TimeExpandedGraph::build(&p)?;
    let bz = bz::solve(
        &m,
        source,
        chunk,
        &te,
        &ev,
        &eta,
        &settings.bz,
        settings.max_memory_bytes,
    )?;
    drop(te);
    let mut y = bz.y_lp.clone();
    clean_fractions(&p, &mut y);

    // TopoSort rounding against the exact objective: per-unit thresholds, and the units in
    // order of LP expected extraction time filled into the LP's expected period tonnage.
    let mut tbar = vec![0.0; n];
    stream(source, chunk, &mut |view| {
        for u in 0..view.num_units {
            let mut acc = NeumaierSum::new();
            for sc in 0..s {
                acc.add(m.probs[sc] * view.tonnes(u, sc));
            }
            tbar[view.first_unit + u] = acc.total();
        }
        Ok(())
    })?;
    let order = expected_time_order(&y, tt, &topological_rank(n, arcs));
    let mut rounded: Vec<Vec<i32>> = Vec::with_capacity(2 * settings.alpha_points.len());
    let mut tags = Vec::with_capacity(rounded.capacity());
    for &beta in &settings.alpha_points {
        rounded.push(threshold_round(&p, &y, beta));
        tags.push(beta);
        let fill = fill_expected_tonnage(&y, tt, &tbar, &order, beta);
        if p.precedence_feasible(&fill) {
            rounded.push(fill);
            tags.push(beta);
        }
    }
    let refs: Vec<&[i32]> = rounded.iter().map(Vec::as_slice).collect();
    let aggs = aggregate(&m, source, chunk, &refs)?;
    let mut best: Option<(State, f64)> = None;
    for ((period, agg), &beta) in rounded.into_iter().zip(aggs).zip(&tags) {
        let st = State::new(&m, period, agg);
        if best
            .as_ref()
            .is_none_or(|(b, _)| better(b.score(), st.score()))
        {
            best = Some((st, beta));
        }
    }
    let (mut state, beta) = best.expect("alpha_points is not empty");

    let mut method = "heuristic".to_string();
    let mut mip_status = None;
    if n * tt <= settings.exact_threshold {
        let out = exact::solve(
            &m,
            source,
            chunk,
            &graph,
            &eta,
            &state.period,
            &state.agg,
            &state.per,
            settings.node_limit,
            settings.seed,
        )?;
        mip_status = Some(out.status.as_str().to_string());
        if out.status == MipStatus::Infeasible && state.score().0 == 0.0 {
            return Err(SchedulingError::SolverError(
                "branch-and-bound reports no schedule although rounding found one".into(),
            ));
        }
        if let Some(cand) = out.period
            && p.precedence_feasible(&cand)
        {
            let agg = aggregate(&m, source, chunk, &[&cand])?.remove(0);
            let cand = State::new(&m, cand, agg);
            if better(state.score(), cand.score()) {
                state = cand;
            }
        }
        if out.status == MipStatus::Optimal {
            method = "exact".into();
        } else {
            method = "exact_node_limit".into();
            state = improve(
                &m,
                source,
                chunk,
                &graph,
                state,
                settings.perturbations,
                settings.seed,
            )?;
        }
    } else {
        state = improve(
            &m,
            source,
            chunk,
            &graph,
            state,
            settings.perturbations,
            settings.seed,
        )?;
    }
    if !p.precedence_feasible(&state.period) {
        return Err(SchedulingError::SolverError(
            "the integer schedule breaks precedence".into(),
        ));
    }

    let (out, per) = report(&m, source, chunk, horizon, state.period, resolved_penalties)?;
    for (t, e) in per.iter().enumerate() {
        if e.violation > 0.0 {
            return Err(SchedulingError::InfeasibleSchedule {
                period: t,
                row: "cvar_floor".into(),
                violation: m.floor[t].unwrap_or(0.0) - e.cvar,
            });
        }
    }
    let mut warnings = out.warnings;
    if !bz.converged {
        warnings.push((
            -1,
            "bz_iteration_limit".to_string(),
            format!(
                "the decomposition stopped at bz_max_iters = {} before the bounds met",
                settings.bz.max_iters
            ),
        ));
    }
    Ok(StochasticSchedule {
        y_lp: y,
        lp_upper_bound: Some(bz.upper_bound),
        // Without a floor-feasible master the schedule, which meets the floors, is the bound.
        master_lower_bound: Some(if bz.master_lower_bound.is_finite() {
            bz.master_lower_bound
        } else {
            out.objective
        }),
        bz_iterations: bz.iterations,
        bz_cells: bz.cells,
        warnings,
        method,
        mip_status,
        toposort_threshold: Some(beta),
        seed: settings.seed,
        ..out
    })
}

/// Replays a fixed first stage on the realizations: `period` holds the zero-based period of
/// each unit, -1 when unmined. The second stage (routing, deviations, period CVaR) is the one
/// `schedule_stochastic` evaluates, with penalties resolved from the same inputs, so the
/// schedule of a `StochasticSchedule` reproduces its cash flows. Precedence is not checked.
/// The LP fields are NaN or 0, `y_lp` holds the 0/1 cumulative extraction of `period`,
/// `method` is `"fixed"`, and a period CVaR below its floor is a `cvar_floor` warning.
pub fn evaluate_fixed_schedule(
    source: &dyn ChunkedRealizationSource,
    scenario_probabilities: Option<&[f64]>,
    horizon: &Horizon,
    dests: &[DestinationRule],
    rows: &[TargetRow],
    period_cvar: Option<PeriodCvar>,
    stage: DestinationStage,
    domain_destinations: &BTreeMap<i32, Vec<String>>,
    period: &[i32],
    chunk_units: usize,
    max_memory_bytes: Option<u64>,
) -> Result<StochasticSchedule> {
    let n = source.num_units();
    if period.len() != n {
        return Err(invalid(format!(
            "period has {} entries; there are {n} units",
            period.len()
        )));
    }
    let tt = horizon.num_periods();
    if let Some(i) = period.iter().position(|&p| p < -1 || p >= tt as i32) {
        return Err(invalid(format!(
            "period[{i}] = {} is outside [-1, {tt})",
            period[i]
        )));
    }
    let settings = StochasticSettings {
        chunk_units,
        max_memory_bytes,
        ..Default::default()
    };
    let Prepared {
        m,
        resolved_penalties,
        ..
    } = prepare(
        source,
        scenario_probabilities,
        &[],
        horizon,
        dests,
        rows,
        period_cvar,
        stage,
        domain_destinations,
        &settings,
        false,
    )?;
    let (mut out, per) = report(
        &m,
        source,
        chunk_units,
        horizon,
        period.to_vec(),
        resolved_penalties,
    )?;
    for (t, e) in per.iter().enumerate() {
        if e.violation > 0.0 {
            out.warnings.push((
                t as i64,
                "cvar_floor".to_string(),
                format!(
                    "the period CVaR {} is below its floor {}",
                    e.cvar,
                    m.floor[t].unwrap_or(0.0)
                ),
            ));
        }
    }
    out.y_lp = (0..n * tt)
        .map(|q| {
            let p = period[q / tt];
            if p >= 0 && (q % tt) as i32 >= p {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    Ok(out)
}

/// The per-period, per-scenario report of the schedule `period` from fresh aggregates, with
/// its period terms. The LP fields are left NaN or 0 and `method` is `"fixed"`.
fn report(
    m: &Model,
    source: &dyn ChunkedRealizationSource,
    chunk: usize,
    horizon: &Horizon,
    period: Vec<i32>,
    resolved_penalties: Vec<(String, f64, f64)>,
) -> Result<(StochasticSchedule, Vec<PeriodEval>)> {
    let (n, s, tt) = (m.n, m.s, m.tt);
    let lay = m.layout();
    let k = lay.k();
    let (nr, nd) = (m.nr, m.dests.len());
    let agg = aggregate(m, source, chunk, &[&period])?.remove(0);
    let mut per: Vec<PeriodEval> = Vec::with_capacity(tt);
    let mut period_cash_flow = vec![0.0; tt * s];
    for t in 0..tt {
        let (v, a, b) = agg.period(m, t);
        per.push(m.period_eval(t, v, a, b, &mut period_cash_flow[t * s..(t + 1) * s]));
    }
    let mut destination = vec![-1i32; n * s];
    let mut expected_value = vec![0.0; n];
    let mut recourse_value = vec![0.0; n];
    let mut first_stage_value = vec![None; n];
    let mut mined_tonnes = vec![0.0; tt * s];
    let mut destination_tonnes = vec![0.0; nd * tt * s];
    let mut destination_metal = vec![0.0; nd * tt * s];
    let mut vri = NeumaierSum::new();
    {
        let mut coef = Vec::new();
        let mut dest = Vec::new();
        stream(source, chunk, &mut |view| {
            m.chunk(&view, &mut coef, &mut dest);
            for u in 0..view.num_units {
                let i = view.first_unit + u;
                let rec = &coef[u * k..(u + 1) * k];
                expected_value[i] = rec[lay.ev()];
                recourse_value[i] = rec[lay.ev() + 1];
                let fs = rec[lay.ev() + 2];
                first_stage_value[i] = (!fs.is_nan()).then_some(fs);
                let pi = period[i];
                if pi < 0 {
                    continue;
                }
                let t = pi as usize;
                if m.stage == DestinationStage::Both {
                    vri.add(m.df[t] * (rec[lay.ev() + 1] - fs));
                }
                for sc in 0..s {
                    let d = dest[u * s + sc] as usize;
                    destination[i * s + sc] = d as i32;
                    let ton = rec[lay.ton() + sc];
                    mined_tonnes[t * s + sc] += ton;
                    destination_tonnes[(d * tt + t) * s + sc] += ton;
                    destination_metal[(d * tt + t) * s + sc] += rec[lay.met() + sc];
                }
            }
            Ok(())
        })?;
    }
    let mut row_a = vec![0.0; nr * tt * s];
    let mut row_b = vec![0.0; nr * tt * s];
    let mut surplus = vec![0.0; nr * tt * s];
    let mut shortfall = vec![0.0; nr * tt * s];
    for r in 0..nr {
        for t in 0..tt {
            for sc in 0..s {
                let j = (r * tt + t) * s + sc;
                let g = (t * nr + r) * s + sc;
                row_a[j] = agg.a[g];
                row_b[j] = agg.b[g];
                let (up, lo) = m.deviation(r, t, agg.a[g], agg.b[g]);
                surplus[j] = up;
                shortfall[j] = lo;
            }
        }
    }
    let (_, objective) = total(&per);
    let mut sums = [NeumaierSum::new(), NeumaierSum::new(), NeumaierSum::new()];
    for e in &per {
        sums[0].add(e.expected_value);
        sums[1].add(e.expected_penalty);
        if m.cvar.is_some() {
            sums[2].add(m.lambda * e.cvar);
        }
    }
    let mut warnings = Vec::new();
    if let Some(c) = &m.cvar
        && c.alpha * (s as f64) < 5.0
    {
        warnings.push((
            -1,
            "small_tail_sample".to_string(),
            format!(
                "alpha * S = {} is below 5: the period CVaR rests on fewer than 5 scenarios",
                c.alpha * s as f64
            ),
        ));
    }
    let has_cvar = m.cvar.is_some();
    let out = StochasticSchedule {
        num_units: n,
        num_scenarios: s,
        horizon: horizon.clone(),
        destination_names: m.dests.iter().map(|d| d.name.clone()).collect(),
        destination_processing: m.dests.iter().map(|d| d.kind.is_processing()).collect(),
        row_names: m.row_names.clone(),
        row_is_grade: m
            .measure
            .iter()
            .map(|x| matches!(x, Measure::Grade(..)))
            .collect(),
        probabilities: m.probs.clone(),
        destination_stage: m.stage,
        period_cvar_config: m.cvar.clone(),
        period,
        destination,
        expected_value,
        recourse_value,
        first_stage_value,
        y_lp: Vec::new(),
        objective,
        expected_npv: sums[0].total(),
        expected_deviation_penalty: sums[1].total(),
        cvar_term: sums[2].total(),
        period_objective: per.iter().map(|e| e.objective).collect(),
        period_cash_flow,
        period_cvar: if has_cvar {
            per.iter().map(|e| e.cvar).collect()
        } else {
            Vec::new()
        },
        period_var: if has_cvar {
            per.iter().map(|e| e.var).collect()
        } else {
            Vec::new()
        },
        mined_tonnes,
        destination_tonnes,
        destination_metal,
        row_a,
        row_b,
        surplus,
        shortfall,
        lp_upper_bound: None,
        master_lower_bound: None,
        bz_iterations: 0,
        bz_cells: 0,
        value_of_recourse_information: (m.stage == DestinationStage::Both).then(|| vri.total()),
        resolved_penalties,
        warnings,
        method: "fixed".to_string(),
        mip_status: None,
        toposort_threshold: None,
        seed: 0,
    };
    Ok((out, per))
}

/// Longest-path depth of every unit below the units it needs; acyclic `arcs` (i needs j).
fn topological_rank(n: usize, arcs: &[(u32, u32)]) -> Vec<u32> {
    let mut succ: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut indeg = vec![0u32; n];
    for &(i, j) in arcs {
        succ[j as usize].push(i);
        indeg[i as usize] += 1;
    }
    let mut rank = vec![0u32; n];
    let mut queue: Vec<u32> = (0..n as u32).filter(|&i| indeg[i as usize] == 0).collect();
    let mut head = 0;
    while head < queue.len() {
        let j = queue[head] as usize;
        head += 1;
        for &i in &succ[j] {
            let i = i as usize;
            rank[i] = rank[i].max(rank[j] + 1);
            indeg[i] -= 1;
            if indeg[i] == 0 {
                queue.push(i as u32);
            }
        }
    }
    rank
}

/// Units by LP expected extraction time `sum_t (1 - y_{i,t})`, ties by depth then index.
/// A needed unit has `y` no smaller in every period, so it never sorts after its successor.
fn expected_time_order(y: &[f64], tt: usize, rank: &[u32]) -> Vec<u32> {
    let n = rank.len();
    let time: Vec<f64> = (0..n)
        .map(|i| {
            y[i * tt..(i + 1) * tt]
                .iter()
                .fold(0.0, |acc, v| acc + (1.0 - v))
        })
        .collect();
    let mut order: Vec<u32> = (0..n as u32).collect();
    order.sort_by(|&a, &b| {
        let (a, b) = (a as usize, b as usize);
        time[a]
            .total_cmp(&time[b])
            .then(rank[a].cmp(&rank[b]))
            .then(a.cmp(&b))
    });
    order
}

/// Mines the units with `y_{i,T-1} >= beta` in `order`, each in the period where the midpoint
/// of its expected tonnes falls on the LP's cumulative expected tonnage, scaled to the units
/// mined.
fn fill_expected_tonnage(y: &[f64], tt: usize, tbar: &[f64], order: &[u32], beta: f64) -> Vec<i32> {
    let n = tbar.len();
    let mut cum = vec![0.0; tt];
    for i in 0..n {
        for t in 0..tt {
            cum[t] += tbar[i] * y[i * tt + t];
        }
    }
    let mined = |i: usize| y[i * tt + tt - 1] >= beta;
    let total: f64 = (0..n).filter(|&i| mined(i)).map(|i| tbar[i]).sum();
    let scale = if cum[tt - 1] > 0.0 {
        total / cum[tt - 1]
    } else {
        0.0
    };
    let mut period = vec![-1i32; n];
    let (mut acc, mut t) = (0.0, 0usize);
    for &i in order {
        let i = i as usize;
        if !mined(i) {
            continue;
        }
        let mid = acc + 0.5 * tbar[i];
        while t + 1 < tt && mid > cum[t] * scale {
            t += 1;
        }
        period[i] = t as i32;
        acc += tbar[i];
    }
    period
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::DenseRealizations;
    use mineplanning_solver::{LpStatus, SimplexSolver};
    use minescheduling_core::{DestinationKind, Xoshiro256PlusPlus};

    struct Case {
        tonnes: Vec<f64>,
        cu: Vec<f64>,
        arcs: Vec<(u32, u32)>,
        n: usize,
        s: usize,
    }

    fn case(seed: u64, n_top: usize, s: usize) -> Case {
        let n = 2 * n_top;
        let mut rng = Xoshiro256PlusPlus::seed(seed);
        let mut u = || (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        let mut cu = vec![0.0; n * s];
        for i in 0..n {
            let mean = if i < n_top { 0.4 } else { 1.0 };
            for sc in 0..s {
                cu[i * s + sc] = mean * (0.3 + 1.4 * u());
            }
        }
        let mut arcs = Vec::new();
        for j in 0..n_top {
            for d in [-1i64, 0, 1] {
                let k = j as i64 + d;
                if (0..n_top as i64).contains(&k) {
                    arcs.push(((n_top + j) as u32, k as u32));
                }
            }
        }
        Case {
            tonnes: vec![100.0; n],
            cu,
            arcs,
            n,
            s,
        }
    }

    fn dests() -> Vec<DestinationRule> {
        vec![
            DestinationRule::new(
                "mill".into(),
                DestinationKind::Mill,
                Some("cu".into()),
                0.9,
                30.0,
                8.0,
                4.0,
            )
            .unwrap(),
            DestinationRule::new(
                "waste".into(),
                DestinationKind::Waste,
                None,
                1.0,
                0.0,
                0.0,
                4.0,
            )
            .unwrap(),
        ]
    }

    fn rows(tt: usize) -> Vec<TargetRow> {
        vec![
            TargetRow::new(
                "mining".into(),
                "total_tonnes".into(),
                None,
                Some(vec![Some(300.0); tt]),
                None,
                Some(9.0),
                None,
            )
            .unwrap(),
            TargetRow::new(
                "mill".into(),
                "ore_tonnes:mill".into(),
                Some(vec![Some(150.0); tt]),
                None,
                Some(4.0),
                None,
                None,
            )
            .unwrap(),
            TargetRow::new(
                "head".into(),
                "grade:mill:cu".into(),
                Some(vec![Some(0.5); tt]),
                Some(vec![Some(1.1); tt]),
                Some(2.0),
                Some(3.0),
                None,
            )
            .unwrap(),
        ]
    }

    #[test]
    fn decomposition_bound_matches_the_extensive_lp() {
        let tt = 3;
        let c = case(11, 4, 5);
        let src =
            DenseRealizations::new(c.n, c.s, &c.tonnes, vec![("cu".into(), &c.cu)], None).unwrap();
        let horizon = Horizon::new(vec![1.0; tt], 0.1, Some(0.2), None).unwrap();
        for cvar in [
            None,
            Some(PeriodCvar::new(0.4, 0.3, None).unwrap()),
            Some(PeriodCvar::new(0.25, 0.0, Some(vec![Some(-500.0); tt])).unwrap()),
        ] {
            let settings = StochasticSettings::default();
            let prep = prepare(
                &src,
                None,
                &c.arcs,
                &horizon,
                &dests(),
                &rows(tt),
                cvar.clone(),
                DestinationStage::Recourse,
                &BTreeMap::new(),
                &settings,
                true,
            )
            .unwrap();
            let te = TimeExpandedGraph::build(&prep.p).unwrap();
            let out = bz::solve(
                &prep.m,
                &src,
                3,
                &te,
                &prep.ev,
                &prep.eta,
                &settings.bz,
                None,
            )
            .unwrap();
            let lp = exact::build(&prep.m, &src, 3, &prep.graph, &prep.eta).unwrap();
            let sol = SimplexSolver::default().solve(&lp).unwrap();
            assert_eq!(sol.status, LpStatus::Optimal);
            let tol = 1e-6 * sol.objective.abs().max(1.0);
            assert!(
                out.upper_bound >= sol.objective - tol,
                "{cvar:?}: {} < {}",
                out.upper_bound,
                sol.objective
            );
            assert!(
                (out.upper_bound - sol.objective).abs() <= tol,
                "{cvar:?}: {} vs {}",
                out.upper_bound,
                sol.objective
            );
            assert!(out.master_lower_bound <= sol.objective + tol);
            let res = schedule_stochastic(
                &src,
                None,
                &c.arcs,
                &horizon,
                &dests(),
                &rows(tt),
                cvar,
                DestinationStage::Recourse,
                &BTreeMap::new(),
                &settings,
            )
            .unwrap();
            assert!(res.objective <= res.lp_upper_bound.unwrap() + tol);
            res.verify().unwrap();
        }
    }

    #[test]
    fn chunking_does_not_change_the_schedule() {
        let tt = 3;
        let c = case(5, 6, 4);
        let src =
            DenseRealizations::new(c.n, c.s, &c.tonnes, vec![("cu".into(), &c.cu)], None).unwrap();
        let horizon = Horizon::new(vec![1.0; tt], 0.1, None, None).unwrap();
        let run = |chunk: usize| {
            let settings = StochasticSettings {
                chunk_units: chunk,
                exact_threshold: 0,
                ..Default::default()
            };
            schedule_stochastic(
                &src,
                None,
                &c.arcs,
                &horizon,
                &dests(),
                &rows(tt),
                Some(PeriodCvar::new(0.5, 0.2, None).unwrap()),
                DestinationStage::Both,
                &BTreeMap::new(),
                &settings,
            )
            .unwrap()
        };
        let (a, b) = (run(1), run(1000));
        assert_eq!(a.period, b.period);
        assert_eq!(a.objective.to_bits(), b.objective.to_bits());
        assert_eq!(a.lp_upper_bound, b.lp_upper_bound);
        assert!(a.value_of_recourse_information.unwrap() >= 0.0);
        let back = StochasticSchedule::from_json(&a.to_json().unwrap()).unwrap();
        assert_eq!(back, a);
    }

    #[test]
    fn evaluating_the_schedule_reproduces_its_report() {
        let tt = 3;
        let c = case(9, 5, 4);
        let src =
            DenseRealizations::new(c.n, c.s, &c.tonnes, vec![("cu".into(), &c.cu)], None).unwrap();
        let horizon = Horizon::new(vec![1.0; tt], 0.1, Some(0.2), None).unwrap();
        let cvar = Some(PeriodCvar::new(0.5, 0.2, None).unwrap());
        let res = schedule_stochastic(
            &src,
            None,
            &c.arcs,
            &horizon,
            &dests(),
            &rows(tt),
            cvar.clone(),
            DestinationStage::Both,
            &BTreeMap::new(),
            &StochasticSettings::default(),
        )
        .unwrap();
        let ev = evaluate_fixed_schedule(
            &src,
            None,
            &horizon,
            &dests(),
            &rows(tt),
            cvar,
            DestinationStage::Both,
            &BTreeMap::new(),
            &res.period,
            2,
            None,
        )
        .unwrap();
        assert_eq!(ev.period_cash_flow, res.period_cash_flow);
        assert_eq!(ev.objective.to_bits(), res.objective.to_bits());
        assert_eq!(ev.destination, res.destination);
        assert_eq!(ev.surplus, res.surplus);
        assert_eq!(ev.shortfall, res.shortfall);
        assert_eq!(ev.resolved_penalties, res.resolved_penalties);
        assert_eq!(ev.method, "fixed");
        assert_eq!(ev.lp_upper_bound, None);
        ev.verify().unwrap();
        let back = StochasticSchedule::from_json(&ev.to_json().unwrap()).unwrap();
        assert_eq!(back, ev);
    }
}
