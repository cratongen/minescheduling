//! The stochastic scheduling driver: streamed validation, the BZ relaxation, rounding, the
//! exact MIP or the move search, and the per-period, per-scenario report.

use std::collections::BTreeMap;
use std::time::Instant;

use mineplanning_core::NeumaierSum;
use mineplanning_solver::MipStatus;
use minescheduling_core::bz::{BzSettings, TimeExpandedGraph};
use minescheduling_core::error::{check_all_nonneg, check_len, check_pos, invalid};
use minescheduling_core::memory::ensure_budget;
use minescheduling_core::search::better;
use minescheduling_core::toposort::{
    CONE_PERIODS, FIXED_ORDERS, ORDER_SCRATCH, clean_fractions, cone_orders,
    expected_extraction_time, reverse_topological, threshold_round,
};
use minescheduling_core::{
    DestinationRule, Horizon, PrecedenceGraph, Problem, Result, SchedulingError, SideRow, UNMINED,
    impl_json, probe,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::bz::{self, EtaBox};
use crate::eval::{Agg, EvalScratch, PeriodEval, total};
use crate::exact;
use crate::model::{
    ChunkMode, CompactCache, DestinationStage, Measure, Model, NONE, PeriodCvar, TargetRow,
};
use crate::search::{State, aggregate, improve};
use crate::stockpile::{self, BinSums, Pile, plan_scenario};
use crate::store::{ChunkedRealizationSource, ScenarioSubset, stream};
use minescheduling_openpit::stockpile::{StockpileSpec, bin_edges};

#[derive(Clone, Debug, PartialEq)]
pub struct StochasticSettings {
    /// Units per realization chunk of the built-in sources.
    pub chunk_units: usize,
    pub bz: BzSettings,
    pub alpha_points: Vec<f64>,
    /// Units x periods at or below which the extensive-form MIP runs.
    pub exact_threshold: usize,
    pub node_limit: u64,
    /// Seeded cone orders the move search also starts from above the exact threshold.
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
    /// Destination of each mined unit in each scenario, -1 when unmined. A reblocked unit can
    /// feed several destinations; it reports the one that takes most of its tonnes.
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
    /// Realization attributes, the `Q` axis of the stockpile metal arrays.
    pub attribute_names: Vec<String>,
    pub stockpile_names: Vec<String>,
    /// Global bin edges of each stockpile; empty when no grade was eligible.
    pub bin_edges: Vec<Vec<f64>>,
    pub max_bins: usize,
    /// Share of the members of bin `j` of stockpile `k` mined in period `t` that enter the
    /// stockpile in scenario `s`, at `((k J + j) T + t) S + s`, as are the bin inflow and
    /// closing tonnes.
    pub stockpile_fraction: Vec<f64>,
    pub bin_inflow_tonnes: Vec<f64>,
    pub bin_closing_tonnes: Vec<f64>,
    /// Reclaim to destination `d` at `(((k J + j) D + d) T + t) S + s`.
    pub bin_reclaim_tonnes: Vec<f64>,
    /// Attribute mass at `(((k J + j) Q + q) T + t) S + s`, perfectly mixed within each bin.
    pub bin_inflow_metal: Vec<f64>,
    pub bin_closing_metal: Vec<f64>,
    /// Per scenario: the cash flow summed over the periods with reclaim valued at the
    /// conservative bin edges, the same at the true mixed grades, and the bound
    /// `0 <= v_true - v_bin <= delta_v_bound`. Without stockpiles `v_true == v_bin`.
    pub v_bin: Vec<f64>,
    pub v_true: Vec<f64>,
    pub delta_v_bound: Vec<f64>,
    /// Input index of each scenario of the result.
    pub scenario_ids: Vec<usize>,
    /// `(input scenario index, code, message)` of the validation warnings of the scenarios used.
    pub scenario_warnings: Vec<(usize, String, String)>,
    pub provenance: Provenance,
}

/// Every parameter of a run as it was applied.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Provenance {
    pub num_units: usize,
    /// Scenarios of the input, before `scenarios` picks a subset.
    pub num_scenarios: usize,
    pub scenarios: Vec<usize>,
    /// Probabilities of the scenarios used, renormalized to sum to 1.
    pub scenario_probabilities: Vec<f64>,
    pub attribute_names: Vec<String>,
    pub num_precedence_arcs: usize,
    /// The arcs were finish-to-start with `arc_lag_periods`.
    #[serde(default)]
    pub lagged_precedence: bool,
    pub horizon: Horizon,
    pub destinations: Vec<DestinationRule>,
    pub target_rows: Vec<TargetRow>,
    pub stockpiles: Vec<StockpileSpec>,
    pub period_cvar: Option<PeriodCvar>,
    pub destination_stage: DestinationStage,
    pub domain_destinations: BTreeMap<i32, Vec<String>>,
    pub chunk_blocks: usize,
    pub max_memory_bytes: Option<u64>,
    /// The search settings; None for a schedule evaluated by `evaluate_fixed_schedule`.
    pub bz_rel_tol: Option<f64>,
    pub bz_max_iters: Option<usize>,
    pub alpha_points: Option<Vec<f64>>,
    pub exact_threshold_unit_periods: Option<usize>,
    pub node_limit: Option<u64>,
    pub perturbations: Option<usize>,
    pub seed: Option<u64>,
}

impl_json!(StochasticSchedule, "schedule");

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

    /// Rechecks the report: routed tonnes close on mined tonnes less the stockpile inflow plus
    /// the reclaim in every period and scenario, every bin closes at its opening plus inflow
    /// minus reclaim and never below zero, each scenario's periods add up to its `v_bin` with
    /// `0 <= v_true - v_bin <= delta_v_bound`, the period terms add up to the objective, and
    /// the objective does not exceed the LP bound when there is one. Returns the largest
    /// relative residual.
    pub fn verify(&self) -> Result<f64> {
        let (tt, s) = (self.num_periods(), self.num_scenarios);
        let nd = self.destination_names.len();
        let nkj = self.stockpile_names.len() * self.max_bins;
        let mut worst: f64 = 0.0;
        let non_finite = |what: &str, v: f64| {
            SchedulingError::SolverError(format!(
                "the stochastic report has a non-finite {what}: {v}"
            ))
        };
        let mut record = |what: &str, err: f64| -> Result<()> {
            if !err.is_finite() {
                return Err(non_finite(what, err));
            }
            worst = worst.max(err);
            Ok(())
        };
        for t in 0..tt {
            for sc in 0..s {
                let mined = self.mined_tonnes[t * s + sc];
                if !mined.is_finite() {
                    return Err(non_finite("mined_tonnes", mined));
                }
                let mut held = 0.0;
                for kj in 0..nkj {
                    let inflow = self.bin_inflow_tonnes[(kj * tt + t) * s + sc];
                    if !inflow.is_finite() {
                        return Err(non_finite("bin_inflow_tonnes", inflow));
                    }
                    held += inflow;
                    for d in 0..nd {
                        let rec = self.bin_reclaim_tonnes[((kj * nd + d) * tt + t) * s + sc];
                        if !rec.is_finite() {
                            return Err(non_finite("bin_reclaim_tonnes", rec));
                        }
                        held -= rec;
                    }
                }
                let mut routed = 0.0;
                for d in 0..nd {
                    let dt = self.destination_tonnes[(d * tt + t) * s + sc];
                    if !dt.is_finite() {
                        return Err(non_finite("destination_tonnes", dt));
                    }
                    routed += dt;
                }
                record(
                    "tonnage balance residual",
                    (routed - (mined - held)).abs() / mined.abs().max(1.0),
                )?;
            }
        }
        for kj in 0..nkj {
            for sc in 0..s {
                let mut open = 0.0;
                for t in 0..tt {
                    let i = (kj * tt + t) * s + sc;
                    let out: f64 = (0..nd)
                        .map(|d| self.bin_reclaim_tonnes[((kj * nd + d) * tt + t) * s + sc])
                        .sum();
                    let inflow = self.bin_inflow_tonnes[i];
                    let close = self.bin_closing_tonnes[i];
                    if !close.is_finite() {
                        return Err(non_finite("bin_closing_tonnes", close));
                    }
                    let avail = open + inflow;
                    let scale = avail.max(1.0);
                    record(
                        "stockpile balance residual",
                        (close - (avail - out)).abs() / scale,
                    )?;
                    record("stockpile non-negativity residual", -close / scale)?;
                    open = close;
                }
            }
        }
        for sc in 0..s {
            let mut sum = 0.0;
            for t in 0..tt {
                let cf = self.period_cash_flow[t * s + sc];
                if !cf.is_finite() {
                    return Err(non_finite("period_cash_flow", cf));
                }
                sum += cf;
            }
            let (vb, vt, db) = (self.v_bin[sc], self.v_true[sc], self.delta_v_bound[sc]);
            if !vb.is_finite() || !vt.is_finite() || !db.is_finite() {
                return Err(non_finite("stockpile scenario valuation", vb + vt + db));
            }
            let scale = vb.abs().max(1.0);
            let gap = vt - vb;
            record("scenario cash-flow residual", (sum - vb).abs() / scale)?;
            record("stockpile lower bracket residual", -gap / scale)?;
            record("stockpile upper bracket residual", (gap - db) / scale)?;
        }
        for &v in self
            .period_objective
            .iter()
            .chain(&self.period_cvar)
            .chain(&self.period_var)
        {
            if !v.is_finite() {
                return Err(non_finite("period summary", v));
            }
        }
        if !self.objective.is_finite()
            || !self.expected_npv.is_finite()
            || !self.expected_deviation_penalty.is_finite()
            || !self.cvar_term.is_finite()
        {
            return Err(non_finite("objective summary", self.objective));
        }
        let sum: f64 = self.period_objective.iter().sum();
        record(
            "objective residual",
            (sum - self.objective).abs() / self.objective.abs().max(1.0),
        )?;
        if !worst.is_finite() || worst > 1e-9 {
            return Err(SchedulingError::SolverError(format!(
                "the stochastic report does not balance: relative residual {worst}"
            )));
        }
        if let Some(ub) = self.lp_upper_bound {
            if !ub.is_finite() {
                return Err(non_finite("lp_upper_bound", ub));
            }
            if self.objective > ub + 1e-7 * ub.abs().max(1.0) {
                return Err(SchedulingError::SolverError(format!(
                    "the schedule objective {} exceeds the LP upper bound {ub}",
                    self.objective
                )));
            }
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
    check_pos(s.bz.rel_tol, "bz_rel_tol")?;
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
    check_len(p.len(), s, "scenario_probabilities")?;
    for (k, &x) in p.iter().enumerate() {
        check_pos(x, &format!("scenario_probabilities[{k}]"))?;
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

/// Peak working set in bytes: when `time_expanded`, the larger of the time-expanded graph with
/// its per-node arrays and the candidate schedules of the rounding that follows it; one chunk
/// of coefficient records, and the per-unit outputs.
fn estimate_bytes(
    m: &Model,
    arcs: usize,
    settings: &StochasticSettings,
    time_expanded: bool,
) -> u64 {
    let chunk = settings.chunk_units;
    let (n, tt, s) = (m.n as u64, m.tt as u64, m.s as u64);
    let nodes = n * tt;
    let te_arcs = tt * arcs as u64 + n * tt.saturating_sub(1);
    let k = m.layout().k() as u64;
    let report = (m.dests.len() as u64 + 2 * m.nr as u64 + 2) * tt * s * 8;
    let graph = if time_expanded {
        // Fills of one threshold with their orders, and the seeded orders with their schedules,
        // of 4 bytes per unit; the totals of each schedule scored in one pass.
        let (fills, seeded) = (FIXED_ORDERS + 2, settings.perturbations);
        let per_unit = 4 * 2 * (fills + seeded) + ORDER_SCRATCH * CONE_PERIODS.len().max(seeded);
        let totals = fills.max(seeded) as u64 * (1 + 2 * m.nr as u64) * tt * s * 8;
        (nodes * 160 + te_arcs * 48).max(n * per_unit as u64 + totals) + nodes * 48
    } else {
        0
    };
    // Stockpiles: the pooled grades of default bin edges, then the bin sums and flows.
    let pooled = m.piles.iter().filter(|p| p.default_edges).count() as u64 * n * s * 16;
    let (nd, nq) = (m.dests.len() as u64, m.nq as u64);
    let nkj = m.piles.len() as u64 * m.piles.iter().map(Pile::max_bins).max().unwrap_or(0) as u64;
    let piles = nkj * tt * s * (2 * (2 + 2 * m.nr as u64 + 2 * nd + nq) + 6 + nd + 2 * nq) * 8;
    // The relaxation data of every bin and the stockpile rows and columns of the master.
    let relax = if time_expanded {
        nkj * s * (4 + 2 * nq + 2 * m.nr as u64 * tt) * 8 + nkj * tt * s * (3 + nd) * 160
    } else {
        0
    };
    graph
        + relax
        + chunk.min(m.n) as u64 * (k * 8 + s * 4)
        + n * s * 4
        + n * 32
        + report
        + pooled
        + piles
}

pub(crate) struct Prepared {
    pub m: Model,
    pub ev: Vec<f64>,
    pub tbar: Vec<f64>,
    pub eta: EtaBox,
    pub p: Problem,
    pub resolved_penalties: Vec<(String, f64, f64)>,
}

/// Validates the inputs, streams the realizations once (checks, expected values, and the
/// cash-flow box of eta), and resolves automatic penalties. `time_expanded` is false when no
/// time-expanded graph will be built (a fixed schedule is only evaluated). With `arc_lags`,
/// every arc is finish-to-start with its lag in whole periods.
pub(crate) fn prepare(
    source: &dyn ChunkedRealizationSource,
    scenario_probabilities: Option<&[f64]>,
    arcs: &[(u32, u32)],
    arc_lags: Option<&[u32]>,
    horizon: &Horizon,
    dests: &[DestinationRule],
    rows: &[TargetRow],
    stockpiles: &[StockpileSpec],
    period_cvar: Option<PeriodCvar>,
    stage: DestinationStage,
    domain_destinations: &BTreeMap<i32, Vec<String>>,
    settings: &StochasticSettings,
    time_expanded: bool,
    terms: &UnitTerms,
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
    m.piles = stockpile::compile(stockpiles, dests, &m.dest_attr, &names)?;
    if !m.piles.is_empty() {
        if stage == DestinationStage::FirstStage {
            return Err(invalid(
                "stockpiles take each realization's grades, so they need destination_stage \"recourse\" or \"both\"",
            ));
        }
        if m.floor.iter().any(Option::is_some) {
            return Err(invalid(
                "CVaR floors are not supported with stockpiles; use the CVaR weight",
            ));
        }
        if let Some(r) = m.smooth.iter().position(|&x| x) {
            return Err(invalid(format!(
                "smooth target row {:?} is not supported with stockpiles",
                m.row_names[r]
            )));
        }
    }
    if let Some(cost) = terms.cost {
        check_len(cost.len(), n, "unit costs")?;
        check_all_nonneg(cost, "unit cost")?;
        m.unit_cost = cost.to_vec();
    }
    if let Some(e) = terms.earliest {
        check_len(e.len(), n, "earliest periods")?;
    }
    m.mine_all = terms.mine_all;
    if !m.piles.is_empty() && (terms.cost.is_some() || terms.earliest.is_some() || terms.mine_all) {
        return Err(invalid(
            "unit costs, earliest periods, and forced extraction are not supported with stockpiles",
        ));
    }
    let chunk = settings.chunk_units;
    ensure_budget(
        estimate_bytes(&m, arcs.len(), settings, time_expanded),
        settings.max_memory_bytes,
        "the stochastic schedule",
    )?;
    let graph = PrecedenceGraph::from_arcs(n as u32, arcs.to_vec())?;
    let lay = m.layout();
    let k = lay.k();
    let nr = m.nr;
    let need_eta = time_expanded && m.cvar_rows;
    let any_default_edges = m.piles.iter().any(|p| p.default_edges);

    // Pass 1: validation, expected values, expected tonnes, and (when needed) the cash-flow box of eta.
    let mut ev = vec![0.0; n];
    let mut tbar = if time_expanded {
        vec![0.0; n]
    } else {
        Vec::new()
    };
    let mut vpos = NeumaierSum::new();
    let mut vneg = NeumaierSum::new();
    let mut dmax_ng_up = if need_eta { vec![0.0; nr] } else { Vec::new() };
    let mut dmax_ng_lo = if need_eta { vec![0.0; nr] } else { Vec::new() };
    let mut dmax_up = if need_eta {
        vec![0.0; nr * tt]
    } else {
        Vec::new()
    };
    let mut dmax_lo = if need_eta {
        vec![0.0; nr * tt]
    } else {
        Vec::new()
    };
    // Eligible grades and their weights, probability times tonnes, for default bin edges.
    let mut pooled: Vec<(Vec<f64>, Vec<f64>)> = vec![(Vec::new(), Vec::new()); m.piles.len()];
    {
        let mut coef = Vec::new();
        let mut dest = Vec::new();
        stream(source, chunk, &mut |view| {
            m.validate_chunk(&view, &names)?;
            m.chunk_mode(&view, ChunkMode::Schedule, &mut coef, &mut dest);
            let nu = view.num_units;
            let first = view.first_unit;
            if time_expanded {
                tbar[first..first + nu]
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(u, slot)| {
                        let mut acc = NeumaierSum::new();
                        for sc in 0..s {
                            acc.add(m.probs[sc] * view.tonnes(u, sc));
                        }
                        *slot = acc.total();
                    });
            }
            for u in 0..nu {
                if any_default_edges {
                    for (pk, p) in m.piles.iter().enumerate() {
                        if !p.default_edges {
                            continue;
                        }
                        for sc in 0..s {
                            if m.eligible(pk, &view, u, sc) {
                                pooled[pk].0.push(view.attributes[p.q][u * s + sc]);
                                pooled[pk].1.push(m.probs[sc] * view.tonnes(u, sc));
                            }
                        }
                    }
                }
                let rec = &coef[u * k..(u + 1) * k];
                ev[first + u] = rec[lay.ev()];
                if need_eta {
                    let v = &rec[lay.v()..lay.v() + s];
                    vpos.add(v.iter().fold(0.0f64, |a, &x| a.max(x)));
                    vneg.add(v.iter().fold(0.0f64, |a, &x| a.min(x)));
                    for r in 0..nr {
                        let gs = m.grade_slot[r];
                        let a_row = &rec[lay.a(r)..lay.a(r) + s];
                        if gs == NONE {
                            // Non-grade row: gu = gl = 0 for every period, hoist outside `t`.
                            let mut max_a = 0.0f64;
                            let mut min_a = 0.0f64;
                            for &av in a_row {
                                max_a = max_a.max(av);
                                min_a = min_a.min(av);
                            }
                            dmax_ng_up[r] += max_a;
                            dmax_ng_lo[r] += if m.smooth[r] { max_a } else { -min_a };
                        } else {
                            let b_row = &rec[lay.b_grade(gs)..lay.b_grade(gs) + s];
                            for t in 0..tt {
                                let q = r * tt + t;
                                let (gu, gl) = (m.gu[q], m.gl[q]);
                                let (mut up, mut lo) = (0.0f64, 0.0f64);
                                for sc in 0..s {
                                    let (a, b) = (a_row[sc], b_row[sc]);
                                    up = up.max(a - gu * b);
                                    lo = lo.max(gl * b - a);
                                }
                                dmax_up[q] += up;
                                dmax_lo[q] += lo;
                            }
                        }
                    }
                }
            }
            Ok(())
        })?;
    }
    for (p, (g, w)) in m.piles.iter_mut().zip(pooled) {
        if p.default_edges && !g.is_empty() {
            p.edges = bin_edges(&g, &w, p.num_bins, p.method)?.0;
        }
    }
    m.jmax = m.piles.iter().map(Pile::bins).max().unwrap_or(0);
    let resolved_penalties = resolve_penalties(&mut m, rows, &ev)?;
    let mut eta = EtaBox {
        lo: vec![0.0; tt],
        hi: vec![0.0; tt],
    };
    if need_eta {
        for r in 0..nr {
            if m.grade_slot[r] == NONE {
                dmax_up[r * tt..(r + 1) * tt].fill(dmax_ng_up[r]);
                dmax_lo[r * tt..(r + 1) * tt].fill(dmax_ng_lo[r]);
            }
        }
        let (vpos, vneg) = (vpos.total(), vneg.total());
        for t in 0..tt {
            let mut pen = 0.0;
            for r in 0..nr {
                let q = r * tt + t;
                pen += m.c_plus[r] * dmax_up[q] + m.c_minus[r] * (m.lc[q] + dmax_lo[q]);
            }
            eta.hi[t] = m.df[t] * vpos + 1.0;
            eta.lo[t] = m.df[t] * vneg - m.rf[t] * pen - 1.0;
        }
    }

    let mut p = Problem::new(
        graph,
        vec![0.0; n],
        m.df.clone(),
        Vec::new(),
        terms.earliest.map_or_else(|| vec![0; n], <[usize]>::to_vec),
        vec![0; n],
    )?;
    if let Some(lags) = arc_lags {
        p = p.with_lags(arcs, lags)?;
    }
    if m.mine_all
        && let Some(i) = p.earliest.iter().position(|&e| e >= tt)
    {
        return Err(invalid(format!(
            "unit {i} cannot be mined before the horizon ends, and every unit must be mined"
        )));
    }
    Ok(Prepared {
        m,
        ev,
        tbar,
        eta,
        p,
        resolved_penalties,
    })
}

/// The scenarios a run uses: a subset of the source, their probabilities, and their warnings.
struct Selection<'a> {
    subset: Option<ScenarioSubset<'a>>,
    probabilities: Option<Vec<f64>>,
    ids: Vec<usize>,
    warnings: Vec<(usize, String, String)>,
}

impl<'a> Selection<'a> {
    /// With `scenarios`, the probabilities (checked over every scenario) are renormalized on the
    /// subset and only the subset's warnings are kept.
    fn new(
        source: &'a dyn ChunkedRealizationSource,
        given: Option<&[f64]>,
        scenarios: Option<&[usize]>,
        warnings: &[(usize, String, String)],
    ) -> Result<Self> {
        let s = source.num_scenarios();
        if let Some((k, code, _)) = warnings.iter().find(|w| w.0 >= s) {
            return Err(invalid(format!(
                "scenario warning {code:?} names scenario {k}; there are {s} scenarios"
            )));
        }
        let Some(keep) = scenarios else {
            return Ok(Self {
                subset: None,
                probabilities: given.map(<[f64]>::to_vec),
                ids: (0..s).collect(),
                warnings: warnings.to_vec(),
            });
        };
        let subset = ScenarioSubset::new(source, keep.to_vec())?;
        let probabilities = match given {
            Some(p) => {
                let all = probabilities(Some(p), s)?;
                let sum: f64 = keep.iter().map(|&k| all[k]).sum();
                Some(keep.iter().map(|&k| all[k] / sum).collect())
            }
            None => None,
        };
        Ok(Self {
            subset: Some(subset),
            probabilities,
            ids: keep.to_vec(),
            warnings: warnings
                .iter()
                .filter(|w| keep.contains(&w.0))
                .cloned()
                .collect(),
        })
    }
}

/// The provenance echo of a run; `settings` is None for an evaluated schedule.
fn echo(
    m: &Model,
    num_scenarios: usize,
    ids: &[usize],
    num_arcs: usize,
    lagged: bool,
    horizon: &Horizon,
    rows: &[TargetRow],
    stockpiles: &[StockpileSpec],
    domain_destinations: &BTreeMap<i32, Vec<String>>,
    chunk_blocks: usize,
    max_memory_bytes: Option<u64>,
    settings: Option<&StochasticSettings>,
) -> Provenance {
    Provenance {
        num_units: m.n,
        num_scenarios,
        scenarios: ids.to_vec(),
        scenario_probabilities: m.probs.clone(),
        attribute_names: m.attribute_names.clone(),
        num_precedence_arcs: num_arcs,
        lagged_precedence: lagged,
        horizon: horizon.clone(),
        destinations: m.dests.clone(),
        target_rows: rows.to_vec(),
        stockpiles: stockpiles.to_vec(),
        period_cvar: m.cvar.clone(),
        destination_stage: m.stage,
        domain_destinations: domain_destinations.clone(),
        chunk_blocks,
        max_memory_bytes,
        bz_rel_tol: settings.map(|s| s.bz.rel_tol),
        bz_max_iters: settings.map(|s| s.bz.max_iters),
        alpha_points: settings.map(|s| s.alpha_points.clone()),
        exact_threshold_unit_periods: settings.map(|s| s.exact_threshold),
        node_limit: settings.map(|s| s.node_limit),
        perturbations: settings.map(|s| s.perturbations),
        seed: settings.map(|s| s.seed),
    }
}

/// Schedules the units against the realizations; see the crate documentation for the model.
///
/// `stockpiles` add grade-binned stockpiles as second-stage recourse on the scheduled first
/// stage (see `crate::stockpile`), and their relaxation enters the LP bound. `scenarios` runs on
/// a subset of the source's scenarios, in the given order, with `scenario_probabilities`
/// (over all scenarios) renormalized on it. `scenario_warnings` are the
/// `(scenario, code, message)` validation warnings of the input; the result keeps those of the
/// scenarios it used. Without `arc_lags`, arc `(i, j)` lets unit `i` be mined in the period of
/// `j` or later; with them, every arc is finish-to-start and unit `i` waits `1 + lag` periods
/// or more after `j`.
pub fn schedule_stochastic(
    source: &dyn ChunkedRealizationSource,
    scenario_probabilities: Option<&[f64]>,
    arcs: &[(u32, u32)],
    arc_lags: Option<&[u32]>,
    horizon: &Horizon,
    dests: &[DestinationRule],
    rows: &[TargetRow],
    stockpiles: &[StockpileSpec],
    period_cvar: Option<PeriodCvar>,
    stage: DestinationStage,
    domain_destinations: &BTreeMap<i32, Vec<String>>,
    scenarios: Option<&[usize]>,
    scenario_warnings: &[(usize, String, String)],
    settings: &StochasticSettings,
) -> Result<StochasticSchedule> {
    schedule_with(
        source,
        scenario_probabilities,
        arcs,
        arc_lags,
        horizon,
        dests,
        rows,
        stockpiles,
        period_cvar,
        stage,
        domain_destinations,
        scenarios,
        scenario_warnings,
        settings,
        &UnitTerms::default(),
    )
}

/// Per-unit terms that the transition study sets and `schedule_stochastic` does not expose.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct UnitTerms<'a> {
    /// Undiscounted cost of each unit, charged in the period it is mined whatever its
    /// destination.
    pub cost: Option<&'a [f64]>,
    /// First period each unit may be mined in.
    pub earliest: Option<&'a [usize]>,
    /// Every unit must be mined within the horizon.
    pub mine_all: bool,
}

/// `schedule_stochastic` with per-unit costs, earliest periods, and forced extraction.
pub(crate) fn schedule_with(
    source: &dyn ChunkedRealizationSource,
    scenario_probabilities: Option<&[f64]>,
    arcs: &[(u32, u32)],
    arc_lags: Option<&[u32]>,
    horizon: &Horizon,
    dests: &[DestinationRule],
    rows: &[TargetRow],
    stockpiles: &[StockpileSpec],
    period_cvar: Option<PeriodCvar>,
    stage: DestinationStage,
    domain_destinations: &BTreeMap<i32, Vec<String>>,
    scenarios: Option<&[usize]>,
    scenario_warnings: &[(usize, String, String)],
    settings: &StochasticSettings,
    terms: &UnitTerms,
) -> Result<StochasticSchedule> {
    let num_scenarios = source.num_scenarios();
    let sel = Selection::new(source, scenario_probabilities, scenarios, scenario_warnings)?;
    let source: &dyn ChunkedRealizationSource = match &sel.subset {
        Some(sub) => sub,
        None => source,
    };
    probe::phase("prepare");
    let clock = Instant::now();
    let Prepared {
        m,
        ev,
        tbar,
        mut eta,
        mut p,
        resolved_penalties,
    } = prepare(
        source,
        sel.probabilities.as_deref(),
        arcs,
        arc_lags,
        horizon,
        dests,
        rows,
        stockpiles,
        period_cvar,
        stage,
        domain_destinations,
        settings,
        true,
        terms,
    )?;
    let provenance = echo(
        &m,
        num_scenarios,
        &sel.ids,
        arcs.len(),
        arc_lags.is_some(),
        horizon,
        rows,
        stockpiles,
        domain_destinations,
        settings.chunk_units,
        settings.max_memory_bytes,
        Some(settings),
    );
    let (n, tt) = (m.n, m.tt);
    let chunk = settings.chunk_units;
    let rel = if m.piles.is_empty() {
        None
    } else {
        let rel = stockpile::relaxation(&m, source, chunk)?;
        stockpile::widen_eta(&m, &rel, &mut eta.lo, &mut eta.hi);
        Some(rel)
    };
    let mut cache =
        CompactCache::try_build(&m, source, chunk, settings.max_memory_bytes, rel.is_some())?;
    probe::emit("prepare", &[("seconds", clock.elapsed().as_secs_f64())]);
    let te = TimeExpandedGraph::build(&p)?;
    let clock = Instant::now();
    let bz = bz::solve(
        &m,
        source,
        chunk,
        &te,
        &ev,
        &eta,
        &settings.bz,
        settings.max_memory_bytes,
        rel.as_ref(),
        cache.as_ref(),
    )?;
    if let Some(c) = cache.as_mut() {
        c.drop_piles();
    }
    drop(rel);
    drop(te);
    probe::emit("bz", &[("seconds", clock.elapsed().as_secs_f64())]);
    probe::phase("toposort_rounding");
    let clock = Instant::now();
    let mut y = bz.y_lp.clone();
    if m.mine_all {
        // The master holds these at 1; remove the simplex round-off before rounding.
        for i in 0..n {
            y[i * tt + tt - 1] = 1.0;
        }
    }
    clean_fractions(&p, &mut y);

    // TopoSort rounding against the exact objective: per-unit thresholds, and the units in
    // order of LP expected extraction time filled into the LP's expected period tonnage.
    // Cone orders dig what pays most, in expected value, per share of the LP's tonnage.
    let lp_tonnage = period_tonnage(&y, tt, &tbar);
    let mut cum_lp_tonnage = lp_tonnage.clone();
    for t in 1..tt {
        cum_lp_tonnage[t] += cum_lp_tonnage[t - 1];
    }
    p.value = ev;
    p.rows = vec![SideRow {
        name: "lp_tonnage".into(),
        upper: lp_tonnage,
        lower: vec![0.0; tt],
        q: tbar.clone(),
    }];
    let lp_time = expected_extraction_time(&y, tt);
    let (mut orders, noisy) = cone_orders(&p, &y, &lp_time, settings.perturbations, settings.seed);
    let mut time_order = reverse_topological(&p, &lp_time);
    time_order.reverse();
    orders.push(time_order);
    let fills = |orders: &[Vec<u32>], beta: f64| -> Vec<Vec<i32>> {
        orders
            .par_iter()
            .map(|order| fill_expected_tonnage(&p, &y, tt, &tbar, &cum_lp_tonnage, order, beta))
            .filter(|fill| p.precedence_feasible(fill))
            .collect()
    };
    // Batch all alpha_points candidates into ONE streaming/cached `aggregate` pass.
    let mut all_cands: Vec<(f64, Vec<i32>)> = Vec::new();
    let mut last = None;
    for &beta in &settings.alpha_points {
        all_cands.push((beta, threshold_round(&p, &y, beta)));
        // The sets mined at the thresholds are nested: the same count is the same set.
        let mined = (0..n).filter(|&i| y[i * tt + tt - 1] >= beta).count();
        if last.replace(mined) != Some(mined) {
            for fill in fills(&orders, beta) {
                all_cands.push((beta, fill));
            }
        }
    }
    let agg_bytes = (m.layout().m() * tt * 8).max(1) as u64;
    let batch_cap = match settings.max_memory_bytes {
        Some(limit) => ((limit / 4) / agg_bytes).max(1) as usize,
        None => all_cands.len().max(1),
    };
    let mut best: Option<(State, f64)> = None;
    let mut offset = 0usize;
    while offset < all_cands.len() {
        let end = (offset + batch_cap).min(all_cands.len());
        let batch = &mut all_cands[offset..end];
        let refs: Vec<&[i32]> = batch.iter().map(|(_, p)| p.as_slice()).collect();
        let aggs = aggregate(&m, source, chunk, &refs, cache.as_ref())?;
        let evaluated: Vec<(State, f64)> = batch
            .par_iter_mut()
            .zip(aggs.into_par_iter())
            .map(|((beta, period), agg)| (State::new(&m, std::mem::take(period), agg), *beta))
            .collect();
        for (st, beta) in evaluated {
            if best
                .as_ref()
                .is_none_or(|(b, _)| better(b.score(), st.score()))
            {
                best = Some((st, beta));
            }
        }
        offset = end;
    }
    let (mut state, beta) = best.expect("alpha_points is not empty");
    probe::emit(
        "toposort_rounding",
        &[("seconds", clock.elapsed().as_secs_f64())],
    );
    probe::phase("improve");
    let clock = Instant::now();

    let mut method = "heuristic".to_string();
    let mut mip_status = None;
    if n * tt <= settings.exact_threshold
        && let Some(out) = exact::solve(
            &m,
            source,
            chunk,
            &p,
            &eta,
            &state.period,
            &state.agg,
            &state.per,
            settings.node_limit,
            settings.seed,
        )?
    {
        if out.status == MipStatus::Infeasible && state.score().0 == 0.0 {
            return Err(SchedulingError::SolverError(
                "branch-and-bound reports no schedule although rounding found one".into(),
            ));
        }
        if let Some(cand) = out.period
            && p.precedence_feasible(&cand)
        {
            let agg = aggregate(&m, source, chunk, &[&cand], cache.as_ref())?.remove(0);
            let cand = State::new(&m, cand, agg);
            if better(state.score(), cand.score()) {
                state = cand;
            }
        }
        // `exact::solve` optimizes the stockpile-free first stage; when stockpiles are
        // enabled, keep it as a warm-start candidate without claiming MIP optimality.
        if m.piles.is_empty() {
            mip_status = Some(out.status.as_str().to_string());
            method = if out.status == MipStatus::Optimal {
                "exact"
            } else {
                "exact_node_limit"
            }
            .into();
        }
    }
    if method != "exact" {
        let kicks = fills(&noisy, beta);
        state = improve(&m, source, chunk, &p, state, &kicks, cache.as_ref())?;
    }
    drop(cache);
    probe::emit("improve", &[("seconds", clock.elapsed().as_secs_f64())]);
    probe::phase("report");
    if !p.precedence_feasible(&state.period) {
        return Err(SchedulingError::SolverError(
            "the integer schedule breaks precedence".into(),
        ));
    }
    if m.mine_all && state.period.contains(&UNMINED) {
        return Err(SchedulingError::SolverError(
            "the integer schedule leaves a unit unmined that must be mined".into(),
        ));
    }

    let (out, per) = report(
        &m,
        source,
        chunk,
        horizon,
        state.period,
        resolved_penalties,
        provenance,
    )?;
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
        scenario_ids: sel.ids,
        scenario_warnings: sel.warnings,
        ..out
    })
}

/// Replays a fixed first stage on the realizations: `period` holds the zero-based period of
/// each unit, -1 when unmined. The second stage (routing, deviations, period CVaR) is the one
/// `schedule_stochastic` evaluates, with penalties resolved from the same inputs, so the
/// schedule of a `StochasticSchedule` reproduces its cash flows. Precedence is not checked.
/// The LP fields are NaN or 0, `y_lp` holds the 0/1 cumulative extraction of `period`,
/// `method` is `"fixed"`, and a period CVaR below its floor is a `cvar_floor` warning.
/// `stockpiles` solve the per-realization stockpile recourse of `schedule_stochastic` on `period`.
pub fn evaluate_fixed_schedule(
    source: &dyn ChunkedRealizationSource,
    scenario_probabilities: Option<&[f64]>,
    horizon: &Horizon,
    dests: &[DestinationRule],
    rows: &[TargetRow],
    stockpiles: &[StockpileSpec],
    period_cvar: Option<PeriodCvar>,
    stage: DestinationStage,
    domain_destinations: &BTreeMap<i32, Vec<String>>,
    period: &[i32],
    chunk_units: usize,
    max_memory_bytes: Option<u64>,
) -> Result<StochasticSchedule> {
    let n = source.num_units();
    check_len(period.len(), n, "period")?;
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
    let need_default_edges = stockpiles.iter().any(|s| s.bin_edges.is_none());
    let (m_floor, mut out, per) = if !need_default_edges {
        // Single-pass fused validate + report + resolve_penalties: 0-ULP bit-identical to 2-pass!
        check_settings(&settings)?;
        let s = source.num_scenarios();
        if n == 0 {
            return Err(invalid("num_units must be at least 1"));
        }
        if s == 0 {
            return Err(invalid("num_scenarios must be at least 1"));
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
        m.piles = stockpile::compile(stockpiles, dests, &m.dest_attr, &names)?;
        if !m.piles.is_empty() {
            if stage == DestinationStage::FirstStage {
                return Err(invalid(
                    "stockpiles take each realization's grades, so they need destination_stage \"recourse\" or \"both\"",
                ));
            }
            if m.floor.iter().any(Option::is_some) {
                return Err(invalid(
                    "CVaR floors are not supported with stockpiles; use the CVaR weight",
                ));
            }
            if let Some(r) = m.smooth.iter().position(|&x| x) {
                return Err(invalid(format!(
                    "smooth target row {:?} is not supported with stockpiles",
                    m.row_names[r]
                )));
            }
        }
        m.jmax = m.piles.iter().map(Pile::bins).max().unwrap_or(0);
        ensure_budget(
            estimate_bytes(&m, 0, &settings, false),
            max_memory_bytes,
            "the stochastic schedule",
        )?;
        let provenance = echo(
            &m,
            m.s,
            &(0..m.s).collect::<Vec<_>>(),
            0,
            false,
            horizon,
            rows,
            stockpiles,
            domain_destinations,
            chunk_units,
            max_memory_bytes,
            None,
        );
        let (out, per) = report_inner(
            &mut m,
            source,
            chunk_units,
            horizon,
            period.to_vec(),
            None,
            Some((&names, rows)),
            provenance,
        )?;
        (m.floor, out, per)
    } else {
        let Prepared {
            mut m,
            resolved_penalties,
            ..
        } = prepare(
            source,
            scenario_probabilities,
            &[],
            None,
            horizon,
            dests,
            rows,
            stockpiles,
            period_cvar,
            stage,
            domain_destinations,
            &settings,
            false,
            &UnitTerms::default(),
        )?;
        let provenance = echo(
            &m,
            m.s,
            &(0..m.s).collect::<Vec<_>>(),
            0,
            false,
            horizon,
            rows,
            stockpiles,
            domain_destinations,
            chunk_units,
            max_memory_bytes,
            None,
        );
        let (out, per) = report_inner(
            &mut m,
            source,
            chunk_units,
            horizon,
            period.to_vec(),
            Some(resolved_penalties),
            None,
            provenance,
        )?;
        (m.floor, out, per)
    };
    for (t, e) in per.iter().enumerate() {
        if e.violation > 0.0 {
            out.warnings.push((
                t as i64,
                "cvar_floor".to_string(),
                format!(
                    "the period CVaR {} is below its floor {}",
                    e.cvar,
                    m_floor[t].unwrap_or(0.0)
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
    provenance: Provenance,
) -> Result<(StochasticSchedule, Vec<PeriodEval>)> {
    // Pass `&Model` without mutating penalties (already resolved).
    report_readonly(
        m,
        source,
        chunk,
        horizon,
        period,
        resolved_penalties,
        provenance,
    )
}

fn report_readonly(
    m: &Model,
    source: &dyn ChunkedRealizationSource,
    chunk: usize,
    horizon: &Horizon,
    period: Vec<i32>,
    resolved_penalties: Vec<(String, f64, f64)>,
    provenance: Provenance,
) -> Result<(StochasticSchedule, Vec<PeriodEval>)> {
    let acc = report_stream(m, source, chunk, &period, None)?;
    report_finish(m, horizon, period, resolved_penalties, provenance, acc)
}

fn report_inner(
    m: &mut Model,
    source: &dyn ChunkedRealizationSource,
    chunk: usize,
    horizon: &Horizon,
    period: Vec<i32>,
    resolved_penalties: Option<Vec<(String, f64, f64)>>,
    validate_and_resolve: Option<(&[String], &[TargetRow])>,
    provenance: Provenance,
) -> Result<(StochasticSchedule, Vec<PeriodEval>)> {
    let validate_names = validate_and_resolve.map(|(names, _)| names);
    let acc = report_stream(m, source, chunk, &period, validate_names)?;
    let resolved = match (resolved_penalties, validate_and_resolve) {
        (Some(rp), _) => rp,
        (None, Some((_, rows))) => resolve_penalties(m, rows, &acc.expected_value)?,
        (None, None) => unreachable!("penalties must be resolved"),
    };
    report_finish(m, horizon, period, resolved, provenance, acc)
}

struct ReportAccum {
    agg: Agg,
    destination: Vec<i32>,
    expected_value: Vec<f64>,
    recourse_value: Vec<f64>,
    first_stage_value: Vec<Option<f64>>,
    mined_tonnes: Vec<f64>,
    destination_tonnes: Vec<f64>,
    destination_metal: Vec<f64>,
    vri: f64,
    sums: BinSums,
}

/// Scenario-parallel report accumulation preserving exact ascending `0..N` unit summation
/// order per scenario (including smooth rows) for 0-ULP bit-for-bit determinism.
fn report_stream(
    m: &Model,
    source: &dyn ChunkedRealizationSource,
    chunk: usize,
    period: &[i32],
    validate_names: Option<&[String]>,
) -> Result<ReportAccum> {
    let (n, s, tt, nr, ng, nd) = (m.n, m.s, m.tt, m.nr, m.ng, m.dests.len());
    let lay = m.layout();
    let k = lay.k();
    let piles = !m.piles.is_empty();

    let mut destination = vec![-1i32; n * s];
    let mut expected_value = vec![0.0; n];
    let mut recourse_value = vec![0.0; n];
    let mut first_stage_value = vec![None; n];
    let mut vri = NeumaierSum::new();

    // Scenario-major accumulators: each scenario `sc` owns disjoint contiguous memory and
    // accumulates units in exact ascending `0..N` order.
    let mut agg_v_s = vec![0.0; s * tt];
    let mut agg_a_s = vec![0.0; s * tt * nr];
    let mut agg_b_s = vec![0.0; s * tt * ng];
    let mut mined_s = vec![0.0; s * tt];
    let mut dest_t_s = vec![0.0; s * nd * tt];
    let mut dest_m_s = vec![0.0; s * nd * tt];
    let mut sums = BinSums::new(m);

    let mut coef = Vec::new();
    let mut dest = Vec::new();
    let mut mined_units: Vec<(usize, usize)> = Vec::new();
    let tr = tt * nr;
    let tg = tt * ng;
    let dt = nd * tt;

    stream(source, chunk, &mut |view| {
        if let Some(names) = validate_names {
            m.validate_chunk(&view, names)?;
        }
        m.chunk_mode(&view, ChunkMode::Report, &mut coef, &mut dest);
        let first = view.first_unit;
        let nu = view.num_units;
        mined_units.clear();
        for u in 0..nu {
            let i = first + u;
            let rec = &coef[u * k..(u + 1) * k];
            expected_value[i] = rec[lay.ev()];
            recourse_value[i] = rec[lay.ev() + 1];
            let fs = rec[lay.ev() + 2];
            first_stage_value[i] = (!fs.is_nan()).then_some(fs);
            let pi = period[i];
            if pi >= 0 {
                let t = pi as usize;
                mined_units.push((u, t));
                if m.stage == DestinationStage::Both {
                    vri.add(m.df[t] * (rec[lay.ev() + 1] - fs));
                }
            }
        }
        if mined_units.is_empty() {
            return Ok(());
        }
        // Copy destinations of mined units in parallel over units.
        let dest_slice = &mut destination[first * s..(first + nu) * s];
        let dest_ref = dest.as_slice();
        dest_slice
            .par_chunks_exact_mut(s)
            .enumerate()
            .for_each(|(u, out_d)| {
                if period[first + u] >= 0 {
                    let src_d = &dest_ref[u * s..(u + 1) * s];
                    for (dst_slot, &d) in out_d.iter_mut().zip(src_d) {
                        *dst_slot = d as i32;
                    }
                }
            });

        // Accumulate per-scenario totals in parallel across `sc in 0..s`.
        let coef_ref = coef.as_slice();
        let mined_ref = mined_units.as_slice();
        let mut bin_handles = sums.scenario_handles();
        let routed = view.routed;

        let sc_v = agg_v_s.par_chunks_exact_mut(tt);
        let sc_mined = mined_s.par_chunks_exact_mut(tt);
        let sc_dt = dest_t_s.par_chunks_exact_mut(dt);
        let sc_dm = dest_m_s.par_chunks_exact_mut(dt);

        if tr == 0 {
            sc_v.zip(sc_mined)
                .zip(sc_dt)
                .zip(sc_dm)
                .zip(bin_handles.par_iter_mut())
                .enumerate()
                .for_each(|(sc, ((((v_sc, m_sc), dt_sc), dm_sc), bin_sc))| {
                    for &(u, t) in mined_ref {
                        let rec = &coef_ref[u * k..];
                        v_sc[t] += rec[lay.v() + sc];
                        let ton = rec[lay.ton() + sc];
                        m_sc[t] += ton;
                        if let Some(r) = &routed {
                            for d in 0..nd {
                                let (t_d, met_d) = m.routed_to(r, u, sc, d);
                                dt_sc[d * tt + t] += t_d;
                                dm_sc[d * tt + t] += met_d;
                            }
                        } else {
                            let d = dest_ref[u * s + sc] as usize;
                            dt_sc[d * tt + t] += ton;
                            dm_sc[d * tt + t] += rec[lay.met() + sc];
                            if piles && let Some((pk, j)) = m.bin(&view, u, sc) {
                                bin_sc.add(m, &view, u, (pk, j, t, sc), rec, d);
                            }
                        }
                    }
                });
        } else if tg == 0 {
            let sc_a = agg_a_s.par_chunks_exact_mut(tr);
            sc_v.zip(sc_a)
                .zip(sc_mined)
                .zip(sc_dt)
                .zip(sc_dm)
                .zip(bin_handles.par_iter_mut())
                .enumerate()
                .for_each(|(sc, (((((v_sc, a_sc), m_sc), dt_sc), dm_sc), bin_sc))| {
                    for &(u, t) in mined_ref {
                        let rec = &coef_ref[u * k..];
                        v_sc[t] += rec[lay.v() + sc];
                        for r in 0..nr {
                            let av = rec[lay.a(r) + sc];
                            a_sc[t * nr + r] += av;
                            if m.smooth[r] && t + 1 < tt {
                                a_sc[(t + 1) * nr + r] -= av;
                            }
                        }
                        let ton = rec[lay.ton() + sc];
                        m_sc[t] += ton;
                        if let Some(r) = &routed {
                            for d in 0..nd {
                                let (t_d, met_d) = m.routed_to(r, u, sc, d);
                                dt_sc[d * tt + t] += t_d;
                                dm_sc[d * tt + t] += met_d;
                            }
                        } else {
                            let d = dest_ref[u * s + sc] as usize;
                            dt_sc[d * tt + t] += ton;
                            dm_sc[d * tt + t] += rec[lay.met() + sc];
                            if piles && let Some((pk, j)) = m.bin(&view, u, sc) {
                                bin_sc.add(m, &view, u, (pk, j, t, sc), rec, d);
                            }
                        }
                    }
                });
        } else {
            let sc_a = agg_a_s.par_chunks_exact_mut(tr);
            let sc_b = agg_b_s.par_chunks_exact_mut(tg);
            sc_v.zip(sc_a)
                .zip(sc_b)
                .zip(sc_mined)
                .zip(sc_dt)
                .zip(sc_dm)
                .zip(bin_handles.par_iter_mut())
                .enumerate()
                .for_each(
                    |(sc, ((((((v_sc, a_sc), b_sc), m_sc), dt_sc), dm_sc), bin_sc))| {
                        for &(u, t) in mined_ref {
                            let rec = &coef_ref[u * k..];
                            v_sc[t] += rec[lay.v() + sc];
                            for r in 0..nr {
                                let av = rec[lay.a(r) + sc];
                                a_sc[t * nr + r] += av;
                                if m.smooth[r] && t + 1 < tt {
                                    a_sc[(t + 1) * nr + r] -= av;
                                }
                            }
                            for g in 0..ng {
                                b_sc[t * ng + g] += rec[lay.b_grade(g) + sc];
                            }
                            let ton = rec[lay.ton() + sc];
                            m_sc[t] += ton;
                            if let Some(r) = &routed {
                                for d in 0..nd {
                                    let (t_d, met_d) = m.routed_to(r, u, sc, d);
                                    dt_sc[d * tt + t] += t_d;
                                    dm_sc[d * tt + t] += met_d;
                                }
                            } else {
                                let d = dest_ref[u * s + sc] as usize;
                                dt_sc[d * tt + t] += ton;
                                dm_sc[d * tt + t] += rec[lay.met() + sc];
                                if piles && let Some((pk, j)) = m.bin(&view, u, sc) {
                                    bin_sc.add(m, &view, u, (pk, j, t, sc), rec, d);
                                }
                            }
                        }
                    },
                );
        }
        Ok(())
    })?;

    // Transpose scenario-major accumulators into output block/period layouts.
    let mut agg = Agg::new(m);
    let mut mined_tonnes = vec![0.0; tt * s];
    let mut destination_tonnes = vec![0.0; nd * tt * s];
    let mut destination_metal = vec![0.0; nd * tt * s];
    for t in 0..tt {
        for sc in 0..s {
            agg.v[t * s + sc] = agg_v_s[sc * tt + t];
            mined_tonnes[t * s + sc] = mined_s[sc * tt + t];
            for r in 0..nr {
                agg.a[(t * nr + r) * s + sc] = agg_a_s[sc * tr + t * nr + r];
            }
            for g in 0..ng {
                agg.b[(t * ng + g) * s + sc] = agg_b_s[sc * tg + t * ng + g];
            }
            for d in 0..nd {
                destination_tonnes[(d * tt + t) * s + sc] = dest_t_s[sc * dt + d * tt + t];
                destination_metal[(d * tt + t) * s + sc] = dest_m_s[sc * dt + d * tt + t];
            }
        }
    }

    Ok(ReportAccum {
        agg,
        destination,
        expected_value,
        recourse_value,
        first_stage_value,
        mined_tonnes,
        destination_tonnes,
        destination_metal,
        vri: vri.total(),
        sums,
    })
}

fn report_finish(
    m: &Model,
    horizon: &Horizon,
    period: Vec<i32>,
    resolved_penalties: Vec<(String, f64, f64)>,
    provenance: Provenance,
    acc: ReportAccum,
) -> Result<(StochasticSchedule, Vec<PeriodEval>)> {
    let (n, s, tt, nr, ng, nd) = (m.n, m.s, m.tt, m.nr, m.ng, m.dests.len());
    let piles = !m.piles.is_empty();
    let ReportAccum {
        agg,
        destination,
        expected_value,
        recourse_value,
        first_stage_value,
        mined_tonnes,
        mut destination_tonnes,
        mut destination_metal,
        vri,
        sums,
    } = acc;

    let mut period_cash_flow = vec![0.0; tt * s];
    let mut per: Vec<PeriodEval> = period_cash_flow
        .par_chunks_exact_mut(s)
        .enumerate()
        .map_init(
            || EvalScratch::new(s),
            |scratch, (t, cf_t)| {
                let (v, a, b) = agg.period(m, t);
                m.period_eval_into(t, v, a, b, cf_t, &mut scratch.pen, &mut scratch.cvar_order)
            },
        )
        .collect();

    let mut row_a = vec![0.0; nr * tt * s];
    let mut row_b = vec![0.0; nr * tt * s];
    let mut surplus = vec![0.0; nr * tt * s];
    let mut shortfall = vec![0.0; nr * tt * s];
    for r in 0..nr {
        let gs = m.grade_slot[r];
        for t in 0..tt {
            for sc in 0..s {
                let j = (r * tt + t) * s + sc;
                let g = (t * nr + r) * s + sc;
                let av = agg.a[g];
                let bv = if gs != NONE {
                    agg.b[(t * ng + gs) * s + sc]
                } else {
                    0.0
                };
                row_a[j] = av;
                row_b[j] = bv;
                let (up, lo) = m.deviation(r, t, av, bv);
                surplus[j] = up;
                shortfall[j] = lo;
                // The aggregate of a smooth row is the change; report the period quantity.
                if m.smooth[r] && t > 0 {
                    row_a[j] += row_a[j - s];
                }
            }
        }
    }
    let (nk, jj, nd_, nq) = (m.piles.len(), m.jmax, nd, m.nq);
    let mut fraction = vec![0.0; nk * jj * tt * s];
    let mut inflow = vec![0.0; nk * jj * tt * s];
    let mut closing = vec![0.0; nk * jj * tt * s];
    let mut reclaim = vec![0.0; nk * jj * nd_ * tt * s];
    let mut inflow_mass = vec![0.0; nk * jj * nq * tt * s];
    let mut closing_mass = vec![0.0; nk * jj * nq * tt * s];
    let mut v_true = vec![0.0; s];
    let mut delta_v_bound = vec![0.0; s];
    if piles {
        // Each scenario's LP depends on that scenario alone, so the thread count does not matter.
        let plans = (0..s)
            .into_par_iter()
            .map(|sc| plan_scenario(m, &sums, &agg, sc))
            .collect::<Result<Vec<_>>>()?;
        let scatter = |dst: &mut [f64], src: &[f64], sc: usize| {
            for (i, &v) in src.iter().enumerate() {
                dst[i * s + sc] = v;
            }
        };
        let scatter_add = |dst: &mut [f64], src: &[f64], sc: usize| {
            for (i, &v) in src.iter().enumerate() {
                dst[i * s + sc] += v;
            }
        };
        for (sc, pl) in plans.iter().enumerate() {
            scatter(&mut fraction, &pl.theta, sc);
            scatter(&mut inflow, &pl.inflow, sc);
            scatter(&mut closing, &pl.closing, sc);
            scatter(&mut reclaim, &pl.reclaim, sc);
            scatter(&mut inflow_mass, &pl.inflow_mass, sc);
            scatter(&mut closing_mass, &pl.closing_mass, sc);
            scatter_add(&mut destination_tonnes, &pl.dest_tonnes, sc);
            scatter_add(&mut destination_metal, &pl.dest_metal, sc);
            scatter(&mut row_a, &pl.row_a, sc);
            scatter(&mut row_b, &pl.row_b, sc);
            scatter(&mut surplus, &pl.surplus, sc);
            scatter(&mut shortfall, &pl.shortfall, sc);
            v_true[sc] = pl.cash_true.iter().sum();
            delta_v_bound[sc] = pl.delta.iter().sum();
        }
        for (t, e) in per.iter_mut().enumerate() {
            let value: Vec<f64> = plans.iter().map(|pl| pl.value_bin[t]).collect();
            let penalty: Vec<f64> = plans.iter().map(|pl| pl.penalty_bin[t]).collect();
            *e = m.period_terms(
                t,
                &value,
                &penalty,
                &mut period_cash_flow[t * s..(t + 1) * s],
            );
        }
    }
    let v_bin: Vec<f64> = (0..s)
        .map(|sc| (0..tt).map(|t| period_cash_flow[t * s + sc]).sum())
        .collect();
    if !piles {
        v_true.clone_from(&v_bin);
    }
    let (_, objective) = total(&per);
    let mut obj_sums = [NeumaierSum::new(), NeumaierSum::new(), NeumaierSum::new()];
    for e in &per {
        obj_sums[0].add(e.expected_value);
        obj_sums[1].add(e.expected_penalty);
        if m.cvar.is_some() {
            obj_sums[2].add(m.lambda * e.cvar);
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
        expected_npv: obj_sums[0].total(),
        expected_deviation_penalty: obj_sums[1].total(),
        cvar_term: obj_sums[2].total(),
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
        value_of_recourse_information: (m.stage == DestinationStage::Both).then_some(vri),
        resolved_penalties,
        warnings,
        method: "fixed".to_string(),
        mip_status: None,
        toposort_threshold: None,
        seed: 0,
        attribute_names: m.attribute_names.clone(),
        stockpile_names: m.piles.iter().map(|p| p.name.clone()).collect(),
        bin_edges: m.piles.iter().map(|p| p.edges.clone()).collect(),
        max_bins: jj,
        stockpile_fraction: fraction,
        bin_inflow_tonnes: inflow,
        bin_closing_tonnes: closing,
        bin_reclaim_tonnes: reclaim,
        bin_inflow_metal: inflow_mass,
        bin_closing_metal: closing_mass,
        v_bin,
        v_true,
        delta_v_bound,
        scenario_ids: (0..s).collect(),
        scenario_warnings: Vec::new(),
        provenance,
    };
    Ok((out, per))
}

/// Expected tonnes the LP mines in each period.
fn period_tonnage(y: &[f64], tt: usize, tbar: &[f64]) -> Vec<f64> {
    let mut cum = vec![0.0; tt];
    for (y, tonnes) in y.chunks_exact(tt).zip(tbar) {
        for t in 0..tt {
            cum[t] += tonnes * y[t];
        }
    }
    for t in (1..tt).rev() {
        cum[t] -= cum[t - 1];
    }
    cum
}

/// Mines the units with `y_{i,T-1} >= beta` in `order`, each in the period where the midpoint
/// of its expected tonnes falls on the LP's cumulative expected tonnage `cum`, scaled to the
/// units mined, while respecting earliest periods and lagged predecessors.
fn fill_expected_tonnage(
    p: &Problem,
    y: &[f64],
    tt: usize,
    tbar: &[f64],
    cum: &[f64],
    order: &[u32],
    beta: f64,
) -> Vec<i32> {
    let n = tbar.len();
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
        let mut min_t = p.earliest[i];
        let mut feasible = true;
        for (j, off) in p.lagged_predecessors(i) {
            let pj = period[j];
            if pj < 0 {
                feasible = false;
                break;
            }
            min_t = min_t.max(pj as usize + off);
        }
        if !feasible || min_t >= tt {
            continue;
        }
        let mid = acc + 0.5 * tbar[i];
        while t + 1 < tt && mid > cum[t] * scale {
            t += 1;
        }
        period[i] = t.max(min_t) as i32;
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
                false,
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
                false,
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
                false,
            )
            .unwrap(),
        ]
    }

    /// Each case with a partition merged whenever it can be, and with the default rule.
    fn merge_rules<C: Clone>(case: C) -> [(C, usize); 2] {
        [
            (case.clone(), 0),
            (case, BzSettings::default().consolidate_above),
        ]
    }

    fn run_sched(
        src: &dyn ChunkedRealizationSource,
        arcs: &[(u32, u32)],
        lags: Option<&[u32]>,
        horizon: &Horizon,
        rows: &[TargetRow],
        piles: &[StockpileSpec],
        cvar: Option<PeriodCvar>,
        stage: DestinationStage,
        settings: &StochasticSettings,
    ) -> Result<StochasticSchedule> {
        schedule_stochastic(
            src,
            None,
            arcs,
            lags,
            horizon,
            &dests(),
            rows,
            piles,
            cvar,
            stage,
            &BTreeMap::new(),
            None,
            &[],
            settings,
        )
    }

    /// Checks that BZ decomposition matches the extensive-form LP, returning `(bz_out, tol, lp_obj)`.
    fn check_bz_vs_extensive(
        src: &dyn ChunkedRealizationSource,
        arcs: &[(u32, u32)],
        lags: Option<&[u32]>,
        horizon: &Horizon,
        rows: &[TargetRow],
        piles: &[StockpileSpec],
        cvar: Option<PeriodCvar>,
        settings: &StochasticSettings,
    ) -> (bz::BzOut, f64, f64, Prepared, Option<stockpile::Relaxation>) {
        let mut prep = prepare(
            src,
            None,
            arcs,
            lags,
            horizon,
            &dests(),
            rows,
            piles,
            cvar.clone(),
            DestinationStage::Recourse,
            &BTreeMap::new(),
            settings,
            true,
            &UnitTerms::default(),
        )
        .unwrap();
        let rel = if piles.is_empty() {
            None
        } else {
            let rel = stockpile::relaxation(&prep.m, src, 3).unwrap();
            assert!(rel.tonnes.iter().sum::<f64>() > 0.0);
            stockpile::widen_eta(&prep.m, &rel, &mut prep.eta.lo, &mut prep.eta.hi);
            Some(rel)
        };
        let te = TimeExpandedGraph::build(&prep.p).unwrap();
        let out = bz::solve(
            &prep.m,
            src,
            3,
            &te,
            &prep.ev,
            &prep.eta,
            &settings.bz,
            None,
            rel.as_ref(),
            None,
        )
        .unwrap();
        let lp = exact::build(&prep.m, src, 3, &prep.p, &prep.eta, rel.as_ref()).unwrap();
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
        (out, tol, sol.objective, prep, rel)
    }

    #[test]
    fn decomposition_bound_matches_the_extensive_lp() {
        let tt = 3;
        let c = case(11, 4, 5);
        let src =
            DenseRealizations::new(c.n, c.s, &c.tonnes, vec![("cu".into(), &c.cu)], None).unwrap();
        let horizon = Horizon::new(vec![1.0; tt], 0.1, Some(0.2), None).unwrap();
        let rows = rows(tt);
        for (cvar, consolidate_above) in [
            None,
            Some(PeriodCvar::new(0.4, 0.3, None).unwrap()),
            Some(PeriodCvar::new(0.25, 0.0, Some(vec![Some(-500.0); tt])).unwrap()),
        ]
        .into_iter()
        .flat_map(merge_rules)
        {
            let mut settings = StochasticSettings::default();
            settings.bz.consolidate_above = consolidate_above;
            let (_, tol, _, _, _) = check_bz_vs_extensive(
                &src,
                &c.arcs,
                None,
                &horizon,
                &rows,
                &[],
                cvar.clone(),
                &settings,
            );
            let res = run_sched(
                &src,
                &c.arcs,
                None,
                &horizon,
                &rows,
                &[],
                cvar,
                DestinationStage::Recourse,
                &settings,
            )
            .unwrap();
            assert!(res.objective <= res.lp_upper_bound.unwrap() + tol);
            res.verify().unwrap();
        }
    }

    #[test]
    fn attribute_and_smooth_rows_match_the_extensive_form() {
        let tt = 3;
        let c = case(13, 4, 5);
        let hours: Vec<f64> = c.cu.iter().map(|g| 0.04 + 0.02 * g).collect();
        let src = DenseRealizations::new(
            c.n,
            c.s,
            &c.tonnes,
            vec![("cu".into(), &c.cu), ("hours".into(), &hours)],
            None,
        )
        .unwrap();
        let horizon = Horizon::new(vec![1.0; tt], 0.1, Some(0.2), None).unwrap();
        let row = |name: &str, kind: &str, upper, short, sur, smooth| {
            TargetRow::new(
                name.into(),
                kind.into(),
                None,
                upper,
                short,
                sur,
                None,
                smooth,
            )
            .unwrap()
        };
        let mut rows = rows(tt);
        rows.extend([
            row(
                "fleet",
                "attribute:hours",
                None,
                Some(40.0),
                Some(10.0),
                true,
            ),
            row(
                "haul_waste",
                "attribute:hours:waste",
                Some(vec![Some(10.0); tt]),
                None,
                Some(6.0),
                false,
            ),
            row("ramp", "total_tonnes", None, Some(0.5), None, true),
        ]);
        for (cvar, consolidate_above) in [None, Some(PeriodCvar::new(0.4, 0.3, None).unwrap())]
            .into_iter()
            .flat_map(merge_rules)
        {
            let mut settings = StochasticSettings::default();
            settings.bz.consolidate_above = consolidate_above;
            let (_, tol, _, _, _) = check_bz_vs_extensive(
                &src,
                &c.arcs,
                None,
                &horizon,
                &rows,
                &[],
                cvar.clone(),
                &settings,
            );
            for threshold in [settings.exact_threshold, 0] {
                let res = run_sched(
                    &src,
                    &c.arcs,
                    None,
                    &horizon,
                    &rows,
                    &[],
                    cvar.clone(),
                    DestinationStage::Recourse,
                    &StochasticSettings {
                        exact_threshold: threshold,
                        ..Default::default()
                    },
                )
                .unwrap();
                assert!(res.objective <= res.lp_upper_bound.unwrap() + tol);
                res.verify().unwrap();
                // The smooth row reports the period quantity and prices its change.
                let (r, s) = (rows.len() - 3, c.s);
                for t in 1..tt {
                    for sc in 0..s {
                        let j = (r * tt + t) * s + sc;
                        let d = res.row_a[j] - res.row_a[j - s];
                        assert!((res.surplus[j] - d.max(0.0)).abs() <= 1e-9);
                        assert!((res.shortfall[j] - (-d).max(0.0)).abs() <= 1e-9);
                    }
                }
            }
        }
    }

    #[test]
    fn chunking_does_not_change_the_schedule() {
        let tt = 3;
        let c = case(5, 6, 4);
        let src =
            DenseRealizations::new(c.n, c.s, &c.tonnes, vec![("cu".into(), &c.cu)], None).unwrap();
        let horizon = Horizon::new(vec![1.0; tt], 0.1, None, None).unwrap();
        let rows = rows(tt);
        let run = |chunk: usize| {
            run_sched(
                &src,
                &c.arcs,
                None,
                &horizon,
                &rows,
                &[],
                Some(PeriodCvar::new(0.5, 0.2, None).unwrap()),
                DestinationStage::Both,
                &StochasticSettings {
                    chunk_units: chunk,
                    exact_threshold: 0,
                    ..Default::default()
                },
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

        // Verify CompactCache vs streaming fallback (`cache = None`) are 0-ULP bit-identical
        // in both `bz::solve` and `search::improve` across chunk sizes.
        let settings = StochasticSettings {
            chunk_units: 2,
            exact_threshold: 0,
            ..Default::default()
        };
        let prep = prepare(
            &src,
            None,
            &c.arcs,
            None,
            &horizon,
            &dests(),
            &rows,
            &[],
            Some(PeriodCvar::new(0.5, 0.2, None).unwrap()),
            DestinationStage::Both,
            &BTreeMap::new(),
            &settings,
            true,
            &UnitTerms::default(),
        )
        .unwrap();
        let cache = CompactCache::try_build(&prep.m, &src, 2, None, false)
            .unwrap()
            .expect("small case fits in CompactCache");
        let te = TimeExpandedGraph::build(&prep.p).unwrap();
        let bz_cached = bz::solve(
            &prep.m,
            &src,
            2,
            &te,
            &prep.ev,
            &prep.eta,
            &settings.bz,
            None,
            None,
            Some(&cache),
        )
        .unwrap();
        let bz_stream_1 = bz::solve(
            &prep.m,
            &src,
            1,
            &te,
            &prep.ev,
            &prep.eta,
            &settings.bz,
            None,
            None,
            None,
        )
        .unwrap();
        let bz_stream_big = bz::solve(
            &prep.m,
            &src,
            1000,
            &te,
            &prep.ev,
            &prep.eta,
            &settings.bz,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(bz_cached.y_lp, bz_stream_1.y_lp);
        assert_eq!(bz_cached.y_lp, bz_stream_big.y_lp);
        assert_eq!(
            bz_cached.upper_bound.to_bits(),
            bz_stream_1.upper_bound.to_bits()
        );
        assert_eq!(
            bz_cached.upper_bound.to_bits(),
            bz_stream_big.upper_bound.to_bits()
        );
        let init_period = threshold_round(&prep.p, &bz_cached.y_lp, 0.5);
        let agg_c = aggregate(&prep.m, &src, 1, &[init_period.as_slice()], Some(&cache))
            .unwrap()
            .remove(0);
        let agg_s = aggregate(&prep.m, &src, 1, &[init_period.as_slice()], None)
            .unwrap()
            .remove(0);
        assert_eq!(agg_c, agg_s);
        let kicks = vec![threshold_round(&prep.p, &bz_cached.y_lp, 0.25)];
        let imp_c = improve(
            &prep.m,
            &src,
            1,
            &prep.p,
            State::new(&prep.m, init_period.clone(), agg_c),
            &kicks,
            Some(&cache),
        )
        .unwrap();
        let imp_s = improve(
            &prep.m,
            &src,
            1,
            &prep.p,
            State::new(&prep.m, init_period, agg_s),
            &kicks,
            None,
        )
        .unwrap();
        assert_eq!(imp_c.period, imp_s.period);
        assert_eq!(imp_c.score().0.to_bits(), imp_s.score().0.to_bits());
        assert_eq!(imp_c.score().1.to_bits(), imp_s.score().1.to_bits());
    }

    #[test]
    fn evaluating_the_schedule_reproduces_its_report() {
        let tt = 3;
        let c = case(9, 5, 4);
        let src =
            DenseRealizations::new(c.n, c.s, &c.tonnes, vec![("cu".into(), &c.cu)], None).unwrap();
        let horizon = Horizon::new(vec![1.0; tt], 0.1, Some(0.2), None).unwrap();
        let cvar = Some(PeriodCvar::new(0.5, 0.2, None).unwrap());
        let rows = rows(tt);
        let res = run_sched(
            &src,
            &c.arcs,
            None,
            &horizon,
            &rows,
            &[],
            cvar.clone(),
            DestinationStage::Both,
            &StochasticSettings::default(),
        )
        .unwrap();
        let ev = evaluate_fixed_schedule(
            &src,
            None,
            &horizon,
            &dests(),
            &rows,
            &[],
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

    fn pile() -> StockpileSpec {
        StockpileSpec {
            name: "lg".into(),
            binning_attribute: "cu".into(),
            num_bins: 3,
            bin_edges: None,
            edge_method: minescheduling_openpit::EdgeMethod::Dp,
            min_grade: Some(0.3),
            max_grade: Some(1.0),
            max_capacity_tonnes: Some(400.0),
            holding_cost_per_t: 0.1,
            reclaim_destinations: vec!["mill".into()],
            reclaim_cost_per_t: 0.5,
        }
    }

    #[test]
    fn stockpile_recourse_balances_and_brackets_the_true_value() {
        let tt = 3;
        let c = case(3, 6, 4);
        let src =
            DenseRealizations::new(c.n, c.s, &c.tonnes, vec![("cu".into(), &c.cu)], None).unwrap();
        let horizon = Horizon::new(vec![1.0; tt], 0.1, Some(0.2), None).unwrap();
        let all_rows = rows(tt);
        let cvar = Some(PeriodCvar::new(0.5, 0.2, None).unwrap());
        let sp = run_sched(
            &src,
            &c.arcs,
            None,
            &horizon,
            &all_rows,
            &[pile()],
            cvar.clone(),
            DestinationStage::Recourse,
            &StochasticSettings::default(),
        )
        .unwrap();
        let fixed = |piles: &[StockpileSpec]| {
            evaluate_fixed_schedule(
                &src,
                None,
                &horizon,
                &dests(),
                &all_rows,
                piles,
                cvar.clone(),
                DestinationStage::Recourse,
                &BTreeMap::new(),
                &sp.period,
                5,
                None,
            )
            .unwrap()
        };
        let plain = fixed(&[]);
        let tol = 1e-9 * plain.objective.abs().max(1.0);
        for sc in 0..c.s {
            // Sending nothing to the stockpile is one recourse plan, so the LP does no worse.
            let without: f64 = (0..tt).map(|t| plain.period_cash_flow[t * c.s + sc]).sum();
            assert!(sp.v_bin[sc] >= without - tol);
        }
        // The relaxation carries the stockpile columns, so it bounds the schedule.
        let ub = sp.lp_upper_bound.unwrap();
        assert!(
            ub.is_finite() && sp.objective <= ub + tol,
            "{} > {ub}",
            sp.objective
        );
        assert!(sp.warnings.iter().all(|w| w.1 != "stockpile_recourse"));
        let again = fixed(&[pile()]);
        assert_eq!(again.period_cash_flow, sp.period_cash_flow);
        assert_eq!(again.bin_inflow_tonnes, sp.bin_inflow_tonnes);
        assert_eq!(again.lp_upper_bound, None);
        again.verify().unwrap();
        sp.verify().unwrap();
        let back = StochasticSchedule::from_json(&sp.to_json().unwrap()).unwrap();
        assert_eq!(back, sp);
        assert!(
            run_sched(
                &src,
                &c.arcs,
                None,
                &horizon,
                &all_rows,
                &[pile()],
                None,
                DestinationStage::FirstStage,
                &StochasticSettings::default(),
            )
            .is_err()
        );
    }

    /// The decomposition with the stockpile columns reaches the extensive LP that holds them.
    #[test]
    fn stockpile_relaxation_matches_the_extensive_lp() {
        let tt = 3;
        let c = case(5, 8, 5);
        let src =
            DenseRealizations::new(c.n, c.s, &c.tonnes, vec![("cu".into(), &c.cu)], None).unwrap();
        let horizon = Horizon::new(vec![1.0; tt], 0.1, Some(0.2), None).unwrap();
        let rows = rows(tt);
        let piles = [pile()];
        for (cvar, consolidate_above) in [None, Some(PeriodCvar::new(0.5, 0.3, None).unwrap())]
            .into_iter()
            .flat_map(merge_rules)
        {
            let mut settings = StochasticSettings::default();
            settings.bz.consolidate_above = consolidate_above;
            let (out, tol, sol_obj, prep, _) = check_bz_vs_extensive(
                &src,
                &c.arcs,
                None,
                &horizon,
                &rows,
                &piles,
                cvar.clone(),
                &settings,
            );
            let plain = exact::build(&prep.m, &src, 3, &prep.p, &prep.eta, None).unwrap();
            let plain = SimplexSolver::default().solve(&plain).unwrap();
            assert!(sol_obj > plain.objective + tol);
            // The first partition is not optimal here, so pricing splits cells.
            assert!(out.iterations > 1);
            let res = run_sched(
                &src,
                &c.arcs,
                None,
                &horizon,
                &rows,
                &piles,
                cvar,
                DestinationStage::Recourse,
                &settings,
            )
            .unwrap();
            let ub = res.lp_upper_bound.unwrap();
            assert!(res.objective <= ub + tol, "{} > {ub}", res.objective);
            res.verify().unwrap();
        }
    }

    #[test]
    fn a_scenario_subset_equals_the_sliced_realizations() {
        let tt = 2;
        let c = case(7, 4, 5);
        let src =
            DenseRealizations::new(c.n, c.s, &c.tonnes, vec![("cu".into(), &c.cu)], None).unwrap();
        let horizon = Horizon::new(vec![1.0; tt], 0.1, None, None).unwrap();
        let keep = [3usize, 1];
        let p = [0.1, 0.2, 0.3, 0.25, 0.15];
        let warn = |k: usize, code: &str| (k, code.to_string(), "flagged".to_string());
        let warnings = vec![warn(1, "a"), warn(2, "b"), warn(3, "c")];
        let rows = rows(tt);
        let run = |s: &dyn ChunkedRealizationSource,
                   probs: &[f64],
                   sub: Option<&[usize]>,
                   w: &[(usize, String, String)]| {
            schedule_stochastic(
                s,
                Some(probs),
                &c.arcs,
                None,
                &horizon,
                &dests(),
                &rows,
                &[],
                None,
                DestinationStage::Recourse,
                &BTreeMap::new(),
                sub,
                w,
                &StochasticSettings::default(),
            )
            .unwrap()
        };
        let sub = run(&src, &p, Some(&keep), &warnings);
        let cu: Vec<f64> = (0..c.n)
            .flat_map(|i| keep.iter().map(move |&k| (i, k)))
            .map(|(i, k)| c.cu[i * c.s + k])
            .collect();
        let sliced =
            DenseRealizations::new(c.n, 2, &c.tonnes, vec![("cu".into(), &cu)], None).unwrap();
        let direct = run(&sliced, &[0.25 / 0.45, 0.2 / 0.45], None, &[]);
        assert_eq!(sub.period, direct.period);
        assert!((sub.objective - direct.objective).abs() <= 1e-9 * direct.objective.abs());
        assert_eq!(sub.scenario_ids, vec![3, 1]);
        assert_eq!(sub.scenario_warnings, vec![warn(1, "a"), warn(3, "c")]);
        assert_eq!(sub.provenance.scenarios, vec![3, 1]);
        assert_eq!(sub.provenance.num_scenarios, 5);
        let full = run(&src, &p, None, &warnings);
        assert_eq!(full.scenario_warnings, warnings);
        assert_eq!(full.scenario_ids, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn lagged_arcs_match_the_extensive_lp_and_hold_in_the_schedule() {
        let tt = 4;
        let c = case(17, 4, 3);
        let lags: Vec<u32> = (0..c.arcs.len() as u32).map(|k| k % 2).collect();
        let src =
            DenseRealizations::new(c.n, c.s, &c.tonnes, vec![("cu".into(), &c.cu)], None).unwrap();
        let horizon = Horizon::new(vec![1.0; tt], 0.1, Some(0.2), None).unwrap();
        let settings = StochasticSettings::default();
        let rows = rows(tt);
        let (_, tol, _, prep, _) = check_bz_vs_extensive(
            &src,
            &c.arcs,
            Some(&lags),
            &horizon,
            &rows,
            &[],
            None,
            &settings,
        );
        // A lower unit waits one period after its lag-0 parent and two after a lag-1 parent.
        assert!(prep.p.earliest[c.n / 2..].iter().all(|&e| e >= 1));
        assert!(TimeExpandedGraph::build(&prep.p).unwrap().gid.len() < c.n * tt);
        for threshold in [settings.exact_threshold, 0] {
            let res = run_sched(
                &src,
                &c.arcs,
                Some(&lags),
                &horizon,
                &rows,
                &[],
                None,
                DestinationStage::Recourse,
                &StochasticSettings {
                    exact_threshold: threshold,
                    ..Default::default()
                },
            )
            .unwrap();
            for (&(i, j), &lag) in c.arcs.iter().zip(&lags) {
                let (pi, pj) = (res.period[i as usize], res.period[j as usize]);
                assert!(pi < 0 || (pj >= 0 && pi >= pj + 1 + lag as i32));
            }
            assert!(res.provenance.lagged_precedence);
            assert!(res.objective <= res.lp_upper_bound.unwrap() + tol);
            res.verify().unwrap();
        }
    }
}
