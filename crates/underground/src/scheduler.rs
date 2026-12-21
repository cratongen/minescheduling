//! The underground activity scheduling driver, its result, and the invariant checks.

use std::collections::BTreeMap;

use mineplanning_core::NeumaierSum;
use mineplanning_solver::{MipStatus, SimplexSolver};
use minescheduling_core::error::{check_all_finite, check_len, check_nonneg, invalid};
use minescheduling_core::memory::ensure_budget;
use minescheduling_core::search::{affordable_nodes, window_nodes};
use minescheduling_core::{Horizon, Result, SchedulingError, impl_json};
use serde::{Deserialize, Serialize};

use crate::activity::{ActivityKind, ActivityNetwork};
use crate::cpm::{DONE_TOL, early_times, late_starts};
use crate::model::{self, ActivityModel};
use crate::order::{solve_compact_window_mip, solve_mip};
use crate::plan::{Instance, NONE, Plan, RESOURCES, best_constructive, close_selection, improve};
use crate::rates::{RateEntry, period_rates};

/// Relative tolerance of capacity checks: `used <= U + CAP_TOL * max(1, U)`.
pub const CAP_TOL: f64 = 1e-9;

/// Period limits. An empty list means no limit; otherwise one entry per period, None for
/// no limit in that period.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct UndergroundCapacity {
    pub development_metres: Vec<Option<f64>>,
    pub hoisting_tonnes: Vec<Option<f64>>,
    pub backfill_m3: Vec<Option<f64>>,
    pub max_active_stopes_per_level: Option<u32>,
}

impl UndergroundCapacity {
    fn rows(&self) -> [(&'static str, &Vec<Option<f64>>); RESOURCES] {
        [
            ("development_metres", &self.development_metres),
            ("hoisting_tonnes", &self.hoisting_tonnes),
            ("backfill_m3", &self.backfill_m3),
        ]
    }

    fn validate(&self) -> Result<()> {
        for (name, list) in self.rows() {
            for (t, v) in list.iter().enumerate() {
                if let Some(v) = *v {
                    check_nonneg(v, &format!("{name}[{t}]"))?;
                }
            }
        }
        Ok(())
    }

    pub fn new(
        development_metres: Vec<Option<f64>>,
        hoisting_tonnes: Vec<Option<f64>>,
        backfill_m3: Vec<Option<f64>>,
        max_active_stopes_per_level: Option<u32>,
    ) -> Result<Self> {
        let out = Self {
            development_metres,
            hoisting_tonnes,
            backfill_m3,
            max_active_stopes_per_level,
        };
        out.validate()?;
        Ok(out)
    }

    /// Limits `r * T + t` for the resources development, hoisting, backfill.
    pub fn limits(&self, num_periods: usize) -> Result<Vec<f64>> {
        let mut out = Vec::with_capacity(RESOURCES * num_periods);
        for (name, list) in self.rows() {
            if list.is_empty() {
                out.extend(std::iter::repeat_n(f64::INFINITY, num_periods));
            } else {
                if list.len() != num_periods {
                    return Err(invalid(format!(
                        "{name} has {} entries, horizon has {num_periods} periods",
                        list.len()
                    )));
                }
                out.extend(list.iter().map(|v| v.unwrap_or(f64::INFINITY)));
            }
        }
        Ok(out)
    }
}

impl_json!(
    UndergroundCapacity,
    "UndergroundCapacity",
    UndergroundCapacity::validate
);

/// Grade columns of the stopes, keyed by name, one value per stope.
pub type StopeAttributes = BTreeMap<String, Vec<f64>>;

#[derive(Clone, Debug, PartialEq)]
pub struct ActivitySettings {
    pub alpha_points: Vec<f64>,
    /// Binary variables at or below which the full model goes to branch and bound; above
    /// it, also the most binaries one two-period window frees.
    pub max_window_free_vars: usize,
    pub node_limit: u64,
    pub max_memory_bytes: Option<u64>,
    pub seed: u64,
}

impl Default for ActivitySettings {
    fn default() -> Self {
        Self {
            alpha_points: (1..10).map(|k| k as f64 / 10.0).collect(),
            max_window_free_vars: 600,
            node_limit: 5000,
            max_memory_bytes: None,
            seed: 42,
        }
    }
}

/// A finished activity schedule.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UndergroundSchedule {
    pub horizon: Horizon,
    pub network: ActivityNetwork,
    pub capacity: UndergroundCapacity,
    pub attributes: StopeAttributes,
    /// Maximum progress fraction per period, `a * T + t`.
    pub rho: Vec<f64>,
    /// Fraction of each activity done in each period, `a * T + t`.
    pub progress: Vec<f64>,
    pub start_period: Vec<i32>,
    pub finish_period: Vec<i32>,
    pub early_start: Vec<Option<u32>>,
    pub late_start: Vec<Option<u32>>,
    pub npv: f64,
    pub lp_upper_bound: f64,
    pub gap_abs: f64,
    pub gap_rel: f64,
    /// `"exact"`, `"exact_node_limit"`, or `"heuristic"`.
    pub method: String,
    pub mip_status: Option<String>,
    pub seed: u64,
}

/// Per-period totals of a schedule.
#[derive(Clone, Debug, PartialEq)]
pub struct UndergroundSummary {
    pub development_metres: Vec<f64>,
    pub hoisting_tonnes: Vec<f64>,
    pub backfill_m3: Vec<f64>,
    /// `sum_m tonnes_m * grade_m * progress`, one vector per attribute.
    pub metal: BTreeMap<String, Vec<f64>>,
    /// Most stopes producing at once on any level.
    pub max_active_stopes: Vec<u32>,
    pub cash_flow: Vec<f64>,
    pub discounted_cash_flow: Vec<f64>,
}

fn resource_of(kind: ActivityKind) -> usize {
    match kind {
        ActivityKind::StopeProduction => 1,
        ActivityKind::Backfill => 2,
        _ => 0,
    }
}

impl UndergroundSchedule {
    pub fn num_activities(&self) -> usize {
        self.network.len()
    }

    pub fn num_periods(&self) -> usize {
        self.horizon.num_periods()
    }

    /// `LS - ES` in periods for scheduled activities.
    pub fn total_float(&self) -> Vec<Option<f64>> {
        self.early_start
            .iter()
            .zip(&self.late_start)
            .map(|(e, l)| e.zip(*l).map(|(e, l)| l as f64 - e as f64))
            .collect()
    }

    pub fn summary(&self) -> UndergroundSummary {
        let (tt, net) = (self.num_periods(), &self.network);
        let (mut sums, mut cash) = (
            vec![NeumaierSum::new(); RESOURCES * tt],
            vec![NeumaierSum::new(); tt],
        );
        let attr_cols: Vec<(&String, &[f64])> = self
            .attributes
            .iter()
            .map(|(k, v)| (k, v.as_slice()))
            .collect();
        let n_attrs = attr_cols.len();
        let mut metal_sums = vec![NeumaierSum::new(); n_attrs * tt];

        // Dense level slot per stope production activity (computed once, outside the t loop).
        let mut level_ids: Vec<i32> = Vec::new();
        for node in &net.nodes[net.num_dev..net.num_dev + net.num_stopes] {
            level_ids.push(node.level);
        }
        level_ids.sort_unstable();
        level_ids.dedup();
        let num_levels = level_ids.len();
        let mut level_active = vec![0u32; num_levels * tt];

        for (a, node) in net.nodes.iter().enumerate() {
            let s = self.start_period[a];
            let f = self.finish_period[a];
            if s < 0 || f < 0 {
                continue;
            }
            let lo = (s as usize).min(tt);
            let hi = (f as usize + 1).min(tt);
            let r_base = resource_of(node.kind) * tt;
            let row_base = a * tt;
            if node.kind == ActivityKind::StopeProduction {
                let m = a - net.num_dev;
                let lvl_slot = level_ids.binary_search(&node.level).expect("stope level");
                let l_base = lvl_slot * tt;
                for t in lo..hi {
                    let w = self.progress[row_base + t];
                    if w == 0.0 {
                        continue;
                    }
                    let qw = node.quantity * w;
                    sums[r_base + t].add(qw);
                    cash[t].add(node.net_value * w);
                    for (ai, &(_, col)) in attr_cols.iter().enumerate() {
                        metal_sums[ai * tt + t].add(qw * col[m]);
                    }
                    level_active[l_base + t] += 1;
                }
            } else {
                for t in lo..hi {
                    let w = self.progress[row_base + t];
                    if w == 0.0 {
                        continue;
                    }
                    sums[r_base + t].add(node.quantity * w);
                    cash[t].add(node.net_value * w);
                }
            }
        }
        let totals: Vec<f64> = sums.into_iter().map(NeumaierSum::total).collect();
        let cash_flow: Vec<f64> = cash.into_iter().map(NeumaierSum::total).collect();
        let mut metal = BTreeMap::new();
        for (ai, (name, _)) in attr_cols.into_iter().enumerate() {
            let vals: Vec<f64> = metal_sums[ai * tt..(ai + 1) * tt]
                .iter()
                .copied()
                .map(NeumaierSum::total)
                .collect();
            metal.insert(name.clone(), vals);
        }
        let mut max_active_stopes = vec![0u32; tt];
        for l in 0..num_levels {
            let row = &level_active[l * tt..(l + 1) * tt];
            for t in 0..tt {
                if row[t] > max_active_stopes[t] {
                    max_active_stopes[t] = row[t];
                }
            }
        }
        UndergroundSummary {
            development_metres: totals[0..tt].to_vec(),
            hoisting_tonnes: totals[tt..2 * tt].to_vec(),
            backfill_m3: totals[2 * tt..3 * tt].to_vec(),
            metal,
            max_active_stopes,
            discounted_cash_flow: cash_flow
                .iter()
                .zip(&self.horizon.economic_df)
                .map(|(c, d)| c * d)
                .collect(),
            cash_flow,
        }
    }

    /// Checks every invariant of the schedule and returns the worst relative balance error
    /// between scheduled quantities, metal, and their inputs. Raises `SolverError` naming
    /// the first violation: progress outside `[0, rho]`, an activity started but not
    /// finished, a finish-to-start arc or lag broken, a mined stope left unfilled, a period
    /// capacity or active-stope limit exceeded, or an NPV that does not recompute.
    pub fn verify(&self) -> Result<f64> {
        let (tt, net) = (self.num_periods(), &self.network);
        let fail = |m: String| {
            Err(SchedulingError::SolverError(format!(
                "schedule check failed: {m}"
            )))
        };
        let mut worst = 0.0f64;
        for a in 0..net.len() {
            let row = &self.progress[a * tt..(a + 1) * tt];
            let mut total = NeumaierSum::new();
            for (t, &w) in row.iter().enumerate() {
                if !(w >= 0.0 && w <= self.rho[a * tt + t] + DONE_TOL) {
                    return fail(format!(
                        "{} progresses {w} in period {t}, above its rate {}",
                        net.label(a),
                        self.rho[a * tt + t]
                    ));
                }
                total.add(w);
            }
            let total = total.total();
            let first = row.iter().position(|&w| w > 0.0).map_or(-1, |t| t as i32);
            let last = row.iter().rposition(|&w| w > 0.0).map_or(-1, |t| t as i32);
            if first != self.start_period[a] || last != self.finish_period[a] {
                return fail(format!(
                    "{} start or finish does not match its progress",
                    net.label(a)
                ));
            }
            if first >= 0 {
                worst = worst.max((total - 1.0).abs());
                if (total - 1.0).abs() > 1e-9 {
                    return fail(format!("{} is {total} complete", net.label(a)));
                }
            }
        }
        for arc in &net.arcs {
            let (j, i) = (arc.succ as usize, arc.pred as usize);
            if self.start_period[j] < 0 {
                continue;
            }
            let need = self.finish_period[i] as i64 + 1 + arc.lag_periods as i64;
            if self.finish_period[i] < 0 || (self.start_period[j] as i64) < need {
                return fail(format!(
                    "{} starts in period {} before {} allows (rule {}, lag {})",
                    net.label(j),
                    self.start_period[j],
                    net.label(i),
                    String::from_utf8_lossy(&arc.rule),
                    arc.lag_periods
                ));
            }
        }
        for m in 0..net.num_stopes {
            let (p, b) = (net.production(m), net.backfill(m));
            if self.finish_period[p] >= 0 && self.finish_period[b] < 0 {
                return fail(format!("{} is mined but never filled", net.label(p)));
            }
        }
        let caps = self.capacity.limits(tt)?;
        let s = self.summary();
        for (r, (name, used)) in [
            ("development_metres", &s.development_metres),
            ("hoisting_tonnes", &s.hoisting_tonnes),
            ("backfill_m3", &s.backfill_m3),
        ]
        .into_iter()
        .enumerate()
        {
            for t in 0..tt {
                let u = caps[r * tt + t];
                if used[t] > u + CAP_TOL * u.max(1.0) {
                    return fail(format!("{name} {} exceeds {u} in period {t}", used[t]));
                }
            }
        }
        if let Some(limit) = self.capacity.max_active_stopes_per_level
            && let Some(t) = (0..tt).find(|&t| s.max_active_stopes[t] > limit)
        {
            return fail(format!(
                "{} stopes produce on one level in period {t}; the limit is {limit}",
                s.max_active_stopes[t]
            ));
        }
        let npv: f64 = s.discounted_cash_flow.iter().sum();
        if (npv - self.npv).abs() > 1e-9 * self.npv.abs().max(1.0) {
            return fail(format!("NPV recomputes to {npv}, not {}", self.npv));
        }
        Ok(worst)
    }
}

impl_json!(UndergroundSchedule, "schedule");

/// Schedules the activity network over the horizon to maximize discounted value.
///
/// Steps: per-period rates from the first matching rate entry; critical-path early starts
/// and finishes under unlimited capacities (activities that cannot finish within the
/// horizon, and stopes whose backfill cannot, are left out); the LP relaxation of the model
/// in [`crate::model`] for the certified upper bound; finish-to-start constructive repair
/// at every LP threshold and a seeded search over the order of the stopes; then branch and bound over the full model when it has at most
/// `max_window_free_vars` binaries, or over sliding two-period windows otherwise, each
/// solution rebuilt with exact arithmetic and improved by pruning, justification, and stope
/// insertion. The result passes [`UndergroundSchedule::verify`].
pub fn schedule_underground_activities(
    network: ActivityNetwork,
    attributes: StopeAttributes,
    horizon: &Horizon,
    rate_table: &[RateEntry],
    capacity: &UndergroundCapacity,
    settings: &ActivitySettings,
) -> Result<UndergroundSchedule> {
    let (tt, n) = (horizon.num_periods(), network.len());
    for (name, col) in &attributes {
        check_len(
            col.len(),
            network.num_stopes,
            &format!("stope attribute {name:?}"),
        )?;
        check_all_finite(col, &format!("stope attribute {name:?}"))?;
    }
    if let Some(a) = settings
        .alpha_points
        .iter()
        .find(|a| !(**a > 0.0 && **a < 1.0))
    {
        return Err(invalid(format!("alpha_points must lie in (0, 1); got {a}")));
    }
    let caps = capacity.limits(tt)?;
    let rho = period_rates(rate_table, &network.nodes, horizon)?;
    let order = network.order()?;
    let (preds, succs) = (network.predecessors(), network.successors());
    let early = early_times(&preds, &order, &rho, tt);
    let mut fill = vec![None; n];
    for m in 0..network.num_stopes {
        fill[network.production(m)] = Some(network.backfill(m));
    }
    let mut schedulable: Vec<bool> = early.es.iter().map(Option::is_some).collect();
    close_selection(&order, &preds, &fill, &mut schedulable);
    let mut slots: BTreeMap<i32, usize> = BTreeMap::new();
    for node in network
        .nodes
        .iter()
        .filter(|x| x.kind == ActivityKind::StopeProduction)
    {
        let k = slots.len();
        slots.entry(node.level).or_insert(k);
    }
    let inst = Instance::new(
        n,
        tt,
        rho.clone(),
        horizon.economic_df.clone(),
        network.nodes.iter().map(|x| x.net_value).collect(),
        network.nodes.iter().map(|x| x.quantity).collect(),
        network
            .nodes
            .iter()
            .map(|x| resource_of(x.kind) as u8)
            .collect(),
        caps,
        capacity.max_active_stopes_per_level,
        network
            .nodes
            .iter()
            .map(|x| {
                if x.kind == ActivityKind::StopeProduction {
                    slots[&x.level] as u32
                } else {
                    NONE
                }
            })
            .collect(),
        slots.len(),
        &preds,
        &succs,
        &order,
        &early.es,
        &early.ef,
        schedulable,
        &fill,
    );

    let (cols, rows, nnz) = model::model_size(&inst);
    let required = nnz as u64 * 48
        + (cols + rows) as u64 * 256
        + (cols + rows) as u64
            * 16
            * affordable_nodes(rows, n * tt)
                .min(settings.node_limit)
                .min(100_000)
        + (n * tt) as u64 * 64;
    ensure_budget(
        required,
        settings.max_memory_bytes,
        "the underground activity model",
    )?;

    let model = model::build(&inst)?;
    let (lp_bound, w_lp) = if model.lp.num_cols() == 0 {
        (0.0, None)
    } else {
        let sol = SimplexSolver::default().solve(&model.lp)?;
        if sol.status != mineplanning_solver::LpStatus::Optimal {
            return Err(SchedulingError::SolverError(format!(
                "the LP relaxation ended {}",
                sol.status.as_str()
            )));
        }
        let w: Vec<f64> = model
            .w
            .iter()
            .map(|col| col.map_or(0.0, |j| sol.x[j].clamp(0.0, 1.0)))
            .collect();
        (sol.objective, Some(w))
    };

    let mut plan = best_constructive(
        &inst,
        w_lp.as_deref(),
        &settings.alpha_points,
        settings.seed,
    );
    let nb = model.integer.iter().filter(|&&b| b).count();
    let threads = rayon::current_num_threads();
    let (mut method, mut mip_status) = ("heuristic".to_string(), None);
    if nb > 0 && nb <= settings.max_window_free_vars {
        let start = model.plan_to_x(&inst, &plan);
        let nodes =
            affordable_nodes(model.lp.num_rows(), inst.n * tt).clamp(1, settings.node_limit);
        let sol = solve_mip(
            &model.lp,
            &model.integer,
            Some(&start),
            None,
            |_| Ok(()),
            settings.seed,
            threads,
            nodes,
        )?;
        adopt(&inst, &model, sol.x.as_deref(), &mut plan);
        method = if sol.report.status == MipStatus::Optimal {
            "exact"
        } else {
            "exact_node_limit"
        }
        .into();
        mip_status = Some(sol.report.status.as_str().to_string());
    } else if nb > 0 {
        window_sweep(&inst, &model, &mut plan, settings, threads)?;
    }

    let npv = plan.npv(&inst);
    let early_start = early.es.iter().map(|e| e.map(|v| v as u32)).collect();
    let late = late_starts(&succs, &order, &rho, tt, &plan.finish);
    let gap_abs = lp_bound - npv;
    let sched = UndergroundSchedule {
        horizon: horizon.clone(),
        network,
        capacity: capacity.clone(),
        attributes,
        rho,
        progress: plan.dw,
        start_period: plan.start,
        finish_period: plan.finish,
        early_start,
        late_start: late.iter().map(|e| e.map(|v| v as u32)).collect(),
        npv,
        lp_upper_bound: lp_bound,
        gap_abs,
        gap_rel: gap_abs / lp_bound.abs().max(1e-12),
        method,
        mip_status,
        seed: settings.seed,
    };
    sched.verify()?;
    Ok(sched)
}

/// Rebuilds a MIP solution with exact arithmetic, improves it, and keeps it when it beats
/// the current plan.
fn adopt(inst: &Instance, model: &ActivityModel, x: Option<&[f64]>, plan: &mut Plan) {
    let Some(x) = x else {
        return;
    };
    let mut cand = model.x_to_plan(inst, x);
    improve(inst, &mut cand);
    let (old, new) = (plan.npv(inst), cand.npv(inst));
    if new > old + 1e-9 * old.abs().max(1.0) {
        *plan = cand;
    }
}

/// Branch and bound over two-period windows, where the work budget buys a search: binaries outside the window keep the current
/// plan's values, and inside it at most `max_window_free_vars` binaries of the activities
/// whose start or finish lies nearest the window are freed.
fn window_sweep(
    inst: &Instance,
    model: &ActivityModel,
    plan: &mut Plan,
    settings: &ActivitySettings,
    threads: usize,
) -> Result<()> {
    let tt = inst.t;
    let windows = tt.saturating_sub(1).max(1);
    for w0 in 0..windows {
        let mut candidates: Vec<(i64, usize)> = Vec::new();
        for a in 0..inst.n {
            let anchor = |p: i32| {
                if p >= 0 {
                    p as i64
                } else if inst.es[a] != NONE {
                    inst.es[a] as i64
                } else {
                    i64::MAX / 4
                }
            };
            let dist = (anchor(plan.start[a]) - w0 as i64)
                .abs()
                .min((anchor(plan.finish[a]) - w0 as i64).abs());
            for t in w0..(w0 + 2).min(tt) {
                for col in [model.c[a * tt + t], model.u[a * tt + t]]
                    .into_iter()
                    .flatten()
                {
                    candidates.push((dist, col));
                }
            }
        }
        candidates.sort_unstable();
        candidates.truncate(settings.max_window_free_vars);
        let mut free = vec![false; model.lp.num_cols()];
        for &(_, col) in &candidates {
            free[col] = true;
        }
        let open = |j: usize| free[j] || !model.integer[j];
        let Some(nodes) = window_nodes(&model.lp, open, inst.n * tt, windows) else {
            continue;
        };
        let x0 = model.plan_to_x(inst, plan);
        let mut lo = model.lp.col_lower().to_vec();
        let mut hi = model.lp.col_upper().to_vec();
        for (j, &is_int) in model.integer.iter().enumerate() {
            if is_int && !free[j] {
                let v = x0[j].round();
                lo[j] = v;
                hi[j] = v;
            }
        }
        let sol_x = solve_compact_window_mip(
            &model.lp,
            &model.integer,
            &x0,
            &lo,
            &hi,
            &[],
            settings.seed,
            threads,
            nodes.min(settings.node_limit),
        )?;
        adopt(inst, model, sol_x.as_deref(), plan);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::activity::{DevelopmentInput, LevelProgression, SequenceInput, StopeInput};

    #[test]
    fn stope_waits_for_the_whole_drive() {
        let dev = DevelopmentInput {
            segment_id: vec![0],
            kind: vec![2],
            level: vec![0],
            length_m: vec![100.0],
            cost_per_m: vec![100.0],
            arcs: vec![],
        };
        let stopes = StopeInput {
            stope_id: vec![0],
            level: vec![0],
            tonnes: vec![5000.0],
            net_value: vec![1.0e6],
            backfill_m3: vec![0.0],
            backfill_cost: vec![0.0],
            cure_lag_periods: vec![0],
        };
        let seq = SequenceInput {
            dev_to_stope: vec![(0, 0)],
            shared_faces: vec![],
            vertical: vec![],
            primary: None,
            progression: vec![LevelProgression::Overhand],
        };
        let net = ActivityNetwork::build(&dev, &stopes, &seq).unwrap();
        let horizon = Horizon::new(vec![0.25; 6], 0.1, None, None).unwrap();
        let rates = [
            RateEntry::new("kind == 'drive'", None, Some(50.0)).unwrap(),
            RateEntry::new("true", None, Some(1.0e9)).unwrap(),
        ];
        let cap = UndergroundCapacity::new(vec![], vec![], vec![], None).unwrap();
        let s = schedule_underground_activities(
            net,
            StopeAttributes::new(),
            &horizon,
            &rates,
            &cap,
            &ActivitySettings::default(),
        )
        .unwrap();
        let starts: Vec<i64> = s.start_period.iter().map(|&p| p as i64).collect();
        assert_eq!(starts, vec![0, 2, 3]);
        let df: Vec<f64> = (1..=3).map(|k| 1.1f64.powf(-0.25 * k as f64)).collect();
        let expected = -1.0e4 * (0.5 * df[0] + 0.5 * df[1]) + 1.0e6 * df[2];
        assert!((s.npv - expected).abs() <= 1e-9 * expected.abs());
        assert!(s.npv <= s.lp_upper_bound * (1.0 + 1e-9) + 1e-6);
        assert!(s.verify().unwrap() <= 1e-9);
    }
}
