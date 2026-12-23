//! Strategic period scheduling of underground stopes and levels.
//!
//! Each stope is mined in one period and backfilled in a later one, and each level opens
//! once. With cumulative indicators `y[m,t]` (stope `m` mined by period `t`), `F[m,t]` (filled by
//! `t`), and `Y[l,t]` (level `l` open by `t`), and `dz[t] = z[t] - z[t-1]` the event of period `t`:
//!
//! ```text
//! max  routing value of the stockpile LP over sum_s w[m,s,t] = dy[m,t]
//!      - sum_t df_t (sum_m K_m dy[m,t] + sum_m B_m dF[m,t] + sum_l C_l dY[l,t])
//!      y[m,t] <= Y[l(m),t],  Y[l,t] <= Y[l',t]               level access, level order
//!      F[m,t] <= y[m,t-1],   F[m,T-1] = y[m,T-1]             fill after mining, inside T
//!      y[n,t] <= F[m,t-1-L_m]          for arc (n needs m)    primary/secondary, vertical
//!      sum_l A_l dY[l,t] + sum_m D_m dy[m,t] <= U_dev[t]     development metres
//!      sum_m M_m dy[m,t] <= U_hoist[t],  sum_m V_m dF[m,t] <= U_fill[t]
//!      sum_l dY[l,t] <= K,  sum_{m in l} dy[m,t] <= N,  dy[m,t] <= v[l(m),t],  sum_l v[l,t] <= L
//! ```
//!
//! With both `N` and `L`, the row on `N` is `sum_{m in l} dy[m,t] <= N v[l,t]`. `y`, `F`, `Y`, and
//! `v` are binary. The LP relaxation, solved whole or by the decomposition of `crate::relax`,
//! bounds the value of every schedule. LP-guided constructive schedules and a seeded search
//! over the order of a list schedule give the incumbent. Branch and bound then takes small
//! models whole, and sliding period windows of the others where a work budget allows.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
use std::ops::Range;

use mineplanning_solver::pseudoflow::scaled_tie_threshold;
use mineplanning_solver::{
    LpModel, LpSettings, LpStatus, MipStatus, PrecedenceGraph, PseudoflowWorkspace, SelectionRule,
    SimplexSolver,
};
use minescheduling_core::bz::BzSettings;
use minescheduling_core::error::{
    check_all_finite, check_all_nonneg, check_len, check_nonneg, invalid,
};
use minescheduling_core::memory::ensure_budget;
use minescheduling_core::search::{affordable_nodes, window_nodes};
use minescheduling_core::{
    CapacityLimit, DestinationRule, Horizon, Result, SchedulingError, UnitSettings, impl_json,
};
use minescheduling_openpit::routing::{
    CapKind, Edges, Extraction, Model, StockpileSchedule, StockpileSettings, build_lp,
    prepare_model, schedule_openpit_stockpiles_blending,
};
use minescheduling_openpit::{BlendingConstraint, BlockInput, SlpSettings, StockpileSpec};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::activity::LevelProgression;
use crate::colouring::{resolve_primary, sequence_stope_arcs};
use crate::order::{
    add_le, kahn_order, next_stamp, ordered_bits, search_with_chain_state,
    solve_compact_window_mip, solve_mip, sort_by_score,
};
use crate::relax::{ClosureLp, Column};
use crate::scheduler::{CAP_TOL, UndergroundCapacity};

fn fits(used: f64, add: f64, cap: f64) -> bool {
    used + add <= cap + CAP_TOL * cap.max(1.0)
}

/// Cumulative end-of-period times in years (`tau[t] = sum_{u=0..=t} period_years[u]`).
fn cumulative_years(period_years: &[f64]) -> Vec<f64> {
    let mut tau = Vec::with_capacity(period_years.len());
    let mut acc = 0.0;
    for &dy in period_years {
        acc += dy;
        tau.push(acc);
    }
    tau
}

/// Earliest period `t < tau.len()` in which a successor stope may be mined after its
/// predecessor is filled in period `fill_t`. When `cure_days` is `Some(days)`, elapsed idle
/// time `tau[t - 1] - tau[fill_t]` must reach `days / 365.25` (within `1e-9` years);
/// otherwise the integer `fixed_lag` applies (`fill_t + 1 + fixed_lag`).
fn earliest_after_fill(
    tau: &[f64],
    fill_t: usize,
    fixed_lag: u16,
    cure_days: Option<f64>,
) -> Option<usize> {
    let tt = tau.len();
    match cure_days {
        None => {
            let next = fill_t + 1 + fixed_lag as usize;
            (next < tt).then_some(next)
        }
        Some(days) if days <= 0.0 => {
            let next = fill_t + 1;
            (next < tt).then_some(next)
        }
        Some(days) => {
            if fill_t >= tt {
                return None;
            }
            let req = days / 365.25 - 1e-9;
            let base = tau[fill_t];
            ((fill_t + 1)..tt).find(|&t| tau[t - 1] - base >= req)
        }
    }
}

/// Latest period `f < mine_t` in which a predecessor may be filled so that its successor can
/// be mined in `mine_t`. Exact dual of `earliest_after_fill`.
fn latest_fill_for_mine(
    tau: &[f64],
    mine_t: usize,
    fixed_lag: u16,
    cure_days: Option<f64>,
) -> Option<usize> {
    match cure_days {
        None => mine_t.checked_sub(1 + fixed_lag as usize),
        Some(days) if days <= 0.0 => mine_t.checked_sub(1),
        Some(days) => {
            if mine_t == 0 {
                return None;
            }
            let req = days / 365.25 - 1e-9;
            let start = tau[mine_t - 1];
            (0..mine_t).rev().find(|&f| start - tau[f] >= req)
        }
    }
}

/// Objective coefficient of cumulative column `z[t]` for a value `c` earned in the period of
/// its event: `sum_t df_t c dz[t] = sum_t c (df_t - df_{t+1}) z[t]` with `df_T = 0`.
fn cumulative(df: &[f64], t: usize, c: f64) -> f64 {
    c * if t + 1 < df.len() {
        df[t] - df[t + 1]
    } else {
        df[t]
    }
}

/// Levels with their opening capital and access development. `predecessor_levels` rows are
/// `(succ, pred)` level ids: `succ` opens no earlier than `pred`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LevelOpeningSpec {
    pub level_id: Vec<i32>,
    pub capital_cost: Vec<f64>,
    pub access_metres: Vec<f64>,
    pub predecessor_levels: Vec<(i32, i32)>,
    pub max_levels_opened_per_period: Option<u32>,
}

impl LevelOpeningSpec {
    fn validate(&self) -> Result<()> {
        let n = self.level_id.len();
        if n == 0 {
            return Err(invalid("a LevelOpeningSpec needs at least one level"));
        }
        for (name, list) in [
            ("capital_cost", &self.capital_cost),
            ("access_metres", &self.access_metres),
        ] {
            check_len(list.len(), n, name)?;
            check_all_nonneg(list, name)?;
        }
        for (k, id) in self.level_id.iter().enumerate() {
            if self.level_id[..k].contains(id) {
                return Err(invalid(format!("level_id {id} appears twice")));
            }
        }
        if self.max_levels_opened_per_period == Some(0) {
            return Err(invalid("max_levels_opened_per_period must be at least 1"));
        }
        self.predecessors().map(|_| ())
    }

    pub fn new(
        level_id: Vec<i32>,
        capital_cost: Vec<f64>,
        access_metres: Vec<f64>,
        predecessor_levels: Vec<(i32, i32)>,
        max_levels_opened_per_period: Option<u32>,
    ) -> Result<Self> {
        let spec = Self {
            level_id,
            capital_cost,
            access_metres,
            predecessor_levels,
            max_levels_opened_per_period,
        };
        spec.validate()?;
        Ok(spec)
    }

    pub fn num_levels(&self) -> usize {
        self.level_id.len()
    }

    pub fn index_of(&self, id: i32) -> Option<usize> {
        self.level_id.iter().position(|&l| l == id)
    }

    /// Predecessor level indices of each level; `InvalidInput` on unknown ids or a cycle.
    pub fn predecessors(&self) -> Result<Vec<Vec<usize>>> {
        let n = self.num_levels();
        let (mut preds, mut succs) = (vec![Vec::new(); n], vec![Vec::new(); n]);
        for (row, &(s, p)) in self.predecessor_levels.iter().enumerate() {
            let (Some(si), Some(pi)) = (self.index_of(s), self.index_of(p)) else {
                return Err(invalid(format!(
                    "predecessor_levels row {row} = ({s}, {p}) names a level not in level_id"
                )));
            };
            if si == pi {
                return Err(invalid(format!(
                    "predecessor_levels row {row} joins level {s} to itself"
                )));
            }
            if !preds[si].contains(&pi) {
                preds[si].push(pi);
                succs[pi].push(si);
            }
        }
        kahn_order(n, |l| succs[l].iter().copied(), false).map_err(|stuck| {
            let cycle: Vec<i32> = stuck.into_iter().map(|l| self.level_id[l]).collect();
            invalid(format!(
                "predecessor_levels form a cycle through levels {cycle:?}"
            ))
        })?;
        Ok(preds)
    }
}

impl_json!(
    LevelOpeningSpec,
    "LevelOpeningSpec",
    LevelOpeningSpec::validate
);

/// Stopes with their level id, reserve, grades, and costs, one entry per stope.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StrategicStopes {
    pub stope_id: Vec<u32>,
    pub coords: Vec<[f64; 3]>,
    pub level: Vec<i32>,
    pub tonnes: Vec<f64>,
    pub attributes: BTreeMap<String, Vec<f64>>,
    /// Charged on top of the destination's mining cost.
    pub mining_cost_per_t: Vec<f64>,
    pub backfill_m3: Vec<f64>,
    pub backfill_cost_per_m3: Vec<f64>,
    /// Ore drive metres developed in the period the stope is mined.
    pub drive_metres: Vec<f64>,
    pub cure_lag_periods: Vec<u16>,
    /// Optional exact cure lag in days, evaluated against cumulative `Horizon::period_years`.
    #[serde(default)]
    pub cure_lag_days: Option<Vec<f64>>,
}

impl StrategicStopes {
    pub fn len(&self) -> usize {
        self.stope_id.len()
    }

    pub fn is_empty(&self) -> bool {
        self.stope_id.is_empty()
    }

    pub fn validate(&self) -> Result<()> {
        let m = self.len();
        if m == 0 {
            return Err(invalid("nothing to schedule: give at least one stope"));
        }
        for (name, len) in [
            ("stope_coords", self.coords.len()),
            ("stope_level", self.level.len()),
            ("stope_tonnes", self.tonnes.len()),
            ("stope_mining_cost_per_t", self.mining_cost_per_t.len()),
            ("stope_backfill_m3", self.backfill_m3.len()),
            (
                "stope_backfill_cost_per_m3",
                self.backfill_cost_per_m3.len(),
            ),
            ("stope_drive_metres", self.drive_metres.len()),
            ("stope_cure_lag_periods", self.cure_lag_periods.len()),
        ] {
            check_len(len, m, name)?;
        }
        for (name, list) in [
            ("stope_tonnes", &self.tonnes),
            ("stope_mining_cost_per_t", &self.mining_cost_per_t),
            ("stope_backfill_m3", &self.backfill_m3),
            ("stope_backfill_cost_per_m3", &self.backfill_cost_per_m3),
            ("stope_drive_metres", &self.drive_metres),
        ] {
            check_all_nonneg(list, name)?;
        }
        if let Some(i) = self
            .coords
            .iter()
            .position(|c| c.iter().any(|v| !v.is_finite()))
        {
            return Err(invalid(format!("stope_coords[{i}] is not finite")));
        }
        for (name, col) in &self.attributes {
            check_len(col.len(), m, &format!("stope attribute {name:?}"))?;
            check_all_finite(col, &format!("stope attribute {name:?}"))?;
        }
        if let Some(days) = &self.cure_lag_days {
            check_len(days.len(), m, "stope_cure_lag_days")?;
            check_all_nonneg(days, "stope_cure_lag_days")?;
        }
        Ok(())
    }

    /// Cost of mining each stope (mining and drive development) and of filling it.
    fn costs(&self, drive_cost_per_m: f64) -> (Vec<f64>, Vec<f64>) {
        let mine = (0..self.len())
            .map(|k| {
                self.tonnes[k] * self.mining_cost_per_t[k] + self.drive_metres[k] * drive_cost_per_m
            })
            .collect();
        let fill = (0..self.len())
            .map(|k| self.backfill_m3[k] * self.backfill_cost_per_m3[k])
            .collect();
        (mine, fill)
    }
}

/// Sequencing and solver options.
#[derive(Clone, Debug, PartialEq)]
pub struct StrategicSettings {
    /// Touching stope pairs (indices).
    pub shared_faces: Vec<(u32, u32)>,
    /// Vertically adjacent stope pairs on different levels (indices, either order).
    pub vertical: Vec<(u32, u32)>,
    pub primary: Option<Vec<bool>>,
    /// One direction for the whole mine, or one per row of `vertical`.
    pub progression: Vec<LevelProgression>,
    pub max_active_levels_per_period: Option<u32>,
    pub drive_cost_per_m: f64,
    pub run_mixing_pass: bool,
    /// Stope-periods `M * T` at or below which the full model goes to branch and bound.
    pub exact_threshold_stope_periods: usize,
    pub window_periods: usize,
    pub max_window_free_vars: usize,
    pub alpha_points: Vec<f64>,
    pub node_limit: u64,
    pub max_memory_bytes: Option<u64>,
    pub seed: u64,
}

impl Default for StrategicSettings {
    fn default() -> Self {
        Self {
            shared_faces: Vec::new(),
            vertical: Vec::new(),
            primary: None,
            progression: vec![LevelProgression::Overhand],
            max_active_levels_per_period: None,
            drive_cost_per_m: 0.0,
            run_mixing_pass: false,
            exact_threshold_stope_periods: 2000,
            window_periods: 2,
            max_window_free_vars: 600,
            alpha_points: (1..10).map(|k| k as f64 / 10.0).collect(),
            node_limit: 5000,
            max_memory_bytes: None,
            seed: 42,
        }
    }
}

impl StrategicSettings {
    fn validate(&self) -> Result<()> {
        if self.alpha_points.is_empty() || self.alpha_points.iter().any(|a| !(*a > 0.0 && *a < 1.0))
        {
            return Err(invalid("alpha_points must be non-empty values in (0, 1)"));
        }
        check_nonneg(self.drive_cost_per_m, "drive_cost_per_m")?;
        if self.window_periods == 0 {
            return Err(invalid("window_periods must be at least 1"));
        }
        Ok(())
    }
}

/// A strategic underground schedule: the mining and fill period of each stope, the opening
/// period of each level, the routing of the mined stopes, and the LP bound.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UndergroundStrategicSchedule {
    pub horizon: Horizon,
    pub levels: LevelOpeningSpec,
    pub capacity: UndergroundCapacity,
    pub max_active_levels_per_period: Option<u32>,
    pub drive_cost_per_m: f64,
    pub stopes: StrategicStopes,
    pub is_primary: Vec<bool>,
    /// `(succ, pred, lag)` stope arcs: `succ` is mined at least `1 + lag` periods after `pred` is filled.
    pub arcs: Vec<(u32, u32, u16)>,
    /// Mining period of each stope, -1 when not mined.
    pub stope_period: Vec<i32>,
    /// Backfill period of each stope, -1 when not mined.
    pub fill_period: Vec<i32>,
    /// Opening period of each level, -1 when never opened.
    pub level_open_period: Vec<i32>,
    /// Routing of the mined stopes across destinations and stockpiles, with fixed periods.
    pub routing: StockpileSchedule,
    pub npv: f64,
    pub lp_upper_bound: f64,
    pub gap_abs: f64,
    pub gap_rel: f64,
    pub exact_optimal: bool,
    /// `"exact"`, `"exact_node_limit"`, or `"heuristic"`.
    pub method: String,
    pub mip_status: Option<String>,
    pub seed: u64,
}

/// Per-period totals of a strategic schedule.
#[derive(Clone, Debug, PartialEq)]
pub struct StrategicSummary {
    pub development_metres: Vec<f64>,
    pub hoisting_tonnes: Vec<f64>,
    pub backfill_m3: Vec<f64>,
    pub levels_opened: Vec<u32>,
    pub active_levels: Vec<u32>,
    pub max_active_stopes: Vec<u32>,
    /// Undiscounted level capital, stope mining and drive cost, and backfill cost.
    pub level_capital: Vec<f64>,
    pub stope_cost: Vec<f64>,
    pub backfill_cost: Vec<f64>,
}

/// Discounted level capital, stope cost, and fill cost of a schedule, negated.
fn underground_value(
    df: &[f64],
    stope_cost: &[f64],
    fill_cost: &[f64],
    capital: &[f64],
    s: &Sched,
) -> f64 {
    let mut v = 0.0;
    for (periods, costs) in [(&s.p, stope_cost), (&s.f, fill_cost), (&s.o, capital)] {
        for (&t, &c) in periods.iter().zip(costs) {
            if let Ok(t) = usize::try_from(t) {
                v -= df[t] * c;
            }
        }
    }
    v
}

impl UndergroundStrategicSchedule {
    pub fn num_stopes(&self) -> usize {
        self.stopes.len()
    }

    pub fn num_periods(&self) -> usize {
        self.horizon.num_periods()
    }

    fn sched(&self) -> Sched {
        Sched {
            p: self.stope_period.clone(),
            f: self.fill_period.clone(),
            o: self.level_open_period.clone(),
        }
    }

    fn level_index(&self) -> Result<Vec<usize>> {
        self.stopes
            .level
            .iter()
            .map(|&id| {
                self.levels.index_of(id).ok_or_else(|| {
                    invalid(format!("stope level {id} is not in the LevelOpeningSpec"))
                })
            })
            .collect()
    }

    pub fn summary(&self) -> Result<StrategicSummary> {
        let (tt, nl) = (self.num_periods(), self.levels.num_levels());
        let lvl = self.level_index()?;
        let (mine, fill) = self.stopes.costs(self.drive_cost_per_m);
        let mut s = StrategicSummary {
            development_metres: vec![0.0; tt],
            hoisting_tonnes: vec![0.0; tt],
            backfill_m3: vec![0.0; tt],
            levels_opened: vec![0; tt],
            active_levels: vec![0; tt],
            max_active_stopes: vec![0; tt],
            level_capital: vec![0.0; tt],
            stope_cost: vec![0.0; tt],
            backfill_cost: vec![0.0; tt],
        };
        let mut active = vec![0u32; nl * tt];
        for l in 0..nl {
            if let Ok(o) = usize::try_from(self.level_open_period[l]) {
                s.levels_opened[o] += 1;
                s.development_metres[o] += self.levels.access_metres[l];
                s.level_capital[o] += self.levels.capital_cost[l];
            }
        }
        for k in 0..self.num_stopes() {
            if let Ok(p) = usize::try_from(self.stope_period[k]) {
                s.development_metres[p] += self.stopes.drive_metres[k];
                s.hoisting_tonnes[p] += self.stopes.tonnes[k];
                s.stope_cost[p] += mine[k];
                active[lvl[k] * tt + p] += 1;
            }
            if let Ok(f) = usize::try_from(self.fill_period[k]) {
                s.backfill_m3[f] += self.stopes.backfill_m3[k];
                s.backfill_cost[f] += fill[k];
            }
        }
        for t in 0..tt {
            for l in 0..nl {
                let a = active[l * tt + t];
                s.active_levels[t] += u32::from(a > 0);
                s.max_active_stopes[t] = s.max_active_stopes[t].max(a);
            }
        }
        Ok(s)
    }

    /// Rechecks level order and access, fill after mining, stope arcs with cure lags, the
    /// period limits, the routing balances, the NPV, and the LP bound. Returns the worst
    /// relative routing balance error; `SolverError` names the first broken invariant.
    pub fn verify(&self) -> Result<f64> {
        let fail = |msg: String| Err(SchedulingError::SolverError(msg));
        let (tt, m, nl) = (
            self.num_periods(),
            self.num_stopes(),
            self.levels.num_levels(),
        );
        if self.stope_period.len() != m
            || self.fill_period.len() != m
            || self.is_primary.len() != m
            || self.level_open_period.len() != nl
        {
            return fail("schedule arrays disagree in length".into());
        }
        let lvl = self.level_index()?;
        let lpreds = self.levels.predecessors()?;
        let caps = self.capacity.limits(tt)?;
        let id = |k: usize| self.stopes.stope_id[k];
        for l in 0..nl {
            let o = self.level_open_period[l];
            if o < -1 || o >= tt as i32 {
                return fail(format!(
                    "level {} opens in period {o}, outside the horizon",
                    self.levels.level_id[l]
                ));
            }
            if o < 0 {
                continue;
            }
            for &p in &lpreds[l] {
                let op = self.level_open_period[p];
                if op < 0 || op > o {
                    return fail(format!(
                        "level {} opens in period {o} before its predecessor level {} (period {op})",
                        self.levels.level_id[l], self.levels.level_id[p]
                    ));
                }
            }
        }
        for k in 0..m {
            let (p, f) = (self.stope_period[k], self.fill_period[k]);
            if p < 0 {
                if p != -1 || f != -1 {
                    return fail(format!(
                        "stope {} is not mined but has periods ({p}, {f})",
                        id(k)
                    ));
                }
                continue;
            }
            if p >= tt as i32 || f <= p || f >= tt as i32 {
                return fail(format!(
                    "stope {} is mined in period {p} and filled in period {f}",
                    id(k)
                ));
            }
            let o = self.level_open_period[lvl[k]];
            if o < 0 || o > p {
                return fail(format!(
                    "stope {} is mined in period {p} but its level {} opens in period {o}",
                    id(k),
                    self.stopes.level[k]
                ));
            }
        }
        let tau = cumulative_years(&self.horizon.period_years);
        for &(s, pr, lag) in &self.arcs {
            let (s, pr) = (s as usize, pr as usize);
            let ps = self.stope_period[s];
            if ps >= 0 {
                let fp = self.fill_period[pr];
                let days = self.stopes.cure_lag_days.as_ref().map(|d| d[pr]);
                let ok = usize::try_from(fp)
                    .ok()
                    .and_then(|f| earliest_after_fill(&tau, f, lag, days))
                    .is_some_and(|need| (ps as usize) >= need);
                if !ok {
                    return fail(format!(
                        "stope {} is mined in period {ps} before stope {} is filled (period {fp}) and cured ({lag} periods)",
                        id(s),
                        id(pr)
                    ));
                }
            }
        }
        let sum = self.summary()?;
        for t in 0..tt {
            for (name, used, cap) in [
                ("development_metres", sum.development_metres[t], caps[t]),
                ("hoisting_tonnes", sum.hoisting_tonnes[t], caps[tt + t]),
                ("backfill_m3", sum.backfill_m3[t], caps[2 * tt + t]),
            ] {
                if !fits(0.0, used, cap) {
                    return fail(format!(
                        "{name} in period {t} is {used}, above the limit {cap}"
                    ));
                }
            }
            for (name, used, limit) in [
                (
                    "levels opened",
                    sum.levels_opened[t],
                    self.levels.max_levels_opened_per_period,
                ),
                (
                    "active stopes on one level",
                    sum.max_active_stopes[t],
                    self.capacity.max_active_stopes_per_level,
                ),
                (
                    "active levels",
                    sum.active_levels[t],
                    self.max_active_levels_per_period,
                ),
            ] {
                if limit.is_some_and(|n| used > n) {
                    return fail(format!(
                        "{name} in period {t} is {used}, above the limit {}",
                        limit.unwrap()
                    ));
                }
            }
        }
        if self.routing.period != self.stope_period {
            return fail("the routing periods differ from the stope periods".into());
        }
        let worst = self.routing.verify_balance()?;
        let (mine, fill) = self.stopes.costs(self.drive_cost_per_m);
        let npv = self.routing.v_bin
            + underground_value(
                &self.horizon.economic_df,
                &mine,
                &fill,
                &self.levels.capital_cost,
                &self.sched(),
            );
        if (npv - self.npv).abs() > 1e-6 * npv.abs().max(1.0) {
            return fail(format!(
                "npv {} differs from the recomputed {npv}",
                self.npv
            ));
        }
        if self.npv > self.lp_upper_bound + 1e-6 * self.lp_upper_bound.abs().max(1.0) {
            return fail(format!(
                "npv {} is above the LP upper bound {}",
                self.npv, self.lp_upper_bound
            ));
        }
        Ok(worst)
    }
}

impl_json!(
    UndergroundStrategicSchedule,
    "UndergroundStrategicSchedule",
    |s| s.verify().map(|_| ())
);

/// An integer schedule: mining, fill, and level opening periods (-1 none).
#[derive(Clone, Debug, PartialEq)]
struct Sched {
    p: Vec<i32>,
    f: Vec<i32>,
    o: Vec<i32>,
}

struct Inst {
    tt: usize,
    df: Vec<f64>,
    tau: Vec<f64>,
    cure_lag_days: Option<Vec<f64>>,
    m: usize,
    nl: usize,
    level_of: Vec<usize>,
    tonnes: Vec<f64>,
    drive: Vec<f64>,
    fill_m3: Vec<f64>,
    stope_cost: Vec<f64>,
    fill_cost: Vec<f64>,
    capital: Vec<f64>,
    access: Vec<f64>,
    /// Level predecessors in flat CSR.
    level_pred_off: Vec<u32>,
    level_pred_id: Vec<u32>,
    /// Stopes grouped by level in flat CSR.
    level_stope_off: Vec<u32>,
    level_stope_id: Vec<u32>,
    /// Stope predecessors in flat CSR.
    pred_off: Vec<u32>,
    pred_id: Vec<u32>,
    pred_lag: Vec<u16>,
    /// Stope successors in flat CSR.
    succ_off: Vec<u32>,
    succ_id: Vec<u32>,
    succ_lag: Vec<u16>,
    order: Vec<usize>,
    pos: Vec<u32>,
    dev: Vec<f64>,
    hoist: Vec<f64>,
    fill: Vec<f64>,
    total_caps: [f64; 3],
    max_stopes: Option<u32>,
    max_levels: Option<u32>,
    max_open: Option<u32>,
    /// Levels, each after the levels that wait on it.
    level_order: Vec<usize>,
    /// First period each level can be open and each stope mined in, T for never.
    open_from: Vec<usize>,
    mine_from: Vec<usize>,
    /// Destinations, and the undiscounted value of each stope there, `k * nd + d`.
    nd: usize,
    value: Vec<f64>,
    /// Destinations of each stope, best value first, flat `k * nd + rank`.
    sinks: Vec<u32>,
    /// Upper limits on what destinations receive, transposed to contiguous SoA:
    /// `limit_use[(k * nd + d) * nlimits + c]` and `limit_upper[t * nlimits + c]`.
    /// Blending bounds occupy `tonnages..nlimits`.
    nlimits: usize,
    tonnages: usize,
    limit_use: Vec<f64>,
    limit_upper: Vec<f64>,
    /// Precomputed blending sort key `blend_need[t * m + k]` when `tonnages < nlimits`.
    blend_need: Vec<f64>,
    /// Static closure graph over `M + NL` nodes (`0..m` stopes, `m..m + nl` levels).
    closure_graph: PrecedenceGraph,
}

/// Temporary destination limit representation built from `Model` before transposing to SoA.
struct SinkLimit {
    use_: Vec<f64>,
    upper: Vec<f64>,
}

impl SinkLimit {
    /// The blending bounds without a penalty, one entry for each value a bound takes.
    fn blends(model: &Model) -> Vec<Self> {
        let (m, nd) = (model.n(), model.nd());
        let mut out = Vec::new();
        for b in model.blends.iter().filter(|b| b.penalty.is_none()) {
            for (bound, sign) in [(&b.upper, 1.0), (&b.lower, -1.0)] {
                let mut values: Vec<f64> = bound.iter().flatten().copied().collect();
                values.sort_by(f64::total_cmp);
                values.dedup();
                for g in values {
                    let mut use_ = vec![0.0; m * nd];
                    for k in 0..m {
                        use_[k * nd + b.dest] = sign * model.tonnes[k] * (model.attrs[b.q][k] - g);
                    }
                    let room = |&at: &Option<f64>| if at == Some(g) { 0.0 } else { f64::INFINITY };
                    out.push(Self {
                        use_,
                        upper: bound.iter().map(room).collect(),
                    });
                }
            }
        }
        out
    }

    /// The limits on tonnes and metal that concern destinations, not stockpiles.
    fn tonnages(model: &Model) -> Vec<Self> {
        let (m, nd) = (model.n(), model.nd());
        model
            .caps
            .iter()
            .filter(|cap| {
                !matches!(cap.kind, CapKind::Pile(_)) && cap.upper.iter().any(|u| u.is_finite())
            })
            .map(|cap| {
                let mut use_ = vec![0.0; m * nd];
                for k in 0..m {
                    for d in 0..nd {
                        use_[k * nd + d] = match cap.kind {
                            CapKind::Total => model.tonnes[k],
                            CapKind::Dest(e) if e == d => model.tonnes[k],
                            CapKind::Metal(q) if model.dests[d].kind.is_processing() => {
                                model.tonnes[k] * model.attrs[q][k]
                            }
                            _ => 0.0,
                        };
                    }
                }
                Self {
                    use_,
                    upper: cap.upper.clone(),
                }
            })
            .collect()
    }
}

impl Inst {
    #[allow(clippy::too_many_arguments)]
    fn new(
        tt: usize,
        df: Vec<f64>,
        tau: Vec<f64>,
        cure_lag_days: Option<Vec<f64>>,
        m: usize,
        nl: usize,
        level_of: Vec<usize>,
        tonnes: Vec<f64>,
        drive: Vec<f64>,
        fill_m3: Vec<f64>,
        stope_cost: Vec<f64>,
        fill_cost: Vec<f64>,
        capital: Vec<f64>,
        access: Vec<f64>,
        level_preds_vec: &[Vec<usize>],
        preds_vec: &[Vec<(usize, u16)>],
        succs_vec: &[Vec<(usize, u16)>],
        order: Vec<usize>,
        dev: Vec<f64>,
        hoist: Vec<f64>,
        fill: Vec<f64>,
        max_stopes: Option<u32>,
        max_levels: Option<u32>,
        max_open: Option<u32>,
        nd: usize,
        value: Vec<f64>,
        sinks: Vec<u32>,
        tonnage_limits: Vec<SinkLimit>,
        blend_limits: Vec<SinkLimit>,
    ) -> Self {
        let mut level_pred_off = Vec::with_capacity(nl + 1);
        let lp_total: usize = level_preds_vec.iter().map(Vec::len).sum();
        let mut level_pred_id = Vec::with_capacity(lp_total);
        level_pred_off.push(0u32);
        for list in level_preds_vec {
            for &p in list {
                level_pred_id.push(p as u32);
            }
            level_pred_off.push(level_pred_id.len() as u32);
        }

        let mut level_counts = vec![0u32; nl];
        for &l in &level_of {
            level_counts[l] += 1;
        }
        let mut level_stope_off = Vec::with_capacity(nl + 1);
        level_stope_off.push(0u32);
        for &c in &level_counts {
            level_stope_off.push(level_stope_off[level_stope_off.len() - 1] + c);
        }
        let mut level_stope_at = level_stope_off[..nl].to_vec();
        let mut level_stope_id = vec![0u32; m];
        for (k, &l) in level_of.iter().enumerate() {
            let idx = level_stope_at[l] as usize;
            level_stope_id[idx] = k as u32;
            level_stope_at[l] += 1;
        }

        let mut pred_off = Vec::with_capacity(m + 1);
        let pred_total: usize = preds_vec.iter().map(Vec::len).sum();
        let mut pred_id = Vec::with_capacity(pred_total);
        let mut pred_lag = Vec::with_capacity(pred_total);
        pred_off.push(0u32);
        for list in preds_vec {
            for &(j, lag) in list {
                pred_id.push(j as u32);
                pred_lag.push(lag);
            }
            pred_off.push(pred_id.len() as u32);
        }

        let mut succ_off = Vec::with_capacity(m + 1);
        let succ_total: usize = succs_vec.iter().map(Vec::len).sum();
        let mut succ_id = Vec::with_capacity(succ_total);
        let mut succ_lag = Vec::with_capacity(succ_total);
        succ_off.push(0u32);
        for list in succs_vec {
            for &(s, lag) in list {
                succ_id.push(s as u32);
                succ_lag.push(lag);
            }
            succ_off.push(succ_id.len() as u32);
        }

        let mut pos = vec![0u32; m];
        for (i, &k) in order.iter().enumerate() {
            pos[k] = i as u32;
        }

        let total_caps = [dev.iter().sum(), hoist.iter().sum(), fill.iter().sum()];

        // Transpose limits into contiguous SoA: `limit_use[(k*nd + d)*nlimits + c]`,
        // `limit_upper[t*nlimits + c]`.
        let tonnages = tonnage_limits.len();
        let limits: Vec<SinkLimit> = tonnage_limits.into_iter().chain(blend_limits).collect();
        let nlimits = limits.len();
        let mut limit_use = vec![0.0; m * nd * nlimits];
        let mut limit_upper = vec![0.0; tt * nlimits];
        for (c, lim) in limits.iter().enumerate() {
            for kd in 0..m * nd {
                limit_use[kd * nlimits + c] = lim.use_[kd];
            }
            for t in 0..tt {
                limit_upper[t * nlimits + c] = lim.upper[t];
            }
        }

        let mut blend_need = if tonnages < nlimits {
            vec![0.0; tt * m]
        } else {
            Vec::new()
        };
        if tonnages < nlimits {
            for t in 0..tt {
                for k in 0..m {
                    let mut sum = 0.0;
                    for c in tonnages..nlimits {
                        if limit_upper[t * nlimits + c].is_finite() {
                            for d in 0..nd {
                                sum += limit_use[(k * nd + d) * nlimits + c];
                            }
                        }
                    }
                    blend_need[t * m + k] = sum;
                }
            }
        }

        // Static closure graph over M + NL nodes (`0..m` stopes, `m..m+nl` levels).
        let mut closure_arcs = Vec::with_capacity(m + pred_total + lp_total);
        for k in 0..m {
            closure_arcs.push((k as u32, (m + level_of[k]) as u32));
            for &j in &pred_id[pred_off[k] as usize..pred_off[k + 1] as usize] {
                closure_arcs.push((k as u32, j));
            }
        }
        for l in 0..nl {
            for &p in &level_pred_id[level_pred_off[l] as usize..level_pred_off[l + 1] as usize] {
                closure_arcs.push(((m + l) as u32, m as u32 + p));
            }
        }
        let closure_graph = PrecedenceGraph::from_arcs((m + nl) as u32, closure_arcs)
            .expect("the strategic stope + level network is acyclic");

        let mut inst = Self {
            tt,
            df,
            tau,
            cure_lag_days,
            m,
            nl,
            level_of,
            tonnes,
            drive,
            fill_m3,
            stope_cost,
            fill_cost,
            capital,
            access,
            level_pred_off,
            level_pred_id,
            level_stope_off,
            level_stope_id,
            pred_off,
            pred_id,
            pred_lag,
            succ_off,
            succ_id,
            succ_lag,
            order,
            pos,
            dev,
            hoist,
            fill,
            total_caps,
            max_stopes,
            max_levels,
            max_open,
            level_order: Vec::new(),
            open_from: Vec::new(),
            mine_from: Vec::new(),
            nd,
            value,
            sinks,
            nlimits,
            tonnages,
            limit_use,
            limit_upper,
            blend_need,
            closure_graph,
        };
        inst.set_windows();
        inst
    }

    #[inline]
    fn level_preds(&self, l: usize) -> &[u32] {
        &self.level_pred_id[self.level_pred_off[l] as usize..self.level_pred_off[l + 1] as usize]
    }

    #[inline]
    fn level_stopes(&self, l: usize) -> &[u32] {
        &self.level_stope_id[self.level_stope_off[l] as usize..self.level_stope_off[l + 1] as usize]
    }

    #[inline]
    fn pred_range(&self, k: usize) -> Range<usize> {
        self.pred_off[k] as usize..self.pred_off[k + 1] as usize
    }

    #[inline]
    fn pred_ids(&self, k: usize) -> &[u32] {
        &self.pred_id[self.pred_range(k)]
    }

    #[inline]
    fn succ_range(&self, k: usize) -> Range<usize> {
        self.succ_off[k] as usize..self.succ_off[k + 1] as usize
    }

    #[inline]
    fn succ_ids(&self, k: usize) -> &[u32] {
        &self.succ_id[self.succ_range(k)]
    }

    #[inline]
    fn sinks_of(&self, k: usize) -> &[u32] {
        &self.sinks[k * self.nd..(k + 1) * self.nd]
    }

    #[inline]
    fn earliest_after_fill(
        &self,
        pred_stope: usize,
        fill_t: usize,
        fixed_lag: u16,
    ) -> Option<usize> {
        let days = self.cure_lag_days.as_ref().map(|d| d[pred_stope]);
        earliest_after_fill(&self.tau, fill_t, fixed_lag, days)
    }

    #[inline]
    fn latest_fill_for_mine(
        &self,
        pred_stope: usize,
        mine_t: usize,
        fixed_lag: u16,
    ) -> Option<usize> {
        let days = self.cure_lag_days.as_ref().map(|d| d[pred_stope]);
        latest_fill_for_mine(&self.tau, mine_t, fixed_lag, days)
    }

    /// Fills `level_order`, `open_from`, and `mine_from`. A level needs its ancestors open,
    /// and the opening and development limits say how soon that many can be.
    fn set_windows(&mut self) {
        let (tt, nl) = (self.tt, self.nl);
        let order = kahn_order(
            nl,
            |l| self.level_preds(l).iter().map(|&p| p as usize),
            true,
        )
        .expect("acyclic");
        self.open_from = vec![tt; nl];
        for &l in order.iter().rev() {
            let (mut with, mut stack, mut count, mut metres) =
                (vec![false; nl], vec![l], 0usize, 0.0);
            while let Some(j) = stack.pop() {
                if !with[j] {
                    with[j] = true;
                    count += 1;
                    metres += self.access[j];
                    for &p in self.level_preds(j) {
                        stack.push(p as usize);
                    }
                }
            }
            let mut room = 0.0;
            let developed = self.dev.iter().position(|u| {
                room += u + CAP_TOL * u.max(1.0);
                metres <= room
            });
            self.open_from[l] = self
                .level_preds(l)
                .iter()
                .map(|&p| self.open_from[p as usize])
                .chain(self.max_open.map(|n| count.div_ceil(n as usize) - 1))
                .fold(developed.unwrap_or(tt), usize::max)
                .min(tt);
        }
        self.level_order = order;
        self.mine_from = vec![tt; self.m];
        for &k in &self.order {
            let mut t = self.open_from[self.level_of[k]];
            for e in self.pred_range(k) {
                let j = self.pred_id[e] as usize;
                let lag = self.pred_lag[e];
                if self.mine_from[j] + 1 >= tt {
                    t = tt;
                    break;
                }
                let next = self
                    .earliest_after_fill(j, self.mine_from[j] + 1, lag)
                    .unwrap_or(tt);
                t = t.max(next);
            }
            // The fill needs a period after the stope's.
            if t + 1 < tt {
                self.mine_from[k] = t;
            }
        }
    }

    fn empty(&self) -> Sched {
        Sched {
            p: vec![-1; self.m],
            f: vec![-1; self.m],
            o: vec![-1; self.nl],
        }
    }

    /// Earliest mining period of stope `k` given predecessor fill periods in `s`, or `None` if a
    /// predecessor is unscheduled or the earliest period is past the horizon.
    #[inline]
    fn earliest_mine(&self, s: &Sched, k: usize) -> Option<usize> {
        let mut early = self.mine_from[k];
        for e in self.pred_range(k) {
            let j = self.pred_id[e] as usize;
            let fj = s.f[j];
            if fj < 0 {
                return None;
            }
            let next = self.earliest_after_fill(j, fj as usize, self.pred_lag[e])?;
            early = early.max(next);
        }
        (early < self.tt).then_some(early)
    }

    /// Closes every level that no mined stope needs, directly or through the level order.
    fn close_unused(&self, s: &mut Sched) {
        let mut need = vec![false; self.nl];
        let mut stack: Vec<usize> = (0..self.m)
            .filter(|&k| s.p[k] >= 0)
            .map(|k| self.level_of[k])
            .collect();
        while let Some(l) = stack.pop() {
            if !need[l] {
                need[l] = true;
                for &p in self.level_preds(l) {
                    stack.push(p as usize);
                }
            }
        }
        for (o, &n) in s.o.iter_mut().zip(&need) {
            if !n {
                *o = -1;
            }
        }
    }

    /// The schedule without level `l`, the levels after it, and every stope they carry or
    /// that waits on a dropped stope.
    fn without_level(&self, s: &Sched, l: usize) -> Sched {
        let mut gone = vec![false; self.nl];
        gone[l] = true;
        // `level_order` puts successors before predecessors, so reversing visits predecessors first.
        for &j in self.level_order.iter().rev() {
            gone[j] |= self.level_preds(j).iter().any(|&p| gone[p as usize]);
        }
        let mut out = s.clone();
        for &k in &self.order {
            if out.p[k] >= 0
                && (gone[self.level_of[k]]
                    || self.pred_ids(k).iter().any(|&j| out.p[j as usize] < 0))
            {
                (out.p[k], out.f[k]) = (-1, -1);
            }
        }
        for (o, &g) in out.o.iter_mut().zip(&gone) {
            if g {
                *o = -1;
            }
        }
        self.close_unused(&mut out);
        out
    }
}

/// Computes `dst[i] += alpha * src[i]`, using runtime-detected AVX2+FMA when `len >= 4`.
#[inline]
fn axpy_slice(dst: &mut [f64], src: &[f64], alpha: f64) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    if dst.len() >= 4
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
    {
        // SAFETY: AVX2 and FMA verified by runtime feature detection; slices have equal length.
        unsafe { axpy_avx2_fma(dst, src, alpha) };
        return;
    }
    for (y, &x) in dst.iter_mut().zip(src) {
        *y += alpha * x;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_avx2_fma(dst: &mut [f64], src: &[f64], alpha: f64) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let a = _mm256_set1_pd(alpha);
    let mut i = 0;
    while i + 4 <= n {
        let y = unsafe { _mm256_loadu_pd(dst.as_ptr().add(i)) };
        let x = unsafe { _mm256_loadu_pd(src.as_ptr().add(i)) };
        let res = _mm256_fmadd_pd(a, x, y);
        unsafe { _mm256_storeu_pd(dst.as_mut_ptr().add(i), res) };
        i += 4;
    }
    while i < n {
        dst[i] += alpha * src[i];
        i += 1;
    }
}

enum Step {
    /// A level opened, and the period it was open from before.
    Open(usize, i32),
    Mine(usize),
}

/// Finish-to-start placement with running totals. Every change goes to `log`, so a group of
/// stopes that does not fit can be taken out again.
struct Builder<'a> {
    inst: &'a Inst,
    s: Sched,
    dev: Vec<f64>,
    hoist: Vec<f64>,
    fill: Vec<f64>,
    opened: Vec<u32>,
    active: Vec<u32>,
    levels_active: Vec<u32>,
    /// Use of each destination limit, transposed `t * nlimits + c`.
    load: Vec<f64>,
    /// Share of each stope sent to each destination, `k * nd + d`.
    route: Vec<f64>,
    /// Running limit usage already sent across earlier destinations inside `send`.
    sent: Vec<f64>,
    log: Vec<Step>,
    due: Vec<usize>,
}

impl<'a> Builder<'a> {
    fn new(inst: &'a Inst) -> Self {
        let tt = inst.tt;
        Self {
            inst,
            s: inst.empty(),
            dev: vec![0.0; tt],
            hoist: vec![0.0; tt],
            fill: vec![0.0; tt],
            opened: vec![0; tt],
            active: vec![0; inst.nl * tt],
            levels_active: vec![0; tt],
            load: vec![0.0; tt * inst.nlimits],
            route: vec![0.0; inst.m * inst.nd],
            sent: vec![0.0; inst.nlimits],
            log: Vec::with_capacity(inst.m + inst.nl),
            due: vec![usize::MAX; inst.nl],
        }
    }

    fn reset(&mut self) {
        self.s.p.fill(-1);
        self.s.f.fill(-1);
        self.s.o.fill(-1);
        self.dev.fill(0.0);
        self.hoist.fill(0.0);
        self.fill.fill(0.0);
        self.opened.fill(0);
        self.active.fill(0);
        self.levels_active.fill(0);
        self.load.fill(0.0);
        self.route.fill(0.0);
        self.log.clear();
    }

    fn undo(&mut self, mark: usize) {
        while self.log.len() > mark {
            match self.log.pop() {
                Some(Step::Open(l, before)) => self.move_level(l, before),
                Some(Step::Mine(k)) => self.book(k, -1.0),
                None => break,
            }
        }
    }

    /// Opens level `l` in period `to` (-1 for never) without any check.
    fn move_level(&mut self, l: usize, to: i32) {
        for (o, sign) in [(self.s.o[l], -1.0), (to, 1.0)] {
            if let Ok(o) = usize::try_from(o) {
                self.dev[o] += sign * self.inst.access[l];
                self.opened[o] = self.opened[o].wrapping_add_signed(sign as i32);
            }
        }
        self.s.o[l] = to;
    }

    /// Adds (`sign` 1) or removes (-1) what the destinations receive from stope `k`.
    fn ship(&mut self, k: usize, t: usize, sign: f64) {
        let nlimits = self.inst.nlimits;
        if nlimits == 0 {
            return;
        }
        let nd = self.inst.nd;
        let route_base = k * nd;
        let load_t = &mut self.load[t * nlimits..(t + 1) * nlimits];
        for d in 0..nd {
            let r = self.route[route_base + d];
            if r == 0.0 {
                continue;
            }
            let use_kd =
                &self.inst.limit_use[(route_base + d) * nlimits..(route_base + d + 1) * nlimits];
            axpy_slice(load_t, use_kd, sign * r);
        }
    }

    /// Routes the stopes of every period again under the blending bounds, those that make most
    /// room for others first. What no destination takes earns nothing. Returns whether every
    /// mined stope was routed under all limits.
    fn blend(&mut self, buckets: &mut [Vec<(f64, usize)>]) -> bool {
        let (inst, nd, m, nlimits) = (self.inst, self.inst.nd, self.inst.m, self.inst.nlimits);
        for b in buckets.iter_mut() {
            b.clear();
        }
        for k in 0..m {
            let p = self.s.p[k];
            if p >= 0 {
                let t = p as usize;
                buckets[t].push((inst.blend_need[t * m + k], k));
            }
        }
        let mut all_routed = true;
        for t in 0..inst.tt {
            self.load[t * nlimits..(t + 1) * nlimits].fill(0.0);
            let here = &mut buckets[t];
            if here.is_empty() {
                continue;
            }
            here.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            for i in 0..here.len() {
                let k = here[i].1;
                if self.send(k, t, nlimits).is_none() {
                    self.route[k * nd..(k + 1) * nd].fill(0.0);
                    all_routed = false;
                }
                self.ship(k, t, 1.0);
            }
        }
        all_routed
    }

    /// Adds (`sign` 1) or removes (-1) what stope `k` uses in its periods.
    fn book(&mut self, k: usize, sign: f64) {
        let inst = self.inst;
        let (tt, l) = (inst.tt, inst.level_of[k]);
        let (t, f) = (self.s.p[k] as usize, self.s.f[k] as usize);
        self.dev[t] += sign * inst.drive[k];
        self.hoist[t] += sign * inst.tonnes[k];
        self.fill[f] += sign * inst.fill_m3[k];
        self.ship(k, t, sign);
        let active = &mut self.active[l * tt + t];
        if sign > 0.0 {
            *active += 1;
            self.levels_active[t] += u32::from(*active == 1);
        } else {
            *active -= 1;
            self.levels_active[t] -= u32::from(*active == 0);
            (self.s.p[k], self.s.f[k]) = (-1, -1);
        }
    }

    #[inline]
    fn can_open(&self, l: usize, o: usize) -> bool {
        self.inst.max_open.is_none_or(|n| self.opened[o] < n)
            && fits(self.dev[o], self.inst.access[l], self.inst.dev[o])
    }

    /// Opens level `l` by period `t`, and the levels it needs, each as late as the limits
    /// allow. They need not open together: a chain of levels longer than the opening limit
    /// spreads over the periods before `t`.
    fn open_by(&mut self, l: usize, t: usize) -> bool {
        let inst = self.inst;
        if usize::try_from(self.s.o[l]).is_ok_and(|o| o <= t) {
            return true;
        }
        let mark = self.log.len();
        self.due.fill(usize::MAX);
        self.due[l] = t;
        for &j in &inst.level_order {
            let (due, before) = (self.due[j], self.s.o[j]);
            if due == usize::MAX || usize::try_from(before).is_ok_and(|o| o <= due) {
                continue;
            }
            let Some(open) = (inst.open_from[j]..=due)
                .rev()
                .find(|&o| self.can_open(j, o))
            else {
                self.undo(mark);
                return false;
            };
            self.move_level(j, open as i32);
            self.log.push(Step::Open(j, before));
            for &p in inst.level_preds(j) {
                let p = p as usize;
                self.due[p] = self.due[p].min(open);
            }
        }
        true
    }

    /// The value of stope `k` mined in period `t`, sent to its best destinations with room.
    /// None when they cannot take all of it under the first `rows` limits. Leaves the shares in
    /// `route`.
    fn send(&mut self, k: usize, t: usize, rows: usize) -> Option<f64> {
        let inst = self.inst;
        let nd = inst.nd;
        let nlimits = inst.nlimits;
        let route_base = k * nd;
        self.route[route_base..route_base + nd].fill(0.0);
        let upper_t = &inst.limit_upper[t * nlimits..t * nlimits + rows];
        let load_t = &self.load[t * nlimits..t * nlimits + rows];
        let mut left = 1.0;
        let mut value = 0.0;
        let mut first_assigned = true;
        for &d_u32 in inst.sinks_of(k) {
            let d = d_u32 as usize;
            let use_kd =
                &inst.limit_use[(route_base + d) * nlimits..(route_base + d) * nlimits + rows];
            let mut share: f64 = left;
            if first_assigned {
                for c in 0..rows {
                    let u = use_kd[c];
                    if u > 0.0 && upper_t[c].is_finite() {
                        share = share.min((upper_t[c] - load_t[c]) / u);
                    }
                }
            } else {
                for c in 0..rows {
                    let u = use_kd[c];
                    if u > 0.0 && upper_t[c].is_finite() {
                        share = share.min((upper_t[c] - load_t[c] - self.sent[c]) / u);
                    }
                }
            }
            if share > 1e-9 {
                self.route[route_base + d] = share;
                value += share * inst.value[route_base + d];
                left -= share;
                if left <= 1e-9 {
                    return Some(value);
                }
                if first_assigned {
                    for c in 0..rows {
                        self.sent[c] = share * use_kd[c];
                    }
                    first_assigned = false;
                } else {
                    axpy_slice(&mut self.sent[..rows], use_kd, share);
                }
            }
        }
        None
    }

    /// Mines stope `k` in period `t` when every limit allows it, filling it in the earliest
    /// period with room and opening (or advancing) its level as late as possible.
    fn try_place(&mut self, k: usize, t: usize) -> bool {
        let inst = self.inst;
        let (tt, l) = (inst.tt, inst.level_of[k]);
        let active = self.active[l * tt + t];
        if t + 1 >= tt
            || !fits(self.hoist[t], inst.tonnes[k], inst.hoist[t])
            || !fits(self.dev[t], inst.drive[k], inst.dev[t])
            || inst.max_stopes.is_some_and(|n| active >= n)
            || (active == 0 && inst.max_levels.is_some_and(|n| self.levels_active[t] >= n))
        {
            return false;
        }
        let Some(f) = (t + 1..tt).find(|&f| fits(self.fill[f], inst.fill_m3[k], inst.fill[f]))
        else {
            return false;
        };
        if self.send(k, t, inst.tonnages).is_none() {
            return false;
        }
        self.dev[t] += inst.drive[k];
        let open = self.open_by(l, t);
        self.dev[t] -= inst.drive[k];
        if !open {
            return false;
        }
        (self.s.p[k], self.s.f[k]) = (t as i32, f as i32);
        self.book(k, 1.0);
        self.log.push(Step::Mine(k));
        true
    }

    /// Places stope `k` in the first period that pays its best value, or in the one that pays
    /// most where the destinations fill up.
    fn place(&mut self, k: usize) -> bool {
        let inst = self.inst;
        let Some(early) = inst.earliest_mine(&self.s, k) else {
            return false;
        };
        let top = inst
            .sinks_of(k)
            .first()
            .map_or(0.0, |&d| inst.value[k * inst.nd + d as usize]);
        let mut best: Option<(f64, usize)> = None;
        for t in early..inst.tt {
            if let Some((v, at)) = best
                && (top <= 0.0 || v >= inst.df[t] * top)
            {
                return self.try_place(k, at);
            }
            let mark = self.log.len();
            if self.try_place(k, t) {
                let value = self.routed_value(k);
                if value >= top * (1.0 - 1e-9) && best.is_none() {
                    return true;
                }
                if best.is_none_or(|(v, _)| inst.df[t] * value > v) {
                    best = Some((inst.df[t] * value, t));
                }
                self.undo(mark);
            }
        }
        best.is_some_and(|(_, at)| self.try_place(k, at))
    }

    /// Undiscounted routing value of stope `k` under its current `route` shares.
    #[inline]
    fn routed_value(&self, k: usize) -> f64 {
        let nd = self.inst.nd;
        self.route[k * nd..(k + 1) * nd]
            .iter()
            .zip(&self.inst.value[k * nd..])
            .map(|(x, v)| x * v)
            .sum()
    }

    /// Discounted value of mining and filling stope `k` as placed.
    #[inline]
    fn stope_value(&self, k: usize) -> f64 {
        let inst = self.inst;
        let (p, f) = (self.s.p[k] as usize, self.s.f[k] as usize);
        inst.df[p] * (self.routed_value(k) - inst.stope_cost[k]) - inst.df[f] * inst.fill_cost[k]
    }

    fn current_value(&self) -> f64 {
        let inst = self.inst;
        let stopes: f64 = (0..inst.m)
            .filter(|&k| self.s.p[k] >= 0)
            .map(|k| self.stope_value(k))
            .sum();
        let levels: f64 = (0..inst.nl)
            .filter(|&l| self.s.o[l] >= 0)
            .map(|l| inst.df[self.s.o[l] as usize] * inst.capital[l])
            .sum();
        stopes - levels
    }
}

/// Reusable per-chain workspace for zero-allocation strategic list scheduling and closure.
struct StrategicWorkspace<'a> {
    b: Builder<'a>,
    seen: Vec<u32>,
    stamp: u32,
    group: Vec<usize>,
    due_opt: Vec<Option<i32>>,
    weights: Vec<f64>,
    pf: Option<PseudoflowWorkspace>,
    buckets: Vec<Vec<(f64, usize)>>,
    saved_s: Sched,
    saved_dev: Vec<f64>,
    saved_fill: Vec<f64>,
    saved_opened: Vec<u32>,
    saved_route: Vec<f64>,
}

impl<'a> StrategicWorkspace<'a> {
    fn new(inst: &'a Inst) -> Self {
        let has_blend = inst.tonnages < inst.nlimits;
        Self {
            b: Builder::new(inst),
            seen: vec![0u32; inst.m],
            stamp: 0,
            group: Vec::with_capacity(inst.m),
            due_opt: vec![None; inst.nl],
            weights: vec![-1.0; inst.m + inst.nl],
            pf: None,
            buckets: if has_blend {
                vec![Vec::new(); inst.tt]
            } else {
                Vec::new()
            },
            saved_s: if has_blend {
                inst.empty()
            } else {
                Sched {
                    p: Vec::new(),
                    f: Vec::new(),
                    o: Vec::new(),
                }
            },
            saved_dev: if has_blend {
                vec![0.0; inst.tt]
            } else {
                Vec::new()
            },
            saved_fill: if has_blend {
                vec![0.0; inst.tt]
            } else {
                Vec::new()
            },
            saved_opened: if has_blend {
                vec![0; inst.tt]
            } else {
                Vec::new()
            },
            saved_route: if has_blend {
                vec![0.0; inst.m * inst.nd]
            } else {
                Vec::new()
            },
        }
    }

    /// Drops the stopes and levels that lose value together (using the static closure graph
    /// and chain-local `PseudoflowWorkspace`), then puts off the openings and fills nothing
    /// waits for. Returns the value with the routing of `send`.
    fn finish(&mut self) -> f64 {
        let inst = self.b.inst;
        let (m, nl, tt) = (inst.m, inst.nl, inst.tt);
        let has_blend = inst.tonnages < inst.nlimits;
        let mut routed = if has_blend {
            self.b.blend(&mut self.buckets)
        } else {
            true
        };
        let saved_val = if has_blend && routed {
            self.saved_s.p.copy_from_slice(&self.b.s.p);
            self.saved_s.f.copy_from_slice(&self.b.s.f);
            self.saved_s.o.copy_from_slice(&self.b.s.o);
            self.saved_dev.copy_from_slice(&self.b.dev);
            self.saved_fill.copy_from_slice(&self.b.fill);
            self.saved_opened.copy_from_slice(&self.b.opened);
            self.saved_route.copy_from_slice(&self.b.route);
            Some(self.b.current_value())
        } else {
            None
        };
        loop {
            let mut any_stope = false;
            let mut any_pos = false;
            let mut any_nonpos = false;
            let mut min_sched = f64::INFINITY;
            let mut max_abs = 1.0_f64;
            for k in 0..m {
                if self.b.s.p[k] >= 0 {
                    let v = self.b.stope_value(k);
                    self.weights[k] = v;
                    any_stope = true;
                    any_pos |= v > 0.0;
                    any_nonpos |= v <= 0.0;
                    min_sched = min_sched.min(v);
                    max_abs = max_abs.max(v.abs());
                } else {
                    self.weights[k] = -1.0;
                }
            }
            if !any_stope {
                for l in 0..nl {
                    if self.b.s.o[l] >= 0 {
                        self.b.move_level(l, -1);
                    }
                }
                routed = true;
                break;
            }
            for l in 0..nl {
                if self.b.s.o[l] >= 0 {
                    let v = -inst.df[self.b.s.o[l] as usize] * inst.capital[l];
                    self.weights[m + l] = v;
                    any_pos |= v > 0.0;
                    any_nonpos |= v <= 0.0;
                    min_sched = min_sched.min(v);
                    max_abs = max_abs.max(v.abs());
                } else {
                    self.weights[m + l] = -1.0;
                }
            }
            if !any_pos {
                for k in 0..m {
                    if self.b.s.p[k] >= 0 {
                        self.b.book(k, -1.0);
                    }
                }
                for l in 0..nl {
                    if self.b.s.o[l] >= 0 {
                        self.b.move_level(l, -1);
                    }
                }
                if !has_blend {
                    break;
                }
                routed = self.b.blend(&mut self.buckets);
                continue;
            }
            if !any_nonpos && min_sched > 1e-9 * max_abs {
                break;
            }
            let tie = scaled_tie_threshold(&self.weights);
            let warm = self.pf.is_some();
            let pf = match &mut self.pf {
                Some(pf) => {
                    pf.warm_update_with(&inst.closure_graph, &self.weights, tie)
                        .expect("finite weights on static closure graph");
                    pf
                }
                none => none.insert(
                    PseudoflowWorkspace::with_tie_threshold(
                        &inst.closure_graph,
                        &self.weights,
                        tie,
                    )
                    .expect("finite weights on static closure graph"),
                ),
            };
            pf.solve_with_rule(&inst.closure_graph, SelectionRule::LowestLabel, warm, None)
                .expect("pseudoflow solve on static closure graph");
            let keep = pf.closure_mask(&inst.closure_graph);
            let mut dropped = false;
            for k in 0..m {
                if self.b.s.p[k] >= 0 && !keep[k] {
                    self.b.book(k, -1.0);
                    dropped = true;
                }
            }
            for l in 0..nl {
                if self.b.s.o[l] >= 0 && !keep[m + l] {
                    self.b.move_level(l, -1);
                }
            }
            if !has_blend || !dropped {
                break;
            }
            routed = self.b.blend(&mut self.buckets);
        }
        if let Some(v_before) = saved_val {
            let v_after = self.b.current_value();
            if !routed || v_before > v_after + 1e-9 * v_before.abs().max(1.0) {
                self.b.s.p.copy_from_slice(&self.saved_s.p);
                self.b.s.f.copy_from_slice(&self.saved_s.f);
                self.b.s.o.copy_from_slice(&self.saved_s.o);
                self.b.dev.copy_from_slice(&self.saved_dev);
                self.b.fill.copy_from_slice(&self.saved_fill);
                self.b.opened.copy_from_slice(&self.saved_opened);
                self.b.route.copy_from_slice(&self.saved_route);
            }
        }
        if self.b.s.p.iter().all(|&p| p < 0) {
            self.b.s.p.fill(-1);
            self.b.s.f.fill(-1);
            self.b.s.o.fill(-1);
            return 0.0;
        }
        self.due_opt.fill(None);
        for k in 0..m {
            let p = self.b.s.p[k];
            if p >= 0 {
                let d = &mut self.due_opt[inst.level_of[k]];
                *d = Some(d.map_or(p, |t: i32| t.min(p)));
            }
        }
        for &l in &inst.level_order {
            let now = self.b.s.o[l];
            if now < 0 {
                continue;
            }
            let to = match self.due_opt[l] {
                None => -1,
                Some(due) => (now + 1..=due)
                    .rev()
                    .find(|&o| self.b.can_open(l, o as usize))
                    .unwrap_or(now),
            };
            self.b.move_level(l, to);
            if to >= 0 {
                for &p in inst.level_preds(l) {
                    let p = p as usize;
                    self.due_opt[p] = Some(self.due_opt[p].map_or(to, |t: i32| t.min(to)));
                }
            }
        }
        for &k in inst.order.iter().rev() {
            if self.b.s.p[k] < 0 {
                continue;
            }
            let now = self.b.s.f[k] as usize;
            let mut due = tt - 1;
            for e in inst.succ_range(k) {
                let s = inst.succ_id[e] as usize;
                let ps = self.b.s.p[s];
                if ps >= 0 {
                    let latest = inst
                        .latest_fill_for_mine(k, ps as usize, inst.succ_lag[e])
                        .expect("feasible schedule satisfies cure lag");
                    due = due.min(latest);
                }
            }
            if let Some(f) = (now + 1..=due)
                .rev()
                .find(|&f| fits(self.b.fill[f], inst.fill_m3[k], inst.fill[f]))
            {
                self.b.fill[now] -= inst.fill_m3[k];
                self.b.fill[f] += inst.fill_m3[k];
                self.b.s.f[k] = f as i32;
            }
        }
        self.b.current_value()
    }

    /// Serial list schedule executed inside this reusable workspace.
    fn list_schedule(&mut self, order: &[u32]) -> f64 {
        let inst = self.b.inst;
        self.b.reset();
        for &target in order {
            let target = target as usize;
            if self.b.s.p[target] >= 0 {
                continue;
            }
            let st = next_stamp(&mut self.seen, &mut self.stamp);
            self.group.clear();
            self.group.push(target);
            self.seen[target] = st;
            let mut head = 0;
            while head < self.group.len() {
                let u = self.group[head];
                head += 1;
                for &j in inst.pred_ids(u) {
                    let j = j as usize;
                    if self.seen[j] != st && self.b.s.p[j] < 0 {
                        self.seen[j] = st;
                        self.group.push(j);
                    }
                }
            }
            self.group.sort_unstable_by_key(|&k| inst.pos[k]);
            let mark = self.b.log.len();
            let mut ok = true;
            for i in 0..self.group.len() {
                if !self.b.place(self.group[i]) {
                    ok = false;
                    break;
                }
            }
            if !ok {
                self.b.undo(mark);
            }
        }
        self.finish()
    }
}

/// Places the selected stopes in topological order, least priority first, each from its
/// start period on (then earlier), and closes unused levels.
fn construct(inst: &Inst, select: &[bool], start: &[usize], prio: &[f64]) -> Sched {
    let mut b = Builder::new(inst);
    let mut indeg: Vec<u32> = (0..inst.m)
        .map(|k| inst.pred_range(k).len() as u32)
        .collect();
    let mut ready: BinaryHeap<Reverse<(i64, usize)>> = (0..inst.m)
        .filter(|&k| indeg[k] == 0)
        .map(|k| Reverse((ordered_bits(prio[k]), k)))
        .collect();
    while let Some(Reverse((_, k))) = ready.pop() {
        for &s in inst.succ_ids(k) {
            let s = s as usize;
            indeg[s] -= 1;
            if indeg[s] == 0 {
                ready.push(Reverse((ordered_bits(prio[s]), s)));
            }
        }
        let Some(early) = select[k].then(|| inst.earliest_mine(&b.s, k)).flatten() else {
            continue;
        };
        let s0 = start[k].clamp(early, inst.tt - 1);
        for t in (s0..inst.tt).chain(early..s0) {
            if b.try_place(k, t) {
                break;
            }
        }
    }
    let mut s = b.s;
    inst.close_unused(&mut s);
    s
}

/// Value of mining and filling stope `k` with its best destination, undiscounted.
#[inline]
fn worth(inst: &Inst, k: usize) -> f64 {
    inst.sinks_of(k)
        .first()
        .map_or(0.0, |&d| inst.value[k * inst.nd + d as usize])
        - inst.stope_cost[k]
        - inst.fill_cost[k]
}

/// Value of stope `k` with the stopes and levels it needs, over the largest share of the
/// development, hoisting, or backfill of the horizon that takes. Uses caller-owned
/// generation-stamped `seen`, `open`, `cone`, and `levels` buffers.
fn cone_density(
    inst: &Inst,
    k: usize,
    seen: &mut [u32],
    open: &mut [u32],
    stamp: u32,
    cone: &mut Vec<usize>,
    levels: &mut Vec<usize>,
) -> f64 {
    let (mut value, mut used) = (0.0, [0.0; 3]);
    cone.clear();
    levels.clear();
    seen[k] = stamp;
    cone.push(k);
    while let Some(u) = cone.pop() {
        value += worth(inst, u);
        used[0] += inst.drive[u];
        used[1] += inst.tonnes[u];
        used[2] += inst.fill_m3[u];
        levels.push(inst.level_of[u]);
        for &j in inst.pred_ids(u) {
            let j = j as usize;
            if seen[j] != stamp {
                seen[j] = stamp;
                cone.push(j);
            }
        }
    }
    while let Some(l) = levels.pop() {
        if open[l] != stamp {
            open[l] = stamp;
            value -= inst.capital[l];
            used[0] += inst.access[l];
            for &p in inst.level_preds(l) {
                levels.push(p as usize);
            }
        }
    }
    let share = (0..3)
        .map(|r| used[r] / inst.total_caps[r])
        .fold(1e-9, f64::max);
    value / share
}

/// The best list schedule a seeded search over the order of the stopes finds, starting from
/// their expected LP periods `tbar` and from the value of their cones per scarce resource.
fn best_list_schedule(inst: &Inst, tbar: &[f64], seed: u64) -> Option<Sched> {
    let targets: Vec<u32> = (0..inst.m as u32)
        .filter(|&k| inst.mine_from[k as usize] < inst.tt && worth(inst, k as usize) > 0.0)
        .collect();
    if targets.is_empty() {
        return None;
    }
    let mut seen = vec![0u32; inst.m];
    let mut open = vec![0u32; inst.nl];
    let mut stamp = 0u32;
    let mut cone = Vec::new();
    let mut levels = Vec::new();
    let mut density_order: Vec<(f64, u32)> = targets
        .iter()
        .map(|&k| {
            let st = if stamp == u32::MAX {
                seen.fill(0);
                open.fill(0);
                stamp = 1;
                1
            } else {
                stamp += 1;
                stamp
            };
            (
                -cone_density(
                    inst,
                    k as usize,
                    &mut seen,
                    &mut open,
                    st,
                    &mut cone,
                    &mut levels,
                ),
                k,
            )
        })
        .collect();
    density_order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let starts = vec![
        sort_by_score(&targets, |k| tbar[k]),
        density_order.into_iter().map(|(_, k)| k).collect(),
    ];
    let (order, _) = search_with_chain_state(
        starts,
        seed,
        || StrategicWorkspace::new(inst),
        |ws, order| ws.list_schedule(order),
    );
    let mut ws = StrategicWorkspace::new(inst);
    ws.list_schedule(&order);
    Some(ws.b.s)
}

/// Stope-periods up to which the simplex solves the LP relaxation whole.
const DIRECT_LP: usize = 2000;

struct Strat {
    tt: usize,
    lp: LpModel,
    integer: Vec<bool>,
    /// `(sink, period, column)` of the share of each stope sent to each sink.
    w: Vec<Vec<(usize, usize, usize)>>,
    /// Columns `k * T + t`.
    y: Vec<usize>,
    /// None at `t = 0`: nothing is filled in the first period.
    f: Vec<Option<usize>>,
    lv: Vec<usize>,
    v: Vec<Option<usize>>,
}

fn lp_settings() -> LpSettings {
    LpSettings {
        primal_tol: 1e-9,
        dual_tol: 1e-9,
        ..LpSettings::default()
    }
}

/// Appends `scale * (col(t) - col(t-1))`.
fn push_delta(
    e: &mut Vec<(usize, f64)>,
    col: impl Fn(usize) -> Option<usize>,
    t: usize,
    scale: f64,
) {
    if scale == 0.0 {
        return;
    }
    if let Some(j) = col(t) {
        e.push((j, scale));
    }
    if t > 0
        && let Some(j) = col(t - 1)
    {
        e.push((j, -scale));
    }
}

fn build(inst: &Inst, model: &Model) -> Result<Strat> {
    let (tt, m, nl) = (inst.tt, inst.m, inst.nl);
    let (mut lp, vars) = build_lp(model, &Extraction::Free(&[]), Edges::Conservative, None)?;
    let mut integer = vec![false; lp.num_cols()];
    let y = vars.y;
    for k in 0..m {
        for t in 0..tt {
            let j = y[k * tt + t];
            integer[j] = true;
            if inst.stope_cost[k] != 0.0 {
                lp.set_objective(
                    j,
                    lp.objective()[j] + cumulative(&inst.df, t, -inst.stope_cost[k]),
                )?;
            }
        }
    }
    let mut f = vec![None; m * tt];
    for k in 0..m {
        for t in 1..tt {
            let hi = f64::from(u8::from(t > inst.mine_from[k]));
            f[k * tt + t] =
                Some(lp.add_col(cumulative(&inst.df, t, -inst.fill_cost[k]), 0.0, hi)?);
            integer.push(true);
        }
    }
    let mut lv = Vec::with_capacity(nl * tt);
    for l in 0..nl {
        for t in 0..tt {
            let hi = f64::from(u8::from(t >= inst.open_from[l]));
            lv.push(lp.add_col(cumulative(&inst.df, t, -inst.capital[l]), 0.0, hi)?);
            integer.push(true);
        }
    }
    let mut v = vec![None; nl * tt];
    if inst.max_levels.is_some() {
        for slot in &mut v {
            *slot = Some(lp.add_col(0.0, 0.0, 1.0)?);
            integer.push(true);
        }
    }
    // Nothing is mined before a stope can open.
    for k in 0..m {
        for t in 0..inst.mine_from[k].min(tt) {
            lp.set_col_bounds(y[k * tt + t], 0.0, 0.0)?;
        }
    }
    for l in 0..nl {
        for t in 0..tt {
            if t > 0 {
                add_le(&mut lp, lv[l * tt + t - 1], lv[l * tt + t])?;
            }
            for &p in inst.level_preds(l) {
                add_le(&mut lp, lv[l * tt + t], lv[p as usize * tt + t])?;
            }
        }
    }
    for k in 0..m {
        let l = inst.level_of[k];
        for t in 0..tt {
            let yk = y[k * tt + t];
            add_le(&mut lp, yk, lv[l * tt + t])?;
            if let Some(fk) = f[k * tt + t] {
                add_le(&mut lp, fk, y[k * tt + t - 1])?;
                if let Some(prev) = f[k * tt + t - 1] {
                    add_le(&mut lp, prev, fk)?;
                }
            }
            for e in inst.pred_range(k) {
                let j = inst.pred_id[e] as usize;
                let lag = inst.pred_lag[e];
                match inst
                    .latest_fill_for_mine(j, t, lag)
                    .and_then(|tau_idx| f[j * tt + tau_idx])
                {
                    Some(fj) => add_le(&mut lp, yk, fj)?,
                    None => lp.set_col_bounds(yk, 0.0, 0.0)?,
                }
            }
        }
        let last = y[k * tt + tt - 1];
        match f[k * tt + tt - 1] {
            Some(fk) => {
                lp.add_row(0.0, 0.0, &[(fk, 1.0), (last, -1.0)])?;
            }
            None => lp.set_col_bounds(last, 0.0, 0.0)?,
        }
    }
    let inf = f64::INFINITY;
    for t in 0..tt {
        let (mut dev, mut hoist, mut fill, mut open) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for l in 0..nl {
            let col = |s| Some(lv[l * tt + s]);
            push_delta(&mut dev, col, t, inst.access[l]);
            push_delta(&mut open, col, t, 1.0);
        }
        for k in 0..m {
            let ycol = |s| Some(y[k * tt + s]);
            push_delta(&mut dev, ycol, t, inst.drive[k]);
            push_delta(&mut hoist, ycol, t, inst.tonnes[k]);
            push_delta(&mut fill, |s| f[k * tt + s], t, inst.fill_m3[k]);
        }
        for (e, cap) in [
            (dev, inst.dev[t]),
            (hoist, inst.hoist[t]),
            (fill, inst.fill[t]),
        ] {
            if cap.is_finite() && !e.is_empty() {
                lp.add_row(-inf, cap, &e)?;
            }
        }
        if let Some(n) = inst.max_open {
            lp.add_row(-inf, n as f64, &open)?;
        }
        if let Some(n) = inst.max_stopes {
            let mut e = Vec::new();
            for l in 0..nl {
                e.clear();
                for &k in inst.level_stopes(l) {
                    push_delta(&mut e, |s| Some(y[k as usize * tt + s]), t, 1.0);
                }
                if e.is_empty() {
                    continue;
                }
                // An inactive level mines nothing: tighter than the limit alone in the LP.
                match v[l * tt + t] {
                    Some(vl) => {
                        e.push((vl, -(n as f64)));
                        lp.add_row(-inf, 0.0, &e)?;
                    }
                    None => {
                        lp.add_row(-inf, n as f64, &e)?;
                    }
                }
            }
        }
        if let Some(n) = inst.max_levels {
            let mut e = Vec::with_capacity(nl);
            let mut d = Vec::with_capacity(3);
            for l in 0..nl {
                let vl = v[l * tt + t].expect("active level column");
                e.push((vl, 1.0));
                for &k in inst.level_stopes(l) {
                    d.clear();
                    push_delta(&mut d, |s| Some(y[k as usize * tt + s]), t, 1.0);
                    d.push((vl, -1.0));
                    lp.add_row(-inf, 0.0, &d)?;
                }
            }
            lp.add_row(-inf, n as f64, &e)?;
        }
    }
    Ok(Strat {
        tt,
        lp,
        integer,
        w: vars.w,
        y,
        f,
        lv,
        v,
    })
}

/// A schedule and its value with the routing LP solved.
type Incumbent = (Sched, f64);

/// The value of a schedule with its stopes routed by the LP of the fixed periods, or None when
/// the destination, stockpile, and blending rows cannot take them.
fn value_of(inst: &Inst, model: &Model, s: &Sched) -> Result<Option<f64>> {
    let (lp, _) = build_lp(model, &Extraction::Fixed(&s.p), Edges::Conservative, None)?;
    let sol = SimplexSolver::new(lp_settings()).solve(&lp)?;
    Ok((sol.status == LpStatus::Optimal).then(|| {
        sol.objective
            + underground_value(
                &inst.df,
                &inst.stope_cost,
                &inst.fill_cost,
                &inst.capital,
                s,
            )
    }))
}

/// Takes `s` when it beats the incumbent.
fn offer(inst: &Inst, model: &Model, s: Sched, best: &mut Incumbent) -> Result<bool> {
    let better = value_of(inst, model, &s)?.filter(|v| *v > best.1 + 1e-9 * best.1.abs().max(1.0));
    if let Some(v) = better {
        *best = (s, v);
    }
    Ok(better.is_some())
}

/// Drops whole levels (with the levels below them in the order) while that pays.
/// Drops whole levels (with the levels below them in the order) while that pays.
/// Evaluates open levels speculatively in parallel via Rayon and accepts the first improving
/// level in exact deterministic sequential order.
fn drop_levels(inst: &Inst, model: &Model, best: &mut Incumbent) -> Result<()> {
    let mut start = 0;
    let mut improved_pass = false;
    loop {
        let open: Vec<usize> = (start..inst.nl).filter(|&l| best.0.o[l] >= 0).collect();
        if !open.is_empty() {
            let base = &best.0;
            let evaluated: Vec<(usize, Sched, Option<f64>)> = open
                .into_par_iter()
                .map(|l| {
                    let cand = inst.without_level(base, l);
                    let v = value_of(inst, model, &cand)?;
                    Ok((l, cand, v))
                })
                .collect::<Result<_>>()?;
            if let Some((l, cand, Some(v))) = evaluated
                .into_iter()
                .find(|(_, _, v)| v.is_some_and(|v| v > best.1 + 1e-9 * best.1.abs().max(1.0)))
            {
                *best = (cand, v);
                improved_pass = true;
                start = l + 1;
                continue;
            }
        }
        if !improved_pass {
            return Ok(());
        }
        start = 0;
        improved_pass = false;
    }
}

impl Strat {
    /// Column of family `(kind, i)` at period `t`: 0 = level open, 1 = stope mine, 2 = stope fill.
    fn col(&self, kind: u8, i: usize, t: usize) -> Option<usize> {
        match kind {
            0 => Some(self.lv[i * self.tt + t]),
            1 => Some(self.y[i * self.tt + t]),
            _ => self.f[i * self.tt + t],
        }
    }

    fn int_values(&self, inst: &Inst, s: &Sched) -> Vec<(usize, f64)> {
        let tt = self.tt;
        let on = |p: i32, t: usize| f64::from(u8::from(p >= 0 && t as i32 >= p));
        let mut busy_level = if inst.max_levels.is_some() {
            let mut b = vec![false; inst.nl * tt];
            for k in 0..inst.m {
                if let Ok(t) = usize::try_from(s.p[k]) {
                    b[inst.level_of[k] * tt + t] = true;
                }
            }
            b
        } else {
            Vec::new()
        };
        let mut out = Vec::with_capacity((2 * inst.m + 2 * inst.nl) * tt);
        for k in 0..inst.m {
            for t in 0..tt {
                out.push((self.y[k * tt + t], on(s.p[k], t)));
                if let Some(j) = self.f[k * tt + t] {
                    out.push((j, on(s.f[k], t)));
                }
            }
        }
        for l in 0..inst.nl {
            for t in 0..tt {
                out.push((self.lv[l * tt + t], on(s.o[l], t)));
                if let Some(j) = self.v[l * tt + t] {
                    out.push((j, f64::from(u8::from(busy_level[l * tt + t]))));
                }
            }
        }
        busy_level.clear();
        out
    }

    /// A schedule as a model solution with the routing LP solved, or None when its fixed
    /// binaries leave the LP infeasible.
    fn solution(&self, inst: &Inst, s: &Sched) -> Result<Option<Vec<f64>>> {
        let mut lo = self.lp.col_lower().to_vec();
        let mut hi = self.lp.col_upper().to_vec();
        for (j, v) in self.int_values(inst, s) {
            if v < lo[j] || v > hi[j] {
                return Ok(None);
            }
            lo[j] = v;
            hi[j] = v;
        }
        let sol = SimplexSolver::new(lp_settings()).solve_with(&self.lp, Some((&lo, &hi)), None)?;
        Ok((sol.status == LpStatus::Optimal).then_some(sol.x))
    }

    /// The LP relaxation by the simplex: `y` and the optimum.
    fn solve_lp(&self) -> Result<(Vec<f64>, f64)> {
        let sol = SimplexSolver::new(lp_settings()).solve(&self.lp)?;
        match sol.status {
            LpStatus::Optimal => Ok((
                self.y.iter().map(|&j| sol.x[j].clamp(0.0, 1.0)).collect(),
                sol.objective,
            )),
            LpStatus::Infeasible => Err(SchedulingError::InfeasibleSchedule {
                period: 0,
                row: "the destination limit, stockpile, and blending rows of the strategic LP"
                    .into(),
                violation: f64::NAN,
            }),
            other => Err(SchedulingError::SolverError(format!(
                "the strategic LP relaxation ended {}",
                other.as_str()
            ))),
        }
    }

    /// The LP relaxation by decomposition: `y` and a certified upper bound. None when the
    /// model has limits that mining nothing breaks.
    fn relax(&self, inst: &Inst, model: &Model) -> Result<Option<(Vec<f64>, f64)>> {
        let (tt, m, nl, ns) = (inst.tt, inst.m, inst.nl, model.sinks());
        let (mut key, mut arcs) = (Vec::new(), Vec::new());
        // No stope is mined in the last period, so its columns there repeat those before, as
        // does the last fill column, which equals them.
        let (mut mined, mut last) = (vec![None; m * ns * tt], vec![None; m * tt]);
        // Stockpile tonnes and blending deviations have no bound in the LP. None needs more
        // than every stope can bring, at the largest grade difference.
        let scale = model
            .attrs
            .iter()
            .flatten()
            .copied()
            .chain(
                model
                    .blends
                    .iter()
                    .flat_map(|b| b.lower.iter().chain(&b.upper))
                    .flatten()
                    .copied(),
            )
            .map(f64::abs)
            .fold(1.0, f64::max);
        let most = 4.0 * scale * model.tonnes.iter().sum::<f64>().max(1.0);
        let mut columns: Vec<Column> = (0..self.lp.num_cols())
            .map(|j| Column::Free(self.lp.col_lower()[j], self.lp.col_upper()[j].min(most)))
            .collect();
        for &j in self
            .y
            .iter()
            .chain(self.f.iter().flatten())
            .chain(&self.lv)
            .chain(self.w.iter().flatten().map(|(_, _, j)| j))
        {
            columns[j] = Column::Zero;
        }
        for k in 0..m {
            let mut before: Option<u32> = None;
            for t in inst.mine_from[k]..tt.saturating_sub(1) {
                for s in (0..ns).filter(|&s| model.allowed(k, s)) {
                    let id = key.len() as u32;
                    key.push((t, s as u32));
                    arcs.extend(before.map(|b| (b, id)));
                    mined[(k * ns + s) * tt + t] = Some((id, before));
                    before = Some(id);
                }
                last[k * tt + t] = before;
            }
            last[k * tt + tt - 1] = before;
            for &(s, t, j) in &self.w[k] {
                if let Some((id, before)) = mined[(k * ns + s) * tt + t] {
                    columns[j] = Column::Step(id, before);
                }
            }
            for t in 0..tt {
                if let Some(id) = last[k * tt + t] {
                    columns[self.y[k * tt + t]] = Column::Node(id);
                }
                if let Some(j) = self.f[k * tt + t]
                    && t > inst.mine_from[k]
                {
                    columns[j] = Column::Node(if t + 1 == tt {
                        before.expect("a stope that can be mined")
                    } else {
                        key.push((t, ns as u32));
                        key.len() as u32 - 1
                    });
                }
            }
        }
        for l in 0..nl {
            for t in inst.open_from[l]..tt {
                columns[self.lv[l * tt + t]] = Column::Node(key.len() as u32);
                key.push((t, ns as u32 + 1));
            }
        }
        let Some(lp) = ClosureLp::read(&self.lp, &columns, key, arcs)? else {
            return Ok(None);
        };
        let (z, bound) = lp.solve(&BzSettings::default())?;
        Ok(Some((
            last.iter()
                .map(|id| id.map_or(0.0, |id| z[id as usize]))
                .collect(),
            bound,
        )))
    }

    fn sched_of(&self, inst: &Inst, x: &[f64]) -> Sched {
        let first = |kind: u8, i: usize| {
            (0..self.tt)
                .find(|&t| self.col(kind, i, t).is_some_and(|j| x[j] > 0.5))
                .map_or(-1, |t| t as i32)
        };
        let mut s = inst.empty();
        for k in 0..inst.m {
            s.p[k] = first(1, k);
            s.f[k] = if s.p[k] >= 0 { first(2, k) } else { -1 };
        }
        for l in 0..inst.nl {
            s.o[l] = first(0, l);
        }
        s
    }

    /// Branch and bound over windows of `window_periods` periods. A column family (the
    /// cumulative mining, fill, or opening indicator of one stope or level) whose event lies
    /// in or after the window is freed inside it, and its columns from the window's end to
    /// the event follow the window's last column, so the event can move into the window.
    /// Windows whose share of the work budget buys no search are skipped. Returns whether the
    /// incumbent improved.
    /// Families nearest the window go first, at most `max_window_free_vars` free binaries in
    /// all; every other binary keeps the incumbent's value.
    fn window_sweep(
        &self,
        inst: &Inst,
        model: &Model,
        best: &mut Incumbent,
        settings: &StrategicSettings,
    ) -> Result<bool> {
        let (mut improved, tt) = (false, self.tt);
        let wp = settings.window_periods.min(tt);
        let windows = tt - wp + 1;
        for a in 0..windows {
            let b = a + wp;
            let s = best.0.clone();
            let anchor = |p: i32| usize::try_from(p).unwrap_or(tt);
            let mut fams: Vec<(usize, u8, usize)> = (0..inst.nl)
                .filter_map(|l| anchor(s.o[l]).checked_sub(a).map(|d| (d, 0u8, l)))
                .chain((0..inst.m).flat_map(|k| {
                    [(1u8, s.p[k]), (2u8, s.f[k])]
                        .into_iter()
                        .filter_map(move |(kind, p)| anchor(p).checked_sub(a).map(|d| (d, kind, k)))
                }))
                .collect();
            fams.sort_unstable();
            let mut free = vec![false; self.lp.num_cols()];
            let mut count = 0usize;
            let mut chosen = Vec::new();
            for &(_, kind, i) in &fams {
                let cols: Vec<usize> = (a..b).filter_map(|t| self.col(kind, i, t)).collect();
                if cols.is_empty() {
                    continue;
                }
                let vcols: Vec<usize> = if kind == 1 {
                    let l = inst.level_of[i];
                    (a..b)
                        .filter_map(|t| self.v[l * tt + t])
                        .filter(|&j| !free[j])
                        .collect()
                } else {
                    Vec::new()
                };
                if count + cols.len() + vcols.len() > settings.max_window_free_vars {
                    continue;
                }
                count += cols.len() + vcols.len();
                for j in cols.into_iter().chain(vcols) {
                    free[j] = true;
                }
                chosen.push((kind, i));
            }
            if chosen.is_empty() {
                continue;
            }
            let open = |j: usize| free[j] || !self.integer[j];
            let Some(nodes) = window_nodes(&self.lp, open, inst.m * tt, windows) else {
                continue;
            };
            let Some(x0) = self.solution(inst, &s)? else {
                break;
            };
            let mut lo = self.lp.col_lower().to_vec();
            let mut hi = self.lp.col_upper().to_vec();
            for (j, &is_int) in self.integer.iter().enumerate() {
                if is_int && !free[j] {
                    let v = x0[j].round();
                    lo[j] = v;
                    hi[j] = v;
                }
            }
            let mut extra_rows: Vec<(f64, f64, Vec<(usize, f64)>)> = Vec::new();
            for &(kind, i) in &chosen {
                let an = anchor(match kind {
                    0 => s.o[i],
                    1 => s.p[i],
                    _ => s.f[i],
                });
                let Some(edge) = self.col(kind, i, b - 1) else {
                    continue;
                };
                for t in b..an.min(tt) {
                    if let Some(j) = self.col(kind, i, t) {
                        lo[j] = self.lp.col_lower()[j];
                        hi[j] = self.lp.col_upper()[j];
                        extra_rows.push((0.0, 0.0, vec![(j, 1.0), (edge, -1.0)]));
                    }
                }
            }
            let sol_x = solve_compact_window_mip(
                &self.lp,
                &self.integer,
                &x0,
                &lo,
                &hi,
                &extra_rows,
                settings.seed,
                rayon::current_num_threads(),
                nodes.min(settings.node_limit),
            )?;
            if let Some(x) = sol_x {
                let mut s = self.sched_of(inst, &x);
                inst.close_unused(&mut s);
                improved |= offer(inst, model, s, best)?;
            }
        }
        Ok(improved)
    }
}

/// Schedules stope mining and backfill and level opening over the horizon to maximize the
/// discounted routing value minus level capital, stope, and fill costs.
///
/// The LP relaxation of the coupled model gives `lp_upper_bound`. When `M * T` is at most
/// `exact_threshold_stope_periods`, branch and bound solves the full model, started from the
/// best constructive schedule (`method` `"exact"` when it proves optimality). Otherwise, or when
/// the node limit stops it, branch and bound over sliding windows improves the schedule.
/// The mined stopes are then routed with fixed periods by the stockpile scheduler, whose
/// binned value plus the underground terms is the NPV.
pub fn schedule_underground_strategic(
    horizon: &Horizon,
    levels: &LevelOpeningSpec,
    stopes: StrategicStopes,
    destinations: &[DestinationRule],
    stockpiles: &[StockpileSpec],
    destination_limits: &[CapacityLimit],
    blending: &[BlendingConstraint],
    capacity: &UndergroundCapacity,
    settings: &StrategicSettings,
) -> Result<UndergroundStrategicSchedule> {
    schedule(
        horizon,
        levels,
        stopes,
        destinations,
        stockpiles,
        destination_limits,
        blending,
        capacity,
        settings,
        DIRECT_LP,
    )
}

/// `schedule_underground_strategic` with the simplex for the LP relaxation up to `direct_lp`
/// stope-periods and the decomposition above.
#[allow(clippy::too_many_arguments)]
fn schedule(
    horizon: &Horizon,
    levels: &LevelOpeningSpec,
    stopes: StrategicStopes,
    destinations: &[DestinationRule],
    stockpiles: &[StockpileSpec],
    destination_limits: &[CapacityLimit],
    blending: &[BlendingConstraint],
    capacity: &UndergroundCapacity,
    settings: &StrategicSettings,
    direct_lp: usize,
) -> Result<UndergroundStrategicSchedule> {
    stopes.validate()?;
    settings.validate()?;
    let level_preds = levels.predecessors()?;
    let (m, tt, nl) = (stopes.len(), horizon.num_periods(), levels.num_levels());
    let level_of: Vec<usize> = (0..m)
        .map(|k| {
            levels.index_of(stopes.level[k]).ok_or_else(|| {
                invalid(format!(
                    "stope {} sits on level {}, which is not in the LevelOpeningSpec",
                    stopes.stope_id[k], stopes.level[k]
                ))
            })
        })
        .collect::<Result<_>>()?;
    let primary = resolve_primary(
        &stopes.stope_id,
        &settings.shared_faces,
        settings.primary.as_deref(),
    )?;
    let arcs: Vec<(u32, u32, u16)> = sequence_stope_arcs(
        &stopes.stope_id,
        &stopes.level,
        &stopes.cure_lag_periods,
        &primary,
        &settings.shared_faces,
        &settings.vertical,
        &settings.progression,
    )?
    .into_iter()
    .map(|(s, p, lag, _)| (s, p, lag))
    .collect();
    let (mut preds, mut succs) = (vec![Vec::new(); m], vec![Vec::new(); m]);
    for &(s, p, lag) in &arcs {
        preds[s as usize].push((p as usize, lag));
        succs[p as usize].push((s as usize, lag));
    }
    let order = kahn_order(m, |k| succs[k].iter().map(|&(s, _)| s), false).map_err(|stuck| {
        let ids: Vec<u32> = stuck.into_iter().map(|k| stopes.stope_id[k]).collect();
        invalid(format!(
            "the stope sequencing arcs form a cycle through stopes {ids:?}"
        ))
    })?;
    let caps = capacity.limits(tt)?;
    let (stope_cost, fill_cost) = stopes.costs(settings.drive_cost_per_m);
    let mut blocks = BlockInput {
        coords: stopes.coords.clone(),
        tonnes: stopes.tonnes.clone(),
        attributes: stopes.attributes.clone(),
    };
    let routed_blocks = blocks.clone();
    let model = prepare_model(
        &mut blocks,
        horizon,
        destinations,
        stockpiles,
        destination_limits,
        blending,
    )?;
    let nd = model.nd();
    let value: Vec<f64> = (0..m * nd)
        .map(|i| model.sink_value(i / nd, i % nd))
        .collect();
    let mut sinks = Vec::with_capacity(m * nd);
    let mut rank_buf: Vec<u32> = Vec::with_capacity(nd);
    for k in 0..m {
        rank_buf.clear();
        rank_buf.extend(0..nd as u32);
        rank_buf.sort_unstable_by(|&a, &b| {
            value[k * nd + b as usize]
                .total_cmp(&value[k * nd + a as usize])
                .then(a.cmp(&b))
        });
        sinks.extend_from_slice(&rank_buf);
    }
    let inst = Inst::new(
        tt,
        horizon.economic_df.clone(),
        cumulative_years(&horizon.period_years),
        stopes.cure_lag_days.clone(),
        m,
        nl,
        level_of,
        stopes.tonnes.clone(),
        stopes.drive_metres.clone(),
        stopes.backfill_m3.clone(),
        stope_cost,
        fill_cost,
        levels.capital_cost.clone(),
        levels.access_metres.clone(),
        &level_preds,
        &preds,
        &succs,
        order,
        caps[..tt].to_vec(),
        caps[tt..2 * tt].to_vec(),
        caps[2 * tt..].to_vec(),
        capacity.max_active_stopes_per_level,
        settings.max_active_levels_per_period,
        levels.max_levels_opened_per_period,
        nd,
        value,
        sinks,
        SinkLimit::tonnages(&model),
        SinkLimit::blends(&model),
    );

    let (ns, side) = (
        destinations.len() + stockpiles.len(),
        destination_limits.len() + blending.len(),
    );
    let cols = m * tt * (ns + 2)
        + nl * tt * 2
        + stockpiles.len() * model.jmax * (destinations.len() + 1) * tt;
    let rows = m * tt * 6
        + arcs.len() * tt
        + nl * tt * 4
        + tt * (8 + 2 * side)
        + stockpiles.len() * model.jmax * tt * 2;
    let nnz = m * tt * (ns * (3 + 2 * side) + 12) + arcs.len() * tt * 2 + nl * tt * 8;
    ensure_budget(
        nnz as u64 * 48
            + (cols + rows) as u64 * 256
            + (cols + rows) as u64
                * 16
                * affordable_nodes(rows, m * tt)
                    .min(settings.node_limit)
                    .min(100_000),
        settings.max_memory_bytes,
        "the underground strategic model",
    )?;

    let strat = build(&inst, &model)?;
    let (ylp, lp_upper_bound) = match if m * tt > direct_lp {
        strat.relax(&inst, &model)?
    } else {
        None
    } {
        Some(relaxed) => relaxed,
        None => strat.solve_lp()?,
    };

    let tbar: Vec<f64> = (0..m)
        .map(|k| (0..tt).map(|t| 1.0 - ylp[k * tt + t]).sum())
        .collect();
    let n_alphas = settings.alpha_points.len();
    let alpha_cands: Vec<Sched> = (0..=n_alphas)
        .into_par_iter()
        .map(|idx| {
            if idx < n_alphas {
                let alpha = settings.alpha_points[idx];
                let select: Vec<bool> = (0..m).map(|k| ylp[k * tt + tt - 1] >= alpha).collect();
                let start: Vec<usize> = (0..m)
                    .map(|k| (0..tt).find(|&t| ylp[k * tt + t] >= alpha).unwrap_or(0))
                    .collect();
                construct(&inst, &select, &start, &tbar)
            } else {
                construct(&inst, &vec![true; m], &vec![0; m], &tbar)
            }
        })
        .collect();
    let mut cands = Vec::with_capacity(2 + n_alphas + 1);
    cands.push(inst.empty());
    cands.extend(alpha_cands);
    cands.extend(best_list_schedule(&inst, &tbar, settings.seed));

    let mut unique_cands: Vec<Sched> = Vec::with_capacity(cands.len());
    for c in cands {
        if !unique_cands.contains(&c) {
            unique_cands.push(c);
        }
    }
    let cand_values: Vec<Option<f64>> = unique_cands
        .par_iter()
        .map(|c| value_of(&inst, &model, c))
        .collect::<Result<_>>()?;
    let mut best: Option<Incumbent> = None;
    for (c, val) in unique_cands.into_iter().zip(cand_values) {
        if let Some(v) = val {
            match &mut best {
                Some(b) => {
                    if v > b.1 + 1e-9 * b.1.abs().max(1.0) {
                        *b = (c, v);
                    }
                }
                None => best = Some((c, v)),
            }
        }
    }
    let Some(mut best) = best else {
        return Err(SchedulingError::InfeasibleSchedule {
            period: 0,
            row: "the destination limit, stockpile, and blending rows of every candidate schedule"
                .into(),
            violation: f64::NAN,
        });
    };
    drop_levels(&inst, &model, &mut best)?;

    let (mut method, mut mip_status, mut exact_optimal) = ("heuristic", None, false);
    if m * tt <= settings.exact_threshold_stope_periods {
        let nodes = affordable_nodes(strat.lp.num_rows(), m * tt).clamp(1, settings.node_limit);
        let start = strat.solution(&inst, &best.0)?;
        let out = solve_mip(
            &strat.lp,
            &strat.integer,
            start.as_deref(),
            None,
            |_| Ok(()),
            settings.seed,
            rayon::current_num_threads(),
            nodes,
        )?;
        if let Some(x) = out.x {
            let mut s = strat.sched_of(&inst, &x);
            inst.close_unused(&mut s);
            offer(&inst, &model, s, &mut best)?;
        }
        exact_optimal = out.report.status == MipStatus::Optimal;
        method = if exact_optimal {
            "exact"
        } else {
            "exact_node_limit"
        };
        mip_status = Some(out.report.status.as_str().to_string());
    }
    if !exact_optimal && strat.window_sweep(&inst, &model, &mut best, settings)? {
        drop_levels(&inst, &model, &mut best)?;
    }

    let sched = best.0;
    let routing = schedule_openpit_stockpiles_blending(
        routed_blocks,
        Vec::new(),
        horizon,
        destinations,
        stockpiles,
        destination_limits,
        blending,
        &StockpileSettings {
            period: Some(sched.p.clone()),
            alpha_points: settings.alpha_points.clone(),
            run_mixing_pass: settings.run_mixing_pass,
            slp: SlpSettings::default(),
            engine: UnitSettings {
                max_memory_bytes: settings.max_memory_bytes,
                seed: settings.seed,
                ..UnitSettings::default()
            },
            restricted_milp: None,
            milp_node_limit: None,
        },
    )?;
    let npv = routing.v_bin
        + underground_value(
            &inst.df,
            &inst.stope_cost,
            &inst.fill_cost,
            &inst.capital,
            &sched,
        );
    let gap_abs = lp_upper_bound - npv;
    let out = UndergroundStrategicSchedule {
        horizon: horizon.clone(),
        levels: levels.clone(),
        capacity: capacity.clone(),
        max_active_levels_per_period: settings.max_active_levels_per_period,
        drive_cost_per_m: settings.drive_cost_per_m,
        stopes,
        is_primary: primary,
        arcs,
        stope_period: sched.p,
        fill_period: sched.f,
        level_open_period: sched.o,
        routing,
        npv,
        lp_upper_bound,
        gap_abs,
        gap_rel: gap_abs / lp_upper_bound.abs().max(1e-12),
        exact_optimal,
        method: method.into(),
        mip_status,
        seed: settings.seed,
    };
    out.verify()?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use minescheduling_core::DestinationKind;

    fn mill() -> DestinationRule {
        DestinationRule::new(
            "mill".into(),
            DestinationKind::Mill,
            Some("au".into()),
            0.9,
            40.0,
            10.0,
            0.0,
        )
        .unwrap()
    }

    fn stopes(level: Vec<i32>, au: Vec<f64>) -> StrategicStopes {
        let m = level.len();
        StrategicStopes {
            stope_id: (0..m as u32).collect(),
            coords: vec![[0.0; 3]; m],
            level,
            tonnes: vec![1.0e4; m],
            attributes: BTreeMap::from([("au".to_string(), au)]),
            mining_cost_per_t: vec![0.0; m],
            backfill_m3: vec![3000.0; m],
            backfill_cost_per_m3: vec![0.0; m],
            drive_metres: vec![0.0; m],
            cure_lag_periods: vec![0; m],
            cure_lag_days: None,
        }
    }

    #[test]
    fn nonuniform_horizon_cure_lag_days_uses_cumulative_time() {
        // Period 0 is short (0.1 yr = 36.5 d), followed by 0.5 yr and three 1.0 yr periods.
        // A 60-day cure lag after filling in period 1 is fully satisfied by idle period 2
        // (1.0 yr = 365.25 d >= 60 d), so secondary stope 1 can be mined in period 3 and
        // filled in period 4. Collapsing globally to min(period_years) = 0.1 yr would inflate
        // 60 days to 2 full periods and leave stope 1 unmined.
        let horizon = Horizon::new(vec![0.1, 0.5, 1.0, 1.0, 1.0], 0.1, None, None).unwrap();
        let levels =
            LevelOpeningSpec::new(vec![0], vec![1.0e5], vec![200.0], vec![], None).unwrap();
        let mut st = stopes(vec![0, 0], vec![5.0, 4.0]);
        st.cure_lag_periods = vec![2, 2];
        st.cure_lag_days = Some(vec![60.0, 60.0]);
        let settings = StrategicSettings {
            shared_faces: vec![(0, 1)],
            ..StrategicSettings::default()
        };
        let s = schedule_underground_strategic(
            &horizon,
            &levels,
            st,
            &[mill()],
            &[],
            &[],
            &[],
            &UndergroundCapacity::default(),
            &settings,
        )
        .unwrap();
        assert_eq!(s.stope_period, vec![0, 3]);
        assert_eq!(s.fill_period, vec![1, 4]);
        s.verify().unwrap();
    }

    #[test]
    fn secondary_waits_for_the_primary_fill() {
        let horizon = Horizon::new(vec![1.0; 4], 0.1, None, None).unwrap();
        let levels =
            LevelOpeningSpec::new(vec![0], vec![1.0e5], vec![200.0], vec![], None).unwrap();
        let settings = StrategicSettings {
            shared_faces: vec![(0, 1)],
            ..StrategicSettings::default()
        };
        let s = schedule_underground_strategic(
            &horizon,
            &levels,
            stopes(vec![0, 0], vec![5.0, 4.0]),
            &[mill()],
            &[],
            &[],
            &[],
            &UndergroundCapacity::default(),
            &settings,
        )
        .unwrap();
        assert_eq!(s.stope_period, vec![0, 2]);
        assert_eq!(s.fill_period, vec![1, 3]);
        assert_eq!(s.level_open_period, vec![0]);
        assert_eq!(s.method, "exact");
        s.verify().unwrap();
    }

    #[test]
    fn decomposition_bound_equals_the_full_lp() {
        let draw = |seed: u64| {
            let mut r = minescheduling_core::Xoshiro256PlusPlus::seed(seed);
            move |lo: f64, hi: f64| {
                lo + (hi - lo) * (r.next_u64() >> 11) as f64 / (1u64 << 53) as f64
            }
        };
        let (nl, per, tt) = (4, 4, 10);
        let m = nl * per;
        let horizon = Horizon::new(vec![0.5; tt], 0.1, None, None).unwrap();
        let mill = DestinationRule::new(
            "mill".into(),
            DestinationKind::Mill,
            Some("au".into()),
            0.9,
            40.0,
            10.0,
            0.0,
        )
        .unwrap();
        let waste = DestinationRule::new(
            "waste".into(),
            DestinationKind::Waste,
            None,
            0.0,
            0.0,
            0.0,
            2.0,
        )
        .unwrap();
        let mut worth_mining = 0;
        for seed in 0..12 {
            let mut u = draw(seed);
            let mut s = stopes(
                (0..m).map(|k| -((k / per) as i32)).collect(),
                (0..m).map(|_| u(0.5, 6.0)).collect(),
            );
            s.tonnes = (0..m).map(|_| u(5e3, 2e4)).collect();
            s.mining_cost_per_t = vec![30.0; m];
            s.backfill_cost_per_m3 = vec![5.0; m];
            s.drive_metres = vec![50.0; m];
            let ids: Vec<i32> = (0..nl).map(|l| -(l as i32)).collect();
            let levels = LevelOpeningSpec::new(
                ids.clone(),
                (0..nl).map(|_| u(1e5, 1e6)).collect(),
                (0..nl).map(|_| u(50.0, 300.0)).collect(),
                ids.windows(2).map(|w| (w[1], w[0])).collect(),
                [None, Some(1)][seed as usize % 2],
            )
            .unwrap();
            let capacity = UndergroundCapacity::new(
                vec![Some(u(250.0, 500.0)); tt],
                vec![Some(u(2e4, 5e4)); tt],
                vec![Some(u(4e3, 1.5e4)); tt],
                [None, Some(1), Some(2)][seed as usize % 3],
            )
            .unwrap();
            let pile = StockpileSpec {
                name: "pile".into(),
                binning_attribute: "au".into(),
                num_bins: 2,
                bin_edges: Some(vec![0.0, 3.0, 7.0]),
                edge_method: minescheduling_openpit::EdgeMethod::Dp,
                min_grade: None,
                max_grade: None,
                max_capacity_tonnes: Some(3e4),
                holding_cost_per_t: 0.1,
                reclaim_destinations: vec!["mill".into()],
                reclaim_cost_per_t: 1.0,
            };
            let piles = if seed % 4 < 2 { vec![pile] } else { vec![] };
            let limit = CapacityLimit::new(
                "milling".into(),
                "destination_tonnes:mill".into(),
                vec![Some(u(1e4, 4e4)); tt],
                None,
            )
            .unwrap();
            let blend = BlendingConstraint {
                destination: "mill".into(),
                attribute: "au".into(),
                min_grade: vec![Some(3.0); tt],
                max_grade: vec![Some(4.5); tt],
                soft_penalty_per_unit: [None, Some(5.0)][seed as usize / 3 % 2],
            };
            let settings = StrategicSettings {
                shared_faces: (0..m as u32)
                    .filter(|k| k % per as u32 + 1 < per as u32)
                    .map(|k| (k, k + 1))
                    .collect(),
                vertical: (0..(m - per) as u32).map(|k| (k, k + per as u32)).collect(),
                progression: vec![
                    [LevelProgression::Overhand, LevelProgression::Underhand]
                        [seed as usize / 2 % 2],
                ],
                max_active_levels_per_period: [Some(1), None, Some(2)][seed as usize / 2 % 3],
                exact_threshold_stope_periods: 0,
                ..StrategicSettings::default()
            };
            let solve = |direct_lp| {
                schedule(
                    &horizon,
                    &levels,
                    s.clone(),
                    &[mill.clone(), waste.clone()],
                    &piles,
                    std::slice::from_ref(&limit),
                    std::slice::from_ref(&blend),
                    &capacity,
                    &settings,
                    direct_lp,
                )
                .unwrap()
            };
            let (full, parts) = (solve(usize::MAX), solve(0));
            let scale = full.lp_upper_bound.abs().max(1.0);
            worth_mining += u32::from(full.lp_upper_bound > 0.0);
            let gap = parts.lp_upper_bound - full.lp_upper_bound;
            assert!(
                (-1e-9 * scale..=1e-6 * scale).contains(&gap),
                "seed {seed}: {} by decomposition, {} by the simplex",
                parts.lp_upper_bound,
                full.lp_upper_bound
            );
        }
        assert!(worth_mining >= 10);
    }

    #[test]
    fn level_order_cycles_and_unknown_levels_are_rejected() {
        let cycle = LevelOpeningSpec::new(
            vec![0, 1],
            vec![0.0; 2],
            vec![0.0; 2],
            vec![(0, 1), (1, 0)],
            None,
        );
        assert!(cycle.unwrap_err().to_string().contains("cycle"));
        let horizon = Horizon::new(vec![1.0; 2], 0.1, None, None).unwrap();
        let levels = LevelOpeningSpec::new(vec![0], vec![0.0], vec![0.0], vec![], None).unwrap();
        let err = schedule_underground_strategic(
            &horizon,
            &levels,
            stopes(vec![7], vec![5.0]),
            &[mill()],
            &[],
            &[],
            &[],
            &UndergroundCapacity::default(),
            &StrategicSettings::default(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("not in the LevelOpeningSpec"));
    }
}
