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
//! `y`, `F`, `Y`, and `v` are binary. The LP relaxation bounds the value of every schedule. Small
//! models go to branch and bound whole; larger ones start from LP-guided constructive
//! schedules and improve them by branch and bound over sliding period windows.

use std::collections::BTreeMap;

use mineplanning_solver::{
    BranchAndBoundSolver, LpModel, LpSettings, LpStatus, MipModel, MipStatus, SimplexSolver,
};
use minescheduling_core::memory::ensure_budget;
use minescheduling_core::search::mip_settings;
use minescheduling_core::{
    CapacityLimit, DestinationRule, Horizon, Result, SchedulingError, UnitSettings,
};
use minescheduling_openpit::routing::{
    Edges, Extraction, Model, StockpileSchedule, StockpileSettings, build_lp, prepare_model,
    schedule_openpit_stockpiles_blending,
};
use minescheduling_openpit::{BlendingConstraint, BlockInput, SlpSettings, StockpileSpec};
use serde::{Deserialize, Serialize};

use crate::activity::{LevelProgression, invalid};
use crate::colouring::{colour_primary_secondary, face_adjacency};
use crate::scheduler::{CAP_TOL, UndergroundCapacity};

fn fits(used: f64, add: f64, cap: f64) -> bool {
    used + add <= cap + CAP_TOL * cap.max(1.0)
}

/// Objective coefficient of cumulative column `z[t]` for a value `c` earned in the period of
/// its event: `sum_t df_t c dz[t] = sum_t c (df_t - df_{t+1}) z[t]` with `df_T = 0`.
fn cumulative(df: &[f64], t: usize, c: f64) -> f64 {
    if t + 1 < df.len() {
        c * (df[t] - df[t + 1])
    } else {
        c * df[t]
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
    pub fn new(
        level_id: Vec<i32>,
        capital_cost: Vec<f64>,
        access_metres: Vec<f64>,
        predecessor_levels: Vec<(i32, i32)>,
        max_levels_opened_per_period: Option<u32>,
    ) -> Result<Self> {
        let n = level_id.len();
        if n == 0 {
            return Err(invalid("a LevelOpeningSpec needs at least one level"));
        }
        for (name, list) in [
            ("capital_cost", &capital_cost),
            ("access_metres", &access_metres),
        ] {
            if list.len() != n {
                return Err(invalid(format!(
                    "{name} has {} values; level_id has {n}",
                    list.len()
                )));
            }
            if let Some(i) = list.iter().position(|v| !(v.is_finite() && *v >= 0.0)) {
                return Err(invalid(format!(
                    "{name}[{i}] must be finite and >= 0; got {}",
                    list[i]
                )));
            }
        }
        for (k, id) in level_id.iter().enumerate() {
            if level_id[..k].contains(id) {
                return Err(invalid(format!("level_id {id} appears twice")));
            }
        }
        if max_levels_opened_per_period == Some(0) {
            return Err(invalid("max_levels_opened_per_period must be at least 1"));
        }
        let spec = Self {
            level_id,
            capital_cost,
            access_metres,
            predecessor_levels,
            max_levels_opened_per_period,
        };
        spec.predecessors()?;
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
        let mut preds = vec![Vec::new(); n];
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
            }
        }
        let mut indeg: Vec<usize> = preds.iter().map(Vec::len).collect();
        let mut succs = vec![Vec::new(); n];
        for (s, list) in preds.iter().enumerate() {
            for &p in list {
                succs[p].push(s);
            }
        }
        let mut ready: Vec<usize> = (0..n).filter(|&l| indeg[l] == 0).collect();
        let mut seen = 0;
        while let Some(l) = ready.pop() {
            seen += 1;
            for &s in &succs[l] {
                indeg[s] -= 1;
                if indeg[s] == 0 {
                    ready.push(s);
                }
            }
        }
        if seen < n {
            let cycle: Vec<i32> = (0..n)
                .filter(|&l| indeg[l] > 0)
                .map(|l| self.level_id[l])
                .collect();
            return Err(invalid(format!(
                "predecessor_levels form a cycle through levels {cycle:?}"
            )));
        }
        Ok(preds)
    }

    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string(self).map_err(|e| invalid(format!("LevelOpeningSpec to_json: {e}")))
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let s: Self = serde_json::from_str(text)
            .map_err(|e| invalid(format!("LevelOpeningSpec from_json: {e}")))?;
        Self::new(
            s.level_id,
            s.capital_cost,
            s.access_metres,
            s.predecessor_levels,
            s.max_levels_opened_per_period,
        )
    }
}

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
        let lens = [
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
        ];
        for (name, len) in lens {
            if len != m {
                return Err(invalid(format!(
                    "{name} has {len} entries; there are {m} stopes"
                )));
            }
        }
        for (name, list) in [
            ("stope_tonnes", &self.tonnes),
            ("stope_mining_cost_per_t", &self.mining_cost_per_t),
            ("stope_backfill_m3", &self.backfill_m3),
            ("stope_backfill_cost_per_m3", &self.backfill_cost_per_m3),
            ("stope_drive_metres", &self.drive_metres),
        ] {
            if let Some(i) = list.iter().position(|v| !(v.is_finite() && *v >= 0.0)) {
                return Err(invalid(format!(
                    "{name}[{i}] must be finite and >= 0; got {}",
                    list[i]
                )));
            }
        }
        if let Some(i) = self
            .coords
            .iter()
            .position(|c| c.iter().any(|v| !v.is_finite()))
        {
            return Err(invalid(format!("stope_coords[{i}] is not finite")));
        }
        for (name, col) in &self.attributes {
            if col.len() != m {
                return Err(invalid(format!(
                    "stope attribute {name:?} has {} values; there are {m} stopes",
                    col.len()
                )));
            }
            if let Some(i) = col.iter().position(|v| !v.is_finite()) {
                return Err(invalid(format!(
                    "stope attribute {name:?}[{i}] is not finite"
                )));
            }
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
        if !(self.drive_cost_per_m.is_finite() && self.drive_cost_per_m >= 0.0) {
            return Err(invalid(format!(
                "drive_cost_per_m must be finite and >= 0; got {}",
                self.drive_cost_per_m
            )));
        }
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
    for k in 0..s.p.len() {
        if s.p[k] >= 0 {
            v -= df[s.p[k] as usize] * stope_cost[k];
        }
        if s.f[k] >= 0 {
            v -= df[s.f[k] as usize] * fill_cost[k];
        }
    }
    for l in 0..s.o.len() {
        if s.o[l] >= 0 {
            v -= df[s.o[l] as usize] * capital[l];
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
        for &(s, pr, lag) in &self.arcs {
            let (s, pr) = (s as usize, pr as usize);
            let ps = self.stope_period[s];
            if ps < 0 {
                continue;
            }
            let fp = self.fill_period[pr];
            if fp < 0 || ps < fp + 1 + lag as i32 {
                return fail(format!(
                    "stope {} is mined in period {ps} before stope {} is filled (period {fp}) and cured ({lag} periods)",
                    id(s),
                    id(pr)
                ));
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
            let limits = [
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
            ];
            for (name, used, limit) in limits {
                if let Some(n) = limit
                    && used > n
                {
                    return fail(format!(
                        "{name} in period {t} is {used}, above the limit {n}"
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

    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string(self)
            .map_err(|e| invalid(format!("UndergroundStrategicSchedule to_json: {e}")))
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let s: Self = serde_json::from_str(text)
            .map_err(|e| invalid(format!("UndergroundStrategicSchedule from_json: {e}")))?;
        s.verify()?;
        Ok(s)
    }
}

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
    level_preds: Vec<Vec<usize>>,
    /// `(pred, lag)` per stope.
    preds: Vec<Vec<(usize, usize)>>,
    succs: Vec<Vec<usize>>,
    order: Vec<usize>,
    dev: Vec<f64>,
    hoist: Vec<f64>,
    fill: Vec<f64>,
    max_stopes: Option<u32>,
    max_levels: Option<u32>,
    max_open: Option<u32>,
}

impl Inst {
    fn empty(&self) -> Sched {
        Sched {
            p: vec![-1; self.m],
            f: vec![-1; self.m],
            o: vec![-1; self.nl],
        }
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
                stack.extend(&self.level_preds[l]);
            }
        }
        for l in 0..self.nl {
            if !need[l] {
                s.o[l] = -1;
            }
        }
    }

    /// The schedule without level `l`, the levels after it, and every stope they carry or
    /// that waits on a dropped stope.
    fn without_level(&self, s: &Sched, l: usize) -> Sched {
        let mut gone = vec![false; self.nl];
        gone[l] = true;
        loop {
            let mut changed = false;
            for j in 0..self.nl {
                if !gone[j] && self.level_preds[j].iter().any(|&p| gone[p]) {
                    gone[j] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let mut out = s.clone();
        for &k in &self.order {
            if out.p[k] >= 0
                && (gone[self.level_of[k]] || self.preds[k].iter().any(|&(j, _)| out.p[j] < 0))
            {
                out.p[k] = -1;
                out.f[k] = -1;
            }
        }
        for j in 0..self.nl {
            if gone[j] {
                out.o[j] = -1;
            }
        }
        self.close_unused(&mut out);
        out
    }
}

/// Greedy finish-to-start placement with running resource totals.
struct Builder<'a> {
    inst: &'a Inst,
    s: Sched,
    dev: Vec<f64>,
    hoist: Vec<f64>,
    fill: Vec<f64>,
    opened: Vec<u32>,
    active: Vec<u32>,
    levels_active: Vec<u32>,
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
        }
    }

    /// Level `l` and its ancestors that are not open by period `o`. An open level's ancestors
    /// open no later than it, so the walk stops at levels already open in time.
    fn needed(&self, l: usize, o: usize) -> Vec<usize> {
        let mut need = Vec::new();
        let mut seen = vec![false; self.inst.nl];
        let mut stack = vec![l];
        while let Some(k) = stack.pop() {
            if seen[k] {
                continue;
            }
            seen[k] = true;
            if self.s.o[k] >= 0 && self.s.o[k] as usize <= o {
                continue;
            }
            need.push(k);
            stack.extend(&self.inst.level_preds[k]);
        }
        need
    }

    /// Mines stope `k` in period `t` when every limit allows it, filling it in the earliest
    /// period with room and opening (or advancing) its level as late as possible.
    fn try_place(&mut self, k: usize, t: usize) -> bool {
        let inst = self.inst;
        let (tt, l) = (inst.tt, inst.level_of[k]);
        if t + 1 >= tt || !fits(self.hoist[t], inst.tonnes[k], inst.hoist[t]) {
            return false;
        }
        let level_active = self.active[l * tt + t] > 0;
        if inst
            .max_stopes
            .is_some_and(|n| self.active[l * tt + t] >= n)
            || (!level_active && inst.max_levels.is_some_and(|n| self.levels_active[t] >= n))
        {
            return false;
        }
        let Some(f) = (t + 1..tt).find(|&f| fits(self.fill[f], inst.fill_m3[k], inst.fill[f]))
        else {
            return false;
        };
        let mut opening = None;
        if self.s.o[l] >= 0 && self.s.o[l] as usize <= t {
            if !fits(self.dev[t], inst.drive[k], inst.dev[t]) {
                return false;
            }
        } else {
            if t > 0 && !fits(self.dev[t], inst.drive[k], inst.dev[t]) {
                return false;
            }
            for o in (0..=t).rev() {
                let need = self.needed(l, o);
                if inst
                    .max_open
                    .is_some_and(|n| self.opened[o] + need.len() as u32 > n)
                {
                    continue;
                }
                let metres: f64 = need.iter().map(|&j| inst.access[j]).sum();
                let extra = if o == t { inst.drive[k] } else { 0.0 };
                if fits(self.dev[o], metres + extra, inst.dev[o]) {
                    opening = Some((o, need));
                    break;
                }
            }
            if opening.is_none() {
                return false;
            }
        }
        if let Some((o, need)) = opening {
            for j in need {
                if let Ok(old) = usize::try_from(self.s.o[j]) {
                    self.opened[old] -= 1;
                    self.dev[old] -= inst.access[j];
                }
                self.s.o[j] = o as i32;
                self.opened[o] += 1;
                self.dev[o] += inst.access[j];
            }
        }
        self.dev[t] += inst.drive[k];
        self.hoist[t] += inst.tonnes[k];
        self.fill[f] += inst.fill_m3[k];
        if !level_active {
            self.levels_active[t] += 1;
        }
        self.active[l * tt + t] += 1;
        self.s.p[k] = t as i32;
        self.s.f[k] = f as i32;
        true
    }
}

/// Places the selected stopes in topological order, least priority first, each from its
/// start period on (then earlier), and closes unused levels.
fn construct(inst: &Inst, select: &[bool], start: &[usize], prio: &[f64]) -> Sched {
    let mut b = Builder::new(inst);
    let mut indeg: Vec<usize> = inst.preds.iter().map(Vec::len).collect();
    let mut ready: Vec<usize> = (0..inst.m).filter(|&k| indeg[k] == 0).collect();
    while !ready.is_empty() {
        let pos = (0..ready.len())
            .min_by(|&a, &c| {
                prio[ready[a]]
                    .total_cmp(&prio[ready[c]])
                    .then(ready[a].cmp(&ready[c]))
            })
            .expect("non-empty");
        let k = ready.swap_remove(pos);
        for &s in &inst.succs[k] {
            indeg[s] -= 1;
            if indeg[s] == 0 {
                ready.push(s);
            }
        }
        if !select[k] {
            continue;
        }
        let mut early = 0;
        let mut ok = true;
        for &(j, lag) in &inst.preds[k] {
            match usize::try_from(b.s.f[j]) {
                Ok(f) => early = early.max(f + 1 + lag),
                Err(_) => ok = false,
            }
        }
        if !ok || early >= inst.tt {
            continue;
        }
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

struct Strat {
    lp: LpModel,
    integer: Vec<bool>,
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

/// Appends `scale * (z[t] - z[t-1])`.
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
                let c = lp.objective()[j] + cumulative(&inst.df, t, -inst.stope_cost[k]);
                lp.set_objective(j, c)?;
            }
        }
    }
    let mut f = vec![None; m * tt];
    for k in 0..m {
        for t in 1..tt {
            f[k * tt + t] =
                Some(lp.add_col(cumulative(&inst.df, t, -inst.fill_cost[k]), 0.0, 1.0)?);
            integer.push(true);
        }
    }
    let mut lv = Vec::with_capacity(nl * tt);
    for l in 0..nl {
        for t in 0..tt {
            lv.push(lp.add_col(cumulative(&inst.df, t, -inst.capital[l]), 0.0, 1.0)?);
            integer.push(true);
        }
    }
    let mut v = vec![None; nl * tt];
    if inst.max_levels.is_some() {
        for slot in v.iter_mut() {
            *slot = Some(lp.add_col(0.0, 0.0, 1.0)?);
            integer.push(true);
        }
    }
    let inf = f64::INFINITY;
    let ycol = |k: usize| {
        let y = &y;
        move |t: usize| Some(y[k * tt + t])
    };
    let fcol = |k: usize| {
        let f = &f;
        move |t: usize| f[k * tt + t]
    };
    let lcol = |l: usize| {
        let lv = &lv;
        move |t: usize| Some(lv[l * tt + t])
    };
    for l in 0..nl {
        for t in 0..tt {
            if t > 0 {
                lp.add_row(
                    -inf,
                    0.0,
                    &[(lv[l * tt + t - 1], 1.0), (lv[l * tt + t], -1.0)],
                )?;
            }
            for &p in &inst.level_preds[l] {
                lp.add_row(-inf, 0.0, &[(lv[l * tt + t], 1.0), (lv[p * tt + t], -1.0)])?;
            }
        }
    }
    for k in 0..m {
        let l = inst.level_of[k];
        for t in 0..tt {
            let yk = y[k * tt + t];
            lp.add_row(-inf, 0.0, &[(yk, 1.0), (lv[l * tt + t], -1.0)])?;
            if let Some(fk) = f[k * tt + t] {
                lp.add_row(-inf, 0.0, &[(fk, 1.0), (y[k * tt + t - 1], -1.0)])?;
                if let Some(prev) = f[k * tt + t - 1] {
                    lp.add_row(-inf, 0.0, &[(prev, 1.0), (fk, -1.0)])?;
                }
            }
            for &(j, lag) in &inst.preds[k] {
                let tau = t as i64 - 1 - lag as i64;
                match usize::try_from(tau).ok().and_then(|tau| f[j * tt + tau]) {
                    Some(fj) => {
                        lp.add_row(-inf, 0.0, &[(yk, 1.0), (fj, -1.0)])?;
                    }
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
    for t in 0..tt {
        let mut dev = Vec::new();
        let mut hoist = Vec::new();
        let mut fill = Vec::new();
        let mut open = Vec::new();
        for l in 0..nl {
            push_delta(&mut dev, lcol(l), t, inst.access[l]);
            push_delta(&mut open, lcol(l), t, 1.0);
        }
        for k in 0..m {
            push_delta(&mut dev, ycol(k), t, inst.drive[k]);
            push_delta(&mut hoist, ycol(k), t, inst.tonnes[k]);
            push_delta(&mut fill, fcol(k), t, inst.fill_m3[k]);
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
            for l in 0..nl {
                let mut e = Vec::new();
                for k in (0..m).filter(|&k| inst.level_of[k] == l) {
                    push_delta(&mut e, ycol(k), t, 1.0);
                }
                if !e.is_empty() {
                    lp.add_row(-inf, n as f64, &e)?;
                }
            }
        }
        if let Some(n) = inst.max_levels {
            let mut e = Vec::new();
            for l in 0..nl {
                let vl = v[l * tt + t].expect("active level column");
                e.push((vl, 1.0));
                for k in (0..m).filter(|&k| inst.level_of[k] == l) {
                    let mut d = Vec::new();
                    push_delta(&mut d, ycol(k), t, 1.0);
                    d.push((vl, -1.0));
                    lp.add_row(-inf, 0.0, &d)?;
                }
            }
            lp.add_row(-inf, n as f64, &e)?;
        }
    }
    Ok(Strat {
        lp,
        integer,
        y,
        f,
        lv,
        v,
    })
}

type Incumbent = (Sched, Vec<f64>, f64);

impl Strat {
    fn int_values(&self, inst: &Inst, s: &Sched) -> Vec<(usize, f64)> {
        let tt = inst.tt;
        let on = |p: i32, t: usize| f64::from(u8::from(p >= 0 && t as i32 >= p));
        let mut out = Vec::new();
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
                    let busy = (0..inst.m).any(|k| inst.level_of[k] == l && s.p[k] == t as i32);
                    out.push((j, f64::from(u8::from(busy))));
                }
            }
        }
        out
    }

    /// The model value of a schedule with the routing LP solved, or None when its fixed
    /// binaries leave the LP infeasible.
    fn eval(&self, inst: &Inst, s: &Sched) -> Result<Option<(Vec<f64>, f64)>> {
        let mut lp = self.lp.clone();
        for (j, v) in self.int_values(inst, s) {
            if v < lp.col_lower()[j] || v > lp.col_upper()[j] {
                return Ok(None);
            }
            lp.set_col_bounds(j, v, v)?;
        }
        let sol = SimplexSolver::new(lp_settings()).solve(&lp)?;
        Ok((sol.status == LpStatus::Optimal).then_some((sol.x, sol.objective)))
    }

    fn sched_of(&self, inst: &Inst, x: &[f64]) -> Sched {
        let tt = inst.tt;
        let first = |col: &dyn Fn(usize) -> Option<usize>| {
            (0..tt)
                .find(|&t| col(t).is_some_and(|j| x[j] > 0.5))
                .map_or(-1, |t| t as i32)
        };
        let mut s = inst.empty();
        for k in 0..inst.m {
            s.p[k] = first(&|t| Some(self.y[k * tt + t]));
            s.f[k] = if s.p[k] >= 0 {
                first(&|t| self.f[k * tt + t])
            } else {
                -1
            };
        }
        for l in 0..inst.nl {
            s.o[l] = first(&|t| Some(self.lv[l * tt + t]));
        }
        s
    }

    /// Takes a MIP solution when its re-solved value beats the incumbent.
    fn adopt(&self, inst: &Inst, x: Option<&[f64]>, best: &mut Incumbent) -> Result<()> {
        let Some(x) = x else {
            return Ok(());
        };
        let mut s = self.sched_of(inst, x);
        inst.close_unused(&mut s);
        if let Some((xs, obj)) = self.eval(inst, &s)?
            && obj > best.2 + 1e-9 * best.2.abs().max(1.0)
        {
            *best = (s, xs, obj);
        }
        Ok(())
    }

    /// Drops whole levels (with the levels below them in the order) while that pays.
    fn drop_levels(&self, inst: &Inst, best: &mut Incumbent) -> Result<()> {
        loop {
            let mut improved = false;
            for l in 0..inst.nl {
                if best.0.o[l] < 0 {
                    continue;
                }
                let cand = inst.without_level(&best.0, l);
                if let Some((x, obj)) = self.eval(inst, &cand)?
                    && obj > best.2 + 1e-9 * best.2.abs().max(1.0)
                {
                    *best = (cand, x, obj);
                    improved = true;
                }
            }
            if !improved {
                return Ok(());
            }
        }
    }

    /// Branch and bound over windows of `window_periods` periods. A column family (the
    /// cumulative mining, fill, or opening indicator of one stope or level) whose event lies
    /// in or after the window is freed inside it, and its columns from the window's end to
    /// the event follow the window's last column, so the event can move into the window.
    /// Families nearest the window go first, at most `max_window_free_vars` free binaries in
    /// all; every other binary keeps the incumbent's value.
    fn window_sweep(
        &self,
        inst: &Inst,
        best: &mut Incumbent,
        settings: &StrategicSettings,
        solver: &BranchAndBoundSolver,
    ) -> Result<()> {
        let tt = inst.tt;
        let wp = settings.window_periods.min(tt);
        for a in 0..=(tt - wp) {
            let b = a + wp;
            let s = best.0.clone();
            let anchor = |p: i32| usize::try_from(p).unwrap_or(tt);
            let mut fams: Vec<(usize, u8, usize)> = Vec::new();
            for l in 0..inst.nl {
                if anchor(s.o[l]) >= a {
                    fams.push((0, 0, l));
                }
            }
            for k in 0..inst.m {
                for (kind, p) in [(1u8, s.p[k]), (2u8, s.f[k])] {
                    let an = anchor(p);
                    if an >= a {
                        fams.push((an - a, kind, k));
                    }
                }
            }
            fams.sort_unstable();
            let col_of = |kind: u8, i: usize, t: usize| -> Option<usize> {
                match kind {
                    0 => Some(self.lv[i * tt + t]),
                    1 => Some(self.y[i * tt + t]),
                    _ => self.f[i * tt + t],
                }
            };
            let mut free = vec![false; self.lp.num_cols()];
            let mut count = 0usize;
            for t in a..b {
                for l in 0..inst.nl {
                    if let Some(j) = self.v[l * tt + t] {
                        free[j] = true;
                        count += 1;
                    }
                }
            }
            let mut chosen = Vec::new();
            for &(_, kind, i) in &fams {
                let cols: Vec<usize> = (a..b).filter_map(|t| col_of(kind, i, t)).collect();
                if cols.is_empty() || count + cols.len() > settings.max_window_free_vars {
                    continue;
                }
                count += cols.len();
                for j in cols {
                    free[j] = true;
                }
                chosen.push((kind, i));
            }
            if chosen.is_empty() {
                continue;
            }
            let x0 = best.1.clone();
            let mut mip = MipModel::from_lp(self.lp.clone(), self.integer.clone())?;
            for (j, &is_int) in self.integer.iter().enumerate() {
                if is_int && !free[j] {
                    let v = x0[j].round();
                    mip.set_col_bounds(j, v, v)?;
                }
            }
            for (kind, i) in chosen {
                let an = anchor(match kind {
                    0 => s.o[i],
                    1 => s.p[i],
                    _ => s.f[i],
                });
                let Some(edge) = col_of(kind, i, b - 1) else {
                    continue;
                };
                for t in b..an.min(tt) {
                    if let Some(j) = col_of(kind, i, t) {
                        let (lo, up) = (self.lp.col_lower()[j], self.lp.col_upper()[j]);
                        mip.set_col_bounds(j, lo, up)?;
                        mip.add_row(0.0, 0.0, &[(j, 1.0), (edge, -1.0)])?;
                    }
                }
            }
            let sol = solver.solve_with_start(&mip, Some(&x0))?;
            self.adopt(inst, sol.x.as_deref(), best)?;
        }
        Ok(())
    }
}

fn primary_flags(stopes: &StrategicStopes, settings: &StrategicSettings) -> Result<Vec<bool>> {
    let m = stopes.len();
    let adj = face_adjacency(m, &settings.shared_faces)?;
    match &settings.primary {
        Some(p) => {
            if p.len() != m {
                return Err(invalid(format!(
                    "primary_flags has {} entries; there are {m} stopes",
                    p.len()
                )));
            }
            for (a, list) in adj.iter().enumerate() {
                for &b in list {
                    if a < b && p[a] == p[b] {
                        let which = if p[a] { "primary" } else { "secondary" };
                        return Err(invalid(format!(
                            "stopes {} and {} share a face but are both {which}",
                            stopes.stope_id[a], stopes.stope_id[b]
                        )));
                    }
                }
            }
            Ok(p.clone())
        }
        None => {
            let order: Vec<f64> = stopes.stope_id.iter().map(|&i| f64::from(i)).collect();
            colour_primary_secondary(
                m,
                &settings.shared_faces,
                Some(&order),
                Some(&stopes.stope_id),
            )
        }
    }
}

/// Primary/secondary (P5) and vertical (P6) arcs, `(succ, pred, lag)`, duplicates merged
/// with the largest lag.
fn stope_arcs(
    stopes: &StrategicStopes,
    primary: &[bool],
    settings: &StrategicSettings,
) -> Result<Vec<(u32, u32, u16)>> {
    let m = stopes.len();
    let mut map: BTreeMap<(u32, u32), u16> = BTreeMap::new();
    let mut add = |s: usize, p: usize, lag: u16| {
        let e = map.entry((s as u32, p as u32)).or_insert(lag);
        *e = (*e).max(lag);
    };
    for &(a, b) in &settings.shared_faces {
        let (a, b) = (a as usize, b as usize);
        let (p, s) = if primary[a] { (a, b) } else { (b, a) };
        add(s, p, stopes.cure_lag_periods[p]);
    }
    let progression = LevelProgression::per_pair(&settings.progression, settings.vertical.len())?;
    for (row, &(a, b)) in settings.vertical.iter().enumerate() {
        let (a, b) = (a as usize, b as usize);
        if a >= m || b >= m {
            return Err(invalid(format!(
                "vertical_stope_arcs row {row} = ({a}, {b}) names a stope outside [0, {m})"
            )));
        }
        let (la, lb) = (stopes.level[a], stopes.level[b]);
        if la == lb {
            return Err(invalid(format!(
                "vertical_stope_arcs row {row} joins stopes {} and {} on the same level {la}",
                stopes.stope_id[a], stopes.stope_id[b]
            )));
        }
        let (lower, upper) = if la < lb { (a, b) } else { (b, a) };
        let (first, second) = match progression[row] {
            LevelProgression::Overhand => (lower, upper),
            LevelProgression::Underhand => (upper, lower),
        };
        add(second, first, stopes.cure_lag_periods[first]);
    }
    Ok(map.into_iter().map(|((s, p), lag)| (s, p, lag)).collect())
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
    let primary = primary_flags(&stopes, settings)?;
    let arcs = stope_arcs(&stopes, &primary, settings)?;
    let mut preds = vec![Vec::new(); m];
    let mut succs = vec![Vec::new(); m];
    for &(s, p, lag) in &arcs {
        preds[s as usize].push((p as usize, lag as usize));
        succs[p as usize].push(s as usize);
    }
    let mut indeg: Vec<usize> = preds.iter().map(Vec::len).collect();
    let mut ready: Vec<usize> = (0..m).rev().filter(|&k| indeg[k] == 0).collect();
    let mut order = Vec::with_capacity(m);
    while let Some(k) = ready.pop() {
        order.push(k);
        for &s in &succs[k] {
            indeg[s] -= 1;
            if indeg[s] == 0 {
                ready.push(s);
            }
        }
    }
    if order.len() < m {
        let ids: Vec<u32> = (0..m)
            .filter(|&k| indeg[k] > 0)
            .map(|k| stopes.stope_id[k])
            .collect();
        return Err(invalid(format!(
            "the stope sequencing arcs form a cycle through stopes {ids:?}"
        )));
    }
    let caps = capacity.limits(tt)?;
    let (stope_cost, fill_cost) = stopes.costs(settings.drive_cost_per_m);
    let inst = Inst {
        tt,
        df: horizon.economic_df.clone(),
        m,
        nl,
        level_of,
        tonnes: stopes.tonnes.clone(),
        drive: stopes.drive_metres.clone(),
        fill_m3: stopes.backfill_m3.clone(),
        stope_cost,
        fill_cost,
        capital: levels.capital_cost.clone(),
        access: levels.access_metres.clone(),
        level_preds,
        preds,
        succs,
        order,
        dev: caps[..tt].to_vec(),
        hoist: caps[tt..2 * tt].to_vec(),
        fill: caps[2 * tt..].to_vec(),
        max_stopes: capacity.max_active_stopes_per_level,
        max_levels: settings.max_active_levels_per_period,
        max_open: levels.max_levels_opened_per_period,
    };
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

    let ns = destinations.len() + stockpiles.len();
    let side = destination_limits.len() + blending.len();
    let cols = m * tt * (ns + 2)
        + nl * tt * 2
        + stockpiles.len() * model.jmax * (destinations.len() + 1) * tt;
    let rows = m * tt * 6
        + arcs.len() * tt
        + nl * tt * 4
        + tt * (8 + 2 * side)
        + stockpiles.len() * model.jmax * tt * 2;
    let nnz = m * tt * (ns * (3 + 2 * side) + 12) + arcs.len() * tt * 2 + nl * tt * 8;
    let node_bytes = (cols + rows) as u64 * 16;
    ensure_budget(
        nnz as u64 * 48
            + (cols + rows) as u64 * 256
            + node_bytes * settings.node_limit.min(100_000),
        settings.max_memory_bytes,
        "the underground strategic model",
    )?;

    let strat = build(&inst, &model)?;
    let sol = SimplexSolver::new(lp_settings()).solve(&strat.lp)?;
    match sol.status {
        LpStatus::Optimal => {}
        LpStatus::Infeasible => {
            return Err(SchedulingError::InfeasibleSchedule {
                period: 0,
                row: "the destination limit, stockpile, and blending rows of the strategic LP"
                    .into(),
                violation: f64::NAN,
            });
        }
        other => {
            return Err(SchedulingError::SolverError(format!(
                "the strategic LP relaxation ended {}",
                other.as_str()
            )));
        }
    }
    let lp_upper_bound = sol.objective;
    let ylp: Vec<f64> = strat.y.iter().map(|&j| sol.x[j].clamp(0.0, 1.0)).collect();
    let tbar: Vec<f64> = (0..m)
        .map(|k| (0..tt).map(|t| 1.0 - ylp[k * tt + t]).sum())
        .collect();
    let mut cands = vec![inst.empty()];
    for &alpha in &settings.alpha_points {
        let select: Vec<bool> = (0..m).map(|k| ylp[k * tt + tt - 1] >= alpha).collect();
        let start: Vec<usize> = (0..m)
            .map(|k| (0..tt).find(|&t| ylp[k * tt + t] >= alpha).unwrap_or(0))
            .collect();
        cands.push(construct(&inst, &select, &start, &tbar));
    }
    cands.push(construct(&inst, &vec![true; m], &vec![0; m], &tbar));
    let mut best: Option<Incumbent> = None;
    for (i, c) in cands.iter().enumerate() {
        if cands[..i].contains(c) {
            continue;
        }
        if let Some((x, obj)) = strat.eval(&inst, c)?
            && best
                .as_ref()
                .is_none_or(|b| obj > b.2 + 1e-9 * b.2.abs().max(1.0))
        {
            best = Some((c.clone(), x, obj));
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
    strat.drop_levels(&inst, &mut best)?;

    let solver = BranchAndBoundSolver::new(mip_settings(
        settings.seed,
        rayon::current_num_threads(),
        Some(settings.node_limit),
    ));
    let mut method = "heuristic";
    let mut mip_status = None;
    let mut exact_optimal = false;
    if m * tt <= settings.exact_threshold_stope_periods {
        let mip = MipModel::from_lp(strat.lp.clone(), strat.integer.clone())?;
        let out = solver.solve_with_start(&mip, Some(&best.1))?;
        strat.adopt(&inst, out.x.as_deref(), &mut best)?;
        exact_optimal = out.report.status == MipStatus::Optimal;
        method = if exact_optimal {
            "exact"
        } else {
            "exact_node_limit"
        };
        mip_status = Some(out.report.status.as_str().to_string());
    }
    if !exact_optimal {
        strat.window_sweep(&inst, &mut best, settings, &solver)?;
        strat.drop_levels(&inst, &mut best)?;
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
        }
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
