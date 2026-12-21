//! The short-term model and its exact LP or MIP solve.
//!
//! With `y[p, b]` the cumulative fraction of unit `p` mined by the end of bucket `b` and
//! `w[p, d, b]` the fraction sent to destination `d` in bucket `b`, the model maximizes
//! `sum_b delta_b sum_{p,d} v[p, d] w[p, d, b]` minus discounted soft blending penalties
//! subject to
//!
//! - `sum_d w[p, d, b] = y[p, b] - y[p, b - 1]` inside the unit's window and `y = 0` before it;
//! - `y[p, b] <= y[q, b - lag]` for every arc `(p, q)` (unit `p` needs unit `q`);
//! - `y[p, end_p] = 1` for units of a strict parent period;
//! - `sum consumption * w <= H_b * alpha[b, e] * K_e * R_e` for every limit and bucket;
//! - linear head-grade bounds `sum_p M_p (g_p - G) w[p, d, b]` per bucket;
//! - parent-period destination tonnes and processed metal equal to their targets.

use std::collections::BTreeMap;

use mineplanning_core::NeumaierSum;
use mineplanning_solver::{
    BranchAndBoundSolver, LpModel, LpStatus, MipModel, MipSettings, MipStatus, PrecedenceGraph,
    Sense, SimplexSolver,
};
use minescheduling_core::balance::rel_err;
use minescheduling_core::economics::check_destinations;
use minescheduling_core::error::{check_all_nonneg, check_len, invalid};
use minescheduling_core::memory::ensure_budget;
use minescheduling_core::{DestinationRule, Result, SchedulingError, impl_json};
use minescheduling_openpit::BlendingConstraint;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::calendar::{AvailabilityCalendar, EquipmentRateLimit, RateTarget};
use crate::reconciliation::{ParentPeriodTarget, Windows, check_capacity, unit_windows};

/// Relative tolerance of capacity, blending, and target rows in [`ShortTermSchedule::verify`];
/// the simplex works to a primal tolerance of 1e-7 on the scaled model.
pub const ROW_TOL: f64 = 1e-6;
/// Relative tolerance of the mass, metal, and reconciliation balances.
pub const BALANCE_TOL: f64 = 1e-9;

fn solver_error(message: impl Into<String>) -> SchedulingError {
    SchedulingError::SolverError(message.into())
}

fn sum_neumaier(iter: impl Iterator<Item = f64>) -> f64 {
    let mut s = NeumaierSum::new();
    for v in iter {
        s.add(v);
    }
    s.total()
}

fn dest_index(destinations: &[DestinationRule], name: &str, what: &str) -> Result<usize> {
    destinations
        .iter()
        .position(|d| d.name == name)
        .ok_or_else(|| {
            invalid(format!(
                "{what} names destination {name:?}, which is not passed"
            ))
        })
}

/// Pre-resolved rate limit target to avoid per-cell map lookups and string comparisons.
enum ResolvedTarget<'a> {
    TotalTonnes,
    DestinationTonnes(usize),
    Attribute(&'a [f64]),
}

fn resolve_limits<'a>(inp: &'a ShortTermInput) -> Vec<ResolvedTarget<'a>> {
    inp.limits
        .iter()
        .map(|lim| match &lim.target {
            RateTarget::TotalTonnes => ResolvedTarget::TotalTonnes,
            RateTarget::DestinationTonnes(name) => {
                let d = dest_index(&inp.destinations, name, "limit").expect("checked");
                ResolvedTarget::DestinationTonnes(d)
            }
            RateTarget::Attribute(a) => ResolvedTarget::Attribute(inp.attributes[a].as_slice()),
        })
        .collect()
}

/// Units, precedence, calendar, and limits of one short-term schedule.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShortTermInput {
    pub coords: Vec<[f64; 3]>,
    pub tonnes: Vec<f64>,
    pub attributes: BTreeMap<String, Vec<f64>>,
    /// `(p, q)`: unit `p` needs unit `q`.
    pub arcs: Vec<(u32, u32)>,
    /// Bucket lag of each arc; empty means 0 for all. With lag `l`, unit `p` may have no more
    /// mined by bucket `b` than unit `q` had by bucket `b - l`.
    pub arc_lags: Vec<u32>,
    pub calendar: AvailabilityCalendar,
    pub destinations: Vec<DestinationRule>,
    pub limits: Vec<EquipmentRateLimit>,
    pub blending: Vec<BlendingConstraint>,
    pub targets: Vec<ParentPeriodTarget>,
}

impl ShortTermInput {
    fn lag(&self, a: usize) -> usize {
        self.arc_lags.get(a).copied().unwrap_or(0) as usize
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShortTermSettings {
    /// Units may split across buckets (LP); otherwise each unit goes to one bucket (MIP).
    pub allow_partial: bool,
    pub node_limit: Option<u64>,
    pub max_memory_bytes: Option<u64>,
    pub seed: u64,
}

impl Default for ShortTermSettings {
    fn default() -> Self {
        Self {
            allow_partial: true,
            node_limit: Some(200_000),
            max_memory_bytes: None,
            seed: 42,
        }
    }
}

/// A solved short-term schedule. Flat arrays: `extraction[p * B + b]`,
/// `routing[(p * D + d) * B + b]`, `value[p * D + d]`, and `limit_usage[l * B + b]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShortTermSchedule {
    pub input: ShortTermInput,
    pub settings: ShortTermSettings,
    pub value: Vec<f64>,
    pub extraction: Vec<f64>,
    pub routing: Vec<f64>,
    /// Bucket with the largest share of each unit (earliest on ties), -1 when unmined.
    pub bucket: Vec<i32>,
    pub limit_usage: Vec<f64>,
    pub limit_capacity: Vec<f64>,
    /// Undiscounted value of the routed tonnes per bucket.
    pub cash_flow: Vec<f64>,
    /// Undiscounted soft blending penalty per bucket.
    pub penalty: Vec<f64>,
    pub objective: f64,
    pub lp_upper_bound: f64,
    pub gap_abs: f64,
    pub gap_rel: f64,
    /// `"lp"`, `"mip"`, or `"mip_node_limit"`.
    pub method: String,
    pub mip_status: Option<String>,
    /// Relative error per `"<parent>:<quantity>"`.
    pub reconciliation: BTreeMap<String, f64>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum UnitYMode {
    /// Precedence-free unit in LP mode: no `y` cols, single `sum w (= or <=) 1` row.
    Eliminated,
    /// Strict unit with `y[p, end] = 1.0` substituted directly into the last linking row.
    SubstLast,
    /// Full `y[p, blk..len]` columns.
    Full,
}

struct CompModel {
    lp: LpModel,
    integer: Vec<bool>,
    y_mode: Vec<UnitYMode>,
    ycol: Vec<usize>,
    wcol: Vec<usize>,
    /// Active destinations per local unit `u`: `&ad_ids[ad_off[u]..ad_off[u + 1]]`.
    ad_off: Vec<usize>,
    ad_ids: Vec<usize>,
    /// Soft blending deviations: column, bucket, penalty per unit.
    devs: Vec<(usize, usize, f64)>,
    /// Elastic slacks: column, row name, period, scale.
    slacks: Vec<(usize, String, usize, f64)>,
}

struct ResolvedBlend<'a> {
    dest: usize,
    grade: &'a [f64],
    gmin: Vec<Option<f64>>,
    gmax: Vec<Option<f64>>,
    soft_penalty: Option<f64>,
    dest_name: &'a str,
    attr_name: &'a str,
}

struct ResolvedTargetRow<'a> {
    parent_period: usize,
    start: usize,
    end: usize,
    ore_targets: Vec<(usize, &'a str, f64)>,
    metal_targets: Vec<(&'a [f64], &'a str, f64)>,
}

struct Component {
    units: Vec<usize>,
    buckets: Vec<usize>,
    arcs: Vec<usize>,
    targets: Vec<usize>,
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            if ra < rb {
                self.parent[rb] = ra;
            } else {
                self.parent[ra] = rb;
            }
        }
    }
}

struct Prepared<'a> {
    inp: &'a ShortTermInput,
    win: &'a Windows,
    n: usize,
    nb: usize,
    nd: usize,
    value: &'a [f64],
    caps: &'a [Vec<f64>],
    blocked: Vec<usize>,
    has_active_prec: Vec<bool>,
    resolved_limits: Vec<ResolvedTarget<'a>>,
    constrained_dest: Vec<bool>,
    resolved_blending: Vec<ResolvedBlend<'a>>,
    resolved_targets: Vec<ResolvedTargetRow<'a>>,
    processing_dests: Vec<usize>,
    unit_to_local: Vec<usize>,
    bucket_to_local: Vec<usize>,
    partial: bool,
}

struct LpCtx {
    lp: LpModel,
    integer: Vec<bool>,
    slacks: Vec<(usize, String, usize, f64)>,
}

impl LpCtx {
    fn add_col(&mut self, obj: f64, lo: f64, hi: f64, is_int: bool) -> Result<usize> {
        self.integer.push(is_int);
        Ok(self.lp.add_col(obj, lo, hi)?)
    }

    fn add_slack(
        &mut self,
        row: usize,
        sign: f64,
        name: String,
        t: usize,
        scale: f64,
    ) -> Result<()> {
        let col = self
            .lp
            .add_col_with(-1.0 / scale, 0.0, f64::INFINITY, &[(row, sign)])?;
        self.integer.push(false);
        self.slacks.push((col, name, t, scale));
        Ok(())
    }
}

struct CompSolution {
    model: CompModel,
    x: Vec<f64>,
    bound: f64,
    mip_status: Option<String>,
}

enum CompOutcome {
    Solved(Box<CompSolution>),
    Infeasible,
    Err(SchedulingError),
}

impl<'a> Prepared<'a> {
    fn new(
        inp: &'a ShortTermInput,
        win: &'a Windows,
        value: &'a [f64],
        caps: &'a [Vec<f64>],
        partial: bool,
    ) -> Result<(Self, Vec<Component>)> {
        let (n, nb, nd) = (
            inp.tonnes.len(),
            inp.calendar.num_buckets(),
            inp.destinations.len(),
        );

        // Single-hop blocked buckets per unit: y[p, b] = 0 for b < start_q + lag.
        let mut blocked = vec![0usize; n];
        for (a, &(p, q)) in inp.arcs.iter().enumerate() {
            let (p, q) = (p as usize, q as usize);
            let open = (win.start[q] + inp.lag(a)).saturating_sub(win.start[p]);
            blocked[p] = blocked[p].max(open);
        }
        // Check immediate strict infeasibility (`lo > hi`) before component solve.
        for p in 0..n {
            let len = win.end[p] - win.start[p] + 1;
            if win.strict[p] && blocked[p] >= len {
                return Err(SchedulingError::InfeasibleSchedule {
                    period: inp.targets[win.target[p].unwrap_or(0)].parent_period,
                    row: format!("precedence of unit {p}"),
                    violation: inp.tonnes[p],
                });
            }
        }

        let resolved_limits = resolve_limits(inp);
        let mut constrained_dest = vec![false; nd];
        for lim in &resolved_limits {
            if let ResolvedTarget::DestinationTonnes(d) = *lim {
                constrained_dest[d] = true;
            }
        }
        let mut resolved_blending = Vec::with_capacity(inp.blending.len());
        for c in &inp.blending {
            let dest = dest_index(&inp.destinations, &c.destination, "a blending bound")?;
            let grade = inp.attributes[&c.attribute].as_slice();
            let gmin = c.per_period(&c.min_grade, nb)?;
            let gmax = c.per_period(&c.max_grade, nb)?;
            resolved_blending.push(ResolvedBlend {
                dest,
                grade,
                gmin,
                gmax,
                soft_penalty: c.soft_penalty_per_unit,
                dest_name: c.destination.as_str(),
                attr_name: c.attribute.as_str(),
            });
        }
        let mut resolved_targets = Vec::with_capacity(inp.targets.len());
        for tg in &inp.targets {
            let (start, end) = inp
                .calendar
                .window(tg.parent_period)
                .expect("checked window");
            let mut ore_targets = Vec::with_capacity(tg.target_ore_tonnes.len());
            for (dname, &goal) in &tg.target_ore_tonnes {
                let d = dest_index(&inp.destinations, dname, "a parent-period target")?;
                ore_targets.push((d, dname.as_str(), goal));
            }
            let mut metal_targets = Vec::with_capacity(tg.target_metal.len());
            for (attr, &goal) in &tg.target_metal {
                metal_targets.push((inp.attributes[attr].as_slice(), attr.as_str(), goal));
            }
            resolved_targets.push(ResolvedTargetRow {
                parent_period: tg.parent_period,
                start,
                end,
                ore_targets,
                metal_targets,
            });
        }
        let processing_dests: Vec<usize> = (0..nd)
            .filter(|&d| inp.destinations[d].kind.is_processing())
            .collect();

        // Identify active precedence arcs (not skipped by `b - lag >= end[q] && strict[q]`).
        let mut has_active_prec = vec![false; n];
        let mut active_arcs = Vec::new();
        for (a, &(p, q)) in inp.arcs.iter().enumerate() {
            let (p, q, lag) = (p as usize, q as usize, inp.lag(a));
            let b_start = win.start[p] + blocked[p];
            if b_start <= win.end[p] && !(b_start >= lag + win.end[q] && win.strict[q]) {
                has_active_prec[p] = true;
                has_active_prec[q] = true;
                active_arcs.push(a);
            }
        }

        // Exact connected-component decomposition over buckets (0..nb) and units (nb..nb+n).
        let mut uf = UnionFind::new(nb + n);
        for p in 0..n {
            let b_start = win.start[p] + blocked[p];
            if b_start <= win.end[p] {
                uf.union(nb + p, b_start);
                for b in (b_start + 1)..=win.end[p] {
                    uf.union(b - 1, b);
                }
            }
        }
        for rt in &resolved_targets {
            if !rt.ore_targets.is_empty() || !rt.metal_targets.is_empty() {
                for b in (rt.start + 1)..=rt.end {
                    uf.union(rt.start, b);
                }
            }
        }
        for &a in &active_arcs {
            let (p, q) = (inp.arcs[a].0 as usize, inp.arcs[a].1 as usize);
            uf.union(nb + p, nb + q);
        }

        // Assign deterministic component IDs in ascending bucket/unit order.
        let mut root_to_comp = vec![usize::MAX; nb + n];
        let mut comps: Vec<Component> = Vec::new();
        let mut comp_of = |uf: &mut UnionFind, node: usize, comps: &mut Vec<Component>| -> usize {
            let r = uf.find(node);
            if root_to_comp[r] == usize::MAX {
                root_to_comp[r] = comps.len();
                comps.push(Component {
                    units: Vec::new(),
                    buckets: Vec::new(),
                    arcs: Vec::new(),
                    targets: Vec::new(),
                });
            }
            root_to_comp[r]
        };

        for b in 0..nb {
            let c = comp_of(&mut uf, b, &mut comps);
            comps[c].buckets.push(b);
        }
        for p in 0..n {
            let b_start = win.start[p] + blocked[p];
            if b_start <= win.end[p] {
                let c = comp_of(&mut uf, nb + p, &mut comps);
                comps[c].units.push(p);
            }
        }
        for &a in &active_arcs {
            let p = inp.arcs[a].0 as usize;
            let c = root_to_comp[uf.find(nb + p)];
            comps[c].arcs.push(a);
        }
        for (ti, rt) in resolved_targets.iter().enumerate() {
            if !rt.ore_targets.is_empty() || !rt.metal_targets.is_empty() {
                let c = root_to_comp[uf.find(rt.start)];
                comps[c].targets.push(ti);
            }
        }

        let active_comps: Vec<Component> = comps
            .into_iter()
            .filter(|c| !c.units.is_empty() || !c.targets.is_empty())
            .collect();

        let mut unit_to_local = vec![usize::MAX; n];
        let mut bucket_to_local = vec![usize::MAX; nb];
        for comp in &active_comps {
            for (lu, &p) in comp.units.iter().enumerate() {
                unit_to_local[p] = lu;
            }
            for (lb, &b) in comp.buckets.iter().enumerate() {
                bucket_to_local[b] = lb;
            }
        }

        let prep = Self {
            inp,
            win,
            n,
            nb,
            nd,
            value,
            caps,
            blocked,
            has_active_prec,
            resolved_limits,
            constrained_dest,
            resolved_blending,
            resolved_targets,
            processing_dests,
            unit_to_local,
            bucket_to_local,
            partial,
        };
        Ok((prep, active_comps))
    }

    fn len(&self, p: usize) -> usize {
        self.win.end[p] - self.win.start[p] + 1
    }

    fn best_dest(&self, p: usize) -> usize {
        let base = p * self.nd;
        (0..self.nd)
            .max_by(|&a, &c| {
                self.value[base + a]
                    .total_cmp(&self.value[base + c])
                    .then(c.cmp(&a))
            })
            .unwrap_or(0)
    }

    fn build_component(&self, comp: &Component, elastic: bool) -> Result<CompModel> {
        let (nd, inp) = (self.nd, self.inp);
        let df = &inp.calendar.discount_factors;
        let cn = comp.units.len();
        let cb = comp.buckets.len();
        let mut ctx = LpCtx {
            lp: LpModel::new(Sense::Maximize),
            integer: Vec::new(),
            slacks: Vec::new(),
        };

        // Precompute active destinations per local unit (exact dominated-destination pruning).
        let can_prune_dest =
            !elastic && self.resolved_blending.is_empty() && comp.targets.is_empty();
        let mut ad_off = Vec::with_capacity(cn + 1);
        let mut ad_ids = Vec::with_capacity(cn * nd);
        ad_off.push(0);
        for &p in &comp.units {
            if !can_prune_dest {
                ad_ids.extend(0..nd);
            } else if inp.tonnes[p] == 0.0 {
                // Zero-tonne unit has identical consumption on every destination: keep best only.
                ad_ids.push(self.best_dest(p));
            } else {
                let base = p * nd;
                let best_unconstrained =
                    (0..nd)
                        .filter(|&d| !self.constrained_dest[d])
                        .max_by(|&a, &c| {
                            self.value[base + a]
                                .total_cmp(&self.value[base + c])
                                .then(c.cmp(&a))
                        });
                if let Some(bu) = best_unconstrained {
                    let v_bu = self.value[base + bu];
                    for d in 0..nd {
                        if d == bu
                            || (self.constrained_dest[d]
                                && (self.value[base + d] > v_bu
                                    || (self.value[base + d] == v_bu && d < bu)))
                        {
                            ad_ids.push(d);
                        }
                    }
                } else {
                    ad_ids.extend(0..nd);
                }
            }
            ad_off.push(ad_ids.len());
        }

        // Build per-bucket unit adjacency once for this component.
        let mut bucket_units: Vec<Vec<usize>> = vec![Vec::new(); cb];
        for (lu, &p) in comp.units.iter().enumerate() {
            let b_start = self.win.start[p] + self.blocked[p];
            for b in b_start..=self.win.end[p] {
                bucket_units[self.bucket_to_local[b]].push(lu);
            }
        }

        // Create variables.
        let mut y_mode = Vec::with_capacity(cn);
        let mut ycol = vec![0usize; cn];
        let mut wcol = vec![0usize; cn];
        for (lu, &p) in comp.units.iter().enumerate() {
            let (s, len, blk) = (self.win.start[p], self.len(p), self.blocked[p]);
            let active_len = len - blk;
            let mode = if !elastic && self.partial && !self.has_active_prec[p] {
                UnitYMode::Eliminated
            } else if !elastic && self.win.strict[p] {
                UnitYMode::SubstLast
            } else {
                UnitYMode::Full
            };
            y_mode.push(mode);
            ycol[lu] = ctx.lp.num_cols();
            match mode {
                UnitYMode::Eliminated => {}
                UnitYMode::SubstLast => {
                    for _ in 0..(active_len - 1) {
                        ctx.add_col(0.0, 0.0, 1.0, !self.partial)?;
                    }
                }
                UnitYMode::Full => {
                    for _ in 0..active_len {
                        ctx.add_col(0.0, 0.0, 1.0, !self.partial)?;
                    }
                }
            }
            wcol[lu] = ctx.lp.num_cols();
            let dests = &ad_ids[ad_off[lu]..ad_off[lu + 1]];
            for k in blk..len {
                let df_b = df[s + k];
                for &d in dests {
                    let obj = if elastic {
                        0.0
                    } else {
                        df_b * self.value[p * nd + d]
                    };
                    ctx.add_col(obj, 0.0, 1.0, false)?;
                }
            }
        }

        let w_pos = |lu: usize, k: usize, pos: usize| -> usize {
            let p = comp.units[lu];
            let nad = ad_off[lu + 1] - ad_off[lu];
            wcol[lu] + (k - self.blocked[p]) * nad + pos
        };
        let y_col = |lu: usize, b: usize| -> usize {
            let p = comp.units[lu];
            ycol[lu] + (b - self.win.start[p] - self.blocked[p])
        };

        let mut devs = Vec::new();
        let mut entries = Vec::new();

        // Linking / unit-total rows.
        for (lu, &p) in comp.units.iter().enumerate() {
            let (s, len, blk) = (self.win.start[p], self.len(p), self.blocked[p]);
            let nad = ad_off[lu + 1] - ad_off[lu];
            match y_mode[lu] {
                UnitYMode::Eliminated => {
                    entries.clear();
                    for k in blk..len {
                        for pos in 0..nad {
                            entries.push((w_pos(lu, k, pos), 1.0));
                        }
                    }
                    let lo = if self.win.strict[p] {
                        1.0
                    } else {
                        f64::NEG_INFINITY
                    };
                    ctx.lp.add_row(lo, 1.0, &entries)?;
                }
                UnitYMode::SubstLast => {
                    for k in blk..len {
                        entries.clear();
                        for pos in 0..nad {
                            entries.push((w_pos(lu, k, pos), 1.0));
                        }
                        if k == len - 1 {
                            if k > blk {
                                entries.push((y_col(lu, s + k - 1), 1.0));
                            }
                            ctx.lp.add_row(1.0, 1.0, &entries)?;
                        } else {
                            entries.push((y_col(lu, s + k), -1.0));
                            if k > blk {
                                entries.push((y_col(lu, s + k - 1), 1.0));
                            }
                            ctx.lp.add_row(0.0, 0.0, &entries)?;
                        }
                    }
                }
                UnitYMode::Full => {
                    for k in blk..len {
                        entries.clear();
                        for pos in 0..nad {
                            entries.push((w_pos(lu, k, pos), 1.0));
                        }
                        entries.push((y_col(lu, s + k), -1.0));
                        if k > blk {
                            entries.push((y_col(lu, s + k - 1), 1.0));
                        }
                        ctx.lp.add_row(0.0, 0.0, &entries)?;
                    }
                }
            }
        }

        // Precedence rows.
        for &a in &comp.arcs {
            let (p, q, lag) = (inp.arcs[a].0 as usize, inp.arcs[a].1 as usize, inp.lag(a));
            let (lp_u, lq_u) = (self.unit_to_local[p], self.unit_to_local[q]);
            let b_start_p = self.win.start[p] + self.blocked[p];
            let b_start_q = self.win.start[q] + self.blocked[q];
            for b in b_start_p..=self.win.end[p] {
                let bq_raw = b - lag;
                if !elastic && bq_raw >= self.win.end[q] && self.win.strict[q] {
                    continue;
                }
                let bq = bq_raw.min(self.win.end[q]);
                let p_is_one = y_mode[lp_u] == UnitYMode::SubstLast && b == self.win.end[p];
                let q_is_zero = bq < b_start_q;
                let q_is_one = y_mode[lq_u] == UnitYMode::SubstLast && bq == self.win.end[q];
                if q_is_one {
                    continue;
                }
                if q_is_zero {
                    if p_is_one {
                        ctx.lp.add_row(f64::NEG_INFINITY, -1.0, &[])?;
                    } else {
                        ctx.lp
                            .add_row(f64::NEG_INFINITY, 0.0, &[(y_col(lp_u, b), 1.0)])?;
                    }
                } else if p_is_one {
                    ctx.lp
                        .add_row(1.0, f64::INFINITY, &[(y_col(lq_u, bq), 1.0)])?;
                } else {
                    ctx.lp.add_row(
                        f64::NEG_INFINITY,
                        0.0,
                        &[(y_col(lp_u, b), 1.0), (y_col(lq_u, bq), -1.0)],
                    )?;
                }
            }
        }

        // Equipment and plant limits.
        for (l, target) in self.resolved_limits.iter().enumerate() {
            let lim = &inp.limits[l];
            for (lb, &b) in comp.buckets.iter().enumerate() {
                entries.clear();
                match *target {
                    ResolvedTarget::TotalTonnes => {
                        for &lu in &bucket_units[lb] {
                            let p = comp.units[lu];
                            let c = inp.tonnes[p];
                            if c != 0.0 {
                                let k = b - self.win.start[p];
                                let nad = ad_off[lu + 1] - ad_off[lu];
                                for pos in 0..nad {
                                    entries.push((w_pos(lu, k, pos), c));
                                }
                            }
                        }
                    }
                    ResolvedTarget::Attribute(attr) => {
                        for &lu in &bucket_units[lb] {
                            let p = comp.units[lu];
                            let c = attr[p];
                            if c != 0.0 {
                                let k = b - self.win.start[p];
                                let nad = ad_off[lu + 1] - ad_off[lu];
                                for pos in 0..nad {
                                    entries.push((w_pos(lu, k, pos), c));
                                }
                            }
                        }
                    }
                    ResolvedTarget::DestinationTonnes(d_lim) => {
                        for &lu in &bucket_units[lb] {
                            let p = comp.units[lu];
                            let c = inp.tonnes[p];
                            if c != 0.0 {
                                let dests = &ad_ids[ad_off[lu]..ad_off[lu + 1]];
                                if let Some(pos) = dests.iter().position(|&d| d == d_lim) {
                                    let k = b - self.win.start[p];
                                    entries.push((w_pos(lu, k, pos), c));
                                }
                            }
                        }
                    }
                }
                if entries.is_empty() {
                    continue;
                }
                let cap = self.caps[l][b];
                let row = ctx.lp.add_row(f64::NEG_INFINITY, cap, &entries)?;
                if elastic {
                    ctx.add_slack(row, -1.0, lim.resource_name.clone(), b, cap.max(1.0))?;
                }
            }
        }

        // Head-grade bounds.
        for c in &self.resolved_blending {
            let d = c.dest;
            for (lb, &b) in comp.buckets.iter().enumerate() {
                for (bound, is_min) in [(c.gmin[b], true), (c.gmax[b], false)] {
                    let Some(gb) = bound else { continue };
                    entries.clear();
                    let mut scale = 1.0f64;
                    for &lu in &bucket_units[lb] {
                        let p = comp.units[lu];
                        let coef = inp.tonnes[p] * (c.grade[p] - gb);
                        if coef != 0.0 {
                            let k = b - self.win.start[p];
                            // When blending is non-empty, can_prune_dest is false, so pos == d.
                            entries.push((w_pos(lu, k, d), coef));
                            scale = scale.max(inp.tonnes[p] * gb.max(1e-12));
                        }
                    }
                    if entries.is_empty() {
                        continue;
                    }
                    let (lo, hi, sign) = if is_min {
                        (0.0, f64::INFINITY, 1.0)
                    } else {
                        (f64::NEG_INFINITY, 0.0, -1.0)
                    };
                    let row = ctx.lp.add_row(lo, hi, &entries)?;
                    if let Some(pen) = c.soft_penalty {
                        let obj = if elastic { 0.0 } else { -df[b] * pen };
                        let col = ctx
                            .lp
                            .add_col_with(obj, 0.0, f64::INFINITY, &[(row, sign)])?;
                        ctx.integer.push(false);
                        devs.push((col, b, pen));
                    } else if elastic {
                        let tag = if is_min { "min" } else { "max" };
                        let name = format!("{}_{}_{tag}_grade", c.dest_name, c.attr_name);
                        ctx.add_slack(row, sign, name, b, scale)?;
                    }
                }
            }
        }

        // Parent-period targets in this component.
        for &ti in &comp.targets {
            let rt = &self.resolved_targets[ti];
            let (s, e) = (rt.start, rt.end);
            let mut add_target = |entries: &[(usize, f64)],
                                  goal: f64,
                                  name: String|
             -> Result<()> {
                let row = ctx.lp.add_row(goal, goal, entries)?;
                if elastic {
                    for sign in [1.0, -1.0] {
                        ctx.add_slack(row, sign, name.clone(), rt.parent_period, goal.max(1.0))?;
                    }
                }
                Ok(())
            };
            for &(d, dname, goal) in &rt.ore_targets {
                entries.clear();
                for (lu, &p) in comp.units.iter().enumerate() {
                    let t = inp.tonnes[p];
                    if t == 0.0 {
                        continue;
                    }
                    let b0 = (self.win.start[p] + self.blocked[p]).max(s);
                    let b1 = self.win.end[p].min(e);
                    if b0 <= b1 {
                        // When targets are non-empty, can_prune_dest is false, so pos == d.
                        for b in b0..=b1 {
                            entries.push((w_pos(lu, b - self.win.start[p], d), t));
                        }
                    }
                }
                add_target(&entries, goal, format!("{dname}_ore_tonnes"))?;
            }
            for &(g, attr, goal) in &rt.metal_targets {
                entries.clear();
                for (lu, &p) in comp.units.iter().enumerate() {
                    let m = inp.tonnes[p] * g[p];
                    if m == 0.0 {
                        continue;
                    }
                    let b0 = (self.win.start[p] + self.blocked[p]).max(s);
                    let b1 = self.win.end[p].min(e);
                    if b0 <= b1 {
                        for b in b0..=b1 {
                            let k = b - self.win.start[p];
                            for &d in &self.processing_dests {
                                entries.push((w_pos(lu, k, d), m));
                            }
                        }
                    }
                }
                add_target(&entries, goal, format!("{attr}_processed_metal"))?;
            }
        }

        if elastic {
            for (lu, &p) in comp.units.iter().enumerate() {
                if !self.win.strict[p] {
                    continue;
                }
                let m = if inp.tonnes[p] > 0.0 {
                    inp.tonnes[p]
                } else {
                    1.0
                };
                let row = ctx
                    .lp
                    .add_row(m, f64::INFINITY, &[(y_col(lu, self.win.end[p]), m)])?;
                let t = inp.targets[self.win.target[p].expect("strict units have a target")]
                    .parent_period;
                ctx.add_slack(row, 1.0, "reconciliation".into(), t, m.max(1.0))?;
            }
        }

        Ok(CompModel {
            lp: ctx.lp,
            integer: ctx.integer,
            y_mode,
            ycol,
            wcol,
            ad_off,
            ad_ids,
            devs,
            slacks: ctx.slacks,
        })
    }

    /// Optimal column values, the proven bound, the method, and the MIP status; `None` when
    /// the model is infeasible.
    fn solve_model(
        &self,
        model: &CompModel,
        settings: &ShortTermSettings,
        mip_threads: usize,
    ) -> Result<Option<(Vec<f64>, f64, Option<String>)>> {
        if settings.allow_partial {
            let sol = SimplexSolver::default().solve(&model.lp)?;
            return match sol.status {
                LpStatus::Optimal => Ok(Some((sol.x, sol.objective, None))),
                LpStatus::Infeasible => Ok(None),
                other => Err(solver_error(format!(
                    "the short-term LP stopped with status {}",
                    other.as_str()
                ))),
            };
        }
        let mip = MipModel::from_lp(model.lp.clone(), model.integer.clone())?;
        let solver = BranchAndBoundSolver::new(MipSettings {
            rel_gap: 1e-9,
            abs_gap: 1e-7,
            node_limit: settings.node_limit,
            threads: mip_threads,
            seed: settings.seed,
            ..MipSettings::default()
        });
        let sol = solver.solve(&mip)?;
        let status = sol.report.status;
        match (status, sol.x) {
            (MipStatus::Infeasible, _) => Ok(None),
            (MipStatus::Unbounded, _) => Err(solver_error("the short-term MIP is unbounded")),
            (_, None) => Err(solver_error(format!(
                "branch-and-bound stopped ({}) without an integer schedule; raise node_limit \
                 or allow partial units",
                status.as_str()
            ))),
            (_, Some(x)) => Ok(Some((x, sol.report.bound, Some(status.as_str().into())))),
        }
    }

    fn solve_component(
        &self,
        comp: &Component,
        settings: &ShortTermSettings,
        mip_threads: usize,
    ) -> CompOutcome {
        let model = match self.build_component(comp, false) {
            Ok(m) => m,
            Err(e) => return CompOutcome::Err(e),
        };
        match self.solve_model(&model, settings, mip_threads) {
            Ok(Some((x, bound, mip_status))) => CompOutcome::Solved(Box::new(CompSolution {
                model,
                x,
                bound,
                mip_status,
            })),
            Ok(None) => CompOutcome::Infeasible,
            Err(e) => CompOutcome::Err(e),
        }
    }

    /// The most violated row of one infeasible component's elastic model:
    /// `Ok(Some((violation, name, period, rel)))` when a slack > 1e-9 is violated,
    /// `Ok(None)` when the elastic model had 0 slack violation (`integer_buckets`),
    /// `Err(e)` when elastic solve itself failed.
    fn diagnose_component(
        &self,
        comp: &Component,
        settings: &ShortTermSettings,
        mip_threads: usize,
    ) -> Result<Option<(f64, String, usize, f64)>> {
        let model = self.build_component(comp, true)?;
        let Some((x, _, _)) = self.solve_model(&model, settings, mip_threads)? else {
            return Err(solver_error("the elastic short-term model has no solution"));
        };
        Ok(model
            .slacks
            .iter()
            .map(|(col, name, t, scale)| (x[*col].max(0.0), name, *t, x[*col] / scale))
            .filter(|s| s.3 > 1e-9)
            .max_by(|a, b| a.3.total_cmp(&b.3))
            .map(|(v, name, t, rel)| (v, name.clone(), t, rel)))
    }
}

fn check_input(inp: &ShortTermInput) -> Result<()> {
    let n = inp.tonnes.len();
    check_len(inp.coords.len(), n, "coords")?;
    check_destinations(&inp.destinations)?;
    if !inp.arc_lags.is_empty() {
        check_len(inp.arc_lags.len(), inp.arcs.len(), "arc_lag_buckets")?;
    }
    if let Some(&(p, q)) = inp
        .arcs
        .iter()
        .find(|&&(p, q)| p as usize >= n || q as usize >= n)
    {
        return Err(invalid(format!(
            "precedence arc ({p}, {q}) is outside [0, {n})"
        )));
    }
    for c in &inp.blending {
        c.validate()?;
        let d = dest_index(&inp.destinations, &c.destination, "blending bound")?;
        if !inp.destinations[d].kind.is_processing() {
            return Err(invalid(format!(
                "blending bound on {:?} names waste destination {:?}",
                c.attribute, c.destination
            )));
        }
    }
    for lim in &inp.limits {
        if let RateTarget::DestinationTonnes(name) = &lim.target {
            dest_index(
                &inp.destinations,
                name,
                &format!("limit {:?}", lim.resource_name),
            )?;
        }
    }
    for tg in &inp.targets {
        for name in tg.target_ore_tonnes.keys() {
            dest_index(
                &inp.destinations,
                name,
                &format!("the target of parent period {}", tg.parent_period),
            )?;
        }
    }
    Ok(())
}

/// Finite non-negative tonnes and attributes. Zero-tonne units (development segments) keep
/// their attributes, so metres and cubic metres still count against limits.
fn check_units(
    tonnes: &[f64],
    attributes: &BTreeMap<String, Vec<f64>>,
    needed: &[String],
) -> Result<()> {
    check_all_nonneg(tonnes, "tonnes")?;
    for name in needed {
        if !attributes.contains_key(name) {
            let have: Vec<&String> = attributes.keys().collect();
            return Err(SchedulingError::MissingColumn(format!(
                "attribute {name:?} is not among the attributes passed ({have:?})"
            )));
        }
    }
    for (name, values) in attributes {
        check_len(values.len(), tonnes.len(), &format!("attribute {name:?}"))?;
        check_all_nonneg(values, &format!("attribute {name:?}"))?;
    }
    Ok(())
}

/// Attributes read by destinations, limits, blending bounds, and metal targets.
fn needed_attributes(inp: &ShortTermInput) -> Vec<String> {
    let mut names: Vec<String> = inp
        .destinations
        .iter()
        .filter_map(|d| d.metal_attribute.clone())
        .chain(inp.limits.iter().filter_map(|l| match &l.target {
            RateTarget::Attribute(a) => Some(a.clone()),
            _ => None,
        }))
        .chain(inp.blending.iter().map(|c| c.attribute.clone()))
        .chain(
            inp.targets
                .iter()
                .flat_map(|tg| tg.target_metal.keys().cloned()),
        )
        .collect();
    names.sort();
    names.dedup();
    names
}

/// Bytes of the LP columns, rows, and nonzeros, with room for the LU factors.
fn estimate_bytes(inp: &ShortTermInput, win: &Windows) -> u64 {
    let nd = inp.destinations.len() as u64;
    let cells: u64 = (0..inp.tonnes.len())
        .map(|p| (win.end[p] - win.start[p] + 1) as u64)
        .sum();
    let cols = cells * (1 + nd);
    let nnz = cells * (nd + 2)
        + inp.arcs.len() as u64 * inp.calendar.num_buckets() as u64 * 2
        + cells * nd * (inp.limits.len() + 2 * inp.blending.len() + 2) as u64;
    (cols + cells) * 256 + nnz * 64
}

/// Solves the short-term model exactly.
///
/// # Errors
///
/// `InvalidInput` for bad inputs, a precedence cycle, or a memory need above the budget;
/// `MissingColumn` for an attribute that is not passed; `CapacityShortfall` when a strict
/// parent period needs more of a limit than its buckets offer; `InfeasibleSchedule` naming
/// the most violated row when no schedule meets every hard row; `SolverError` when the
/// solver stops without an answer or the result fails [`ShortTermSchedule::verify`].
pub fn schedule_shortterm(
    input: ShortTermInput,
    settings: &ShortTermSettings,
) -> Result<ShortTermSchedule> {
    check_input(&input)?;
    let needed = needed_attributes(&input);
    check_units(&input.tonnes, &input.attributes, &needed)?;
    PrecedenceGraph::from_arcs(input.tonnes.len() as u32, input.arcs.clone())?;
    let n = input.tonnes.len();
    let win = unit_windows(n, &input.calendar, &input.targets)?;
    for (a, &(p, q)) in input.arcs.iter().enumerate() {
        let (p, q, lag) = (p as usize, q as usize, input.lag(a));
        if win.strict[p] && win.end[p] < win.start[q] + lag {
            return Err(invalid(format!(
                "unit {p} must be mined by bucket {} but needs unit {q}, which cannot start \
                 before bucket {} (lag {lag})",
                win.end[p], win.start[q]
            )));
        }
    }
    let caps: Vec<Vec<f64>> = input
        .limits
        .iter()
        .map(|l| l.capacity(&input.calendar))
        .collect();
    check_capacity(
        &input.calendar,
        &input.targets,
        &input.limits,
        &caps,
        &input.tonnes,
        &input.attributes,
    )?;
    ensure_budget(
        estimate_bytes(&input, &win),
        settings.max_memory_bytes,
        "the short-term model",
    )?;
    let nd = input.destinations.len();
    let mut value = vec![0.0; n * nd];
    for (d, rule) in input.destinations.iter().enumerate() {
        let g = rule.metal_attribute.as_ref().map(|a| &input.attributes[a]);
        for p in 0..n {
            value[p * nd + d] = rule.value(input.tonnes[p], g.map_or(0.0, |g| g[p]));
        }
    }

    let (
        extraction,
        routing,
        bucket,
        cash_flow,
        penalty,
        objective,
        lp_upper_bound,
        method,
        mip_status,
    ) = {
        let (prep, comps) = Prepared::new(&input, &win, &value, &caps, settings.allow_partial)?;
        let n_comps = comps.len();
        let mip_threads = if n_comps <= 1 {
            rayon::current_num_threads()
        } else {
            (rayon::current_num_threads() / n_comps).max(1)
        };
        let outcomes: Vec<CompOutcome> = if n_comps <= 1 {
            comps
                .iter()
                .map(|c| prep.solve_component(c, settings, mip_threads))
                .collect()
        } else {
            comps
                .par_iter()
                .map(|c| prep.solve_component(c, settings, mip_threads))
                .collect()
        };

        // Check for solver errors first (deterministic component order), then infeasibilities.
        let mut infeas_indices = Vec::new();
        let mut solutions = Vec::with_capacity(n_comps);
        for (ci, outcome) in outcomes.into_iter().enumerate() {
            match outcome {
                CompOutcome::Err(e) => return Err(e),
                CompOutcome::Infeasible => infeas_indices.push(ci),
                CompOutcome::Solved(s) => solutions.push(*s),
            }
        }
        if !infeas_indices.is_empty() {
            let diag_threads = if infeas_indices.len() <= 1 {
                rayon::current_num_threads()
            } else {
                (rayon::current_num_threads() / infeas_indices.len()).max(1)
            };
            let diags: Vec<Result<Option<(f64, String, usize, f64)>>> = if infeas_indices.len() <= 1
            {
                infeas_indices
                    .iter()
                    .map(|&ci| prep.diagnose_component(&comps[ci], settings, diag_threads))
                    .collect()
            } else {
                infeas_indices
                    .par_iter()
                    .map(|&ci| prep.diagnose_component(&comps[ci], settings, diag_threads))
                    .collect()
            };
            let mut best: Option<(f64, String, usize, f64)> = None;
            for d in diags {
                let Some(cand) = d? else { continue };
                // Deterministic tie-break: keep >= (last in component order, matching max_by).
                if best
                    .as_ref()
                    .is_none_or(|cur| cand.3.total_cmp(&cur.3).is_ge())
                {
                    best = Some(cand);
                }
            }
            return Err(best.map_or(
                SchedulingError::InfeasibleSchedule {
                    period: 0,
                    row: "integer_buckets".into(),
                    violation: 0.0,
                },
                |(violation, row, period, _)| SchedulingError::InfeasibleSchedule {
                    period,
                    row,
                    violation,
                },
            ));
        }

        extract_components(&prep, &comps, &solutions)
    };

    let gap_abs = (lp_upper_bound - objective).max(0.0);
    let mut sched = ShortTermSchedule {
        input,
        settings: settings.clone(),
        value,
        extraction,
        routing,
        bucket,
        limit_usage: Vec::new(),
        limit_capacity: caps.concat(),
        cash_flow,
        penalty,
        objective,
        lp_upper_bound,
        gap_abs,
        gap_rel: gap_abs / lp_upper_bound.abs().max(1e-12),
        method,
        mip_status,
        reconciliation: BTreeMap::new(),
    };
    sched.limit_usage = sched.usage();
    sched.reconciliation = sched.reconciliation_errors();
    sched.verify_with(&win, Some(&sched.limit_usage))?;
    Ok(sched)
}

fn extract_components(
    prep: &Prepared,
    comps: &[Component],
    solutions: &[CompSolution],
) -> (
    Vec<f64>,
    Vec<f64>,
    Vec<i32>,
    Vec<f64>,
    Vec<f64>,
    f64,
    f64,
    String,
    Option<String>,
) {
    let (n, nb, nd, inp) = (prep.n, prep.nb, prep.nd, prep.inp);
    let df = &inp.calendar.discount_factors;
    let mut extraction = vec![0.0; n * nb];
    let mut routing = vec![0.0; n * nd * nb];
    let mut penalty = vec![0.0; nb];
    let mut ws = vec![0.0; nd];
    let mut bound = 0.0f64;
    let mut non_optimal_mip: Option<String> = None;

    for (comp, sol) in comps.iter().zip(solutions.iter()) {
        bound += sol.bound;
        if let Some(st) = &sol.mip_status
            && st != "optimal"
            && non_optimal_mip.is_none()
        {
            non_optimal_mip = Some(st.clone());
        }
        let model = &sol.model;
        let x = &sol.x;

        for (lu, &p) in comp.units.iter().enumerate() {
            let (s, len, blk) = (prep.win.start[p], prep.len(p), prep.blocked[p]);
            let dests = &model.ad_ids[model.ad_off[lu]..model.ad_off[lu + 1]];
            let nad = dests.len();
            let w_base = model.wcol[lu];

            match model.y_mode[lu] {
                UnitYMode::Eliminated => {
                    let mut total_sum = NeumaierSum::new();
                    for k in blk..len {
                        let row_off = w_base + (k - blk) * nad;
                        for pos in 0..nad {
                            let v = x[row_off + pos].max(0.0);
                            if v != 0.0 {
                                total_sum.add(v);
                            }
                        }
                    }
                    let total = total_sum.total();
                    if prep.win.strict[p] && total == 0.0 {
                        let b = prep.win.end[p];
                        let best = prep.best_dest(p);
                        extraction[p * nb + b] = 1.0;
                        routing[(p * nd + best) * nb + b] = 1.0;
                    } else {
                        let scale = if (prep.win.strict[p] && total > 0.0) || total > 1.0 {
                            1.0 / total
                        } else {
                            1.0
                        };
                        for k in blk..len {
                            let row_off = w_base + (k - blk) * nad;
                            let b = s + k;
                            let mut xb = 0.0f64;
                            for (pos, &d) in dests.iter().enumerate() {
                                let v = x[row_off + pos].max(0.0) * scale;
                                if v != 0.0 {
                                    routing[(p * nd + d) * nb + b] = v;
                                    xb += v;
                                }
                            }
                            extraction[p * nb + b] = xb;
                        }
                    }
                }
                UnitYMode::SubstLast | UnitYMode::Full => {
                    let mut prev = 0.0f64;
                    for k in blk..len {
                        let mut y = if model.y_mode[lu] == UnitYMode::SubstLast && k + 1 == len {
                            1.0
                        } else {
                            x[model.ycol[lu] + (k - blk)].clamp(0.0, 1.0)
                        };
                        if !prep.partial {
                            y = y.round();
                        }
                        if prep.win.strict[p] && k + 1 == len {
                            y = 1.0;
                        }
                        // Cumulative fractions never fall; the max removes solver noise.
                        y = y.max(prev);
                        let diff = y - prev;
                        let xb =
                            if diff >= 1e-12 || (k + 1 == len && y >= 1.0 - 1e-12 && diff > 0.0) {
                                diff
                            } else {
                                0.0
                            };
                        prev += xb;
                        let b = s + k;
                        extraction[p * nb + b] = xb;
                        if xb == 0.0 {
                            continue;
                        }
                        let row_off = w_base + (k - blk) * nad;
                        let mut sum = 0.0;
                        let mut nz_count = 0usize;
                        let mut nz_dest = 0usize;
                        for (pos, &d) in dests.iter().enumerate() {
                            let v = x[row_off + pos].max(0.0);
                            ws[pos] = v;
                            if v > 0.0 {
                                sum += v;
                                nz_count += 1;
                                nz_dest = d;
                            }
                        }
                        if nz_count == 1 {
                            routing[(p * nd + nz_dest) * nb + b] = xb;
                        } else if sum > 0.0 {
                            let factor = xb / sum;
                            for (pos, &d) in dests.iter().enumerate() {
                                routing[(p * nd + d) * nb + b] = ws[pos] * factor;
                            }
                        } else {
                            let best = prep.best_dest(p);
                            routing[(p * nd + best) * nb + b] = xb;
                        }
                    }
                }
            }
        }
        for &(col, b, pen) in &model.devs {
            penalty[b] += pen * x[col].max(0.0);
        }
    }

    let bucket = (0..n)
        .map(|p| {
            let row = &extraction[p * nb..(p + 1) * nb];
            (0..nb)
                .filter(|&b| row[b] > 1e-9)
                .max_by(|&a, &b| row[a].total_cmp(&row[b]).then(b.cmp(&a)))
                .map_or(-1, |b| b as i32)
        })
        .collect();
    let mut cash = vec![NeumaierSum::new(); nb];
    for p in 0..n {
        for d in 0..nd {
            let v = prep.value[p * nd + d];
            if v == 0.0 {
                continue;
            }
            let row = &routing[(p * nd + d) * nb..(p * nd + d + 1) * nb];
            for b in 0..nb {
                let f = row[b];
                if f != 0.0 {
                    cash[b].add(f * v);
                }
            }
        }
    }
    let cash_flow: Vec<f64> = cash.into_iter().map(NeumaierSum::total).collect();
    let objective: f64 = (0..nb).map(|b| df[b] * (cash_flow[b] - penalty[b])).sum();
    let lp_upper_bound = if prep.partial {
        bound.max(objective)
    } else {
        bound
    };
    let (method, mip_status) = if prep.partial {
        ("lp".into(), None)
    } else if let Some(st) = non_optimal_mip {
        ("mip_node_limit".into(), Some(st))
    } else {
        ("mip".into(), Some("optimal".into()))
    };
    (
        extraction,
        routing,
        bucket,
        cash_flow,
        penalty,
        objective,
        lp_upper_bound,
        method,
        mip_status,
    )
}

impl ShortTermSchedule {
    pub fn num_units(&self) -> usize {
        self.input.tonnes.len()
    }

    pub fn num_buckets(&self) -> usize {
        self.input.calendar.num_buckets()
    }

    pub fn num_destinations(&self) -> usize {
        self.input.destinations.len()
    }

    fn route(&self, p: usize, d: usize, b: usize) -> f64 {
        self.routing[(p * self.num_destinations() + d) * self.num_buckets() + b]
    }

    /// Consumption of every limit per bucket, indexed `l * B + b`.
    pub fn usage(&self) -> Vec<f64> {
        let (n, nb, nd, inp) = (
            self.num_units(),
            self.num_buckets(),
            self.num_destinations(),
            &self.input,
        );
        let nl = inp.limits.len();
        if nl == 0 || nb == 0 {
            return vec![0.0; nl * nb];
        }
        let resolved = resolve_limits(inp);
        let mut acc = vec![NeumaierSum::new(); nl * nb];
        for p in 0..n {
            for (l, target) in resolved.iter().enumerate() {
                let dst = &mut acc[l * nb..(l + 1) * nb];
                match *target {
                    ResolvedTarget::DestinationTonnes(d) => {
                        let c = inp.tonnes[p];
                        if c == 0.0 {
                            continue;
                        }
                        let row = &self.routing[(p * nd + d) * nb..(p * nd + d + 1) * nb];
                        for b in 0..nb {
                            let f = row[b];
                            if f != 0.0 {
                                dst[b].add(c * f);
                            }
                        }
                    }
                    ResolvedTarget::TotalTonnes => {
                        let c = inp.tonnes[p];
                        if c == 0.0 {
                            continue;
                        }
                        for d in 0..nd {
                            let row = &self.routing[(p * nd + d) * nb..(p * nd + d + 1) * nb];
                            for b in 0..nb {
                                let f = row[b];
                                if f != 0.0 {
                                    dst[b].add(c * f);
                                }
                            }
                        }
                    }
                    ResolvedTarget::Attribute(attr) => {
                        let c = attr[p];
                        if c == 0.0 {
                            continue;
                        }
                        for d in 0..nd {
                            let row = &self.routing[(p * nd + d) * nb..(p * nd + d + 1) * nb];
                            for b in 0..nb {
                                let f = row[b];
                                if f != 0.0 {
                                    dst[b].add(c * f);
                                }
                            }
                        }
                    }
                }
            }
        }
        acc.into_iter().map(NeumaierSum::total).collect()
    }

    /// Mined tonnes per bucket from the extraction fractions.
    pub fn mined_tonnes(&self) -> Vec<f64> {
        let (n, nb) = (self.num_units(), self.num_buckets());
        let mut acc = vec![NeumaierSum::new(); nb];
        for p in 0..n {
            let t = self.input.tonnes[p];
            if t == 0.0 {
                continue;
            }
            let row = &self.extraction[p * nb..(p + 1) * nb];
            for b in 0..nb {
                let f = row[b];
                if f != 0.0 {
                    acc[b].add(t * f);
                }
            }
        }
        acc.into_iter().map(NeumaierSum::total).collect()
    }

    /// Tonnes sent to each destination per bucket, indexed `d * B + b`.
    pub fn destination_tonnes(&self) -> Vec<f64> {
        let (n, nb, nd) = (
            self.num_units(),
            self.num_buckets(),
            self.num_destinations(),
        );
        let mut acc = vec![NeumaierSum::new(); nd * nb];
        for p in 0..n {
            let t = self.input.tonnes[p];
            if t == 0.0 {
                continue;
            }
            for d in 0..nd {
                let row = &self.routing[(p * nd + d) * nb..(p * nd + d + 1) * nb];
                let dst = &mut acc[d * nb..(d + 1) * nb];
                for b in 0..nb {
                    let f = row[b];
                    if f != 0.0 {
                        dst[b].add(t * f);
                    }
                }
            }
        }
        acc.into_iter().map(NeumaierSum::total).collect()
    }

    fn reconciliation_errors(&self) -> BTreeMap<String, f64> {
        let (n, nb, nd, inp) = (
            self.num_units(),
            self.num_buckets(),
            self.num_destinations(),
            &self.input,
        );
        let mut out = BTreeMap::new();
        for tg in &inp.targets {
            let Some((s, e)) = inp.calendar.window(tg.parent_period) else {
                continue;
            };
            let t = tg.parent_period;
            let mined = |p: usize| -> f64 { (s..=e).map(|b| self.extraction[p * nb + b]).sum() };
            let masked_err = |weight: &dyn Fn(usize) -> f64| {
                let want = sum_neumaier((0..n).filter(|&p| tg.unit_mask[p]).map(weight));
                let got = sum_neumaier(
                    (0..n)
                        .filter(|&p| tg.unit_mask[p])
                        .map(|p| weight(p) * mined(p)),
                );
                rel_err(got, want)
            };
            out.insert(format!("{t}:rock_tonnes"), masked_err(&|p| inp.tonnes[p]));
            for (name, g) in &inp.attributes {
                out.insert(
                    format!("{t}:{name}_metal"),
                    masked_err(&|p| inp.tonnes[p] * g[p]),
                );
            }
            for (dname, &goal) in &tg.target_ore_tonnes {
                let d = dest_index(&inp.destinations, dname, "target").expect("checked");
                let got = sum_neumaier(
                    (0..n).flat_map(|p| (s..=e).map(move |b| inp.tonnes[p] * self.route(p, d, b))),
                );
                out.insert(format!("{t}:{dname}_ore_tonnes"), rel_err(got, goal));
            }
            for (attr, &goal) in &tg.target_metal {
                let g = &inp.attributes[attr];
                let got = sum_neumaier((0..n).flat_map(|p| {
                    (0..nd)
                        .filter(|&d| inp.destinations[d].kind.is_processing())
                        .flat_map(move |d| {
                            (s..=e).map(move |b| inp.tonnes[p] * g[p] * self.route(p, d, b))
                        })
                }));
                out.insert(format!("{t}:{attr}_processed_metal"), rel_err(got, goal));
            }
        }
        out
    }

    /// Rechecks windows, precedence with lags, strict completion, every limit, hard blending
    /// bound, and target, and the per-bucket and per-parent-period mass and metal balances.
    /// Returns the worst relative balance error.
    ///
    /// # Errors
    ///
    /// `SolverError` naming the first broken rule.
    pub fn verify(&self) -> Result<f64> {
        let win = unit_windows(self.num_units(), &self.input.calendar, &self.input.targets)?;
        self.verify_with(&win, None)
    }

    fn verify_with(&self, win: &Windows, precomputed_usage: Option<&[f64]>) -> Result<f64> {
        let (n, nb, nd, inp) = (
            self.num_units(),
            self.num_buckets(),
            self.num_destinations(),
            &self.input,
        );
        let mut worst = 0.0f64;
        for p in 0..n {
            let ext_row = &self.extraction[p * nb..(p + 1) * nb];
            let mut total = 0.0f64;
            for b in 0..nb {
                let xb = ext_row[b];
                if !(xb >= 0.0) || (xb > 0.0 && (b < win.start[p] || b > win.end[p])) {
                    return Err(solver_error(format!(
                        "unit {p} is mined in bucket {b}, outside its window [{}, {}]",
                        win.start[p], win.end[p]
                    )));
                }
                if !self.settings.allow_partial && xb != 0.0 && xb != 1.0 {
                    return Err(solver_error(format!("unit {p} is split across buckets")));
                }
                let routed: f64 = (0..nd).map(|d| self.route(p, d, b)).sum();
                let e = (routed - xb).abs();
                if !e.is_finite() || e > BALANCE_TOL {
                    return Err(solver_error(format!(
                        "unit {p} routes {routed} of its {xb} extracted in bucket {b}"
                    )));
                }
                worst = worst.max(e);
                total += xb;
            }
            if total > 1.0 + BALANCE_TOL || (win.strict[p] && (total - 1.0).abs() > BALANCE_TOL) {
                return Err(solver_error(format!(
                    "unit {p} is mined to a fraction of {total}"
                )));
            }
        }
        // O(E * B) precedence check with running prefix sums (0 allocations).
        for (a, &(p, q)) in inp.arcs.iter().enumerate() {
            let (p, q, lag) = (p as usize, q as usize, inp.lag(a));
            let row_p = &self.extraction[p * nb..(p + 1) * nb];
            let row_q = &self.extraction[q * nb..(q + 1) * nb];
            let mut cp = 0.0f64;
            let mut cq = 0.0f64;
            for b in 0..nb {
                cp += row_p[b];
                if b >= lag {
                    cq += row_q[b - lag];
                }
                if cp > cq + 1e-9 {
                    return Err(solver_error(format!(
                        "unit {p} is {cp} mined by bucket {b} but unit {q} only {cq} by bucket {}",
                        b as isize - lag as isize
                    )));
                }
            }
        }
        let owned_usage;
        let usage = match precomputed_usage {
            Some(u) => u,
            None => {
                owned_usage = self.usage();
                &owned_usage
            }
        };
        for (l, lim) in inp.limits.iter().enumerate() {
            for b in 0..nb {
                let (u, c) = (usage[l * nb + b], self.limit_capacity[l * nb + b]);
                if u > c + ROW_TOL * c.max(1.0) {
                    return Err(solver_error(format!(
                        "{} uses {u} of its capacity {c} in bucket {b}",
                        lim.resource_name
                    )));
                }
            }
        }
        let mut feed_buf = Vec::new();
        let mut mass_buf = Vec::new();
        for c in inp
            .blending
            .iter()
            .filter(|c| c.soft_penalty_per_unit.is_none())
        {
            let d = dest_index(&inp.destinations, &c.destination, "blending").expect("checked");
            let g = &inp.attributes[&c.attribute];
            let (gmin, gmax) = (
                c.per_period(&c.min_grade, nb)?,
                c.per_period(&c.max_grade, nb)?,
            );
            feed_buf.clear();
            feed_buf.resize(nb, 0.0);
            mass_buf.clear();
            mass_buf.resize(nb, 0.0);
            for p in 0..n {
                let ton = inp.tonnes[p];
                if ton == 0.0 {
                    continue;
                }
                let gp = g[p];
                let row = &self.routing[(p * nd + d) * nb..(p * nd + d + 1) * nb];
                for b in 0..nb {
                    let f = row[b];
                    if f != 0.0 {
                        let t = ton * f;
                        feed_buf[b] += t;
                        mass_buf[b] += t * gp;
                    }
                }
            }
            for b in 0..nb {
                let feed = feed_buf[b];
                if feed <= 1e-9 {
                    continue;
                }
                let grade = mass_buf[b] / feed;
                if gmin[b].is_some_and(|v| grade < v - ROW_TOL * v.max(1.0))
                    || gmax[b].is_some_and(|v| grade > v + ROW_TOL * v.max(1.0))
                {
                    return Err(solver_error(format!(
                        "{} head grade {grade} at {:?} in bucket {b} breaks its bound",
                        c.attribute, c.destination
                    )));
                }
            }
        }
        for (key, &err) in &self.reconciliation {
            let (tg, suffix) = match key.split_once(':') {
                Some((p, suffix)) => (
                    p.parse::<usize>()
                        .ok()
                        .and_then(|p| inp.targets.iter().find(|t| t.parent_period == p)),
                    suffix,
                ),
                None => (None, ""),
            };
            let is_target = tg.is_some_and(|t| {
                suffix
                    .strip_suffix("_ore_tonnes")
                    .is_some_and(|d| t.target_ore_tonnes.contains_key(d))
                    || suffix
                        .strip_suffix("_processed_metal")
                        .is_some_and(|a| t.target_metal.contains_key(a))
            });
            let strict = tg.is_some_and(|t| t.strict_reconciliation);
            if is_target && (!err.is_finite() || err > ROW_TOL) {
                return Err(solver_error(format!(
                    "target {key} is off by {err} relative"
                )));
            }
            if !is_target && strict {
                if !err.is_finite() || err > BALANCE_TOL {
                    return Err(solver_error(format!(
                        "parent-period balance {key} is off by {err} relative"
                    )));
                }
                worst = worst.max(err);
            }
        }
        let (mined, dest) = (self.mined_tonnes(), self.destination_tonnes());
        for b in 0..nb {
            let sent: f64 = (0..nd).map(|d| dest[d * nb + b]).sum();
            let e = rel_err(mined[b], sent);
            if !e.is_finite() || e > BALANCE_TOL {
                return Err(solver_error(format!(
                    "bucket {b} mines {} t but sends {sent} t",
                    mined[b]
                )));
            }
            worst = worst.max(e);
        }
        Ok(worst)
    }
}

impl_json!(ShortTermSchedule, "ShortTermSchedule");

#[cfg(test)]
mod tests {
    use super::*;
    use minescheduling_core::DestinationKind;

    fn input(avail: Vec<f64>, strict: bool) -> ShortTermInput {
        let mut a = BTreeMap::new();
        a.insert("shovel".to_string(), avail);
        let calendar = AvailabilityCalendar::new(
            vec!["b0".into(), "b1".into()],
            vec![10.0, 10.0],
            vec![0, 0],
            a,
            0.5,
        )
        .unwrap();
        let mut attrs = BTreeMap::new();
        attrs.insert("cu".to_string(), vec![1.0, 0.5, 0.0]);
        ShortTermInput {
            coords: vec![[0.0; 3]; 3],
            tonnes: vec![100.0, 100.0, 50.0],
            attributes: attrs,
            // Unit 0 needs the waste unit 2.
            arcs: vec![(0, 2)],
            arc_lags: vec![],
            calendar,
            destinations: vec![
                DestinationRule::new(
                    "mill".into(),
                    DestinationKind::Mill,
                    Some("cu".into()),
                    1.0,
                    1.0,
                    0.1,
                    0.0,
                )
                .unwrap(),
                DestinationRule::new(
                    "waste".into(),
                    DestinationKind::Waste,
                    None,
                    0.0,
                    0.0,
                    0.0,
                    0.1,
                )
                .unwrap(),
            ],
            limits: vec![
                EquipmentRateLimit::new("shovel".into(), "total_tonnes", 15.0, 1).unwrap(),
            ],
            blending: vec![],
            targets: vec![
                ParentPeriodTarget::new(0, vec![true; 3], BTreeMap::new(), BTreeMap::new(), strict)
                    .unwrap(),
            ],
        }
    }

    #[test]
    fn closed_form_two_bucket_schedule() {
        // 150 t per bucket: waste unit 2 and unit 0 first (worth 90 - 5 = 85), unit 1 (40) last,
        // splitting 100 t of unit 0 across the cap is not needed: 50 + 100 = 150.
        let s =
            schedule_shortterm(input(vec![1.0, 1.0], true), &ShortTermSettings::default()).unwrap();
        let df = &s.input.calendar.discount_factors;
        let want = df[0] * (90.0 - 5.0) + df[1] * 40.0;
        assert!(
            (s.objective - want).abs() < 1e-9,
            "{} vs {want}",
            s.objective
        );
        assert_eq!(s.bucket, vec![0, 1, 0]);
        assert!(s.verify().unwrap() < 1e-12);
        let mip = schedule_shortterm(
            input(vec![1.0, 1.0], true),
            &ShortTermSettings {
                allow_partial: false,
                ..ShortTermSettings::default()
            },
        )
        .unwrap();
        assert!((mip.objective - want).abs() < 1e-9);
        assert_eq!(mip.method, "mip");
    }

    #[test]
    fn shortfall_and_shutdown() {
        let err = schedule_shortterm(input(vec![0.5, 0.5], true), &ShortTermSettings::default())
            .unwrap_err();
        match err {
            SchedulingError::CapacityShortfall {
                period,
                resource,
                required,
                available,
            } => {
                assert_eq!((period, resource.as_str()), (0, "shovel"));
                assert_eq!((required, available), (250.0, 150.0));
            }
            other => panic!("{other:?}"),
        }
        // Bucket 0 shut: nothing mined there, and the optional plan mines 150 t in bucket 1.
        let s = schedule_shortterm(input(vec![0.0, 1.0], false), &ShortTermSettings::default())
            .unwrap();
        assert_eq!(s.mined_tonnes()[0], 0.0);
        assert!((s.mined_tonnes()[1] - 150.0).abs() < 1e-9);
    }

    #[test]
    fn multi_component_decomposition_reduction_and_determinism() {
        // 4 parent periods x 3 buckets each = 12 buckets, 4 units per parent period = 16 units.
        // Cross-parent lag-0 arcs between strict parents are inactive -> 4 independent components.
        // Units without active arcs get y-elimination; waste units get dominated-dest pruning.
        let nb = 12usize;
        let n = 16usize;
        let calendar = AvailabilityCalendar::new(
            (0..nb).map(|b| format!("M{b}")).collect(),
            vec![100.0; nb],
            (0..nb).map(|b| (b / 3) as u16).collect(),
            BTreeMap::new(),
            0.12,
        )
        .unwrap();
        let tonnes = vec![100.0; n];
        let cu: Vec<f64> = (0..n)
            .map(|p| {
                if p % 4 == 0 {
                    0.0
                } else {
                    0.3 + 0.2 * (p % 4) as f64
                }
            })
            .collect();
        // Intra-parent arc (1, 0) in parent 0, cross-parent strict arc (4, 0) lag 0 (inactive),
        // cross-parent strict arc (8, 4) lag 1 (inactive because b - 1 >= end[4]).
        let arcs = vec![(1, 0), (4, 0), (8, 4)];
        let arc_lags = vec![1, 0, 1];
        let targets: Vec<ParentPeriodTarget> = (0..4)
            .map(|t| {
                let mask: Vec<bool> = (0..n).map(|p| p / 4 == t).collect();
                ParentPeriodTarget::new(t, mask, BTreeMap::new(), BTreeMap::new(), true).unwrap()
            })
            .collect();
        let inp = ShortTermInput {
            coords: vec![[0.0; 3]; n],
            tonnes,
            attributes: BTreeMap::from([("cu".to_string(), cu)]),
            arcs,
            arc_lags,
            calendar,
            destinations: vec![
                DestinationRule::new(
                    "mill".into(),
                    DestinationKind::Mill,
                    Some("cu".into()),
                    0.9,
                    80.0,
                    15.0,
                    2.0,
                )
                .unwrap(),
                DestinationRule::new(
                    "waste".into(),
                    DestinationKind::Waste,
                    None,
                    0.0,
                    0.0,
                    0.0,
                    2.0,
                )
                .unwrap(),
            ],
            limits: vec![
                EquipmentRateLimit::new("shovel".into(), "total_tonnes", 2.0, 1).unwrap(),
                EquipmentRateLimit::new("plant".into(), "destination_tonnes:mill", 1.5, 1).unwrap(),
            ],
            blending: vec![],
            targets,
        };

        let lp1 = schedule_shortterm(inp.clone(), &ShortTermSettings::default()).unwrap();
        let lp2 = schedule_shortterm(inp.clone(), &ShortTermSettings::default()).unwrap();
        assert_eq!(lp1, lp2);
        assert!(lp1.verify().unwrap() <= 1e-9);
        assert_eq!(lp1.method, "lp");

        let mip = schedule_shortterm(
            inp,
            &ShortTermSettings {
                allow_partial: false,
                ..ShortTermSettings::default()
            },
        )
        .unwrap();
        assert!(mip.verify().unwrap() <= 1e-9);
        assert_eq!(mip.method, "mip");
        assert_eq!(mip.mip_status.as_deref(), Some("optimal"));
        assert!(mip.objective <= lp1.objective + 1e-6 * lp1.objective.abs().max(1.0));
    }
}
