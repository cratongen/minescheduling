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
use minescheduling_core::economics::check_destinations;
use minescheduling_core::memory::ensure_budget;
use minescheduling_core::{DestinationRule, Result, SchedulingError};
use minescheduling_openpit::BlendingConstraint;
use serde::{Deserialize, Serialize};

use crate::calendar::{AvailabilityCalendar, EquipmentRateLimit, RateTarget};
use crate::reconciliation::{ParentPeriodTarget, Windows, check_capacity, unit_windows};

/// Relative tolerance of capacity, blending, and target rows in [`ShortTermSchedule::verify`];
/// the simplex works to a primal tolerance of 1e-7 on the scaled model.
pub const ROW_TOL: f64 = 1e-6;
/// Relative tolerance of the mass, metal, and reconciliation balances.
pub const BALANCE_TOL: f64 = 1e-9;

fn bad(message: impl Into<String>) -> SchedulingError {
    SchedulingError::InvalidInput(message.into())
}

fn solver_error(message: impl Into<String>) -> SchedulingError {
    SchedulingError::SolverError(message.into())
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / a.abs().max(b.abs()).max(1.0)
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

struct Model {
    lp: LpModel,
    integer: Vec<bool>,
    ycol: Vec<usize>,
    wcol: Vec<usize>,
    /// Soft blending deviations: column, bucket, penalty per unit.
    devs: Vec<(usize, usize, f64)>,
    /// Elastic slacks: column, row name, period, scale.
    slacks: Vec<(usize, String, usize, f64)>,
}

struct Prepared<'a> {
    inp: &'a ShortTermInput,
    win: Windows,
    n: usize,
    nb: usize,
    nd: usize,
    value: Vec<f64>,
    caps: Vec<Vec<f64>>,
    partial: bool,
}

impl Prepared<'_> {
    fn len(&self, p: usize) -> usize {
        self.win.end[p] - self.win.start[p] + 1
    }

    fn dest(&self, name: &str, what: &str) -> Result<usize> {
        self.inp
            .destinations
            .iter()
            .position(|d| d.name == name)
            .ok_or_else(|| {
                bad(format!(
                    "{what} names destination {name:?}, which is not passed"
                ))
            })
    }

    fn lag(&self, a: usize) -> usize {
        self.inp.arc_lags.get(a).copied().unwrap_or(0) as usize
    }

    /// Consumption of limit `l` per unit fraction of `p` sent to `d`.
    fn consumption(&self, l: usize, p: usize, d: usize) -> f64 {
        match &self.inp.limits[l].target {
            RateTarget::TotalTonnes => self.inp.tonnes[p],
            RateTarget::DestinationTonnes(name) => {
                if self.inp.destinations[d].name == *name {
                    self.inp.tonnes[p]
                } else {
                    0.0
                }
            }
            RateTarget::Attribute(a) => self.inp.attributes[a][p],
        }
    }

    fn blend_bounds(&self, c: &BlendingConstraint) -> Result<(Vec<Option<f64>>, Vec<Option<f64>>)> {
        Ok((
            c.per_period(&c.min_grade, self.nb)?,
            c.per_period(&c.max_grade, self.nb)?,
        ))
    }

    fn build(&self, elastic: bool) -> Result<Model> {
        let (n, nb, nd) = (self.n, self.nb, self.nd);
        let inp = self.inp;
        let df = &inp.calendar.discount_factors;
        let mut lp = LpModel::new(Sense::Maximize);
        let mut integer = Vec::new();
        let (mut ycol, mut wcol) = (vec![0; n], vec![0; n]);
        // y[p, b] = 0 for b < start_q + lag: the predecessor cannot be mined that early.
        let mut blocked = vec![0usize; n];
        for (a, &(p, q)) in inp.arcs.iter().enumerate() {
            let (p, q) = (p as usize, q as usize);
            let open = (self.win.start[q] + self.lag(a)).saturating_sub(self.win.start[p]);
            blocked[p] = blocked[p].max(open);
        }
        for p in 0..n {
            let s = self.win.start[p];
            let len = self.len(p);
            let blocked = blocked[p];
            ycol[p] = lp.num_cols();
            for k in 0..len {
                let last = k + 1 == len;
                let lo = if self.win.strict[p] && last && !elastic {
                    1.0
                } else {
                    0.0
                };
                let hi = if k < blocked { 0.0 } else { 1.0 };
                if lo > hi {
                    return Err(SchedulingError::InfeasibleSchedule {
                        period: inp.targets[self.win.target[p].unwrap_or(0)].parent_period,
                        row: format!("precedence of unit {p}"),
                        violation: inp.tonnes[p],
                    });
                }
                lp.add_col(0.0, lo, hi)?;
                integer.push(!self.partial);
            }
            wcol[p] = lp.num_cols();
            for k in 0..len {
                let b = s + k;
                for d in 0..nd {
                    let obj = if elastic {
                        0.0
                    } else {
                        df[b] * self.value[p * nd + d]
                    };
                    lp.add_col(obj, 0.0, 1.0)?;
                    integer.push(false);
                }
            }
        }
        let y = |p: usize, b: usize| ycol[p] + (b - self.win.start[p]);
        let w = |p: usize, d: usize, b: usize| wcol[p] + (b - self.win.start[p]) * nd + d;
        let mut slacks = Vec::new();
        let mut devs = Vec::new();
        let mut entries: Vec<(usize, f64)> = Vec::new();
        // Linking rows.
        for p in 0..n {
            for b in self.win.start[p]..=self.win.end[p] {
                entries.clear();
                entries.extend((0..nd).map(|d| (w(p, d, b), 1.0)));
                entries.push((y(p, b), -1.0));
                if b > self.win.start[p] {
                    entries.push((y(p, b - 1), 1.0));
                }
                lp.add_row(0.0, 0.0, &entries)?;
            }
        }
        // Precedence rows.
        for (a, &(p, q)) in inp.arcs.iter().enumerate() {
            let (p, q) = (p as usize, q as usize);
            let lag = self.lag(a);
            for b in self.win.start[p]..=self.win.end[p] {
                if b < lag || b - lag < self.win.start[q] {
                    continue;
                }
                let bq = (b - lag).min(self.win.end[q]);
                if b - lag > self.win.end[q] && self.win.strict[q] && !elastic {
                    continue;
                }
                lp.add_row(f64::NEG_INFINITY, 0.0, &[(y(p, b), 1.0), (y(q, bq), -1.0)])?;
            }
        }
        // Equipment and plant limits.
        for (l, lim) in inp.limits.iter().enumerate() {
            for b in 0..nb {
                entries.clear();
                for p in (0..n).filter(|&p| self.win.start[p] <= b && b <= self.win.end[p]) {
                    for d in 0..nd {
                        let c = self.consumption(l, p, d);
                        if c != 0.0 {
                            entries.push((w(p, d, b), c));
                        }
                    }
                }
                if entries.is_empty() {
                    continue;
                }
                let cap = self.caps[l][b];
                let row = lp.add_row(f64::NEG_INFINITY, cap, &entries)?;
                if elastic {
                    let scale = cap.max(1.0);
                    let col = lp.add_col_with(-1.0 / scale, 0.0, f64::INFINITY, &[(row, -1.0)])?;
                    integer.push(false);
                    slacks.push((col, lim.resource_name.clone(), b, scale));
                }
            }
        }
        // Head-grade bounds.
        for c in &inp.blending {
            let d = self.dest(&c.destination, "a blending bound")?;
            let g = &inp.attributes[&c.attribute];
            let (gmin, gmax) = self.blend_bounds(c)?;
            for b in 0..nb {
                for (bound, is_min) in [(gmin[b], true), (gmax[b], false)] {
                    let Some(gb) = bound else { continue };
                    entries.clear();
                    let mut scale = 1.0f64;
                    for p in (0..n).filter(|&p| self.win.start[p] <= b && b <= self.win.end[p]) {
                        let coef = inp.tonnes[p] * (g[p] - gb);
                        if coef != 0.0 {
                            entries.push((w(p, d, b), coef));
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
                    let row = lp.add_row(lo, hi, &entries)?;
                    let name = format!(
                        "{}_{}_{}_grade",
                        c.destination,
                        c.attribute,
                        if is_min { "min" } else { "max" }
                    );
                    if let Some(pen) = c.soft_penalty_per_unit {
                        let obj = if elastic { 0.0 } else { -df[b] * pen };
                        let col = lp.add_col_with(obj, 0.0, f64::INFINITY, &[(row, sign)])?;
                        integer.push(false);
                        devs.push((col, b, pen));
                    } else if elastic {
                        let col =
                            lp.add_col_with(-1.0 / scale, 0.0, f64::INFINITY, &[(row, sign)])?;
                        integer.push(false);
                        slacks.push((col, name, b, scale));
                    }
                }
            }
        }
        // Parent-period targets.
        for tg in &inp.targets {
            let (s, e) = inp
                .calendar
                .window(tg.parent_period)
                .expect("checked window");
            let mut add_target = |lp: &mut LpModel,
                                  integer: &mut Vec<bool>,
                                  entries: &[(usize, f64)],
                                  goal: f64,
                                  name: String|
             -> Result<()> {
                let row = lp.add_row(goal, goal, entries)?;
                if elastic {
                    let scale = goal.max(1.0);
                    for sign in [1.0, -1.0] {
                        let col =
                            lp.add_col_with(-1.0 / scale, 0.0, f64::INFINITY, &[(row, sign)])?;
                        integer.push(false);
                        slacks.push((col, name.clone(), tg.parent_period, scale));
                    }
                }
                Ok(())
            };
            for (dname, &goal) in &tg.target_ore_tonnes {
                let d = self.dest(dname, "a parent-period target")?;
                entries.clear();
                for p in 0..n {
                    for b in self.win.start[p].max(s)..=self.win.end[p].min(e) {
                        if inp.tonnes[p] != 0.0 {
                            entries.push((w(p, d, b), inp.tonnes[p]));
                        }
                    }
                }
                add_target(
                    &mut lp,
                    &mut integer,
                    &entries,
                    goal,
                    format!("{dname}_ore_tonnes"),
                )?;
            }
            for (attr, &goal) in &tg.target_metal {
                let g = &inp.attributes[attr];
                entries.clear();
                for p in 0..n {
                    let m = inp.tonnes[p] * g[p];
                    if m == 0.0 {
                        continue;
                    }
                    for b in self.win.start[p].max(s)..=self.win.end[p].min(e) {
                        for d in (0..nd).filter(|&d| inp.destinations[d].kind.is_processing()) {
                            entries.push((w(p, d, b), m));
                        }
                    }
                }
                add_target(
                    &mut lp,
                    &mut integer,
                    &entries,
                    goal,
                    format!("{attr}_processed_metal"),
                )?;
            }
        }
        if elastic {
            for p in (0..n).filter(|&p| self.win.strict[p] && inp.tonnes[p] > 0.0) {
                let m = inp.tonnes[p];
                let row = lp.add_row(m, f64::INFINITY, &[(y(p, self.win.end[p]), m)])?;
                let col = lp.add_col_with(-1.0 / m.max(1.0), 0.0, f64::INFINITY, &[(row, 1.0)])?;
                integer.push(false);
                let t = inp.targets[self.win.target[p].expect("strict units have a target")]
                    .parent_period;
                slacks.push((col, "reconciliation".into(), t, m.max(1.0)));
            }
        }
        Ok(Model {
            lp,
            integer,
            ycol,
            wcol,
            devs,
            slacks,
        })
    }

    /// Optimal column values, the proven bound, the method, and the MIP status; `None` when
    /// the model is infeasible.
    fn solve(
        &self,
        model: &Model,
        settings: &ShortTermSettings,
    ) -> Result<Option<(Vec<f64>, f64, String, Option<String>)>> {
        if settings.allow_partial {
            let sol = SimplexSolver::default().solve(&model.lp)?;
            return match sol.status {
                LpStatus::Optimal => Ok(Some((sol.x, sol.objective, "lp".into(), None))),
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
            threads: rayon::current_num_threads(),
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
            (_, Some(x)) => {
                let method = if status == MipStatus::Optimal {
                    "mip"
                } else {
                    "mip_node_limit"
                };
                Ok(Some((
                    x,
                    sol.report.bound,
                    method.into(),
                    Some(status.as_str().into()),
                )))
            }
        }
    }

    /// The most violated row of the elastic model, as `InfeasibleSchedule`.
    fn diagnose(&self, settings: &ShortTermSettings) -> SchedulingError {
        let found = self.build(true).and_then(|model| {
            let x = self.solve(&model, settings)?.map(|s| s.0);
            Ok((model, x))
        });
        let (model, Some(x)) = (match found {
            Ok(v) => v,
            Err(e) => return e,
        }) else {
            return solver_error("the elastic short-term model has no solution");
        };
        let worst = model
            .slacks
            .iter()
            .map(|(col, name, t, scale)| (x[*col].max(0.0), name, *t, x[*col] / scale))
            .filter(|s| s.3 > 1e-9)
            .max_by(|a, b| a.3.total_cmp(&b.3));
        match worst {
            Some((amount, name, t, _)) => SchedulingError::InfeasibleSchedule {
                period: t,
                row: name.clone(),
                violation: amount,
            },
            None => SchedulingError::InfeasibleSchedule {
                period: 0,
                row: "integer_buckets".into(),
                violation: 0.0,
            },
        }
    }
}

fn check_input(inp: &ShortTermInput) -> Result<()> {
    let n = inp.tonnes.len();
    if inp.coords.len() != n {
        return Err(bad(format!(
            "coords has {} rows; tonnes has {n}",
            inp.coords.len()
        )));
    }
    check_destinations(&inp.destinations)?;
    if !inp.arc_lags.is_empty() && inp.arc_lags.len() != inp.arcs.len() {
        return Err(bad(format!(
            "arc_lag_buckets has {} entries; there are {} arcs",
            inp.arc_lags.len(),
            inp.arcs.len()
        )));
    }
    if let Some(&(p, q)) = inp
        .arcs
        .iter()
        .find(|&&(p, q)| p as usize >= n || q as usize >= n)
    {
        return Err(bad(format!(
            "precedence arc ({p}, {q}) is outside [0, {n})"
        )));
    }
    for c in &inp.blending {
        c.validate()?;
        let d = inp
            .destinations
            .iter()
            .find(|d| d.name == c.destination)
            .ok_or_else(|| {
                bad(format!(
                    "blending bound names destination {:?}, which is not passed",
                    c.destination
                ))
            })?;
        if !d.kind.is_processing() {
            return Err(bad(format!(
                "blending bound on {:?} names waste destination {:?}",
                c.attribute, c.destination
            )));
        }
    }
    for lim in &inp.limits {
        if let RateTarget::DestinationTonnes(name) = &lim.target
            && !inp.destinations.iter().any(|d| d.name == *name)
        {
            return Err(bad(format!(
                "limit {:?} names destination {name:?}, which is not passed",
                lim.resource_name
            )));
        }
    }
    for tg in &inp.targets {
        if let Some(name) = tg
            .target_ore_tonnes
            .keys()
            .find(|k| !inp.destinations.iter().any(|d| d.name == **k))
        {
            return Err(bad(format!(
                "the target of parent period {} names destination {name:?}, which is not passed",
                tg.parent_period
            )));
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
    if let Some(p) = tonnes.iter().position(|t| !(t.is_finite() && *t >= 0.0)) {
        return Err(bad(format!(
            "tonnes[{p}] must be finite and >= 0; got {}",
            tonnes[p]
        )));
    }
    for name in needed {
        if !attributes.contains_key(name) {
            let have: Vec<&String> = attributes.keys().collect();
            return Err(SchedulingError::MissingColumn(format!(
                "attribute {name:?} is not among the attributes passed ({have:?})"
            )));
        }
    }
    for (name, values) in attributes {
        if values.len() != tonnes.len() {
            return Err(bad(format!(
                "attribute {name:?} has {} values; there are {} units",
                values.len(),
                tonnes.len()
            )));
        }
        if let Some(p) = values.iter().position(|g| !(g.is_finite() && *g >= 0.0)) {
            return Err(bad(format!(
                "attribute {name:?} at unit {p} must be finite and >= 0; got {}",
                values[p]
            )));
        }
    }
    Ok(())
}

/// Attributes read by destinations, limits, blending bounds, and metal targets.
fn needed_attributes(inp: &ShortTermInput) -> Vec<String> {
    let mut names: Vec<String> = inp
        .destinations
        .iter()
        .filter_map(|d| d.metal_attribute.clone())
        .collect();
    for lim in &inp.limits {
        if let RateTarget::Attribute(a) = &lim.target {
            names.push(a.clone());
        }
    }
    names.extend(inp.blending.iter().map(|c| c.attribute.clone()));
    for tg in &inp.targets {
        names.extend(tg.target_metal.keys().cloned());
    }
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
        let (p, q) = (p as usize, q as usize);
        let lag = input.arc_lags.get(a).copied().unwrap_or(0) as usize;
        if win.strict[p] && win.end[p] < win.start[q] + lag {
            return Err(bad(format!(
                "unit {p} must be mined by bucket {} but needs unit {q}, which cannot start \
                 before bucket {} (lag {lag})",
                win.end[p], win.start[q]
            )));
        }
    }
    check_capacity(
        &input.calendar,
        &input.targets,
        &input.limits,
        &input.tonnes,
        &input.attributes,
    )?;
    ensure_budget(
        estimate_bytes(&input, &win),
        settings.max_memory_bytes,
        "the short-term model",
    )?;
    let nd = input.destinations.len();
    let nb = input.calendar.num_buckets();
    let mut value = vec![0.0; n * nd];
    for (d, rule) in input.destinations.iter().enumerate() {
        let g = rule.metal_attribute.as_ref().map(|a| &input.attributes[a]);
        for p in 0..n {
            value[p * nd + d] = rule.value(input.tonnes[p], g.map_or(0.0, |g| g[p]));
        }
    }
    let caps: Vec<Vec<f64>> = input
        .limits
        .iter()
        .map(|l| l.capacity(&input.calendar))
        .collect();
    let prep = Prepared {
        inp: &input,
        win,
        n,
        nb,
        nd,
        value,
        caps,
        partial: settings.allow_partial,
    };
    let model = prep.build(false)?;
    let Some((x, bound, method, mip_status)) = prep.solve(&model, settings)? else {
        return Err(prep.diagnose(settings));
    };
    let sched = extract(&prep, &model, &x, bound, method, mip_status, settings);
    drop(model);
    sched.verify()?;
    Ok(sched)
}

fn extract(
    prep: &Prepared,
    model: &Model,
    x: &[f64],
    bound: f64,
    method: String,
    mip_status: Option<String>,
    settings: &ShortTermSettings,
) -> ShortTermSchedule {
    let (n, nb, nd) = (prep.n, prep.nb, prep.nd);
    let inp = prep.inp;
    let df = &inp.calendar.discount_factors;
    let mut extraction = vec![0.0; n * nb];
    let mut routing = vec![0.0; n * nd * nb];
    for p in 0..n {
        let s = prep.win.start[p];
        let len = prep.len(p);
        let mut prev = 0.0f64;
        for k in 0..len {
            let mut y = x[model.ycol[p] + k].clamp(0.0, 1.0);
            if !prep.partial {
                y = y.round();
            }
            if prep.win.strict[p] && k + 1 == len {
                y = 1.0;
            }
            // Cumulative fractions never fall; the max removes solver noise.
            y = y.max(prev);
            let mut xb = y - prev;
            if xb < 1e-12 {
                xb = 0.0;
            }
            prev = y;
            let b = s + k;
            extraction[p * nb + b] = xb;
            let ws: Vec<f64> = (0..nd)
                .map(|d| x[model.wcol[p] + k * nd + d].max(0.0))
                .collect();
            let sum: f64 = ws.iter().sum();
            for d in 0..nd {
                routing[(p * nd + d) * nb + b] = if xb == 0.0 {
                    0.0
                } else if sum > 0.0 {
                    ws[d] * xb / sum
                } else {
                    0.0
                };
            }
            if xb > 0.0 && sum <= 0.0 {
                let best = (0..nd)
                    .max_by(|&a, &c| {
                        prep.value[p * nd + a]
                            .total_cmp(&prep.value[p * nd + c])
                            .then(c.cmp(&a))
                    })
                    .unwrap_or(0);
                routing[(p * nd + best) * nb + b] = xb;
            }
        }
    }
    let bucket = (0..n)
        .map(|p| {
            let row = &extraction[p * nb..(p + 1) * nb];
            let mut best: Option<usize> = None;
            for (b, &v) in row.iter().enumerate() {
                if v > 1e-9 && best.is_none_or(|c| v > row[c]) {
                    best = Some(b);
                }
            }
            best.map_or(-1, |b| b as i32)
        })
        .collect();
    let mut penalty = vec![0.0; nb];
    for &(col, b, pen) in &model.devs {
        penalty[b] += pen * x[col].max(0.0);
    }
    let mut cash: Vec<NeumaierSum> = (0..nb).map(|_| NeumaierSum::new()).collect();
    for p in 0..n {
        for d in 0..nd {
            for b in 0..nb {
                let f = routing[(p * nd + d) * nb + b];
                if f != 0.0 {
                    cash[b].add(f * prep.value[p * nd + d]);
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
    let gap_abs = (lp_upper_bound - objective).max(0.0);
    let mut sched = ShortTermSchedule {
        input: inp.clone(),
        settings: settings.clone(),
        value: prep.value.clone(),
        extraction,
        routing,
        bucket,
        limit_usage: Vec::new(),
        limit_capacity: prep.caps.concat(),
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
    sched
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
        let (n, nb, nd) = (
            self.num_units(),
            self.num_buckets(),
            self.num_destinations(),
        );
        let inp = &self.input;
        let mut out = vec![0.0; inp.limits.len() * nb];
        for (l, lim) in inp.limits.iter().enumerate() {
            for b in 0..nb {
                let mut sum = NeumaierSum::new();
                for p in 0..n {
                    for d in 0..nd {
                        let f = self.route(p, d, b);
                        if f == 0.0 {
                            continue;
                        }
                        let c = match &lim.target {
                            RateTarget::TotalTonnes => inp.tonnes[p],
                            RateTarget::DestinationTonnes(name) => {
                                if inp.destinations[d].name == *name {
                                    inp.tonnes[p]
                                } else {
                                    0.0
                                }
                            }
                            RateTarget::Attribute(a) => inp.attributes[a][p],
                        };
                        sum.add(c * f);
                    }
                }
                out[l * nb + b] = sum.total();
            }
        }
        out
    }

    /// Mined tonnes per bucket from the extraction fractions.
    pub fn mined_tonnes(&self) -> Vec<f64> {
        let (n, nb) = (self.num_units(), self.num_buckets());
        (0..nb)
            .map(|b| {
                let mut s = NeumaierSum::new();
                for p in 0..n {
                    s.add(self.input.tonnes[p] * self.extraction[p * nb + b]);
                }
                s.total()
            })
            .collect()
    }

    /// Tonnes sent to each destination per bucket, indexed `d * B + b`.
    pub fn destination_tonnes(&self) -> Vec<f64> {
        let (n, nb, nd) = (
            self.num_units(),
            self.num_buckets(),
            self.num_destinations(),
        );
        let mut out = vec![0.0; nd * nb];
        for d in 0..nd {
            for b in 0..nb {
                let mut s = NeumaierSum::new();
                for p in 0..n {
                    s.add(self.input.tonnes[p] * self.route(p, d, b));
                }
                out[d * nb + b] = s.total();
            }
        }
        out
    }

    fn reconciliation_errors(&self) -> BTreeMap<String, f64> {
        let (n, nb, nd) = (
            self.num_units(),
            self.num_buckets(),
            self.num_destinations(),
        );
        let inp = &self.input;
        let mut out = BTreeMap::new();
        for tg in &inp.targets {
            let Some((s, e)) = inp.calendar.window(tg.parent_period) else {
                continue;
            };
            let t = tg.parent_period;
            let mined = |p: usize| -> f64 { (s..=e).map(|b| self.extraction[p * nb + b]).sum() };
            let mut want = NeumaierSum::new();
            let mut got = NeumaierSum::new();
            for p in 0..n {
                if tg.unit_mask[p] {
                    want.add(inp.tonnes[p]);
                }
                got.add(inp.tonnes[p] * mined(p));
            }
            out.insert(format!("{t}:rock_tonnes"), rel(got.total(), want.total()));
            for (name, g) in &inp.attributes {
                let mut want = NeumaierSum::new();
                let mut got = NeumaierSum::new();
                for p in 0..n {
                    if tg.unit_mask[p] {
                        want.add(inp.tonnes[p] * g[p]);
                    }
                    got.add(inp.tonnes[p] * g[p] * mined(p));
                }
                out.insert(format!("{t}:{name}_metal"), rel(got.total(), want.total()));
            }
            for (dname, &goal) in &tg.target_ore_tonnes {
                let d = inp
                    .destinations
                    .iter()
                    .position(|r| r.name == *dname)
                    .expect("checked");
                let mut got = NeumaierSum::new();
                for p in 0..n {
                    for b in s..=e {
                        got.add(inp.tonnes[p] * self.route(p, d, b));
                    }
                }
                out.insert(format!("{t}:{dname}_ore_tonnes"), rel(got.total(), goal));
            }
            for (attr, &goal) in &tg.target_metal {
                let g = &inp.attributes[attr];
                let mut got = NeumaierSum::new();
                for p in 0..n {
                    for d in (0..nd).filter(|&d| inp.destinations[d].kind.is_processing()) {
                        for b in s..=e {
                            got.add(inp.tonnes[p] * g[p] * self.route(p, d, b));
                        }
                    }
                }
                out.insert(
                    format!("{t}:{attr}_processed_metal"),
                    rel(got.total(), goal),
                );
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
        let (n, nb, nd) = (
            self.num_units(),
            self.num_buckets(),
            self.num_destinations(),
        );
        let inp = &self.input;
        let win = unit_windows(n, &inp.calendar, &inp.targets)?;
        let cum = |p: usize, b: isize| -> f64 {
            if b < 0 {
                return 0.0;
            }
            (0..=(b as usize).min(nb - 1))
                .map(|u| self.extraction[p * nb + u])
                .sum()
        };
        let mut worst = 0.0f64;
        for p in 0..n {
            for b in 0..nb {
                let xb = self.extraction[p * nb + b];
                if !(xb >= 0.0) || (xb > 0.0 && (b < win.start[p] || b > win.end[p])) {
                    return Err(solver_error(format!(
                        "unit {p} is mined in bucket {b}, outside its window [{}, {}]",
                        win.start[p], win.end[p]
                    )));
                }
                let routed: f64 = (0..nd).map(|d| self.route(p, d, b)).sum();
                let e = (routed - xb).abs();
                worst = worst.max(e);
                if e > BALANCE_TOL {
                    return Err(solver_error(format!(
                        "unit {p} routes {routed} of its {xb} extracted in bucket {b}"
                    )));
                }
            }
            let total = cum(p, nb as isize - 1);
            if total > 1.0 + BALANCE_TOL || (win.strict[p] && (total - 1.0).abs() > BALANCE_TOL) {
                return Err(solver_error(format!(
                    "unit {p} is mined to a fraction of {total}"
                )));
            }
            if !self.settings.allow_partial
                && self.extraction[p * nb..(p + 1) * nb]
                    .iter()
                    .any(|&v| v != 0.0 && v != 1.0)
            {
                return Err(solver_error(format!("unit {p} is split across buckets")));
            }
        }
        for (a, &(p, q)) in inp.arcs.iter().enumerate() {
            let (p, q) = (p as usize, q as usize);
            let lag = inp.arc_lags.get(a).copied().unwrap_or(0) as isize;
            for b in 0..nb as isize {
                if cum(p, b) > cum(q, b - lag) + 1e-9 {
                    return Err(solver_error(format!(
                        "unit {p} is {} mined by bucket {b} but unit {q} only {} by bucket {}",
                        cum(p, b),
                        cum(q, b - lag),
                        b - lag
                    )));
                }
            }
        }
        let usage = self.usage();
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
        for c in inp
            .blending
            .iter()
            .filter(|c| c.soft_penalty_per_unit.is_none())
        {
            let d = inp
                .destinations
                .iter()
                .position(|r| r.name == c.destination)
                .expect("checked");
            let g = &inp.attributes[&c.attribute];
            let gmin = c.per_period(&c.min_grade, nb)?;
            let gmax = c.per_period(&c.max_grade, nb)?;
            for b in 0..nb {
                let (mut feed, mut mass) = (0.0, 0.0);
                for p in 0..n {
                    let t = inp.tonnes[p] * self.route(p, d, b);
                    feed += t;
                    mass += t * g[p];
                }
                if feed <= 1e-9 {
                    continue;
                }
                let grade = mass / feed;
                let lo = gmin[b].is_some_and(|v| grade < v - ROW_TOL * v.max(1.0));
                let hi = gmax[b].is_some_and(|v| grade > v + ROW_TOL * v.max(1.0));
                if lo || hi {
                    return Err(solver_error(format!(
                        "{} head grade {grade} at {:?} in bucket {b} breaks its bound",
                        c.attribute, c.destination
                    )));
                }
            }
        }
        for (key, &err) in &self.reconciliation {
            let is_target = key.ends_with("_ore_tonnes") || key.ends_with("_processed_metal");
            let strict = inp.targets.iter().any(|t| {
                t.strict_reconciliation && key.starts_with(&format!("{}:", t.parent_period))
            });
            if is_target && err > ROW_TOL {
                return Err(solver_error(format!(
                    "target {key} is off by {err} relative"
                )));
            }
            if !is_target && strict && err > BALANCE_TOL {
                return Err(solver_error(format!(
                    "parent-period balance {key} is off by {err} relative"
                )));
            }
            if !is_target && strict {
                worst = worst.max(err);
            }
        }
        let mined = self.mined_tonnes();
        let dest = self.destination_tonnes();
        for b in 0..nb {
            let sent: f64 = (0..nd).map(|d| dest[d * nb + b]).sum();
            let e = rel(mined[b], sent);
            worst = worst.max(e);
            if e > BALANCE_TOL {
                return Err(solver_error(format!(
                    "bucket {b} mines {} t but sends {sent} t",
                    mined[b]
                )));
            }
        }
        Ok(worst)
    }

    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string(self).map_err(|e| bad(format!("ShortTermSchedule to_json: {e}")))
    }

    pub fn from_json(text: &str) -> Result<Self> {
        serde_json::from_str(text).map_err(|e| bad(format!("ShortTermSchedule from_json: {e}")))
    }
}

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
}
