//! Waste dump placement after a fixed pit schedule: the landform progression MIP of Li,
//! Topal and Ramazan (AASMP ch. 39).
//!
//! The pit schedule fixes the volume `V[s, t]` that source `s` (a material and location
//! aggregate) sends out in period `t`. Continuous flows `x[s, j, t] >= 0` place it in dump
//! blocks `j`, and flows `r[k, j, t] >= 0` rehandle it out of stockpile blocks `k`. With
//! `in[j, t] = sum_s x[s, j, t] + sum_k r[k, j, t]` and `out[k, t] = sum_j r[k, j, t]`:
//!
//! ```text
//! sum_j x[s, j, t] = V[s, t]                               source balance
//! sum_t in[j, t] <= C[j]                                   dump block capacity
//! 0 <= sum_{u <= t} (in[k, u] - out[k, u]) <= C[k]         stockpile inventory, 0 at t = T - 1
//! in[j, t] <= C[j] z[j, t]                                 upper lift closed until z opens it
//! C[l] z[j, t] <= sum_{u < t} in[l, u]                     for every lift arc (l, j)
//! sum_{u <= p} in[j, u] >= C[j]                            block j full by period p
//! W[t] - W[t - 1] = d+[t] - d-[t]                          change of haulage work
//! ```
//!
//! where `W[t] = sum D x + sum D' r` is the haulage work of period `t` (distance or truck hours
//! times volume) and `z[j, t]` is binary for every upper lift and period. The objective is the
//! total work, the total change of work between periods, their weighted sum, or the
//! productivity `sum x / D` of the source's OP model.

use mineplanning_solver::{BranchAndBoundSolver, MipModel, MipStatus, PrecedenceGraph, Sense};
use minescheduling_core::error::{check_all_nonneg, check_len, check_nonneg, invalid};
use minescheduling_core::memory::ensure_budget;
use minescheduling_core::search::mip_settings;
use minescheduling_core::{Result, SchedulingError, impl_json};
use serde::{Deserialize, Serialize};

/// What the placement minimizes or maximizes.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DumpObjective {
    /// Minimum total haulage work `sum_t W[t]`.
    Work,
    /// Minimum `sum_t |W[t] - W[t - 1]|`, the change of truck demand between periods.
    Balance,
    /// Minimum `sum_t W[t] + balance_weight * sum_t |W[t] - W[t - 1]|`.
    Weighted { balance_weight: f64 },
    /// Maximum productivity `sum x / D + sum r / D'`.
    Productivity,
}

impl DumpObjective {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Work => "work",
            Self::Balance => "balance",
            Self::Weighted { .. } => "weighted",
            Self::Productivity => "productivity",
        }
    }
}

/// The fixed pit schedule and the dump blocks. Arrays are flat and row-major; a distance that
/// is NaN or `+inf` marks a pair that may not receive material in that period.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DumpInputs {
    pub num_sources: usize,
    pub num_dumps: usize,
    pub num_periods: usize,
    /// `V[s, t]` at `s * T + t`.
    pub volume: Vec<f64>,
    pub capacity: Vec<f64>,
    /// `D[s, j, t]` at `(s * J + j) * T + t`.
    #[serde(with = "crate::nonfinite")]
    pub distance: Vec<f64>,
    /// `(lower, upper)` lift arcs: `upper` takes nothing in period `t` until `lower` is full at
    /// the end of period `t - 1`.
    pub lifts: Vec<(u32, u32)>,
    /// Period by whose end block `j` holds its capacity, -1 for none.
    pub full_by: Vec<i64>,
    /// Stockpile blocks hold material for rehandling and are empty at the end of the horizon.
    pub stockpile: Vec<bool>,
    /// `D'[k, j, t]` at `(k * J + j) * T + t`; empty when no block is a stockpile.
    #[serde(with = "crate::nonfinite")]
    pub rehandle_distance: Vec<f64>,
}

/// Stopping rule, memory budget, and seed of the branch-and-bound.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DumpSettings {
    pub node_limit: u64,
    pub max_memory_bytes: Option<u64>,
    pub seed: u64,
}

impl Default for DumpSettings {
    fn default() -> Self {
        Self {
            node_limit: 1_000_000,
            max_memory_bytes: None,
            seed: 0,
        }
    }
}

/// Placement of every source in every period, with the inputs it answers.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DumpSchedule {
    pub inputs: DumpInputs,
    pub objective: DumpObjective,
    /// `x[s, j, t]`, laid out as `distance`.
    pub flow: Vec<f64>,
    /// `r[k, j, t]`, laid out as `rehandle_distance`.
    pub rehandle: Vec<f64>,
    /// First period in which every lower lift of each block is full at the end of the period
    /// before; 0 for a block with no lower lift, -1 when that never happens.
    pub open_period: Vec<i64>,
    /// Haulage work `W[t]`.
    pub work: Vec<f64>,
    /// Objective in its own sense (productivity is maximized, the others minimized).
    pub objective_value: f64,
    /// Proven bound on the objective, in the same sense.
    #[serde(with = "crate::nonfinite")]
    pub bound: f64,
    pub status: MipStatus,
    pub nodes: u64,
}

fn admissible(d: f64) -> bool {
    d.is_finite()
}

impl DumpInputs {
    fn d(&self, s: usize, j: usize, t: usize) -> usize {
        (s * self.num_dumps + j) * self.num_periods + t
    }

    fn has_rehandle(&self) -> bool {
        !self.rehandle_distance.is_empty()
    }

    /// Checks shapes, values, and the lift graph.
    pub fn validate(&self, objective: &DumpObjective) -> Result<()> {
        let (ns, nj, nt) = (self.num_sources, self.num_dumps, self.num_periods);
        if ns == 0 || nj == 0 || nt == 0 {
            return Err(invalid(
                "dump placement needs at least one source, one dump block, and one period",
            ));
        }
        for (what, len, want) in [
            ("volume", self.volume.len(), ns * nt),
            ("capacity", self.capacity.len(), nj),
            ("distance", self.distance.len(), ns * nj * nt),
            ("full_by", self.full_by.len(), nj),
            ("stockpile", self.stockpile.len(), nj),
        ] {
            check_len(len, want, what)?;
        }
        let any_pile = self.stockpile.iter().any(|&p| p);
        if self.has_rehandle() {
            check_len(
                self.rehandle_distance.len(),
                nj * nj * nt,
                "rehandle_distance",
            )?;
        } else if any_pile {
            return Err(invalid(
                "stockpile blocks need rehandle_distance to empty them by the last period",
            ));
        }
        check_all_nonneg(&self.volume, "volume")?;
        check_all_nonneg(&self.capacity, "capacity")?;
        let positive = matches!(objective, DumpObjective::Productivity);
        let check = |what: &str, d: f64| -> Result<()> {
            if admissible(d) {
                if !(d >= 0.0) || (positive && d == 0.0) {
                    let need = if positive {
                        "> 0 for the productivity objective"
                    } else {
                        ">= 0"
                    };
                    return Err(invalid(format!(
                        "{what} must be {need}, or NaN or inf for a pair that takes nothing; got {d}"
                    )));
                }
            } else if !(d.is_nan() || d == f64::INFINITY) {
                return Err(invalid(format!("{what} must not be {d}")));
            }
            Ok(())
        };
        for &d in &self.distance {
            check("distance", d)?;
        }
        if self.has_rehandle() {
            for k in 0..nj {
                for j in 0..nj {
                    for t in 0..nt {
                        let d = self.rehandle_distance[(k * nj + j) * nt + t];
                        check("rehandle_distance", d)?;
                        if admissible(d) && (!self.stockpile[k] || self.stockpile[j]) {
                            return Err(invalid(format!(
                                "rehandle_distance[{k}, {j}, {t}] is finite, but material is \
                                 rehandled only from a stockpile block to a dump block"
                            )));
                        }
                    }
                }
            }
        }
        for &(l, u) in &self.lifts {
            let (l, u) = (l as usize, u as usize);
            if l >= nj || u >= nj || l == u {
                return Err(invalid(format!(
                    "lift arc ({l}, {u}) needs two different blocks in [0, {nj})"
                )));
            }
            if self.stockpile[l] || self.stockpile[u] {
                return Err(invalid(format!(
                    "lift arc ({l}, {u}) names a stockpile block; lifts order dump blocks only"
                )));
            }
        }
        PrecedenceGraph::from_arcs(nj as u32, self.lifts.clone())?;
        for (j, &p) in self.full_by.iter().enumerate() {
            if p < -1 || p >= nt as i64 {
                return Err(invalid(format!(
                    "full_by[{j}] = {p} must be -1 or a period in [0, {nt})"
                )));
            }
            if p >= 0 && self.stockpile[j] {
                return Err(invalid(format!(
                    "full_by[{j}] is set on a stockpile block, which ends the horizon empty"
                )));
            }
        }
        for s in 0..ns {
            for t in 0..nt {
                if self.volume[s * nt + t] > 0.0
                    && !(0..nj).any(|j| admissible(self.distance[self.d(s, j, t)]))
                {
                    return Err(invalid(format!(
                        "source {s} sends volume in period {t} but no dump block takes it"
                    )));
                }
            }
        }
        if let DumpObjective::Weighted { balance_weight } = *objective {
            check_nonneg(balance_weight, "balance_weight")?;
        }
        Ok(())
    }

    fn lowers(&self) -> Vec<Vec<usize>> {
        let mut out = vec![Vec::new(); self.num_dumps];
        for &(l, u) in &self.lifts {
            out[u as usize].push(l as usize);
        }
        out
    }
}

/// Places the pit schedule's material in dump blocks; see the module documentation.
pub fn schedule_waste_dumps(
    inputs: DumpInputs,
    objective: DumpObjective,
    settings: &DumpSettings,
) -> Result<DumpSchedule> {
    inputs.validate(&objective)?;
    let (ns, nj, nt) = (inputs.num_sources, inputs.num_dumps, inputs.num_periods);
    let mut from_deg = vec![0usize; nj];
    let mut to_deg = vec![0usize; nj];
    for &(l, u) in &inputs.lifts {
        from_deg[l as usize] += 1;
        to_deg[u as usize] += 1;
    }
    let mut from_off = vec![0usize; nj + 1];
    let mut to_off = vec![0usize; nj + 1];
    for j in 0..nj {
        from_off[j + 1] = from_off[j] + from_deg[j];
        to_off[j + 1] = to_off[j] + to_deg[j];
    }
    let mut from_cur = from_off[..nj].to_vec();
    let mut to_cur = to_off[..nj].to_vec();
    let mut from_arcs = vec![0usize; inputs.lifts.len()];
    let mut to_arcs = vec![(0usize, 0usize); inputs.lifts.len()];
    for (a, &(l, u)) in inputs.lifts.iter().enumerate() {
        let (l, u) = (l as usize, u as usize);
        let fp = from_cur[l];
        from_arcs[fp] = a;
        from_cur[l] = fp + 1;
        let tp = to_cur[u];
        to_arcs[tp] = (a, l);
        to_cur[u] = tp + 1;
    }
    let balance = matches!(
        objective,
        DumpObjective::Balance | DumpObjective::Weighted { .. }
    );

    let n_x = inputs.distance.iter().filter(|d| admissible(**d)).count() as u64;
    let n_r = inputs
        .rehandle_distance
        .iter()
        .filter(|d| admissible(**d))
        .count() as u64;
    let n_z = to_deg.iter().filter(|&&d| d > 0).count() as u64 * nt as u64;
    let per_col = 6 + nt as u64 * (2 + *from_deg.iter().max().unwrap_or(&0) as u64);
    let cols = n_x + n_r + n_z + 2 * nt as u64;
    let rows = (ns * nt + nj * nt * 2 + inputs.lifts.len() * nt + nt) as u64;
    ensure_budget(
        (n_x + n_r) * per_col * 48 + cols * 256 + rows * 64,
        settings.max_memory_bytes,
        "the dump placement MIP",
    )?;

    let mut mip = MipModel::new(Sense::Minimize);
    let inf = f64::INFINITY;
    let mut bal = Vec::with_capacity(ns * nt);
    for s in 0..ns {
        for t in 0..nt {
            let v = inputs.volume[s * nt + t];
            bal.push(mip.add_row(v, v, &[])?);
        }
    }
    // Dump blocks get one capacity row; stockpiles one inventory row per period.
    let mut cap = vec![usize::MAX; nj];
    let mut inv = vec![Vec::new(); nj];
    for j in 0..nj {
        let c = inputs.capacity[j];
        if inputs.stockpile[j] {
            for t in 0..nt {
                let up = if t + 1 == nt { 0.0 } else { c };
                inv[j].push(mip.add_row(0.0, up, &[])?);
            }
        } else {
            cap[j] = mip.add_row(-inf, c, &[])?;
        }
    }
    let full_by: Vec<Option<(usize, usize)>> = (0..nj)
        .map(|j| {
            let p = inputs.full_by[j];
            if p < 0 {
                Ok(None)
            } else {
                Ok(Some((
                    p as usize,
                    mip.add_row(inputs.capacity[j], inf, &[])?,
                )))
            }
        })
        .collect::<Result<_>>()?;
    let mut open = vec![Vec::new(); nj];
    for j in 0..nj {
        if to_deg[j] > 0 {
            open[j] = (0..nt)
                .map(|_| mip.add_row(-inf, 0.0, &[]))
                .collect::<std::result::Result<_, _>>()?;
        }
    }
    // full[a][t]: lift arc a's lower block is full at the end of t - 1 when z[upper, t] = 1.
    let full: Vec<Vec<usize>> = (0..inputs.lifts.len())
        .map(|_| {
            (0..nt)
                .map(|_| mip.add_row(0.0, inf, &[]))
                .collect::<std::result::Result<_, _>>()
        })
        .collect::<std::result::Result<_, _>>()?;
    let dev: Vec<usize> = if balance {
        (1..nt)
            .map(|_| mip.add_row(0.0, 0.0, &[]))
            .collect::<std::result::Result<_, _>>()?
    } else {
        Vec::new()
    };

    let cost = |d: f64| match objective {
        DumpObjective::Work | DumpObjective::Weighted { .. } => d,
        DumpObjective::Balance => 0.0,
        DumpObjective::Productivity => -1.0 / d,
    };
    // Rows that see material entering block j in period t, with haulage work d per unit.
    let into = |j: usize, t: usize, d: f64, e: &mut Vec<(usize, f64)>| {
        if inputs.stockpile[j] {
            e.extend(inv[j][t..].iter().map(|&i| (i, 1.0)));
        } else {
            e.push((cap[j], 1.0));
        }
        if let Some((p, row)) = full_by[j]
            && t <= p
        {
            e.push((row, 1.0));
        }
        if !open[j].is_empty() {
            e.push((open[j][t], 1.0));
        }
        for &a in &from_arcs[from_off[j]..from_off[j + 1]] {
            e.extend(full[a][t + 1..].iter().map(|&i| (i, 1.0)));
        }
        if balance {
            if t >= 1 {
                e.push((dev[t - 1], d));
            }
            if t + 1 < nt {
                e.push((dev[t], -d));
            }
        }
    };

    let mut x_col = vec![usize::MAX; inputs.distance.len()];
    let mut entries = Vec::new();
    for s in 0..ns {
        for j in 0..nj {
            for t in 0..nt {
                let i = inputs.d(s, j, t);
                let d = inputs.distance[i];
                if !admissible(d) {
                    continue;
                }
                entries.clear();
                entries.push((bal[s * nt + t], 1.0));
                into(j, t, d, &mut entries);
                x_col[i] = mip.add_col_with(cost(d), 0.0, inf, false, &entries)?;
            }
        }
    }
    let mut r_col = vec![usize::MAX; inputs.rehandle_distance.len()];
    for k in 0..nj {
        for j in 0..nj {
            for t in 0..nt {
                let i = (k * nj + j) * nt + t;
                let Some(&d) = inputs.rehandle_distance.get(i) else {
                    continue;
                };
                if !admissible(d) {
                    continue;
                }
                entries.clear();
                entries.extend(inv[k][t..].iter().map(|&row| (row, -1.0)));
                into(j, t, d, &mut entries);
                r_col[i] = mip.add_col_with(cost(d), 0.0, inf, false, &entries)?;
            }
        }
    }
    for j in 0..nj {
        let lift_slice = &to_arcs[to_off[j]..to_off[j + 1]];
        if lift_slice.is_empty() {
            continue;
        }
        for t in 0..nt {
            entries.clear();
            entries.push((open[j][t], -inputs.capacity[j]));
            for &(a, l) in lift_slice {
                entries.push((full[a][t], -inputs.capacity[l]));
            }
            mip.add_col_with(0.0, 0.0, 1.0, true, &entries)?;
        }
    }
    if balance {
        let w = match objective {
            DumpObjective::Weighted { balance_weight } => balance_weight,
            _ => 1.0,
        };
        for &row in &dev {
            mip.add_col_with(w, 0.0, inf, false, &[(row, -1.0)])?;
            mip.add_col_with(w, 0.0, inf, false, &[(row, 1.0)])?;
        }
    }

    let solver =
        BranchAndBoundSolver::new(mip_settings(settings.seed, 0, Some(settings.node_limit)));
    let sol = solver.solve(&mip)?;
    match sol.report.status {
        MipStatus::Infeasible => {
            return Err(SchedulingError::InfeasibleSchedule {
                period: 0,
                row: "the source balance, capacity, stockpile, lift, and full_by rows of the \
                      dump placement MIP"
                    .into(),
                violation: f64::NAN,
            });
        }
        MipStatus::Unbounded => {
            return Err(SchedulingError::SolverError(
                "the dump placement MIP is unbounded".into(),
            ));
        }
        _ => {}
    }
    let x = sol.x.ok_or_else(|| {
        SchedulingError::SolverError(format!(
            "branch-and-bound stopped ({}) without a placement; raise node_limit",
            sol.report.status.as_str()
        ))
    })?;
    let pick = |cols: &[usize]| -> Vec<f64> {
        cols.iter()
            .map(|&c| if c == usize::MAX { 0.0 } else { x[c] })
            .collect()
    };
    let flow = pick(&x_col);
    let rehandle = pick(&r_col);
    let sign = if matches!(objective, DumpObjective::Productivity) {
        -1.0
    } else {
        1.0
    };
    let mut out = DumpSchedule {
        objective,
        flow,
        rehandle,
        open_period: Vec::new(),
        work: Vec::new(),
        objective_value: sign * sol.report.incumbent.unwrap_or(f64::NAN),
        bound: sign * sol.report.bound,
        status: sol.report.status,
        nodes: sol.report.nodes_explored,
        inputs,
    };
    out.open_period = out.open_periods();
    out.work = out.haulage_work();
    Ok(out)
}

impl_json!(DumpSchedule, "dump schedule");

impl DumpSchedule {
    /// `in[j, t]`: volume placed in block `j` in period `t`, at `j * T + t`.
    pub fn placed(&self) -> Vec<f64> {
        let (nj, nt) = (self.inputs.num_dumps, self.inputs.num_periods);
        let stride = nj * nt;
        let mut out = vec![0.0; stride];
        for src in self.flow.chunks_exact(stride) {
            for (o, &f) in out.iter_mut().zip(src) {
                *o += f;
            }
        }
        for src in self.rehandle.chunks_exact(stride) {
            for (o, &r) in out.iter_mut().zip(src) {
                *o += r;
            }
        }
        out
    }

    /// `out[k, t]`: volume rehandled out of block `k` in period `t`, at `k * T + t`.
    pub fn rehandled(&self) -> Vec<f64> {
        let (nj, nt) = (self.inputs.num_dumps, self.inputs.num_periods);
        let stride = nj * nt;
        let mut out = vec![0.0; stride];
        for (k, block) in self.rehandle.chunks_exact(stride).enumerate() {
            let dst = &mut out[k * nt..(k + 1) * nt];
            for j_slice in block.chunks_exact(nt) {
                for (o, &r) in dst.iter_mut().zip(j_slice) {
                    *o += r;
                }
            }
        }
        out
    }

    fn content_from(nj: usize, nt: usize, placed: &[f64], rehandled: &[f64]) -> Vec<f64> {
        let mut c = vec![0.0; placed.len()];
        for j in 0..nj {
            let base = j * nt;
            let mut acc = 0.0;
            for t in 0..nt {
                acc += placed[base + t] - rehandled[base + t];
                c[base + t] = acc;
            }
        }
        c
    }

    /// Volume in each block at the end of each period, at `j * T + t`.
    pub fn content(&self) -> Vec<f64> {
        let (nj, nt) = (self.inputs.num_dumps, self.inputs.num_periods);
        let placed = self.placed();
        let out = self.rehandled();
        Self::content_from(nj, nt, &placed, &out)
    }

    fn tol(&self) -> f64 {
        let scale = self
            .inputs
            .volume
            .iter()
            .chain(&self.inputs.capacity)
            .fold(1.0f64, |a, &b| a.max(b));
        1e-7 * scale
    }

    fn open_periods_from(&self, content: &[f64]) -> Vec<i64> {
        let p = &self.inputs;
        let nt = p.num_periods;
        let lowers = p.lowers();
        let tol = self.tol();
        (0..p.num_dumps)
            .map(|j| {
                (0..nt)
                    .find(|&t| {
                        lowers[j].iter().all(|&l| {
                            p.capacity[l] == 0.0
                                || (t > 0 && content[l * nt + t - 1] >= p.capacity[l] - tol)
                        })
                    })
                    .map_or(-1, |t| t as i64)
            })
            .collect()
    }

    fn open_periods(&self) -> Vec<i64> {
        let content = self.content();
        self.open_periods_from(&content)
    }

    fn haulage_work(&self) -> Vec<f64> {
        let p = &self.inputs;
        let nt = p.num_periods;
        let mut w = vec![0.0; nt];
        for (f_row, d_row) in self
            .flow
            .chunks_exact(nt)
            .zip(p.distance.chunks_exact(nt))
            .chain(
                self.rehandle
                    .chunks_exact(nt)
                    .zip(p.rehandle_distance.chunks_exact(nt)),
            )
        {
            for t in 0..nt {
                let d = d_row[t];
                if admissible(d) {
                    w[t] += f_row[t] * d;
                }
            }
        }
        w
    }

    pub fn total_work(&self) -> f64 {
        self.work.iter().sum()
    }

    /// `sum_t |W[t] - W[t - 1]|`.
    pub fn total_deviation(&self) -> f64 {
        self.work.windows(2).map(|w| (w[1] - w[0]).abs()).sum()
    }

    /// `sum x / D + sum r / D'` over pairs with a positive distance.
    pub fn productivity(&self) -> f64 {
        let p = &self.inputs;
        self.flow
            .iter()
            .zip(&p.distance)
            .chain(self.rehandle.iter().zip(&p.rehandle_distance))
            .filter(|(_, d)| admissible(**d) && **d > 0.0)
            .map(|(f, d)| f / d)
            .sum()
    }

    /// Rechecks the placement against its inputs: flows are non-negative and only on
    /// admissible pairs, every source sends exactly its volume, no dump block exceeds its
    /// capacity, stockpile inventories stay in [0, capacity] and end empty, full_by blocks are
    /// full in time, no block takes material before its lower lifts are full, and the stored
    /// open periods and haulage work match the flows. Returns the largest violation relative
    /// to the largest volume or capacity, and fails above 1e-6.
    pub fn verify(&self) -> Result<f64> {
        let p = &self.inputs;
        let (ns, nj, nt) = (p.num_sources, p.num_dumps, p.num_periods);
        if self.flow.len() != p.distance.len()
            || self.rehandle.len() != p.rehandle_distance.len()
            || self.work.len() != nt
            || self.open_period.len() != nj
        {
            return Err(invalid(
                "dump schedule: flow, work, or open_period arrays do not match the inputs",
            ));
        }
        if p.volume
            .iter()
            .chain(&p.capacity)
            .chain(&self.flow)
            .chain(&self.rehandle)
            .chain(&self.work)
            .any(|v| !v.is_finite())
        {
            return Err(SchedulingError::SolverError(
                "dump schedule: non-finite volume, capacity, flow, or haulage work".into(),
            ));
        }
        let scale = self.tol() / 1e-7;
        if !scale.is_finite() {
            return Err(SchedulingError::SolverError(
                "dump schedule: non-finite scale".into(),
            ));
        }
        let mut worst: f64 = 0.0;
        let mut see = |v: f64| -> Result<()> {
            let rel = v / scale;
            if !rel.is_finite() {
                return Err(SchedulingError::SolverError(
                    "dump schedule: non-finite violation".into(),
                ));
            }
            worst = worst.max(rel);
            Ok(())
        };
        let stride = nj * nt;
        let mut placed = vec![0.0; stride];
        let mut rehandled = vec![0.0; stride];
        let mut work = vec![0.0; nt];
        let mut sent = vec![0.0; nt];
        for s in 0..ns {
            sent.fill(0.0);
            let s_off = s * stride;
            for j in 0..nj {
                let jt_off = j * nt;
                let base = s_off + jt_off;
                for t in 0..nt {
                    let f = self.flow[base + t];
                    let d = p.distance[base + t];
                    see(-f)?;
                    if !admissible(d) {
                        see(f.abs())?;
                    } else {
                        work[t] += f * d;
                    }
                    sent[t] += f;
                    placed[jt_off + t] += f;
                }
            }
            for t in 0..nt {
                see((sent[t] - p.volume[s * nt + t]).abs())?;
            }
        }
        if !self.rehandle.is_empty() {
            for k in 0..nj {
                let k_off = k * stride;
                let kt_off = k * nt;
                for j in 0..nj {
                    let jt_off = j * nt;
                    let base = k_off + jt_off;
                    for t in 0..nt {
                        let r = self.rehandle[base + t];
                        let d = p.rehandle_distance[base + t];
                        see(-r)?;
                        if !admissible(d) {
                            see(r.abs())?;
                        } else {
                            work[t] += r * d;
                        }
                        placed[jt_off + t] += r;
                        rehandled[kt_off + t] += r;
                    }
                }
            }
        }
        let content = Self::content_from(nj, nt, &placed, &rehandled);
        for j in 0..nj {
            let c = p.capacity[j];
            for t in 0..nt {
                let v = content[j * nt + t];
                see(v - c)?;
                see(-v)?;
            }
            if p.stockpile[j] {
                see(content[j * nt + nt - 1].abs())?;
            }
            if p.full_by[j] >= 0 {
                see(c - content[j * nt + p.full_by[j] as usize])?;
            }
        }
        let open = self.open_periods_from(&content);
        for j in 0..nj {
            let first = if open[j] < 0 { nt } else { open[j] as usize };
            for t in 0..first {
                see(placed[j * nt + t])?;
            }
        }
        if open != self.open_period {
            return Err(SchedulingError::SolverError(
                "dump schedule: stored open periods do not match the flows".into(),
            ));
        }
        for (a, b) in work.iter().zip(&self.work) {
            see((a - b).abs() / (1.0 + a.abs()) * scale)?;
        }
        if !(worst <= 1e-6) {
            return Err(SchedulingError::SolverError(format!(
                "dump schedule violates its rows by {worst:e} relative to the largest volume"
            )));
        }
        Ok(worst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NAN: f64 = f64::NAN;

    /// The toy of mining-kb `scheduling-extensions/py/test_landform_dump_mip.py`: blocks TSF,
    /// A1, A2, B1, the GM stockpile, and the GM cap on A2; sources waste and GM.
    fn toy() -> DumpInputs {
        let (nj, nt) = (6, 4);
        let waste = [2.0, 1.2, 2.8, 3.5];
        let mut distance = vec![NAN; 2 * nj * nt];
        for j in 0..4 {
            for t in 0..nt {
                if j == 3 && t < 2 {
                    continue;
                }
                distance[j * nt + t] = waste[j];
            }
        }
        for t in 0..nt {
            distance[(nj + 4) * nt + t] = 1.0;
        }
        let mut rehandle_distance = vec![NAN; nj * nj * nt];
        for t in 2..nt {
            rehandle_distance[(4 * nj + 5) * nt + t] = 2.5;
        }
        DumpInputs {
            num_sources: 2,
            num_dumps: nj,
            num_periods: nt,
            volume: vec![10.0, 14.0, 12.0, 8.0, 3.0, 2.0, 0.0, 0.0],
            capacity: vec![12.0, 14.0, 12.0, 14.0, 10.0, 5.0],
            distance,
            lifts: vec![(1, 2), (1, 5)],
            full_by: vec![1, -1, -1, -1, -1, -1],
            stockpile: vec![false, false, false, false, true, false],
            rehandle_distance,
        }
    }

    fn run(objective: DumpObjective) -> DumpSchedule {
        let out = schedule_waste_dumps(toy(), objective, &DumpSettings::default()).unwrap();
        assert_eq!(out.status, MipStatus::Optimal);
        assert!(out.verify().unwrap() <= 1e-9);
        out
    }

    #[test]
    fn toy_matches_the_kb_check() {
        let op = run(DumpObjective::Productivity);
        assert!((op.productivity() - 30.380952380952383).abs() < 1e-9);
        assert!((op.objective_value - op.productivity()).abs() < 1e-9);
        let tb = run(DumpObjective::Balance);
        assert!((tb.total_deviation() - 15.7).abs() < 1e-9);
        let combo = run(DumpObjective::Weighted {
            balance_weight: 1.0,
        });
        assert!((combo.total_work() + combo.total_deviation() - 133.9).abs() < 1e-9);
        for s in [&op, &tb, &combo] {
            assert_eq!(s.open_period[2], 3);
            assert!(s.open_period[5] == 3);
        }
        assert!(tb.total_deviation() < op.total_deviation() - 1e-6);
        let work = run(DumpObjective::Work);
        for s in [&op, &tb, &combo] {
            assert!(work.total_work() <= s.total_work() + 1e-9);
        }
    }

    #[test]
    fn json_round_trip_and_bad_inputs() {
        let s = run(DumpObjective::Work);
        let back = DumpSchedule::from_json(&s.to_json().unwrap()).unwrap();
        assert_eq!(back.to_json().unwrap(), s.to_json().unwrap());
        let mut cyc = toy();
        cyc.lifts.push((2, 1));
        assert!(schedule_waste_dumps(cyc, DumpObjective::Work, &DumpSettings::default()).is_err());
        let mut small = toy();
        small.capacity[3] = 0.0;
        assert!(matches!(
            schedule_waste_dumps(small, DumpObjective::Work, &DumpSettings::default()),
            Err(SchedulingError::InfeasibleSchedule { .. })
        ));
    }
}
