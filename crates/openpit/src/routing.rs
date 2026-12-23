//! Multi-destination routing with grade-binned stockpiles and linear head-grade blending.
//!
//! Given a block's mining period, `w[i, s]` is the fraction of block `i` sent to sink `s` (a
//! destination or a stockpile), `r[k, j, d, t]` the tonnes reclaimed from bin `j` of stockpile
//! `k` to processing destination `d` in period `t`, and `s[k, j, t]` the closing inventory:
//!
//! ```text
//! s[k,j,t] = s[k,j,t-1] + sum_{i in bin(k,j), p_i = t} M_i w[i,k] - sum_d r[k,j,d,t] >= 0
//! ```
//!
//! Reclaimed material enters every grade-dependent row and the objective at a bin edge, the
//! lower edge where a higher grade helps and the upper edge where it hurts. Perfect mixing
//! keeps the true reclaimed grade inside the edges, so a plan feasible at the edges is
//! feasible at true grades and its true value is at least its binned value. With the edges
//! swapped ("optimistic") the LP relaxes every true mixed plan and bounds it from above.

use std::collections::BTreeMap;

use mineplanning_core::NeumaierSum;
use mineplanning_solver::{Basis, LpModel, LpSettings, LpStatus, Sense, SimplexSolver};
use minescheduling_core::economics::{check_blocks, check_destinations};
use minescheduling_core::error::{check_len, invalid};
use minescheduling_core::memory::ensure_budget;
use minescheduling_core::toposort::{
    TopoSortVariant, clean_fractions, expected_extraction_time, repair_upper, reverse_topological,
    threshold_round, variant_schedules,
};
use minescheduling_core::{
    BlockEconomics, CapacityLimit, CapacityTarget, DestinationRule, Horizon, PrecedenceGraph,
    Problem, Result, SchedulingError, SideRow, UnitSettings, capacity_rows, evaluate_blocks,
    impl_json, schedule_units,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::blending::BlendingConstraint;
use crate::dbs::{BlockInput, bench_ranks};
use crate::restricted::{RestrictedMilp, solve_restricted_owned};
use crate::slp_mixing::{SlpSettings, mixing_pass};
use crate::stockpile::{StockpileSpec, bin_edges, bin_of};

/// Inventory below this many tonnes has no defined mixed grade.
pub const EMPTY_TONNES: f64 = 1e-6;

#[derive(Clone, Debug)]
pub struct Bin {
    pub members: Vec<usize>,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub mean: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct Pile {
    pub bin_of: Vec<i32>,
    pub bins: Vec<Bin>,
    pub edges: Vec<f64>,
    pub capacity: f64,
    pub holding: f64,
    pub reclaim_cost: f64,
    pub reclaim: Vec<usize>,
    pub mine_cost: f64,
}

#[derive(Clone, Debug)]
pub struct Blend {
    pub dest: usize,
    pub q: usize,
    pub lower: Vec<Option<f64>>,
    pub upper: Vec<Option<f64>>,
    pub penalty: Option<f64>,
}

#[derive(Clone, Debug)]
pub enum CapKind {
    Total,
    Dest(usize),
    Pile(usize),
    Metal(usize),
}

#[derive(Clone, Debug)]
pub struct Cap {
    pub kind: CapKind,
    pub upper: Vec<f64>,
    pub lower: Vec<f64>,
}

/// Validated inputs of the routing LP.
#[derive(Clone, Debug)]
pub struct Model {
    pub tt: usize,
    pub df: Vec<f64>,
    pub tonnes: Vec<f64>,
    pub attrs: Vec<Vec<f64>>,
    pub dests: Vec<DestinationRule>,
    pub dest_metal: Vec<Option<usize>>,
    pub piles: Vec<Pile>,
    pub blends: Vec<Blend>,
    pub caps: Vec<Cap>,
    /// Attributes whose reclaimed mass the mixing pass tracks.
    pub mix_attrs: Vec<usize>,
    pub jmax: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edges {
    Conservative,
    Optimistic,
    /// Exact attribute mass balance per bin with grade-envelope bounds `[bin.lower, bin.upper]`
    /// on closing and reclaimed inventory. Globally relaxes every true mixing plan without
    /// creating metal out of thin air.
    MassConserving,
}

/// Which way a grade-dependent term leans.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    /// A higher grade helps: payable value, lower bounds.
    Low,
    /// A higher grade hurts: upper bounds.
    High,
}

impl Model {
    pub fn n(&self) -> usize {
        self.tonnes.len()
    }
    pub fn nd(&self) -> usize {
        self.dests.len()
    }
    pub fn sinks(&self) -> usize {
        self.dests.len() + self.piles.len()
    }
    pub fn ridx(&self, k: usize, j: usize, d: usize, t: usize) -> usize {
        ((k * self.jmax + j) * self.nd() + d) * self.tt + t
    }
    pub fn sidx(&self, k: usize, j: usize, t: usize) -> usize {
        (k * self.jmax + j) * self.tt + t
    }
    pub fn allowed(&self, i: usize, s: usize) -> bool {
        s < self.nd() || self.piles[s - self.nd()].bin_of[i] >= 0
    }
    pub fn edge(&self, bin: &Bin, q: usize, side: Side, edges: Edges) -> f64 {
        match (side == Side::Low) == (edges == Edges::Conservative) {
            true => bin.lower[q],
            false => bin.upper[q],
        }
    }
    /// Undiscounted value of sending all of block `i` to sink `s`.
    pub fn sink_value(&self, i: usize, s: usize) -> f64 {
        let nd = self.nd();
        if s < nd {
            let g = self.dest_metal[s].map_or(0.0, |q| self.attrs[q][i]);
            self.dests[s].value(self.tonnes[i], g)
        } else {
            -self.tonnes[i] * self.piles[s - nd].mine_cost
        }
    }
    /// Payable value per tonne of metal grade, `recovery * net_price`.
    pub fn payable(&self, d: usize) -> f64 {
        self.dests[d].recovery * self.dests[d].net_price
    }
    /// Grade-independent value per reclaimed tonne.
    pub fn reclaim_fixed(&self, k: usize, d: usize) -> f64 {
        -self.dests[d].processing_cost_per_t - self.piles[k].reclaim_cost
    }
}

pub fn prepare_model(
    blocks: &mut BlockInput,
    horizon: &Horizon,
    dests: &[DestinationRule],
    specs: &[StockpileSpec],
    caps: &[CapacityLimit],
    blending: &[BlendingConstraint],
) -> Result<Model> {
    let (n, tt) = (blocks.tonnes.len(), horizon.num_periods());
    check_destinations(dests)?;
    let mut needed: Vec<String> = dests
        .iter()
        .filter_map(|d| d.metal_attribute.clone())
        .collect();
    needed.extend(caps.iter().filter_map(CapacityLimit::attribute));
    needed.extend(specs.iter().map(|s| s.binning_attribute.clone()));
    needed.extend(blending.iter().map(|b| b.attribute.clone()));
    check_blocks(&blocks.tonnes, &mut blocks.attributes, &needed)?;
    let names: Vec<&String> = blocks.attributes.keys().collect();
    let qof = |a: &str| names.iter().position(|n| n.as_str() == a).expect("checked");
    let attrs: Vec<Vec<f64>> = blocks.attributes.values().cloned().collect();
    let dest_metal: Vec<Option<usize>> = dests
        .iter()
        .map(|d| d.metal_attribute.as_deref().map(qof))
        .collect();
    let tonnes = &blocks.tonnes;

    let mut piles = Vec::with_capacity(specs.len());
    for (k, spec) in specs.iter().enumerate() {
        spec.validate()?;
        let name = &spec.name;
        if specs[..k].iter().any(|o| &o.name == name) || dests.iter().any(|d| &d.name == name) {
            return Err(invalid(format!(
                "stockpile name {name:?} repeats another stockpile or destination name"
            )));
        }
        let reclaim = spec.resolve_reclaim(dests)?;
        let q = qof(&spec.binning_attribute);
        let g = &attrs[q];
        let floor = spec.default_floor(dests, &reclaim, &dest_metal, q);
        let ceiling = spec.max_grade.unwrap_or(f64::INFINITY);
        let eligible: Vec<usize> = (0..n)
            .filter(|&i| tonnes[i] > 0.0 && g[i] >= floor && g[i] <= ceiling)
            .collect();
        let edges = match &spec.bin_edges {
            Some(e) => e.clone(),
            None if eligible.is_empty() => Vec::new(),
            None => {
                let eg: Vec<f64> = eligible.iter().map(|&i| g[i]).collect();
                let et: Vec<f64> = eligible.iter().map(|&i| tonnes[i]).collect();
                bin_edges(&eg, &et, spec.num_bins, spec.edge_method)?.0
            }
        };
        let nbins = edges.len().saturating_sub(1);
        let mut bin_of_block = vec![-1i32; n];
        let mut members: Vec<Vec<usize>> = vec![Vec::new(); nbins];
        if nbins > 0 {
            for &i in &eligible {
                if let Some(j) = bin_of(&edges, g[i]) {
                    bin_of_block[i] = j as i32;
                    members[j].push(i);
                }
            }
        }
        let bins = members
            .into_iter()
            .map(|mem| {
                let mut lower = vec![f64::NAN; attrs.len()];
                let mut upper = vec![f64::NAN; attrs.len()];
                let mut mean = vec![f64::NAN; attrs.len()];
                if !mem.is_empty() {
                    let mass: f64 = mem.iter().map(|&i| tonnes[i]).sum();
                    for (a, col) in attrs.iter().enumerate() {
                        lower[a] = mem.iter().map(|&i| col[i]).fold(f64::INFINITY, f64::min);
                        upper[a] = mem
                            .iter()
                            .map(|&i| col[i])
                            .fold(f64::NEG_INFINITY, f64::max);
                        mean[a] = mem.iter().map(|&i| tonnes[i] * col[i]).sum::<f64>() / mass;
                    }
                }
                Bin {
                    members: mem,
                    lower,
                    upper,
                    mean,
                }
            })
            .collect();
        piles.push(Pile {
            bin_of: bin_of_block,
            bins,
            edges,
            capacity: spec.max_capacity_tonnes.unwrap_or(f64::INFINITY),
            holding: spec.holding_cost_per_t,
            reclaim_cost: spec.reclaim_cost_per_t,
            mine_cost: dests[reclaim[0]].mining_cost_per_t,
            reclaim,
        });
    }

    let mut out_caps = Vec::with_capacity(caps.len());
    for (r, cap) in caps.iter().enumerate() {
        if caps[..r].iter().any(|c| c.name == cap.name) {
            return Err(invalid(format!(
                "capacity name {:?} appears twice",
                cap.name
            )));
        }
        check_len(cap.upper.len(), tt, &format!("capacity {:?}", cap.name))?;
        let kind = match cap.parsed_target() {
            CapacityTarget::TotalTonnes => CapKind::Total,
            CapacityTarget::DestinationTonnes(name) => {
                if let Some(d) = dests.iter().position(|d| d.name == name) {
                    CapKind::Dest(d)
                } else if let Some(k) = specs.iter().position(|s| s.name == name) {
                    CapKind::Pile(k)
                } else {
                    return Err(invalid(format!(
                        "capacity {:?} names {name:?}, which is neither a destination nor a stockpile",
                        cap.name
                    )));
                }
            }
            CapacityTarget::Metal(attr) => CapKind::Metal(qof(&attr)),
        };
        out_caps.push(Cap {
            kind,
            upper: cap
                .upper
                .iter()
                .map(|u| u.unwrap_or(f64::INFINITY))
                .collect(),
            lower: match &cap.lower {
                Some(lo) => lo.iter().map(|l| l.unwrap_or(0.0)).collect(),
                None => vec![0.0; tt],
            },
        });
    }

    let mut blends = Vec::with_capacity(blending.len());
    for b in blending {
        b.validate()?;
        let d = dests
            .iter()
            .position(|d| d.name == b.destination)
            .ok_or_else(|| {
                invalid(format!(
                    "blending names destination {:?}, which is not in the list",
                    b.destination
                ))
            })?;
        if !dests[d].kind.is_processing() {
            return Err(invalid(format!(
                "blending bound at waste destination {:?}",
                b.destination
            )));
        }
        blends.push(Blend {
            dest: d,
            q: qof(&b.attribute),
            lower: b.per_period(&b.min_grade, tt)?,
            upper: b.per_period(&b.max_grade, tt)?,
            penalty: b.soft_penalty_per_unit,
        });
    }

    let mut mix_attrs: Vec<usize> = piles
        .iter()
        .flat_map(|p| p.reclaim.iter().filter_map(|&d| dest_metal[d]))
        .chain(blends.iter().map(|b| b.q))
        .chain(out_caps.iter().filter_map(|c| match c.kind {
            CapKind::Metal(q) => Some(q),
            _ => None,
        }))
        .collect();
    mix_attrs.sort_unstable();
    mix_attrs.dedup();
    let jmax = piles.iter().map(|p| p.bins.len()).max().unwrap_or(0);
    Ok(Model {
        tt,
        df: horizon.economic_df.clone(),
        tonnes: blocks.tonnes.clone(),
        attrs,
        dests: dests.to_vec(),
        dest_metal,
        piles,
        blends,
        caps: out_caps,
        mix_attrs,
        jmax,
    })
}

/// How mining periods enter the LP.
pub enum Extraction<'a> {
    /// Each block's period is given (-1 unmined).
    Fixed(&'a [i32]),
    /// Cumulative fractions `y[i, t]` are free under the precedence arcs `(i needs j)`.
    Free(&'a [(u32, u32)]),
}

/// Linearization point of the successive-LP mixing pass: the bilinear reclaimed attribute
/// mass `(A / P) r` becomes `g0 r + (r0 / P0)(A - g0 P)` around the current plan.
pub struct Linearization<'a> {
    pub plan: &'a Plan,
    /// Pre-reclaim tonnes `P0` per `sidx`.
    pub pre_tonnes: &'a [f64],
    /// Mixed grade `g0` per `sidx * Q + q`.
    pub grade: &'a [f64],
    pub trust: f64,
}

pub struct LpVars {
    /// Per block: `(sink, period, column)`.
    pub w: Vec<Vec<(usize, usize, usize)>>,
    pub r: Vec<Option<usize>>,
    pub y: Vec<usize>,
}

fn lp_estimate_bytes(m: &Model, ext: &Extraction) -> u64 {
    let tt = m.tt as u64;
    let per_block = m.sinks() as u64
        * match ext {
            Extraction::Fixed(_) => 1,
            Extraction::Free(_) => tt,
        };
    let w = m.n() as u64 * per_block;
    let rows_per_w = 3 + 2 * (m.caps.len() + m.blends.len()) as u64;
    let arcs = match ext {
        Extraction::Fixed(_) => 0,
        Extraction::Free(a) => a.len() as u64 * tt,
    };
    let nnz = w * rows_per_w + arcs * 2 + m.n() as u64 * tt * 2;
    nnz * 48 + (w + arcs) * 256
}

fn lp_budget(m: &Model, ext: &Extraction, max_memory_bytes: Option<u64>) -> Result<()> {
    ensure_budget(
        lp_estimate_bytes(m, ext),
        max_memory_bytes,
        "the stockpile routing LP",
    )
}

/// Builds the routing LP: the conservative or optimistic binned model, or with `mix` the
/// trust-region linearization of perfect mixing.
pub fn build_lp(
    m: &Model,
    ext: &Extraction,
    edges: Edges,
    mix: Option<&Linearization>,
) -> Result<(LpModel, LpVars)> {
    let (n, tt, nd, ns) = (m.n(), m.tt, m.nd(), m.sinks());
    let nq = m.attrs.len();
    let sidx_len = m.piles.len() * m.jmax * tt;
    let mut lp = LpModel::new(Sense::Maximize);
    let mut w: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); n];
    let need_by_t = m
        .caps
        .iter()
        .any(|c| matches!(c.kind, CapKind::Total | CapKind::Metal(_)));
    let mut by_t: Vec<Vec<(usize, usize, usize)>> = if need_by_t {
        vec![Vec::new(); tt]
    } else {
        Vec::new()
    };
    let mut by_ts: Vec<Vec<(usize, usize)>> = vec![Vec::new(); tt * ns];
    let mut inflow_by_sidx: Vec<Vec<(usize, usize)>> = vec![Vec::new(); sidx_len];
    let mut y = Vec::with_capacity(if matches!(ext, Extraction::Free(_)) {
        n * tt
    } else {
        0
    });
    for i in 0..n {
        let period_range = match ext {
            Extraction::Fixed(p) if p[i] >= 0 => {
                let t = p[i] as usize;
                t..t + 1
            }
            Extraction::Fixed(_) => 0..0,
            Extraction::Free(_) => 0..tt,
        };
        if !period_range.is_empty() {
            w[i].reserve(period_range.len() * ns);
        }
        for t in period_range {
            let ts_base = t * ns;
            for s in 0..ns {
                if s >= nd {
                    let k = s - nd;
                    let b = m.piles[k].bin_of[i];
                    if b < 0 {
                        continue;
                    }
                    let (mut lo, mut up) = (0.0, 1.0);
                    if let Some(mx) = mix
                        && m.tonnes[i] > 0.0
                    {
                        let w0 = mx.plan.route[i * ns + s];
                        lo = (w0 - mx.trust / m.tonnes[i]).max(0.0);
                        up = (w0 + mx.trust / m.tonnes[i]).min(1.0);
                    }
                    let col = lp.add_col(m.df[t] * m.sink_value(i, s), lo, up)?;
                    w[i].push((s, t, col));
                    if need_by_t {
                        by_t[t].push((i, s, col));
                    }
                    by_ts[ts_base + s].push((i, col));
                    inflow_by_sidx[m.sidx(k, b as usize, t)].push((i, col));
                } else {
                    let col = lp.add_col(m.df[t] * m.sink_value(i, s), 0.0, 1.0)?;
                    w[i].push((s, t, col));
                    if need_by_t {
                        by_t[t].push((i, s, col));
                    }
                    by_ts[ts_base + s].push((i, col));
                }
            }
        }
        if let Extraction::Free(_) = ext {
            for _ in 0..tt {
                y.push(lp.add_col(0.0, 0.0, 1.0)?);
            }
        }
    }
    let nr = m.piles.len() * m.jmax * nd * tt;
    let mut r: Vec<Option<usize>> = vec![None; nr];
    let mut s_col: Vec<Option<usize>> = vec![None; sidx_len];
    let track_mass = mix.is_some() || edges == Edges::MassConserving;
    // Tracked attribute mass (mixing pass or mass-conserving global LP bound): reclaimed
    // attribute mass f per (ridx, q) and closing attribute mass C per (sidx, q).
    let mut f_col: Vec<Option<usize>> = vec![None; if track_mass { nr * nq } else { 0 }];
    let mut c_col: Vec<Option<usize>> = vec![None; if track_mass { sidx_len * nq } else { 0 }];
    for (k, pile) in m.piles.iter().enumerate() {
        for (j, bin) in pile.bins.iter().enumerate() {
            if bin.members.is_empty() {
                continue;
            }
            for t in 0..tt {
                for &d in &pile.reclaim {
                    let ri = m.ridx(k, j, d, t);
                    let mut value = m.reclaim_fixed(k, d);
                    if !track_mass && let Some(q) = m.dest_metal[d] {
                        value += m.payable(d) * m.edge(bin, q, Side::Low, edges);
                    }
                    let (mut lo, mut up) = (0.0, f64::INFINITY);
                    if let Some(mx) = mix {
                        let r0 = mx.plan.reclaim[ri];
                        lo = (r0 - mx.trust).max(0.0);
                        up = r0 + mx.trust;
                    }
                    r[ri] = Some(lp.add_col(m.df[t] * value, lo, up)?);
                    if track_mass {
                        for &q in &m.mix_attrs {
                            let obj = if m.dest_metal[d] == Some(q) {
                                m.df[t] * m.payable(d)
                            } else {
                                0.0
                            };
                            f_col[ri * nq + q] = Some(lp.add_col(obj, 0.0, f64::INFINITY)?);
                        }
                    }
                }
                let si = m.sidx(k, j, t);
                s_col[si] = Some(lp.add_col(-m.df[t] * pile.holding, 0.0, f64::INFINITY)?);
                if track_mass {
                    for &q in &m.mix_attrs {
                        c_col[si * nq + q] = Some(lp.add_col(0.0, 0.0, f64::INFINITY)?);
                    }
                }
            }
        }
    }
    // Soft blending deviations, one per (blend, period, side).
    let mut e_col: Vec<[Option<usize>; 2]> = vec![[None, None]; m.blends.len() * tt];
    for (b, bl) in m.blends.iter().enumerate() {
        if let Some(pen) = bl.penalty {
            for t in 0..tt {
                for (side, bound) in [bl.lower[t], bl.upper[t]].into_iter().enumerate() {
                    if bound.is_some() {
                        e_col[b * tt + t][side] =
                            Some(lp.add_col(-m.df[t] * pen, 0.0, f64::INFINITY)?);
                    }
                }
            }
        }
    }

    // Reclaimed attribute mass of q leaving (k, j, d, t), leaning to `side`.
    let attr_terms =
        |k: usize, j: usize, d: usize, t: usize, q: usize, side: Side| -> (usize, f64) {
            let ri = m.ridx(k, j, d, t);
            if track_mass {
                (f_col[ri * nq + q].expect("tracked attribute"), 1.0)
            } else {
                (
                    r[ri].expect("reclaim column"),
                    m.edge(&m.piles[k].bins[j], q, side, edges),
                )
            }
        };
    let fill_reclaim_into = |d: usize, t: usize, buf: &mut Vec<(usize, usize, usize)>| {
        buf.clear();
        for (k, pile) in m.piles.iter().enumerate() {
            if pile.reclaim.contains(&d) {
                for j in 0..pile.bins.len() {
                    if let Some(rc) = r[m.ridx(k, j, d, t)] {
                        buf.push((k, j, rc));
                    }
                }
            }
        }
    };

    let mut row_buf: Vec<(usize, f64)> = Vec::with_capacity(ns + 4);
    let mut cap_row: Vec<(usize, f64)> = Vec::new();
    let mut reclaim_buf: Vec<(usize, usize, usize)> = Vec::new();

    match ext {
        Extraction::Fixed(_) => {
            for cols in &w {
                if !cols.is_empty() {
                    row_buf.clear();
                    row_buf.extend(cols.iter().map(|&(_, _, c)| (c, 1.0)));
                    lp.add_row(1.0, 1.0, &row_buf)?;
                }
            }
        }
        Extraction::Free(arcs) => {
            for i in 0..n {
                let wi = &w[i];
                let mut pos = 0usize;
                for t in 0..tt {
                    row_buf.clear();
                    row_buf.push((y[i * tt + t], 1.0));
                    if t > 0 {
                        row_buf.push((y[i * tt + t - 1], -1.0));
                    }
                    while pos < wi.len() && wi[pos].1 == t {
                        row_buf.push((wi[pos].2, -1.0));
                        pos += 1;
                    }
                    lp.add_row(0.0, 0.0, &row_buf)?;
                }
            }
            for &(a, b) in arcs.iter() {
                let a_off = a as usize * tt;
                let b_off = b as usize * tt;
                for t in 0..tt {
                    lp.add_row(
                        f64::NEG_INFINITY,
                        0.0,
                        &[(y[a_off + t], 1.0), (y[b_off + t], -1.0)],
                    )?;
                }
            }
        }
    }

    for (k, pile) in m.piles.iter().enumerate() {
        for t in 0..tt {
            cap_row.clear();
            for (j, bin) in pile.bins.iter().enumerate() {
                if bin.members.is_empty() {
                    continue;
                }
                let si = m.sidx(k, j, t);
                let sc = s_col[si].unwrap();
                cap_row.push((sc, 1.0));
                let inflow = &inflow_by_sidx[si];
                row_buf.clear();
                row_buf.push((sc, 1.0));
                if t > 0 {
                    row_buf.push((s_col[si - 1].unwrap(), -1.0));
                }
                row_buf.extend(inflow.iter().map(|&(i, c)| (c, -m.tonnes[i])));
                row_buf.extend(
                    pile.reclaim
                        .iter()
                        .map(|&d| (r[m.ridx(k, j, d, t)].unwrap(), 1.0)),
                );
                lp.add_row(0.0, 0.0, &row_buf)?;
                if track_mass {
                    for &q in &m.mix_attrs {
                        let attr_q = &m.attrs[q];
                        let cc = c_col[si * nq + q].unwrap();
                        row_buf.clear();
                        row_buf.push((cc, 1.0));
                        if t > 0 {
                            row_buf.push((c_col[(si - 1) * nq + q].unwrap(), -1.0));
                        }
                        row_buf.extend(inflow.iter().map(|&(i, c)| (c, -m.tonnes[i] * attr_q[i])));
                        row_buf.extend(
                            pile.reclaim
                                .iter()
                                .map(|&d| (f_col[m.ridx(k, j, d, t) * nq + q].unwrap(), 1.0)),
                        );
                        lp.add_row(0.0, 0.0, &row_buf)?;
                        if let Some(mx) = mix {
                            let (p0, g0) = (mx.pre_tonnes[si], mx.grade[si * nq + q]);
                            for &d in &pile.reclaim {
                                let ri = m.ridx(k, j, d, t);
                                let (fc, rc) = (f_col[ri * nq + q].unwrap(), r[ri].unwrap());
                                if p0 < EMPTY_TONNES {
                                    lp.add_row(0.0, 0.0, &[(fc, 1.0), (rc, -bin.mean[q])])?;
                                    continue;
                                }
                                // f - g0 r - (r0 / P0)(A - g0 P) = 0 with A = C[t-1] + inflow mass and
                                // P = s[t-1] + inflow tonnes.
                                let slope = mx.plan.reclaim[ri] / p0;
                                row_buf.clear();
                                row_buf.push((fc, 1.0));
                                row_buf.push((rc, -g0));
                                if t > 0 {
                                    row_buf.push((c_col[(si - 1) * nq + q].unwrap(), -slope));
                                    row_buf.push((s_col[si - 1].unwrap(), slope * g0));
                                }
                                row_buf.extend(
                                    inflow.iter().map(|&(i, c)| {
                                        (c, -slope * m.tonnes[i] * (attr_q[i] - g0))
                                    }),
                                );
                                lp.add_row(0.0, 0.0, &row_buf)?;
                            }
                        } else {
                            // Mass-conserving bin envelope: closing and reclaimed grades stay
                            // inside [bin.lower[q], bin.upper[q]].
                            let (lo_g, hi_g) = (bin.lower[q], bin.upper[q]);
                            if lo_g == hi_g {
                                lp.add_row(0.0, 0.0, &[(cc, 1.0), (sc, -lo_g)])?;
                                for &d in &pile.reclaim {
                                    let ri = m.ridx(k, j, d, t);
                                    let (fc, rc) = (f_col[ri * nq + q].unwrap(), r[ri].unwrap());
                                    lp.add_row(0.0, 0.0, &[(fc, 1.0), (rc, -lo_g)])?;
                                }
                            } else {
                                lp.add_row(0.0, f64::INFINITY, &[(cc, 1.0), (sc, -lo_g)])?;
                                lp.add_row(f64::NEG_INFINITY, 0.0, &[(cc, 1.0), (sc, -hi_g)])?;
                                for &d in &pile.reclaim {
                                    let ri = m.ridx(k, j, d, t);
                                    let (fc, rc) = (f_col[ri * nq + q].unwrap(), r[ri].unwrap());
                                    lp.add_row(0.0, f64::INFINITY, &[(fc, 1.0), (rc, -lo_g)])?;
                                    lp.add_row(f64::NEG_INFINITY, 0.0, &[(fc, 1.0), (rc, -hi_g)])?;
                                }
                            }
                        }
                    }
                }
            }
            if pile.capacity.is_finite() && !cap_row.is_empty() {
                lp.add_row(f64::NEG_INFINITY, pile.capacity, &cap_row)?;
            }
        }
    }

    for cap in &m.caps {
        for t in 0..tt {
            let (lo, up) = (cap.lower[t], cap.upper[t]);
            if up == f64::INFINITY && lo <= 0.0 {
                continue;
            }
            let ts_base = t * ns;
            match cap.kind {
                CapKind::Metal(q) => {
                    let attr_q = &m.attrs[q];
                    for (side, lo, up) in [
                        (Side::High, f64::NEG_INFINITY, up),
                        (Side::Low, lo, f64::INFINITY),
                    ] {
                        if (side == Side::High && up == f64::INFINITY)
                            || (side == Side::Low && lo <= 0.0)
                        {
                            continue;
                        }
                        row_buf.clear();
                        for &(i, s, c) in &by_t[t] {
                            if s < nd && m.dests[s].kind.is_processing() {
                                row_buf.push((c, m.tonnes[i] * attr_q[i]));
                            }
                        }
                        for d in 0..nd {
                            if m.dests[d].kind.is_processing() {
                                fill_reclaim_into(d, t, &mut reclaim_buf);
                                for &(k, j, _) in &reclaim_buf {
                                    row_buf.push(attr_terms(k, j, d, t, q, side));
                                }
                            }
                        }
                        lp.add_row(lo, up, &row_buf)?;
                    }
                }
                CapKind::Total => {
                    row_buf.clear();
                    for &(i, _, c) in &by_t[t] {
                        row_buf.push((c, m.tonnes[i]));
                    }
                    lp.add_row(lo, up, &row_buf)?;
                }
                CapKind::Pile(k) => {
                    row_buf.clear();
                    for &(i, c) in &by_ts[ts_base + nd + k] {
                        row_buf.push((c, m.tonnes[i]));
                    }
                    lp.add_row(lo, up, &row_buf)?;
                }
                CapKind::Dest(d) => {
                    row_buf.clear();
                    for &(i, c) in &by_ts[ts_base + d] {
                        row_buf.push((c, m.tonnes[i]));
                    }
                    fill_reclaim_into(d, t, &mut reclaim_buf);
                    row_buf.extend(reclaim_buf.iter().map(|&(_, _, c)| (c, 1.0)));
                    lp.add_row(lo, up, &row_buf)?;
                }
            }
        }
    }

    for (b, bl) in m.blends.iter().enumerate() {
        let (d, q) = (bl.dest, bl.q);
        let attr_q = &m.attrs[q];
        for t in 0..tt {
            let bucket = &by_ts[t * ns + d];
            for (side_idx, bound) in [bl.lower[t], bl.upper[t]].into_iter().enumerate() {
                let Some(g) = bound else { continue };
                // Upper: sum M (g_i - G) w + sum (q-mass - G r) <= 0; lower: the negation.
                let sign = if side_idx == 1 { 1.0 } else { -1.0 };
                let side = if side_idx == 1 { Side::High } else { Side::Low };
                row_buf.clear();
                for &(i, c) in bucket {
                    row_buf.push((c, sign * m.tonnes[i] * (attr_q[i] - g)));
                }
                fill_reclaim_into(d, t, &mut reclaim_buf);
                for &(k, j, rc) in &reclaim_buf {
                    let (col, coef) = attr_terms(k, j, d, t, q, side);
                    row_buf.push((col, sign * coef));
                    row_buf.push((rc, -sign * g));
                }
                if let Some(ec) = e_col[b * tt + t][side_idx] {
                    row_buf.push((ec, -1.0));
                }
                lp.add_row(f64::NEG_INFINITY, 0.0, &row_buf)?;
            }
        }
    }
    Ok((lp, LpVars { w, r, y }))
}

pub(crate) fn routing_lp_solver() -> SimplexSolver {
    SimplexSolver::new(LpSettings {
        primal_tol: 1e-9,
        dual_tol: 1e-9,
        ..LpSettings::default()
    })
}

fn interpret_lp_solution(
    sol: mineplanning_solver::LpSolution,
) -> Result<(Vec<f64>, f64, Option<Basis>)> {
    match sol.status {
        LpStatus::Optimal => Ok((sol.x, sol.objective, sol.basis)),
        LpStatus::Infeasible => Err(SchedulingError::InfeasibleSchedule {
            period: 0,
            row: "the capacity, stockpile, and blending rows of the routing LP".into(),
            violation: f64::NAN,
        }),
        other => Err(SchedulingError::SolverError(format!(
            "the routing LP ended {}",
            other.as_str()
        ))),
    }
}

pub(crate) fn solve_lp_with_basis(lp: &LpModel) -> Result<(Vec<f64>, f64, Option<Basis>)> {
    let solver = routing_lp_solver();
    interpret_lp_solution(solver.solve(lp)?)
}

pub(crate) fn solve_lp_warm(
    lp: &LpModel,
    basis: Option<&Basis>,
) -> Result<(Vec<f64>, f64, Option<Basis>)> {
    let solver = routing_lp_solver();
    if let Some(b) = basis
        && let Ok(sol) = solver.solve_warm(lp, b)
        && sol.status == LpStatus::Optimal
    {
        return Ok((sol.x, sol.objective, sol.basis));
    }
    interpret_lp_solution(solver.solve(lp)?)
}

/// Optimal `x` and objective, or `InfeasibleSchedule`.
pub fn solve_lp(lp: &LpModel) -> Result<(Vec<f64>, f64)> {
    let (x, obj, _) = solve_lp_with_basis(lp)?;
    Ok((x, obj))
}

/// A routing plan: each block's period and sink fractions, and the reclaim tonnes.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub period: Vec<i32>,
    /// Indexed `i * sinks + s`.
    pub route: Vec<f64>,
    /// Indexed by `Model::ridx`.
    pub reclaim: Vec<f64>,
}

fn raw_plan_from(m: &Model, period: &[i32], vars: &LpVars, x: &[f64]) -> Plan {
    let ns = m.sinks();
    let mut route = vec![0.0; m.n() * ns];
    for (i, cols) in vars.w.iter().enumerate() {
        let mut sum = 0.0;
        for &(s, _, c) in cols {
            let v = x[c].clamp(0.0, 1.0);
            route[i * ns + s] = v;
            sum += v;
        }
        if sum > 0.0 {
            let row = &mut route[i * ns..(i + 1) * ns];
            for v in row {
                *v /= sum;
            }
        }
    }
    let reclaim = vars
        .r
        .iter()
        .map(|c| c.map_or(0.0, |c| x[c].max(0.0)))
        .collect();
    Plan {
        period: period.to_vec(),
        route,
        reclaim,
    }
}

/// The plan of a fixed-extraction LP solution, with fractions summing to 1 and reclaim
/// scaled down where solver tolerance overdraws a bin.
pub fn plan_from(m: &Model, period: &[i32], vars: &LpVars, x: &[f64]) -> Plan {
    let mut plan = raw_plan_from(m, period, vars, x);
    let (inflow, _) = inflows(m, &plan);
    settle_with_inflow(m, &mut plan, &inflow);
    plan
}

/// Fuses `plan_from` (`settle`) and `evaluate` so `inflows()` is computed only once.
pub(crate) fn plan_and_evaluate(
    m: &Model,
    period: &[i32],
    vars: &LpVars,
    x: &[f64],
) -> (Plan, Evaluation) {
    let mut plan = raw_plan_from(m, period, vars, x);
    let (inflow, in_mass) = inflows(m, &plan);
    settle_with_inflow(m, &mut plan, &inflow);
    let ev = evaluate_with_inflows(m, &plan, inflow, in_mass);
    (plan, ev)
}

/// Bin inflow tonnes and attribute masses of a plan, indexed `sidx` and `sidx * Q + q`.
pub fn inflows(m: &Model, plan: &Plan) -> (Vec<f64>, Vec<f64>) {
    let (nd, ns, nq) = (m.nd(), m.sinks(), m.attrs.len());
    let len = m.piles.len() * m.jmax * m.tt;
    let mut tons = vec![NeumaierSum::new(); len];
    let mut mass = vec![NeumaierSum::new(); len * nq];
    for (k, pile) in m.piles.iter().enumerate() {
        for (j, bin) in pile.bins.iter().enumerate() {
            for &i in &bin.members {
                let (p, f) = (plan.period[i], plan.route[i * ns + nd + k]);
                if p < 0 || f == 0.0 {
                    continue;
                }
                let si = m.sidx(k, j, p as usize);
                tons[si].add(m.tonnes[i] * f);
                for q in 0..nq {
                    mass[si * nq + q].add(m.tonnes[i] * f * m.attrs[q][i]);
                }
            }
        }
    }
    (
        tons.into_iter().map(NeumaierSum::total).collect(),
        mass.into_iter().map(NeumaierSum::total).collect(),
    )
}

fn settle_with_inflow(m: &Model, plan: &mut Plan, inflow: &[f64]) {
    for (k, pile) in m.piles.iter().enumerate() {
        for j in 0..pile.bins.len() {
            let mut closing = 0.0;
            for t in 0..m.tt {
                let avail = closing + inflow[m.sidx(k, j, t)];
                let out: f64 = pile
                    .reclaim
                    .iter()
                    .map(|&d| plan.reclaim[m.ridx(k, j, d, t)])
                    .sum();
                if out > avail {
                    let scale = if out > 0.0 { avail / out } else { 0.0 };
                    for &d in &pile.reclaim {
                        plan.reclaim[m.ridx(k, j, d, t)] *= scale;
                    }
                }
                let out: f64 = pile
                    .reclaim
                    .iter()
                    .map(|&d| plan.reclaim[m.ridx(k, j, d, t)])
                    .sum();
                closing = (avail - out).max(0.0);
            }
        }
    }
}

/// A plan under perfect mixing: inventories, mixed grades, values, and the worst relative
/// violation of the hard grade rows at true grades.
#[derive(Clone, Debug)]
pub struct Evaluation {
    pub inflow: Vec<f64>,
    pub closing: Vec<f64>,
    /// Pre-reclaim tonnes per `sidx`.
    pub pre_tonnes: Vec<f64>,
    /// Mixed grade of the pre-reclaim inventory per `sidx * Q + q`; the bin mean when empty.
    pub grade: Vec<f64>,
    pub v_bin: f64,
    pub v_true: f64,
    pub delta_v: f64,
    pub cash_true: Vec<f64>,
    pub violation: f64,
    /// Processing feed tonnes per `d * T + t`.
    pub feed: Vec<f64>,
}

pub fn evaluate(m: &Model, plan: &Plan) -> Evaluation {
    let (inflow, in_mass) = inflows(m, plan);
    evaluate_with_inflows(m, plan, inflow, in_mass)
}

fn evaluate_with_inflows(
    m: &Model,
    plan: &Plan,
    inflow: Vec<f64>,
    in_mass: Vec<f64>,
) -> Evaluation {
    let (tt, nd, ns, nq) = (m.tt, m.nd(), m.sinks(), m.attrs.len());
    let len = inflow.len();
    let mut closing = vec![0.0; len];
    let mut pre = vec![0.0; len];
    let mut grade = vec![0.0; len * nq];
    let mut cash_bin = vec![NeumaierSum::new(); tt];
    let mut cash_true = vec![NeumaierSum::new(); tt];
    let mut delta = NeumaierSum::new();
    // Feed per (d, t): tonnes, true attribute mass, and conservative low/high attribute mass.
    let mut feed = vec![0.0; nd * tt];
    let mut feed_mass = vec![0.0; nd * tt * nq];
    let mut feed_low = vec![0.0; nd * tt * nq];
    let mut feed_high = vec![0.0; nd * tt * nq];
    for i in 0..m.n() {
        let p = plan.period[i];
        if p < 0 {
            continue;
        }
        let t = p as usize;
        for s in 0..ns {
            let f = plan.route[i * ns + s];
            if f == 0.0 {
                continue;
            }
            let v = f * m.sink_value(i, s);
            cash_bin[t].add(v);
            cash_true[t].add(v);
            if s < nd {
                feed[s * tt + t] += f * m.tonnes[i];
                for q in 0..nq {
                    let a = f * m.tonnes[i] * m.attrs[q][i];
                    let o = (s * tt + t) * nq + q;
                    feed_mass[o] += a;
                    feed_low[o] += a;
                    feed_high[o] += a;
                }
            }
        }
    }
    for (k, pile) in m.piles.iter().enumerate() {
        for (j, bin) in pile.bins.iter().enumerate() {
            let mut close = 0.0;
            let mut close_mass = vec![0.0; nq];
            for t in 0..tt {
                let si = m.sidx(k, j, t);
                let avail = close + inflow[si];
                pre[si] = avail;
                for q in 0..nq {
                    let a = close_mass[q] + in_mass[si * nq + q];
                    grade[si * nq + q] = if avail > 0.0 { a / avail } else { bin.mean[q] };
                }
                let mut out = 0.0;
                for &d in &pile.reclaim {
                    let r = plan.reclaim[m.ridx(k, j, d, t)];
                    if r == 0.0 {
                        continue;
                    }
                    out += r;
                    feed[d * tt + t] += r;
                    let fixed = r * m.reclaim_fixed(k, d);
                    let (mut vb, mut vt) = (fixed, fixed);
                    if let Some(q) = m.dest_metal[d] {
                        vb += r * m.payable(d) * bin.lower[q];
                        vt += r * m.payable(d) * grade[si * nq + q];
                        delta.add(m.df[t] * r * m.payable(d) * (bin.upper[q] - bin.lower[q]));
                    }
                    cash_bin[t].add(vb);
                    cash_true[t].add(vt);
                    for q in 0..nq {
                        let o = (d * tt + t) * nq + q;
                        feed_mass[o] += r * grade[si * nq + q];
                        feed_low[o] += r * bin.lower[q];
                        feed_high[o] += r * bin.upper[q];
                    }
                    for bl in m
                        .blends
                        .iter()
                        .filter(|b| b.dest == d && b.penalty.is_some())
                    {
                        let sides = bl.lower[t].is_some() as u8 + bl.upper[t].is_some() as u8;
                        let h = bin.upper[bl.q] - bin.lower[bl.q];
                        delta.add(m.df[t] * r * bl.penalty.unwrap() * h * sides as f64);
                    }
                }
                close = (avail - out).max(0.0);
                closing[si] = close;
                for q in 0..nq {
                    close_mass[q] = grade[si * nq + q] * close;
                }
                cash_bin[t].add(-pile.holding * close);
                cash_true[t].add(-pile.holding * close);
            }
        }
    }
    let mut violation: f64 = 0.0;
    for bl in &m.blends {
        for t in 0..tt {
            let o = (bl.dest * tt + t) * nq + bl.q;
            let tons = feed[bl.dest * tt + t];
            for (lower, bound) in [(true, bl.lower[t]), (false, bl.upper[t])] {
                let Some(g) = bound else { continue };
                let excess = |mass: f64| {
                    if lower {
                        g * tons - mass
                    } else {
                        mass - g * tons
                    }
                    .max(0.0)
                };
                let (cons, truth) = (
                    excess(if lower { feed_low[o] } else { feed_high[o] }),
                    excess(feed_mass[o]),
                );
                match bl.penalty {
                    Some(pen) => {
                        cash_bin[t].add(-pen * cons);
                        cash_true[t].add(-pen * truth);
                    }
                    None => violation = violation.max(truth / (g * tons).max(1.0)),
                }
            }
        }
    }
    for cap in &m.caps {
        if let CapKind::Metal(q) = cap.kind {
            for t in 0..tt {
                let metal: f64 = (0..nd)
                    .filter(|&d| m.dests[d].kind.is_processing())
                    .map(|d| feed_mass[(d * tt + t) * nq + q])
                    .sum();
                let (lo, up) = (cap.lower[t], cap.upper[t]);
                if up.is_finite() {
                    violation = violation.max((metal - up).max(0.0) / up.max(1.0));
                }
                violation = violation.max((lo - metal).max(0.0) / lo.max(1.0));
            }
        }
    }
    let cash_bin: Vec<f64> = cash_bin.into_iter().map(NeumaierSum::total).collect();
    let cash_true: Vec<f64> = cash_true.into_iter().map(NeumaierSum::total).collect();
    let npv = |c: &[f64]| c.iter().zip(&m.df).map(|(a, b)| a * b).sum::<f64>();
    Evaluation {
        inflow,
        closing,
        pre_tonnes: pre,
        grade,
        v_bin: npv(&cash_bin),
        v_true: npv(&cash_true),
        delta_v: delta.total(),
        cash_true,
        violation,
        feed,
    }
}

/// Scheduling options.
#[derive(Clone, Debug, PartialEq)]
pub struct StockpileSettings {
    /// Fixed mining periods (-1 unmined); None schedules extraction.
    pub period: Option<Vec<i32>>,
    pub alpha_points: Vec<f64>,
    pub run_mixing_pass: bool,
    pub slp: SlpSettings,
    /// Fallback block scheduler, memory budget, and seed.
    pub engine: UnitSettings,
    /// Restricted MILP whose periods join the candidates; None runs none.
    pub restricted_milp: Option<RestrictedMilp>,
    /// Node limit of the restricted MILP; None gives it the work budget of the exact MIP.
    pub milp_node_limit: Option<u64>,
}

/// A routed schedule with stockpile flows and the binned, true, and bound values.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StockpileSchedule {
    pub tonnes: Vec<f64>,
    pub attributes: BTreeMap<String, Vec<f64>>,
    pub horizon: Horizon,
    pub destinations: Vec<DestinationRule>,
    pub stockpiles: Vec<StockpileSpec>,
    pub capacities: Vec<CapacityLimit>,
    pub blending: Vec<BlendingConstraint>,
    pub period: Vec<i32>,
    /// Fraction of each block per sink (destinations, then stockpiles), indexed `i * S + s`.
    pub routing: Vec<f64>,
    /// Bin of each block per stockpile (-1 not eligible), indexed `k * N + i`.
    pub bin_of: Vec<i32>,
    pub bin_edges: Vec<Vec<f64>>,
    /// Bins per stockpile, the padded size `J` of the bin arrays.
    pub max_bins: usize,
    /// Least and greatest attribute of the bin's blocks, indexed `(k * J + j) * Q + q`; NaN for empty bins.
    #[serde(with = "crate::nonfinite")]
    pub bin_lower: Vec<f64>,
    #[serde(with = "crate::nonfinite")]
    pub bin_upper: Vec<f64>,
    /// Indexed `(k * J + j) * T + t`.
    pub bin_inflow_tonnes: Vec<f64>,
    /// Indexed `((k * J + j) * D + d) * T + t`.
    pub bin_reclaim_tonnes: Vec<f64>,
    pub bin_closing_tonnes: Vec<f64>,
    /// Perfectly mixed grade of the pre-reclaim inventory, indexed `((k * J + j) * T + t) * Q + q`.
    #[serde(with = "crate::nonfinite")]
    pub mixed_grade: Vec<f64>,
    /// Undiscounted period cash flow at true mixed grades.
    #[serde(with = "crate::nonfinite")]
    pub cash_flow: Vec<f64>,
    #[serde(with = "crate::nonfinite")]
    pub v_bin: f64,
    #[serde(with = "crate::nonfinite")]
    pub v_true_of_binned_plan: f64,
    #[serde(with = "crate::nonfinite")]
    pub delta_v_bound: f64,
    #[serde(with = "crate::nonfinite")]
    pub v_mix: Option<f64>,
    #[serde(with = "crate::nonfinite")]
    pub v_mix_upper_bound: f64,
    #[serde(with = "crate::nonfinite")]
    pub lp_upper_bound: f64,
    pub method: String,
    #[serde(with = "crate::nonfinite")]
    pub toposort_threshold: Option<f64>,
    /// Place in `StockpileSettings::engine.toposort_variants` of the variant whose periods
    /// won, when one did.
    #[serde(default)]
    pub toposort_variant: Option<usize>,
    /// How the restricted MILP ended, when one ran.
    #[serde(default)]
    pub milp_status: Option<String>,
    pub slp_iterations: usize,
    pub slp_accepted: usize,
}

impl StockpileSchedule {
    pub fn num_blocks(&self) -> usize {
        self.tonnes.len()
    }
    pub fn num_periods(&self) -> usize {
        self.horizon.num_periods()
    }
    pub fn sink_names(&self) -> Vec<String> {
        self.destinations
            .iter()
            .map(|d| d.name.clone())
            .chain(self.stockpiles.iter().map(|s| s.name.clone()))
            .collect()
    }

    /// Worst relative error of the bin mass and metal balances, the period mass balance, and
    /// the routing fractions. `SolverError` above `1e-9`.
    pub fn verify_balance(&self) -> Result<f64> {
        let fail = |msg: String| SchedulingError::SolverError(format!("stockpile balance: {msg}"));
        let (n, tt, nd) = (
            self.num_blocks(),
            self.num_periods(),
            self.destinations.len(),
        );
        let (nk, jj, nq) = (self.stockpiles.len(), self.max_bins, self.attributes.len());
        let ns = nd + nk;
        let attrs: Vec<&Vec<f64>> = self.attributes.values().collect();
        if self.tonnes.iter().any(|v| !v.is_finite())
            || self.routing.iter().any(|v| !v.is_finite())
            || self.bin_inflow_tonnes.iter().any(|v| !v.is_finite())
            || self.bin_reclaim_tonnes.iter().any(|v| !v.is_finite())
            || self.bin_closing_tonnes.iter().any(|v| !v.is_finite())
        {
            return Err(fail("non-finite tonnes or routing value".into()));
        }
        let total_tonnes: f64 = self.tonnes.iter().sum();
        if !total_tonnes.is_finite() {
            return Err(fail("non-finite total tonnes".into()));
        }
        let scale = total_tonnes.max(1.0);
        let mut worst: f64 = 0.0;
        let mut see = |v: f64| -> Result<()> {
            if !v.is_finite() {
                return Err(fail("non-finite balance residual".into()));
            }
            worst = worst.max(v);
            Ok(())
        };
        for i in 0..n {
            let row = &self.routing[i * ns..(i + 1) * ns];
            for &f in row {
                see((-f).max(0.0))?;
            }
            let sum: f64 = row.iter().sum();
            let want = if self.period[i] >= 0 { 1.0 } else { 0.0 };
            see((sum - want).abs())?;
        }
        if nk > 0 && jj > 0 {
            let mut bin_tonnes = vec![0.0; nk * jj];
            let mut tons = vec![0.0; nk * jj * tt];
            let mut mass = vec![0.0; nk * jj * tt * nq];
            for k in 0..nk {
                let k_off = k * n;
                let kj_base = k * jj;
                for i in 0..n {
                    let b = self.bin_of[k_off + i];
                    if b >= 0 {
                        let kj = kj_base + b as usize;
                        bin_tonnes[kj] += self.tonnes[i];
                        let p = self.period[i];
                        if p >= 0 {
                            let f = self.routing[i * ns + nd + k] * self.tonnes[i];
                            let si = kj * tt + p as usize;
                            tons[si] += f;
                            let m_off = si * nq;
                            for q in 0..nq {
                                let g = attrs[q][i];
                                if !g.is_finite() {
                                    return Err(fail(format!(
                                        "non-finite attribute {q} on block {i}"
                                    )));
                                }
                                mass[m_off + q] += f * g;
                            }
                        }
                    }
                }
            }
            let mut close_mass = vec![0.0; nq];
            for k in 0..nk {
                for j in 0..jj {
                    let kj = k * jj + j;
                    let has_bin_tonnes = bin_tonnes[kj] > 0.0;
                    let mut close = 0.0;
                    close_mass.fill(0.0);
                    for t in 0..tt {
                        let si = kj * tt + t;
                        let mut out = 0.0;
                        for d in 0..nd {
                            let r = self.bin_reclaim_tonnes[(kj * nd + d) * tt + t];
                            see((-r).max(0.0) / scale)?;
                            out += r;
                        }
                        see((tons[si] - self.bin_inflow_tonnes[si]).abs() / scale)?;
                        let expect = close + tons[si] - out;
                        see((expect - self.bin_closing_tonnes[si]).abs() / scale)?;
                        see((-expect).max(0.0) / scale)?;
                        see((-self.bin_closing_tonnes[si]).max(0.0) / scale)?;
                        if has_bin_tonnes {
                            let m_off = si * nq;
                            for q in 0..nq {
                                let g = self.mixed_grade[m_off + q];
                                if !g.is_finite() {
                                    return Err(fail(format!(
                                        "non-finite mixed_grade at pile {k}, bin {j}, period {t}, attr {q}"
                                    )));
                                }
                                let m_val = close_mass[q] + mass[m_off + q] - g * out;
                                let mscale = (close_mass[q] + mass[m_off + q]).abs().max(1.0);
                                see((-m_val).max(0.0) / mscale)?;
                                see((m_val - g * self.bin_closing_tonnes[si]).abs() / mscale)?;
                                close_mass[q] = m_val;
                            }
                        }
                        close = self.bin_closing_tonnes[si];
                    }
                }
            }
        }
        if !(worst <= 1e-9) {
            return Err(SchedulingError::SolverError(format!(
                "stockpile schedule balance is off by {worst:e} (relative)"
            )));
        }
        Ok(worst)
    }

    fn check_json(&self) -> Result<()> {
        let (n, tt) = (self.num_blocks(), self.num_periods());
        let (nd, nk, jj, nq) = (
            self.destinations.len(),
            self.stockpiles.len(),
            self.max_bins,
            self.attributes.len(),
        );
        let ok = self.period.len() == n
            && self.period.iter().all(|&p| p >= -1 && p < tt as i32)
            && self.attributes.values().all(|c| c.len() == n)
            && self.routing.len() == n * (nd + nk)
            && self.bin_of.len() == nk * n
            && self
                .bin_of
                .iter()
                .all(|&b| b == -1 || (b >= 0 && (b as usize) < jj))
            && self.bin_edges.len() == nk
            && self.bin_edges.iter().all(|e| {
                e.is_empty()
                    || (e.len() >= 2
                        && e.len() - 1 <= jj
                        && e.iter().all(|v| v.is_finite())
                        && e.windows(2).all(|w| w[0] < w[1]))
            })
            && self.bin_inflow_tonnes.len() == nk * jj * tt
            && self.bin_closing_tonnes.len() == nk * jj * tt
            && self.bin_reclaim_tonnes.len() == nk * jj * nd * tt
            && self.mixed_grade.len() == nk * jj * tt * nq
            && self.bin_lower.len() == nk * jj * nq
            && self.bin_upper.len() == nk * jj * nq
            && self.cash_flow.len() == tt;
        if !ok {
            return Err(invalid(
                "stockpile schedule from_json: array lengths disagree",
            ));
        }
        self.verify_balance()?;
        Ok(())
    }
}

impl_json!(
    StockpileSchedule,
    "stockpile schedule",
    StockpileSchedule::check_json
);

/// Periods of the TopoSort variants for a model whose destinations a routing LP picks
/// afterwards. The variants see each block at its best destination: `problem` (the mining
/// rows) gains the destination and metal rows as rows that do not limit extraction. A
/// stockpile row has no block at a best destination and is left to the routing LP, as are
/// the lower limits and the blending rows.
fn variant_periods(
    m: &Model,
    caps: &[CapacityLimit],
    attributes: &BTreeMap<String, Vec<f64>>,
    econ: &BlockEconomics,
    problem: &Problem,
    y: &[f64],
    variants: &[TopoSortVariant],
) -> Result<Vec<Vec<i32>>> {
    if variants.is_empty() {
        return Ok(Vec::new());
    }
    let non_pile: Vec<CapacityLimit> = caps
        .iter()
        .zip(&m.caps)
        .filter(|(_, c)| !matches!(c.kind, CapKind::Pile(_)))
        .map(|(c, _)| c.clone())
        .collect();
    let mut rows = capacity_rows(&non_pile, &m.dests, econ, &m.tonnes, attributes, m.tt)?;
    for row in &mut rows {
        row.lower.fill(0.0);
    }
    let extraction = m
        .caps
        .iter()
        .filter(|c| !matches!(c.kind, CapKind::Pile(_)))
        .map(|c| matches!(c.kind, CapKind::Total))
        .collect();
    let routed = Problem {
        rows,
        extraction,
        ..problem.clone()
    };
    Ok(variant_schedules(&routed, y, variants, true))
}

/// Routes blocks across destinations and grade-binned stockpiles under capacity and
/// head-grade blending limits.
///
/// Without fixed periods, the joint LP over cumulative extraction and routing (conservative
/// edges) supplies extraction fractions for TopoSort rounding at every threshold and for any
/// restricted MILP. When stockpiles are present, `lp_upper_bound` solves the mass-conserving
/// bin relaxation (`Edges::MassConserving`: exact attribute mass balance per bin with
/// `[bin.lower, bin.upper]` grade bounds) so it globally bounds `v_bin`,
/// `v_true_of_binned_plan`, and `v_mix` without creating metal out of thin air. Upper mining
/// limits are repaired, and the best fixed-extraction routing LP wins.
/// The TopoSort variants of `settings.engine` add their periods to those candidates
/// (`variant_periods`), and the same routing LP is their Optimised-Destinations pass.
/// When no threshold meets the mining limits, the block scheduler of `minescheduling-core`
/// supplies periods too. With `settings.restricted_milp` the periods of that model
/// (`restricted::solve_restricted`) join the candidates, and win a tie.
pub fn schedule_openpit_stockpiles_blending(
    mut blocks: BlockInput,
    arcs: Vec<(u32, u32)>,
    horizon: &Horizon,
    dests: &[DestinationRule],
    specs: &[StockpileSpec],
    caps: &[CapacityLimit],
    blending: &[BlendingConstraint],
    settings: &StockpileSettings,
) -> Result<StockpileSchedule> {
    let n = blocks.tonnes.len();
    check_len(blocks.coords.len(), n, "coords")?;
    let variants = &settings.engine.toposort_variants;
    if (settings.alpha_points.is_empty() && variants.is_empty())
        || settings
            .alpha_points
            .iter()
            .any(|a| !(*a > 0.0 && *a < 1.0))
    {
        return Err(invalid(
            "alpha_points must be values in (0, 1), and non-empty without toposort_variants",
        ));
    }
    settings.slp.validate()?;
    if settings.restricted_milp.is_some() && settings.period.is_some() {
        return Err(invalid(
            "restricted_milp schedules the periods; pass it without period",
        ));
    }
    let graph = PrecedenceGraph::from_arcs(n as u32, arcs.clone())?;
    let m = prepare_model(&mut blocks, horizon, dests, specs, caps, blending)?;
    let tt = m.tt;

    let econ = evaluate_blocks(dests, &blocks.tonnes, &blocks.attributes)?;
    let mining_rows: Vec<SideRow> = caps
        .iter()
        .zip(&m.caps)
        .filter(|(_, c)| matches!(c.kind, CapKind::Total))
        .map(|(c, mc)| SideRow {
            name: c.name.clone(),
            q: m.tonnes.clone(),
            upper: mc.upper.clone(),
            lower: mc.lower.clone(),
        })
        .collect();
    let problem = Problem::new(
        graph,
        econ.value.clone(),
        m.df.clone(),
        mining_rows,
        vec![0; n],
        bench_ranks(&blocks.coords),
    )?;

    // Periods, with the threshold or the variant they come from.
    let (mut candidates, lp_upper_bound): (Vec<(Vec<i32>, Option<f64>, Option<usize>)>, f64);
    let mut milp_status = None;
    let mut milp_period = None;
    match &settings.period {
        Some(period) => {
            if period.len() != n || period.iter().any(|&p| p < -1 || p >= tt as i32) {
                return Err(invalid(format!(
                    "period needs {n} values in [-1, {tt}); got {} values",
                    period.len()
                )));
            }
            if !problem.precedence_feasible(period) {
                return Err(invalid("the fixed periods break the precedence arcs"));
            }
            if let Some((r, t, amount)) = problem.worst_violation(&problem.usage(period)) {
                return Err(SchedulingError::InfeasibleSchedule {
                    period: t,
                    row: problem.rows[r].name.clone(),
                    violation: amount,
                });
            }
            candidates = vec![(period.clone(), None, None)];
            lp_upper_bound = f64::NAN;
        }
        None => {
            let ext = Extraction::Free(&arcs);
            lp_budget(&m, &ext, settings.engine.max_memory_bytes)?;
            let (lp, vars) = build_lp(&m, &ext, Edges::Conservative, None)?;
            let (x, obj_cons) = solve_lp(&lp)?;
            lp_upper_bound = if m.piles.is_empty() || m.mix_attrs.is_empty() {
                obj_cons
            } else {
                let (lp_mc, _) = build_lp(&m, &ext, Edges::MassConserving, None)?;
                solve_lp(&lp_mc)?.1.max(obj_cons)
            };
            let mut y: Vec<f64> = vars.y.iter().map(|&c| x[c]).collect();
            clean_fractions(&problem, &mut y);
            if let Some(mode) = settings.restricted_milp {
                let out = solve_restricted_owned(
                    &m,
                    lp,
                    &vars,
                    &x,
                    &y,
                    &econ,
                    mode,
                    settings.milp_node_limit,
                    settings.engine.seed,
                    settings.engine.max_memory_bytes,
                )?;
                milp_status = Some(out.status.as_str().to_string());
                milp_period = out.period;
            }
            let tbar = expected_extraction_time(&y, tt);
            let reverse = reverse_topological(&problem, &tbar);
            candidates = Vec::new();
            for &alpha in &settings.alpha_points {
                let mut period = threshold_round(&problem, &y, alpha);
                repair_upper(&problem, &mut period, &reverse);
                if problem.violation(&problem.usage(&period)) > 0.0 {
                    continue;
                }
                if !candidates.iter().any(|c| c.0 == period) {
                    candidates.push((period, Some(alpha), None));
                }
            }
            // The variants never replace the fallback of thresholds that all fail, so the
            // candidates with variants hold the candidates without them.
            let fallback = candidates.is_empty() && !settings.alpha_points.is_empty();
            let periods =
                variant_periods(&m, caps, &blocks.attributes, &econ, &problem, &y, variants)?;
            for (k, period) in periods.into_iter().enumerate() {
                if problem.violation(&problem.usage(&period)) == 0.0
                    && !candidates.iter().any(|c| c.0 == period)
                {
                    candidates.push((period, None, Some(k)));
                }
            }
            if fallback || candidates.is_empty() {
                match schedule_units(&problem, &settings.engine) {
                    Ok(unit) => candidates.insert(0, (unit.period, None, None)),
                    Err(e) if candidates.is_empty() && milp_period.is_none() => return Err(e),
                    Err(_) => {}
                }
            }
            // First, so the restricted MILP wins a tie, and once.
            if let Some(period) = &milp_period {
                candidates.retain(|c| &c.0 != period);
                candidates.insert(0, (period.clone(), None, None));
            }
        }
    }

    if !candidates.is_empty() {
        lp_budget(
            &m,
            &Extraction::Fixed(&candidates[0].0),
            settings.engine.max_memory_bytes,
        )?;
    }
    let per_cand_bytes = lp_estimate_bytes(&m, &Extraction::Fixed(&[])).max(1);
    let max_threads = rayon::current_num_threads().max(1);
    let max_conc = match settings.engine.max_memory_bytes {
        Some(budget) => (budget / per_cand_bytes).clamp(1, max_threads as u64) as usize,
        None => max_threads,
    };

    type CandEval = Result<(Plan, Evaluation, Option<f64>, Option<usize>, Option<Basis>)>;
    let eval_cand =
        |(period, alpha, variant): &(Vec<i32>, Option<f64>, Option<usize>)| -> CandEval {
            let ext = Extraction::Fixed(period);
            let (lp, vars) = build_lp(&m, &ext, Edges::Conservative, None)?;
            let (x, _, basis) = solve_lp_with_basis(&lp)?;
            let (plan, ev) = plan_and_evaluate(&m, period, &vars, &x);
            Ok((plan, ev, *alpha, *variant, basis))
        };

    let mut best: Option<(Plan, Evaluation, Option<f64>, Option<usize>, Option<Basis>)> = None;
    let mut last_err = None;
    let improves = |cand: f64, cur: f64| cand > cur + 1e-9 * cur.abs().max(1.0);
    if candidates.len() > 1 && max_conc > 1 {
        for chunk in candidates.chunks(max_conc) {
            let results: Vec<CandEval> = chunk.par_iter().map(eval_cand).collect();
            for res in results {
                match res {
                    Ok((plan, ev, alpha, variant, basis)) => {
                        if best.as_ref().is_none_or(|b| improves(ev.v_bin, b.1.v_bin)) {
                            best = Some((plan, ev, alpha, variant, basis));
                        }
                    }
                    Err(e @ SchedulingError::InfeasibleSchedule { .. }) => last_err = Some(e),
                    Err(e) => return Err(e),
                }
            }
        }
    } else {
        for cand in &candidates {
            match eval_cand(cand) {
                Ok((plan, ev, alpha, variant, basis)) => {
                    if best.as_ref().is_none_or(|b| improves(ev.v_bin, b.1.v_bin)) {
                        best = Some((plan, ev, alpha, variant, basis));
                    }
                }
                Err(e @ SchedulingError::InfeasibleSchedule { .. }) => last_err = Some(e),
                Err(e) => return Err(e),
            }
        }
    }
    let Some((plan0, ev0, alpha, variant, plan0_basis)) = best else {
        return Err(last_err.expect("at least one candidate ran"));
    };
    let milp = settings
        .restricted_milp
        .filter(|_| milp_period.as_ref() == Some(&plan0.period));
    let method = match (&settings.period, alpha, variant) {
        (Some(_), ..) => "fixed",
        _ if milp.is_some() => milp.expect("checked").method(),
        (None, _, Some(_)) => "toposort_variant",
        (None, Some(_), None) => "lp_toposort",
        (None, None, None) => "dbs_fallback",
    };
    let (lp, _) = build_lp(
        &m,
        &Extraction::Fixed(&plan0.period),
        Edges::Optimistic,
        None,
    )?;
    let v_mix_upper_bound = solve_lp_warm(&lp, plan0_basis.as_ref())?.1;

    let (plan, ev, v_mix, iters, accepted) = if settings.run_mixing_pass {
        let (p, e, it, acc) = mixing_pass(&m, &plan0, &ev0, &settings.slp)?;
        let v = e.v_true;
        (p, e, Some(v), it, acc)
    } else {
        (plan0, ev0.clone(), None, 0, 0)
    };

    let (nk, jj, nq) = (m.piles.len(), m.jmax, m.attrs.len());
    let (mut bin_lower, mut bin_upper) =
        (vec![f64::NAN; nk * jj * nq], vec![f64::NAN; nk * jj * nq]);
    let mut bin_of_all = Vec::with_capacity(nk * n);
    for (k, pile) in m.piles.iter().enumerate() {
        bin_of_all.extend_from_slice(&pile.bin_of);
        for (j, bin) in pile.bins.iter().enumerate() {
            let off = (k * jj + j) * nq;
            bin_lower[off..off + nq].copy_from_slice(&bin.lower);
            bin_upper[off..off + nq].copy_from_slice(&bin.upper);
        }
    }
    let out = StockpileSchedule {
        tonnes: m.tonnes,
        attributes: blocks.attributes,
        horizon: horizon.clone(),
        destinations: dests.to_vec(),
        stockpiles: specs.to_vec(),
        capacities: caps.to_vec(),
        blending: blending.to_vec(),
        period: plan.period,
        routing: plan.route,
        bin_of: bin_of_all,
        bin_edges: m.piles.into_iter().map(|p| p.edges).collect(),
        max_bins: jj,
        bin_lower,
        bin_upper,
        bin_inflow_tonnes: ev.inflow,
        bin_reclaim_tonnes: plan.reclaim,
        bin_closing_tonnes: ev.closing,
        mixed_grade: ev.grade,
        cash_flow: ev.cash_true,
        v_bin: ev0.v_bin,
        v_true_of_binned_plan: ev0.v_true,
        delta_v_bound: ev0.delta_v,
        v_mix,
        v_mix_upper_bound,
        lp_upper_bound,
        method: method.into(),
        toposort_threshold: alpha,
        toposort_variant: variant,
        milp_status,
        slp_iterations: iters,
        slp_accepted: accepted,
    };
    out.verify_balance()?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EdgeMethod;
    use minescheduling_core::DestinationKind;

    /// Eight 250 t ore blocks in period 0 for a 1000 t/period mill, one bin: with upper edges
    /// every reclaimed tonne is worth the top grade 1.9, so the relaxation sends only the
    /// 1.9 block direct (saving its reclaim cost), stockpiles the other seven, and reclaims
    /// 750 t in period 0 and 1000 t in period 1.
    #[test]
    fn optimistic_lp_reaches_the_hand_optimum() {
        let g = [1.9, 1.6, 1.4, 1.2, 1.0, 0.9, 0.8, 0.7, 0.0, 0.0, 0.0, 0.0];
        let n = g.len();
        let mut blocks = BlockInput {
            coords: (0..n).map(|i| [i as f64 * 10.0, 0.0, 0.0]).collect(),
            tonnes: vec![250.0; n],
            attributes: BTreeMap::from([("cu".to_string(), g.to_vec())]),
        };
        let horizon = Horizon::new(vec![1.0, 1.0], 0.1, None, None).unwrap();
        let dests = vec![
            DestinationRule::new(
                "mill".into(),
                DestinationKind::Mill,
                Some("cu".into()),
                0.88,
                60.0,
                12.0,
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
        ];
        let spec = StockpileSpec {
            name: "lg".into(),
            binning_attribute: "cu".into(),
            num_bins: 1,
            bin_edges: None,
            edge_method: EdgeMethod::Dp,
            min_grade: Some(0.3),
            max_grade: None,
            max_capacity_tonnes: None,
            holding_cost_per_t: 0.0,
            reclaim_destinations: vec!["mill".into()],
            reclaim_cost_per_t: 0.6,
        };
        let caps = vec![
            CapacityLimit::new(
                "milling".into(),
                "destination_tonnes:mill".into(),
                vec![Some(1000.0); 2],
                None,
            )
            .unwrap(),
        ];
        let m = prepare_model(&mut blocks, &horizon, &dests, &[spec], &caps, &[]).unwrap();
        let period = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1];
        let (lp, vars) =
            build_lp(&m, &Extraction::Fixed(&period), Edges::Optimistic, None).unwrap();
        let (x, obj) = solve_lp(&lp).unwrap();
        let df = &m.df;
        let top = 1.9 * 0.88 * 60.0 - 12.0;
        let hand = df[0] * (250.0 * (top - 2.0) - 1750.0 * 2.0 + 750.0 * (top - 0.6))
            + df[1] * (1000.0 * (top - 0.6) - 1000.0 * 2.0);
        let r: Vec<f64> = vars.r.iter().map(|c| c.map_or(0.0, |c| x[c])).collect();
        let w: Vec<Vec<(usize, usize, f64)>> = vars
            .w
            .iter()
            .map(|cols| cols.iter().map(|&(s, t, c)| (s, t, x[c])).collect())
            .collect();
        assert!(
            (obj - hand).abs() <= 1e-9 * hand.abs(),
            "obj {obj} != hand {hand}; r {r:?}; w {w:?}"
        );
    }

    #[test]
    fn lp_upper_bound_bounds_true_and_mixed_values_globally() {
        // Probe 2B: 3 blocks with 1-bin stockpile where true mixed grade exceeds conservative bin lower edge.
        let blocks = BlockInput {
            coords: vec![[0.0, 0.0, 0.0], [0.0, 0.0, 10.0], [10.0, 0.0, 10.0]],
            tonnes: vec![1000.0, 1000.0, 1000.0],
            attributes: BTreeMap::from([("cu".to_string(), vec![2.0, 1.5, 0.45])]),
        };
        let arcs = vec![(0, 1)];
        let horizon = Horizon::new(vec![1.0, 1.0], 0.1, None, None).unwrap();
        let dests = vec![
            DestinationRule::new(
                "mill".into(),
                DestinationKind::Mill,
                Some("cu".into()),
                0.88,
                60.0,
                12.0,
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
        ];
        let spec = StockpileSpec {
            name: "lg".into(),
            binning_attribute: "cu".into(),
            num_bins: 1,
            bin_edges: None,
            edge_method: EdgeMethod::Dp,
            min_grade: Some(0.4),
            max_grade: None,
            max_capacity_tonnes: None,
            holding_cost_per_t: 0.0,
            reclaim_destinations: vec!["mill".into()],
            reclaim_cost_per_t: 0.6,
        };
        let caps = vec![
            CapacityLimit::new(
                "mining".into(),
                "total_tonnes".into(),
                vec![Some(2000.0), Some(0.0)],
                None,
            )
            .unwrap(),
            CapacityLimit::new(
                "milling".into(),
                "destination_tonnes:mill".into(),
                vec![Some(1000.0), Some(1000.0)],
                None,
            )
            .unwrap(),
        ];
        let res = schedule_openpit_stockpiles_blending(
            blocks,
            arcs,
            &horizon,
            &dests,
            &[spec],
            &caps,
            &[],
            &StockpileSettings {
                period: None,
                alpha_points: (1..10).map(|k| k as f64 / 10.0).collect(),
                run_mixing_pass: true,
                slp: SlpSettings::default(),
                engine: UnitSettings::default(),
                restricted_milp: None,
                milp_node_limit: None,
            },
        )
        .unwrap();
        let v_mix = res.v_mix.unwrap();
        let tol = 1e-7 * res.lp_upper_bound.abs().max(1.0);
        assert!(res.v_bin <= res.v_true_of_binned_plan + tol);
        assert!(res.v_true_of_binned_plan <= v_mix + tol);
        assert!(v_mix <= res.v_mix_upper_bound + tol);
        assert!(
            res.v_true_of_binned_plan <= res.lp_upper_bound + tol,
            "v_true {} > lp_upper_bound {}",
            res.v_true_of_binned_plan,
            res.lp_upper_bound
        );
        assert!(
            v_mix <= res.lp_upper_bound + tol,
            "v_mix {} > lp_upper_bound {}",
            v_mix,
            res.lp_upper_bound
        );
        // Mass-conserving global LP relaxation is exact on Probe 2B (no fake metal alchemy).
        assert!(
            res.lp_upper_bound <= res.v_mix_upper_bound + tol,
            "mass-conserving lp_upper_bound {} > loose optimistic v_mix_upper_bound {}",
            res.lp_upper_bound,
            res.v_mix_upper_bound
        );
    }
}
