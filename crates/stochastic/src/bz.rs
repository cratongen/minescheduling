//! Streamed Bienstock-Zuckerberg decomposition of the two-stage LP relaxation.
//!
//! The LP is the extensive form over the cumulative first-stage fractions `y_{i,t}`
//! (`x_{i,t} = y_{i,t} - y_{i,t-1}`) on the time-expanded closure polytope, with explicit
//! second-stage columns per period and scenario: surplus `d+` and shortfall `d-` of each
//! target row, and the Rockafellar-Uryasev `eta_t` and `u_{t,s}` of the period CVaR:
//!
//! ```text
//! max (1 - lambda) sum_{t,s} p_s CF_{t,s} + lambda sum_t (eta_t - (1/alpha) sum_s p_s u_{t,s})
//! CF_{t,s} = delta_t sum_i v_{i,s} x_{i,t} - gamma_t sum_r (c+_r d+_{r,t,s} + c-_r d-_{r,t,s})
//! sum_i (a - G^U_t b)_{r,i,s} x_{i,t} - d+_{r,t,s} <= U_{r,t}
//! -sum_i (a - G^L_t b)_{r,i,s} x_{i,t} - d-_{r,t,s} <= -L_{r,t}
//! eta_t - CF_{t,s} - u_{t,s} <= 0,      eta_t - (1/alpha) sum_s p_s u_{t,s} >= floor_t
//! ```
//!
//! Each iteration streams the realizations twice (or reads directly from an optional
//! budget-respecting [`CompactCache`]): once to aggregate the coefficients of the cells of
//! the current partition (every cell lies in one period) for the restricted master, and once
//! to price the side-row duals into node weights for the maximum-weight closure via an
//! algebraically factored BLAS-3 DGEMM product `G = X * W_mat^T`.

use std::collections::HashMap;
use std::time::Instant;

use mineplanning_solver::stats::{self, Counter};
use mineplanning_solver::{
    Basis, LpModel, LpStatus, PseudoflowWorkspace, Sense, SimplexSolver, VarStatus,
};
use minescheduling_core::bz::{
    BzSettings, TimeExpandedGraph, cell_pairs, consolidate, run_pricing, split_cells,
};
use minescheduling_core::memory::ensure_budget;
use minescheduling_core::{Result, SchedulingError, probe};
use rayon::prelude::*;

use crate::model::{ChunkMode, CompactCache, Model, NONE, resize_par_fast};
use crate::stockpile::{
    PileCols, PileRows, Relaxation, link_entries, pile_columns, pile_lagrangian, pile_rows,
};
use crate::store::{ChunkedRealizationSource, RealizationChunkView, stream};

pub(crate) struct BzOut {
    pub y_lp: Vec<f64>,
    pub upper_bound: f64,
    pub master_lower_bound: f64,
    pub iterations: usize,
    pub cells: usize,
    pub converged: bool,
}

/// Box of `eta_t`: below every reachable cash flow of period `t` and above it.
pub(crate) struct EtaBox {
    pub lo: Vec<f64>,
    pub hi: Vec<f64>,
}

pub(crate) struct RowIndex {
    pub up: Vec<usize>,
    pub lo: Vec<usize>,
    pub cv: Vec<usize>,
    pub fl: Vec<usize>,
}

impl RowIndex {
    fn build(m: &Model, mut push: impl FnMut(f64, f64) -> Result<usize>) -> Result<Self> {
        let (tt, s) = (m.tt, m.s);
        let mut idx = Self {
            up: vec![NONE; m.nr * tt * s],
            lo: vec![NONE; m.nr * tt * s],
            cv: vec![NONE; tt * s],
            fl: vec![NONE; tt],
        };
        for r in 0..m.nr {
            for t in 0..tt {
                let q = r * tt + t;
                for sc in 0..s {
                    if m.has_up[q] {
                        idx.up[q * s + sc] = push(f64::NEG_INFINITY, m.uc[q])?;
                    }
                    if m.has_lo[q] {
                        idx.lo[q * s + sc] = push(f64::NEG_INFINITY, -m.lc[q])?;
                    }
                }
            }
        }
        if m.cvar_rows {
            for t in 0..tt {
                for sc in 0..s {
                    idx.cv[t * s + sc] = push(f64::NEG_INFINITY, 0.0)?;
                }
                if let Some(fl) = m.floor[t] {
                    idx.fl[t] = push(fl, f64::INFINITY)?;
                }
            }
        }
        Ok(idx)
    }

    /// Computes side-row indices starting at `offset` and returns `(idx, num_side_rows)`.
    pub fn layout(m: &Model, offset: usize) -> (Self, usize) {
        let mut next = offset;
        let idx = Self::build(m, |_, _| {
            let r = next;
            next += 1;
            Ok(r)
        })
        .expect("infallible");
        (idx, next - offset)
    }

    /// Adds every side row to `lp`, with `entries[k]` when given or empty rows otherwise.
    pub fn add_to_lp(
        m: &Model,
        lp: &mut LpModel,
        entries: Option<&[Vec<(usize, f64)>]>,
    ) -> Result<Self> {
        let mut k = 0;
        Self::build(m, |lb, ub| {
            let row = lp.add_row(lb, ub, entries.map_or(&[], |e| &e[k]))?;
            k += 1;
            Ok(row)
        })
    }
}

struct Master {
    alpha: Vec<f64>,
    /// Stockpile rows and columns, with stockpiles.
    piles: Option<(PileRows, PileCols)>,
    objective: f64,
    duals: Vec<f64>,
    basis: Option<Basis>,
    ncols: usize,
    nrows: usize,
    /// False when the elastic CVaR floor slack is in use, so the objective bounds nothing.
    feasible: bool,
}

struct WarmInfo {
    basis: Basis,
    alpha: Vec<f64>,
    pairs: Vec<(u32, u32)>,
    ncells: usize,
    ncols: usize,
    nrows: usize,
    parent_of: Vec<usize>,
}

/// Objective cost per unit of CVaR floor slack in the master.
const FLOOR_SLACK_COST: f64 = 1e4;

/// Entries of a first-stage column (a cell, or one `y_{i,t}`) of period `tk` whose summed
/// coefficients are `v[s]`, `a[r * S + s]`, and compact `b[g * S + s]`.
pub(crate) fn first_stage_entries(
    m: &Model,
    idx: &RowIndex,
    tk: usize,
    v: &[f64],
    a: &[f64],
    b: &[f64],
    out: &mut Vec<(usize, f64)>,
) -> f64 {
    let (tt, s) = (m.tt, m.s);
    let mut obj = 0.0;
    for (o, sign) in [(0, 1.0), (1, -1.0), (2, 0.0)] {
        let t2 = tk + o;
        if t2 >= tt {
            continue;
        }
        for r in 0..m.nr {
            let w = if m.smooth[r] {
                [1.0, -2.0, 1.0][o]
            } else {
                sign
            };
            if w == 0.0 {
                continue;
            }
            let q = r * tt + t2;
            let has_up = m.has_up[q];
            let has_lo = m.has_lo[q];
            if !has_up && !has_lo {
                continue;
            }
            let gs = m.grade_slot[r];
            if gs == NONE {
                let a_row = &a[r * s..(r + 1) * s];
                for sc in 0..s {
                    let av = a_row[sc];
                    if av == 0.0 {
                        continue;
                    }
                    if has_up {
                        out.push((idx.up[q * s + sc], w * av));
                    }
                    if has_lo {
                        out.push((idx.lo[q * s + sc], -w * av));
                    }
                }
            } else {
                let a_row = &a[r * s..(r + 1) * s];
                let b_row = &b[gs * s..(gs + 1) * s];
                let gu = m.gu[q];
                let gl = m.gl[q];
                for sc in 0..s {
                    let (av, bv) = (a_row[sc], b_row[sc]);
                    if av == 0.0 && bv == 0.0 {
                        continue;
                    }
                    if has_up {
                        out.push((idx.up[q * s + sc], w * (av - gu * bv)));
                    }
                    if has_lo {
                        out.push((idx.lo[q * s + sc], -w * (av - gl * bv)));
                    }
                }
            }
        }
        if sign == 0.0 {
            continue;
        }
        let scale_obj = sign * (1.0 - m.lambda) * m.df[t2];
        let scale_cv = -sign * m.df[t2];
        for sc in 0..s {
            let vs = v[sc];
            if vs == 0.0 {
                continue;
            }
            obj += scale_obj * m.probs[sc] * vs;
            if m.cvar_rows {
                out.push((idx.cv[t2 * s + sc], scale_cv * vs));
            }
        }
    }
    obj
}

/// Adds the second-stage columns: deviations, then `eta_t` and `u_{t,s}`.
pub(crate) fn second_stage_columns(
    m: &Model,
    lp: &mut LpModel,
    idx: &RowIndex,
    eta: &EtaBox,
) -> Result<()> {
    let (tt, s) = (m.tt, m.s);
    for r in 0..m.nr {
        for t in 0..tt {
            let q = r * tt + t;
            let has_up = m.has_up[q];
            let has_lo = m.has_lo[q];
            if !has_up && !has_lo {
                continue;
            }
            let rf_t = m.rf[t];
            let cp = m.c_plus[r];
            let cm = m.c_minus[r];
            for sc in 0..s {
                if has_up {
                    let mut e = [(idx.up[q * s + sc], -1.0), (0, 0.0)];
                    let len = if m.cvar_rows && cp != 0.0 {
                        e[1] = (idx.cv[t * s + sc], rf_t * cp);
                        2
                    } else {
                        1
                    };
                    let obj = -(1.0 - m.lambda) * m.probs[sc] * rf_t * cp;
                    lp.add_col_with(obj, 0.0, f64::INFINITY, &e[..len])?;
                }
                if has_lo {
                    let mut e = [(idx.lo[q * s + sc], -1.0), (0, 0.0)];
                    let len = if m.cvar_rows && cm != 0.0 {
                        e[1] = (idx.cv[t * s + sc], rf_t * cm);
                        2
                    } else {
                        1
                    };
                    let obj = -(1.0 - m.lambda) * m.probs[sc] * rf_t * cm;
                    lp.add_col_with(obj, 0.0, f64::INFINITY, &e[..len])?;
                }
            }
        }
    }
    if m.cvar_rows {
        let mut eta_e = Vec::with_capacity(s + 1);
        for t in 0..tt {
            eta_e.clear();
            for sc in 0..s {
                eta_e.push((idx.cv[t * s + sc], 1.0));
            }
            if idx.fl[t] != NONE {
                eta_e.push((idx.fl[t], 1.0));
            }
            lp.add_col_with(m.lambda, eta.lo[t], eta.hi[t], &eta_e)?;
            let fl_row = idx.fl[t];
            for sc in 0..s {
                let mut e = [(idx.cv[t * s + sc], -1.0), (0, 0.0)];
                let len = if fl_row != NONE {
                    e[1] = (fl_row, -m.probs[sc] / m.alpha);
                    2
                } else {
                    1
                };
                lp.add_col_with(
                    -m.lambda * m.probs[sc] / m.alpha,
                    0.0,
                    f64::INFINITY,
                    &e[..len],
                )?;
            }
        }
    }
    Ok(())
}

/// Length of a cell's compact coefficient sums: `[v | a | b_grade]` (`M`), then with
/// stockpiles the member tonnes of each bin at `kj S + s`.
#[inline(always)]
fn cell_stride(m: &Model, piles: bool) -> usize {
    m.layout().m()
        + if piles {
            m.piles.len() * m.jmax * m.s
        } else {
            0
        }
}

/// Builds CSR `cell -> ascending unit indices` from `te` and `cell` in O(N * T).
/// Iterating `i in 0..n` guarantees every cell's slice is in exact ascending `0..N` order,
/// matching `aggregate_chunk_streaming` to 0 ULP regardless of `te.gid` topological ordering.
fn build_cell_units_csr(
    te: &TimeExpandedGraph,
    cell: &[u32],
    ncells: usize,
) -> (Vec<usize>, Vec<u32>) {
    let (n, tt) = (te.num_blocks, te.num_periods);
    let mut start = vec![0usize; ncells + 1];
    for &c in cell {
        start[c as usize + 1] += 1;
    }
    for c in 0..ncells {
        start[c + 1] += start[c];
    }
    let mut at = start.clone();
    let mut units = vec![0u32; cell.len()];
    for i in 0..n {
        let base = i * tt;
        for t in 0..tt {
            let node = te.node_of[base + t];
            if node != u32::MAX {
                let c = cell[node as usize] as usize;
                units[at[c]] = i as u32;
                at[c] += 1;
            }
        }
    }
    (start, units)
}

/// Aggregates all cells directly from [`CompactCache`], parallelizing across cells (and
/// across feature chunks within a cell when `ncells` is small), preserving exact ascending
/// `0..N` summation order for 0-ULP determinism.
fn aggregate_from_cache(
    m: &Model,
    te: &TimeExpandedGraph,
    cell: &[u32],
    ncells: usize,
    cache: &CompactCache,
    with_piles: bool,
    sums: &mut [f64],
) {
    let (start, cell_units) = build_cell_units_csr(te, cell, ncells);
    let m_dim = cache.m_stride;
    let s = m.s;
    let stride = cell_stride(m, with_piles);
    let data = &cache.data;
    let ton = &cache.ton;
    let bins = &cache.bins;
    let split_inner = ncells < rayon::current_num_threads() && m_dim >= 64;

    sums.par_chunks_exact_mut(stride)
        .enumerate()
        .for_each(|(c, cell_sums)| {
            let us = &cell_units[start[c]..start[c + 1]];
            if us.is_empty() {
                return;
            }
            if split_inner && us.len() >= 256 {
                cell_sums[..m_dim]
                    .par_chunks_mut(64)
                    .enumerate()
                    .for_each(|(blk, dst)| {
                        let off = blk * 64;
                        let len = dst.len();
                        for &u in us {
                            let src =
                                &data[u as usize * m_dim + off..u as usize * m_dim + off + len];
                            for (x, &y) in dst.iter_mut().zip(src) {
                                *x += y;
                            }
                        }
                    });
            } else {
                let dst = &mut cell_sums[..m_dim];
                for &u in us {
                    let src = &data[u as usize * m_dim..(u as usize + 1) * m_dim];
                    for (x, &y) in dst.iter_mut().zip(src) {
                        *x += y;
                    }
                }
            }
            if with_piles {
                let ce = &mut cell_sums[m_dim..];
                for &u in us {
                    let u = u as usize;
                    let b_row = &bins[u * s..(u + 1) * s];
                    let t_row = &ton[u * s..(u + 1) * s];
                    for (sc, &kj) in b_row.iter().enumerate() {
                        if kj != u32::MAX {
                            ce[kj as usize * s + sc] += t_row[sc];
                        }
                    }
                }
            }
        });
}

/// Streaming fallback: adds one chunk of coefficient records into `sums`, parallelizing
/// across all cells while keeping exact ascending `0..N` unit summation order per cell.
fn aggregate_chunk_streaming(
    m: &Model,
    te: &TimeExpandedGraph,
    cell: &[u32],
    ncells: usize,
    first_unit: usize,
    num_units: usize,
    coef: &[f64],
    bins: &[u32],
    sums: &mut [f64],
    chunk_start: &mut Vec<usize>,
    chunk_units: &mut Vec<u32>,
) {
    let (tt, s) = (m.tt, m.s);
    let lay = m.layout();
    let k = lay.k();
    let m_dim = lay.m();
    let with_piles = !bins.is_empty();
    let stride = cell_stride(m, with_piles);

    // Build chunk-local CSR `cell -> ascending local unit indices`.
    chunk_start.clear();
    chunk_start.resize(ncells + 1, 0);
    let mut total = 0usize;
    for u in 0..num_units {
        let base = (first_unit + u) * tt;
        for t in 0..tt {
            let node = te.node_of[base + t];
            if node != u32::MAX {
                chunk_start[cell[node as usize] as usize + 1] += 1;
                total += 1;
            }
        }
    }
    for c in 0..ncells {
        chunk_start[c + 1] += chunk_start[c];
    }
    chunk_units.clear();
    chunk_units.resize(total, 0);
    let mut at = chunk_start.clone();
    for u in 0..num_units {
        let base = (first_unit + u) * tt;
        for t in 0..tt {
            let node = te.node_of[base + t];
            if node != u32::MAX {
                let c = cell[node as usize] as usize;
                chunk_units[at[c]] = u as u32;
                at[c] += 1;
            }
        }
    }

    let c_start = chunk_start.as_slice();
    let c_units = chunk_units.as_slice();
    sums.par_chunks_exact_mut(stride)
        .enumerate()
        .for_each(|(c, cell_sums)| {
            let us = &c_units[c_start[c]..c_start[c + 1]];
            if us.is_empty() {
                return;
            }
            let (dst, ce) = cell_sums.split_at_mut(m_dim);
            for &u in us {
                let rec = &coef[u as usize * k..];
                for (x, &y) in dst.iter_mut().zip(&rec[..m_dim]) {
                    *x += y;
                }
                if with_piles {
                    let u = u as usize;
                    for (sc, &kj) in bins[u * s..(u + 1) * s].iter().enumerate() {
                        if kj != u32::MAX {
                            ce[kj as usize * s + sc] += rec[lay.ton() + sc];
                        }
                    }
                }
            }
        });
}

/// Builds a warm-start basis for the split master LP when `basic_count == new_nrows`.
fn build_warm_basis(
    warm: &WarmInfo,
    ncells: usize,
    pairs: &[(u32, u32)],
    new_ncols: usize,
    new_nrows: usize,
) -> Option<Basis> {
    let trailing_cols = warm.ncols.checked_sub(warm.ncells)?;
    let trailing_rows = warm.nrows.checked_sub(warm.pairs.len())?;
    if ncells + trailing_cols != new_ncols || pairs.len() + trailing_rows != new_nrows {
        return None;
    }
    if ncells < warm.ncells || warm.parent_of.len() != ncells - warm.ncells {
        return None;
    }
    let mut status = Vec::with_capacity(new_ncols + new_nrows);
    // 1. Existing cell columns keep their previous status.
    status.extend_from_slice(&warm.basis.status[..warm.ncells]);
    // 2. Newly split cell columns start non-basic at the bound of their parent's alpha.
    for &p in &warm.parent_of {
        status.push(if warm.alpha[p] >= 0.5 {
            VarStatus::AtUpper
        } else {
            VarStatus::AtLower
        });
    }
    // 3. Fixed second-stage, stockpile, and slack columns keep their previous status.
    status.extend_from_slice(&warm.basis.status[warm.ncells..warm.ncols]);
    // 4. Precedence pair rows: two-pointer merge of sorted `(u32, u32)` slices.
    let mut j = 0usize;
    let old_pairs = &warm.pairs;
    for &pair in pairs {
        while j < old_pairs.len() && old_pairs[j] < pair {
            j += 1;
        }
        if j < old_pairs.len() && old_pairs[j] == pair {
            status.push(warm.basis.status[warm.ncols + j]);
            j += 1;
        } else {
            status.push(VarStatus::Basic);
        }
    }
    // 5. Fixed side rows and stockpile rows keep their previous logical status.
    status.extend_from_slice(
        &warm.basis.status[warm.ncols + old_pairs.len()..warm.ncols + warm.nrows],
    );
    if status.len() != new_ncols + new_nrows {
        return None;
    }
    let basic_count = status.iter().filter(|&&st| st == VarStatus::Basic).count();
    if basic_count != new_nrows {
        return None;
    }
    Some(Basis { status })
}

fn solve_master(
    m: &Model,
    pairs: &[(u32, u32)],
    cell_t: &[usize],
    sums: &[f64],
    eta: &EtaBox,
    piles: Option<&Relaxation>,
    warm: Option<&WarmInfo>,
) -> Result<(Master, RowIndex)> {
    let (s, rs, gs) = (m.s, m.nr * m.s, m.ng * m.s);
    let ncells = cell_t.len();
    let mut lp = LpModel::new(Sense::Maximize);
    for _ in pairs {
        lp.add_row(f64::NEG_INFINITY, 0.0, &[])?;
    }
    let idx = RowIndex::add_to_lp(m, &mut lp, None)?;
    let prows = match piles {
        Some(rel) => Some(pile_rows(m, rel, &mut lp, None)?),
        None => None,
    };
    let stride = cell_stride(m, piles.is_some());
    let mut entries: Vec<Vec<(usize, f64)>> = vec![Vec::new(); ncells];
    for (row, &(a, b)) in pairs.iter().enumerate() {
        entries[a as usize].push((row, 1.0));
        entries[b as usize].push((row, -1.0));
    }
    for k in 0..ncells {
        let mut e = std::mem::take(&mut entries[k]);
        let (v, rest) = sums[k * stride..(k + 1) * stride].split_at(s);
        let (a, rest) = rest.split_at(rs);
        let (b, ce) = rest.split_at(gs);
        let obj = first_stage_entries(m, &idx, cell_t[k], v, a, b, &mut e);
        if let Some(rows) = &prows {
            link_entries(m, rows, cell_t[k], ce, &mut e);
        }
        // With every unit forced, the cells of the last period hold y = 1.
        let lb = if m.mine_all && cell_t[k] + 1 == m.tt {
            1.0
        } else {
            0.0
        };
        lp.add_col_with(obj, lb, 1.0, &e)?;
    }
    second_stage_columns(m, &mut lp, &idx, eta)?;
    let piles = match (prows, piles) {
        (Some(rows), Some(rel)) => {
            let cols = pile_columns(m, rel, &mut lp, &rows, &idx)?;
            Some((rows, cols))
        }
        _ => None,
    };
    let mut slack = Vec::new();
    for &row in &idx.fl {
        if row != NONE {
            slack.push(lp.add_col_with(-FLOOR_SLACK_COST, 0.0, f64::INFINITY, &[(row, 1.0)])?);
        }
    }
    let ncols = lp.num_cols();
    let nrows = lp.num_rows();
    let solver = SimplexSolver::default();
    let sol = match warm.and_then(|w| build_warm_basis(w, ncells, pairs, ncols, nrows)) {
        Some(basis) => match solver.solve_warm(&lp, &basis) {
            Ok(s) if s.status == LpStatus::Optimal => s,
            _ => solver.solve(&lp)?,
        },
        None => solver.solve(&lp)?,
    };
    if sol.status != LpStatus::Optimal {
        return Err(SchedulingError::SolverError(format!(
            "the stochastic Bienstock-Zuckerberg master LP ended {}",
            sol.status.as_str()
        )));
    }
    Ok((
        Master {
            alpha: sol.x[..ncells].iter().map(|a| a.clamp(0.0, 1.0)).collect(),
            objective: sol.objective,
            feasible: slack.iter().all(|&j| sol.x[j] <= 1e-9),
            duals: sol.row_duals,
            basis: sol.basis,
            ncols,
            nrows,
            piles,
        },
        idx,
    ))
}

/// Side-row multipliers projected onto the dual envelope of the second-stage columns.
pub(crate) struct Multipliers {
    pub mu_up: Vec<f64>,
    pub mu_lo: Vec<f64>,
    pub nu: Vec<f64>,
    pub xi: Vec<f64>,
}

fn project(m: &Model, idx: &RowIndex, duals: &[f64]) -> Multipliers {
    let (tt, s) = (m.tt, m.s);
    let get = |row: usize| if row == NONE { 0.0 } else { duals[row] };
    let mut nu = vec![0.0; tt * s];
    let mut xi = vec![0.0; tt];
    if m.cvar_rows {
        for t in 0..tt {
            xi[t] = (-get(idx.fl[t])).max(0.0);
            let cap_total = m.lambda + xi[t];
            let nus = &mut nu[t * s..(t + 1) * s];
            for sc in 0..s {
                let cap = cap_total * m.probs[sc] / m.alpha;
                nus[sc] = get(idx.cv[t * s + sc]).clamp(0.0, cap);
            }
            let sum: f64 = nus.iter().sum();
            if sum > cap_total && sum > 0.0 {
                let f = cap_total / sum;
                nus.iter_mut().for_each(|x| *x *= f);
            } else if sum < cap_total {
                let room: f64 = (0..s)
                    .map(|sc| cap_total * m.probs[sc] / m.alpha - nus[sc])
                    .sum();
                if room > 0.0 {
                    let f = (cap_total - sum) / room;
                    for sc in 0..s {
                        let cap = cap_total * m.probs[sc] / m.alpha;
                        nus[sc] = (nus[sc] + f * (cap - nus[sc])).min(cap);
                    }
                }
            }
        }
    }
    let mut mu_up = vec![0.0; m.nr * tt * s];
    let mut mu_lo = vec![0.0; m.nr * tt * s];
    for r in 0..m.nr {
        for t in 0..tt {
            let q = r * tt + t;
            for sc in 0..s {
                let w = ((1.0 - m.lambda) * m.probs[sc] + nu[t * s + sc]) * m.rf[t];
                let j = q * s + sc;
                mu_up[j] = get(idx.up[j]).max(0.0).min(w * m.c_plus[r]);
                mu_lo[j] = get(idx.lo[j]).max(0.0).min(w * m.c_minus[r]);
            }
        }
    }
    Multipliers {
        mu_up,
        mu_lo,
        nu,
        xi,
    }
}

/// Precomputes the `(T x M)` dual-weight matrix `W_mat` once per BZ iteration in O(T * M),
/// where `M = (1 + nr + ng) * s` matches the contiguous `[v | a | b_grade]` prefix.
fn build_weight_matrix(m: &Model, mult: &Multipliers) -> Vec<f64> {
    let (tt, s, nr, ng) = (m.tt, m.s, m.nr, m.ng);
    let m_dim = m.layout().m();
    let mut w_mat = vec![0.0; tt * m_dim];
    for t in 0..tt {
        let row = &mut w_mat[t * m_dim..(t + 1) * m_dim];
        let df_t = m.df[t];
        let one_minus_lam = 1.0 - m.lambda;
        for sc in 0..s {
            row[sc] = (one_minus_lam * m.probs[sc] + mult.nu[t * s + sc]) * df_t;
        }
        for r in 0..nr {
            let q = r * tt + t;
            let smooth_next = m.smooth[r] && t + 1 < tt;
            let dst = &mut row[s + r * s..s + (r + 1) * s];
            let j0 = q * s;
            for sc in 0..s {
                let j = j0 + sc;
                let mut wa = mult.mu_lo[j] - mult.mu_up[j];
                if smooth_next {
                    let j1 = j + s;
                    wa += mult.mu_up[j1] - mult.mu_lo[j1];
                }
                dst[sc] = wa;
            }
        }
        for gs in 0..ng {
            let r = m.grade_rows[gs];
            let q = r * tt + t;
            let gu = m.gu[q];
            let gl = m.gl[q];
            let j0 = q * s;
            let dst = &mut row[(1 + nr + gs) * s..(1 + nr + gs + 1) * s];
            for sc in 0..s {
                let j = j0 + sc;
                dst[sc] = mult.mu_up[j] * gu - mult.mu_lo[j] * gl;
            }
        }
    }
    w_mat
}

/// Scalar fallback for `G = X * W_mat^T` (`nu x tt`), using identical 4-lane per-(u, t)
/// reduction order regardless of `nu` or `tt` block boundaries.
fn dgemm_x_wt_scalar(
    x: &[f64],
    x_stride: usize,
    w_mat: &[f64],
    m_dim: usize,
    nu: usize,
    tt: usize,
    g_out: &mut [f64],
) {
    let m4 = m_dim & !3;
    let mut u = 0usize;
    while u + 2 <= nu {
        let x0 = &x[u * x_stride..u * x_stride + m_dim];
        let x1 = &x[(u + 1) * x_stride..(u + 1) * x_stride + m_dim];
        let mut t = 0usize;
        while t + 4 <= tt {
            let w0 = &w_mat[t * m_dim..(t + 1) * m_dim];
            let w1 = &w_mat[(t + 1) * m_dim..(t + 2) * m_dim];
            let w2 = &w_mat[(t + 2) * m_dim..(t + 3) * m_dim];
            let w3 = &w_mat[(t + 3) * m_dim..(t + 4) * m_dim];
            let mut c0 = [[0.0f64; 4]; 4];
            let mut c1 = [[0.0f64; 4]; 4];
            let mut k = 0;
            while k < m4 {
                for lane in 0..4 {
                    let vx0 = x0[k + lane];
                    let vx1 = x1[k + lane];
                    let vw0 = w0[k + lane];
                    let vw1 = w1[k + lane];
                    let vw2 = w2[k + lane];
                    let vw3 = w3[k + lane];
                    c0[0][lane] = vx0.mul_add(vw0, c0[0][lane]);
                    c0[1][lane] = vx0.mul_add(vw1, c0[1][lane]);
                    c0[2][lane] = vx0.mul_add(vw2, c0[2][lane]);
                    c0[3][lane] = vx0.mul_add(vw3, c0[3][lane]);
                    c1[0][lane] = vx1.mul_add(vw0, c1[0][lane]);
                    c1[1][lane] = vx1.mul_add(vw1, c1[1][lane]);
                    c1[2][lane] = vx1.mul_add(vw2, c1[2][lane]);
                    c1[3][lane] = vx1.mul_add(vw3, c1[3][lane]);
                }
                k += 4;
            }
            let ws = [w0, w1, w2, w3];
            for j in 0..4 {
                let mut s0 = (c0[j][0] + c0[j][2]) + (c0[j][1] + c0[j][3]);
                let mut s1 = (c1[j][0] + c1[j][2]) + (c1[j][1] + c1[j][3]);
                for kk in m4..m_dim {
                    s0 = x0[kk].mul_add(ws[j][kk], s0);
                    s1 = x1[kk].mul_add(ws[j][kk], s1);
                }
                g_out[u * tt + t + j] = s0;
                g_out[(u + 1) * tt + t + j] = s1;
            }
            t += 4;
        }
        while t < tt {
            let wt = &w_mat[t * m_dim..(t + 1) * m_dim];
            let mut c0 = [0.0f64; 4];
            let mut c1 = [0.0f64; 4];
            let mut k = 0;
            while k < m4 {
                for lane in 0..4 {
                    let vw = wt[k + lane];
                    c0[lane] = x0[k + lane].mul_add(vw, c0[lane]);
                    c1[lane] = x1[k + lane].mul_add(vw, c1[lane]);
                }
                k += 4;
            }
            let mut s0 = (c0[0] + c0[2]) + (c0[1] + c0[3]);
            let mut s1 = (c1[0] + c1[2]) + (c1[1] + c1[3]);
            for kk in m4..m_dim {
                s0 = x0[kk].mul_add(wt[kk], s0);
                s1 = x1[kk].mul_add(wt[kk], s1);
            }
            g_out[u * tt + t] = s0;
            g_out[(u + 1) * tt + t] = s1;
            t += 1;
        }
        u += 2;
    }
    if u < nu {
        let x0 = &x[u * x_stride..u * x_stride + m_dim];
        for t in 0..tt {
            let wt = &w_mat[t * m_dim..(t + 1) * m_dim];
            let mut c0 = [0.0f64; 4];
            let mut k = 0;
            while k < m4 {
                for lane in 0..4 {
                    c0[lane] = x0[k + lane].mul_add(wt[k + lane], c0[lane]);
                }
                k += 4;
            }
            let mut s0 = (c0[0] + c0[2]) + (c0[1] + c0[3]);
            for kk in m4..m_dim {
                s0 = x0[kk].mul_add(wt[kk], s0);
            }
            g_out[u * tt + t] = s0;
        }
    }
}

/// Register-blocked 2x4 AVX2+FMA micro-kernel for `G = X * W_mat^T` (`nu x tt`).
/// Uses 8 YMM accumulators (`c00..c03, c10..c13`) + 2 `x` loads + 4 `w` loads = 14 YMM
/// registers (zero spills). Every `(u, t)` computes the exact same 4-lane vector FMA sum
/// followed by the exact same horizontal reduction and scalar tail, guaranteeing 0-ULP
/// bit-identity across all `chunk_units` and thread counts.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dgemm_x_wt_avx2(
    x: &[f64],
    x_stride: usize,
    w_mat: &[f64],
    m_dim: usize,
    nu: usize,
    tt: usize,
    g_out: &mut [f64],
) {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum256_pd(v: __m256d) -> f64 {
        unsafe {
            let hi = _mm256_extractf128_pd(v, 1);
            let lo = _mm256_castpd256_pd128(v);
            let sum128 = _mm_add_pd(lo, hi);
            let shuf = _mm_unpackhi_pd(sum128, sum128);
            _mm_cvtsd_f64(_mm_add_sd(sum128, shuf))
        }
    }

    let m4 = m_dim & !3;
    let x_base = x.as_ptr();
    let w_base = w_mat.as_ptr();
    let mut u = 0usize;
    while u + 2 <= nu {
        let x0_ptr = unsafe { x_base.add(u * x_stride) };
        let x1_ptr = unsafe { x_base.add((u + 1) * x_stride) };
        let mut t = 0usize;
        while t + 4 <= tt {
            let w0_ptr = unsafe { w_base.add(t * m_dim) };
            let w1_ptr = unsafe { w_base.add((t + 1) * m_dim) };
            let w2_ptr = unsafe { w_base.add((t + 2) * m_dim) };
            let w3_ptr = unsafe { w_base.add((t + 3) * m_dim) };
            let mut c00 = _mm256_setzero_pd();
            let mut c01 = _mm256_setzero_pd();
            let mut c02 = _mm256_setzero_pd();
            let mut c03 = _mm256_setzero_pd();
            let mut c10 = _mm256_setzero_pd();
            let mut c11 = _mm256_setzero_pd();
            let mut c12 = _mm256_setzero_pd();
            let mut c13 = _mm256_setzero_pd();
            let mut k = 0usize;
            while k < m4 {
                unsafe {
                    let vx0 = _mm256_loadu_pd(x0_ptr.add(k));
                    let vx1 = _mm256_loadu_pd(x1_ptr.add(k));
                    let vw0 = _mm256_loadu_pd(w0_ptr.add(k));
                    let vw1 = _mm256_loadu_pd(w1_ptr.add(k));
                    let vw2 = _mm256_loadu_pd(w2_ptr.add(k));
                    let vw3 = _mm256_loadu_pd(w3_ptr.add(k));
                    c00 = _mm256_fmadd_pd(vx0, vw0, c00);
                    c01 = _mm256_fmadd_pd(vx0, vw1, c01);
                    c02 = _mm256_fmadd_pd(vx0, vw2, c02);
                    c03 = _mm256_fmadd_pd(vx0, vw3, c03);
                    c10 = _mm256_fmadd_pd(vx1, vw0, c10);
                    c11 = _mm256_fmadd_pd(vx1, vw1, c11);
                    c12 = _mm256_fmadd_pd(vx1, vw2, c12);
                    c13 = _mm256_fmadd_pd(vx1, vw3, c13);
                }
                k += 4;
            }
            let mut s0 = unsafe {
                [
                    hsum256_pd(c00),
                    hsum256_pd(c01),
                    hsum256_pd(c02),
                    hsum256_pd(c03),
                ]
            };
            let mut s1 = unsafe {
                [
                    hsum256_pd(c10),
                    hsum256_pd(c11),
                    hsum256_pd(c12),
                    hsum256_pd(c13),
                ]
            };
            let w_ptrs = [w0_ptr, w1_ptr, w2_ptr, w3_ptr];
            for kk in m4..m_dim {
                unsafe {
                    let vx0 = *x0_ptr.add(kk);
                    let vx1 = *x1_ptr.add(kk);
                    for j in 0..4 {
                        let vw = *w_ptrs[j].add(kk);
                        s0[j] = vx0.mul_add(vw, s0[j]);
                        s1[j] = vx1.mul_add(vw, s1[j]);
                    }
                }
            }
            for j in 0..4 {
                g_out[u * tt + t + j] = s0[j];
                g_out[(u + 1) * tt + t + j] = s1[j];
            }
            t += 4;
        }
        while t < tt {
            let wt_ptr = unsafe { w_base.add(t * m_dim) };
            let mut c0 = _mm256_setzero_pd();
            let mut c1 = _mm256_setzero_pd();
            let mut k = 0usize;
            while k < m4 {
                unsafe {
                    let vx0 = _mm256_loadu_pd(x0_ptr.add(k));
                    let vx1 = _mm256_loadu_pd(x1_ptr.add(k));
                    let vw = _mm256_loadu_pd(wt_ptr.add(k));
                    c0 = _mm256_fmadd_pd(vx0, vw, c0);
                    c1 = _mm256_fmadd_pd(vx1, vw, c1);
                }
                k += 4;
            }
            let mut s0 = unsafe { hsum256_pd(c0) };
            let mut s1 = unsafe { hsum256_pd(c1) };
            for kk in m4..m_dim {
                unsafe {
                    let vw = *wt_ptr.add(kk);
                    s0 = (*x0_ptr.add(kk)).mul_add(vw, s0);
                    s1 = (*x1_ptr.add(kk)).mul_add(vw, s1);
                }
            }
            g_out[u * tt + t] = s0;
            g_out[(u + 1) * tt + t] = s1;
            t += 1;
        }
        u += 2;
    }
    if u < nu {
        let x0_ptr = unsafe { x_base.add(u * x_stride) };
        let mut t = 0usize;
        while t + 4 <= tt {
            let w0_ptr = unsafe { w_base.add(t * m_dim) };
            let w1_ptr = unsafe { w_base.add((t + 1) * m_dim) };
            let w2_ptr = unsafe { w_base.add((t + 2) * m_dim) };
            let w3_ptr = unsafe { w_base.add((t + 3) * m_dim) };
            let mut c0 = _mm256_setzero_pd();
            let mut c1 = _mm256_setzero_pd();
            let mut c2 = _mm256_setzero_pd();
            let mut c3 = _mm256_setzero_pd();
            let mut k = 0usize;
            while k < m4 {
                unsafe {
                    let vx0 = _mm256_loadu_pd(x0_ptr.add(k));
                    c0 = _mm256_fmadd_pd(vx0, _mm256_loadu_pd(w0_ptr.add(k)), c0);
                    c1 = _mm256_fmadd_pd(vx0, _mm256_loadu_pd(w1_ptr.add(k)), c1);
                    c2 = _mm256_fmadd_pd(vx0, _mm256_loadu_pd(w2_ptr.add(k)), c2);
                    c3 = _mm256_fmadd_pd(vx0, _mm256_loadu_pd(w3_ptr.add(k)), c3);
                }
                k += 4;
            }
            let mut s0 = unsafe {
                [
                    hsum256_pd(c0),
                    hsum256_pd(c1),
                    hsum256_pd(c2),
                    hsum256_pd(c3),
                ]
            };
            let w_ptrs = [w0_ptr, w1_ptr, w2_ptr, w3_ptr];
            for kk in m4..m_dim {
                unsafe {
                    let vx0 = *x0_ptr.add(kk);
                    for j in 0..4 {
                        s0[j] = vx0.mul_add(*w_ptrs[j].add(kk), s0[j]);
                    }
                }
            }
            for j in 0..4 {
                g_out[u * tt + t + j] = s0[j];
            }
            t += 4;
        }
        while t < tt {
            let wt_ptr = unsafe { w_base.add(t * m_dim) };
            let mut c0 = _mm256_setzero_pd();
            let mut k = 0usize;
            while k < m4 {
                unsafe {
                    c0 = _mm256_fmadd_pd(
                        _mm256_loadu_pd(x0_ptr.add(k)),
                        _mm256_loadu_pd(wt_ptr.add(k)),
                        c0,
                    );
                }
                k += 4;
            }
            let mut s0 = unsafe { hsum256_pd(c0) };
            for kk in m4..m_dim {
                unsafe {
                    s0 = (*x0_ptr.add(kk)).mul_add(*wt_ptr.add(kk), s0);
                }
            }
            g_out[u * tt + t] = s0;
            t += 1;
        }
    }
}

/// Computes Lagrangian node weights `w[u, t] = g[u, t] - g[u, t+1]` for a contiguous block
/// of `nu` units whose feature matrix `x` has row stride `x_stride` (`M` for `CompactCache`
/// or `K` for streaming `coef`).
fn price_block(
    m: &Model,
    w_mat: &[f64],
    x: &[f64],
    x_stride: usize,
    ton_offset_or_slice: Option<(&[f64], usize)>,
    bins: &[u32],
    pi: &[f64],
    w_out: &mut [f64],
) {
    let (tt, s) = (m.tt, m.s);
    let m_dim = m.layout().m();
    let nu = w_out.len() / tt;
    if nu == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    let has_piles = !bins.is_empty();
    const BLK: usize = 64;

    w_out.par_chunks_mut(BLK * tt).enumerate().for_each_init(
        || vec![0.0; BLK * tt],
        |g_buf, (blk_idx, w_blk)| {
            let u0 = blk_idx * BLK;
            let cnt = w_blk.len() / tt;
            let x_blk = &x[u0 * x_stride..(u0 + cnt) * x_stride];
            let g_slice = &mut g_buf[..cnt * tt];
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                // SAFETY: runtime-checked AVX2 + FMA support.
                unsafe {
                    dgemm_x_wt_avx2(x_blk, x_stride, w_mat, m_dim, cnt, tt, g_slice);
                }
            } else {
                dgemm_x_wt_scalar(x_blk, x_stride, w_mat, m_dim, cnt, tt, g_slice);
            }
            #[cfg(not(target_arch = "x86_64"))]
            dgemm_x_wt_scalar(x_blk, x_stride, w_mat, m_dim, cnt, tt, g_slice);

            for lu in 0..cnt {
                let g_u = &mut g_slice[lu * tt..(lu + 1) * tt];
                if has_piles {
                    let gu = u0 + lu;
                    let bins_u = &bins[gu * s..(gu + 1) * s];
                    let ton_u = match ton_offset_or_slice {
                        Some((ton_slice, ton_stride)) => {
                            &ton_slice[gu * ton_stride..gu * ton_stride + s]
                        }
                        None => {
                            let ton_off = m.layout().ton();
                            &x[gu * x_stride + ton_off..gu * x_stride + ton_off + s]
                        }
                    };
                    for (sc, &kj) in bins_u.iter().enumerate() {
                        if kj != u32::MAX {
                            let t_sc = ton_u[sc];
                            let pi_base = kj as usize * tt * s + sc;
                            for t in 0..tt {
                                g_u[t] += pi[pi_base + t * s] * t_sc;
                            }
                        }
                    }
                }
                let w_u = &mut w_blk[lu * tt..(lu + 1) * tt];
                let mut g_next = 0.0;
                for t in (0..tt).rev() {
                    let gt = g_u[t];
                    w_u[t] = gt - g_next;
                    g_next = gt;
                }
            }
        },
    );
}

fn fill_bins_par(
    m: &Model,
    view: &RealizationChunkView<'_>,
    bins: &mut Vec<u32>,
    with_piles: bool,
) {
    if !with_piles {
        bins.clear();
        return;
    }
    let s = m.s;
    let total = view.num_units * s;
    resize_par_fast(bins, total, u32::MAX);
    bins.par_chunks_exact_mut(s)
        .enumerate()
        .for_each(|(u, row)| {
            for (sc, slot) in row.iter_mut().enumerate() {
                *slot = m
                    .bin(view, u, sc)
                    .map_or(u32::MAX, |(pk, j)| (pk * m.jmax + j) as u32);
            }
        });
}

/// Computes parent cell index for each new cell that `split_cells` is about to create.
fn predict_split_parents(cell: &[u32], ncells: usize, inside: &[bool]) -> Vec<usize> {
    let mut seen = vec![[false; 2]; ncells];
    for (&c, &k) in cell.iter().zip(inside) {
        seen[c as usize][usize::from(k)] = true;
    }
    let mut parents = Vec::new();
    for (c, &s) in seen.iter().enumerate() {
        if s == [true, true] {
            parents.push(c);
        }
    }
    parents
}

pub(crate) fn solve(
    m: &Model,
    src: &dyn ChunkedRealizationSource,
    chunk_units: usize,
    te: &TimeExpandedGraph,
    ev: &[f64],
    eta: &EtaBox,
    settings: &BzSettings,
    max_memory_bytes: Option<u64>,
    rel: Option<&Relaxation>,
    cache: Option<&CompactCache>,
) -> Result<BzOut> {
    let (n, tt, s, nr) = (m.n, m.tt, m.s, m.nr);
    let nv = te.gid.len();
    let lay = m.layout();
    let k = lay.k();
    let with_piles = rel.is_some();

    // First partition: period and sign of the expected unit value.
    let mut keys: HashMap<(usize, i8), u32> = HashMap::new();
    let mut cell = vec![0u32; nv];
    let mut cell_t: Vec<usize> = Vec::new();
    for u in 0..nv {
        let (i, t) = (te.gid[u] as usize / tt, te.gid[u] as usize % tt);
        let sign = (ev[i] > 0.0) as i8 - (ev[i] < 0.0) as i8;
        let next = keys.len() as u32;
        cell[u] = *keys.entry((t, sign)).or_insert_with(|| {
            cell_t.push(t);
            next
        });
    }

    let mut coef = Vec::new();
    let mut dest = Vec::new();
    let mut bins: Vec<u32> = Vec::new();
    let mut chunk_start: Vec<usize> = Vec::new();
    let mut chunk_units_csr: Vec<u32> = Vec::new();

    let stride = cell_stride(m, with_piles);
    let mut forest: Option<PseudoflowWorkspace> = None;
    let mut big: f64 = 0.0;
    let mut w = vec![0.0; n * tt];
    let mut wn = vec![0.0; nv];
    let mut y_nodes = vec![0.0; nv];
    let mut ub = f64::INFINITY;
    let mut lb;
    let mut iterations = 0;
    let mut converged = false;
    let mut merged_at = f64::NEG_INFINITY;
    let mut objective = f64::NEG_INFINITY;
    let mut warm: Option<WarmInfo> = None;

    loop {
        iterations += 1;
        probe::phase("bz_master_aggregate");
        let clock = Instant::now();
        let ncells = cell_t.len();
        ensure_budget(
            (ncells * (stride * 8 + 64)) as u64,
            max_memory_bytes,
            "the stochastic master cell aggregates",
        )?;
        let mut sums = vec![0.0; ncells * stride];
        if let Some(c) = cache {
            aggregate_from_cache(m, te, &cell, ncells, c, with_piles, &mut sums);
        } else {
            stream(src, chunk_units, &mut |view| {
                m.chunk_mode(&view, ChunkMode::Schedule, &mut coef, &mut dest);
                fill_bins_par(m, &view, &mut bins, with_piles);
                aggregate_chunk_streaming(
                    m,
                    te,
                    &cell,
                    ncells,
                    view.first_unit,
                    view.num_units,
                    &coef,
                    &bins,
                    &mut sums,
                    &mut chunk_start,
                    &mut chunk_units_csr,
                );
                Ok(())
            })?;
        }
        let aggregate_s = clock.elapsed().as_secs_f64();
        let clock = Instant::now();
        let pairs = cell_pairs(&te.graph, &cell, ncells);
        let pairs_s = clock.elapsed().as_secs_f64();
        probe::phase("bz_master_simplex");
        let before = [Counter::LpNs, Counter::LpIterations].map(stats::get);
        let clock = Instant::now();
        let (master, idx) = solve_master(m, &pairs, &cell_t, &sums, eta, rel, warm.as_ref())?;
        drop(sums);
        let master_s = clock.elapsed().as_secs_f64();
        let simplex = [Counter::LpNs, Counter::LpIterations].map(stats::get);
        probe::phase("bz_pricing");
        let clock = Instant::now();
        debug_assert!(
            master.objective >= objective - 1e-6 * objective.abs().max(1.0),
            "the master objective fell from {objective} to {}",
            master.objective
        );
        objective = master.objective;
        lb = if master.feasible {
            master.objective
        } else {
            f64::NEG_INFINITY
        };
        for u in 0..nv {
            y_nodes[u] = master.alpha[cell[u] as usize];
        }
        let mult = project(m, &idx, &master.duals);
        let mut pi = Vec::new();
        let mut pile_bound = 0.0;
        if let Some((rows, cols)) = &master.piles {
            let mut y = master.duals.clone();
            for (rows_of, vals) in [
                (&idx.up, &mult.mu_up),
                (&idx.lo, &mult.mu_lo),
                (&idx.cv, &mult.nu),
            ] {
                for (&row, &v) in rows_of.iter().zip(vals.iter()) {
                    if row != NONE {
                        y[row] = v;
                    }
                }
            }
            for &row in rows.link.iter().chain(&rows.cap) {
                if row != NONE {
                    y[row] = y[row].max(0.0);
                }
            }
            pi = rows
                .link
                .iter()
                .map(|&row| if row == NONE { 0.0 } else { y[row] })
                .collect();
            pile_bound = pile_lagrangian(m, rows, cols, &y);
        }

        let w_mat = build_weight_matrix(m, &mult);
        if let Some(c) = cache {
            let ton_arg = if with_piles {
                Some((c.ton.as_slice(), s))
            } else {
                None
            };
            let bins_arg: &[u32] = if with_piles { &c.bins } else { &[] };
            price_block(
                m, &w_mat, &c.data, c.m_stride, ton_arg, bins_arg, &pi, &mut w,
            );
        } else {
            stream(src, chunk_units, &mut |view| {
                m.chunk_mode(&view, ChunkMode::Schedule, &mut coef, &mut dest);
                fill_bins_par(m, &view, &mut bins, with_piles);
                let (a, b) = (
                    view.first_unit * tt,
                    (view.first_unit + view.num_units) * tt,
                );
                let bins_arg: &[u32] = if with_piles { &bins } else { &[] };
                price_block(m, &w_mat, &coef, k, None, bins_arg, &pi, &mut w[a..b]);
                Ok(())
            })?;
        }

        let mut bound = pile_bound;
        for r in 0..nr {
            for t in 0..tt {
                let q = r * tt + t;
                for sc in 0..s {
                    let j = q * s + sc;
                    if m.has_up[q] {
                        bound += mult.mu_up[j] * m.uc[q];
                    }
                    if m.has_lo[q] {
                        bound -= mult.mu_lo[j] * m.lc[q];
                    }
                }
            }
        }
        if m.cvar_rows {
            for t in 0..tt {
                if let Some(f) = m.floor[t] {
                    bound -= mult.xi[t] * f;
                }
                let nsum: f64 = mult.nu[t * s..(t + 1) * s].iter().sum();
                let rc = m.lambda + mult.xi[t] - nsum;
                bound += (rc * eta.lo[t]).max(rc * eta.hi[t]);
            }
        }
        for (x, &g) in wn.iter_mut().zip(&te.gid) {
            *x = w[g as usize];
        }
        let mut forced = 0usize;
        if m.mine_all {
            big = big.max(2.0 * wn.iter().map(|x| x.abs()).sum::<f64>() + 1.0);
            for (x, &g) in wn.iter_mut().zip(&te.gid) {
                if g as usize % tt + 1 == tt {
                    *x += big;
                    forced += 1;
                }
            }
        }
        let weights_s = clock.elapsed().as_secs_f64();
        let clock = Instant::now();
        let pr = run_pricing(&te.graph, &wn, &mut forest)?;
        if forced > 0 {
            let inside = te
                .gid
                .iter()
                .zip(&pr.mask)
                .filter(|&(&g, &k)| k && g as usize % tt + 1 == tt)
                .count();
            if inside != forced {
                return Err(SchedulingError::SolverError(
                    "the forced pricing closure left out a unit that must be mined".into(),
                ));
            }
        }
        bound += pr.flow_bound - big * forced as f64;
        ub = ub.min(bound);
        probe::emit(
            "bz_iteration",
            &[
                ("iteration", iterations as f64),
                ("cells", ncells as f64),
                ("master_pair_rows", pairs.len() as f64),
                ("master_aggregate_s", aggregate_s),
                ("master_pairs_s", pairs_s),
                ("master_build_and_simplex_s", master_s),
                ("master_simplex_s", (simplex[0] - before[0]) as f64 * 1e-9),
                ("master_simplex_iterations", (simplex[1] - before[1]) as f64),
                ("pricing_weights_s", weights_s),
                ("pricing_pseudoflow_s", clock.elapsed().as_secs_f64()),
                ("pseudoflow_run_s", pr.run_s),
                ("pseudoflow_mergers", pr.mergers as f64),
                ("lower_bound", lb),
                ("pricing_bound", bound),
                ("upper_bound", ub),
            ],
        );
        let gap = (ub - lb) / ub.abs().max(1.0);
        if gap <= settings.rel_tol {
            converged = true;
            break;
        }
        if iterations >= settings.max_iters {
            break;
        }
        let before_consolidate = cell_t.len();
        consolidate(
            &mut cell,
            &mut cell_t,
            &master.alpha,
            &pairs,
            master.basis.as_ref(),
            settings.consolidate_above,
            master.objective,
            &mut merged_at,
        );
        let consolidated = cell_t.len() != before_consolidate;
        let parent_of = if consolidated {
            Vec::new()
        } else {
            predict_split_parents(&cell, cell_t.len(), &pr.mask)
        };
        if !split_cells(&mut cell, &mut cell_t, &pr.mask) {
            converged = true;
            break;
        }
        warm = if consolidated {
            None
        } else {
            master.basis.map(|basis| WarmInfo {
                basis,
                alpha: master.alpha,
                pairs,
                ncells,
                ncols: master.ncols,
                nrows: master.nrows,
                parent_of,
            })
        };
    }
    let mut y_lp = vec![0.0; n * tt];
    for (&g, &y) in te.gid.iter().zip(&y_nodes) {
        y_lp[g as usize] = y;
    }
    Ok(BzOut {
        y_lp,
        upper_bound: ub.max(lb),
        master_lower_bound: lb,
        iterations,
        cells: cell_t.len(),
        converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dgemm_x_wt_avx2_matches_scalar_across_shapes() {
        for &(nu, tt, m_dim, pad) in &[
            (1, 1, 1, 0),
            (2, 4, 4, 0),
            (3, 5, 7, 3),
            (5, 9, 19, 5),
            (7, 3, 33, 2),
        ] {
            let x_stride = m_dim + pad;
            let x: Vec<f64> = (0..nu * x_stride)
                .map(|i| ((i as f64 * 0.37).sin() * 10.0) - 2.5)
                .collect();
            let w_mat: Vec<f64> = (0..tt * m_dim)
                .map(|i| ((i as f64 * 0.53).cos() * 3.0) + 0.25)
                .collect();
            let mut g_scalar = vec![0.0; nu * tt];
            dgemm_x_wt_scalar(&x, x_stride, &w_mat, m_dim, nu, tt, &mut g_scalar);

            // Check against naive direct dot product.
            for u in 0..nu {
                for t in 0..tt {
                    let exact: f64 = (0..m_dim)
                        .map(|k| x[u * x_stride + k] * w_mat[t * m_dim + k])
                        .sum();
                    let diff = (g_scalar[u * tt + t] - exact).abs();
                    assert!(diff <= 1e-11 * exact.abs().max(1.0), "{diff}");
                }
            }

            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                let mut g_avx2 = vec![0.0; nu * tt];
                unsafe {
                    dgemm_x_wt_avx2(&x, x_stride, &w_mat, m_dim, nu, tt, &mut g_avx2);
                }
                for i in 0..nu * tt {
                    let diff = (g_avx2[i] - g_scalar[i]).abs();
                    assert!(
                        diff <= 1e-12 * g_scalar[i].abs().max(1.0),
                        "shape ({nu},{tt},{m_dim},{pad}) idx {i}: {} vs {}",
                        g_avx2[i],
                        g_scalar[i]
                    );
                }
            }
        }
    }
}
