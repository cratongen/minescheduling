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
//! Each iteration streams the realizations twice: once to aggregate the coefficients of the
//! cells of the current partition (every cell lies in one period) for the restricted master,
//! and once to price the side-row duals into node weights for the maximum-weight closure.
//! The duals are first projected onto the envelope that keeps every second-stage column's
//! Lagrangian reduced cost non-positive (`mu+ <= ((1 - lambda) p_s + nu_{t,s}) gamma_t c+`,
//! `nu_{t,s} <= (lambda + xi_t) p_s / alpha`, `sum_s nu_{t,s} = lambda + xi_t`), so the
//! Lagrangian value is a certified upper bound on the LP and on every integer schedule.
//! `eta_t` lies in a box that holds every reachable period cash flow, which bounds the
//! rounding residual of its reduced cost.

use std::collections::HashMap;
use std::time::Instant;

use mineplanning_solver::pseudoflow::run_workspace;
use mineplanning_solver::stats::{self, Counter};
use mineplanning_solver::{
    Basis, LpModel, LpStatus, PseudoflowWorkspace, SelectionRule, Sense, SimplexSolver,
};
use minescheduling_core::bz::{BzSettings, TimeExpandedGraph, cell_pairs, consolidate};
use minescheduling_core::memory::ensure_budget;
use minescheduling_core::{Result, SchedulingError, probe};
use rayon::prelude::*;

use crate::model::Model;
use crate::stockpile::{
    PileCol, PileRows, Relaxation, link_entries, pile_columns, pile_lagrangian, pile_rows,
};
use crate::store::{ChunkedRealizationSource, stream};

const NONE: usize = usize::MAX;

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

struct RowIndex {
    up: Vec<usize>,
    lo: Vec<usize>,
    cv: Vec<usize>,
    fl: Vec<usize>,
}

struct Master {
    alpha: Vec<f64>,
    /// Stockpile rows and columns, with stockpiles.
    piles: Option<(PileRows, Vec<PileCol>)>,
    objective: f64,
    duals: Vec<f64>,
    basis: Option<Basis>,
    /// False when the elastic CVaR floor slack is in use, so the objective bounds nothing.
    feasible: bool,
}

/// Objective cost per unit of CVaR floor slack in the master. The floor dual is a ratio of
/// cash to cash, so the cost is scale-free; slack keeps a coarse partition feasible while
/// the bound stays a valid Lagrangian bound for any floor multiplier.
const FLOOR_SLACK_COST: f64 = 1e4;

fn side_rows(m: &Model, lp: &mut LpModel) -> Result<RowIndex> {
    let (tt, s) = (m.tt, m.s);
    let mut idx = RowIndex {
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
                    idx.up[q * s + sc] = lp.add_row(f64::NEG_INFINITY, m.uc[q], &[])?;
                }
                if m.has_lo[q] {
                    idx.lo[q * s + sc] = lp.add_row(f64::NEG_INFINITY, -m.lc[q], &[])?;
                }
            }
        }
    }
    if m.cvar_rows {
        for t in 0..tt {
            for sc in 0..s {
                idx.cv[t * s + sc] = lp.add_row(f64::NEG_INFINITY, 0.0, &[])?;
            }
            if let Some(f) = m.floor[t] {
                idx.fl[t] = lp.add_row(f, f64::INFINITY, &[])?;
            }
        }
    }
    Ok(idx)
}

/// Entries of a first-stage column (a cell, or one `y_{i,t}`) of period `tk` whose summed
/// coefficients are `v[s]`, `a[r * S + s]`, `b[r * S + s]`. The column enters `x` of period
/// `tk` with +1 and of period `tk + 1` with -1. A smooth row of period `t` measures
/// `x_t - x_{t-1}`, so the column enters it with +1, -2, +1 in periods `tk` to `tk + 2`.
pub(crate) fn first_stage_entries(
    m: &Model,
    idx_up: &[usize],
    idx_lo: &[usize],
    idx_cv: &[usize],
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
            for sc in 0..s {
                let (av, bv) = (a[r * s + sc], b[r * s + sc]);
                if av == 0.0 && bv == 0.0 {
                    continue;
                }
                if m.has_up[q] {
                    out.push((idx_up[q * s + sc], w * (av - m.gu[q] * bv)));
                }
                if m.has_lo[q] {
                    out.push((idx_lo[q * s + sc], -w * (av - m.gl[q] * bv)));
                }
            }
        }
        if sign == 0.0 {
            continue;
        }
        for sc in 0..s {
            if v[sc] == 0.0 {
                continue;
            }
            obj += sign * (1.0 - m.lambda) * m.probs[sc] * m.df[t2] * v[sc];
            if m.cvar_rows {
                out.push((idx_cv[t2 * s + sc], -sign * m.df[t2] * v[sc]));
            }
        }
    }
    obj
}

/// Adds the second-stage columns: deviations, then `eta_t` and `u_{t,s}`.
pub(crate) fn second_stage_columns(
    m: &Model,
    lp: &mut LpModel,
    idx_up: &[usize],
    idx_lo: &[usize],
    idx_cv: &[usize],
    idx_fl: &[usize],
    eta: &EtaBox,
) -> Result<()> {
    let (tt, s) = (m.tt, m.s);
    for r in 0..m.nr {
        for t in 0..tt {
            let q = r * tt + t;
            for sc in 0..s {
                for (has, rows, c) in [
                    (m.has_up[q], idx_up, m.c_plus[r]),
                    (m.has_lo[q], idx_lo, m.c_minus[r]),
                ] {
                    if !has {
                        continue;
                    }
                    let mut e = vec![(rows[q * s + sc], -1.0)];
                    if m.cvar_rows && c != 0.0 {
                        e.push((idx_cv[t * s + sc], m.rf[t] * c));
                    }
                    let obj = -(1.0 - m.lambda) * m.probs[sc] * m.rf[t] * c;
                    lp.add_col_with(obj, 0.0, f64::INFINITY, &e)?;
                }
            }
        }
    }
    if m.cvar_rows {
        for t in 0..tt {
            let mut e: Vec<(usize, f64)> = (0..s).map(|sc| (idx_cv[t * s + sc], 1.0)).collect();
            if idx_fl[t] != NONE {
                e.push((idx_fl[t], 1.0));
            }
            lp.add_col_with(m.lambda, eta.lo[t], eta.hi[t], &e)?;
            for sc in 0..s {
                let mut e = vec![(idx_cv[t * s + sc], -1.0)];
                if idx_fl[t] != NONE {
                    e.push((idx_fl[t], -m.probs[sc] / m.alpha));
                }
                lp.add_col_with(-m.lambda * m.probs[sc] / m.alpha, 0.0, f64::INFINITY, &e)?;
            }
        }
    }
    Ok(())
}

/// Length of a cell's coefficient sums: `v[s]`, `a[r S + s]`, `b[r S + s]`, then with
/// stockpiles the member tonnes of each bin at `kj S + s`.
fn cell_stride(m: &Model, piles: bool) -> usize {
    m.s * (1 + 2 * m.nr)
        + if piles {
            m.piles.len() * m.jmax * m.s
        } else {
            0
        }
}

/// Adds the coefficient records of a chunk of units, from `first_unit` on, to the sums of their
/// cells. Every cell lies in one period and `groups[t]` holds the sums of the cells of period
/// `t` (`slot` is a cell's place in its group), so the periods run in parallel and each sum
/// adds its units in index order whatever the number of threads.
fn aggregate(
    m: &Model,
    te: &TimeExpandedGraph,
    cell: &[u32],
    slot: &[usize],
    first_unit: usize,
    coef: &[f64],
    bins: &[u32],
    groups: &mut [Vec<&mut [f64]>],
) {
    let (tt, s) = (m.tt, m.s);
    let lay = m.layout();
    let nrs = m.nr * s;
    groups.par_iter_mut().enumerate().for_each(|(t, group)| {
        for (u, rec) in coef.chunks_exact(lay.k()).enumerate() {
            let node = te.node_of[(first_unit + u) * tt + t];
            if node == u32::MAX {
                continue;
            }
            let sums = &mut *group[slot[cell[node as usize] as usize]];
            for (x, y) in sums[..s].iter_mut().zip(&rec[lay.v()..]) {
                *x += y;
            }
            // Rows are contiguous in the record and in the sums: a of every row, then b.
            for (x, y) in sums[s..s + 2 * nrs].iter_mut().zip(&rec[lay.a(0)..]) {
                *x += y;
            }
            if !bins.is_empty() {
                let ce = &mut sums[s + 2 * nrs..];
                for (sc, &kj) in bins[u * s..(u + 1) * s].iter().enumerate() {
                    if kj != u32::MAX {
                        ce[kj as usize * s + sc] += rec[lay.ton() + sc];
                    }
                }
            }
        }
    });
}

fn solve_master(
    m: &Model,
    pairs: &[(u32, u32)],
    cell_t: &[usize],
    sums: &[f64],
    eta: &EtaBox,
    piles: Option<&Relaxation>,
) -> Result<(Master, RowIndex)> {
    let (s, rs) = (m.s, m.nr * m.s);
    let ncells = cell_t.len();
    let mut lp = LpModel::new(Sense::Maximize);
    for _ in pairs {
        lp.add_row(f64::NEG_INFINITY, 0.0, &[])?;
    }
    let idx = side_rows(m, &mut lp)?;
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
        let (b, ce) = rest.split_at(rs);
        let obj = first_stage_entries(m, &idx.up, &idx.lo, &idx.cv, cell_t[k], v, a, b, &mut e);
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
    second_stage_columns(m, &mut lp, &idx.up, &idx.lo, &idx.cv, &idx.fl, eta)?;
    let piles = match (prows, piles) {
        (Some(rows), Some(rel)) => {
            let cols = pile_columns(m, rel, &mut lp, &rows, &idx.up, &idx.lo, &idx.cv)?;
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
    let sol = SimplexSolver::default().solve(&lp)?;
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

/// Lagrangian node weights `w_{i,t} = g_{i,t} - g_{i,t+1}` of one unit record. `bins` holds the
/// unit's bin per realization (`u32::MAX` for none) and `pi` the link multipliers at
/// `(kj T + t) S + s`; both are empty without stockpiles.
fn price(m: &Model, mult: &Multipliers, rec: &[f64], w: &mut [f64], bins: &[u32], pi: &[f64]) {
    let (tt, s) = (m.tt, m.s);
    let lay = m.layout();
    let mut g_next = 0.0;
    for t in (0..tt).rev() {
        let mut g = 0.0;
        for sc in 0..s {
            let v = rec[lay.v() + sc];
            if v != 0.0 {
                g += ((1.0 - m.lambda) * m.probs[sc] + mult.nu[t * s + sc]) * m.df[t] * v;
            }
        }
        for (sc, &kj) in bins.iter().enumerate() {
            if kj != u32::MAX {
                // x_{i,t} enters the link row f - E <= 0 with minus its tonnes.
                g += pi[(kj as usize * tt + t) * s + sc] * rec[lay.ton() + sc];
            }
        }
        for r in 0..m.nr {
            let q = r * tt + t;
            for sc in 0..s {
                let (a, b) = (rec[lay.a(r) + sc], rec[lay.b(r) + sc]);
                if a == 0.0 && b == 0.0 {
                    continue;
                }
                let j = q * s + sc;
                g -= mult.mu_up[j] * (a - m.gu[q] * b) - mult.mu_lo[j] * (a - m.gl[q] * b);
                // x_t also enters the smooth row of t + 1 with -1.
                if m.smooth[r] && t + 1 < tt {
                    let j1 = j + s;
                    g += mult.mu_up[j1] * a - mult.mu_lo[j1] * a;
                }
            }
        }
        w[t] = g - g_next;
        g_next = g;
    }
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
) -> Result<BzOut> {
    let (n, tt, s, nr) = (m.n, m.tt, m.s, m.nr);
    // Nodes are the (unit, period) pairs at or after each unit's earliest period; without
    // lagged arcs that is every pair, in the order i * T + t.
    let nv = te.gid.len();
    let lay = m.layout();
    let k = lay.k();

    // First partition: period and sign of the expected unit value.
    let mut keys: HashMap<(usize, i8), u32> = HashMap::new();
    let mut cell = vec![0u32; nv];
    let mut cell_t: Vec<usize> = Vec::new();
    for u in 0..nv {
        let g = te.gid[u] as usize;
        let (i, t) = (g / tt, g % tt);
        let sign = if ev[i] > 0.0 {
            1
        } else if ev[i] < 0.0 {
            -1
        } else {
            0
        };
        let next = keys.len() as u32;
        cell[u] = *keys.entry((t, sign)).or_insert_with(|| {
            cell_t.push(t);
            next
        });
    }

    let mut coef = Vec::new();
    let mut dest = Vec::new();
    // Bin of each unit of a chunk per realization, `u32::MAX` for none.
    let mut bins: Vec<u32> = Vec::new();
    let fill_bins = |view: &crate::store::RealizationChunkView<'_>, bins: &mut Vec<u32>| {
        bins.clear();
        if rel.is_some() {
            for u in 0..view.num_units {
                for sc in 0..s {
                    bins.push(
                        m.bin(view, u, sc)
                            .map_or(u32::MAX, |(pk, j)| (pk * m.jmax + j) as u32),
                    );
                }
            }
        }
    };
    let stride = cell_stride(m, rel.is_some());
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
        let mut groups: Vec<Vec<&mut [f64]>> = (0..tt).map(|_| Vec::new()).collect();
        let mut slot = Vec::with_capacity(ncells);
        for (cell_sums, &t) in sums.chunks_exact_mut(stride).zip(&cell_t) {
            slot.push(groups[t].len());
            groups[t].push(cell_sums);
        }
        stream(src, chunk_units, &mut |view| {
            m.chunk(&view, &mut coef, &mut dest);
            fill_bins(&view, &mut bins);
            aggregate(
                m,
                te,
                &cell,
                &slot,
                view.first_unit,
                &coef,
                &bins,
                &mut groups,
            );
            Ok(())
        })?;
        drop(groups);
        let aggregate_s = clock.elapsed().as_secs_f64();
        let clock = Instant::now();
        let pairs = cell_pairs(&te.graph, &cell, ncells);
        let pairs_s = clock.elapsed().as_secs_f64();
        probe::phase("bz_master_simplex");
        let before = [Counter::LpNs, Counter::LpIterations].map(stats::get);
        let clock = Instant::now();
        let (master, idx) = solve_master(m, &pairs, &cell_t, &sums, eta, rel)?;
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
        // Stockpile multipliers: the projected side-row multipliers, the link and capacity
        // duals clamped to their sign, and the free inventory duals.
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

        stream(src, chunk_units, &mut |view| {
            m.chunk(&view, &mut coef, &mut dest);
            fill_bins(&view, &mut bins);
            let (a, b) = (
                view.first_unit * tt,
                (view.first_unit + view.num_units) * tt,
            );
            let span = if bins.is_empty() { 0 } else { s };
            w[a..b]
                .par_chunks_mut(tt)
                .zip(coef.par_chunks(k))
                .enumerate()
                .for_each(|(u, (wu, rec))| {
                    price(m, &mult, rec, wu, &bins[u * span..(u + 1) * span], &pi)
                });
            Ok(())
        })?;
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
        let max_abs = wn.iter().fold(1.0f64, |acc, x| acc.max(x.abs()));
        // Forced extraction: a weight above twice the total absolute weight puts every node
        // of the last period in the maximum closure, which is then the closure with
        // y_{i,T-1} = 1; the weight is taken back out of the bound. It only rises, so most
        // warm starts leave it alone.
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
        // A tighter tie threshold than the solver default keeps the bound tight: every weak root
        // may hold that much excess.
        let tie = 1e-12 * max_abs;
        let warm = forest.is_some();
        if let Some(ws) = &mut forest {
            ws.warm_update_with(&te.graph, &wn, tie)?;
        }
        let ws = match &mut forest {
            Some(ws) => ws,
            none => none.insert(PseudoflowWorkspace::with_tie_threshold(
                &te.graph, &wn, tie,
            )?),
        };
        let record = run_workspace(&te.graph, ws, SelectionRule::LowestLabel, warm)?;
        let mask = ws.closure_mask(&te.graph);
        if forced > 0 {
            let inside = te
                .gid
                .iter()
                .zip(&mask)
                .filter(|&(&g, &k)| k && g as usize % tt + 1 == tt)
                .count();
            if inside != forced {
                return Err(SchedulingError::SolverError(
                    "the forced pricing closure left out a unit that must be mined".into(),
                ));
            }
        }
        bound += ws.flow_bound(&te.graph) - big * forced as f64;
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
                ("pseudoflow_run_s", record.solve_time_s),
                ("pseudoflow_mergers", record.mergers as f64),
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
        let ncells = cell_t.len();
        let mut inside = vec![0u32; ncells];
        let mut size = vec![0u32; ncells];
        for u in 0..nv {
            size[cell[u] as usize] += 1;
            if mask[u] {
                inside[cell[u] as usize] += 1;
            }
        }
        let mut new_id = vec![u32::MAX; ncells];
        for c in 0..ncells {
            if inside[c] > 0 && inside[c] < size[c] {
                new_id[c] = cell_t.len() as u32;
                cell_t.push(cell_t[c]);
            }
        }
        if cell_t.len() == ncells {
            converged = true;
            break;
        }
        for u in 0..nv {
            let c = cell[u] as usize;
            if new_id[c] != u32::MAX && !mask[u] {
                cell[u] = new_id[c];
            }
        }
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
