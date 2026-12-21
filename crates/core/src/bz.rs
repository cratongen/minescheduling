//! Bienstock-Zuckerberg decomposition of the LP relaxation of the cumulative PCPSP.
//!
//! The LP is `max sum c_{i,t} y_{i,t}` over the time-expanded closure polytope
//! (`y_{i,t} <= y_{j,t}` on precedence arcs, `y_{i,t-1} <= y_{i,t}`, `0 <= y <= 1`) with the
//! periodic side rows `sum_i q_{r,i} (y_{i,t} - y_{i,t-1}) <= U_{r,t}`. A hard lower bound
//! `L_{r,t}` enters as `z_{r,t} - sum_i q_{r,i} (y_{i,t} - y_{i,t-1}) <= 0` with
//! `0 <= z_{r,t} <= L_{r,t}` and objective term `M_{r,t} (z_{r,t} - L_{r,t})`, so every side row
//! is `<=` with a non-negative right-hand side and `y = 0, z = 0` is always feasible.
//!
//! Each iteration solves a restricted master in which `y` is constant on the cells of a
//! partition of the time-expanded nodes (a lower bound on the LP), prices the side-row duals
//! into node weights, and solves the maximum-weight closure with pseudoflow (an upper bound by
//! Lagrangian duality). The closure splits every cell it cuts. When no cell splits, the two
//! bounds meet. A partition that outgrows `consolidate_above` is merged along the basis of the
//! master (`consolidate`) before the split. Pricing starts from the flow of the iteration
//! before; the bound is read from the flow itself (`PseudoflowWorkspace::flow_bound`), so it
//! holds whatever the warm starts did to the rounding. `solve_bz_contracted` prices on a
//! smaller graph with the same maximum closure (`sequenced::SplitContraction`).

use std::collections::HashMap;
use std::time::Instant;

use mineplanning_solver::pseudoflow::run_workspace;
use mineplanning_solver::stats::{self, Counter};
use mineplanning_solver::{
    Basis, LpModel, LpStatus, PrecedenceGraph, PseudoflowWorkspace, SelectionRule, Sense,
    SimplexSolver, VarStatus,
};
use rayon::prelude::*;

use crate::error::{Result, SchedulingError, check_pos, invalid};
use crate::probe;
use crate::problem::Problem;
use crate::sequenced::SplitContraction;

const NONE: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BzSettings {
    /// Stop when `(UB - LB) / max(1, |UB|) <= rel_tol`.
    pub rel_tol: f64,
    pub max_iters: usize,
    /// Partition size above which an iteration that raised the lower bound merges the cells
    /// its solution ties together. Merging keeps the master small and costs iterations,
    /// because later closures cut some cells again. Any value gives the same LP optimum.
    pub consolidate_above: usize,
}

impl Default for BzSettings {
    fn default() -> Self {
        Self {
            rel_tol: 1e-6,
            max_iters: 200,
            consolidate_above: 200,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BzResult {
    /// Cumulative LP fractions, indexed `i * T + t`.
    pub y_lp: Vec<f64>,
    /// Certified upper bound on the LP optimum (and so on every integer schedule).
    pub lp_upper_bound: f64,
    /// Objective of the last restricted master, a lower bound on the LP optimum.
    pub master_lower_bound: f64,
    /// Upper side-row multipliers at the best bound, indexed `r * T + t`.
    pub dual_multipliers: Vec<f64>,
    pub iterations: usize,
    pub cells: usize,
}

/// Time-expanded precedence graph over the nodes `(i, t)` with `t >= earliest[i]`.
pub struct TimeExpandedGraph {
    pub num_blocks: usize,
    pub num_periods: usize,
    /// Node id of `(i, t)` at `i * T + t`, or `u32::MAX` before the unit's earliest period.
    pub node_of: Vec<u32>,
    /// `i * T + t` of each node.
    pub gid: Vec<u32>,
    pub graph: PrecedenceGraph,
}

/// Nodes and arcs of the time-expanded graph, without building it.
pub fn time_expanded_size(p: &Problem) -> (u64, u64) {
    let tt = p.t();
    let mut nodes = 0u64;
    let mut arcs = 0u64;
    for i in 0..p.n() {
        let live = tt.saturating_sub(p.earliest[i]) as u64;
        nodes += live;
        arcs += live * p.graph.predecessors(i as u32).len() as u64 + live.saturating_sub(1);
    }
    (nodes, arcs + p.cuts.len() as u64)
}

impl TimeExpandedGraph {
    pub fn build(p: &Problem) -> Result<Self> {
        Self::build_spanned(p, &[])
    }

    /// As `build`, with an arc from `(first, t)` to `(last, t + 1)` for every pair of `spans`:
    /// a unit `first` mined by period `t` needs the unit `last` mined by `t + 1`.
    pub fn build_spanned(p: &Problem, spans: &[(u32, u32)]) -> Result<Self> {
        probe::phase("time_expanded_graph");
        let clock = Instant::now();
        let (n, tt) = (p.n(), p.t());
        if n * tt > u32::MAX as usize - 1 {
            return Err(invalid(format!(
                "{n} units x {tt} periods exceed the u32 node ids of the time-expanded graph"
            )));
        }
        let mut node_of = vec![NONE; n * tt];
        let mut gid = Vec::new();
        for i in 0..n {
            for t in p.earliest[i]..tt {
                node_of[i * tt + t] = gid.len() as u32;
                gid.push((i * tt + t) as u32);
            }
        }
        let mut arcs = Vec::new();
        for i in 0..n {
            for t in p.earliest[i]..tt {
                let u = node_of[i * tt + t];
                // t >= earliest[i] >= earliest[j] + off, so node (j, t - off) exists.
                for (j, off) in p.lagged_predecessors(i) {
                    arcs.push((u, node_of[j * tt + t - off]));
                }
                if t + 1 < tt {
                    arcs.push((u, node_of[i * tt + t + 1]));
                }
            }
        }
        for &(first, last) in spans {
            let (first, last) = (first as usize, last as usize);
            if p.earliest[last] > p.earliest[first] {
                return Err(invalid(format!(
                    "unit {last} opens after unit {first}, which it must follow within a period"
                )));
            }
            for t in p.earliest[first]..tt.saturating_sub(1) {
                arcs.push((node_of[first * tt + t], node_of[last * tt + t + 1]));
            }
        }
        for c in &p.cuts {
            arcs.push((
                node_of[c.unit as usize * tt + c.period as usize],
                node_of[c.needs as usize * tt + c.by as usize],
            ));
        }
        let arcs_s = clock.elapsed().as_secs_f64();
        let graph = PrecedenceGraph::from_arcs(gid.len() as u32, arcs)?;
        probe::emit(
            "time_expanded_graph",
            &[
                ("seconds", clock.elapsed().as_secs_f64()),
                ("arc_list_s", arcs_s),
                ("nodes", gid.len() as f64),
                ("arcs", graph.n_arcs() as f64),
            ],
        );
        Ok(Self {
            num_blocks: n,
            num_periods: tt,
            node_of,
            gid,
            graph,
        })
    }
}

/// Distinct pairs `(cell[u], cell[v])` of different cells over the arcs `(u, v)`, sorted. The
/// nodes are grouped by cell first, so a stamp per cell removes the repeats without a sort of
/// the arcs. The cells run in parallel and come back in order.
pub fn cell_pairs(graph: &PrecedenceGraph, cell: &[u32], ncells: usize) -> Vec<(u32, u32)> {
    let mut start = vec![0usize; ncells + 1];
    for &c in cell {
        start[c as usize + 1] += 1;
    }
    for c in 0..ncells {
        start[c + 1] += start[c];
    }
    let mut at = start.clone();
    let mut nodes = vec![0u32; cell.len()];
    for (u, &c) in cell.iter().enumerate() {
        nodes[at[c as usize]] = u as u32;
        at[c as usize] += 1;
    }
    let rows: Vec<Vec<(u32, u32)>> = (0..ncells as u32)
        .into_par_iter()
        .map_init(
            || vec![NONE; ncells],
            |seen, a| {
                let mut row = Vec::new();
                for &u in &nodes[start[a as usize]..start[a as usize + 1]] {
                    for &v in graph.predecessors(u) {
                        let b = cell[v as usize];
                        if b != a && seen[b as usize] != a {
                            seen[b as usize] = a;
                            row.push((a, b));
                        }
                    }
                }
                row.sort_unstable();
                row
            },
        )
        .collect();
    rows.concat()
}

/// Merges the cells that the optimal basis of a restricted master ties together, as in step 6
/// of Bienstock and Zuckerberg (2015): within a period, the non-basic cells at each bound, and
/// the cells joined by a precedence row whose logical is non-basic. The master solution is
/// constant on every merged cell, so the next master still holds it and the lower bound cannot
/// fall. The precedence rows are the first rows of the master (`pairs`) and the cells its first
/// columns (`cell_t` holds their periods, `alpha` their values). New cells are numbered by
/// their first old cell.
///
/// Runs only above `above` cells, and only when `objective` rose since the last merge
/// (`merged_at`): without a rise the partition only grows, so a degenerate master cannot cycle
/// through partitions.
pub fn consolidate(
    cell: &mut [u32],
    cell_t: &mut Vec<usize>,
    alpha: &[f64],
    pairs: &[(u32, u32)],
    basis: Option<&Basis>,
    above: usize,
    objective: f64,
    merged_at: &mut f64,
) {
    let Some(basis) = basis else { return };
    let ncells = cell_t.len();
    if ncells <= above || objective <= *merged_at + 1e-9 * objective.abs().max(1.0) {
        return;
    }
    *merged_at = objective;
    fn root(up: &mut [u32], mut c: u32) -> u32 {
        while up[c as usize] != c {
            up[c as usize] = up[up[c as usize] as usize];
            c = up[c as usize];
        }
        c
    }
    // Exactly one entry per row is basic, and the rows follow the columns.
    let m = basis
        .status
        .iter()
        .filter(|&&s| s == VarStatus::Basic)
        .count();
    let rows = basis.status.len() - m;
    let mut up: Vec<u32> = (0..ncells as u32).collect();
    let join = |up: &mut [u32], a: u32, b: u32| {
        let (a, b) = (root(up, a), root(up, b));
        up[a.max(b) as usize] = a.min(b);
    };
    let mut at_bound: HashMap<(usize, bool), u32> = HashMap::new();
    for c in 0..ncells {
        if basis.status[c] != VarStatus::Basic {
            let first = *at_bound
                .entry((cell_t[c], alpha[c] >= 0.5))
                .or_insert(c as u32);
            join(&mut up, first, c as u32);
        }
    }
    for (k, &(a, b)) in pairs.iter().enumerate() {
        if basis.status[rows + k] != VarStatus::Basic && cell_t[a as usize] == cell_t[b as usize] {
            join(&mut up, a, b);
        }
    }
    let mut id = vec![NONE; ncells];
    let mut periods = Vec::new();
    for c in 0..ncells {
        let r = root(&mut up, c as u32) as usize;
        if r == c {
            id[c] = periods.len() as u32;
            periods.push(cell_t[c]);
        } else {
            id[c] = id[r];
        }
    }
    for c in cell.iter_mut() {
        *c = id[*c as usize];
    }
    *cell_t = periods;
}

struct LowerRow {
    r: usize,
    t: usize,
    bound: f64,
    penalty: f64,
}

struct Master {
    alpha: Vec<f64>,
    pairs: Vec<(u32, u32)>,
    basis: Option<Basis>,
    objective: f64,
    mu: Vec<f64>,
    nu: Vec<f64>,
    /// Probe readings: seconds of the pair scan, of the rest of the build and of the simplex,
    /// the number of pairs, then the size of the LP and its pivots.
    timing: [f64; 9],
}

struct Rows {
    upper: Vec<(usize, usize)>,
    lower: Vec<LowerRow>,
    up_idx: Vec<usize>,
    low_idx: Vec<usize>,
}

fn side_rows(p: &Problem) -> Rows {
    let tt = p.t();
    let nr = p.rows.len();
    let mut upper = Vec::new();
    let mut lower = Vec::new();
    let mut up_idx = vec![usize::MAX; nr * tt];
    let mut low_idx = vec![usize::MAX; nr * tt];
    for (r, row) in p.rows.iter().enumerate() {
        // Phase-I weight: far above the value any unit of consumption can buy.
        let mut ratio: f64 = 1.0;
        for i in 0..p.n() {
            if p.earliest[i] < tt && row.q[i] > 0.0 {
                ratio = ratio.max(p.value[i].abs() / row.q[i]);
            }
        }
        for t in 0..tt {
            if row.upper[t].is_finite() {
                up_idx[r * tt + t] = upper.len();
                upper.push((r, t));
            }
            if row.lower[t] > 0.0 {
                low_idx[r * tt + t] = lower.len();
                lower.push(LowerRow {
                    r,
                    t,
                    bound: row.lower[t],
                    penalty: 1e3 * ratio,
                });
            }
        }
    }
    Rows {
        upper,
        lower,
        up_idx,
        low_idx,
    }
}

fn solve_master(
    p: &Problem,
    te: &TimeExpandedGraph,
    rows: &Rows,
    c: &[f64],
    cell: &[u32],
    ncells: usize,
) -> Result<Master> {
    let clock = Instant::now();
    let tt = p.t();
    let nr = p.rows.len();
    let nv = te.gid.len();
    let pairs = cell_pairs(&te.graph, cell, ncells);
    let pairs_s = clock.elapsed().as_secs_f64();
    let nup = rows.upper.len();
    let nside = nup + rows.lower.len();
    let mut obj = vec![0.0; ncells];
    let mut coef = vec![0.0; ncells * nside];
    for u in 0..nv {
        let g = te.gid[u] as usize;
        let (i, t) = (g / tt, g % tt);
        let k = cell[u] as usize;
        obj[k] += c[u];
        for r in 0..nr {
            let q = p.rows[r].q[i];
            if q == 0.0 {
                continue;
            }
            for (at, sign) in [(r * tt + t, 1.0), (r * tt + t + 1, -1.0)] {
                if sign < 0.0 && t + 1 == tt {
                    break;
                }
                if rows.up_idx[at] != usize::MAX {
                    coef[k * nside + rows.up_idx[at]] += sign * q;
                }
                if rows.low_idx[at] != usize::MAX {
                    coef[k * nside + nup + rows.low_idx[at]] -= sign * q;
                }
            }
        }
    }
    let mut lp = LpModel::new(Sense::Maximize);
    for _ in &pairs {
        lp.add_row(f64::NEG_INFINITY, 0.0, &[])?;
    }
    for &(r, t) in &rows.upper {
        lp.add_row(f64::NEG_INFINITY, p.rows[r].upper[t], &[])?;
    }
    for _ in &rows.lower {
        lp.add_row(f64::NEG_INFINITY, 0.0, &[])?;
    }
    let np = pairs.len();
    let mut entries: Vec<Vec<(usize, f64)>> = vec![Vec::new(); ncells];
    for (row, &(a, b)) in pairs.iter().enumerate() {
        entries[a as usize].push((row, 1.0));
        entries[b as usize].push((row, -1.0));
    }
    for k in 0..ncells {
        for s in 0..nside {
            let v = coef[k * nside + s];
            if v != 0.0 {
                entries[k].push((np + s, v));
            }
        }
        lp.add_col_with(obj[k], 0.0, 1.0, &entries[k])?;
    }
    for (s, low) in rows.lower.iter().enumerate() {
        lp.add_col_with(low.penalty, 0.0, low.bound, &[(np + nup + s, 1.0)])?;
    }
    let build_s = clock.elapsed().as_secs_f64() - pairs_s;
    probe::phase("bz_master_simplex");
    let refactorizations = stats::get(Counter::LpRefactorizations);
    let clock = Instant::now();
    let sol = SimplexSolver::default().solve(&lp)?;
    let timing = [
        pairs_s,
        build_s,
        clock.elapsed().as_secs_f64(),
        np as f64,
        lp.num_rows() as f64,
        lp.num_cols() as f64,
        (0..lp.num_cols())
            .map(|j| lp.column(j).len())
            .sum::<usize>() as f64,
        sol.iterations as f64,
        (stats::get(Counter::LpRefactorizations) - refactorizations) as f64,
    ];
    if sol.status != LpStatus::Optimal {
        return Err(SchedulingError::SolverError(format!(
            "the Bienstock-Zuckerberg master LP ended {}",
            sol.status.as_str()
        )));
    }
    let mut mu = vec![0.0; nr * tt];
    let mut nu = vec![0.0; nr * tt];
    for (s, &(r, t)) in rows.upper.iter().enumerate() {
        mu[r * tt + t] = sol.row_duals[np + s].max(0.0);
    }
    for (s, low) in rows.lower.iter().enumerate() {
        nu[low.r * tt + low.t] = sol.row_duals[np + nup + s].max(0.0);
    }
    let penalty_const: f64 = rows.lower.iter().map(|l| l.penalty * l.bound).sum();
    Ok(Master {
        alpha: sol.x[..ncells].iter().map(|a| a.clamp(0.0, 1.0)).collect(),
        pairs,
        basis: sol.basis,
        objective: sol.objective - penalty_const,
        mu,
        nu,
        timing,
    })
}

/// Result of one warm-started maximum-closure pricing solve.
pub struct PricingResult {
    pub mask: Vec<bool>,
    pub flow_bound: f64,
    pub init_s: f64,
    pub run_s: f64,
    pub mergers: u64,
    pub mask_and_bound_s: f64,
}

/// Solves the maximum-weight closure of `graph` under `weights`, warm-starting `forest`.
/// Uses a tight tie threshold (`1e-12 * max_abs`) so the returned `flow_bound` stays sharp.
pub fn run_pricing(
    graph: &PrecedenceGraph,
    weights: &[f64],
    forest: &mut Option<PseudoflowWorkspace>,
) -> Result<PricingResult> {
    let clock = Instant::now();
    let max_abs = weights.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
    let tie = 1e-12 * max_abs;
    let warm = forest.is_some();
    let ws = match forest {
        Some(ws) => {
            ws.warm_update_with(graph, weights, tie)?;
            ws
        }
        none => none.insert(PseudoflowWorkspace::with_tie_threshold(
            graph, weights, tie,
        )?),
    };
    let init_s = clock.elapsed().as_secs_f64();
    let record = run_workspace(graph, ws, SelectionRule::LowestLabel, warm)?;
    let clock = Instant::now();
    let mask = ws.closure_mask(graph);
    let flow_bound = ws.flow_bound(graph);
    Ok(PricingResult {
        mask,
        flow_bound,
        init_s,
        run_s: record.solve_time_s,
        mergers: record.mergers as u64,
        mask_and_bound_s: clock.elapsed().as_secs_f64(),
    })
}

/// Splits every cell cut by `inside`, keeping `cell_t` aligned. Returns whether any cell split.
pub fn split_cells(cell: &mut [u32], cell_t: &mut Vec<usize>, inside: &[bool]) -> bool {
    let ncells = cell_t.len();
    let mut seen = vec![[false; 2]; ncells];
    for (&c, &k) in cell.iter().zip(inside) {
        seen[c as usize][usize::from(k)] = true;
    }
    let mut new_id = vec![NONE; ncells];
    for c in 0..ncells {
        if seen[c] == [true, true] {
            new_id[c] = cell_t.len() as u32;
            cell_t.push(cell_t[c]);
        }
    }
    if cell_t.len() == ncells {
        return false;
    }
    for (c, &k) in cell.iter_mut().zip(inside) {
        if !k && new_id[*c as usize] != NONE {
            *c = new_id[*c as usize];
        }
    }
    true
}

/// Solves the LP relaxation of `p` by Bienstock-Zuckerberg decomposition.
pub fn solve_bz(p: &Problem, te: &TimeExpandedGraph, settings: &BzSettings) -> Result<BzResult> {
    solve_bz_contracted(p, te, settings, None)
}

/// As `solve_bz`, pricing on the contracted graph of `contraction` when there is one. Its
/// maximum closure has the weight of the maximum closure of `te` and lifts to it, so the master,
/// the partition and both bounds are those of the uncontracted run.
pub fn solve_bz_contracted(
    p: &Problem,
    te: &TimeExpandedGraph,
    settings: &BzSettings,
    mut contraction: Option<&mut SplitContraction>,
) -> Result<BzResult> {
    check_pos(settings.rel_tol, "bz_rel_tol")?;
    if settings.max_iters == 0 {
        return Err(invalid("bz_max_iters must be at least 1"));
    }
    let (n, tt, nr, nv) = (p.n(), p.t(), p.rows.len(), te.gid.len());
    let rows = side_rows(p);
    let c: Vec<f64> = te
        .gid
        .iter()
        .map(|&g| p.cumulative_coefficient(g as usize / tt, g as usize % tt))
        .collect();

    // First partition: period and sign of the unit value. The pricing closures find the cells
    // that matter; a finer start (by bench) only adds rows to every master.
    let mut keys: HashMap<(usize, i8), u32> = HashMap::new();
    let mut cell = vec![0u32; nv];
    // Period of each cell; a cell never leaves its period.
    let mut cell_t: Vec<usize> = Vec::new();
    for u in 0..nv {
        let (i, t) = (te.gid[u] as usize / tt, te.gid[u] as usize % tt);
        let sign = (p.value[i] > 0.0) as i8 - (p.value[i] < 0.0) as i8;
        let next = keys.len() as u32;
        cell[u] = *keys.entry((t, sign)).or_insert_with(|| {
            cell_t.push(t);
            next
        });
    }

    let mut ub = f64::INFINITY;
    let mut best_mu = vec![0.0; nr * tt];
    let mut lb = f64::NEG_INFINITY;
    let mut y_nodes = vec![0.0; nv];
    let mut iterations = 0;
    let mut w = vec![0.0; nv];
    let mut forest: Option<PseudoflowWorkspace> = None;
    let mut split_s = 0.0;
    let mut merged_at = f64::NEG_INFINITY;
    loop {
        iterations += 1;
        let ncells = cell_t.len();
        let master = if nv == 0 {
            Master {
                alpha: Vec::new(),
                pairs: Vec::new(),
                basis: None,
                objective: 0.0,
                mu: vec![0.0; nr * tt],
                nu: vec![0.0; nr * tt],
                timing: [0.0; 9],
            }
        } else {
            probe::phase("bz_master_build");
            solve_master(p, te, &rows, &c, &cell, ncells)?
        };
        probe::phase("bz_pricing");
        let clock = Instant::now();
        debug_assert!(
            master.objective >= lb - 1e-6 * lb.abs().max(1.0),
            "the master lower bound fell from {lb} to {}",
            master.objective
        );
        lb = master.objective;
        for u in 0..nv {
            y_nodes[u] = master.alpha[cell[u] as usize];
        }

        // Lagrangian pricing: w_{i,t} = c_{i,t} - sum_r q_{r,i} (mu_{r,t} - mu_{r,t+1}) + (same for nu).
        for u in 0..nv {
            let (i, t) = (te.gid[u] as usize / tt, te.gid[u] as usize % tt);
            let mut wu = c[u];
            for r in 0..nr {
                let q = p.rows[r].q[i];
                if q == 0.0 {
                    continue;
                }
                let k = r * tt + t;
                let (mu_next, nu_next) = if t + 1 < tt {
                    (master.mu[k + 1], master.nu[k + 1])
                } else {
                    (0.0, 0.0)
                };
                wu -= q * (master.mu[k] - mu_next);
                wu += q * (master.nu[k] - nu_next);
            }
            w[u] = wu;
        }
        let mut bound = p.pit_slack;
        for &(r, t) in &rows.upper {
            bound += master.mu[r * tt + t] * p.rows[r].upper[t];
        }
        for low in &rows.lower {
            // max over z in [0, L] of (M - nu) z, minus M L, without the cancellation.
            bound -= master.nu[low.r * tt + low.t].min(low.penalty) * low.bound;
        }
        let weights_s = clock.elapsed().as_secs_f64();
        let clock = Instant::now();
        let mut pseudoflow = [0.0; 4];
        let mask = if nv == 0 {
            Vec::new()
        } else {
            if let Some(c) = contraction.as_deref_mut() {
                c.price(te, &w);
            }
            let (graph, weights) = match contraction.as_deref() {
                Some(c) => (&c.graph, &c.weights[..]),
                None => (&te.graph, &w[..]),
            };
            let pr = run_pricing(graph, weights, &mut forest)?;
            pseudoflow = [pr.init_s, pr.run_s, pr.mergers as f64, pr.mask_and_bound_s];
            bound += pr.flow_bound;
            match contraction.as_deref() {
                Some(c) => c.lift(te, &pr.mask),
                None => pr.mask,
            }
        };
        if bound < ub {
            ub = bound;
            best_mu.clone_from(&master.mu);
        }
        let [
            pairs_s,
            build_s,
            simplex_s,
            pair_rows,
            lp_rows,
            lp_cols,
            lp_nonzeros,
            pivots,
            refactorizations,
        ] = master.timing;
        probe::emit(
            "bz_iteration",
            &[
                ("iteration", iterations as f64),
                ("cells", ncells as f64),
                ("previous_split_s", split_s),
                ("master_pair_rows", pair_rows),
                ("master_rows", lp_rows),
                ("master_cols", lp_cols),
                ("master_nonzeros", lp_nonzeros),
                ("master_pairs_s", pairs_s),
                ("master_build_s", build_s),
                ("master_simplex_s", simplex_s),
                ("master_simplex_iterations", pivots),
                ("master_refactorizations", refactorizations),
                ("pricing_weights_s", weights_s),
                ("pricing_pseudoflow_s", clock.elapsed().as_secs_f64()),
                ("pseudoflow_init_s", pseudoflow[0]),
                ("pseudoflow_run_s", pseudoflow[1]),
                ("pseudoflow_mergers", pseudoflow[2]),
                ("closure_mask_and_bound_s", pseudoflow[3]),
                ("closure_nodes", mask.iter().filter(|&&k| k).count() as f64),
                ("lower_bound", lb),
                ("pricing_bound", bound),
                ("upper_bound", ub),
            ],
        );
        if (ub - lb) / ub.abs().max(1.0) <= settings.rel_tol || iterations >= settings.max_iters {
            break;
        }
        let clock = Instant::now();
        consolidate(
            &mut cell,
            &mut cell_t,
            &master.alpha,
            &master.pairs,
            master.basis.as_ref(),
            settings.consolidate_above,
            lb,
            &mut merged_at,
        );
        if !split_cells(&mut cell, &mut cell_t, &mask) {
            break;
        }
        split_s = clock.elapsed().as_secs_f64();
    }
    let mut y_lp = vec![0.0; n * tt];
    for u in 0..nv {
        y_lp[te.gid[u] as usize] = y_nodes[u];
    }
    Ok(BzResult {
        y_lp,
        lp_upper_bound: ub.max(lb),
        master_lower_bound: lb,
        dual_multipliers: best_mu,
        iterations,
        cells: cell_t.len(),
    })
}
