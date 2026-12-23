//! Bienstock-Zuckerberg decomposition of the LP relaxation of the cumulative CPIT.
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
    /// Unit `i` of each node (avoids `gid[u] / T`).
    pub(crate) block_of: Vec<u32>,
    /// Period `t` of each node (avoids `gid[u] % T`).
    pub(crate) period_of: Vec<u32>,
    /// Contiguous live block spans `(block_i, node_start, earliest_i)`.
    pub(crate) block_spans: Vec<(u32, u32, u32)>,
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
        let clock = probe::enabled().then(Instant::now);
        let (n, tt) = (p.n(), p.t());
        if n * tt > u32::MAX as usize - 1 {
            return Err(invalid(format!(
                "{n} units x {tt} periods exceed the u32 node ids of the time-expanded graph"
            )));
        }
        let mut node_of = vec![NONE; n * tt];
        let nv_est: usize = (0..n).map(|i| tt.saturating_sub(p.earliest[i])).sum();
        let mut gid = Vec::with_capacity(nv_est);
        let mut block_of = Vec::with_capacity(nv_est);
        let mut period_of = Vec::with_capacity(nv_est);
        let mut block_spans = Vec::with_capacity(n);

        if spans.is_empty() {
            // Reverse topological order (outer) x ascending period (inner): every predecessor of
            // node `u` has a strictly larger node id, enabling `PrecedenceGraph::from_ascending_lists`.
            for &i_u32 in p.order.iter().rev() {
                let i = i_u32 as usize;
                let e0 = p.earliest[i];
                if e0 >= tt {
                    continue;
                }
                let u_start = gid.len() as u32;
                block_spans.push((i_u32, u_start, e0 as u32));
                let row_off = i * tt;
                for t in e0..tt {
                    node_of[row_off + t] = gid.len() as u32;
                    gid.push((row_off + t) as u32);
                    block_of.push(i_u32);
                    period_of.push(t as u32);
                }
            }
            let nv = gid.len();
            let cuts_ascending = p.cuts.iter().all(|c| {
                let uf = node_of[c.unit as usize * tt + c.period as usize];
                let ut = node_of[c.needs as usize * tt + c.by as usize];
                uf != NONE && ut != NONE && ut > uf
            });
            let (graph, arcs_s) = if cuts_ascending {
                let mut cut_pairs: Vec<(u32, u32)> = p
                    .cuts
                    .iter()
                    .map(|c| {
                        (
                            node_of[c.unit as usize * tt + c.period as usize],
                            node_of[c.needs as usize * tt + c.by as usize],
                        )
                    })
                    .collect();
                cut_pairs.sort_unstable();
                cut_pairs.dedup();
                let no_offset = p.offset.is_empty();
                let build_chunk = |chunk: &[(u32, u32, u32)]| -> (Vec<u32>, Vec<u32>) {
                    let n_nodes_chunk: usize =
                        chunk.iter().map(|&(_, _, e0)| tt - e0 as usize).sum();
                    let mut lengths = Vec::with_capacity(n_nodes_chunk);
                    let mut targets = Vec::new();
                    let mut tmp = Vec::new();
                    for &(i_u32, u_start, e0_u32) in chunk {
                        let i = i_u32 as usize;
                        let e0 = e0_u32 as usize;
                        let preds = p.graph.predecessors(i_u32);
                        for t in e0..tt {
                            let u = u_start + (t - e0) as u32;
                            tmp.clear();
                            if t + 1 < tt {
                                tmp.push(u + 1);
                            }
                            if no_offset {
                                for &j in preds {
                                    tmp.push(node_of[j as usize * tt + t]);
                                }
                            } else {
                                for (j, off) in p.lagged_predecessors(i) {
                                    tmp.push(node_of[j * tt + t - off]);
                                }
                            }
                            if !cut_pairs.is_empty() {
                                let lo = cut_pairs.partition_point(|&(uf, _)| uf < u);
                                for &(uf, ut) in &cut_pairs[lo..] {
                                    if uf != u {
                                        break;
                                    }
                                    tmp.push(ut);
                                }
                            }
                            tmp.sort_unstable();
                            tmp.dedup();
                            lengths.push(tmp.len() as u32);
                            targets.extend_from_slice(&tmp);
                        }
                    }
                    (lengths, targets)
                };
                const BUILD_SPAN_CHUNK: usize = 1024;
                let lists: Vec<(Vec<u32>, Vec<u32>)> = if block_spans.len() < BUILD_SPAN_CHUNK {
                    if block_spans.is_empty() {
                        Vec::new()
                    } else {
                        vec![build_chunk(&block_spans)]
                    }
                } else {
                    block_spans
                        .par_chunks(BUILD_SPAN_CHUNK)
                        .map(build_chunk)
                        .collect()
                };
                let arcs_s = clock.map_or(0.0, |c| c.elapsed().as_secs_f64());
                let g = PrecedenceGraph::from_ascending_lists(nv as u32, lists, None)?;
                (g, arcs_s)
            } else {
                let mut arcs = Vec::new();
                for &(i_u32, u_start, e0_u32) in &block_spans {
                    let i = i_u32 as usize;
                    let e0 = e0_u32 as usize;
                    for t in e0..tt {
                        let u = u_start + (t - e0) as u32;
                        for (j, off) in p.lagged_predecessors(i) {
                            arcs.push((u, node_of[j * tt + t - off]));
                        }
                        if t + 1 < tt {
                            arcs.push((u, u + 1));
                        }
                    }
                }
                for c in &p.cuts {
                    arcs.push((
                        node_of[c.unit as usize * tt + c.period as usize],
                        node_of[c.needs as usize * tt + c.by as usize],
                    ));
                }
                let arcs_s = clock.map_or(0.0, |c| c.elapsed().as_secs_f64());
                let g = PrecedenceGraph::from_arcs(nv as u32, arcs)?;
                (g, arcs_s)
            };
            if let Some(c) = clock {
                probe::emit(
                    "time_expanded_graph",
                    &[
                        ("seconds", c.elapsed().as_secs_f64()),
                        ("arc_list_s", arcs_s),
                        ("nodes", nv as f64),
                        ("arcs", graph.n_arcs() as f64),
                    ],
                );
            }
            return Ok(Self {
                num_blocks: n,
                num_periods: tt,
                node_of,
                gid,
                graph,
                block_of,
                period_of,
                block_spans,
            });
        }

        for i in 0..n {
            let e0 = p.earliest[i];
            if e0 >= tt {
                continue;
            }
            let u_start = gid.len() as u32;
            block_spans.push((i as u32, u_start, e0 as u32));
            let row_off = i * tt;
            for t in e0..tt {
                node_of[row_off + t] = gid.len() as u32;
                gid.push((row_off + t) as u32);
                block_of.push(i as u32);
                period_of.push(t as u32);
            }
        }
        let mut arcs = Vec::new();
        for &(i_u32, u_start, e0_u32) in &block_spans {
            let i = i_u32 as usize;
            let e0 = e0_u32 as usize;
            for t in e0..tt {
                let u = u_start + (t - e0) as u32;
                // t >= earliest[i] >= earliest[j] + off, so node (j, t - off) exists.
                for (j, off) in p.lagged_predecessors(i) {
                    arcs.push((u, node_of[j * tt + t - off]));
                }
                if t + 1 < tt {
                    arcs.push((u, u + 1));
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
        let arcs_s = clock.map_or(0.0, |c| c.elapsed().as_secs_f64());
        let graph = PrecedenceGraph::from_arcs(gid.len() as u32, arcs)?;
        if let Some(c) = clock {
            probe::emit(
                "time_expanded_graph",
                &[
                    ("seconds", c.elapsed().as_secs_f64()),
                    ("arc_list_s", arcs_s),
                    ("nodes", gid.len() as f64),
                    ("arcs", graph.n_arcs() as f64),
                ],
            );
        }
        Ok(Self {
            num_blocks: n,
            num_periods: tt,
            node_of,
            gid,
            graph,
            block_of,
            period_of,
            block_spans,
        })
    }
}

/// Distinct pairs `(cell[u], cell[v])` of different cells over the arcs `(u, v)`, sorted.
/// Partitioned across fixed node chunks so large cells cannot starve worker threads.
pub fn cell_pairs(graph: &PrecedenceGraph, cell: &[u32], ncells: usize) -> Vec<(u32, u32)> {
    let nv = cell.len();
    if ncells == 0 || nv == 0 {
        return Vec::new();
    }
    const NODE_CHUNK: usize = 8_192;
    if ncells <= 2048 {
        let words = ncells.div_ceil(64);
        let fill_chunk = |bits: &mut [u64], start: usize, end: usize| {
            for u in start..end {
                let a = cell[u] as usize;
                let row_off = a * words;
                for &v in graph.predecessors(u as u32) {
                    let b = cell[v as usize] as usize;
                    if b != a {
                        bits[row_off + (b >> 6)] |= 1u64 << (b & 63);
                    }
                }
            }
        };
        let bits = if nv < NODE_CHUNK {
            let mut bits = vec![0u64; ncells * words];
            fill_chunk(&mut bits, 0, nv);
            bits
        } else {
            let n_chunks = nv.div_ceil(NODE_CHUNK);
            (0..n_chunks)
                .into_par_iter()
                .fold(
                    || vec![0u64; ncells * words],
                    |mut bits, c| {
                        let start = c * NODE_CHUNK;
                        let end = (start + NODE_CHUNK).min(nv);
                        fill_chunk(&mut bits, start, end);
                        bits
                    },
                )
                .reduce(
                    || vec![0u64; ncells * words],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(&b) {
                            *x |= *y;
                        }
                        a
                    },
                )
        };
        let mut pairs = Vec::new();
        for a in 0..ncells {
            let row_off = a * words;
            for w in 0..words {
                let mut word = bits[row_off + w];
                while word != 0 {
                    let bit = word.trailing_zeros() as usize;
                    pairs.push((a as u32, ((w << 6) + bit) as u32));
                    word &= word - 1;
                }
            }
        }
        return pairs;
    }

    let n_chunks = nv.div_ceil(NODE_CHUNK);
    let mut chunks: Vec<Vec<(u32, u32)>> = (0..n_chunks)
        .into_par_iter()
        .map(|c| {
            let start = c * NODE_CHUNK;
            let end = (start + NODE_CHUNK).min(nv);
            let mut local = Vec::new();
            for u in start..end {
                let a = cell[u];
                for &v in graph.predecessors(u as u32) {
                    let b = cell[v as usize];
                    if b != a {
                        local.push((a, b));
                    }
                }
            }
            local.sort_unstable();
            local.dedup();
            local
        })
        .collect();
    let total: usize = chunks.iter().map(Vec::len).sum();
    let mut pairs = Vec::with_capacity(total);
    for chunk in &mut chunks {
        pairs.append(chunk);
    }
    pairs.par_sort_unstable();
    pairs.dedup();
    pairs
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
    scc: Vec<u32>,
    nscc: usize,
    scc_pairs: Vec<(u32, u32)>,
    basis: Option<Basis>,
    objective: f64,
    feasible: bool,
    mu: Vec<f64>,
    nu: Vec<f64>,
    /// Probe readings: seconds of the pair scan, of the rest of the build and of the simplex,
    /// the number of pairs, then the size of the LP and its pivots.
    timing: [f64; 9],
}

/// Tarjan's SCC in O(C + P) on sorted cell pairs, followed by bitset transitive reduction on
/// the resulting SCC DAG in O(C_scc * E_red / 64). Every cross-SCC edge `(sa, sb)` satisfies
/// `sb < sa`, and every reduced edge list is sorted deterministically.
fn reduce_cell_pairs(ncells: usize, pairs: &[(u32, u32)]) -> (Vec<u32>, usize, Vec<(u32, u32)>) {
    if ncells == 0 {
        return (Vec::new(), 0, Vec::new());
    }
    if pairs.is_empty() {
        return ((0..ncells as u32).collect(), ncells, Vec::new());
    }
    let mut off = vec![0usize; ncells + 1];
    for &(a, _) in pairs {
        off[a as usize + 1] += 1;
    }
    for i in 0..ncells {
        off[i + 1] += off[i];
    }
    let adj_to: Vec<u32> = pairs.iter().map(|&(_, b)| b).collect();

    // Iterative Tarjan's SCC: assigns SCC ids in reverse topological order (`sb < sa`).
    const UNVISITED: u32 = u32::MAX;
    let mut index = vec![UNVISITED; ncells];
    let mut low = vec![0u32; ncells];
    let mut on_stack = vec![false; ncells];
    let mut tarjan_stack: Vec<u32> = Vec::with_capacity(ncells);
    let mut scc = vec![0u32; ncells];
    let mut nscc = 0u32;
    let mut next_idx = 0u32;
    let mut dfs: Vec<(u32, usize)> = Vec::new();
    for start in 0..ncells as u32 {
        if index[start as usize] != UNVISITED {
            continue;
        }
        index[start as usize] = next_idx;
        low[start as usize] = next_idx;
        next_idx += 1;
        tarjan_stack.push(start);
        on_stack[start as usize] = true;
        dfs.push((start, off[start as usize]));
        while let Some((u, edge_pos)) = dfs.last_mut() {
            let u = *u;
            let end = off[u as usize + 1];
            if *edge_pos < end {
                let v = adj_to[*edge_pos];
                *edge_pos += 1;
                if index[v as usize] == UNVISITED {
                    index[v as usize] = next_idx;
                    low[v as usize] = next_idx;
                    next_idx += 1;
                    tarjan_stack.push(v);
                    on_stack[v as usize] = true;
                    dfs.push((v, off[v as usize]));
                } else if on_stack[v as usize] {
                    low[u as usize] = low[u as usize].min(index[v as usize]);
                }
            } else {
                if low[u as usize] == index[u as usize] {
                    let id = nscc;
                    nscc += 1;
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w as usize] = false;
                        scc[w as usize] = id;
                        if w == u {
                            break;
                        }
                    }
                }
                let low_u = low[u as usize];
                dfs.pop();
                if let Some(&(parent, _)) = dfs.last() {
                    low[parent as usize] = low[parent as usize].min(low_u);
                }
            }
        }
    }
    let nscc = nscc as usize;
    let mut scc_adj: Vec<Vec<u32>> = vec![Vec::new(); nscc];
    for &(a, b) in pairs {
        let (sa, sb) = (scc[a as usize], scc[b as usize]);
        if sa != sb {
            scc_adj[sa as usize].push(sb);
        }
    }
    for adj in &mut scc_adj {
        // Descending order so bitset reachability checks larger `sb` before smaller `sb`.
        adj.sort_unstable_by(|x, y| y.cmp(x));
        adj.dedup();
    }
    let mut reduced = Vec::new();
    if nscc <= 16_384 {
        let words = nscc.div_ceil(64);
        let mut reach = vec![0u64; nscc * words];
        let mut row_edges: Vec<(u32, u32)> = Vec::new();
        for sa in 0..nscc {
            let sa_off = sa * words;
            row_edges.clear();
            let (earlier, cur_and_later) = reach.split_at_mut(sa_off);
            let reach_sa = &mut cur_and_later[..words];
            for &sb in &scc_adj[sa] {
                let sb_u = sb as usize;
                if (reach_sa[sb_u >> 6] >> (sb_u & 63)) & 1 != 0 {
                    continue;
                }
                row_edges.push((sa as u32, sb));
                let reach_sb = &earlier[sb_u * words..(sb_u + 1) * words];
                for (dst, &src) in reach_sa.iter_mut().zip(reach_sb) {
                    *dst |= src;
                }
            }
            reach_sa[sa >> 6] |= 1u64 << (sa & 63);
            row_edges.reverse();
            reduced.extend_from_slice(&row_edges);
        }
    } else {
        for (sa, adj) in scc_adj.into_iter().enumerate() {
            for sb in adj.into_iter().rev() {
                reduced.push((sa as u32, sb));
            }
        }
    }
    (scc, nscc, reduced)
}

/// Basis-guided cell consolidation over SCC-contracted master solutions.
#[allow(clippy::too_many_arguments)]
fn consolidate_scc(
    cell: &mut [u32],
    cell_t: &mut Vec<usize>,
    alpha: &[f64],
    scc: &[u32],
    nscc: usize,
    scc_pairs: &[(u32, u32)],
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

    // Cells in the same SCC and period have identical `alpha` in every feasible solution.
    let mut scc_period_rep: HashMap<(u32, usize), u32> = HashMap::with_capacity(ncells);
    let mut scc_periods: Vec<Vec<(usize, u32)>> = vec![Vec::new(); nscc];
    let mut at_bound: HashMap<(usize, bool), u32> = HashMap::new();
    for c in 0..ncells {
        let s = scc[c];
        let t = cell_t[c];
        match scc_period_rep.entry((s, t)) {
            std::collections::hash_map::Entry::Occupied(e) => {
                join(&mut up, *e.get(), c as u32);
            }
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(c as u32);
                scc_periods[s as usize].push((t, c as u32));
            }
        }
        if basis.status[s as usize] != VarStatus::Basic {
            let first = *at_bound.entry((t, alpha[c] >= 0.5)).or_insert(c as u32);
            join(&mut up, first, c as u32);
        }
    }
    for sp in &mut scc_periods {
        if sp.len() > 1 {
            sp.sort_unstable_by_key(|&(t, _)| t);
        }
    }
    for (k, &(sa, sb)) in scc_pairs.iter().enumerate() {
        if basis.status[rows + k] != VarStatus::Basic {
            let pa = &scc_periods[sa as usize];
            let pb = &scc_periods[sb as usize];
            let (mut ia, mut ib) = (0, 0);
            while ia < pa.len() && ib < pb.len() {
                match pa[ia].0.cmp(&pb[ib].0) {
                    std::cmp::Ordering::Equal => {
                        join(&mut up, pa[ia].1, pb[ib].1);
                        ia += 1;
                        ib += 1;
                    }
                    std::cmp::Ordering::Less => ia += 1,
                    std::cmp::Ordering::Greater => ib += 1,
                }
            }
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
    let total_neg_value: f64 = (0..p.n())
        .filter(|&i| p.earliest[i] < tt && p.value[i] < 0.0)
        .map(|i| -p.value[i])
        .sum();
    let max_df = (0..tt)
        .map(|t| p.df(t as i32).abs())
        .fold(0.0_f64, f64::max)
        .max(1.0);
    for (r, row) in p.rows.iter().enumerate() {
        // Phase-I weight: far above the value any unit of consumption can buy, including
        // zero-consumption overburden predecessors needed to unlock positive-q units.
        let mut ratio: f64 = 1.0;
        let mut min_pos_q = f64::INFINITY;
        for i in 0..p.n() {
            if p.earliest[i] < tt && row.q[i] > 0.0 {
                ratio = ratio.max(p.value[i].abs() / row.q[i]);
                min_pos_q = min_pos_q.min(row.q[i]);
            }
        }
        for t in 0..tt {
            if row.upper[t].is_finite() {
                up_idx[r * tt + t] = upper.len();
                upper.push((r, t));
            }
            if row.lower[t] > 0.0 {
                low_idx[r * tt + t] = lower.len();
                let denom = row.lower[t]
                    .min(min_pos_q.max(row.lower[t] * 1e-2))
                    .max(1e-9);
                let overburden_ratio = max_df * total_neg_value / denom;
                lower.push(LowerRow {
                    r,
                    t,
                    bound: row.lower[t],
                    penalty: 1e3 * ratio.max(overburden_ratio),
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
    cell_t: &[usize],
) -> Result<Master> {
    let timed = probe::enabled();
    let clock = timed.then(Instant::now);
    let ncells = cell_t.len();
    let tt = p.t();
    let nr = p.rows.len();
    let pairs = cell_pairs(&te.graph, cell, ncells);
    let pairs_s = clock.map_or(0.0, |cl| cl.elapsed().as_secs_f64());

    let (scc, nscc, scc_pairs) = reduce_cell_pairs(ncells, &pairs);

    // Exploit the `cell_t[k]` invariant: every node in cell `k` shares period `cell_t[k]`,
    // so we aggregate `cell_q[k * nr + r]` (`T`x smaller than `ncells * nside`) over fixed
    // block-span chunks and merge in ascending chunk order for thread-count independence.
    let agg_chunk = |spans: &[(u32, u32, u32)]| -> (Vec<f64>, Vec<f64>) {
        let mut obj = vec![0.0; ncells];
        let mut cell_q = vec![0.0; ncells * nr];
        for &(i_u32, u_start, e0_u32) in spans {
            let i = i_u32 as usize;
            let u0 = u_start as usize;
            let len = tt - e0_u32 as usize;
            for u in u0..u0 + len {
                let k = cell[u] as usize;
                obj[k] += c[u];
            }
            for r in 0..nr {
                let q = p.rows[r].q[i];
                if q == 0.0 {
                    continue;
                }
                for u in u0..u0 + len {
                    let k = cell[u] as usize;
                    cell_q[k * nr + r] += q;
                }
            }
        }
        (obj, cell_q)
    };
    const AGG_SPAN_CHUNK: usize = 1024;
    let (obj, cell_q) = if te.block_spans.len() < AGG_SPAN_CHUNK {
        agg_chunk(&te.block_spans)
    } else {
        let chunks: Vec<(Vec<f64>, Vec<f64>)> = te
            .block_spans
            .par_chunks(AGG_SPAN_CHUNK)
            .map(agg_chunk)
            .collect();
        let mut obj = vec![0.0; ncells];
        let mut cell_q = vec![0.0; ncells * nr];
        for (o_c, q_c) in chunks {
            for (d, s) in obj.iter_mut().zip(o_c) {
                *d += s;
            }
            for (d, s) in cell_q.iter_mut().zip(q_c) {
                *d += s;
            }
        }
        (obj, cell_q)
    };

    let nup = rows.upper.len();
    let nside = nup + rows.lower.len();
    let mut lp = LpModel::new(Sense::Maximize);
    for _ in &scc_pairs {
        lp.add_row(f64::NEG_INFINITY, 0.0, &[])?;
    }
    for &(r, t) in &rows.upper {
        lp.add_row(f64::NEG_INFINITY, p.rows[r].upper[t], &[])?;
    }
    for _ in &rows.lower {
        lp.add_row(f64::NEG_INFINITY, 0.0, &[])?;
    }
    let np = scc_pairs.len();
    let mut entries: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nscc];
    for (row, &(sa, sb)) in scc_pairs.iter().enumerate() {
        entries[sa as usize].push((row, 1.0));
        entries[sb as usize].push((row, -1.0));
    }

    if nscc == ncells {
        let mut cell_of_scc = vec![0usize; nscc];
        for (k, &s) in scc.iter().enumerate() {
            cell_of_scc[s as usize] = k;
        }
        for (s, &k) in cell_of_scc.iter().enumerate() {
            let t = cell_t[k];
            let q_slice = &cell_q[k * nr..(k + 1) * nr];
            let ent = &mut entries[s];
            for (r, &q) in q_slice.iter().enumerate() {
                if q == 0.0 {
                    continue;
                }
                let at0 = r * tt + t;
                if rows.up_idx[at0] != usize::MAX {
                    ent.push((np + rows.up_idx[at0], q));
                }
                if rows.low_idx[at0] != usize::MAX {
                    ent.push((np + nup + rows.low_idx[at0], -q));
                }
                if t + 1 < tt {
                    let at1 = at0 + 1;
                    if rows.up_idx[at1] != usize::MAX {
                        ent.push((np + rows.up_idx[at1], -q));
                    }
                    if rows.low_idx[at1] != usize::MAX {
                        ent.push((np + nup + rows.low_idx[at1], q));
                    }
                }
            }
            lp.add_col_with(obj[k], 0.0, 1.0, ent)?;
        }
    } else {
        let mut scc_obj = vec![0.0; nscc];
        let mut scc_coef = vec![0.0; nscc * nside];
        for k in 0..ncells {
            let s = scc[k] as usize;
            scc_obj[s] += obj[k];
            let t = cell_t[k];
            let q_slice = &cell_q[k * nr..(k + 1) * nr];
            let coef_s = &mut scc_coef[s * nside..(s + 1) * nside];
            for (r, &q) in q_slice.iter().enumerate() {
                if q == 0.0 {
                    continue;
                }
                let at0 = r * tt + t;
                if rows.up_idx[at0] != usize::MAX {
                    coef_s[rows.up_idx[at0]] += q;
                }
                if rows.low_idx[at0] != usize::MAX {
                    coef_s[nup + rows.low_idx[at0]] -= q;
                }
                if t + 1 < tt {
                    let at1 = at0 + 1;
                    if rows.up_idx[at1] != usize::MAX {
                        coef_s[rows.up_idx[at1]] -= q;
                    }
                    if rows.low_idx[at1] != usize::MAX {
                        coef_s[nup + rows.low_idx[at1]] += q;
                    }
                }
            }
        }
        for s in 0..nscc {
            let coef_s = &scc_coef[s * nside..(s + 1) * nside];
            let ent = &mut entries[s];
            for (idx, &v) in coef_s.iter().enumerate() {
                if v != 0.0 {
                    ent.push((np + idx, v));
                }
            }
            lp.add_col_with(scc_obj[s], 0.0, 1.0, ent)?;
        }
    }
    for (s, low) in rows.lower.iter().enumerate() {
        lp.add_col_with(low.penalty, 0.0, low.bound, &[(np + nup + s, 1.0)])?;
    }
    let build_s = clock.map_or(0.0, |cl| cl.elapsed().as_secs_f64() - pairs_s);
    probe::phase("bz_master_simplex");
    let refactorizations = if timed {
        stats::get(Counter::LpRefactorizations)
    } else {
        0
    };
    let simplex_clock = timed.then(Instant::now);
    let sol = SimplexSolver::default().solve(&lp)?;
    let timing = if let Some(sc) = simplex_clock {
        [
            pairs_s,
            build_s,
            sc.elapsed().as_secs_f64(),
            np as f64,
            lp.num_rows() as f64,
            lp.num_cols() as f64,
            (0..lp.num_cols())
                .map(|j| lp.column(j).len())
                .sum::<usize>() as f64,
            sol.iterations as f64,
            (stats::get(Counter::LpRefactorizations) - refactorizations) as f64,
        ]
    } else {
        [0.0; 9]
    };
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
    let feasible = rows
        .lower
        .iter()
        .enumerate()
        .all(|(s, low)| sol.x[nscc + s] >= low.bound - 1e-7 * low.bound.max(1.0));
    let alpha: Vec<f64> = scc
        .iter()
        .map(|&s| sol.x[s as usize].clamp(0.0, 1.0))
        .collect();
    Ok(Master {
        alpha,
        scc,
        nscc,
        scc_pairs,
        basis: sol.basis,
        objective: sol.objective - penalty_const,
        feasible,
        mu,
        nu,
        timing,
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn fmadd_slice_avx2(dst: &mut [f64], q: f64, dd: &[f64]) {
    use std::arch::x86_64::*;
    let len = dst.len();
    let qv = _mm256_set1_pd(q);
    let mut k = 0;
    while k + 4 <= len {
        let a = unsafe { _mm256_loadu_pd(dst.as_ptr().add(k)) };
        let b = unsafe { _mm256_loadu_pd(dd.as_ptr().add(k)) };
        let r = _mm256_fmadd_pd(qv, b, a);
        unsafe { _mm256_storeu_pd(dst.as_mut_ptr().add(k), r) };
        k += 4;
    }
    while k < len {
        dst[k] = q.mul_add(dd[k], dst[k]);
        k += 1;
    }
}

#[inline]
fn fmadd_slice_scalar(dst: &mut [f64], q: f64, dd: &[f64]) {
    for (d, &b) in dst.iter_mut().zip(dd) {
        *d = q.mul_add(b, *d);
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_pricing_weights(
    p: &Problem,
    te: &TimeExpandedGraph,
    c: &[f64],
    mu: &[f64],
    nu: &[f64],
    dual_diff: &mut [f64],
    w: &mut [f64],
) {
    let (tt, nr, nv) = (p.t(), p.rows.len(), te.gid.len());
    if nv == 0 {
        return;
    }
    for r in 0..nr {
        let base = r * tt;
        for t in 0..tt {
            let (mu_next, nu_next) = if t + 1 < tt {
                (mu[base + t + 1], nu[base + t + 1])
            } else {
                (0.0, 0.0)
            };
            dual_diff[base + t] = (nu[base + t] - nu_next) - (mu[base + t] - mu_next);
        }
    }
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    let dd: &[f64] = dual_diff;
    let eval_chunk = |spans: &[(u32, u32, u32)], w_chunk: &mut [f64], base_u: usize| {
        for &(i_u32, u_start, e0_u32) in spans {
            let i = i_u32 as usize;
            let u0 = u_start as usize;
            let e0 = e0_u32 as usize;
            let len = tt - e0;
            let loc = u0 - base_u;
            let dst = &mut w_chunk[loc..loc + len];
            dst.copy_from_slice(&c[u0..u0 + len]);
            for r in 0..nr {
                let q = p.rows[r].q[i];
                if q == 0.0 {
                    continue;
                }
                let src = &dd[r * tt + e0..r * tt + tt];
                #[cfg(target_arch = "x86_64")]
                if use_avx2 && len >= 4 {
                    // SAFETY: AVX2+FMA detected at runtime and `dst.len() == src.len() == len`.
                    unsafe { fmadd_slice_avx2(dst, q, src) };
                    continue;
                }
                let _ = use_avx2;
                fmadd_slice_scalar(dst, q, src);
            }
        }
    };

    const PRICE_SPAN_CHUNK: usize = 1024;
    if nv < 8_192 || te.block_spans.len() < PRICE_SPAN_CHUNK {
        eval_chunk(&te.block_spans, w, 0);
    } else {
        let mut slices: Vec<(&[(u32, u32, u32)], &mut [f64], usize)> =
            Vec::with_capacity(te.block_spans.len().div_ceil(PRICE_SPAN_CHUNK));
        let mut rest: &mut [f64] = w;
        let mut cur_u = 0usize;
        for chunk_spans in te.block_spans.chunks(PRICE_SPAN_CHUNK) {
            let next_u = if let Some(&(_, us, e0)) = chunk_spans.last() {
                us as usize + (tt - e0 as usize)
            } else {
                cur_u
            };
            let (head, tail) = rest.split_at_mut(next_u - cur_u);
            slices.push((chunk_spans, head, cur_u));
            rest = tail;
            cur_u = next_u;
        }
        slices
            .into_par_iter()
            .for_each(|(spans, w_chunk, base_u)| eval_chunk(spans, w_chunk, base_u));
    }
}

fn cells_would_split(cell: &[u32], ncells: usize, inside: &[bool]) -> bool {
    let mut seen = vec![0u8; ncells];
    for (&c, &k) in cell.iter().zip(inside) {
        let bit = 1u8 << u8::from(k);
        let s = &mut seen[c as usize];
        *s |= bit;
        if *s == 3 {
            return true;
        }
    }
    false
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
    let c: Vec<f64> = (0..nv)
        .map(|u| p.cumulative_coefficient(te.block_of[u] as usize, te.period_of[u] as usize))
        .collect();

    // First partition: period and sign of the unit value. The pricing closures find the cells
    // that matter; a finer start (by bench) only adds rows to every master.
    let mut keys: HashMap<(usize, i8), u32> = HashMap::new();
    let mut cell = vec![0u32; nv];
    // Period of each cell; a cell never leaves its period.
    let mut cell_t: Vec<usize> = Vec::new();
    for u in 0..nv {
        let i = te.block_of[u] as usize;
        let t = te.period_of[u] as usize;
        let sign = (p.value[i] > 0.0) as i8 - (p.value[i] < 0.0) as i8;
        let next = keys.len() as u32;
        cell[u] = *keys.entry((t, sign)).or_insert_with(|| {
            cell_t.push(t);
            next
        });
    }

    let mut ub = f64::INFINITY;
    let mut best_mu = vec![0.0; nr * tt];
    let mut best_nu = vec![0.0; nr * tt];
    let mut has_center = false;
    let mut mu_s = vec![0.0; nr * tt];
    let mut nu_s = vec![0.0; nr * tt];
    let mut dual_diff = vec![0.0; nr * tt];
    let mut lb = f64::NEG_INFINITY;
    let mut last_feasible;
    let last_alpha: Vec<f64>;
    let mut iterations = 0;
    let mut w = vec![0.0; nv];
    let mut forest: Option<PseudoflowWorkspace> = None;
    let mut split_s = 0.0;
    let mut merged_at = f64::NEG_INFINITY;
    let timed = probe::enabled();

    let price_with = |rows: &Rows,
                      mu: &[f64],
                      nu: &[f64],
                      dual_diff: &mut [f64],
                      w: &mut [f64],
                      contraction: &mut Option<&mut SplitContraction>,
                      forest: &mut Option<PseudoflowWorkspace>|
     -> Result<(Vec<bool>, f64, f64, f64, [f64; 4])> {
        let clock_w = timed.then(Instant::now);
        compute_pricing_weights(p, te, &c, mu, nu, dual_diff, w);
        let mut bound = p.pit_slack;
        for &(r, t) in &rows.upper {
            bound += mu[r * tt + t] * p.rows[r].upper[t];
        }
        for low in &rows.lower {
            // max over z in [0, L] of (M - nu) z, minus M L, without the cancellation.
            bound -= nu[low.r * tt + low.t].min(low.penalty) * low.bound;
        }
        let weights_s = clock_w.map_or(0.0, |cl| cl.elapsed().as_secs_f64());
        let clock_p = timed.then(Instant::now);
        let mut pseudoflow = [0.0; 4];
        let mask = if nv == 0 {
            Vec::new()
        } else {
            if let Some(c) = contraction.as_deref_mut() {
                c.price(te, w);
            }
            let (graph, weights) = match contraction.as_deref() {
                Some(c) => (&c.graph, &c.weights[..]),
                None => (&te.graph, &w[..]),
            };
            let pr = run_pricing(graph, weights, forest)?;
            pseudoflow = [pr.init_s, pr.run_s, pr.mergers as f64, pr.mask_and_bound_s];
            bound += pr.flow_bound;
            match contraction.as_deref() {
                Some(c) => c.lift(te, &pr.mask),
                None => pr.mask,
            }
        };
        let pseudo_s = clock_p.map_or(0.0, |cl| cl.elapsed().as_secs_f64());
        Ok((mask, bound, weights_s, pseudo_s, pseudoflow))
    };

    loop {
        iterations += 1;
        let ncells = cell_t.len();
        let master = if nv == 0 {
            Master {
                alpha: Vec::new(),
                scc: Vec::new(),
                nscc: 0,
                scc_pairs: Vec::new(),
                basis: None,
                objective: 0.0,
                feasible: rows.lower.is_empty(),
                mu: vec![0.0; nr * tt],
                nu: vec![0.0; nr * tt],
                timing: [0.0; 9],
            }
        } else {
            probe::phase("bz_master_build");
            solve_master(p, te, &rows, &c, &cell, &cell_t)?
        };
        probe::phase("bz_pricing");
        debug_assert!(
            master.objective >= lb - 1e-6 * lb.abs().max(1.0),
            "the master lower bound fell from {lb} to {}",
            master.objective
        );
        lb = master.objective;
        last_feasible = master.feasible;

        // In-out / center dual stabilization (lambda = 0.5) once a dual center exists.
        let used_stabilized = has_center && nv > 0;
        let (mut mask, mut bound, weights_s, pseudo_s, pseudoflow) = if used_stabilized {
            for k in 0..nr * tt {
                mu_s[k] = 0.5 * (master.mu[k] + best_mu[k]);
                nu_s[k] = 0.5 * (master.nu[k] + best_nu[k]);
            }
            let res = price_with(
                &rows,
                &mu_s,
                &nu_s,
                &mut dual_diff,
                &mut w,
                &mut contraction,
                &mut forest,
            )?;
            if res.1 < ub {
                ub = res.1;
                best_mu.clone_from(&mu_s);
                best_nu.clone_from(&nu_s);
            }
            res
        } else {
            let res = price_with(
                &rows,
                &master.mu,
                &master.nu,
                &mut dual_diff,
                &mut w,
                &mut contraction,
                &mut forest,
            )?;
            if res.1 < ub {
                ub = res.1;
                best_mu.clone_from(&master.mu);
                best_nu.clone_from(&master.nu);
                has_center = true;
            }
            res
        };

        let converged =
            (ub - lb) / ub.abs().max(1.0) <= settings.rel_tol || iterations >= settings.max_iters;
        let mut splits = !converged && cells_would_split(&cell, ncells, &mask);

        // If stabilized pricing produced no cell splits, fall back to lambda = 0 (exact master
        // duals) to certify exact LP optimality or discover a cutting closure.
        if !converged && !splits && used_stabilized {
            let (mask0, bound0, _, _, _) = price_with(
                &rows,
                &master.mu,
                &master.nu,
                &mut dual_diff,
                &mut w,
                &mut contraction,
                &mut forest,
            )?;
            bound = bound0;
            if bound0 < ub {
                ub = bound0;
                best_mu.clone_from(&master.mu);
                best_nu.clone_from(&master.nu);
            }
            mask = mask0;
            if (ub - lb) / ub.abs().max(1.0) > settings.rel_tol {
                splits = cells_would_split(&cell, ncells, &mask);
            }
        }

        if probe::enabled() {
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
                    ("pricing_pseudoflow_s", pseudo_s),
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
        }

        if converged || !splits || (ub - lb) / ub.abs().max(1.0) <= settings.rel_tol {
            last_alpha = master.alpha;
            break;
        }
        let clock = timed.then(Instant::now);
        if master.feasible {
            consolidate_scc(
                &mut cell,
                &mut cell_t,
                &master.alpha,
                &master.scc,
                master.nscc,
                &master.scc_pairs,
                master.basis.as_ref(),
                settings.consolidate_above,
                lb,
                &mut merged_at,
            );
        }
        let did_split = split_cells(&mut cell, &mut cell_t, &mask);
        debug_assert!(did_split);
        if !did_split {
            // Unreachable because `splits == true` before merging implies a split after merging.
            last_alpha = master.alpha;
            break;
        }
        split_s = clock.map_or(0.0, |cl| cl.elapsed().as_secs_f64());
    }
    let mut y_lp = vec![0.0; n * tt];
    for u in 0..nv {
        y_lp[te.gid[u] as usize] = last_alpha[cell[u] as usize];
    }
    Ok(BzResult {
        y_lp,
        lp_upper_bound: if last_feasible { ub.max(lb) } else { ub },
        master_lower_bound: if last_feasible { lb } else { f64::NEG_INFINITY },
        dual_multipliers: best_mu,
        iterations,
        cells: cell_t.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::SideRow;

    #[test]
    fn hard_lower_limit_under_heavy_zero_q_overburden_matches_true_lp() {
        // Block 0: heavy waste overburden (-200k, q_mill = 0).
        // Block 1: small ore (+20, q_mill = 10) requiring block 0 via arc (1, 0).
        // Hard mill lower = upper = 10 in period 0 (d = 0.10 -> df = 1 / 1.1).
        let graph = PrecedenceGraph::from_arcs(2, vec![(1, 0)]).unwrap();
        let value = vec![-200_000.0, 20.0];
        let df = vec![1.0 / 1.1];
        let rows = vec![SideRow {
            name: "mill".into(),
            q: vec![0.0, 10.0],
            upper: vec![10.0],
            lower: vec![10.0],
        }];
        let p = Problem::new(graph, value, df, rows, vec![0, 0], vec![0, 1]).unwrap();
        let te = TimeExpandedGraph::build(&p).unwrap();
        let res = solve_bz(&p, &te, &BzSettings::default()).unwrap();
        let want = (-200_000.0 + 20.0) / 1.1; // -181_800.0
        assert!(
            (res.y_lp[0] - 1.0).abs() <= 1e-9 && (res.y_lp[1] - 1.0).abs() <= 1e-9,
            "expected y_lp = [1, 1], got {:?}",
            res.y_lp
        );
        assert!(
            (res.lp_upper_bound - want).abs() <= 1e-6,
            "lp_upper_bound {} != {want}",
            res.lp_upper_bound
        );
        assert!(
            (res.master_lower_bound - want).abs() <= 1e-6,
            "master_lower_bound {} != {want}",
            res.master_lower_bound
        );
    }
}
