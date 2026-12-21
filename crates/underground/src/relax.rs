//! The LP relaxation of the strategic model by Bienstock-Zuckerberg decomposition.
//!
//! The model is the one of [`crate::strategic`], read back from its LP: its cumulative columns
//! become the nodes of a closure, its two-column rows `a <= b` the arcs, and the shares sent to
//! the sinks, put in a fixed order, the steps of a chain `z[k,s,t]` that ends in `y[k,t]`. All
//! other rows are side rows, and all other columns (level activity and stockpiles) stay columns
//! of the master. As in `minescheduling_core::bz`, a restricted master constant on the cells of a
//! partition gives a lower bound and multipliers, and a maximum closure under these gives an
//! upper bound and the cells to split. The activity rows of single stopes are too many for the
//! master, so they join it when its solution breaks them; without them the bound is that of a
//! relaxation, so it holds at every iteration.

use std::collections::HashMap;

use mineplanning_solver::{
    Basis, LpModel, LpStatus, PrecedenceGraph, PseudoflowWorkspace, Sense, SimplexSolver, VarStatus,
};
use minescheduling_core::bz::{BzSettings, cell_pairs, consolidate, run_pricing, split_cells};
use minescheduling_core::{Result, SchedulingError, probe};

use crate::order::next_stamp;

/// Violation, in stopes per period, at which a row joins the master.
const ROW_TOL: f64 = 1e-7;

const NONE: u32 = u32::MAX;

/// What a column of the LP stands for.
#[derive(Clone, Debug)]
pub(crate) enum Column {
    /// A cumulative column: a node of the closure.
    Node(u32),
    /// An increment: the first node less the second.
    Step(u32, Option<u32>),
    /// Zero in every solution.
    Zero,
    /// Anything else, with a range that holds an optimal value.
    Free(f64, f64),
}

struct TempRow {
    lower: f64,
    upper: f64,
    nodes: Vec<(u32, f64)>,
    free: Vec<(u32, f64)>,
}

/// Active side rows stored in flat CSR.
struct SideRows {
    lower: Vec<f64>,
    upper: Vec<f64>,
    node_off: Vec<u32>,
    node_u: Vec<u32>,
    node_v: Vec<f64>,
    free_off: Vec<u32>,
    free_j: Vec<u32>,
    free_v: Vec<f64>,
}

impl SideRows {
    fn new() -> Self {
        Self {
            lower: Vec::new(),
            upper: Vec::new(),
            node_off: vec![0],
            node_u: Vec::new(),
            node_v: Vec::new(),
            free_off: vec![0],
            free_j: Vec::new(),
            free_v: Vec::new(),
        }
    }

    #[inline]
    fn nrows(&self) -> usize {
        self.lower.len()
    }

    fn push_temp(&mut self, row: &TempRow) {
        self.lower.push(row.lower);
        self.upper.push(row.upper);
        for &(u, v) in &row.nodes {
            self.node_u.push(u);
            self.node_v.push(v);
        }
        self.node_off.push(self.node_u.len() as u32);
        for &(j, v) in &row.free {
            self.free_j.push(j);
            self.free_v.push(v);
        }
        self.free_off.push(self.free_j.len() as u32);
    }

    fn push_lazy(&mut self, u0: u32, v0: f64, u1: u32, v1: f64, free_j: u32, free_v: f64) {
        self.lower.push(f64::NEG_INFINITY);
        self.upper.push(0.0);
        if u0 != NONE {
            self.node_u.push(u0);
            self.node_v.push(v0);
        }
        if u1 != NONE {
            self.node_u.push(u1);
            self.node_v.push(v1);
        }
        self.node_off.push(self.node_u.len() as u32);
        self.free_j.push(free_j);
        self.free_v.push(free_v);
        self.free_off.push(self.free_j.len() as u32);
    }
}

/// Lazy single-free-column `<= 0` rows in flat SoA grouped by `free_j`.
struct LazyRows {
    start: Vec<u32>,
    end: Vec<u32>,
    group_max_pos: Vec<f64>,
    group_max_free_v: Vec<f64>,
    u0: Vec<u32>,
    v0: Vec<f64>,
    u1: Vec<u32>,
    v1: Vec<f64>,
    free_v: Vec<f64>,
    active_count: usize,
}

impl LazyRows {
    fn build(nfree: usize, raw: Vec<TempRow>) -> Self {
        let mut counts = vec![0u32; nfree];
        for row in &raw {
            counts[row.free[0].0 as usize] += 1;
        }
        let mut start = Vec::with_capacity(nfree);
        let mut off = 0u32;
        for &c in &counts {
            start.push(off);
            off += c;
        }
        let total = off as usize;
        let mut end = start.clone();
        let mut group_max_pos = vec![0.0_f64; nfree];
        let mut group_max_free_v = vec![f64::NEG_INFINITY; nfree];
        let mut u0 = vec![NONE; total];
        let mut v0 = vec![0.0; total];
        let mut u1 = vec![NONE; total];
        let mut v1 = vec![0.0; total];
        let mut free_v = vec![0.0; total];

        for row in raw {
            let (j, fv) = row.free[0];
            let j = j as usize;
            let idx = end[j] as usize;
            end[j] += 1;
            let mut pos_sum = 0.0;
            if let Some(&(a, va)) = row.nodes.first() {
                u0[idx] = a;
                v0[idx] = va;
                pos_sum += va.max(0.0);
            }
            if let Some(&(b, vb)) = row.nodes.get(1) {
                u1[idx] = b;
                v1[idx] = vb;
                pos_sum += vb.max(0.0);
            }
            free_v[idx] = fv;
            group_max_pos[j] = group_max_pos[j].max(pos_sum);
            group_max_free_v[j] = group_max_free_v[j].max(fv);
        }

        Self {
            start,
            end,
            group_max_pos,
            group_max_free_v,
            u0,
            v0,
            u1,
            v1,
            free_v,
            active_count: total,
        }
    }

    /// Moves the most broken lazy row of each free column to `side`, skipping groups whose
    /// upper bound cannot exceed `ROW_TOL`. Returns the number of added rows.
    fn separate(&mut self, z: &[f64], free: &[f64], side: &mut SideRows) -> usize {
        if self.active_count == 0 {
            return 0;
        }
        let mut added = 0;
        for (j, &fj) in free.iter().enumerate() {
            let s = self.start[j] as usize;
            let e = self.end[j] as usize;
            if s == e {
                continue;
            }
            if fj >= 0.0 && self.group_max_pos[j] + self.group_max_free_v[j] * fj <= ROW_TOL {
                continue;
            }
            let mut best_over = ROW_TOL;
            let mut best_idx = usize::MAX;
            for idx in s..e {
                let mut nodes = 0.0;
                let a = self.u0[idx];
                if a != NONE {
                    nodes += self.v0[idx] * z[a as usize];
                }
                let b = self.u1[idx];
                if b != NONE {
                    nodes += self.v1[idx] * z[b as usize];
                }
                let over = nodes + self.free_v[idx] * fj;
                if over > best_over {
                    best_over = over;
                    best_idx = idx;
                }
            }
            if best_idx != usize::MAX {
                side.push_lazy(
                    self.u0[best_idx],
                    self.v0[best_idx],
                    self.u1[best_idx],
                    self.v1[best_idx],
                    j as u32,
                    self.free_v[best_idx],
                );
                let last = e - 1;
                if best_idx != last {
                    self.u0[best_idx] = self.u0[last];
                    self.v0[best_idx] = self.v0[last];
                    self.u1[best_idx] = self.u1[last];
                    self.v1[best_idx] = self.v1[last];
                    self.free_v[best_idx] = self.free_v[last];
                }
                self.end[j] -= 1;
                self.active_count -= 1;
                added += 1;
            }
        }
        added
    }
}

/// Exact contraction of linear chains `a <= x_1 <= ... <= x_q <= b` (and source-less prefix
/// chains `x_1 <= ... <= x_q <= b`) out of the pricing pseudoflow graph.
///
/// For any chain with suffix max `M = max_{j} sum_{i>=j} w(x_i) >= 0` and prefix sum
/// `S - M = sum_{i<j*} w(x_i)`, adding `M` to `b`, `S - M` to `a` (when present), and
/// keeping arc `(a, b)` yields an exact equivalent maximum-closure instance with identical
/// optimal value and lifted closure mask.
struct Chain {
    /// Contracted node id of `a`, or `None` for a source-less prefix chain.
    start: Option<u32>,
    /// Contracted node id of `b`.
    end: u32,
    nodes_start: u32,
    nodes_len: u32,
}

struct SinkChainContraction {
    c_to_orig: Vec<u32>,
    chains: Vec<Chain>,
    chain_nodes: Vec<u32>,
    best_cut: Vec<u32>,
    c_graph: PrecedenceGraph,
    c_weights: Vec<f64>,
    lifted_mask: Vec<bool>,
}

impl SinkChainContraction {
    fn build(graph: &PrecedenceGraph) -> Result<Option<Self>> {
        let nv = graph.n_nodes() as usize;
        if nv == 0 {
            return Ok(None);
        }
        let mut contractible = vec![false; nv];
        let mut any = false;
        for u in 0..nv {
            let u32_id = u as u32;
            if graph.predecessors(u32_id).len() == 1 && graph.successors(u32_id).len() <= 1 {
                contractible[u] = true;
                any = true;
            }
        }
        if !any {
            return Ok(None);
        }

        let mut orig_to_c = vec![NONE; nv];
        let mut c_to_orig = Vec::with_capacity(nv);
        for u in 0..nv {
            if !contractible[u] {
                orig_to_c[u] = c_to_orig.len() as u32;
                c_to_orig.push(u as u32);
            }
        }
        let cn = c_to_orig.len();

        let mut chains = Vec::new();
        let mut chain_nodes = Vec::with_capacity(nv - cn);
        for u in 0..nv {
            if !contractible[u] {
                continue;
            }
            let incoming = graph.successors(u as u32);
            if let Some(&a) = incoming.first()
                && contractible[a as usize]
            {
                continue;
            }
            let start = incoming.first().map(|&a| orig_to_c[a as usize]);
            let nodes_start = chain_nodes.len() as u32;
            let mut cur = u;
            while contractible[cur] {
                chain_nodes.push(cur as u32);
                cur = graph.predecessors(cur as u32)[0] as usize;
            }
            let end = orig_to_c[cur];
            debug_assert_ne!(end, NONE);
            let nodes_len = chain_nodes.len() as u32 - nodes_start;
            chains.push(Chain {
                start,
                end,
                nodes_start,
                nodes_len,
            });
        }
        debug_assert_eq!(chain_nodes.len() + cn, nv);

        let mut c_arcs = Vec::with_capacity(graph.n_arcs());
        for (cu, &ou) in c_to_orig.iter().enumerate() {
            for &ov in graph.predecessors(ou) {
                let cv = orig_to_c[ov as usize];
                if cv != NONE {
                    c_arcs.push((cu as u32, cv));
                }
            }
        }
        for ch in &chains {
            if let Some(a) = ch.start {
                c_arcs.push((a, ch.end));
            }
        }
        let c_graph = PrecedenceGraph::from_arcs(cn as u32, c_arcs)?;
        let n_chains = chains.len();
        Ok(Some(Self {
            c_to_orig,
            chains,
            chain_nodes,
            best_cut: vec![0; n_chains],
            c_graph,
            c_weights: vec![0.0; cn],
            lifted_mask: vec![false; nv],
        }))
    }

    fn price(&mut self, w: &[f64]) {
        for (cu, &ou) in self.c_to_orig.iter().enumerate() {
            self.c_weights[cu] = w[ou as usize];
        }
        for (ci, ch) in self.chains.iter().enumerate() {
            let start = ch.nodes_start as usize;
            let len = ch.nodes_len as usize;
            let nodes = &self.chain_nodes[start..start + len];
            let mut suffix = 0.0;
            let mut best = 0.0;
            let mut cut = len;
            for i in (0..len).rev() {
                suffix += w[nodes[i] as usize];
                if suffix > best {
                    best = suffix;
                    cut = i;
                }
            }
            self.best_cut[ci] = cut as u32;
            self.c_weights[ch.end as usize] += best;
            if let Some(a) = ch.start {
                // Sum the prefix directly instead of `S - M` to avoid cancellation.
                let mut prefix = 0.0;
                for &u in &nodes[..cut] {
                    prefix += w[u as usize];
                }
                self.c_weights[a as usize] += prefix;
            }
        }
    }

    fn lift(&mut self, cmask: &[bool]) -> &[bool] {
        for (cu, &ou) in self.c_to_orig.iter().enumerate() {
            self.lifted_mask[ou as usize] = cmask[cu];
        }
        for (ci, ch) in self.chains.iter().enumerate() {
            let start = ch.nodes_start as usize;
            let len = ch.nodes_len as usize;
            let nodes = &self.chain_nodes[start..start + len];
            let b_in = cmask[ch.end as usize];
            let a_in = ch.start.is_some_and(|a| cmask[a as usize]);
            if !b_in {
                for &u in nodes {
                    self.lifted_mask[u as usize] = false;
                }
            } else if a_in {
                for &u in nodes {
                    self.lifted_mask[u as usize] = true;
                }
            } else {
                let cut = self.best_cut[ci] as usize;
                for (i, &u) in nodes.iter().enumerate() {
                    self.lifted_mask[u as usize] = i >= cut;
                }
            }
        }
        &self.lifted_mask
    }
}

/// Reusable workspace hoisted outside the BZ iteration loop for building master LPs.
struct MasterWorkspace {
    entries: Vec<Vec<(usize, f64)>>,
    free: Vec<Vec<(usize, f64)>>,
    sum: Vec<f64>,
    touched: Vec<u32>,
    seen_cell: Vec<u32>,
    stamp: u32,
    cell_obj: Vec<f64>,
}

impl MasterWorkspace {
    fn new(nfree: usize) -> Self {
        Self {
            entries: Vec::new(),
            free: vec![Vec::new(); nfree],
            sum: Vec::new(),
            touched: Vec::new(),
            seen_cell: Vec::new(),
            stamp: 0,
            cell_obj: Vec::new(),
        }
    }

    fn prepare(&mut self, ncells: usize) {
        if self.entries.len() < ncells {
            self.entries.resize_with(ncells, Vec::new);
        }
        for e in &mut self.entries[..ncells] {
            e.clear();
        }
        for f in &mut self.free {
            f.clear();
        }
        if self.sum.len() < ncells {
            self.sum.resize(ncells, 0.0);
        }
        if self.seen_cell.len() < ncells {
            self.seen_cell.resize(ncells, 0);
        }
        self.cell_obj.resize(ncells, 0.0);
        self.cell_obj[..ncells].fill(0.0);
    }
}

/// `max obj z + cost u` over the closures `z` of `graph`, `u` in `range`, and the rows.
pub(crate) struct ClosureLp {
    obj: Vec<f64>,
    /// Period and family of each node: the first partition.
    key: Vec<(usize, u32)>,
    graph: PrecedenceGraph,
    cost: Vec<f64>,
    range: Vec<(f64, f64)>,
    rows: SideRows,
    /// Rows left out of the master until a solution breaks them.
    lazy: LazyRows,
}

impl ClosureLp {
    /// Reads `lp` with the meaning of its columns. `arcs` are the arcs the LP leaves implicit.
    /// None when zero breaks a row, which the restricted master could not repair.
    pub fn read(
        lp: &LpModel,
        columns: &[Column],
        key: Vec<(usize, u32)>,
        mut arcs: Vec<(u32, u32)>,
    ) -> Result<Option<Self>> {
        let m = lp.num_rows();
        if (0..m).any(|i| lp.row_lower()[i] > 0.0 || lp.row_upper()[i] < 0.0) {
            return Ok(None);
        }
        let mut obj = vec![0.0; key.len()];
        let (mut cost, mut range): (Vec<f64>, Vec<(f64, f64)>) = (Vec::new(), Vec::new());
        let mut rows: Vec<TempRow> = (0..m)
            .map(|i| TempRow {
                lower: lp.row_lower()[i],
                upper: lp.row_upper()[i],
                nodes: Vec::new(),
                free: Vec::new(),
            })
            .collect();
        for (j, column) in columns.iter().enumerate() {
            let c = lp.objective()[j];
            let mut put = |node: u32, sign: f64| {
                obj[node as usize] += sign * c;
                for &(i, v) in lp.column(j) {
                    rows[i].nodes.push((node, sign * v));
                }
            };
            match *column {
                Column::Zero => {}
                Column::Node(a) => put(a, 1.0),
                Column::Step(a, before) => {
                    put(a, 1.0);
                    if let Some(b) = before {
                        put(b, -1.0);
                    }
                }
                Column::Free(lo, up) => {
                    for &(i, v) in lp.column(j) {
                        rows[i].free.push((cost.len() as u32, v));
                    }
                    cost.push(c);
                    range.push((lo, up));
                }
            }
        }
        let mut side = SideRows::new();
        let mut raw_lazy = Vec::new();
        for mut row in rows {
            row.nodes.sort_unstable_by_key(|e| e.0);
            row.nodes.dedup_by(|next, kept| {
                let same = next.0 == kept.0;
                if same {
                    kept.1 += next.1;
                }
                same
            });
            // Sums of the same few coefficients: what is left of a cancelled pair is rounding.
            let size = row.nodes.iter().fold(0.0f64, |a, e| a.max(e.1.abs()));
            row.nodes.retain(|e| e.1.abs() > 1e-12 * size.max(1.0));
            let below = row.lower == f64::NEG_INFINITY && row.upper == 0.0;
            let reach = |pick: fn(f64, f64) -> f64| {
                let nodes: f64 = row.nodes.iter().map(|e| pick(0.0, e.1)).sum();
                let free = row.free.iter().map(|&(j, v)| {
                    let (lo, up) = range[j as usize];
                    pick(v * lo, v * up)
                });
                nodes + free.sum::<f64>()
            };
            if reach(f64::min) >= row.lower && reach(f64::max) <= row.upper {
                continue;
            }
            match (&row.nodes[..], &row.free[..]) {
                (&[(a, va), (b, vb)], []) if below && va == -vb && va.abs() == 1.0 => {
                    arcs.push(if va > 0.0 { (a, b) } else { (b, a) });
                }
                (nodes, [_]) if below && nodes.len() <= 2 => raw_lazy.push(row),
                _ => side.push_temp(&row),
            }
        }
        let nfree = cost.len();
        Ok(Some(Self {
            graph: PrecedenceGraph::from_arcs(key.len() as u32, arcs)?,
            obj,
            key,
            cost,
            range,
            rows: side,
            lazy: LazyRows::build(nfree, raw_lazy),
        }))
    }

    /// The value of every node at the last master, and a certified upper bound on the LP.
    pub fn solve(mut self, settings: &BzSettings) -> Result<(Vec<f64>, f64)> {
        let clock = std::time::Instant::now();
        let nv = self.obj.len();
        let nfree = self.cost.len();
        let mut contraction = SinkChainContraction::build(&self.graph)?;
        let mut keys: HashMap<(usize, u32), u32> = HashMap::new();
        let mut cell_t: Vec<usize> = Vec::new();
        let mut cell: Vec<u32> = Vec::with_capacity(nv);
        for &key in &self.key {
            let next = cell_t.len() as u32;
            cell.push(*keys.entry(key).or_insert_with(|| {
                cell_t.push(key.0);
                next
            }));
        }
        let mut z = vec![0.0; nv];
        let mut bound = f64::INFINITY;
        let mut merged_at = f64::NEG_INFINITY;
        let mut forest: Option<PseudoflowWorkspace> = None;
        let mut iterations = 0;
        let mut pivots = 0;

        // Hoisted per-iteration workspaces.
        let mut weight = vec![0.0; nv];
        let mut cost = vec![0.0; nfree];
        let mut master_ws = MasterWorkspace::new(nfree);
        // Carried optimal basis from the previous iteration when no consolidation occurred:
        // `(basis, old_ncells, old_pairs, old_nrows)`.
        let mut prev_basis: Option<(Basis, usize, Vec<(u32, u32)>, usize)> = None;

        loop {
            iterations += 1;
            let ncells = cell_t.len();
            let cur_nrows = self.rows.nrows();
            let pairs = cell_pairs(&self.graph, &cell, ncells);
            let lp = self.master(&cell, ncells, &pairs, &mut master_ws)?;

            let sol = if let Some((old_basis, old_ncells, old_pairs, old_nrows)) =
                prev_basis.as_ref()
                && let Some(warm) = build_warm_basis(
                    old_basis,
                    *old_ncells,
                    old_pairs,
                    *old_nrows,
                    ncells,
                    nfree,
                    &pairs,
                    cur_nrows,
                ) {
                match SimplexSolver::default().solve_warm(&lp, &warm) {
                    Ok(s) if s.status == LpStatus::Optimal => s,
                    _ => SimplexSolver::default().solve(&lp)?,
                }
            } else {
                SimplexSolver::default().solve(&lp)?
            };

            if sol.status != LpStatus::Optimal {
                return Err(SchedulingError::SolverError(format!(
                    "the master LP of the strategic relaxation ended {}",
                    sol.status.as_str()
                )));
            }
            pivots += sol.iterations;
            for (z, &c) in z.iter_mut().zip(&cell) {
                *z = sol.x[c as usize].clamp(0.0, 1.0);
            }
            let free = &sol.x[ncells..];

            // Lagrangian value of the row multipliers, each of a sign its row can pay for.
            let mut value = 0.0;
            weight.copy_from_slice(&self.obj);
            cost.copy_from_slice(&self.cost);
            let side_duals = &sol.row_duals[pairs.len()..];
            for r in 0..cur_nrows {
                let dual = side_duals[r];
                let side = if dual > 0.0 {
                    self.rows.upper[r]
                } else {
                    self.rows.lower[r]
                };
                if dual == 0.0 || !side.is_finite() {
                    continue;
                }
                value += dual * side;
                let ns = self.rows.node_off[r] as usize;
                let ne = self.rows.node_off[r + 1] as usize;
                for idx in ns..ne {
                    weight[self.rows.node_u[idx] as usize] -= dual * self.rows.node_v[idx];
                }
                let fs = self.rows.free_off[r] as usize;
                let fe = self.rows.free_off[r + 1] as usize;
                for idx in fs..fe {
                    cost[self.rows.free_j[idx] as usize] -= dual * self.rows.free_v[idx];
                }
            }
            for (c, &(lo, up)) in cost.iter().zip(&self.range) {
                value += (c * lo).max(c * up);
            }

            let (flow_bound, mask_owned);
            let mask: &[bool] = if let Some(con) = contraction.as_mut() {
                con.price(&weight);
                let pr = run_pricing(&con.c_graph, &con.c_weights, &mut forest)?;
                flow_bound = pr.flow_bound;
                con.lift(&pr.mask)
            } else {
                let pr = run_pricing(&self.graph, &weight, &mut forest)?;
                flow_bound = pr.flow_bound;
                mask_owned = pr.mask;
                &mask_owned
            };
            bound = bound.min(value + flow_bound);

            let broken = self.lazy.separate(&z, free, &mut self.rows);
            let closed = (bound - sol.objective) / bound.abs().max(1.0) <= settings.rel_tol;
            if (broken == 0 && closed) || iterations >= settings.max_iters {
                break;
            }
            if broken > 0 {
                // The master value falls with the new rows, so the merges start anew.
                merged_at = f64::NEG_INFINITY;
            }
            let merged_before = merged_at;
            let cells_before = cell_t.len();
            consolidate(
                &mut cell,
                &mut cell_t,
                &sol.x[..ncells],
                &pairs,
                sol.basis.as_ref(),
                settings.consolidate_above,
                sol.objective,
                &mut merged_at,
            );
            let consolidated = merged_at != merged_before || cell_t.len() != cells_before;
            prev_basis = if consolidated {
                None
            } else {
                sol.basis.map(|b| (b, ncells, pairs, cur_nrows))
            };
            if !split_cells(&mut cell, &mut cell_t, mask) && broken == 0 {
                break;
            }
        }
        probe::emit(
            "strategic_relaxation",
            &[
                ("nodes", nv as f64),
                ("arcs", self.graph.n_arcs() as f64),
                ("iterations", f64::from(iterations as u32)),
                ("cells", cell_t.len() as f64),
                ("rows", self.rows.nrows() as f64),
                ("lazy_rows_left", self.lazy.active_count as f64),
                ("master_pivots", pivots as f64),
                ("bound", bound),
                ("seconds", clock.elapsed().as_secs_f64()),
            ],
        );
        Ok((z, bound))
    }

    /// The LP restricted to solutions constant on every cell: precedence rows of `pairs`, then
    /// the side rows; a column per cell, then the free columns.
    fn master(
        &self,
        cell: &[u32],
        ncells: usize,
        pairs: &[(u32, u32)],
        ws: &mut MasterWorkspace,
    ) -> Result<LpModel> {
        ws.prepare(ncells);
        let mut lp = LpModel::new(Sense::Maximize);
        for &(a, b) in pairs {
            let i = lp.add_row(f64::NEG_INFINITY, 0.0, &[])?;
            ws.entries[a as usize].push((i, 1.0));
            ws.entries[b as usize].push((i, -1.0));
        }
        let nrows = self.rows.nrows();
        for r in 0..nrows {
            let i = lp.add_row(self.rows.lower[r], self.rows.upper[r], &[])?;
            let stamp = next_stamp(&mut ws.seen_cell[..ncells], &mut ws.stamp);
            ws.touched.clear();
            let ns = self.rows.node_off[r] as usize;
            let ne = self.rows.node_off[r + 1] as usize;
            for idx in ns..ne {
                let c = cell[self.rows.node_u[idx] as usize];
                let ci = c as usize;
                if ws.seen_cell[ci] != stamp {
                    ws.seen_cell[ci] = stamp;
                    ws.touched.push(c);
                    ws.sum[ci] = self.rows.node_v[idx];
                } else {
                    ws.sum[ci] += self.rows.node_v[idx];
                }
            }
            for &c in &ws.touched {
                let v = ws.sum[c as usize];
                if v != 0.0 {
                    ws.entries[c as usize].push((i, v));
                }
            }
            let fs = self.rows.free_off[r] as usize;
            let fe = self.rows.free_off[r + 1] as usize;
            for idx in fs..fe {
                ws.free[self.rows.free_j[idx] as usize].push((i, self.rows.free_v[idx]));
            }
        }
        for (&c, &v) in cell.iter().zip(&self.obj) {
            ws.cell_obj[c as usize] += v;
        }
        for c in 0..ncells {
            lp.add_col_with(ws.cell_obj[c], 0.0, 1.0, &ws.entries[c])?;
        }
        for ((&c, &(lo, up)), e) in self.cost.iter().zip(&self.range).zip(&ws.free) {
            lp.add_col_with(c, lo, up, e)?;
        }
        Ok(lp)
    }
}

/// Maps the previous iteration's optimal basis onto the expanded master (after cell splits and
/// newly separated side rows) when no consolidation occurred. Returns `None` if the basic count
/// no longer matches `new_m`, so the caller falls back to a cold solve.
#[allow(clippy::too_many_arguments)]
fn build_warm_basis(
    old_basis: &Basis,
    old_ncells: usize,
    old_pairs: &[(u32, u32)],
    old_nrows: usize,
    new_ncells: usize,
    nfree: usize,
    new_pairs: &[(u32, u32)],
    new_nrows: usize,
) -> Option<Basis> {
    if new_ncells < old_ncells || new_nrows < old_nrows {
        return None;
    }
    let old_n = old_ncells + nfree;
    let new_n = new_ncells + nfree;
    let new_m = new_pairs.len() + new_nrows;
    let mut status = Vec::with_capacity(new_n + new_m);

    // Cell columns (old cells keep their status; split children start non-basic at lower).
    status.extend_from_slice(&old_basis.status[..old_ncells]);
    status.resize(new_ncells, VarStatus::AtLower);
    // Free columns keep their exact status.
    status.extend_from_slice(&old_basis.status[old_ncells..old_n]);

    // Precedence pair rows: two-pointer merge on sorted `(a, b)` pairs.
    let mut oi = 0;
    for &p in new_pairs {
        while oi < old_pairs.len() && old_pairs[oi] < p {
            oi += 1;
        }
        if oi < old_pairs.len() && old_pairs[oi] == p {
            status.push(old_basis.status[old_n + oi]);
            oi += 1;
        } else {
            status.push(VarStatus::Basic);
        }
    }

    // Side rows (old rows keep their status; newly separated rows start with basic logicals).
    let old_side_start = old_n + old_pairs.len();
    status.extend_from_slice(&old_basis.status[old_side_start..old_side_start + old_nrows]);
    status.resize(new_n + new_m, VarStatus::Basic);

    let basic_count = status.iter().filter(|&&s| s == VarStatus::Basic).count();
    (basic_count == new_m).then_some(Basis { status })
}
