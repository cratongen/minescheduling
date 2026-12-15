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

use mineplanning_solver::pseudoflow::run_workspace;
use mineplanning_solver::{
    LpModel, LpStatus, PrecedenceGraph, PseudoflowWorkspace, SelectionRule, Sense, SimplexSolver,
};
use minescheduling_core::bz::{BzSettings, cell_pairs, consolidate};
use minescheduling_core::{Result, SchedulingError, probe};

const NONE: u32 = u32::MAX;

/// Violation, in stopes per period, at which a row joins the master.
const ROW_TOL: f64 = 1e-7;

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

struct Row {
    lower: f64,
    upper: f64,
    nodes: Vec<(u32, f64)>,
    free: Vec<(u32, f64)>,
}

/// `max obj z + cost u` over the closures `z` of `graph`, `u` in `range`, and the rows.
pub(crate) struct ClosureLp {
    obj: Vec<f64>,
    /// Period and family of each node: the first partition.
    key: Vec<(usize, u32)>,
    graph: PrecedenceGraph,
    cost: Vec<f64>,
    range: Vec<(f64, f64)>,
    rows: Vec<Row>,
    /// Rows left out of the master until a solution breaks them.
    lazy: Vec<Row>,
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
        let mut rows: Vec<Row> = (0..m)
            .map(|i| Row {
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
        let (mut side, mut lazy) = (Vec::new(), Vec::new());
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
                (nodes, [_]) if below && nodes.len() <= 2 => lazy.push(row),
                _ => side.push(row),
            }
        }
        Ok(Some(Self {
            graph: PrecedenceGraph::from_arcs(key.len() as u32, arcs)?,
            obj,
            key,
            cost,
            range,
            rows: side,
            lazy,
        }))
    }

    /// The value of every node at the last master, and a certified upper bound on the LP.
    pub fn solve(mut self, settings: &BzSettings) -> Result<(Vec<f64>, f64)> {
        let clock = std::time::Instant::now();
        let nv = self.obj.len();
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
        loop {
            iterations += 1;
            let ncells = cell_t.len();
            let pairs = cell_pairs(&self.graph, &cell, ncells);
            let sol = SimplexSolver::default().solve(&self.master(&cell, ncells, &pairs)?)?;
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
            let mut weight = self.obj.clone();
            let mut cost = self.cost.clone();
            for (row, &dual) in self.rows.iter().zip(&sol.row_duals[pairs.len()..]) {
                let side = if dual > 0.0 { row.upper } else { row.lower };
                if dual == 0.0 || !side.is_finite() {
                    continue;
                }
                value += dual * side;
                for &(u, v) in &row.nodes {
                    weight[u as usize] -= dual * v;
                }
                for &(j, v) in &row.free {
                    cost[j as usize] -= dual * v;
                }
            }
            for (c, &(lo, up)) in cost.iter().zip(&self.range) {
                value += (c * lo).max(c * up);
            }
            let tie = 1e-12 * weight.iter().fold(1.0f64, |m, w| m.max(w.abs()));
            let warm = forest.is_some();
            let ws = match &mut forest {
                Some(ws) => {
                    ws.warm_update_with(&self.graph, &weight, tie)?;
                    ws
                }
                none => none.insert(PseudoflowWorkspace::with_tie_threshold(
                    &self.graph,
                    &weight,
                    tie,
                )?),
            };
            run_workspace(&self.graph, ws, SelectionRule::LowestLabel, warm)?;
            let inside = ws.closure_mask(&self.graph);
            bound = bound.min(value + ws.flow_bound(&self.graph));

            let broken = self.separate(&z, free);
            let closed = (bound - sol.objective) / bound.abs().max(1.0) <= settings.rel_tol;
            if (broken == 0 && closed) || iterations >= settings.max_iters {
                break;
            }
            if broken > 0 {
                // The master value falls with the new rows, so the merges start anew.
                merged_at = f64::NEG_INFINITY;
            }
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
            if !split(&mut cell, &mut cell_t, &inside) && broken == 0 {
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
                ("rows", self.rows.len() as f64),
                ("lazy_rows_left", self.lazy.len() as f64),
                ("master_pivots", pivots as f64),
                ("bound", bound),
                ("seconds", clock.elapsed().as_secs_f64()),
            ],
        );
        Ok((z, bound))
    }

    /// The LP restricted to solutions constant on every cell: precedence rows of `pairs`, then
    /// the side rows; a column per cell, then the free columns.
    fn master(&self, cell: &[u32], ncells: usize, pairs: &[(u32, u32)]) -> Result<LpModel> {
        let mut lp = LpModel::new(Sense::Maximize);
        let mut entries: Vec<Vec<(usize, f64)>> = vec![Vec::new(); ncells];
        for &(a, b) in pairs {
            let i = lp.add_row(f64::NEG_INFINITY, 0.0, &[])?;
            entries[a as usize].push((i, 1.0));
            entries[b as usize].push((i, -1.0));
        }
        let mut free: Vec<Vec<(usize, f64)>> = vec![Vec::new(); self.cost.len()];
        let mut sum = vec![0.0; ncells];
        let mut touched = Vec::new();
        for row in &self.rows {
            let i = lp.add_row(row.lower, row.upper, &[])?;
            for &(u, v) in &row.nodes {
                let c = cell[u as usize];
                touched.push(c);
                sum[c as usize] += v;
            }
            touched.sort_unstable();
            touched.dedup();
            for c in touched.drain(..) {
                let v = std::mem::take(&mut sum[c as usize]);
                if v != 0.0 {
                    entries[c as usize].push((i, v));
                }
            }
            for &(j, v) in &row.free {
                free[j as usize].push((i, v));
            }
        }
        let mut obj = vec![0.0; ncells];
        for (&c, v) in cell.iter().zip(&self.obj) {
            obj[c as usize] += v;
        }
        for (c, e) in obj.iter().zip(&entries) {
            lp.add_col_with(*c, 0.0, 1.0, e)?;
        }
        for ((c, &(lo, up)), e) in self.cost.iter().zip(&self.range).zip(&free) {
            lp.add_col_with(*c, lo, up, e)?;
        }
        Ok(lp)
    }

    /// Moves rows the solution breaks to the master, the most broken one of each free column,
    /// so the master grows by few rows at a time. Returns their number.
    fn separate(&mut self, z: &[f64], free: &[f64]) -> usize {
        let mut worst: Vec<Option<(f64, usize)>> = vec![None; free.len()];
        for (i, row) in self.lazy.iter().enumerate() {
            let (j, v) = row.free[0];
            let nodes: f64 = row.nodes.iter().map(|&(u, v)| v * z[u as usize]).sum();
            let over = nodes + v * free[j as usize] - row.upper;
            let worst = &mut worst[j as usize];
            if over > worst.map_or(ROW_TOL, |w| w.0) {
                *worst = Some((over, i));
            }
        }
        let mut broken: Vec<usize> = worst.into_iter().flatten().map(|w| w.1).collect();
        broken.sort_unstable();
        for &i in broken.iter().rev() {
            self.rows.push(self.lazy.swap_remove(i));
        }
        broken.len()
    }
}

/// Splits every cell the closure cuts. Returns whether any was.
fn split(cell: &mut [u32], cell_t: &mut Vec<usize>, inside: &[bool]) -> bool {
    let ncells = cell_t.len();
    let mut seen = vec![[false; 2]; ncells];
    for (&c, &k) in cell.iter().zip(inside) {
        seen[c as usize][usize::from(k)] = true;
    }
    let mut other = vec![NONE; ncells];
    for c in 0..ncells {
        if seen[c] == [true, true] {
            other[c] = cell_t.len() as u32;
            cell_t.push(cell_t[c]);
        }
    }
    for (c, &k) in cell.iter_mut().zip(inside) {
        if !k && other[*c as usize] != NONE {
            *c = other[*c as usize];
        }
    }
    cell_t.len() > ncells
}
