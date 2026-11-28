use std::collections::VecDeque;

use mineplanning_core::NeumaierSum;
use mineplanning_solver::PrecedenceGraph;

use crate::error::{Result, invalid};

/// Period value of a unit that is never mined.
pub const UNMINED: i32 = -1;

/// Relative tolerance of capacity rows: `used <= U + CAP_TOL * max(1, U)`.
pub const CAP_TOL: f64 = 1e-9;

/// One periodic side constraint: `lower[t] <= sum_i q[i] x_{i,t} <= upper[t]`.
/// `upper` is `+inf` and `lower` is 0 where there is no limit.
#[derive(Clone, Debug, PartialEq)]
pub struct SideRow {
    pub name: String,
    pub q: Vec<f64>,
    pub upper: Vec<f64>,
    pub lower: Vec<f64>,
}

/// A precedence-constrained production scheduling problem over `n` units and `T` periods.
///
/// Arc `(i, j)` of `graph` means unit `i` needs unit `j` mined in the same or an earlier
/// period. Unit `i` mined in period `t` is worth `discount[t] * value[i]`.
#[derive(Clone, Debug)]
pub struct Problem {
    pub graph: PrecedenceGraph,
    pub value: Vec<f64>,
    pub discount: Vec<f64>,
    pub rows: Vec<SideRow>,
    /// First period each unit may be mined in, raised along precedence.
    pub earliest: Vec<usize>,
    /// Bench or level key of each unit; the first BZ partition groups by it.
    pub bench: Vec<i64>,
    /// Topological order: every unit comes after its predecessors.
    pub order: Vec<u32>,
    /// Longest predecessor chain above each unit.
    pub depth: Vec<u32>,
}

/// Kahn's topological order (predecessors first, ties by node id) and the depth of each node.
pub fn topo_order(graph: &PrecedenceGraph) -> (Vec<u32>, Vec<u32>) {
    let n = graph.n_nodes() as usize;
    let mut remaining: Vec<usize> = (0..n).map(|i| graph.predecessors(i as u32).len()).collect();
    let mut depth = vec![0u32; n];
    let mut queue: VecDeque<u32> = (0..n as u32)
        .filter(|&i| remaining[i as usize] == 0)
        .collect();
    let mut order = Vec::with_capacity(n);
    while let Some(u) = queue.pop_front() {
        order.push(u);
        for &s in graph.successors(u) {
            let s = s as usize;
            depth[s] = depth[s].max(depth[u as usize] + 1);
            remaining[s] -= 1;
            if remaining[s] == 0 {
                queue.push_back(s as u32);
            }
        }
    }
    (order, depth)
}

impl Problem {
    pub fn new(
        graph: PrecedenceGraph,
        value: Vec<f64>,
        discount: Vec<f64>,
        rows: Vec<SideRow>,
        earliest: Vec<usize>,
        bench: Vec<i64>,
    ) -> Result<Self> {
        let n = graph.n_nodes() as usize;
        let t = discount.len();
        if t == 0 {
            return Err(invalid("a schedule needs at least one period"));
        }
        if value.len() != n || earliest.len() != n || bench.len() != n {
            return Err(invalid(format!(
                "value, earliest, and bench need {n} entries; got {}, {}, {}",
                value.len(),
                earliest.len(),
                bench.len()
            )));
        }
        if let Some(i) = value.iter().position(|v| !v.is_finite()) {
            return Err(invalid(format!("value[{i}] is not finite")));
        }
        for row in &rows {
            if row.q.len() != n || row.upper.len() != t || row.lower.len() != t {
                return Err(invalid(format!(
                    "row {:?} has the wrong number of units or periods",
                    row.name
                )));
            }
            if let Some(i) = row.q.iter().position(|q| !(q.is_finite() && *q >= 0.0)) {
                return Err(invalid(format!(
                    "row {:?} consumption at unit {i} must be finite and >= 0",
                    row.name
                )));
            }
        }
        let (order, depth) = topo_order(&graph);
        let mut earliest = earliest;
        for &u in &order {
            let u = u as usize;
            for &j in graph.predecessors(u as u32) {
                earliest[u] = earliest[u].max(earliest[j as usize]);
            }
        }
        Ok(Self {
            graph,
            value,
            discount,
            rows,
            earliest,
            bench,
            order,
            depth,
        })
    }

    pub fn n(&self) -> usize {
        self.value.len()
    }

    pub fn t(&self) -> usize {
        self.discount.len()
    }

    /// Discount factor of a period, 0 for unmined.
    pub fn df(&self, period: i32) -> f64 {
        if period < 0 {
            0.0
        } else {
            self.discount[period as usize]
        }
    }

    /// Objective coefficient of the cumulative variable `y_{i,t}` (summation by parts).
    pub fn cumulative_coefficient(&self, i: usize, t: usize) -> f64 {
        let tt = self.t();
        if t + 1 < tt {
            (self.discount[t] - self.discount[t + 1]) * self.value[i]
        } else {
            self.discount[tt - 1] * self.value[i]
        }
    }

    pub fn npv(&self, period: &[i32]) -> f64 {
        let mut sum = NeumaierSum::new();
        for (i, &p) in period.iter().enumerate() {
            if p >= 0 {
                sum.add(self.discount[p as usize] * self.value[i]);
            }
        }
        sum.total()
    }

    /// Row usage, indexed `r * T + t`.
    pub fn usage(&self, period: &[i32]) -> Vec<f64> {
        let tt = self.t();
        let mut sums: Vec<NeumaierSum> = (0..self.rows.len() * tt)
            .map(|_| NeumaierSum::new())
            .collect();
        for (r, row) in self.rows.iter().enumerate() {
            for (i, &p) in period.iter().enumerate() {
                if p >= 0 && row.q[i] != 0.0 {
                    sums[r * tt + p as usize].add(row.q[i]);
                }
            }
        }
        sums.into_iter().map(NeumaierSum::total).collect()
    }

    /// Violation of row `r` in period `t` at usage `used`, relative to the bound.
    pub fn row_violation(&self, r: usize, t: usize, used: f64) -> f64 {
        let row = &self.rows[r];
        let (u, l) = (row.upper[t], row.lower[t]);
        let mut v = 0.0;
        if u.is_finite() {
            let scale = u.max(1.0);
            v += ((used - u - CAP_TOL * scale) / scale).max(0.0);
        }
        if l > 0.0 {
            let scale = l.max(1.0);
            v += ((l - used - CAP_TOL * scale) / scale).max(0.0);
        }
        v
    }

    pub fn violation(&self, usage: &[f64]) -> f64 {
        let tt = self.t();
        let mut v = 0.0;
        for r in 0..self.rows.len() {
            for t in 0..tt {
                v += self.row_violation(r, t, usage[r * tt + t]);
            }
        }
        v
    }

    /// The most violated row as `(row, period, absolute amount)`.
    pub fn worst_violation(&self, usage: &[f64]) -> Option<(usize, usize, f64)> {
        let tt = self.t();
        let mut worst: Option<(usize, usize, f64, f64)> = None;
        for r in 0..self.rows.len() {
            for t in 0..tt {
                let v = self.row_violation(r, t, usage[r * tt + t]);
                if v > 0.0 && worst.is_none_or(|w| v > w.3) {
                    let row = &self.rows[r];
                    let used = usage[r * tt + t];
                    let amount = if used > row.upper[t] {
                        used - row.upper[t]
                    } else {
                        row.lower[t] - used
                    };
                    worst = Some((r, t, amount, v));
                }
            }
        }
        worst.map(|(r, t, a, _)| (r, t, a))
    }

    /// Every mined unit has its predecessors mined no later, and no unit is mined before
    /// its earliest period.
    pub fn precedence_feasible(&self, period: &[i32]) -> bool {
        (0..self.n()).all(|i| {
            let p = period[i];
            if p < 0 {
                return true;
            }
            (p as usize) >= self.earliest[i]
                && (p as usize) < self.t()
                && self.graph.predecessors(i as u32).iter().all(|&j| {
                    let q = period[j as usize];
                    q >= 0 && q <= p
                })
        })
    }
}
