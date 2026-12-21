use std::collections::VecDeque;

use mineplanning_core::NeumaierSum;
use mineplanning_solver::pseudoflow::run_workspace;
use mineplanning_solver::{PrecedenceGraph, PseudoflowWorkspace, SelectionRule};

use crate::cuts::TimeCut;
use crate::error::{Result, check_all_finite, check_all_nonneg, invalid};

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
    /// First period each unit may be mined in, raised along precedence. `T` or more keeps the
    /// unit out of the schedule.
    pub earliest: Vec<usize>,
    /// Bench or level key of each unit.
    pub bench: Vec<i64>,
    /// Topological order: every unit comes after its predecessors.
    pub order: Vec<u32>,
    /// Longest predecessor chain above each unit.
    pub depth: Vec<u32>,
    /// Period offset of each arc, aligned with `graph.out_targets()`: unit `i` mined in period
    /// `t` needs predecessor `j` mined by `t - offset`. Empty when every offset is 0. Set by
    /// `with_lags`; the deterministic unit search of `schedule_units` rejects it.
    pub offset: Vec<usize>,
    /// Most the LP optimum can lose to `restrict_to_ultimate_pit`: the numerical slack of its
    /// closure, 0 without the restriction. `solve_bz` adds it to the upper bound.
    pub pit_slack: f64,
    /// Rows that limit what is mined, as opposed to what a destination takes. Empty when the
    /// rows are not told apart: each then counts as an extraction row. Only the TopoSort
    /// variants read it. Set by `with_extraction_rows`.
    pub extraction: Vec<bool>,
    /// Arcs of the time-expanded graph that every integer schedule within the upper limits
    /// meets. Only the LP relaxation reads them. Set by `cuts::tighten`.
    pub cuts: Vec<TimeCut>,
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
        check_all_finite(&value, "value")?;
        check_all_finite(&discount, "discount")?;
        for row in &rows {
            if row.q.len() != n || row.upper.len() != t || row.lower.len() != t {
                return Err(invalid(format!(
                    "row {:?} has the wrong number of units or periods",
                    row.name
                )));
            }
            check_all_nonneg(&row.q, &format!("row {:?} consumption", row.name))?;
            if let Some((s, &u)) = row.upper.iter().enumerate().find(|(_, u)| !(**u >= 0.0)) {
                return Err(invalid(format!(
                    "row {:?} upper[{s}] must be >= 0 (or +inf); got {u}",
                    row.name
                )));
            }
            if let Some((s, &l)) = row.lower.iter().enumerate().find(|(_, l)| !l.is_finite()) {
                return Err(invalid(format!(
                    "row {:?} lower[{s}] must be finite; got {l}",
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
            offset: Vec::new(),
            pit_slack: 0.0,
            extraction: Vec::new(),
            cuts: Vec::new(),
        })
    }

    /// Keeps the units outside the ultimate pit (the maximum closure `P` of `value`) out of the
    /// schedule when that is exact, and returns the problem unchanged when it is not: some row
    /// has a lower limit, or the discount factors rise or go negative.
    ///
    /// Proof. Take any LP or integer solution `y` and set it to 0 outside `P`. Precedence (with
    /// or without lags) holds because `P` is closed, and no usage rises because `q >= 0`
    /// (checked in `new`), so upper limits hold. The objective is `sum_t d_t (value . y_t)` with
    /// `d_t = discount[t] - discount[t + 1] >= 0`. Each `y_t` is a convex combination of closures
    /// `C`, and `value(C \ P) = value(C u P) - value(P) <= 0` because `P` is maximum, so the
    /// objective does not fall. The solver proves `value(C u P) <= bound` for its flow bound, so
    /// the loss is at most `sum_t d_t (bound - value(P)) = discount[0] (bound - value(P))`.
    pub fn restrict_to_ultimate_pit(mut self) -> Result<Self> {
        let exact = self.rows.iter().all(|r| r.lower.iter().all(|&l| l <= 0.0))
            && self.discount.windows(2).all(|d| d[0] >= d[1])
            && self.discount.iter().all(|&d| d >= 0.0);
        if !exact {
            return Ok(self);
        }
        let max_abs = self.value.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
        let mut ws =
            PseudoflowWorkspace::with_tie_threshold(&self.graph, &self.value, 1e-12 * max_abs)?;
        run_workspace(&self.graph, &mut ws, SelectionRule::LowestLabel, false)?;
        let pit = ws.closure_mask(&self.graph);
        let slack = ws.flow_bound(&self.graph) - ws.closure_weight(&pit);
        self.pit_slack = self.discount[0] * slack.max(0.0);
        let t = self.t();
        for (e, inside) in self.earliest.iter_mut().zip(pit) {
            if !inside {
                *e = t.max(*e);
            }
        }
        Ok(self)
    }

    /// Makes every arc finish-to-start: arc `(i, j)` with lag `L` lets unit `i` be mined only
    /// `1 + L` or more periods after unit `j`. `arcs` are the arcs `graph` was built from and
    /// `lags` their lags; a repeated arc keeps its longest lag. Raises `earliest` along the
    /// offsets.
    pub fn with_lags(mut self, arcs: &[(u32, u32)], lags: &[u32]) -> Result<Self> {
        if arcs.len() != lags.len() {
            return Err(invalid(format!(
                "arc_lag_periods has {} entries; there are {} precedence arcs",
                lags.len(),
                arcs.len()
            )));
        }
        let starts = self.graph.out_offsets().to_vec();
        let mut offset = vec![0usize; self.graph.n_arcs()];
        for (&(i, j), &lag) in arcs.iter().zip(lags) {
            let k =
                self.graph.predecessors(i).binary_search(&j).map_err(|_| {
                    invalid(format!("arc ({i}, {j}) is not in the precedence graph"))
                })?;
            let at = starts[i as usize] as usize + k;
            offset[at] = offset[at].max(1 + lag as usize);
        }
        self.offset = offset;
        for idx in 0..self.order.len() {
            let u = self.order[idx] as usize;
            let mut e = self.earliest[u];
            for (j, off) in self.lagged_predecessors(u) {
                e = e.max(self.earliest[j].saturating_add(off));
            }
            self.earliest[u] = e;
        }
        Ok(self)
    }

    /// Marks the rows that limit extraction, one flag per row.
    pub fn with_extraction_rows(mut self, extraction: Vec<bool>) -> Result<Self> {
        if extraction.len() != self.rows.len() {
            return Err(invalid(format!(
                "{} extraction flags for {} rows",
                extraction.len(),
                self.rows.len()
            )));
        }
        self.extraction = extraction;
        Ok(self)
    }

    pub fn is_extraction(&self, r: usize) -> bool {
        self.extraction.get(r).copied().unwrap_or(true)
    }

    /// Predecessors `(j, offset)` of unit `i`.
    pub fn lagged_predecessors(&self, i: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        let start = self.graph.out_offsets()[i] as usize;
        self.graph
            .predecessors(i as u32)
            .iter()
            .enumerate()
            .map(move |(k, &j)| (j as usize, self.offset.get(start + k).copied().unwrap_or(0)))
    }

    /// Offset of arc `(succ, pred)`, 0 when there is no such arc.
    pub fn arc_offset(&self, succ: usize, pred: usize) -> usize {
        if self.offset.is_empty() {
            return 0;
        }
        let start = self.graph.out_offsets()[succ] as usize;
        self.graph
            .predecessors(succ as u32)
            .binary_search(&(pred as u32))
            .map_or(0, |k| self.offset[start + k])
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
        let mut sums = vec![NeumaierSum::new(); self.rows.len() * tt];
        for (r, row) in self.rows.iter().enumerate() {
            for (i, &p) in period.iter().enumerate() {
                if p >= 0 && row.q[i] != 0.0 {
                    sums[r * tt + p as usize].add(row.q[i]);
                }
            }
        }
        sums.into_iter().map(NeumaierSum::total).collect()
    }

    pub fn has_lower_limits(&self) -> bool {
        self.rows
            .iter()
            .any(|row| row.lower.iter().any(|&l| l > 0.0))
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

    /// Every mined unit has each predecessor mined at least its offset earlier (no later
    /// without offsets), and no unit is mined before its earliest period.
    pub fn precedence_feasible(&self, period: &[i32]) -> bool {
        (0..self.n()).all(|i| {
            let p = period[i];
            if p < 0 {
                return true;
            }
            (p as usize) >= self.earliest[i]
                && (p as usize) < self.t()
                && self.lagged_predecessors(i).all(|(j, off)| {
                    let q = period[j];
                    q >= 0 && q as usize + off <= p as usize
                })
        })
    }
}
