//! Sequenced bins: the bins of a cluster are mined one after another in a given order, and a
//! cluster takes at most two consecutive periods (Rudge, Hill, Place and Poblete, Strategic
//! Mine Planning 2026, pp. 482-485).
//!
//! The units of the `Problem` are the bins. Inside a cluster bin `k + 1` needs bin `k`, and the
//! first bin of a cluster needs the last bin of every cluster it depends on, so a cluster starts
//! once those are finished. A cluster whose first bin is mined by period `t` has its last bin
//! mined by `t + 1` (`spans`). Nothing follows the last period, so a cluster started there may
//! stop after any bin.
//!
//! Path contraction. In a closure of the time-expanded graph a cluster is, in each period, not
//! started, started (first bin in, last bin out) or finished. A started cluster was not started
//! the period before and is finished the period after, so only the chain ties its other bins in
//! that period: the closure takes the first bin and the prefix of the bins up to the last but
//! one with the largest weight. Two nodes per cluster and period carry the states: `S` (started
//! by `t`) weighs the first bin plus that best prefix, and `F` (finished by `t`) the rest of the
//! cluster. The arcs are `F_t -> S_t`, `F_t -> F_{t+1}`, `S_t -> F_{t+1}`, and
//! `S_{c,t} -> F_{c',t}` for a cluster `c` that needs `c'`. A closure of that graph lifts to a
//! closure of the time-expanded graph of the same weight, and no closure there weighs more.

use mineplanning_solver::PrecedenceGraph;

use crate::bz::{TimeExpandedGraph, solve_bz_contracted};
use crate::error::{Result, invalid};
use crate::memory::ensure_budget;
use crate::problem::{Problem, SideRow, UNMINED, topo_order};
use crate::schedule::{
    UnitSchedule, UnitSettings, estimate_bytes, finish_schedule, search_settings, try_exact_mip,
    validate_alphas,
};
use crate::toposort::{clean_fractions, expected_extraction_time, lp_mined};

const NONE: u32 = u32::MAX;

/// Clusters of ordered bins. The bins are the units of `problem`.
#[derive(Clone, Debug)]
pub struct SequencedBins {
    pub problem: Problem,
    /// Bins of cluster `c`: the units `start[c]..start[c + 1]`, in mining order.
    pub start: Vec<usize>,
    /// Arc `(c, c')`: cluster `c` starts in the period cluster `c'` is finished in, or later.
    pub clusters: PrecedenceGraph,
}

impl SequencedBins {
    /// `sizes[c]` bins in cluster `c`; `value` and the rows are per bin, cluster by cluster in
    /// mining order; `earliest` and `bench` are per cluster. Rows take upper limits only.
    pub fn new(
        sizes: &[usize],
        cluster_arcs: Vec<(u32, u32)>,
        value: Vec<f64>,
        discount: Vec<f64>,
        rows: Vec<SideRow>,
        earliest: &[usize],
        bench: &[i64],
    ) -> Result<Self> {
        let nc = sizes.len();
        if earliest.len() != nc || bench.len() != nc {
            return Err(invalid(format!(
                "earliest and bench need {nc} entries; got {} and {}",
                earliest.len(),
                bench.len()
            )));
        }
        if let Some(c) = sizes.iter().position(|&m| m == 0) {
            return Err(invalid(format!("cluster {c} has no bin")));
        }
        let mut start = Vec::with_capacity(nc + 1);
        start.push(0usize);
        for &m in sizes {
            start.push(start[start.len() - 1] + m);
        }
        let n = start[nc];
        if n > u32::MAX as usize {
            return Err(invalid(format!(
                "{n} bins exceed the u32 node ids of a precedence graph"
            )));
        }
        if let Some(row) = rows.iter().find(|row| row.lower.iter().any(|&l| l > 0.0)) {
            return Err(invalid(format!(
                "row {:?} has a lower limit; sequenced bins take upper limits only",
                row.name
            )));
        }
        let mut arcs = Vec::with_capacity(n - nc + cluster_arcs.len());
        for c in 0..nc {
            for k in start[c] + 1..start[c + 1] {
                arcs.push((k as u32, k as u32 - 1));
            }
        }
        for &(c, d) in &cluster_arcs {
            if c as usize >= nc || d as usize >= nc {
                return Err(invalid(format!(
                    "cluster arc ({c}, {d}) is outside the {nc} clusters"
                )));
            }
            arcs.push((start[c as usize] as u32, start[d as usize + 1] as u32 - 1));
        }
        // The cluster graph first: its cycle check names clusters, not bins.
        let clusters = PrecedenceGraph::from_arcs(nc as u32, cluster_arcs)?;
        let graph = PrecedenceGraph::from_arcs(n as u32, arcs)?;
        let per_bin = |c: usize| start[c + 1] - start[c];
        let problem = Problem::new(
            graph,
            value,
            discount,
            rows,
            (0..nc)
                .flat_map(|c| std::iter::repeat_n(earliest[c], per_bin(c)))
                .collect(),
            (0..nc)
                .flat_map(|c| std::iter::repeat_n(bench[c], per_bin(c)))
                .collect(),
        )?;
        Ok(Self {
            problem,
            start,
            clusters,
        })
    }

    pub fn num_clusters(&self) -> usize {
        self.start.len() - 1
    }

    /// `(first bin, last bin)` of every cluster of two bins or more.
    pub fn spans(&self) -> Vec<(u32, u32)> {
        self.start
            .windows(2)
            .filter(|w| w[1] - w[0] > 1)
            .map(|w| (w[0] as u32, w[1] as u32 - 1))
            .collect()
    }

    /// The time-expanded graph with the two-period arcs.
    pub fn time_expanded(&self) -> Result<TimeExpandedGraph> {
        TimeExpandedGraph::build_spanned(&self.problem, &self.spans())
    }

    /// Precedence holds (so the mined bins of a cluster are a prefix of it, in periods that
    /// never fall along the sequence), and a cluster started before the last period is finished
    /// in the same or the next period.
    pub fn feasible(&self, period: &[i32]) -> bool {
        let last_period = self.problem.t() as i32 - 1;
        self.problem.precedence_feasible(period)
            && self.spans().iter().all(|&(first, last)| {
                let (s, f) = (period[first as usize], period[last as usize]);
                s < 0 || s == last_period || (f >= 0 && f <= s + 1)
            })
    }

    /// Clusters by ascending `key`, then depth, then id. A key that never falls from a cluster
    /// to one that needs it puts every cluster after the clusters it needs.
    fn order_by(&self, key: impl Fn(usize) -> (f64, f64)) -> Vec<u32> {
        let p = &self.problem;
        let mut order: Vec<u32> = (0..self.num_clusters() as u32).collect();
        order.sort_by(|&a, &b| {
            let (ka, kb) = (key(a as usize), key(b as usize));
            ka.0.total_cmp(&kb.0)
                .then(ka.1.total_cmp(&kb.1))
                .then(p.depth[self.start[a as usize]].cmp(&p.depth[self.start[b as usize]]))
                .then(a.cmp(&b))
        });
        order
    }

    /// A list schedule: the clusters of `order` that `take` keeps, each in the first period that
    /// has room for it, whole, or with as many bins as fit there and the rest in the next
    /// period. A cluster that fits in no two periods stays unmined with all that need it. In the
    /// last period a cluster takes the bins that fit. Then, from the last cluster back, a
    /// cluster that nothing mined needs is cut to its most valuable prefix (last period) or
    /// left out when it loses value (earlier periods).
    fn list_schedule(&self, order: &[u32], take: &[bool]) -> Vec<i32> {
        let p = &self.problem;
        let (tt, nr) = (p.t(), p.rows.len());
        let mut used = vec![0.0; nr * tt];
        let pack = |used: &[f64], from: usize, end: usize, t: usize, buf: &mut [f64]| -> usize {
            buf.fill(0.0);
            let mut j = from;
            while j < end
                && (0..nr).all(|r| used[r * tt + t] + buf[r] + p.rows[r].q[j] <= p.rows[r].upper[t])
            {
                for r in 0..nr {
                    buf[r] += p.rows[r].q[j];
                }
                j += 1;
            }
            j
        };
        let mut finish = vec![UNMINED; self.num_clusters()];
        let mut period = vec![UNMINED; p.n()];
        let (mut add, mut rest) = (vec![0.0; nr], vec![0.0; nr]);
        for &c in order {
            let c = c as usize;
            let (a, b) = (self.start[c], self.start[c + 1]);
            let needs = self.clusters.predecessors(c as u32);
            if !take[a] || needs.iter().any(|&d| finish[d as usize] < 0) {
                continue;
            }
            let ready = needs
                .iter()
                .map(|&d| finish[d as usize] as usize)
                .fold(p.earliest[a], usize::max);
            for t in ready..tt {
                let j = pack(&used, a, b, t, &mut add);
                if j == a {
                    continue;
                }
                if j < b && t + 1 < tt {
                    if pack(&used, j, b, t + 1, &mut rest) < b {
                        continue;
                    }
                    for r in 0..nr {
                        used[r * tt + t + 1] += rest[r];
                    }
                    period[j..b].fill(t as i32 + 1);
                    finish[c] = t as i32 + 1;
                } else if j == b {
                    finish[c] = t as i32;
                }
                for r in 0..nr {
                    used[r * tt + t] += add[r];
                }
                period[a..j].fill(t as i32);
                break;
            }
        }
        for &c in order.iter().rev() {
            let (a, b) = (self.start[c as usize], self.start[c as usize + 1]);
            if period[a] < 0
                || self
                    .clusters
                    .successors(c)
                    .iter()
                    .any(|&d| period[self.start[d as usize]] >= 0)
            {
                continue;
            }
            let value = |i: usize| p.df(period[i]) * p.value[i];
            if period[a] as usize + 1 == tt {
                let (mut acc, mut best, mut keep) = (0.0, 0.0, a);
                for i in (a..b).take_while(|&i| period[i] >= 0) {
                    acc += value(i);
                    if acc > best {
                        best = acc;
                        keep = i + 1;
                    }
                }
                period[keep..b].fill(UNMINED);
            } else if (a..b).map(value).sum::<f64>() < 0.0 {
                period[a..b].fill(UNMINED);
            }
        }
        period
    }

    /// The list schedule of highest NPV over the cluster orders the LP gives: by expected
    /// extraction time of the first bin, and by the first period in which the LP fraction of
    /// the first bin reaches each threshold of `alphas`.
    fn round(&self, y: &[f64], tbar: &[f64], alphas: &[f64]) -> Vec<i32> {
        let p = &self.problem;
        let tt = p.t();
        let take = lp_mined(p, y);
        let first = |c: usize| self.start[c];
        let mut best = self.list_schedule(&self.order_by(|c| (tbar[first(c)], 0.0)), &take);
        for &alpha in alphas {
            let reached = |c: usize| {
                (0..tt)
                    .find(|&t| y[first(c) * tt + t] >= alpha)
                    .unwrap_or(tt) as f64
            };
            let order = self.order_by(|c| (reached(c), tbar[first(c)]));
            let cand = self.list_schedule(&order, &take);
            if p.npv(&cand) > p.npv(&best) {
                best = cand;
            }
        }
        best
    }
}

/// The contracted pricing graph of sequenced bins: two nodes per cluster and period, one for a
/// cluster of one bin.
pub struct SplitContraction {
    pub graph: PrecedenceGraph,
    /// Weights of the contracted nodes, set by `price`.
    pub weights: Vec<f64>,
    start: Vec<usize>,
    /// Node `S` of cluster `c` in period `t` at `c * T + t`, or `u32::MAX` before the cluster
    /// opens. `F` is the preceding node (`S - 1`), or `S` itself for a cluster of one bin.
    s_node: Vec<u32>,
    /// Bins a started cluster mines, at `c * T + t`: the best prefix of the last `price`.
    split: Vec<u32>,
}

impl SplitContraction {
    pub fn new(sb: &SequencedBins) -> Result<Self> {
        let p = &sb.problem;
        let (nc, tt) = (sb.num_clusters(), p.t());
        let two = |c: usize| u32::from(sb.start[c + 1] - sb.start[c] > 1);
        let (cluster_order, _) = topo_order(&sb.clusters);
        let mut s_node = vec![NONE; nc * tt];
        let mut nodes = 0u32;
        // Reverse cluster topological order (outer) x ascending period (inner), with F before S:
        // every arc `(from, to)` has `to > from`, so `PrecedenceGraph::from_ascending_lists`
        // builds the CSR directly without sorting or a cycle check.
        for &c_u32 in cluster_order.iter().rev() {
            let c = c_u32 as usize;
            let tc = two(c);
            for t in p.earliest[sb.start[c]]..tt {
                s_node[c * tt + t] = nodes + tc;
                nodes += 1 + tc;
            }
        }
        let mut lengths = Vec::with_capacity(nodes as usize);
        let mut targets = Vec::new();
        let mut tmp = Vec::new();
        for &c_u32 in cluster_order.iter().rev() {
            let c = c_u32 as usize;
            let tc = two(c);
            let preds = sb.clusters.predecessors(c_u32);
            for t in p.earliest[sb.start[c]]..tt {
                let s = s_node[c * tt + t];
                if tc == 1 {
                    // Node F = s - 1: arcs F_t -> S_t and (if t+1 < T) F_t -> F_{t+1}.
                    let f_len = 1 + u32::from(t + 1 < tt);
                    lengths.push(f_len);
                    targets.push(s);
                    if t + 1 < tt {
                        targets.push(s_node[c * tt + t + 1] - 1);
                    }
                }
                // Node S (or F==S when tc == 0): S_t -> F_{t+1} and S_{c,t} -> F_{d,t}.
                tmp.clear();
                if t + 1 < tt {
                    tmp.push(s_node[c * tt + t + 1] - tc);
                }
                for &d_u32 in preds {
                    let d = d_u32 as usize;
                    tmp.push(s_node[d * tt + t] - two(d));
                }
                tmp.sort_unstable();
                tmp.dedup();
                lengths.push(tmp.len() as u32);
                targets.extend_from_slice(&tmp);
            }
        }
        let lists = if nodes == 0 {
            Vec::new()
        } else {
            vec![(lengths, targets)]
        };
        Ok(Self {
            graph: PrecedenceGraph::from_ascending_lists(nodes, lists, None)?,
            weights: vec![0.0; nodes as usize],
            start: sb.start.clone(),
            s_node,
            split: vec![1; nc * tt],
        })
    }

    /// Sets the contracted weights from the weights `w` of the nodes of `te`, and keeps the best
    /// split of every cluster and period for `lift`.
    pub fn price(&mut self, te: &TimeExpandedGraph, w: &[f64]) {
        let tt = te.num_periods;
        for c in 0..self.start.len() - 1 {
            let (a, b) = (self.start[c], self.start[c + 1]);
            for t in 0..tt {
                let s = self.s_node[c * tt + t];
                if s == NONE {
                    continue;
                }
                let weight = |i: usize| w[te.node_of[i * tt + t] as usize];
                if b - a == 1 {
                    self.weights[s as usize] = weight(a);
                    continue;
                }
                let (mut acc, mut best, mut cut) = (0.0, 0.0, a + 1);
                for i in a + 1..b - 1 {
                    acc += weight(i);
                    if acc > best {
                        best = acc;
                        cut = i + 1;
                    }
                }
                self.split[c * tt + t] = (cut - a) as u32;
                self.weights[s as usize] = weight(a) + best;
                self.weights[s as usize - 1] = (cut..b).map(weight).sum();
            }
        }
    }

    /// The closure of `te` that a closure of the contracted graph stands for.
    pub fn lift(&self, te: &TimeExpandedGraph, closure: &[bool]) -> Vec<bool> {
        let tt = te.num_periods;
        let mut mask = vec![false; te.gid.len()];
        for c in 0..self.start.len() - 1 {
            let (a, b) = (self.start[c], self.start[c + 1]);
            for t in 0..tt {
                let s = self.s_node[c * tt + t];
                if s == NONE || !closure[s as usize] {
                    continue;
                }
                let f = s as usize - usize::from(b - a > 1);
                let bins = if closure[f] {
                    b - a
                } else {
                    self.split[c * tt + t] as usize
                };
                for i in a..a + bins {
                    mask[te.node_of[i * tt + t] as usize] = true;
                }
            }
        }
        mask
    }
}

/// Schedules sequenced bins: the Bienstock-Zuckerberg relaxation priced on the contracted
/// graph, list schedules of the clusters in the orders the relaxation gives, and the full binary
/// MIP from the best of them when bins x periods is at most `exact_threshold`. Above it the
/// list schedule is the answer (`method == "heuristic"`).
pub fn schedule_sequenced_bins(sb: &SequencedBins, s: &UnitSettings) -> Result<UnitSchedule> {
    validate_alphas(&s.alpha_points)?;
    if s.capacity_probing || s.diamond_cuts {
        return Err(invalid(
            "capacity probing and Diamond cuts are not built for sequenced bins",
        ));
    }
    let p = &sb.problem;
    let tt = p.t();
    let slots = (sb.num_clusters() * tt) as u64;
    let contracted = 2 * slots * 160 + (4 * slots + (sb.clusters.n_arcs() * tt) as u64) * 48;
    ensure_budget(
        estimate_bytes(p, s.alpha_points.len()) + contracted,
        s.max_memory_bytes,
        "the time-expanded schedule",
    )?;
    let spans = sb.spans();
    let te = TimeExpandedGraph::build_spanned(p, &spans)?;
    let mut contraction = SplitContraction::new(sb)?;
    let bz = solve_bz_contracted(p, &te, &s.bz, Some(&mut contraction))?;
    drop((te, contraction));
    let mut y = bz.y_lp.clone();
    clean_fractions(p, &mut y);
    let tbar = expected_extraction_time(&y, tt);
    let mut period = sb.round(&y, &tbar, &s.alpha_points);
    let mut usage = p.usage(&period);
    let search = search_settings(s);
    let (method, mip_status) =
        try_exact_mip(p, &spans, &mut period, &mut usage, s, &search, false, |c| {
            sb.feasible(c)
        })?;
    finish_schedule(
        p,
        period,
        y,
        tbar,
        &bz,
        method,
        mip_status,
        0.0,
        |c| sb.feasible(c),
        "the integer schedule breaks the bin sequence",
    )
}
