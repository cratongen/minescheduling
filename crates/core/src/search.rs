//! Integer improvement: single-unit moves, k-period window branch-and-bound repair, and the
//! full branch-and-bound MIP for small instances.

use mineplanning_solver::stats::{self, Counter};
use mineplanning_solver::{BranchAndBoundSolver, MipModel, MipSettings, MipStatus, Sense};

use crate::error::Result;
use crate::probe;
use crate::problem::{Problem, UNMINED};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SearchSettings {
    pub window_periods: usize,
    pub max_window_free_vars: usize,
    pub seed: u64,
    pub threads: usize,
}

/// Branch-and-bound settings. A node limit, not a clock, ends long searches, so the result
/// does not depend on machine speed.
pub fn mip_settings(seed: u64, threads: usize, node_limit: Option<u64>) -> MipSettings {
    MipSettings {
        rel_gap: 1e-9,
        abs_gap: 1e-9,
        time_limit_s: 1e9,
        node_limit,
        integrality_tol: 1e-6,
        lp: Default::default(),
        threads,
        seed,
    }
}

/// `(violation, npv)` of `b` beats `a`: less violation, or no more violation and more value.
pub fn better(a: (f64, f64), b: (f64, f64)) -> bool {
    b.0 < a.0 - 1e-12 || (b.0 <= a.0 && b.1 > a.1 + 1e-9 * a.1.abs().max(1.0))
}

fn movable(p: &Problem, period: &[i32], i: usize, to: i32) -> bool {
    if to >= 0 {
        if (to as usize) < p.earliest[i] {
            return false;
        }
        for &j in p.graph.predecessors(i as u32) {
            let q = period[j as usize];
            if q < 0 || q > to {
                return false;
            }
        }
    }
    p.graph.successors(i as u32).iter().all(|&s| {
        let q = period[s as usize];
        q < 0 || (to >= 0 && q >= to)
    })
}

/// Moves single units to the adjacent period (or in and out of the last period) while a move
/// lowers the violation or, at no more violation, raises the NPV.
pub fn single_moves(p: &Problem, period: &mut [i32], usage: &mut [f64]) -> bool {
    let tt = p.t() as i32;
    let nr = p.rows.len();
    let mut any = false;
    loop {
        let clock = std::time::Instant::now();
        let mut accepted = 0u32;
        let mut improved = false;
        for &u in &p.order {
            let i = u as usize;
            let cur = period[i];
            let options: [Option<i32>; 2] = if cur < 0 {
                [Some(tt - 1), None]
            } else {
                [
                    (cur > 0).then_some(cur - 1),
                    Some(if cur + 1 < tt { cur + 1 } else { UNMINED }),
                ]
            };
            for to in options.into_iter().flatten() {
                if !movable(p, period, i, to) {
                    continue;
                }
                let mut old_v = 0.0;
                let mut new_v = 0.0;
                for r in 0..nr {
                    let q = p.rows[r].q[i];
                    if q == 0.0 {
                        continue;
                    }
                    for (t, delta) in [(cur, -q), (to, q)] {
                        if t >= 0 {
                            let k = r * tt as usize + t as usize;
                            old_v += p.row_violation(r, t as usize, usage[k]);
                            new_v += p.row_violation(r, t as usize, usage[k] + delta);
                        }
                    }
                }
                let dnpv = p.value[i] * (p.df(to) - p.df(cur));
                let accept = new_v < old_v - 1e-12
                    || (new_v <= old_v && dnpv > 1e-12 * p.value[i].abs().max(1.0));
                if accept {
                    for r in 0..nr {
                        let q = p.rows[r].q[i];
                        if cur >= 0 {
                            usage[r * tt as usize + cur as usize] -= q;
                        }
                        if to >= 0 {
                            usage[r * tt as usize + to as usize] += q;
                        }
                    }
                    period[i] = to;
                    improved = true;
                    accepted += 1;
                    break;
                }
            }
        }
        probe::emit(
            "single_moves_pass",
            &[
                ("accepted", f64::from(accepted)),
                ("seconds", clock.elapsed().as_secs_f64()),
            ],
        );
        if !improved {
            return any;
        }
        any = true;
    }
}

struct Window<'a> {
    p: &'a Problem,
    period: &'a [i32],
    t0: usize,
    k: usize,
    last: bool,
    free: Vec<usize>,
    lo: Vec<f64>,
    up: Vec<f64>,
    fixed: Vec<f64>,
}

impl Window<'_> {
    fn var(&self, f: usize, s: usize) -> usize {
        f * self.k + (s - self.t0)
    }

    /// Restricted MIP over the free units. With `slack`, every capacity row gets over and
    /// under slacks. `npv` false minimizes the scaled slack; `slack_cap` bounds it.
    fn build(
        &self,
        slack: bool,
        npv: bool,
        slack_cap: Option<f64>,
    ) -> Result<(MipModel, Vec<f64>)> {
        let p = self.p;
        let (t0, k) = (self.t0, self.k);
        let t1 = t0 + k - 1;
        let nf = self.free.len();
        let mut mip = MipModel::new(Sense::Maximize);
        let mut start = Vec::with_capacity(nf * k);
        for (f, &i) in self.free.iter().enumerate() {
            for s in t0..=t1 {
                let c = if !npv {
                    0.0
                } else if s < t1 {
                    (p.discount[s] - p.discount[s + 1]) * p.value[i]
                } else {
                    p.discount[t1] * p.value[i]
                };
                let j = self.var(f, s);
                mip.add_col(c, self.lo[j], self.up[j], true)?;
                let q = self.period[i];
                start.push(if q >= 0 && q as usize <= s { 1.0 } else { 0.0 });
            }
        }
        let mut is_free = vec![usize::MAX; p.n()];
        for (f, &i) in self.free.iter().enumerate() {
            is_free[i] = f;
        }
        for (f, &i) in self.free.iter().enumerate() {
            for s in t0 + 1..=t1 {
                mip.add_row(
                    f64::NEG_INFINITY,
                    0.0,
                    &[(self.var(f, s - 1), 1.0), (self.var(f, s), -1.0)],
                )?;
            }
            for &j in p.graph.predecessors(i as u32) {
                let g = is_free[j as usize];
                if g != usize::MAX {
                    for s in t0..=t1 {
                        mip.add_row(
                            f64::NEG_INFINITY,
                            0.0,
                            &[(self.var(f, s), 1.0), (self.var(g, s), -1.0)],
                        )?;
                    }
                }
            }
        }
        let mut slack_terms = Vec::new();
        for (r, row) in p.rows.iter().enumerate() {
            for s in t0..=t1 {
                let mut entries = Vec::new();
                for (f, &i) in self.free.iter().enumerate() {
                    let q = row.q[i];
                    if q != 0.0 {
                        entries.push((self.var(f, s), q));
                        if s > t0 {
                            entries.push((self.var(f, s - 1), -q));
                        }
                    }
                }
                let fixed = self.fixed[r * k + (s - t0)];
                let (u, l) = (row.upper[s], row.lower[s]);
                if entries.is_empty() || (!u.is_finite() && l <= 0.0) {
                    continue;
                }
                let upper = if u.is_finite() {
                    u - fixed
                } else {
                    f64::INFINITY
                };
                let lower = if l > 0.0 {
                    l - fixed
                } else {
                    f64::NEG_INFINITY
                };
                let free_use: f64 = self
                    .free
                    .iter()
                    .filter(|&&i| self.period[i] == s as i32)
                    .map(|&i| row.q[i])
                    .sum();
                let row_id = mip.add_row(lower.min(upper), upper, &entries)?;
                if slack {
                    if u.is_finite() {
                        let scale = u.max(1.0);
                        let j = mip.add_col_with(
                            if npv { 0.0 } else { -1.0 / scale },
                            0.0,
                            f64::INFINITY,
                            false,
                            &[(row_id, -1.0)],
                        )?;
                        start.push((free_use - upper).max(0.0));
                        slack_terms.push((j, 1.0 / scale));
                    }
                    if l > 0.0 {
                        let scale = l.max(1.0);
                        let j = mip.add_col_with(
                            if npv { 0.0 } else { -1.0 / scale },
                            0.0,
                            f64::INFINITY,
                            false,
                            &[(row_id, 1.0)],
                        )?;
                        start.push((lower - free_use).max(0.0));
                        slack_terms.push((j, 1.0 / scale));
                    }
                }
            }
        }
        if let Some(cap) = slack_cap {
            mip.add_row(f64::NEG_INFINITY, cap, &slack_terms)?;
        }
        Ok((mip, start))
    }

    fn decode(&self, x: &[f64]) -> Vec<i32> {
        let t1 = self.t0 + self.k - 1;
        let mut period = self.period.to_vec();
        for (f, &i) in self.free.iter().enumerate() {
            period[i] = (self.t0..=t1)
                .find(|&s| x[self.var(f, s)] > 0.5)
                .map_or(if self.last { UNMINED } else { t1 as i32 }, |s| s as i32);
        }
        period
    }
}

fn solve_window(
    p: &Problem,
    period: &[i32],
    usage: &[f64],
    tbar: &[f64],
    t0: usize,
    k: usize,
    s: &SearchSettings,
) -> Result<Option<Vec<i32>>> {
    let tt = p.t();
    let n = p.n();
    let t1 = t0 + k - 1;
    let last = t1 + 1 == tt;
    let mut cand = vec![false; n];
    for i in 0..n {
        let q = period[i];
        cand[i] = q >= t0 as i32 && q <= t1 as i32;
    }
    if last {
        for &u in &p.order {
            let i = u as usize;
            if period[i] == UNMINED
                && p.earliest[i] <= t1
                && p.graph.predecessors(u).iter().all(|&j| {
                    let j = j as usize;
                    cand[j] || (period[j] >= 0 && period[j] <= t1 as i32)
                })
            {
                cand[i] = true;
            }
        }
    }
    let mut free: Vec<usize> = (0..n).filter(|&i| cand[i]).collect();
    let candidates = free.len();
    let cap = (s.max_window_free_vars / k).max(1);
    if free.len() > cap {
        // Keep the units whose expected extraction time sits closest to a period boundary.
        let mut bounds: Vec<f64> = (t0..t1).map(|t| t as f64 + 1.5).collect();
        if last {
            bounds.push(t1 as f64 + 1.5);
        }
        let dist = |i: usize| {
            bounds
                .iter()
                .map(|b| (tbar[i] - b).abs())
                .fold(f64::INFINITY, f64::min)
        };
        free.sort_by(|&a, &b| dist(a).total_cmp(&dist(b)).then(a.cmp(&b)));
        free.truncate(cap);
        free.sort_unstable();
    }
    if free.is_empty() {
        return Ok(None);
    }
    let mut is_free = vec![false; n];
    for &i in &free {
        is_free[i] = true;
    }
    let nf = free.len();
    let mut lo = vec![0.0; nf * k];
    let mut up = vec![1.0; nf * k];
    for (f, &i) in free.iter().enumerate() {
        for sp in t0..=t1 {
            if sp < p.earliest[i] {
                up[f * k + sp - t0] = 0.0;
            }
        }
        if !last {
            lo[f * k + k - 1] = 1.0;
        }
        for &j in p.graph.predecessors(i as u32) {
            let j = j as usize;
            if !is_free[j] {
                let pj = if period[j] < 0 {
                    i64::MAX
                } else {
                    period[j] as i64
                };
                for sp in t0..=t1 {
                    if (sp as i64) < pj {
                        up[f * k + sp - t0] = 0.0;
                    }
                }
            }
        }
        for &d in p.graph.successors(i as u32) {
            let d = d as usize;
            if !is_free[d] && period[d] >= t0 as i32 && period[d] <= t1 as i32 {
                for sp in period[d] as usize..=t1 {
                    lo[f * k + sp - t0] = 1.0;
                }
            }
        }
    }
    if lo.iter().zip(&up).any(|(l, u)| l > u) {
        return Ok(None);
    }
    let nr = p.rows.len();
    let mut fixed = vec![0.0; nr * k];
    let mut violated = false;
    for r in 0..nr {
        for sp in t0..=t1 {
            let used = usage[r * tt + sp];
            let free_use: f64 = free
                .iter()
                .filter(|&&i| period[i] == sp as i32)
                .map(|&i| p.rows[r].q[i])
                .sum();
            fixed[r * k + sp - t0] = used - free_use;
            violated |= p.row_violation(r, sp, used) > 0.0;
        }
    }
    let w = Window {
        p,
        period,
        t0,
        k,
        last,
        free,
        lo,
        up,
        fixed,
    };
    let solver = BranchAndBoundSolver::new(mip_settings(s.seed, s.threads, Some(20_000)));
    // Probe readings of the slack MIP: nodes, simplex iterations, seconds.
    let clock = std::time::Instant::now();
    let mut slack_mip = [0.0; 3];
    let slack_cap = if violated {
        let (mip, start) = w.build(true, false, None)?;
        let sol = solver.solve_with_start(&mip, Some(&start))?;
        slack_mip = [
            sol.report.nodes_explored as f64,
            sol.report.lp_iterations as f64,
            sol.report.solve_time_s,
        ];
        match sol.report.incumbent {
            Some(v) => Some(-v + 1e-9),
            None => return Ok(None),
        }
    } else {
        None
    };
    let (mip, start) = w.build(violated, true, slack_cap)?;
    let sol = solver.solve_with_start(&mip, Some(&start))?;
    probe::emit(
        "window",
        &[
            ("first_period", t0 as f64),
            ("candidate_units", candidates as f64),
            ("free_units", w.free.len() as f64),
            ("seconds", clock.elapsed().as_secs_f64()),
            ("mip_cols", mip.num_cols() as f64),
            ("mip_rows", mip.num_rows() as f64),
            ("mip_nonzeros", stats::get(Counter::ModelNonzeros) as f64),
            ("presolved_cols", stats::get(Counter::PresolvedCols) as f64),
            ("presolved_rows", stats::get(Counter::PresolvedRows) as f64),
            ("slack_mip_nodes", slack_mip[0]),
            ("slack_mip_lp_iterations", slack_mip[1]),
            ("slack_mip_s", slack_mip[2]),
            ("npv_mip_nodes", sol.report.nodes_explored as f64),
            ("npv_mip_lp_iterations", sol.report.lp_iterations as f64),
            ("npv_mip_s", sol.report.solve_time_s),
            (
                "npv_mip_node_limit",
                f64::from(u8::from(sol.report.status == MipStatus::NodeLimit)),
            ),
            ("npv_mip_gap_rel", sol.report.gap_rel),
            ("npv_mip_has_solution", f64::from(u8::from(sol.x.is_some()))),
        ],
    );
    Ok(sol.x.map(|x| w.decode(&x)))
}

/// Slides a `window_periods` window over the horizon and re-solves the free units in it.
pub fn window_sweep(
    p: &Problem,
    period: &mut Vec<i32>,
    usage: &mut Vec<f64>,
    tbar: &[f64],
    s: &SearchSettings,
) -> Result<bool> {
    let tt = p.t();
    let k = s.window_periods.clamp(1, tt);
    let mut improved = false;
    for t0 in 0..=tt - k {
        if let Some(cand) = solve_window(p, period, usage, tbar, t0, k, s)? {
            if !p.precedence_feasible(&cand) {
                continue;
            }
            let cand_usage = p.usage(&cand);
            let old = (p.violation(usage), p.npv(period));
            let new = (p.violation(&cand_usage), p.npv(&cand));
            probe::emit(
                "window_result",
                &[
                    ("first_period", t0 as f64),
                    ("npv_before", old.1),
                    ("npv_candidate", new.1),
                    ("violation_before", old.0),
                    ("violation_candidate", new.0),
                    ("accepted", f64::from(u8::from(better(old, new)))),
                ],
            );
            if better(old, new) {
                *period = cand;
                *usage = cand_usage;
                improved = true;
            }
        }
    }
    Ok(improved)
}

/// The full binary cumulative MIP, warm-started from `start`. Returns the best schedule the
/// search found (None when it found none) and the search status.
pub fn exact_schedule(
    p: &Problem,
    start: &[i32],
    s: &SearchSettings,
) -> Result<(Option<Vec<i32>>, MipStatus, f64)> {
    let (n, tt) = (p.n(), p.t());
    let mut idx = vec![usize::MAX; n * tt];
    let mut mip = MipModel::new(Sense::Maximize);
    let mut x0 = Vec::new();
    for i in 0..n {
        for t in p.earliest[i]..tt {
            idx[i * tt + t] = mip.add_binary(p.cumulative_coefficient(i, t))?;
            x0.push(if start[i] >= 0 && start[i] as usize <= t {
                1.0
            } else {
                0.0
            });
        }
    }
    for i in 0..n {
        for t in p.earliest[i]..tt {
            let a = idx[i * tt + t];
            if t + 1 < tt {
                mip.add_row(
                    f64::NEG_INFINITY,
                    0.0,
                    &[(a, 1.0), (idx[i * tt + t + 1], -1.0)],
                )?;
            }
            for &j in p.graph.predecessors(i as u32) {
                mip.add_row(
                    f64::NEG_INFINITY,
                    0.0,
                    &[(a, 1.0), (idx[j as usize * tt + t], -1.0)],
                )?;
            }
        }
    }
    for row in &p.rows {
        for t in 0..tt {
            let (u, l) = (row.upper[t], row.lower[t]);
            if !u.is_finite() && l <= 0.0 {
                continue;
            }
            let mut entries = Vec::new();
            for i in 0..n {
                if row.q[i] == 0.0 {
                    continue;
                }
                if idx[i * tt + t] != usize::MAX {
                    entries.push((idx[i * tt + t], row.q[i]));
                }
                if t > 0 && idx[i * tt + t - 1] != usize::MAX {
                    entries.push((idx[i * tt + t - 1], -row.q[i]));
                }
            }
            let lower = if l > 0.0 { l } else { f64::NEG_INFINITY };
            let upper = if u.is_finite() { u } else { f64::INFINITY };
            mip.add_row(lower, upper, &entries)?;
        }
    }
    let solver = BranchAndBoundSolver::new(mip_settings(s.seed, s.threads, Some(1_000_000)));
    let sol = solver.solve_with_start(&mip, Some(&x0))?;
    let period = sol.x.map(|x| {
        (0..n)
            .map(|i| {
                (p.earliest[i]..tt)
                    .find(|&t| x[idx[i * tt + t]] > 0.5)
                    .map_or(UNMINED, |t| t as i32)
            })
            .collect()
    });
    Ok((period, sol.report.status, sol.report.bound))
}
