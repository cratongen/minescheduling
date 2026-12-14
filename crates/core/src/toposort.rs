//! Expected extraction times and TopoSort threshold rounding (Chicoisne et al. 2012).

use crate::problem::{Problem, UNMINED};

/// Projects cumulative fractions onto `[0, 1]`, makes them non-decreasing in time, zeroes them
/// before each unit's earliest period, and enforces `y_{i,t} <= y_{j,t-offset}` on every arc. The LP
/// solution already satisfies these up to solver tolerance; after the projection they hold
/// exactly, so expected extraction times are monotone along every arc.
pub fn clean_fractions(p: &Problem, y: &mut [f64]) {
    let tt = p.t();
    for i in 0..p.n() {
        let mut prev: f64 = 0.0;
        for t in 0..tt {
            let v = if t < p.earliest[i] {
                0.0
            } else {
                y[i * tt + t].clamp(0.0, 1.0).max(prev)
            };
            y[i * tt + t] = v;
            prev = v;
        }
    }
    for &u in &p.order {
        let i = u as usize;
        for (j, off) in p.lagged_predecessors(i) {
            for t in 0..tt {
                let cap = if t >= off { y[j * tt + t - off] } else { 0.0 };
                if y[i * tt + t] > cap {
                    y[i * tt + t] = cap;
                }
            }
        }
    }
}

/// `t_bar_i = 1 + sum_t (1 - y_{i,t})`: `1 + p` for a unit mined in period `p`, `T + 1` unmined.
pub fn expected_extraction_time(y: &[f64], num_periods: usize) -> Vec<f64> {
    y.chunks_exact(num_periods)
        .map(|row| {
            let mut s = 1.0;
            for &v in row {
                s += 1.0 - v;
            }
            s
        })
        .collect()
}

/// Units by descending `(t_bar, depth, id)`: dependents before the units they need.
pub fn reverse_topological(p: &Problem, tbar: &[f64]) -> Vec<u32> {
    let mut order: Vec<u32> = (0..p.n() as u32).collect();
    order.sort_by(|&a, &b| {
        let (a, b) = (a as usize, b as usize);
        tbar[b]
            .total_cmp(&tbar[a])
            .then(p.depth[b].cmp(&p.depth[a]))
            .then(b.cmp(&a))
    });
    order
}

/// Earliest period with `y_{i,t} >= beta`, or unmined.
pub fn threshold_round(p: &Problem, y: &[f64], beta: f64) -> Vec<i32> {
    let tt = p.t();
    (0..p.n())
        .map(|i| {
            (0..tt)
                .find(|&t| y[i * tt + t] >= beta)
                .map_or(UNMINED, |t| t as i32)
        })
        .collect()
}

/// Pushes units out of periods that break an upper limit. In each period, units are taken in
/// `reverse` order, and a unit that consumes an over-full row moves to the next period (or
/// out of the schedule after the last) together with every dependent mined in the same
/// period, so precedence holds throughout.
pub fn repair_upper(p: &Problem, period: &mut [i32], reverse: &[u32]) {
    let tt = p.t();
    let nr = p.rows.len();
    let mut stamp = vec![0u32; p.n()];
    let mut mark = 0u32;
    let mut stack = Vec::new();
    let mut cone = Vec::new();
    for t in 0..tt {
        let mut used = vec![0.0; nr];
        for (i, &pi) in period.iter().enumerate() {
            if pi == t as i32 {
                for r in 0..nr {
                    used[r] += p.rows[r].q[i];
                }
            }
        }
        let over = |used: &[f64]| -> Vec<bool> {
            (0..nr)
                .map(|r| {
                    let u = p.rows[r].upper[t];
                    u.is_finite() && used[r] > u + crate::problem::CAP_TOL * u.max(1.0)
                })
                .collect()
        };
        let mut violated = over(&used);
        for &i in reverse {
            if !violated.iter().any(|&v| v) {
                break;
            }
            let i = i as usize;
            if period[i] != t as i32 || !(0..nr).any(|r| violated[r] && p.rows[r].q[i] > 0.0) {
                continue;
            }
            cone.clear();
            mark += 1;
            stack.push(i);
            stamp[i] = mark;
            while let Some(u) = stack.pop() {
                cone.push(u);
                for &s in p.graph.successors(u as u32) {
                    let s = s as usize;
                    if period[s] == t as i32 && stamp[s] != mark {
                        stamp[s] = mark;
                        stack.push(s);
                    }
                }
            }
            let to = if t + 1 < tt { t as i32 + 1 } else { UNMINED };
            for &u in &cone {
                period[u] = to;
                for r in 0..nr {
                    used[r] -= p.rows[r].q[u];
                }
            }
            violated = over(&used);
        }
    }
}

/// Best TopoSort schedule over the thresholds: least violation of the lower limits, then the
/// highest NPV. Returns the schedule and its threshold.
pub fn toposort_round(p: &Problem, y: &[f64], tbar: &[f64], alphas: &[f64]) -> (Vec<i32>, f64) {
    let reverse = reverse_topological(p, tbar);
    let mut best: Option<(Vec<i32>, f64, f64, f64)> = None;
    for &beta in alphas {
        let mut period = threshold_round(p, y, beta);
        repair_upper(p, &mut period, &reverse);
        let viol = p.violation(&p.usage(&period));
        let npv = p.npv(&period);
        let better = match &best {
            None => true,
            Some((_, _, bv, bn)) => viol < bv - 1e-12 || (viol <= *bv && npv > *bn),
        };
        if better {
            best = Some((period, beta, viol, npv));
        }
    }
    let (period, beta, _, _) = best.expect("alpha_points is not empty");
    (period, beta)
}
