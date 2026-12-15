//! Expected extraction times, TopoSort threshold rounding, and list scheduling
//! (Chicoisne et al. 2012).

use rayon::prelude::*;

use crate::problem::{Problem, UNMINED};
use crate::search::RESTARTS;
use crate::sequence::{Slab, rank_of};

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

/// Largest cones, in periods of capacity, of the cone orders tried.
pub const CONE_PERIODS: [f64; 5] = [0.25, 0.5, 0.75, 1.0, 1.5];

/// Units each of them walks per unit. They are few, so they refresh their scores more often
/// than the noisy orders.
const FIXED_ORDER_WORK: u64 = 100;

/// Pacings of a list schedule between the lower and the upper limits (`Slab::schedule`). Only
/// the first matters without lower limits.
pub(crate) const FILLS: [f64; 4] = [1.0, 0.5, 0.25, 0.0];

/// Fixed orders `cone_orders` returns.
pub const FIXED_ORDERS: usize = 2 * CONE_PERIODS.len();

/// Bytes per unit of the scratch of one cone order: flags, stamps, versions, and the heap.
pub const ORDER_SCRATCH: usize = 64;

/// Peak bytes of the candidate schedules, the orders, and their scratch in the rounding
/// portfolio of `thresholds` thresholds and in the restarts that meet lower limits.
pub fn candidate_bytes(p: &Problem, thresholds: usize) -> u64 {
    const PERIOD: usize = size_of::<i32>();
    let arcs: usize = (0..p.n() as u32)
        .map(|i| p.graph.predecessors(i).len())
        .sum();
    let paced = p.has_lower_limits();
    let orders = 1 + FIXED_ORDERS;
    let lists = orders * if paced { FILLS.len() } else { 1 };
    let portfolio = (thresholds + lists + orders) * PERIOD + CONE_PERIODS.len() * ORDER_SCRATCH;
    // A restart holds an order, its slab schedule, its periods, and the stamps of the moves.
    let restarts = if paced {
        RESTARTS * (4 * PERIOD + ORDER_SCRATCH)
    } else {
        0
    };
    let slab = 3 * PERIOD + p.rows.len() * size_of::<f64>();
    (p.n() * (portfolio.max(restarts) + slab) + 2 * arcs * PERIOD) as u64
}

/// LP fraction at the horizon above which a list schedule may mine a unit.
const LP_MINED: f64 = 1e-6;

/// Units the LP mines, if only in part.
pub fn lp_mined(p: &Problem, y: &[f64]) -> Vec<bool> {
    let tt = p.t();
    (0..p.n()).map(|i| y[i * tt + tt - 1] > LP_MINED).collect()
}

/// All periods as one slab of the units the LP mines.
pub(crate) fn whole_slab<'a>(p: &'a Problem, y: &[f64]) -> Slab<'a> {
    let mined = lp_mined(p, y);
    let mut local = vec![0u32; p.n()];
    let mut units = Vec::new();
    for i in (0..p.n()).filter(|&i| mined[i]) {
        local[i] = units.len() as u32;
        units.push(i as u32);
    }
    Slab::new(p, units, &local, |u| mined[u as usize], 0, p.t())
}

/// The cone orders of a slab: alone, and as tie-break of the expected time.
fn slab_orders(slab: &Slab, tbar: &[f64], rank: &[u32]) -> Vec<Vec<u32>> {
    let budget = FIXED_ORDER_WORK * slab.units.len() as u64;
    CONE_PERIODS
        .par_iter()
        .flat_map(|&periods| {
            let (order, _) = slab.cone_order(periods, rank, |_| 1.0, budget);
            let time = |u: u32| tbar[slab.units[u as usize] as usize];
            let mut tied = order.clone();
            tied.sort_by(|&a, &b| time(a).total_cmp(&time(b)));
            [order, tied]
        })
        .collect()
}

/// Topological orders of the units the LP mines, built from cones that pay per unit of the
/// rows of `p`: the fixed ones of the rounding portfolio, then `noisy` seeded ones.
pub fn cone_orders(
    p: &Problem,
    y: &[f64],
    tbar: &[f64],
    noisy: usize,
    seed: u64,
) -> (Vec<Vec<u32>>, Vec<Vec<u32>>) {
    let mut order = reverse_topological(p, tbar);
    order.reverse();
    let rank = rank_of(&order);
    let slab = whole_slab(p, y);
    let units = |order: Vec<u32>| order.iter().map(|&u| slab.units[u as usize]).collect();
    let fixed = slab_orders(&slab, tbar, &rank);
    let noisy: Vec<Vec<u32>> = (0..noisy as u64)
        .into_par_iter()
        .map(|k| slab.noisy_cone_order(&rank, seed, k).0)
        .collect();
    (
        fixed.into_iter().map(units).collect(),
        noisy.into_iter().map(units).collect(),
    )
}

/// List schedules of the units the LP mines: by expected extraction time (Chicoisne et al.
/// 2012, Algorithm 3), and by the cone orders.
fn list_schedules(p: &Problem, y: &[f64], tbar: &[f64], rank: &[u32]) -> Vec<Vec<i32>> {
    let slab = whole_slab(p, y);
    let mut orders = vec![(0..slab.units.len() as u32).collect::<Vec<u32>>()];
    orders[0].sort_unstable_by_key(|&u| rank[slab.units[u as usize] as usize]);
    orders.extend(slab_orders(&slab, tbar, rank));
    let fills: &[f64] = if p.has_lower_limits() {
        &FILLS
    } else {
        &FILLS[..1]
    };
    orders
        .par_iter()
        .flat_map(|order| fills.par_iter().map(move |&fill| (order, fill)))
        .filter_map(|(order, fill)| slab.schedule(order, fill))
        .map(|part| {
            let mut period = vec![UNMINED; p.n()];
            for (&u, t) in slab.units.iter().zip(part) {
                period[u as usize] = t;
            }
            period
        })
        .collect()
}

/// Best integer schedule of the rounding portfolio, the TopoSort thresholds and the list
/// schedules: least violation of the limits, then the highest NPV, the first one on a tie.
/// Returns the schedule and its threshold, 0 for a list schedule.
pub fn toposort_round(p: &Problem, y: &[f64], tbar: &[f64], alphas: &[f64]) -> (Vec<i32>, f64) {
    let mut order = reverse_topological(p, tbar);
    let mut tries: Vec<(Vec<i32>, f64)> = alphas
        .par_iter()
        .map(|&beta| {
            let mut period = threshold_round(p, y, beta);
            repair_upper(p, &mut period, &order);
            (period, beta)
        })
        .collect();
    order.reverse();
    let lists = list_schedules(p, y, tbar, &rank_of(&order));
    tries.extend(lists.into_iter().map(|period| (period, 0.0)));
    let scores: Vec<(f64, f64)> = tries
        .par_iter()
        .map(|(period, _)| (p.violation(&p.usage(period)), p.npv(period)))
        .collect();
    let mut best = 0;
    for k in 1..tries.len() {
        let (b, s) = (scores[best], scores[k]);
        if s.0 < b.0 - 1e-12 || (s.0 <= b.0 && s.1 > b.1) {
            best = k;
        }
    }
    tries.swap_remove(best)
}
