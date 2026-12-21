//! List scheduling of the units of consecutive periods in an order built from cones.
//!
//! The LP relaxation often mines one large cell in equal shares over many periods, which gives
//! all its units the same expected extraction time. The order inside the cell then decides the
//! NPV, and an order by depth strips the whole pit bench by bench. [`Slab::cone_order`] instead
//! digs, again and again, the valuable unit whose remaining predecessor cone is worth most
//! per period of capacity it uses.

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use mineplanning_core::rng::Xoshiro256PlusPlus;

use crate::problem::{CAP_TOL, Problem, UNMINED};

/// `f64` ordered by [`f64::total_cmp`] for priority queues and tuple keys.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TotalF64(pub f64);

impl PartialEq for TotalF64 {
    fn eq(&self, other: &Self) -> bool {
        self.0.total_cmp(&other.0).is_eq()
    }
}
impl Eq for TotalF64 {}
impl PartialOrd for TotalF64 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for TotalF64 {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Units a cone order walks per unit of the slab, up to a constant factor.
const CONE_WORK: u64 = 10;

/// Stamp sentinel for a unit already dug in `cone_order`.
const DONE: u32 = u32::MAX;

/// The units of periods `t0 .. t0 + k` (with the unmined candidates when `last`) and the arcs
/// among them. Every predecessor outside the slab must be mined before `t0`.
pub(crate) struct Slab<'a> {
    p: &'a Problem,
    pub units: Vec<u32>,
    t0: usize,
    k: usize,
    /// The slab ends at the horizon, so its units may stay unmined.
    last: bool,
    pred_at: Vec<u32>,
    preds: Vec<u32>,
    succ_at: Vec<u32>,
    succs: Vec<u32>,
    /// Cached unit values in local index order.
    values: Vec<f64>,
    /// Cached relative earliest period `earliest[u].saturating_sub(t0)` per local unit.
    earliest_rel: Vec<usize>,
    /// Cached row consumption indexed `local_unit * total_nr + r`.
    q_by_unit: Vec<f64>,
    /// Consumption of each unit over the mean limit of one period, per limited row.
    share: Vec<f64>,
    nr: usize,
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Entry(TotalF64, Reverse<u32>, u32);

/// Scratch of the cone walks of one `cone_order` call.
struct Cones<'s, 'a> {
    s: &'s Slab<'a>,
    /// `DONE` (`u32::MAX`) once dug, otherwise the last visit mark.
    stamp: Vec<u32>,
    mark: u32,
    cone: Vec<u32>,
    used: Vec<f64>,
    work: u64,
}

impl Cones<'_, '_> {
    #[inline]
    fn next_mark(&mut self) -> u32 {
        if self.mark >= DONE - 1 {
            for st in &mut self.stamp {
                if *st != DONE {
                    *st = 0;
                }
            }
            self.mark = 0;
        }
        self.mark += 1;
        self.mark
    }

    /// Walks the undug cone of `j` into `self.cone`: its value per period of digging, and the
    /// periods. None when it needs more than `cap` periods.
    fn eval(&mut self, j: u32, cap: f64) -> Option<(f64, f64)> {
        let s = self.s;
        let mark = self.next_mark();
        self.cone.clear();
        self.stamp[j as usize] = mark;
        self.cone.push(j);
        let nr = s.nr;
        let mut value = 0.0;
        let mut head = 0;
        let periods = match nr {
            1 => {
                let mut u0 = 0.0;
                while head < self.cone.len() {
                    let u = self.cone[head] as usize;
                    head += 1;
                    self.work += 1;
                    value += s.values[u];
                    u0 += s.share[u];
                    if u0 > cap {
                        return None;
                    }
                    for &q in s.predecessors(u) {
                        let st = self.stamp[q as usize];
                        if st != DONE && st != mark {
                            self.stamp[q as usize] = mark;
                            self.cone.push(q);
                        }
                    }
                }
                u0.max(1e-12)
            }
            2 => {
                let (mut u0, mut u1) = (0.0, 0.0);
                while head < self.cone.len() {
                    let u = self.cone[head] as usize;
                    head += 1;
                    self.work += 1;
                    value += s.values[u];
                    let base = u * 2;
                    u0 += s.share[base];
                    u1 += s.share[base + 1];
                    if u0 > cap || u1 > cap {
                        return None;
                    }
                    for &q in s.predecessors(u) {
                        let st = self.stamp[q as usize];
                        if st != DONE && st != mark {
                            self.stamp[q as usize] = mark;
                            self.cone.push(q);
                        }
                    }
                }
                u0.max(u1).max(1e-12)
            }
            3 | 4 => {
                let mut used = [0.0; 4];
                while head < self.cone.len() {
                    let u = self.cone[head] as usize;
                    head += 1;
                    self.work += 1;
                    value += s.values[u];
                    let base = u * nr;
                    for r in 0..nr {
                        used[r] += s.share[base + r];
                        if used[r] > cap {
                            return None;
                        }
                    }
                    for &q in s.predecessors(u) {
                        let st = self.stamp[q as usize];
                        if st != DONE && st != mark {
                            self.stamp[q as usize] = mark;
                            self.cone.push(q);
                        }
                    }
                }
                used[..nr].iter().copied().fold(1e-12, f64::max)
            }
            _ => {
                self.used.fill(0.0);
                while head < self.cone.len() {
                    let u = self.cone[head] as usize;
                    head += 1;
                    self.work += 1;
                    value += s.values[u];
                    let base = u * nr;
                    for r in 0..nr {
                        self.used[r] += s.share[base + r];
                        if self.used[r] > cap {
                            return None;
                        }
                    }
                    for &q in s.predecessors(u) {
                        let st = self.stamp[q as usize];
                        if st != DONE && st != mark {
                            self.stamp[q as usize] = mark;
                            self.cone.push(q);
                        }
                    }
                }
                self.used.iter().copied().fold(1e-12, f64::max)
            }
        };
        Some((value / periods, periods))
    }
}

impl<'a> Slab<'a> {
    /// `local[u]` is the index of unit `u` in `units`, and `inside(u)` tells slab units apart.
    pub fn new(
        p: &'a Problem,
        units: Vec<u32>,
        local: &[u32],
        inside: impl Fn(u32) -> bool,
        t0: usize,
        k: usize,
    ) -> Self {
        let n = units.len();
        let (mut pred_at, mut succ_at) = (Vec::with_capacity(n + 1), Vec::with_capacity(n + 1));
        let (mut preds, mut succs) = (Vec::new(), Vec::new());
        pred_at.push(0);
        succ_at.push(0);
        let mut values = Vec::with_capacity(n);
        let mut earliest_rel = Vec::with_capacity(n);
        let total_nr = p.rows.len();
        let mut q_by_unit = Vec::with_capacity(n * total_nr);
        for &u in &units {
            let ui = u as usize;
            values.push(p.value[ui]);
            earliest_rel.push(p.earliest[ui].saturating_sub(t0));
            for row in &p.rows {
                q_by_unit.push(row.q[ui]);
            }
            let to_local = |&&j: &&u32| inside(j);
            preds.extend(
                p.graph
                    .predecessors(u)
                    .iter()
                    .filter(to_local)
                    .map(|&j| local[j as usize]),
            );
            succs.extend(
                p.graph
                    .successors(u)
                    .iter()
                    .filter(to_local)
                    .map(|&j| local[j as usize]),
            );
            pred_at.push(preds.len() as u32);
            succ_at.push(succs.len() as u32);
        }
        let limited: Vec<(usize, f64)> = p
            .rows
            .iter()
            .enumerate()
            .filter_map(|(r, row)| {
                let finite = row.upper[t0..t0 + k].iter().filter(|u| u.is_finite());
                let count = finite.clone().count();
                if count == 0 {
                    return None;
                }
                let cap = finite.sum::<f64>() / count as f64;
                (cap > 0.0).then_some((r, cap))
            })
            .collect();
        let nr = limited.len().max(1);
        let mut share = Vec::with_capacity(n * nr);
        for &u in &units {
            if limited.is_empty() {
                share.push(1.0 / n as f64);
            }
            for &(r, cap) in &limited {
                let q = p.rows[r].q[u as usize];
                share.push(if q == 0.0 { 0.0 } else { q / cap });
            }
        }
        Self {
            p,
            units,
            t0,
            k,
            last: t0 + k == p.t(),
            pred_at,
            preds,
            succ_at,
            succs,
            values,
            earliest_rel,
            q_by_unit,
            share,
            nr,
        }
    }

    #[inline]
    fn predecessors(&self, i: usize) -> &[u32] {
        &self.preds[self.pred_at[i] as usize..self.pred_at[i + 1] as usize]
    }

    #[inline]
    fn successors(&self, i: usize) -> &[u32] {
        &self.succs[self.succ_at[i] as usize..self.succ_at[i + 1] as usize]
    }

    /// A topological order of the slab (local ids), cone by cone. Cones that use more than
    /// `max_periods` of capacity wait until no smaller one is left. `rank` is a topological rank
    /// of all units: it orders each cone and the units no chosen cone contains. `jitter` scales
    /// the score of each unit. `budget` bounds the units walked, up to a constant factor: it
    /// sets how often the scores are refreshed and, when one pass over the cones costs more,
    /// how many units each refresh samples. Returns the order and the units walked.
    pub fn cone_order(
        &self,
        max_periods: f64,
        rank: &[u32],
        jitter: impl Fn(u32) -> f64,
        budget: u64,
    ) -> (Vec<u32>, u64) {
        let n = self.units.len();
        let mut c = Cones {
            s: self,
            stamp: vec![0; n],
            mark: 0,
            cone: Vec::new(),
            used: if self.nr > 4 {
                vec![0.0; self.nr]
            } else {
                Vec::new()
            },
            work: 0,
        };
        let total = (0..self.nr)
            .map(|r| (0..n).map(|i| self.share[i * self.nr + r]).sum::<f64>())
            .fold(0.0, f64::max);
        let targets: Vec<u32> = (0..n as u32)
            .filter(|&i| self.values[i as usize] > 0.0)
            .collect();
        let mut order = Vec::with_capacity(n);
        let mut version = vec![0u32; n];
        let mut heap: BinaryHeap<Entry> = BinaryHeap::new();
        let mut front: Vec<u32> = Vec::new();
        let mut cap = max_periods;

        // The cost of scoring every unit once, from an even sample.
        let sample = targets.len().min(64);
        for a in 0..sample {
            c.eval(targets[a * targets.len() / sample], cap);
        }
        let mut refresh_cost = c.work * targets.len() as u64 / sample.max(1) as u64;
        let stride = (4 * refresh_cost).div_ceil(budget.max(1)).max(1) as usize;

        let push = |heap: &mut BinaryHeap<Entry>, version: &mut [u32], u: u32, score: f64| {
            version[u as usize] += 1;
            heap.push(Entry(TotalF64(score), Reverse(u), version[u as usize]));
        };
        let mut phase = 0;
        let mut dug = 0.0;
        let mut refresh = !targets.is_empty();
        while c.work <= 2 * budget {
            if refresh {
                refresh = false;
                dug = 0.0;
                heap.clear();
                let before = c.work;
                for &j in targets.iter().skip(phase % stride).step_by(stride) {
                    if c.stamp[j as usize] != DONE
                        && let Some((score, _)) = c.eval(j, cap)
                    {
                        push(&mut heap, &mut version, j, score * jitter(j));
                    }
                }
                phase += 1;
                refresh_cost = c.work - before;
            }
            let Some(Entry(TotalF64(top_score), Reverse(top_unit), top_ver)) = heap.pop() else {
                if targets.is_empty() || order.len() == n {
                    break;
                }
                if phase % stride == 0 {
                    if !total.is_finite() || !cap.is_finite() || cap >= total {
                        break;
                    }
                    cap *= 2.0;
                }
                refresh = true;
                continue;
            };
            let j = top_unit as usize;
            if c.stamp[j] == DONE || version[j] != top_ver {
                continue;
            }
            // Scores go stale as cones are dug, so the best one is walked again.
            let Some((score, periods)) = c.eval(top_unit, cap) else {
                continue;
            };
            let score = score * jitter(top_unit);
            if score < top_score && heap.peek().is_some_and(|next| next.0.0 > score) {
                push(&mut heap, &mut version, top_unit, score);
                continue;
            }
            let mut cone = std::mem::take(&mut c.cone);
            cone.sort_unstable_by_key(|&u| rank[self.units[u as usize] as usize]);
            for &u in &cone {
                c.stamp[u as usize] = DONE;
            }
            order.extend_from_slice(&cone);
            dug += periods;
            // Spread the refreshes the budget still pays for over the rest of the dig.
            let left = budget.saturating_sub(c.work);
            if left > refresh_cost && dug * (left / refresh_cost.max(1)) as f64 >= total {
                refresh = true;
            } else {
                front.clear();
                let fmark = c.next_mark();
                for &u in &cone {
                    for &s in self.successors(u as usize) {
                        let si = s as usize;
                        let st = c.stamp[si];
                        if st != DONE && st != fmark && self.values[si] > 0.0 {
                            c.stamp[si] = fmark;
                            front.push(s);
                        }
                    }
                }
                for &s in &front {
                    if let Some((score, _)) = c.eval(s, cap) {
                        push(&mut heap, &mut version, s, score * jitter(s));
                    }
                }
            }
            c.cone = cone;
        }
        let mut rest: Vec<u32> = (0..n as u32)
            .filter(|&u| c.stamp[u as usize] != DONE)
            .collect();
        rest.sort_unstable_by_key(|&u| rank[self.units[u as usize] as usize]);
        order.extend(rest);
        (order, c.work)
    }

    /// A cone order with seeded noise: cones of a tenth of a period to about one and a half,
    /// and scores scaled by 0.5 to 1.5.
    pub fn noisy_cone_order(&self, rank: &[u32], seed: u64, stream: u64) -> (Vec<u32>, u64) {
        let mut rng = Xoshiro256PlusPlus::stream(seed, stream);
        let mut unit = || (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        let periods = 0.1 * 15f64.powf(unit());
        let noise: Vec<f64> = self.units.iter().map(|_| 0.5 + unit()).collect();
        let budget = CONE_WORK * self.units.len() as u64;
        self.cone_order(periods, rank, |u| noise[u as usize], budget)
    }

    /// List scheduling (Chicoisne et al. 2012, Algorithm 3): in `order`, each unit takes the
    /// first period from its predecessors' on with room. A row with a lower limit has room up
    /// to the lower limit plus `fill` times the distance to the upper one, so a low `fill`
    /// leaves more for the later periods. Then, in reverse, units that cost money move to the
    /// last period their successors and the limits allow, or out of the schedule when nothing
    /// needs them, unless the period they leave needs them for a lower limit. None when a unit
    /// of a slab that is not the last finds no period.
    pub fn schedule(&self, order: &[u32], fill: f64) -> Option<Vec<i32>> {
        let (p, t0, k) = (self.p, self.t0, self.k);
        let nr = p.rows.len();
        // Period-major `[t * nr + r]` usage and precomputed tolerances.
        let mut used = vec![0.0; k * nr];
        let mut upper_tol = vec![f64::INFINITY; k * nr];
        let mut lower = vec![0.0; k * nr];
        let mut paced_tol = vec![f64::INFINITY; k * nr];
        let mut has_lower = false;
        for t in 0..k {
            let base = t * nr;
            for (r, row) in p.rows.iter().enumerate() {
                let u = row.upper[t0 + t];
                let l = row.lower[t0 + t];
                if u.is_finite() {
                    let tol = 0.5 * CAP_TOL * u.max(1.0);
                    upper_tol[base + r] = u + tol;
                    if l > 0.0 {
                        paced_tol[base + r] = l + fill * (u - l) + tol;
                    }
                }
                lower[base + r] = l;
                if l > 0.0 {
                    has_lower = true;
                }
            }
        }
        let fits = |used: &[f64], x: usize, t: usize| -> bool {
            let u_row = &used[t * nr..(t + 1) * nr];
            let q_row = &self.q_by_unit[x * nr..(x + 1) * nr];
            let tol_row = &upper_tol[t * nr..(t + 1) * nr];
            for r in 0..nr {
                let q = q_row[r];
                if q != 0.0 && u_row[r] + q > tol_row[r] {
                    return false;
                }
            }
            true
        };
        let paced = |used: &[f64], x: usize, t: usize| -> bool {
            if !has_lower {
                return fits(used, x, t);
            }
            let u_row = &used[t * nr..(t + 1) * nr];
            let q_row = &self.q_by_unit[x * nr..(x + 1) * nr];
            let tol_row = &upper_tol[t * nr..(t + 1) * nr];
            let lo_row = &lower[t * nr..(t + 1) * nr];
            let pt_row = &paced_tol[t * nr..(t + 1) * nr];
            for r in 0..nr {
                let q = q_row[r];
                if q == 0.0 {
                    continue;
                }
                let now = u_row[r];
                if now + q > tol_row[r] {
                    return false;
                }
                let l = lo_row[r];
                if l > 0.0 && now >= l && now + q > pt_row[r] {
                    return false;
                }
            }
            true
        };
        let spares = |used: &[f64], x: usize, t: usize| -> bool {
            if !has_lower {
                return true;
            }
            let u_row = &used[t * nr..(t + 1) * nr];
            let q_row = &self.q_by_unit[x * nr..(x + 1) * nr];
            let lo_row = &lower[t * nr..(t + 1) * nr];
            for r in 0..nr {
                let l = lo_row[r];
                let q = q_row[r];
                if l > 0.0 && q != 0.0 && u_row[r] - q < l {
                    return false;
                }
            }
            true
        };
        let shift = |used: &mut [f64], x: usize, t: usize, sign: f64| {
            let u_row = &mut used[t * nr..(t + 1) * nr];
            let q_row = &self.q_by_unit[x * nr..(x + 1) * nr];
            for r in 0..nr {
                u_row[r] += sign * q_row[r];
            }
        };
        let mut period = vec![UNMINED; self.units.len()];
        for &x_u32 in order {
            let x = x_u32 as usize;
            let mut t = self.earliest_rel[x];
            for &q in self.predecessors(x) {
                t = match period[q as usize] {
                    UNMINED => k,
                    q => t.max(q as usize),
                };
            }
            while t < k && !paced(&used, x, t) {
                t += 1;
            }
            if t < k {
                period[x] = t as i32;
                shift(&mut used, x, t, 1.0);
            } else if !self.last {
                return None;
            }
        }
        for &x_u32 in order.iter().rev() {
            let x = x_u32 as usize;
            let now = period[x];
            if now == UNMINED || self.values[x] > 0.0 || !spares(&used, x, now as usize) {
                continue;
            }
            let until = self
                .successors(x)
                .iter()
                .map(|&s| period[s as usize])
                .filter(|&q| q != UNMINED)
                .min();
            shift(&mut used, x, now as usize, -1.0);
            period[x] = match until {
                None if self.last => UNMINED,
                _ => {
                    let until = until.unwrap_or(k as i32 - 1) as usize;
                    let t = (now as usize + 1..=until)
                        .rev()
                        .find(|&t| fits(&used, x, t))
                        .unwrap_or(now as usize);
                    shift(&mut used, x, t, 1.0);
                    t as i32
                }
            };
        }
        for q in &mut period {
            if *q != UNMINED {
                *q += t0 as i32;
            }
        }
        Some(period)
    }

    /// `(violation, NPV)` of the slab's periods with its units mined in `period`.
    pub fn score(&self, period: &[i32]) -> (f64, f64) {
        let (p, t0, k) = (self.p, self.t0, self.k);
        let nr = p.rows.len();
        let mut used = vec![0.0; k * nr];
        let mut npv = 0.0;
        for (x, &t) in period.iter().enumerate() {
            if t != UNMINED {
                let tu = t as usize;
                npv += p.discount[tu] * self.values[x];
                let u_row = &mut used[(tu - t0) * nr..(tu - t0 + 1) * nr];
                let q_row = &self.q_by_unit[x * nr..(x + 1) * nr];
                for r in 0..nr {
                    u_row[r] += q_row[r];
                }
            }
        }
        let mut violation = 0.0;
        for t in 0..k {
            let u_row = &used[t * nr..(t + 1) * nr];
            for r in 0..nr {
                violation += p.row_violation(r, t0 + t, u_row[r]);
            }
        }
        (violation, npv)
    }

    /// Scatters a slab schedule back to global periods (`UNMINED` outside the slab).
    pub fn scatter(&self, part: &[i32]) -> Vec<i32> {
        let mut period = vec![UNMINED; self.p.n()];
        for (&u, &t) in self.units.iter().zip(part) {
            period[u as usize] = t;
        }
        period
    }
}

/// Rank of every unit by `(expected time, depth, id)`, a topological order.
pub(crate) fn rank_of(order: &[u32]) -> Vec<u32> {
    let mut rank = vec![0; order.len()];
    for (k, &u) in order.iter().enumerate() {
        rank[u as usize] = k as u32;
    }
    rank
}
