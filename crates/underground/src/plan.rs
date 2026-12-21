//! Integer activity plans with exact progress arithmetic, and the finish-to-start
//! constructive repair, pruning, justification, and insertion passes that build them.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::ops::Range;

use mineplanning_core::NeumaierSum;
use mineplanning_solver::pseudoflow::scaled_tie_threshold;
use mineplanning_solver::{PrecedenceGraph, PseudoflowWorkspace, SelectionRule};
use rayon::prelude::*;

use crate::cpm::DONE_TOL;
use crate::order::{next_stamp, ordered_bits, search_with_chain_state, sort_by_score};

/// Resource rows: development metres, hoisted stope tonnes, backfill cubic metres.
pub(crate) const RESOURCES: usize = 3;

pub(crate) const NONE: u32 = u32::MAX;

/// Everything the passes need about one scheduling instance, stored in flat CSR and compact
/// metadata arrays with a pre-built static closure graph.
pub(crate) struct Instance {
    pub n: usize,
    pub t: usize,
    /// Maximum progress fraction, `a * T + t`.
    pub rho: Vec<f64>,
    pub df: Vec<f64>,
    pub value: Vec<f64>,
    pub quantity: Vec<f64>,
    pub resource: Vec<u8>,
    /// Period limits, `r * T + t`, `+inf` where unlimited.
    pub caps: Vec<f64>,
    /// Horizon sum of `caps` per resource, for `cone_density`.
    pub total_caps: [f64; RESOURCES],
    pub max_active: Option<u32>,
    /// Dense level index of stope production activities, `NONE` otherwise.
    pub level_slot: Vec<u32>,
    pub num_levels: usize,
    /// Predecessors in flat CSR.
    pub pred_off: Vec<u32>,
    pub pred_id: Vec<u32>,
    pub pred_lag: Vec<u16>,
    /// Successors in flat CSR.
    pub succ_off: Vec<u32>,
    pub succ_id: Vec<u32>,
    pub succ_lag: Vec<u16>,
    /// Topological order and its inverse position map.
    pub order: Vec<u32>,
    pub pos: Vec<u32>,
    /// Early start and finish per activity, `NONE` when unschedulable.
    pub es: Vec<u32>,
    pub ef: Vec<u32>,
    /// Can finish within the horizon with its predecessors and, for a stope, its backfill.
    pub schedulable: Vec<bool>,
    /// Backfill activity of a production activity, `NONE` otherwise.
    pub fill: Vec<u32>,
    /// Production activity owning a backfill activity, `NONE` otherwise.
    pub owner: Vec<u32>,
    /// Static closure node id of each activity (with `(prod, backfill)` pre-contracted).
    pub closure_node: Vec<u32>,
    /// Static precedence graph over contracted closure nodes for `keep_closure`.
    pub closure_graph: PrecedenceGraph,
}

impl Instance {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n: usize,
        t: usize,
        rho: Vec<f64>,
        df: Vec<f64>,
        value: Vec<f64>,
        quantity: Vec<f64>,
        resource: Vec<u8>,
        caps: Vec<f64>,
        max_active: Option<u32>,
        level_slot: Vec<u32>,
        num_levels: usize,
        preds: &[Vec<(usize, u16)>],
        succs: &[Vec<(usize, u16)>],
        order_usize: &[usize],
        es_opt: &[Option<usize>],
        ef_opt: &[Option<usize>],
        schedulable: Vec<bool>,
        fill_opt: &[Option<usize>],
    ) -> Self {
        let mut pred_off = Vec::with_capacity(n + 1);
        let pred_total: usize = preds.iter().map(Vec::len).sum();
        let mut pred_id = Vec::with_capacity(pred_total);
        let mut pred_lag = Vec::with_capacity(pred_total);
        pred_off.push(0u32);
        for list in preds {
            for &(i, lag) in list {
                pred_id.push(i as u32);
                pred_lag.push(lag);
            }
            pred_off.push(pred_id.len() as u32);
        }

        let mut succ_off = Vec::with_capacity(n + 1);
        let succ_total: usize = succs.iter().map(Vec::len).sum();
        let mut succ_id = Vec::with_capacity(succ_total);
        let mut succ_lag = Vec::with_capacity(succ_total);
        succ_off.push(0u32);
        for list in succs {
            for &(j, lag) in list {
                succ_id.push(j as u32);
                succ_lag.push(lag);
            }
            succ_off.push(succ_id.len() as u32);
        }

        let order: Vec<u32> = order_usize.iter().map(|&a| a as u32).collect();
        let mut pos = vec![0u32; n];
        for (i, &a) in order.iter().enumerate() {
            pos[a as usize] = i as u32;
        }

        let es: Vec<u32> = es_opt
            .iter()
            .map(|e| e.map_or(NONE, |v| v as u32))
            .collect();
        let ef: Vec<u32> = ef_opt
            .iter()
            .map(|e| e.map_or(NONE, |v| v as u32))
            .collect();

        let mut fill = vec![NONE; n];
        let mut owner = vec![NONE; n];
        for (a, &f) in fill_opt.iter().enumerate() {
            if let Some(b) = f {
                fill[a] = b as u32;
                owner[b] = a as u32;
            }
        }

        let mut total_caps = [0.0; RESOURCES];
        for r in 0..RESOURCES {
            total_caps[r] = caps[r * t..(r + 1) * t].iter().sum();
        }

        // Static closure graph with each `(prod, backfill)` pair pre-contracted into one node.
        let mut closure_node = vec![NONE; n];
        let mut n_cnodes = 0u32;
        for a in 0..n {
            if closure_node[a] == NONE {
                closure_node[a] = n_cnodes;
                if fill[a] != NONE {
                    closure_node[fill[a] as usize] = n_cnodes;
                }
                n_cnodes += 1;
            }
        }
        let mut c_arcs = Vec::with_capacity(pred_total);
        for a in 0..n {
            let ca = closure_node[a];
            for &i in &pred_id[pred_off[a] as usize..pred_off[a + 1] as usize] {
                let ci = closure_node[i as usize];
                if ci != ca {
                    c_arcs.push((ca, ci));
                }
            }
        }
        let closure_graph = PrecedenceGraph::from_arcs(n_cnodes, c_arcs)
            .expect("the activity network with (prod, backfill) contracted is acyclic");

        Self {
            n,
            t,
            rho,
            df,
            value,
            quantity,
            resource,
            caps,
            total_caps,
            max_active,
            level_slot,
            num_levels,
            pred_off,
            pred_id,
            pred_lag,
            succ_off,
            succ_id,
            succ_lag,
            order,
            pos,
            es,
            ef,
            schedulable,
            fill,
            owner,
            closure_node,
            closure_graph,
        }
    }

    #[inline]
    pub fn pred_range(&self, a: usize) -> Range<usize> {
        self.pred_off[a] as usize..self.pred_off[a + 1] as usize
    }

    #[inline]
    pub fn pred_ids(&self, a: usize) -> &[u32] {
        &self.pred_id[self.pred_range(a)]
    }

    #[inline]
    pub fn succ_range(&self, a: usize) -> Range<usize> {
        self.succ_off[a] as usize..self.succ_off[a + 1] as usize
    }

    #[inline]
    pub fn succ_ids(&self, a: usize) -> &[u32] {
        &self.succ_id[self.succ_range(a)]
    }

    #[inline]
    pub fn duration(&self, a: usize) -> usize {
        let (s, f) = (self.es[a], self.ef[a]);
        if s != NONE && f != NONE {
            (f - s + 1) as usize
        } else {
            1
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Plan {
    /// Fraction of each activity done in each period, `a * T + t`.
    pub dw: Vec<f64>,
    pub load: Vec<f64>,
    pub active: Vec<u32>,
    pub start: Vec<i32>,
    pub finish: Vec<i32>,
}

impl Plan {
    pub fn empty(inst: &Instance) -> Self {
        Self {
            dw: vec![0.0; inst.n * inst.t],
            load: vec![0.0; RESOURCES * inst.t],
            active: vec![0; inst.num_levels * inst.t],
            start: vec![-1; inst.n],
            finish: vec![-1; inst.n],
        }
    }

    /// Resets the plan to empty in place, touching only scheduled activities' active windows.
    pub fn reset(&mut self, inst: &Instance) {
        let tt = inst.t;
        for a in 0..inst.n {
            let s = self.start[a];
            if s >= 0 {
                let f = self.finish[a] as usize;
                let base = a * tt;
                self.dw[base + s as usize..=base + f].fill(0.0);
                self.start[a] = -1;
                self.finish[a] = -1;
            }
        }
        self.load.fill(0.0);
        self.active.fill(0);
    }

    #[inline]
    pub fn scheduled(&self, a: usize) -> bool {
        self.finish[a] >= 0
    }

    pub fn remove(&mut self, inst: &Instance, a: usize) {
        let s = self.start[a];
        if s < 0 {
            return;
        }
        let f = self.finish[a] as usize;
        let s = s as usize;
        let tt = inst.t;
        let base = a * tt;
        let r_base = inst.resource[a] as usize * tt;
        let q = inst.quantity[a];
        let l = inst.level_slot[a];
        if l != NONE {
            let l_base = l as usize * tt;
            for t in s..=f {
                let w = self.dw[base + t];
                if w != 0.0 {
                    self.dw[base + t] = 0.0;
                    self.load[r_base + t] -= q * w;
                    self.active[l_base + t] -= 1;
                }
            }
        } else {
            for t in s..=f {
                let w = self.dw[base + t];
                if w != 0.0 {
                    self.dw[base + t] = 0.0;
                    self.load[r_base + t] -= q * w;
                }
            }
        }
        self.start[a] = -1;
        self.finish[a] = -1;
    }

    /// Writes a complete profile for an activity that is not scheduled, bounded to `lo..=hi`.
    fn apply_range(&mut self, inst: &Instance, a: usize, profile: &[f64], lo: usize, hi: usize) {
        let tt = inst.t;
        let base = a * tt;
        let r_base = inst.resource[a] as usize * tt;
        let q = inst.quantity[a];
        let l = inst.level_slot[a];
        let mut first = -1i32;
        let mut last = -1i32;
        if l != NONE {
            let l_base = l as usize * tt;
            for t in lo..=hi {
                let w = profile[t];
                if w != 0.0 {
                    self.dw[base + t] = w;
                    self.load[r_base + t] += q * w;
                    self.active[l_base + t] += 1;
                    if first < 0 {
                        first = t as i32;
                    }
                    last = t as i32;
                }
            }
        } else {
            for t in lo..=hi {
                let w = profile[t];
                if w != 0.0 {
                    self.dw[base + t] = w;
                    self.load[r_base + t] += q * w;
                    if first < 0 {
                        first = t as i32;
                    }
                    last = t as i32;
                }
            }
        }
        self.start[a] = first;
        self.finish[a] = last;
    }

    /// Remaining progress capacity of activity `a` in period `t`, and whether a resource cap binds.
    #[inline]
    fn avail(&self, inst: &Instance, a: usize, t: usize) -> (f64, bool) {
        let tt = inst.t;
        let l = inst.level_slot[a];
        if l != NONE
            && inst
                .max_active
                .is_some_and(|n| self.active[l as usize * tt + t] >= n)
        {
            return (0.0, false);
        }
        let mut avail = inst.rho[a * tt + t];
        let mut cap_bound = false;
        let q = inst.quantity[a];
        let r = inst.resource[a] as usize;
        let cap = inst.caps[r * tt + t];
        if q > 0.0 && cap.is_finite() {
            let room = ((cap - self.load[r * tt + t]) / q).max(0.0);
            if room < avail {
                avail = room;
                cap_bound = true;
            }
        }
        (avail, cap_bound)
    }

    /// Completes activity `a` within periods `[s, deadline]` using caller-owned zeroed `take_buf`.
    /// Restores `take_buf` to all zeros before returning.
    fn place_with_buf(
        &mut self,
        inst: &Instance,
        a: usize,
        s: usize,
        deadline: usize,
        backward: bool,
        take_buf: &mut [f64],
    ) -> bool {
        let tt = inst.t;
        if !inst.schedulable[a] || s > deadline || deadline >= tt {
            return false;
        }
        let mut rem = 1.0;
        let mut lo = usize::MAX;
        let mut hi = 0usize;
        for k in 0..=deadline - s {
            let t = if backward { deadline - k } else { s + k };
            let (avail, cap_bound) = self.avail(inst, a, t);
            if avail <= 0.0 {
                continue;
            }
            // Snap to completion within DONE_TOL of the rate, but only within 1e-12 of a
            // binding capacity, so a capacity is never exceeded by more than rounding.
            let tol = if cap_bound { 1e-12 } else { DONE_TOL };
            lo = lo.min(t);
            hi = hi.max(t);
            if avail >= rem - tol {
                take_buf[t] = rem;
                rem = 0.0;
                break;
            }
            take_buf[t] = avail;
            rem -= avail;
        }
        if rem > 0.0 {
            if lo <= hi {
                take_buf[lo..=hi].fill(0.0);
            }
            return false;
        }
        self.apply_range(inst, a, take_buf, lo, hi);
        take_buf[lo..=hi].fill(0.0);
        true
    }

    /// Completes activity `a` within periods `[s, deadline]` at its rate and the remaining
    /// capacity, earliest periods first or (`backward`) latest first. Returns false and
    /// changes nothing when it cannot complete.
    pub fn place(
        &mut self,
        inst: &Instance,
        a: usize,
        s: usize,
        deadline: usize,
        backward: bool,
    ) -> bool {
        let mut take = vec![0.0; inst.t];
        self.place_with_buf(inst, a, s, deadline, backward, &mut take)
    }

    /// Completes activity `a` in the periods of `profile`, as close to it as the rate and the
    /// remaining capacity allow. Returns false and changes nothing when it cannot complete.
    pub fn follow(&mut self, inst: &Instance, a: usize, profile: &[f64]) -> bool {
        let tt = inst.t;
        if !inst.schedulable[a] {
            return false;
        }
        let most: Vec<f64> = (0..tt)
            .map(|t| {
                if profile[t] <= 0.0 {
                    0.0
                } else {
                    self.avail(inst, a, t).0
                }
            })
            .collect();
        let mut take: Vec<f64> = (0..tt).map(|t| profile[t].min(most[t])).collect();
        let mut rem = 1.0 - take.iter().sum::<f64>();
        for t in 0..tt {
            // Also takes back what a profile a little above 1 holds too much.
            let more = rem.clamp(-take[t], most[t] - take[t]);
            take[t] += more;
            rem -= more;
        }
        if rem > 1e-12 {
            return false;
        }
        if tt > 0 {
            self.apply_range(inst, a, &take, 0, tt - 1);
        }
        true
    }

    /// Removes any scheduled stope whose backfill is not scheduled.
    pub fn drop_unfilled(&mut self, inst: &Instance) {
        for a in 0..inst.n {
            let b = inst.fill[a];
            if b != NONE && self.scheduled(a) && !self.scheduled(b as usize) {
                self.remove(inst, a);
            }
        }
    }

    /// Places every activity in `group` in order, rolling back if any fails.
    fn place_group_with_buf(
        &mut self,
        inst: &Instance,
        group: &[usize],
        take_buf: &mut [f64],
    ) -> bool {
        let mut placed = 0;
        for &a in group {
            let ok = self
                .earliest_start(inst, a)
                .is_some_and(|s| self.place_with_buf(inst, a, s, inst.t - 1, false, take_buf));
            if !ok {
                break;
            }
            placed += 1;
        }
        if placed == group.len() {
            true
        } else {
            for &a in group[..placed].iter().rev() {
                self.remove(inst, a);
            }
            false
        }
    }

    /// First period `a` may start: its early start and every predecessor's finish plus one
    /// plus lag. None when a predecessor is unscheduled.
    #[inline]
    pub fn earliest_start(&self, inst: &Instance, a: usize) -> Option<usize> {
        let es = inst.es[a];
        if es == NONE {
            return None;
        }
        let mut s = es as usize;
        for e in inst.pred_range(a) {
            let fi = self.finish[inst.pred_id[e] as usize];
            if fi < 0 {
                return None;
            }
            s = s.max(fi as usize + 1 + inst.pred_lag[e] as usize);
        }
        Some(s)
    }

    /// Last period `a` may finish in without delaying a scheduled successor.
    #[inline]
    pub fn deadline(&self, inst: &Instance, a: usize) -> Option<usize> {
        let mut d = inst.t as i64 - 1;
        for e in inst.succ_range(a) {
            let sj = self.start[inst.succ_id[e] as usize];
            if sj >= 0 {
                d = d.min(sj as i64 - 1 - inst.succ_lag[e] as i64);
            }
        }
        (d >= 0).then_some(d as usize)
    }

    #[inline]
    pub fn value_of(&self, inst: &Instance, a: usize) -> f64 {
        let s = self.start[a];
        if s < 0 {
            return 0.0;
        }
        let f = self.finish[a] as usize;
        let base = a * inst.t;
        let mut sum = 0.0;
        for t in s as usize..=f {
            sum += inst.df[t] * self.dw[base + t];
        }
        sum * inst.value[a]
    }

    pub fn npv(&self, inst: &Instance) -> f64 {
        let mut s = NeumaierSum::new();
        for a in 0..inst.n {
            if self.scheduled(a) {
                s.add(self.value_of(inst, a));
            }
        }
        s.total()
    }
}

/// Reusable per-chain workspace for zero-allocation list scheduling and improvement passes.
struct PlanWorkspace {
    plan: Plan,
    seen: Vec<u32>,
    stamp: u32,
    group: Vec<usize>,
    old_buf: Vec<f64>,
    take_buf: Vec<f64>,
    weights: Vec<f64>,
    pf: Option<PseudoflowWorkspace>,
    stopes: Vec<usize>,
}

impl PlanWorkspace {
    fn new(inst: &Instance) -> Self {
        let mut stopes: Vec<usize> = (0..inst.n)
            .filter(|&p| inst.fill[p] != NONE && inst.value[p] > 0.0)
            .collect();
        stopes.sort_by(|&a, &b| inst.value[b].total_cmp(&inst.value[a]).then(a.cmp(&b)));
        Self {
            plan: Plan::empty(inst),
            seen: vec![0u32; inst.n],
            stamp: 0,
            group: Vec::with_capacity(inst.n),
            old_buf: vec![0.0; inst.t],
            take_buf: vec![0.0; inst.t],
            weights: vec![-1.0; inst.closure_graph.n_nodes() as usize],
            pf: None,
            stopes,
        }
    }
}

#[inline]
fn better(new: f64, old: f64) -> bool {
    new > old + 1e-9 * old.abs().max(1.0)
}

/// Places the selected activities in a precedence-feasible priority order (smallest `key`
/// first), each from `max(release, earliest start)` at its rate and the remaining capacity.
/// An activity that cannot complete stays unscheduled, and so do its successors; a stope
/// whose backfill cannot complete is removed.
fn construct_into(
    inst: &Instance,
    selected: &[bool],
    release: &[usize],
    key: &[f64],
    plan: &mut Plan,
    take_buf: &mut [f64],
) {
    let n = inst.n;
    plan.reset(inst);
    let mut waiting: Vec<u32> = (0..n)
        .map(|a| {
            inst.pred_ids(a)
                .iter()
                .filter(|&&i| selected[i as usize])
                .count() as u32
        })
        .collect();
    let rank = |a: usize| (ordered_bits(key[a]), inst.pos[a]);
    let mut heap: BinaryHeap<Reverse<((i64, u32), usize)>> = (0..n)
        .filter(|&a| selected[a] && waiting[a] == 0)
        .map(|a| Reverse((rank(a), a)))
        .collect();
    while let Some(Reverse((_, a))) = heap.pop() {
        if let Some(s0) = plan.earliest_start(inst, a) {
            let s = s0.max(release[a]);
            if !plan.place_with_buf(inst, a, s, inst.t - 1, false, take_buf) && s > s0 {
                plan.place_with_buf(inst, a, s0, inst.t - 1, false, take_buf);
            }
        }
        for &j in inst.succ_ids(a) {
            let j = j as usize;
            if selected[j] {
                waiting[j] -= 1;
                if waiting[j] == 0 {
                    heap.push(Reverse((rank(j), j)));
                }
            }
        }
    }
    plan.drop_unfilled(inst);
}

/// Removes scheduled activities that lose value and unlock nothing: a costly activity with
/// no scheduled successor, or a stope whose production and backfill together lose value.
fn prune(inst: &Instance, plan: &mut Plan) -> bool {
    let mut changed_any = false;
    loop {
        let mut changed = false;
        for &a in inst.order.iter().rev() {
            let a = a as usize;
            if !plan.scheduled(a) || inst.succ_ids(a).iter().any(|&j| plan.scheduled(j as usize)) {
                continue;
            }
            let owner = inst.owner[a];
            if owner != NONE && plan.scheduled(owner as usize) {
                let p = owner as usize;
                if plan.value_of(inst, p) + plan.value_of(inst, a) < 0.0 {
                    plan.remove(inst, a);
                    plan.remove(inst, p);
                    changed = true;
                }
            } else if plan.value_of(inst, a) < 0.0 {
                plan.remove(inst, a);
                changed = true;
            }
        }
        changed_any |= changed;
        if !changed {
            return changed_any;
        }
    }
}

/// Re-places one activity between its scheduled neighbours, latest periods first for a
/// costly activity and earliest first otherwise, and keeps the move unless it loses value.
fn try_move(
    inst: &Instance,
    plan: &mut Plan,
    a: usize,
    backward: bool,
    old_buf: &mut [f64],
    take_buf: &mut [f64],
) -> bool {
    let (Some(s), Some(d)) = (plan.earliest_start(inst, a), plan.deadline(inst, a)) else {
        return false;
    };
    let old_s = plan.start[a] as usize;
    let old_f = plan.finish[a] as usize;
    let base = a * inst.t;
    // O(1) fast-path skip when already maximally tight against its rate and boundary.
    if backward {
        if old_f == d && (old_s + 1..=d).all(|t| plan.dw[base + t] == inst.rho[base + t]) {
            return false;
        }
    } else if old_s == s && (s..old_f).all(|t| plan.dw[base + t] == inst.rho[base + t]) {
        return false;
    }
    old_buf[old_s..=old_f].copy_from_slice(&plan.dw[base + old_s..=base + old_f]);
    let old_value = plan.value_of(inst, a);
    plan.remove(inst, a);
    if plan.place_with_buf(inst, a, s, d, backward, take_buf) {
        if plan.value_of(inst, a) >= old_value - 1e-12 * old_value.abs().max(1.0) {
            return plan.start[a] as usize != old_s
                || plan.finish[a] as usize != old_f
                || plan.dw[base + old_s..=base + old_f] != old_buf[old_s..=old_f];
        }
        plan.remove(inst, a);
    }
    plan.apply_range(inst, a, old_buf, old_s, old_f);
    false
}

/// Shifts costly activities as late and the others as early as their scheduled neighbours
/// and the capacities allow.
fn justify(inst: &Instance, plan: &mut Plan, old_buf: &mut [f64], take_buf: &mut [f64]) -> bool {
    let mut changed = false;
    for &a in inst.order.iter().rev() {
        let a = a as usize;
        if plan.scheduled(a) && inst.value[a] < 0.0 {
            changed |= try_move(inst, plan, a, true, old_buf, take_buf);
        }
    }
    for &a in &inst.order {
        let a = a as usize;
        if plan.scheduled(a) && inst.value[a] >= 0.0 {
            changed |= try_move(inst, plan, a, false, old_buf, take_buf);
        }
    }
    changed
}

/// Collects the unscheduled predecessor/backfill cone of `seeds` in topological order, or
/// returns `false` if any activity in the cone is unschedulable.
fn collect_cone(
    inst: &Instance,
    plan: &Plan,
    seeds: &[usize],
    seen: &mut [u32],
    stamp: u32,
    group: &mut Vec<usize>,
) -> bool {
    group.clear();
    for &s in seeds {
        if !plan.scheduled(s) && seen[s] != stamp {
            if !inst.schedulable[s] {
                return false;
            }
            seen[s] = stamp;
            group.push(s);
        }
    }
    let mut head = 0;
    while head < group.len() {
        let a = group[head];
        head += 1;
        for &i in inst.pred_ids(a) {
            let i = i as usize;
            if seen[i] != stamp && !plan.scheduled(i) {
                if !inst.schedulable[i] {
                    return false;
                }
                seen[i] = stamp;
                group.push(i);
            }
        }
        let b = inst.fill[a];
        if b != NONE {
            let b = b as usize;
            if seen[b] != stamp && !plan.scheduled(b) {
                if !inst.schedulable[b] {
                    return false;
                }
                seen[b] = stamp;
                group.push(b);
            }
        }
    }
    group.sort_unstable_by_key(|&a| inst.pos[a]);
    true
}

/// Tries to add each unscheduled stope with its unscheduled predecessors and its backfill,
/// best undiscounted value first, and keeps an addition that raises the NPV.
fn insert_stopes(
    inst: &Instance,
    plan: &mut Plan,
    stopes: &[usize],
    seen: &mut [u32],
    stamp: &mut u32,
    group: &mut Vec<usize>,
    take_buf: &mut [f64],
) -> bool {
    let mut cur_npv = plan.npv(inst);
    let mut changed = false;
    for &p in stopes {
        if plan.scheduled(p) {
            continue;
        }
        let b = if inst.fill[p] != NONE {
            inst.fill[p] as usize
        } else {
            p
        };
        let st = next_stamp(seen, stamp);
        if !collect_cone(inst, plan, &[p, b], seen, st, group) {
            continue;
        }
        if plan.place_group_with_buf(inst, group, take_buf) {
            let mut delta = NeumaierSum::new();
            for &x in group.iter() {
                delta.add(plan.value_of(inst, x));
            }
            let next_npv = cur_npv + delta.total();
            if better(next_npv, cur_npv) {
                cur_npv = next_npv;
                changed = true;
            } else {
                for &x in group.iter().rev() {
                    plan.remove(inst, x);
                }
            }
        }
    }
    changed
}

/// Activities that earn: the targets of a list schedule, each to be completed within the
/// horizon with everything it needs.
fn targets(inst: &Instance) -> Vec<u32> {
    (0..inst.n as u32)
        .filter(|&a| {
            let a = a as usize;
            inst.schedulable[a]
                && (inst.value[a] > 0.0
                    || (inst.fill[a] != NONE && inst.value[inst.fill[a] as usize] > 0.0))
        })
        .collect()
}

/// Value of activity `a` with everything it needs, over the largest share of a resource of the
/// horizon that takes. Uses caller-owned generation-stamped `seen` and `cone` buffers.
fn cone_density(
    inst: &Instance,
    a: usize,
    seen: &mut [u32],
    stamp: u32,
    cone: &mut Vec<usize>,
) -> f64 {
    cone.clear();
    seen[a] = stamp;
    cone.push(a);
    let (mut value, mut used) = (0.0, [0.0; RESOURCES]);
    while let Some(u) = cone.pop() {
        value += inst.value[u];
        used[inst.resource[u] as usize] += inst.quantity[u];
        for &i in inst.pred_ids(u) {
            let i = i as usize;
            if seen[i] != stamp {
                seen[i] = stamp;
                cone.push(i);
            }
        }
        let b = inst.fill[u];
        if b != NONE {
            let b = b as usize;
            if seen[b] != stamp {
                seen[b] = stamp;
                cone.push(b);
            }
        }
    }
    let share = (0..RESOURCES)
        .map(|r| used[r] / inst.total_caps[r])
        .fold(1e-9, f64::max);
    value / share
}

/// Serial list schedule executed inside a reusable `PlanWorkspace`.
fn list_schedule_in(inst: &Instance, ws: &mut PlanWorkspace, order: &[u32]) -> f64 {
    ws.plan.reset(inst);
    for &target in order {
        let target = target as usize;
        if !ws.plan.scheduled(target) {
            let st = next_stamp(&mut ws.seen, &mut ws.stamp);
            if collect_cone(inst, &ws.plan, &[target], &mut ws.seen, st, &mut ws.group) {
                ws.plan
                    .place_group_with_buf(inst, &ws.group, &mut ws.take_buf);
            }
        }
    }
    keep_closure(inst, ws);
    justify(inst, &mut ws.plan, &mut ws.old_buf, &mut ws.take_buf);
    ws.plan.npv(inst)
}

/// Keeps the part of the plan worth most at its present times: the maximum closure of the
/// scheduled activities under their predecessors, a stope and its backfill as one.
/// Uses the static pre-contracted `PrecedenceGraph` on `inst` and the chain-local
/// `PseudoflowWorkspace` on `ws`.
fn keep_closure(inst: &Instance, ws: &mut PlanWorkspace) {
    if ws.weights.is_empty() {
        return;
    }
    ws.weights.fill(-1.0);
    let mut any_sched = false;
    let mut any_pos = false;
    let mut any_nonpos = false;
    let mut min_sched = f64::INFINITY;
    let mut max_abs = 1.0_f64;
    for a in 0..inst.n {
        if !ws.plan.scheduled(a) || inst.owner[a] != NONE {
            continue;
        }
        let mut v = ws.plan.value_of(inst, a);
        let b = inst.fill[a];
        if b != NONE && ws.plan.scheduled(b as usize) {
            v += ws.plan.value_of(inst, b as usize);
        }
        ws.weights[inst.closure_node[a] as usize] = v;
        any_sched = true;
        any_pos |= v > 0.0;
        any_nonpos |= v <= 0.0;
        min_sched = min_sched.min(v);
        max_abs = max_abs.max(v.abs());
    }
    if !any_sched {
        return;
    }
    if !any_pos {
        ws.plan.reset(inst);
        return;
    }
    if !any_nonpos && min_sched > 1e-9 * max_abs {
        return;
    }
    let tie = scaled_tie_threshold(&ws.weights);
    let warm = ws.pf.is_some();
    let pf = match &mut ws.pf {
        Some(pf) => {
            pf.warm_update_with(&inst.closure_graph, &ws.weights, tie)
                .expect("finite weights on static closure graph");
            pf
        }
        none => none.insert(
            PseudoflowWorkspace::with_tie_threshold(&inst.closure_graph, &ws.weights, tie)
                .expect("finite weights on static closure graph"),
        ),
    };
    pf.solve_with_rule(&inst.closure_graph, SelectionRule::LowestLabel, warm, None)
        .expect("pseudoflow solve on static closure graph");
    let keep = pf.closure_mask(&inst.closure_graph);
    for a in 0..inst.n {
        if ws.plan.scheduled(a) && !keep[inst.closure_node[a] as usize] {
            ws.plan.remove(inst, a);
        }
    }
}

/// Prune, justify, and insert until a round no longer raises the NPV.
fn improve_with_ws(inst: &Instance, ws: &mut PlanWorkspace) {
    for _ in 0..20 {
        let before = ws.plan.npv(inst);
        prune(inst, &mut ws.plan);
        let moved = justify(inst, &mut ws.plan, &mut ws.old_buf, &mut ws.take_buf);
        let inserted = insert_stopes(
            inst,
            &mut ws.plan,
            &ws.stopes,
            &mut ws.seen,
            &mut ws.stamp,
            &mut ws.group,
            &mut ws.take_buf,
        );
        prune(inst, &mut ws.plan);
        if !better(ws.plan.npv(inst), before) && !moved && !inserted {
            break;
        }
    }
}

/// Prune, justify, and insert until a round no longer raises the NPV.
pub(crate) fn improve(inst: &Instance, plan: &mut Plan) {
    let mut stopes: Vec<usize> = (0..inst.n)
        .filter(|&p| inst.fill[p] != NONE && inst.value[p] > 0.0)
        .collect();
    stopes.sort_by(|&a, &b| inst.value[b].total_cmp(&inst.value[a]).then(a.cmp(&b)));
    let mut seen = vec![0u32; inst.n];
    let mut stamp = 0u32;
    let mut group = Vec::new();
    let mut old_buf = vec![0.0; inst.t];
    let mut take_buf = vec![0.0; inst.t];
    for _ in 0..20 {
        let before = plan.npv(inst);
        prune(inst, plan);
        let moved = justify(inst, plan, &mut old_buf, &mut take_buf);
        let inserted = insert_stopes(
            inst,
            plan,
            &stopes,
            &mut seen,
            &mut stamp,
            &mut group,
            &mut take_buf,
        );
        prune(inst, plan);
        if !better(plan.npv(inst), before) && !moved && !inserted {
            break;
        }
    }
}

/// Precedence-closed selection: drops activities with an unselected predecessor and stopes
/// whose backfill is unselected, to a fixed point.
pub(crate) fn close_selection(
    order: &[usize],
    preds: &[Vec<(usize, u16)>],
    fill: &[Option<usize>],
    selected: &mut [bool],
) {
    loop {
        let mut changed = false;
        for &a in order {
            if selected[a]
                && (preds[a].iter().any(|&(i, _)| !selected[i])
                    || fill[a].is_some_and(|b| !selected[b]))
            {
                selected[a] = false;
                changed = true;
            }
        }
        if !changed {
            return;
        }
    }
}

fn close_selection_inst(inst: &Instance, selected: &mut [bool]) {
    loop {
        let mut changed = false;
        for &a in &inst.order {
            let a = a as usize;
            if selected[a]
                && (inst.pred_ids(a).iter().any(|&i| !selected[i as usize])
                    || (inst.fill[a] != NONE && !selected[inst.fill[a] as usize]))
            {
                selected[a] = false;
                changed = true;
            }
        }
        if !changed {
            return;
        }
    }
}

/// The best plan over the critical-path start and every LP threshold `beta`: activities
/// whose LP completion by the horizon end reaches `beta` are selected, released at the
/// first period their cumulative LP progress reaches `beta` less their duration, and
/// ordered by expected completion `1 + sum_t (1 - W_lp[a, t])`. A seeded search over the
/// order of a list schedule then starts from that plan, the LP, and the value of each
/// activity's cone per scarce resource.
pub(crate) fn best_constructive(
    inst: &Instance,
    w_lp: Option<&[f64]>,
    alphas: &[f64],
    seed: u64,
) -> Plan {
    let all = targets(inst);
    if all.is_empty() {
        return Plan::empty(inst);
    }
    let mut best = rounded(inst, w_lp, alphas);
    let tt = inst.t;
    let mut starts = vec![sort_by_score(&all, |a| match best.start[a] {
        -1 => tt as f64,
        s => f64::from(s),
    })];
    if let Some(w) = w_lp {
        starts.push(sort_by_score(&all, |a| {
            -w[a * tt..(a + 1) * tt].iter().sum::<f64>()
        }));
    }
    let mut seen = vec![0u32; inst.n];
    let mut stamp = 0u32;
    let mut cone = Vec::new();
    let mut density_order: Vec<(f64, u32)> = all
        .iter()
        .map(|&a| {
            let st = next_stamp(&mut seen, &mut stamp);
            (-cone_density(inst, a as usize, &mut seen, st, &mut cone), a)
        })
        .collect();
    density_order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    starts.push(density_order.into_iter().map(|(_, a)| a).collect());

    let (order, _) = search_with_chain_state(
        starts,
        seed,
        || PlanWorkspace::new(inst),
        |ws, order| list_schedule_in(inst, ws, order),
    );
    let mut ws = PlanWorkspace::new(inst);
    list_schedule_in(inst, &mut ws, &order);
    improve_with_ws(inst, &mut ws);
    if better(ws.plan.npv(inst), best.npv(inst)) {
        best = ws.plan;
    }
    best
}

fn rounded(inst: &Instance, w_lp: Option<&[f64]>, alphas: &[f64]) -> Plan {
    let (n, tt) = (inst.n, inst.t);
    let tbar: Option<Vec<f64>> = w_lp.map(|w| {
        (0..n)
            .map(|a| 1.0 + (0..tt).map(|t| 1.0 - w[a * tt + t]).sum::<f64>())
            .collect()
    });
    let total_runs = if w_lp.is_some() { 1 + alphas.len() } else { 1 };
    let results: Vec<(Plan, f64)> = (0..total_runs)
        .into_par_iter()
        .map(|idx| {
            let mut ws = PlanWorkspace::new(inst);
            if idx == 0 {
                let es_key: Vec<f64> = (0..n)
                    .map(|a| {
                        if inst.es[a] == NONE {
                            f64::MAX
                        } else {
                            inst.es[a] as f64
                        }
                    })
                    .collect();
                let release: Vec<usize> = (0..n)
                    .map(|a| {
                        if inst.es[a] == NONE {
                            0
                        } else {
                            inst.es[a] as usize
                        }
                    })
                    .collect();
                let mut sel = inst.schedulable.clone();
                close_selection_inst(inst, &mut sel);
                construct_into(
                    inst,
                    &sel,
                    &release,
                    &es_key,
                    &mut ws.plan,
                    &mut ws.take_buf,
                );
            } else {
                let w = w_lp.expect("w_lp present");
                let tbar = tbar.as_deref().expect("tbar present");
                let beta = alphas[idx - 1];
                let mut sel: Vec<bool> = (0..n)
                    .map(|a| inst.schedulable[a] && w[a * tt + tt - 1] >= beta - 1e-9)
                    .collect();
                close_selection_inst(inst, &mut sel);
                let release: Vec<usize> = (0..n)
                    .map(|a| {
                        let first = (0..tt).find(|&t| w[a * tt + t] >= beta - 1e-9).unwrap_or(0);
                        let es_a = if inst.es[a] == NONE {
                            0
                        } else {
                            inst.es[a] as usize
                        };
                        es_a.max(first.saturating_sub(inst.duration(a) - 1))
                    })
                    .collect();
                construct_into(inst, &sel, &release, tbar, &mut ws.plan, &mut ws.take_buf);
            }
            improve_with_ws(inst, &mut ws);
            let v = ws.plan.npv(inst);
            (ws.plan, v)
        })
        .collect();

    let mut iter = results.into_iter();
    let (mut best, mut best_npv) = iter.next().expect("at least one run");
    for (plan, v) in iter {
        if better(v, best_npv) {
            (best, best_npv) = (plan, v);
        }
    }
    best
}
