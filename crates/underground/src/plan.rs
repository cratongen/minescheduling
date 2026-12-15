//! Integer activity plans with exact progress arithmetic, and the finish-to-start
//! constructive repair, pruning, justification, and insertion passes that build them.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use mineplanning_core::NeumaierSum;

use crate::cpm::DONE_TOL;
use crate::order::{closure, search};

/// Resource rows: development metres, hoisted stope tonnes, backfill cubic metres.
pub(crate) const RESOURCES: usize = 3;

/// Everything the passes need about one scheduling instance.
pub(crate) struct Instance {
    pub n: usize,
    pub t: usize,
    /// Maximum progress fraction, `a * T + t`.
    pub rho: Vec<f64>,
    pub df: Vec<f64>,
    pub value: Vec<f64>,
    pub quantity: Vec<f64>,
    pub resource: Vec<usize>,
    /// Period limits, `r * T + t`, `+inf` where unlimited.
    pub caps: Vec<f64>,
    pub max_active: Option<u32>,
    /// Dense level index of stope production activities, `usize::MAX` otherwise.
    pub level_slot: Vec<usize>,
    pub num_levels: usize,
    pub preds: Vec<Vec<(usize, u16)>>,
    pub succs: Vec<Vec<(usize, u16)>>,
    pub order: Vec<usize>,
    pub es: Vec<Option<usize>>,
    pub ef: Vec<Option<usize>>,
    /// Can finish within the horizon with its predecessors and, for a stope, its backfill.
    pub schedulable: Vec<bool>,
    /// Backfill of a production activity.
    pub fill: Vec<Option<usize>>,
}

impl Instance {
    pub fn duration(&self, a: usize) -> usize {
        match (self.es[a], self.ef[a]) {
            (Some(s), Some(f)) => f - s + 1,
            _ => 1,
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

    pub fn scheduled(&self, a: usize) -> bool {
        self.finish[a] >= 0
    }

    pub fn profile(&self, inst: &Instance, a: usize) -> Vec<f64> {
        self.dw[a * inst.t..(a + 1) * inst.t].to_vec()
    }

    pub fn remove(&mut self, inst: &Instance, a: usize) {
        let tt = inst.t;
        for t in 0..tt {
            let w = self.dw[a * tt + t];
            if w != 0.0 {
                self.dw[a * tt + t] = 0.0;
                self.load[inst.resource[a] * tt + t] -= inst.quantity[a] * w;
                if inst.level_slot[a] != usize::MAX {
                    self.active[inst.level_slot[a] * tt + t] -= 1;
                }
            }
        }
        self.start[a] = -1;
        self.finish[a] = -1;
    }

    /// Writes a complete profile for an activity that is not scheduled.
    pub fn apply(&mut self, inst: &Instance, a: usize, profile: &[f64]) {
        let tt = inst.t;
        for t in 0..tt {
            let w = profile[t];
            if w != 0.0 {
                self.dw[a * tt + t] = w;
                self.load[inst.resource[a] * tt + t] += inst.quantity[a] * w;
                if inst.level_slot[a] != usize::MAX {
                    self.active[inst.level_slot[a] * tt + t] += 1;
                }
                if self.start[a] < 0 {
                    self.start[a] = t as i32;
                }
                self.finish[a] = t as i32;
            }
        }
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
        let tt = inst.t;
        if !inst.schedulable[a] || s > deadline || deadline >= tt {
            return false;
        }
        let q = inst.quantity[a];
        let r = inst.resource[a];
        let mut take = vec![0.0; tt];
        let mut rem = 1.0;
        let periods: Vec<usize> = if backward {
            (s..=deadline).rev().collect()
        } else {
            (s..=deadline).collect()
        };
        for t in periods {
            let mut avail = inst.rho[a * tt + t];
            let mut cap_bound = false;
            let cap = inst.caps[r * tt + t];
            if q > 0.0 && cap.is_finite() {
                let room = ((cap - self.load[r * tt + t]) / q).max(0.0);
                if room < avail {
                    avail = room;
                    cap_bound = true;
                }
            }
            if let (Some(limit), l) = (inst.max_active, inst.level_slot[a])
                && l != usize::MAX
                && self.active[l * tt + t] >= limit
            {
                avail = 0.0;
            }
            if avail <= 0.0 {
                continue;
            }
            // Snap to completion within DONE_TOL of the rate, but only within 1e-12 of a
            // binding capacity, so a capacity is never exceeded by more than rounding.
            let tol = if cap_bound { 1e-12 } else { DONE_TOL };
            if avail >= rem - tol {
                take[t] = rem;
                rem = 0.0;
                break;
            }
            take[t] = avail;
            rem -= avail;
        }
        if rem > 0.0 {
            return false;
        }
        self.apply(inst, a, &take);
        true
    }

    /// Completes activity `a` in the periods of `profile`, as close to it as the rate and the
    /// remaining capacity allow. Returns false and changes nothing when it cannot complete.
    pub fn follow(&mut self, inst: &Instance, a: usize, profile: &[f64]) -> bool {
        let tt = inst.t;
        if !inst.schedulable[a] {
            return false;
        }
        let (q, r, l) = (inst.quantity[a], inst.resource[a], inst.level_slot[a]);
        let most = |t: usize| {
            let cap = inst.caps[r * tt + t];
            let full = l != usize::MAX
                && inst
                    .max_active
                    .is_some_and(|n| self.active[l * tt + t] >= n);
            if profile[t] <= 0.0 || full {
                0.0
            } else if q > 0.0 && cap.is_finite() {
                inst.rho[a * tt + t].min((cap - self.load[r * tt + t]) / q)
            } else {
                inst.rho[a * tt + t]
            }
        };
        let most: Vec<f64> = (0..tt).map(|t| most(t).max(0.0)).collect();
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
        self.apply(inst, a, &take);
        true
    }

    /// First period `a` may start: its early start and every predecessor's finish plus one
    /// plus lag. None when a predecessor is unscheduled.
    pub fn earliest_start(&self, inst: &Instance, a: usize) -> Option<usize> {
        let mut s = inst.es[a]?;
        for &(i, lag) in &inst.preds[a] {
            if self.finish[i] < 0 {
                return None;
            }
            s = s.max(self.finish[i] as usize + 1 + lag as usize);
        }
        Some(s)
    }

    /// Last period `a` may finish in without delaying a scheduled successor.
    pub fn deadline(&self, inst: &Instance, a: usize) -> Option<usize> {
        let mut d = inst.t as i64 - 1;
        for &(j, lag) in &inst.succs[a] {
            if self.start[j] >= 0 {
                d = d.min(self.start[j] as i64 - 1 - lag as i64);
            }
        }
        (d >= 0).then_some(d as usize)
    }

    pub fn value_of(&self, inst: &Instance, a: usize) -> f64 {
        let tt = inst.t;
        let mut s = 0.0;
        for t in 0..tt {
            s += inst.df[t] * self.dw[a * tt + t];
        }
        s * inst.value[a]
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

fn better(new: f64, old: f64) -> bool {
    new > old + 1e-9 * old.abs().max(1.0)
}

/// Places the selected activities in a precedence-feasible priority order (smallest `key`
/// first), each from `max(release, earliest start)` at its rate and the remaining capacity.
/// An activity that cannot complete stays unscheduled, and so do its successors; a stope
/// whose backfill cannot complete is removed.
pub(crate) fn construct(
    inst: &Instance,
    selected: &[bool],
    release: &[usize],
    key: &[f64],
) -> Plan {
    let n = inst.n;
    let mut plan = Plan::empty(inst);
    let mut pos = vec![0usize; n];
    for (k, &a) in inst.order.iter().enumerate() {
        pos[a] = k;
    }
    let mut waiting: Vec<usize> = (0..n)
        .map(|a| inst.preds[a].iter().filter(|&&(i, _)| selected[i]).count())
        .collect();
    let rank = |a: usize| (key[a].to_bits_ordered(), pos[a]);
    let mut heap: BinaryHeap<Reverse<((i64, usize), usize)>> = (0..n)
        .filter(|&a| selected[a] && waiting[a] == 0)
        .map(|a| Reverse((rank(a), a)))
        .collect();
    while let Some(Reverse((_, a))) = heap.pop() {
        if let Some(s0) = plan.earliest_start(inst, a) {
            let s = s0.max(release[a]);
            if !plan.place(inst, a, s, inst.t - 1, false) && s > s0 {
                plan.place(inst, a, s0, inst.t - 1, false);
            }
        }
        for &(j, _) in &inst.succs[a] {
            if selected[j] {
                waiting[j] -= 1;
                if waiting[j] == 0 {
                    heap.push(Reverse((rank(j), j)));
                }
            }
        }
    }
    for a in 0..n {
        if let Some(b) = inst.fill[a]
            && plan.scheduled(a)
            && !plan.scheduled(b)
        {
            plan.remove(inst, a);
        }
    }
    plan
}

trait OrderedBits {
    fn to_bits_ordered(self) -> i64;
}

impl OrderedBits for f64 {
    /// Total order of finite floats as integers.
    fn to_bits_ordered(self) -> i64 {
        let b = self.to_bits() as i64;
        if b < 0 { b ^ i64::MAX } else { b }
    }
}

/// Removes scheduled activities that lose value and unlock nothing: a costly activity with
/// no scheduled successor, or a stope whose production and backfill together lose value.
fn prune(inst: &Instance, plan: &mut Plan) -> bool {
    let mut owner = vec![None; inst.n];
    for p in 0..inst.n {
        if let Some(b) = inst.fill[p] {
            owner[b] = Some(p);
        }
    }
    let mut changed_any = false;
    loop {
        let mut changed = false;
        for &a in inst.order.iter().rev() {
            if !plan.scheduled(a) || inst.succs[a].iter().any(|&(j, _)| plan.scheduled(j)) {
                continue;
            }
            if let Some(p) = owner[a].filter(|&p| plan.scheduled(p)) {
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
fn try_move(inst: &Instance, plan: &mut Plan, a: usize, backward: bool) -> bool {
    let (Some(s), Some(d)) = (plan.earliest_start(inst, a), plan.deadline(inst, a)) else {
        return false;
    };
    let old = plan.profile(inst, a);
    let old_value = plan.value_of(inst, a);
    plan.remove(inst, a);
    if plan.place(inst, a, s, d, backward) {
        let new_value = plan.value_of(inst, a);
        let same = plan.profile(inst, a) == old;
        if new_value >= old_value - 1e-12 * old_value.abs().max(1.0) {
            return !same;
        }
        plan.remove(inst, a);
    }
    plan.apply(inst, a, &old);
    false
}

/// Shifts costly activities as late and the others as early as their scheduled neighbours
/// and the capacities allow.
fn justify(inst: &Instance, plan: &mut Plan) -> bool {
    let mut changed = false;
    for &a in inst.order.iter().rev() {
        if plan.scheduled(a) && inst.value[a] < 0.0 {
            changed |= try_move(inst, plan, a, true);
        }
    }
    for &a in &inst.order {
        if plan.scheduled(a) && inst.value[a] >= 0.0 {
            changed |= try_move(inst, plan, a, false);
        }
    }
    changed
}

/// Tries to add each unscheduled stope with its unscheduled predecessors and its backfill,
/// best undiscounted value first, and keeps an addition that raises the NPV.
fn insert_stopes(inst: &Instance, plan: &mut Plan) -> bool {
    let mut pos = vec![0usize; inst.n];
    for (k, &a) in inst.order.iter().enumerate() {
        pos[a] = k;
    }
    let mut stopes: Vec<usize> = (0..inst.n)
        .filter(|&p| inst.fill[p].is_some() && inst.value[p] > 0.0)
        .collect();
    stopes.sort_by(|&a, &b| inst.value[b].total_cmp(&inst.value[a]).then(a.cmp(&b)));
    let mut changed = false;
    for p in stopes {
        let b = inst.fill[p].unwrap_or(p);
        if plan.scheduled(p) || !inst.schedulable[p] || !inst.schedulable[b] {
            continue;
        }
        let mut chain = vec![false; inst.n];
        let mut stack = vec![p, b];
        let mut ok = true;
        while let Some(x) = stack.pop() {
            if chain[x] || plan.scheduled(x) {
                continue;
            }
            if !inst.schedulable[x] {
                ok = false;
                break;
            }
            chain[x] = true;
            for &(i, _) in &inst.preds[x] {
                stack.push(i);
            }
            if let Some(f) = inst.fill[x] {
                stack.push(f);
            }
        }
        if !ok {
            continue;
        }
        let mut members: Vec<usize> = (0..inst.n).filter(|&x| chain[x]).collect();
        members.sort_by_key(|&x| pos[x]);
        let before = plan.npv(inst);
        let mut placed = Vec::new();
        for &x in &members {
            let fits = plan
                .earliest_start(inst, x)
                .is_some_and(|s| plan.place(inst, x, s, inst.t - 1, false));
            if !fits {
                break;
            }
            placed.push(x);
        }
        let complete = placed.len() == members.len();
        if complete && better(plan.npv(inst), before) {
            changed = true;
        } else {
            for &x in placed.iter().rev() {
                plan.remove(inst, x);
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
                && (inst.value[a] > 0.0 || inst.fill[a].is_some_and(|b| inst.value[b] > 0.0))
        })
        .collect()
}

/// Value of activity `a` with everything it needs, over the largest share of a resource of the
/// horizon that takes.
fn cone_density(inst: &Instance, a: usize) -> f64 {
    let mut seen = vec![false; inst.n];
    seen[a] = true;
    let mut cone = vec![a];
    let mut value = 0.0;
    let mut used = [0.0; RESOURCES];
    while let Some(a) = cone.pop() {
        value += inst.value[a];
        used[inst.resource[a]] += inst.quantity[a];
        for i in inst.preds[a].iter().map(|&(i, _)| i).chain(inst.fill[a]) {
            if !seen[i] {
                seen[i] = true;
                cone.push(i);
            }
        }
    }
    let share = (0..RESOURCES)
        .map(|r| used[r] / inst.caps[r * inst.t..(r + 1) * inst.t].iter().sum::<f64>())
        .fold(1e-9, f64::max);
    value / share
}

/// Serial list schedule: each target in `order` with the predecessors it still misses and
/// their backfills, every activity at its rate from the first period its predecessors and the
/// capacities allow. A group that cannot complete within the horizon stays out. What loses
/// value is dropped at the end, not on the way: the first stope of a level seldom pays for the
/// development the later ones share. Costly activities then move as late as their successors
/// allow.
fn list_schedule(inst: &Instance, pos: &[usize], order: &[u32]) -> Plan {
    let mut plan = Plan::empty(inst);
    let mut seen = vec![u32::MAX; inst.n];
    let mut group = Vec::new();
    for (k, &target) in order.iter().enumerate() {
        let target = target as usize;
        if plan.scheduled(target) {
            continue;
        }
        group.clear();
        group.push(target);
        seen[target] = k as u32;
        let mut head = 0;
        while head < group.len() {
            let a = group[head];
            head += 1;
            for i in inst.preds[a].iter().map(|&(i, _)| i).chain(inst.fill[a]) {
                if seen[i] != k as u32 && !plan.scheduled(i) {
                    seen[i] = k as u32;
                    group.push(i);
                }
            }
        }
        group.sort_unstable_by_key(|&a| pos[a]);
        let placed = group
            .iter()
            .take_while(|&&a| {
                plan.earliest_start(inst, a)
                    .is_some_and(|s| plan.place(inst, a, s, inst.t - 1, false))
            })
            .count();
        if placed < group.len() {
            for &a in &group[..placed] {
                plan.remove(inst, a);
            }
        }
    }
    keep_closure(inst, &mut plan);
    justify(inst, &mut plan);
    plan
}

/// Keeps the part of the plan worth most at its present times: the maximum closure of the
/// scheduled activities under their predecessors, a stope and its backfill as one.
fn keep_closure(inst: &Instance, plan: &mut Plan) {
    let mut node = vec![u32::MAX; inst.n];
    let mut weight: Vec<f64> = Vec::new();
    for a in 0..inst.n {
        if plan.scheduled(a) && node[a] == u32::MAX {
            node[a] = weight.len() as u32;
            let mut v = plan.value_of(inst, a);
            if let Some(b) = inst.fill[a] {
                node[b] = node[a];
                v += plan.value_of(inst, b);
            }
            weight.push(v);
        }
    }
    let mut arcs = Vec::new();
    for a in 0..inst.n {
        if node[a] != u32::MAX {
            for &(i, _) in &inst.preds[a] {
                if node[i] != node[a] {
                    arcs.push((node[a], node[i]));
                }
            }
        }
    }
    if weight.is_empty() {
        return;
    }
    let keep = closure(weight, arcs);
    for a in 0..inst.n {
        if node[a] != u32::MAX && !keep[node[a] as usize] {
            plan.remove(inst, a);
        }
    }
}

/// Prune, justify, and insert until a round no longer raises the NPV.
pub(crate) fn improve(inst: &Instance, plan: &mut Plan) {
    for _ in 0..20 {
        let before = plan.npv(inst);
        prune(inst, plan);
        let moved = justify(inst, plan);
        let inserted = insert_stopes(inst, plan);
        prune(inst, plan);
        if !better(plan.npv(inst), before) && !moved && !inserted {
            break;
        }
    }
}

/// Precedence-closed selection: drops activities with an unselected predecessor and stopes
/// whose backfill is unselected, to a fixed point.
pub(crate) fn close_selection(inst: &Instance, selected: &mut [bool]) {
    loop {
        let mut changed = false;
        for &a in &inst.order {
            if selected[a] && inst.preds[a].iter().any(|&(i, _)| !selected[i]) {
                selected[a] = false;
                changed = true;
            }
        }
        for a in 0..inst.n {
            if let Some(b) = inst.fill[a]
                && selected[a]
                && !selected[b]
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
    let mut pos = vec![0usize; inst.n];
    for (k, &a) in inst.order.iter().enumerate() {
        pos[a] = k;
    }
    let all = targets(inst);
    if all.is_empty() {
        return Plan::empty(inst);
    }
    let mut best = rounded(inst, w_lp, alphas);
    let tt = inst.t;
    let by = |key: &dyn Fn(usize) -> f64| {
        let mut order = all.clone();
        order.sort_by(|&a, &b| key(a as usize).total_cmp(&key(b as usize)).then(a.cmp(&b)));
        order
    };
    let mut starts = vec![by(&|a| match best.start[a] {
        -1 => tt as f64,
        s => f64::from(s),
    })];
    if let Some(w) = w_lp {
        starts.push(by(&|a| -w[a * tt..(a + 1) * tt].iter().sum::<f64>()));
    }
    starts.push(by(&|a| -cone_density(inst, a)));
    let (order, _) = search(starts, seed, |order| {
        list_schedule(inst, &pos, order).npv(inst)
    });
    let mut found = list_schedule(inst, &pos, &order);
    improve(inst, &mut found);
    if better(found.npv(inst), best.npv(inst)) {
        best = found;
    }
    best
}

fn rounded(inst: &Instance, w_lp: Option<&[f64]>, alphas: &[f64]) -> Plan {
    let (n, tt) = (inst.n, inst.t);
    let es_key: Vec<f64> = (0..n)
        .map(|a| inst.es[a].map_or(f64::MAX, |s| s as f64))
        .collect();
    let release: Vec<usize> = (0..n).map(|a| inst.es[a].unwrap_or(0)).collect();
    let mut sel = inst.schedulable.clone();
    close_selection(inst, &mut sel);
    let mut best = construct(inst, &sel, &release, &es_key);
    improve(inst, &mut best);
    let mut best_npv = best.npv(inst);
    let Some(w) = w_lp else {
        return best;
    };
    let tbar: Vec<f64> = (0..n)
        .map(|a| 1.0 + (0..tt).map(|t| 1.0 - w[a * tt + t]).sum::<f64>())
        .collect();
    for &beta in alphas {
        let mut sel: Vec<bool> = (0..n)
            .map(|a| inst.schedulable[a] && w[a * tt + tt - 1] >= beta - 1e-9)
            .collect();
        close_selection(inst, &mut sel);
        let release: Vec<usize> = (0..n)
            .map(|a| {
                let first = (0..tt).find(|&t| w[a * tt + t] >= beta - 1e-9).unwrap_or(0);
                inst.es[a]
                    .unwrap_or(0)
                    .max(first.saturating_sub(inst.duration(a) - 1))
            })
            .collect();
        let mut plan = construct(inst, &sel, &release, &tbar);
        improve(inst, &mut plan);
        let v = plan.npv(inst);
        if better(v, best_npv) {
            best = plan;
            best_npv = v;
        }
    }
    best
}
