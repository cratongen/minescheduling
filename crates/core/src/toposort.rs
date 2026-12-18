//! Expected extraction times, TopoSort threshold rounding, and list scheduling
//! (Chicoisne et al. 2012).

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use rayon::prelude::*;

use crate::error::{Result, invalid};
use crate::problem::{CAP_TOL, Problem, UNMINED};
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

/// The period the LP expects a unit in, as a TopoSort variant reads it (Rudge, Hill, Place and
/// Poblete 2026, Strategic Mine Planning proceedings, p. 486). Units go in ascending weight,
/// and none starts before the period its weight falls in, except with `Zero`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Weighting {
    /// `sum_t t x_{i,t}` with the unmined share at the horizon: `t_bar - 1`.
    Regular,
    /// First period that mines some of the unit.
    First,
    /// Half way from that period to the one that completes the unit's LP share.
    Middle,
    /// Period that mines the largest share of the unit, the first one on a tie.
    Max,
    /// The `Regular` weight, with every unit free from its earliest period on.
    Zero,
}

impl Weighting {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "regular" => Ok(Self::Regular),
            "first" => Ok(Self::First),
            "middle" => Ok(Self::Middle),
            "max" => Ok(Self::Max),
            "zero" => Ok(Self::Zero),
            other => Err(invalid(format!(
                "TopoSort weighting {other:?} is not \"regular\", \"first\", \"middle\", \"max\", or \"zero\""
            ))),
        }
    }
}

/// The capacities a TopoSort variant fills (same source, p. 487).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapacityMode {
    /// The upper limit of every row.
    Regular,
    /// What the LP uses of each row in each period, where that is below the upper limit.
    LpGuided,
    /// The upper limits of the extraction rows. The other rows are left to a destination
    /// pass, or to `repair_upper` where destinations are fixed.
    Extraction,
    /// What the LP uses of the extraction rows; the other rows as in `Extraction`.
    LpGuidedExtraction,
}

impl CapacityMode {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "regular" => Ok(Self::Regular),
            "lp_guided" => Ok(Self::LpGuided),
            "extraction" => Ok(Self::Extraction),
            "lp_guided_extraction" => Ok(Self::LpGuidedExtraction),
            other => Err(invalid(format!(
                "TopoSort capacity {other:?} is not \"regular\", \"lp_guided\", \"extraction\", or \"lp_guided_extraction\""
            ))),
        }
    }

    fn lp(self) -> bool {
        matches!(self, Self::LpGuided | Self::LpGuidedExtraction)
    }

    fn extraction_only(self) -> bool {
        matches!(self, Self::Extraction | Self::LpGuidedExtraction)
    }
}

/// One TopoSort list schedule of the units the LP mines (same source, pp. 485-488).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TopoSortVariant {
    pub weighting: Weighting,
    pub capacity: CapacityMode,
    /// The LP usage is a guide: a row takes units in a period while its usage is below the
    /// LP's, and the unit that crosses it only has to fit under the upper limit.
    pub guide: bool,
    /// Units of equal weight go in the order of the bottom-up minimum-profit peel
    /// (`ore_first_rank`) instead of by descending value.
    pub ore_first: bool,
    /// A period takes no more units once a row that is not an extraction row refused one.
    pub allow_waste: bool,
    /// A unit that only rows other than extraction rows keep out of a period goes there and
    /// uses the extraction rows alone: a destination pass then sends it elsewhere. Ignored
    /// where destinations are fixed.
    pub rearrange: bool,
}

const fn table3(
    weighting: Weighting,
    capacity: CapacityMode,
    ore_first: bool,
    allow_waste: bool,
    rearrange: bool,
) -> TopoSortVariant {
    TopoSortVariant {
        weighting,
        capacity,
        guide: false,
        ore_first,
        allow_waste,
        rearrange,
    }
}

/// The 14 variants the source selects (its Table 3, p. 488), in its row order.
pub const TABLE3: [TopoSortVariant; 14] = {
    use CapacityMode as C;
    use Weighting as W;
    [
        table3(W::Regular, C::Regular, false, false, false),
        table3(W::Regular, C::Regular, true, false, false),
        table3(W::Regular, C::Regular, true, false, true),
        table3(W::Max, C::Regular, true, false, false),
        table3(W::Max, C::Regular, false, false, false),
        table3(W::Regular, C::Extraction, true, false, false),
        table3(W::Regular, C::LpGuidedExtraction, true, false, false),
        table3(W::First, C::Regular, true, true, false),
        table3(W::First, C::LpGuided, false, true, false),
        table3(W::Zero, C::Regular, true, false, false),
        table3(W::Zero, C::Regular, true, true, false),
        table3(W::Max, C::LpGuided, false, true, false),
        table3(W::Max, C::Extraction, false, false, false),
        table3(W::Zero, C::Extraction, true, false, false),
    ]
};

impl TopoSortVariant {
    pub fn new(
        weighting: Weighting,
        capacity: CapacityMode,
        guide: bool,
        ore_first: bool,
        allow_waste: bool,
        rearrange: bool,
    ) -> Result<Self> {
        if guide && !capacity.lp() {
            return Err(invalid(
                "a TopoSort guide capacity needs capacity \"lp_guided\" or \"lp_guided_extraction\"",
            ));
        }
        Ok(Self {
            weighting,
            capacity,
            guide,
            ore_first,
            allow_waste,
            rearrange,
        })
    }

    /// Row `row` of Table 3, counted from 1.
    pub fn table3(row: usize) -> Result<Self> {
        row.checked_sub(1)
            .and_then(|k| TABLE3.get(k))
            .copied()
            .ok_or_else(|| {
                invalid(format!(
                    "TopoSort variants are numbered 1 to {}; got {row}",
                    TABLE3.len()
                ))
            })
    }
}

/// Heap key, ascending by `(0, 1, unit)`.
struct Key(f64, f64, u32);

impl Ord for Key {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0
            .total_cmp(&o.0)
            .then(self.1.total_cmp(&o.1))
            .then(self.2.cmp(&o.2))
    }
}

impl PartialOrd for Key {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

impl PartialEq for Key {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o).is_eq()
    }
}

impl Eq for Key {}

/// Mining rank of the units in `mined` by the Ore First rule (same source, p. 487): from the
/// bottom of the pit, the unit of least value that no remaining unit needs leaves, again and
/// again, and the units are mined in the reverse of that order. Waste so goes as late as
/// precedence lets it.
pub fn ore_first_rank(p: &Problem, mined: &[bool]) -> Vec<u32> {
    let mut left: Vec<u32> = (0..p.n() as u32)
        .map(|i| {
            let below = p.graph.successors(i).iter();
            below.filter(|&&s| mined[s as usize]).count() as u32
        })
        .collect();
    let mut heap: BinaryHeap<Reverse<Key>> = (0..p.n())
        .filter(|&i| mined[i] && left[i] == 0)
        .map(|i| Reverse(Key(p.value[i], 0.0, i as u32)))
        .collect();
    let mut rank = vec![0; p.n()];
    let mut next = mined.iter().filter(|&&m| m).count() as u32;
    while let Some(Reverse(Key(_, _, i))) = heap.pop() {
        next -= 1;
        rank[i as usize] = next;
        for &j in p.graph.predecessors(i) {
            let j = j as usize;
            left[j] -= 1;
            if left[j] == 0 && mined[j] {
                heap.push(Reverse(Key(p.value[j], 0.0, j as u32)));
            }
        }
    }
    rank
}

/// What the variants of one portfolio read from the LP fractions.
struct LpShares {
    mined: Vec<bool>,
    /// Weight of each unit by `Weighting`: regular (and zero), first, middle, max.
    weight: [Vec<f64>; 4],
    /// Row usage of the LP, indexed `r * T + t`.
    usage: Vec<f64>,
    ore_rank: Vec<u32>,
}

impl LpShares {
    fn new(p: &Problem, y: &[f64], ore_first: bool) -> Self {
        let (n, tt) = (p.n(), p.t());
        let mined = lp_mined(p, y);
        let mut weight = [(); 4].map(|_| vec![tt as f64; n]);
        let mut usage = vec![0.0; p.rows.len() * tt];
        for i in (0..n).filter(|&i| mined[i]) {
            let row = &y[i * tt..(i + 1) * tt];
            let last = row[tt - 1];
            let (mut first, mut complete, mut peak) = (None, None, 0);
            let (mut regular, mut most, mut before) = (0.0, 0.0, 0.0);
            for (t, &v) in row.iter().enumerate() {
                let share = v - before;
                before = v;
                regular += 1.0 - v;
                if v > LP_MINED {
                    first.get_or_insert(t);
                }
                if v >= last - LP_MINED {
                    complete.get_or_insert(t);
                }
                if share > most + LP_MINED {
                    (most, peak) = (share, t);
                }
                if share > 0.0 {
                    for (r, side) in p.rows.iter().enumerate() {
                        usage[r * tt + t] += side.q[i] * share;
                    }
                }
            }
            let (first, complete) = (first.unwrap_or(0) as f64, complete.unwrap_or(0) as f64);
            weight[0][i] = regular;
            weight[1][i] = first;
            weight[2][i] = 0.5 * (first + complete);
            weight[3][i] = peak as f64;
        }
        let ore_rank = if ore_first {
            ore_first_rank(p, &mined)
        } else {
            Vec::new()
        };
        Self {
            mined,
            weight,
            usage,
            ore_rank,
        }
    }

    /// The list schedule of variant `v`: the units no pending unit precedes wait in a heap by
    /// weight, and the first of them takes the first period, from its start on and no
    /// earlier than its predecessors, that has room.
    fn schedule(&self, p: &Problem, v: &TopoSortVariant, reroute: bool) -> Vec<i32> {
        let (n, tt, nr) = (p.n(), p.t(), p.rows.len());
        let weight = &self.weight[match v.weighting {
            Weighting::Regular | Weighting::Zero => 0,
            Weighting::First => 1,
            Weighting::Middle => 2,
            Weighting::Max => 3,
        }];
        // `open` closes a row to further units, `limit` is what a unit has to fit under.
        let mut limit = vec![f64::INFINITY; nr * tt];
        let mut open = limit.clone();
        for r in (0..nr).filter(|&r| !v.capacity.extraction_only() || p.is_extraction(r)) {
            for t in 0..tt {
                let upper = p.rows[r].upper[t];
                let guided = if v.capacity.lp() {
                    upper.min(self.usage[r * tt + t])
                } else {
                    upper
                };
                open[r * tt + t] = guided;
                limit[r * tt + t] = if v.guide { upper } else { guided };
            }
        }
        let slack = |x: f64| {
            if x.is_finite() {
                0.5 * CAP_TOL * x.max(1.0)
            } else {
                0.0
            }
        };
        let room = |used: &[f64], i: usize, t: usize, extraction: bool| {
            (0..nr)
                .filter(|&r| p.is_extraction(r) == extraction)
                .all(|r| {
                    let (q, a) = (p.rows[r].q[i], r * tt + t);
                    q == 0.0
                        || (used[a] + q <= limit[a] + slack(limit[a])
                            && (!v.guide || used[a] + slack(open[a]) < open[a]))
                })
        };
        let key = |i: usize| {
            let tie = if v.ore_first {
                self.ore_rank[i] as f64
            } else {
                0.0 - p.value[i]
            };
            Reverse(Key(weight[i], tie, i as u32))
        };
        let mut pending: Vec<u32> = (0..n as u32)
            .map(|i| p.graph.predecessors(i).len() as u32)
            .collect();
        let mut heap: BinaryHeap<Reverse<Key>> = (0..n)
            .filter(|&i| self.mined[i] && pending[i] == 0)
            .map(key)
            .collect();
        let mut period = vec![UNMINED; n];
        let mut used = vec![0.0; nr * tt];
        let mut closed = vec![false; tt];
        while let Some(Reverse(Key(_, _, i))) = heap.pop() {
            let i = i as usize;
            let mut t = p.earliest[i];
            if v.weighting != Weighting::Zero {
                t = t.max(weight[i] as usize);
            }
            for (j, off) in p.lagged_predecessors(i) {
                t = match period[j] {
                    UNMINED => tt,
                    q => t.max(q as usize + off),
                };
            }
            while t < tt {
                if !closed[t] && room(&used, i, t, true) {
                    let fits = room(&used, i, t, false);
                    if fits || (v.rearrange && reroute) {
                        period[i] = t as i32;
                        for (r, row) in p.rows.iter().enumerate() {
                            if fits || p.is_extraction(r) {
                                used[r * tt + t] += row.q[i];
                            }
                        }
                        break;
                    }
                    closed[t] = v.allow_waste;
                }
                t += 1;
            }
            for &s in p.graph.successors(i as u32) {
                let s = s as usize;
                pending[s] -= 1;
                if pending[s] == 0 && self.mined[s] {
                    heap.push(key(s));
                }
            }
        }
        period
    }
}

/// Bytes of `variants` variant schedules and their scratch: per variant the periods, the
/// pending counts, the heap, and three row tables; shared, the weights, the peel, and the usage.
pub fn variant_bytes(p: &Problem, variants: usize) -> u64 {
    if variants == 0 {
        return 0;
    }
    let per_unit = variants * (2 * size_of::<u32>() + size_of::<Key>()) + 40;
    let per_row_period = (3 * variants + 1) * size_of::<f64>();
    (p.n() * per_unit + p.rows.len() * p.t() * per_row_period) as u64
}

/// The list schedule of each variant over the units the LP mines, from the cleaned fractions
/// `y`. With `reroute` a destination pass follows, so `rearrange` applies and the rows that
/// are not extraction rows may come out over their limits where a variant leaves them out.
/// Without it destinations are fixed: `rearrange` does nothing, and `repair_upper` pushes
/// later what a variant mines over the rows it left out. Precedence and the upper limits of
/// the extraction rows hold either way. Unless a row has a lower limit, the units that earn
/// nothing and that no mined unit needs then leave the schedule (`drop_idle_units`); the
/// source has no such step.
pub fn variant_schedules(
    p: &Problem,
    y: &[f64],
    variants: &[TopoSortVariant],
    reroute: bool,
) -> Vec<Vec<i32>> {
    if variants.is_empty() {
        return Vec::new();
    }
    let lp = LpShares::new(p, y, variants.iter().any(|v| v.ore_first));
    let reverse = if reroute {
        Vec::new()
    } else {
        reverse_topological(p, &expected_extraction_time(y, p.t()))
    };
    variants
        .par_iter()
        .map(|v| {
            let mut period = lp.schedule(p, v, reroute);
            if !reroute {
                repair_upper(p, &mut period, &reverse);
            }
            if !p.has_lower_limits() {
                drop_idle_units(p, &mut period);
            }
            period
        })
        .collect()
}

/// Takes out of the schedule, from the bottom up, each unit that earns nothing and that no
/// mined unit needs.
fn drop_idle_units(p: &Problem, period: &mut [i32]) {
    for &i in p.order.iter().rev() {
        let needed = |&s: &u32| period[s as usize] != UNMINED;
        if p.value[i as usize] <= 0.0 && !p.graph.successors(i).iter().any(needed) {
            period[i as usize] = UNMINED;
        }
    }
}

/// Best integer schedule of the rounding portfolio, the TopoSort thresholds and the list
/// schedules: least violation of the limits, then the highest NPV, the first one on a tie.
/// Returns the schedule and its threshold, 0 for a list schedule.
pub fn toposort_round(p: &Problem, y: &[f64], tbar: &[f64], alphas: &[f64]) -> (Vec<i32>, f64) {
    toposort_portfolio(p, y, tbar, alphas, &[])
}

/// As `toposort_round`, with the list schedules of `variants` at fixed destinations after
/// the others.
pub fn toposort_portfolio(
    p: &Problem,
    y: &[f64],
    tbar: &[f64],
    alphas: &[f64],
    variants: &[TopoSortVariant],
) -> (Vec<i32>, f64) {
    let mut order = reverse_topological(p, tbar);
    let mut tries: Vec<(Vec<i32>, f64)> = alphas
        .par_iter()
        .map(|&beta| {
            let mut period = threshold_round(p, y, beta);
            repair_upper(p, &mut period, &order);
            (period, beta)
        })
        .collect();
    let fixed = variant_schedules(p, y, variants, false);
    order.reverse();
    let lists = list_schedules(p, y, tbar, &rank_of(&order));
    tries.extend(lists.into_iter().map(|period| (period, 0.0)));
    tries.extend(fixed.into_iter().map(|period| (period, 0.0)));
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
