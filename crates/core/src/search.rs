//! Integer improvement: moves of a unit with the cone it needs, seeded rescheduling of runs of
//! periods, k-period window branch and bound where a window is small enough, and the full
//! branch-and-bound MIP for small instances. Every stage counts its work and stops on a budget
//! proportional to units x periods, so a run does not depend on the machine or its threads.

use mineplanning_solver::stats::{self, Counter};
use mineplanning_solver::{BranchAndBoundSolver, LpModel, MipModel, MipSettings, MipStatus, Sense};

use rayon::prelude::*;

use crate::error::Result;
use crate::probe;
use crate::problem::{Problem, UNMINED};
use crate::sequence::{Slab, rank_of};
use crate::toposort::{FILLS, lp_mined, reverse_topological, whole_slab};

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

/// Work of the window MIPs per unit and period, in the units of `node_work`.
const WINDOW_WORK: u64 = 20;

/// Work every model may spend on its window MIPs, so that small ones close theirs.
const WINDOW_FLOOR: u64 = 1_000_000;

/// Work of the exact MIP per unit and period, in squared rows per node: deep in a tree a node
/// took 160 to 1,500 picoseconds per squared row on open pit models of 370 to 7,100 rows.
const EXACT_WORK: u64 = 7_000_000;

/// An exact MIP that its budget would stop before this many nodes is not started.
const MIN_EXACT_NODES: u64 = 200;

/// A window MIP that its budget would stop before this many nodes is skipped.
const MIN_WINDOW_NODES: u64 = 20;

/// Relative gap that ends a window MIP.
const WINDOW_GAP: f64 = 1e-4;

/// Work of one node of a window MIP: the non-zeros of the model. On windows of 150 to 8,350
/// rows a node took 1.0 to 2.6 microseconds per non-zero, the root LP included.
fn node_work(mip: &MipModel) -> u64 {
    let nonzeros: usize = (0..mip.num_cols()).map(|j| mip.lp().column(j).len()).sum();
    (nonzeros as u64).max(1)
}

/// Node limit of an exact MIP over `unit_periods` units x periods: what its budget buys. None
/// when that is too few to close a tree, where the time is better spent on the heuristics.
pub fn exact_nodes(mip: &MipModel, unit_periods: usize) -> Option<u64> {
    Some(affordable_nodes(mip.num_rows(), unit_periods)).filter(|&nodes| nodes >= MIN_EXACT_NODES)
}

/// The nodes the budget of an exact MIP of `rows` rows over `unit_periods` units x periods buys.
pub fn affordable_nodes(rows: usize, unit_periods: usize) -> u64 {
    let node = (rows as u64).pow(2).max(1);
    EXACT_WORK.saturating_mul(unit_periods as u64) / node
}

/// Node limit of one of `windows` MIPs that share the window budget of `unit_periods` units x
/// periods and fix every column of `lp` that is not `open`. None when the share is too small
/// for a search.
pub fn window_nodes(
    lp: &LpModel,
    open: impl Fn(usize) -> bool,
    unit_periods: usize,
    windows: usize,
) -> Option<u64> {
    let open: usize = (0..lp.num_cols())
        .filter(|&j| open(j) && lp.col_lower()[j] < lp.col_upper()[j])
        .map(|j| lp.column(j).len())
        .sum();
    let share = (WINDOW_FLOOR + WINDOW_WORK * unit_periods as u64) / windows.max(1) as u64;
    Some(share / (open as u64).max(1)).filter(|&nodes| nodes >= MIN_WINDOW_NODES)
}

/// `(violation, npv)` of `b` beats `a`: less violation, or no more violation and more value.
pub fn better(a: (f64, f64), b: (f64, f64)) -> bool {
    b.0 < a.0 - 1e-12 || (b.0 <= a.0 && b.1 > a.1 + 1e-9 * a.1.abs().max(1.0))
}

/// Units `cone_moves` walks per unit and period.
const MOVE_WORK: u64 = 50;

/// Units `resequence` walks per unit and period.
const RESEQUENCE_WORK: u64 = 500;

/// Units one move may take along.
const MAX_CONE: usize = 256;

/// Collects in `cone` the units that move with `i` to period `to` (the horizon for out of the
/// schedule): the predecessors it needs there when it goes `earlier`, else the successors that
/// need it. Stops above `MAX_CONE` units. Returns the units walked.
#[allow(clippy::too_many_arguments)]
fn cone_of(
    p: &Problem,
    period: &[i32],
    i: usize,
    to: usize,
    earlier: bool,
    stamp: &mut [u32],
    mark: u32,
    cone: &mut Vec<usize>,
) -> u64 {
    cone.clear();
    cone.push(i);
    stamp[i] = mark;
    let mut head = 0;
    while head < cone.len() && cone.len() <= MAX_CONE {
        let u = cone[head] as u32;
        head += 1;
        let near = if earlier {
            p.graph.predecessors(u)
        } else {
            p.graph.successors(u)
        };
        for &j in near {
            let j = j as usize;
            let follows = if earlier {
                period[j] == UNMINED || period[j] > to as i32
            } else {
                period[j] != UNMINED && period[j] < to as i32
            };
            if follows && stamp[j] != mark {
                stamp[j] = mark;
                cone.push(j);
            }
        }
    }
    head as u64
}

/// Moves a unit, with the predecessors it needs when it goes earlier and the successors that
/// need it when it goes later, to the period of the horizon (or out of the schedule) that
/// lowers the violation most or, at no more violation, raises the NPV most. Passes in
/// topological order for the earlier periods and in reverse for the later ones repeat until
/// nothing moves or the budget of `MOVE_WORK` is spent. Returns the units walked.
pub fn cone_moves(p: &Problem, period: &mut [i32], usage: &mut [f64]) -> u64 {
    let (nr, tt) = (p.rows.len(), p.t());
    let budget = MOVE_WORK * (p.n() * tt) as u64;
    let clock = std::time::Instant::now();
    let mut stamp = vec![0u32; p.n()];
    let mut mark = 0u32;
    let mut cone: Vec<usize> = Vec::new();
    let mut best_cone: Vec<usize> = Vec::new();
    let mut delta = vec![0.0; nr * tt];
    let mut work = 0u64;
    let mut violated = p.violation(usage) > 0.0;
    let (mut accepted, mut passes) = (0u32, 0u32);
    loop {
        passes += 1;
        let before = accepted;
        for step in 0..2 * p.n() {
            let earlier = step < p.n();
            let i = p.order[if earlier { step } else { 2 * p.n() - 1 - step }] as usize;
            let cur = period[i];
            let options = match (earlier, cur) {
                (true, UNMINED) => p.earliest[i]..tt,
                (true, _) => p.earliest[i]..cur as usize,
                (false, UNMINED) => continue,
                // The step past the horizon takes the unit out of the schedule.
                (false, _) => cur as usize + 1..tt + 1,
            };
            let mut best = (-1e-12, 1e-12 * p.value[i].abs().max(1.0));
            let mut best_to = None;
            for to in options {
                work += 1;
                // Without a violated limit to relieve, the unit itself needs room.
                if !violated
                    && to < tt
                    && (0..nr).any(|r| {
                        let q = p.rows[r].q[i];
                        q > 0.0 && p.row_violation(r, to, usage[r * tt + to] + q) > 0.0
                    })
                {
                    continue;
                }
                mark += 1;
                work += cone_of(p, period, i, to, earlier, &mut stamp, mark, &mut cone);
                if cone.len() > MAX_CONE {
                    continue;
                }
                let target = if to < tt { to as i32 } else { UNMINED };
                let npv: f64 = cone
                    .iter()
                    .map(|&u| p.value[u] * (p.df(target) - p.df(period[u])))
                    .sum();
                if !violated && npv <= best.1 {
                    continue;
                }
                delta.fill(0.0);
                for &u in &cone {
                    for (r, row) in p.rows.iter().enumerate() {
                        if to < tt {
                            delta[r * tt + to] += row.q[u];
                        }
                        if period[u] != UNMINED {
                            delta[r * tt + period[u] as usize] -= row.q[u];
                        }
                    }
                }
                let violation: f64 = (0..nr * tt)
                    .filter(|&a| delta[a] != 0.0)
                    .map(|a| {
                        p.row_violation(a / tt, a % tt, usage[a] + delta[a])
                            - p.row_violation(a / tt, a % tt, usage[a])
                    })
                    .sum();
                if violation < best.0 || (violation <= best.0.max(0.0) && npv > best.1) {
                    best = (violation.min(0.0), npv);
                    best_to = Some(target);
                    std::mem::swap(&mut cone, &mut best_cone);
                }
            }
            let Some(target) = best_to else {
                continue;
            };
            for &u in &best_cone {
                for (r, row) in p.rows.iter().enumerate() {
                    if period[u] != UNMINED {
                        usage[r * tt + period[u] as usize] -= row.q[u];
                    }
                    if target != UNMINED {
                        usage[r * tt + target as usize] += row.q[u];
                    }
                }
                period[u] = target;
            }
            accepted += 1;
            if violated {
                violated = p.violation(usage) > 0.0;
            }
        }
        if accepted == before || work > budget {
            break;
        }
    }
    probe::emit(
        "cone_moves",
        &[
            ("accepted", f64::from(accepted)),
            ("passes", f64::from(passes)),
            ("work", work as f64),
            ("seconds", clock.elapsed().as_secs_f64()),
        ],
    );
    work
}

/// Widths, in periods, of the runs of periods `resequence` schedules again.
const WIDTHS: [usize; 4] = [2, 3, 4, 6];

/// Jittered cone orders tried per run of periods and visit.
const TRIES: usize = 4;

/// Schedules runs of consecutive periods again from scratch, in cone orders with seeded noise
/// on the scores, and keeps the best schedule of each run when it beats the current one. This
/// exchanges whole cones across period boundaries. The runs of one step share no period, so
/// they are independent and solved in parallel. `units` marks the unmined units that may
/// enter in the last period run; it must be closed under predecessors together with the mined
/// ones. Stops when the budget of `RESEQUENCE_WORK` is spent.
pub fn resequence(
    p: &Problem,
    period: &mut [i32],
    usage: &mut Vec<f64>,
    units: &[bool],
    tbar: &[f64],
    seed: u64,
) -> bool {
    let (n, tt) = (p.n(), p.t());
    let budget = RESEQUENCE_WORK * (n * tt) as u64;
    let mut order = reverse_topological(p, tbar);
    order.reverse();
    let rank = rank_of(&order);
    let mut widths: Vec<usize> = WIDTHS.iter().map(|&k| k.min(tt)).collect();
    widths.dedup();
    let steps: Vec<(usize, usize)> = widths
        .iter()
        .flat_map(|&k| (0..k.min(tt - k + 1)).map(move |from| (k, from)))
        .collect();
    let clock = std::time::Instant::now();
    let paced = p.has_lower_limits();
    let mut local = vec![0u32; n];
    let (mut work, mut runs, mut accepted) = (0u64, 0u64, 0u32);
    for &(k, from) in steps.iter().cycle() {
        if work >= budget {
            break;
        }
        // Run of each period, and the units of each run.
        let count = (tt - from) / k;
        let run_of = |i: usize| match period[i] {
            UNMINED => (units[i] && from + count * k == tt).then(|| count - 1),
            q => (q as usize)
                .checked_sub(from)
                .map(|q| q / k)
                .filter(|&w| w < count),
        };
        let mut members: Vec<Vec<u32>> = vec![Vec::new(); count];
        for i in 0..n {
            if let Some(w) = run_of(i) {
                local[i] = members[w].len() as u32;
                members[w].push(i as u32);
            }
        }
        work += n as u64;
        let found: Vec<(u64, Option<(Vec<u32>, Vec<i32>)>)> = members
            .into_par_iter()
            .enumerate()
            .map(|(w, members)| {
                let size = members.len() as u64;
                if size < 2 {
                    return (size, None);
                }
                let inside = |u: u32| run_of(u as usize) == Some(w);
                let slab = Slab::new(p, members, &local, inside, from + w * k, k);
                let tries: Vec<(u64, Option<((f64, f64), Vec<i32>)>)> = (0..TRIES)
                    .into_par_iter()
                    .map(|a| {
                        let stream = (runs + w as u64) * TRIES as u64 + a as u64;
                        let (order, walked) = slab.noisy_cone_order(&rank, seed, stream);
                        let fill = if paced {
                            FILLS[a % FILLS.len()]
                        } else {
                            FILLS[0]
                        };
                        let tried = slab.schedule(&order, fill).map(|t| (slab.score(&t), t));
                        (walked + size, tried)
                    })
                    .collect();
                let now: Vec<i32> = slab.units.iter().map(|&u| period[u as usize]).collect();
                let mut best = slab.score(&now);
                let mut keep = None;
                let mut walked = size;
                for (cost, tried) in tries {
                    walked += cost;
                    if let Some((score, t)) = tried
                        && better(best, score)
                    {
                        best = score;
                        keep = Some(t);
                    }
                }
                (walked, keep.map(|t| (slab.units, t)))
            })
            .collect();
        for (walked, keep) in found {
            work += walked;
            if let Some((members, t)) = keep {
                accepted += 1;
                for (u, t) in members.into_iter().zip(t) {
                    period[u as usize] = t;
                }
            }
        }
        runs += count as u64;
    }
    *usage = p.usage(period);
    probe::emit(
        "resequence",
        &[
            ("runs", runs as f64),
            ("accepted", f64::from(accepted)),
            ("work", work as f64),
            ("seconds", clock.elapsed().as_secs_f64()),
        ],
    );
    accepted > 0
}

/// Row usages one pass of `pair_moves` may add up on every model: all pairs of a small one.
const PAIR_FLOOR: usize = 1_000_000;

/// Row usages one pass of `pair_moves` may add up per unit and period beyond the floor.
const PAIR_WORK: usize = 300;

/// Best pairs `pair_moves` checks in full before it gives up.
const PAIR_TRIES: usize = 64;

/// Pairs of cone moves one call of `pair_moves` makes at most.
const PAIR_PASSES: usize = 20;

/// Makes two cone moves at once while that lowers the violation. A period a few tonnes short of
/// a limit needs a unit exchanged for a slightly different one, and each half of the exchange
/// alone breaks a limit more. A model above the budget pairs an even sample of its moves.
/// Returns the work in units walked, at 16 usages per unit.
fn pair_moves(p: &Problem, period: &mut [i32], usage: &mut [f64]) -> u64 {
    let (nr, tt) = (p.rows.len(), p.t());
    let size = nr * tt;
    let budget = PAIR_FLOOR + PAIR_WORK * p.n() * tt;
    let violation_with = |usage: &[f64], a: &[f64], b: &[f64]| -> f64 {
        (0..size)
            .map(|c| p.row_violation(c / tt, c % tt, usage[c] + a[c] + b[c]))
            .sum()
    };
    let mut stamp = vec![0u32; p.n()];
    let mut mark = 0u32;
    let mut cone = Vec::new();
    let mut work = 0u64;
    for _ in 0..PAIR_PASSES {
        let now = p.violation(usage);
        if now == 0.0 {
            return work;
        }
        // Every cone move: a unit, its new period, and whether that is earlier.
        let moves = period.iter().enumerate().flat_map(|(i, &cur)| {
            let cur = if cur == UNMINED { tt } else { cur as usize };
            (p.earliest[i]..tt + 1)
                .filter(move |&to| to != cur)
                .map(move |to| (i, to, to < cur))
        });
        let count = p
            .earliest
            .iter()
            .map(|&e| tt.saturating_sub(e))
            .sum::<usize>() as f64;
        let stride = (count * count / 2.0 * size as f64 / budget as f64).sqrt();
        let moves: Vec<_> = moves.step_by((stride.ceil() as usize).max(1)).collect();
        let mut delta = vec![0.0; moves.len() * size];
        for (&(i, to, earlier), delta) in moves.iter().zip(delta.chunks_exact_mut(size)) {
            mark += 1;
            work += cone_of(p, period, i, to, earlier, &mut stamp, mark, &mut cone);
            if cone.len() > MAX_CONE {
                // Never the better half of a pair.
                delta.fill(f64::INFINITY);
                continue;
            }
            for &u in &cone {
                for (r, row) in p.rows.iter().enumerate() {
                    if to < tt {
                        delta[r * tt + to] += row.q[u];
                    }
                    if period[u] != UNMINED {
                        delta[r * tt + period[u] as usize] -= row.q[u];
                    }
                }
            }
        }
        work += (moves.len() * moves.len() / 2 * size / 16) as u64;
        let part = |a: usize| &delta[a * size..(a + 1) * size];
        let mut found: Vec<(f64, usize, usize)> = (0..moves.len())
            .into_par_iter()
            .filter_map(|a| {
                let best = (0..a)
                    .map(|b| (violation_with(usage, part(a), part(b)), b))
                    .filter(|&(v, _)| v < now - 1e-12)
                    .min_by(|x, y| x.0.total_cmp(&y.0))?;
                Some((best.0, a, best.1))
            })
            .collect();
        found.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
        // The cones of a pair can interact, so the first that holds together is made.
        let made = found.into_iter().take(PAIR_TRIES).find_map(|(_, a, b)| {
            work += p.n() as u64;
            let mut next = period.to_vec();
            for (i, to, earlier) in [moves[a], moves[b]] {
                mark += 1;
                cone_of(p, &next, i, to, earlier, &mut stamp, mark, &mut cone);
                for &u in &cone {
                    next[u] = if to < tt { to as i32 } else { UNMINED };
                }
            }
            let used = p.usage(&next);
            (p.precedence_feasible(&next) && p.violation(&used) < now - 1e-12)
                .then_some((next, used))
        });
        let Some((next, used)) = made else {
            return work;
        };
        period.copy_from_slice(&next);
        usage.copy_from_slice(&used);
    }
    work
}

/// Units `meet_limits` may walk on every model, so that small ones get many restarts.
const RESTART_FLOOR: u64 = 50_000_000;

/// Units `meet_limits` walks per unit and period.
const RESTART_WORK: u64 = 500;

/// Restarts of one round of `meet_limits`.
pub(crate) const RESTARTS: usize = 16;

/// Looks for a schedule that breaks the limits less: paced list schedules in seeded cone
/// orders over the whole horizon, each repaired by `cone_moves` and `pair_moves`. Rounds repeat
/// until a schedule meets every limit or the budget of `RESTART_WORK` is spent.
fn meet_limits(
    p: &Problem,
    period: &mut [i32],
    usage: &mut Vec<f64>,
    y: &[f64],
    tbar: &[f64],
    seed: u64,
) {
    let budget = RESTART_FLOOR + RESTART_WORK * (p.n() * p.t()) as u64;
    let clock = std::time::Instant::now();
    let mut order = reverse_topological(p, tbar);
    order.reverse();
    let rank = rank_of(&order);
    let slab = whole_slab(p, y);
    let mut best = (p.violation(usage), p.npv(period));
    let (mut work, mut round) = (0, 0);
    while best.0 > 0.0 && work < budget {
        let found: Vec<(u64, (f64, f64), Vec<i32>)> = (0..RESTARTS)
            .into_par_iter()
            .filter_map(|a| {
                // Streams of their own: `resequence` counts up from 0.
                let stream = u64::MAX - (round * RESTARTS + a) as u64;
                let (order, walked) = slab.noisy_cone_order(&rank, seed, stream);
                let part = slab.schedule(&order, FILLS[a % FILLS.len()])?;
                let mut tried = vec![UNMINED; p.n()];
                for (&u, t) in slab.units.iter().zip(part) {
                    tried[u as usize] = t;
                }
                let mut used = p.usage(&tried);
                let mut moved = cone_moves(p, &mut tried, &mut used);
                moved += pair_moves(p, &mut tried, &mut used);
                Some((walked + moved, (p.violation(&used), p.npv(&tried)), tried))
            })
            .collect();
        round += 1;
        work += p.n() as u64;
        for (walked, score, tried) in found {
            work += walked;
            if better(best, score) {
                best = score;
                period.copy_from_slice(&tried);
            }
        }
    }
    *usage = p.usage(period);
    probe::emit(
        "meet_limits",
        &[
            ("rounds", round as f64),
            ("work", work as f64),
            ("violation", best.0),
            ("seconds", clock.elapsed().as_secs_f64()),
        ],
    );
}

/// The combinatorial search between rounding and the MIPs, near-linear in units x periods.
/// `y` are the cumulative LP fractions: units the LP never mines stay out unless a single
/// move brings them in.
pub fn local_search(
    p: &Problem,
    period: &mut [i32],
    usage: &mut Vec<f64>,
    y: &[f64],
    tbar: &[f64],
    seed: u64,
) {
    cone_moves(p, period, usage);
    if p.violation(usage) > 0.0 {
        meet_limits(p, period, usage, y, tbar, seed);
    }
    resequence(p, period, usage, &lp_mined(p, y), tbar, seed);
    cone_moves(p, period, usage);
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

/// Solves one window within `budget`, and returns the work done with the schedule found.
fn solve_window(
    p: &Problem,
    period: &[i32],
    usage: &[f64],
    tbar: &[f64],
    t0: usize,
    k: usize,
    s: &SearchSettings,
    budget: u64,
) -> Result<(u64, Option<Vec<i32>>)> {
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
    let nr = p.rows.len();
    let violated =
        (0..nr).any(|r| (t0..=t1).any(|t| p.row_violation(r, t, usage[r * tt + t]) > 0.0));
    let cap = (s.max_window_free_vars / k).max(1);
    if free.len() > cap {
        // A truncated window has little freedom left. It is worth solving only to meet a limit
        // that the cheaper moves could not, because the schedule is an error without it.
        if !violated {
            return Ok((0, None));
        }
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
        return Ok((0, None));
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
        return Ok((0, None));
    }
    let mut fixed = vec![0.0; nr * k];
    for r in 0..nr {
        for sp in t0..=t1 {
            let used = usage[r * tt + sp];
            let free_use: f64 = free
                .iter()
                .filter(|&&i| period[i] == sp as i32)
                .map(|&i| p.rows[r].q[i])
                .sum();
            fixed[r * k + sp - t0] = used - free_use;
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
    let solve = |mip: &MipModel, start: &[f64], rel_gap: f64, budget: u64| -> Result<_> {
        let cost = node_work(mip);
        let nodes = match budget / cost {
            // Too few nodes to beat the start, except that a violated limit is worth a try.
            0..MIN_WINDOW_NODES if !violated => return Ok(None),
            nodes => nodes.max(MIN_WINDOW_NODES),
        };
        let settings = MipSettings {
            rel_gap,
            ..mip_settings(s.seed, s.threads, Some(nodes))
        };
        let sol = BranchAndBoundSolver::new(settings).solve_with_start(mip, Some(start))?;
        let work = sol.report.nodes_explored.max(1) * cost;
        Ok(Some((sol, work)))
    };
    let mut work = 0;
    // Probe readings of the slack MIP: nodes, simplex iterations, seconds.
    let clock = std::time::Instant::now();
    let mut slack_mip = [0.0; 3];
    let slack_cap = if violated {
        let (mip, start) = w.build(true, false, None)?;
        let Some((sol, spent)) = solve(&mip, &start, 1e-9, budget / 2)? else {
            return Ok((0, None));
        };
        work += spent;
        slack_mip = [
            sol.report.nodes_explored as f64,
            sol.report.lp_iterations as f64,
            sol.report.solve_time_s,
        ];
        match sol.report.incumbent {
            Some(v) => Some(-v + 1e-9),
            None => return Ok((work, None)),
        }
    } else {
        None
    };
    let (mip, start) = w.build(violated, true, slack_cap)?;
    let Some((sol, spent)) = solve(&mip, &start, WINDOW_GAP, budget.saturating_sub(work))? else {
        return Ok((work, None));
    };
    work += spent;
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
    Ok((work, sol.x.map(|x| w.decode(&x))))
}

/// Branch and bound over a sliding window of `window_periods` periods, within one budget of
/// work for all its sweeps. A window is solved again only after a period in it changed.
pub struct WindowRepair {
    /// Work of the MIPs solved so far.
    spent: u64,
    /// The schedule the `solved` flags refer to, and one flag per first period.
    seen: Vec<i32>,
    solved: Vec<bool>,
}

impl WindowRepair {
    pub fn new(p: &Problem, s: &SearchSettings) -> Self {
        let k = s.window_periods.clamp(1, p.t());
        Self {
            spent: 0,
            seen: vec![UNMINED; p.n()],
            solved: vec![false; p.t() - k + 1],
        }
    }

    /// Clears the flag of every window that holds a period changed since the last call.
    fn note(&mut self, period: &[i32], k: usize) {
        let last = self.solved.len() - 1;
        for (seen, &now) in self.seen.iter_mut().zip(period) {
            if *seen != now {
                for q in [*seen, now] {
                    let windows = match q {
                        UNMINED => last..=last,
                        q => (q as usize + 1).saturating_sub(k)..=(q as usize).min(last),
                    };
                    self.solved[windows].fill(false);
                }
                *seen = now;
            }
        }
    }

    /// One pass over the windows that may improve. Returns whether any did.
    pub fn sweep(
        &mut self,
        p: &Problem,
        period: &mut Vec<i32>,
        usage: &mut Vec<f64>,
        tbar: &[f64],
        s: &SearchSettings,
    ) -> Result<bool> {
        let k = s.window_periods.clamp(1, p.t());
        self.note(period, k);
        let mut improved = false;
        for t0 in 0..self.solved.len() {
            if self.solved[t0] {
                continue;
            }
            let to_go = self.solved[t0..].iter().filter(|&&done| !done).count() as u64;
            let budget = WINDOW_FLOOR + WINDOW_WORK * (p.n() * p.t()) as u64;
            let left = budget.saturating_sub(self.spent);
            let (work, cand) = solve_window(p, period, usage, tbar, t0, k, s, left / to_go)?;
            self.spent += work;
            if let Some(cand) = cand
                && p.precedence_feasible(&cand)
            {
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
                    self.note(period, k);
                }
            }
            self.solved[t0] = true;
        }
        Ok(improved)
    }
}

/// The full binary cumulative MIP, warm-started from `start`. Returns the best schedule the
/// search found (None when it found none) and the search status, or None without a search when
/// `exact_nodes` finds the model too large.
pub fn exact_schedule(
    p: &Problem,
    start: &[i32],
    s: &SearchSettings,
) -> Result<Option<(Option<Vec<i32>>, MipStatus)>> {
    exact_schedule_spanned(p, &[], start, s)
}

/// As `exact_schedule`, with the rows `y_{first,t} <= y_{last,t+1}` of the pairs of `spans`
/// (`TimeExpandedGraph::build_spanned`).
pub fn exact_schedule_spanned(
    p: &Problem,
    spans: &[(u32, u32)],
    start: &[i32],
    s: &SearchSettings,
) -> Result<Option<(Option<Vec<i32>>, MipStatus)>> {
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
    for &(first, last) in spans {
        let (first, last) = (first as usize, last as usize);
        for t in p.earliest[first]..tt.saturating_sub(1) {
            mip.add_row(
                f64::NEG_INFINITY,
                0.0,
                &[(idx[first * tt + t], 1.0), (idx[last * tt + t + 1], -1.0)],
            )?;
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
    let Some(nodes) = exact_nodes(&mip, n * tt) else {
        return Ok(None);
    };
    let solver = BranchAndBoundSolver::new(mip_settings(s.seed, s.threads, Some(nodes)));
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
    Ok(Some((period, sol.report.status)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::SideRow;
    use mineplanning_solver::PrecedenceGraph;

    /// Independent units of one tonne, three per period.
    fn flat(n: usize, tt: usize) -> Problem {
        Problem::new(
            PrecedenceGraph::from_arcs(n as u32, Vec::new()).unwrap(),
            (0..n).map(|i| 1.0 + i as f64).collect(),
            (1..=tt).map(|t| 0.9f64.powi(t as i32)).collect(),
            vec![SideRow {
                name: "mining".into(),
                q: vec![1.0; n],
                upper: vec![3.0; tt],
                lower: vec![0.0; tt],
            }],
            vec![0; n],
            vec![0; n],
        )
        .unwrap()
    }

    fn settings(max_window_free_vars: usize) -> SearchSettings {
        SearchSettings {
            window_periods: 2,
            max_window_free_vars,
            seed: 1,
            threads: 1,
        }
    }

    #[test]
    fn windows_are_solved_once_until_a_period_changes() {
        let p = flat(12, 4);
        let tbar = vec![1.0; 12];
        // The worst units first: every window has something to swap.
        let mut period: Vec<i32> = (0..12).map(|i| i / 3).collect();
        let mut usage = p.usage(&period);
        let s = settings(2000);
        let mut w = WindowRepair::new(&p, &s);
        while w.sweep(&p, &mut period, &mut usage, &tbar, &s).unwrap() {}
        let best: Vec<i32> = (0..12).map(|i| 3 - i / 3).collect();
        assert_eq!(p.npv(&period).to_bits(), p.npv(&best).to_bits());
        assert!(w.solved.iter().all(|&done| done));
        let spent = w.spent;
        assert!(!w.sweep(&p, &mut period, &mut usage, &tbar, &s).unwrap());
        assert_eq!(w.spent, spent);
        // A unit leaving period 3 touches the last window only.
        let u = period.iter().position(|&t| t == 3).unwrap();
        period[u] = UNMINED;
        w.note(&period, 2);
        assert_eq!(w.solved, [true, true, false]);
    }

    #[test]
    fn windows_that_do_not_fit_are_not_solved() {
        let p = flat(12, 4);
        let start: Vec<i32> = (0..12).map(|i| i / 3).collect();
        let (mut period, mut usage) = (start.clone(), p.usage(&start));
        // Six units in two periods need twelve columns.
        let s = settings(11);
        let mut w = WindowRepair::new(&p, &s);
        assert!(
            !w.sweep(&p, &mut period, &mut usage, &[1.0; 12], &s)
                .unwrap()
        );
        assert_eq!((w.spent, period), (0, start));
    }

    #[test]
    fn exact_mip_needs_a_budget_worth_a_tree() {
        let mut mip = MipModel::new(Sense::Maximize);
        let x = mip.add_binary(1.0).unwrap();
        for _ in 0..1000 {
            mip.add_row(f64::NEG_INFINITY, 1.0, &[(x, 1.0)]).unwrap();
        }
        assert_eq!(exact_nodes(&mip, 29), Some(203));
        assert_eq!(exact_nodes(&mip, 28), None);
    }
}
