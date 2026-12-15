//! Seeded local search over the order in which a list schedule places its targets.
//!
//! A list schedule takes the targets (stopes) one by one, brings the predecessors each one
//! still misses, and puts them in the first periods with room, so every permutation of the
//! targets is a feasible schedule and the search never has to repair one.

use mineplanning_solver::pseudoflow::run_workspace;
use mineplanning_solver::{PrecedenceGraph, PseudoflowWorkspace, SelectionRule};
use minescheduling_core::{Xoshiro256PlusPlus, probe};
use rayon::prelude::*;

/// Rounds of the search. Each starts again from the best orders of the one before.
const ROUNDS: usize = 8;

/// Independent annealing chains per round.
const CHAINS: usize = 16;

/// Orders one chain schedules in a round, per target and within limits. The work of a search
/// is so many list schedules, so it does not depend on the machine.
const STEPS_PER_TARGET: usize = 8;
const STEPS: (usize, usize) = (64, 2048);

/// Loss, relative to the value, that the first step of a round may accept.
const HEAT: f64 = 2e-3;

fn unit(rng: &mut Xoshiro256PlusPlus) -> f64 {
    (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64
}

fn below(rng: &mut Xoshiro256PlusPlus, n: usize) -> usize {
    (unit(rng) * n as f64) as usize
}

/// A distance of 1 to `n`, short ones more often.
fn reach(rng: &mut Xoshiro256PlusPlus, n: usize) -> usize {
    ((n as f64).powf(unit(rng)) as usize).clamp(1, n)
}

/// Moves a run of targets to another place, swaps two, or shuffles a short stretch, most often
/// near the front: the targets at the end of a long order find the horizon full.
fn perturb(order: &mut [u32], rng: &mut Xoshiro256PlusPlus) {
    let n = order.len();
    let at = reach(rng, n) - 1;
    let other = if rng.next_u64() & 1 == 0 {
        at.saturating_sub(reach(rng, n))
    } else {
        (at + reach(rng, n)).min(n - 1)
    };
    let (lo, hi) = (at.min(other), at.max(other) + 1);
    match rng.next_u64() % 4 {
        0 => order.swap(at, other),
        1 => {
            let hi = hi.min(lo + 12);
            for i in (lo + 1..hi).rev() {
                order.swap(i, lo + below(rng, i - lo + 1));
            }
        }
        _ => {
            let run = reach(rng, 8).min(hi - lo);
            if at > other {
                order[lo..hi].rotate_right(run);
            } else {
                order[lo..hi].rotate_left(run);
            }
        }
    }
}

/// The best order found from `starts`, its value, and the value of the best start. `value`
/// schedules an order. Chains draw from streams numbered by round and chain and are compared
/// in that order, so the result does not depend on the number of threads.
pub(crate) fn search(
    starts: Vec<Vec<u32>>,
    seed: u64,
    value: impl Fn(&[u32]) -> f64 + Sync,
) -> (Vec<u32>, f64) {
    let clock = std::time::Instant::now();
    let steps = (STEPS_PER_TARGET * starts[0].len()).clamp(STEPS.0, STEPS.1);
    let mut pool: Vec<(f64, Vec<u32>)> = starts
        .into_par_iter()
        .map(|order| (value(&order), order))
        .collect();
    // Stable sorts: equal values keep the earlier order.
    pool.sort_by(|a, b| b.0.total_cmp(&a.0));
    let first = pool[0].0;
    if pool[0].1.len() > 1 {
        for round in 0..ROUNDS {
            let elite = pool.len().min(CHAINS >> round).max(1);
            let found: Vec<(f64, Vec<u32>)> = (0..CHAINS)
                .into_par_iter()
                .map(|chain| {
                    let stream = (round * CHAINS + chain) as u64;
                    let mut rng = Xoshiro256PlusPlus::stream(seed, stream);
                    let (mut now, mut order) = pool[chain % elite].clone();
                    let mut best = (now, order.clone());
                    for step in 0..steps {
                        let mut next = order.clone();
                        perturb(&mut next, &mut rng);
                        let v = value(&next);
                        let cool = 1.0 - step as f64 / steps as f64;
                        if v >= now - HEAT * cool * unit(&mut rng) * now.abs() {
                            (now, order) = (v, next);
                            if now > best.0 {
                                best = (now, order.clone());
                            }
                        }
                    }
                    best
                })
                .collect();
            pool.extend(found);
            pool.sort_by(|a, b| b.0.total_cmp(&a.0));
            pool.dedup_by(|a, b| a.1 == b.1);
            pool.truncate(CHAINS);
        }
    }
    let (best, order) = pool.swap_remove(0);
    probe::emit(
        "order_search",
        &[
            ("targets", order.len() as f64),
            ("schedules", (ROUNDS * CHAINS * steps) as f64),
            ("value_before", first),
            ("value_after", best),
            ("seconds", clock.elapsed().as_secs_f64()),
        ],
    );
    (order, best)
}

/// Maximum-weight set of nodes closed under the arcs `(node, node it needs)`.
pub(crate) fn closure(weight: Vec<f64>, arcs: Vec<(u32, u32)>) -> Vec<bool> {
    let graph = PrecedenceGraph::from_arcs(weight.len() as u32, arcs)
        .expect("the scheduled part of an acyclic network");
    let mut ws = PseudoflowWorkspace::new(&graph, &weight).expect("finite weights");
    run_workspace(&graph, &mut ws, SelectionRule::LowestLabel, false).expect("a fresh workspace");
    ws.closure_mask(&graph)
}
