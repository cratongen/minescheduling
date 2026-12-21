//! Seeded local search over the order in which a list schedule places its targets,
//! plus shared graph, LP, and MIP helpers used by the underground schedulers.
//!
//! A list schedule takes the targets (stopes) one by one, brings the predecessors each one
//! still misses, and puts them in the first periods with room, so every permutation of the
//! targets is a feasible schedule and the search never has to repair one.

use mineplanning_solver::{BranchAndBoundSolver, LpModel, MipModel, MipSolution};
use minescheduling_core::search::mip_settings;
use minescheduling_core::{Result, Xoshiro256PlusPlus, probe};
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
/// schedules an order using a chain-local workspace `W` constructed once per `(round, chain)`
/// (never shared across Rayon threads), so state never leaks across chains and the result is
/// bit-for-bit independent of thread count. Chains draw from streams numbered by round and
/// chain and are compared in that order.
pub(crate) fn search_with_chain_state<W>(
    starts: Vec<Vec<u32>>,
    seed: u64,
    make_state: impl Fn() -> W + Sync,
    value: impl Fn(&mut W, &[u32]) -> f64 + Sync,
) -> (Vec<u32>, f64) {
    let clock = std::time::Instant::now();
    let n = starts[0].len();
    let steps = (STEPS_PER_TARGET * n).clamp(STEPS.0, STEPS.1);
    let mut pool: Vec<(f64, Vec<u32>)> = starts
        .into_par_iter()
        .map(|order| {
            let mut state = make_state();
            let v = value(&mut state, &order);
            (v, order)
        })
        .collect();
    // Stable sorts: equal values keep the earlier order.
    pool.sort_by(|a, b| b.0.total_cmp(&a.0));
    let first = pool[0].0;
    if n > 1 {
        for round in 0..ROUNDS {
            let elite = pool.len().min(CHAINS >> round).max(1);
            let found: Vec<(f64, Vec<u32>)> = (0..CHAINS)
                .into_par_iter()
                .map(|chain| {
                    let stream = (round * CHAINS + chain) as u64;
                    let mut rng = Xoshiro256PlusPlus::stream(seed, stream);
                    let mut state = make_state();
                    let (mut now, mut order) = pool[chain % elite].clone();
                    let mut best = (now, order.clone());
                    let mut next = vec![0u32; n];
                    for step in 0..steps {
                        next.copy_from_slice(&order);
                        perturb(&mut next, &mut rng);
                        let v = value(&mut state, &next);
                        let cool = 1.0 - step as f64 / steps as f64;
                        if v >= now - HEAT * cool * unit(&mut rng) * now.abs() {
                            now = v;
                            std::mem::swap(&mut order, &mut next);
                            if now > best.0 {
                                best.0 = now;
                                best.1.copy_from_slice(&order);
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

/// Thin wrapper over [`search_with_chain_state`] when no per-chain workspace is needed.
#[allow(dead_code)]
pub(crate) fn search(
    starts: Vec<Vec<u32>>,
    seed: u64,
    value: impl Fn(&[u32]) -> f64 + Sync,
) -> (Vec<u32>, f64) {
    search_with_chain_state(starts, seed, || (), |(), order| value(order))
}

/// Total order of finite floats as integers, matching `f64::total_cmp`.
#[inline]
pub(crate) fn ordered_bits(x: f64) -> i64 {
    let b = x.to_bits() as i64;
    if b < 0 { b ^ i64::MAX } else { b }
}

/// Sorts a copy of `items` by `key(item)` ascending, breaking ties by item id.
/// Keys are evaluated once per item rather than inside the comparator.
pub(crate) fn sort_by_score(items: &[u32], key: impl Fn(usize) -> f64) -> Vec<u32> {
    let mut keyed: Vec<(f64, u32)> = items.iter().map(|&a| (key(a as usize), a)).collect();
    keyed.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    keyed.into_iter().map(|(_, a)| a).collect()
}

/// Adds `col[a] <= col[b]` to `lp`.
pub(crate) fn add_le(lp: &mut LpModel, a: usize, b: usize) -> Result<()> {
    lp.add_row(f64::NEG_INFINITY, 0.0, &[(a, 1.0), (b, -1.0)])?;
    Ok(())
}

/// Kahn topological order over `0..n` with outgoing edges `next(u)`, or `Err(stuck)` with the
/// nodes remaining in cycles. `fifo` uses queue order; `!fifo` pops from a stack seeded `n-1..0`.
pub(crate) fn kahn_order<I: IntoIterator<Item = usize>>(
    n: usize,
    next: impl Fn(usize) -> I,
    fifo: bool,
) -> std::result::Result<Vec<usize>, Vec<usize>> {
    let mut indeg = vec![0usize; n];
    for u in 0..n {
        for v in next(u) {
            indeg[v] += 1;
        }
    }
    let mut ready: std::collections::VecDeque<usize> = if fifo {
        (0..n).filter(|&u| indeg[u] == 0).collect()
    } else {
        (0..n).rev().filter(|&u| indeg[u] == 0).collect()
    };
    let mut order = Vec::with_capacity(n);
    while let Some(u) = if fifo {
        ready.pop_front()
    } else {
        ready.pop_back()
    } {
        order.push(u);
        for v in next(u) {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                ready.push_back(v);
            }
        }
    }
    if order.len() == n {
        Ok(order)
    } else {
        Err((0..n).filter(|&u| indeg[u] > 0).collect())
    }
}

/// Advances a generation stamp for `seen` arrays, clearing `seen` on `u32::MAX` wraparound.
#[inline]
pub(crate) fn next_stamp(seen: &mut [u32], stamp: &mut u32) -> u32 {
    if *stamp == u32::MAX {
        seen.fill(0);
        *stamp = 1;
    } else {
        *stamp += 1;
    }
    *stamp
}

/// Builds a MIP from `lp`, fixes non-`free` integer columns to `x0` when `free` is given,
/// applies `extra`, and runs branch-and-bound warm-started from `x0`.
pub(crate) fn solve_mip(
    lp: &LpModel,
    integer: &[bool],
    x0: Option<&[f64]>,
    free: Option<&[bool]>,
    extra: impl FnOnce(&mut MipModel) -> Result<()>,
    seed: u64,
    threads: usize,
    node_limit: u64,
) -> Result<MipSolution> {
    let mut mip = MipModel::from_lp(lp.clone(), integer.to_vec())?;
    if let (Some(free), Some(x0)) = (free, x0) {
        for (j, &is_int) in integer.iter().enumerate() {
            if is_int && !free[j] {
                let v = x0[j].round();
                mip.set_col_bounds(j, v, v)?;
            }
        }
    }
    extra(&mut mip)?;
    let solver = BranchAndBoundSolver::new(mip_settings(seed, threads, Some(node_limit)));
    Ok(solver.solve_with_start(&mip, x0)?)
}

/// Compacts a window sub-MIP by substituting fixed columns (`lo[j] == hi[j]`) into row bounds,
/// dropping fixed columns and empty rows, solving with `BranchAndBoundSolver`, and mapping the
/// solution back to full coordinates.
pub(crate) fn solve_compact_window_mip(
    lp: &LpModel,
    integer: &[bool],
    x0: &[f64],
    lo: &[f64],
    hi: &[f64],
    extra_rows: &[(f64, f64, Vec<(usize, f64)>)],
    seed: u64,
    threads: usize,
    node_limit: u64,
) -> Result<Option<Vec<f64>>> {
    let n_orig = lp.num_cols();
    let m_orig = lp.num_rows();
    let m_total = m_orig + extra_rows.len();

    let mut old_to_new = vec![usize::MAX; n_orig];
    let mut new_to_old = Vec::new();
    for j in 0..n_orig {
        if lo[j] > hi[j] {
            return Ok(None);
        }
        if lo[j] != hi[j] {
            old_to_new[j] = new_to_old.len();
            new_to_old.push(j);
        }
    }

    let mut row_lo = Vec::with_capacity(m_total);
    let mut row_hi = Vec::with_capacity(m_total);
    row_lo.extend_from_slice(lp.row_lower());
    row_hi.extend_from_slice(lp.row_upper());
    for &(r_lo, r_hi, _) in extra_rows {
        row_lo.push(r_lo);
        row_hi.push(r_hi);
    }

    for j in 0..n_orig {
        if old_to_new[j] != usize::MAX {
            continue;
        }
        let v = lo[j];
        if v == 0.0 {
            continue;
        }
        for &(i, a) in lp.column(j) {
            let shift = a * v;
            if row_lo[i].is_finite() {
                row_lo[i] -= shift;
            }
            if row_hi[i].is_finite() {
                row_hi[i] -= shift;
            }
        }
    }
    for (er, (_, _, entries)) in extra_rows.iter().enumerate() {
        let i = m_orig + er;
        for &(j, a) in entries {
            if old_to_new[j] == usize::MAX {
                let v = lo[j];
                if v != 0.0 {
                    let shift = a * v;
                    if row_lo[i].is_finite() {
                        row_lo[i] -= shift;
                    }
                    if row_hi[i].is_finite() {
                        row_hi[i] -= shift;
                    }
                }
            }
        }
    }

    let mut row_nnz = vec![0usize; m_total];
    for &j in &new_to_old {
        for &(i, a) in lp.column(j) {
            if a != 0.0 {
                row_nnz[i] += 1;
            }
        }
    }
    for (er, (_, _, entries)) in extra_rows.iter().enumerate() {
        let i = m_orig + er;
        for &(j, a) in entries {
            if old_to_new[j] != usize::MAX && a != 0.0 {
                row_nnz[i] += 1;
            }
        }
    }

    let mut compact_lp = LpModel::new(lp.sense());
    let mut old_row_to_new = vec![usize::MAX; m_total];
    for i in 0..m_total {
        if row_nnz[i] == 0 {
            if row_lo[i] > 1e-7 || row_hi[i] < -1e-7 {
                return Ok(None);
            }
        } else {
            let new_i = compact_lp.add_row(row_lo[i], row_hi[i], &[])?;
            old_row_to_new[i] = new_i;
        }
    }

    if new_to_old.is_empty() {
        return Ok(Some(lo.to_vec()));
    }

    let mut extra_col_entries: Vec<Vec<(usize, f64)>> = vec![Vec::new(); new_to_old.len()];
    for (er, (_, _, entries)) in extra_rows.iter().enumerate() {
        let new_i = old_row_to_new[m_orig + er];
        if new_i == usize::MAX {
            continue;
        }
        for &(j, a) in entries {
            let new_j = old_to_new[j];
            if new_j != usize::MAX && a != 0.0 {
                extra_col_entries[new_j].push((new_i, a));
            }
        }
    }

    let obj = lp.objective();
    let mut compact_int = Vec::with_capacity(new_to_old.len());
    let mut compact_x0 = Vec::with_capacity(new_to_old.len());
    let mut col_buf: Vec<(usize, f64)> = Vec::new();
    for (new_j, &old_j) in new_to_old.iter().enumerate() {
        col_buf.clear();
        for &(i, a) in lp.column(old_j) {
            let new_i = old_row_to_new[i];
            if new_i != usize::MAX && a != 0.0 {
                col_buf.push((new_i, a));
            }
        }
        col_buf.extend_from_slice(&extra_col_entries[new_j]);
        compact_lp.add_col_with(obj[old_j], lo[old_j], hi[old_j], &col_buf)?;
        compact_int.push(integer[old_j]);
        compact_x0.push(x0[old_j].clamp(lo[old_j], hi[old_j]));
    }

    let mip = MipModel::from_lp(compact_lp, compact_int)?;
    let solver = BranchAndBoundSolver::new(mip_settings(seed, threads, Some(node_limit)));
    let sol = solver.solve_with_start(&mip, Some(&compact_x0))?;
    Ok(sol.x.map(|cx| {
        let mut full = lo.to_vec();
        for (new_j, &old_j) in new_to_old.iter().enumerate() {
            full[old_j] = cx[new_j];
        }
        full
    }))
}
