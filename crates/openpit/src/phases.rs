//! Schedule-driven phase generation: expected extraction times (one schedule or the mean over
//! realizations), exact 1D dynamic-programming clustering into phases, and bench-by-bench width
//! deferral by morphological opening or by an exact minimum-width MIP.

use mineplanning_solver::{BranchAndBoundSolver, MipModel, MipStatus, Sense};
use minescheduling_core::error::{check_all_finite, check_all_nonneg, check_len, invalid};
use minescheduling_core::search::mip_settings;
use minescheduling_core::toposort::expected_extraction_time;
use minescheduling_core::{PrecedenceGraph, Result, SchedulingError, impl_json, topo_order};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::dbs::{BlockInput, OpenPitSchedule, feasible_only, inherited_settings};
use crate::panels::schedule_phase_benches;

/// Regular parent grid of the scheduled blocks: `count` cells of `size` metres, and the
/// parent linear index of each block when the model is masked.
#[derive(Clone, Debug, PartialEq)]
pub struct GridShape {
    pub count: [u32; 3],
    pub size: [f64; 3],
    pub index: Option<Vec<u64>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PhaseSettings {
    pub min_mining_width_m: f64,
    pub min_pushback_width_m: f64,
    /// Defaults to the number of periods.
    pub num_phases: Option<usize>,
    /// Phase tonnage bounds as multiples of the mean phase tonnage.
    pub phase_tonnes_bounds: (f64, f64),
    /// Promote every connected component of each phase increment to its own sub-phase.
    pub split_components: bool,
    /// Bench lag of the phase-bench schedules behind `v_sd_undesigned`.
    pub bench_lag: usize,
    /// Replace the morphological opening by the exact minimum-width MIP on every bench.
    pub exact_width_mip: bool,
}

/// The schedule or schedules the phases are cut from.
#[derive(Clone, Copy, Debug)]
pub enum PhaseSource<'a> {
    /// One block schedule, or one per equally probable realization of the same blocks. The
    /// expected extraction time is the mean of theirs, and the LP bound, the NPV, the block
    /// value, the default tonnes, and the phase-bench NPVs are means as well.
    Schedules(&'a [&'a OpenPitSchedule]),
    /// The first-stage LP of a two-stage stochastic schedule: cumulative fractions `y_lp`
    /// indexed `i * T + t`, the LP bound and the objective, and the expected undiscounted
    /// block value. It carries no blocks, so no phase-bench NPV is computed.
    Stochastic {
        y_lp: &'a [f64],
        num_periods: usize,
        lp_upper_bound: f64,
        objective: f64,
        value: &'a [f64],
        seed: u64,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhaseDesign {
    /// `-1` outside every phase, else `0..K-1`.
    pub phase_id: Vec<i32>,
    /// Largest quantized expected extraction time of each clustered phase.
    pub thresholds: Vec<f64>,
    /// Tonnes of each phase after width deferral (and component splitting).
    pub phase_tonnes: Vec<f64>,
    /// Clustered phase each final phase comes from; the identity unless components were split.
    pub parent_phase: Vec<i32>,
    /// Tonnes of the connected components of each clustered phase increment, in the order
    /// of their tonnage-weighted mean expected extraction time.
    pub component_tonnes: Vec<Vec<f64>>,
    /// Tonnes the width rule moved to a later phase.
    pub deferred_tonnes: f64,
    /// Tonnes the width rule pushed out of the last phase.
    pub width_loss_tonnes: f64,
    /// Undiscounted value of those blocks at their best destination.
    pub width_loss_value: f64,
    /// Clustered phases the width rule emptied; they are dropped from `phase_id`.
    pub empty_phases: Vec<usize>,
    /// Whether every bench MIP of the exact width rule was proven optimal; `None` when the
    /// morphological opening ran.
    pub width_mip_optimal: Option<bool>,
    /// Within-phase weighted variance of the clustering, `sum_k sum_v m(v) (v - mu_k)^2`.
    pub clustering_cost: f64,
    pub v_lp: f64,
    pub v_dbs: f64,
    /// Phase-bench schedule NPV of the clustered phases before the width rule, `None` when
    /// that panel problem is infeasible.
    pub v_sd_undesigned: Option<f64>,
    /// The same with `K - 1` and `K + 1` clustered phases, `None` where that phase count
    /// is out of range, admits no split within the tonnage bounds, or is infeasible.
    pub v_sd_undesigned_k_pm1: (Option<f64>, Option<f64>),
    pub num_phases: usize,
}

impl_json!(PhaseDesign, "phase design");

fn weighted_mean(items: impl Iterator<Item = (f64, f64)>) -> f64 {
    let (mut num, mut den, mut sum, mut count) = (0.0, 0.0, 0.0, 0usize);
    for (v, w) in items {
        num += v * w;
        den += w;
        sum += v;
        count += 1;
    }
    if den > 0.0 {
        num / den
    } else if count > 0 {
        sum / count as f64
    } else {
        0.0
    }
}

fn expand_segments(n: usize, ends: &[usize]) -> Vec<usize> {
    let mut seg = vec![0usize; n];
    let mut start = 0;
    for (s, &e) in ends.iter().enumerate() {
        seg[start..e].fill(s);
        start = e;
    }
    seg
}

/// Exact partition of sorted values into `k` contiguous segments minimizing the weighted
/// within-segment variance, each segment's mass in `[lower, upper]`. Returns the exclusive end
/// index of each segment and the cost. `O(k n log n)` time for non-negative masses.
pub fn cluster_1d(
    values: &[f64],
    masses: &[f64],
    k: usize,
    lower: f64,
    upper: f64,
) -> Result<(Vec<usize>, f64)> {
    let n = values.len();
    check_len(masses.len(), n, "masses")?;
    if k == 0 || k > n {
        return Err(invalid(format!(
            "cannot split {n} distinct values into {k} phases"
        )));
    }
    if values.windows(2).any(|w| !(w[0] < w[1])) {
        return Err(invalid("cluster_1d values must be strictly increasing"));
    }
    let total: f64 = masses.iter().sum();
    let shift = if total > 0.0 {
        weighted_mean(values.iter().copied().zip(masses.iter().copied()))
    } else {
        0.0
    };
    let (mut pm, mut p1, mut p2) = (vec![0.0; n + 1], vec![0.0; n + 1], vec![0.0; n + 1]);
    for i in 0..n {
        let v = values[i] - shift;
        pm[i + 1] = pm[i] + masses[i];
        p1[i + 1] = p1[i] + masses[i] * v;
        p2[i + 1] = p2[i] + masses[i] * v * v;
    }
    let lower_tol = lower * (1.0 - 1e-12);
    let upper_tol = upper * (1.0 + 1e-12);
    let cost = |a: usize, b: usize| {
        let m = pm[b] - pm[a];
        if m > 0.0 {
            let s = p1[b] - p1[a];
            (p2[b] - p2[a] - s * s / m).max(0.0)
        } else {
            0.0
        }
    };
    let inf = f64::INFINITY;
    let stride = n + 1;
    let mut from = vec![usize::MAX; (k + 1) * stride];
    let final_cost;
    if lower_tol > upper_tol {
        final_cost = inf;
    } else if masses.iter().all(|&m| m >= 0.0) {
        // Monotone two-pointer mass window: fits(a, b) iff win_lo[b] <= a < win_hi_excl[b].
        let mut win_lo = vec![0usize; n + 1];
        let mut win_hi_excl = vec![0usize; n + 1];
        let (mut l_ptr, mut r_ptr) = (0usize, 0usize);
        for b in 1..=n {
            let pmb = pm[b];
            while l_ptr < b && pmb - pm[l_ptr] > upper_tol {
                l_ptr += 1;
            }
            while r_ptr < b && pmb - pm[r_ptr] >= lower_tol {
                r_ptr += 1;
            }
            win_lo[b] = l_ptr;
            win_hi_excl[b] = r_ptr;
        }

        let mut prev = vec![inf; stride];
        let mut cur = vec![inf; stride];
        // Layer j = 1: only a = 0 has finite prev[0] = 0.0.
        let max_b1 = n - (k - 1);
        for b in 1..=max_b1 {
            if win_lo[b] == 0 && win_hi_excl[b] > 0 {
                prev[b] = cost(0, b);
                from[stride + b] = 0;
            }
        }
        // Layers j = 2..=k: weighted variance with interval mass bounds satisfies the
        // quadrangle inequality (Monge property), so the leftmost optimal split point is
        // monotone and divide-and-conquer finds each layer in O(n log n).
        let mut stack: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(64);
        for j in 2..=k {
            let row_off = j * stride;
            let b_lo = if j == k { n } else { j };
            let b_hi = n - (k - j);
            cur[b_lo..=b_hi].fill(inf);
            stack.clear();
            stack.push((b_lo, b_hi, j - 1, b_hi - 1));
            while let Some((lo, hi, alo, ahi)) = stack.pop() {
                if lo > hi || alo > ahi {
                    continue;
                }
                let mid = lo + (hi - lo) / 2;
                let wlo = win_lo[mid];
                let whi = win_hi_excl[mid];
                let scan_lo = alo.max(wlo);
                let scan_hi_excl = (ahi + 1).min(whi).min(mid);
                let (mut best, mut best_a) = (inf, usize::MAX);
                for a in scan_lo..scan_hi_excl {
                    let pa = prev[a];
                    if pa < inf {
                        let c = pa + cost(a, mid);
                        if c < best {
                            best = c;
                            best_a = a;
                        }
                    }
                }
                if best < inf {
                    cur[mid] = best;
                    from[row_off + mid] = best_a;
                    if mid > lo {
                        stack.push((lo, mid - 1, alo, best_a));
                    }
                    if mid < hi {
                        stack.push((mid + 1, hi, best_a, ahi));
                    }
                } else {
                    // Every a in [alo, ahi] ∩ [wlo, whi) has prev[a] == inf, so any feasible
                    // predecessor for b < mid must satisfy a < wlo, and for b > mid must
                    // satisfy a >= whi.
                    if mid > lo && wlo > alo {
                        stack.push((lo, mid - 1, alo, ahi.min(wlo - 1)));
                    }
                    if mid < hi && whi <= ahi {
                        stack.push((mid + 1, hi, alo.max(whi), ahi));
                    }
                }
            }
            std::mem::swap(&mut prev, &mut cur);
        }
        final_cost = prev[n];
    } else {
        let mut prev = vec![inf; stride];
        let mut cur = vec![inf; stride];
        prev[0] = 0.0;
        for j in 1..=k {
            cur.fill(inf);
            for b in j..=n {
                let (mut best, mut arg) = (inf, usize::MAX);
                for a in (j - 1)..b {
                    let pa = prev[a];
                    let m = pm[b] - pm[a];
                    if pa < inf && m >= lower_tol && m <= upper_tol {
                        let c = pa + cost(a, b);
                        if c < best {
                            (best, arg) = (c, a);
                        }
                    }
                }
                cur[b] = best;
                from[j * stride + b] = arg;
            }
            std::mem::swap(&mut prev, &mut cur);
        }
        final_cost = prev[n];
    }
    if final_cost == inf {
        return Err(invalid(format!(
            "no split of {n} distinct expected extraction times into {k} phases keeps every phase \
             within [{lower}, {upper}] t; widen phase_tonnes_bounds or lower num_phases"
        )));
    }
    let mut ends = vec![0; k];
    let mut b = n;
    for j in (1..=k).rev() {
        ends[j - 1] = b;
        b = from[j * stride + b];
    }
    // Report the cost of the chosen segments summed directly, not from prefix differences.
    let mut total_cost = 0.0;
    let mut a = 0;
    for &e in &ends {
        if masses[a..e].iter().sum::<f64>() > 0.0 {
            let mu = weighted_mean(
                values[a..e]
                    .iter()
                    .copied()
                    .zip(masses[a..e].iter().copied()),
            );
            total_cost += values[a..e]
                .iter()
                .zip(&masses[a..e])
                .map(|(v, w)| w * (v - mu) * (v - mu))
                .sum::<f64>();
        }
        a = e;
    }
    Ok((ends, total_cost))
}

struct Layout {
    count: [usize; 3],
    /// Block of every parent cell, `u32::MAX` where the mask has none.
    block_of_cell: Vec<u32>,
    /// Bench index `iz` of every block.
    bench_of_block: Vec<u32>,
}

fn layout(grid: &GridShape, n: usize) -> Result<Layout> {
    let count = grid.count.map(|c| c as usize);
    if count.contains(&0) || grid.size.iter().any(|s| !(s.is_finite() && *s > 0.0)) {
        return Err(invalid(format!(
            "grid count {:?} and size {:?} must be positive",
            grid.count, grid.size
        )));
    }
    let cells = count[0] * count[1] * count[2];
    let plane = count[0] * count[1];
    let mut block_of_cell = vec![u32::MAX; cells];
    let mut bench_of_block = vec![0u32; n];
    match &grid.index {
        None => {
            check_len(cells, n, &format!("{:?} grid cells", grid.count))?;
            for b in 0..n {
                block_of_cell[b] = b as u32;
                bench_of_block[b] = (b / plane) as u32;
            }
        }
        Some(index) => {
            check_len(index.len(), n, "masked index")?;
            for (b, &c_u64) in index.iter().enumerate() {
                let c = c_u64 as usize;
                if c >= cells {
                    return Err(invalid(format!(
                        "masked index[{b}] is outside the {cells}-cell grid"
                    )));
                }
                if block_of_cell[c] != u32::MAX {
                    return Err(invalid(format!("masked index names cell {c} twice")));
                }
                block_of_cell[c] = b as u32;
                bench_of_block[b] = (c / plane) as u32;
            }
        }
    }
    Ok(Layout {
        count,
        block_of_cell,
        bench_of_block,
    })
}

/// Cells `(dx, dy)` of the footprint of a disc of diameter `width` metres inside its
/// `wx` by `wy` bounding box.
fn footprint(lay: &Layout, size: [f64; 3], width: f64) -> (usize, usize, Vec<(usize, usize)>) {
    let [nx, ny, _] = lay.count;
    let span = |c: usize, s: f64| {
        if c == 1 {
            1
        } else {
            ((width / s - 1e-9).ceil() as usize).clamp(1, c)
        }
    };
    let (wx, wy) = (span(nx, size[0]), span(ny, size[1]));
    let r2 = (width / 2.0) * (width / 2.0) * (1.0 + 1e-12);
    let mut offsets = Vec::new();
    for a in 0..wx {
        for b in 0..wy {
            let dx = (a as f64 + 0.5 - wx as f64 / 2.0) * size[0];
            let dy = (b as f64 + 0.5 - wy as f64 / 2.0) * size[1];
            if dx * dx + dy * dy <= r2 || (wx == 1 && wy == 1) {
                offsets.push((a, b));
            }
        }
    }
    (wx, wy, offsets)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn and_words_avx2(dst: &mut [u64], src: &[u64]) {
    use std::arch::x86_64::{__m256i, _mm256_and_si256, _mm256_loadu_si256, _mm256_storeu_si256};
    let n = dst.len();
    let mut i = 0;
    unsafe {
        while i + 4 <= n {
            let a = _mm256_loadu_si256(dst.as_ptr().add(i) as *const __m256i);
            let b = _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i);
            _mm256_storeu_si256(
                dst.as_mut_ptr().add(i) as *mut __m256i,
                _mm256_and_si256(a, b),
            );
            i += 4;
        }
        while i < n {
            *dst.get_unchecked_mut(i) &= *src.get_unchecked(i);
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn or_words_avx2(dst: &mut [u64], src: &[u64]) {
    use std::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_or_si256, _mm256_storeu_si256};
    let n = dst.len();
    let mut i = 0;
    unsafe {
        while i + 4 <= n {
            let a = _mm256_loadu_si256(dst.as_ptr().add(i) as *const __m256i);
            let b = _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i);
            _mm256_storeu_si256(
                dst.as_mut_ptr().add(i) as *mut __m256i,
                _mm256_or_si256(a, b),
            );
            i += 4;
        }
        while i < n {
            *dst.get_unchecked_mut(i) |= *src.get_unchecked(i);
            i += 1;
        }
    }
}

#[inline]
fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
fn and_words(dst: &mut [u64], src: &[u64], use_avx2: bool) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    if use_avx2 && dst.len() >= 4 {
        // SAFETY: AVX2 availability verified by caller via `has_avx2()`.
        unsafe { and_words_avx2(dst, src) };
        return;
    }
    let _ = use_avx2;
    for (d, &s) in dst.iter_mut().zip(src) {
        *d &= s;
    }
}

#[inline]
fn or_words(dst: &mut [u64], src: &[u64], use_avx2: bool) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    if use_avx2 && dst.len() >= 4 {
        // SAFETY: AVX2 availability verified by caller via `has_avx2()`.
        unsafe { or_words_avx2(dst, src) };
        return;
    }
    let _ = use_avx2;
    for (d, &s) in dst.iter_mut().zip(src) {
        *d |= s;
    }
}

#[inline]
fn shift_right_into(dst: &mut [u64], src: &[u64], shift: usize) {
    let words = dst.len();
    if shift == 0 {
        dst.copy_from_slice(src);
        return;
    }
    let ws = shift / 64;
    let bs = shift % 64;
    if ws >= words {
        dst.fill(0);
        return;
    }
    let keep = words - ws;
    if bs == 0 {
        dst[..keep].copy_from_slice(&src[ws..]);
        dst[keep..].fill(0);
    } else {
        let rshift = bs;
        let lshift = 64 - bs;
        for w in 0..keep - 1 {
            dst[w] = (src[w + ws] >> rshift) | (src[w + ws + 1] << lshift);
        }
        dst[keep - 1] = src[words - 1] >> rshift;
        dst[keep..].fill(0);
    }
}

#[inline]
fn and_shifted_right(dst: &mut [u64], src: &[u64], shift: usize, use_avx2: bool) {
    let words = dst.len();
    let ws = shift / 64;
    let bs = shift % 64;
    if ws >= words {
        dst.fill(0);
        return;
    }
    let keep = words - ws;
    if bs == 0 {
        and_words(&mut dst[..keep], &src[ws..], use_avx2);
        dst[keep..].fill(0);
    } else {
        let rshift = bs;
        let lshift = 64 - bs;
        for w in 0..keep - 1 {
            dst[w] &= (src[w + ws] >> rshift) | (src[w + ws + 1] << lshift);
        }
        dst[keep - 1] &= src[words - 1] >> rshift;
        dst[keep..].fill(0);
    }
}

#[inline]
fn shift_left_into(dst: &mut [u64], src: &[u64], shift: usize) {
    let words = dst.len();
    if shift == 0 {
        dst.copy_from_slice(src);
        return;
    }
    let ws = shift / 64;
    let bs = shift % 64;
    if ws >= words {
        dst.fill(0);
        return;
    }
    dst[..ws].fill(0);
    if bs == 0 {
        dst[ws..].copy_from_slice(&src[..words - ws]);
    } else {
        let lshift = bs;
        let rshift = 64 - bs;
        dst[ws] = src[0] << lshift;
        for w in ws + 1..words {
            let s = w - ws;
            dst[w] = (src[s] << lshift) | (src[s - 1] >> rshift);
        }
    }
}

#[inline]
fn or_shifted_left(dst: &mut [u64], src: &[u64], shift: usize, use_avx2: bool) {
    let words = dst.len();
    let ws = shift / 64;
    let bs = shift % 64;
    if ws >= words {
        return;
    }
    if bs == 0 {
        or_words(&mut dst[ws..], &src[..words - ws], use_avx2);
    } else {
        let lshift = bs;
        let rshift = 64 - bs;
        dst[ws] |= src[0] << lshift;
        for w in ws + 1..words {
            let s = w - ws;
            dst[w] |= (src[s] << lshift) | (src[s - 1] >> rshift);
        }
    }
}

/// Precomputed horizontal row-run decomposition of a disc footprint for bit-packed
/// morphological opening.
struct FootprintPlan {
    ny: usize,
    wy: usize,
    words: usize,
    /// Mask for `0..=(nx - wx)` placement x positions (`words` entries).
    valid_x_mask: Vec<u64>,
    /// Unique horizontal runs `(x_lo, len)` appearing across rows of the footprint.
    unique_runs: Vec<(usize, usize)>,
    /// All `(dy, run_id)` entries of the footprint.
    dy_runs: Vec<(usize, usize)>,
    /// For each `run_id`, the `dy` rows that use that `(x_lo, len)`.
    dys_by_run: Vec<Vec<usize>>,
}

impl FootprintPlan {
    fn new(lay: &Layout, size: [f64; 3], width: f64) -> Self {
        let [nx, ny, _] = lay.count;
        let (wx, wy, offsets) = footprint(lay, size, width);
        let words = nx.div_ceil(64);
        let valid_x_count = nx - wx + 1;
        let mut valid_x_mask = vec![0u64; words];
        let full_words = valid_x_count / 64;
        valid_x_mask[..full_words].fill(u64::MAX);
        let rem = valid_x_count % 64;
        if rem > 0 {
            valid_x_mask[full_words] = (1u64 << rem) - 1;
        }
        let mut by_dy: Vec<Vec<usize>> = vec![Vec::new(); wy];
        for (a, b) in offsets {
            by_dy[b].push(a);
        }
        let mut unique_runs: Vec<(usize, usize)> = Vec::new();
        let mut dy_runs: Vec<(usize, usize)> = Vec::new();
        let mut dys_by_run: Vec<Vec<usize>> = Vec::new();
        for (dy, xs) in by_dy.iter_mut().enumerate() {
            if xs.is_empty() {
                continue;
            }
            xs.sort_unstable();
            xs.dedup();
            let mut i = 0;
            while i < xs.len() {
                let x_lo = xs[i];
                let mut end = x_lo + 1;
                i += 1;
                while i < xs.len() && xs[i] == end {
                    end += 1;
                    i += 1;
                }
                let run = (x_lo, end - x_lo);
                let run_id = match unique_runs.iter().position(|&r| r == run) {
                    Some(id) => id,
                    None => {
                        let id = unique_runs.len();
                        unique_runs.push(run);
                        dys_by_run.push(Vec::new());
                        id
                    }
                };
                dy_runs.push((dy, run_id));
                dys_by_run[run_id].push(dy);
            }
        }
        Self {
            ny,
            wy,
            words,
            valid_x_mask,
            unique_runs,
            dy_runs,
            dys_by_run,
        }
    }
}

struct OpeningScratch {
    h_eroded: Vec<u64>,
    eroded: Vec<u64>,
    cur: Vec<u64>,
    cur_next: Vec<u64>,
    acc: Vec<u64>,
    v_row: Vec<u64>,
}

impl OpeningScratch {
    fn new() -> Self {
        Self {
            h_eroded: Vec::new(),
            eroded: Vec::new(),
            cur: Vec::new(),
            cur_next: Vec::new(),
            acc: Vec::new(),
            v_row: Vec::new(),
        }
    }
}

/// Bit-packed morphological opening of a single bench bitset `in_bits` (`ny * words`) into
/// `out_bits` (`ny * words`), bit-for-bit identical to the union of all fitting placements.
fn open_bench_bits(
    in_bits: &[u64],
    out_bits: &mut [u64],
    plan: &FootprintPlan,
    scratch: &mut OpeningScratch,
    use_avx2: bool,
) {
    let words = plan.words;
    let ny = plan.ny;
    out_bits.fill(0);
    if plan.dy_runs.is_empty() || in_bits.iter().all(|&w| w == 0) {
        return;
    }
    let n_runs = plan.unique_runs.len();
    let ny_valid = ny - plan.wy + 1;
    scratch.h_eroded.resize(n_runs * ny * words, 0);
    scratch.eroded.resize(ny_valid * words, 0);
    scratch.cur.resize(words, 0);
    scratch.cur_next.resize(words, 0);
    scratch.acc.resize(words, 0);
    scratch.v_row.resize(words, 0);

    // 1. Horizontal erosion for every unique (x_lo, len) run on every row y.
    for (run_id, &(x_lo, len)) in plan.unique_runs.iter().enumerate() {
        let run_base = run_id * ny * words;
        for y in 0..ny {
            let src = &in_bits[y * words..(y + 1) * words];
            let dst = &mut scratch.h_eroded[run_base + y * words..run_base + (y + 1) * words];
            if src.iter().all(|&w| w == 0) {
                dst.fill(0);
                continue;
            }
            if len == 1 {
                shift_right_into(dst, src, x_lo);
            } else {
                shift_right_into(&mut scratch.cur, src, x_lo);
                let mut rem = len;
                let mut step = 1usize;
                let mut acc_len = 0usize;
                while rem > 0 {
                    if rem & 1 != 0 {
                        if acc_len == 0 {
                            dst.copy_from_slice(&scratch.cur);
                            acc_len = step;
                        } else {
                            and_shifted_right(dst, &scratch.cur, acc_len, use_avx2);
                            acc_len += step;
                        }
                    }
                    rem >>= 1;
                    if rem > 0 {
                        scratch.cur_next.copy_from_slice(&scratch.cur);
                        and_shifted_right(&mut scratch.cur_next, &scratch.cur, step, use_avx2);
                        std::mem::swap(&mut scratch.cur, &mut scratch.cur_next);
                        step <<= 1;
                    }
                }
            }
        }
    }

    // 2. Vertical AND across footprint rows into eroded[0..ny_valid].
    let mut any_eroded = false;
    for iy in 0..ny_valid {
        let er = &mut scratch.eroded[iy * words..(iy + 1) * words];
        er.copy_from_slice(&plan.valid_x_mask);
        for &(dy, run_id) in &plan.dy_runs {
            let h_off = (run_id * ny + iy + dy) * words;
            and_words(er, &scratch.h_eroded[h_off..h_off + words], use_avx2);
        }
        if er.iter().any(|&w| w != 0) {
            any_eroded = true;
        }
    }
    if !any_eroded {
        return;
    }

    // 3. Symmetric dilation: vertical OR per unique run, then horizontal O(log len) left-OR.
    for (run_id, &(x_lo, len)) in plan.unique_runs.iter().enumerate() {
        let dys = &plan.dys_by_run[run_id];
        for y in 0..ny {
            scratch.v_row.fill(0);
            let mut non_empty = false;
            for &dy in dys {
                if y >= dy {
                    let iy = y - dy;
                    if iy < ny_valid {
                        let er = &scratch.eroded[iy * words..(iy + 1) * words];
                        or_words(&mut scratch.v_row, er, use_avx2);
                        non_empty = true;
                    }
                }
            }
            if !non_empty || scratch.v_row.iter().all(|&w| w == 0) {
                continue;
            }
            let out_row = &mut out_bits[y * words..(y + 1) * words];
            if len == 1 {
                or_shifted_left(out_row, &scratch.v_row, x_lo, use_avx2);
            } else {
                shift_left_into(&mut scratch.cur, &scratch.v_row, x_lo);
                let mut rem = len;
                let mut step = 1usize;
                let mut acc_len = 0usize;
                while rem > 0 {
                    if rem & 1 != 0 {
                        if acc_len == 0 {
                            scratch.acc.copy_from_slice(&scratch.cur);
                            acc_len = step;
                        } else {
                            or_shifted_left(&mut scratch.acc, &scratch.cur, acc_len, use_avx2);
                            acc_len += step;
                        }
                    }
                    rem >>= 1;
                    if rem > 0 {
                        scratch.cur_next.copy_from_slice(&scratch.cur);
                        or_shifted_left(&mut scratch.cur_next, &scratch.cur, step, use_avx2);
                        std::mem::swap(&mut scratch.cur, &mut scratch.cur_next);
                        step <<= 1;
                    }
                }
                or_words(out_row, &scratch.acc, use_avx2);
            }
        }
    }
}

/// Packs bench `iz` of `set` into a flat `ny * words` bitset. Returns `true` if any bit was set.
#[cfg(test)]
fn pack_bench(set: &[bool], lay: &Layout, iz: usize, words: usize, bits: &mut [u64]) -> bool {
    let [nx, ny, _] = lay.count;
    let bench_off = nx * ny * iz;
    bits.fill(0);
    let mut any = false;
    for iy in 0..ny {
        let cell_row = &lay.block_of_cell[bench_off + iy * nx..bench_off + (iy + 1) * nx];
        let bit_row = &mut bits[iy * words..(iy + 1) * words];
        for (ix, &blk) in cell_row.iter().enumerate() {
            if blk != u32::MAX && set[blk as usize] {
                bit_row[ix >> 6] |= 1u64 << (ix & 63);
                any = true;
            }
        }
    }
    any
}

/// Packs `prev | cur_ring` on bench `iz` into `pit_bits` and `cur_ring` into `ring_bits`.
/// Returns `true` if `cur_ring` has at least one block on bench `iz`.
fn pack_bench_ring_and_pit(
    cur_ring: &[bool],
    prev: &[bool],
    lay: &Layout,
    iz: usize,
    words: usize,
    ring_bits: &mut [u64],
    pit_bits: &mut [u64],
) -> bool {
    let [nx, ny, _] = lay.count;
    let bench_off = nx * ny * iz;
    ring_bits.fill(0);
    pit_bits.fill(0);
    let mut any_ring = false;
    for iy in 0..ny {
        let cell_row = &lay.block_of_cell[bench_off + iy * nx..bench_off + (iy + 1) * nx];
        let r_row = &mut ring_bits[iy * words..(iy + 1) * words];
        let p_row = &mut pit_bits[iy * words..(iy + 1) * words];
        for (ix, &blk) in cell_row.iter().enumerate() {
            if blk != u32::MAX {
                let b = blk as usize;
                let in_ring = cur_ring[b];
                if in_ring {
                    let mask = 1u64 << (ix & 63);
                    r_row[ix >> 6] |= mask;
                    p_row[ix >> 6] |= mask;
                    any_ring = true;
                } else if prev[b] {
                    p_row[ix >> 6] |= 1u64 << (ix & 63);
                }
            }
        }
    }
    any_ring
}

/// Bench-by-bench opening of `set` by a disc of diameter `width` metres: the union of every
/// placement of the disc footprint that fits inside the set on its bench.
#[cfg(test)]
fn opening(set: &[bool], lay: &Layout, size: [f64; 3], width: f64) -> Vec<bool> {
    let plan = FootprintPlan::new(lay, size, width);
    let use_avx2 = has_avx2();
    let [nx, ny, nz] = lay.count;
    let words = plan.words;
    let mut out = vec![false; set.len()];
    let mut in_bits = vec![0u64; ny * words];
    let mut out_bits = vec![0u64; ny * words];
    let mut scratch = OpeningScratch::new();
    for iz in 0..nz {
        if !pack_bench(set, lay, iz, words, &mut in_bits) {
            continue;
        }
        open_bench_bits(&in_bits, &mut out_bits, &plan, &mut scratch, use_avx2);
        let bench_off = nx * ny * iz;
        for iy in 0..ny {
            let cell_row = &lay.block_of_cell[bench_off + iy * nx..bench_off + (iy + 1) * nx];
            let bit_row = &out_bits[iy * words..(iy + 1) * words];
            for (w_idx, &word) in bit_row.iter().enumerate() {
                let mut w = word;
                let x_base = w_idx << 6;
                while w != 0 {
                    let ix = x_base + w.trailing_zeros() as usize;
                    let blk = cell_row[ix];
                    if blk != u32::MAX {
                        out[blk as usize] = true;
                    }
                    w &= w - 1;
                }
            }
        }
    }
    out
}

/// Exact width rule, one MIP per bench: keep the subset of `ring` that is a union of
/// pushback-width discs inside the kept ring and is covered by mining-width discs inside the
/// kept ring plus `prev`, at least cost. Keeping block `b` costs `m_b |t_b - mu|`, deferring
/// it costs `m_b |t_b - mu_next|`, and ties keep it. Returns the kept ring and whether every
/// bench MIP was proven optimal.
#[allow(clippy::too_many_arguments)]
fn width_mip(
    ring: &[bool],
    prev: &[bool],
    lay: &Layout,
    fp_pb: &(usize, usize, Vec<(usize, usize)>),
    fp_m: &(usize, usize, Vec<(usize, usize)>),
    tonnes: &[f64],
    tbar: &[f64],
    (mu, mu_next): (f64, f64),
    seed: u64,
    active_benches: &[usize],
    kept: &mut [bool],
) -> Result<bool> {
    let [nx, ny, _] = lay.count;
    let plane = nx * ny;
    let total_threads = rayon::current_num_threads().max(1);
    let per_bench_threads = (total_threads / active_benches.len().max(1)).max(1);
    let solver = BranchAndBoundSolver::new(mip_settings(seed, per_bench_threads, Some(1_000_000)));

    let solve_bench = |&iz: &usize| -> Result<(Vec<(usize, bool)>, bool)> {
        let bench_off = plane * iz;
        let mut blocks = Vec::new();
        let mut local_of_cell = vec![u32::MAX; plane];
        for c in 0..plane {
            let blk = lay.block_of_cell[bench_off + c];
            if blk != u32::MAX && ring[blk as usize] {
                local_of_cell[c] = blocks.len() as u32;
                blocks.push(blk as usize);
            }
        }
        if blocks.is_empty() {
            return Ok((Vec::new(), true));
        }
        let n_local = blocks.len();
        let mean_t = blocks.iter().map(|&b| tonnes[b]).sum::<f64>() / n_local as f64;
        // Far below the cost of moving a block by the 0.01-period quantum of t_bar.
        let tie = 1e-6 * mean_t.max(1.0);
        let mut mip = MipModel::new(Sense::Minimize);
        let mut col = Vec::with_capacity(n_local);
        for &b in &blocks {
            let keep_cost = tonnes[b] * (tbar[b] - mu).abs();
            let defer_cost = tonnes[b] * (tbar[b] - mu_next).abs();
            col.push(mip.add_binary(keep_cost - defer_cost - tie)?);
        }
        let mut cells_buf: Vec<u32> = Vec::new();
        for (fp, with_prev) in [(fp_pb, false), (fp_m, true)] {
            let (wx, wy, offsets) = fp;
            let mut cover: Vec<Vec<(usize, f64)>> =
                (0..n_local).map(|li| vec![(col[li], 1.0)]).collect();
            for iy in 0..=(ny - wy) {
                for ix in 0..=(nx - wx) {
                    cells_buf.clear();
                    let mut fits = true;
                    for &(a, b) in offsets {
                        let c = ix + a + nx * (iy + b);
                        let blk = lay.block_of_cell[bench_off + c];
                        if blk == u32::MAX
                            || !(ring[blk as usize] || (with_prev && prev[blk as usize]))
                        {
                            fits = false;
                            break;
                        }
                        let li = local_of_cell[c];
                        if li != u32::MAX {
                            cells_buf.push(li);
                        }
                    }
                    if !fits || cells_buf.is_empty() {
                        continue;
                    }
                    let p = mip.add_binary(0.0)?;
                    for &li_u32 in &cells_buf {
                        let li = li_u32 as usize;
                        mip.add_row(f64::NEG_INFINITY, 0.0, &[(p, 1.0), (col[li], -1.0)])?;
                        cover[li].push((p, -1.0));
                    }
                }
            }
            // A kept block lies in at least one chosen placement.
            for entries in &cover {
                mip.add_row(f64::NEG_INFINITY, 0.0, entries)?;
            }
        }
        let start = vec![0.0; mip.num_cols()];
        let sol = solver.solve_with_start(&mip, Some(&start))?;
        let x = sol.x.ok_or_else(|| {
            SchedulingError::SolverError(format!(
                "the width MIP of bench {iz} returned no solution ({})",
                sol.report.status.as_str()
            ))
        })?;
        let opt = sol.report.status == MipStatus::Optimal;
        let decisions = blocks
            .iter()
            .enumerate()
            .map(|(li, &b)| (b, x[col[li]] > 0.5))
            .collect();
        Ok((decisions, opt))
    };

    let results: Vec<Result<(Vec<(usize, bool)>, bool)>> = if active_benches.len() > 1 {
        active_benches.par_iter().map(solve_bench).collect()
    } else {
        active_benches.iter().map(solve_bench).collect()
    };

    let mut optimal = true;
    for res in results {
        let (decisions, opt) = res?;
        optimal &= opt;
        for (b, keep_b) in decisions {
            kept[b] = keep_b;
        }
    }
    Ok(optimal)
}

/// Raises phase ids along arcs so every cumulative phase is precedence-closed: a block takes
/// at least its predecessors' phase, and leaves every phase when a predecessor is outside.
/// Only floating-point noise in the expected extraction times makes this change anything.
fn close_assignment(phase: &mut [i32], graph: &PrecedenceGraph, order: &[u32]) {
    for &u in order {
        let i = u as usize;
        for &j in graph.predecessors(u) {
            let pj = phase[j as usize];
            if pj < 0 {
                phase[i] = -1;
            } else if phase[i] >= 0 {
                phase[i] = phase[i].max(pj);
            }
        }
    }
}

/// NPV of the phase-bench schedule of `phase` under the schedule's own horizon,
/// destinations, capacities, sinking rate, memory budget, and seed.
fn phase_bench_npv(
    sched: &OpenPitSchedule,
    arcs: &[(u32, u32)],
    phase: &[i32],
    bench_lag: usize,
) -> Result<Option<f64>> {
    let blocks = BlockInput {
        coords: sched.coords.clone(),
        tonnes: sched.tonnes.clone(),
        attributes: sched.attributes.clone(),
    };
    Ok(feasible_only(schedule_phase_benches(
        blocks,
        phase,
        arcs.to_vec(),
        &sched.horizon,
        &sched.destinations,
        &sched.capacities,
        bench_lag,
        &inherited_settings(sched),
    ))?
    .map(|s| s.npv))
}

/// Connected components of each phase increment in the undirected precedence graph, each
/// as its blocks in ascending order, sorted by tonnage-weighted mean expected extraction
/// time and then by first block.
fn increment_components(
    phase_id: &[i32],
    k: usize,
    graph: &PrecedenceGraph,
    tonnes: &[f64],
    tbar: &[f64],
) -> Vec<Vec<Vec<usize>>> {
    let n = phase_id.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut a: usize) -> usize {
        while parent[a] != a {
            parent[a] = parent[parent[a]];
            a = parent[a];
        }
        a
    }
    for i in 0..n {
        if phase_id[i] < 0 {
            continue;
        }
        for &j in graph.predecessors(i as u32) {
            let j = j as usize;
            if phase_id[j] == phase_id[i] {
                let (a, b) = (find(&mut parent, i), find(&mut parent, j));
                // Keep the smaller index as root so the result does not depend on arc order.
                if a != b {
                    let (lo, hi) = (a.min(b), a.max(b));
                    parent[hi] = lo;
                }
            }
        }
    }
    let mut by_root: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
    for i in 0..n {
        if phase_id[i] >= 0 {
            let r = find(&mut parent, i);
            by_root.entry(r).or_default().push(i);
        }
    }
    let mut out = vec![Vec::new(); k];
    for (_, blocks) in by_root {
        out[phase_id[blocks[0]] as usize].push(blocks);
    }
    for comps in &mut out {
        let mut keyed: Vec<(f64, Vec<usize>)> = comps
            .drain(..)
            .map(|c| (weighted_mean(c.iter().map(|&i| (tbar[i], tonnes[i]))), c))
            .collect();
        keyed.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1[0].cmp(&b.1[0])));
        *comps = keyed.into_iter().map(|(_, c)| c).collect();
    }
    out
}

/// Mean over equally weighted runs, summed in run order.
fn mean_of(runs: &[&OpenPitSchedule], f: impl Fn(&OpenPitSchedule) -> f64) -> f64 {
    runs.iter().map(|s| f(s)).sum::<f64>() / runs.len() as f64
}

/// Per-block mean over equally weighted runs, summed in run order.
fn block_mean(runs: &[&OpenPitSchedule], f: impl Fn(&OpenPitSchedule) -> &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; runs[0].num_blocks()];
    for s in runs {
        for (o, v) in out.iter_mut().zip(f(s)) {
            *o += v;
        }
    }
    let r = runs.len() as f64;
    out.iter_mut().for_each(|o| *o /= r);
    out
}

/// What phase generation reads from its source: `(t_bar, periods, default tonnes, block
/// value, v_lp, v_dbs, seed)`.
type SourceView = (Vec<f64>, usize, Option<Vec<f64>>, Vec<f64>, f64, f64, u64);

fn read_source(source: &PhaseSource) -> Result<SourceView> {
    match *source {
        PhaseSource::Schedules(runs) => {
            let Some(first) = runs.first() else {
                return Err(invalid("phase generation needs at least one schedule"));
            };
            let (n, tt) = (first.num_blocks(), first.num_periods());
            for (r, s) in runs.iter().enumerate() {
                if s.num_blocks() != n || s.num_periods() != tt || s.coords != first.coords {
                    return Err(invalid(format!(
                        "schedule {r} has {} blocks over {} periods or other block centroids; \
                         schedule 0 has {n} blocks over {tt} periods",
                        s.num_blocks(),
                        s.num_periods()
                    )));
                }
            }
            Ok((
                block_mean(runs, |s| &s.expected_extraction_time),
                tt,
                Some(block_mean(runs, |s| &s.tonnes)),
                block_mean(runs, |s| &s.value),
                mean_of(runs, |s| s.lp_upper_bound),
                mean_of(runs, |s| s.npv),
                first.seed,
            ))
        }
        PhaseSource::Stochastic {
            y_lp,
            num_periods: tt,
            lp_upper_bound,
            objective,
            value,
            seed,
        } => {
            if tt == 0 || y_lp.len() % tt != 0 || value.len() * tt != y_lp.len() {
                return Err(invalid(format!(
                    "a stochastic source needs N * T LP fractions and N values; got {} fractions, \
                     {} values, and T = {tt}",
                    y_lp.len(),
                    value.len()
                )));
            }
            check_all_finite(y_lp, "stochastic LP fraction")?;
            Ok((
                expected_extraction_time(y_lp, tt),
                tt,
                None,
                value.to_vec(),
                lp_upper_bound,
                objective,
                seed,
            ))
        }
    }
}

/// Clusters expected extraction times into nested phases and applies the minimum mining and
/// pushback widths.
pub fn generate_schedule_phases(
    source: &PhaseSource,
    arcs: Vec<(u32, u32)>,
    tonnes: Option<Vec<f64>>,
    grid: &GridShape,
    settings: &PhaseSettings,
) -> Result<PhaseDesign> {
    let (tbar, tt, default_tonnes, value, v_lp, v_dbs, seed) = read_source(source)?;
    let n = tbar.len();
    let tonnes = tonnes
        .or(default_tonnes)
        .ok_or_else(|| invalid("a stochastic schedule carries no tonnes; pass them"))?;
    check_len(tonnes.len(), n, "tonnes")?;
    check_all_nonneg(&tonnes, "tonnes")?;
    let (wm, wpb) = (settings.min_mining_width_m, settings.min_pushback_width_m);
    if !(wm.is_finite() && wm > 0.0 && wpb.is_finite() && wpb > 0.0) {
        return Err(invalid(format!(
            "minimum widths must be finite and > 0; got {wm} and {wpb}"
        )));
    }
    if wpb < wm {
        return Err(invalid(format!(
            "min_pushback_width_m ({wpb}) must be at least min_mining_width_m ({wm})"
        )));
    }
    let (lo, hi) = settings.phase_tonnes_bounds;
    if !(lo.is_finite() && hi.is_finite() && lo >= 0.0 && hi > 0.0 && lo <= hi) {
        return Err(invalid(format!(
            "phase_tonnes_bounds must satisfy 0 <= lower <= upper; got ({lo}, {hi})"
        )));
    }
    let lay = layout(grid, n)?;
    let graph = PrecedenceGraph::from_arcs(n as u32, arcs.clone())?;
    let (order, _) = topo_order(&graph);

    // Quantize t_bar to 0.01 periods (halves up) and drop blocks the LP leaves unmined.
    let cutoff = tt as f64 + 0.5;
    let key: Vec<Option<i64>> = tbar
        .iter()
        .map(|&t| (t <= cutoff).then(|| (t * 100.0 + 0.5).floor() as i64))
        .collect();
    let mut levels: Vec<i64> = key.iter().flatten().copied().collect();
    levels.sort_unstable();
    levels.dedup();
    if levels.is_empty() {
        return Err(invalid(
            "no block has an expected extraction time inside the horizon",
        ));
    }
    let k = match settings.num_phases {
        Some(0) => return Err(invalid("num_phases must be at least 1")),
        Some(k) if k > levels.len() => {
            return Err(invalid(format!(
                "num_phases {k} exceeds the {} distinct expected extraction times",
                levels.len()
            )));
        }
        other => other,
    };
    let mut masses = vec![0.0; levels.len()];
    let level_of = |kk: i64| levels.binary_search(&kk).expect("level exists");
    for i in 0..n {
        if let Some(kk) = key[i] {
            masses[level_of(kk)] += tonnes[i];
        }
    }
    let total: f64 = masses.iter().sum();
    let values: Vec<f64> = levels.iter().map(|&l| l as f64 / 100.0).collect();
    let split = |k: usize| {
        let mean = total / k as f64;
        cluster_1d(&values, &masses, k, lo * mean, hi * mean)
    };
    // Without num_phases, the most phases up to T whose tonnage bounds admit a split.
    let (k, (ends, clustering_cost)) = match k {
        Some(k) => (k, split(k)?),
        None => {
            let mut last = None;
            let mut found = None;
            for k in (1..=tt.min(levels.len())).rev() {
                match split(k) {
                    Ok(s) => {
                        found = Some((k, s));
                        break;
                    }
                    Err(e) => last = Some(e),
                }
            }
            found.ok_or_else(|| last.expect("at least one phase count was tried"))?
        }
    };
    let segment_of_level = expand_segments(levels.len(), &ends);
    let thresholds = ends.iter().map(|&e| values[e - 1]).collect();
    let assign = |segment_of_level: &[usize]| {
        let mut phase: Vec<i32> = key
            .iter()
            .map(|kk| kk.map_or(-1, |kk| segment_of_level[level_of(kk)] as i32))
            .collect();
        close_assignment(&mut phase, &graph, &order);
        phase
    };

    let mut target = assign(&segment_of_level);

    // Phase-bench NPV of the clustered phases before the width rule, at K and K +/- 1.
    // Parallelize across (phase count, realization) and reduce in exact original order.
    let (v_sd_undesigned, v_sd_undesigned_k_pm1) = if let PhaseSource::Schedules(runs) = *source {
        let phase_for = |kk: usize| -> Option<Vec<i32>> {
            if kk == 0 || kk > levels.len() {
                return None;
            }
            let Ok((e, _)) = split(kk) else {
                return None;
            };
            Some(assign(&expand_segments(levels.len(), &e)))
        };
        let phase_m1 = phase_for(k - 1);
        let phase_p1 = phase_for(k + 1);
        let phase_refs: [Option<&[i32]>; 3] =
            [Some(&target), phase_m1.as_deref(), phase_p1.as_deref()];
        let mut tasks: Vec<(usize, usize)> = Vec::with_capacity(3 * runs.len());
        for (slot, ph) in phase_refs.iter().enumerate() {
            if ph.is_some() {
                for r in 0..runs.len() {
                    tasks.push((slot, r));
                }
            }
        }
        let eval_task = |&(slot, r): &(usize, usize)| -> Result<Option<f64>> {
            phase_bench_npv(
                runs[r],
                &arcs,
                phase_refs[slot].expect("present"),
                settings.bench_lag,
            )
        };
        let raw: Vec<Result<Option<f64>>> = if tasks.len() > 1 {
            tasks.par_iter().map(eval_task).collect()
        } else {
            tasks.iter().map(eval_task).collect()
        };
        let mut slot_vals: [Option<f64>; 3] = [None, None, None];
        let mut raw_iter = raw.into_iter();
        for (slot, ph) in phase_refs.iter().enumerate() {
            if ph.is_none() {
                continue;
            }
            let mut sum = 0.0;
            let mut feasible = true;
            for r in 0..runs.len() {
                match raw_iter.next().expect("task result") {
                    Ok(Some(v)) => sum += v,
                    Ok(None) => {
                        feasible = false;
                        for _ in (r + 1)..runs.len() {
                            let _ = raw_iter.next();
                        }
                        break;
                    }
                    Err(e) => return Err(e),
                }
            }
            if feasible {
                slot_vals[slot] = Some(sum / runs.len() as f64);
            }
        }
        (slot_vals[0], (slot_vals[1], slot_vals[2]))
    } else {
        (None, (None, None))
    };

    // Width deferral, phase by phase; repeat opening and closure to a fixed point so no
    // bench increment run stays narrower than the pushback width after closure drops blocks.
    let mut phase_id = vec![-1i32; n];
    let mut prev = vec![false; n];
    let mut deferred_tonnes = 0.0;
    let mut width_loss_tonnes = 0.0;
    let mut width_loss_value = 0.0;
    // Tonnage-weighted mean quantized t_bar of each clustered phase; past the last phase the
    // virtual period T + 1 of unmined blocks.
    let mu: Vec<f64> = (0..k)
        .map(|s| {
            let a = if s == 0 { 0 } else { ends[s - 1] };
            weighted_mean(
                values[a..ends[s]]
                    .iter()
                    .copied()
                    .zip(masses[a..ends[s]].iter().copied()),
            )
        })
        .chain([tt as f64 + 1.0])
        .collect();
    let mut width_mip_optimal = settings.exact_width_mip.then_some(true);
    let [nx, ny, nz] = lay.count;
    let use_avx2 = has_avx2();
    let fp_pb_mip = settings
        .exact_width_mip
        .then(|| footprint(&lay, grid.size, wpb));
    let fp_m_mip = settings
        .exact_width_mip
        .then(|| footprint(&lay, grid.size, wm));
    let plan_pb = (!settings.exact_width_mip).then(|| FootprintPlan::new(&lay, grid.size, wpb));
    let plan_m = (!settings.exact_width_mip).then(|| FootprintPlan::new(&lay, grid.size, wm));

    // Hoisted scratch buffers across phases and fixed-point iterations.
    let mut ring = vec![false; n];
    let mut cur_ring = vec![false; n];
    let mut keep = vec![false; n];
    let mut closed = vec![false; n];
    let mut next_ring = vec![false; n];
    let mut dirty_bench = vec![false; nz];
    let mut active_benches: Vec<usize> = Vec::with_capacity(nz);
    let words = nx.div_ceil(64);
    let mut seq_ring_bits = if !settings.exact_width_mip {
        vec![0u64; ny * words]
    } else {
        Vec::new()
    };
    let mut seq_pit_bits = if !settings.exact_width_mip {
        vec![0u64; ny * words]
    } else {
        Vec::new()
    };
    let mut seq_open_pb = if !settings.exact_width_mip {
        vec![0u64; ny * words]
    } else {
        Vec::new()
    };
    let mut seq_open_m = if !settings.exact_width_mip {
        vec![0u64; ny * words]
    } else {
        Vec::new()
    };
    let mut seq_scratch = OpeningScratch::new();

    for ph in 0..k as i32 {
        dirty_bench.fill(false);
        for i in 0..n {
            let in_ring = target[i] == ph;
            ring[i] = in_ring;
            cur_ring[i] = in_ring;
            if in_ring {
                dirty_bench[lay.bench_of_block[i] as usize] = true;
            }
        }
        loop {
            active_benches.clear();
            for (iz, &dirty) in dirty_bench.iter().enumerate() {
                if dirty {
                    active_benches.push(iz);
                }
            }
            keep.copy_from_slice(&cur_ring);
            if !active_benches.is_empty() {
                if settings.exact_width_mip {
                    let optimal = width_mip(
                        &cur_ring,
                        &prev,
                        &lay,
                        fp_pb_mip.as_ref().expect("mip pb"),
                        fp_m_mip.as_ref().expect("mip m"),
                        &tonnes,
                        &tbar,
                        (mu[ph as usize], mu[ph as usize + 1]),
                        seed,
                        &active_benches,
                        &mut keep,
                    )?;
                    width_mip_optimal = Some(width_mip_optimal == Some(true) && optimal);
                } else {
                    let p_pb = plan_pb.as_ref().expect("opening pb");
                    let p_m = plan_m.as_ref().expect("opening m");
                    if active_benches.len() == 1 {
                        let iz = active_benches[0];
                        if pack_bench_ring_and_pit(
                            &cur_ring,
                            &prev,
                            &lay,
                            iz,
                            words,
                            &mut seq_ring_bits,
                            &mut seq_pit_bits,
                        ) {
                            open_bench_bits(
                                &seq_ring_bits,
                                &mut seq_open_pb,
                                p_pb,
                                &mut seq_scratch,
                                use_avx2,
                            );
                            open_bench_bits(
                                &seq_pit_bits,
                                &mut seq_open_m,
                                p_m,
                                &mut seq_scratch,
                                use_avx2,
                            );
                            let bench_off = nx * ny * iz;
                            for iy in 0..ny {
                                let cell_row = &lay.block_of_cell
                                    [bench_off + iy * nx..bench_off + (iy + 1) * nx];
                                let r_row = &seq_ring_bits[iy * words..(iy + 1) * words];
                                let pb_row = &seq_open_pb[iy * words..(iy + 1) * words];
                                let m_row = &seq_open_m[iy * words..(iy + 1) * words];
                                for w_idx in 0..words {
                                    let mut dropped =
                                        r_row[w_idx] & !(pb_row[w_idx] & m_row[w_idx]);
                                    let x_base = w_idx << 6;
                                    while dropped != 0 {
                                        let ix = x_base + dropped.trailing_zeros() as usize;
                                        keep[cell_row[ix] as usize] = false;
                                        dropped &= dropped - 1;
                                    }
                                }
                            }
                        }
                    } else {
                        let dropped_per_bench: Vec<Vec<u32>> = active_benches
                            .par_iter()
                            .map_init(
                                || {
                                    (
                                        vec![0u64; ny * words],
                                        vec![0u64; ny * words],
                                        vec![0u64; ny * words],
                                        vec![0u64; ny * words],
                                        OpeningScratch::new(),
                                    )
                                },
                                |(ring_bits, pit_bits, open_pb, open_m, scratch), &iz| {
                                    let mut dropped_blocks = Vec::new();
                                    if !pack_bench_ring_and_pit(
                                        &cur_ring, &prev, &lay, iz, words, ring_bits, pit_bits,
                                    ) {
                                        return dropped_blocks;
                                    }
                                    open_bench_bits(ring_bits, open_pb, p_pb, scratch, use_avx2);
                                    open_bench_bits(pit_bits, open_m, p_m, scratch, use_avx2);
                                    let bench_off = nx * ny * iz;
                                    for iy in 0..ny {
                                        let cell_row = &lay.block_of_cell
                                            [bench_off + iy * nx..bench_off + (iy + 1) * nx];
                                        let r_row = &ring_bits[iy * words..(iy + 1) * words];
                                        let pb_row = &open_pb[iy * words..(iy + 1) * words];
                                        let m_row = &open_m[iy * words..(iy + 1) * words];
                                        for w_idx in 0..words {
                                            let mut dropped =
                                                r_row[w_idx] & !(pb_row[w_idx] & m_row[w_idx]);
                                            let x_base = w_idx << 6;
                                            while dropped != 0 {
                                                let ix = x_base + dropped.trailing_zeros() as usize;
                                                dropped_blocks.push(cell_row[ix]);
                                                dropped &= dropped - 1;
                                            }
                                        }
                                    }
                                    dropped_blocks
                                },
                            )
                            .collect();
                        for dropped_blocks in dropped_per_bench {
                            for b in dropped_blocks {
                                keep[b as usize] = false;
                            }
                        }
                    }
                }
            }
            for i in 0..n {
                closed[i] = prev[i] || keep[i];
            }
            for &u in &order {
                let i = u as usize;
                if closed[i] && graph.predecessors(u).iter().any(|&j| !closed[j as usize]) {
                    closed[i] = false;
                }
            }
            dirty_bench.fill(false);
            let mut changed = false;
            for i in 0..n {
                let nr = closed[i] && !prev[i];
                next_ring[i] = nr;
                if nr != cur_ring[i] {
                    changed = true;
                    dirty_bench[lay.bench_of_block[i] as usize] = true;
                }
            }
            if !changed {
                break;
            }
            std::mem::swap(&mut cur_ring, &mut next_ring);
        }
        for i in 0..n {
            if !ring[i] {
                continue;
            }
            if closed[i] {
                phase_id[i] = ph;
            } else {
                deferred_tonnes += tonnes[i];
                if ph + 1 < k as i32 {
                    target[i] = ph + 1;
                } else {
                    target[i] = -1;
                    width_loss_tonnes += tonnes[i];
                    width_loss_value += value[i];
                }
            }
        }
        std::mem::swap(&mut prev, &mut closed);
    }
    // Components of one increment share no arc, so the previous phases plus any union of
    // them stay precedence-closed, whatever order the sub-phases take.
    let comps = increment_components(&phase_id, k, &graph, &tonnes, &tbar);
    let empty_phases: Vec<usize> = (0..k).filter(|&ph| comps[ph].is_empty()).collect();
    if empty_phases.len() == k {
        return Err(invalid(format!(
            "the width rule (mining {wm} m, pushback {wpb} m) leaves no block in any of the {k} \
             phases; lower the widths"
        )));
    }
    let component_tonnes: Vec<Vec<f64>> = comps
        .iter()
        .map(|cs| {
            cs.iter()
                .map(|c| c.iter().map(|&i| tonnes[i]).sum())
                .collect()
        })
        .collect();
    let parent_phase: Vec<i32> = if settings.split_components {
        let mut parent = Vec::new();
        for (ph, cs) in comps.iter().enumerate() {
            for c in cs {
                let id = parent.len() as i32;
                for &i in c {
                    phase_id[i] = id;
                }
                parent.push(ph as i32);
            }
        }
        parent
    } else {
        // Drop the emptied phases and renumber the rest in order.
        let kept: Vec<i32> = (0..k as i32)
            .filter(|ph| !empty_phases.contains(&(*ph as usize)))
            .collect();
        let mut new_id = vec![-1i32; k];
        for (id, &ph) in kept.iter().enumerate() {
            new_id[ph as usize] = id as i32;
        }
        for p in phase_id.iter_mut().filter(|p| **p >= 0) {
            *p = new_id[*p as usize];
        }
        kept
    };
    let mut phase_tonnes = vec![0.0; parent_phase.len()];
    for i in 0..n {
        if phase_id[i] >= 0 {
            phase_tonnes[phase_id[i] as usize] += tonnes[i];
        }
    }
    Ok(PhaseDesign {
        phase_id,
        thresholds,
        num_phases: parent_phase.len(),
        phase_tonnes,
        parent_phase,
        component_tonnes,
        deferred_tonnes,
        width_loss_tonnes,
        width_loss_value,
        empty_phases,
        width_mip_optimal,
        clustering_cost,
        v_lp,
        v_dbs,
        v_sd_undesigned,
        v_sd_undesigned_k_pm1,
    })
}

#[cfg(test)]
mod tests {
    use super::cluster_1d;

    fn brute(values: &[f64], masses: &[f64], k: usize, lo: f64, hi: f64) -> f64 {
        let n = values.len();
        let mut best = f64::INFINITY;
        // Every choice of k - 1 cut positions among the n - 1 gaps.
        for mask in 0u32..(1 << (n - 1)) {
            if mask.count_ones() as usize != k - 1 {
                continue;
            }
            let mut cost = 0.0;
            let mut ok = true;
            let mut a = 0;
            for b in 1..=n {
                if b == n || mask & (1 << (b - 1)) != 0 {
                    let m: f64 = masses[a..b].iter().sum();
                    if m < lo || m > hi {
                        ok = false;
                    }
                    let mu = values[a..b]
                        .iter()
                        .zip(&masses[a..b])
                        .map(|(v, w)| v * w)
                        .sum::<f64>()
                        / m;
                    cost += values[a..b]
                        .iter()
                        .zip(&masses[a..b])
                        .map(|(v, w)| w * (v - mu).powi(2))
                        .sum::<f64>();
                    a = b;
                }
            }
            if ok {
                best = best.min(cost);
            }
        }
        best
    }

    #[test]
    fn dp_matches_enumeration() {
        let mut state = 7u64;
        let mut unit = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for trial in 0..40 {
            let n = 4 + trial % 9;
            let mut values: Vec<f64> = (0..n).map(|i| i as f64 + 0.5 * unit()).collect();
            values.sort_by(f64::total_cmp);
            let masses: Vec<f64> = (0..n).map(|_| 1.0 + 9.0 * unit()).collect();
            let k = 1 + trial % 4;
            let mean = masses.iter().sum::<f64>() / k as f64;
            let (lo, hi) = (0.5 * mean, 2.0 * mean);
            let want = brute(&values, &masses, k, lo, hi);
            match cluster_1d(&values, &masses, k, lo, hi) {
                Ok((_, cost)) => assert!(
                    (cost - want).abs() <= 1e-9 * want.max(1.0),
                    "trial {trial}: {cost} vs {want}"
                ),
                Err(_) => assert!(
                    want.is_infinite(),
                    "trial {trial}: DP infeasible, enumeration {want}"
                ),
            }
        }
    }

    #[test]
    fn bit_packed_opening_matches_naive_reference() {
        use super::{GridShape, footprint, layout, opening};

        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state
        };

        let cases: &[([u32; 3], [f64; 3], f64, bool)] = &[
            ([1, 1, 1], [10.0, 10.0, 10.0], 10.0, false),
            ([7, 5, 2], [10.0, 12.5, 10.0], 25.0, false),
            ([65, 17, 2], [10.0, 10.0, 10.0], 35.0, true),
            ([130, 19, 2], [10.0, 15.0, 10.0], 55.0, false),
            ([260, 21, 1], [10.0, 10.0, 10.0], 70.0, true),
        ];
        for &(count, size, width, masked) in cases {
            let [nx, ny, nz] = count.map(|c| c as usize);
            let cells = nx * ny * nz;
            let (index, n) = if masked {
                let idx: Vec<u64> = (0..cells as u64).filter(|_| (next() >> 60) > 2).collect();
                let len = idx.len();
                (Some(idx), len)
            } else {
                (None, cells)
            };
            let grid = GridShape { count, size, index };
            let lay = layout(&grid, n).unwrap();
            let set: Vec<bool> = (0..n).map(|_| (next() >> 60) > 4).collect();
            let got = opening(&set, &lay, size, width);

            // Naive reference opening.
            let (wx, wy, offsets) = footprint(&lay, size, width);
            let mut want = vec![false; n];
            for iz in 0..nz {
                for iy in 0..=(ny - wy) {
                    for ix in 0..=(nx - wx) {
                        let fits = offsets.iter().all(|&(a, b)| {
                            let blk = lay.block_of_cell[ix + a + nx * (iy + b + ny * iz)];
                            blk != u32::MAX && set[blk as usize]
                        });
                        if fits {
                            for &(a, b) in &offsets {
                                let blk = lay.block_of_cell[ix + a + nx * (iy + b + ny * iz)];
                                want[blk as usize] = true;
                            }
                        }
                    }
                }
            }
            assert_eq!(
                got, want,
                "mismatch for count={count:?}, width={width}, masked={masked}"
            );
        }
    }

    #[test]
    fn cluster_1d_dc_matches_quadratic_dp_with_tight_bounds_and_zeros() {
        let mut state = 0xdead_beef_cafe_babeu64;
        let mut unit = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for trial in 0..120 {
            let n = 5 + trial % 40;
            let mut values = Vec::with_capacity(n);
            let mut cur = 0.0;
            for _ in 0..n {
                cur += 0.01 + unit();
                values.push(cur);
            }
            let masses: Vec<f64> = (0..n)
                .map(|_| {
                    if unit() < 0.15 {
                        0.0
                    } else {
                        1.0 + 20.0 * unit()
                    }
                })
                .collect();
            let k = 1 + trial % 7.min(n);
            let total: f64 = masses.iter().sum();
            let mean = total / k as f64;
            let lo = mean * (0.3 + 0.5 * unit());
            let hi = mean * (1.1 + 1.0 * unit());

            // Reference O(k n^2) DP.
            let shift = if total > 0.0 {
                values.iter().zip(&masses).map(|(v, m)| v * m).sum::<f64>() / total
            } else {
                0.0
            };
            let (mut pm, mut p1, mut p2) = (vec![0.0; n + 1], vec![0.0; n + 1], vec![0.0; n + 1]);
            for i in 0..n {
                let v = values[i] - shift;
                pm[i + 1] = pm[i] + masses[i];
                p1[i + 1] = p1[i] + masses[i] * v;
                p2[i + 1] = p2[i] + masses[i] * v * v;
            }
            let lower_tol = lo * (1.0 - 1e-12);
            let upper_tol = hi * (1.0 + 1e-12);
            let mut f = vec![f64::INFINITY; (k + 1) * (n + 1)];
            f[0] = 0.0;
            for j in 1..=k {
                for b in j..=n {
                    let mut best = f64::INFINITY;
                    for a in (j - 1)..b {
                        let pa = f[(j - 1) * (n + 1) + a];
                        let m = pm[b] - pm[a];
                        if pa.is_finite() && m >= lower_tol && m <= upper_tol {
                            let c = if m > 0.0 {
                                let s = p1[b] - p1[a];
                                (p2[b] - p2[a] - s * s / m).max(0.0)
                            } else {
                                0.0
                            };
                            best = best.min(pa + c);
                        }
                    }
                    f[j * (n + 1) + b] = best;
                }
            }
            let want = f[k * (n + 1) + n];
            match cluster_1d(&values, &masses, k, lo, hi) {
                Ok((_, got)) => {
                    assert!(
                        want.is_finite(),
                        "trial {trial}: DC feasible, ref infeasible"
                    );
                    assert!(
                        (got - want).abs() <= 1e-9 * want.max(1.0),
                        "trial {trial}: got={got} vs want={want}"
                    );
                }
                Err(_) => {
                    assert!(
                        !want.is_finite(),
                        "trial {trial}: DC infeasible, ref={want}"
                    );
                }
            }
        }
    }

    #[test]
    fn exact_width_mip_runs_cleanly_across_multiple_benches() {
        use super::{GridShape, PhaseSettings, PhaseSource, generate_schedule_phases};

        let (nx, ny, nz) = (4usize, 4usize, 3usize);
        let n = nx * ny * nz;
        let tt = 3usize;
        let mut arcs = Vec::new();
        for iz in 1..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let u = (ix + nx * (iy + ny * iz)) as u32;
                    let v = (ix + nx * (iy + ny * (iz - 1))) as u32;
                    arcs.push((u, v));
                }
            }
        }
        let mut y_lp = vec![0.0; n * tt];
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let i = ix + nx * (iy + ny * iz);
                    let p = if ix < 2 { 0 } else { 1 };
                    for t in p..tt {
                        y_lp[i * tt + t] = 1.0;
                    }
                }
            }
        }
        let tonnes = vec![1000.0; n];
        let value = vec![500.0; n];
        let grid = GridShape {
            count: [nx as u32, ny as u32, nz as u32],
            size: [10.0, 10.0, 10.0],
            index: None,
        };
        let settings = PhaseSettings {
            min_mining_width_m: 20.0,
            min_pushback_width_m: 20.0,
            num_phases: Some(2),
            phase_tonnes_bounds: (0.2, 2.0),
            split_components: false,
            bench_lag: 0,
            exact_width_mip: true,
        };
        let source = PhaseSource::Stochastic {
            y_lp: &y_lp,
            num_periods: tt,
            lp_upper_bound: 10_000.0,
            objective: 9_000.0,
            value: &value,
            seed: 42,
        };
        let design =
            generate_schedule_phases(&source, arcs, Some(tonnes), &grid, &settings).unwrap();
        assert_eq!(design.width_mip_optimal, Some(true));
        assert_eq!(design.num_phases, 2);
        assert!(design.phase_id.iter().all(|&p| p == 0 || p == 1));
    }
}
