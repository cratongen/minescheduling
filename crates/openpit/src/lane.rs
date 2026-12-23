//! Lane's cut-off grade policy over an ordered reserve: an exact backward dynamic program,
//! Lane's limiting and balancing cut-offs, and Lane's iterative fixed point.
//!
//! The reserve is cut into equal rock steps mined in order. Inside a step only the set of
//! parcels sent to the mill matters, and that set changes only at parcel grades, so the
//! candidate decisions of a step are "mill every parcel of grade at least v" for each distinct
//! grade v, plus "mill nothing". The dynamic program over these candidates is exact over every
//! cut-off policy, continuous or not.

use minescheduling_core::error::{check_nonneg, check_pos, invalid};
use minescheduling_core::{Result, impl_json};
use serde::{Deserialize, Serialize};

/// Prices, costs, capacities, and discounting of Lane's model.
///
/// Grades are metal units per tonne, prices are per metal unit, and capacities are per year.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LaneConfig {
    pub price: f64,
    pub selling_cost: f64,
    pub milling_cost_per_t: f64,
    pub mining_cost_per_t: f64,
    pub fixed_cost_per_year: f64,
    pub recovery: f64,
    pub mining_capacity_tpy: f64,
    #[serde(with = "crate::nonfinite")]
    pub milling_capacity_tpy: f64,
    #[serde(with = "crate::nonfinite")]
    pub refining_capacity_py: f64,
    pub discount_rate: f64,
}

impl LaneConfig {
    pub fn validate(&self) -> Result<()> {
        for (what, v) in [
            ("price", self.price),
            ("selling_cost", self.selling_cost),
            ("milling_cost_per_t", self.milling_cost_per_t),
            ("mining_cost_per_t", self.mining_cost_per_t),
            ("fixed_cost_per_year", self.fixed_cost_per_year),
            ("discount_rate", self.discount_rate),
        ] {
            check_nonneg(v, what)?;
        }
        if !(self.price > self.selling_cost) {
            return Err(invalid(format!(
                "price {} must exceed selling_cost {}",
                self.price, self.selling_cost
            )));
        }
        if !(self.recovery > 0.0 && self.recovery <= 1.0) {
            return Err(invalid(format!(
                "recovery must be in (0, 1]; got {}",
                self.recovery
            )));
        }
        check_pos(self.mining_capacity_tpy, "mining_capacity_tpy")?;
        for (what, v) in [
            ("milling_capacity_tpy", self.milling_capacity_tpy),
            ("refining_capacity_py", self.refining_capacity_py),
        ] {
            if !(v > 0.0) {
                return Err(invalid(format!(
                    "{what} must be > 0 (inf for no limit); got {v}"
                )));
            }
        }
        Ok(())
    }

    fn net_price(&self) -> f64 {
        self.price - self.selling_cost
    }
}

/// One reserve step template: its rock tonnes and, for candidate `c`, the ore tonnes,
/// contained metal, precomputed step duration `tau`, discount factor `df`, discounted cash `a`,
/// invariant balancing cutoffs `(gmh, ghk, gmk)`, and optional upper-envelope hull for `O(log C)`
/// Bellman queries. Candidate 0 mills nothing.
#[derive(Clone, Debug)]
struct HullLine {
    c: usize,
    m: f64,
    a: f64,
    x_start: f64,
}

#[derive(Clone, Debug)]
struct Step {
    rock: f64,
    threshold: Vec<f64>,
    ore: Vec<f64>,
    metal: Vec<f64>,
    tau: Vec<f64>,
    df: Vec<f64>,
    a: Vec<f64>,
    gmh: f64,
    ghk: f64,
    gmk: f64,
    hull: Vec<HullLine>,
}

const CHT_THRESHOLD: usize = 64;

#[inline]
fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn best_candidate_avx2_fma(df: &[f64], a: &[f64], x: f64) -> (usize, f64) {
    use std::arch::x86_64::{
        _CMP_GT_OQ, _mm256_add_pd, _mm256_blendv_pd, _mm256_cmp_pd, _mm256_fmadd_pd,
        _mm256_loadu_pd, _mm256_set1_pd, _mm256_setr_pd, _mm256_storeu_pd,
    };
    let n = df.len();
    unsafe {
        let vx = _mm256_set1_pd(x);
        let mut vbest = _mm256_set1_pd(f64::NEG_INFINITY);
        let mut vbest_idx = _mm256_set1_pd(0.0);
        let mut vidx = _mm256_setr_pd(0.0, 1.0, 2.0, 3.0);
        let vstep = _mm256_set1_pd(4.0);
        let mut i = 0usize;
        while i + 4 <= n {
            let vdf = _mm256_loadu_pd(df.as_ptr().add(i));
            let va = _mm256_loadu_pd(a.as_ptr().add(i));
            let val = _mm256_fmadd_pd(vx, vdf, va);
            let gt = _mm256_cmp_pd(val, vbest, _CMP_GT_OQ);
            vbest = _mm256_blendv_pd(vbest, val, gt);
            vbest_idx = _mm256_blendv_pd(vbest_idx, vidx, gt);
            vidx = _mm256_add_pd(vidx, vstep);
            i += 4;
        }
        let mut vals = [0.0f64; 4];
        let mut idxs = [0.0f64; 4];
        _mm256_storeu_pd(vals.as_mut_ptr(), vbest);
        _mm256_storeu_pd(idxs.as_mut_ptr(), vbest_idx);
        let mut best_c = 0usize;
        let mut best_v = f64::NEG_INFINITY;
        for lane in 0..4 {
            let v = vals[lane];
            let c = idxs[lane] as usize;
            if v > best_v || (v == best_v && c < best_c) {
                best_v = v;
                best_c = c;
            }
        }
        while i < n {
            let v = x.mul_add(*df.get_unchecked(i), *a.get_unchecked(i));
            if v > best_v {
                best_v = v;
                best_c = i;
            }
            i += 1;
        }
        (best_c, best_v)
    }
}

#[inline]
fn median3(mut a: f64, mut b: f64, mut c: f64) -> f64 {
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    if b > c {
        std::mem::swap(&mut b, &mut c);
    }
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    b
}

impl Step {
    fn from_curves(
        rock: f64,
        threshold: Vec<f64>,
        ore: Vec<f64>,
        metal: Vec<f64>,
        cfg: &LaneConfig,
    ) -> Self {
        let len = threshold.len();
        let inv_m = 1.0 / cfg.mining_capacity_tpy;
        let inv_h = 1.0 / cfg.milling_capacity_tpy;
        let inv_k = 1.0 / cfg.refining_capacity_py;
        let ln_disc = -cfg.discount_rate.ln_1p();
        let net_price = cfg.net_price();
        let rec = cfg.recovery;
        let mill_cost = cfg.milling_cost_per_t;
        let mine_base = cfg.mining_cost_per_t * rock;
        let fixed = cfg.fixed_cost_per_year;
        let base_tau = rock * inv_m;

        let mut tau = Vec::with_capacity(len);
        let mut df = Vec::with_capacity(len);
        let mut a = Vec::with_capacity(len);
        for c in 0..len {
            let o = ore[c];
            let recovered = rec * metal[c];
            let t = base_tau.max(o * inv_h).max(recovered * inv_k);
            let cash = net_price * recovered - mill_cost * o - mine_base - fixed * t;
            let d = (t * ln_disc).exp();
            tau.push(t);
            df.push(d);
            a.push(cash * d);
        }

        // Precompute invariant balancing cutoffs via O(log C) binary search.
        // Out-of-range below all parcels (even milling all rock cannot saturate the
        // tighter stage) clamps to 0.0; out-of-range above all parcels is +inf.
        let pp_mh = ore.partition_point(|&o| o * inv_h <= base_tau);
        let gmh = if pp_mh == len {
            0.0
        } else if pp_mh > 0 {
            threshold[pp_mh - 1]
        } else {
            f64::INFINITY
        };
        let pp_mk = metal.partition_point(|&m| rec * m * inv_k <= base_tau);
        let gmk = if pp_mk == len {
            0.0
        } else if pp_mk > 0 {
            threshold[pp_mk - 1]
        } else {
            f64::INFINITY
        };
        let (mut lo, mut hi) = (1usize, len);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if rec * metal[mid] * inv_k >= ore[mid] * inv_h {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let ghk = if lo == len {
            0.0
        } else if lo > 1 {
            threshold[lo - 1]
        } else {
            f64::INFINITY
        };

        // Upper-envelope convex hull for O(log C) Bellman DP when C > CHT_THRESHOLD.
        // Slopes df[c] are monotonically non-increasing in c, so reverse iteration visits
        // slopes in non-decreasing order; smaller c wins ties on equal slope or intersection.
        let mut hull: Vec<HullLine> = Vec::new();
        if len > CHT_THRESHOLD {
            hull.reserve(len.min(256));
            for c in (0..len).rev() {
                let m = df[c];
                let ic = a[c];
                let mut dominated = false;
                while let Some(last) = hull.last() {
                    if last.m == m {
                        if ic >= last.a {
                            hull.pop();
                        } else {
                            dominated = true;
                            break;
                        }
                    } else {
                        break;
                    }
                }
                if dominated {
                    continue;
                }
                while hull.len() >= 2 {
                    let l2 = &hull[hull.len() - 1];
                    let x23 = (l2.a - ic) / (m - l2.m);
                    if x23 <= l2.x_start {
                        hull.pop();
                    } else {
                        break;
                    }
                }
                let x_start = match hull.last() {
                    None => f64::NEG_INFINITY,
                    Some(prev) => (prev.a - ic) / (m - prev.m),
                };
                hull.push(HullLine {
                    c,
                    m,
                    a: ic,
                    x_start,
                });
            }
        }

        Step {
            rock,
            threshold,
            ore,
            metal,
            tau,
            df,
            a,
            gmh,
            ghk,
            gmk,
            hull,
        }
    }

    /// Candidate that mills every parcel of grade at least `g`.
    #[inline]
    fn candidate_for(&self, g: f64) -> usize {
        self.threshold[1..].partition_point(|&v| v >= g)
    }

    /// Best candidate `(c, value)` maximizing `next * df[c] + a[c]`, breaking ties to smallest `c`.
    #[inline]
    fn best_candidate(&self, next: f64, use_avx2_fma: bool) -> (usize, f64) {
        if !self.hull.is_empty() {
            let h = &self.hull;
            let idx = h.partition_point(|l| l.x_start <= next).saturating_sub(1);
            let lo = idx.saturating_sub(1);
            let hi = (idx + 2).min(h.len());
            let mut best_c = usize::MAX;
            let mut best_v = f64::NEG_INFINITY;
            for line in &h[lo..hi] {
                let v = next.mul_add(line.m, line.a);
                if v > best_v || (v == best_v && line.c < best_c) {
                    best_v = v;
                    best_c = line.c;
                }
            }
            return (best_c, best_v);
        }
        #[cfg(target_arch = "x86_64")]
        if use_avx2_fma && self.df.len() >= 4 {
            // SAFETY: AVX2+FMA checked at runtime by caller via `has_avx2_fma()`.
            return unsafe { best_candidate_avx2_fma(&self.df, &self.a, next) };
        }
        let _ = use_avx2_fma;
        let mut best_c = 0usize;
        let mut best_v = f64::NEG_INFINITY;
        for c in 0..self.df.len() {
            let val = next.mul_add(self.df[c], self.a[c]);
            if val > best_v {
                best_v = val;
                best_c = c;
            }
        }
        (best_c, best_v)
    }
}

/// Evaluates `v[0..=G]` in place for a fixed candidate per step, closing at non-positive value.
fn evaluate_into(templates: &[Step], step_template: &[usize], choice: &[usize], v: &mut [f64]) {
    let g = step_template.len();
    v[g] = 0.0;
    for k in (0..g).rev() {
        let tpl = &templates[step_template[k]];
        let c = choice[k];
        v[k] = v[k + 1].mul_add(tpl.df[c], tpl.a[c]).max(0.0);
    }
}

/// Limiting cut-offs `(gm, gh, gk)`, balancing cut-offs `(gmh, ghk, gmk)`, and Lane's optimum
/// for a step whose remaining value is `value`.
#[inline]
fn lane_cutoffs(cfg: &LaneConfig, step: &Step, value: f64) -> ([f64; 6], f64) {
    let (s, y, c) = (cfg.net_price(), cfg.recovery, cfg.milling_cost_per_t);
    let (h_cap, k_cap) = (cfg.milling_capacity_tpy, cfg.refining_capacity_py);
    let time_cost = cfg.fixed_cost_per_year + cfg.discount_rate * value;
    let gm = c / (y * s);
    let gh = (c + time_cost / h_cap) / (y * s);
    // Refining cannot cover the time cost at any grade when s <= T / K.
    let gk = if s > time_cost / k_cap {
        c / (y * (s - time_cost / k_cap))
    } else {
        f64::INFINITY
    };
    let (gmh, ghk, gmk) = (step.gmh, step.ghk, step.gmk);
    // Hustrulid, Kuchta & Martin (3rd ed., Vol. 1, Eq. 6.26a-c):
    // tau_h/tau_m and tau_k/tau_m decrease in g, so G_mh and G_mk clamp to [gm, gh] / [gm, gk].
    // tau_k/tau_h increases in g, so G_hk = gk when ghk <= gk, gh when ghk >= gh, else ghk.
    let g_mh = median3(gm, gh, gmh);
    let g_hk = if ghk <= gk {
        gk
    } else if ghk >= gh {
        gh
    } else {
        ghk
    };
    let g_mk = median3(gm, gk, gmk);
    ([gm, gh, gk, gmh, ghk, gmk], median3(g_mh, g_hk, g_mk))
}

/// Exact backward DP, Lane's fixed point, and the breakeven policy, step by step.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LaneCutoffSchedule {
    pub config: LaneConfig,
    /// Rock tonnes left at the start of each step.
    #[serde(with = "crate::nonfinite")]
    pub remaining_reserve_tonnes: Vec<f64>,
    #[serde(with = "crate::nonfinite")]
    pub step_tonnes: Vec<f64>,
    /// Lowest grade milled in each step under the DP policy: +inf mills nothing, NaN closed.
    #[serde(with = "crate::nonfinite")]
    pub cutoff_dp: Vec<f64>,
    #[serde(with = "crate::nonfinite")]
    pub ore_tonnes_dp: Vec<f64>,
    #[serde(with = "crate::nonfinite")]
    pub recovered_metal_dp: Vec<f64>,
    /// Years from the start of mining to the start of each step, NaN once closed.
    #[serde(with = "crate::nonfinite")]
    pub start_year_dp: Vec<f64>,
    #[serde(with = "crate::nonfinite")]
    pub remaining_npv_dp: Vec<f64>,
    /// Lane's cut-off `median(G_mh, G_hk, G_mk)` at the fixed point, using Hustrulid Eq. 6.26a-c.
    #[serde(with = "crate::nonfinite")]
    pub cutoff_lane: Vec<f64>,
    #[serde(with = "crate::nonfinite")]
    pub remaining_npv_lane: Vec<f64>,
    /// Limiting and balancing cut-offs under the DP value, in the order gm, gh, gk, gmh, ghk, gmk.
    #[serde(with = "crate::nonfinite")]
    pub limiting: [Vec<f64>; 6],
    #[serde(with = "crate::nonfinite")]
    pub npv_dp: f64,
    #[serde(with = "crate::nonfinite")]
    pub npv_lane_fixed_point: f64,
    /// Value of Lane's cut-offs computed once from the breakeven policy's value.
    #[serde(with = "crate::nonfinite")]
    pub npv_lane_one_pass: f64,
    #[serde(with = "crate::nonfinite")]
    pub npv_breakeven: f64,
    #[serde(with = "crate::nonfinite")]
    pub mine_life_years_dp: f64,
    pub lane_iterations: usize,
    pub lane_converged: bool,
}

impl_json!(LaneCutoffSchedule, "lane schedule", |s| s.config.validate());

/// Pre-sorted grade-tonnage curve of one positive-tonne stage: `(grade, tonnes)` in strictly
/// descending grade order.
struct StageCurve {
    total_rock: f64,
    start: f64,
    end: f64,
    /// `(grade, tonnes)` with strictly decreasing grades and positive tonnes.
    items: Vec<(f64, f64)>,
}

fn step_from_single_stage(stage: &StageCurve, rock: f64, cfg: &LaneConfig) -> Step {
    let share = rock / stage.total_rock;
    let m = stage.items.len();
    let mut threshold = Vec::with_capacity(m + 1);
    let mut ore = Vec::with_capacity(m + 1);
    let mut metal = Vec::with_capacity(m + 1);
    threshold.push(f64::INFINITY);
    ore.push(0.0);
    metal.push(0.0);
    let (mut o, mut mt) = (0.0, 0.0);
    for &(g, t) in &stage.items {
        let ts = t * share;
        o += ts;
        mt += ts * g;
        threshold.push(g);
        ore.push(o);
        metal.push(mt);
    }
    Step::from_curves(rock, threshold, ore, metal, cfg)
}

fn step_from_sorted_parts(rock: f64, parts: &[(f64, f64)], cfg: &LaneConfig) -> Step {
    let mut threshold = Vec::with_capacity(parts.len() + 1);
    let mut ore = Vec::with_capacity(parts.len() + 1);
    let mut metal = Vec::with_capacity(parts.len() + 1);
    threshold.push(f64::INFINITY);
    ore.push(0.0);
    metal.push(0.0);
    for &(g, t) in parts {
        let (o, mt) = (*ore.last().unwrap() + t, *metal.last().unwrap() + t * g);
        if *threshold.last().unwrap() == g {
            *ore.last_mut().unwrap() = o;
            *metal.last_mut().unwrap() = mt;
        } else {
            threshold.push(g);
            ore.push(o);
            metal.push(mt);
        }
    }
    Step::from_curves(rock, threshold, ore, metal, cfg)
}

/// Splits the stages, mined in order, into `num_steps` equal rock steps. Returns the unique
/// `Step` templates and `step_template[k]` for each step `k in 0..num_steps`.
fn build_steps(
    tonnes: &[f64],
    grades: &[f64],
    parcels: usize,
    num_steps: usize,
    cfg: &LaneConfig,
) -> Result<(Vec<Step>, Vec<usize>)> {
    if parcels == 0 || tonnes.len() != grades.len() || !tonnes.len().is_multiple_of(parcels) {
        return Err(invalid(format!(
            "increment_tonnes and increment_grades need equal (stages, parcels) shapes; got {} and {} values for {parcels} parcels",
            tonnes.len(),
            grades.len()
        )));
    }
    if num_steps == 0 {
        return Err(invalid("num_reserve_steps must be at least 1"));
    }
    for (i, (&t, &g)) in tonnes.iter().zip(grades).enumerate() {
        if !(t.is_finite() && t >= 0.0) {
            check_nonneg(t, &format!("increment_tonnes[{i}]"))?;
        }
        if t > 0.0 && !(g.is_finite() && g >= 0.0) {
            check_nonneg(g, &format!("increment_grades[{i}]"))?;
        }
    }

    let mut stages: Vec<StageCurve> = Vec::new();
    let mut acc = 0.0;
    let mut scratch: Vec<(f64, f64)> = Vec::with_capacity(parcels);
    for (t_chunk, g_chunk) in tonnes
        .chunks_exact(parcels)
        .zip(grades.chunks_exact(parcels))
    {
        let total_rock: f64 = t_chunk.iter().sum();
        if !(total_rock > 0.0) {
            continue;
        }
        scratch.clear();
        for (&t, &g) in t_chunk.iter().zip(g_chunk) {
            if t > 0.0 {
                scratch.push((g, t));
            }
        }
        scratch.sort_unstable_by(|x, y| y.0.total_cmp(&x.0));
        let mut items: Vec<(f64, f64)> = Vec::with_capacity(scratch.len());
        for &(g, t) in &scratch {
            if let Some(last) = items.last_mut()
                && last.0 == g
            {
                last.1 += t;
            } else {
                items.push((g, t));
            }
        }
        let start = acc;
        acc += total_rock;
        stages.push(StageCurve {
            total_rock,
            start,
            end: acc,
            items,
        });
    }
    let total = acc;
    if !(total > 0.0) {
        return Err(invalid("the reserve has no tonnes"));
    }
    if let Some(last) = stages.last_mut() {
        last.end = total;
    }

    let width = total / num_steps as f64;
    let n_stages = stages.len();
    let mut templates: Vec<Step> = Vec::with_capacity(n_stages * 2 + 1);
    let mut interior_tpl: Vec<Option<usize>> = vec![None; n_stages];
    let mut step_template: Vec<usize> = Vec::with_capacity(num_steps);
    let mut merge_buf: Vec<(f64, f64)> = Vec::new();
    let mut si = 0usize;

    for k in 0..num_steps {
        let a = k as f64 * width;
        let b = if k + 1 == num_steps {
            total
        } else {
            (k + 1) as f64 * width
        };
        while si + 1 < n_stages && stages[si].end <= a {
            si += 1;
        }
        // Fast path: step lies entirely inside stage `si`.
        if stages[si].start <= a && b <= stages[si].end {
            if k + 1 < num_steps {
                let tid = match interior_tpl[si] {
                    Some(id) => id,
                    None => {
                        let id = templates.len();
                        templates.push(step_from_single_stage(&stages[si], width, cfg));
                        interior_tpl[si] = Some(id);
                        id
                    }
                };
                step_template.push(tid);
            } else {
                let rock = b - a;
                if let Some(id) = interior_tpl[si]
                    && templates[id].rock == rock
                {
                    step_template.push(id);
                } else {
                    let id = templates.len();
                    templates.push(step_from_single_stage(&stages[si], rock, cfg));
                    step_template.push(id);
                }
            }
            continue;
        }

        // Boundary step overlapping 2+ stages: merge their pre-sorted curves.
        let mut sj = si;
        let mut rock = 0.0;
        let mut overlaps: Vec<(usize, f64)> = Vec::with_capacity(4);
        while sj < n_stages && stages[sj].start < b {
            let ov = stages[sj].end.min(b) - stages[sj].start.max(a);
            if ov > 0.0 {
                rock += ov;
                overlaps.push((sj, ov / stages[sj].total_rock));
            }
            sj += 1;
        }
        merge_buf.clear();
        if overlaps.len() == 1 {
            let (s_idx, _) = overlaps[0];
            let id = templates.len();
            templates.push(step_from_single_stage(&stages[s_idx], rock, cfg));
            step_template.push(id);
            continue;
        } else if overlaps.len() == 2 {
            let ((s0, sh0), (s1, sh1)) = (overlaps[0], overlaps[1]);
            let (a0, a1) = (&stages[s0].items, &stages[s1].items);
            let (mut i0, mut i1) = (0usize, 0usize);
            while i0 < a0.len() && i1 < a1.len() {
                if a0[i0].0 >= a1[i1].0 {
                    merge_buf.push((a0[i0].0, a0[i0].1 * sh0));
                    i0 += 1;
                } else {
                    merge_buf.push((a1[i1].0, a1[i1].1 * sh1));
                    i1 += 1;
                }
            }
            while i0 < a0.len() {
                merge_buf.push((a0[i0].0, a0[i0].1 * sh0));
                i0 += 1;
            }
            while i1 < a1.len() {
                merge_buf.push((a1[i1].0, a1[i1].1 * sh1));
                i1 += 1;
            }
        } else {
            for &(s_idx, share) in &overlaps {
                for &(g, t) in &stages[s_idx].items {
                    merge_buf.push((g, t * share));
                }
            }
            merge_buf.sort_unstable_by(|x, y| y.0.total_cmp(&x.0));
        }
        let id = templates.len();
        templates.push(step_from_sorted_parts(rock, &merge_buf, cfg));
        step_template.push(id);
    }
    Ok((templates, step_template))
}

/// Optimizes the cut-off policy of an ordered reserve.
pub fn optimize_lane_cutoffs(
    tonnes: &[f64],
    grades: &[f64],
    parcels: usize,
    cfg: &LaneConfig,
    num_steps: usize,
) -> Result<LaneCutoffSchedule> {
    cfg.validate()?;
    let (templates, step_template) = build_steps(tonnes, grades, parcels, num_steps, cfg)?;
    let g = step_template.len();
    let use_avx2_fma = has_avx2_fma();

    // Backward DP: V(k) = max(0, max_c [cash(k, c) + V(k + 1)] (1 + d)^-tau(k, c)).
    let mut v = vec![0.0; g + 1];
    let mut choice = vec![0usize; g];
    let mut open = vec![false; g];
    for k in (0..g).rev() {
        let tpl = &templates[step_template[k]];
        let (best_c, best_v) = tpl.best_candidate(v[k + 1], use_avx2_fma);
        choice[k] = best_c;
        open[k] = best_v > 0.0;
        v[k] = best_v.max(0.0);
    }

    let mut cutoff_dp = vec![f64::NAN; g];
    let mut ore_dp = vec![0.0; g];
    let mut metal_dp = vec![0.0; g];
    let mut start = vec![f64::NAN; g];
    let mut year = 0.0;
    for k in 0..g {
        if !open[k] {
            break;
        }
        let tpl = &templates[step_template[k]];
        let c = choice[k];
        start[k] = year;
        cutoff_dp[k] = tpl.threshold[c];
        ore_dp[k] = tpl.ore[c];
        metal_dp[k] = cfg.recovery * tpl.metal[c];
        year += tpl.tau[c];
    }
    let mut limiting: [Vec<f64>; 6] = std::array::from_fn(|_| Vec::with_capacity(g));
    for k in 0..g {
        let (lim, _) = lane_cutoffs(cfg, &templates[step_template[k]], v[k]);
        for (col, x) in limiting.iter_mut().zip(lim) {
            col.push(x);
        }
    }

    let breakeven = cfg.milling_cost_per_t / (cfg.recovery * cfg.net_price());
    let be_by_tpl: Vec<usize> = templates
        .iter()
        .map(|tpl| tpl.candidate_for(breakeven))
        .collect();
    let mut lane_choice: Vec<usize> = step_template.iter().map(|&tid| be_by_tpl[tid]).collect();
    let mut v_be = vec![0.0; g + 1];
    evaluate_into(&templates, &step_template, &lane_choice, &mut v_be);

    // Lane's fixed point: cut-offs from the current value, then the value of those cut-offs.
    let mut v_lane = v_be.clone();
    let mut next = vec![0usize; g];
    let mut cutoff_lane = vec![f64::NAN; g];
    let (mut iterations, mut converged) = (0, false);
    let mut npv_one_pass = f64::NAN;
    for _ in 0..100 {
        iterations += 1;
        let mut same = true;
        for k in 0..g {
            let tpl = &templates[step_template[k]];
            let (_, opt) = lane_cutoffs(cfg, tpl, v_lane[k]);
            cutoff_lane[k] = opt;
            let c = tpl.candidate_for(opt);
            next[k] = c;
            if c != lane_choice[k] {
                same = false;
            }
        }
        std::mem::swap(&mut lane_choice, &mut next);
        evaluate_into(&templates, &step_template, &lane_choice, &mut v_lane);
        if iterations == 1 {
            npv_one_pass = v_lane[0];
        }
        if same {
            converged = true;
            break;
        }
    }

    let mut remaining = Vec::with_capacity(g);
    let mut step_tonnes = Vec::with_capacity(g);
    let mut left: f64 = step_template.iter().map(|&tid| templates[tid].rock).sum();
    for &tid in &step_template {
        let r = templates[tid].rock;
        remaining.push(left);
        step_tonnes.push(r);
        left -= r;
    }
    Ok(LaneCutoffSchedule {
        config: cfg.clone(),
        remaining_reserve_tonnes: remaining,
        step_tonnes,
        cutoff_dp,
        ore_tonnes_dp: ore_dp,
        recovered_metal_dp: metal_dp,
        start_year_dp: start,
        remaining_npv_dp: v[..g].to_vec(),
        cutoff_lane,
        remaining_npv_lane: v_lane[..g].to_vec(),
        limiting,
        npv_dp: v[0],
        npv_lane_fixed_point: v_lane[0],
        npv_lane_one_pass: npv_one_pass,
        npv_breakeven: v_be[0],
        mine_life_years_dp: year,
        lane_iterations: iterations,
        lane_converged: converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> LaneConfig {
        LaneConfig {
            price: 10.0,
            selling_cost: 1.0,
            milling_cost_per_t: 4.0,
            mining_cost_per_t: 1.0,
            fixed_cost_per_year: 50.0,
            recovery: 0.9,
            mining_capacity_tpy: 100.0,
            milling_capacity_tpy: 50.0,
            refining_capacity_py: f64::INFINITY,
            discount_rate: 0.1,
        }
    }

    #[test]
    fn dp_matches_enumeration_of_every_threshold_policy() {
        let tonnes = [30.0, 30.0, 40.0, 20.0, 50.0, 30.0];
        let grades = [0.2, 0.6, 1.5, 0.1, 0.9, 2.0];
        let c = cfg();
        let res = optimize_lane_cutoffs(&tonnes, &grades, 3, &c, 2).unwrap();
        let (templates, step_template) = build_steps(&tonnes, &grades, 3, 2, &c).unwrap();
        let mut best: f64 = 0.0;
        let mut v = vec![0.0; 3];
        for a in 0..templates[step_template[0]].threshold.len() {
            for b in 0..templates[step_template[1]].threshold.len() {
                evaluate_into(&templates, &step_template, &[a, b], &mut v);
                best = best.max(v[0]);
            }
        }
        assert!((res.npv_dp - best).abs() <= 1e-12 * best.max(1.0));
        assert!(res.npv_dp >= res.npv_lane_fixed_point - 1e-9);
        assert!(res.npv_dp >= res.npv_breakeven - 1e-9);
    }

    #[test]
    fn cht_matches_linear_scan_on_large_candidate_sets() {
        let mut state = 0x55aa_1234_9876_fedcu64;
        let mut unit = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for discount_rate in [0.0, 0.05, 0.15] {
            let c = LaneConfig {
                discount_rate,
                refining_capacity_py: if discount_rate == 0.05 {
                    35.0
                } else {
                    f64::INFINITY
                },
                ..cfg()
            };
            let parcels = 250;
            let tonnes: Vec<f64> = (0..parcels).map(|_| 1.0 + 10.0 * unit()).collect();
            let grades: Vec<f64> = (0..parcels).map(|_| 3.0 * unit()).collect();
            let (templates, _) = build_steps(&tonnes, &grades, parcels, 10, &c).unwrap();
            let tpl = &templates[0];
            assert!(!tpl.hull.is_empty());
            for q in 0..200 {
                let next = (q as f64).powi(2) * 0.5;
                let (got_c, got_v) = tpl.best_candidate(next, false);
                let mut want_c = 0usize;
                let mut want_v = f64::NEG_INFINITY;
                for idx in 0..tpl.df.len() {
                    let val = next.mul_add(tpl.df[idx], tpl.a[idx]);
                    if val > want_v {
                        want_v = val;
                        want_c = idx;
                    }
                }
                assert!(
                    (got_v - want_v).abs() <= 1e-12 * want_v.abs().max(1.0),
                    "discount={discount_rate} next={next}: got=({got_c}, {got_v}) vs want=({want_c}, {want_v})"
                );
            }
        }
    }

    #[test]
    fn refinery_bottleneck_follows_hustrulid_eq_6_26b() {
        // 8 stages x 5 parcels of 20 t at grades [0.25, 0.50, 0.90, 1.40, 2.00].
        let stages = 8;
        let grades_one = [0.25, 0.50, 0.90, 1.40, 2.00];
        let tonnes: Vec<f64> = vec![20.0; stages * grades_one.len()];
        let grades: Vec<f64> = (0..stages).flat_map(|_| grades_one).collect();
        for mill_cap in [f64::INFINITY, 90.0, 120.0] {
            let c = LaneConfig {
                price: 10.0,
                selling_cost: 1.0,
                milling_cost_per_t: 2.0,
                mining_cost_per_t: 0.5,
                fixed_cost_per_year: 20.0,
                recovery: 1.0,
                mining_capacity_tpy: 100.0,
                milling_capacity_tpy: mill_cap,
                refining_capacity_py: 30.0,
                discount_rate: 0.10,
            };
            let res =
                optimize_lane_cutoffs(&tonnes, &grades, grades_one.len(), &c, stages).unwrap();
            assert!(
                res.npv_lane_fixed_point > res.npv_breakeven + 80.0,
                "mill_cap={mill_cap}: lane={} breakeven={}",
                res.npv_lane_fixed_point,
                res.npv_breakeven
            );
            assert!(
                res.npv_lane_fixed_point <= res.npv_dp + 1e-9,
                "mill_cap={mill_cap}: lane={} dp={}",
                res.npv_lane_fixed_point,
                res.npv_dp
            );
            assert!(
                res.cutoff_lane[0] > 0.55,
                "mill_cap={mill_cap}: expected refinery-driven cutoff_lane[0] > 0.55, got {}",
                res.cutoff_lane[0]
            );
            assert_eq!(
                res.limiting[4][0], 0.0,
                "mill_cap={mill_cap}: ghk should clamp to 0.0"
            );
        }

        // Both mill and refinery unconstrained: no NaN, cut-off collapses to breakeven gm.
        let both_inf = LaneConfig {
            milling_capacity_tpy: f64::INFINITY,
            refining_capacity_py: f64::INFINITY,
            ..cfg()
        };
        let res_inf =
            optimize_lane_cutoffs(&tonnes, &grades, grades_one.len(), &both_inf, stages).unwrap();
        assert!(res_inf.cutoff_lane.iter().all(|v| v.is_finite()));
        assert!((res_inf.cutoff_lane[0] - res_inf.limiting[0][0]).abs() <= 1e-12);
    }
}
