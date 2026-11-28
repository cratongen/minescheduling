//! Lane's cut-off grade policy over an ordered reserve: an exact backward dynamic program,
//! Lane's limiting and balancing cut-offs, and Lane's iterative fixed point.
//!
//! The reserve is cut into equal rock steps mined in order. Inside a step only the set of
//! parcels sent to the mill matters, and that set changes only at parcel grades, so the
//! candidate decisions of a step are "mill every parcel of grade at least v" for each distinct
//! grade v, plus "mill nothing". The dynamic program over these candidates is exact over every
//! cut-off policy, continuous or not.

use minescheduling_core::{Result, SchedulingError};
use serde::{Deserialize, Serialize};

fn bad(message: String) -> SchedulingError {
    SchedulingError::InvalidInput(message)
}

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
            if !(v.is_finite() && v >= 0.0) {
                return Err(bad(format!("{what} must be finite and >= 0; got {v}")));
            }
        }
        if !(self.price > self.selling_cost) {
            return Err(bad(format!(
                "price {} must exceed selling_cost {}",
                self.price, self.selling_cost
            )));
        }
        if !(self.recovery > 0.0 && self.recovery <= 1.0) {
            return Err(bad(format!(
                "recovery must be in (0, 1]; got {}",
                self.recovery
            )));
        }
        if !(self.mining_capacity_tpy.is_finite() && self.mining_capacity_tpy > 0.0) {
            return Err(bad(format!(
                "mining_capacity_tpy must be finite and > 0; got {}",
                self.mining_capacity_tpy
            )));
        }
        for (what, v) in [
            ("milling_capacity_tpy", self.milling_capacity_tpy),
            ("refining_capacity_py", self.refining_capacity_py),
        ] {
            if !(v > 0.0) {
                return Err(bad(format!(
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

/// One reserve step: its rock tonnes and, for candidate c, the ore tonnes and contained metal
/// of milling every parcel with grade at least `threshold[c]`. Candidate 0 mills nothing.
#[derive(Clone, Debug)]
struct Step {
    rock: f64,
    threshold: Vec<f64>,
    ore: Vec<f64>,
    metal: Vec<f64>,
}

impl Step {
    /// Candidate that mills every parcel of grade at least `g`.
    fn candidate_for(&self, g: f64) -> usize {
        self.threshold[1..].iter().take_while(|&&v| v >= g).count()
    }
}

/// Outcome of one step under a candidate: years taken and value at the step's start.
fn step_value(cfg: &LaneConfig, step: &Step, c: usize, next: f64) -> (f64, f64) {
    let (rock, ore, metal) = (step.rock, step.ore[c], step.metal[c]);
    let recovered = cfg.recovery * metal;
    let mut rate = cfg.mining_capacity_tpy;
    if ore > 0.0 {
        rate = rate.min(cfg.milling_capacity_tpy * rock / ore);
    }
    if recovered > 0.0 {
        rate = rate.min(cfg.refining_capacity_py * rock / recovered);
    }
    let tau = rock / rate;
    let cash = cfg.net_price() * recovered
        - cfg.milling_cost_per_t * ore
        - cfg.mining_cost_per_t * rock
        - cfg.fixed_cost_per_year * tau;
    let df = (-tau * cfg.discount_rate.ln_1p()).exp();
    (tau, (cash + next) * df)
}

/// Value at the start of every step (index `G` is 0) of a fixed candidate per step, with the
/// mine closing at the first step whose continuation value is not positive.
fn evaluate(cfg: &LaneConfig, steps: &[Step], choice: &[usize]) -> Vec<f64> {
    let mut v = vec![0.0; steps.len() + 1];
    for k in (0..steps.len()).rev() {
        v[k] = step_value(cfg, &steps[k], choice[k], v[k + 1]).1.max(0.0);
    }
    v
}

/// Limiting cut-offs `(gm, gh, gk)`, balancing cut-offs `(gmh, ghk, gmk)`, and Lane's optimum
/// for a step whose remaining value is `value`.
fn lane_cutoffs(cfg: &LaneConfig, step: &Step, value: f64) -> ([f64; 6], f64) {
    let (s, y, c) = (cfg.net_price(), cfg.recovery, cfg.milling_cost_per_t);
    let (m_cap, h_cap, k_cap) = (
        cfg.mining_capacity_tpy,
        cfg.milling_capacity_tpy,
        cfg.refining_capacity_py,
    );
    let time_cost = cfg.fixed_cost_per_year + cfg.discount_rate * value;
    let gm = c / (y * s);
    let gh = (c + time_cost / h_cap) / (y * s);
    // Refining cannot cover the time cost at any grade when s <= T / K.
    let gk = if s > time_cost / k_cap {
        c / (y * (s - time_cost / k_cap))
    } else {
        f64::INFINITY
    };
    let n = step.threshold.len();
    let rock = step.rock;
    // Ore fraction and recovered metal per rock tonne rise with the candidate index, and the
    // mean ore grade falls, so each balance is the deepest candidate that does not overshoot.
    let deepest = |ok: &dyn Fn(usize) -> bool| -> f64 {
        (0..n)
            .rev()
            .find(|&c| ok(c))
            .map_or(f64::INFINITY, |c| step.threshold[c])
    };
    let gmh = deepest(&|c| step.ore[c] / rock <= h_cap / m_cap);
    let ghk = deepest(&|c| c > 0 && y * step.metal[c] / step.ore[c] * h_cap >= k_cap);
    let gmk = deepest(&|c| y * step.metal[c] / rock <= k_cap / m_cap);
    // The median of (limit, limit, balance) clamps the balance between the limits in either
    // order; gk can fall below gh when refining is loose.
    let median = |a: f64, b: f64, c: f64| {
        let mut v = [a, b, c];
        v.sort_by(f64::total_cmp);
        v[1]
    };
    let opt = median(
        median(gm, gh, gmh),
        median(gh, gk, ghk),
        median(gm, gk, gmk),
    );
    ([gm, gh, gk, gmh, ghk, gmk], opt)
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
    /// Lane's cut-off `median(G_mh, G_hk, G_mk)` at the fixed point, where each `G` is the
    /// median of a balancing cut-off and its two limiting cut-offs.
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

impl LaneCutoffSchedule {
    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string(self).map_err(|e| bad(format!("lane schedule to_json: {e}")))
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let s: Self =
            serde_json::from_str(text).map_err(|e| bad(format!("lane schedule from_json: {e}")))?;
        s.config.validate()?;
        Ok(s)
    }
}

/// Splits the stages, mined in order, into `num_steps` equal rock steps. Row `s` of
/// `tonnes` and `grades` (each `num_stages * parcels` long) is stage `s`'s grade-tonnage curve.
fn build_steps(
    tonnes: &[f64],
    grades: &[f64],
    parcels: usize,
    num_steps: usize,
) -> Result<Vec<Step>> {
    if parcels == 0 || tonnes.len() != grades.len() || !tonnes.len().is_multiple_of(parcels) {
        return Err(bad(format!(
            "increment_tonnes and increment_grades need equal (stages, parcels) shapes; got {} and {} values for {parcels} parcels",
            tonnes.len(),
            grades.len()
        )));
    }
    if num_steps == 0 {
        return Err(bad("num_reserve_steps must be at least 1".into()));
    }
    for (i, (&t, &g)) in tonnes.iter().zip(grades).enumerate() {
        if !(t.is_finite() && t >= 0.0) {
            return Err(bad(format!(
                "increment_tonnes[{i}] must be finite and >= 0; got {t}"
            )));
        }
        if t > 0.0 && !(g.is_finite() && g >= 0.0) {
            return Err(bad(format!(
                "increment_grades[{i}] must be finite and >= 0; got {g}"
            )));
        }
    }
    let stages: Vec<(f64, &[f64], &[f64])> = tonnes
        .chunks_exact(parcels)
        .zip(grades.chunks_exact(parcels))
        .map(|(t, g)| (t.iter().sum::<f64>(), t, g))
        .filter(|s| s.0 > 0.0)
        .collect();
    let total: f64 = stages.iter().map(|s| s.0).sum();
    if !(total > 0.0) {
        return Err(bad("the reserve has no tonnes".into()));
    }
    let width = total / num_steps as f64;
    let mut steps = Vec::with_capacity(num_steps);
    let mut start_of: Vec<f64> = Vec::with_capacity(stages.len());
    let mut acc = 0.0;
    for s in &stages {
        start_of.push(acc);
        acc += s.0;
    }
    for k in 0..num_steps {
        let (a, b) = (
            k as f64 * width,
            if k + 1 == num_steps {
                total
            } else {
                (k + 1) as f64 * width
            },
        );
        let mut parts: Vec<(f64, f64)> = Vec::new();
        let mut rock = 0.0;
        for (si, s) in stages.iter().enumerate() {
            let (sa, sb) = (
                start_of[si],
                if si + 1 == stages.len() {
                    total
                } else {
                    start_of[si + 1]
                },
            );
            let overlap = sb.min(b) - sa.max(a);
            if overlap <= 0.0 {
                continue;
            }
            let share = overlap / s.0;
            rock += overlap;
            for (&t, &g) in s.1.iter().zip(s.2) {
                if t > 0.0 {
                    parts.push((g, t * share));
                }
            }
        }
        parts.sort_by(|x, y| y.0.total_cmp(&x.0));
        let mut threshold = vec![f64::INFINITY];
        let (mut ore, mut metal) = (vec![0.0], vec![0.0]);
        for (g, t) in parts {
            let (o, m) = (*ore.last().unwrap() + t, *metal.last().unwrap() + t * g);
            if *threshold.last().unwrap() == g {
                *ore.last_mut().unwrap() = o;
                *metal.last_mut().unwrap() = m;
            } else {
                threshold.push(g);
                ore.push(o);
                metal.push(m);
            }
        }
        steps.push(Step {
            rock,
            threshold,
            ore,
            metal,
        });
    }
    Ok(steps)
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
    let steps = build_steps(tonnes, grades, parcels, num_steps)?;
    let g = steps.len();

    // Backward DP: V(k) = max(0, max_c [cash(k, c) + V(k + 1)] (1 + d)^-tau(k, c)).
    let mut v = vec![0.0; g + 1];
    let mut choice = vec![0usize; g];
    let mut open = vec![false; g];
    for k in (0..g).rev() {
        let mut best = (0usize, f64::NEG_INFINITY);
        for c in 0..steps[k].threshold.len() {
            let val = step_value(cfg, &steps[k], c, v[k + 1]).1;
            if val > best.1 {
                best = (c, val);
            }
        }
        choice[k] = best.0;
        open[k] = best.1 > 0.0;
        v[k] = best.1.max(0.0);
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
        let c = choice[k];
        start[k] = year;
        cutoff_dp[k] = steps[k].threshold[c];
        ore_dp[k] = steps[k].ore[c];
        metal_dp[k] = cfg.recovery * steps[k].metal[c];
        year += step_value(cfg, &steps[k], c, 0.0).0;
    }
    let mut limiting: [Vec<f64>; 6] = Default::default();
    for k in 0..g {
        let (lim, _) = lane_cutoffs(cfg, &steps[k], v[k]);
        for (col, x) in limiting.iter_mut().zip(lim) {
            col.push(x);
        }
    }

    let breakeven = cfg.milling_cost_per_t / (cfg.recovery * cfg.net_price());
    let be_choice: Vec<usize> = steps.iter().map(|s| s.candidate_for(breakeven)).collect();
    let v_be = evaluate(cfg, &steps, &be_choice);

    // Lane's fixed point: cut-offs from the current value, then the value of those cut-offs.
    let mut v_lane = v_be.clone();
    let mut lane_choice = be_choice;
    let mut cutoff_lane = vec![f64::NAN; g];
    let (mut iterations, mut converged) = (0, false);
    let mut npv_one_pass = f64::NAN;
    for _ in 0..100 {
        iterations += 1;
        let mut next = Vec::with_capacity(g);
        for k in 0..g {
            let (_, opt) = lane_cutoffs(cfg, &steps[k], v_lane[k]);
            cutoff_lane[k] = opt;
            next.push(steps[k].candidate_for(opt));
        }
        let same = next == lane_choice;
        lane_choice = next;
        v_lane = evaluate(cfg, &steps, &lane_choice);
        if iterations == 1 {
            npv_one_pass = v_lane[0];
        }
        if same {
            converged = true;
            break;
        }
    }

    let mut remaining = Vec::with_capacity(g);
    let mut left: f64 = steps.iter().map(|s| s.rock).sum();
    for s in &steps {
        remaining.push(left);
        left -= s.rock;
    }
    Ok(LaneCutoffSchedule {
        config: cfg.clone(),
        remaining_reserve_tonnes: remaining,
        step_tonnes: steps.iter().map(|s| s.rock).collect(),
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
        let res = optimize_lane_cutoffs(&tonnes, &grades, 3, &cfg(), 2).unwrap();
        let steps = build_steps(&tonnes, &grades, 3, 2).unwrap();
        let mut best: f64 = 0.0;
        for a in 0..steps[0].threshold.len() {
            for b in 0..steps[1].threshold.len() {
                best = best.max(evaluate(&cfg(), &steps, &[a, b])[0]);
            }
        }
        assert!((res.npv_dp - best).abs() <= 1e-12 * best.max(1.0));
        assert!(res.npv_dp >= res.npv_lane_fixed_point - 1e-9);
        assert!(res.npv_dp >= res.npv_breakeven - 1e-9);
    }
}
