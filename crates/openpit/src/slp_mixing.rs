//! Successive-LP mixing pass: with the mining periods fixed, refine routing and reclaim under
//! perfect mixing inside each bin, accepting a step only when the exact forward simulation
//! confirms a higher true value and no worse hard-row feasibility.

use minescheduling_core::{Result, SchedulingError};

use crate::routing::{
    Edges, Evaluation, Extraction, Linearization, Model, Plan, build_lp, evaluate, plan_from,
    solve_lp,
};

/// Iteration limit, initial trust radius as a fraction of the largest period feed, and the
/// relative gain below which the pass stops.
#[derive(Clone, Debug, PartialEq)]
pub struct SlpSettings {
    pub max_iters: usize,
    pub initial_trust_radius: f64,
    pub rel_tol: f64,
}

impl Default for SlpSettings {
    fn default() -> Self {
        Self {
            max_iters: 50,
            initial_trust_radius: 0.1,
            rel_tol: 1e-6,
        }
    }
}

impl SlpSettings {
    pub fn validate(&self) -> Result<()> {
        if !(self.initial_trust_radius.is_finite() && self.initial_trust_radius > 0.0) {
            return Err(SchedulingError::InvalidInput(format!(
                "slp_initial_trust_radius must be finite and > 0; got {}",
                self.initial_trust_radius
            )));
        }
        if !(self.rel_tol.is_finite() && self.rel_tol >= 0.0) {
            return Err(SchedulingError::InvalidInput(format!(
                "slp_rel_tol must be finite and >= 0; got {}",
                self.rel_tol
            )));
        }
        Ok(())
    }
}

/// The improved plan, its evaluation, iterations run, and steps accepted.
pub(crate) fn mixing_pass(
    m: &Model,
    plan0: &Plan,
    ev0: &Evaluation,
    s: &SlpSettings,
) -> Result<(Plan, Evaluation, usize, usize)> {
    let tt = m.tt;
    let hmax = (0..tt)
        .map(|t| {
            (0..m.nd())
                .filter(|&d| m.dests[d].kind.is_processing())
                .map(|d| ev0.feed[d * tt + t])
                .sum::<f64>()
        })
        .fold(1.0, f64::max);
    let mut trust = s.initial_trust_radius * hmax;
    let tol = ev0.violation.max(1e-9);
    let (mut plan, mut ev) = (plan0.clone(), ev0.clone());
    let (mut iters, mut accepted) = (0, 0);
    while iters < s.max_iters && trust >= 1e-6 * hmax {
        iters += 1;
        let lin = Linearization {
            plan: &plan,
            pre_tonnes: &ev.pre_tonnes,
            grade: &ev.grade,
            trust,
        };
        let ext = Extraction::Fixed(&plan.period);
        let cand =
            match build_lp(m, &ext, Edges::Conservative, Some(&lin)).and_then(|(lp, vars)| {
                solve_lp(&lp).map(|(x, _)| plan_from(m, &plan.period, &vars, &x))
            }) {
                Ok(c) => Some(c),
                Err(
                    SchedulingError::InfeasibleSchedule { .. } | SchedulingError::SolverError(_),
                ) => None,
                Err(e) => return Err(e),
            };
        let step = cand.map(|c| {
            let ce = evaluate(m, &c);
            (c, ce)
        });
        match step {
            Some((c, ce)) if ce.v_true > ev.v_true && ce.violation <= tol => {
                let gain = (ce.v_true - ev.v_true) / ev.v_true.abs().max(1.0);
                plan = c;
                ev = ce;
                accepted += 1;
                if gain < s.rel_tol {
                    break;
                }
            }
            _ => trust /= 2.0,
        }
    }
    Ok((plan, ev, iters, accepted))
}
