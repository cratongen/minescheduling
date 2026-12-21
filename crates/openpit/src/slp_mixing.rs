//! Successive-LP mixing pass: with the mining periods fixed, refine routing and reclaim under
//! perfect mixing inside each bin, accepting a step only when the exact forward simulation
//! confirms a higher true value and no worse hard-row feasibility.

use mineplanning_solver::{Basis, LpModel, LpStatus};
use minescheduling_core::Result;
use minescheduling_core::error::{check_nonneg, check_pos};

use crate::routing::{
    Edges, Evaluation, Extraction, Linearization, LpVars, Model, Plan, build_lp, plan_and_evaluate,
    routing_lp_solver,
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
        check_pos(self.initial_trust_radius, "slp_initial_trust_radius")?;
        check_nonneg(self.rel_tol, "slp_rel_tol")
    }
}

/// Updates only the trust-region column bounds in `(col_lo, col_up)` for the current `plan` and `trust`.
fn update_trust_bounds(
    m: &Model,
    plan: &Plan,
    vars: &LpVars,
    trust: f64,
    col_lo: &mut [f64],
    col_up: &mut [f64],
) {
    let (nd, ns) = (m.nd(), m.sinks());
    for (i, cols) in vars.w.iter().enumerate() {
        let t = m.tonnes[i];
        if !(t > 0.0) {
            continue;
        }
        let step = trust / t;
        let base = i * ns;
        for &(s, _, c) in cols {
            if s >= nd {
                let w0 = plan.route[base + s];
                col_lo[c] = (w0 - step).max(0.0);
                col_up[c] = (w0 + step).min(1.0);
            }
        }
    }
    for (ri, col_opt) in vars.r.iter().enumerate() {
        if let Some(c) = *col_opt {
            let r0 = plan.reclaim[ri];
            col_lo[c] = (r0 - trust).max(0.0);
            col_up[c] = r0 + trust;
        }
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
    let solver = routing_lp_solver();
    let mut cached: Option<(LpModel, LpVars, Vec<f64>, Vec<f64>)> = None;
    let mut last_basis: Option<Basis> = None;

    while iters < s.max_iters && trust >= 1e-6 * hmax {
        iters += 1;
        let solve_res = if let Some((lp, vars, col_lo, col_up)) = cached.as_mut() {
            // Rejected step: matrix and objective are unchanged; update trust bounds only.
            update_trust_bounds(m, &plan, vars, trust, col_lo, col_up);
            let bounds = Some((col_lo.as_slice(), col_up.as_slice()));
            let sol = match last_basis.as_ref() {
                Some(b) => match solver.solve_with(lp, bounds, Some(b)) {
                    Ok(sol) if sol.status == LpStatus::Optimal => Ok(sol),
                    _ => solver.solve_with(lp, bounds, None),
                },
                None => solver.solve_with(lp, bounds, None),
            };
            sol.ok().filter(|sol| sol.status == LpStatus::Optimal)
        } else {
            let lin = Linearization {
                plan: &plan,
                pre_tonnes: &ev.pre_tonnes,
                grade: &ev.grade,
                trust,
            };
            let ext = Extraction::Fixed(&plan.period);
            let (lp, vars) = build_lp(m, &ext, Edges::Conservative, Some(&lin))?;
            let col_lo = lp.col_lower().to_vec();
            let col_up = lp.col_upper().to_vec();
            let sol = match last_basis.as_ref() {
                Some(b) => match solver.solve_warm(&lp, b) {
                    Ok(sol) if sol.status == LpStatus::Optimal => Ok(sol),
                    _ => solver.solve(&lp),
                },
                None => solver.solve(&lp),
            };
            cached = Some((lp, vars, col_lo, col_up));
            sol.ok().filter(|sol| sol.status == LpStatus::Optimal)
        };

        let step = solve_res.map(|sol| {
            if let Some(b) = sol.basis {
                last_basis = Some(b);
            }
            let vars = &cached.as_ref().expect("cached LP").1;
            plan_and_evaluate(m, &plan.period, vars, &sol.x)
        });
        match step {
            Some((c, ce)) if ce.v_true > ev.v_true && ce.violation <= tol => {
                let gain = (ce.v_true - ev.v_true) / ev.v_true.abs().max(1.0);
                plan = c;
                ev = ce;
                accepted += 1;
                cached = None;
                if gain < s.rel_tol {
                    break;
                }
            }
            _ => trust /= 2.0,
        }
    }
    Ok((plan, ev, iters, accepted))
}
