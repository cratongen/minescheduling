//! The time-indexed activity model with completion indicators.
//!
//! `W[a,t]` is the cumulative progress of activity `a` by the end of period `t` and
//! `c[a,t]` its completion indicator. With `W[a,-1] = 0`:
//!
//! ```text
//! max  sum_t df_t sum_a v_a (W[a,t] - W[a,t-1])
//!      0 <= W[a,t] - W[a,t-1] <= rho[a,t]                    rate
//!      c[a,t] <= W[a,t],  c[a,t-1] <= c[a,t]                 completion
//!      W[a,T-1] <= c[a,T-1]                                  all or nothing
//!      W[j,t] <= c[i, t-1-L_ji]          for arc (j, i)       finish-to-start
//!      c[p(m),T-1] <= c[b(m),T-1]                             mined stopes are filled
//!      sum_{a in r} q_a (W[a,t] - W[a,t-1]) <= U[r,t]         capacities
//!      W[p,t] - W[p,t-1] <= rho[p,t] u[m,t],  sum_{m in l} u[m,t] <= N    active stopes
//!      D[p,t] c[p,t] <= sum_{s<=t} u[m,s]                     fewest active periods
//! ```
//!
//! `D[p,t]` is the fewest periods in which the production of a stope can complete by period
//! `t` at its rates. Every schedule meets the last row: without it the LP spreads a stope thinly
//! over many periods, each with a small fraction of `u`, and the limit on active stopes binds
//! nothing.
//!
//! Variables before an activity's early start (`W`) or early finish (`c`) are fixed at
//! zero and never created, and unschedulable activities have no variables.

use mineplanning_solver::{LpModel, Sense};
use minescheduling_core::Result;

use crate::cpm::DONE_TOL;
use crate::order::{add_le, positions};
use crate::plan::{Instance, Plan};

/// Progress in one period below which a solver's tolerance explains it.
const PROFILE_TOL: f64 = 1e-5;

/// Fewest active periods in `es..=t` whose rates sum to at least `1 - DONE_TOL`.
///
/// Progress may pause between active periods (`0 <= W[a,s] - W[a,s-1] <= rho[a,s] u[a,s]`),
/// so any subset of `es..=t` is valid; summing the largest rates in `rho[es..=t]` gives the
/// exact minimum number of active periods needed to finish by period `t`.
fn fewest_active_periods(rho: &[f64], es: usize, t: usize) -> Option<usize> {
    let mut rates: Vec<f64> = rho[es..=t].to_vec();
    rates.sort_by(|a, b| b.total_cmp(a));
    let mut cum = 0.0;
    for (k, r) in rates.into_iter().enumerate() {
        cum += r;
        if cum >= 1.0 - DONE_TOL {
            return Some(k + 1);
        }
    }
    None
}

pub(crate) struct ActivityModel {
    pub lp: LpModel,
    pub integer: Vec<bool>,
    /// Column of `W[a,t]`, `a * T + t`.
    pub w: Vec<Option<usize>>,
    pub c: Vec<Option<usize>>,
    /// Column of `u[a,t]` for stope production activities.
    pub u: Vec<Option<usize>>,
}

/// Columns and rows of the model, for the memory estimate before it is built.
pub(crate) fn model_size(inst: &Instance) -> (usize, usize, usize) {
    let tt = inst.t;
    let (mut cols, mut rows, mut nnz) = (0usize, 3 * tt + inst.num_levels * tt, 0usize);
    for a in 0..inst.n {
        rows += inst.preds[a].len() * tt;
        if !inst.schedulable[a] {
            continue;
        }
        let w = tt - inst.es[a].unwrap_or(0);
        let c = tt - inst.ef[a].unwrap_or(0);
        cols += w + c;
        rows += w + 2 * c + 1;
        nnz += 2 * w + 4 * c + 2 + w * inst.preds[a].len() * 2 + 2 * w;
        if inst.max_active.is_some() && inst.level_slot[a] != usize::MAX {
            cols += w;
            rows += w + c;
            nnz += 4 * w + c * (w + 1);
        }
    }
    (cols, rows, nnz)
}

pub(crate) fn build(inst: &Instance) -> Result<ActivityModel> {
    let (n, tt) = (inst.n, inst.t);
    let mut lp = LpModel::new(Sense::Maximize);
    let mut integer = Vec::new();
    let (mut w, mut c, mut u) = (vec![None; n * tt], vec![None; n * tt], vec![None; n * tt]);
    for a in (0..n).filter(|&a| inst.schedulable[a]) {
        let (es, ef) = (inst.es[a].unwrap_or(0), inst.ef[a].unwrap_or(0));
        for t in es..tt {
            let coef = if t + 1 < tt {
                (inst.df[t] - inst.df[t + 1]) * inst.value[a]
            } else {
                inst.df[t] * inst.value[a]
            };
            w[a * tt + t] = Some(lp.add_col(coef, 0.0, 1.0)?);
            integer.push(false);
        }
        for t in ef..tt {
            c[a * tt + t] = Some(lp.add_col(0.0, 0.0, 1.0)?);
            integer.push(true);
        }
        if inst.max_active.is_some() && inst.level_slot[a] != usize::MAX {
            for t in es..tt {
                u[a * tt + t] = Some(lp.add_col(0.0, 0.0, 1.0)?);
                integer.push(true);
            }
        }
    }
    let inf = f64::INFINITY;
    let delta = |a: usize, t: usize, scale: f64| -> Vec<(usize, f64)> {
        let mut e = Vec::with_capacity(2);
        if let Some(j) = w[a * tt + t] {
            e.push((j, scale));
        }
        if t > 0
            && let Some(j) = w[a * tt + t - 1]
        {
            e.push((j, -scale));
        }
        e
    };
    let last = tt - 1;
    for a in (0..n).filter(|&a| inst.schedulable[a]) {
        let (es, ef) = (inst.es[a].unwrap_or(0), inst.ef[a].unwrap_or(0));
        for t in es..tt {
            lp.add_row(0.0, inst.rho[a * tt + t], &delta(a, t, 1.0))?;
            if let Some(k) = u[a * tt + t] {
                let mut e = delta(a, t, 1.0);
                e.push((k, -inst.rho[a * tt + t]));
                lp.add_row(-inf, 0.0, &e)?;
            }
        }
        let rho = &inst.rho[a * tt..(a + 1) * tt];
        for t in ef..tt {
            let ct = c[a * tt + t].expect("completion column");
            add_le(&mut lp, ct, w[a * tt + t].expect("progress column"))?;
            if u[a * tt + t].is_some()
                && let Some(fewest) = fewest_active_periods(rho, es, t)
                && (2..=tt).contains(&fewest)
            {
                let mut e: Vec<(usize, f64)> = (es..=t)
                    .map(|s| (u[a * tt + s].expect("active column"), -1.0))
                    .collect();
                e.push((ct, fewest as f64));
                lp.add_row(-inf, 0.0, &e)?;
            }
            if t > ef {
                add_le(&mut lp, c[a * tt + t - 1].expect("completion column"), ct)?;
            }
        }
        add_le(
            &mut lp,
            w[a * tt + last].expect("progress column"),
            c[a * tt + last].expect("completion column"),
        )?;
        for &(i, lag) in &inst.preds[a] {
            for t in es..tt {
                add_le(
                    &mut lp,
                    w[a * tt + t].expect("progress column"),
                    c[i * tt + (t - 1 - lag as usize)].expect("predecessor completion column"),
                )?;
            }
        }
        if let Some(b) = inst.fill[a] {
            add_le(
                &mut lp,
                c[a * tt + last].expect("completion column"),
                c[b * tt + last].expect("backfill completion column"),
            )?;
        }
    }
    for r in 0..crate::plan::RESOURCES {
        for t in 0..tt {
            let cap = inst.caps[r * tt + t];
            if !cap.is_finite() {
                continue;
            }
            let mut e = Vec::new();
            for a in (0..n)
                .filter(|&a| inst.schedulable[a] && inst.resource[a] == r && inst.quantity[a] > 0.0)
            {
                e.extend(delta(a, t, inst.quantity[a]));
            }
            if !e.is_empty() {
                lp.add_row(-inf, cap, &e)?;
            }
        }
    }
    if let Some(limit) = inst.max_active {
        for l in 0..inst.num_levels {
            for t in 0..tt {
                let e: Vec<(usize, f64)> = (0..n)
                    .filter(|&a| inst.level_slot[a] == l)
                    .filter_map(|a| u[a * tt + t].map(|k| (k, 1.0)))
                    .collect();
                if !e.is_empty() {
                    lp.add_row(-inf, limit as f64, &e)?;
                }
            }
        }
    }
    Ok(ActivityModel {
        lp,
        integer,
        w,
        c,
        u,
    })
}

impl ActivityModel {
    /// The plan as a model solution: cumulative progress, completion from the finish
    /// period on, and activity where progress is positive.
    pub fn plan_to_x(&self, inst: &Instance, plan: &Plan) -> Vec<f64> {
        let tt = inst.t;
        let mut x = vec![0.0; self.lp.num_cols()];
        for a in (0..inst.n).filter(|&a| plan.scheduled(a)) {
            let mut cum = 0.0;
            for t in 0..tt {
                cum += plan.dw[a * tt + t];
                let done = t as i32 >= plan.finish[a];
                if let Some(j) = self.w[a * tt + t] {
                    x[j] = if done { 1.0 } else { cum.min(1.0) };
                }
                if let Some(j) = self.c[a * tt + t] {
                    x[j] = f64::from(u8::from(done));
                }
                if let Some(j) = self.u[a * tt + t] {
                    x[j] = f64::from(u8::from(plan.dw[a * tt + t] > 0.0));
                }
            }
        }
        x
    }

    /// Completion period of each activity in a model solution, -1 when incomplete.
    pub fn finish_periods(&self, inst: &Instance, x: &[f64]) -> Vec<i32> {
        let tt = inst.t;
        (0..inst.n)
            .map(|a| {
                (0..tt)
                    .find(|&t| self.c[a * tt + t].is_some_and(|j| x[j] > 0.5))
                    .map_or(-1, |t| t as i32)
            })
            .collect()
    }

    /// Rebuilds a model solution with exact progress arithmetic. Each completed activity keeps
    /// its progress profile, cut to the rate and the capacity left; what the solver's
    /// tolerances leave over goes to its own periods first. An activity that still does not
    /// complete goes to the first periods with room, or out with its successors.
    pub fn x_to_plan(&self, inst: &Instance, x: &[f64]) -> Plan {
        let tt = inst.t;
        let finish = self.finish_periods(inst, x);
        let mut profile = vec![0.0; inst.n * tt];
        let mut start = vec![0; inst.n];
        for a in (0..inst.n).filter(|&a| finish[a] >= 0) {
            let row = &mut profile[a * tt..(a + 1) * tt];
            let mut done = 0.0;
            for t in 0..=finish[a] as usize {
                if let Some(j) = self.w[a * tt + t] {
                    if x[j] - done > PROFILE_TOL {
                        row[t] = x[j] - done;
                    }
                    done = x[j].max(done);
                }
            }
            start[a] = row.iter().position(|&w| w > 0.0).unwrap_or(0);
        }
        let pos = positions(&inst.order);
        // A predecessor finishes before its successor starts, so it comes first.
        let mut list: Vec<usize> = (0..inst.n).filter(|&a| finish[a] >= 0).collect();
        list.sort_by_key(|&a| (start[a], pos[a]));
        let mut plan = Plan::empty(inst);
        for a in list {
            if let Some(s) = plan.earliest_start(inst, a)
                && !(s <= start[a] && plan.follow(inst, a, &profile[a * tt..(a + 1) * tt]))
            {
                plan.place(inst, a, s, tt - 1, false);
            }
        }
        plan.drop_unfilled(inst);
        plan
    }
}
