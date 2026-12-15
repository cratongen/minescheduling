//! The extensive-form two-stage MIP for small instances, solved by branch and bound.

use mineplanning_solver::{BranchAndBoundSolver, LpModel, MipModel, MipStatus, Sense};
use minescheduling_core::search::{exact_nodes, mip_settings};
use minescheduling_core::{Problem, Result, UNMINED};

use crate::bz::{EtaBox, first_stage_entries, second_stage_columns};
use crate::eval::{Agg, PeriodEval};
use crate::model::Model;
use crate::stockpile::{Relaxation, pile_columns, pile_rows};
use crate::store::{ChunkedRealizationSource, stream};

const NONE: usize = usize::MAX;

pub(crate) struct ExactOut {
    pub period: Option<Vec<i32>>,
    pub status: MipStatus,
}

/// The extensive form with continuous `y`: precedence and monotonicity rows, the side rows,
/// then the second-stage columns. `y_{i,t}` is fixed at 0 before the unit's earliest period
/// (and `y_{i,T-1}` at 1 when every unit must be mined), and an arc with offset `d` reads
/// `y_{i,t} <= y_{j,t-d}`. With `rel`, the stockpile rows and columns of the relaxation follow.
pub(crate) fn build(
    m: &Model,
    src: &dyn ChunkedRealizationSource,
    chunk_units: usize,
    p: &Problem,
    eta: &EtaBox,
    rel: Option<&Relaxation>,
) -> Result<LpModel> {
    let (n, tt, s, nr) = (m.n, m.tt, m.s, m.nr);
    let lay = m.layout();
    let k = lay.k();
    let mut lp = LpModel::new(Sense::Maximize);
    for i in 0..n {
        for t in 0..tt {
            let ub = if t < p.earliest[i] { 0.0 } else { 1.0 };
            let lb = if m.mine_all && t + 1 == tt { ub } else { 0.0 };
            lp.add_col(0.0, lb, ub)?;
        }
    }
    for i in 0..n {
        for t in 0..tt {
            let a = i * tt + t;
            if t + 1 < tt {
                lp.add_row(f64::NEG_INFINITY, 0.0, &[(a, 1.0), (a + 1, -1.0)])?;
            }
            for (j, off) in p.lagged_predecessors(i) {
                if t >= off {
                    lp.add_row(
                        f64::NEG_INFINITY,
                        0.0,
                        &[(a, 1.0), (j * tt + t - off, -1.0)],
                    )?;
                }
            }
        }
    }
    let first_side = lp.num_rows();
    // Side rows, in the order the master uses, offset past the precedence rows.
    let mut up = vec![NONE; nr * tt * s];
    let mut lo = vec![NONE; nr * tt * s];
    let mut cv = vec![NONE; tt * s];
    let mut fl = vec![NONE; tt];
    let mut next = first_side;
    for r in 0..nr {
        for t in 0..tt {
            let q = r * tt + t;
            for sc in 0..s {
                if m.has_up[q] {
                    up[q * s + sc] = next;
                    next += 1;
                }
                if m.has_lo[q] {
                    lo[q * s + sc] = next;
                    next += 1;
                }
            }
        }
    }
    if m.cvar_rows {
        for t in 0..tt {
            for sc in 0..s {
                cv[t * s + sc] = next;
                next += 1;
            }
            if m.floor[t].is_some() {
                fl[t] = next;
                next += 1;
            }
        }
    }
    let nside = next - first_side;
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nside];
    let mut obj = vec![0.0; n * tt];
    let mut coef = Vec::new();
    let mut dest = Vec::new();
    let mut e = Vec::new();
    // Entries of the y columns in the stockpile link rows, at `(kj T + t) S + s`.
    let mut link: Vec<Vec<(usize, f64)>> = match rel {
        Some(_) => vec![Vec::new(); m.piles.len() * m.jmax * tt * s],
        None => Vec::new(),
    };
    stream(src, chunk_units, &mut |view| {
        m.chunk(&view, &mut coef, &mut dest);
        for u in 0..view.num_units {
            let i = view.first_unit + u;
            let rec = &coef[u * k..(u + 1) * k];
            if rel.is_some() {
                for sc in 0..s {
                    if let Some((pk, j)) = m.bin(&view, u, sc) {
                        let kj = pk * m.jmax + j;
                        let ton = rec[lay.ton() + sc];
                        for t in 0..tt {
                            link[(kj * tt + t) * s + sc].push((i * tt + t, -ton));
                            if t + 1 < tt {
                                link[(kj * tt + t + 1) * s + sc].push((i * tt + t, ton));
                            }
                        }
                    }
                }
            }
            let (v, ab) = (&rec[lay.v()..lay.v() + s], &rec[lay.a(0)..]);
            for t in 0..tt {
                e.clear();
                obj[i * tt + t] = first_stage_entries(
                    m,
                    &up,
                    &lo,
                    &cv,
                    t,
                    v,
                    &ab[..nr * s],
                    &ab[nr * s..2 * nr * s],
                    &mut e,
                );
                for &(row, val) in &e {
                    rows[row - first_side].push((i * tt + t, val));
                }
            }
        }
        Ok(())
    })?;
    for (j, &c) in obj.iter().enumerate() {
        lp.set_objective(j, c)?;
    }
    for r in 0..nr {
        for t in 0..tt {
            let q = r * tt + t;
            for sc in 0..s {
                if m.has_up[q] {
                    lp.add_row(
                        f64::NEG_INFINITY,
                        m.uc[q],
                        &rows[up[q * s + sc] - first_side],
                    )?;
                }
                if m.has_lo[q] {
                    lp.add_row(
                        f64::NEG_INFINITY,
                        -m.lc[q],
                        &rows[lo[q * s + sc] - first_side],
                    )?;
                }
            }
        }
    }
    if m.cvar_rows {
        for t in 0..tt {
            for sc in 0..s {
                lp.add_row(f64::NEG_INFINITY, 0.0, &rows[cv[t * s + sc] - first_side])?;
            }
            if let Some(f) = m.floor[t] {
                lp.add_row(f, f64::INFINITY, &rows[fl[t] - first_side])?;
            }
        }
    }
    drop(rows);
    second_stage_columns(m, &mut lp, &up, &lo, &cv, &fl, eta)?;
    if let Some(rel) = rel {
        let rows = pile_rows(m, rel, &mut lp, Some(&link))?;
        pile_columns(m, rel, &mut lp, &rows, &up, &lo, &cv)?;
    }
    Ok(lp)
}

/// Solves the MIP with binary cumulative `y_{i,t}`, warm-started from `start` and its
/// closed-form second-stage values. None, without a search, when `exact_nodes` finds the model
/// too large.
pub(crate) fn solve(
    m: &Model,
    src: &dyn ChunkedRealizationSource,
    chunk_units: usize,
    p: &Problem,
    eta: &EtaBox,
    start: &[i32],
    start_agg: &Agg,
    start_eval: &[PeriodEval],
    node_limit: u64,
    seed: u64,
) -> Result<Option<ExactOut>> {
    let (n, tt, s, nr) = (m.n, m.tt, m.s, m.nr);
    let lp = build(m, src, chunk_units, p, eta, None)?;
    let mut integer = vec![true; n * tt];
    integer.resize(lp.num_cols(), false);

    // Warm start in the column order of second_stage_columns.
    let mut x0 = Vec::with_capacity(lp.num_cols());
    for i in 0..n {
        for t in 0..tt {
            x0.push(if start[i] >= 0 && start[i] as usize <= t {
                1.0
            } else {
                0.0
            });
        }
    }
    for r in 0..nr {
        for t in 0..tt {
            let q = r * tt + t;
            let (_, a, b) = start_agg.period(m, t);
            for sc in 0..s {
                let (dp, dm) = m.deviation(r, t, a[r * s + sc], b[r * s + sc]);
                if m.has_up[q] {
                    x0.push(dp);
                }
                if m.has_lo[q] {
                    x0.push(dm);
                }
            }
        }
    }
    if m.cvar_rows {
        let mut cf = vec![0.0; s];
        for t in 0..tt {
            let (v, a, b) = start_agg.period(m, t);
            m.period_eval(t, v, a, b, &mut cf);
            let eta_t = start_eval[t].var;
            x0.push(eta_t);
            for sc in 0..s {
                x0.push((eta_t - cf[sc]).max(0.0));
            }
        }
    }
    let mip = MipModel::from_lp(lp, integer)?;
    let Some(nodes) = exact_nodes(&mip, n * tt) else {
        return Ok(None);
    };
    let solver = BranchAndBoundSolver::new(mip_settings(
        seed,
        rayon::current_num_threads(),
        Some(nodes.min(node_limit)),
    ));
    let sol = solver.solve_with_start(&mip, Some(&x0))?;
    let period = sol.x.map(|x| {
        (0..n)
            .map(|i| {
                (0..tt)
                    .find(|&t| x[i * tt + t] > 0.5)
                    .map_or(UNMINED, |t| t as i32)
            })
            .collect()
    });
    Ok(Some(ExactOut {
        period,
        status: sol.report.status,
    }))
}
