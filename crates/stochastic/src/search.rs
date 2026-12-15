//! TopoSort rounding against the exact two-stage objective, and the streamed single-unit
//! move search from the rounded schedule and from seeded ones, for instances above the exact
//! threshold.

use minescheduling_core::search::better;
use minescheduling_core::{Problem, Result, UNMINED, probe};

use crate::eval::{Agg, PeriodEval, total};
use crate::model::Model;
use crate::store::{ChunkedRealizationSource, stream};

/// Aggregates of several schedules in one pass over the realizations.
pub(crate) fn aggregate(
    m: &Model,
    src: &dyn ChunkedRealizationSource,
    chunk_units: usize,
    periods: &[&[i32]],
) -> Result<Vec<Agg>> {
    let lay = m.layout();
    let k = lay.k();
    let mut aggs: Vec<Agg> = periods.iter().map(|_| Agg::new(m)).collect();
    let mut coef = Vec::new();
    let mut dest = Vec::new();
    stream(src, chunk_units, &mut |view| {
        m.chunk(&view, &mut coef, &mut dest);
        for u in 0..view.num_units {
            let i = view.first_unit + u;
            let rec = &coef[u * k..(u + 1) * k];
            for (agg, period) in aggs.iter_mut().zip(periods) {
                if period[i] >= 0 {
                    agg.add(m, &lay, rec, period[i] as usize, 1.0);
                }
            }
        }
        Ok(())
    })?;
    Ok(aggs)
}

pub(crate) struct State {
    pub period: Vec<i32>,
    pub agg: Agg,
    pub per: Vec<PeriodEval>,
}

impl State {
    pub fn new(m: &Model, period: Vec<i32>, agg: Agg) -> Self {
        let per = m.evaluate(&agg);
        Self { period, agg, per }
    }

    pub fn score(&self) -> (f64, f64) {
        total(&self.per)
    }
}

/// Feasible periods of unit `i` given the others: `[lo, hi]` and whether it may be unmined.
fn window(m: &Model, p: &Problem, period: &[i32], i: usize) -> (i32, i32, bool) {
    let mut lo = p.earliest[i] as i32;
    for (j, off) in p.lagged_predecessors(i) {
        let pj = period[j];
        if pj < 0 {
            return (1, 0, true);
        }
        lo = lo.max(pj + off as i32);
    }
    let mut hi = m.tt as i32 - 1;
    let mut may_unmine = !m.mine_all;
    for &j in p.graph.successors(i as u32) {
        let pj = period[j as usize];
        if pj >= 0 {
            hi = hi.min(pj - p.arc_offset(j as usize, i) as i32);
            may_unmine = false;
        }
    }
    (lo, hi, may_unmine)
}

/// Period terms after moving a unit record from `from` to `to` (either may be unmined).
fn moved(
    m: &Model,
    st: &State,
    rec: &[f64],
    from: i32,
    to: i32,
    scratch: &mut Agg,
    cf: &mut [f64],
) -> Vec<(usize, PeriodEval)> {
    let lay = m.layout();
    let (s, rs) = (m.s, m.nr * m.s);
    // A smooth row measures the change from the period before, so the next period moves too.
    let next = m.smooth.contains(&true);
    let mut touched = Vec::with_capacity(4);
    for t in [from, to] {
        if t >= 0 {
            touched.push(t as usize);
            if next && (t as usize) + 1 < m.tt {
                touched.push(t as usize + 1);
            }
        }
    }
    touched.sort_unstable();
    touched.dedup();
    for &t in &touched {
        scratch.v[t * s..(t + 1) * s].copy_from_slice(&st.agg.v[t * s..(t + 1) * s]);
        scratch.a[t * rs..(t + 1) * rs].copy_from_slice(&st.agg.a[t * rs..(t + 1) * rs]);
        scratch.b[t * rs..(t + 1) * rs].copy_from_slice(&st.agg.b[t * rs..(t + 1) * rs]);
    }
    for (t, sign) in [(from, -1.0), (to, 1.0)] {
        if t >= 0 {
            scratch.add(m, &lay, rec, t as usize, sign);
        }
    }
    touched
        .into_iter()
        .map(|t| {
            let (v, a, b) = scratch.period(m, t);
            (t, m.period_eval(t, v, a, b, cf))
        })
        .collect()
}

/// One streamed sweep of single-unit moves in unit order. Returns whether anything moved.
fn sweep(
    m: &Model,
    src: &dyn ChunkedRealizationSource,
    chunk_units: usize,
    p: &Problem,
    st: &mut State,
) -> Result<bool> {
    let lay = m.layout();
    let k = lay.k();
    let mut coef = Vec::new();
    let mut dest = Vec::new();
    let mut scratch = Agg::new(m);
    let mut cf = vec![0.0; m.s];
    let mut improved = false;
    stream(src, chunk_units, &mut |view| {
        m.chunk(&view, &mut coef, &mut dest);
        for u in 0..view.num_units {
            let i = view.first_unit + u;
            let rec = &coef[u * k..(u + 1) * k];
            let from = st.period[i];
            let (lo, hi, may_unmine) = window(m, p, &st.period, i);
            let mut cands: Vec<i32> = (lo..=hi).filter(|&q| q != from).collect();
            if may_unmine && from >= 0 {
                cands.push(UNMINED);
            }
            let mut best = st.score();
            let mut best_move: Option<(i32, Vec<(usize, PeriodEval)>)> = None;
            for &to in &cands {
                let terms = moved(m, st, rec, from, to, &mut scratch, &mut cf);
                let mut per = st.per.clone();
                for &(t, e) in &terms {
                    per[t] = e;
                }
                let score = total(&per);
                if better(best, score) {
                    best = score;
                    best_move = Some((to, terms));
                }
            }
            if let Some((to, terms)) = best_move {
                if from >= 0 {
                    st.agg.add(m, &lay, rec, from as usize, -1.0);
                }
                if to >= 0 {
                    st.agg.add(m, &lay, rec, to as usize, 1.0);
                }
                for (t, e) in terms {
                    st.per[t] = e;
                }
                st.period[i] = to;
                improved = true;
            }
        }
        Ok(())
    })?;
    Ok(improved)
}

/// Sweeps of one descent. A sweep streams every realization, so the count is bounded.
const MAX_SWEEPS: usize = 20;

/// Relative gain of the objective below which a descent stops.
const SWEEP_GAIN: f64 = 1e-5;

/// Sweeps until single-unit moves stop paying, from `st` and then from each schedule of
/// `kicks`. Returns the best result.
pub(crate) fn improve(
    m: &Model,
    src: &dyn ChunkedRealizationSource,
    chunk_units: usize,
    p: &Problem,
    st: State,
    kicks: &[Vec<i32>],
) -> Result<State> {
    let descend = |mut st: State| -> Result<State> {
        let clock = std::time::Instant::now();
        let mut sweeps = 0;
        for _ in 0..MAX_SWEEPS {
            sweeps += 1;
            let before = st.score();
            if !sweep(m, src, chunk_units, p, &mut st)? {
                break;
            }
            let after = st.score();
            if before.0 == after.0 && after.1 - before.1 <= SWEEP_GAIN * after.1.abs() {
                break;
            }
        }
        probe::emit(
            "descent",
            &[
                ("sweeps", f64::from(sweeps)),
                ("seconds", clock.elapsed().as_secs_f64()),
                ("violation", st.score().0),
                ("objective", st.score().1),
            ],
        );
        Ok(st)
    };
    let mut best = descend(st)?;
    let refs: Vec<&[i32]> = kicks
        .iter()
        .map(Vec::as_slice)
        .filter(|k| !(m.mine_all && k.contains(&UNMINED)))
        .collect();
    for (period, agg) in refs.iter().zip(aggregate(m, src, chunk_units, &refs)?) {
        let cand = descend(State::new(m, period.to_vec(), agg))?;
        if better(best.score(), cand.score()) {
            best = cand;
        }
    }
    Ok(best)
}
