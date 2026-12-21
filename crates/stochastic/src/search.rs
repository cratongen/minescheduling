//! TopoSort rounding against the exact two-stage objective, and the streamed single-unit
//! move search from the rounded schedule and from seeded ones, for instances above the exact
//! threshold.

use minescheduling_core::search::better;
use minescheduling_core::{Problem, Result, UNMINED, probe};
use rayon::prelude::*;

use crate::eval::{Agg, EvalScratch, PeriodEval, total};
use crate::model::{ChunkMode, CompactCache, Layout, Model};
use crate::store::{ChunkedRealizationSource, stream};

/// Aggregates of several schedules in one pass over the realizations (or directly from
/// [`CompactCache`]), parallelized across schedules while keeping exact ascending `0..N`
/// summation order per schedule for 0-ULP determinism.
pub(crate) fn aggregate(
    m: &Model,
    src: &dyn ChunkedRealizationSource,
    chunk_units: usize,
    periods: &[&[i32]],
    cache: Option<&CompactCache>,
) -> Result<Vec<Agg>> {
    if periods.is_empty() {
        return Ok(Vec::new());
    }
    let lay = m.layout();
    if let Some(c) = cache {
        let aggs = periods
            .par_iter()
            .map(|&period| {
                let mut agg = Agg::new(m);
                for (i, &p) in period.iter().enumerate() {
                    if p >= 0 {
                        agg.add(m, &lay, c.row(i), p as usize, 1.0);
                    }
                }
                agg
            })
            .collect();
        return Ok(aggs);
    }
    let k = lay.k();
    let mut aggs: Vec<Agg> = periods.iter().map(|_| Agg::new(m)).collect();
    let mut coef = Vec::new();
    let mut dest = Vec::new();
    stream(src, chunk_units, &mut |view| {
        m.chunk_mode(&view, ChunkMode::Schedule, &mut coef, &mut dest);
        let first = view.first_unit;
        let nu = view.num_units;
        let coef_ref = coef.as_slice();
        aggs.par_iter_mut()
            .zip(periods.par_iter())
            .for_each(|(agg, &period)| {
                for u in 0..nu {
                    let p = period[first + u];
                    if p >= 0 {
                        let rec = &coef_ref[u * k..(u + 1) * k];
                        agg.add(m, &lay, rec, p as usize, 1.0);
                    }
                }
            });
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
#[inline]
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

/// Compact 4-period scratch buffer replacing a full `T`-period `Agg` during move evaluation.
struct SmallPeriodBuf {
    v: Vec<f64>,
    a: Vec<f64>,
    b: Vec<f64>,
}

impl SmallPeriodBuf {
    fn new(m: &Model) -> Self {
        let slots = if m.has_smooth { 4 } else { 1 };
        Self {
            v: vec![0.0; slots * m.s],
            a: vec![0.0; slots * m.nr * m.s],
            b: vec![0.0; slots * m.ng * m.s],
        }
    }
}

/// Evaluates period `t` after adding `sign * rec` (direct shift, no smooth spillover from
/// another period), using slot 0 of `buf` with zero heap allocations.
#[inline]
fn eval_shifted_period(
    m: &Model,
    lay: &Layout,
    agg: &Agg,
    rec: &[f64],
    t: usize,
    sign: f64,
    buf: &mut SmallPeriodBuf,
    eval_scratch: &mut EvalScratch,
) -> PeriodEval {
    let (s, rs, gs) = (m.s, m.nr * m.s, m.ng * m.s);
    let (av, aa, ab) = agg.period(m, t);
    let rv = &rec[lay.v()..lay.v() + s];
    for ((dst, &base), &delta) in buf.v[..s].iter_mut().zip(av).zip(rv) {
        *dst = base + sign * delta;
    }
    if rs > 0 {
        let ra = &rec[lay.a(0)..lay.a(0) + rs];
        for ((dst, &base), &delta) in buf.a[..rs].iter_mut().zip(aa).zip(ra) {
            *dst = base + sign * delta;
        }
    }
    if gs > 0 {
        let rb = &rec[lay.b_grade(0)..lay.b_grade(0) + gs];
        for ((dst, &base), &delta) in buf.b[..gs].iter_mut().zip(ab).zip(rb) {
            *dst = base + sign * delta;
        }
    }
    m.period_eval_with_scratch(t, &buf.v[..s], &buf.a[..rs], &buf.b[..gs], eval_scratch)
}

/// Evaluates period `t_next = t + 1` when ONLY smooth rows change by `-sign * rec.a[r]`.
#[inline]
fn eval_smooth_spill_only(
    m: &Model,
    lay: &Layout,
    agg: &Agg,
    rec: &[f64],
    t_next: usize,
    sign: f64,
    buf: &mut SmallPeriodBuf,
    eval_scratch: &mut EvalScratch,
) -> PeriodEval {
    let (s, rs) = (m.s, m.nr * m.s);
    let (av, aa, ab) = agg.period(m, t_next);
    buf.a[..rs].copy_from_slice(aa);
    for r in 0..m.nr {
        if m.smooth[r] {
            let dst = &mut buf.a[r * s..(r + 1) * s];
            let src = &rec[lay.a(r)..lay.a(r) + s];
            for (x, &y) in dst.iter_mut().zip(src) {
                *x -= sign * y;
            }
        }
    }
    m.period_eval_with_scratch(t_next, av, &buf.a[..rs], ab, eval_scratch)
}

/// General smooth-row move evaluation when `{from, from+1}` overlaps `{to, to+1}`
/// (`|to - from| == 1`). Zero heap allocations using the 4-slot `SmallPeriodBuf`.
fn eval_moved_overlap(
    m: &Model,
    lay: &Layout,
    agg: &Agg,
    rec: &[f64],
    from: i32,
    to: i32,
    buf: &mut SmallPeriodBuf,
    eval_scratch: &mut EvalScratch,
) -> ([(usize, PeriodEval); 4], usize) {
    let (s, rs, gs) = (m.s, m.nr * m.s, m.ng * m.s);
    let mut touched = [0usize; 4];
    let mut n_touched = 0usize;
    for t in [from, to] {
        if t >= 0 {
            let tu = t as usize;
            touched[n_touched] = tu;
            n_touched += 1;
            if tu + 1 < m.tt {
                touched[n_touched] = tu + 1;
                n_touched += 1;
            }
        }
    }
    touched[..n_touched].sort_unstable();
    let mut dedup = 0usize;
    for i in 0..n_touched {
        if dedup == 0 || touched[i] != touched[dedup - 1] {
            touched[dedup] = touched[i];
            dedup += 1;
        }
    }
    n_touched = dedup;

    for slot in 0..n_touched {
        let t = touched[slot];
        let (av, aa, ab) = agg.period(m, t);
        buf.v[slot * s..(slot + 1) * s].copy_from_slice(av);
        if rs > 0 {
            buf.a[slot * rs..(slot + 1) * rs].copy_from_slice(aa);
        }
        if gs > 0 {
            buf.b[slot * gs..(slot + 1) * gs].copy_from_slice(ab);
        }
    }

    let find_slot = |t: usize| -> usize {
        for slot in 0..n_touched {
            if touched[slot] == t {
                return slot;
            }
        }
        unreachable!("touched period must exist")
    };

    for (t, sign) in [(from, -1.0), (to, 1.0)] {
        if t < 0 {
            continue;
        }
        let tu = t as usize;
        let slot = find_slot(tu);
        for (x, &y) in buf.v[slot * s..(slot + 1) * s]
            .iter_mut()
            .zip(&rec[lay.v()..lay.v() + s])
        {
            *x += sign * y;
        }
        if rs > 0 {
            for (x, &y) in buf.a[slot * rs..(slot + 1) * rs]
                .iter_mut()
                .zip(&rec[lay.a(0)..lay.a(0) + rs])
            {
                *x += sign * y;
            }
        }
        if gs > 0 {
            for (x, &y) in buf.b[slot * gs..(slot + 1) * gs]
                .iter_mut()
                .zip(&rec[lay.b_grade(0)..lay.b_grade(0) + gs])
            {
                *x += sign * y;
            }
        }
        if tu + 1 < m.tt {
            let next_slot = find_slot(tu + 1);
            for r in 0..m.nr {
                if m.smooth[r] {
                    let dst = &mut buf.a[next_slot * rs + r * s..next_slot * rs + (r + 1) * s];
                    let src = &rec[lay.a(r)..lay.a(r) + s];
                    for (x, &y) in dst.iter_mut().zip(src) {
                        *x -= sign * y;
                    }
                }
            }
        }
    }

    let mut out = [(0usize, PeriodEval::default()); 4];
    for slot in 0..n_touched {
        let t = touched[slot];
        let e = m.period_eval_with_scratch(
            t,
            &buf.v[slot * s..(slot + 1) * s],
            &buf.a[slot * rs..(slot + 1) * rs],
            &buf.b[slot * gs..(slot + 1) * gs],
            eval_scratch,
        );
        out[slot] = (t, e);
    }
    (out, n_touched)
}

/// Per-descent state with all scratch buffers hoisted once outside sweeps.
struct DescentState {
    st: State,
    active: bool,
    sweeps: u32,
    improved: bool,
    before_score: (f64, f64),
    elapsed_s: f64,
    cands: Vec<i32>,
    per_scratch: Vec<PeriodEval>,
    buf: SmallPeriodBuf,
    eval_scratch: EvalScratch,
}

impl DescentState {
    fn new(m: &Model, st: State) -> Self {
        Self {
            per_scratch: vec![PeriodEval::default(); m.tt],
            cands: Vec::with_capacity(m.tt + 1),
            buf: SmallPeriodBuf::new(m),
            eval_scratch: EvalScratch::new(m.s),
            st,
            active: true,
            sweeps: 0,
            improved: false,
            before_score: (0.0, 0.0),
            elapsed_s: 0.0,
        }
    }

    #[inline]
    fn step_unit(&mut self, m: &Model, lay: &Layout, p: &Problem, i: usize, rec: &[f64]) {
        let from = self.st.period[i];
        let (lo, hi, may_unmine) = window(m, p, &self.st.period, i);
        self.cands.clear();
        for q in lo..=hi {
            if q != from {
                self.cands.push(q);
            }
        }
        if may_unmine && from >= 0 {
            self.cands.push(UNMINED);
        }
        if self.cands.is_empty() {
            return;
        }

        let mut best = self.st.score();
        let mut best_move: Option<(i32, [(usize, PeriodEval); 4], usize)> = None;

        if !m.has_smooth {
            // Cache `from`-removal PeriodEval once per unit `i` — cuts period_eval calls in half!
            let from_eval = if from >= 0 {
                Some(eval_shifted_period(
                    m,
                    lay,
                    &self.st.agg,
                    rec,
                    from as usize,
                    -1.0,
                    &mut self.buf,
                    &mut self.eval_scratch,
                ))
            } else {
                None
            };
            for &to in &self.cands {
                self.per_scratch.copy_from_slice(&self.st.per);
                let mut terms = [(0usize, PeriodEval::default()); 4];
                let mut n_terms = 0usize;
                if let Some(fe) = from_eval {
                    let fu = from as usize;
                    self.per_scratch[fu] = fe;
                    terms[n_terms] = (fu, fe);
                    n_terms += 1;
                }
                if to >= 0 {
                    let tu = to as usize;
                    let te = eval_shifted_period(
                        m,
                        lay,
                        &self.st.agg,
                        rec,
                        tu,
                        1.0,
                        &mut self.buf,
                        &mut self.eval_scratch,
                    );
                    self.per_scratch[tu] = te;
                    terms[n_terms] = (tu, te);
                    n_terms += 1;
                }
                let score = total(&self.per_scratch);
                if better(best, score) {
                    best = score;
                    best_move = Some((to, terms, n_terms));
                }
            }
        } else {
            // Smooth rows: lazily cache disjoint `(from, from+1)` removal once per unit.
            let mut from_cached: Option<(PeriodEval, Option<PeriodEval>)> = None;
            for &to in &self.cands {
                let overlaps = from >= 0 && to >= 0 && (to - from).abs() == 1;
                let (terms, n_terms) = if overlaps {
                    eval_moved_overlap(
                        m,
                        lay,
                        &self.st.agg,
                        rec,
                        from,
                        to,
                        &mut self.buf,
                        &mut self.eval_scratch,
                    )
                } else {
                    let mut terms = [(0usize, PeriodEval::default()); 4];
                    let mut n_terms = 0usize;
                    if from >= 0 {
                        let fu = from as usize;
                        let (fe, fne) = match from_cached {
                            Some(cached) => cached,
                            None => {
                                let fe = eval_shifted_period(
                                    m,
                                    lay,
                                    &self.st.agg,
                                    rec,
                                    fu,
                                    -1.0,
                                    &mut self.buf,
                                    &mut self.eval_scratch,
                                );
                                let fne = if fu + 1 < m.tt {
                                    Some(eval_smooth_spill_only(
                                        m,
                                        lay,
                                        &self.st.agg,
                                        rec,
                                        fu + 1,
                                        -1.0,
                                        &mut self.buf,
                                        &mut self.eval_scratch,
                                    ))
                                } else {
                                    None
                                };
                                from_cached = Some((fe, fne));
                                (fe, fne)
                            }
                        };
                        terms[n_terms] = (fu, fe);
                        n_terms += 1;
                        if let Some(fne) = fne {
                            terms[n_terms] = (fu + 1, fne);
                            n_terms += 1;
                        }
                    }
                    if to >= 0 {
                        let tu = to as usize;
                        let te = eval_shifted_period(
                            m,
                            lay,
                            &self.st.agg,
                            rec,
                            tu,
                            1.0,
                            &mut self.buf,
                            &mut self.eval_scratch,
                        );
                        terms[n_terms] = (tu, te);
                        n_terms += 1;
                        if tu + 1 < m.tt {
                            let tne = eval_smooth_spill_only(
                                m,
                                lay,
                                &self.st.agg,
                                rec,
                                tu + 1,
                                1.0,
                                &mut self.buf,
                                &mut self.eval_scratch,
                            );
                            terms[n_terms] = (tu + 1, tne);
                            n_terms += 1;
                        }
                    }
                    (terms, n_terms)
                };
                self.per_scratch.copy_from_slice(&self.st.per);
                for &(t, e) in &terms[..n_terms] {
                    self.per_scratch[t] = e;
                }
                let score = total(&self.per_scratch);
                if better(best, score) {
                    best = score;
                    best_move = Some((to, terms, n_terms));
                }
            }
        }

        if let Some((to, terms, n_terms)) = best_move {
            if from >= 0 {
                self.st.agg.add(m, lay, rec, from as usize, -1.0);
            }
            if to >= 0 {
                self.st.agg.add(m, lay, rec, to as usize, 1.0);
            }
            for &(t, e) in &terms[..n_terms] {
                self.st.per[t] = e;
            }
            self.st.period[i] = to;
            self.improved = true;
        }
    }

    fn sweep_chunk(
        &mut self,
        m: &Model,
        p: &Problem,
        first_unit: usize,
        num_units: usize,
        coef: &[f64],
        stride: usize,
    ) {
        let lay = m.layout();
        for u in 0..num_units {
            let rec = &coef[u * stride..(u + 1) * stride];
            self.step_unit(m, &lay, p, first_unit + u, rec);
        }
    }

    fn run_full_cached(&mut self, m: &Model, p: &Problem, cache: &CompactCache) {
        let clock = std::time::Instant::now();
        let lay = m.layout();
        for _ in 0..MAX_SWEEPS {
            self.sweeps += 1;
            let before = self.st.score();
            self.improved = false;
            for i in 0..m.n {
                self.step_unit(m, &lay, p, i, cache.row(i));
            }
            if !self.improved {
                break;
            }
            let after = self.st.score();
            if before.0 == after.0 && after.1 - before.1 <= SWEEP_GAIN * after.1.abs() {
                break;
            }
        }
        self.active = false;
        self.elapsed_s = clock.elapsed().as_secs_f64();
    }
}

/// Sweeps of one descent. A sweep streams every realization, so the count is bounded.
const MAX_SWEEPS: usize = 20;

/// Relative gain of the objective below which a descent stops.
const SWEEP_GAIN: f64 = 1e-5;

/// Sweeps until single-unit moves stop paying, from `st` and from each schedule of `kicks`
/// in lock-step parallel (streaming ONCE per sweep across all active descents, or running
/// all descents in parallel directly from [`CompactCache`]). Returns the best result with
/// 0-ULP bit-identity to serial execution.
pub(crate) fn improve(
    m: &Model,
    src: &dyn ChunkedRealizationSource,
    chunk_units: usize,
    p: &Problem,
    st: State,
    kicks: &[Vec<i32>],
    cache: Option<&CompactCache>,
) -> Result<State> {
    let refs: Vec<&[i32]> = kicks
        .iter()
        .map(Vec::as_slice)
        .filter(|k| !(m.mine_all && k.contains(&UNMINED)))
        .collect();
    let kick_aggs = aggregate(m, src, chunk_units, &refs, cache)?;
    let mut states: Vec<DescentState> = Vec::with_capacity(1 + refs.len());
    states.push(DescentState::new(m, st));
    let kick_states: Vec<DescentState> = refs
        .into_par_iter()
        .zip(kick_aggs.into_par_iter())
        .map(|(period, agg)| DescentState::new(m, State::new(m, period.to_vec(), agg)))
        .collect();
    states.extend(kick_states);

    if let Some(c) = cache {
        states
            .par_iter_mut()
            .for_each(|d| d.run_full_cached(m, p, c));
    } else {
        let lay = m.layout();
        let k = lay.k();
        let mut coef = Vec::new();
        let mut dest = Vec::new();
        let clock = std::time::Instant::now();
        for _ in 0..MAX_SWEEPS {
            if !states.iter().any(|d| d.active) {
                break;
            }
            for d in &mut states {
                if d.active {
                    d.sweeps += 1;
                    d.before_score = d.st.score();
                    d.improved = false;
                }
            }
            stream(src, chunk_units, &mut |view| {
                m.chunk_mode(&view, ChunkMode::Schedule, &mut coef, &mut dest);
                let coef_ref = coef.as_slice();
                let first = view.first_unit;
                let nu = view.num_units;
                states
                    .par_iter_mut()
                    .filter(|d| d.active)
                    .for_each(|d| d.sweep_chunk(m, p, first, nu, coef_ref, k));
                Ok(())
            })?;
            let now = clock.elapsed().as_secs_f64();
            for d in &mut states {
                if d.active {
                    if !d.improved {
                        d.active = false;
                        d.elapsed_s = now;
                    } else {
                        let after = d.st.score();
                        if d.before_score.0 == after.0
                            && after.1 - d.before_score.1 <= SWEEP_GAIN * after.1.abs()
                        {
                            d.active = false;
                            d.elapsed_s = now;
                        }
                    }
                }
            }
        }
        let end = clock.elapsed().as_secs_f64();
        for d in &mut states {
            if d.elapsed_s == 0.0 {
                d.elapsed_s = end;
            }
        }
    }

    for d in &states {
        let score = d.st.score();
        probe::emit(
            "descent",
            &[
                ("sweeps", f64::from(d.sweeps)),
                ("seconds", d.elapsed_s),
                ("violation", score.0),
                ("objective", score.1),
            ],
        );
    }

    let mut iter = states.into_iter();
    let mut best = iter.next().expect("initial state").st;
    for d in iter {
        if better(best.score(), d.st.score()) {
            best = d.st;
        }
    }
    Ok(best)
}
