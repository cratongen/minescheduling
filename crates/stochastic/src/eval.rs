//! Exact two-stage objective of an integer schedule from per-period, per-scenario aggregates.

use mineplanning_core::NeumaierSum;
use rayon::prelude::*;

use crate::cvar::lower_tail_with_scratch;
use crate::model::{Layout, Model, NONE};

/// Sums over the units mined in each period, per scenario: undiscounted value `v[t * S + s]`,
/// row quantities `a[(t * R + r) * S + s]`, and grade-row denominators `b[(t * R_grade + g) * S + s]`.
/// For a smooth row `a` holds the change `q_t - q_{t-1}`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Agg {
    pub v: Vec<f64>,
    pub a: Vec<f64>,
    pub b: Vec<f64>,
}

/// Terms of one period at the aggregates of a schedule.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct PeriodEval {
    pub objective: f64,
    pub expected_value: f64,
    pub expected_penalty: f64,
    pub cvar: f64,
    pub var: f64,
    /// Relative shortfall of the period CVaR below its floor.
    pub violation: f64,
}

/// Reusable scratch buffers for zero-allocation `period_eval`.
pub(crate) struct EvalScratch {
    pub cf: Vec<f64>,
    pub pen: Vec<f64>,
    pub cvar_order: Vec<usize>,
}

impl EvalScratch {
    pub fn new(s: usize) -> Self {
        Self {
            cf: vec![0.0; s],
            pen: vec![0.0; s],
            cvar_order: Vec::with_capacity(s),
        }
    }
}

impl Agg {
    pub fn new(m: &Model) -> Self {
        Self {
            v: vec![0.0; m.tt * m.s],
            a: vec![0.0; m.tt * m.nr * m.s],
            b: vec![0.0; m.tt * m.ng * m.s],
        }
    }

    /// Adds (`sign = 1`) or removes (`sign = -1`) one unit record mined in period `t`; a
    /// smooth row also changes period `t + 1`.
    pub fn add(&mut self, m: &Model, lay: &Layout, rec: &[f64], t: usize, sign: f64) {
        let s = m.s;
        let v_dst = &mut self.v[t * s..(t + 1) * s];
        let v_src = &rec[lay.v()..lay.v() + s];
        for (x, &y) in v_dst.iter_mut().zip(v_src) {
            *x += sign * y;
        }
        let nrs = m.nr * s;
        if nrs > 0 {
            let a_dst = &mut self.a[t * nrs..(t + 1) * nrs];
            let a_src = &rec[lay.a(0)..lay.a(0) + nrs];
            for (x, &y) in a_dst.iter_mut().zip(a_src) {
                *x += sign * y;
            }
        }
        let ngs = m.ng * s;
        if ngs > 0 {
            let b_dst = &mut self.b[t * ngs..(t + 1) * ngs];
            let b_src = &rec[lay.b_grade(0)..lay.b_grade(0) + ngs];
            for (x, &y) in b_dst.iter_mut().zip(b_src) {
                *x += sign * y;
            }
        }
        if m.has_smooth && t + 1 < m.tt {
            for r in 0..m.nr {
                if m.smooth[r] {
                    let next = ((t + 1) * m.nr + r) * s;
                    let dst = &mut self.a[next..next + s];
                    let src = &rec[lay.a(r)..lay.a(r) + s];
                    for (x, &y) in dst.iter_mut().zip(src) {
                        *x -= sign * y;
                    }
                }
            }
        }
    }

    #[inline(always)]
    pub fn period(&self, m: &Model, t: usize) -> (&[f64], &[f64], &[f64]) {
        let (s, rs, gs) = (m.s, m.nr * m.s, m.ng * m.s);
        (
            &self.v[t * s..(t + 1) * s],
            &self.a[t * rs..(t + 1) * rs],
            &self.b[t * gs..(t + 1) * gs],
        )
    }
}

#[inline]
fn accum_row_non_grade_scalar(
    a: &[f64],
    pen: &mut [f64],
    do_up: bool,
    uc: f64,
    cp: f64,
    do_lo: bool,
    lc: f64,
    cm: f64,
) {
    if do_up && do_lo {
        for (p, &av) in pen.iter_mut().zip(a) {
            let up = (av - uc).max(0.0);
            let lo = (lc - av).max(0.0);
            *p += cp * up + cm * lo;
        }
    } else if do_up {
        for (p, &av) in pen.iter_mut().zip(a) {
            let up = (av - uc).max(0.0);
            *p += cp * up;
        }
    } else {
        for (p, &av) in pen.iter_mut().zip(a) {
            let lo = (lc - av).max(0.0);
            *p += cm * lo;
        }
    }
}

#[inline]
fn accum_row_grade_scalar(
    a: &[f64],
    b: &[f64],
    pen: &mut [f64],
    do_up: bool,
    gu: f64,
    cp: f64,
    do_lo: bool,
    gl: f64,
    cm: f64,
) {
    if do_up && do_lo {
        for ((p, &av), &bv) in pen.iter_mut().zip(a).zip(b) {
            let up = (av - gu * bv).max(0.0);
            let lo = (gl * bv - av).max(0.0);
            *p += cp * up + cm * lo;
        }
    } else if do_up {
        for ((p, &av), &bv) in pen.iter_mut().zip(a).zip(b) {
            let up = (av - gu * bv).max(0.0);
            *p += cp * up;
        }
    } else {
        for ((p, &av), &bv) in pen.iter_mut().zip(a).zip(b) {
            let lo = (gl * bv - av).max(0.0);
            *p += cm * lo;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn accum_row_non_grade_avx2(
    a: &[f64],
    pen: &mut [f64],
    do_up: bool,
    uc: f64,
    cp: f64,
    do_lo: bool,
    lc: f64,
    cm: f64,
) {
    use std::arch::x86_64::*;
    let s = pen.len();
    let vzero = _mm256_setzero_pd();
    let mut sc = 0usize;
    let a_ptr = a.as_ptr();
    let p_ptr = pen.as_mut_ptr();
    if do_up && do_lo {
        let vuc = _mm256_set1_pd(uc);
        let vlc = _mm256_set1_pd(lc);
        let vcp = _mm256_set1_pd(cp);
        let vcm = _mm256_set1_pd(cm);
        while sc + 4 <= s {
            unsafe {
                let va = _mm256_loadu_pd(a_ptr.add(sc));
                let vp = _mm256_loadu_pd(p_ptr.add(sc));
                let vup = _mm256_max_pd(_mm256_sub_pd(va, vuc), vzero);
                let vlo = _mm256_max_pd(_mm256_sub_pd(vlc, va), vzero);
                let vterm = _mm256_fmadd_pd(vcp, vup, _mm256_mul_pd(vcm, vlo));
                _mm256_storeu_pd(p_ptr.add(sc), _mm256_add_pd(vp, vterm));
            }
            sc += 4;
        }
        while sc < s {
            let av = a[sc];
            let up = (av - uc).max(0.0);
            let lo = (lc - av).max(0.0);
            pen[sc] += cp.mul_add(up, cm * lo);
            sc += 1;
        }
    } else if do_up {
        let vuc = _mm256_set1_pd(uc);
        let vcp = _mm256_set1_pd(cp);
        while sc + 4 <= s {
            unsafe {
                let va = _mm256_loadu_pd(a_ptr.add(sc));
                let vp = _mm256_loadu_pd(p_ptr.add(sc));
                let vup = _mm256_max_pd(_mm256_sub_pd(va, vuc), vzero);
                _mm256_storeu_pd(p_ptr.add(sc), _mm256_fmadd_pd(vcp, vup, vp));
            }
            sc += 4;
        }
        while sc < s {
            let up = (a[sc] - uc).max(0.0);
            pen[sc] = cp.mul_add(up, pen[sc]);
            sc += 1;
        }
    } else {
        let vlc = _mm256_set1_pd(lc);
        let vcm = _mm256_set1_pd(cm);
        while sc + 4 <= s {
            unsafe {
                let va = _mm256_loadu_pd(a_ptr.add(sc));
                let vp = _mm256_loadu_pd(p_ptr.add(sc));
                let vlo = _mm256_max_pd(_mm256_sub_pd(vlc, va), vzero);
                _mm256_storeu_pd(p_ptr.add(sc), _mm256_fmadd_pd(vcm, vlo, vp));
            }
            sc += 4;
        }
        while sc < s {
            let lo = (lc - a[sc]).max(0.0);
            pen[sc] = cm.mul_add(lo, pen[sc]);
            sc += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn accum_row_grade_avx2(
    a: &[f64],
    b: &[f64],
    pen: &mut [f64],
    do_up: bool,
    gu: f64,
    cp: f64,
    do_lo: bool,
    gl: f64,
    cm: f64,
) {
    use std::arch::x86_64::*;
    let s = pen.len();
    let vzero = _mm256_setzero_pd();
    let mut sc = 0usize;
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let p_ptr = pen.as_mut_ptr();
    if do_up && do_lo {
        let vgu = _mm256_set1_pd(gu);
        let vgl = _mm256_set1_pd(gl);
        let vcp = _mm256_set1_pd(cp);
        let vcm = _mm256_set1_pd(cm);
        while sc + 4 <= s {
            unsafe {
                let va = _mm256_loadu_pd(a_ptr.add(sc));
                let vb = _mm256_loadu_pd(b_ptr.add(sc));
                let vp = _mm256_loadu_pd(p_ptr.add(sc));
                let vup = _mm256_max_pd(_mm256_sub_pd(va, _mm256_mul_pd(vgu, vb)), vzero);
                let vlo = _mm256_max_pd(_mm256_sub_pd(_mm256_mul_pd(vgl, vb), va), vzero);
                let vterm = _mm256_fmadd_pd(vcp, vup, _mm256_mul_pd(vcm, vlo));
                _mm256_storeu_pd(p_ptr.add(sc), _mm256_add_pd(vp, vterm));
            }
            sc += 4;
        }
        while sc < s {
            let av = a[sc];
            let bv = b[sc];
            let up = (av - gu * bv).max(0.0);
            let lo = (gl * bv - av).max(0.0);
            pen[sc] += cp.mul_add(up, cm * lo);
            sc += 1;
        }
    } else if do_up {
        let vgu = _mm256_set1_pd(gu);
        let vcp = _mm256_set1_pd(cp);
        while sc + 4 <= s {
            unsafe {
                let va = _mm256_loadu_pd(a_ptr.add(sc));
                let vb = _mm256_loadu_pd(b_ptr.add(sc));
                let vp = _mm256_loadu_pd(p_ptr.add(sc));
                let vup = _mm256_max_pd(_mm256_sub_pd(va, _mm256_mul_pd(vgu, vb)), vzero);
                _mm256_storeu_pd(p_ptr.add(sc), _mm256_fmadd_pd(vcp, vup, vp));
            }
            sc += 4;
        }
        while sc < s {
            let up = (a[sc] - gu * b[sc]).max(0.0);
            pen[sc] = cp.mul_add(up, pen[sc]);
            sc += 1;
        }
    } else {
        let vgl = _mm256_set1_pd(gl);
        let vcm = _mm256_set1_pd(cm);
        while sc + 4 <= s {
            unsafe {
                let va = _mm256_loadu_pd(a_ptr.add(sc));
                let vb = _mm256_loadu_pd(b_ptr.add(sc));
                let vp = _mm256_loadu_pd(p_ptr.add(sc));
                let vlo = _mm256_max_pd(_mm256_sub_pd(_mm256_mul_pd(vgl, vb), va), vzero);
                _mm256_storeu_pd(p_ptr.add(sc), _mm256_fmadd_pd(vcm, vlo, vp));
            }
            sc += 4;
        }
        while sc < s {
            let lo = (gl * b[sc] - a[sc]).max(0.0);
            pen[sc] = cm.mul_add(lo, pen[sc]);
            sc += 1;
        }
    }
}

impl Model {
    /// `(surplus, shortfall)` of row `r` in period `t` at quantities `a`, `b`.
    #[inline(always)]
    pub fn deviation(&self, r: usize, t: usize, a: f64, b: f64) -> (f64, f64) {
        let k = r * self.tt + t;
        let up = if self.has_up[k] {
            (a - self.gu[k] * b - self.uc[k]).max(0.0)
        } else {
            0.0
        };
        let lo = if self.has_lo[k] {
            (self.lc[k] - (a - self.gl[k] * b)).max(0.0)
        } else {
            0.0
        };
        (up, lo)
    }

    /// Discounted cash flow of period `t` in every scenario into `cf`, and the period terms,
    /// reusing `pen_buf` and `cvar_order` with zero heap allocations.
    pub fn period_eval_into(
        &self,
        t: usize,
        v: &[f64],
        a: &[f64],
        b: &[f64],
        cf: &mut [f64],
        pen_buf: &mut [f64],
        cvar_order: &mut Vec<usize>,
    ) -> PeriodEval {
        let s = self.s;
        pen_buf[..s].fill(0.0);
        #[cfg(target_arch = "x86_64")]
        let use_avx2 =
            s >= 4 && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        for r in 0..self.nr {
            let k = r * self.tt + t;
            let cp = self.c_plus[r];
            let cm = self.c_minus[r];
            let do_up = self.has_up[k] && cp != 0.0;
            let do_lo = self.has_lo[k] && cm != 0.0;
            if !do_up && !do_lo {
                continue;
            }
            let a_row = &a[r * s..(r + 1) * s];
            let g_slot = self.grade_slot[r];
            if g_slot == NONE {
                let uc = self.uc[k];
                let lc = self.lc[k];
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    // SAFETY: `use_avx2` verified AVX2 + FMA support at runtime.
                    unsafe {
                        accum_row_non_grade_avx2(
                            a_row,
                            &mut pen_buf[..s],
                            do_up,
                            uc,
                            cp,
                            do_lo,
                            lc,
                            cm,
                        );
                    }
                    continue;
                }
                accum_row_non_grade_scalar(a_row, &mut pen_buf[..s], do_up, uc, cp, do_lo, lc, cm);
            } else {
                let b_row = &b[g_slot * s..(g_slot + 1) * s];
                let gu = self.gu[k];
                let gl = self.gl[k];
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    // SAFETY: `use_avx2` verified AVX2 + FMA support at runtime.
                    unsafe {
                        accum_row_grade_avx2(
                            a_row,
                            b_row,
                            &mut pen_buf[..s],
                            do_up,
                            gu,
                            cp,
                            do_lo,
                            gl,
                            cm,
                        );
                    }
                    continue;
                }
                accum_row_grade_scalar(
                    a_row,
                    b_row,
                    &mut pen_buf[..s],
                    do_up,
                    gu,
                    cp,
                    do_lo,
                    gl,
                    cm,
                );
            }
        }
        let df_t = self.df[t];
        let rf_t = self.rf[t];
        let mut ev = NeumaierSum::new();
        let mut pen = NeumaierSum::new();
        for sc in 0..s {
            let value = df_t * v[sc];
            let penalty = rf_t * pen_buf[sc];
            cf[sc] = value - penalty;
            ev.add(self.probs[sc] * value);
            pen.add(self.probs[sc] * penalty);
        }
        self.finish_with_scratch(t, ev.total(), pen.total(), cf, cvar_order)
    }

    /// Convenience wrapper using an [`EvalScratch`].
    #[inline]
    pub fn period_eval_with_scratch(
        &self,
        t: usize,
        v: &[f64],
        a: &[f64],
        b: &[f64],
        scratch: &mut EvalScratch,
    ) -> PeriodEval {
        self.period_eval_into(
            t,
            v,
            a,
            b,
            &mut scratch.cf,
            &mut scratch.pen,
            &mut scratch.cvar_order,
        )
    }

    /// Discounted cash flow of period `t` in every scenario into `cf`, and the period terms.
    pub fn period_eval(
        &self,
        t: usize,
        v: &[f64],
        a: &[f64],
        b: &[f64],
        cf: &mut [f64],
    ) -> PeriodEval {
        let mut pen_buf = vec![0.0; self.s];
        let mut cvar_order = Vec::new();
        self.period_eval_into(t, v, a, b, cf, &mut pen_buf, &mut cvar_order)
    }

    /// Period terms from the discounted value and the risk-discounted penalty of each
    /// scenario, with the cash flows written to `cf`.
    pub fn period_terms(
        &self,
        t: usize,
        value: &[f64],
        penalty: &[f64],
        cf: &mut [f64],
    ) -> PeriodEval {
        let mut ev = NeumaierSum::new();
        let mut pen = NeumaierSum::new();
        for sc in 0..self.s {
            cf[sc] = value[sc] - penalty[sc];
            ev.add(self.probs[sc] * value[sc]);
            pen.add(self.probs[sc] * penalty[sc]);
        }
        let mut cvar_order = Vec::new();
        self.finish_with_scratch(t, ev.total(), pen.total(), cf, &mut cvar_order)
    }

    fn finish_with_scratch(
        &self,
        t: usize,
        ev: f64,
        pen: f64,
        cf: &[f64],
        cvar_order: &mut Vec<usize>,
    ) -> PeriodEval {
        let mut out = PeriodEval {
            expected_value: ev,
            expected_penalty: pen,
            objective: ev - pen,
            cvar: f64::NAN,
            var: f64::NAN,
            violation: 0.0,
        };
        if self.cvar.is_some() {
            let (cvar, var) = lower_tail_with_scratch(
                cf,
                &self.probs,
                self.alpha,
                cvar_order,
                self.uniform_probs,
            );
            out.cvar = cvar;
            out.var = var;
            if self.lambda > 0.0 {
                out.objective = (1.0 - self.lambda) * (ev - pen) + self.lambda * cvar;
            }
            if let Some(f) = self.floor[t] {
                out.violation = ((f - cvar) / f.abs().max(1.0)).max(0.0);
            }
        }
        out
    }

    pub fn evaluate(&self, agg: &Agg) -> Vec<PeriodEval> {
        if self.tt >= 2 && self.tt * self.s >= 256 {
            (0..self.tt)
                .into_par_iter()
                .map_init(
                    || EvalScratch::new(self.s),
                    |scratch, t| {
                        let (v, a, b) = agg.period(self, t);
                        self.period_eval_with_scratch(t, v, a, b, scratch)
                    },
                )
                .collect()
        } else {
            let mut scratch = EvalScratch::new(self.s);
            (0..self.tt)
                .map(|t| {
                    let (v, a, b) = agg.period(self, t);
                    self.period_eval_with_scratch(t, v, a, b, &mut scratch)
                })
                .collect()
        }
    }
}

/// `(violation, objective)` summed over periods in period order.
#[inline]
pub(crate) fn total(per: &[PeriodEval]) -> (f64, f64) {
    let mut viol = 0.0;
    let mut obj = NeumaierSum::new();
    for p in per {
        viol += p.violation;
        obj.add(p.objective);
    }
    (viol, obj.total())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avx2_period_eval_row_kernels_match_scalar() {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            for &s in &[1usize, 3, 4, 7, 16, 33] {
                let a: Vec<f64> = (0..s).map(|i| 50.0 + (i as f64 * 17.3) % 120.0).collect();
                let b: Vec<f64> = (0..s).map(|i| 80.0 + (i as f64 * 11.1) % 60.0).collect();
                for &(do_up, do_lo) in &[(true, true), (true, false), (false, true)] {
                    let mut p_sc = vec![1.25; s];
                    let mut p_av = vec![1.25; s];
                    accum_row_non_grade_scalar(&a, &mut p_sc, do_up, 110.0, 3.5, do_lo, 80.0, 4.25);
                    unsafe {
                        accum_row_non_grade_avx2(
                            &a, &mut p_av, do_up, 110.0, 3.5, do_lo, 80.0, 4.25,
                        );
                    }
                    for i in 0..s {
                        assert!((p_sc[i] - p_av[i]).abs() <= 1e-11 * p_sc[i].abs().max(1.0));
                    }

                    let mut g_sc = vec![0.5; s];
                    let mut g_av = vec![0.5; s];
                    accum_row_grade_scalar(&a, &b, &mut g_sc, do_up, 1.1, 2.5, do_lo, 0.7, 3.0);
                    unsafe {
                        accum_row_grade_avx2(&a, &b, &mut g_av, do_up, 1.1, 2.5, do_lo, 0.7, 3.0);
                    }
                    for i in 0..s {
                        assert!((g_sc[i] - g_av[i]).abs() <= 1e-11 * g_sc[i].abs().max(1.0));
                    }
                }
            }
        }
    }
}
