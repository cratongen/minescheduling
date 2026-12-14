//! Exact two-stage objective of an integer schedule from per-period, per-scenario aggregates.

use mineplanning_core::NeumaierSum;

use crate::cvar::lower_tail;
use crate::model::{Layout, Model};

/// Sums over the units mined in each period, per scenario: undiscounted value `v[t * S + s]`
/// and the row quantities `a`, `b` at `(t * R + r) * S + s`. For a smooth row `a` holds
/// the change `q_t - q_{t-1}`.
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

impl Agg {
    pub fn new(m: &Model) -> Self {
        Self {
            v: vec![0.0; m.tt * m.s],
            a: vec![0.0; m.tt * m.nr * m.s],
            b: vec![0.0; m.tt * m.nr * m.s],
        }
    }

    /// Adds (`sign = 1`) or removes (`sign = -1`) one unit record mined in period `t`; a
    /// smooth row also changes period `t + 1`.
    pub fn add(&mut self, m: &Model, lay: &Layout, rec: &[f64], t: usize, sign: f64) {
        let s = m.s;
        for sc in 0..s {
            self.v[t * s + sc] += sign * rec[lay.v() + sc];
        }
        for r in 0..m.nr {
            let base = (t * m.nr + r) * s;
            for sc in 0..s {
                self.a[base + sc] += sign * rec[lay.a(r) + sc];
                self.b[base + sc] += sign * rec[lay.b(r) + sc];
            }
            if m.smooth[r] && t + 1 < m.tt {
                let next = ((t + 1) * m.nr + r) * s;
                for sc in 0..s {
                    self.a[next + sc] -= sign * rec[lay.a(r) + sc];
                }
            }
        }
    }

    pub fn period(&self, m: &Model, t: usize) -> (&[f64], &[f64], &[f64]) {
        let (s, rs) = (m.s, m.nr * m.s);
        (
            &self.v[t * s..(t + 1) * s],
            &self.a[t * rs..(t + 1) * rs],
            &self.b[t * rs..(t + 1) * rs],
        )
    }
}

impl Model {
    /// `(surplus, shortfall)` of row `r` in period `t` at quantities `a`, `b`.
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

    /// Discounted cash flow of period `t` in every scenario into `cf`, and the period terms.
    pub fn period_eval(
        &self,
        t: usize,
        v: &[f64],
        a: &[f64],
        b: &[f64],
        cf: &mut [f64],
    ) -> PeriodEval {
        let s = self.s;
        let mut ev = NeumaierSum::new();
        let mut pen = NeumaierSum::new();
        for sc in 0..s {
            let mut p = 0.0;
            for r in 0..self.nr {
                let (up, lo) = self.deviation(r, t, a[r * s + sc], b[r * s + sc]);
                p += self.c_plus[r] * up + self.c_minus[r] * lo;
            }
            let value = self.df[t] * v[sc];
            let penalty = self.rf[t] * p;
            cf[sc] = value - penalty;
            ev.add(self.probs[sc] * value);
            pen.add(self.probs[sc] * penalty);
        }
        self.finish(t, ev.total(), pen.total(), cf)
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
        self.finish(t, ev.total(), pen.total(), cf)
    }

    fn finish(&self, t: usize, ev: f64, pen: f64, cf: &[f64]) -> PeriodEval {
        let mut out = PeriodEval {
            expected_value: ev,
            expected_penalty: pen,
            objective: ev - pen,
            cvar: f64::NAN,
            var: f64::NAN,
            violation: 0.0,
        };
        if self.cvar.is_some() {
            let (cvar, var) = lower_tail(cf, &self.probs, self.alpha);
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
        let mut cf = vec![0.0; self.s];
        (0..self.tt)
            .map(|t| {
                let (v, a, b) = agg.period(self, t);
                self.period_eval(t, v, a, b, &mut cf)
            })
            .collect()
    }
}

/// `(violation, objective)` summed over periods in period order.
pub(crate) fn total(per: &[PeriodEval]) -> (f64, f64) {
    let mut viol = 0.0;
    let mut obj = NeumaierSum::new();
    for p in per {
        viol += p.violation;
        obj.add(p.objective);
    }
    (viol, obj.total())
}
