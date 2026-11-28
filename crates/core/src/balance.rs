//! Period summaries and the mass and metal balance invariant every schedule must pass.

use std::collections::BTreeMap;

use mineplanning_core::NeumaierSum;

use crate::error::{Result, SchedulingError};

/// Tonnes, metal, and cash flow by period and destination.
///
/// `destination_tonnes` is indexed `t * D + d`, `mined_metal` `t * A + a`, and
/// `destination_metal` `(t * D + d) * A + a`, with attributes in `attributes` order.
#[derive(Clone, Debug, PartialEq)]
pub struct PeriodSummary {
    pub num_periods: usize,
    pub destination_names: Vec<String>,
    pub attributes: Vec<String>,
    pub mined_tonnes: Vec<f64>,
    pub destination_tonnes: Vec<f64>,
    pub mined_metal: Vec<f64>,
    pub destination_metal: Vec<f64>,
    pub cash_flow: Vec<f64>,
    pub discounted_cash_flow: Vec<f64>,
}

/// Sums a schedule by period and destination. `destination[i]` is -1 for unmined blocks.
pub fn summarize_periods(
    period: &[i32],
    destination: &[i32],
    tonnes: &[f64],
    attributes: &BTreeMap<String, Vec<f64>>,
    value: &[f64],
    destination_names: &[String],
    discount: &[f64],
) -> PeriodSummary {
    let tt = discount.len();
    let nd = destination_names.len();
    let na = attributes.len();
    let cols: Vec<&Vec<f64>> = attributes.values().collect();
    let sums = |k: usize| -> Vec<NeumaierSum> { (0..k).map(|_| NeumaierSum::new()).collect() };
    let mut mined = sums(tt);
    let mut dest_t = sums(tt * nd);
    let mut mined_m = sums(tt * na);
    let mut dest_m = sums(tt * nd * na);
    let mut cash = sums(tt);
    for i in 0..period.len() {
        if period[i] < 0 {
            continue;
        }
        let t = period[i] as usize;
        let d = destination[i] as usize;
        mined[t].add(tonnes[i]);
        dest_t[t * nd + d].add(tonnes[i]);
        cash[t].add(value[i]);
        for (a, col) in cols.iter().enumerate() {
            let m = tonnes[i] * col[i];
            mined_m[t * na + a].add(m);
            dest_m[(t * nd + d) * na + a].add(m);
        }
    }
    let total =
        |v: Vec<NeumaierSum>| -> Vec<f64> { v.into_iter().map(NeumaierSum::total).collect() };
    let cash_flow = total(cash);
    let discounted_cash_flow = cash_flow.iter().zip(discount).map(|(c, d)| c * d).collect();
    PeriodSummary {
        num_periods: tt,
        destination_names: destination_names.to_vec(),
        attributes: attributes.keys().cloned().collect(),
        mined_tonnes: total(mined),
        destination_tonnes: total(dest_t),
        mined_metal: total(mined_m),
        destination_metal: total(dest_m),
        cash_flow,
        discounted_cash_flow,
    }
}

fn residual(a: f64, b: f64) -> f64 {
    (a - b).abs() / a.abs().max(b.abs()).max(1.0)
}

/// Checks that, in every period, mined tonnes and metal equal the sum over destinations, and
/// that over the horizon they equal the reserves of the mined blocks, within `1e-9`
/// relative. Returns the largest relative residual.
pub fn verify_mass_and_metal_balance(
    period: &[i32],
    destination: &[i32],
    tonnes: &[f64],
    attributes: &BTreeMap<String, Vec<f64>>,
    num_destinations: usize,
    num_periods: usize,
) -> Result<f64> {
    let fail = |msg: String| SchedulingError::SolverError(format!("mass balance: {msg}"));
    for (i, (&p, &d)) in period.iter().zip(destination).enumerate() {
        if p >= num_periods as i32 || p < -1 {
            return Err(fail(format!("block {i} has period {p}")));
        }
        if (p >= 0) != (d >= 0) || d >= num_destinations as i32 {
            return Err(fail(format!("block {i} in period {p} has destination {d}")));
        }
    }
    let names: Vec<String> = (0..num_destinations).map(|d| d.to_string()).collect();
    let zero = vec![0.0; tonnes.len()];
    let ones = vec![1.0; num_periods];
    let s = summarize_periods(
        period,
        destination,
        tonnes,
        attributes,
        &zero,
        &names,
        &ones,
    );
    let na = attributes.len();
    let mut worst: f64 = 0.0;
    let mut check = |what: String, a: f64, b: f64| -> Result<()> {
        let r = residual(a, b);
        worst = worst.max(r);
        if r > 1e-9 {
            return Err(fail(format!("{what}: {a} against {b}")));
        }
        Ok(())
    };
    let mut horizon_tonnes = NeumaierSum::new();
    for t in 0..num_periods {
        let mut routed = NeumaierSum::new();
        for d in 0..num_destinations {
            routed.add(s.destination_tonnes[t * num_destinations + d]);
        }
        check(
            format!("tonnes in period {t}"),
            s.mined_tonnes[t],
            routed.total(),
        )?;
        horizon_tonnes.add(s.mined_tonnes[t]);
        for a in 0..na {
            let mut routed = NeumaierSum::new();
            for d in 0..num_destinations {
                routed.add(s.destination_metal[(t * num_destinations + d) * na + a]);
            }
            check(
                format!("metal {:?} in period {t}", s.attributes[a]),
                s.mined_metal[t * na + a],
                routed.total(),
            )?;
        }
    }
    let mut reserve = NeumaierSum::new();
    for (i, &p) in period.iter().enumerate() {
        if p >= 0 {
            reserve.add(tonnes[i]);
        }
    }
    check(
        "tonnes over the horizon".into(),
        horizon_tonnes.total(),
        reserve.total(),
    )?;
    for (a, (name, col)) in attributes.iter().enumerate() {
        let mut reserve = NeumaierSum::new();
        let mut mined = NeumaierSum::new();
        for (i, &p) in period.iter().enumerate() {
            if p >= 0 {
                reserve.add(tonnes[i] * col[i]);
            }
        }
        for t in 0..num_periods {
            mined.add(s.mined_metal[t * na + a]);
        }
        check(
            format!("metal {name:?} over the horizon"),
            mined.total(),
            reserve.total(),
        )?;
    }
    Ok(worst)
}
