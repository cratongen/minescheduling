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
    let mut mined = vec![NeumaierSum::new(); tt];
    let mut dest_t = vec![NeumaierSum::new(); tt * nd];
    let mut mined_m = vec![NeumaierSum::new(); tt * na];
    let mut dest_m = vec![NeumaierSum::new(); tt * nd * na];
    let mut cash = vec![NeumaierSum::new(); tt];
    for i in 0..period.len() {
        if period[i] < 0 {
            continue;
        }
        let (t, d) = (period[i] as usize, destination[i] as usize);
        mined[t].add(tonnes[i]);
        dest_t[t * nd + d].add(tonnes[i]);
        cash[t].add(value[i]);
        for (a, col) in cols.iter().enumerate() {
            let m = tonnes[i] * col[i];
            mined_m[t * na + a].add(m);
            dest_m[(t * nd + d) * na + a].add(m);
        }
    }
    let total = |v: Vec<NeumaierSum>| v.into_iter().map(NeumaierSum::total).collect::<Vec<_>>();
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

/// Relative error `|a - b| / max(|a|, |b|, 1)`, or `+inf` if either input is non-finite.
pub fn rel_err(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return f64::INFINITY;
    }
    (a - b).abs() / a.abs().max(b.abs()).max(1.0)
}

fn sum_neumaier(iter: impl Iterator<Item = f64>) -> f64 {
    let mut s = NeumaierSum::new();
    for v in iter {
        s.add(v);
    }
    s.total()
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
    if destination.len() != period.len() || tonnes.len() != period.len() {
        return Err(fail(
            "period, destination, and tonnes lengths disagree".into(),
        ));
    }
    for (name, col) in attributes {
        if col.len() != period.len() {
            return Err(fail(format!(
                "attribute {name:?} has {} entries; expected {}",
                col.len(),
                period.len()
            )));
        }
    }
    for (i, (&p, &d)) in period.iter().zip(destination).enumerate() {
        if p >= num_periods as i32 || p < -1 {
            return Err(fail(format!("block {i} has period {p}")));
        }
        if (p >= 0) != (d >= 0) || d >= num_destinations as i32 {
            return Err(fail(format!("block {i} in period {p} has destination {d}")));
        }
        if p >= 0 && !tonnes[i].is_finite() {
            return Err(fail(format!(
                "block {i} has non-finite tonnes {}",
                tonnes[i]
            )));
        }
        if p >= 0 {
            for (name, col) in attributes {
                if !col[i].is_finite() {
                    return Err(fail(format!(
                        "block {i} has non-finite attribute {name:?} = {}",
                        col[i]
                    )));
                }
            }
        }
    }
    let names: Vec<String> = (0..num_destinations).map(|d| d.to_string()).collect();
    let s = summarize_periods(
        period,
        destination,
        tonnes,
        attributes,
        &vec![0.0; tonnes.len()],
        &names,
        &vec![1.0; num_periods],
    );
    let na = attributes.len();
    let mut worst: f64 = 0.0;
    let mut check = |what: String, a: f64, b: f64| -> Result<()> {
        if !a.is_finite() || !b.is_finite() {
            return Err(fail(format!("{what}: non-finite value {a} against {b}")));
        }
        let r = rel_err(a, b);
        if !(r <= 1e-9) {
            return Err(fail(format!("{what}: {a} against {b}")));
        }
        worst = worst.max(r);
        Ok(())
    };
    for t in 0..num_periods {
        let routed = sum_neumaier(
            (0..num_destinations).map(|d| s.destination_tonnes[t * num_destinations + d]),
        );
        check(format!("tonnes in period {t}"), s.mined_tonnes[t], routed)?;
        for a in 0..na {
            let routed = sum_neumaier(
                (0..num_destinations)
                    .map(|d| s.destination_metal[(t * num_destinations + d) * na + a]),
            );
            check(
                format!("metal {:?} in period {t}", s.attributes[a]),
                s.mined_metal[t * na + a],
                routed,
            )?;
        }
    }
    let mined = |i: usize| period[i] >= 0;
    check(
        "tonnes over the horizon".into(),
        sum_neumaier(s.mined_tonnes.iter().copied()),
        sum_neumaier((0..period.len()).filter(|&i| mined(i)).map(|i| tonnes[i])),
    )?;
    for (a, (name, col)) in attributes.iter().enumerate() {
        check(
            format!("metal {name:?} over the horizon"),
            sum_neumaier((0..num_periods).map(|t| s.mined_metal[t * na + a])),
            sum_neumaier(
                (0..period.len())
                    .filter(|&i| mined(i))
                    .map(|i| tonnes[i] * col[i]),
            ),
        )?;
    }
    Ok(worst)
}
