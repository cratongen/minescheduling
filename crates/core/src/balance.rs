//! Period summaries and the mass and metal balance invariant every schedule must pass.

use std::collections::BTreeMap;

use mineplanning_core::NeumaierSum;
use rayon::prelude::*;

use crate::error::{Result, SchedulingError};

const BALANCE_CHUNK: usize = 32_768;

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

struct SummaryChunk {
    mined: Vec<NeumaierSum>,
    dest_t: Vec<NeumaierSum>,
    mined_m: Vec<NeumaierSum>,
    dest_m: Vec<NeumaierSum>,
    cash: Vec<NeumaierSum>,
}

fn summarize_range(
    range: std::ops::Range<usize>,
    period: &[i32],
    destination: &[i32],
    tonnes: &[f64],
    cols: &[&[f64]],
    value: &[f64],
    tt: usize,
    nd: usize,
) -> SummaryChunk {
    let na = cols.len();
    let mut mined = vec![NeumaierSum::new(); tt];
    let mut dest_t = vec![NeumaierSum::new(); tt * nd];
    let mut mined_m = vec![NeumaierSum::new(); tt * na];
    let mut dest_m = vec![NeumaierSum::new(); tt * nd * na];
    let mut cash = vec![NeumaierSum::new(); tt];
    for i in range {
        let p = period[i];
        if p < 0 {
            continue;
        }
        let (t, d) = (p as usize, destination[i] as usize);
        let ti = tonnes[i];
        mined[t].add(ti);
        dest_t[t * nd + d].add(ti);
        cash[t].add(value[i]);
        let td = t * nd + d;
        for (a, col) in cols.iter().enumerate() {
            let m = ti * col[i];
            mined_m[t * na + a].add(m);
            dest_m[td * na + a].add(m);
        }
    }
    SummaryChunk {
        mined,
        dest_t,
        mined_m,
        dest_m,
        cash,
    }
}

fn merge_neumaier(dst: &mut [NeumaierSum], src: &[NeumaierSum]) {
    for (d, s) in dst.iter_mut().zip(src) {
        d.add(s.total());
    }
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
    let n = period.len();
    let tt = discount.len();
    let nd = destination_names.len();
    let na = attributes.len();
    let cols: Vec<&[f64]> = attributes.values().map(Vec::as_slice).collect();
    let merged = if n <= BALANCE_CHUNK {
        summarize_range(0..n, period, destination, tonnes, &cols, value, tt, nd)
    } else {
        let n_chunks = n.div_ceil(BALANCE_CHUNK);
        let chunks: Vec<SummaryChunk> = (0..n_chunks)
            .into_par_iter()
            .map(|c| {
                let start = c * BALANCE_CHUNK;
                let end = (start + BALANCE_CHUNK).min(n);
                summarize_range(
                    start..end,
                    period,
                    destination,
                    tonnes,
                    &cols,
                    value,
                    tt,
                    nd,
                )
            })
            .collect();
        let mut acc = SummaryChunk {
            mined: vec![NeumaierSum::new(); tt],
            dest_t: vec![NeumaierSum::new(); tt * nd],
            mined_m: vec![NeumaierSum::new(); tt * na],
            dest_m: vec![NeumaierSum::new(); tt * nd * na],
            cash: vec![NeumaierSum::new(); tt],
        };
        for chunk in chunks {
            merge_neumaier(&mut acc.mined, &chunk.mined);
            merge_neumaier(&mut acc.dest_t, &chunk.dest_t);
            merge_neumaier(&mut acc.mined_m, &chunk.mined_m);
            merge_neumaier(&mut acc.dest_m, &chunk.dest_m);
            merge_neumaier(&mut acc.cash, &chunk.cash);
        }
        acc
    };
    let total = |v: Vec<NeumaierSum>| v.into_iter().map(NeumaierSum::total).collect::<Vec<_>>();
    let cash_flow = total(merged.cash);
    let discounted_cash_flow = cash_flow.iter().zip(discount).map(|(c, d)| c * d).collect();
    PeriodSummary {
        num_periods: tt,
        destination_names: destination_names.to_vec(),
        attributes: attributes.keys().cloned().collect(),
        mined_tonnes: total(merged.mined),
        destination_tonnes: total(merged.dest_t),
        mined_metal: total(merged.mined_m),
        destination_metal: total(merged.dest_m),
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

struct VerifyChunk {
    mined: Vec<NeumaierSum>,
    dest_t: Vec<NeumaierSum>,
    mined_m: Vec<NeumaierSum>,
    dest_m: Vec<NeumaierSum>,
    horizon_tonnes: NeumaierSum,
    horizon_metal: Vec<NeumaierSum>,
}

#[allow(clippy::too_many_arguments)]
fn verify_range(
    range: std::ops::Range<usize>,
    period: &[i32],
    destination: &[i32],
    tonnes: &[f64],
    attr_names: &[&str],
    cols: &[&[f64]],
    nd: usize,
    tt: usize,
) -> Result<VerifyChunk> {
    let fail = |msg: String| SchedulingError::SolverError(format!("mass balance: {msg}"));
    let na = cols.len();
    let mut mined = vec![NeumaierSum::new(); tt];
    let mut dest_t = vec![NeumaierSum::new(); tt * nd];
    let mut mined_m = vec![NeumaierSum::new(); tt * na];
    let mut dest_m = vec![NeumaierSum::new(); tt * nd * na];
    let mut horizon_tonnes = NeumaierSum::new();
    let mut horizon_metal = vec![NeumaierSum::new(); na];
    for i in range {
        let p = period[i];
        let d = destination[i];
        if p >= tt as i32 || p < -1 {
            return Err(fail(format!("block {i} has period {p}")));
        }
        if (p >= 0) != (d >= 0) || d >= nd as i32 {
            return Err(fail(format!("block {i} in period {p} has destination {d}")));
        }
        if p < 0 {
            continue;
        }
        let ti = tonnes[i];
        if !ti.is_finite() {
            return Err(fail(format!("block {i} has non-finite tonnes {ti}")));
        }
        let (tu, du) = (p as usize, d as usize);
        mined[tu].add(ti);
        dest_t[tu * nd + du].add(ti);
        horizon_tonnes.add(ti);
        let td = tu * nd + du;
        for a in 0..na {
            let g = cols[a][i];
            if !g.is_finite() {
                return Err(fail(format!(
                    "block {i} has non-finite attribute {:?} = {g}",
                    attr_names[a]
                )));
            }
            let m = ti * g;
            mined_m[tu * na + a].add(m);
            dest_m[td * na + a].add(m);
            horizon_metal[a].add(m);
        }
    }
    Ok(VerifyChunk {
        mined,
        dest_t,
        mined_m,
        dest_m,
        horizon_tonnes,
        horizon_metal,
    })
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
    let n = period.len();
    if destination.len() != n || tonnes.len() != n {
        return Err(fail(
            "period, destination, and tonnes lengths disagree".into(),
        ));
    }
    for (name, col) in attributes {
        if col.len() != n {
            return Err(fail(format!(
                "attribute {name:?} has {} entries; expected {n}",
                col.len()
            )));
        }
    }
    let attr_names: Vec<&str> = attributes.keys().map(String::as_str).collect();
    let cols: Vec<&[f64]> = attributes.values().map(Vec::as_slice).collect();
    let na = cols.len();
    let merged = if n <= BALANCE_CHUNK {
        verify_range(
            0..n,
            period,
            destination,
            tonnes,
            &attr_names,
            &cols,
            num_destinations,
            num_periods,
        )?
    } else {
        let n_chunks = n.div_ceil(BALANCE_CHUNK);
        let chunks: Vec<Result<VerifyChunk>> = (0..n_chunks)
            .into_par_iter()
            .map(|c| {
                let start = c * BALANCE_CHUNK;
                let end = (start + BALANCE_CHUNK).min(n);
                verify_range(
                    start..end,
                    period,
                    destination,
                    tonnes,
                    &attr_names,
                    &cols,
                    num_destinations,
                    num_periods,
                )
            })
            .collect();
        let mut acc = VerifyChunk {
            mined: vec![NeumaierSum::new(); num_periods],
            dest_t: vec![NeumaierSum::new(); num_periods * num_destinations],
            mined_m: vec![NeumaierSum::new(); num_periods * na],
            dest_m: vec![NeumaierSum::new(); num_periods * num_destinations * na],
            horizon_tonnes: NeumaierSum::new(),
            horizon_metal: vec![NeumaierSum::new(); na],
        };
        for chunk in chunks {
            let chunk = chunk?;
            merge_neumaier(&mut acc.mined, &chunk.mined);
            merge_neumaier(&mut acc.dest_t, &chunk.dest_t);
            merge_neumaier(&mut acc.mined_m, &chunk.mined_m);
            merge_neumaier(&mut acc.dest_m, &chunk.dest_m);
            acc.horizon_tonnes.add(chunk.horizon_tonnes.total());
            merge_neumaier(&mut acc.horizon_metal, &chunk.horizon_metal);
        }
        acc
    };
    let mined_tonnes: Vec<f64> = merged.mined.into_iter().map(NeumaierSum::total).collect();
    let dest_tonnes: Vec<f64> = merged.dest_t.into_iter().map(NeumaierSum::total).collect();
    let mined_metal: Vec<f64> = merged.mined_m.into_iter().map(NeumaierSum::total).collect();
    let dest_metal: Vec<f64> = merged.dest_m.into_iter().map(NeumaierSum::total).collect();
    let horizon_tonnes = merged.horizon_tonnes.total();
    let horizon_metal: Vec<f64> = merged
        .horizon_metal
        .into_iter()
        .map(NeumaierSum::total)
        .collect();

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
        let routed =
            sum_neumaier((0..num_destinations).map(|d| dest_tonnes[t * num_destinations + d]));
        check(format!("tonnes in period {t}"), mined_tonnes[t], routed)?;
        for a in 0..na {
            let routed = sum_neumaier(
                (0..num_destinations).map(|d| dest_metal[(t * num_destinations + d) * na + a]),
            );
            check(
                format!("metal {:?} in period {t}", attr_names[a]),
                mined_metal[t * na + a],
                routed,
            )?;
        }
    }
    check(
        "tonnes over the horizon".into(),
        sum_neumaier(mined_tonnes.iter().copied()),
        horizon_tonnes,
    )?;
    for (a, &name) in attr_names.iter().enumerate() {
        check(
            format!("metal {name:?} over the horizon"),
            sum_neumaier((0..num_periods).map(|t| mined_metal[t * na + a])),
            horizon_metal[a],
        )?;
    }
    Ok(worst)
}
