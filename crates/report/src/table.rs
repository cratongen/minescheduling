//! Period summary columns and the balance check.

use std::collections::{BTreeMap, HashSet};

use mineplanning_core::NeumaierSum;
use minescheduling_core::balance::rel_err;
use minescheduling_core::error::{
    check_all_finite, check_all_nonneg, check_len, check_nonneg, invalid,
};
use minescheduling_core::{Result, SchedulingError, impl_json};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Relative tolerance of the mass, metal, and inventory balances.
pub const BALANCE_TOL: f64 = 1e-9;

/// Minimum flow/block count to fan out across Rayon threads with deterministic fixed chunks.
const PARALLEL_THRESHOLD: usize = 16_384;
/// Fixed chunk size for deterministic thread-count-independent parallel reduction.
const CHUNK_SIZE: usize = 8_192;

/// A destination as the report sees it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReportDestination {
    pub name: String,
    pub processing: bool,
    pub metal_attribute: Option<String>,
    pub recovery: f64,
}

/// Flows of one schedule over `T` periods.
///
/// Flow `f` moves `flow_tonnes[f]` and `flow_metal[f * A + a]` in period `flow_period[f]`
/// from `flow_source[f]` (-1 the pit, `k` stockpile `k`) to `flow_sink[f]` (`d < D` a
/// destination, `D + k` stockpile `k`). `mined_tonnes` and `mined_metal[t * A + a]` are
/// the schedule's own mined totals, and `stockpile_bin_closing[k][j * T + t]` the closing
/// inventory of bin `j` of stockpile `k`. Inventories open at zero.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReportInput {
    pub labels: Vec<String>,
    pub duration_years: Vec<f64>,
    pub discount: Vec<f64>,
    pub destinations: Vec<ReportDestination>,
    pub stockpiles: Vec<String>,
    pub attributes: Vec<String>,
    pub flow_period: Vec<u32>,
    pub flow_source: Vec<i32>,
    pub flow_sink: Vec<u32>,
    pub flow_tonnes: Vec<f64>,
    pub flow_metal: Vec<f64>,
    pub mined_tonnes: Vec<f64>,
    pub mined_metal: Vec<f64>,
    pub stockpile_bin_closing: Vec<Vec<f64>>,
    pub cash_flow: Vec<f64>,
    /// NaN when the schedule has no bound.
    pub lp_upper_bound: f64,
    /// Further per-period columns appended as given (scenario quantiles, CVaR).
    #[serde(default)]
    pub extra: Vec<(String, Vec<f64>)>,
}

/// Zero-copy borrowed view of [`ReportInput`].
#[derive(Clone, Debug)]
pub struct ReportInputView<'a> {
    pub labels: &'a [String],
    pub duration_years: &'a [f64],
    pub discount: &'a [f64],
    pub destinations: &'a [ReportDestination],
    pub stockpiles: &'a [String],
    pub attributes: &'a [String],
    pub flow_period: &'a [u32],
    pub flow_source: &'a [i32],
    pub flow_sink: &'a [u32],
    pub flow_tonnes: &'a [f64],
    pub flow_metal: &'a [f64],
    pub mined_tonnes: &'a [f64],
    pub mined_metal: &'a [f64],
    pub stockpile_bin_closing: &'a [&'a [f64]],
    pub cash_flow: &'a [f64],
    /// NaN when the schedule has no bound.
    pub lp_upper_bound: f64,
    /// Further per-period columns appended as given (scenario quantiles, CVaR).
    pub extra: &'a [(&'a str, &'a [f64])],
}

/// Named per-period columns in a fixed order, their units, and the worst balance error.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PeriodReport {
    pub labels: Vec<String>,
    pub columns: Vec<(String, Vec<f64>)>,
    pub units: BTreeMap<String, String>,
    pub balance_error: f64,
}

impl PeriodReport {
    pub fn column(&self, name: &str) -> Option<&[f64]> {
        self.columns
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_slice())
    }
}

impl_json!(PeriodReport, "PeriodReport");

struct FlowAccum {
    pit_t: Vec<NeumaierSum>,
    pit_m: Vec<NeumaierSum>,
    ore: Vec<NeumaierSum>,
    waste: Vec<NeumaierSum>,
    feed: Vec<NeumaierSum>,
    feed_m: Vec<NeumaierSum>,
    inflow: Vec<NeumaierSum>,
    reclaim: Vec<NeumaierSum>,
}

impl FlowAccum {
    fn new(tt: usize, nd: usize, nk: usize, na: usize) -> Self {
        Self {
            pit_t: vec![NeumaierSum::new(); tt],
            pit_m: vec![NeumaierSum::new(); tt * na],
            ore: vec![NeumaierSum::new(); tt],
            waste: vec![NeumaierSum::new(); tt],
            feed: vec![NeumaierSum::new(); tt * nd],
            feed_m: vec![NeumaierSum::new(); tt * nd * na],
            inflow: vec![NeumaierSum::new(); tt * nk],
            reclaim: vec![NeumaierSum::new(); tt * nk],
        }
    }

    fn merge_slice(dst: &mut [NeumaierSum], src: &[NeumaierSum]) {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            let v = s.total();
            if v != 0.0 {
                d.add(v);
            }
        }
    }

    fn merge_from(&mut self, other: &Self) {
        Self::merge_slice(&mut self.pit_t, &other.pit_t);
        Self::merge_slice(&mut self.pit_m, &other.pit_m);
        Self::merge_slice(&mut self.ore, &other.ore);
        Self::merge_slice(&mut self.waste, &other.waste);
        Self::merge_slice(&mut self.feed, &other.feed);
        Self::merge_slice(&mut self.feed_m, &other.feed_m);
        Self::merge_slice(&mut self.inflow, &other.inflow);
        Self::merge_slice(&mut self.reclaim, &other.reclaim);
    }
}

fn check_header(
    labels: &[String],
    duration_years: &[f64],
    discount: &[f64],
    destinations: &[ReportDestination],
    stockpiles: &[String],
    attributes: &[String],
    mined_tonnes: &[f64],
    mined_metal: &[f64],
    stockpile_bin_closing: &[&[f64]],
    cash_flow: &[f64],
) -> Result<(usize, usize, usize, usize)> {
    let (tt, nd, nk, na) = (
        labels.len(),
        destinations.len(),
        stockpiles.len(),
        attributes.len(),
    );
    if tt == 0 {
        return Err(invalid("a report needs at least one period"));
    }
    for (what, len, want) in [
        ("duration_years", duration_years.len(), tt),
        ("discount", discount.len(), tt),
        ("mined_tonnes", mined_tonnes.len(), tt),
        ("mined_metal", mined_metal.len(), tt * na),
        ("cash_flow", cash_flow.len(), tt),
        ("stockpile_bin_closing", stockpile_bin_closing.len(), nk),
    ] {
        check_len(len, want, what)?;
    }
    check_all_finite(mined_tonnes, "mined_tonnes")?;
    check_all_finite(mined_metal, "mined_metal")?;
    for (k, bins) in stockpile_bin_closing.iter().enumerate() {
        if bins.is_empty() || !bins.len().is_multiple_of(tt) {
            return Err(invalid(format!(
                "closing inventory of stockpile {k} has {} entries, not a positive multiple of {tt}",
                bins.len()
            )));
        }
        check_all_nonneg(bins, &format!("stockpile_bin_closing[{k}]"))?;
    }
    for d in destinations {
        if let Some(a) = &d.metal_attribute
            && !attributes.contains(a)
        {
            return Err(SchedulingError::MissingColumn(format!(
                "destination {:?} recovers attribute {a:?}, which the report does not carry",
                d.name
            )));
        }
    }
    Ok((tt, nd, nk, na))
}

#[allow(clippy::too_many_arguments)]
fn accumulate_flow_range(
    start: usize,
    end: usize,
    tt: usize,
    nd: usize,
    nk: usize,
    na: usize,
    destinations: &[ReportDestination],
    flow_period: &[u32],
    flow_source: &[i32],
    flow_sink: &[u32],
    flow_tonnes: &[f64],
    flow_metal: &[f64],
) -> Result<FlowAccum> {
    let mut acc = FlowAccum::new(tt, nd, nk, na);
    for f in start..end {
        let (t, src, sink) = (
            flow_period[f] as usize,
            flow_source[f],
            flow_sink[f] as usize,
        );
        if t >= tt || sink >= nd + nk || src < -1 || src >= nk as i32 {
            return Err(invalid(format!(
                "flow {f} (period {t}, source {src}, sink {sink}) is out of range"
            )));
        }
        if src >= 0 && sink >= nd {
            return Err(invalid(format!(
                "flow {f} moves stockpile material into a stockpile"
            )));
        }
        let tonnes = flow_tonnes[f];
        check_nonneg(tonnes, &format!("flow_tonnes[{f}]"))?;
        let metal = &flow_metal[f * na..(f + 1) * na];
        for (a, &m) in metal.iter().enumerate() {
            if !m.is_finite() {
                return Err(invalid(format!(
                    "flow_metal[{}] must be finite",
                    f * na + a
                )));
            }
        }
        if src < 0 {
            acc.pit_t[t].add(tonnes);
            let pm = &mut acc.pit_m[t * na..(t + 1) * na];
            for a in 0..na {
                pm[a].add(metal[a]);
            }
        } else {
            acc.reclaim[t * nk + src as usize].add(tonnes);
        }
        if sink < nd {
            acc.feed[t * nd + sink].add(tonnes);
            let fm = &mut acc.feed_m[(t * nd + sink) * na..(t * nd + sink + 1) * na];
            for a in 0..na {
                fm[a].add(metal[a]);
            }
            if src < 0 {
                if destinations[sink].processing {
                    acc.ore[t].add(tonnes);
                } else {
                    acc.waste[t].add(tonnes);
                }
            }
        } else {
            acc.inflow[t * nk + sink - nd].add(tonnes);
        }
    }
    Ok(acc)
}

#[allow(clippy::too_many_arguments)]
fn finalize_report(
    labels: &[String],
    duration_years: &[f64],
    discount: &[f64],
    destinations: &[ReportDestination],
    stockpiles: &[String],
    attributes: &[String],
    acc: FlowAccum,
    mined_tonnes: &[f64],
    mined_metal: &[f64],
    stockpile_bin_closing: &[&[f64]],
    cash_flow: &[f64],
    lp_upper_bound: f64,
    extra: &[(&str, &[f64])],
) -> Result<PeriodReport> {
    let (tt, nd, nk, na) = (
        labels.len(),
        destinations.len(),
        stockpiles.len(),
        attributes.len(),
    );
    let total = |v: Vec<NeumaierSum>| v.into_iter().map(NeumaierSum::total).collect::<Vec<_>>();
    let (pit_t, pit_m, ore, waste) = (
        total(acc.pit_t),
        total(acc.pit_m),
        total(acc.ore),
        total(acc.waste),
    );
    let (feed, feed_m, inflow, reclaim) = (
        total(acc.feed),
        total(acc.feed_m),
        total(acc.inflow),
        total(acc.reclaim),
    );

    let mut worst = 0.0f64;
    let mut check_bal = |e: f64, msg: &dyn Fn() -> String| -> Result<()> {
        if !e.is_finite() || e > BALANCE_TOL {
            return Err(SchedulingError::SolverError(msg()));
        }
        worst = worst.max(e);
        Ok(())
    };
    for t in 0..tt {
        check_bal(rel_err(mined_tonnes[t], pit_t[t]), &|| {
            format!(
                "period {t} mines {} t but its flows leave the pit with {} t",
                mined_tonnes[t], pit_t[t]
            )
        })?;
        for a in 0..na {
            check_bal(rel_err(mined_metal[t * na + a], pit_m[t * na + a]), &|| {
                format!(
                    "period {t} mines {} of {} metal but its flows carry {}",
                    mined_metal[t * na + a],
                    attributes[a],
                    pit_m[t * na + a]
                )
            })?;
        }
    }
    let mut closing = vec![vec![0.0; tt]; nk];
    for k in 0..nk {
        let bins = stockpile_bin_closing[k];
        let nj = bins.len() / tt;
        for t in 0..tt {
            closing[k][t] = (0..nj).map(|j| bins[j * tt + t]).sum();
            let open = if t == 0 { 0.0 } else { closing[k][t - 1] };
            let expect = open + inflow[t * nk + k] - reclaim[t * nk + k];
            let scale = open.max(inflow[t * nk + k]).max(closing[k][t]).max(1.0);
            check_bal((closing[k][t] - expect).abs() / scale, &|| {
                format!(
                    "stockpile {:?} closes period {t} with {} t; opening plus inflow minus reclaim is {expect} t",
                    stockpiles[k], closing[k][t]
                )
            })?;
        }
    }

    // Pre-index recovering destinations per attribute (avoids string comparisons per period).
    let mut rec_dests: Vec<Vec<(usize, f64)>> = vec![Vec::new(); na];
    for (d, dest) in destinations.iter().enumerate() {
        if dest.processing
            && let Some(attr) = dest.metal_attribute.as_deref()
            && let Some(a) = attributes.iter().position(|n| n == attr)
        {
            rec_dests[a].push((d, dest.recovery));
        }
    }

    let mut cols: Vec<(String, Vec<f64>)> =
        Vec::with_capacity(10 + nd + nd * na + 2 * na + 4 * nk + extra.len());
    let mut units = BTreeMap::new();
    let mut push = |name: String, values: Vec<f64>, unit: Option<&str>| {
        if let Some(u) = unit {
            units.insert(name.clone(), u.to_string());
        }
        cols.push((name, values));
    };
    push(
        "period_index".into(),
        (0..tt).map(|t| t as f64).collect(),
        None,
    );
    push("duration_years".into(), duration_years.to_vec(), Some("yr"));
    push("discount_factor".into(), discount.to_vec(), None);
    push("mined_tonnes".into(), mined_tonnes.to_vec(), Some("t"));
    push("ore_mined_tonnes".into(), ore, Some("t"));
    push("waste_mined_tonnes".into(), waste, Some("t"));
    for (d, dest) in destinations.iter().enumerate() {
        push(
            format!("{}_tonnes", dest.name),
            (0..tt).map(|t| feed[t * nd + d]).collect(),
            Some("t"),
        );
    }
    for (d, dest) in destinations
        .iter()
        .enumerate()
        .filter(|(_, d)| d.processing)
    {
        for (a, attr) in attributes.iter().enumerate() {
            let g = (0..tt)
                .map(|t| {
                    let f = feed[t * nd + d];
                    if f > 1e-9 {
                        feed_m[(t * nd + d) * na + a] / f
                    } else {
                        f64::NAN
                    }
                })
                .collect();
            push(format!("{}_{attr}_grade", dest.name), g, None);
        }
    }
    for (a, attr) in attributes.iter().enumerate() {
        push(
            format!("mined_{attr}_metal"),
            (0..tt).map(|t| mined_metal[t * na + a]).collect(),
            None,
        );
        let rd = &rec_dests[a];
        let rec = (0..tt)
            .map(|t| {
                rd.iter()
                    .map(|&(d, recovery)| recovery * feed_m[(t * nd + d) * na + a])
                    .sum()
            })
            .collect();
        push(format!("recovered_{attr}_metal"), rec, None);
    }
    for (k, name) in stockpiles.iter().enumerate() {
        push(
            format!("{name}_inflow_tonnes"),
            (0..tt).map(|t| inflow[t * nk + k]).collect(),
            Some("t"),
        );
        push(
            format!("{name}_reclaim_tonnes"),
            (0..tt).map(|t| reclaim[t * nk + k]).collect(),
            Some("t"),
        );
        push(
            format!("{name}_closing_tonnes"),
            closing[k].clone(),
            Some("t"),
        );
        let bins = stockpile_bin_closing[k];
        for j in 0..bins.len() / tt {
            push(
                format!("{name}_bin{j}_closing_tonnes"),
                bins[j * tt..(j + 1) * tt].to_vec(),
                Some("t"),
            );
        }
    }
    let dcf: Vec<f64> = (0..tt).map(|t| cash_flow[t] * discount[t]).collect();
    let mut npv = NeumaierSum::new();
    let cum = dcf
        .iter()
        .map(|&v| {
            npv.add(v);
            npv.total()
        })
        .collect();
    push("cash_flow".into(), cash_flow.to_vec(), None);
    push("discounted_cash_flow".into(), dcf, None);
    push("cumulative_npv".into(), cum, None);
    push("lp_upper_bound".into(), vec![lp_upper_bound; tt], None);
    for &(name, values) in extra {
        check_len(values.len(), tt, &format!("extra column {name:?}"))?;
        push(name.to_string(), values.to_vec(), None);
    }
    let mut seen = HashSet::with_capacity(cols.len());
    for (name, _) in &cols {
        if !seen.insert(name.as_str()) {
            return Err(invalid(format!(
                "two report columns are named {name:?}; rename a destination, stockpile, or attribute"
            )));
        }
    }
    Ok(PeriodReport {
        labels: labels.to_vec(),
        columns: cols,
        units,
        balance_error: worst,
    })
}

/// Zero-copy period summary of a borrowed [`ReportInputView`].
///
/// Fuses flow validation with deterministic fixed-chunk parallel accumulation when
/// `flow_period.len() >= 16_384`, merging [`NeumaierSum`] accumulators in ascending chunk
/// order so results are bit-identical regardless of thread count.
pub fn summarize_view(inp: &ReportInputView<'_>) -> Result<PeriodReport> {
    let (tt, nd, nk, na) = check_header(
        inp.labels,
        inp.duration_years,
        inp.discount,
        inp.destinations,
        inp.stockpiles,
        inp.attributes,
        inp.mined_tonnes,
        inp.mined_metal,
        inp.stockpile_bin_closing,
        inp.cash_flow,
    )?;
    let nf = inp.flow_period.len();
    for (what, len, want) in [
        ("flow_source", inp.flow_source.len(), nf),
        ("flow_sink", inp.flow_sink.len(), nf),
        ("flow_tonnes", inp.flow_tonnes.len(), nf),
        ("flow_metal", inp.flow_metal.len(), nf * na),
    ] {
        check_len(len, want, what)?;
    }

    let acc = if nf < PARALLEL_THRESHOLD {
        accumulate_flow_range(
            0,
            nf,
            tt,
            nd,
            nk,
            na,
            inp.destinations,
            inp.flow_period,
            inp.flow_source,
            inp.flow_sink,
            inp.flow_tonnes,
            inp.flow_metal,
        )?
    } else {
        let num_chunks = nf.div_ceil(CHUNK_SIZE);
        let chunks: Vec<Result<FlowAccum>> = (0..num_chunks)
            .into_par_iter()
            .map(|c| {
                let start = c * CHUNK_SIZE;
                let end = (start + CHUNK_SIZE).min(nf);
                accumulate_flow_range(
                    start,
                    end,
                    tt,
                    nd,
                    nk,
                    na,
                    inp.destinations,
                    inp.flow_period,
                    inp.flow_source,
                    inp.flow_sink,
                    inp.flow_tonnes,
                    inp.flow_metal,
                )
            })
            .collect();
        let mut total = FlowAccum::new(tt, nd, nk, na);
        for chunk in chunks {
            total.merge_from(&chunk?);
        }
        total
    };

    finalize_report(
        inp.labels,
        inp.duration_years,
        inp.discount,
        inp.destinations,
        inp.stockpiles,
        inp.attributes,
        acc,
        inp.mined_tonnes,
        inp.mined_metal,
        inp.stockpile_bin_closing,
        inp.cash_flow,
        inp.lp_upper_bound,
        inp.extra,
    )
}

/// The period summary of a schedule.
///
/// Columns: `period_index`, `duration_years`, `discount_factor`, `mined_tonnes`,
/// `ore_mined_tonnes` and `waste_mined_tonnes` (mined tonnes sent straight to processing and to waste),
/// `<dest>_tonnes` (all feed, reclaim included), `<dest>_<attr>_grade` at processing
/// destinations (NaN without feed), `mined_<attr>_metal`, `recovered_<attr>_metal`
/// (recovery times the metal fed to the destinations that recover that attribute),
/// `<pile>_inflow_tonnes`, `<pile>_reclaim_tonnes`, `<pile>_closing_tonnes`,
/// `<pile>_bin<j>_closing_tonnes`, `cash_flow`, `discounted_cash_flow`,
/// `cumulative_npv`, and `lp_upper_bound` (the same in every row).
///
/// # Errors
///
/// `InvalidInput` for inconsistent lengths, out-of-range flows, or clashing column names;
/// `SolverError` when per period mined tonnes or metal differ from the pit flows, or a
/// stockpile's closing inventory differs from opening plus inflow minus reclaim, by more
/// than 1e-9 relative.
pub fn summarize(inp: &ReportInput) -> Result<PeriodReport> {
    let bin_refs: Vec<&[f64]> = inp
        .stockpile_bin_closing
        .iter()
        .map(Vec::as_slice)
        .collect();
    let extra_refs: Vec<(&str, &[f64])> = inp
        .extra
        .iter()
        .map(|(n, v)| (n.as_str(), v.as_slice()))
        .collect();
    let view = ReportInputView {
        labels: &inp.labels,
        duration_years: &inp.duration_years,
        discount: &inp.discount,
        destinations: &inp.destinations,
        stockpiles: &inp.stockpiles,
        attributes: &inp.attributes,
        flow_period: &inp.flow_period,
        flow_source: &inp.flow_source,
        flow_sink: &inp.flow_sink,
        flow_tonnes: &inp.flow_tonnes,
        flow_metal: &inp.flow_metal,
        mined_tonnes: &inp.mined_tonnes,
        mined_metal: &inp.mined_metal,
        stockpile_bin_closing: &bin_refs,
        cash_flow: &inp.cash_flow,
        lp_upper_bound: inp.lp_upper_bound,
        extra: &extra_refs,
    };
    summarize_view(&view)
}

/// Direct single-pass period summary for an open-pit block schedule (no temporary flow arrays).
#[allow(clippy::too_many_arguments)]
pub fn summarize_openpit_slices(
    labels: &[String],
    duration_years: &[f64],
    discount: &[f64],
    destinations: &[ReportDestination],
    attributes: &[String],
    attr_cols: &[&[f64]],
    tonnes: &[f64],
    period: &[i32],
    destination: &[i32],
    value: &[f64],
    lp_upper_bound: f64,
) -> Result<PeriodReport> {
    let (tt, nd, na) = (labels.len(), destinations.len(), attributes.len());
    let n = tonnes.len();
    if tt == 0 {
        return Err(invalid("a report needs at least one period"));
    }
    check_len(duration_years.len(), tt, "duration_years")?;
    check_len(discount.len(), tt, "discount")?;
    check_len(period.len(), n, "period")?;
    check_len(destination.len(), n, "destination")?;
    check_len(value.len(), n, "value")?;
    check_len(attr_cols.len(), na, "attributes")?;
    for (a, col) in attr_cols.iter().enumerate() {
        check_len(col.len(), n, &format!("attribute {:?}", attributes[a]))?;
    }
    for d in destinations {
        if let Some(a) = &d.metal_attribute
            && !attributes.contains(a)
        {
            return Err(SchedulingError::MissingColumn(format!(
                "destination {:?} recovers attribute {a:?}, which the report does not carry",
                d.name
            )));
        }
    }

    let accum_range = |start: usize,
                       end: usize|
     -> Result<(
        FlowAccum,
        Vec<NeumaierSum>,
        Vec<NeumaierSum>,
        Vec<NeumaierSum>,
    )> {
        let mut acc = FlowAccum::new(tt, nd, 0, na);
        let mut mined_t = vec![NeumaierSum::new(); tt];
        let mut mined_m = vec![NeumaierSum::new(); tt * na];
        let mut cf = vec![NeumaierSum::new(); tt];
        for i in start..end {
            let p = period[i];
            if p < 0 {
                continue;
            }
            let t = p as usize;
            let d_raw = destination[i];
            if t >= tt || d_raw < 0 || d_raw as usize >= nd {
                return Err(invalid(format!(
                    "block {i} (period {t}, destination {d_raw}) is out of range"
                )));
            }
            let d = d_raw as usize;
            let ton = tonnes[i];
            check_nonneg(ton, &format!("tonnes[{i}]"))?;
            let val = value[i];
            if !val.is_finite() {
                return Err(invalid(format!("value[{i}] must be finite")));
            }
            cf[t].add(val);
            mined_t[t].add(ton);
            if ton != 0.0 {
                acc.pit_t[t].add(ton);
                acc.feed[t * nd + d].add(ton);
                if destinations[d].processing {
                    acc.ore[t].add(ton);
                } else {
                    acc.waste[t].add(ton);
                }
                let pm = &mut acc.pit_m[t * na..(t + 1) * na];
                let mm = &mut mined_m[t * na..(t + 1) * na];
                let fm = &mut acc.feed_m[(t * nd + d) * na..(t * nd + d + 1) * na];
                for a in 0..na {
                    let g = attr_cols[a][i];
                    if !g.is_finite() {
                        return Err(invalid(format!(
                            "attribute {:?}[{i}] must be finite",
                            attributes[a]
                        )));
                    }
                    let m = ton * g;
                    mm[a].add(m);
                    pm[a].add(m);
                    fm[a].add(m);
                }
            }
        }
        Ok((acc, mined_t, mined_m, cf))
    };

    let (acc, mined_t, mined_m, cf) = if n < PARALLEL_THRESHOLD {
        accum_range(0, n)?
    } else {
        let num_chunks = n.div_ceil(CHUNK_SIZE);
        let chunks: Vec<_> = (0..num_chunks)
            .into_par_iter()
            .map(|c| {
                let s = c * CHUNK_SIZE;
                accum_range(s, (s + CHUNK_SIZE).min(n))
            })
            .collect();
        let mut acc = FlowAccum::new(tt, nd, 0, na);
        let mut mined_t = vec![NeumaierSum::new(); tt];
        let mut mined_m = vec![NeumaierSum::new(); tt * na];
        let mut cf = vec![NeumaierSum::new(); tt];
        for chunk in chunks {
            let (ca, cmt, cmm, ccf) = chunk?;
            acc.merge_from(&ca);
            FlowAccum::merge_slice(&mut mined_t, &cmt);
            FlowAccum::merge_slice(&mut mined_m, &cmm);
            FlowAccum::merge_slice(&mut cf, &ccf);
        }
        (acc, mined_t, mined_m, cf)
    };

    let mined_tonnes: Vec<f64> = mined_t.into_iter().map(NeumaierSum::total).collect();
    let mined_metal: Vec<f64> = mined_m.into_iter().map(NeumaierSum::total).collect();
    let cash_flow: Vec<f64> = cf.into_iter().map(NeumaierSum::total).collect();
    check_all_finite(&mined_tonnes, "mined_tonnes")?;
    check_all_finite(&mined_metal, "mined_metal")?;

    finalize_report(
        labels,
        duration_years,
        discount,
        destinations,
        &[],
        attributes,
        acc,
        &mined_tonnes,
        &mined_metal,
        &[],
        &cash_flow,
        lp_upper_bound,
        &[],
    )
}

/// Direct single-pass period summary for a stockpile/blending schedule (no temporary flow arrays).
#[allow(clippy::too_many_arguments)]
pub fn summarize_stockpile_slices(
    labels: &[String],
    duration_years: &[f64],
    discount: &[f64],
    destinations: &[ReportDestination],
    stockpiles: &[String],
    attributes: &[String],
    attr_cols: &[&[f64]],
    tonnes: &[f64],
    period: &[i32],
    routing: &[f64],
    max_bins: usize,
    bin_reclaim_tonnes: &[f64],
    bin_closing_tonnes: &[f64],
    mixed_grade: &[f64],
    cash_flow: &[f64],
    lp_upper_bound: f64,
) -> Result<PeriodReport> {
    let (tt, nd, nk, na) = (
        labels.len(),
        destinations.len(),
        stockpiles.len(),
        attributes.len(),
    );
    let n = tonnes.len();
    let nsinks = nd + nk;
    if tt == 0 {
        return Err(invalid("a report needs at least one period"));
    }
    check_len(duration_years.len(), tt, "duration_years")?;
    check_len(discount.len(), tt, "discount")?;
    check_len(cash_flow.len(), tt, "cash_flow")?;
    check_len(period.len(), n, "period")?;
    check_len(routing.len(), n * nsinks, "routing")?;
    check_len(attr_cols.len(), na, "attributes")?;
    for (a, col) in attr_cols.iter().enumerate() {
        check_len(col.len(), n, &format!("attribute {:?}", attributes[a]))?;
    }
    check_len(
        bin_reclaim_tonnes.len(),
        nk * max_bins * nd * tt,
        "bin_reclaim_tonnes",
    )?;
    check_len(
        bin_closing_tonnes.len(),
        nk * max_bins * tt,
        "bin_closing_tonnes",
    )?;
    check_len(mixed_grade.len(), nk * max_bins * tt * na, "mixed_grade")?;
    for d in destinations {
        if let Some(a) = &d.metal_attribute
            && !attributes.contains(a)
        {
            return Err(SchedulingError::MissingColumn(format!(
                "destination {:?} recovers attribute {a:?}, which the report does not carry",
                d.name
            )));
        }
    }

    let accum_range =
        |start: usize, end: usize| -> Result<(FlowAccum, Vec<NeumaierSum>, Vec<NeumaierSum>)> {
            let mut acc = FlowAccum::new(tt, nd, nk, na);
            let mut mined_t = vec![NeumaierSum::new(); tt];
            let mut mined_m = vec![NeumaierSum::new(); tt * na];
            for i in start..end {
                let p = period[i];
                if p < 0 {
                    continue;
                }
                let t = p as usize;
                if t >= tt {
                    return Err(invalid(format!("block {i} period {t} is out of range")));
                }
                let ton = tonnes[i];
                check_nonneg(ton, &format!("tonnes[{i}]"))?;
                mined_t[t].add(ton);
                if ton == 0.0 {
                    continue;
                }
                let mm = &mut mined_m[t * na..(t + 1) * na];
                for a in 0..na {
                    let g = attr_cols[a][i];
                    if !g.is_finite() {
                        return Err(invalid(format!(
                            "attribute {:?}[{i}] must be finite",
                            attributes[a]
                        )));
                    }
                    mm[a].add(ton * g);
                }
                let row = &routing[i * nsinks..(i + 1) * nsinks];
                for (sink, &frac) in row.iter().enumerate() {
                    let w = ton * frac;
                    if w == 0.0 {
                        continue;
                    }
                    check_nonneg(w, &format!("routing flow block {i} sink {sink}"))?;
                    acc.pit_t[t].add(w);
                    let pm = &mut acc.pit_m[t * na..(t + 1) * na];
                    if sink < nd {
                        acc.feed[t * nd + sink].add(w);
                        if destinations[sink].processing {
                            acc.ore[t].add(w);
                        } else {
                            acc.waste[t].add(w);
                        }
                        let fm = &mut acc.feed_m[(t * nd + sink) * na..(t * nd + sink + 1) * na];
                        for a in 0..na {
                            let m = w * attr_cols[a][i];
                            pm[a].add(m);
                            fm[a].add(m);
                        }
                    } else {
                        acc.inflow[t * nk + (sink - nd)].add(w);
                        for a in 0..na {
                            pm[a].add(w * attr_cols[a][i]);
                        }
                    }
                }
            }
            Ok((acc, mined_t, mined_m))
        };

    let (mut acc, mined_t, mined_m) = if n < PARALLEL_THRESHOLD {
        accum_range(0, n)?
    } else {
        let num_chunks = n.div_ceil(CHUNK_SIZE);
        let chunks: Vec<_> = (0..num_chunks)
            .into_par_iter()
            .map(|c| {
                let s = c * CHUNK_SIZE;
                accum_range(s, (s + CHUNK_SIZE).min(n))
            })
            .collect();
        let mut acc = FlowAccum::new(tt, nd, nk, na);
        let mut mined_t = vec![NeumaierSum::new(); tt];
        let mut mined_m = vec![NeumaierSum::new(); tt * na];
        for chunk in chunks {
            let (ca, cmt, cmm) = chunk?;
            acc.merge_from(&ca);
            FlowAccum::merge_slice(&mut mined_t, &cmt);
            FlowAccum::merge_slice(&mut mined_m, &cmm);
        }
        (acc, mined_t, mined_m)
    };

    // Stockpile reclaim flows.
    for k in 0..nk {
        for j in 0..max_bins {
            for d in 0..nd {
                let r_off = ((k * max_bins + j) * nd + d) * tt;
                for t in 0..tt {
                    let r = bin_reclaim_tonnes[r_off + t];
                    if r == 0.0 {
                        continue;
                    }
                    check_nonneg(r, &format!("reclaim[{k},{j},{d},{t}]"))?;
                    acc.reclaim[t * nk + k].add(r);
                    acc.feed[t * nd + d].add(r);
                    let mg_off = ((k * max_bins + j) * tt + t) * na;
                    let fm = &mut acc.feed_m[(t * nd + d) * na..(t * nd + d + 1) * na];
                    for a in 0..na {
                        let mg_raw = mixed_grade[mg_off + a];
                        let mg = if mg_raw.is_nan() { 0.0 } else { mg_raw };
                        if !mg.is_finite() {
                            return Err(invalid("mixed_grade must be finite or NaN"));
                        }
                        fm[a].add(r * mg);
                    }
                }
            }
        }
    }

    // Sanitize NaN closing entries to 0.0 (matching Python np.nan_to_num) and validate.
    let stride = max_bins * tt;
    let mut sanitized_bins: Vec<Vec<f64>> = Vec::with_capacity(nk);
    for k in 0..nk {
        let slice = &bin_closing_tonnes[k * stride..(k + 1) * stride];
        let cleaned: Vec<f64> = slice
            .iter()
            .map(|&v| if v.is_nan() { 0.0 } else { v })
            .collect();
        if cleaned.is_empty() || !cleaned.len().is_multiple_of(tt) {
            return Err(invalid(format!(
                "closing inventory of stockpile {k} has {} entries, not a positive multiple of {tt}",
                cleaned.len()
            )));
        }
        check_all_nonneg(&cleaned, &format!("stockpile_bin_closing[{k}]"))?;
        sanitized_bins.push(cleaned);
    }
    let bin_refs: Vec<&[f64]> = sanitized_bins.iter().map(Vec::as_slice).collect();

    let mined_tonnes: Vec<f64> = mined_t.into_iter().map(NeumaierSum::total).collect();
    let mined_metal: Vec<f64> = mined_m.into_iter().map(NeumaierSum::total).collect();
    check_all_finite(&mined_tonnes, "mined_tonnes")?;
    check_all_finite(&mined_metal, "mined_metal")?;

    finalize_report(
        labels,
        duration_years,
        discount,
        destinations,
        stockpiles,
        attributes,
        acc,
        &mined_tonnes,
        &mined_metal,
        &bin_refs,
        cash_flow,
        lp_upper_bound,
        &[],
    )
}

/// Direct single-pass period summary for a short-term schedule (no temporary flow arrays).
#[allow(clippy::too_many_arguments)]
pub fn summarize_shortterm_slices(
    labels: &[String],
    duration_years: &[f64],
    discount: &[f64],
    destinations: &[ReportDestination],
    attributes: &[String],
    attr_cols: &[&[f64]],
    tonnes: &[f64],
    extraction: &[f64],
    routing: &[f64],
    cash_flow: &[f64],
    penalty: &[f64],
    lp_upper_bound: f64,
) -> Result<PeriodReport> {
    let (nb, nd, na) = (labels.len(), destinations.len(), attributes.len());
    let n = tonnes.len();
    if nb == 0 {
        return Err(invalid("a report needs at least one period"));
    }
    check_len(duration_years.len(), nb, "duration_years")?;
    check_len(discount.len(), nb, "discount")?;
    check_len(cash_flow.len(), nb, "cash_flow")?;
    check_len(penalty.len(), nb, "penalty")?;
    check_len(extraction.len(), n * nb, "extraction")?;
    check_len(routing.len(), n * nd * nb, "routing")?;
    check_len(attr_cols.len(), na, "attributes")?;
    for (a, col) in attr_cols.iter().enumerate() {
        check_len(col.len(), n, &format!("attribute {:?}", attributes[a]))?;
    }
    for d in destinations {
        if let Some(a) = &d.metal_attribute
            && !attributes.contains(a)
        {
            return Err(SchedulingError::MissingColumn(format!(
                "destination {:?} recovers attribute {a:?}, which the report does not carry",
                d.name
            )));
        }
    }

    let accum_range =
        |start: usize, end: usize| -> Result<(FlowAccum, Vec<NeumaierSum>, Vec<NeumaierSum>)> {
            let mut acc = FlowAccum::new(nb, nd, 0, na);
            let mut mined_t = vec![NeumaierSum::new(); nb];
            let mut mined_m = vec![NeumaierSum::new(); nb * na];
            for p in start..end {
                let ton = tonnes[p];
                check_nonneg(ton, &format!("tonnes[{p}]"))?;
                if ton == 0.0 {
                    continue;
                }
                for a in 0..na {
                    if !attr_cols[a][p].is_finite() {
                        return Err(invalid(format!(
                            "attribute {:?}[{p}] must be finite",
                            attributes[a]
                        )));
                    }
                }
                let ext_row = &extraction[p * nb..(p + 1) * nb];
                for b in 0..nb {
                    let e = ext_row[b];
                    if e == 0.0 {
                        continue;
                    }
                    let mt = ton * e;
                    mined_t[b].add(mt);
                    let mm = &mut mined_m[b * na..(b + 1) * na];
                    for a in 0..na {
                        mm[a].add(mt * attr_cols[a][p]);
                    }
                }
                for d in 0..nd {
                    let proc = destinations[d].processing;
                    let r_row = &routing[(p * nd + d) * nb..(p * nd + d + 1) * nb];
                    for b in 0..nb {
                        let r = r_row[b];
                        if r == 0.0 {
                            continue;
                        }
                        let w = ton * r;
                        check_nonneg(w, &format!("routing[{p},{d},{b}]"))?;
                        acc.pit_t[b].add(w);
                        acc.feed[b * nd + d].add(w);
                        if proc {
                            acc.ore[b].add(w);
                        } else {
                            acc.waste[b].add(w);
                        }
                        let pm = &mut acc.pit_m[b * na..(b + 1) * na];
                        let fm = &mut acc.feed_m[(b * nd + d) * na..(b * nd + d + 1) * na];
                        for a in 0..na {
                            let m = w * attr_cols[a][p];
                            pm[a].add(m);
                            fm[a].add(m);
                        }
                    }
                }
            }
            Ok((acc, mined_t, mined_m))
        };

    let (acc, mined_t, mined_m) = if n * nb < PARALLEL_THRESHOLD || n < 64 {
        accum_range(0, n)?
    } else {
        let unit_chunk = (CHUNK_SIZE / nb.max(1)).max(32);
        let num_chunks = n.div_ceil(unit_chunk);
        let chunks: Vec<_> = (0..num_chunks)
            .into_par_iter()
            .map(|c| {
                let s = c * unit_chunk;
                accum_range(s, (s + unit_chunk).min(n))
            })
            .collect();
        let mut acc = FlowAccum::new(nb, nd, 0, na);
        let mut mined_t = vec![NeumaierSum::new(); nb];
        let mut mined_m = vec![NeumaierSum::new(); nb * na];
        for chunk in chunks {
            let (ca, cmt, cmm) = chunk?;
            acc.merge_from(&ca);
            FlowAccum::merge_slice(&mut mined_t, &cmt);
            FlowAccum::merge_slice(&mut mined_m, &cmm);
        }
        (acc, mined_t, mined_m)
    };

    let mined_tonnes: Vec<f64> = mined_t.into_iter().map(NeumaierSum::total).collect();
    let mined_metal: Vec<f64> = mined_m.into_iter().map(NeumaierSum::total).collect();
    let net_cf: Vec<f64> = (0..nb).map(|b| cash_flow[b] - penalty[b]).collect();
    check_all_finite(&mined_tonnes, "mined_tonnes")?;
    check_all_finite(&mined_metal, "mined_metal")?;

    finalize_report(
        labels,
        duration_years,
        discount,
        destinations,
        &[],
        attributes,
        acc,
        &mined_tonnes,
        &mined_metal,
        &[],
        &net_cf,
        lp_upper_bound,
        &[],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input() -> ReportInput {
        // Period 0: 100 t mined, 60 t to mill (2 metal), 30 t to waste, 10 t to the pile.
        // Period 1: 50 t mined to mill (1 metal), 10 t reclaimed to mill (0.2 metal).
        ReportInput {
            labels: vec!["Y1".into(), "Y2".into()],
            duration_years: vec![1.0, 1.0],
            discount: vec![0.9, 0.81],
            destinations: vec![
                ReportDestination {
                    name: "mill".into(),
                    processing: true,
                    metal_attribute: Some("cu".into()),
                    recovery: 0.5,
                },
                ReportDestination {
                    name: "waste".into(),
                    processing: false,
                    metal_attribute: None,
                    recovery: 0.0,
                },
            ],
            stockpiles: vec!["lg".into()],
            attributes: vec!["cu".into()],
            flow_period: vec![0, 0, 0, 1, 1],
            flow_source: vec![-1, -1, -1, -1, 0],
            flow_sink: vec![0, 1, 2, 0, 0],
            flow_tonnes: vec![60.0, 30.0, 10.0, 50.0, 10.0],
            flow_metal: vec![2.0, 0.0, 0.2, 1.0, 0.2],
            mined_tonnes: vec![100.0, 50.0],
            mined_metal: vec![2.2, 1.0],
            stockpile_bin_closing: vec![vec![10.0, 0.0]],
            cash_flow: vec![10.0, 20.0],
            lp_upper_bound: 30.0,
            extra: vec![("p50".into(), vec![1.0, 2.0])],
        }
    }

    #[test]
    fn columns_add_up_by_hand() {
        let r = summarize(&input()).unwrap();
        assert_eq!(r.column("ore_mined_tonnes").unwrap(), &[60.0, 50.0]);
        assert_eq!(r.column("waste_mined_tonnes").unwrap(), &[30.0, 0.0]);
        assert_eq!(r.column("waste_tonnes").unwrap(), &[30.0, 0.0]);
        assert_eq!(r.column("mill_tonnes").unwrap(), &[60.0, 60.0]);
        assert_eq!(r.column("lg_reclaim_tonnes").unwrap(), &[0.0, 10.0]);
        assert_eq!(r.column("lg_closing_tonnes").unwrap(), &[10.0, 0.0]);
        let rec = r.column("recovered_cu_metal").unwrap();
        assert!((rec[0] - 1.0).abs() < 1e-15 && (rec[1] - 0.6).abs() < 1e-15);
        let g = r.column("mill_cu_grade").unwrap();
        assert!((g[1] - 1.2 / 60.0).abs() < 1e-15);
        let cum = r.column("cumulative_npv").unwrap();
        assert!((cum[1] - (9.0 + 16.2)).abs() < 1e-12);
        let back = PeriodReport::from_json(&r.to_json().unwrap()).unwrap();
        assert_eq!(back.labels, r.labels);
    }

    #[test]
    fn unbalanced_inputs_fail() {
        let mut a = input();
        a.mined_tonnes[0] = 101.0;
        assert!(matches!(
            summarize(&a),
            Err(SchedulingError::SolverError(_))
        ));
        let mut b = input();
        b.stockpile_bin_closing[0][1] = 5.0;
        assert!(matches!(
            summarize(&b),
            Err(SchedulingError::SolverError(_))
        ));
        let mut c = input();
        c.flow_sink[0] = 7;
        assert!(matches!(
            summarize(&c),
            Err(SchedulingError::InvalidInput(_))
        ));
    }

    #[test]
    fn parallel_chunked_and_direct_slices_match_exactly() {
        // 20,000 blocks (> PARALLEL_THRESHOLD = 16,384) over 4 periods, 2 dests, 2 attrs.
        let n = 20_000usize;
        let tt = 4usize;
        let labels: Vec<String> = (0..tt).map(|t| format!("Y{}", t + 1)).collect();
        let duration_years = vec![1.0; tt];
        let discount = vec![0.9, 0.81, 0.729, 0.6561];
        let destinations = vec![
            ReportDestination {
                name: "mill".into(),
                processing: true,
                metal_attribute: Some("cu".into()),
                recovery: 0.88,
            },
            ReportDestination {
                name: "waste".into(),
                processing: false,
                metal_attribute: None,
                recovery: 0.0,
            },
        ];
        let attributes = vec!["au".into(), "cu".into()];
        let mut tonnes = Vec::with_capacity(n);
        let mut period = Vec::with_capacity(n);
        let mut dest = Vec::with_capacity(n);
        let mut value = Vec::with_capacity(n);
        let mut au = Vec::with_capacity(n);
        let mut cu = Vec::with_capacity(n);
        let mut flow_period = Vec::with_capacity(n);
        let mut flow_source = Vec::with_capacity(n);
        let mut flow_sink = Vec::with_capacity(n);
        let mut flow_tonnes = Vec::with_capacity(n);
        let mut flow_metal = Vec::with_capacity(n * 2);
        let mut mined_t = vec![NeumaierSum::new(); tt];
        let mut mined_m = vec![NeumaierSum::new(); tt * 2];
        let mut cf = vec![NeumaierSum::new(); tt];

        for i in 0..n {
            let t = i % tt;
            let d = usize::from(i % 3 == 0);
            let ton = 100.0 + (i % 17) as f64 * 3.5;
            let g_au = 0.2 + (i % 11) as f64 * 0.05;
            let g_cu = 0.4 + (i % 13) as f64 * 0.08;
            let v = if d == 0 {
                ton * g_cu * 20.0
            } else {
                -ton * 2.0
            };
            tonnes.push(ton);
            period.push(t as i32);
            dest.push(d as i32);
            value.push(v);
            au.push(g_au);
            cu.push(g_cu);
            flow_period.push(t as u32);
            flow_source.push(-1);
            flow_sink.push(d as u32);
            flow_tonnes.push(ton);
            flow_metal.push(ton * g_au);
            flow_metal.push(ton * g_cu);
            mined_t[t].add(ton);
            mined_m[t * 2].add(ton * g_au);
            mined_m[t * 2 + 1].add(ton * g_cu);
            cf[t].add(v);
        }
        let mined_tonnes: Vec<f64> = mined_t.into_iter().map(NeumaierSum::total).collect();
        let mined_metal: Vec<f64> = mined_m.into_iter().map(NeumaierSum::total).collect();
        let cash_flow: Vec<f64> = cf.into_iter().map(NeumaierSum::total).collect();

        let inp = ReportInput {
            labels: labels.clone(),
            duration_years: duration_years.clone(),
            discount: discount.clone(),
            destinations: destinations.clone(),
            stockpiles: vec![],
            attributes: attributes.clone(),
            flow_period,
            flow_source,
            flow_sink,
            flow_tonnes,
            flow_metal,
            mined_tonnes,
            mined_metal,
            stockpile_bin_closing: vec![],
            cash_flow,
            lp_upper_bound: 1e9,
            extra: vec![],
        };
        let r_flow = summarize(&inp).unwrap();
        let r_direct = summarize_openpit_slices(
            &labels,
            &duration_years,
            &discount,
            &destinations,
            &attributes,
            &[&au, &cu],
            &tonnes,
            &period,
            &dest,
            &value,
            1e9,
        )
        .unwrap();
        assert_eq!(r_flow.labels, r_direct.labels);
        assert_eq!(r_flow.columns.len(), r_direct.columns.len());
        for ((n1, c1), (n2, c2)) in r_flow.columns.iter().zip(r_direct.columns.iter()) {
            assert_eq!(n1, n2);
            for (v1, v2) in c1.iter().zip(c2.iter()) {
                assert!(
                    (v1 - v2).abs() <= 1e-12 * v1.abs().max(1.0),
                    "col {n1}: {v1} vs {v2}"
                );
            }
        }
        // Determinism: calling twice produces bit-identical results.
        let r_direct2 = summarize_openpit_slices(
            &labels,
            &duration_years,
            &discount,
            &destinations,
            &attributes,
            &[&au, &cu],
            &tonnes,
            &period,
            &dest,
            &value,
            1e9,
        )
        .unwrap();
        assert_eq!(r_direct, r_direct2);

        // Short-term slices check on a 2-bucket, 2-unit case.
        let r_st = summarize_shortterm_slices(
            &["B0".into(), "B1".into()],
            &[0.5, 0.5],
            &[0.95, 0.90],
            &destinations,
            &attributes,
            &[&[1.0, 0.5], &[2.0, 0.0]],
            &[100.0, 50.0],
            &[0.6, 0.4, 1.0, 0.0],
            &[0.6, 0.4, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            &[500.0, 300.0],
            &[10.0, 5.0],
            850.0,
        )
        .unwrap();
        assert_eq!(r_st.column("mined_tonnes").unwrap(), &[110.0, 40.0]);
        assert_eq!(r_st.column("ore_mined_tonnes").unwrap(), &[60.0, 40.0]);
        assert_eq!(r_st.column("waste_mined_tonnes").unwrap(), &[50.0, 0.0]);
        assert_eq!(r_st.column("cash_flow").unwrap(), &[490.0, 295.0]);
        assert!(r_st.balance_error <= 1e-12);
    }
}
