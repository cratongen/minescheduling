//! Period summary tables and activity Gantt rows.

use std::collections::BTreeMap;

use minescheduling_core::DestinationRule;
use minescheduling_report::{
    PeriodReport, ReportDestination, ReportInputView, gantt_order, summarize_openpit_slices,
    summarize_shortterm_slices, summarize_stockpile_slices, summarize_view,
};
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::convert::{frozen1, opt_slice, set_frozen, wrap};
use crate::openpit::PySchedule;
use crate::shortterm::PyShortTermSchedule;
use crate::stockpile::PyStockpileSchedule;
use crate::{invalid, to_py};

fn to_report_dests(dests: &[DestinationRule]) -> Vec<ReportDestination> {
    dests
        .iter()
        .map(|d| ReportDestination {
            name: d.name.clone(),
            processing: d.kind.is_processing(),
            metal_attribute: d.metal_attribute.clone(),
            recovery: d.recovery,
        })
        .collect()
}

py_class!(PyPeriodReport, "_PeriodReport", PeriodReport, {
    getters {
        clone Vec<String> { labels }
        custom column_names (|s| s.columns.iter().map(|(n, _)| n.clone()).collect()) -> Vec<String>;
        clone BTreeMap<String, String> { units }
        copy f64 { balance_error }
    }
    std(inner, or_json);
    extra {
        /// Every column in order, as read-only float arrays.
        fn columns<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let out = PyDict::new(py);
            for (name, values) in &self.inner.columns {
                out.set_item(name, frozen1(py, values.clone())?)?;
            }
            Ok(out)
        }
        /// One column by name, as a read-only float array, or None if missing.
        fn column<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
            self.inner
                .column(name)
                .map(|vals| frozen1(py, vals.to_vec()))
                .transpose()
        }
    }
});

#[pyfunction]
#[pyo3(signature = (labels, duration_years, discount, dest_names, dest_processing, dest_metal_attribute, dest_recovery, stockpile_names, attributes, flow_period, flow_source, flow_sink, flow_tonnes, flow_metal, mined_tonnes, mined_metal, stockpile_bin_closing, cash_flow, lp_upper_bound, extra))]
fn _summarize_periods(
    py: Python,
    labels: Vec<String>,
    duration_years: PyReadonlyArray1<f64>,
    discount: PyReadonlyArray1<f64>,
    dest_names: Vec<String>,
    dest_processing: Vec<bool>,
    dest_metal_attribute: Vec<Option<String>>,
    dest_recovery: Vec<f64>,
    stockpile_names: Vec<String>,
    attributes: Vec<String>,
    flow_period: PyReadonlyArray1<i64>,
    flow_source: PyReadonlyArray1<i64>,
    flow_sink: PyReadonlyArray1<i64>,
    flow_tonnes: PyReadonlyArray1<f64>,
    flow_metal: PyReadonlyArray2<f64>,
    mined_tonnes: PyReadonlyArray1<f64>,
    mined_metal: PyReadonlyArray2<f64>,
    stockpile_bin_closing: Vec<PyReadonlyArray2<f64>>,
    cash_flow: PyReadonlyArray1<f64>,
    lp_upper_bound: f64,
    extra: Vec<(String, PyReadonlyArray1<f64>)>,
) -> PyResult<PyPeriodReport> {
    let nd = dest_names.len();
    if dest_processing.len() != nd || dest_metal_attribute.len() != nd || dest_recovery.len() != nd
    {
        return Err(invalid("destination lists differ in length"));
    }
    let destinations: Vec<ReportDestination> = (0..nd)
        .map(|d| ReportDestination {
            name: dest_names[d].clone(),
            processing: dest_processing[d],
            metal_attribute: dest_metal_attribute[d].clone(),
            recovery: dest_recovery[d],
        })
        .collect();
    let na = attributes.len();
    for (what, arr) in [("flow_metal", &flow_metal), ("mined_metal", &mined_metal)] {
        if arr.shape()[1] != na {
            return Err(invalid(format!(
                "{what} has {} columns; there are {na} attributes",
                arr.shape()[1]
            )));
        }
    }
    let duration_s = duration_years.as_slice()?;
    let discount_s = discount.as_slice()?;
    let fp_s = flow_period.as_slice()?;
    let fsrc_s = flow_source.as_slice()?;
    let fsink_s = flow_sink.as_slice()?;
    let ft_s = flow_tonnes.as_slice()?;
    let fm_s = flow_metal.as_slice()?;
    let mt_s = mined_tonnes.as_slice()?;
    let mm_s = mined_metal.as_slice()?;
    let cf_s = cash_flow.as_slice()?;
    let bin_slices: Vec<&[f64]> = stockpile_bin_closing
        .iter()
        .map(|a| a.as_slice())
        .collect::<Result<_, _>>()?;
    let extra_slices: Vec<(&str, &[f64])> = extra
        .iter()
        .map(|(n, a)| Ok((n.as_str(), a.as_slice()?)))
        .collect::<PyResult<_>>()?;

    let res = py.detach(|| -> minescheduling_core::Result<PeriodReport> {
        let mut flow_period_u32 = Vec::with_capacity(fp_s.len());
        for (i, &v) in fp_s.iter().enumerate() {
            flow_period_u32.push(u32::try_from(v).map_err(|_| {
                minescheduling_core::error::invalid(format!(
                    "flow_period[{i}] = {v} is out of range"
                ))
            })?);
        }
        let mut flow_source_i32 = Vec::with_capacity(fsrc_s.len());
        for &x in fsrc_s {
            if x < -1 || x > i32::MAX as i64 {
                return Err(minescheduling_core::error::invalid(format!(
                    "flow_source holds {x}, outside its range"
                )));
            }
            flow_source_i32.push(x as i32);
        }
        let mut flow_sink_u32 = Vec::with_capacity(fsink_s.len());
        for (i, &v) in fsink_s.iter().enumerate() {
            flow_sink_u32.push(u32::try_from(v).map_err(|_| {
                minescheduling_core::error::invalid(format!("flow_sink[{i}] = {v} is out of range"))
            })?);
        }
        let view = ReportInputView {
            labels: &labels,
            duration_years: duration_s,
            discount: discount_s,
            destinations: &destinations,
            stockpiles: &stockpile_names,
            attributes: &attributes,
            flow_period: &flow_period_u32,
            flow_source: &flow_source_i32,
            flow_sink: &flow_sink_u32,
            flow_tonnes: ft_s,
            flow_metal: fm_s,
            mined_tonnes: mt_s,
            mined_metal: mm_s,
            stockpile_bin_closing: &bin_slices,
            cash_flow: cf_s,
            lp_upper_bound,
            extra: &extra_slices,
        };
        summarize_view(&view)
    });
    wrap(res)
}

#[pyfunction]
fn _summarize_openpit(py: Python, schedule: PyRef<PySchedule>) -> PyResult<PyPeriodReport> {
    let s = &schedule.inner;
    wrap(py.detach(|| {
        let dests = to_report_dests(&s.destinations);
        let attributes: Vec<String> = s.attributes.keys().cloned().collect();
        let attr_cols: Vec<&[f64]> = s.attributes.values().map(Vec::as_slice).collect();
        summarize_openpit_slices(
            &s.horizon.labels,
            &s.horizon.period_years,
            &s.horizon.economic_df,
            &dests,
            &attributes,
            &attr_cols,
            &s.tonnes,
            &s.period,
            &s.destination,
            &s.value,
            s.lp_upper_bound,
        )
    }))
}

#[pyfunction]
#[pyo3(signature = (schedule, cash_flow = None, lp_upper_bound = None))]
fn _summarize_stockpile(
    py: Python,
    schedule: PyRef<PyStockpileSchedule>,
    cash_flow: Option<PyReadonlyArray1<f64>>,
    lp_upper_bound: Option<f64>,
) -> PyResult<PyPeriodReport> {
    let s = &schedule.inner;
    let cf_override = opt_slice(&cash_flow)?;
    wrap(py.detach(|| {
        let dests = to_report_dests(&s.destinations);
        let stockpiles: Vec<String> = s.stockpiles.iter().map(|p| p.name.clone()).collect();
        let attributes: Vec<String> = s.attributes.keys().cloned().collect();
        let attr_cols: Vec<&[f64]> = s.attributes.values().map(Vec::as_slice).collect();
        let cf = cf_override.unwrap_or(&s.cash_flow);
        let bound = lp_upper_bound.unwrap_or(s.lp_upper_bound);
        summarize_stockpile_slices(
            &s.horizon.labels,
            &s.horizon.period_years,
            &s.horizon.economic_df,
            &dests,
            &stockpiles,
            &attributes,
            &attr_cols,
            &s.tonnes,
            &s.period,
            &s.routing,
            s.max_bins,
            &s.bin_reclaim_tonnes,
            &s.bin_closing_tonnes,
            &s.mixed_grade,
            cf,
            bound,
        )
    }))
}

#[pyfunction]
fn _summarize_shortterm(
    py: Python,
    schedule: PyRef<PyShortTermSchedule>,
) -> PyResult<PyPeriodReport> {
    let s = &schedule.inner;
    wrap(py.detach(|| {
        let cal = &s.input.calendar;
        let years = cal.bucket_years();
        let dests = to_report_dests(&s.input.destinations);
        let attributes: Vec<String> = s.input.attributes.keys().cloned().collect();
        let attr_cols: Vec<&[f64]> = s.input.attributes.values().map(Vec::as_slice).collect();
        summarize_shortterm_slices(
            &cal.labels,
            &years,
            &cal.discount_factors,
            &dests,
            &attributes,
            &attr_cols,
            &s.input.tonnes,
            &s.extraction,
            &s.routing,
            &s.cash_flow,
            &s.penalty,
            s.lp_upper_bound,
        )
    }))
}

#[pyfunction]
fn _gantt_rows<'py>(
    py: Python<'py>,
    id: PyReadonlyArray1<i64>,
    kind: Vec<String>,
    level: PyReadonlyArray1<i64>,
    start: PyReadonlyArray1<i64>,
    finish: PyReadonlyArray1<i64>,
) -> PyResult<Bound<'py, PyDict>> {
    let (id_s, level_s, start_s, finish_s) = (
        id.as_slice()?,
        level.as_slice()?,
        start.as_slice()?,
        finish.as_slice()?,
    );
    let (order, act, lvl, st, fin) = py
        .detach(|| -> minescheduling_core::Result<_> {
            let order = gantt_order(id_s, &kind, level_s, start_s, finish_s)?;
            let m = order.len();
            let mut act = Vec::with_capacity(m);
            let mut lvl = Vec::with_capacity(m);
            let mut st = Vec::with_capacity(m);
            let mut fin = Vec::with_capacity(m);
            for &i in &order {
                act.push(id_s[i]);
                lvl.push(level_s[i]);
                st.push(start_s[i]);
                fin.push(finish_s[i]);
            }
            Ok((order, act, lvl, st, fin))
        })
        .map_err(to_py)?;
    let kind_out: Vec<&str> = order.iter().map(|&i| kind[i].as_str()).collect();
    let out = PyDict::new(py);
    out.set_item("kind", kind_out)?;
    set_frozen(
        py,
        &out,
        [
            ("activity", act),
            ("level", lvl),
            ("start", st),
            ("finish", fin),
        ],
    )?;
    Ok(out)
}

register_module!(
    classes: [PyPeriodReport],
    fns: [_summarize_periods, _summarize_openpit, _summarize_stockpile, _summarize_shortterm, _gantt_rows]
);
