//! Period summary tables and activity Gantt rows.

use std::collections::BTreeMap;

use minescheduling_report::{PeriodReport, ReportDestination, ReportInput, gantt_rows, summarize};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::convert::{frozen1, read_ints, set_frozen, wrap};
use crate::{invalid, to_py};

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
    }
});

#[pyfunction]
#[pyo3(signature = (labels, duration_years, discount, dest_names, dest_processing, dest_metal_attribute, dest_recovery, stockpile_names, attributes, flow_period, flow_source, flow_sink, flow_tonnes, flow_metal, mined_tonnes, mined_metal, stockpile_bin_closing, cash_flow, lp_upper_bound, extra))]
fn _summarize_periods(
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
    let destinations = (0..nd)
        .map(|d| ReportDestination {
            name: dest_names[d].clone(),
            processing: dest_processing[d],
            metal_attribute: dest_metal_attribute[d].clone(),
            recovery: dest_recovery[d],
        })
        .collect();
    let flow_source: Vec<i32> = flow_source
        .as_slice()?
        .iter()
        .map(|&x| {
            if x < -1 || x > i32::MAX as i64 {
                Err(invalid(format!("flow_source holds {x}, outside its range")))
            } else {
                Ok(x as i32)
            }
        })
        .collect::<PyResult<_>>()?;
    let na = attributes.len();
    for (what, arr) in [("flow_metal", &flow_metal), ("mined_metal", &mined_metal)] {
        if arr.shape()[1] != na {
            return Err(invalid(format!(
                "{what} has {} columns; there are {na} attributes",
                arr.shape()[1]
            )));
        }
    }
    let input = ReportInput {
        labels,
        duration_years: duration_years.as_slice()?.to_vec(),
        discount: discount.as_slice()?.to_vec(),
        destinations,
        stockpiles: stockpile_names,
        attributes,
        flow_period: read_ints(&flow_period, "flow_period")?,
        flow_source,
        flow_sink: read_ints(&flow_sink, "flow_sink")?,
        flow_tonnes: flow_tonnes.as_slice()?.to_vec(),
        flow_metal: flow_metal.as_slice()?.to_vec(),
        mined_tonnes: mined_tonnes.as_slice()?.to_vec(),
        mined_metal: mined_metal.as_slice()?.to_vec(),
        stockpile_bin_closing: stockpile_bin_closing
            .iter()
            .map(|a| Ok(a.as_slice()?.to_vec()))
            .collect::<PyResult<Vec<_>>>()?,
        cash_flow: cash_flow.as_slice()?.to_vec(),
        lp_upper_bound,
        extra: extra
            .iter()
            .map(|(n, a)| Ok((n.clone(), a.as_slice()?.to_vec())))
            .collect::<PyResult<Vec<_>>>()?,
    };
    wrap(summarize(&input))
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
    let rows = gantt_rows(
        id.as_slice()?,
        &kind,
        level.as_slice()?,
        start.as_slice()?,
        finish.as_slice()?,
    )
    .map_err(to_py)?;
    let out = PyDict::new(py);
    out.set_item(
        "kind",
        rows.iter().map(|r| r.kind.clone()).collect::<Vec<_>>(),
    )?;
    set_frozen(
        py,
        &out,
        [
            ("activity", rows.iter().map(|r| r.id).collect()),
            ("level", rows.iter().map(|r| r.level).collect()),
            ("start", rows.iter().map(|r| r.start).collect()),
            ("finish", rows.iter().map(|r| r.finish).collect()),
        ],
    )?;
    Ok(out)
}

register_module!(classes: [PyPeriodReport], fns: [_summarize_periods, _gantt_rows]);
