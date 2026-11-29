//! Period summary tables and activity Gantt rows.

use minescheduling_report::{PeriodReport, ReportDestination, ReportInput, gantt_rows, summarize};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::{frozen, invalid, to_py};

/// Rust-side period report. `minescheduling.PeriodReport` wraps it.
#[pyclass(module = "minescheduling", name = "_PeriodReport", frozen)]
pub struct PyPeriodReport {
    pub(crate) inner: PeriodReport,
}

#[pymethods]
impl PyPeriodReport {
    #[getter]
    fn labels(&self) -> Vec<String> {
        self.inner.labels.clone()
    }
    #[getter]
    fn column_names(&self) -> Vec<String> {
        self.inner.columns.iter().map(|(n, _)| n.clone()).collect()
    }
    /// Every column in order, as read-only float arrays.
    fn columns<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for (name, values) in &self.inner.columns {
            out.set_item(name, frozen(py, values.clone())?)?;
        }
        Ok(out)
    }
    #[getter]
    fn units(&self) -> std::collections::BTreeMap<String, String> {
        self.inner.units.clone()
    }
    #[getter]
    fn balance_error(&self) -> f64 {
        self.inner.balance_error
    }
    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }
    #[staticmethod]
    fn from_json(data: &str) -> PyResult<Self> {
        PeriodReport::from_json(data)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }
    /// Equal when the JSON forms match, so NaN entries compare equal.
    fn __eq__(&self, other: &Bound<PyAny>) -> bool {
        other.cast::<Self>().is_ok_and(|o| {
            let o = o.get();
            o.inner == self.inner || o.inner.to_json().ok() == self.inner.to_json().ok()
        })
    }
}

fn floats(a: &PyReadonlyArray1<f64>) -> PyResult<Vec<f64>> {
    Ok(a.as_slice()?.to_vec())
}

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
    let ints = |a: &PyReadonlyArray1<i64>, what: &str, lo: i64| -> PyResult<Vec<i64>> {
        let v = a.as_slice()?.to_vec();
        if let Some(x) = v.iter().find(|&&x| x < lo || x > u32::MAX as i64) {
            return Err(invalid(format!("{what} holds {x}, outside its range")));
        }
        Ok(v)
    };
    let period = ints(&flow_period, "flow_period", 0)?;
    let source = ints(&flow_source, "flow_source", -1)?;
    let sink = ints(&flow_sink, "flow_sink", 0)?;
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
        duration_years: floats(&duration_years)?,
        discount: floats(&discount)?,
        destinations,
        stockpiles: stockpile_names,
        attributes,
        flow_period: period.iter().map(|&x| x as u32).collect(),
        flow_source: source.iter().map(|&x| x as i32).collect(),
        flow_sink: sink.iter().map(|&x| x as u32).collect(),
        flow_tonnes: floats(&flow_tonnes)?,
        flow_metal: flow_metal.as_slice()?.to_vec(),
        mined_tonnes: floats(&mined_tonnes)?,
        mined_metal: mined_metal.as_slice()?.to_vec(),
        stockpile_bin_closing: stockpile_bin_closing
            .iter()
            .map(|a| Ok(a.as_slice()?.to_vec()))
            .collect::<PyResult<Vec<Vec<f64>>>>()?,
        cash_flow: floats(&cash_flow)?,
        lp_upper_bound,
        extra: extra
            .iter()
            .map(|(n, a)| Ok((n.clone(), floats(a)?)))
            .collect::<PyResult<Vec<_>>>()?,
    };
    summarize(&input)
        .map(|inner| PyPeriodReport { inner })
        .map_err(to_py)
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
    out.set_item("activity", frozen(py, rows.iter().map(|r| r.id).collect())?)?;
    let kinds: Vec<String> = rows.iter().map(|r| r.kind.clone()).collect();
    out.set_item("kind", kinds)?;
    out.set_item("level", frozen(py, rows.iter().map(|r| r.level).collect())?)?;
    out.set_item("start", frozen(py, rows.iter().map(|r| r.start).collect())?)?;
    out.set_item(
        "finish",
        frozen(py, rows.iter().map(|r| r.finish).collect())?,
    )?;
    Ok(out)
}

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<PyPeriodReport>()?;
    m.add_function(wrap_pyfunction!(_summarize_periods, m)?)?;
    m.add_function(wrap_pyfunction!(_gantt_rows, m)?)?;
    Ok(())
}
