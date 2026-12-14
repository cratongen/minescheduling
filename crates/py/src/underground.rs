//! Underground activity scheduling entry points and result types.

use std::collections::BTreeMap;

use minescheduling_underground::{
    ActivityNetwork, ActivitySettings, DevelopmentInput, LevelProgression, RateEntry,
    SequenceInput, StopeInput, UndergroundCapacity, UndergroundSchedule, colour_primary_secondary,
    schedule_underground_activities,
};
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::inputs::PyHorizon;
use crate::{frozen, invalid, to_py};

fn frozen2<'py, T: numpy::Element>(
    py: Python<'py>,
    values: Vec<T>,
    cols: usize,
) -> PyResult<Bound<'py, PyArray2<T>>> {
    let rows = values.len().checked_div(cols).unwrap_or(0);
    let array = PyArray1::from_vec(py, values).reshape([rows, cols])?;
    array.getattr("flags")?.setattr("writeable", false)?;
    Ok(array)
}

pub(crate) fn ints<T: TryFrom<i64>>(arr: &PyReadonlyArray1<i64>, what: &str) -> PyResult<Vec<T>> {
    arr.as_slice()?
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            T::try_from(v).map_err(|_| invalid(format!("{what}[{i}] = {v} is out of range")))
        })
        .collect()
}

pub(crate) fn pairs(arr: &PyReadonlyArray2<i64>, what: &str) -> PyResult<Vec<(u32, u32)>> {
    let shape = arr.shape();
    if shape[1] != 2 {
        return Err(invalid(format!(
            "{what} must have shape (E, 2); got ({}, {})",
            shape[0], shape[1]
        )));
    }
    let mut out = Vec::with_capacity(shape[0]);
    for (row, p) in arr.as_slice()?.chunks_exact(2).enumerate() {
        let conv = |v: i64| {
            u32::try_from(v).map_err(|_| {
                invalid(format!(
                    "{what} row {row} = ({}, {}) is out of range",
                    p[0], p[1]
                ))
            })
        };
        out.push((conv(p[0])?, conv(p[1])?));
    }
    Ok(out)
}

#[pyclass(module = "minescheduling", name = "RateEntry", frozen)]
pub struct PyRateEntry {
    pub(crate) inner: RateEntry,
}

#[pymethods]
impl PyRateEntry {
    #[new]
    #[pyo3(signature = (filter_expr, rate_per_year = None, *, rate_per_period = None))]
    fn new(
        filter_expr: String,
        rate_per_year: Option<f64>,
        rate_per_period: Option<f64>,
    ) -> PyResult<Self> {
        RateEntry::new(filter_expr, rate_per_year, rate_per_period)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    #[getter]
    fn filter_expr(&self) -> String {
        self.inner.filter_expr.clone()
    }

    #[getter]
    fn rate_per_year(&self) -> Option<f64> {
        self.inner.rate_per_year
    }

    #[getter]
    fn rate_per_period(&self) -> Option<f64> {
        self.inner.rate_per_period
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(data: &str) -> PyResult<Self> {
        RateEntry::from_json(data)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    fn __eq__(&self, other: &Bound<PyAny>) -> bool {
        other
            .cast::<Self>()
            .is_ok_and(|o| o.get().inner == self.inner)
    }

    fn __repr__(&self) -> String {
        match (self.inner.rate_per_year, self.inner.rate_per_period) {
            (Some(r), _) => format!("RateEntry({:?}, rate_per_year={r})", self.inner.filter_expr),
            (_, r) => format!(
                "RateEntry({:?}, rate_per_period={})",
                self.inner.filter_expr,
                r.unwrap_or(f64::NAN)
            ),
        }
    }
}

#[pyclass(module = "minescheduling", name = "UndergroundCapacity", frozen)]
pub struct PyUndergroundCapacity {
    pub(crate) inner: UndergroundCapacity,
}

#[pymethods]
impl PyUndergroundCapacity {
    #[new]
    #[pyo3(signature = (development_metres = None, hoisting_tonnes = None, backfill_m3 = None, max_active_stopes_per_level = None))]
    fn new(
        development_metres: Option<Vec<Option<f64>>>,
        hoisting_tonnes: Option<Vec<Option<f64>>>,
        backfill_m3: Option<Vec<Option<f64>>>,
        max_active_stopes_per_level: Option<u32>,
    ) -> PyResult<Self> {
        UndergroundCapacity::new(
            development_metres.unwrap_or_default(),
            hoisting_tonnes.unwrap_or_default(),
            backfill_m3.unwrap_or_default(),
            max_active_stopes_per_level,
        )
        .map(|inner| Self { inner })
        .map_err(to_py)
    }

    #[getter]
    fn development_metres(&self) -> Option<Vec<Option<f64>>> {
        let v = &self.inner.development_metres;
        (!v.is_empty()).then(|| v.clone())
    }

    #[getter]
    fn hoisting_tonnes(&self) -> Option<Vec<Option<f64>>> {
        let v = &self.inner.hoisting_tonnes;
        (!v.is_empty()).then(|| v.clone())
    }

    #[getter]
    fn backfill_m3(&self) -> Option<Vec<Option<f64>>> {
        let v = &self.inner.backfill_m3;
        (!v.is_empty()).then(|| v.clone())
    }

    #[getter]
    fn max_active_stopes_per_level(&self) -> Option<u32> {
        self.inner.max_active_stopes_per_level
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(data: &str) -> PyResult<Self> {
        UndergroundCapacity::from_json(data)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    fn __eq__(&self, other: &Bound<PyAny>) -> bool {
        other
            .cast::<Self>()
            .is_ok_and(|o| o.get().inner == self.inner)
    }

    fn __repr__(&self) -> String {
        let c = &self.inner;
        let f = |v: &Vec<Option<f64>>| {
            if v.is_empty() {
                "None".to_string()
            } else {
                format!("{} periods", v.len())
            }
        };
        format!(
            "UndergroundCapacity(development_metres={}, hoisting_tonnes={}, backfill_m3={}, max_active_stopes_per_level={:?})",
            f(&c.development_metres),
            f(&c.hoisting_tonnes),
            f(&c.backfill_m3),
            c.max_active_stopes_per_level
        )
    }
}

/// Rust-side activity schedule. `minescheduling.UndergroundActivityScheduleResult` wraps it.
#[pyclass(module = "minescheduling", name = "_UndergroundSchedule", frozen)]
pub struct PyUndergroundSchedule {
    inner: UndergroundSchedule,
}

fn nan_or(v: &[Option<f64>]) -> Vec<f64> {
    v.iter().map(|x| x.unwrap_or(f64::NAN)).collect()
}

#[pymethods]
impl PyUndergroundSchedule {
    #[getter]
    fn num_activities(&self) -> usize {
        self.inner.num_activities()
    }

    #[getter]
    fn num_periods(&self) -> usize {
        self.inner.num_periods()
    }

    #[getter]
    fn num_dev(&self) -> usize {
        self.inner.network.num_dev
    }

    #[getter]
    fn num_stopes(&self) -> usize {
        self.inner.network.num_stopes
    }

    #[getter]
    fn activity_id<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u32>>> {
        frozen(py, (0..self.inner.num_activities() as u32).collect())
    }

    #[getter]
    fn external_id<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u32>>> {
        frozen(
            py,
            self.inner
                .network
                .nodes
                .iter()
                .map(|n| n.external_id)
                .collect(),
        )
    }

    #[getter]
    fn activity_kind<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u8>>> {
        frozen(
            py,
            self.inner
                .network
                .nodes
                .iter()
                .map(|n| n.kind.code())
                .collect(),
        )
    }

    #[getter]
    fn level<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        frozen(
            py,
            self.inner.network.nodes.iter().map(|n| n.level).collect(),
        )
    }

    #[getter]
    fn quantity<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(
            py,
            self.inner
                .network
                .nodes
                .iter()
                .map(|n| n.quantity)
                .collect(),
        )
    }

    #[getter]
    fn net_value<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(
            py,
            self.inner
                .network
                .nodes
                .iter()
                .map(|n| n.net_value)
                .collect(),
        )
    }

    #[getter]
    fn is_primary_stope<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<bool>>> {
        frozen(
            py,
            self.inner
                .network
                .nodes
                .iter()
                .map(|n| n.primary == Some(true))
                .collect(),
        )
    }

    #[getter]
    fn start_period<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        frozen(py, self.inner.start_period.clone())
    }

    #[getter]
    fn finish_period<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        frozen(py, self.inner.finish_period.clone())
    }

    #[getter]
    fn progress_fractions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        frozen2(py, self.inner.progress.clone(), self.inner.num_periods())
    }

    #[getter]
    fn rate_fractions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        frozen2(py, self.inner.rho.clone(), self.inner.num_periods())
    }

    #[getter]
    fn early_start<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let v: Vec<Option<f64>> = self
            .inner
            .early_start
            .iter()
            .map(|e| e.map(f64::from))
            .collect();
        frozen(py, nan_or(&v))
    }

    #[getter]
    fn late_start<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let v: Vec<Option<f64>> = self
            .inner
            .late_start
            .iter()
            .map(|e| e.map(f64::from))
            .collect();
        frozen(py, nan_or(&v))
    }

    #[getter]
    fn total_float<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, nan_or(&self.inner.total_float()))
    }

    #[getter]
    fn precedence_arcs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u32>>> {
        let flat = self
            .inner
            .network
            .arcs
            .iter()
            .flat_map(|a| [a.succ, a.pred])
            .collect();
        frozen2(py, flat, 2)
    }

    #[getter]
    fn arc_lag_periods<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u16>>> {
        frozen(
            py,
            self.inner
                .network
                .arcs
                .iter()
                .map(|a| a.lag_periods)
                .collect(),
        )
    }

    #[getter]
    fn arc_rule(&self) -> Vec<String> {
        self.inner
            .network
            .arcs
            .iter()
            .map(|a| String::from_utf8_lossy(&a.rule).into_owned())
            .collect()
    }

    #[getter]
    fn npv(&self) -> f64 {
        self.inner.npv
    }

    #[getter]
    fn lp_upper_bound(&self) -> f64 {
        self.inner.lp_upper_bound
    }

    #[getter]
    fn gap_abs(&self) -> f64 {
        self.inner.gap_abs
    }

    #[getter]
    fn gap_rel(&self) -> f64 {
        self.inner.gap_rel
    }

    #[getter]
    fn method(&self) -> String {
        self.inner.method.clone()
    }

    #[getter]
    fn mip_status(&self) -> Option<String> {
        self.inner.mip_status.clone()
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.inner.seed
    }

    #[getter]
    fn horizon(&self) -> PyHorizon {
        PyHorizon {
            inner: self.inner.horizon.clone(),
        }
    }

    #[getter]
    fn capacities(&self) -> PyUndergroundCapacity {
        PyUndergroundCapacity {
            inner: self.inner.capacity.clone(),
        }
    }

    #[getter]
    fn attribute_names(&self) -> Vec<String> {
        self.inner.attributes.keys().cloned().collect()
    }

    fn attribute<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyArray1<f64>>> {
        match self.inner.attributes.get(name) {
            Some(v) => frozen(py, v.clone()),
            None => Err(crate::raise(
                "MissingColumn",
                format!("the schedule has no stope attribute {name:?}"),
            )),
        }
    }

    fn summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.inner.summary();
        let out = PyDict::new(py);
        out.set_item("development_metres", frozen(py, s.development_metres)?)?;
        out.set_item("hoisting_tonnes", frozen(py, s.hoisting_tonnes)?)?;
        for (name, col) in s.metal {
            out.set_item(format!("{name}_metal"), frozen(py, col)?)?;
        }
        out.set_item("backfill_m3", frozen(py, s.backfill_m3)?)?;
        out.set_item("max_active_stopes", frozen(py, s.max_active_stopes)?)?;
        out.set_item("cash_flow", frozen(py, s.cash_flow)?)?;
        out.set_item("discounted_cash_flow", frozen(py, s.discounted_cash_flow)?)?;
        Ok(out)
    }

    fn verify(&self) -> PyResult<f64> {
        self.inner.verify().map_err(to_py)
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(data: &str) -> PyResult<Self> {
        UndergroundSchedule::from_json(data)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    fn __eq__(&self, other: &Bound<PyAny>) -> bool {
        other
            .cast::<Self>()
            .is_ok_and(|o| o.get().inner == self.inner)
    }
}

#[pyfunction]
#[pyo3(signature = (num_stopes, shared_faces, strike_order))]
fn _colour_primary_secondary_stopes<'py>(
    py: Python<'py>,
    num_stopes: usize,
    shared_faces: PyReadonlyArray2<i64>,
    strike_order: Option<PyReadonlyArray1<f64>>,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let faces = pairs(&shared_faces, "shared_faces")?;
    let order = match &strike_order {
        Some(o) => Some(o.as_slice()?.to_vec()),
        None => None,
    };
    let flags =
        colour_primary_secondary(num_stopes, &faces, order.as_deref(), None).map_err(to_py)?;
    frozen(py, flags)
}

#[pyfunction]
#[pyo3(signature = (horizon, rate_table, capacities, dev_segment_id, dev_kind, dev_level, dev_length_m, dev_cost_per_m, dev_arcs, stope_id, stope_level, stope_tonnes, stope_net_value, stope_backfill_m3, stope_backfill_cost, stope_cure_lag_periods, attributes, dev_to_stope_arcs, shared_faces, vertical_arcs, primary_flags, level_progression, alpha_points, max_window_free_vars, node_limit, max_memory_bytes, seed))]
fn _schedule_underground_activities(
    py: Python,
    horizon: PyRef<PyHorizon>,
    rate_table: Vec<PyRef<PyRateEntry>>,
    capacities: PyRef<PyUndergroundCapacity>,
    dev_segment_id: PyReadonlyArray1<i64>,
    dev_kind: PyReadonlyArray1<i64>,
    dev_level: PyReadonlyArray1<i64>,
    dev_length_m: PyReadonlyArray1<f64>,
    dev_cost_per_m: PyReadonlyArray1<f64>,
    dev_arcs: PyReadonlyArray2<i64>,
    stope_id: PyReadonlyArray1<i64>,
    stope_level: PyReadonlyArray1<i64>,
    stope_tonnes: PyReadonlyArray1<f64>,
    stope_net_value: PyReadonlyArray1<f64>,
    stope_backfill_m3: PyReadonlyArray1<f64>,
    stope_backfill_cost: PyReadonlyArray1<f64>,
    stope_cure_lag_periods: PyReadonlyArray1<i64>,
    attributes: BTreeMap<String, PyReadonlyArray1<f64>>,
    dev_to_stope_arcs: PyReadonlyArray2<i64>,
    shared_faces: PyReadonlyArray2<i64>,
    vertical_arcs: PyReadonlyArray2<i64>,
    primary_flags: Option<PyReadonlyArray1<bool>>,
    level_progression: Vec<String>,
    alpha_points: Vec<f64>,
    max_window_free_vars: usize,
    node_limit: u64,
    max_memory_bytes: Option<u64>,
    seed: u64,
) -> PyResult<PyUndergroundSchedule> {
    let dev = DevelopmentInput {
        segment_id: ints(&dev_segment_id, "dev_segment_id")?,
        kind: ints(&dev_kind, "dev_kind")?,
        level: ints(&dev_level, "dev_level")?,
        length_m: dev_length_m.as_slice()?.to_vec(),
        cost_per_m: dev_cost_per_m.as_slice()?.to_vec(),
        arcs: pairs(&dev_arcs, "dev_precedence_arcs")?,
    };
    let stopes = StopeInput {
        stope_id: ints(&stope_id, "stope_id")?,
        level: ints(&stope_level, "stope_level")?,
        tonnes: stope_tonnes.as_slice()?.to_vec(),
        net_value: stope_net_value.as_slice()?.to_vec(),
        backfill_m3: stope_backfill_m3.as_slice()?.to_vec(),
        backfill_cost: stope_backfill_cost.as_slice()?.to_vec(),
        cure_lag_periods: ints(&stope_cure_lag_periods, "stope_cure_lag_periods")?,
    };
    let primary = match &primary_flags {
        Some(p) => Some(p.as_slice()?.to_vec()),
        None => None,
    };
    let seq = SequenceInput {
        dev_to_stope: pairs(&dev_to_stope_arcs, "dev_to_stope_arcs")?,
        shared_faces: pairs(&shared_faces, "shared_stope_faces")?,
        vertical: pairs(&vertical_arcs, "vertical_stope_arcs")?,
        primary,
        progression: level_progression
            .iter()
            .map(|p| LevelProgression::parse(p))
            .collect::<minescheduling_core::Result<Vec<_>>>()
            .map_err(to_py)?,
    };
    let mut attrs = BTreeMap::new();
    for (name, values) in &attributes {
        attrs.insert(name.clone(), values.as_slice()?.to_vec());
    }
    let horizon = horizon.inner.clone();
    let rates: Vec<RateEntry> = rate_table.iter().map(|r| r.inner.clone()).collect();
    let capacity = capacities.inner.clone();
    let settings = ActivitySettings {
        alpha_points,
        max_window_free_vars,
        node_limit,
        max_memory_bytes,
        seed,
    };
    let inner = py
        .detach(|| {
            let net = ActivityNetwork::build(&dev, &stopes, &seq)?;
            schedule_underground_activities(net, attrs, &horizon, &rates, &capacity, &settings)
        })
        .map_err(to_py)?;
    Ok(PyUndergroundSchedule { inner })
}

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<PyRateEntry>()?;
    m.add_class::<PyUndergroundCapacity>()?;
    m.add_class::<PyUndergroundSchedule>()?;
    m.add_function(wrap_pyfunction!(_colour_primary_secondary_stopes, m)?)?;
    m.add_function(wrap_pyfunction!(_schedule_underground_activities, m)?)?;
    Ok(())
}
