//! Horizon, destination, and capacity types.

use minescheduling_core::{CapacityLimit, DestinationKind, DestinationRule, Horizon};
use numpy::PyArray1;
use pyo3::prelude::*;

use crate::{frozen, to_py};

#[pyclass(module = "minescheduling", name = "Horizon", frozen)]
pub struct PyHorizon {
    pub(crate) inner: Horizon,
}

#[pymethods]
impl PyHorizon {
    #[new]
    #[pyo3(signature = (period_years, *, discount_rate, geological_risk_rate = None, labels = None))]
    fn new(
        period_years: Vec<f64>,
        discount_rate: f64,
        geological_risk_rate: Option<f64>,
        labels: Option<Vec<String>>,
    ) -> PyResult<Self> {
        Horizon::new(period_years, discount_rate, geological_risk_rate, labels)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    #[getter]
    fn num_periods(&self) -> usize {
        self.inner.num_periods()
    }

    #[getter]
    fn period_years(&self) -> Vec<f64> {
        self.inner.period_years.clone()
    }

    #[getter]
    fn cumulative_years<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.cumulative_years.clone())
    }

    #[getter]
    fn discount_rate(&self) -> f64 {
        self.inner.discount_rate
    }

    #[getter]
    fn geological_risk_rate(&self) -> f64 {
        self.inner.geological_risk_rate
    }

    #[getter]
    fn discount_factors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.economic_df.clone())
    }

    #[getter]
    fn risk_discount_factors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.risk_df.clone())
    }

    #[getter]
    fn labels(&self) -> Vec<String> {
        self.inner.labels.clone()
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(data: &str) -> PyResult<Self> {
        Horizon::from_json(data)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    fn __eq__(&self, other: &Bound<PyAny>) -> bool {
        other
            .cast::<Self>()
            .is_ok_and(|o| o.get().inner == self.inner)
    }

    fn __repr__(&self) -> String {
        format!(
            "Horizon({} periods over {} years, discount_rate={})",
            self.inner.num_periods(),
            self.inner.cumulative_years.last().copied().unwrap_or(0.0),
            self.inner.discount_rate
        )
    }
}

#[pyclass(module = "minescheduling", name = "DestinationRule", frozen)]
pub struct PyDestinationRule {
    pub(crate) inner: DestinationRule,
}

#[pymethods]
impl PyDestinationRule {
    #[new]
    #[pyo3(signature = (name, kind, *, metal_attribute = None, recovery = 1.0, net_price = 0.0, processing_cost_per_t = 0.0, mining_cost_per_t = 0.0))]
    fn new(
        name: String,
        kind: &str,
        metal_attribute: Option<String>,
        recovery: f64,
        net_price: f64,
        processing_cost_per_t: f64,
        mining_cost_per_t: f64,
    ) -> PyResult<Self> {
        let kind = DestinationKind::parse(kind).map_err(to_py)?;
        DestinationRule::new(
            name,
            kind,
            metal_attribute,
            recovery,
            net_price,
            processing_cost_per_t,
            mining_cost_per_t,
        )
        .map(|inner| Self { inner })
        .map_err(to_py)
    }

    #[getter]
    fn name(&self) -> String {
        self.inner.name.clone()
    }

    #[getter]
    fn kind(&self) -> &'static str {
        self.inner.kind.as_str()
    }

    #[getter]
    fn metal_attribute(&self) -> Option<String> {
        self.inner.metal_attribute.clone()
    }

    #[getter]
    fn recovery(&self) -> f64 {
        self.inner.recovery
    }

    #[getter]
    fn net_price(&self) -> f64 {
        self.inner.net_price
    }

    #[getter]
    fn processing_cost_per_t(&self) -> f64 {
        self.inner.processing_cost_per_t
    }

    #[getter]
    fn mining_cost_per_t(&self) -> f64 {
        self.inner.mining_cost_per_t
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(crate::invalid)
    }

    #[staticmethod]
    fn from_json(data: &str) -> PyResult<Self> {
        let d: DestinationRule = serde_json::from_str(data).map_err(crate::invalid)?;
        DestinationRule::new(
            d.name,
            d.kind,
            d.metal_attribute,
            d.recovery,
            d.net_price,
            d.processing_cost_per_t,
            d.mining_cost_per_t,
        )
        .map(|inner| Self { inner })
        .map_err(to_py)
    }

    fn __eq__(&self, other: &Bound<PyAny>) -> bool {
        other
            .cast::<Self>()
            .is_ok_and(|o| o.get().inner == self.inner)
    }

    fn __repr__(&self) -> String {
        format!(
            "DestinationRule({:?}, {:?})",
            self.inner.name,
            self.inner.kind.as_str()
        )
    }
}

#[pyclass(module = "minescheduling", name = "CapacityLimit", frozen)]
pub struct PyCapacityLimit {
    pub(crate) inner: CapacityLimit,
}

#[pymethods]
impl PyCapacityLimit {
    #[new]
    #[pyo3(signature = (name, target, *, upper, lower = None))]
    fn new(
        name: String,
        target: String,
        upper: Vec<Option<f64>>,
        lower: Option<Vec<Option<f64>>>,
    ) -> PyResult<Self> {
        CapacityLimit::new(name, target, upper, lower)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    #[getter]
    fn name(&self) -> String {
        self.inner.name.clone()
    }

    #[getter]
    fn target(&self) -> String {
        self.inner.target.clone()
    }

    #[getter]
    fn upper(&self) -> Vec<Option<f64>> {
        self.inner.upper.clone()
    }

    #[getter]
    fn lower(&self) -> Option<Vec<Option<f64>>> {
        self.inner.lower.clone()
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(crate::invalid)
    }

    #[staticmethod]
    fn from_json(data: &str) -> PyResult<Self> {
        let c: CapacityLimit = serde_json::from_str(data).map_err(crate::invalid)?;
        CapacityLimit::new(c.name, c.target, c.upper, c.lower)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    fn __eq__(&self, other: &Bound<PyAny>) -> bool {
        other
            .cast::<Self>()
            .is_ok_and(|o| o.get().inner == self.inner)
    }

    fn __repr__(&self) -> String {
        format!(
            "CapacityLimit({:?}, {:?})",
            self.inner.name, self.inner.target
        )
    }
}

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<PyHorizon>()?;
    m.add_class::<PyDestinationRule>()?;
    m.add_class::<PyCapacityLimit>()?;
    Ok(())
}
