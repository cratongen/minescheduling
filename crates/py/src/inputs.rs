//! Horizon, destination, and capacity types.

use minescheduling_core::{CapacityLimit, DestinationKind, DestinationRule, Horizon};
use pyo3::prelude::*;

use crate::convert::wrap;
use crate::{invalid, to_py};

py_class!(PyHorizon, "Horizon", Horizon, {
    getters {
        call usize { num_periods }
        clone Vec<f64> { period_years }
        arr1 f64 { cumulative_years }
        copy f64 { discount_rate, geological_risk_rate }
        arr1 discount_factors (economic_df) -> f64;
        arr1 risk_discount_factors (risk_df) -> f64;
        clone Vec<String> { labels }
    }
    std(inner, direct);
    extra {
        #[new]
        #[pyo3(signature = (period_years, *, discount_rate, geological_risk_rate = None, labels = None))]
        fn new(period_years: Vec<f64>, discount_rate: f64, geological_risk_rate: Option<f64>, labels: Option<Vec<String>>) -> PyResult<Self> {
            wrap(Horizon::new(period_years, discount_rate, geological_risk_rate, labels))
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
});

py_class!(PyDestinationRule, "DestinationRule", DestinationRule, {
    getters {
        clone String { name }
        str_ref { kind }
        clone Option<String> { metal_attribute }
        copy f64 { recovery, net_price, processing_cost_per_t, mining_cost_per_t }
    }
    eq(direct);
    extra {
        #[new]
        #[pyo3(signature = (name, kind, *, metal_attribute = None, recovery = 1.0, net_price = 0.0, processing_cost_per_t = 0.0, mining_cost_per_t = 0.0))]
        fn new(
            name: String, kind: &str, metal_attribute: Option<String>, recovery: f64,
            net_price: f64, processing_cost_per_t: f64, mining_cost_per_t: f64,
        ) -> PyResult<Self> {
            let kind = DestinationKind::parse(kind).map_err(to_py)?;
            wrap(DestinationRule::new(name, kind, metal_attribute, recovery, net_price, processing_cost_per_t, mining_cost_per_t))
        }
        fn to_json(&self, py: Python<'_>) -> PyResult<String> {
            py.detach(|| serde_json::to_string(&self.inner)).map_err(invalid)
        }
        #[staticmethod]
        fn from_json(py: Python<'_>, data: &str) -> PyResult<Self> {
            let d: DestinationRule = py.detach(|| serde_json::from_str(data)).map_err(invalid)?;
            wrap(DestinationRule::new(d.name, d.kind, d.metal_attribute, d.recovery, d.net_price, d.processing_cost_per_t, d.mining_cost_per_t))
        }
        fn __repr__(&self) -> String { format!("DestinationRule({:?}, {:?})", self.inner.name, self.inner.kind.as_str()) }
    }
});

py_class!(PyCapacityLimit, "CapacityLimit", CapacityLimit, {
    getters {
        clone String { name, target }
        clone Vec<Option<f64>> { upper }
        clone Option<Vec<Option<f64>>> { lower }
    }
    eq(direct);
    extra {
        #[new]
        #[pyo3(signature = (name, target, *, upper, lower = None))]
        fn new(name: String, target: String, upper: Vec<Option<f64>>, lower: Option<Vec<Option<f64>>>) -> PyResult<Self> {
            wrap(CapacityLimit::new(name, target, upper, lower))
        }
        fn to_json(&self, py: Python<'_>) -> PyResult<String> {
            py.detach(|| serde_json::to_string(&self.inner)).map_err(invalid)
        }
        #[staticmethod]
        fn from_json(py: Python<'_>, data: &str) -> PyResult<Self> {
            let c: CapacityLimit = py.detach(|| serde_json::from_str(data)).map_err(invalid)?;
            wrap(CapacityLimit::new(c.name, c.target, c.upper, c.lower))
        }
        fn __repr__(&self) -> String { format!("CapacityLimit({:?}, {:?})", self.inner.name, self.inner.target) }
    }
});

register_module!(classes: [PyHorizon, PyDestinationRule, PyCapacityLimit], fns: []);
