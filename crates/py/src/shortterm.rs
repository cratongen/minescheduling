//! Short-term scheduling entry point, calendar, limits, targets, and result.

use std::collections::BTreeMap;

use minescheduling_shortterm::{
    AvailabilityCalendar, EquipmentRateLimit, ParentPeriodTarget, ShortTermInput,
    ShortTermSchedule, ShortTermSettings, schedule_shortterm,
};
use numpy::{PyArray1, PyArrayDyn, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

use crate::inputs::PyDestinationRule;
use crate::openpit::{read_arcs, read_blocks};
use crate::stockpile::{PyBlendingConstraint, frozen_nd};
use crate::{frozen, invalid, to_py};

#[pyclass(module = "minescheduling", name = "AvailabilityCalendar", frozen)]
pub struct PyAvailabilityCalendar {
    pub(crate) inner: AvailabilityCalendar,
}

#[pymethods]
impl PyAvailabilityCalendar {
    #[new]
    #[pyo3(signature = (bucket_labels, bucket_hours, parent_period_index, *, resource_availability = None, discount_rate_annual = 0.0))]
    fn new(
        bucket_labels: Vec<String>,
        bucket_hours: Vec<f64>,
        parent_period_index: Vec<i64>,
        resource_availability: Option<BTreeMap<String, Vec<f64>>>,
        discount_rate_annual: f64,
    ) -> PyResult<Self> {
        let parents = parent_period_index
            .iter()
            .map(|&p| {
                u16::try_from(p)
                    .map_err(|_| invalid(format!("parent_period_index {p} is outside [0, 65535]")))
            })
            .collect::<PyResult<Vec<u16>>>()?;
        AvailabilityCalendar::new(
            bucket_labels,
            bucket_hours,
            parents,
            resource_availability.unwrap_or_default(),
            discount_rate_annual,
        )
        .map(|inner| Self { inner })
        .map_err(to_py)
    }

    #[getter]
    fn num_buckets(&self) -> usize {
        self.inner.num_buckets()
    }
    #[getter]
    fn bucket_labels(&self) -> Vec<String> {
        self.inner.labels.clone()
    }
    #[getter]
    fn bucket_hours<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.bucket_hours.clone())
    }
    #[getter]
    fn bucket_years<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.bucket_years())
    }
    #[getter]
    fn parent_period_index<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        frozen(
            py,
            self.inner.parent_period.iter().map(|&p| p as i32).collect(),
        )
    }
    #[getter]
    fn discount_rate_annual(&self) -> f64 {
        self.inner.discount_rate_annual
    }
    #[getter]
    fn discount_factors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.discount_factors.clone())
    }
    #[getter]
    fn resource_availability(&self) -> BTreeMap<String, Vec<f64>> {
        self.inner.availability.clone()
    }
    /// First and last bucket of a parent period, or None.
    fn window(&self, parent_period: usize) -> Option<(usize, usize)> {
        self.inner.window(parent_period)
    }
    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }
    #[staticmethod]
    fn from_json(data: &str) -> PyResult<Self> {
        AvailabilityCalendar::from_json(data)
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
            "AvailabilityCalendar({} buckets, resources={:?})",
            self.inner.num_buckets(),
            self.inner.availability.keys().collect::<Vec<_>>()
        )
    }
}

#[pyclass(module = "minescheduling", name = "EquipmentRateLimit", frozen)]
pub struct PyEquipmentRateLimit {
    pub(crate) inner: EquipmentRateLimit,
}

#[pymethods]
impl PyEquipmentRateLimit {
    #[new]
    #[pyo3(signature = (resource_name, target, nominal_rate_per_hour, *, max_units_active = 1))]
    fn new(
        resource_name: String,
        target: &str,
        nominal_rate_per_hour: f64,
        max_units_active: u32,
    ) -> PyResult<Self> {
        EquipmentRateLimit::new(
            resource_name,
            target,
            nominal_rate_per_hour,
            max_units_active,
        )
        .map(|inner| Self { inner })
        .map_err(to_py)
    }
    #[getter]
    fn resource_name(&self) -> String {
        self.inner.resource_name.clone()
    }
    #[getter]
    fn target(&self) -> String {
        self.inner.target.as_string()
    }
    #[getter]
    fn nominal_rate_per_hour(&self) -> f64 {
        self.inner.nominal_rate_per_hour
    }
    #[getter]
    fn max_units_active(&self) -> u32 {
        self.inner.max_units_active
    }
    /// Capacity in every bucket of `calendar`: hours times availability times units times rate.
    fn capacity<'py>(
        &self,
        py: Python<'py>,
        calendar: PyRef<PyAvailabilityCalendar>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.capacity(&calendar.inner))
    }
    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }
    #[staticmethod]
    fn from_json(data: &str) -> PyResult<Self> {
        EquipmentRateLimit::from_json(data)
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
            "EquipmentRateLimit({:?}, {:?}, nominal_rate_per_hour={}, max_units_active={})",
            self.inner.resource_name,
            self.inner.target.as_string(),
            self.inner.nominal_rate_per_hour,
            self.inner.max_units_active
        )
    }
}

#[pyclass(module = "minescheduling", name = "ParentPeriodTarget", frozen)]
pub struct PyParentPeriodTarget {
    pub(crate) inner: ParentPeriodTarget,
}

#[pymethods]
impl PyParentPeriodTarget {
    #[new]
    #[pyo3(signature = (parent_period, unit_mask, *, target_ore_tonnes = None, target_metal = None, strict_reconciliation = true))]
    fn new(
        parent_period: usize,
        unit_mask: PyReadonlyArray1<bool>,
        target_ore_tonnes: Option<BTreeMap<String, f64>>,
        target_metal: Option<BTreeMap<String, f64>>,
        strict_reconciliation: bool,
    ) -> PyResult<Self> {
        ParentPeriodTarget::new(
            parent_period,
            unit_mask.as_slice()?.to_vec(),
            target_ore_tonnes.unwrap_or_default(),
            target_metal.unwrap_or_default(),
            strict_reconciliation,
        )
        .map(|inner| Self { inner })
        .map_err(to_py)
    }
    #[getter]
    fn parent_period(&self) -> usize {
        self.inner.parent_period
    }
    #[getter]
    fn unit_mask<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<bool>>> {
        frozen(py, self.inner.unit_mask.clone())
    }
    #[getter]
    fn target_ore_tonnes(&self) -> BTreeMap<String, f64> {
        self.inner.target_ore_tonnes.clone()
    }
    #[getter]
    fn target_metal(&self) -> BTreeMap<String, f64> {
        self.inner.target_metal.clone()
    }
    #[getter]
    fn strict_reconciliation(&self) -> bool {
        self.inner.strict_reconciliation
    }
    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }
    #[staticmethod]
    fn from_json(data: &str) -> PyResult<Self> {
        ParentPeriodTarget::from_json(data)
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
            "ParentPeriodTarget({}, {} units, strict_reconciliation={})",
            self.inner.parent_period,
            self.inner.unit_mask.iter().filter(|&&m| m).count(),
            self.inner.strict_reconciliation
        )
    }
}

/// Rust-side short-term schedule. `minescheduling.ShortTermScheduleResult` wraps it.
#[pyclass(module = "minescheduling", name = "_ShortTermSchedule", frozen)]
pub struct PyShortTermSchedule {
    pub(crate) inner: ShortTermSchedule,
}

#[pymethods]
impl PyShortTermSchedule {
    #[getter]
    fn num_units(&self) -> usize {
        self.inner.num_units()
    }
    #[getter]
    fn num_buckets(&self) -> usize {
        self.inner.num_buckets()
    }
    #[getter]
    fn calendar(&self) -> PyAvailabilityCalendar {
        PyAvailabilityCalendar {
            inner: self.inner.input.calendar.clone(),
        }
    }
    #[getter]
    fn coords<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let c = &self.inner.input.coords;
        frozen_nd(py, c.iter().flatten().copied().collect(), vec![c.len(), 3])
    }
    #[getter]
    fn tonnes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.input.tonnes.clone())
    }
    #[getter]
    fn attribute_names(&self) -> Vec<String> {
        self.inner.input.attributes.keys().cloned().collect()
    }
    fn attribute<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyArray1<f64>>> {
        match self.inner.input.attributes.get(name) {
            Some(v) => frozen(py, v.clone()),
            None => Err(crate::raise(
                "MissingColumn",
                format!("the schedule has no attribute {name:?}"),
            )),
        }
    }
    #[getter]
    fn destinations(&self) -> Vec<PyDestinationRule> {
        self.inner
            .input
            .destinations
            .iter()
            .map(|d| PyDestinationRule { inner: d.clone() })
            .collect()
    }
    #[getter]
    fn destination_names(&self) -> Vec<String> {
        self.inner
            .input
            .destinations
            .iter()
            .map(|d| d.name.clone())
            .collect()
    }
    #[getter]
    fn targets(&self) -> Vec<PyParentPeriodTarget> {
        self.inner
            .input
            .targets
            .iter()
            .map(|t| PyParentPeriodTarget { inner: t.clone() })
            .collect()
    }
    #[getter]
    fn equipment_limits(&self) -> Vec<PyEquipmentRateLimit> {
        self.inner
            .input
            .limits
            .iter()
            .map(|l| PyEquipmentRateLimit { inner: l.clone() })
            .collect()
    }
    #[getter]
    fn precedence_arcs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<i64>>> {
        let a = &self.inner.input.arcs;
        frozen_nd(
            py,
            a.iter().flat_map(|&(p, q)| [p as i64, q as i64]).collect(),
            vec![a.len(), 2],
        )
    }
    #[getter]
    fn arc_lag_buckets<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let inp = &self.inner.input;
        frozen(
            py,
            (0..inp.arcs.len())
                .map(|a| inp.arc_lags.get(a).copied().unwrap_or(0) as i64)
                .collect(),
        )
    }
    #[getter]
    fn bucket<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        frozen(py, self.inner.bucket.clone())
    }
    #[getter]
    fn extraction_fractions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let s = &self.inner;
        frozen_nd(
            py,
            s.extraction.clone(),
            vec![s.num_units(), s.num_buckets()],
        )
    }
    #[getter]
    fn routing_fractions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let s = &self.inner;
        frozen_nd(
            py,
            s.routing.clone(),
            vec![s.num_units(), s.num_destinations(), s.num_buckets()],
        )
    }
    #[getter]
    fn value<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let s = &self.inner;
        frozen_nd(
            py,
            s.value.clone(),
            vec![s.num_units(), s.num_destinations()],
        )
    }
    #[getter]
    fn limit_usage<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let s = &self.inner;
        frozen_nd(
            py,
            s.limit_usage.clone(),
            vec![s.input.limits.len(), s.num_buckets()],
        )
    }
    #[getter]
    fn limit_capacity<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let s = &self.inner;
        frozen_nd(
            py,
            s.limit_capacity.clone(),
            vec![s.input.limits.len(), s.num_buckets()],
        )
    }
    #[getter]
    fn mined_tonnes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.mined_tonnes())
    }
    #[getter]
    fn destination_tonnes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let s = &self.inner;
        frozen_nd(
            py,
            s.destination_tonnes(),
            vec![s.num_destinations(), s.num_buckets()],
        )
    }
    #[getter]
    fn cash_flow<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.cash_flow.clone())
    }
    #[getter]
    fn penalty<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.penalty.clone())
    }
    #[getter]
    fn parent_reconciliation_error(&self) -> BTreeMap<String, f64> {
        self.inner.reconciliation.clone()
    }
    #[getter]
    fn objective(&self) -> f64 {
        self.inner.objective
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
    fn allow_partial_polygons(&self) -> bool {
        self.inner.settings.allow_partial
    }
    #[getter]
    fn seed(&self) -> u64 {
        self.inner.settings.seed
    }
    fn verify(&self) -> PyResult<f64> {
        self.inner.verify().map_err(to_py)
    }
    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }
    #[staticmethod]
    fn from_json(data: &str) -> PyResult<Self> {
        ShortTermSchedule::from_json(data)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }
    fn __eq__(&self, other: &Bound<PyAny>) -> bool {
        other.cast::<Self>().is_ok_and(|o| {
            let o = o.get();
            o.inner == self.inner || o.inner.to_json().ok() == self.inner.to_json().ok()
        })
    }
}

#[pyfunction]
#[pyo3(signature = (coords, tonnes, attributes, arcs, arc_lags, calendar, destinations, limits, blending, targets, allow_partial, node_limit, max_memory_bytes, seed))]
fn _schedule_shortterm(
    py: Python,
    coords: PyReadonlyArray2<f64>,
    tonnes: PyReadonlyArray1<f64>,
    attributes: BTreeMap<String, PyReadonlyArray1<f64>>,
    arcs: PyReadonlyArray2<i64>,
    arc_lags: Option<PyReadonlyArray1<i64>>,
    calendar: PyRef<PyAvailabilityCalendar>,
    destinations: Vec<PyRef<PyDestinationRule>>,
    limits: Vec<PyRef<PyEquipmentRateLimit>>,
    blending: Vec<PyRef<PyBlendingConstraint>>,
    targets: Vec<PyRef<PyParentPeriodTarget>>,
    allow_partial: bool,
    node_limit: Option<u64>,
    max_memory_bytes: Option<u64>,
    seed: u64,
) -> PyResult<PyShortTermSchedule> {
    let blocks = read_blocks(&coords, &tonnes, &attributes)?;
    let arcs = read_arcs(&arcs, blocks.tonnes.len())?;
    let arc_lags = match arc_lags {
        None => Vec::new(),
        Some(l) => l
            .as_slice()?
            .iter()
            .map(|&v| {
                u32::try_from(v).map_err(|_| invalid(format!("arc_lag_buckets {v} must be >= 0")))
            })
            .collect::<PyResult<Vec<u32>>>()?,
    };
    let input = ShortTermInput {
        coords: blocks.coords,
        tonnes: blocks.tonnes,
        attributes: blocks.attributes,
        arcs,
        arc_lags,
        calendar: calendar.inner.clone(),
        destinations: destinations.iter().map(|d| d.inner.clone()).collect(),
        limits: limits.iter().map(|l| l.inner.clone()).collect(),
        blending: blending.iter().map(|b| b.inner.clone()).collect(),
        targets: targets.iter().map(|t| t.inner.clone()).collect(),
    };
    let settings = ShortTermSettings {
        allow_partial,
        node_limit,
        max_memory_bytes,
        seed,
    };
    let inner = py
        .detach(|| schedule_shortterm(input, &settings))
        .map_err(to_py)?;
    Ok(PyShortTermSchedule { inner })
}

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<PyAvailabilityCalendar>()?;
    m.add_class::<PyEquipmentRateLimit>()?;
    m.add_class::<PyParentPeriodTarget>()?;
    m.add_class::<PyShortTermSchedule>()?;
    m.add_function(wrap_pyfunction!(_schedule_shortterm, m)?)?;
    Ok(())
}
