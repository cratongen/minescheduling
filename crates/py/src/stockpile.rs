//! Cut-off policy, stockpile, blending, and routing bindings.

use std::collections::BTreeMap;

use minescheduling_core::UnitSettings;
use minescheduling_openpit::{
    BlendingConstraint, EdgeMethod, LaneConfig, LaneCutoffSchedule, RestrictedMilp, SlpSettings,
    StockpileSchedule, StockpileSettings, StockpileSpec, bin_edges, optimize_lane_cutoffs,
    schedule_openpit_stockpiles_blending,
};
use numpy::{
    PyArray1, PyArrayDyn, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::prelude::*;

use crate::inputs::{PyCapacityLimit, PyDestinationRule, PyHorizon};
use crate::openpit::{VariantArg, read_arcs, read_blocks, read_variants};
use crate::{frozen, invalid, to_py};

pub(crate) fn frozen_nd<'py, T: numpy::Element>(
    py: Python<'py>,
    values: Vec<T>,
    shape: Vec<usize>,
) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    let array = PyArray1::from_vec(py, values).reshape(shape)?;
    array.getattr("flags")?.setattr("writeable", false)?;
    Ok(array)
}

#[pyclass(module = "minescheduling", name = "LaneConfig", frozen)]
pub struct PyLaneConfig {
    inner: LaneConfig,
}

#[pymethods]
impl PyLaneConfig {
    #[new]
    #[pyo3(signature = (*, price, selling_cost, milling_cost_per_t, mining_cost_per_t, fixed_cost_per_year, recovery, mining_capacity_tpy, milling_capacity_tpy, refining_capacity_py, discount_rate))]
    fn new(
        price: f64,
        selling_cost: f64,
        milling_cost_per_t: f64,
        mining_cost_per_t: f64,
        fixed_cost_per_year: f64,
        recovery: f64,
        mining_capacity_tpy: f64,
        milling_capacity_tpy: f64,
        refining_capacity_py: f64,
        discount_rate: f64,
    ) -> PyResult<Self> {
        let inner = LaneConfig {
            price,
            selling_cost,
            milling_cost_per_t,
            mining_cost_per_t,
            fixed_cost_per_year,
            recovery,
            mining_capacity_tpy,
            milling_capacity_tpy,
            refining_capacity_py,
            discount_rate,
        };
        inner.validate().map_err(to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn price(&self) -> f64 {
        self.inner.price
    }
    #[getter]
    fn selling_cost(&self) -> f64 {
        self.inner.selling_cost
    }
    #[getter]
    fn milling_cost_per_t(&self) -> f64 {
        self.inner.milling_cost_per_t
    }
    #[getter]
    fn mining_cost_per_t(&self) -> f64 {
        self.inner.mining_cost_per_t
    }
    #[getter]
    fn fixed_cost_per_year(&self) -> f64 {
        self.inner.fixed_cost_per_year
    }
    #[getter]
    fn recovery(&self) -> f64 {
        self.inner.recovery
    }
    #[getter]
    fn mining_capacity_tpy(&self) -> f64 {
        self.inner.mining_capacity_tpy
    }
    #[getter]
    fn milling_capacity_tpy(&self) -> f64 {
        self.inner.milling_capacity_tpy
    }
    #[getter]
    fn refining_capacity_py(&self) -> f64 {
        self.inner.refining_capacity_py
    }
    #[getter]
    fn discount_rate(&self) -> f64 {
        self.inner.discount_rate
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(|e| invalid(format!("LaneConfig to_json: {e}")))
    }

    #[staticmethod]
    fn from_json(data: &str) -> PyResult<Self> {
        let inner: LaneConfig = serde_json::from_str(data)
            .map_err(|e| invalid(format!("LaneConfig from_json: {e}")))?;
        inner.validate().map_err(to_py)?;
        Ok(Self { inner })
    }

    fn __eq__(&self, other: &Bound<PyAny>) -> bool {
        other
            .cast::<Self>()
            .is_ok_and(|o| o.get().inner == self.inner)
    }

    fn __repr__(&self) -> String {
        format!(
            "LaneConfig(price={}, mining_capacity_tpy={}, milling_capacity_tpy={}, refining_capacity_py={})",
            self.inner.price,
            self.inner.mining_capacity_tpy,
            self.inner.milling_capacity_tpy,
            self.inner.refining_capacity_py
        )
    }
}

#[pyclass(module = "minescheduling", name = "_LaneCutoffSchedule", frozen)]
pub struct PyLaneSchedule {
    inner: LaneCutoffSchedule,
}

#[pymethods]
impl PyLaneSchedule {
    /// Per-step columns.
    fn columns<'py>(&self, py: Python<'py>) -> PyResult<Vec<(String, Bound<'py, PyArray1<f64>>)>> {
        let s = &self.inner;
        let mut out = Vec::new();
        for (name, col) in [
            ("remaining_reserve_tonnes", &s.remaining_reserve_tonnes),
            ("step_tonnes", &s.step_tonnes),
            ("start_year_dp", &s.start_year_dp),
            ("cutoff_dp", &s.cutoff_dp),
            ("ore_tonnes_dp", &s.ore_tonnes_dp),
            ("recovered_metal_dp", &s.recovered_metal_dp),
            ("remaining_npv_dp", &s.remaining_npv_dp),
            ("cutoff_lane", &s.cutoff_lane),
            ("remaining_npv_lane", &s.remaining_npv_lane),
        ] {
            out.push((name.to_string(), frozen(py, col.clone())?));
        }
        for (name, col) in ["gm", "gh", "gk", "gmh", "ghk", "gmk"]
            .iter()
            .zip(&s.limiting)
        {
            out.push((name.to_string(), frozen(py, col.clone())?));
        }
        Ok(out)
    }

    #[getter]
    fn config(&self) -> PyLaneConfig {
        PyLaneConfig {
            inner: self.inner.config.clone(),
        }
    }
    #[getter]
    fn npv_dp(&self) -> f64 {
        self.inner.npv_dp
    }
    #[getter]
    fn npv_lane_fixed_point(&self) -> f64 {
        self.inner.npv_lane_fixed_point
    }
    #[getter]
    fn npv_lane_one_pass(&self) -> f64 {
        self.inner.npv_lane_one_pass
    }
    #[getter]
    fn npv_breakeven(&self) -> f64 {
        self.inner.npv_breakeven
    }
    #[getter]
    fn mine_life_years_dp(&self) -> f64 {
        self.inner.mine_life_years_dp
    }
    #[getter]
    fn lane_iterations(&self) -> usize {
        self.inner.lane_iterations
    }
    #[getter]
    fn lane_converged(&self) -> bool {
        self.inner.lane_converged
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(data: &str) -> PyResult<Self> {
        LaneCutoffSchedule::from_json(data)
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

#[pyfunction]
#[pyo3(signature = (tonnes, grades, config, num_steps))]
fn _optimize_lane_cutoffs(
    py: Python,
    tonnes: PyReadonlyArray2<f64>,
    grades: PyReadonlyArray2<f64>,
    config: PyRef<PyLaneConfig>,
    num_steps: usize,
) -> PyResult<PyLaneSchedule> {
    if tonnes.shape() != grades.shape() {
        return Err(invalid(format!(
            "increment_tonnes has shape {:?} and increment_grades {:?}",
            tonnes.shape(),
            grades.shape()
        )));
    }
    let parcels = tonnes.shape()[1];
    let (t, g) = (tonnes.as_slice()?.to_vec(), grades.as_slice()?.to_vec());
    let cfg = config.inner.clone();
    let inner = py
        .detach(|| optimize_lane_cutoffs(&t, &g, parcels, &cfg, num_steps))
        .map_err(to_py)?;
    Ok(PyLaneSchedule { inner })
}

#[pyfunction]
#[pyo3(signature = (grades, tonnes, num_bins, method))]
fn _bin_edges(
    grades: PyReadonlyArray1<f64>,
    tonnes: PyReadonlyArray1<f64>,
    num_bins: usize,
    method: &str,
) -> PyResult<(Vec<f64>, f64)> {
    let method = EdgeMethod::parse(method).map_err(to_py)?;
    bin_edges(grades.as_slice()?, tonnes.as_slice()?, num_bins, method).map_err(to_py)
}

#[pyclass(module = "minescheduling", name = "StockpileSpec", frozen)]
pub struct PyStockpileSpec {
    pub(crate) inner: StockpileSpec,
}

#[pymethods]
impl PyStockpileSpec {
    #[new]
    #[pyo3(signature = (name, binning_attribute, *, num_bins = 4, bin_edges = None, edge_method = "dp", min_grade = None, max_grade = None, max_capacity_tonnes = None, holding_cost_per_t = 0.0, reclaim_destinations = vec!["mill".to_string()], reclaim_cost_per_t = 0.5))]
    fn new(
        name: String,
        binning_attribute: String,
        num_bins: usize,
        bin_edges: Option<Vec<f64>>,
        edge_method: &str,
        min_grade: Option<f64>,
        max_grade: Option<f64>,
        max_capacity_tonnes: Option<f64>,
        holding_cost_per_t: f64,
        reclaim_destinations: Vec<String>,
        reclaim_cost_per_t: f64,
    ) -> PyResult<Self> {
        let inner = StockpileSpec {
            name,
            binning_attribute,
            num_bins,
            bin_edges,
            edge_method: EdgeMethod::parse(edge_method).map_err(to_py)?,
            min_grade,
            max_grade,
            max_capacity_tonnes,
            holding_cost_per_t,
            reclaim_destinations,
            reclaim_cost_per_t,
        };
        inner.validate().map_err(to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn name(&self) -> String {
        self.inner.name.clone()
    }
    #[getter]
    fn binning_attribute(&self) -> String {
        self.inner.binning_attribute.clone()
    }
    #[getter]
    fn num_bins(&self) -> usize {
        self.inner.num_bins
    }
    #[getter]
    fn bin_edges(&self) -> Option<Vec<f64>> {
        self.inner.bin_edges.clone()
    }
    #[getter]
    fn edge_method(&self) -> &'static str {
        self.inner.edge_method.as_str()
    }
    #[getter]
    fn min_grade(&self) -> Option<f64> {
        self.inner.min_grade
    }
    #[getter]
    fn max_grade(&self) -> Option<f64> {
        self.inner.max_grade
    }
    #[getter]
    fn max_capacity_tonnes(&self) -> Option<f64> {
        self.inner.max_capacity_tonnes
    }
    #[getter]
    fn holding_cost_per_t(&self) -> f64 {
        self.inner.holding_cost_per_t
    }
    #[getter]
    fn reclaim_destinations(&self) -> Vec<String> {
        self.inner.reclaim_destinations.clone()
    }
    #[getter]
    fn reclaim_cost_per_t(&self) -> f64 {
        self.inner.reclaim_cost_per_t
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(data: &str) -> PyResult<Self> {
        StockpileSpec::from_json(data)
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
            "StockpileSpec({:?}, binning_attribute={:?}, num_bins={})",
            self.inner.name, self.inner.binning_attribute, self.inner.num_bins
        )
    }
}

/// None, one bound for every period, or one bound (or None) per period.
fn bound_list(value: Option<&Bound<PyAny>>) -> PyResult<Vec<Option<f64>>> {
    match value {
        None => Ok(Vec::new()),
        Some(v) if v.is_none() => Ok(Vec::new()),
        Some(v) => match v.extract::<f64>() {
            Ok(x) => Ok(vec![Some(x)]),
            Err(_) => v.extract::<Vec<Option<f64>>>().map_err(|_| {
                invalid("a grade bound must be a float, None, or a sequence of floats or None")
            }),
        },
    }
}

#[pyclass(module = "minescheduling", name = "BlendingConstraint", frozen)]
pub struct PyBlendingConstraint {
    pub(crate) inner: BlendingConstraint,
}

#[pymethods]
impl PyBlendingConstraint {
    #[new]
    #[pyo3(signature = (destination, attribute, *, min_grade = None, max_grade = None, soft_penalty_per_unit = None))]
    fn new(
        destination: String,
        attribute: String,
        min_grade: Option<&Bound<PyAny>>,
        max_grade: Option<&Bound<PyAny>>,
        soft_penalty_per_unit: Option<f64>,
    ) -> PyResult<Self> {
        let inner = BlendingConstraint {
            destination,
            attribute,
            min_grade: bound_list(min_grade)?,
            max_grade: bound_list(max_grade)?,
            soft_penalty_per_unit,
        };
        inner.validate().map_err(to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn destination(&self) -> String {
        self.inner.destination.clone()
    }
    #[getter]
    fn attribute(&self) -> String {
        self.inner.attribute.clone()
    }
    #[getter]
    fn min_grade(&self) -> Vec<Option<f64>> {
        self.inner.min_grade.clone()
    }
    #[getter]
    fn max_grade(&self) -> Vec<Option<f64>> {
        self.inner.max_grade.clone()
    }
    #[getter]
    fn soft_penalty_per_unit(&self) -> Option<f64> {
        self.inner.soft_penalty_per_unit
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(data: &str) -> PyResult<Self> {
        BlendingConstraint::from_json(data)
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
            "BlendingConstraint({:?}, {:?}, soft={})",
            self.inner.destination,
            self.inner.attribute,
            self.inner.soft_penalty_per_unit.is_some()
        )
    }
}

#[pyclass(module = "minescheduling", name = "_StockpileSchedule", frozen)]
pub struct PyStockpileSchedule {
    pub(crate) inner: StockpileSchedule,
}

#[pymethods]
impl PyStockpileSchedule {
    #[getter]
    fn num_blocks(&self) -> usize {
        self.inner.num_blocks()
    }
    #[getter]
    fn num_periods(&self) -> usize {
        self.inner.num_periods()
    }
    #[getter]
    fn horizon(&self) -> PyHorizon {
        PyHorizon {
            inner: self.inner.horizon.clone(),
        }
    }
    #[getter]
    fn destination_names(&self) -> Vec<String> {
        self.inner
            .destinations
            .iter()
            .map(|d| d.name.clone())
            .collect()
    }
    #[getter]
    fn destinations(&self) -> Vec<PyDestinationRule> {
        self.inner
            .destinations
            .iter()
            .map(|d| PyDestinationRule { inner: d.clone() })
            .collect()
    }
    #[getter]
    fn destination_kinds(&self) -> Vec<&'static str> {
        self.inner
            .destinations
            .iter()
            .map(|d| d.kind.as_str())
            .collect()
    }
    #[getter]
    fn stockpile_names(&self) -> Vec<String> {
        self.inner
            .stockpiles
            .iter()
            .map(|s| s.name.clone())
            .collect()
    }
    #[getter]
    fn sink_names(&self) -> Vec<String> {
        self.inner.sink_names()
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
                format!("the schedule has no attribute {name:?}"),
            )),
        }
    }
    #[getter]
    fn tonnes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.tonnes.clone())
    }
    #[getter]
    fn period<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        frozen(py, self.inner.period.clone())
    }
    #[getter]
    fn routing_fractions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let s = &self.inner;
        frozen_nd(
            py,
            s.routing.clone(),
            vec![s.num_blocks(), s.sink_names().len()],
        )
    }
    #[getter]
    fn bin_of<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<i32>>> {
        let s = &self.inner;
        frozen_nd(
            py,
            s.bin_of.clone(),
            vec![s.stockpiles.len(), s.num_blocks()],
        )
    }
    #[getter]
    fn bin_edges<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyArray1<f64>>>> {
        self.inner
            .bin_edges
            .iter()
            .map(|e| frozen(py, e.clone()))
            .collect()
    }
    fn _shape(&self, what: &str) -> Vec<usize> {
        let s = &self.inner;
        let (k, j, t, d, q) = (
            s.stockpiles.len(),
            s.max_bins,
            s.num_periods(),
            s.destinations.len(),
            s.attributes.len(),
        );
        match what {
            "kjt" => vec![k, j, t],
            "kjdt" => vec![k, j, d, t],
            "kjtq" => vec![k, j, t, q],
            _ => vec![k, j, q],
        }
    }
    #[getter]
    fn bin_lower<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        frozen_nd(py, self.inner.bin_lower.clone(), self._shape("kjq"))
    }
    #[getter]
    fn bin_upper<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        frozen_nd(py, self.inner.bin_upper.clone(), self._shape("kjq"))
    }
    #[getter]
    fn bin_inflow_tonnes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        frozen_nd(py, self.inner.bin_inflow_tonnes.clone(), self._shape("kjt"))
    }
    #[getter]
    fn bin_reclaim_tonnes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        frozen_nd(
            py,
            self.inner.bin_reclaim_tonnes.clone(),
            self._shape("kjdt"),
        )
    }
    #[getter]
    fn bin_closing_tonnes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        frozen_nd(
            py,
            self.inner.bin_closing_tonnes.clone(),
            self._shape("kjt"),
        )
    }
    #[getter]
    fn mixed_grade<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        frozen_nd(py, self.inner.mixed_grade.clone(), self._shape("kjtq"))
    }
    #[getter]
    fn cash_flow<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.cash_flow.clone())
    }
    #[getter]
    fn v_bin(&self) -> f64 {
        self.inner.v_bin
    }
    #[getter]
    fn v_true_of_binned_plan(&self) -> f64 {
        self.inner.v_true_of_binned_plan
    }
    #[getter]
    fn delta_v_bound(&self) -> f64 {
        self.inner.delta_v_bound
    }
    #[getter]
    fn v_mix(&self) -> Option<f64> {
        self.inner.v_mix
    }
    #[getter]
    fn v_mix_upper_bound(&self) -> f64 {
        self.inner.v_mix_upper_bound
    }
    #[getter]
    fn lp_upper_bound(&self) -> f64 {
        self.inner.lp_upper_bound
    }
    #[getter]
    fn method(&self) -> String {
        self.inner.method.clone()
    }
    #[getter]
    fn toposort_threshold(&self) -> Option<f64> {
        self.inner.toposort_threshold
    }
    #[getter]
    fn toposort_variant(&self) -> Option<usize> {
        self.inner.toposort_variant
    }
    #[getter]
    fn milp_status(&self) -> Option<String> {
        self.inner.milp_status.clone()
    }
    #[getter]
    fn slp_iterations(&self) -> usize {
        self.inner.slp_iterations
    }
    #[getter]
    fn slp_accepted(&self) -> usize {
        self.inner.slp_accepted
    }

    fn verify_balance(&self) -> PyResult<f64> {
        self.inner.verify_balance().map_err(to_py)
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(data: &str) -> PyResult<Self> {
        StockpileSchedule::from_json(data)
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

#[pyfunction]
#[pyo3(signature = (coords, tonnes, attributes, arcs, horizon, destinations, stockpiles, capacities, blending, period, alpha_points, run_mixing_pass, slp_max_iters, slp_initial_trust_radius, slp_rel_tol, max_memory_bytes, seed, toposort_variants, restricted_milp=None, milp_node_limit=None))]
fn _schedule_openpit_stockpiles_blending(
    py: Python,
    coords: PyReadonlyArray2<f64>,
    tonnes: PyReadonlyArray1<f64>,
    attributes: BTreeMap<String, PyReadonlyArray1<f64>>,
    arcs: PyReadonlyArray2<i64>,
    horizon: PyRef<PyHorizon>,
    destinations: Vec<PyRef<PyDestinationRule>>,
    stockpiles: Vec<PyRef<PyStockpileSpec>>,
    capacities: Vec<PyRef<PyCapacityLimit>>,
    blending: Vec<PyRef<PyBlendingConstraint>>,
    period: Option<PyReadonlyArray1<i32>>,
    alpha_points: Vec<f64>,
    run_mixing_pass: bool,
    slp_max_iters: usize,
    slp_initial_trust_radius: f64,
    slp_rel_tol: f64,
    max_memory_bytes: Option<u64>,
    seed: u64,
    toposort_variants: Vec<VariantArg>,
    restricted_milp: Option<&str>,
    milp_node_limit: Option<u64>,
) -> PyResult<PyStockpileSchedule> {
    let blocks = read_blocks(&coords, &tonnes, &attributes)?;
    let arcs = read_arcs(&arcs, blocks.tonnes.len())?;
    let horizon = horizon.inner.clone();
    let dests: Vec<_> = destinations.iter().map(|d| d.inner.clone()).collect();
    let specs: Vec<_> = stockpiles.iter().map(|s| s.inner.clone()).collect();
    let caps: Vec<_> = capacities.iter().map(|c| c.inner.clone()).collect();
    let blends: Vec<_> = blending.iter().map(|b| b.inner.clone()).collect();
    let period = match period {
        Some(p) => Some(p.as_slice()?.to_vec()),
        None => None,
    };
    let settings = StockpileSettings {
        period,
        alpha_points,
        run_mixing_pass,
        slp: SlpSettings {
            max_iters: slp_max_iters,
            initial_trust_radius: slp_initial_trust_radius,
            rel_tol: slp_rel_tol,
        },
        engine: UnitSettings {
            max_memory_bytes,
            seed,
            toposort_variants: read_variants(toposort_variants)?,
            ..UnitSettings::default()
        },
        restricted_milp: restricted_milp
            .map(RestrictedMilp::parse)
            .transpose()
            .map_err(to_py)?,
        milp_node_limit,
    };
    let inner = py
        .detach(|| {
            schedule_openpit_stockpiles_blending(
                blocks, arcs, &horizon, &dests, &specs, &caps, &blends, &settings,
            )
        })
        .map_err(to_py)?;
    Ok(PyStockpileSchedule { inner })
}

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<PyLaneConfig>()?;
    m.add_class::<PyLaneSchedule>()?;
    m.add_class::<PyStockpileSpec>()?;
    m.add_class::<PyBlendingConstraint>()?;
    m.add_class::<PyStockpileSchedule>()?;
    m.add_function(wrap_pyfunction!(_optimize_lane_cutoffs, m)?)?;
    m.add_function(wrap_pyfunction!(_bin_edges, m)?)?;
    m.add_function(wrap_pyfunction!(_schedule_openpit_stockpiles_blending, m)?)?;
    Ok(())
}
