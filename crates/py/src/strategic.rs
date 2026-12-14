//! Underground strategic stope and level scheduling bindings.

use std::collections::BTreeMap;

use minescheduling_underground::{
    LevelOpeningSpec, LevelProgression, StrategicSettings, StrategicStopes,
    UndergroundStrategicSchedule, schedule_underground_strategic,
};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::inputs::{PyCapacityLimit, PyDestinationRule, PyHorizon};
use crate::openpit::read_blocks;
use crate::stockpile::{PyBlendingConstraint, PyStockpileSchedule, PyStockpileSpec};
use crate::underground::{PyUndergroundCapacity, ints, pairs};
use crate::{frozen, invalid, to_py};

#[pyclass(module = "minescheduling", name = "LevelOpeningSpec", frozen)]
pub struct PyLevelOpeningSpec {
    pub(crate) inner: LevelOpeningSpec,
}

#[pymethods]
impl PyLevelOpeningSpec {
    #[new]
    #[pyo3(signature = (level_id, capital_cost, access_metres, predecessor_levels = Vec::new(), *, max_levels_opened_per_period = None))]
    fn new(
        level_id: Vec<i32>,
        capital_cost: Vec<f64>,
        access_metres: Vec<f64>,
        predecessor_levels: Vec<(i32, i32)>,
        max_levels_opened_per_period: Option<u32>,
    ) -> PyResult<Self> {
        LevelOpeningSpec::new(
            level_id,
            capital_cost,
            access_metres,
            predecessor_levels,
            max_levels_opened_per_period,
        )
        .map(|inner| Self { inner })
        .map_err(to_py)
    }

    #[getter]
    fn level_id(&self) -> Vec<i32> {
        self.inner.level_id.clone()
    }

    #[getter]
    fn capital_cost(&self) -> Vec<f64> {
        self.inner.capital_cost.clone()
    }

    #[getter]
    fn access_metres(&self) -> Vec<f64> {
        self.inner.access_metres.clone()
    }

    #[getter]
    fn predecessor_levels(&self) -> Vec<(i32, i32)> {
        self.inner.predecessor_levels.clone()
    }

    #[getter]
    fn max_levels_opened_per_period(&self) -> Option<u32> {
        self.inner.max_levels_opened_per_period
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(data: &str) -> PyResult<Self> {
        LevelOpeningSpec::from_json(data)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    fn __eq__(&self, other: &Bound<PyAny>) -> bool {
        other
            .cast::<Self>()
            .is_ok_and(|o| o.get().inner == self.inner)
    }

    fn __repr__(&self) -> String {
        let s = &self.inner;
        format!(
            "LevelOpeningSpec(level_id={:?}, capital_cost={:?}, access_metres={:?}, predecessor_levels={:?}, max_levels_opened_per_period={:?})",
            s.level_id,
            s.capital_cost,
            s.access_metres,
            s.predecessor_levels,
            s.max_levels_opened_per_period
        )
    }
}

/// Rust-side strategic schedule. `minescheduling.UndergroundStrategicScheduleResult` wraps it.
#[pyclass(
    module = "minescheduling",
    name = "_UndergroundStrategicSchedule",
    frozen
)]
pub struct PyUndergroundStrategicSchedule {
    inner: UndergroundStrategicSchedule,
}

#[pymethods]
impl PyUndergroundStrategicSchedule {
    #[getter]
    fn num_stopes(&self) -> usize {
        self.inner.num_stopes()
    }

    #[getter]
    fn num_periods(&self) -> usize {
        self.inner.num_periods()
    }

    #[getter]
    fn num_levels(&self) -> usize {
        self.inner.levels.num_levels()
    }

    #[getter]
    fn stope_id<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u32>>> {
        frozen(py, self.inner.stopes.stope_id.clone())
    }

    #[getter]
    fn stope_level<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        frozen(py, self.inner.stopes.level.clone())
    }

    #[getter]
    fn stope_tonnes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.stopes.tonnes.clone())
    }

    #[getter]
    fn stope_coords<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let flat: Vec<f64> = self.inner.stopes.coords.iter().flatten().copied().collect();
        let array = PyArray1::from_vec(py, flat).reshape([self.inner.num_stopes(), 3])?;
        array.getattr("flags")?.setattr("writeable", false)?;
        Ok(array)
    }

    #[getter]
    fn stope_mining_cost<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let s = &self.inner.stopes;
        let c = self.inner.drive_cost_per_m;
        frozen(
            py,
            (0..s.len())
                .map(|k| s.tonnes[k] * s.mining_cost_per_t[k] + s.drive_metres[k] * c)
                .collect(),
        )
    }

    #[getter]
    fn stope_backfill_cost<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let s = &self.inner.stopes;
        frozen(
            py,
            (0..s.len())
                .map(|k| s.backfill_m3[k] * s.backfill_cost_per_m3[k])
                .collect(),
        )
    }

    #[getter]
    fn stope_backfill_m3<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.stopes.backfill_m3.clone())
    }

    #[getter]
    fn stope_drive_metres<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.stopes.drive_metres.clone())
    }

    #[getter]
    fn stope_cure_lag_periods<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u16>>> {
        frozen(py, self.inner.stopes.cure_lag_periods.clone())
    }

    #[getter]
    fn is_primary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<bool>>> {
        frozen(py, self.inner.is_primary.clone())
    }

    #[getter]
    fn stope_period<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        frozen(py, self.inner.stope_period.clone())
    }

    #[getter]
    fn fill_period<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        frozen(py, self.inner.fill_period.clone())
    }

    #[getter]
    fn level_id<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        frozen(py, self.inner.levels.level_id.clone())
    }

    #[getter]
    fn level_open_period<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        frozen(py, self.inner.level_open_period.clone())
    }

    #[getter]
    fn stope_arcs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u32>>> {
        let flat: Vec<u32> = self
            .inner
            .arcs
            .iter()
            .flat_map(|&(s, p, _)| [s, p])
            .collect();
        let array = PyArray1::from_vec(py, flat).reshape([self.inner.arcs.len(), 2])?;
        array.getattr("flags")?.setattr("writeable", false)?;
        Ok(array)
    }

    #[getter]
    fn arc_lag_periods<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u16>>> {
        frozen(py, self.inner.arcs.iter().map(|a| a.2).collect())
    }

    #[getter]
    fn routing(&self) -> PyStockpileSchedule {
        PyStockpileSchedule {
            inner: self.inner.routing.clone(),
        }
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
    fn exact_optimal(&self) -> bool {
        self.inner.exact_optimal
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
    fn drive_cost_per_m(&self) -> f64 {
        self.inner.drive_cost_per_m
    }

    #[getter]
    fn max_active_levels_per_period(&self) -> Option<u32> {
        self.inner.max_active_levels_per_period
    }

    #[getter]
    fn horizon(&self) -> PyHorizon {
        PyHorizon {
            inner: self.inner.horizon.clone(),
        }
    }

    #[getter]
    fn levels(&self) -> PyLevelOpeningSpec {
        PyLevelOpeningSpec {
            inner: self.inner.levels.clone(),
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
        self.inner.stopes.attributes.keys().cloned().collect()
    }

    fn attribute<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyArray1<f64>>> {
        match self.inner.stopes.attributes.get(name) {
            Some(v) => frozen(py, v.clone()),
            None => Err(crate::raise(
                "MissingColumn",
                format!("the schedule has no stope attribute {name:?}"),
            )),
        }
    }

    fn summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.inner.summary().map_err(to_py)?;
        let out = PyDict::new(py);
        out.set_item("levels_opened", frozen(py, s.levels_opened)?)?;
        out.set_item("active_levels", frozen(py, s.active_levels)?)?;
        out.set_item("max_active_stopes", frozen(py, s.max_active_stopes)?)?;
        out.set_item("development_metres", frozen(py, s.development_metres)?)?;
        out.set_item("hoisting_tonnes", frozen(py, s.hoisting_tonnes)?)?;
        out.set_item("backfill_m3", frozen(py, s.backfill_m3)?)?;
        out.set_item("level_capital", frozen(py, s.level_capital)?)?;
        out.set_item("stope_cost", frozen(py, s.stope_cost)?)?;
        out.set_item("backfill_cost", frozen(py, s.backfill_cost)?)?;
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
        UndergroundStrategicSchedule::from_json(data)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    /// Compares the JSON forms: the fixed-period routing carries a NaN LP bound, and NaN
    /// never equals itself.
    fn __eq__(&self, other: &Bound<PyAny>) -> bool {
        other.cast::<Self>().is_ok_and(
            |o| matches!((o.get().inner.to_json(), self.inner.to_json()), (Ok(a), Ok(b)) if a == b),
        )
    }
}

#[pyfunction]
#[pyo3(signature = (horizon, levels, capacities, destinations, stockpiles, destination_limits, blending, stope_id, stope_coords, stope_level, stope_tonnes, attributes, stope_mining_cost_per_t, stope_backfill_m3, stope_backfill_cost_per_m3, stope_drive_metres, stope_cure_lag_periods, shared_faces, vertical_arcs, primary_flags, level_progression, max_active_levels_per_period, drive_cost_per_m, run_mixing_pass, exact_threshold_stope_periods, window_periods, max_window_free_vars, alpha_points, node_limit, max_memory_bytes, seed))]
fn _schedule_underground_strategic(
    py: Python,
    horizon: PyRef<PyHorizon>,
    levels: PyRef<PyLevelOpeningSpec>,
    capacities: PyRef<PyUndergroundCapacity>,
    destinations: Vec<PyRef<PyDestinationRule>>,
    stockpiles: Vec<PyRef<PyStockpileSpec>>,
    destination_limits: Vec<PyRef<PyCapacityLimit>>,
    blending: Vec<PyRef<PyBlendingConstraint>>,
    stope_id: PyReadonlyArray1<i64>,
    stope_coords: PyReadonlyArray2<f64>,
    stope_level: PyReadonlyArray1<i64>,
    stope_tonnes: PyReadonlyArray1<f64>,
    attributes: BTreeMap<String, PyReadonlyArray1<f64>>,
    stope_mining_cost_per_t: PyReadonlyArray1<f64>,
    stope_backfill_m3: PyReadonlyArray1<f64>,
    stope_backfill_cost_per_m3: PyReadonlyArray1<f64>,
    stope_drive_metres: PyReadonlyArray1<f64>,
    stope_cure_lag_periods: PyReadonlyArray1<i64>,
    shared_faces: PyReadonlyArray2<i64>,
    vertical_arcs: PyReadonlyArray2<i64>,
    primary_flags: Option<PyReadonlyArray1<bool>>,
    level_progression: Vec<String>,
    max_active_levels_per_period: Option<u32>,
    drive_cost_per_m: f64,
    run_mixing_pass: bool,
    exact_threshold_stope_periods: usize,
    window_periods: usize,
    max_window_free_vars: usize,
    alpha_points: Vec<f64>,
    node_limit: u64,
    max_memory_bytes: Option<u64>,
    seed: u64,
) -> PyResult<PyUndergroundStrategicSchedule> {
    let blocks = read_blocks(&stope_coords, &stope_tonnes, &attributes)?;
    let stopes = StrategicStopes {
        stope_id: ints(&stope_id, "stope_id")?,
        coords: blocks.coords,
        level: ints(&stope_level, "stope_level")?,
        tonnes: blocks.tonnes,
        attributes: blocks.attributes,
        mining_cost_per_t: stope_mining_cost_per_t.as_slice()?.to_vec(),
        backfill_m3: stope_backfill_m3.as_slice()?.to_vec(),
        backfill_cost_per_m3: stope_backfill_cost_per_m3.as_slice()?.to_vec(),
        drive_metres: stope_drive_metres.as_slice()?.to_vec(),
        cure_lag_periods: ints(&stope_cure_lag_periods, "stope_cure_lag_periods")?,
    };
    if max_active_levels_per_period == Some(0) {
        return Err(invalid("max_active_levels_per_period must be at least 1"));
    }
    let primary = match &primary_flags {
        Some(p) => Some(p.as_slice()?.to_vec()),
        None => None,
    };
    let settings = StrategicSettings {
        shared_faces: pairs(&shared_faces, "shared_stope_faces")?,
        vertical: pairs(&vertical_arcs, "vertical_stope_arcs")?,
        primary,
        progression: level_progression
            .iter()
            .map(|p| LevelProgression::parse(p))
            .collect::<minescheduling_core::Result<Vec<_>>>()
            .map_err(to_py)?,
        max_active_levels_per_period,
        drive_cost_per_m,
        run_mixing_pass,
        exact_threshold_stope_periods,
        window_periods,
        max_window_free_vars,
        alpha_points,
        node_limit,
        max_memory_bytes,
        seed,
    };
    let horizon = horizon.inner.clone();
    let levels = levels.inner.clone();
    let capacity = capacities.inner.clone();
    let dests: Vec<_> = destinations.iter().map(|d| d.inner.clone()).collect();
    let specs: Vec<_> = stockpiles.iter().map(|s| s.inner.clone()).collect();
    let caps: Vec<_> = destination_limits.iter().map(|c| c.inner.clone()).collect();
    let blends: Vec<_> = blending.iter().map(|b| b.inner.clone()).collect();
    let inner = py
        .detach(|| {
            schedule_underground_strategic(
                &horizon, &levels, stopes, &dests, &specs, &caps, &blends, &capacity, &settings,
            )
        })
        .map_err(to_py)?;
    Ok(PyUndergroundStrategicSchedule { inner })
}

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<PyLevelOpeningSpec>()?;
    m.add_class::<PyUndergroundStrategicSchedule>()?;
    m.add_function(wrap_pyfunction!(_schedule_underground_strategic, m)?)?;
    Ok(())
}
