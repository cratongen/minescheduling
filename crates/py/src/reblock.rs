//! Reblocked units over SMU detail: deterministic and stochastic.

use std::collections::BTreeMap;

use minescheduling_openpit::{
    DbsSettings, ReblockedUnits, SmuInput, reblock_smus, schedule_reblocked_units,
};
use minescheduling_stochastic::{
    RealizationAggregator, SmuChunkView, StochasticSettings, UnitRealizations,
    schedule_reblocked_stochastic,
};
use numpy::{
    PyArray1, PyArrayDyn, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::types::PyIterator;

use crate::inputs::{PyCapacityLimit, PyDestinationRule, PyHorizon};
use crate::openpit::{PySchedule, engine};
use crate::stochastic::{PyPeriodCvarConfig, PyStochasticSchedule, PyTargetDeviationRow};
use crate::{frozen, invalid, to_py};

/// A new read-only array of the given shape.
fn shaped<'py>(
    py: Python<'py>,
    values: Vec<f64>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let array = PyArray1::from_vec(py, values).reshape(shape.to_vec())?;
    array.getattr("flags")?.setattr("writeable", false)?;
    Ok(array)
}

fn lattice_arcs(arcs: &PyReadonlyArray2<i64>) -> PyResult<Vec<(u64, u64)>> {
    let shape = arcs.shape();
    if shape[1] != 2 && shape[0] != 0 {
        return Err(invalid(format!(
            "precedence_arcs must have shape (E, 2); got ({}, {})",
            shape[0], shape[1]
        )));
    }
    let mut out = Vec::with_capacity(shape[0]);
    for (row, pair) in arcs.as_slice()?.chunks_exact(2).enumerate() {
        if pair[0] < 0 || pair[1] < 0 {
            return Err(invalid(format!(
                "precedence arc {row} = ({}, {}) names a negative unit lattice cell",
                pair[0], pair[1]
            )));
        }
        out.push((pair[0] as u64, pair[1] as u64));
    }
    Ok(out)
}

fn position(names: &[String], name: &str) -> PyResult<usize> {
    names.iter().position(|n| n == name).ok_or_else(|| {
        crate::raise(
            "MissingColumn",
            format!("attribute {name:?} is not one of {names:?}"),
        )
    })
}

/// Rust-side reblocked units. `minescheduling.ReblockedUnits` wraps it.
#[pyclass(module = "minescheduling", name = "_ReblockedUnits", frozen)]
pub struct PyReblockedUnits {
    pub(crate) inner: ReblockedUnits,
}

#[pymethods]
impl PyReblockedUnits {
    #[getter]
    fn num_smus(&self) -> usize {
        self.inner.num_smus()
    }

    #[getter]
    fn num_units(&self) -> usize {
        self.inner.num_units()
    }

    #[getter]
    fn factor(&self) -> (usize, usize, usize) {
        self.inner.factor.into()
    }

    #[getter]
    fn origin(&self) -> (f64, f64, f64) {
        self.inner.smus.origin.into()
    }

    #[getter]
    fn smu_size(&self) -> (f64, f64, f64) {
        self.inner.smus.size.into()
    }

    #[getter]
    fn smu_count(&self) -> (usize, usize, usize) {
        self.inner.smus.count.into()
    }

    #[getter]
    fn unit_size(&self) -> (f64, f64, f64) {
        self.inner.unit_size().into()
    }

    #[getter]
    fn unit_count(&self) -> (usize, usize, usize) {
        self.inner.unit_count.into()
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
    fn attribute_names(&self) -> Vec<String> {
        self.inner.attribute_names()
    }

    #[getter]
    fn caller_values(&self) -> bool {
        self.inner.caller_values
    }

    #[getter]
    fn unit_cell<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        frozen(py, self.inner.unit_cell.iter().map(|&c| c as i64).collect())
    }

    #[getter]
    fn unit_centres<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let flat = self.inner.unit_centres().into_iter().flatten().collect();
        shaped(py, flat, &[self.inner.num_units(), 3])
    }

    #[getter]
    fn smu_cell<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        frozen(py, self.inner.smus.cell.iter().map(|&c| c as i64).collect())
    }

    #[getter]
    fn smu_unit<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        frozen(
            py,
            self.inner.smu_unit.iter().map(|&u| i64::from(u)).collect(),
        )
    }

    #[getter]
    fn smu_destination<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        frozen(
            py,
            self.inner
                .smu_destination
                .iter()
                .map(|&d| d as i32)
                .collect(),
        )
    }

    #[getter]
    fn smu_value<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.smu_value.clone())
    }

    #[getter]
    fn smu_tonnes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.smus.tonnes.clone())
    }

    #[getter]
    fn tonnes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.tonnes.clone())
    }

    #[getter]
    fn value<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.value.clone())
    }

    #[getter]
    fn destination_tonnes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let u = &self.inner;
        shaped(
            py,
            u.destination_tonnes.clone(),
            &[u.num_units(), u.destinations.len()],
        )
    }

    /// Tonnes times the attribute, per unit and destination.
    fn destination_metal<'py>(
        &self,
        py: Python<'py>,
        attribute: &str,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let u = &self.inner;
        let names = u.attribute_names();
        let a = position(&names, attribute)?;
        let flat = u
            .destination_metal
            .iter()
            .skip(a)
            .step_by(names.len())
            .copied()
            .collect();
        shaped(py, flat, &[u.num_units(), u.destinations.len()])
    }

    fn verify_balance(&self) -> PyResult<f64> {
        self.inner.verify_balance().map_err(to_py)
    }

    /// Arcs between units from arcs between cells of the unit lattice.
    fn unit_arcs<'py>(
        &self,
        py: Python<'py>,
        arcs: PyReadonlyArray2<i64>,
    ) -> PyResult<Bound<'py, PyArrayDyn<i64>>> {
        let pairs = self.inner.unit_arcs(&lattice_arcs(&arcs)?).map_err(to_py)?;
        let flat: Vec<i64> = pairs
            .iter()
            .flat_map(|&(i, j)| [i64::from(i), i64::from(j)])
            .collect();
        let array = PyArray1::from_vec(py, flat).reshape(vec![pairs.len(), 2])?;
        array.getattr("flags")?.setattr("writeable", false)?;
        Ok(array)
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(text: &str) -> PyResult<Self> {
        Ok(Self {
            inner: ReblockedUnits::from_json(text).map_err(to_py)?,
        })
    }

    fn __eq__(&self, other: &Bound<PyAny>) -> bool {
        other
            .cast::<Self>()
            .is_ok_and(|o| o.get().inner == self.inner)
    }
}

/// Rust-side unit sums of SMU realizations. `minescheduling.UnitRealizations` wraps it.
#[pyclass(module = "minescheduling", name = "_UnitRealizations", frozen)]
pub struct PyUnitRealizations {
    pub(crate) inner: UnitRealizations,
}

#[pymethods]
impl PyUnitRealizations {
    #[getter]
    fn num_units(&self) -> usize {
        self.inner.num_units
    }

    #[getter]
    fn num_scenarios(&self) -> usize {
        self.inner.num_scenarios
    }

    #[getter]
    fn num_destinations(&self) -> usize {
        self.inner.num_destinations
    }

    #[getter]
    fn attribute_names(&self) -> Vec<String> {
        self.inner.attribute_names.clone()
    }

    #[getter]
    fn realized_smus(&self) -> usize {
        self.inner.realized_smus
    }

    #[getter]
    fn tonnes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let r = &self.inner;
        shaped(
            py,
            r.tonnes.clone(),
            &[r.num_units, r.num_scenarios, r.num_destinations],
        )
    }

    /// Tonnes times the attribute, per unit, scenario and destination.
    fn metal<'py>(
        &self,
        py: Python<'py>,
        attribute: &str,
    ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let r = &self.inner;
        let a = position(&r.attribute_names, attribute)?;
        let flat = r
            .metal
            .iter()
            .skip(a)
            .step_by(r.attribute_names.len())
            .copied()
            .collect();
        shaped(
            py,
            flat,
            &[r.num_units, r.num_scenarios, r.num_destinations],
        )
    }

    #[getter]
    fn value<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        let r = &self.inner;
        shaped(py, r.value.clone(), &[r.num_units, r.num_scenarios])
    }

    fn verify_balance(&self) -> PyResult<f64> {
        self.inner.verify_balance().map_err(to_py)
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(text: &str) -> PyResult<Self> {
        Ok(Self {
            inner: UnitRealizations::from_json(text).map_err(to_py)?,
        })
    }

    fn __eq__(&self, other: &Bound<PyAny>) -> bool {
        other
            .cast::<Self>()
            .is_ok_and(|o| o.get().inner == self.inner)
    }
}

#[pyfunction]
#[pyo3(signature = (origin, size, count, cell, tonnes, attributes, values, factor, destinations))]
fn _reblock_smus(
    py: Python,
    origin: [f64; 3],
    size: [f64; 3],
    count: [usize; 3],
    cell: PyReadonlyArray1<i64>,
    tonnes: PyReadonlyArray1<f64>,
    attributes: BTreeMap<String, PyReadonlyArray1<f64>>,
    values: Option<PyReadonlyArray2<f64>>,
    factor: [usize; 3],
    destinations: Vec<PyRef<PyDestinationRule>>,
) -> PyResult<PyReblockedUnits> {
    let cell = cell.as_slice()?;
    let mut cells = Vec::with_capacity(cell.len());
    for (k, &c) in cell.iter().enumerate() {
        cells.push(
            u64::try_from(c)
                .map_err(|_| invalid(format!("SMU {k} has the negative lattice cell {c}")))?,
        );
    }
    let mut attrs = BTreeMap::new();
    for (name, column) in &attributes {
        attrs.insert(name.clone(), column.as_slice()?.to_vec());
    }
    let dests: Vec<_> = destinations.iter().map(|d| d.inner.clone()).collect();
    let values = match &values {
        Some(v) if v.shape() != [cells.len(), dests.len()] => {
            return Err(invalid(format!(
                "values must have shape ({}, {}), one column per destination; got {:?}",
                cells.len(),
                dests.len(),
                v.shape()
            )));
        }
        Some(v) => Some(v.as_slice()?.to_vec()),
        None => None,
    };
    let smus = SmuInput {
        origin,
        size,
        count,
        cell: cells,
        tonnes: tonnes.as_slice()?.to_vec(),
        attributes: attrs,
        values,
    };
    let inner = py
        .detach(|| reblock_smus(smus, factor, &dests))
        .map_err(to_py)?;
    Ok(PyReblockedUnits { inner })
}

#[pyfunction]
#[pyo3(signature = (units, arcs, horizon, capacities, sinking_rate, bz_rel_tol, bz_max_iters, alpha_points, window_periods, max_window_free_vars, exact_threshold_block_periods, max_memory_bytes, seed))]
fn _schedule_reblocked_units(
    py: Python,
    units: PyRef<PyReblockedUnits>,
    arcs: PyReadonlyArray2<i64>,
    horizon: PyRef<PyHorizon>,
    capacities: Vec<PyRef<PyCapacityLimit>>,
    sinking_rate: Option<u32>,
    bz_rel_tol: f64,
    bz_max_iters: usize,
    alpha_points: Vec<f64>,
    window_periods: usize,
    max_window_free_vars: usize,
    exact_threshold_block_periods: usize,
    max_memory_bytes: Option<u64>,
    seed: u64,
) -> PyResult<PySchedule> {
    let arcs = lattice_arcs(&arcs)?;
    let units = &units.inner;
    let horizon = horizon.inner.clone();
    let caps: Vec<_> = capacities.iter().map(|c| c.inner.clone()).collect();
    let settings = DbsSettings {
        engine: engine(
            bz_rel_tol,
            bz_max_iters,
            alpha_points,
            window_periods,
            max_window_free_vars,
            exact_threshold_block_periods,
            max_memory_bytes,
            seed,
        ),
        sinking_rate_benches_per_period: sinking_rate,
    };
    let inner = py
        .detach(|| schedule_reblocked_units(units, &arcs, &horizon, &caps, &settings))
        .map_err(to_py)?;
    Ok(PySchedule { inner })
}

/// `chunks` yields `(smu, attributes, values)`: SMU indices, one `(K, S)` array per
/// realized attribute, and the `(K, S, D)` values or None.
#[pyfunction]
#[pyo3(signature = (units, chunks, realized, num_scenarios, max_memory_bytes))]
fn _aggregate_smu_realizations(
    units: PyRef<PyReblockedUnits>,
    chunks: Bound<PyIterator>,
    realized: Vec<String>,
    num_scenarios: usize,
    max_memory_bytes: Option<u64>,
) -> PyResult<PyUnitRealizations> {
    let mut agg =
        RealizationAggregator::new(&units.inner, &realized, num_scenarios, max_memory_bytes)
            .map_err(to_py)?;
    for chunk in chunks {
        let (smu, attributes, values): (
            PyReadonlyArray1<i64>,
            Vec<PyReadonlyArray2<f64>>,
            Option<PyReadonlyArray3<f64>>,
        ) = chunk?.extract()?;
        let smu = smu.as_slice()?;
        let mut index = Vec::with_capacity(smu.len());
        for &i in smu {
            index.push(
                u64::try_from(i)
                    .map_err(|_| invalid(format!("a realization chunk names SMU {i}")))?,
            );
        }
        let columns: Vec<&[f64]> = attributes
            .iter()
            .map(|a| a.as_slice())
            .collect::<Result<_, _>>()?;
        agg.add(SmuChunkView {
            smu: &index,
            attributes: &columns,
            values: values.as_ref().map(|v| v.as_slice()).transpose()?,
        })
        .map_err(to_py)?;
    }
    Ok(PyUnitRealizations {
        inner: agg.finish().map_err(to_py)?,
    })
}

#[pyfunction]
#[pyo3(signature = (units, realizations, arcs, horizon, target_rows, scenario_probabilities, period_cvar, chunk_blocks, bz_rel_tol, bz_max_iters, alpha_points, exact_threshold_unit_periods, node_limit, perturbations, max_memory_bytes, seed))]
fn _schedule_reblocked_stochastic(
    py: Python,
    units: PyRef<PyReblockedUnits>,
    realizations: PyRef<PyUnitRealizations>,
    arcs: PyReadonlyArray2<i64>,
    horizon: PyRef<PyHorizon>,
    target_rows: Vec<PyRef<PyTargetDeviationRow>>,
    scenario_probabilities: Option<Vec<f64>>,
    period_cvar: Option<PyRef<PyPeriodCvarConfig>>,
    chunk_blocks: usize,
    bz_rel_tol: f64,
    bz_max_iters: usize,
    alpha_points: Vec<f64>,
    exact_threshold_unit_periods: usize,
    node_limit: u64,
    perturbations: usize,
    max_memory_bytes: Option<u64>,
    seed: u64,
) -> PyResult<PyStochasticSchedule> {
    let arcs = lattice_arcs(&arcs)?;
    let (units, realizations) = (&units.inner, &realizations.inner);
    let horizon = horizon.inner.clone();
    let rows: Vec<_> = target_rows.iter().map(|r| r.inner.clone()).collect();
    let cvar = period_cvar.map(|c| c.inner.clone());
    let settings = StochasticSettings {
        chunk_units: chunk_blocks,
        bz: minescheduling_core::BzSettings {
            rel_tol: bz_rel_tol,
            max_iters: bz_max_iters,
            ..Default::default()
        },
        alpha_points,
        exact_threshold: exact_threshold_unit_periods,
        node_limit,
        perturbations,
        max_memory_bytes,
        seed,
    };
    let inner = py
        .detach(|| {
            schedule_reblocked_stochastic(
                units,
                realizations,
                &arcs,
                scenario_probabilities.as_deref(),
                &horizon,
                &rows,
                cvar,
                &settings,
            )
        })
        .map_err(to_py)?;
    Ok(PyStochasticSchedule { inner })
}

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<PyReblockedUnits>()?;
    m.add_class::<PyUnitRealizations>()?;
    m.add_function(wrap_pyfunction!(_reblock_smus, m)?)?;
    m.add_function(wrap_pyfunction!(_schedule_reblocked_units, m)?)?;
    m.add_function(wrap_pyfunction!(_aggregate_smu_realizations, m)?)?;
    m.add_function(wrap_pyfunction!(_schedule_reblocked_stochastic, m)?)?;
    Ok(())
}
