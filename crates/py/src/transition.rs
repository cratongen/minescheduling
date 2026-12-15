//! Open-pit to underground transition depth bindings.

use std::collections::BTreeMap;

use minescheduling_stochastic::transition::{
    TransitionInputs, TransitionStudy, optimize_transition_depth,
};
use minescheduling_stochastic::{DenseRealizations, StochasticSettings};
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::inputs::{PyDestinationRule, PyHorizon};
use crate::stochastic::{PyStochasticSchedule, PyTargetDeviationRow};
use crate::{frozen, invalid, to_py};

#[pyclass(module = "minescheduling", name = "_TransitionStudy", frozen)]
pub struct PyTransitionStudy {
    inner: TransitionStudy,
}

impl PyTransitionStudy {
    fn candidate(&self, z: usize) -> PyResult<usize> {
        if z < self.inner.num_candidates {
            Ok(z)
        } else {
            Err(invalid(format!(
                "candidate {z} is outside [0, {})",
                self.inner.num_candidates
            )))
        }
    }
}

#[pymethods]
impl PyTransitionStudy {
    #[getter]
    fn num_candidates(&self) -> usize {
        self.inner.num_candidates
    }

    #[getter]
    fn num_scenarios(&self) -> usize {
        self.inner.num_scenarios
    }

    #[getter]
    fn num_stopes(&self) -> usize {
        self.inner.num_stopes
    }

    #[getter]
    fn attribute_names(&self) -> Vec<String> {
        self.inner.attribute_names.clone()
    }

    #[getter]
    fn probabilities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.probabilities.clone())
    }

    #[getter]
    fn transition_period<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        frozen(
            py,
            self.inner
                .transition_period
                .iter()
                .map(|&u| u as i64)
                .collect(),
        )
    }

    #[getter]
    fn transition_capital<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.transition_capital.clone())
    }

    #[getter]
    fn op_value<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.op_value.clone())
    }

    #[getter]
    fn ug_value<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.ug_value.clone())
    }

    #[getter]
    fn expected_npv<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.expected_npv.clone())
    }

    #[getter]
    fn npv_by_scenario<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.npv_by_scenario.clone())
    }

    #[getter]
    fn best(&self) -> usize {
        self.inner.best
    }

    #[getter]
    fn stope_status<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i8>>> {
        frozen(py, self.inner.stope_status.clone())
    }

    /// The set and mined tonnes and metal arrays, flat, by name.
    fn balance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = &self.inner;
        let out = PyDict::new(py);
        for (name, values) in [
            ("total_tonnes", &s.total_tonnes),
            ("pit_tonnes", &s.pit_tonnes),
            ("pillar_tonnes", &s.pillar_tonnes),
            ("stope_tonnes", &s.stope_tonnes),
            ("other_tonnes", &s.other_tonnes),
            ("total_metal", &s.total_metal),
            ("pit_metal", &s.pit_metal),
            ("pillar_metal", &s.pillar_metal),
            ("stope_metal", &s.stope_metal),
            ("other_metal", &s.other_metal),
            ("op_mined_tonnes", &s.op_mined_tonnes),
            ("ug_mined_tonnes", &s.ug_mined_tonnes),
            ("op_mined_metal", &s.op_mined_metal),
            ("ug_mined_metal", &s.ug_mined_metal),
        ] {
            out.set_item(name, frozen(py, values.clone())?)?;
        }
        Ok(out)
    }

    fn op_units<'py>(&self, py: Python<'py>, z: usize) -> PyResult<Bound<'py, PyArray1<u32>>> {
        let z = self.candidate(z)?;
        frozen(py, self.inner.op_units[z].clone())
    }

    fn ug_units<'py>(&self, py: Python<'py>, z: usize) -> PyResult<Bound<'py, PyArray1<u32>>> {
        let z = self.candidate(z)?;
        frozen(py, self.inner.ug_units[z].clone())
    }

    fn op_schedule(&self, z: usize) -> PyResult<PyStochasticSchedule> {
        let z = self.candidate(z)?;
        Ok(PyStochasticSchedule {
            inner: self.inner.op_schedules[z].clone(),
        })
    }

    fn ug_schedule(&self, z: usize) -> PyResult<Option<PyStochasticSchedule>> {
        let z = self.candidate(z)?;
        Ok(self.inner.ug_schedules[z]
            .clone()
            .map(|inner| PyStochasticSchedule { inner }))
    }

    fn verify(&self) -> PyResult<f64> {
        self.inner.verify().map_err(to_py)
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(data: &str) -> PyResult<Self> {
        TransitionStudy::from_json(data)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    fn __eq__(&self, other: &Bound<PyAny>) -> bool {
        other
            .cast::<Self>()
            .is_ok_and(|o| o.get().inner == self.inner)
    }
}

fn pairs(arcs: &PyReadonlyArray2<i64>, what: &str) -> PyResult<Vec<(u32, u32)>> {
    let mut out = Vec::with_capacity(arcs.as_array().nrows());
    for row in arcs.as_array().rows() {
        let (i, j) = (row[0], row[1]);
        match (u32::try_from(i), u32::try_from(j)) {
            (Ok(i), Ok(j)) => out.push((i, j)),
            _ => {
                return Err(invalid(format!(
                    "{what} arc ({i}, {j}) has a negative index"
                )));
            }
        }
    }
    Ok(out)
}

fn codes(values: &PyReadonlyArray1<i64>, what: &str) -> PyResult<Vec<i32>> {
    values
        .as_array()
        .iter()
        .map(|&x| {
            i32::try_from(x).map_err(|_| invalid(format!("{what} value {x} does not fit in int32")))
        })
        .collect()
}

#[pyfunction]
#[pyo3(signature = (num_scenarios, tonnes, realizations, scenario_probabilities, shell_of_block, crown_pillars, transition_capital, transition_periods, block_arcs, block_cost, stope_of_block, stope_arcs, stope_lags, stope_cost, stope_layouts, horizon, destinations, op_target_rows, ug_target_rows, chunk_blocks, bz_rel_tol, bz_max_iters, exact_threshold_unit_periods, node_limit, perturbations, max_memory_bytes, seed))]
fn _optimize_transition_depth(
    py: Python,
    num_scenarios: usize,
    tonnes: PyReadonlyArrayDyn<f64>,
    realizations: BTreeMap<String, PyReadonlyArray2<f64>>,
    scenario_probabilities: Option<Vec<f64>>,
    shell_of_block: PyReadonlyArray1<i64>,
    crown_pillars: PyReadonlyArray2<bool>,
    transition_capital: Vec<f64>,
    transition_periods: Vec<usize>,
    block_arcs: PyReadonlyArray2<i64>,
    block_cost: Option<PyReadonlyArray1<f64>>,
    stope_of_block: PyReadonlyArray1<i64>,
    stope_arcs: PyReadonlyArray2<i64>,
    stope_lags: Option<Vec<u32>>,
    stope_cost: Option<PyReadonlyArray1<f64>>,
    stope_layouts: Option<PyReadonlyArray2<bool>>,
    horizon: PyRef<PyHorizon>,
    destinations: Vec<PyRef<PyDestinationRule>>,
    op_target_rows: Vec<PyRef<PyTargetDeviationRow>>,
    ug_target_rows: Vec<PyRef<PyTargetDeviationRow>>,
    chunk_blocks: usize,
    bz_rel_tol: f64,
    bz_max_iters: usize,
    exact_threshold_unit_periods: usize,
    node_limit: u64,
    perturbations: usize,
    max_memory_bytes: Option<u64>,
    seed: u64,
) -> PyResult<PyTransitionStudy> {
    let shell = codes(&shell_of_block, "shell_of_block")?;
    let stope = codes(&stope_of_block, "stope_of_block")?;
    let block_arcs = pairs(&block_arcs, "block precedence")?;
    let stope_arcs = pairs(&stope_arcs, "stope precedence")?;
    let pillar = crown_pillars.as_slice()?;
    let layout = match &stope_layouts {
        Some(l) => Some(l.as_slice()?),
        None => None,
    };
    let block_cost = match &block_cost {
        Some(c) => Some(c.as_slice()?),
        None => None,
    };
    let stope_cost = match &stope_cost {
        Some(c) => Some(c.as_slice()?),
        None => None,
    };
    let inputs = TransitionInputs {
        shell_of_block: &shell,
        crown_pillar: pillar,
        transition_capital: &transition_capital,
        transition_period: &transition_periods,
        block_arcs: &block_arcs,
        block_cost,
        stope_of_block: &stope,
        stope_arcs: &stope_arcs,
        stope_lags: stope_lags.as_deref(),
        stope_cost,
        stope_layout: layout,
    };
    let settings = StochasticSettings {
        chunk_units: chunk_blocks,
        bz: minescheduling_core::BzSettings {
            rel_tol: bz_rel_tol,
            max_iters: bz_max_iters,
            ..Default::default()
        },
        exact_threshold: exact_threshold_unit_periods,
        node_limit,
        perturbations,
        max_memory_bytes,
        seed,
        ..Default::default()
    };
    let horizon = horizon.inner.clone();
    let dests: Vec<_> = destinations.iter().map(|d| d.inner.clone()).collect();
    let op_rows: Vec<_> = op_target_rows.iter().map(|r| r.inner.clone()).collect();
    let ug_rows: Vec<_> = ug_target_rows.iter().map(|r| r.inner.clone()).collect();
    let mut attrs = Vec::with_capacity(realizations.len());
    for (name, values) in &realizations {
        attrs.push((name.clone(), values.as_slice()?));
    }
    let source =
        DenseRealizations::new(shell.len(), num_scenarios, tonnes.as_slice()?, attrs, None)
            .map_err(to_py)?;
    let inner = py
        .detach(|| {
            optimize_transition_depth(
                &source,
                scenario_probabilities.as_deref(),
                &inputs,
                &horizon,
                &dests,
                &op_rows,
                &ug_rows,
                &settings,
            )
        })
        .map_err(to_py)?;
    Ok(PyTransitionStudy { inner })
}

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<PyTransitionStudy>()?;
    m.add_function(wrap_pyfunction!(_optimize_transition_depth, m)?)?;
    Ok(())
}
