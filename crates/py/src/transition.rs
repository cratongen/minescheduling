//! Open-pit to underground transition depth bindings.

use std::collections::BTreeMap;

use minescheduling_stochastic::transition::{
    TransitionInputs, TransitionStudy, optimize_transition_depth,
};
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::convert::{
    clone_inners, frozen1, opt_slice, read_arcs, read_ints, read_opt_ints, set_frozen, wrap,
};
use crate::inputs::{PyDestinationRule, PyHorizon};
use crate::invalid;
use crate::stochastic::{
    PyStochasticSchedule, PyTargetDeviationRow, build_dense_realizations, build_stochastic_settings,
};

py_class!(PyTransitionStudy, "_TransitionStudy", TransitionStudy, {
    getters {
        copy usize { num_candidates, num_scenarios, num_stopes, best }
        clone Vec<String> { attribute_names }
        arr1 f64 { probabilities, transition_capital, op_value, ug_value, expected_npv, npv_by_scenario }
        arr1_map transition_period (|s| s.transition_period.iter().map(|&u| u as i64).collect()) -> i64;
        arr1 i8 { stope_status }
    }
    verify(verify);
    std(inner, direct);
    extra {
        /// The set and mined tonnes and metal arrays, flat, by name.
        fn balance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let s = &self.inner;
            let out = PyDict::new(py);
            set_frozen(py, &out, [
                ("total_tonnes", s.total_tonnes.clone()), ("pit_tonnes", s.pit_tonnes.clone()),
                ("pillar_tonnes", s.pillar_tonnes.clone()), ("stope_tonnes", s.stope_tonnes.clone()),
                ("other_tonnes", s.other_tonnes.clone()), ("total_metal", s.total_metal.clone()),
                ("pit_metal", s.pit_metal.clone()), ("pillar_metal", s.pillar_metal.clone()),
                ("stope_metal", s.stope_metal.clone()), ("other_metal", s.other_metal.clone()),
                ("op_mined_tonnes", s.op_mined_tonnes.clone()), ("ug_mined_tonnes", s.ug_mined_tonnes.clone()),
                ("op_mined_metal", s.op_mined_metal.clone()), ("ug_mined_metal", s.ug_mined_metal.clone()),
            ])?;
            Ok(out)
        }
        fn op_units<'py>(&self, py: Python<'py>, z: usize) -> PyResult<Bound<'py, PyArray1<u32>>> {
            frozen1(py, self.inner.op_units[self.candidate(z)?].clone())
        }
        fn ug_units<'py>(&self, py: Python<'py>, z: usize) -> PyResult<Bound<'py, PyArray1<u32>>> {
            frozen1(py, self.inner.ug_units[self.candidate(z)?].clone())
        }
        fn op_schedule(&self, z: usize) -> PyResult<PyStochasticSchedule> {
            Ok(self.inner.op_schedules[self.candidate(z)?].clone().into())
        }
        fn ug_schedule(&self, z: usize) -> PyResult<Option<PyStochasticSchedule>> {
            Ok(self.inner.ug_schedules[self.candidate(z)?].clone().map(Into::into))
        }
    }
});

impl PyTransitionStudy {
    fn candidate(&self, z: usize) -> PyResult<usize> {
        (z < self.inner.num_candidates).then_some(z).ok_or_else(|| {
            invalid(format!(
                "candidate {z} is outside [0, {})",
                self.inner.num_candidates
            ))
        })
    }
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
    stope_lags: Option<PyReadonlyArray1<i64>>,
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
    let shell = read_ints(&shell_of_block, "shell_of_block")?;
    let stope = read_ints(&stope_of_block, "stope_of_block")?;
    let block_arcs = read_arcs(&block_arcs, "block precedence", None)?;
    let stope_arcs = read_arcs(&stope_arcs, "stope precedence", None)?;
    let stope_lags: Option<Vec<u32>> = read_opt_ints(stope_lags.as_ref(), "stope_arc_lag_periods")?;
    let inputs = TransitionInputs {
        shell_of_block: &shell,
        crown_pillar: crown_pillars.as_slice()?,
        transition_capital: &transition_capital,
        transition_period: &transition_periods,
        block_arcs: &block_arcs,
        block_cost: opt_slice(&block_cost)?,
        stope_of_block: &stope,
        stope_arcs: &stope_arcs,
        stope_lags: stope_lags.as_deref(),
        stope_cost: opt_slice(&stope_cost)?,
        stope_layout: opt_slice(&stope_layouts)?,
    };
    let settings = build_stochastic_settings(
        chunk_blocks,
        bz_rel_tol,
        bz_max_iters,
        None,
        exact_threshold_unit_periods,
        node_limit,
        perturbations,
        max_memory_bytes,
        seed,
    );
    let (horizon, dests, op_rows, ug_rows) = (
        horizon.inner.clone(),
        clone_inners(&destinations),
        clone_inners(&op_target_rows),
        clone_inners(&ug_target_rows),
    );
    let source =
        build_dense_realizations(shell.len(), num_scenarios, &tonnes, &realizations, None)?;
    wrap(py.detach(|| {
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
    }))
}

register_module!(classes: [PyTransitionStudy], fns: [_optimize_transition_depth]);
