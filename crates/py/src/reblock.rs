//! Reblocked units over SMU detail: deterministic and stochastic.

use std::collections::BTreeMap;

use minescheduling_openpit::{
    DbsSettings, ReblockedUnits, SmuInput, reblock_smus, schedule_reblocked_units,
};
use minescheduling_stochastic::{
    RealizationAggregator, SmuChunkView, UnitRealizations, schedule_reblocked_stochastic,
};
use numpy::{
    PyArray2, PyArrayDyn, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::types::PyIterator;

use crate::convert::{
    clone_inners, clone_opt_inner, frozen_nd, frozen_pairs, read_arcs, read_attr_map, read_ints,
    wrap,
};
use crate::inputs::{PyCapacityLimit, PyDestinationRule, PyHorizon};
use crate::openpit::{PySchedule, engine};
use crate::stochastic::{
    PyPeriodCvarConfig, PyStochasticSchedule, PyTargetDeviationRow, build_stochastic_settings,
};
use crate::{invalid, to_py};

fn metal_slice<'py>(
    py: Python<'py>,
    metal: &[f64],
    names: &[String],
    attribute: &str,
    shape: &[usize],
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let a = names.iter().position(|n| n == attribute).ok_or_else(|| {
        crate::raise(
            "MissingColumn",
            format!("attribute {attribute:?} is not one of {names:?}"),
        )
    })?;
    frozen_nd(
        py,
        metal.iter().skip(a).step_by(names.len()).copied().collect(),
        shape,
    )
}

py_class!(PyReblockedUnits, "_ReblockedUnits", ReblockedUnits, {
    getters {
        call usize { num_smus, num_units }
        into (usize, usize, usize) { factor, unit_count }
        into origin (smus.origin) -> (f64, f64, f64);
        into smu_size (smus.size) -> (f64, f64, f64);
        into smu_count (smus.count) -> (usize, usize, usize);
        custom unit_size (|s| s.unit_size().into()) -> (f64, f64, f64);
        custom destination_names (|s| s.destinations.iter().map(|d| d.name.clone()).collect()) -> Vec<String>;
        call Vec<String> { attribute_names }
        copy bool { caller_values }
        arr1_map unit_cell (|s| s.unit_cell.iter().map(|&c| c as i64).collect()) -> i64;
        arr_nd unit_centres (|s| s.unit_centres().into_iter().flatten().collect(), [s.num_units(), 3]) -> f64;
        arr1_map smu_cell (|s| s.smus.cell.iter().map(|&c| c as i64).collect()) -> i64;
        arr1_map smu_unit (|s| s.smu_unit.iter().map(|&u| i64::from(u)).collect()) -> i64;
        arr1_map smu_destination (|s| s.smu_destination.iter().map(|&d| d as i32).collect()) -> i32;
        arr1 f64 { smu_value, tonnes, value }
        arr1 smu_tonnes (smus.tonnes) -> f64;
        arr_nd destination_tonnes (|s| s.destination_tonnes.clone(), [s.num_units(), s.destinations.len()]) -> f64;
    }
    verify(verify_balance);
    std(inner_text, direct);
    extra {
        /// Tonnes times the attribute, per unit and destination.
        fn destination_metal<'py>(&self, py: Python<'py>, attribute: &str) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
            let u = &self.inner;
            metal_slice(py, &u.destination_metal, &u.attribute_names(), attribute, &[u.num_units(), u.destinations.len()])
        }
        /// Arcs between units from arcs between cells of the unit lattice.
        fn unit_arcs<'py>(&self, py: Python<'py>, arcs: PyReadonlyArray2<i64>) -> PyResult<Bound<'py, PyArray2<i64>>> {
            let pairs = self.inner.unit_arcs(&read_arcs(&arcs, "precedence_arcs", None)?).map_err(to_py)?;
            frozen_pairs::<i64>(py, &pairs)
        }
    }
});

py_class!(PyUnitRealizations, "_UnitRealizations", UnitRealizations, {
    getters {
        copy usize { num_units, num_scenarios, num_destinations, realized_smus }
        clone Vec<String> { attribute_names }
        arr_nd tonnes (|r| r.tonnes.clone(), [r.num_units, r.num_scenarios, r.num_destinations]) -> f64;
        arr_nd value (|r| r.value.clone(), [r.num_units, r.num_scenarios]) -> f64;
    }
    verify(verify_balance);
    std(inner_text, direct);
    extra {
        /// Tonnes times the attribute, per unit, scenario and destination.
        fn metal<'py>(&self, py: Python<'py>, attribute: &str) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
            let r = &self.inner;
            metal_slice(py, &r.metal, &r.attribute_names, attribute, &[r.num_units, r.num_scenarios, r.num_destinations])
        }
    }
});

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
    let cells = read_ints(&cell, "SMU lattice cell")?;
    let dests = clone_inners(&destinations);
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
        attributes: read_attr_map(&attributes)?,
        values,
    };
    wrap(py.detach(|| reblock_smus(smus, factor, &dests)))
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
    let arcs = read_arcs(&arcs, "precedence_arcs", None)?;
    let (units, horizon, caps) = (
        &units.inner,
        horizon.inner.clone(),
        clone_inners(&capacities),
    );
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
    wrap(py.detach(|| schedule_reblocked_units(units, &arcs, &horizon, &caps, &settings)))
}

/// `chunks` yields `(smu, attributes, values)`: SMU indices, one `(K, S)` array per
/// realized attribute, and the `(K, S, D)` values or None.
#[pyfunction]
#[pyo3(signature = (units, chunks, realized, num_scenarios, max_memory_bytes))]
fn _aggregate_smu_realizations(
    py: Python,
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
        let index = read_ints(&smu, "realization chunk SMU")?;
        let columns: Vec<&[f64]> = attributes
            .iter()
            .map(|a| a.as_slice())
            .collect::<Result<_, _>>()?;
        let val_slice = values.as_ref().map(|v| v.as_slice()).transpose()?;
        py.detach(|| {
            agg.add(SmuChunkView {
                smu: &index,
                attributes: &columns,
                values: val_slice,
            })
        })
        .map_err(to_py)?;
    }
    wrap(py.detach(|| agg.finish()))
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
    let arcs = read_arcs(&arcs, "precedence_arcs", None)?;
    let (units, realizations, horizon) = (&units.inner, &realizations.inner, horizon.inner.clone());
    let (rows, cvar) = (clone_inners(&target_rows), clone_opt_inner(period_cvar));
    let settings = build_stochastic_settings(
        chunk_blocks,
        bz_rel_tol,
        bz_max_iters,
        Some(alpha_points),
        exact_threshold_unit_periods,
        node_limit,
        perturbations,
        max_memory_bytes,
        seed,
    );
    wrap(py.detach(|| {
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
    }))
}

register_module!(
    classes: [PyReblockedUnits, PyUnitRealizations],
    fns: [_reblock_smus, _schedule_reblocked_units, _aggregate_smu_realizations, _schedule_reblocked_stochastic]
);
