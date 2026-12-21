//! Two-stage stochastic scheduling bindings.

use std::collections::BTreeMap;

use minescheduling_core::{DestinationRule, Horizon, Result as CoreResult, SchedulingError};
use minescheduling_openpit::StockpileSpec;
use minescheduling_stochastic::{
    ChunkedRealizationSource, DenseRealizations, DestinationStage, PeriodCvar,
    RealizationChunkView, StochasticSchedule, StochasticSettings, TargetRow,
    evaluate_fixed_schedule, schedule_stochastic,
};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyIterator};

use crate::convert::{clone_inners, clone_opt_inner, read_arcs, read_opt_ints, wrap};
use crate::inputs::{PyDestinationRule, PyHorizon};
use crate::stockpile::PyStockpileSpec;
use crate::{invalid, to_py};

pub(crate) fn build_stochastic_settings(
    chunk_blocks: usize,
    bz_rel_tol: f64,
    bz_max_iters: usize,
    alpha_points: Option<Vec<f64>>,
    exact_threshold_unit_periods: usize,
    node_limit: u64,
    perturbations: usize,
    max_memory_bytes: Option<u64>,
    seed: u64,
) -> StochasticSettings {
    let mut s = StochasticSettings {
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
    if let Some(a) = alpha_points {
        s.alpha_points = a;
    }
    s
}

pub(crate) fn build_dense_realizations<'a>(
    num_units: usize,
    num_scenarios: usize,
    tonnes: &'a PyReadonlyArrayDyn<'_, f64>,
    realizations: &'a BTreeMap<String, PyReadonlyArray2<'_, f64>>,
    domains: Option<&'a PyReadonlyArray2<'_, i32>>,
) -> PyResult<DenseRealizations<'a>> {
    let attrs = realizations
        .iter()
        .map(|(n, v)| Ok((n.clone(), v.as_slice()?)))
        .collect::<PyResult<Vec<_>>>()?;
    let domains = domains.map(|d| d.as_slice()).transpose()?;
    DenseRealizations::new(num_units, num_scenarios, tonnes.as_slice()?, attrs, domains)
        .map_err(to_py)
}

py_class!(PyTargetDeviationRow, "TargetDeviationRow", TargetRow, {
    getters {
        clone String { name, kind }
        clone Option<Vec<Option<f64>>> { lower, upper }
        copy Option<f64> { shortfall_penalty, surplus_penalty, auto_penalty_weight }
        copy bool { smooth }
    }
    std(inner, direct);
    extra {
        #[new]
        #[pyo3(signature = (name, kind, *, lower = None, upper = None, shortfall_penalty = None, surplus_penalty = None, auto_penalty_weight = None, smooth = false))]
        fn new(
            name: String, kind: String, lower: Option<Vec<Option<f64>>>, upper: Option<Vec<Option<f64>>>,
            shortfall_penalty: Option<f64>, surplus_penalty: Option<f64>,
            auto_penalty_weight: Option<f64>, smooth: bool,
        ) -> PyResult<Self> {
            wrap(TargetRow::new(name, kind, lower, upper, shortfall_penalty, surplus_penalty, auto_penalty_weight, smooth))
        }
        fn __repr__(&self) -> String { format!("TargetDeviationRow({:?}, {:?})", self.inner.name, self.inner.kind) }
    }
});

#[pyclass(
    module = "minescheduling",
    name = "PeriodCvarConfig",
    frozen,
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyPeriodCvarConfig {
    pub(crate) inner: PeriodCvar,
}

py_methods! {
    PyPeriodCvarConfig (PeriodCvar) {
        getters {
            copy f64 { alpha, weight }
            clone Option<Vec<Option<f64>>> { floor_per_period }
        }
        std(inner, direct);
        extra {
            #[new]
            #[pyo3(signature = (alpha = 0.1, *, weight = 0.0, floor_per_period = None))]
            fn new(alpha: f64, weight: f64, floor_per_period: Option<Vec<Option<f64>>>) -> PyResult<Self> {
                wrap(PeriodCvar::new(alpha, weight, floor_per_period))
            }
            fn __repr__(&self) -> String { format!("PeriodCvarConfig(alpha={}, weight={})", self.inner.alpha, self.inner.weight) }
        }
    }
}

py_class!(PyStochasticSchedule, "_StochasticSchedule", StochasticSchedule, {
    getters {
        copy usize { num_units, num_scenarios, bz_iterations, bz_cells, max_bins }
        call usize { num_periods }
        wrap horizon (PyHorizon);
        clone Vec<String> { destination_names, row_names, attribute_names, stockpile_names }
        clone Vec<bool> { destination_processing, row_is_grade }
        str_ref { destination_stage }
        wrap_opt period_cvar_config (PyPeriodCvarConfig);
        arr1 i32 { period, destination }
        arr1 f64 {
            probabilities, expected_value, recourse_value, y_lp, period_objective, period_cash_flow,
            period_cvar, period_var, mined_tonnes, destination_tonnes, destination_metal, row_a,
            row_b, surplus, shortfall, stockpile_fraction, bin_inflow_tonnes, bin_closing_tonnes,
            bin_reclaim_tonnes, bin_inflow_metal, bin_closing_metal, v_bin, v_true, delta_v_bound,
        }
        arr1_nan { first_stage_value }
        copy f64 { objective, expected_npv, expected_deviation_penalty, cvar_term }
        opt_nan { lp_upper_bound, master_lower_bound, toposort_threshold }
        call f64 { gap_abs, gap_rel }
        copy Option<f64> { value_of_recourse_information }
        clone Vec<(i64, String, String)> { warnings }
        clone String { method }
        clone Option<String> { mip_status }
        copy u64 { seed }
        clone Vec<Vec<f64>> { bin_edges }
        clone Vec<usize> { scenario_ids }
        clone Vec<(usize, String, String)> { scenario_warnings }
    }
    verify(verify);
    std(inner, direct);
    extra {
        #[getter]
        fn resolved_penalties<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let out = PyDict::new(py);
            for (name, shortfall, surplus) in &self.inner.resolved_penalties {
                out.set_item(name, (*shortfall, *surplus))?;
            }
            Ok(out)
        }
        /// The provenance echo as a JSON object.
        fn provenance_json(&self) -> PyResult<String> {
            serde_json::to_string(&self.inner.provenance).map_err(|e| invalid(format!("provenance to_json: {e}")))
        }
    }
});

/// Realizations read from the chunks a Python callable yields on each pass.
struct CallbackSource {
    num_units: usize,
    num_scenarios: usize,
    names: Vec<String>,
    supplier: Py<PyAny>,
}

#[derive(Default)]
struct OwnedChunk {
    first_unit: usize,
    num_units: usize,
    tonnes: Vec<f64>,
    attributes: Vec<Vec<f64>>,
    domains: Option<Vec<i32>>,
}

fn supplier_error(err: PyErr) -> SchedulingError {
    SchedulingError::InvalidInput(format!("chunk_supplier: {err}"))
}

impl CallbackSource {
    fn read_into(&self, chunk: &Bound<PyAny>, dst: &mut OwnedChunk) -> PyResult<()> {
        let tonnes: PyReadonlyArrayDyn<f64> = chunk.getattr("tonnes")?.extract()?;
        let attrs = chunk.getattr("attributes")?;
        if dst.attributes.len() != self.names.len() {
            dst.attributes.resize_with(self.names.len(), Vec::new);
        }
        for (buf, name) in dst.attributes.iter_mut().zip(&self.names) {
            let arr = attrs.get_item(name)?.extract::<PyReadonlyArrayDyn<f64>>()?;
            buf.clear();
            buf.extend_from_slice(arr.as_slice()?);
        }
        let d = chunk.getattr("domains")?;
        if d.is_none() {
            dst.domains = None;
        } else {
            let dom = d.extract::<PyReadonlyArrayDyn<i32>>()?;
            let slice = dom.as_slice()?;
            match &mut dst.domains {
                Some(buf) => {
                    buf.clear();
                    buf.extend_from_slice(slice);
                }
                None => dst.domains = Some(slice.to_vec()),
            }
        }
        dst.first_unit = chunk.getattr("first_unit")?.extract()?;
        dst.num_units = chunk.getattr("num_units")?.extract()?;
        dst.tonnes.clear();
        dst.tonnes.extend_from_slice(tonnes.as_slice()?);
        Ok(())
    }
}

impl ChunkedRealizationSource for CallbackSource {
    fn num_units(&self) -> usize {
        self.num_units
    }
    fn num_scenarios(&self) -> usize {
        self.num_scenarios
    }
    fn attribute_names(&self) -> &[String] {
        &self.names
    }

    fn for_each_chunk(
        &self,
        _chunk_units: usize,
        f: &mut dyn FnMut(RealizationChunkView<'_>) -> CoreResult<()>,
    ) -> CoreResult<()> {
        let iter: Py<PyIterator> = Python::attach(|py| -> PyResult<_> {
            Ok(self.supplier.bind(py).call0()?.try_iter()?.unbind())
        })
        .map_err(supplier_error)?;
        let mut scratch = OwnedChunk::default();
        while Python::attach(|py| -> PyResult<bool> {
            match iter.bind(py).clone().next() {
                Some(item) => {
                    self.read_into(&item?, &mut scratch)?;
                    Ok(true)
                }
                None => Ok(false),
            }
        })
        .map_err(supplier_error)?
        {
            let slices: Vec<&[f64]> = scratch.attributes.iter().map(Vec::as_slice).collect();
            f(RealizationChunkView {
                first_unit: scratch.first_unit,
                num_units: scratch.num_units,
                num_scenarios: self.num_scenarios,
                tonnes: &scratch.tonnes,
                attributes: &slices,
                domains: scratch.domains.as_deref(),
                routed: None,
            })?;
        }
        Ok(())
    }
}

struct CommonArgs {
    horizon: Horizon,
    dests: Vec<DestinationRule>,
    rows: Vec<TargetRow>,
    piles: Vec<StockpileSpec>,
    cvar: Option<PeriodCvar>,
    stage: DestinationStage,
}

fn run_stochastic(
    py: Python,
    num_units: usize,
    num_scenarios: usize,
    horizon: PyRef<PyHorizon>,
    destinations: Vec<PyRef<PyDestinationRule>>,
    target_rows: Vec<PyRef<PyTargetDeviationRow>>,
    stockpiles: Vec<PyRef<PyStockpileSpec>>,
    period_cvar: Option<PyRef<PyPeriodCvarConfig>>,
    destination_stage: &str,
    tonnes: Option<PyReadonlyArrayDyn<'_, f64>>,
    realizations: BTreeMap<String, PyReadonlyArray2<'_, f64>>,
    domains: Option<PyReadonlyArray2<'_, i32>>,
    chunk_supplier: Option<Py<PyAny>>,
    attribute_names: Vec<String>,
    run: impl Fn(&dyn ChunkedRealizationSource, &CommonArgs) -> CoreResult<StochasticSchedule> + Sync,
) -> PyResult<PyStochasticSchedule> {
    let common = CommonArgs {
        horizon: horizon.inner.clone(),
        dests: clone_inners(&destinations),
        rows: clone_inners(&target_rows),
        piles: clone_inners(&stockpiles),
        cvar: clone_opt_inner(period_cvar),
        stage: DestinationStage::parse(destination_stage).map_err(to_py)?,
    };
    wrap(match chunk_supplier {
        Some(supplier) => {
            let source = CallbackSource {
                num_units,
                num_scenarios,
                names: attribute_names,
                supplier,
            };
            py.detach(|| run(&source, &common))
        }
        None => {
            let tonnes = tonnes.ok_or_else(|| invalid("pass tonnes or a chunk_supplier"))?;
            let source = build_dense_realizations(
                num_units,
                num_scenarios,
                &tonnes,
                &realizations,
                domains.as_ref(),
            )?;
            py.detach(|| run(&source, &common))
        }
    })
}

#[pyfunction]
#[pyo3(signature = (num_units, num_scenarios, arcs, arc_lag_periods, horizon, destinations, target_rows, tonnes, realizations, domains, chunk_supplier, attribute_names, scenario_probabilities, period_cvar, destination_stage, domain_destinations, stockpiles, scenarios, scenario_warnings, chunk_blocks, bz_rel_tol, bz_max_iters, alpha_points, exact_threshold_unit_periods, node_limit, perturbations, max_memory_bytes, seed))]
fn _schedule_stochastic(
    py: Python,
    num_units: usize,
    num_scenarios: usize,
    arcs: PyReadonlyArray2<i64>,
    arc_lag_periods: Option<PyReadonlyArray1<i64>>,
    horizon: PyRef<PyHorizon>,
    destinations: Vec<PyRef<PyDestinationRule>>,
    target_rows: Vec<PyRef<PyTargetDeviationRow>>,
    tonnes: Option<PyReadonlyArrayDyn<f64>>,
    realizations: BTreeMap<String, PyReadonlyArray2<f64>>,
    domains: Option<PyReadonlyArray2<i32>>,
    chunk_supplier: Option<Py<PyAny>>,
    attribute_names: Vec<String>,
    scenario_probabilities: Option<Vec<f64>>,
    period_cvar: Option<PyRef<PyPeriodCvarConfig>>,
    destination_stage: &str,
    domain_destinations: BTreeMap<i32, Vec<String>>,
    stockpiles: Vec<PyRef<PyStockpileSpec>>,
    scenarios: Option<Vec<usize>>,
    scenario_warnings: Vec<(usize, String, String)>,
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
    let pairs = read_arcs(&arcs, "precedence_arcs", Some(num_units))?;
    let lags = read_opt_ints(arc_lag_periods.as_ref(), "arc_lag_periods")?;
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
    run_stochastic(
        py,
        num_units,
        num_scenarios,
        horizon,
        destinations,
        target_rows,
        stockpiles,
        period_cvar,
        destination_stage,
        tonnes,
        realizations,
        domains,
        chunk_supplier,
        attribute_names,
        |source, c| {
            schedule_stochastic(
                source,
                scenario_probabilities.as_deref(),
                &pairs,
                lags.as_deref(),
                &c.horizon,
                &c.dests,
                &c.rows,
                &c.piles,
                c.cvar.clone(),
                c.stage,
                &domain_destinations,
                scenarios.as_deref(),
                &scenario_warnings,
                &settings,
            )
        },
    )
}

#[pyfunction]
#[pyo3(signature = (num_units, num_scenarios, period, horizon, destinations, target_rows, tonnes, realizations, domains, chunk_supplier, attribute_names, scenario_probabilities, period_cvar, destination_stage, domain_destinations, stockpiles, chunk_blocks, max_memory_bytes))]
fn _evaluate_fixed_schedule(
    py: Python,
    num_units: usize,
    num_scenarios: usize,
    period: PyReadonlyArray1<i32>,
    horizon: PyRef<PyHorizon>,
    destinations: Vec<PyRef<PyDestinationRule>>,
    target_rows: Vec<PyRef<PyTargetDeviationRow>>,
    tonnes: Option<PyReadonlyArrayDyn<f64>>,
    realizations: BTreeMap<String, PyReadonlyArray2<f64>>,
    domains: Option<PyReadonlyArray2<i32>>,
    chunk_supplier: Option<Py<PyAny>>,
    attribute_names: Vec<String>,
    scenario_probabilities: Option<Vec<f64>>,
    period_cvar: Option<PyRef<PyPeriodCvarConfig>>,
    destination_stage: &str,
    domain_destinations: BTreeMap<i32, Vec<String>>,
    stockpiles: Vec<PyRef<PyStockpileSpec>>,
    chunk_blocks: usize,
    max_memory_bytes: Option<u64>,
) -> PyResult<PyStochasticSchedule> {
    let period_slice = period.as_slice()?;
    run_stochastic(
        py,
        num_units,
        num_scenarios,
        horizon,
        destinations,
        target_rows,
        stockpiles,
        period_cvar,
        destination_stage,
        tonnes,
        realizations,
        domains,
        chunk_supplier,
        attribute_names,
        |source, c| {
            evaluate_fixed_schedule(
                source,
                scenario_probabilities.as_deref(),
                &c.horizon,
                &c.dests,
                &c.rows,
                &c.piles,
                c.cvar.clone(),
                c.stage,
                &domain_destinations,
                period_slice,
                chunk_blocks,
                max_memory_bytes,
            )
        },
    )
}

register_module!(
    classes: [PyTargetDeviationRow, PyPeriodCvarConfig, PyStochasticSchedule],
    fns: [_schedule_stochastic, _evaluate_fixed_schedule]
);
