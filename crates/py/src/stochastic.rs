//! Two-stage stochastic scheduling bindings.

use std::collections::BTreeMap;

use minescheduling_core::{Result as CoreResult, SchedulingError};
use minescheduling_stochastic::{
    ChunkedRealizationSource, DenseRealizations, DestinationStage, PeriodCvar,
    RealizationChunkView, StochasticSchedule, StochasticSettings, TargetRow,
    evaluate_fixed_schedule, schedule_stochastic,
};
use numpy::{
    PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyIterator};

use crate::inputs::{PyDestinationRule, PyHorizon};
use crate::stockpile::PyStockpileSpec;
use crate::{frozen, invalid, to_py};

#[pyclass(module = "minescheduling", name = "TargetDeviationRow", frozen)]
pub struct PyTargetDeviationRow {
    pub(crate) inner: TargetRow,
}

#[pymethods]
impl PyTargetDeviationRow {
    #[new]
    #[pyo3(signature = (name, kind, *, lower = None, upper = None, shortfall_penalty = None, surplus_penalty = None, auto_penalty_weight = None, smooth = false))]
    fn new(
        name: String,
        kind: String,
        lower: Option<Vec<Option<f64>>>,
        upper: Option<Vec<Option<f64>>>,
        shortfall_penalty: Option<f64>,
        surplus_penalty: Option<f64>,
        auto_penalty_weight: Option<f64>,
        smooth: bool,
    ) -> PyResult<Self> {
        TargetRow::new(
            name,
            kind,
            lower,
            upper,
            shortfall_penalty,
            surplus_penalty,
            auto_penalty_weight,
            smooth,
        )
        .map(|inner| Self { inner })
        .map_err(to_py)
    }

    #[getter]
    fn name(&self) -> String {
        self.inner.name.clone()
    }

    #[getter]
    fn kind(&self) -> String {
        self.inner.kind.clone()
    }

    #[getter]
    fn lower(&self) -> Option<Vec<Option<f64>>> {
        self.inner.lower.clone()
    }

    #[getter]
    fn upper(&self) -> Option<Vec<Option<f64>>> {
        self.inner.upper.clone()
    }

    #[getter]
    fn shortfall_penalty(&self) -> Option<f64> {
        self.inner.shortfall_penalty
    }

    #[getter]
    fn surplus_penalty(&self) -> Option<f64> {
        self.inner.surplus_penalty
    }

    #[getter]
    fn auto_penalty_weight(&self) -> Option<f64> {
        self.inner.auto_penalty_weight
    }

    #[getter]
    fn smooth(&self) -> bool {
        self.inner.smooth
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(data: &str) -> PyResult<Self> {
        TargetRow::from_json(data)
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
            "TargetDeviationRow({:?}, {:?})",
            self.inner.name, self.inner.kind
        )
    }
}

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

#[pymethods]
impl PyPeriodCvarConfig {
    #[new]
    #[pyo3(signature = (alpha = 0.1, *, weight = 0.0, floor_per_period = None))]
    fn new(alpha: f64, weight: f64, floor_per_period: Option<Vec<Option<f64>>>) -> PyResult<Self> {
        PeriodCvar::new(alpha, weight, floor_per_period)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }

    #[getter]
    fn weight(&self) -> f64 {
        self.inner.weight
    }

    #[getter]
    fn floor_per_period(&self) -> Option<Vec<Option<f64>>> {
        self.inner.floor_per_period.clone()
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(data: &str) -> PyResult<Self> {
        PeriodCvar::from_json(data)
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
            "PeriodCvarConfig(alpha={}, weight={})",
            self.inner.alpha, self.inner.weight
        )
    }
}

#[pyclass(module = "minescheduling", name = "_StochasticSchedule", frozen)]
pub struct PyStochasticSchedule {
    pub(crate) inner: StochasticSchedule,
}

#[pymethods]
impl PyStochasticSchedule {
    #[getter]
    fn num_units(&self) -> usize {
        self.inner.num_units
    }

    #[getter]
    fn num_scenarios(&self) -> usize {
        self.inner.num_scenarios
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
        self.inner.destination_names.clone()
    }

    #[getter]
    fn destination_processing(&self) -> Vec<bool> {
        self.inner.destination_processing.clone()
    }

    #[getter]
    fn row_names(&self) -> Vec<String> {
        self.inner.row_names.clone()
    }

    #[getter]
    fn row_is_grade(&self) -> Vec<bool> {
        self.inner.row_is_grade.clone()
    }

    #[getter]
    fn probabilities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.probabilities.clone())
    }

    #[getter]
    fn destination_stage(&self) -> &'static str {
        self.inner.destination_stage.as_str()
    }

    #[getter]
    fn period_cvar_config(&self) -> Option<PyPeriodCvarConfig> {
        self.inner
            .period_cvar_config
            .clone()
            .map(|inner| PyPeriodCvarConfig { inner })
    }

    #[getter]
    fn period<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        frozen(py, self.inner.period.clone())
    }

    #[getter]
    fn destination<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        frozen(py, self.inner.destination.clone())
    }

    #[getter]
    fn expected_value<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.expected_value.clone())
    }

    #[getter]
    fn recourse_value<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.recourse_value.clone())
    }

    #[getter]
    fn first_stage_value<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let v = self
            .inner
            .first_stage_value
            .iter()
            .map(|x| x.unwrap_or(f64::NAN))
            .collect();
        frozen(py, v)
    }

    #[getter]
    fn y_lp<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.y_lp.clone())
    }

    #[getter]
    fn objective(&self) -> f64 {
        self.inner.objective
    }

    #[getter]
    fn expected_npv(&self) -> f64 {
        self.inner.expected_npv
    }

    #[getter]
    fn expected_deviation_penalty(&self) -> f64 {
        self.inner.expected_deviation_penalty
    }

    #[getter]
    fn cvar_term(&self) -> f64 {
        self.inner.cvar_term
    }

    #[getter]
    fn period_objective<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.period_objective.clone())
    }

    #[getter]
    fn period_cash_flow<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.period_cash_flow.clone())
    }

    #[getter]
    fn period_cvar<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.period_cvar.clone())
    }

    #[getter]
    fn period_var<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.period_var.clone())
    }

    #[getter]
    fn mined_tonnes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.mined_tonnes.clone())
    }

    #[getter]
    fn destination_tonnes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.destination_tonnes.clone())
    }

    #[getter]
    fn destination_metal<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.destination_metal.clone())
    }

    #[getter]
    fn row_a<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.row_a.clone())
    }

    #[getter]
    fn row_b<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.row_b.clone())
    }

    #[getter]
    fn surplus<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.surplus.clone())
    }

    #[getter]
    fn shortfall<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.shortfall.clone())
    }

    #[getter]
    fn lp_upper_bound(&self) -> f64 {
        self.inner.lp_upper_bound.unwrap_or(f64::NAN)
    }

    #[getter]
    fn master_lower_bound(&self) -> f64 {
        self.inner.master_lower_bound.unwrap_or(f64::NAN)
    }

    #[getter]
    fn gap_abs(&self) -> f64 {
        self.inner.gap_abs()
    }

    #[getter]
    fn gap_rel(&self) -> f64 {
        self.inner.gap_rel()
    }

    #[getter]
    fn bz_iterations(&self) -> usize {
        self.inner.bz_iterations
    }

    #[getter]
    fn bz_cells(&self) -> usize {
        self.inner.bz_cells
    }

    #[getter]
    fn value_of_recourse_information(&self) -> Option<f64> {
        self.inner.value_of_recourse_information
    }

    #[getter]
    fn resolved_penalties<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for (name, shortfall, surplus) in &self.inner.resolved_penalties {
            out.set_item(name, (*shortfall, *surplus))?;
        }
        Ok(out)
    }

    #[getter]
    fn warnings(&self) -> Vec<(i64, String, String)> {
        self.inner.warnings.clone()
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
    fn toposort_threshold(&self) -> f64 {
        self.inner.toposort_threshold.unwrap_or(f64::NAN)
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.inner.seed
    }

    #[getter]
    fn attribute_names(&self) -> Vec<String> {
        self.inner.attribute_names.clone()
    }

    #[getter]
    fn stockpile_names(&self) -> Vec<String> {
        self.inner.stockpile_names.clone()
    }

    #[getter]
    fn bin_edges(&self) -> Vec<Vec<f64>> {
        self.inner.bin_edges.clone()
    }

    #[getter]
    fn max_bins(&self) -> usize {
        self.inner.max_bins
    }

    #[getter]
    fn stockpile_fraction<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.stockpile_fraction.clone())
    }

    #[getter]
    fn bin_inflow_tonnes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.bin_inflow_tonnes.clone())
    }

    #[getter]
    fn bin_closing_tonnes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.bin_closing_tonnes.clone())
    }

    #[getter]
    fn bin_reclaim_tonnes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.bin_reclaim_tonnes.clone())
    }

    #[getter]
    fn bin_inflow_metal<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.bin_inflow_metal.clone())
    }

    #[getter]
    fn bin_closing_metal<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.bin_closing_metal.clone())
    }

    #[getter]
    fn v_bin<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.v_bin.clone())
    }

    #[getter]
    fn v_true<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.v_true.clone())
    }

    #[getter]
    fn delta_v_bound<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.delta_v_bound.clone())
    }

    #[getter]
    fn scenario_ids(&self) -> Vec<usize> {
        self.inner.scenario_ids.clone()
    }

    #[getter]
    fn scenario_warnings(&self) -> Vec<(usize, String, String)> {
        self.inner.scenario_warnings.clone()
    }

    /// The provenance echo as a JSON object.
    fn provenance_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner.provenance)
            .map_err(|e| invalid(format!("provenance to_json: {e}")))
    }

    fn verify(&self) -> PyResult<f64> {
        self.inner.verify().map_err(to_py)
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(data: &str) -> PyResult<Self> {
        StochasticSchedule::from_json(data)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    fn __eq__(&self, other: &Bound<PyAny>) -> bool {
        other
            .cast::<Self>()
            .is_ok_and(|o| o.get().inner == self.inner)
    }
}

/// Realizations read from the chunks a Python callable yields on each pass.
struct CallbackSource {
    num_units: usize,
    num_scenarios: usize,
    names: Vec<String>,
    supplier: Py<PyAny>,
}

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
    fn read(&self, chunk: &Bound<PyAny>) -> PyResult<OwnedChunk> {
        let first_unit: usize = chunk.getattr("first_unit")?.extract()?;
        let num_units: usize = chunk.getattr("num_units")?.extract()?;
        let tonnes: PyReadonlyArrayDyn<f64> = chunk.getattr("tonnes")?.extract()?;
        let attrs = chunk.getattr("attributes")?;
        let mut attributes = Vec::with_capacity(self.names.len());
        for name in &self.names {
            let a: PyReadonlyArrayDyn<f64> = attrs.get_item(name)?.extract()?;
            attributes.push(a.as_slice()?.to_vec());
        }
        let d = chunk.getattr("domains")?;
        let domains = if d.is_none() {
            None
        } else {
            let d: PyReadonlyArrayDyn<i32> = d.extract()?;
            Some(d.as_slice()?.to_vec())
        };
        Ok(OwnedChunk {
            first_unit,
            num_units,
            tonnes: tonnes.as_slice()?.to_vec(),
            attributes,
            domains,
        })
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
        loop {
            let next = Python::attach(|py| -> PyResult<Option<OwnedChunk>> {
                let mut it = iter.bind(py).clone();
                match it.next() {
                    None => Ok(None),
                    Some(item) => self.read(&item?).map(Some),
                }
            })
            .map_err(supplier_error)?;
            let Some(c) = next else {
                break;
            };
            let slices: Vec<&[f64]> = c.attributes.iter().map(Vec::as_slice).collect();
            f(RealizationChunkView {
                first_unit: c.first_unit,
                num_units: c.num_units,
                num_scenarios: self.num_scenarios,
                tonnes: &c.tonnes,
                attributes: &slices,
                domains: c.domains.as_deref(),
                routed: None,
            })?;
        }
        Ok(())
    }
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
    let shape = arcs.shape();
    if shape[1] != 2 && shape[0] != 0 {
        return Err(invalid(format!(
            "precedence_arcs must have shape (E, 2); got {shape:?}"
        )));
    }
    let mut pairs = Vec::with_capacity(shape[0]);
    for row in arcs.as_slice()?.chunks_exact(2) {
        let (i, j) = (row[0], row[1]);
        if i < 0 || j < 0 || i as usize >= num_units || j as usize >= num_units {
            return Err(invalid(format!(
                "precedence arc ({i}, {j}) names a unit outside [0, {num_units})"
            )));
        }
        pairs.push((i as u32, j as u32));
    }
    let lags = match &arc_lag_periods {
        Some(a) => {
            let mut out = Vec::with_capacity(a.len());
            for (k, &l) in a.as_slice()?.iter().enumerate() {
                out.push(u32::try_from(l).map_err(|_| {
                    invalid(format!(
                        "arc_lag_periods[{k}] = {l} must be a whole number of periods in [0, {}]",
                        u32::MAX
                    ))
                })?);
            }
            Some(out)
        }
        None => None,
    };
    let stage = DestinationStage::parse(destination_stage).map_err(to_py)?;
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
    let horizon = horizon.inner.clone();
    let dests: Vec<_> = destinations.iter().map(|d| d.inner.clone()).collect();
    let rows: Vec<_> = target_rows.iter().map(|r| r.inner.clone()).collect();
    let cvar = period_cvar.map(|c| c.inner.clone());
    let piles: Vec<_> = stockpiles.iter().map(|p| p.inner.clone()).collect();
    let probs = scenario_probabilities;
    let run = |source: &dyn ChunkedRealizationSource| {
        schedule_stochastic(
            source,
            probs.as_deref(),
            &pairs,
            lags.as_deref(),
            &horizon,
            &dests,
            &rows,
            &piles,
            cvar.clone(),
            stage,
            &domain_destinations,
            scenarios.as_deref(),
            &scenario_warnings,
            &settings,
        )
    };
    let source = Source {
        num_units,
        num_scenarios,
        tonnes,
        realizations,
        domains,
        chunk_supplier,
        attribute_names,
    };
    source.run(py, run)
}

/// The realizations as the Python wrapper passes them: dense arrays or a chunk supplier.
struct Source<'py> {
    num_units: usize,
    num_scenarios: usize,
    tonnes: Option<PyReadonlyArrayDyn<'py, f64>>,
    realizations: BTreeMap<String, PyReadonlyArray2<'py, f64>>,
    domains: Option<PyReadonlyArray2<'py, i32>>,
    chunk_supplier: Option<Py<PyAny>>,
    attribute_names: Vec<String>,
}

impl Source<'_> {
    /// Runs `run` on the realizations with the GIL released.
    fn run(
        self,
        py: Python,
        run: impl Fn(&dyn ChunkedRealizationSource) -> CoreResult<StochasticSchedule> + Sync,
    ) -> PyResult<PyStochasticSchedule> {
        let (n, s) = (self.num_units, self.num_scenarios);
        let inner = match self.chunk_supplier {
            Some(supplier) => {
                let source = CallbackSource {
                    num_units: n,
                    num_scenarios: s,
                    names: self.attribute_names,
                    supplier,
                };
                py.detach(|| run(&source))
            }
            None => {
                let tonnes = self
                    .tonnes
                    .ok_or_else(|| invalid("pass tonnes or a chunk_supplier"))?;
                let tonnes = tonnes.as_slice()?;
                let mut attrs = Vec::with_capacity(self.realizations.len());
                for (name, values) in &self.realizations {
                    attrs.push((name.clone(), values.as_slice()?));
                }
                let domains = match &self.domains {
                    Some(d) => Some(d.as_slice()?),
                    None => None,
                };
                let source = DenseRealizations::new(n, s, tonnes, attrs, domains).map_err(to_py)?;
                py.detach(|| run(&source))
            }
        }
        .map_err(to_py)?;
        Ok(PyStochasticSchedule { inner })
    }
}

#[pyfunction]
#[pyo3(signature = (num_units, num_scenarios, period, horizon, destinations, target_rows, tonnes, realizations, domains, chunk_supplier, attribute_names, scenario_probabilities, period_cvar, destination_stage, domain_destinations, stockpiles, chunk_blocks, max_memory_bytes))]
fn _evaluate_fixed_schedule(
    py: Python,
    num_units: usize,
    num_scenarios: usize,
    period: Vec<i32>,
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
    let stage = DestinationStage::parse(destination_stage).map_err(to_py)?;
    let horizon = horizon.inner.clone();
    let dests: Vec<_> = destinations.iter().map(|d| d.inner.clone()).collect();
    let rows: Vec<_> = target_rows.iter().map(|r| r.inner.clone()).collect();
    let piles: Vec<_> = stockpiles.iter().map(|p| p.inner.clone()).collect();
    let cvar = period_cvar.map(|c| c.inner.clone());
    let probs = scenario_probabilities;
    let source = Source {
        num_units,
        num_scenarios,
        tonnes,
        realizations,
        domains,
        chunk_supplier,
        attribute_names,
    };
    source.run(py, |source| {
        evaluate_fixed_schedule(
            source,
            probs.as_deref(),
            &horizon,
            &dests,
            &rows,
            &piles,
            cvar.clone(),
            stage,
            &domain_destinations,
            &period,
            chunk_blocks,
            max_memory_bytes,
        )
    })
}

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<PyTargetDeviationRow>()?;
    m.add_class::<PyPeriodCvarConfig>()?;
    m.add_class::<PyStochasticSchedule>()?;
    m.add_function(wrap_pyfunction!(_schedule_stochastic, m)?)?;
    m.add_function(wrap_pyfunction!(_evaluate_fixed_schedule, m)?)?;
    Ok(())
}
