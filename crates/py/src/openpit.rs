//! Open-pit scheduling entry points and result types.

use std::collections::BTreeMap;

use minescheduling_core::toposort::{CapacityMode, TopoSortVariant, Weighting};
use minescheduling_core::{BzSettings, UnitSettings};
use minescheduling_openpit::{
    BlockInput, DbsSettings, GridShape, OpenPitSchedule, PhaseBenchmark, PhaseDesign,
    PhaseSettings, PhaseSource, benchmark_designed_phases, generate_schedule_phases,
    schedule_openpit_dbs, schedule_phase_benches, schedule_sequenced_phase_benches,
};
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::inputs::{PyCapacityLimit, PyDestinationRule, PyHorizon};
use crate::stochastic::PyStochasticSchedule;
use crate::{frozen, invalid, to_py};

fn frozen2<'py>(
    py: Python<'py>,
    values: Vec<f64>,
    cols: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let rows = values.len().checked_div(cols).unwrap_or(0);
    let array = PyArray1::from_vec(py, values).reshape([rows, cols])?;
    array.getattr("flags")?.setattr("writeable", false)?;
    Ok(array)
}

pub(crate) fn read_arcs(arcs: &PyReadonlyArray2<i64>, n: usize) -> PyResult<Vec<(u32, u32)>> {
    let shape = arcs.shape();
    if shape[1] != 2 {
        return Err(invalid(format!(
            "precedence_arcs must have shape (E, 2); got ({}, {})",
            shape[0], shape[1]
        )));
    }
    let flat = arcs.as_slice()?;
    let mut out = Vec::with_capacity(shape[0]);
    for (row, pair) in flat.chunks_exact(2).enumerate() {
        let (a, b) = (pair[0], pair[1]);
        if a < 0 || b < 0 || a >= n as i64 || b >= n as i64 {
            return Err(invalid(format!(
                "precedence arc {row} = ({a}, {b}) is outside [0, {n})"
            )));
        }
        out.push((a as u32, b as u32));
    }
    Ok(out)
}

pub(crate) fn read_blocks(
    coords: &PyReadonlyArray2<f64>,
    tonnes: &PyReadonlyArray1<f64>,
    attributes: &BTreeMap<String, PyReadonlyArray1<f64>>,
) -> PyResult<BlockInput> {
    let shape = coords.shape();
    if shape[1] != 3 {
        return Err(invalid(format!(
            "coords must have shape (N, 3); got ({}, {})",
            shape[0], shape[1]
        )));
    }
    let coords = coords
        .as_slice()?
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect();
    let mut attrs = BTreeMap::new();
    for (name, values) in attributes {
        attrs.insert(name.clone(), values.as_slice()?.to_vec());
    }
    Ok(BlockInput {
        coords,
        tonnes: tonnes.as_slice()?.to_vec(),
        attributes: attrs,
    })
}

/// Rust-side open-pit schedule. `minescheduling.OpenPitScheduleResult` wraps it.
#[pyclass(module = "minescheduling", name = "_OpenPitSchedule", frozen)]
pub struct PySchedule {
    pub(crate) inner: OpenPitSchedule,
}

#[pymethods]
impl PySchedule {
    #[getter]
    fn num_blocks(&self) -> usize {
        self.inner.num_blocks()
    }

    #[getter]
    fn num_periods(&self) -> usize {
        self.inner.num_periods()
    }

    #[getter]
    fn coords<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        frozen2(py, self.inner.coords.iter().flatten().copied().collect(), 3)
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
    fn period<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        frozen(py, self.inner.period.clone())
    }

    #[getter]
    fn destination<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        frozen(py, self.inner.destination.clone())
    }

    #[getter]
    fn lp_fractions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        frozen2(
            py,
            self.inner.lp_fractions.clone(),
            self.inner.num_periods(),
        )
    }

    #[getter]
    fn expected_extraction_time<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.expected_extraction_time.clone())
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
    fn master_lower_bound(&self) -> f64 {
        self.inner.master_lower_bound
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
    fn bz_iterations(&self) -> usize {
        self.inner.bz_iterations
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
        self.inner.toposort_threshold
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.inner.seed
    }

    #[getter]
    fn horizon(&self) -> PyHorizon {
        PyHorizon {
            inner: self.inner.horizon.clone(),
        }
    }

    #[getter]
    fn destination_names(&self) -> Vec<String> {
        self.inner.destination_names()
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

    /// Period summary columns: tonnes and metal by destination, cash flow, discounted cash flow.
    fn summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.inner.summary();
        let (tt, nd, na) = (s.num_periods, s.destination_names.len(), s.attributes.len());
        let out = PyDict::new(py);
        out.set_item("mined_tonnes", frozen(py, s.mined_tonnes.clone())?)?;
        for (d, name) in s.destination_names.iter().enumerate() {
            let col: Vec<f64> = (0..tt).map(|t| s.destination_tonnes[t * nd + d]).collect();
            out.set_item(format!("{name}_tonnes"), frozen(py, col)?)?;
        }
        for (a, attr) in s.attributes.iter().enumerate() {
            let col: Vec<f64> = (0..tt).map(|t| s.mined_metal[t * na + a]).collect();
            out.set_item(format!("mined_{attr}_metal"), frozen(py, col)?)?;
            for (d, name) in s.destination_names.iter().enumerate() {
                let col: Vec<f64> = (0..tt)
                    .map(|t| s.destination_metal[(t * nd + d) * na + a])
                    .collect();
                out.set_item(format!("{name}_{attr}_metal"), frozen(py, col)?)?;
            }
        }
        out.set_item("cash_flow", frozen(py, s.cash_flow.clone())?)?;
        out.set_item(
            "discounted_cash_flow",
            frozen(py, s.discounted_cash_flow.clone())?,
        )?;
        Ok(out)
    }

    fn verify_balance(&self) -> PyResult<f64> {
        self.inner.verify_balance().map_err(to_py)
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(data: &str) -> PyResult<Self> {
        OpenPitSchedule::from_json(data)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    fn __eq__(&self, other: &Bound<PyAny>) -> bool {
        other
            .cast::<Self>()
            .is_ok_and(|o| o.get().inner == self.inner)
    }
}

#[pyclass(module = "minescheduling", name = "PhaseDesignResult", frozen)]
pub struct PyPhaseDesign {
    inner: PhaseDesign,
}

#[pymethods]
impl PyPhaseDesign {
    #[getter]
    fn phase_id<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        frozen(py, self.inner.phase_id.clone())
    }

    #[getter]
    fn thresholds<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.thresholds.clone())
    }

    #[getter]
    fn phase_tonnes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.phase_tonnes.clone())
    }

    #[getter]
    fn num_phases(&self) -> usize {
        self.inner.num_phases
    }

    #[getter]
    fn deferred_tonnes(&self) -> f64 {
        self.inner.deferred_tonnes
    }

    #[getter]
    fn width_loss_tonnes(&self) -> f64 {
        self.inner.width_loss_tonnes
    }

    #[getter]
    fn width_loss_value(&self) -> f64 {
        self.inner.width_loss_value
    }

    #[getter]
    fn empty_phases<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        frozen(
            py,
            self.inner.empty_phases.iter().map(|&p| p as i64).collect(),
        )
    }

    #[getter]
    fn width_mip_optimal(&self) -> Option<bool> {
        self.inner.width_mip_optimal
    }

    #[getter]
    fn clustering_cost(&self) -> f64 {
        self.inner.clustering_cost
    }

    #[getter]
    fn v_lp(&self) -> f64 {
        self.inner.v_lp
    }

    #[getter]
    fn v_dbs(&self) -> f64 {
        self.inner.v_dbs
    }

    #[getter]
    fn v_sd_undesigned(&self) -> f64 {
        self.inner.v_sd_undesigned.unwrap_or(f64::NAN)
    }

    #[getter]
    fn v_sd_undesigned_k_pm1(&self) -> (f64, f64) {
        let (a, b) = self.inner.v_sd_undesigned_k_pm1;
        (a.unwrap_or(f64::NAN), b.unwrap_or(f64::NAN))
    }

    #[getter]
    fn parent_phase<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        frozen(py, self.inner.parent_phase.clone())
    }

    #[getter]
    fn component_tonnes<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyArray1<f64>>>> {
        self.inner
            .component_tonnes
            .iter()
            .map(|c| frozen(py, c.clone()))
            .collect()
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(data: &str) -> PyResult<Self> {
        PhaseDesign::from_json(data)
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
            "PhaseDesignResult({} phases, width loss {} t)",
            self.inner.num_phases, self.inner.width_loss_tonnes
        )
    }
}

/// Rust-side phase benchmark. `minescheduling.PhaseBenchmarkResult` wraps it.
#[pyclass(module = "minescheduling", name = "_PhaseBenchmark", frozen)]
pub struct PyPhaseBenchmark {
    inner: PhaseBenchmark,
}

fn nan(v: Option<f64>) -> f64 {
    v.unwrap_or(f64::NAN)
}

#[pymethods]
impl PyPhaseBenchmark {
    #[getter]
    fn v_lp(&self) -> f64 {
        self.inner.v_lp
    }

    #[getter]
    fn v_lp_design(&self) -> f64 {
        nan(self.inner.schedule_driven.v_lp_design)
    }

    #[getter]
    fn v_sd(&self) -> f64 {
        nan(self.inner.schedule_driven.npv())
    }

    #[getter]
    fn v_lp_design_ns(&self) -> f64 {
        nan(self.inner.nested_shell.v_lp_design)
    }

    #[getter]
    fn v_ns(&self) -> f64 {
        nan(self.inner.nested_shell.npv())
    }

    #[getter]
    fn design_effect(&self) -> f64 {
        nan(self.inner.design_effect())
    }

    #[getter]
    fn bench_lag(&self) -> usize {
        self.inner.bench_lag
    }

    #[getter]
    fn design_blocks<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let b = &self.inner.schedule_driven.blocks;
        frozen(py, b.iter().map(|&i| i as i64).collect())
    }

    #[getter]
    fn nested_shell_blocks<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let b = &self.inner.nested_shell.blocks;
        frozen(py, b.iter().map(|&i| i as i64).collect())
    }

    #[getter]
    fn design_tonnes(&self) -> f64 {
        self.inner.schedule_driven.tonnes
    }

    #[getter]
    fn nested_shell_tonnes(&self) -> f64 {
        self.inner.nested_shell.tonnes
    }

    #[getter]
    fn design_schedule(&self) -> Option<PySchedule> {
        let s = self.inner.schedule_driven.schedule.clone();
        s.map(|inner| PySchedule { inner })
    }

    #[getter]
    fn nested_shell_schedule(&self) -> Option<PySchedule> {
        let s = self.inner.nested_shell.schedule.clone();
        s.map(|inner| PySchedule { inner })
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(data: &str) -> PyResult<Self> {
        PhaseBenchmark::from_json(data)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    fn __eq__(&self, other: &Bound<PyAny>) -> bool {
        other
            .cast::<Self>()
            .is_ok_and(|o| o.get().inner == self.inner)
    }
}

#[pyfunction]
#[pyo3(signature = (schedule, arcs, design_phase, design_fraction, shell_phase, shell_fraction, bench_lag))]
fn _benchmark_designed_phases(
    py: Python,
    schedule: PyRef<PySchedule>,
    arcs: PyReadonlyArray2<i64>,
    design_phase: PyReadonlyArray1<i32>,
    design_fraction: PyReadonlyArray1<f64>,
    shell_phase: PyReadonlyArray1<i32>,
    shell_fraction: PyReadonlyArray1<f64>,
    bench_lag: usize,
) -> PyResult<PyPhaseBenchmark> {
    let sched = &schedule.inner;
    let arcs = read_arcs(&arcs, sched.num_blocks())?;
    let (dp, df) = (design_phase.as_slice()?, design_fraction.as_slice()?);
    let (sp, sf) = (shell_phase.as_slice()?, shell_fraction.as_slice()?);
    let inner = py
        .detach(|| benchmark_designed_phases(sched, &arcs, (dp, df), (sp, sf), bench_lag))
        .map_err(to_py)?;
    Ok(PyPhaseBenchmark { inner })
}

pub(crate) fn engine(
    bz_rel_tol: f64,
    bz_max_iters: usize,
    alpha_points: Vec<f64>,
    window_periods: usize,
    max_window_free_vars: usize,
    exact_threshold_block_periods: usize,
    max_memory_bytes: Option<u64>,
    seed: u64,
) -> UnitSettings {
    UnitSettings {
        bz: BzSettings {
            rel_tol: bz_rel_tol,
            max_iters: bz_max_iters,
            ..Default::default()
        },
        alpha_points,
        window_periods,
        max_window_free_vars,
        exact_threshold: exact_threshold_block_periods,
        max_memory_bytes,
        seed,
        ..UnitSettings::default()
    }
}

/// A TopoSort variant from Python: a row of Table 3 counted from 1, or
/// `(weighting, capacity, guide, ore_first, allow_waste, rearrange)`.
#[derive(FromPyObject)]
pub(crate) enum VariantArg {
    Row(usize),
    Spec((String, String, bool, bool, bool, bool)),
}

pub(crate) fn read_variants(args: Vec<VariantArg>) -> PyResult<Vec<TopoSortVariant>> {
    args.into_iter()
        .map(|arg| match arg {
            VariantArg::Row(row) => TopoSortVariant::table3(row),
            VariantArg::Spec((weighting, capacity, guide, ore_first, allow_waste, rearrange)) => {
                TopoSortVariant::new(
                    Weighting::parse(&weighting)?,
                    CapacityMode::parse(&capacity)?,
                    guide,
                    ore_first,
                    allow_waste,
                    rearrange,
                )
            }
        })
        .collect::<Result<_, _>>()
        .map_err(to_py)
}

#[pyfunction]
#[pyo3(signature = (coords, tonnes, attributes, arcs, horizon, destinations, capacities, sinking_rate, bz_rel_tol, bz_max_iters, alpha_points, window_periods, max_window_free_vars, exact_threshold_block_periods, max_memory_bytes, seed, toposort_variants, capacity_probing=false, diamond_cuts=false))]
fn _schedule_openpit_dbs(
    py: Python,
    coords: PyReadonlyArray2<f64>,
    tonnes: PyReadonlyArray1<f64>,
    attributes: BTreeMap<String, PyReadonlyArray1<f64>>,
    arcs: PyReadonlyArray2<i64>,
    horizon: PyRef<PyHorizon>,
    destinations: Vec<PyRef<PyDestinationRule>>,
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
    toposort_variants: Vec<VariantArg>,
    capacity_probing: bool,
    diamond_cuts: bool,
) -> PyResult<PySchedule> {
    let blocks = read_blocks(&coords, &tonnes, &attributes)?;
    let arcs = read_arcs(&arcs, blocks.tonnes.len())?;
    let horizon = horizon.inner.clone();
    let dests: Vec<_> = destinations.iter().map(|d| d.inner.clone()).collect();
    let caps: Vec<_> = capacities.iter().map(|c| c.inner.clone()).collect();
    let settings = DbsSettings {
        engine: UnitSettings {
            toposort_variants: read_variants(toposort_variants)?,
            capacity_probing,
            diamond_cuts,
            ..engine(
                bz_rel_tol,
                bz_max_iters,
                alpha_points,
                window_periods,
                max_window_free_vars,
                exact_threshold_block_periods,
                max_memory_bytes,
                seed,
            )
        },
        sinking_rate_benches_per_period: sinking_rate,
    };
    let inner = py
        .detach(|| schedule_openpit_dbs(blocks, arcs, &horizon, &dests, &caps, &settings))
        .map_err(to_py)?;
    Ok(PySchedule { inner })
}

#[pyfunction]
#[pyo3(signature = (schedules, stochastic, arcs, tonnes, count, size, index, min_mining_width_m, min_pushback_width_m, num_phases, lower, upper, split_components, bench_lag, exact_width_mip))]
fn _generate_schedule_phases(
    py: Python,
    schedules: Vec<PyRef<PySchedule>>,
    stochastic: Option<PyRef<PyStochasticSchedule>>,
    arcs: PyReadonlyArray2<i64>,
    tonnes: Option<PyReadonlyArray1<f64>>,
    count: [u32; 3],
    size: [f64; 3],
    index: Option<PyReadonlyArray1<u64>>,
    min_mining_width_m: f64,
    min_pushback_width_m: f64,
    num_phases: Option<usize>,
    lower: f64,
    upper: f64,
    split_components: bool,
    bench_lag: usize,
    exact_width_mip: bool,
) -> PyResult<PyPhaseDesign> {
    let runs: Vec<&OpenPitSchedule> = schedules.iter().map(|s| &s.inner).collect();
    let source = match (&stochastic, runs.is_empty()) {
        (None, false) => PhaseSource::Schedules(&runs),
        (Some(s), true) => {
            let s = &s.inner;
            PhaseSource::Stochastic {
                y_lp: &s.y_lp,
                num_periods: s.num_periods(),
                lp_upper_bound: s.lp_upper_bound.ok_or_else(|| {
                    invalid(
                        "an evaluated stochastic schedule has no LP fractions; phases need one \
                         from schedule_stochastic",
                    )
                })?,
                objective: s.objective,
                value: &s.expected_value,
                seed: s.seed,
            }
        }
        _ => return Err(invalid("pass schedules or one stochastic schedule")),
    };
    let n = match &source {
        PhaseSource::Schedules(r) => r[0].num_blocks(),
        PhaseSource::Stochastic { value, .. } => value.len(),
    };
    let arcs = read_arcs(&arcs, n)?;
    let tonnes = match tonnes {
        Some(t) => Some(t.as_slice()?.to_vec()),
        None => None,
    };
    let index = match index {
        Some(i) => Some(i.as_slice()?.to_vec()),
        None => None,
    };
    let grid = GridShape { count, size, index };
    let settings = PhaseSettings {
        min_mining_width_m,
        min_pushback_width_m,
        num_phases,
        phase_tonnes_bounds: (lower, upper),
        split_components,
        bench_lag,
        exact_width_mip,
    };
    let inner = py
        .detach(|| generate_schedule_phases(&source, arcs, tonnes, &grid, &settings))
        .map_err(to_py)?;
    Ok(PyPhaseDesign { inner })
}

#[pyfunction]
#[pyo3(signature = (phase_id, coords, tonnes, attributes, arcs, horizon, destinations, capacities, bench_lag, sinking_rate, exact_threshold_block_periods, max_memory_bytes, seed, bin_sequence=None, capacity_probing=false, diamond_cuts=false))]
fn _schedule_phase_benches(
    py: Python,
    phase_id: PyReadonlyArray1<i32>,
    coords: PyReadonlyArray2<f64>,
    tonnes: PyReadonlyArray1<f64>,
    attributes: BTreeMap<String, PyReadonlyArray1<f64>>,
    arcs: PyReadonlyArray2<i64>,
    horizon: PyRef<PyHorizon>,
    destinations: Vec<PyRef<PyDestinationRule>>,
    capacities: Vec<PyRef<PyCapacityLimit>>,
    bench_lag: usize,
    sinking_rate: Option<u32>,
    exact_threshold_block_periods: usize,
    max_memory_bytes: Option<u64>,
    seed: u64,
    bin_sequence: Option<PyReadonlyArray1<i32>>,
    capacity_probing: bool,
    diamond_cuts: bool,
) -> PyResult<PySchedule> {
    let blocks = read_blocks(&coords, &tonnes, &attributes)?;
    let arcs = read_arcs(&arcs, blocks.tonnes.len())?;
    let phase_id = phase_id.as_slice()?.to_vec();
    let bin_sequence = match &bin_sequence {
        Some(b) => Some(b.as_slice()?.to_vec()),
        None => None,
    };
    let horizon = horizon.inner.clone();
    let dests: Vec<_> = destinations.iter().map(|d| d.inner.clone()).collect();
    let caps: Vec<_> = capacities.iter().map(|c| c.inner.clone()).collect();
    let defaults = UnitSettings::default();
    let settings = DbsSettings {
        engine: UnitSettings {
            exact_threshold: exact_threshold_block_periods,
            max_memory_bytes,
            seed,
            capacity_probing,
            diamond_cuts,
            ..defaults
        },
        sinking_rate_benches_per_period: sinking_rate,
    };
    let inner = py
        .detach(|| match &bin_sequence {
            Some(bins) => schedule_sequenced_phase_benches(
                blocks, &phase_id, bins, arcs, &horizon, &dests, &caps, bench_lag, &settings,
            ),
            None => schedule_phase_benches(
                blocks, &phase_id, arcs, &horizon, &dests, &caps, bench_lag, &settings,
            ),
        })
        .map_err(to_py)?;
    Ok(PySchedule { inner })
}

/// Exact 1D clustering, exposed for tests: segment ends and cost.
#[pyfunction]
fn _cluster_1d(
    values: Vec<f64>,
    masses: Vec<f64>,
    k: usize,
    lower: f64,
    upper: f64,
) -> PyResult<(Vec<usize>, f64)> {
    minescheduling_openpit::cluster_1d(&values, &masses, k, lower, upper).map_err(to_py)
}

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_cluster_1d, m)?)?;
    m.add_class::<PySchedule>()?;
    m.add_class::<PyPhaseDesign>()?;
    m.add_class::<PyPhaseBenchmark>()?;
    m.add_function(wrap_pyfunction!(_benchmark_designed_phases, m)?)?;
    m.add_function(wrap_pyfunction!(_schedule_openpit_dbs, m)?)?;
    m.add_function(wrap_pyfunction!(_generate_schedule_phases, m)?)?;
    m.add_function(wrap_pyfunction!(_schedule_phase_benches, m)?)?;
    Ok(())
}
