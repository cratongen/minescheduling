//! Open-pit scheduling entry points and result types.

use std::collections::BTreeMap;

use minescheduling_core::toposort::{CapacityMode, TopoSortVariant, Weighting};
use minescheduling_core::{BzSettings, UnitSettings};
use minescheduling_openpit::{
    DbsSettings, GridShape, OpenPitSchedule, PhaseBenchmark, PhaseDesign, PhaseSettings,
    PhaseSource, benchmark_designed_phases, generate_schedule_phases, schedule_openpit_dbs,
    schedule_phase_benches, schedule_sequenced_phase_benches,
};
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::convert::{
    clone_inners, frozen1, opt_slice, opt_vec, read_arcs, read_blocks, set_frozen, wrap,
};
use crate::inputs::{PyCapacityLimit, PyDestinationRule, PyHorizon};
use crate::stochastic::PyStochasticSchedule;
use crate::{invalid, to_py};

py_class!(PySchedule, "_OpenPitSchedule", OpenPitSchedule, {
    getters {
        call usize { num_blocks, num_periods }
        coords coords (coords);
        arr1 f64 { tonnes, value, expected_extraction_time }
        arr1 i32 { period, destination }
        arr2 lp_fractions (|s| s.lp_fractions.clone(), s.num_periods()) -> f64;
        copy f64 { npv, lp_upper_bound, master_lower_bound, gap_abs, gap_rel, toposort_threshold }
        copy usize { bz_iterations }
        clone String { method }
        clone Option<String> { mip_status }
        copy u64 { seed }
        wrap horizon (PyHorizon);
        call Vec<String> { destination_names }
        wrap_vec destinations (PyDestinationRule);
        custom attribute_names (|s| s.attributes.keys().cloned().collect()) -> Vec<String>;
    }
    attr(attributes, "attribute");
    verify(verify_balance);
    std(inner, direct);
    extra {
        /// Period summary columns: tonnes and metal by destination, cash flow, discounted cash flow.
        fn summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let s = self.inner.summary();
            let (tt, nd, na) = (s.num_periods, s.destination_names.len(), s.attributes.len());
            let out = PyDict::new(py);
            out.set_item("mined_tonnes", frozen1(py, s.mined_tonnes.clone())?)?;
            for (d, name) in s.destination_names.iter().enumerate() {
                out.set_item(format!("{name}_tonnes"), frozen1(py, (0..tt).map(|t| s.destination_tonnes[t * nd + d]).collect())?)?;
            }
            for (a, attr) in s.attributes.iter().enumerate() {
                out.set_item(format!("mined_{attr}_metal"), frozen1(py, (0..tt).map(|t| s.mined_metal[t * na + a]).collect())?)?;
                for (d, name) in s.destination_names.iter().enumerate() {
                    let col = (0..tt).map(|t| s.destination_metal[(t * nd + d) * na + a]).collect();
                    out.set_item(format!("{name}_{attr}_metal"), frozen1(py, col)?)?;
                }
            }
            set_frozen(py, &out, [
                ("cash_flow", s.cash_flow.clone()),
                ("discounted_cash_flow", s.discounted_cash_flow.clone()),
            ])?;
            Ok(out)
        }
    }
});

py_class!(PyPhaseDesign, "PhaseDesignResult", PhaseDesign, {
    getters {
        arr1 i32 { phase_id, parent_phase }
        arr1 f64 { thresholds, phase_tonnes }
        copy usize { num_phases }
        copy f64 { deferred_tonnes, width_loss_tonnes, width_loss_value, clustering_cost, v_lp, v_dbs }
        arr1_map empty_phases (|s| s.empty_phases.iter().map(|&p| p as i64).collect()) -> i64;
        copy Option<bool> { width_mip_optimal }
        opt_nan { v_sd_undesigned }
        custom v_sd_undesigned_k_pm1 (|s| {
            let (a, b) = s.v_sd_undesigned_k_pm1;
            (a.unwrap_or(f64::NAN), b.unwrap_or(f64::NAN))
        }) -> (f64, f64);
        arr_vec1 f64 { component_tonnes }
    }
    std(inner, direct);
    extra {
        fn __repr__(&self) -> String {
            format!("PhaseDesignResult({} phases, width loss {} t)", self.inner.num_phases, self.inner.width_loss_tonnes)
        }
    }
});

py_class!(PyPhaseBenchmark, "_PhaseBenchmark", PhaseBenchmark, {
    getters {
        copy f64 { v_lp }
        opt_nan v_lp_design (schedule_driven.v_lp_design);
        opt_nan_call v_sd (schedule_driven.npv);
        opt_nan v_lp_design_ns (nested_shell.v_lp_design);
        opt_nan_call v_ns (nested_shell.npv);
        opt_nan_call design_effect (design_effect);
        copy usize { bench_lag }
        arr1_map design_blocks (|s| s.schedule_driven.blocks.iter().map(|&i| i as i64).collect()) -> i64;
        arr1_map nested_shell_blocks (|s| s.nested_shell.blocks.iter().map(|&i| i as i64).collect()) -> i64;
        copy design_tonnes (schedule_driven.tonnes) -> f64;
        copy nested_shell_tonnes (nested_shell.tonnes) -> f64;
        wrap_opt design_schedule (PySchedule, schedule_driven.schedule);
        wrap_opt nested_shell_schedule (PySchedule, nested_shell.schedule);
    }
    std(inner, direct);
});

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
    let arcs = read_arcs(&arcs, "precedence_arcs", Some(sched.num_blocks()))?;
    let (dp, df) = (design_phase.as_slice()?, design_fraction.as_slice()?);
    let (sp, sf) = (shell_phase.as_slice()?, shell_fraction.as_slice()?);
    wrap(py.detach(|| benchmark_designed_phases(sched, &arcs, (dp, df), (sp, sf), bench_lag)))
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
            VariantArg::Spec((w, c, guide, ore_first, allow_waste, rearrange)) => {
                TopoSortVariant::new(
                    Weighting::parse(&w)?,
                    CapacityMode::parse(&c)?,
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
    let arcs = read_arcs(&arcs, "precedence_arcs", Some(blocks.tonnes.len()))?;
    let (horizon, dests, caps) = (
        horizon.inner.clone(),
        clone_inners(&destinations),
        clone_inners(&capacities),
    );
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
    wrap(py.detach(|| schedule_openpit_dbs(blocks, arcs, &horizon, &dests, &caps, &settings)))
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
                    invalid("an evaluated stochastic schedule has no LP fractions; phases need one from schedule_stochastic")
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
    let arcs = read_arcs(&arcs, "precedence_arcs", Some(n))?;
    let tonnes = opt_vec(tonnes.as_ref())?;
    let grid = GridShape {
        count,
        size,
        index: opt_vec(index.as_ref())?,
    };
    let settings = PhaseSettings {
        min_mining_width_m,
        min_pushback_width_m,
        num_phases,
        phase_tonnes_bounds: (lower, upper),
        split_components,
        bench_lag,
        exact_width_mip,
    };
    wrap(py.detach(|| generate_schedule_phases(&source, arcs, tonnes, &grid, &settings)))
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
    let arcs = read_arcs(&arcs, "precedence_arcs", Some(blocks.tonnes.len()))?;
    let (phase_id, bin_sequence) = (phase_id.as_slice()?, opt_slice(&bin_sequence)?);
    let (horizon, dests, caps) = (
        horizon.inner.clone(),
        clone_inners(&destinations),
        clone_inners(&capacities),
    );
    let settings = DbsSettings {
        engine: UnitSettings {
            exact_threshold: exact_threshold_block_periods,
            max_memory_bytes,
            seed,
            capacity_probing,
            diamond_cuts,
            ..UnitSettings::default()
        },
        sinking_rate_benches_per_period: sinking_rate,
    };
    wrap(py.detach(|| match bin_sequence {
        Some(bins) => schedule_sequenced_phase_benches(
            blocks, phase_id, bins, arcs, &horizon, &dests, &caps, bench_lag, &settings,
        ),
        None => schedule_phase_benches(
            blocks, phase_id, arcs, &horizon, &dests, &caps, bench_lag, &settings,
        ),
    }))
}

/// Exact 1D clustering, exposed for tests: segment ends and cost.
#[pyfunction]
fn _cluster_1d(
    py: Python,
    values: Vec<f64>,
    masses: Vec<f64>,
    k: usize,
    lower: f64,
    upper: f64,
) -> PyResult<(Vec<usize>, f64)> {
    py.detach(|| minescheduling_openpit::cluster_1d(&values, &masses, k, lower, upper))
        .map_err(to_py)
}

register_module!(
    classes: [PySchedule, PyPhaseDesign, PyPhaseBenchmark],
    fns: [_cluster_1d, _benchmark_designed_phases, _schedule_openpit_dbs, _generate_schedule_phases, _schedule_phase_benches]
);
