//! Underground strategic stope and level scheduling bindings.

use std::collections::BTreeMap;

use minescheduling_underground::{
    LevelOpeningSpec, LevelProgression, StrategicSettings, StrategicStopes,
    UndergroundStrategicSchedule, schedule_underground_strategic,
};
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::convert::{clone_inners, opt_vec, read_arcs, read_blocks, read_ints, set_frozen, wrap};
use crate::inputs::{PyCapacityLimit, PyDestinationRule, PyHorizon};
use crate::stockpile::{PyBlendingConstraint, PyStockpileSchedule, PyStockpileSpec};
use crate::underground::PyUndergroundCapacity;
use crate::{invalid, to_py};

py_class!(PyLevelOpeningSpec, "LevelOpeningSpec", LevelOpeningSpec, {
    getters {
        clone Vec<i32> { level_id }
        clone Vec<f64> { capital_cost, access_metres }
        clone Vec<(i32, i32)> { predecessor_levels }
        copy Option<u32> { max_levels_opened_per_period }
    }
    std(inner, direct);
    extra {
        #[new]
        #[pyo3(signature = (level_id, capital_cost, access_metres, predecessor_levels = Vec::new(), *, max_levels_opened_per_period = None))]
        fn new(
            level_id: Vec<i32>, capital_cost: Vec<f64>, access_metres: Vec<f64>,
            predecessor_levels: Vec<(i32, i32)>, max_levels_opened_per_period: Option<u32>,
        ) -> PyResult<Self> {
            wrap(LevelOpeningSpec::new(level_id, capital_cost, access_metres, predecessor_levels, max_levels_opened_per_period))
        }
        fn __repr__(&self) -> String {
            let s = &self.inner;
            format!(
                "LevelOpeningSpec(level_id={:?}, capital_cost={:?}, access_metres={:?}, predecessor_levels={:?}, max_levels_opened_per_period={:?})",
                s.level_id, s.capital_cost, s.access_metres, s.predecessor_levels, s.max_levels_opened_per_period
            )
        }
    }
});

py_class!(PyUndergroundStrategicSchedule, "_UndergroundStrategicSchedule", UndergroundStrategicSchedule, {
    getters {
        call usize { num_stopes, num_periods }
        custom num_levels (|s| s.levels.num_levels()) -> usize;
        arr1 stope_id (stopes.stope_id) -> u32;
        arr1 stope_level (stopes.level) -> i32;
        arr1 stope_tonnes (stopes.tonnes) -> f64;
        coords stope_coords (stopes.coords);
        arr1_map stope_mining_cost (|s| {
            let st = &s.stopes;
            (0..st.len()).map(|k| st.tonnes[k] * st.mining_cost_per_t[k] + st.drive_metres[k] * s.drive_cost_per_m).collect()
        }) -> f64;
        arr1_map stope_backfill_cost (|s| {
            let st = &s.stopes;
            (0..st.len()).map(|k| st.backfill_m3[k] * st.backfill_cost_per_m3[k]).collect()
        }) -> f64;
        arr1 stope_backfill_m3 (stopes.backfill_m3) -> f64;
        arr1 stope_drive_metres (stopes.drive_metres) -> f64;
        arr1 stope_cure_lag_periods (stopes.cure_lag_periods) -> u16;
        arr1 bool { is_primary }
        arr1 i32 { stope_period, fill_period, level_open_period }
        arr1 level_id (levels.level_id) -> i32;
        arr2 stope_arcs (|s| s.arcs.iter().flat_map(|&(a, p, _)| [a, p]).collect(), 2) -> u32;
        arr1_map arc_lag_periods (|s| s.arcs.iter().map(|a| a.2).collect()) -> u16;
        wrap routing (PyStockpileSchedule);
        copy f64 { npv, lp_upper_bound, gap_abs, gap_rel, drive_cost_per_m }
        copy bool { exact_optimal }
        clone String { method }
        clone Option<String> { mip_status }
        copy u64 { seed }
        copy Option<u32> { max_active_levels_per_period }
        wrap horizon (PyHorizon);
        wrap levels (PyLevelOpeningSpec);
        wrap capacities (PyUndergroundCapacity, capacity);
        custom attribute_names (|s| s.stopes.attributes.keys().cloned().collect()) -> Vec<String>;
    }
    attr(stopes.attributes, "stope attribute");
    verify(verify);
    std(inner, json);
    extra {
        fn summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let s = self.inner.summary().map_err(to_py)?;
            let out = PyDict::new(py);
            set_frozen(py, &out, [
                ("levels_opened", s.levels_opened), ("active_levels", s.active_levels),
                ("max_active_stopes", s.max_active_stopes),
            ])?;
            set_frozen(py, &out, [
                ("development_metres", s.development_metres), ("hoisting_tonnes", s.hoisting_tonnes),
                ("backfill_m3", s.backfill_m3), ("level_capital", s.level_capital),
                ("stope_cost", s.stope_cost), ("backfill_cost", s.backfill_cost),
            ])?;
            Ok(out)
        }
    }
});

#[pyfunction]
#[pyo3(signature = (horizon, levels, capacities, destinations, stockpiles, destination_limits, blending, stope_id, stope_coords, stope_level, stope_tonnes, attributes, stope_mining_cost_per_t, stope_backfill_m3, stope_backfill_cost_per_m3, stope_drive_metres, stope_cure_lag_periods, stope_cure_lag_days, shared_faces, vertical_arcs, primary_flags, level_progression, max_active_levels_per_period, drive_cost_per_m, run_mixing_pass, exact_threshold_stope_periods, window_periods, max_window_free_vars, alpha_points, node_limit, max_memory_bytes, seed))]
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
    stope_cure_lag_days: Option<PyReadonlyArray1<f64>>,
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
        stope_id: read_ints(&stope_id, "stope_id")?,
        coords: blocks.coords,
        level: read_ints(&stope_level, "stope_level")?,
        tonnes: blocks.tonnes,
        attributes: blocks.attributes,
        mining_cost_per_t: stope_mining_cost_per_t.as_slice()?.to_vec(),
        backfill_m3: stope_backfill_m3.as_slice()?.to_vec(),
        backfill_cost_per_m3: stope_backfill_cost_per_m3.as_slice()?.to_vec(),
        drive_metres: stope_drive_metres.as_slice()?.to_vec(),
        cure_lag_periods: read_ints(&stope_cure_lag_periods, "stope_cure_lag_periods")?,
        cure_lag_days: opt_vec(stope_cure_lag_days.as_ref())?,
    };
    if max_active_levels_per_period == Some(0) {
        return Err(invalid("max_active_levels_per_period must be at least 1"));
    }
    let settings = StrategicSettings {
        shared_faces: read_arcs(&shared_faces, "shared_stope_faces", None)?,
        vertical: read_arcs(&vertical_arcs, "vertical_stope_arcs", None)?,
        primary: opt_vec(primary_flags.as_ref())?,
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
    let (horizon, levels, capacity) = (
        horizon.inner.clone(),
        levels.inner.clone(),
        capacities.inner.clone(),
    );
    let (dests, specs, caps, blends) = (
        clone_inners(&destinations),
        clone_inners(&stockpiles),
        clone_inners(&destination_limits),
        clone_inners(&blending),
    );
    wrap(py.detach(|| {
        schedule_underground_strategic(
            &horizon, &levels, stopes, &dests, &specs, &caps, &blends, &capacity, &settings,
        )
    }))
}

register_module!(
    classes: [PyLevelOpeningSpec, PyUndergroundStrategicSchedule],
    fns: [_schedule_underground_strategic]
);
