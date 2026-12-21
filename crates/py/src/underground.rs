//! Underground activity scheduling entry points and result types.

use std::collections::BTreeMap;

use minescheduling_underground::{
    ActivityNetwork, ActivitySettings, DevelopmentInput, LevelProgression, RateEntry,
    SequenceInput, StopeInput, UndergroundCapacity, UndergroundSchedule, colour_primary_secondary,
    schedule_underground_activities,
};
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::convert::{
    clone_inners, frozen1, opt_slice, opt_vec, read_arcs, read_attr_map, read_ints, set_frozen,
    wrap,
};
use crate::inputs::PyHorizon;
use crate::to_py;

py_class!(PyRateEntry, "RateEntry", RateEntry, {
    getters {
        clone String { filter_expr }
        copy Option<f64> { rate_per_year, rate_per_period }
    }
    std(inner, direct);
    extra {
        #[new]
        #[pyo3(signature = (filter_expr, rate_per_year = None, *, rate_per_period = None))]
        fn new(filter_expr: String, rate_per_year: Option<f64>, rate_per_period: Option<f64>) -> PyResult<Self> {
            wrap(RateEntry::new(filter_expr, rate_per_year, rate_per_period))
        }
        fn __repr__(&self) -> String {
            match (self.inner.rate_per_year, self.inner.rate_per_period) {
                (Some(r), _) => format!("RateEntry({:?}, rate_per_year={r})", self.inner.filter_expr),
                (_, r) => format!("RateEntry({:?}, rate_per_period={})", self.inner.filter_expr, r.unwrap_or(f64::NAN)),
            }
        }
    }
});

py_class!(PyUndergroundCapacity, "UndergroundCapacity", UndergroundCapacity, {
    getters {
        custom development_metres (|s| (!s.development_metres.is_empty()).then(|| s.development_metres.clone())) -> Option<Vec<Option<f64>>>;
        custom hoisting_tonnes (|s| (!s.hoisting_tonnes.is_empty()).then(|| s.hoisting_tonnes.clone())) -> Option<Vec<Option<f64>>>;
        custom backfill_m3 (|s| (!s.backfill_m3.is_empty()).then(|| s.backfill_m3.clone())) -> Option<Vec<Option<f64>>>;
        copy Option<u32> { max_active_stopes_per_level }
    }
    std(inner, direct);
    extra {
        #[new]
        #[pyo3(signature = (development_metres = None, hoisting_tonnes = None, backfill_m3 = None, max_active_stopes_per_level = None))]
        fn new(
            development_metres: Option<Vec<Option<f64>>>, hoisting_tonnes: Option<Vec<Option<f64>>>,
            backfill_m3: Option<Vec<Option<f64>>>, max_active_stopes_per_level: Option<u32>,
        ) -> PyResult<Self> {
            wrap(UndergroundCapacity::new(
                development_metres.unwrap_or_default(), hoisting_tonnes.unwrap_or_default(),
                backfill_m3.unwrap_or_default(), max_active_stopes_per_level,
            ))
        }
        fn __repr__(&self) -> String {
            let c = &self.inner;
            let f = |v: &Vec<Option<f64>>| if v.is_empty() { "None".to_string() } else { format!("{} periods", v.len()) };
            format!(
                "UndergroundCapacity(development_metres={}, hoisting_tonnes={}, backfill_m3={}, max_active_stopes_per_level={:?})",
                f(&c.development_metres), f(&c.hoisting_tonnes), f(&c.backfill_m3), c.max_active_stopes_per_level
            )
        }
    }
});

py_class!(PyUndergroundSchedule, "_UndergroundSchedule", UndergroundSchedule, {
    getters {
        call usize { num_activities, num_periods }
        copy num_dev (network.num_dev) -> usize;
        copy num_stopes (network.num_stopes) -> usize;
        arr1_map activity_id (|s| (0..s.num_activities() as u32).collect()) -> u32;
        arr1_map external_id (|s| s.network.nodes.iter().map(|n| n.external_id).collect()) -> u32;
        arr1_map activity_kind (|s| s.network.nodes.iter().map(|n| n.kind.code()).collect()) -> u8;
        arr1_map level (|s| s.network.nodes.iter().map(|n| n.level).collect()) -> i32;
        arr1_map quantity (|s| s.network.nodes.iter().map(|n| n.quantity).collect()) -> f64;
        arr1_map net_value (|s| s.network.nodes.iter().map(|n| n.net_value).collect()) -> f64;
        arr1_map is_primary_stope (|s| s.network.nodes.iter().map(|n| n.primary == Some(true)).collect()) -> bool;
        arr1 i32 { start_period, finish_period }
        arr2 progress_fractions (|s| s.progress.clone(), s.num_periods()) -> f64;
        arr2 rate_fractions (|s| s.rho.clone(), s.num_periods()) -> f64;
        arr1_nan { early_start, late_start }
        arr1_map total_float (|s| s.total_float().into_iter().map(|x| x.unwrap_or(f64::NAN)).collect()) -> f64;
        arr2 precedence_arcs (|s| s.network.arcs.iter().flat_map(|a| [a.succ, a.pred]).collect(), 2) -> u32;
        arr1_map arc_lag_periods (|s| s.network.arcs.iter().map(|a| a.lag_periods).collect()) -> u16;
        custom arc_rule (|s| s.network.arcs.iter().map(|a| String::from_utf8_lossy(&a.rule).into_owned()).collect()) -> Vec<String>;
        copy f64 { npv, lp_upper_bound, gap_abs, gap_rel }
        clone String { method }
        clone Option<String> { mip_status }
        copy u64 { seed }
        wrap horizon (PyHorizon);
        wrap capacities (PyUndergroundCapacity, capacity);
        custom attribute_names (|s| s.attributes.keys().cloned().collect()) -> Vec<String>;
    }
    attr(attributes, "stope attribute");
    verify(verify);
    std(inner, direct);
    extra {
        fn summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let s = self.inner.summary();
            let out = PyDict::new(py);
            set_frozen(py, &out, [
                ("development_metres", s.development_metres), ("hoisting_tonnes", s.hoisting_tonnes),
                ("backfill_m3", s.backfill_m3), ("cash_flow", s.cash_flow),
                ("discounted_cash_flow", s.discounted_cash_flow),
            ])?;
            for (name, col) in s.metal {
                out.set_item(format!("{name}_metal"), frozen1(py, col)?)?;
            }
            out.set_item("max_active_stopes", frozen1(py, s.max_active_stopes)?)?;
            Ok(out)
        }
    }
});

#[pyfunction]
#[pyo3(signature = (num_stopes, shared_faces, strike_order))]
fn _colour_primary_secondary_stopes<'py>(
    py: Python<'py>,
    num_stopes: usize,
    shared_faces: PyReadonlyArray2<i64>,
    strike_order: Option<PyReadonlyArray1<f64>>,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let faces = read_arcs(&shared_faces, "shared_faces", None)?;
    let order = opt_slice(&strike_order)?;
    let res = py
        .detach(|| colour_primary_secondary(num_stopes, &faces, order, None))
        .map_err(to_py)?;
    frozen1(py, res)
}

#[pyfunction]
#[pyo3(signature = (horizon, rate_table, capacities, dev_segment_id, dev_kind, dev_level, dev_length_m, dev_cost_per_m, dev_arcs, stope_id, stope_level, stope_tonnes, stope_net_value, stope_backfill_m3, stope_backfill_cost, stope_cure_lag_periods, attributes, dev_to_stope_arcs, shared_faces, vertical_arcs, primary_flags, level_progression, alpha_points, max_window_free_vars, node_limit, max_memory_bytes, seed))]
fn _schedule_underground_activities(
    py: Python,
    horizon: PyRef<PyHorizon>,
    rate_table: Vec<PyRef<PyRateEntry>>,
    capacities: PyRef<PyUndergroundCapacity>,
    dev_segment_id: PyReadonlyArray1<i64>,
    dev_kind: PyReadonlyArray1<i64>,
    dev_level: PyReadonlyArray1<i64>,
    dev_length_m: PyReadonlyArray1<f64>,
    dev_cost_per_m: PyReadonlyArray1<f64>,
    dev_arcs: PyReadonlyArray2<i64>,
    stope_id: PyReadonlyArray1<i64>,
    stope_level: PyReadonlyArray1<i64>,
    stope_tonnes: PyReadonlyArray1<f64>,
    stope_net_value: PyReadonlyArray1<f64>,
    stope_backfill_m3: PyReadonlyArray1<f64>,
    stope_backfill_cost: PyReadonlyArray1<f64>,
    stope_cure_lag_periods: PyReadonlyArray1<i64>,
    attributes: BTreeMap<String, PyReadonlyArray1<f64>>,
    dev_to_stope_arcs: PyReadonlyArray2<i64>,
    shared_faces: PyReadonlyArray2<i64>,
    vertical_arcs: PyReadonlyArray2<i64>,
    primary_flags: Option<PyReadonlyArray1<bool>>,
    level_progression: Vec<String>,
    alpha_points: Vec<f64>,
    max_window_free_vars: usize,
    node_limit: u64,
    max_memory_bytes: Option<u64>,
    seed: u64,
) -> PyResult<PyUndergroundSchedule> {
    let dev = DevelopmentInput {
        segment_id: read_ints(&dev_segment_id, "dev_segment_id")?,
        kind: read_ints(&dev_kind, "dev_kind")?,
        level: read_ints(&dev_level, "dev_level")?,
        length_m: dev_length_m.as_slice()?.to_vec(),
        cost_per_m: dev_cost_per_m.as_slice()?.to_vec(),
        arcs: read_arcs(&dev_arcs, "dev_precedence_arcs", None)?,
    };
    let stopes = StopeInput {
        stope_id: read_ints(&stope_id, "stope_id")?,
        level: read_ints(&stope_level, "stope_level")?,
        tonnes: stope_tonnes.as_slice()?.to_vec(),
        net_value: stope_net_value.as_slice()?.to_vec(),
        backfill_m3: stope_backfill_m3.as_slice()?.to_vec(),
        backfill_cost: stope_backfill_cost.as_slice()?.to_vec(),
        cure_lag_periods: read_ints(&stope_cure_lag_periods, "stope_cure_lag_periods")?,
    };
    let seq = SequenceInput {
        dev_to_stope: read_arcs(&dev_to_stope_arcs, "dev_to_stope_arcs", None)?,
        shared_faces: read_arcs(&shared_faces, "shared_stope_faces", None)?,
        vertical: read_arcs(&vertical_arcs, "vertical_stope_arcs", None)?,
        primary: opt_vec(primary_flags.as_ref())?,
        progression: level_progression
            .iter()
            .map(|p| LevelProgression::parse(p))
            .collect::<minescheduling_core::Result<Vec<_>>>()
            .map_err(to_py)?,
    };
    let attrs = read_attr_map(&attributes)?;
    let (horizon, rates, capacity) = (
        horizon.inner.clone(),
        clone_inners(&rate_table),
        capacities.inner.clone(),
    );
    let settings = ActivitySettings {
        alpha_points,
        max_window_free_vars,
        node_limit,
        max_memory_bytes,
        seed,
    };
    wrap(py.detach(|| {
        let net = ActivityNetwork::build(&dev, &stopes, &seq)?;
        schedule_underground_activities(net, attrs, &horizon, &rates, &capacity, &settings)
    }))
}

register_module!(
    classes: [PyRateEntry, PyUndergroundCapacity, PyUndergroundSchedule],
    fns: [_colour_primary_secondary_stopes, _schedule_underground_activities]
);
