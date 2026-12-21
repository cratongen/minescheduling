//! Cut-off policy, stockpile, blending, and routing bindings.

use std::collections::BTreeMap;

use minescheduling_core::UnitSettings;
use minescheduling_openpit::{
    BlendingConstraint, EdgeMethod, LaneConfig, LaneCutoffSchedule, RestrictedMilp, SlpSettings,
    StockpileSchedule, StockpileSettings, StockpileSpec, bin_edges, optimize_lane_cutoffs,
    schedule_openpit_stockpiles_blending,
};
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;

use crate::convert::{clone_inners, frozen1, opt_vec, read_arcs, read_blocks, wrap};
use crate::inputs::{PyCapacityLimit, PyDestinationRule, PyHorizon};
use crate::openpit::{VariantArg, read_variants};
use crate::{invalid, to_py};

py_class!(PyLaneConfig, "LaneConfig", LaneConfig, {
    getters {
        copy f64 {
            price, selling_cost, milling_cost_per_t, mining_cost_per_t, fixed_cost_per_year,
            recovery, mining_capacity_tpy, milling_capacity_tpy, refining_capacity_py, discount_rate,
        }
    }
    std(serde_validate, direct);
    extra {
        #[new]
        #[pyo3(signature = (*, price, selling_cost, milling_cost_per_t, mining_cost_per_t, fixed_cost_per_year, recovery, mining_capacity_tpy, milling_capacity_tpy, refining_capacity_py, discount_rate))]
        fn new(
            price: f64, selling_cost: f64, milling_cost_per_t: f64, mining_cost_per_t: f64,
            fixed_cost_per_year: f64, recovery: f64, mining_capacity_tpy: f64,
            milling_capacity_tpy: f64, refining_capacity_py: f64, discount_rate: f64,
        ) -> PyResult<Self> {
            let inner = LaneConfig {
                price, selling_cost, milling_cost_per_t, mining_cost_per_t, fixed_cost_per_year,
                recovery, mining_capacity_tpy, milling_capacity_tpy, refining_capacity_py, discount_rate,
            };
            inner.validate().map_err(to_py)?;
            Ok(inner.into())
        }
        fn __repr__(&self) -> String {
            format!(
                "LaneConfig(price={}, mining_capacity_tpy={}, milling_capacity_tpy={}, refining_capacity_py={})",
                self.inner.price, self.inner.mining_capacity_tpy, self.inner.milling_capacity_tpy, self.inner.refining_capacity_py
            )
        }
    }
});

py_class!(PyLaneSchedule, "_LaneCutoffSchedule", LaneCutoffSchedule, {
    getters {
        wrap config (PyLaneConfig);
        copy f64 { npv_dp, npv_lane_fixed_point, npv_lane_one_pass, npv_breakeven, mine_life_years_dp }
        copy usize { lane_iterations }
        copy bool { lane_converged }
    }
    std(inner, or_json);
    extra {
        /// Per-step columns.
        fn columns<'py>(&self, py: Python<'py>) -> PyResult<Vec<(String, Bound<'py, PyArray1<f64>>)>> {
            let s = &self.inner;
            let main = [
                ("remaining_reserve_tonnes", &s.remaining_reserve_tonnes),
                ("step_tonnes", &s.step_tonnes), ("start_year_dp", &s.start_year_dp),
                ("cutoff_dp", &s.cutoff_dp), ("ore_tonnes_dp", &s.ore_tonnes_dp),
                ("recovered_metal_dp", &s.recovered_metal_dp), ("remaining_npv_dp", &s.remaining_npv_dp),
                ("cutoff_lane", &s.cutoff_lane), ("remaining_npv_lane", &s.remaining_npv_lane),
            ];
            let lim = ["gm", "gh", "gk", "gmh", "ghk", "gmk"].into_iter().zip(&s.limiting);
            main.into_iter().chain(lim).map(|(n, col)| Ok((n.to_string(), frozen1(py, col.clone())?))).collect()
        }
    }
});

#[pyfunction]
#[pyo3(signature = (tonnes, grades, config, num_steps))]
fn _optimize_lane_cutoffs(
    py: Python,
    tonnes: PyReadonlyArray2<f64>,
    grades: PyReadonlyArray2<f64>,
    config: PyRef<PyLaneConfig>,
    num_steps: usize,
) -> PyResult<PyLaneSchedule> {
    if tonnes.shape() != grades.shape() {
        return Err(invalid(format!(
            "increment_tonnes has shape {:?} and increment_grades {:?}",
            tonnes.shape(),
            grades.shape()
        )));
    }
    let parcels = tonnes.shape()[1];
    let (t, g, cfg) = (tonnes.as_slice()?, grades.as_slice()?, &config.inner);
    wrap(py.detach(|| optimize_lane_cutoffs(t, g, parcels, cfg, num_steps)))
}

#[pyfunction]
#[pyo3(signature = (grades, tonnes, num_bins, method))]
fn _bin_edges(
    py: Python,
    grades: PyReadonlyArray1<f64>,
    tonnes: PyReadonlyArray1<f64>,
    num_bins: usize,
    method: &str,
) -> PyResult<(Vec<f64>, f64)> {
    let method = EdgeMethod::parse(method).map_err(to_py)?;
    let (g, t) = (grades.as_slice()?, tonnes.as_slice()?);
    py.detach(|| bin_edges(g, t, num_bins, method))
        .map_err(to_py)
}

py_class!(PyStockpileSpec, "StockpileSpec", StockpileSpec, {
    getters {
        clone String { name, binning_attribute }
        copy usize { num_bins }
        clone Option<Vec<f64>> { bin_edges }
        str_ref { edge_method }
        copy Option<f64> { min_grade, max_grade, max_capacity_tonnes }
        copy f64 { holding_cost_per_t, reclaim_cost_per_t }
        clone Vec<String> { reclaim_destinations }
    }
    std(inner, direct);
    extra {
        #[new]
        #[pyo3(signature = (name, binning_attribute, *, num_bins = 4, bin_edges = None, edge_method = "dp", min_grade = None, max_grade = None, max_capacity_tonnes = None, holding_cost_per_t = 0.0, reclaim_destinations = vec!["mill".to_string()], reclaim_cost_per_t = 0.5))]
        fn new(
            name: String, binning_attribute: String, num_bins: usize, bin_edges: Option<Vec<f64>>,
            edge_method: &str, min_grade: Option<f64>, max_grade: Option<f64>,
            max_capacity_tonnes: Option<f64>, holding_cost_per_t: f64,
            reclaim_destinations: Vec<String>, reclaim_cost_per_t: f64,
        ) -> PyResult<Self> {
            let inner = StockpileSpec {
                name, binning_attribute, num_bins, bin_edges,
                edge_method: EdgeMethod::parse(edge_method).map_err(to_py)?,
                min_grade, max_grade, max_capacity_tonnes, holding_cost_per_t, reclaim_destinations, reclaim_cost_per_t,
            };
            inner.validate().map_err(to_py)?;
            Ok(inner.into())
        }
        fn __repr__(&self) -> String {
            format!("StockpileSpec({:?}, binning_attribute={:?}, num_bins={})", self.inner.name, self.inner.binning_attribute, self.inner.num_bins)
        }
    }
});

/// None, one bound for every period, or one bound (or None) per period.
fn bound_list(value: Option<&Bound<PyAny>>) -> PyResult<Vec<Option<f64>>> {
    match value {
        None => Ok(Vec::new()),
        Some(v) if v.is_none() => Ok(Vec::new()),
        Some(v) => v.extract::<f64>().map(|x| vec![Some(x)]).or_else(|_| {
            v.extract::<Vec<Option<f64>>>().map_err(|_| {
                invalid("a grade bound must be a float, None, or a sequence of floats or None")
            })
        }),
    }
}

py_class!(PyBlendingConstraint, "BlendingConstraint", BlendingConstraint, {
    getters {
        clone String { destination, attribute }
        clone Vec<Option<f64>> { min_grade, max_grade }
        copy Option<f64> { soft_penalty_per_unit }
    }
    std(inner, direct);
    extra {
        #[new]
        #[pyo3(signature = (destination, attribute, *, min_grade = None, max_grade = None, soft_penalty_per_unit = None))]
        fn new(
            destination: String, attribute: String, min_grade: Option<&Bound<PyAny>>,
            max_grade: Option<&Bound<PyAny>>, soft_penalty_per_unit: Option<f64>,
        ) -> PyResult<Self> {
            let inner = BlendingConstraint {
                destination, attribute,
                min_grade: bound_list(min_grade)?, max_grade: bound_list(max_grade)?,
                soft_penalty_per_unit,
            };
            inner.validate().map_err(to_py)?;
            Ok(inner.into())
        }
        fn __repr__(&self) -> String {
            format!("BlendingConstraint({:?}, {:?}, soft={})", self.inner.destination, self.inner.attribute, self.inner.soft_penalty_per_unit.is_some())
        }
    }
});

py_class!(PyStockpileSchedule, "_StockpileSchedule", StockpileSchedule, {
    getters {
        call usize { num_blocks, num_periods }
        wrap horizon (PyHorizon);
        custom destination_names (|s| s.destinations.iter().map(|d| d.name.clone()).collect()) -> Vec<String>;
        wrap_vec destinations (PyDestinationRule);
        custom destination_kinds (|s| s.destinations.iter().map(|d| d.kind.as_str()).collect()) -> Vec<&'static str>;
        custom stockpile_names (|s| s.stockpiles.iter().map(|p| p.name.clone()).collect()) -> Vec<String>;
        call Vec<String> { sink_names }
        custom attribute_names (|s| s.attributes.keys().cloned().collect()) -> Vec<String>;
        arr1 f64 { tonnes, cash_flow }
        arr1 i32 { period }
        arr_nd routing_fractions (|s| s.routing.clone(), [s.num_blocks(), s.sink_names().len()]) -> f64;
        arr_nd bin_of (|s| s.bin_of.clone(), [s.stockpiles.len(), s.num_blocks()]) -> i32;
        arr_vec1 f64 { bin_edges }
        arr_nd bin_lower (|s| s.bin_lower.clone(), [s.stockpiles.len(), s.max_bins, s.attributes.len()]) -> f64;
        arr_nd bin_upper (|s| s.bin_upper.clone(), [s.stockpiles.len(), s.max_bins, s.attributes.len()]) -> f64;
        arr_nd bin_inflow_tonnes (|s| s.bin_inflow_tonnes.clone(), [s.stockpiles.len(), s.max_bins, s.num_periods()]) -> f64;
        arr_nd bin_reclaim_tonnes (|s| s.bin_reclaim_tonnes.clone(), [s.stockpiles.len(), s.max_bins, s.destinations.len(), s.num_periods()]) -> f64;
        arr_nd bin_closing_tonnes (|s| s.bin_closing_tonnes.clone(), [s.stockpiles.len(), s.max_bins, s.num_periods()]) -> f64;
        arr_nd mixed_grade (|s| s.mixed_grade.clone(), [s.stockpiles.len(), s.max_bins, s.num_periods(), s.attributes.len()]) -> f64;
        copy f64 { v_bin, v_true_of_binned_plan, delta_v_bound, v_mix_upper_bound, lp_upper_bound }
        copy Option<f64> { v_mix, toposort_threshold }
        clone String { method }
        copy Option<usize> { toposort_variant }
        clone Option<String> { milp_status }
        copy usize { slp_iterations, slp_accepted }
    }
    attr(attributes, "attribute");
    verify(verify_balance);
    std(inner, or_json);
});

#[pyfunction]
#[pyo3(signature = (coords, tonnes, attributes, arcs, horizon, destinations, stockpiles, capacities, blending, period, alpha_points, run_mixing_pass, slp_max_iters, slp_initial_trust_radius, slp_rel_tol, max_memory_bytes, seed, toposort_variants, restricted_milp=None, milp_node_limit=None))]
fn _schedule_openpit_stockpiles_blending(
    py: Python,
    coords: PyReadonlyArray2<f64>,
    tonnes: PyReadonlyArray1<f64>,
    attributes: BTreeMap<String, PyReadonlyArray1<f64>>,
    arcs: PyReadonlyArray2<i64>,
    horizon: PyRef<PyHorizon>,
    destinations: Vec<PyRef<PyDestinationRule>>,
    stockpiles: Vec<PyRef<PyStockpileSpec>>,
    capacities: Vec<PyRef<PyCapacityLimit>>,
    blending: Vec<PyRef<PyBlendingConstraint>>,
    period: Option<PyReadonlyArray1<i32>>,
    alpha_points: Vec<f64>,
    run_mixing_pass: bool,
    slp_max_iters: usize,
    slp_initial_trust_radius: f64,
    slp_rel_tol: f64,
    max_memory_bytes: Option<u64>,
    seed: u64,
    toposort_variants: Vec<VariantArg>,
    restricted_milp: Option<&str>,
    milp_node_limit: Option<u64>,
) -> PyResult<PyStockpileSchedule> {
    let blocks = read_blocks(&coords, &tonnes, &attributes)?;
    let arcs = read_arcs(&arcs, "precedence_arcs", Some(blocks.tonnes.len()))?;
    let (horizon, dests, specs, caps, blends) = (
        horizon.inner.clone(),
        clone_inners(&destinations),
        clone_inners(&stockpiles),
        clone_inners(&capacities),
        clone_inners(&blending),
    );
    let settings = StockpileSettings {
        period: opt_vec(period.as_ref())?,
        alpha_points,
        run_mixing_pass,
        slp: SlpSettings {
            max_iters: slp_max_iters,
            initial_trust_radius: slp_initial_trust_radius,
            rel_tol: slp_rel_tol,
        },
        engine: UnitSettings {
            max_memory_bytes,
            seed,
            toposort_variants: read_variants(toposort_variants)?,
            ..UnitSettings::default()
        },
        restricted_milp: restricted_milp
            .map(RestrictedMilp::parse)
            .transpose()
            .map_err(to_py)?,
        milp_node_limit,
    };
    wrap(py.detach(|| {
        schedule_openpit_stockpiles_blending(
            blocks, arcs, &horizon, &dests, &specs, &caps, &blends, &settings,
        )
    }))
}

register_module!(
    classes: [PyLaneConfig, PyLaneSchedule, PyStockpileSpec, PyBlendingConstraint, PyStockpileSchedule],
    fns: [_optimize_lane_cutoffs, _bin_edges, _schedule_openpit_stockpiles_blending]
);
