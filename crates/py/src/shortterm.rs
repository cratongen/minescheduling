//! Short-term scheduling entry point, calendar, limits, targets, and result.

use std::collections::BTreeMap;

use minescheduling_shortterm::{
    AvailabilityCalendar, EquipmentRateLimit, ParentPeriodTarget, ShortTermInput,
    ShortTermSchedule, ShortTermSettings, schedule_shortterm,
};
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

use crate::convert::{
    clone_inners, frozen1, read_arcs, read_blocks, read_ints_slice, read_opt_ints, wrap,
};
use crate::inputs::PyDestinationRule;
use crate::stockpile::PyBlendingConstraint;

py_class!(PyAvailabilityCalendar, "AvailabilityCalendar", AvailabilityCalendar, {
    getters {
        call usize { num_buckets }
        clone bucket_labels (labels) -> Vec<String>;
        arr1 f64 { bucket_hours, discount_factors }
        arr1_call f64 { bucket_years }
        arr1_map parent_period_index (|s| s.parent_period.iter().map(|&p| p as i32).collect()) -> i32;
        copy f64 { discount_rate_annual }
        clone resource_availability (availability) -> BTreeMap<String, Vec<f64>>;
    }
    std(inner, direct);
    extra {
        #[new]
        #[pyo3(signature = (bucket_labels, bucket_hours, parent_period_index, *, resource_availability = None, discount_rate_annual = 0.0))]
        fn new(
            bucket_labels: Vec<String>, bucket_hours: Vec<f64>, parent_period_index: Vec<i64>,
            resource_availability: Option<BTreeMap<String, Vec<f64>>>, discount_rate_annual: f64,
        ) -> PyResult<Self> {
            let parents = read_ints_slice(&parent_period_index, "parent_period_index")?;
            wrap(AvailabilityCalendar::new(
                bucket_labels, bucket_hours, parents, resource_availability.unwrap_or_default(), discount_rate_annual,
            ))
        }
        /// First and last bucket of a parent period, or None.
        fn window(&self, parent_period: usize) -> Option<(usize, usize)> { self.inner.window(parent_period) }
        fn __repr__(&self) -> String {
            format!("AvailabilityCalendar({} buckets, resources={:?})", self.inner.num_buckets(), self.inner.availability.keys().collect::<Vec<_>>())
        }
    }
});

py_class!(PyEquipmentRateLimit, "EquipmentRateLimit", EquipmentRateLimit, {
    getters {
        clone String { resource_name }
        custom target (|s| s.target.as_string()) -> String;
        copy f64 { nominal_rate_per_hour }
        copy u32 { max_units_active }
    }
    std(inner, direct);
    extra {
        #[new]
        #[pyo3(signature = (resource_name, target, nominal_rate_per_hour, *, max_units_active = 1))]
        fn new(resource_name: String, target: &str, nominal_rate_per_hour: f64, max_units_active: u32) -> PyResult<Self> {
            wrap(EquipmentRateLimit::new(resource_name, target, nominal_rate_per_hour, max_units_active))
        }
        /// Capacity in every bucket of `calendar`: hours times availability times units times rate.
        fn capacity<'py>(&self, py: Python<'py>, calendar: PyRef<PyAvailabilityCalendar>) -> PyResult<Bound<'py, PyArray1<f64>>> {
            frozen1(py, self.inner.capacity(&calendar.inner))
        }
        fn __repr__(&self) -> String {
            format!(
                "EquipmentRateLimit({:?}, {:?}, nominal_rate_per_hour={}, max_units_active={})",
                self.inner.resource_name, self.inner.target.as_string(), self.inner.nominal_rate_per_hour, self.inner.max_units_active
            )
        }
    }
});

py_class!(PyParentPeriodTarget, "ParentPeriodTarget", ParentPeriodTarget, {
    getters {
        copy usize { parent_period }
        arr1 bool { unit_mask }
        clone BTreeMap<String, f64> { target_ore_tonnes, target_metal }
        copy bool { strict_reconciliation }
    }
    std(inner, direct);
    extra {
        #[new]
        #[pyo3(signature = (parent_period, unit_mask, *, target_ore_tonnes = None, target_metal = None, strict_reconciliation = true))]
        fn new(
            parent_period: usize, unit_mask: PyReadonlyArray1<bool>,
            target_ore_tonnes: Option<BTreeMap<String, f64>>, target_metal: Option<BTreeMap<String, f64>>,
            strict_reconciliation: bool,
        ) -> PyResult<Self> {
            let mask = match unit_mask.as_slice() {
                Ok(s) => s.to_vec(),
                Err(_) => unit_mask.as_array().iter().copied().collect(),
            };
            wrap(ParentPeriodTarget::new(
                parent_period, mask,
                target_ore_tonnes.unwrap_or_default(), target_metal.unwrap_or_default(), strict_reconciliation,
            ))
        }
        fn __repr__(&self) -> String {
            format!(
                "ParentPeriodTarget({}, {} units, strict_reconciliation={})",
                self.inner.parent_period, self.inner.unit_mask.iter().filter(|&&m| m).count(), self.inner.strict_reconciliation
            )
        }
    }
});

py_class!(PyShortTermSchedule, "_ShortTermSchedule", ShortTermSchedule, {
    getters {
        call usize { num_units, num_buckets }
        wrap calendar (PyAvailabilityCalendar, input.calendar);
        coords coords (input.coords);
        arr1 tonnes (input.tonnes) -> f64;
        custom attribute_names (|s| s.input.attributes.keys().cloned().collect()) -> Vec<String>;
        wrap_vec destinations (PyDestinationRule, input.destinations);
        custom destination_names (|s| s.input.destinations.iter().map(|d| d.name.clone()).collect()) -> Vec<String>;
        wrap_vec targets (PyParentPeriodTarget, input.targets);
        wrap_vec equipment_limits (PyEquipmentRateLimit, input.limits);
        pairs precedence_arcs (input.arcs) -> i64;
        arr1_map arc_lag_buckets (|s| (0..s.input.arcs.len()).map(|a| s.input.arc_lags.get(a).copied().unwrap_or(0) as i64).collect()) -> i64;
        arr1 i32 { bucket }
        arr_nd extraction_fractions (|s| s.extraction.clone(), [s.num_units(), s.num_buckets()]) -> f64;
        arr_nd routing_fractions (|s| s.routing.clone(), [s.num_units(), s.num_destinations(), s.num_buckets()]) -> f64;
        arr_nd value (|s| s.value.clone(), [s.num_units(), s.num_destinations()]) -> f64;
        arr_nd limit_usage (|s| s.limit_usage.clone(), [s.input.limits.len(), s.num_buckets()]) -> f64;
        arr_nd limit_capacity (|s| s.limit_capacity.clone(), [s.input.limits.len(), s.num_buckets()]) -> f64;
        arr1_call f64 { mined_tonnes }
        arr_nd destination_tonnes (|s| s.destination_tonnes(), [s.num_destinations(), s.num_buckets()]) -> f64;
        arr1 f64 { cash_flow, penalty }
        clone parent_reconciliation_error (reconciliation) -> BTreeMap<String, f64>;
        copy f64 { objective, lp_upper_bound, gap_abs, gap_rel }
        clone String { method }
        clone Option<String> { mip_status }
        copy allow_partial_polygons (settings.allow_partial) -> bool;
        copy seed (settings.seed) -> u64;
    }
    attr(input.attributes, "attribute");
    verify(verify);
    std(inner, or_json);
});

#[pyfunction]
#[pyo3(signature = (coords, tonnes, attributes, arcs, arc_lags, calendar, destinations, limits, blending, targets, allow_partial, node_limit, max_memory_bytes, seed))]
fn _schedule_shortterm(
    py: Python,
    coords: PyReadonlyArray2<f64>,
    tonnes: PyReadonlyArray1<f64>,
    attributes: BTreeMap<String, PyReadonlyArray1<f64>>,
    arcs: PyReadonlyArray2<i64>,
    arc_lags: Option<PyReadonlyArray1<i64>>,
    calendar: PyRef<PyAvailabilityCalendar>,
    destinations: Vec<PyRef<PyDestinationRule>>,
    limits: Vec<PyRef<PyEquipmentRateLimit>>,
    blending: Vec<PyRef<PyBlendingConstraint>>,
    targets: Vec<PyRef<PyParentPeriodTarget>>,
    allow_partial: bool,
    node_limit: Option<u64>,
    max_memory_bytes: Option<u64>,
    seed: u64,
) -> PyResult<PyShortTermSchedule> {
    let blocks = read_blocks(&coords, &tonnes, &attributes)?;
    let arcs = read_arcs(&arcs, "precedence_arcs", Some(blocks.tonnes.len()))?;
    let input = ShortTermInput {
        coords: blocks.coords,
        tonnes: blocks.tonnes,
        attributes: blocks.attributes,
        arcs,
        arc_lags: read_opt_ints(arc_lags.as_ref(), "arc_lag_buckets")?.unwrap_or_default(),
        calendar: calendar.inner.clone(),
        destinations: clone_inners(&destinations),
        limits: clone_inners(&limits),
        blending: clone_inners(&blending),
        targets: clone_inners(&targets),
    };
    let settings = ShortTermSettings {
        allow_partial,
        node_limit,
        max_memory_bytes,
        seed,
    };
    wrap(py.detach(|| schedule_shortterm(input, &settings)))
}

register_module!(
    classes: [PyAvailabilityCalendar, PyEquipmentRateLimit, PyParentPeriodTarget, PyShortTermSchedule],
    fns: [_schedule_shortterm]
);
