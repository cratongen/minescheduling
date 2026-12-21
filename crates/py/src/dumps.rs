//! Waste dump placement bindings.

use minescheduling_openpit::{
    DumpInputs, DumpObjective, DumpSchedule, DumpSettings, schedule_waste_dumps,
};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::prelude::*;

use crate::convert::{read_arcs, wrap};
use crate::invalid;

py_class!(PyDumpSchedule, "_DumpSchedule", DumpSchedule, {
    getters {
        copy num_sources (inputs.num_sources) -> usize;
        copy num_dumps (inputs.num_dumps) -> usize;
        copy num_periods (inputs.num_periods) -> usize;
        str_ref { objective, status }
        copy f64 { objective_value, bound }
        copy u64 { nodes }
        arr1 f64 { flow, rehandle, work }
        arr1_call f64 { placed, rehandled, content }
        arr1 i64 { open_period }
        call f64 { total_work, total_deviation, productivity }
    }
    verify(verify);
    std(inner, json);
});

#[pyfunction]
#[pyo3(signature = (volume, capacity, distance, lifts, full_by, stockpile, rehandle_distance, objective, balance_weight, node_limit, max_memory_bytes, seed))]
fn _schedule_waste_dumps(
    py: Python,
    volume: PyReadonlyArray2<f64>,
    capacity: PyReadonlyArray1<f64>,
    distance: PyReadonlyArray3<f64>,
    lifts: PyReadonlyArray2<i64>,
    full_by: PyReadonlyArray1<i64>,
    stockpile: PyReadonlyArray1<bool>,
    rehandle_distance: Option<PyReadonlyArray3<f64>>,
    objective: &str,
    balance_weight: f64,
    node_limit: u64,
    max_memory_bytes: Option<u64>,
    seed: u64,
) -> PyResult<PyDumpSchedule> {
    let objective = match objective {
        "work" => DumpObjective::Work,
        "balance" => DumpObjective::Balance,
        "weighted" => DumpObjective::Weighted { balance_weight },
        "productivity" => DumpObjective::Productivity,
        other => {
            return Err(invalid(format!(
                "objective must be 'work', 'balance', 'weighted', or 'productivity'; got {other:?}"
            )));
        }
    };
    let (ns, nt) = volume.as_array().dim();
    let inputs = DumpInputs {
        num_sources: ns,
        num_dumps: capacity.as_array().len(),
        num_periods: nt,
        volume: volume.as_array().iter().copied().collect(),
        capacity: capacity.as_array().to_vec(),
        distance: distance.as_array().iter().copied().collect(),
        lifts: read_arcs(&lifts, "lift", None)?,
        full_by: full_by.as_array().to_vec(),
        stockpile: stockpile.as_array().to_vec(),
        rehandle_distance: rehandle_distance
            .map(|r| r.as_array().iter().copied().collect())
            .unwrap_or_default(),
    };
    let settings = DumpSettings {
        node_limit,
        max_memory_bytes,
        seed,
    };
    wrap(py.detach(|| schedule_waste_dumps(inputs, objective, &settings)))
}

register_module!(classes: [PyDumpSchedule], fns: [_schedule_waste_dumps]);
