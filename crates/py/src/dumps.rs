//! Waste dump placement bindings.

use minescheduling_openpit::{
    DumpInputs, DumpObjective, DumpSchedule, DumpSettings, schedule_waste_dumps,
};
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::prelude::*;

use crate::{frozen, invalid, to_py};

#[pyclass(module = "minescheduling", name = "_DumpSchedule", frozen)]
pub struct PyDumpSchedule {
    inner: DumpSchedule,
}

#[pymethods]
impl PyDumpSchedule {
    #[getter]
    fn num_sources(&self) -> usize {
        self.inner.inputs.num_sources
    }

    #[getter]
    fn num_dumps(&self) -> usize {
        self.inner.inputs.num_dumps
    }

    #[getter]
    fn num_periods(&self) -> usize {
        self.inner.inputs.num_periods
    }

    #[getter]
    fn objective(&self) -> &'static str {
        self.inner.objective.as_str()
    }

    #[getter]
    fn objective_value(&self) -> f64 {
        self.inner.objective_value
    }

    #[getter]
    fn bound(&self) -> f64 {
        self.inner.bound
    }

    #[getter]
    fn status(&self) -> &'static str {
        self.inner.status.as_str()
    }

    #[getter]
    fn nodes(&self) -> u64 {
        self.inner.nodes
    }

    #[getter]
    fn flow<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.flow.clone())
    }

    #[getter]
    fn rehandle<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.rehandle.clone())
    }

    #[getter]
    fn placed<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.placed())
    }

    #[getter]
    fn rehandled<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.rehandled())
    }

    #[getter]
    fn content<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.content())
    }

    #[getter]
    fn open_period<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i64>>> {
        frozen(py, self.inner.open_period.clone())
    }

    #[getter]
    fn work<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        frozen(py, self.inner.work.clone())
    }

    #[getter]
    fn total_work(&self) -> f64 {
        self.inner.total_work()
    }

    #[getter]
    fn total_deviation(&self) -> f64 {
        self.inner.total_deviation()
    }

    #[getter]
    fn productivity(&self) -> f64 {
        self.inner.productivity()
    }

    fn verify(&self) -> PyResult<f64> {
        self.inner.verify().map_err(to_py)
    }

    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(to_py)
    }

    #[staticmethod]
    fn from_json(data: &str) -> PyResult<Self> {
        DumpSchedule::from_json(data)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    fn __eq__(&self, other: &Bound<PyAny>) -> bool {
        // JSON keeps NaN distances equal to themselves, which derived equality would not.
        other.cast::<Self>().is_ok_and(
            |o| matches!((o.get().inner.to_json(), self.inner.to_json()), (Ok(a), Ok(b)) if a == b),
        )
    }
}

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
    let mut arcs = Vec::with_capacity(lifts.as_array().nrows());
    for row in lifts.as_array().rows() {
        match (u32::try_from(row[0]), u32::try_from(row[1])) {
            (Ok(l), Ok(u)) => arcs.push((l, u)),
            _ => {
                return Err(invalid(format!(
                    "lift arc ({}, {}) has a negative index",
                    row[0], row[1]
                )));
            }
        }
    }
    let inputs = DumpInputs {
        num_sources: ns,
        num_dumps: capacity.as_array().len(),
        num_periods: nt,
        volume: volume.as_array().iter().copied().collect(),
        capacity: capacity.as_array().to_vec(),
        distance: distance.as_array().iter().copied().collect(),
        lifts: arcs,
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
    let inner = py
        .detach(|| schedule_waste_dumps(inputs, objective, &settings))
        .map_err(to_py)?;
    Ok(PyDumpSchedule { inner })
}

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<PyDumpSchedule>()?;
    m.add_function(wrap_pyfunction!(_schedule_waste_dumps, m)?)?;
    Ok(())
}
