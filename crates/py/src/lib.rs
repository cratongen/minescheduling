use minescheduling_core::SchedulingError;
use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::types::PyType;

mod dumps;
mod inputs;
mod openpit;
mod reblock;
mod report;
mod shortterm;
mod stochastic;
mod stockpile;
mod strategic;
mod transition;
mod underground;

/// `minescheduling.errors.<kind>` raised with `message`.
pub(crate) fn raise(kind: &str, message: String) -> PyErr {
    Python::attach(|py| {
        match py
            .import("minescheduling.errors")
            .and_then(|m| m.getattr(kind))
            .and_then(|c| Ok(c.cast_into::<PyType>()?))
        {
            Ok(class) => PyErr::from_type(class, message),
            Err(e) => e,
        }
    })
}

pub(crate) fn invalid(message: impl ToString) -> PyErr {
    raise("InvalidInput", message.to_string())
}

pub(crate) fn to_py(err: SchedulingError) -> PyErr {
    let message = err.to_string();
    match err {
        SchedulingError::InvalidInput(_) => raise("InvalidInput", message),
        SchedulingError::MissingColumn(_) => raise("MissingColumn", message),
        SchedulingError::SolverError(_) => raise("SolverError", message),
        SchedulingError::CapacityShortfall {
            period,
            resource,
            required,
            available,
        } => Python::attach(|py| {
            let build = || -> PyResult<PyErr> {
                let class = py
                    .import("minescheduling.errors")?
                    .getattr("InfeasibleSchedule")?;
                let exc = class.call1((message,))?;
                exc.setattr("period", period)?;
                exc.setattr("row", resource)?;
                exc.setattr("violation", required - available)?;
                exc.setattr("required", required)?;
                exc.setattr("available", available)?;
                Ok(PyErr::from_value(exc))
            };
            build().unwrap_or_else(|e| e)
        }),
        SchedulingError::InfeasibleSchedule {
            period,
            row,
            violation,
        } => Python::attach(|py| {
            let build = || -> PyResult<PyErr> {
                let class = py
                    .import("minescheduling.errors")?
                    .getattr("InfeasibleSchedule")?;
                let exc = class.call1((message,))?;
                exc.setattr("period", period)?;
                exc.setattr("row", row)?;
                exc.setattr("violation", violation)?;
                Ok(PyErr::from_value(exc))
            };
            build().unwrap_or_else(|e| e)
        }),
    }
}

/// A new read-only 1D array.
pub(crate) fn frozen<'py, T: numpy::Element>(
    py: Python<'py>,
    values: Vec<T>,
) -> PyResult<Bound<'py, PyArray1<T>>> {
    let array = PyArray1::from_vec(py, values);
    array.getattr("flags")?.setattr("writeable", false)?;
    Ok(array)
}

#[pymodule]
fn _minescheduling(m: &Bound<PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    inputs::register(m)?;
    openpit::register(m)?;
    dumps::register(m)?;
    reblock::register(m)?;
    stockpile::register(m)?;
    underground::register(m)?;
    strategic::register(m)?;
    stochastic::register(m)?;
    transition::register(m)?;
    shortterm::register(m)?;
    report::register(m)?;
    Ok(())
}
