use minescheduling_core::SchedulingError;
use pyo3::prelude::*;
use pyo3::types::PyType;

#[macro_use]
mod macros;
mod convert;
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
        py.import("minescheduling.errors")
            .and_then(|m| m.getattr(kind))
            .and_then(|c| Ok(c.cast_into::<PyType>()?))
            .map_or_else(|e| e, |class| PyErr::from_type(class, message))
    })
}

pub(crate) fn invalid(message: impl ToString) -> PyErr {
    raise("InvalidInput", message.to_string())
}

fn infeasible(
    message: String,
    period: usize,
    row: String,
    violation: f64,
    extra: Option<(f64, f64)>,
) -> PyErr {
    Python::attach(|py| {
        (|| -> PyResult<PyErr> {
            let exc = py
                .import("minescheduling.errors")?
                .getattr("InfeasibleSchedule")?
                .call1((message,))?;
            exc.setattr("period", period)?;
            exc.setattr("row", row)?;
            exc.setattr("violation", violation)?;
            if let Some((required, available)) = extra {
                exc.setattr("required", required)?;
                exc.setattr("available", available)?;
            }
            Ok(PyErr::from_value(exc))
        })()
        .unwrap_or_else(|e| e)
    })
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
        } => infeasible(
            message,
            period,
            resource,
            required - available,
            Some((required, available)),
        ),
        SchedulingError::InfeasibleSchedule {
            period,
            row,
            violation,
        } => infeasible(message, period, row, violation, None),
    }
}

#[pymodule]
fn _minescheduling(m: &Bound<PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    for reg in [
        inputs::register,
        openpit::register,
        dumps::register,
        reblock::register,
        stockpile::register,
        underground::register,
        strategic::register,
        stochastic::register,
        transition::register,
        shortterm::register,
        report::register,
    ] {
        reg(m)?;
    }
    Ok(())
}
