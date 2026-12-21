use mineplanning_core::MineplanningError;

/// Fallible operations in `minescheduling` return this error.
#[derive(Debug, thiserror::Error)]
pub enum SchedulingError {
    #[error("invalid input: {0}")]
    InvalidInput(String),

    #[error("missing column: {0}")]
    MissingColumn(String),

    /// A hard row that no schedule found by rounding and repair satisfies.
    #[error("infeasible schedule: {row} in period {period} is violated by {violation}")]
    InfeasibleSchedule {
        period: usize,
        row: String,
        violation: f64,
    },

    /// A strict parent period needs more of a resource than its calendar buckets offer.
    #[error(
        "infeasible schedule: resource {resource:?} must handle {required} in parent period \
         {period}, but the calendar offers {available}"
    )]
    CapacityShortfall {
        period: usize,
        resource: String,
        required: f64,
        available: f64,
    },

    #[error("solver error: {0}")]
    SolverError(String),
}

pub type Result<T> = std::result::Result<T, SchedulingError>;

impl From<MineplanningError> for SchedulingError {
    fn from(err: MineplanningError) -> Self {
        match err {
            MineplanningError::InvalidInput(message) => Self::InvalidInput(message),
            MineplanningError::PrecedenceCycle { count, cycle } => Self::InvalidInput(format!(
                "precedence arcs form a cycle through {count} nodes: {cycle:?}"
            )),
            MineplanningError::MemoryLimitExceeded { .. } => Self::InvalidInput(err.to_string()),
            MineplanningError::SolverError { .. } => Self::SolverError(err.to_string()),
        }
    }
}

pub fn invalid(message: impl Into<String>) -> SchedulingError {
    SchedulingError::InvalidInput(message.into())
}

pub fn check_finite(val: f64, what: &str) -> Result<()> {
    val.is_finite()
        .then_some(())
        .ok_or_else(|| invalid(format!("{what} must be finite; got {val}")))
}

pub fn check_nonneg(val: f64, what: &str) -> Result<()> {
    (val.is_finite() && val >= 0.0)
        .then_some(())
        .ok_or_else(|| invalid(format!("{what} must be finite and >= 0; got {val}")))
}

pub fn check_pos(val: f64, what: &str) -> Result<()> {
    (val.is_finite() && val > 0.0)
        .then_some(())
        .ok_or_else(|| invalid(format!("{what} must be finite and > 0; got {val}")))
}

pub fn check_len(actual: usize, expected: usize, what: &str) -> Result<()> {
    (actual == expected)
        .then_some(())
        .ok_or_else(|| invalid(format!("{what} has {actual} entries; expected {expected}")))
}

pub fn check_all_finite(vals: &[f64], what: &str) -> Result<()> {
    if let Some((i, &v)) = vals.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(invalid(format!("{what}[{i}] is not finite; got {v}")));
    }
    Ok(())
}

pub fn check_all_nonneg(vals: &[f64], what: &str) -> Result<()> {
    if let Some((i, &v)) = vals
        .iter()
        .enumerate()
        .find(|(_, v)| !(v.is_finite() && **v >= 0.0))
    {
        return Err(invalid(format!(
            "{what}[{i}] must be finite and >= 0; got {v}"
        )));
    }
    Ok(())
}

/// Implements `to_json(&self) -> Result<String>` and `from_json(&str) -> Result<Self>`
/// with an optional post-deserialize validation function.
#[macro_export]
macro_rules! impl_json {
    ($ty:ty, $label:expr $(, $check:expr)?) => {
        impl $ty {
            pub fn to_json(&self) -> $crate::Result<String> {
                serde_json::to_string(self).map_err(|e| {
                    $crate::error::invalid(format!(concat!($label, " to_json: {}"), e))
                })
            }

            pub fn from_json(text: &str) -> $crate::Result<Self> {
                let out: Self = serde_json::from_str(text).map_err(|e| {
                    $crate::error::invalid(format!(concat!($label, " from_json: {}"), e))
                })?;
                $({
                    let check: fn(&Self) -> $crate::Result<()> = $check;
                    check(&out)?;
                })?
                Ok(out)
            }
        }
    };
}
