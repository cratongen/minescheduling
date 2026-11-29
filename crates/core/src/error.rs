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

pub(crate) fn invalid(message: impl Into<String>) -> SchedulingError {
    SchedulingError::InvalidInput(message.into())
}
