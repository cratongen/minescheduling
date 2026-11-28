//! Working-memory budgets. There is no fixed cap: the default budget is 70% of the RAM
//! the operating system reports as available, and callers can override it.

use mineplanning_core::MemoryBudget;

use crate::error::{Result, invalid};

/// The active budget in bytes: `override_bytes`, or 70% of available RAM.
pub fn available_budget_bytes(override_bytes: Option<u64>) -> u64 {
    MemoryBudget::resolve(override_bytes).bytes()
}

/// `InvalidInput` before allocating when `required` bytes exceed the budget.
pub fn ensure_budget(required: u64, override_bytes: Option<u64>, what: &str) -> Result<()> {
    let budget = available_budget_bytes(override_bytes);
    if required > budget {
        return Err(invalid(format!(
            "{what} needs about {required} bytes but the memory budget is {budget} bytes; \
             raise max_memory_bytes or schedule fewer blocks or periods"
        )));
    }
    Ok(())
}
