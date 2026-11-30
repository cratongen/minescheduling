# Core

`ms.Horizon` holds the period lengths and the end-of-period discount factors
`(1 + d) ** -tau_t`, with `tau_t` the cumulative years at the end of period `t`.
`ms.DestinationRule` values a block at one destination (mill, leach, stockpile or waste), and
`ms.CapacityLimit` bounds one quantity in each period. Every scheduler in the package takes
these three.

`ms.Table` is the protocol kind `table` that the result types and reports build on: columns by
name, `__arrow_c_stream__`, and `to_pandas`, `to_polars` and `to_pyarrow`.

Every error derives from `ms.MineschedulingError`. `ms.InvalidInput` is also a `ValueError`
and `ms.MissingColumn` an `InvalidInput`; `ms.InfeasibleSchedule` and `ms.SolverError` are
also `RuntimeError`. `ms.__version__` is the package version, a string.

::: minescheduling.Horizon

::: minescheduling.DestinationRule

::: minescheduling.CapacityLimit

::: minescheduling.Table

::: minescheduling.MineschedulingError

::: minescheduling.InvalidInput

::: minescheduling.MissingColumn

::: minescheduling.InfeasibleSchedule

::: minescheduling.SolverError

::: minescheduling.__version__
