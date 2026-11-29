"""Exceptions raised by minescheduling. Each one also subclasses the matching builtin."""


class MineschedulingError(Exception):
    """Root of every minescheduling error."""


class InvalidInput(MineschedulingError, ValueError):
    """An argument, array, or protocol dict that minescheduling cannot use.

    Precedence arcs that form a cycle, and work that needs more memory than the budget
    allows, raise this error too; the message names the cycle's blocks or the budget.
    """


class MissingColumn(InvalidInput):
    """A destination or capacity names an attribute that the inputs do not carry."""


class InfeasibleSchedule(MineschedulingError, RuntimeError):
    """No schedule meets the hard capacity limits.

    Attributes
    ----------
    period : int or None
        Zero-based period of the worst violation (the parent period for a short-term
        capacity shortfall).
    row : str or None
        Name of the violated capacity row, or the resource in short supply.
    violation : float or None
        Amount by which the row is violated, in the row's units.
    required, available : float or None
        For a short-term capacity shortfall found before solving: what the parent period's
        units need of the resource and what its buckets offer.
    """

    period: int | None = None
    row: str | None = None
    violation: float | None = None
    required: float | None = None
    available: float | None = None


class SolverError(MineschedulingError, RuntimeError):
    """A solver that stopped without a usable answer, or a failed balance check."""
