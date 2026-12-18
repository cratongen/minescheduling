"""Scheduling units reblocked from SMUs that keep the SMU detail, deterministic and stochastic."""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from minescheduling import _minescheduling as _ext
from minescheduling._containers import OpenPitScheduleResult
from minescheduling._openpit import _check_inputs, _optional_count
from minescheduling._protocol import floats, needed_attributes, read_blocks
from minescheduling._stochastic import StochasticScheduleResult
from minescheduling.errors import InvalidInput


class ReblockedUnits:
    """Scheduling units summed from the SMUs of a pit.

    :func:`reblock_smus` returns it. N SMUs, U units, D destinations. A unit is one cell of the
    unit lattice, ``factor`` SMUs along each axis, and holds the SMUs of the pit inside that
    cell, so a unit the pit shell or the topography cuts keeps part of the tonnes of a full
    one. Units are numbered in ascending order of their lattice cell
    ``ix + nx * (iy + ny * iz)``.
    """

    __slots__ = ("_inner",)

    def __init__(self, inner: _ext._ReblockedUnits) -> None:
        if not isinstance(inner, _ext._ReblockedUnits):
            raise InvalidInput("ReblockedUnits wraps the units from reblock_smus")
        self._inner = inner

    @property
    def num_smus(self) -> int:
        return self._inner.num_smus

    @property
    def num_units(self) -> int:
        return self._inner.num_units

    @property
    def factor(self) -> tuple[int, int, int]:
        """SMUs per unit along x, y, and z."""
        return self._inner.factor

    @property
    def origin(self) -> tuple[float, float, float]:
        """Minimum corner of cell (0, 0, 0) of both lattices."""
        return self._inner.origin

    @property
    def smu_size(self) -> tuple[float, float, float]:
        return self._inner.smu_size

    @property
    def smu_count(self) -> tuple[int, int, int]:
        return self._inner.smu_count

    @property
    def unit_size(self) -> tuple[float, float, float]:
        return self._inner.unit_size

    @property
    def unit_count(self) -> tuple[int, int, int]:
        """Cells of the unit lattice along x, y, and z."""
        return self._inner.unit_count

    @property
    def destination_names(self) -> list[str]:
        return self._inner.destination_names

    @property
    def attribute_names(self) -> list[str]:
        return self._inner.attribute_names

    @property
    def unit_cell(self) -> np.ndarray:
        """Cell of each unit on the unit lattice, shape (U,), ascending."""
        return self._inner.unit_cell

    @property
    def unit_centres(self) -> np.ndarray:
        """Centre of the lattice cell of each unit, shape (U, 3)."""
        return self._inner.unit_centres

    @property
    def smu_cell(self) -> np.ndarray:
        """Cell of each SMU on the SMU lattice, shape (N,). It names the block model row."""
        return self._inner.smu_cell

    @property
    def smu_unit(self) -> np.ndarray:
        """Unit of each SMU, shape (N,)."""
        return self._inner.smu_unit

    @property
    def smu_destination(self) -> np.ndarray:
        """Destination index of each SMU on the deterministic attributes, shape (N,)."""
        return self._inner.smu_destination

    @property
    def smu_value(self) -> np.ndarray:
        """Undiscounted value of each SMU at its destination, shape (N,)."""
        return self._inner.smu_value

    @property
    def smu_tonnes(self) -> np.ndarray:
        return self._inner.smu_tonnes

    @property
    def tonnes(self) -> np.ndarray:
        """Tonnes of each unit, shape (U,)."""
        return self._inner.tonnes

    @property
    def value(self) -> np.ndarray:
        """Sum of the SMU values of each unit, shape (U,)."""
        return self._inner.value

    @property
    def destination_tonnes(self) -> np.ndarray:
        """Tonnes each unit sends to each destination, shape (U, D)."""
        return self._inner.destination_tonnes

    def destination_metal(self, attribute: str) -> np.ndarray:
        """Tonnes times ``attribute`` each unit sends to each destination, shape (U, D)."""
        return self._inner.destination_metal(attribute)

    def attribute(self, name: str) -> np.ndarray:
        """Tonnes-weighted mean of an attribute over the SMUs of each unit, shape (U,)."""
        t = self.tonnes
        mass = self._inner.destination_metal(name).sum(axis=1)
        return np.divide(mass, t, out=np.zeros_like(t), where=t > 0)

    def unit_model(self) -> dict[str, Any]:
        """The unit lattice as a block model mapping, to build slope precedence on.

        Columns ``tonnes`` and ``density`` are shaped (nz, ny, nx). A cell without a unit has
        zero density, which marks air. Add the geotechnical domain column before you pass the
        mapping to a slope precedence builder.
        """
        nx, ny, nz = self.unit_count
        tonnes = np.zeros(nx * ny * nz)
        tonnes[self.unit_cell] = self.tonnes
        tonnes = tonnes.reshape(nz, ny, nx)
        return {
            "origin": self.origin,
            "size": self.unit_size,
            "count": self.unit_count,
            "columns": {"tonnes": tonnes, "density": tonnes / float(np.prod(self.unit_size))},
        }

    def unit_arcs(self, precedence_arcs: Any) -> np.ndarray:
        """Arcs between units from arcs between cells of the unit lattice, shape (E, 2).

        An arc through a cell without a unit carries on to the units that cell needs.
        """
        return self._inner.unit_arcs(_lattice_arcs(precedence_arcs))

    def to_smus(self, per_unit: Any) -> np.ndarray:
        """Give each SMU the value of its unit: ``per_unit[smu_unit]`` along the first axis."""
        arr = np.asarray(per_unit)
        if arr.ndim == 0 or arr.shape[0] != self.num_units:
            raise InvalidInput(
                f"per_unit has shape {arr.shape}; the first axis must be {self.num_units} units"
            )
        return arr[self.smu_unit]

    def verify_balance(self) -> float:
        """Recompute the unit sums from the SMUs and return the largest relative residual.

        Tonnes, value, and tonnes and attribute mass at each destination must match to 1e-9
        relative for each unit, and every SMU must lie inside the lattice cell of its unit.
        Raises ``SolverError`` otherwise.
        """
        return self._inner.verify_balance()

    def to_json(self) -> str:
        return self._inner.to_json()

    @staticmethod
    def from_json(data: str) -> ReblockedUnits:
        return ReblockedUnits(_ext._ReblockedUnits.from_json(data))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ReblockedUnits) and self._inner == other._inner

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        fx, fy, fz = self.factor
        return f"ReblockedUnits({self.num_smus} SMUs, {self.num_units} units of {fx} x {fy} x {fz})"


class UnitRealizations:
    """Unit sums of the routed SMUs in each realization.

    :func:`aggregate_smu_realizations` returns it. U units, S realizations, D destinations.
    """

    __slots__ = ("_inner",)

    def __init__(self, inner: _ext._UnitRealizations) -> None:
        if not isinstance(inner, _ext._UnitRealizations):
            raise InvalidInput("UnitRealizations wraps the sums from aggregate_smu_realizations")
        self._inner = inner

    @property
    def num_units(self) -> int:
        return self._inner.num_units

    @property
    def num_scenarios(self) -> int:
        return self._inner.num_scenarios

    @property
    def num_destinations(self) -> int:
        return self._inner.num_destinations

    @property
    def attribute_names(self) -> list[str]:
        return self._inner.attribute_names

    @property
    def realized_smus(self) -> int:
        """SMUs that came with realizations; the others are deterministic."""
        return self._inner.realized_smus

    @property
    def tonnes(self) -> np.ndarray:
        """Tonnes each unit sends to each destination in each realization, shape (U, S, D)."""
        return self._inner.tonnes

    def metal(self, attribute: str) -> np.ndarray:
        """Tonnes times ``attribute`` by unit, realization, and destination, shape (U, S, D)."""
        return self._inner.metal(attribute)

    @property
    def value(self) -> np.ndarray:
        """Sum of the SMU values of each unit in each realization, shape (U, S)."""
        return self._inner.value

    def verify_balance(self) -> float:
        """Compare the sums over the units with the sums over the SMUs, per realization.

        Tonnes and attribute mass at each destination and the value must match to 1e-9
        relative in every realization. Returns the largest residual and raises
        ``SolverError`` above the tolerance.
        """
        return self._inner.verify_balance()

    def to_json(self) -> str:
        return self._inner.to_json()

    @staticmethod
    def from_json(data: str) -> UnitRealizations:
        return UnitRealizations(_ext._UnitRealizations.from_json(data))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, UnitRealizations) and self._inner == other._inner

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return (
            f"UnitRealizations({self.num_units} units, {self.num_scenarios} realizations, "
            f"{self.realized_smus} SMUs realized)"
        )


def _lattice_arcs(arcs: Any) -> np.ndarray:
    arr = np.asarray(arcs)
    if arr.size == 0:
        return np.zeros((0, 2), dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.dtype.kind not in "iu":
        raise InvalidInput(
            f"precedence_arcs must be an integer array of shape (E, 2); got {arr.shape} {arr.dtype}"
        )
    return np.ascontiguousarray(arr, dtype=np.int64)


def _units(units: Any) -> _ext._ReblockedUnits:
    if not isinstance(units, ReblockedUnits):
        raise InvalidInput(f"units must be the ReblockedUnits of reblock_smus; got {type(units).__name__}")
    return units._inner


def reblock_smus(
    block_model: Any,
    destinations: Sequence[_ext.DestinationRule],
    *,
    factor: tuple[int, int, int] = (5, 5, 5),
    in_pit: Any = None,
    density_column: str = "density",
    tonnes: Any = None,
    attributes: Mapping[str, Any] | Any = None,
    values: Any = None,
) -> ReblockedUnits:
    """Sum the SMUs of a pit into scheduling units on a coarser lattice.

    Each SMU first goes to its own best destination. Its tonnes, attribute mass, and value
    are then added to the unit that holds it, so a unit keeps the split between ore and waste
    of its SMUs instead of one destination for its mean grade. Only the SMUs of the pit that
    hold tonnes enter, so a unit cut by the pit shell or by the topography keeps part of the
    tonnes of a full one.

    Parameters
    ----------
    block_model
        The SMU model: a ``__minetypes__`` object of kind ``block_model`` (regular or masked)
        or ``grid``, or a mapping with ``origin``, ``size``, ``count``, optional ``index``,
        and ``columns``. The origin is the minimum corner of cell (0, 0, 0), x runs fastest,
        and 3D columns are shaped (nz, ny, nx).
    destinations
        Destination rules. Each SMU goes to the destination of highest value; ties go to
        waste first.
    factor
        SMUs per unit along x, y, and z. ``(1, 1, 1)`` makes each SMU a unit.
    in_pit
        Boolean array over the rows of the model, shape (N,) or (nz, ny, nx): the SMUs of the
        selected pit. None takes every SMU.
    density_column
        Density column in t/m3. NaN or zero density marks air.
    tonnes
        Tonnes per row or a column name, instead of the density.
    attributes
        Grade columns keyed by name, or a protocol object of kind ``table``. Attributes the
        destinations name are read from the model columns. Name here every other attribute a
        capacity or a target row measures.
    values
        Undiscounted value of each SMU at each destination, shape (N, D), computed by the
        caller; use it when the recovery depends on the grade. The SMU goes to the column of
        highest value, and ``destinations`` then give the names, the kinds, and the metal
        attributes only.

    Returns
    -------
    ReblockedUnits
        The units, and for each SMU its unit, destination, and value.

    Raises
    ------
    InvalidInput
        Bad arrays, a factor below 1, or a pit without tonnes.
    MissingColumn
        A destination names an attribute that is not given.

    Examples
    --------
    >>> import minescheduling as ms
    >>> import numpy as np
    >>> model = ms.datasets.synthetic_section(8, 4, seed=1)
    >>> dests = [
    ...     ms.DestinationRule("mill", "mill", metal_attribute="cu", recovery=0.9, net_price=60.0,
    ...                        processing_cost_per_t=12.0, mining_cost_per_t=2.0),
    ...     ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
    ... ]
    >>> units = ms.reblock_smus(model, dests, factor=(2, 1, 2))
    >>> units.num_smus, units.num_units
    (32, 8)
    >>> bool(np.isclose(units.tonnes.sum(), units.smu_tonnes.sum()))
    True
    """
    for d in destinations:
        if not isinstance(d, _ext.DestinationRule):
            raise InvalidInput(f"destinations must hold DestinationRule objects; got {type(d).__name__}")
    blocks = read_blocks(
        block_model=block_model,
        density_column=density_column,
        coords=None,
        tonnes=tonnes,
        attributes=attributes,
        needed=needed_attributes(destinations, ()),
    )
    m = blocks.model
    if m is None:
        raise InvalidInput("reblock_smus needs the SMU block model")
    keep = blocks.tonnes > 0
    if in_pit is not None:
        mask = np.asarray(in_pit)
        if m.shape is not None and mask.shape == m.shape:
            mask = mask.reshape(-1)
        if mask.dtype.kind != "b" or mask.shape != (m.n,):
            raise InvalidInput(
                f"in_pit must be a boolean array over the {m.n} rows of the model; got {mask.shape} {mask.dtype}"
            )
        keep &= mask
    vals = None
    if values is not None:
        vals = floats(values, "values")
        if vals.shape != (m.n, len(destinations)):
            raise InvalidInput(
                f"values has shape {vals.shape}; expected ({m.n}, {len(destinations)}), one column per destination"
            )
        vals = np.ascontiguousarray(vals[keep])
    try:
        fx, fy, fz = (int(f) for f in factor)
    except (TypeError, ValueError) as err:
        raise InvalidInput(f"factor must be three whole numbers; got {factor!r}") from err
    if (fx, fy, fz) != tuple(factor):
        raise InvalidInput(f"factor must be three whole numbers; got {factor!r}")
    cell = np.arange(m.n, dtype=np.int64) if m.index is None else m.index.astype(np.int64)
    inner = _ext._reblock_smus(
        tuple(m.origin.tolist()),
        tuple(m.size.tolist()),
        m.count,
        np.ascontiguousarray(cell[keep]),
        np.ascontiguousarray(blocks.tonnes[keep]),
        {name: np.ascontiguousarray(col[keep]) for name, col in blocks.attributes.items()},
        vals,
        (fx, fy, fz),
        list(destinations),
    )
    return ReblockedUnits(inner)


def schedule_reblocked_units(
    units: ReblockedUnits,
    precedence_arcs: Any,
    horizon: _ext.Horizon,
    capacities: Sequence[_ext.CapacityLimit],
    *,
    sinking_rate_benches_per_period: int | None = None,
    bz_rel_tol: float = 1e-6,
    bz_max_iters: int = 200,
    alpha_points: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    window_periods: int = 2,
    max_window_free_vars: int = 2000,
    exact_threshold_block_periods: int = 2000,
    max_memory_bytes: int | None = None,
    seed: int = 42,
) -> OpenPitScheduleResult:
    """Schedule reblocked units into periods and map the schedule back to the SMUs.

    The solver of :func:`schedule_openpit_dbs` schedules the units. Each unit counts in the
    capacities with the sums of its SMUs: the mill takes the tonnes of the SMUs routed to the
    mill, and the rest of the same unit goes to the dump in the same period. A unit is mined
    whole in one period, so a hard limit below the sum of one unit keeps that unit in the
    ground. Every SMU takes the period of its unit and keeps its own destination. With ``factor=(1, 1, 1)`` and the
    SMUs in lattice order, the result equals the block schedule of
    :func:`schedule_openpit_dbs`.

    Parameters
    ----------
    units
        The units of :func:`reblock_smus`.
    precedence_arcs
        Integer array of shape (E, 2) on the cells of the unit lattice,
        ``ix + nx * (iy + ny * iz)`` with ``(nx, ny, nz) = units.unit_count``. Row ``(i, j)``
        means cell ``i`` needs cell ``j``. Build the arcs from the slope table on
        ``units.unit_model()``. An arc through a cell without a unit carries on to the units
        that cell needs.
    horizon
        Period lengths and discounting.
    capacities
        Per-period upper and optional lower limits, measured on the SMU sums.
    sinking_rate_benches_per_period
        At most this many new unit benches per period, counted from the top bench.
    bz_rel_tol, bz_max_iters, alpha_points, window_periods, max_window_free_vars
        As in :func:`schedule_openpit_dbs`.
    exact_threshold_block_periods
        Solve the full binary problem when ``U * T`` is at most this and the work budget allows.
    max_memory_bytes
        Memory budget. None uses 70% of the available RAM.
    seed
        Seed of the randomized steps. The same seed gives bit-identical schedules.

    Returns
    -------
    OpenPitScheduleResult
        One row per SMU, in the order of ``units.smu_cell``. The period tables, the NPV, and
        ``verify_balance`` sum the SMUs.

    Raises
    ------
    InvalidInput
        Bad arrays, an arc outside the unit lattice, cyclic precedence, or a memory need
        above the budget.
    MissingColumn
        A capacity names an attribute the units do not carry.
    InfeasibleSchedule
        No schedule meets the hard capacity limits.

    Examples
    --------
    >>> import minescheduling as ms
    >>> model = ms.datasets.synthetic_section(8, 4, seed=1)
    >>> dests = [
    ...     ms.DestinationRule("mill", "mill", metal_attribute="cu", recovery=0.9, net_price=60.0,
    ...                        processing_cost_per_t=12.0, mining_cost_per_t=2.0),
    ...     ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
    ... ]
    >>> units = ms.reblock_smus(model, dests, factor=(2, 1, 2))
    >>> arcs = ms.datasets.cone_arcs(units.unit_count)
    >>> horizon = ms.Horizon([1.0] * 3, discount_rate=0.1)
    >>> caps = [ms.CapacityLimit("mining", "total_tonnes", upper=[40000.0] * 3)]
    >>> res = ms.schedule_reblocked_units(units, arcs, horizon, caps)
    >>> res.num_blocks == units.num_smus, int((res.period >= 0).sum())
    (True, 32)
    >>> res.npv <= res.lp_upper_bound + 1e-6
    True
    """
    _check_inputs(horizon, (), capacities)
    inner = _ext._schedule_reblocked_units(
        _units(units),
        _lattice_arcs(precedence_arcs),
        horizon,
        list(capacities),
        _optional_count(sinking_rate_benches_per_period, "sinking_rate_benches_per_period"),
        float(bz_rel_tol),
        int(bz_max_iters),
        [float(a) for a in alpha_points],
        int(window_periods),
        int(max_window_free_vars),
        int(exact_threshold_block_periods),
        _optional_count(max_memory_bytes, "max_memory_bytes"),
        int(seed),
    )
    return OpenPitScheduleResult(inner)


def aggregate_smu_realizations(
    units: ReblockedUnits,
    chunks: Iterable[Sequence[Any]],
    *,
    max_memory_bytes: int | None = None,
) -> UnitRealizations:
    """Route the SMUs in each realization and sum them into the units, one chunk at a time.

    Realizations may cover part of the SMUs. An SMU without realizations keeps its
    deterministic attributes, destination, and value in every realization. One chunk is in
    memory at a time, with the unit sums.

    Parameters
    ----------
    units
        The units of :func:`reblock_smus`.
    chunks
        Iterable of ``(smu, attributes)`` or ``(smu, attributes, values)``. ``smu`` holds K
        indices into the SMUs of ``units`` (the order of ``units.smu_cell``). ``attributes``
        maps each realized attribute to an array of shape (K, S), one column per realization.
        ``values`` has shape (K, S, D) and is needed exactly when the units were reblocked
        with caller-computed values. Every chunk carries the same attributes and the same S,
        and an SMU appears in at most one chunk. Realized attributes must be attributes of
        the units.
    max_memory_bytes
        Memory budget for the unit sums. None uses 70% of the available RAM.

    Returns
    -------
    UnitRealizations
        Tonnes and attribute mass by unit, realization, and destination, and the value by
        unit and realization. The mass, metal, and value balance against the SMUs is checked
        per realization before it returns.

    Raises
    ------
    InvalidInput
        No chunk, a bad shape, an SMU in two chunks, a negative or non-finite attribute, or
        a memory need above the budget.
    MissingColumn
        A realized attribute is not an attribute of the units.

    Examples
    --------
    >>> import minescheduling as ms
    >>> import numpy as np
    >>> model = ms.datasets.synthetic_section(8, 4, seed=1)
    >>> dests = [
    ...     ms.DestinationRule("mill", "mill", metal_attribute="cu", recovery=0.9, net_price=60.0,
    ...                        processing_cost_per_t=12.0, mining_cost_per_t=2.0),
    ...     ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
    ... ]
    >>> units = ms.reblock_smus(model, dests, factor=(2, 1, 2))
    >>> smu = np.arange(0, units.num_smus, 2)
    >>> cu = np.random.default_rng(3).lognormal(-1.0, 0.5, size=(smu.size, 4))
    >>> reals = ms.aggregate_smu_realizations(units, [(smu, {"cu": cu})])
    >>> reals.tonnes.shape, reals.realized_smus
    ((8, 4, 2), 16)
    >>> reals.verify_balance() <= 1e-9
    True
    """
    inner = _units(units)
    names: list[str] = []
    num_scenarios = 0

    def rows() -> Iterable[tuple[np.ndarray, list[np.ndarray], np.ndarray | None]]:
        nonlocal names, num_scenarios
        for k, chunk in enumerate(chunks):
            if not isinstance(chunk, Sequence) or len(chunk) not in (2, 3):
                raise InvalidInput(f"chunk {k} must be (smu, attributes) or (smu, attributes, values)")
            smu = np.asarray(chunk[0])
            if smu.ndim != 1 or (smu.size and smu.dtype.kind not in "iu"):
                raise InvalidInput(f"chunk {k}: smu must be a 1D integer array; got {smu.shape} {smu.dtype}")
            if not isinstance(chunk[1], Mapping):
                raise InvalidInput(f"chunk {k}: attributes must map names to (K, S) arrays")
            cols = {str(name): floats(a, f"chunk {k} attribute {name!r}") for name, a in chunk[1].items()}
            vals = None
            if len(chunk) == 3 and chunk[2] is not None:
                vals = floats(chunk[2], f"chunk {k} values")
            if k == 0:
                names = list(cols)
                if cols and next(iter(cols.values())).ndim == 2:
                    num_scenarios = next(iter(cols.values())).shape[1]
                elif vals is not None and vals.ndim == 3:
                    num_scenarios = vals.shape[1]
                else:
                    raise InvalidInput("chunk 0 needs a (K, S) attribute array or (K, S, D) values")
            if list(cols) != names:
                raise InvalidInput(f"chunk {k} carries attributes {list(cols)}; chunk 0 carries {names}")
            for name, a in cols.items():
                if a.shape != (smu.size, num_scenarios):
                    raise InvalidInput(
                        f"chunk {k} attribute {name!r} has shape {a.shape}; expected ({smu.size}, {num_scenarios})"
                    )
            if vals is not None and (vals.ndim != 3 or vals.shape[:2] != (smu.size, num_scenarios)):
                raise InvalidInput(
                    f"chunk {k} values have shape {vals.shape}; expected ({smu.size}, {num_scenarios}, D)"
                )
            yield np.ascontiguousarray(smu, dtype=np.int64), list(cols.values()), vals

    # The first chunk names the attributes and the number of realizations.
    stream = iter(rows())
    head = next(stream, None)
    if head is None:
        raise InvalidInput("chunks is empty; pass at least one chunk of SMU realizations")
    return UnitRealizations(
        _ext._aggregate_smu_realizations(
            inner,
            itertools.chain([head], stream),
            names,
            int(num_scenarios),
            _optional_count(max_memory_bytes, "max_memory_bytes"),
        )
    )


def schedule_reblocked_stochastic(
    units: ReblockedUnits,
    unit_realizations: UnitRealizations,
    precedence_arcs: Any,
    horizon: _ext.Horizon,
    target_rows: Sequence[_ext.TargetDeviationRow],
    *,
    scenario_probabilities: Any = None,
    period_cvar: _ext.PeriodCvarConfig | None = None,
    chunk_blocks: int = 8192,
    bz_rel_tol: float = 1e-6,
    bz_max_iters: int = 200,
    alpha_points: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    exact_threshold_unit_periods: int = 2000,
    node_limit: int = 20000,
    perturbations: int = 8,
    max_memory_bytes: int | None = None,
    seed: int = 42,
) -> StochasticScheduleResult:
    """Schedule reblocked units against realizations of their SMUs.

    The solver of :func:`schedule_stochastic` schedules the units: the extraction period of a
    unit is shared by all realizations, and each SMU goes to its own best destination in each
    realization (recourse routing). The target rows measure the SMU sums: ``ore_tonnes:mill``
    counts the tonnes of the SMUs routed to the mill in that realization. Stockpiles, domain
    limits on destinations, first-stage destinations, and scenario subsets are not available
    for reblocked units.

    Parameters
    ----------
    units
        The units of :func:`reblock_smus`.
    unit_realizations
        Their sums from :func:`aggregate_smu_realizations`.
    precedence_arcs
        Arcs on the cells of the unit lattice, as in :func:`schedule_reblocked_units`.
    horizon
        Period lengths and discounting.
    target_rows
        Per-period targets with deviation penalties.
    scenario_probabilities
        Probability of each realization, shape (S,). None weights them equally.
    period_cvar
        Lower-tail CVaR term or constraint on the period cash flow.
    chunk_blocks
        Units per streamed chunk.
    bz_rel_tol, bz_max_iters, alpha_points, exact_threshold_unit_periods, node_limit, perturbations
        As in :func:`schedule_stochastic`.
    max_memory_bytes
        Memory budget. None uses 70% of the available RAM.
    seed
        Seed of the randomized steps. The same seed gives bit-identical schedules.

    Returns
    -------
    StochasticScheduleResult
        One entry per unit. ``units.to_smus(result.period)`` gives the period of each SMU.
        ``destination_by_scenario`` holds the destination that takes most of the tonnes of the
        unit in that realization, and ``first_stage_value`` is NaN: a unit has no single
        destination.

    Raises
    ------
    InvalidInput
        Bad arrays, realizations aggregated on other units, cyclic precedence, or a memory
        need above the budget.
    MissingColumn
        A target row names an attribute the units do not carry.

    Examples
    --------
    >>> import minescheduling as ms
    >>> import numpy as np
    >>> model = ms.datasets.synthetic_section(8, 4, seed=1)
    >>> dests = [
    ...     ms.DestinationRule("mill", "mill", metal_attribute="cu", recovery=0.9, net_price=60.0,
    ...                        processing_cost_per_t=12.0, mining_cost_per_t=2.0),
    ...     ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
    ... ]
    >>> units = ms.reblock_smus(model, dests, factor=(2, 1, 2))
    >>> smu = np.arange(units.num_smus)
    >>> cu = np.random.default_rng(3).lognormal(-1.0, 0.5, size=(smu.size, 4))
    >>> reals = ms.aggregate_smu_realizations(units, [(smu, {"cu": cu})])
    >>> horizon = ms.Horizon([1.0] * 3, discount_rate=0.1)
    >>> rows = [ms.TargetDeviationRow("mining", "total_tonnes", upper=[8000.0] * 3, surplus_penalty=5.0)]
    >>> res = ms.schedule_reblocked_stochastic(
    ...     units, reals, ms.datasets.cone_arcs(units.unit_count), horizon, rows
    ... )
    >>> units.to_smus(res.period).shape
    (32,)
    """
    if not isinstance(unit_realizations, UnitRealizations):
        raise InvalidInput(
            "unit_realizations must be the UnitRealizations of aggregate_smu_realizations; "
            f"got {type(unit_realizations).__name__}"
        )
    if not isinstance(horizon, _ext.Horizon):
        raise InvalidInput(f"horizon must be a Horizon; got {type(horizon).__name__}")
    for r in target_rows:
        if not isinstance(r, _ext.TargetDeviationRow):
            raise InvalidInput(f"target_rows must hold TargetDeviationRow objects; got {type(r).__name__}")
    probs = None
    if scenario_probabilities is not None:
        probs = floats(scenario_probabilities, "scenario_probabilities")
        if probs.shape != (unit_realizations.num_scenarios,):
            raise InvalidInput(
                f"scenario_probabilities has shape {probs.shape}; expected ({unit_realizations.num_scenarios},)"
            )
        probs = probs.tolist()
    inner = _ext._schedule_reblocked_stochastic(
        _units(units),
        unit_realizations._inner,
        _lattice_arcs(precedence_arcs),
        horizon,
        list(target_rows),
        probs,
        period_cvar,
        int(chunk_blocks),
        float(bz_rel_tol),
        int(bz_max_iters),
        [float(a) for a in alpha_points],
        int(exact_threshold_unit_periods),
        int(node_limit),
        int(perturbations),
        _optional_count(max_memory_bytes, "max_memory_bytes"),
        int(seed),
    )
    return StochasticScheduleResult(inner)
