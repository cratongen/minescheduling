"""Two-stage stochastic production scheduling over attribute realizations."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from minescheduling import _minescheduling as _ext
from minescheduling._containers import Table
from minescheduling._protocol import _TONNES_PER_M3, column, read_model
from minescheduling.errors import InvalidInput


class RealizationChunk:
    """Realizations of a run of consecutive units, as a ``chunk_supplier`` yields them.

    Parameters
    ----------
    first_unit
        Index of the first unit of the chunk. Chunks must cover units ``0..N`` in order.
    tonnes
        Tonnes, shape (n,) (the same in every scenario) or (n, S).
    attributes
        Grade realizations keyed by attribute name, each of shape (n, S).
    domains
        Categorical domain codes of shape (n, S), -1 where missing, or None.

    Raises
    ------
    InvalidInput
        Arrays of inconsistent shapes or non-numeric values.
    """

    __slots__ = ("attributes", "domains", "first_unit", "num_units", "tonnes")

    def __init__(
        self,
        first_unit: int,
        tonnes: Any,
        attributes: Mapping[str, Any],
        domains: Any = None,
    ) -> None:
        if int(first_unit) != first_unit or first_unit < 0:
            raise InvalidInput(f"first_unit must be a non-negative integer; got {first_unit!r}")
        t = _floats(tonnes, "chunk tonnes")
        if t.ndim not in (1, 2):
            raise InvalidInput(f"chunk tonnes must be 1D or 2D; got shape {t.shape}")
        n = t.shape[0]
        attrs = {}
        for name, values in attributes.items():
            arr = _floats(values, f"chunk attribute {name!r}")
            if arr.ndim != 2 or arr.shape[0] != n:
                raise InvalidInput(f"chunk attribute {name!r} has shape {arr.shape}; expected ({n}, S)")
            attrs[str(name)] = arr
        self.first_unit = int(first_unit)
        self.num_units = n
        self.tonnes = t
        self.attributes = attrs
        self.domains = None if domains is None else _codes(domains, "chunk domains")

    def __repr__(self) -> str:
        return f"RealizationChunk(first_unit={self.first_unit}, num_units={self.num_units})"


def _floats(values: Any, what: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype.kind not in "iuf":
        raise InvalidInput(f"{what} must be numeric; got dtype {arr.dtype}")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _codes(values: Any, what: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype.kind == "f":
        missing = ~np.isfinite(arr)
        if np.any(arr[~missing] != np.round(arr[~missing])):
            raise InvalidInput(f"{what} must be integer codes")
        arr = np.where(missing, -1, arr)
    elif arr.dtype.kind not in "iu":
        raise InvalidInput(f"{what} must be integer codes; got dtype {arr.dtype}")
    if arr.size and (arr.min() < np.iinfo(np.int32).min or arr.max() > np.iinfo(np.int32).max):
        raise InvalidInput(f"{what} do not fit in int32")
    return np.ascontiguousarray(arr, dtype=np.int32)


def _needed(
    destinations: Sequence[Any], target_rows: Sequence[Any], stockpiles: Sequence[Any] = ()
) -> list[str]:
    names = [d.metal_attribute for d in destinations if d.metal_attribute is not None]
    names += [p.binning_attribute for p in stockpiles]
    for r in target_rows:
        if r.kind.startswith("metal:"):
            names.append(r.kind.split(":", 1)[1])
        elif r.kind.startswith("grade:"):
            names.append(r.kind.split(":", 2)[2])
        elif r.kind.startswith("attribute:"):
            names.append(r.kind.split(":", 2)[1])
    return list(dict.fromkeys(names))


def _per_scenario(model: Any, value: Any, n: int, s: int, what: str, codes: bool = False) -> np.ndarray:
    """An (N, S) array from an array or, with a block model, from one column name per scenario."""
    if (
        model is not None
        and isinstance(value, Sequence)
        and not isinstance(value, str)
        and all(isinstance(v, str) for v in value)
    ):
        if len(value) != s:
            raise InvalidInput(f"{what} names {len(value)} columns; there are {s} scenarios")
        cols = []
        for name in value:
            if name not in model.columns:
                raise InvalidInput(f"{what} column {name!r} is not on the block model")
            raw = np.asarray(model.columns[name])
            if model.shape is not None and raw.shape == model.shape:
                raw = raw.reshape(-1)
            if raw.shape != (model.n,):
                raise InvalidInput(f"{what} column {name!r} has shape {raw.shape}")
            cols.append(raw)
        value = np.stack(cols, axis=1)
    arr = _codes(value, what) if codes else _floats(value, what)
    if arr.shape != (n, s):
        raise InvalidInput(f"{what} has shape {arr.shape}; expected (num_units, num_scenarios) = ({n}, {s})")
    return arr


class StochasticScheduleResult:
    """A two-stage stochastic schedule and its per-period, per-scenario report.

    :func:`schedule_stochastic` and :func:`evaluate_fixed_schedule` return it. An evaluated
    schedule has ``method == "fixed"`` and no LP bound (NaN).

    The object is protocol kind ``table`` with one row per period and scenario: ``period``,
    ``scenario``, ``probability``, ``cash_flow`` (discounted, net of the risk-discounted
    deviation penalties), ``mined_tonnes``, ``<destination>_tonnes``,
    ``<destination>_metal`` for processing destinations, per target row its measured
    quantity (head grade for grade rows), ``<row>_surplus``, and ``<row>_shortfall``, and per
    stockpile ``<stockpile>_inflow_tonnes`` and ``<stockpile>_closing_tonnes``.

    With stockpiles, ``destination_tonnes`` and ``destination_metal`` hold what reaches each
    destination (direct feed less the diverted share, plus the reclaim at the mixed grade), the
    row quantities are measured at the mixed grades, and the surplus, shortfall, and cash flows
    are priced at the conservative bin edges.
    """

    __slots__ = ("_inner",)

    def __init__(self, inner: _ext._StochasticSchedule) -> None:
        if not isinstance(inner, _ext._StochasticSchedule):
            raise InvalidInput(
                "StochasticScheduleResult wraps a schedule from schedule_stochastic or evaluate_fixed_schedule"
            )
        self._inner = inner

    @property
    def num_units(self) -> int:
        return self._inner.num_units

    @property
    def num_scenarios(self) -> int:
        return self._inner.num_scenarios

    @property
    def num_periods(self) -> int:
        return self._inner.num_periods

    @property
    def horizon(self) -> _ext.Horizon:
        return self._inner.horizon

    @property
    def destination_names(self) -> list[str]:
        return self._inner.destination_names

    @property
    def row_names(self) -> list[str]:
        return self._inner.row_names

    @property
    def scenario_probabilities(self) -> np.ndarray:
        return self._inner.probabilities

    @property
    def destination_stage(self) -> str:
        return self._inner.destination_stage

    @property
    def period_cvar_config(self) -> _ext.PeriodCvarConfig | None:
        return self._inner.period_cvar_config

    def _ts(self, flat: np.ndarray) -> np.ndarray:
        return flat.reshape(self.num_periods, self.num_scenarios)

    @property
    def period(self) -> np.ndarray:
        """Zero-based mining period of each unit, -1 when unmined, shape (N,)."""
        return self._inner.period

    @property
    def destination_by_scenario(self) -> np.ndarray:
        """Index into ``destination_names`` per unit and scenario, -1 when unmined, shape (N, S)."""
        return self._inner.destination.reshape(self.num_units, self.num_scenarios)

    @property
    def expected_value(self) -> np.ndarray:
        """Expected undiscounted unit value at the scheduling destination stage, shape (N,)."""
        return self._inner.expected_value

    @property
    def recourse_value(self) -> np.ndarray:
        """``sum_s p_s max_d f_d(a_{i,s})``: expected value with grade-control recourse, shape (N,)."""
        return self._inner.recourse_value

    @property
    def first_stage_value(self) -> np.ndarray:
        """``max_d sum_s p_s f_d(a_{i,s})`` over the destinations every scenario allows, NaN when
        none is, shape (N,)."""
        return self._inner.first_stage_value

    @property
    def lp_fractions(self) -> np.ndarray:
        """Cumulative LP fraction mined by the end of each period, shape (N, T); 0 or 1 for an
        evaluated schedule."""
        return self._inner.y_lp.reshape(self.num_units, self.num_periods)

    @property
    def objective(self) -> float:
        """Expected discounted cash flow net of penalties, blended with the period CVaR term."""
        return self._inner.objective

    @property
    def expected_npv(self) -> float:
        return self._inner.expected_npv

    @property
    def expected_deviation_penalty(self) -> float:
        return self._inner.expected_deviation_penalty

    @property
    def cvar_term(self) -> float:
        """``weight * sum_t CVaR_alpha(CF_t)``, 0 without a CVaR configuration."""
        return self._inner.cvar_term

    @property
    def period_objective(self) -> np.ndarray:
        return self._inner.period_objective

    @property
    def period_cash_flow_by_scenario(self) -> np.ndarray:
        """Discounted cash flow net of risk-discounted penalties, shape (T, S)."""
        return self._ts(self._inner.period_cash_flow)

    @property
    def period_cvar(self) -> np.ndarray:
        """Lower-tail CVaR of period cash flow at the configured alpha, NaN without one, shape (T,)."""
        v = self._inner.period_cvar
        return v if v.size else np.full(self.num_periods, np.nan)

    @property
    def period_var(self) -> np.ndarray:
        """Value-at-risk of period cash flow (the boundary outcome of the tail), shape (T,)."""
        v = self._inner.period_var
        return v if v.size else np.full(self.num_periods, np.nan)

    @property
    def mined_tonnes(self) -> np.ndarray:
        """Tonnes mined per period and scenario, shape (T, S)."""
        return self._ts(self._inner.mined_tonnes)

    @property
    def destination_tonnes(self) -> np.ndarray:
        """Tonnes routed per destination, period, and scenario, shape (D, T, S)."""
        d = len(self.destination_names)
        return self._inner.destination_tonnes.reshape(d, self.num_periods, self.num_scenarios)

    @property
    def destination_metal(self) -> np.ndarray:
        """Contained metal (tonnes times the destination's metal attribute) per destination,
        period, and scenario, shape (D, T, S); 0 for waste."""
        d = len(self.destination_names)
        return self._inner.destination_metal.reshape(d, self.num_periods, self.num_scenarios)

    def _row(self, name: str) -> int:
        try:
            return self.row_names.index(name)
        except ValueError:
            raise InvalidInput(f"no target row named {name!r}; rows are {self.row_names}") from None

    def _rts(self, flat: np.ndarray, r: int) -> np.ndarray:
        t, s = self.num_periods, self.num_scenarios
        return flat.reshape(len(self.row_names), t, s)[r]

    def row_quantity(self, name: str) -> np.ndarray:
        """Measured quantity of a target row per period and scenario, shape (T, S): tonnes,
        metal, or tonnes times an attribute, or the head grade of a grade row (NaN where nothing
        reached the destination). A smooth row also reports the quantity of each period."""
        r = self._row(name)
        a = self._rts(self._inner.row_a, r)
        if not self._inner.row_is_grade[r]:
            return a
        b = self._rts(self._inner.row_b, r)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(b > 0, a / np.where(b > 0, b, 1.0), np.nan)

    def surplus(self, name: str) -> np.ndarray:
        """Surplus above the upper bound, shape (T, S); for grade rows in tonnes times grade units.
        For a smooth row, the rise over the period before (0 in the first period)."""
        return self._rts(self._inner.surplus, self._row(name))

    def shortfall(self, name: str) -> np.ndarray:
        """Shortfall below the lower bound, shape (T, S); for grade rows in tonnes times grade units.
        For a smooth row, the fall from the period before (0 in the first period)."""
        return self._rts(self._inner.shortfall, self._row(name))

    @property
    def lp_upper_bound(self) -> float:
        """Upper bound of the BZ relaxation, NaN for an evaluated schedule."""
        return self._inner.lp_upper_bound

    @property
    def master_lower_bound(self) -> float:
        return self._inner.master_lower_bound

    @property
    def gap_abs(self) -> float:
        return self._inner.gap_abs

    @property
    def gap_rel(self) -> float:
        return self._inner.gap_rel

    @property
    def bz_iterations(self) -> int:
        return self._inner.bz_iterations

    @property
    def bz_cells(self) -> int:
        return self._inner.bz_cells

    @property
    def value_of_recourse_information(self) -> float | None:
        """``sum_i delta_{t_i} (recourse_value_i - first_stage_value_i)`` over mined units when
        ``destination_stage="both"``, else None."""
        return self._inner.value_of_recourse_information

    @property
    def resolved_penalties(self) -> dict[str, tuple[float, float]]:
        """``(shortfall, surplus)`` penalty per unit of deviation of every target row."""
        return self._inner.resolved_penalties

    @property
    def warnings(self) -> list[tuple[int, str, str]]:
        """``(period or -1, code, message)`` provenance warnings."""
        return self._inner.warnings

    @property
    def method(self) -> str:
        """``"exact"``, ``"exact_node_limit"``, ``"heuristic"``, or ``"fixed"`` (evaluated)."""
        return self._inner.method

    @property
    def exact_optimal(self) -> bool:
        return self._inner.method == "exact"

    @property
    def mip_status(self) -> str | None:
        return self._inner.mip_status

    @property
    def toposort_threshold(self) -> float:
        return self._inner.toposort_threshold

    @property
    def seed(self) -> int:
        return self._inner.seed

    @property
    def scenario_ids(self) -> np.ndarray:
        """Input index of each scenario of the result, shape (S,); ``0..S`` without ``scenarios``."""
        return np.asarray(self._inner.scenario_ids, dtype=np.int64)

    @property
    def scenario_warnings(self) -> list[tuple[int, str, str]]:
        """``(input scenario index, code, message)`` validation warnings of the scenarios used."""
        return self._inner.scenario_warnings

    @property
    def provenance(self) -> dict[str, Any]:
        """Every parameter of the run as applied, a JSON-compatible dict.

        Keys: ``num_units``, ``num_scenarios`` (of the input), ``scenarios`` (input indices used),
        ``scenario_probabilities`` (renormalized on them), ``attribute_names``,
        ``num_precedence_arcs``, ``horizon``, ``destinations``, ``target_rows``, ``stockpiles``,
        ``period_cvar``, ``destination_stage``, ``domain_destinations``, ``chunk_blocks``,
        ``max_memory_bytes``, ``bz_rel_tol``, ``bz_max_iters``, ``alpha_points``,
        ``exact_threshold_unit_periods``, ``node_limit``, ``perturbations``, and ``seed``. The
        search settings are None for an evaluated schedule.
        """
        return json.loads(self._inner.provenance_json())

    @property
    def attribute_names(self) -> list[str]:
        """Realization attributes, the Q axis of ``bin_inflow_metal`` and ``bin_closing_metal``."""
        return self._inner.attribute_names

    @property
    def stockpile_names(self) -> list[str]:
        return self._inner.stockpile_names

    @property
    def bin_edges(self) -> list[np.ndarray]:
        """Global bin edges of each stockpile, shared by every scenario; empty when no grade was eligible."""
        return [np.asarray(e, dtype=np.float64) for e in self._inner.bin_edges]

    def _bins(self, flat: np.ndarray, *mid: int) -> np.ndarray:
        k, j = len(self.stockpile_names), self._inner.max_bins
        return flat.reshape(k, j, *mid, self.num_periods, self.num_scenarios)

    @property
    def stockpile_fraction(self) -> np.ndarray:
        """Share of the members of each bin mined in a period that enter the stockpile instead of
        their destination, shape (K, J, T, S)."""
        return self._bins(self._inner.stockpile_fraction)

    @property
    def bin_inflow_tonnes(self) -> np.ndarray:
        """Tonnes entering each bin, shape (K, J, T, S)."""
        return self._bins(self._inner.bin_inflow_tonnes)

    @property
    def bin_reclaim_tonnes(self) -> np.ndarray:
        """Tonnes reclaimed from each bin to each destination, shape (K, J, D, T, S)."""
        return self._bins(self._inner.bin_reclaim_tonnes, len(self.destination_names))

    @property
    def bin_closing_tonnes(self) -> np.ndarray:
        """Closing inventory of each bin, shape (K, J, T, S)."""
        return self._bins(self._inner.bin_closing_tonnes)

    @property
    def bin_inflow_metal(self) -> np.ndarray:
        """Attribute mass (tonnes times grade) entering each bin, shape (K, J, Q, T, S)."""
        return self._bins(self._inner.bin_inflow_metal, len(self.attribute_names))

    @property
    def bin_closing_metal(self) -> np.ndarray:
        """Attribute mass of each bin's closing inventory under perfect mixing, shape (K, J, Q, T, S)."""
        return self._bins(self._inner.bin_closing_metal, len(self.attribute_names))

    @property
    def v_bin(self) -> np.ndarray:
        """Per scenario, the cash flow summed over the periods with reclaim valued at the
        conservative bin edges (the value the schedule reports), shape (S,)."""
        return self._inner.v_bin

    @property
    def v_true_of_binned_plan(self) -> np.ndarray:
        """Per scenario, the same plan valued at the perfectly mixed reclaimed grades, shape (S,)."""
        return self._inner.v_true

    @property
    def delta_v_bound(self) -> np.ndarray:
        """Per scenario, the bound ``0 <= v_true_of_binned_plan - v_bin <= delta_v_bound``, shape (S,);
        0 without stockpiles."""
        return self._inner.delta_v_bound

    @property
    def mean_delta_v_bound(self) -> float:
        """``delta_v_bound`` weighted by the scenario probabilities."""
        return float(self.delta_v_bound @ self.scenario_probabilities)

    def verify(self) -> float:
        """Recheck the report; returns the largest relative residual.

        Routed tonnes must close on mined tonnes less the stockpile inflow plus the reclaim in
        every period and scenario, every bin must close at its opening plus inflow minus reclaim
        and never fall below zero, each scenario's periods must add up to its ``v_bin`` with
        ``0 <= v_true_of_binned_plan - v_bin <= delta_v_bound``, the period terms must add up to
        the objective, and the objective must not exceed the LP bound.

        Raises
        ------
        SolverError
            When a check fails.
        """
        return self._inner.verify()

    def table(self) -> Table:
        """The per-period, per-scenario report as a :class:`Table`."""
        t, s = self.num_periods, self.num_scenarios
        cols: dict[str, Any] = {
            "period": np.repeat(np.arange(t, dtype=np.int32), s),
            "scenario": np.tile(np.arange(s, dtype=np.int32), t),
            "probability": np.tile(self.scenario_probabilities, t),
            "cash_flow": self.period_cash_flow_by_scenario.reshape(-1),
            "mined_tonnes": self.mined_tonnes.reshape(-1),
        }
        tonnes, metal = self.destination_tonnes, self.destination_metal
        for d, name in enumerate(self.destination_names):
            cols[f"{name}_tonnes"] = tonnes[d].reshape(-1)
            if self._inner.destination_processing[d]:
                cols[f"{name}_metal"] = metal[d].reshape(-1)
        for name in self.row_names:
            cols[name] = self.row_quantity(name).reshape(-1)
            cols[f"{name}_surplus"] = self.surplus(name).reshape(-1)
            cols[f"{name}_shortfall"] = self.shortfall(name).reshape(-1)
        units = {"mined_tonnes": "t"}
        units.update({f"{name}_tonnes": "t" for name in self.destination_names})
        inflow, closing = self.bin_inflow_tonnes, self.bin_closing_tonnes
        for k, name in enumerate(self.stockpile_names):
            for what, x in (("inflow", inflow), ("closing", closing)):
                cols[f"{name}_{what}_tonnes"] = x[k].sum(axis=0).reshape(-1)
                units[f"{name}_{what}_tonnes"] = "t"
        return Table(cols, units=units)

    def __minetypes__(self) -> dict[str, Any]:
        return self.table().__minetypes__()

    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any:
        return self.table().__arrow_c_stream__(requested_schema)

    def to_pandas(self) -> Any:
        return self.table().to_pandas()

    def to_polars(self) -> Any:
        return self.table().to_polars()

    def to_pyarrow(self) -> Any:
        return self.table().to_pyarrow()

    def to_json(self) -> str:
        return self._inner.to_json()

    @staticmethod
    def from_json(data: str) -> StochasticScheduleResult:
        return StochasticScheduleResult(_ext._StochasticSchedule.from_json(data))

    def __reduce__(self) -> tuple[Any, ...]:
        return (StochasticScheduleResult.from_json, (self.to_json(),))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, StochasticScheduleResult) and self._inner == other._inner

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        mined = int(np.count_nonzero(self.period >= 0))
        return (
            f"StochasticScheduleResult({mined}/{self.num_units} units mined over {self.num_periods} periods "
            f"and {self.num_scenarios} scenarios, objective={self.objective:.6g}, "
            f"lp_upper_bound={self.lp_upper_bound:.6g}, method={self.method!r})"
        )


def _inputs(
    n: int,
    s: int,
    destinations: Sequence[Any],
    target_rows: Sequence[Any],
    block_model: Any,
    density_column: str,
    realizations: Mapping[str, Any] | None,
    tonnes: Any,
    domains: Any,
    domain_destinations: Mapping[int, Sequence[str]] | None,
    chunk_supplier: Any,
    scenario_probabilities: Any,
    stockpiles: Sequence[Any] = (),
) -> tuple[Any, ...]:
    """The realization arguments of the Rust call, checked and converted."""
    needed = _needed(destinations, target_rows, stockpiles)
    probs = (
        None if scenario_probabilities is None else _floats(scenario_probabilities, "scenario_probabilities")
    )
    if probs is not None and probs.shape != (s,):
        raise InvalidInput(f"scenario_probabilities has shape {probs.shape}; expected ({s},)")
    allowed = {int(k): [str(v) for v in vals] for k, vals in (domain_destinations or {}).items()}

    t_arr = None
    reals: dict[str, np.ndarray] = {}
    dom = None
    if chunk_supplier is not None:
        if any(x is not None for x in (block_model, realizations, tonnes, domains)):
            raise InvalidInput("pass chunk_supplier or block_model/realizations/tonnes/domains, not both")
        if not callable(chunk_supplier):
            raise InvalidInput("chunk_supplier must be a callable returning an iterable of RealizationChunk")
    else:
        model = None
        if block_model is not None:
            model = read_model(block_model)
            if model.n != n:
                raise InvalidInput(f"the block model has {model.n} cells; num_units is {n}")
            if tonnes is None:
                if model.units.get(density_column) not in _TONNES_PER_M3:
                    raise InvalidInput(
                        f"density column {density_column!r} is in {model.units[density_column]!r}; pass t/m3"
                    )
                rho = column(model, density_column, "density")
                # NaN or zero density marks air: zero tonnes.
                rho = np.where(np.isfinite(rho), rho, 0.0)
                if np.any(rho < 0):
                    raise InvalidInput("density must be >= 0")
                t_arr = rho * float(np.prod(model.size))
            elif isinstance(tonnes, str):
                t_arr = column(model, tonnes, "tonnes")
        if t_arr is None:
            if tonnes is None:
                raise InvalidInput("pass tonnes, a block_model with a density column, or a chunk_supplier")
            t_arr = _floats(tonnes, "tonnes")
            if t_arr.shape not in ((n,), (n, s)):
                raise InvalidInput(f"tonnes has shape {t_arr.shape}; expected ({n},) or ({n}, {s})")
        t_arr = np.ascontiguousarray(t_arr)
        given = dict(realizations or {})
        if model is not None:
            for name in needed:
                if name not in given and all(f"{name}_{k}" in model.columns for k in range(s)):
                    given[name] = [f"{name}_{k}" for k in range(s)]
        for name, values in given.items():
            reals[str(name)] = _per_scenario(model, values, n, s, f"realizations {name!r}")
        if domains is not None:
            dom = _per_scenario(model, domains, n, s, "domains", codes=True)

    return needed, probs, allowed, t_arr, reals, dom


def schedule_stochastic(
    num_units: int,
    num_scenarios: int,
    precedence_arcs: Any,
    horizon: _ext.Horizon,
    destinations: Sequence[_ext.DestinationRule],
    target_rows: Sequence[_ext.TargetDeviationRow],
    *,
    arc_lag_periods: Any = None,
    block_model: Any = None,
    density_column: str = "density",
    realizations: Mapping[str, Any] | None = None,
    tonnes: Any = None,
    domains: Any = None,
    domain_destinations: Mapping[int, Sequence[str]] | None = None,
    chunk_supplier: Callable[[], Iterable[RealizationChunk]] | None = None,
    scenario_probabilities: Any = None,
    stockpiles: Sequence[_ext.StockpileSpec] = (),
    scenarios: Sequence[int] | None = None,
    scenario_warnings: Sequence[tuple[int, str, str]] = (),
    period_cvar: _ext.PeriodCvarConfig | None = None,
    destination_stage: str = "recourse",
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
    """Schedule units (open-pit blocks or underground stopes) against equally indexed realizations.

    The extraction period of every unit is shared by all realizations (first stage). The
    destination of each mined unit, the target deviations, and the CVaR shortfalls adapt per
    realization (second stage). The schedule maximizes

    ``(1 - w) sum_{t,s} p_s CF_{t,s} + w sum_t CVaR_alpha(CF_t)``, with
    ``CF_{t,s} = delta_t sum_i v_{i,s} x_{i,t} - gamma_t sum_r (c+_r d+_{r,t,s} + c-_r d-_{r,t,s})``,

    where ``delta_t`` and ``gamma_t`` are the economic and geological-risk discount factors
    of ``horizon``, ``d+`` and ``d-`` the surplus and shortfall of each target row, and
    ``CVaR_alpha`` the lower-tail mean of the period cash flow (Rockafellar-Uryasev). The LP
    relaxation is solved by Bienstock-Zuckerberg decomposition with maximum-closure pricing,
    which streams the realizations in chunks of consecutive units and gives a certified upper
    bound. The LP schedule is rounded by TopoSort thresholds against the exact two-stage
    objective; when ``N * T <= exact_threshold_unit_periods`` the extensive-form MIP is then
    solved by branch and bound within a work budget, otherwise single-unit moves improve it.

    Parameters
    ----------
    num_units, num_scenarios
        N units and S realizations.
    precedence_arcs
        Integer array of shape (E, 2). Row ``(i, j)`` means unit ``i`` needs unit ``j`` mined in
        the same or an earlier period, or with ``arc_lag_periods`` at least ``1 + lag`` periods
        later.
    horizon
        Period lengths, the economic discount rate, and the geological-risk rate.
    destinations
        Destination rules. With recourse, each mined unit goes in each realization to the
        allowed destination of highest value; ties go to waste first, then to list order.
    target_rows
        Soft periodic targets.
    arc_lag_periods
        Non-negative integer lags of shape (E,), one per row of ``precedence_arcs``. With them,
        every arc is finish-to-start: unit ``i`` may be mined only in period ``t_j + 1 + lag``
        or later, as for an underground stope that waits for its neighbour's backfill to cure.
        A unit whose lagged chain ends past the horizon stays unmined.
    block_model
        A ``__minetypes__`` object of kind ``block_model`` (regular or masked) or ``grid``,
        or a mapping of the same keys, with N cells. The origin is the minimum corner of cell
        (0, 0, 0), x runs fastest, and 3D columns are shaped (nz, ny, nx). Lengths are metres.
        Its columns can supply ``tonnes`` (a column name), the density, and one column per
        scenario for ``realizations`` and ``domains``.
    density_column
        Density column of ``block_model`` in t/m3, used when ``tonnes`` is None.
    realizations
        Grade realizations keyed by attribute name: block-major arrays of shape (N, S) or,
        with a block model, a list of S column names.
    tonnes
        Unit tonnes, shape (N,) or (N, S), or a block model column name.
    domains
        Categorical domain codes, shape (N, S) or S column names; -1 or NaN is missing.
    domain_destinations
        Destinations each domain code may go to. Codes not listed (and missing codes) may go
        anywhere.
    chunk_supplier
        A callable returning a fresh iterable of :class:`RealizationChunk` on every call,
        covering units ``0..N`` in order; use it instead of ``realizations``, ``tonnes``, and
        ``domains`` to keep only one chunk in memory. It is called once per pass.
    scenario_probabilities
        Probabilities of the S realizations, each > 0, summing to 1 within 1e-9. None gives
        ``1 / S`` each.
    stockpiles
        Grade-binned stockpiles (:class:`StockpileSpec`) as second-stage recourse. Their bin edges
        are global: ``bin_edges``, or edges chosen by ``edge_method`` from every eligible grade of
        every realization, weighted by probability times tonnes. In each realization a mined unit
        joins the bin that holds its grade, in the first stockpile whose grade window holds it and
        whose reclaim destinations its domain allows. The LP relaxation carries, per realization,
        the diverted, reclaimed, and closing tonnes of every bin, valued at the bin's optimistic
        edges, so ``lp_upper_bound`` bounds the schedule with its stockpiles and the LP
        fractions see them. Once the periods are fixed, per realization, an LP sends a share of
        each bin's members mined in a period to the stockpile and reclaims it to the reclaim
        destinations, maximizing that realization's cash flow; reclaim is valued at the
        conservative bin edges. Needs ``destination_stage`` ``"recourse"`` or ``"both"`` and no
        CVaR floor.
    scenarios
        Input indices of the realizations to run on, in the order of the result. The
        probabilities, checked over all S, are renormalized on them.
    scenario_warnings
        ``(scenario, code, message)`` validation warnings of the input realizations, for example
        from a geostatistical store. The result's ``scenario_warnings`` keeps those of the
        realizations it used. Warnings never stop a run.
    period_cvar
        Weight, tail probability, and optional floors of the period cash-flow CVaR.
    destination_stage
        ``"recourse"`` (route per realization), ``"first_stage"`` (one destination per unit,
        best in expectation), or ``"both"`` (schedule with recourse and report the value of
        recourse information).
    chunk_blocks
        Units per realization chunk of the in-memory arrays.
    bz_rel_tol, bz_max_iters
        Stopping rule of the decomposition.
    alpha_points
        TopoSort thresholds in (0, 1].
    exact_threshold_unit_periods
        Solve the extensive-form MIP when ``N * T`` is at most this.
    node_limit
        Branch-and-bound node limit of the exact path, which also stops at a work budget
        proportional to ``N * T`` and is skipped when that budget is too small for the model.
    perturbations
        Seeded schedules the move search also starts from above the exact threshold.
    max_memory_bytes
        Memory budget. None uses 70% of the available RAM.
    seed
        Seed of the branch and bound tie-breaking and of the perturbations. The same seed
        gives bit-identical schedules for any thread count and any chunk size.

    Returns
    -------
    StochasticScheduleResult
        Periods, per-scenario destinations and cash flows, the period CVaR, and the LP bound.

    Raises
    ------
    InvalidInput
        Bad arrays, a non-finite realization (the message names the unit and scenario),
        probabilities that do not sum to 1, cyclic precedence, a memory budget too small, a
        repeated or out-of-range scenario index, a warning naming an unknown scenario, or
        stockpiles that reclaim to waste, repeat a name, or come with first-stage destinations
        or a CVaR floor.
    MissingColumn
        A destination, target row, or stockpile reads an attribute that is not among the
        realizations.
    InfeasibleSchedule
        No schedule found meets a CVaR floor.

    Examples
    --------
    >>> import minescheduling as ms
    >>> import numpy as np
    >>> h = ms.Horizon([1.0, 1.0], discount_rate=0.1)
    >>> mill = ms.DestinationRule("mill", "mill", metal_attribute="cu", recovery=0.9, net_price=20.0,
    ...                           processing_cost_per_t=5.0)
    >>> waste = ms.DestinationRule("waste", "waste", mining_cost_per_t=1.0)
    >>> rows = [ms.TargetDeviationRow("mining", "total_tonnes", upper=[100.0, 100.0], surplus_penalty=5.0)]
    >>> cu = np.array([[0.2, 0.6], [0.5, 0.9]])
    >>> res = ms.schedule_stochastic(2, 2, np.zeros((0, 2), dtype=np.int64), h, [mill, waste], rows,
    ...                              tonnes=[100.0, 100.0], realizations={"cu": cu})
    >>> res.period.tolist()
    [1, 0]
    """
    n, s = int(num_units), int(num_scenarios)
    if n < 1 or s < 1:
        raise InvalidInput("num_units and num_scenarios must be at least 1")
    arcs = np.asarray(precedence_arcs)
    if arcs.size == 0:
        arcs = np.zeros((0, 2), dtype=np.int64)
    if arcs.ndim != 2 or arcs.shape[1] != 2 or arcs.dtype.kind not in "iu":
        raise InvalidInput(f"precedence_arcs must be an integer array of shape (E, 2); got {arcs.shape}")
    arcs = np.ascontiguousarray(arcs, dtype=np.int64)
    lags = None
    if arc_lag_periods is not None:
        lags = np.asarray(arc_lag_periods)
        if lags.size == 0:
            lags = np.zeros(0, dtype=np.int64)
        if lags.ndim != 1 or lags.dtype.kind not in "iu" or len(lags) != len(arcs):
            raise InvalidInput(
                f"arc_lag_periods must be an integer array of shape ({len(arcs)},); got {lags.shape} {lags.dtype}"
            )
        if lags.size and lags.min() < 0:
            raise InvalidInput("arc_lag_periods must be >= 0")
        lags = np.ascontiguousarray(lags, dtype=np.int64)
    needed, probs, allowed, t_arr, reals, dom = _inputs(
        n,
        s,
        destinations,
        target_rows,
        block_model,
        density_column,
        realizations,
        tonnes,
        domains,
        domain_destinations,
        chunk_supplier,
        scenario_probabilities,
        stockpiles,
    )
    keep = None
    if scenarios is not None:
        idx = np.asarray(scenarios)
        if idx.ndim != 1 or (idx.size and idx.dtype.kind not in "iu") or (idx.size and idx.min() < 0):
            raise InvalidInput(f"scenarios must be non-negative integer indices; got {scenarios!r}")
        keep = [int(k) for k in idx]
    try:
        warns = [(int(k), str(code), str(msg)) for k, code, msg in scenario_warnings]
    except (TypeError, ValueError) as err:
        raise InvalidInput("scenario_warnings must be (scenario, code, message) tuples") from err
    if any(k < 0 for k, _, _ in warns):
        raise InvalidInput("scenario_warnings name a negative scenario index")
    inner = _ext._schedule_stochastic(
        n,
        s,
        arcs,
        lags,
        horizon,
        list(destinations),
        list(target_rows),
        t_arr,
        reals,
        dom,
        chunk_supplier,
        needed,
        None if probs is None else probs.tolist(),
        period_cvar,
        destination_stage,
        allowed,
        list(stockpiles),
        keep,
        warns,
        int(chunk_blocks),
        float(bz_rel_tol),
        int(bz_max_iters),
        [float(a) for a in alpha_points],
        int(exact_threshold_unit_periods),
        int(node_limit),
        int(perturbations),
        None if max_memory_bytes is None else int(max_memory_bytes),
        int(seed),
    )
    return StochasticScheduleResult(inner)


def evaluate_fixed_schedule(
    period: Any,
    num_scenarios: int,
    horizon: _ext.Horizon,
    destinations: Sequence[_ext.DestinationRule],
    target_rows: Sequence[_ext.TargetDeviationRow],
    *,
    block_model: Any = None,
    density_column: str = "density",
    realizations: Mapping[str, Any] | None = None,
    tonnes: Any = None,
    domains: Any = None,
    domain_destinations: Mapping[int, Sequence[str]] | None = None,
    chunk_supplier: Callable[[], Iterable[RealizationChunk]] | None = None,
    scenario_probabilities: Any = None,
    stockpiles: Sequence[_ext.StockpileSpec] = (),
    period_cvar: _ext.PeriodCvarConfig | None = None,
    destination_stage: str = "recourse",
    chunk_blocks: int = 8192,
    max_memory_bytes: int | None = None,
) -> StochasticScheduleResult:
    """Replay a fixed extraction schedule on realizations and report its second stage.

    The period of every unit stays as given. In each realization the mined units go to their
    best allowed destination, and the result holds per period and scenario the tonnes, metal,
    target deviations, and discounted cash flow, as :func:`schedule_stochastic` reports them.
    Pass the period of a :class:`StochasticScheduleResult` and the inputs that built it to get
    its cash flows back. Pass the period of :func:`schedule_openpit_dbs` or of a schedule built
    on the mean grades to compare it with the stochastic schedule on the same realizations.
    :func:`summarize_period_schedule` turns the result into a risk profile per period.

    Precedence is not checked. Automatic penalties come from these realizations, so give every
    target row explicit penalties when you compare schedules built on other inputs.

    Parameters
    ----------
    period
        Zero-based extraction period of each unit, -1 when unmined, integer array of shape (N,).
    num_scenarios
        S realizations.
    horizon, destinations, target_rows
        As in :func:`schedule_stochastic`.
    block_model, density_column, realizations, tonnes, domains, domain_destinations
        The realizations, as in :func:`schedule_stochastic`, with N units.
    chunk_supplier, scenario_probabilities, period_cvar, destination_stage
        As in :func:`schedule_stochastic`.
    stockpiles
        Grade-binned stockpiles (:class:`StockpileSpec`). Each realization's stockpile LP of
        :func:`schedule_stochastic` runs on the given periods, so the schedule of a result with
        stockpiles, replayed with the same stockpiles, returns its cash flows and bin flows.
    chunk_blocks
        Units per realization chunk of the in-memory arrays.
    max_memory_bytes
        Memory budget. None uses 70% of the available RAM.

    Returns
    -------
    StochasticScheduleResult
        The report of the fixed schedule. ``method`` is ``"fixed"``; ``lp_upper_bound``,
        ``master_lower_bound``, the gaps, and ``toposort_threshold`` are NaN; ``lp_fractions``
        holds the 0/1 cumulative extraction of ``period``. A period CVaR below its floor gives a
        ``cvar_floor`` warning.

    Raises
    ------
    InvalidInput
        A period outside [-1, T) or of the wrong length, bad arrays, a non-finite realization,
        probabilities that do not sum to 1, or stockpiles that :func:`schedule_stochastic`
        rejects.
    MissingColumn
        A destination, target row, or stockpile reads an attribute that is not among the
        realizations.

    Examples
    --------
    >>> import minescheduling as ms
    >>> import numpy as np
    >>> h = ms.Horizon([1.0, 1.0], discount_rate=0.1)
    >>> mill = ms.DestinationRule("mill", "mill", metal_attribute="cu", recovery=0.9, net_price=20.0,
    ...                           processing_cost_per_t=5.0)
    >>> waste = ms.DestinationRule("waste", "waste", mining_cost_per_t=1.0)
    >>> rows = [ms.TargetDeviationRow("mining", "total_tonnes", upper=[100.0, 100.0], surplus_penalty=5.0)]
    >>> cu = np.array([[0.2, 0.6], [0.5, 0.9]])
    >>> kw = {"tonnes": [100.0, 100.0], "realizations": {"cu": cu}}
    >>> res = ms.schedule_stochastic(2, 2, np.zeros((0, 2), dtype=np.int64), h, [mill, waste], rows, **kw)
    >>> fixed = ms.evaluate_fixed_schedule(res.period, 2, h, [mill, waste], rows, **kw)
    >>> bool(np.array_equal(fixed.period_cash_flow_by_scenario, res.period_cash_flow_by_scenario))
    True
    """
    p = np.asarray(period)
    if p.ndim != 1 or p.size == 0 or p.dtype.kind not in "iu":
        raise InvalidInput(
            f"period must be a non-empty 1D integer array; got shape {p.shape}, dtype {p.dtype}"
        )
    t = horizon.num_periods
    if p.min() < -1 or p.max() >= t:
        raise InvalidInput(f"period values must lie in [-1, {t}); got {int(p.min())} to {int(p.max())}")
    n, s = int(p.size), int(num_scenarios)
    if s < 1:
        raise InvalidInput("num_scenarios must be at least 1")
    needed, probs, allowed, t_arr, reals, dom = _inputs(
        n,
        s,
        destinations,
        target_rows,
        block_model,
        density_column,
        realizations,
        tonnes,
        domains,
        domain_destinations,
        chunk_supplier,
        scenario_probabilities,
        stockpiles,
    )
    inner = _ext._evaluate_fixed_schedule(
        n,
        s,
        [int(x) for x in p],
        horizon,
        list(destinations),
        list(target_rows),
        t_arr,
        reals,
        dom,
        chunk_supplier,
        needed,
        None if probs is None else probs.tolist(),
        period_cvar,
        destination_stage,
        allowed,
        list(stockpiles),
        int(chunk_blocks),
        None if max_memory_bytes is None else int(max_memory_bytes),
    )
    return StochasticScheduleResult(inner)
