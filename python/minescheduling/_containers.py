"""Result containers: a protocol kind ``table``, shared wrapper bases, and the open-pit schedule."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from minescheduling import _minescheduling as _ext
from minescheduling._protocol import PROTOCOL, read_model
from minescheduling.errors import InvalidInput


class _RustWrapper:
    """Base for Python wrappers around a Rust extension object stored in ``_inner``."""

    __slots__ = ("_inner",)
    _inner_type: type[Any]

    def __init__(self, inner: Any) -> None:
        if not isinstance(inner, self._inner_type):
            raise InvalidInput(f"{type(self).__name__} wraps an internal {self._inner_type.__name__}")
        self._inner = inner

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self).from_json, (self.to_json(),))

    def __eq__(self, other: object) -> bool:
        return type(self) is type(other) and self._inner == other._inner

    __hash__ = None  # type: ignore[assignment]


class _TableView:
    """Protocol kind ``table`` and Arrow/DataFrame exports through :meth:`table`."""

    __slots__ = ()

    def table(self) -> Table:
        raise NotImplementedError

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


class _ForwardingTableView(_TableView, _RustWrapper):
    """Wrapper that forwards public attributes straight to ``_inner``."""

    __slots__ = ()

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, "_inner"), name)


def _has_writable_base(arr: np.ndarray) -> bool:
    cur: Any = arr
    while isinstance(cur, np.ndarray):
        if cur.flags.writeable:
            return True
        cur = cur.base
    return False


class Table:
    """Equal-length named columns, protocol kind ``table``. Columns are read-only."""

    __slots__ = ("_columns", "_units")

    def __init__(self, columns: Mapping[str, Any], *, units: Mapping[str, str] | None = None) -> None:
        cols: dict[str, np.ndarray] = {}
        rows = None
        for name, values in columns.items():
            src = np.asarray(values)
            if src.ndim != 1:
                raise InvalidInput(f"column {name!r} is not 1D")
            if rows is None:
                rows = len(src)
            elif len(src) != rows:
                raise InvalidInput(f"column {name!r} has {len(src)} rows; the table has {rows}")
            arr = src.copy() if _has_writable_base(src) else src.view()
            arr.flags.writeable = False
            cols[str(name)] = arr
        units = dict(units or {})
        unknown = set(units) - set(cols)
        if unknown:
            raise InvalidInput(f"units name columns the table lacks: {sorted(unknown)}")
        self._columns = cols
        self._units = units

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(self._columns)

    @property
    def units(self) -> dict[str, str]:
        return dict(self._units)

    def __len__(self) -> int:
        return len(next(iter(self._columns.values()))) if self._columns else 0

    def __getitem__(self, name: str) -> np.ndarray:
        return self._columns[name]

    def __repr__(self) -> str:
        return f"Table({len(self)} rows, columns={list(self._columns)})"

    def __minetypes__(self) -> dict[str, Any]:
        return {
            "protocol": PROTOCOL,
            "kind": "table",
            "columns": dict(self._columns),
            "units": dict(self._units),
            "categories": {},
            "crs": None,
            "length_unit": None,
        }

    def to_pandas(self) -> Any:
        import pandas as pd

        return pd.DataFrame(self._columns)

    def to_polars(self) -> Any:
        import polars as pl

        return pl.DataFrame(self._columns)

    def to_pyarrow(self) -> Any:
        import pyarrow as pa

        fields = [
            pa.field(
                name,
                pa.string() if arr.dtype.kind in ("U", "S") else pa.from_numpy_dtype(arr.dtype),
                metadata={"unit": self._units[name]} if name in self._units else None,
            )
            for name, arr in self._columns.items()
        ]
        return pa.table(list(self._columns.values()), schema=pa.schema(fields))

    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any:
        return self.to_pyarrow().__arrow_c_stream__(requested_schema)


_OPENPIT_COLS = ("x", "y", "z", "tonnes", "value", "period", "destination", "expected_extraction_time")


class OpenPitScheduleResult(_TableView, _RustWrapper):
    """A block or panel schedule, its LP relaxation bound, and per-block report columns.

    The object is protocol kind ``table`` with one row per block: ``x``, ``y``, ``z``,
    ``tonnes``, ``value``, ``period`` (-1 unmined), ``destination`` (-1 unmined),
    ``expected_extraction_time``, and the attribute columns.
    """

    __slots__ = ()
    _inner_type = _ext._OpenPitSchedule

    @property
    def num_blocks(self) -> int:
        return self._inner.num_blocks

    @property
    def num_periods(self) -> int:
        return self._inner.num_periods

    @property
    def horizon(self) -> _ext.Horizon:
        return self._inner.horizon

    @property
    def coords(self) -> np.ndarray:
        """Block centroids, shape (N, 3)."""
        return self._inner.coords

    @property
    def x(self) -> np.ndarray:
        return self._inner.coords[:, 0]

    @property
    def y(self) -> np.ndarray:
        return self._inner.coords[:, 1]

    @property
    def z(self) -> np.ndarray:
        return self._inner.coords[:, 2]

    @property
    def tonnes(self) -> np.ndarray:
        return self._inner.tonnes

    @property
    def value(self) -> np.ndarray:
        """Undiscounted block value at its best destination."""
        return self._inner.value

    @property
    def period(self) -> np.ndarray:
        """Zero-based mining period, -1 for unmined blocks."""
        return self._inner.period

    @property
    def destination(self) -> np.ndarray:
        """Index into ``destination_names``, -1 for unmined blocks."""
        return self._inner.destination

    @property
    def destination_names(self) -> list[str]:
        return self._inner.destination_names

    @property
    def attribute_names(self) -> list[str]:
        return self._inner.attribute_names

    def attribute(self, name: str) -> np.ndarray:
        return self._inner.attribute(name)

    @property
    def lp_fractions(self) -> np.ndarray:
        """Cumulative LP fraction mined by the end of each period, shape (N, T)."""
        return self._inner.lp_fractions

    @property
    def expected_extraction_time(self) -> np.ndarray:
        """``1 + sum_t (1 - y_lp[i, t])``, in [1, T + 1]."""
        return self._inner.expected_extraction_time

    @property
    def npv(self) -> float:
        return self._inner.npv

    @property
    def lp_upper_bound(self) -> float:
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
    def method(self) -> str:
        """``"exact"``, ``"exact_node_limit"``, or ``"heuristic"``."""
        return self._inner.method

    @property
    def mip_status(self) -> str | None:
        return self._inner.mip_status

    @property
    def toposort_threshold(self) -> float:
        """The winning ``alpha_points`` threshold, 0 when a list schedule won the rounding."""
        return self._inner.toposort_threshold

    @property
    def seed(self) -> int:
        return self._inner.seed

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*_OPENPIT_COLS, *self.attribute_names)))

    def table(self) -> Table:
        """The per-block columns as a :class:`Table`."""
        inner = self._inner
        coords = inner.coords
        cols: dict[str, Any] = {
            "x": coords[:, 0],
            "y": coords[:, 1],
            "z": coords[:, 2],
            "tonnes": inner.tonnes,
            "value": inner.value,
            "period": inner.period,
            "destination": inner.destination,
            "expected_extraction_time": inner.expected_extraction_time,
        }
        for name in inner.attribute_names:
            cols.setdefault(name, inner.attribute(name))
        return Table(cols, units={"x": "m", "y": "m", "z": "m", "tonnes": "t"})

    def period_table(self) -> Table:
        """Per-period tonnes and metal by destination, cash flow, and discounted cash flow."""
        return Table({"period": np.array(self.horizon.labels), **self._inner.summary()})

    def verify_balance(self) -> float:
        """Check mass and metal balance across periods and destinations; returns the worst relative error.

        Raises
        ------
        SolverError
            When a period's destination totals differ from its mined totals by more than
            1e-9 relative.
        """
        return self._inner.verify_balance()

    def to_pandas(self) -> Any:
        return self.table().to_pandas()

    def to_polars(self) -> Any:
        return self.table().to_polars()

    def to_pyarrow(self) -> Any:
        return self.table().to_pyarrow()

    def to_block_model(self, base: Any) -> dict[str, Any]:
        """A new block model dict with ``period``, ``destination``, and ``expected_extraction_time`` columns.

        Parameters
        ----------
        base
            The block model the schedule was built from (protocol object or mapping). It is
            left unchanged.

        Returns
        -------
        dict
            A shallow copy of ``base``'s protocol dict, kind ``block_model``, whose
            columns add the three schedule columns, shaped (nz, ny, nx) for regular models.
        """
        m = read_model(base)
        if m.n != self.num_blocks:
            raise InvalidInput(f"base has {m.n} blocks; the schedule has {self.num_blocks}")
        out = {
            **m.raw,
            "protocol": m.raw.get("protocol", PROTOCOL),
            "kind": "block_model",
            "layout": m.raw.get("layout", "regular" if m.index is None else "masked"),
        }
        cols = dict(m.columns)
        for name in ("period", "destination", "expected_extraction_time"):
            arr = np.array(getattr(self, name))
            cols[name] = arr.reshape(m.shape) if m.shape is not None else arr
        out["columns"] = cols
        return out

    def to_json(self) -> str:
        return self._inner.to_json()

    @staticmethod
    def from_json(data: str) -> OpenPitScheduleResult:
        return OpenPitScheduleResult(_ext._OpenPitSchedule.from_json(data))

    def __repr__(self) -> str:
        mined = int(np.count_nonzero(self.period >= 0))
        return (
            f"OpenPitScheduleResult({mined}/{self.num_blocks} blocks mined over {self.num_periods} periods, "
            f"npv={self.npv:.6g}, lp_upper_bound={self.lp_upper_bound:.6g}, method={self.method!r})"
        )
