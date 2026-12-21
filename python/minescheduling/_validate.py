"""Shared argument and array validators for the Python front end."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from minescheduling.errors import InvalidInput

NO_ARCS = np.zeros((0, 2), dtype=np.int64)


def check_instance(value: Any, cls: type, what: str, *, label: str | None = None) -> Any:
    if not isinstance(value, cls):
        raise InvalidInput(f"{what} must be {label or f'a {cls.__name__}'}; got {type(value).__name__}")
    return value


def check_list(values: Sequence[Any], cls: type, what: str) -> list[Any]:
    out = list(values)
    for v in out:
        if not isinstance(v, cls):
            raise InvalidInput(f"{what} must hold {cls.__name__} objects; got {type(v).__name__}")
    return out


def check_bool(value: Any, what: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise InvalidInput(f"{what} must be a bool; got {value!r}")
    return bool(value)


def check_int(value: Any, what: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        kind = "a non-negative integer" if minimum == 0 else f"an integer >= {minimum}"
        raise InvalidInput(f"{what} must be {kind}; got {value!r}")
    return int(value)


def check_opt_int(value: int | None, what: str, *, minimum: int = 0) -> int | None:
    return None if value is None else check_int(value, what, minimum=minimum)


def as_floats(
    values: Any,
    what: str,
    *,
    ndim: int | tuple[int, ...] | None = None,
    shape: tuple[int, ...] | None = None,
    finite: bool = False,
    non_neg: bool = False,
) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype.kind not in "iuf":
        raise InvalidInput(f"{what} must be numeric; got dtype {arr.dtype}")
    arr = np.ascontiguousarray(arr, dtype=np.float64)
    if ndim is not None:
        ndims = (ndim,) if isinstance(ndim, int) else ndim
        if arr.ndim not in ndims:
            raise InvalidInput(f"{what} must be {' or '.join(f'{d}D' for d in ndims)}; got shape {arr.shape}")
    if shape is not None and arr.shape != shape:
        raise InvalidInput(f"{what} has shape {arr.shape}; expected {shape}")
    if finite and np.any(~np.isfinite(arr)):
        raise InvalidInput(f"{what} must be finite")
    if non_neg and np.any(arr < 0):
        raise InvalidInput(f"{what} must be >= 0")
    return arr


def _check_int_bounds(arr: np.ndarray, dtype: Any, what: str) -> tuple[int, int]:
    lo, hi = int(arr.min()), int(arr.max())
    info = np.iinfo(dtype)
    if lo < int(info.min) or hi > int(info.max):
        raise InvalidInput(f"{what} values [{lo}, {hi}] do not fit in {np.dtype(dtype).name}")
    return lo, hi


def as_ints(
    values: Any,
    what: str,
    *,
    shape: tuple[int, ...] | None = None,
    dtype: Any = np.int64,
    min_val: int | None = None,
    allow_empty: bool = True,
) -> np.ndarray:
    if isinstance(values, (list, tuple)) and len(values) == 0:
        arr = np.zeros(0, dtype=dtype)
    else:
        arr = np.asarray(values)
    if (not allow_empty and arr.size == 0) or arr.ndim != 1:
        raise InvalidInput(f"{what} must be a 1D integer array; got shape {arr.shape}, dtype {arr.dtype}")
    if shape is not None and arr.shape != shape:
        raise InvalidInput(f"{what} must be an integer array of shape {shape}; got {arr.shape} {arr.dtype}")
    if arr.dtype.kind not in "iu":
        raise InvalidInput(f"{what} must be an integer array; got dtype {arr.dtype}")
    if arr.size:
        lo, _ = _check_int_bounds(arr, dtype, what)
        if min_val is not None and lo < min_val:
            raise InvalidInput(
                f"{what} must be non-negative" if min_val == 0 else f"{what} must be >= {min_val}"
            )
    return np.ascontiguousarray(arr, dtype=dtype)


def as_arcs(arcs: Any, what: str = "precedence_arcs", *, n: int | None = None) -> np.ndarray:
    if arcs is None or (isinstance(arcs, (list, tuple)) and len(arcs) == 0):
        return NO_ARCS
    arr = np.asarray(arcs)
    if arr.shape == (0,) and arr.dtype.kind in "iu":
        return NO_ARCS
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.dtype.kind not in "iu":
        raise InvalidInput(f"{what} must be an integer array of shape (E, 2); got {arr.shape} {arr.dtype}")
    if arr.size == 0:
        return NO_ARCS
    lo, hi = _check_int_bounds(arr, np.int64, what)
    if n is not None and (lo < 0 or hi >= n):
        raise InvalidInput(f"{what} name blocks outside [0, {n})")
    return np.ascontiguousarray(arr, dtype=np.int64)


def as_mask(
    values: Any,
    what: str,
    shape: tuple[int, ...],
    *,
    allow_01: bool = False,
    reshape_from: tuple[int, ...] | None = None,
) -> np.ndarray:
    arr = np.asarray(values)
    if reshape_from is not None and arr.shape == reshape_from:
        arr = arr.reshape(-1)
    if allow_01 and arr.dtype.kind in "iu" and arr.size and not np.isin(arr, (0, 1)).all():
        raise InvalidInput(f"{what} must be boolean (or 0/1 integers)")
    if arr.dtype.kind not in ("biu" if allow_01 else "b") or arr.shape != shape:
        raise InvalidInput(f"{what} must be a boolean array of shape {shape}; got {arr.shape} {arr.dtype}")
    return np.ascontiguousarray(arr, dtype=bool)


def as_codes(values: Any, what: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype.kind == "f":
        missing = ~np.isfinite(arr)
        if np.any(arr[~missing] != np.round(arr[~missing])):
            raise InvalidInput(f"{what} must be integer codes")
        arr = np.where(missing, -1, arr)
        if arr.size and (float(arr.min()) < -(2**31) or float(arr.max()) >= 2**31):
            raise InvalidInput(f"{what} do not fit in int32")
    elif arr.dtype.kind in "iu":
        if arr.size:
            _check_int_bounds(arr, np.int32, what)
    else:
        raise InvalidInput(f"{what} must be integer codes; got dtype {arr.dtype}")
    return np.ascontiguousarray(arr, dtype=np.int32)
