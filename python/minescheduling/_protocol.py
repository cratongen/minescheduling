"""Block input from the __minetypes__ protocol or NumPy arrays."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np

from minescheduling._validate import as_floats
from minescheduling.errors import InvalidInput

PROTOCOL = 1
# Density units that give tonnes from cubic metres without a factor.
_TONNES_PER_M3 = {None, "t/m3", "t/m^3", "t/m³", "g/cm3", "g/cm^3", "g/cm³", "g/cc"}


class Model(NamedTuple):
    origin: np.ndarray
    size: np.ndarray
    count: tuple[int, int, int]
    index: np.ndarray | None
    n: int
    shape: tuple[int, int, int] | None
    columns: Mapping[str, Any]
    units: Mapping[str, Any]
    crs: Any
    raw: Mapping[str, Any]


class Blocks(NamedTuple):
    coords: np.ndarray
    tonnes: np.ndarray
    attributes: dict[str, np.ndarray]
    model: Model | None


def protocol_dict(obj: Any) -> Mapping[str, Any] | None:
    """The ``__minetypes__`` dict of ``obj``, or None when ``obj`` does not carry the protocol."""
    if not hasattr(type(obj), "__minetypes__"):
        return None
    d = obj.__minetypes__()
    if not isinstance(d, Mapping):
        raise InvalidInput("__minetypes__() must return a dict")
    if d.get("protocol") != PROTOCOL:
        raise InvalidInput(
            f"__minetypes__ protocol {d.get('protocol')!r} is not supported; minescheduling reads {PROTOCOL}"
        )
    return d


def table_columns(
    obj: Any, what: str, kinds: tuple[str, ...] = ("table",), *, allow_mapping: bool = False
) -> tuple[dict[str, Any], Mapping[str, Any]]:
    """Columns and the protocol dict of a protocol object (or mapping) of one of ``kinds``."""
    d = protocol_dict(obj)
    if d is None and allow_mapping and isinstance(obj, Mapping):
        d = obj
    expected = " or ".join(map(repr, kinds))
    if d is None:
        raise InvalidInput(f"{what} must carry __minetypes__ (kind {expected})")
    if d.get("kind") not in kinds:
        raise InvalidInput(f"{what} has kind {d.get('kind')!r}; expected {expected}")
    return dict(d.get("columns") or {}), d


def attribute_source(
    attributes: Any, *, what: str = "attributes", model: Model | None = None
) -> dict[str, Any]:
    if attributes is None:
        return {}
    d = protocol_dict(attributes)
    if d is not None:
        if d.get("kind") != "table":
            raise InvalidInput(f"{what} of kind {d.get('kind')!r} are not a table")
        if model is not None and d.get("crs") is not None and model.crs is not None and d["crs"] != model.crs:
            raise InvalidInput(
                f"{what} table CRS {d['crs']!r} differs from the block model CRS {model.crs!r}"
            )
        return {k: v for k, v in (d.get("columns") or {}).items() if np.asarray(v).dtype.kind in "iuf"}
    if isinstance(attributes, Mapping):
        return dict(attributes)
    raise InvalidInput(f"{what} must be a mapping of arrays or a kind 'table' object; got {type(attributes)}")


def _triple(d: Mapping[str, Any], key: str, default: Any = None) -> np.ndarray:
    if d.get(key) is None:
        if default is None:
            raise InvalidInput(f"the block model has no {key!r}")
        return np.asarray(default, dtype=np.float64)
    value = np.asarray(d[key])
    if value.shape != (3,) or value.dtype.kind not in "iuf":
        raise InvalidInput(f"{key!r} must be 3 numbers; got {d[key]!r}")
    return value


def read_model(model: Any) -> Model:
    """Geometry and columns of a protocol block model or grid, or of a mapping of the same keys.

    The origin is the minimum corner of cell (0, 0, 0), x runs fastest, and 3D columns are
    shaped (nz, ny, nx). Lengths are metres.
    """
    d = protocol_dict(model)
    from_proto = d is not None
    if not from_proto:
        if not isinstance(model, Mapping):
            raise InvalidInput(
                f"{type(model).__name__} is not a block model: pass an object with __minetypes__ "
                "or a mapping with origin, size, and count"
            )
        d = model
    kind = d.get("kind")
    if kind not in (("block_model", "grid") if from_proto else (None, "block_model", "grid")):
        raise InvalidInput(f"kind {kind!r} is not a block model; pass kind 'block_model' or 'grid'")
    default_layout = "regular" if (from_proto or d.get("index") is None) else "masked"
    layout = "regular" if kind == "grid" else d.get("layout", default_layout)
    if layout == "subblocked":
        raise InvalidInput(
            "minescheduling reads regular and masked block models; regularise a sub-blocked model"
        )
    if layout not in ("regular", "masked"):
        raise InvalidInput(f"block model layout {layout!r} is not 'regular' or 'masked'")
    if d.get("length_unit") not in (None, "m"):
        raise InvalidInput(f"block model lengths must be metres; length_unit is {d.get('length_unit')!r}")

    origin, size = _triple(d, "origin").astype(np.float64), _triple(d, "size").astype(np.float64)
    rotation = _triple(d, "rotation", (0.0, 0.0, 0.0)).astype(np.float64)
    if np.any(rotation != 0.0):
        raise InvalidInput(f"rotated block models are not supported; rotation is {tuple(rotation.tolist())}")
    if not np.all(np.isfinite(origin)) or not np.all(np.isfinite(size) & (size > 0)):
        raise InvalidInput("origin must be finite and size positive")
    count = _triple(d, "count")
    if count.dtype.kind == "f" and not np.all(np.isfinite(count) & (count == np.round(count))):
        raise InvalidInput(f"count must be whole numbers; got {d['count']!r}")
    if np.any(count < 1) or np.any(count > np.iinfo(np.uint32).max):
        raise InvalidInput(f"count must be in [1, 2**32); got {d['count']!r}")
    nx, ny, nz = (int(c) for c in count)

    index = None
    if layout == "masked":
        raw = d.get("index")
        if raw is None:
            raise InvalidInput("a masked block model needs 'index'")
        raw = np.asarray(raw)
        if raw.ndim != 1 or raw.dtype.kind not in "iu" or (raw.size and raw.min() < 0):
            raise InvalidInput("masked 'index' must be a 1D array of non-negative integers")
        if raw.size and raw.max() >= nx * ny * nz:
            raise InvalidInput("masked 'index' names cells outside the grid")
        index = np.ascontiguousarray(raw, dtype=np.uint64)
        n, shape = len(index), None
    else:
        n, shape = nx * ny * nz, (nz, ny, nx)
    return Model(
        origin,
        size,
        (nx, ny, nz),
        index,
        n,
        shape,
        d.get("columns") or {},
        d.get("units") or {},
        d.get("crs"),
        d,
    )


def centroids(m: Model) -> np.ndarray:
    nx, ny, nz = m.count
    if m.index is None:
        xs = m.origin[0] + (np.arange(nx, dtype=np.float64) + 0.5) * m.size[0]
        ys = m.origin[1] + (np.arange(ny, dtype=np.float64) + 0.5) * m.size[1]
        zs = m.origin[2] + (np.arange(nz, dtype=np.float64) + 0.5) * m.size[2]
        out = np.empty((nz, ny, nx, 3), dtype=np.float64)
        out[..., 0] = xs[None, None, :]
        out[..., 1] = ys[None, :, None]
        out[..., 2] = zs[:, None, None]
        return out.reshape(m.n, 3)
    cell = m.index.astype(np.int64)
    return m.origin + (np.stack([cell % nx, (cell // nx) % ny, cell // (nx * ny)], axis=1) + 0.5) * m.size


def raw_column(m: Model, value: Any, what: str) -> np.ndarray:
    """Resolve a named column of ``m`` (or an array) to a 1D array of length N without casting."""
    if isinstance(value, str):
        if value not in m.columns:
            names = ", ".join(map(repr, m.columns)) or "none"
            raise InvalidInput(f"{what} column {value!r} is not on the block model (columns: {names})")
        value = m.columns[value]
    arr = np.asarray(value)
    if m.shape is not None and arr.shape == m.shape:
        arr = arr.reshape(-1)
    if arr.shape != (m.n,):
        want = f"({m.n},)" if m.shape is None else f"({m.n},) or {m.shape}"
        raise InvalidInput(f"{what} has shape {arr.shape}; the block model needs {want}")
    return arr


def column(m: Model, value: Any, what: str) -> np.ndarray:
    """A named column of ``m``, or an array, as a float64 array of length N."""
    return as_floats(raw_column(m, value, what), what)


def tonnes_from_density(m: Model, density_column: str) -> np.ndarray:
    if m.units.get(density_column) not in _TONNES_PER_M3:
        raise InvalidInput(f"density column {density_column!r} is in {m.units[density_column]!r}; pass t/m3")
    rho = column(m, density_column, "density")
    if np.any(np.isinf(rho)):
        raise InvalidInput("density must be finite (use NaN or 0 for air)")
    # NaN or zero density marks air: zero tonnes.
    rho = np.where(np.isnan(rho), 0.0, rho)
    if np.any(rho < 0):
        raise InvalidInput("density must be >= 0")
    return rho * float(np.prod(m.size))


def needed_attributes(
    destinations: Sequence[Any] = (),
    capacities: Sequence[Any] = (),
    *,
    stockpiles: Sequence[Any] = (),
    blending: Sequence[Any] = (),
    limits: Sequence[Any] = (),
    targets: Sequence[Any] = (),
    target_rows: Sequence[Any] = (),
) -> list[str]:
    names = [d.metal_attribute for d in destinations if d.metal_attribute is not None]
    names += [c.target.split(":", 1)[1] for c in capacities if c.target.startswith("metal:")]
    names += [s.binning_attribute for s in stockpiles] + [b.attribute for b in blending]
    names += [
        lim.target.split(":", 1)[1] if lim.target.startswith("attribute:") else lim.target
        for lim in limits
        if lim.target.startswith("attribute:") or lim.target in ("dev_metres", "backfill_m3")
    ]
    for tg in targets:
        names.extend(tg.target_metal)
    for r in target_rows:
        parts = r.kind.split(":", 2)
        if parts[0] in ("metal", "attribute"):
            names.append(parts[1])
        elif parts[0] == "grade":
            names.append(parts[2])
    return list(dict.fromkeys(names))


def read_blocks(
    *,
    block_model: Any,
    density_column: str,
    coords: Any,
    tonnes: Any,
    attributes: Any,
    needed: Sequence[str],
    need_coords: bool = True,
) -> Blocks:
    """Centroids, tonnes, and attribute columns from a block model or from raw arrays."""
    if block_model is not None:
        m = read_model(block_model)
        if coords is not None:
            raise InvalidInput("pass block_model or coords, not both")
        t = tonnes_from_density(m, density_column) if tonnes is None else column(m, tonnes, "tonnes")
        attrs = {
            name: column(m, values, f"attribute {name!r}")
            for name, values in attribute_source(attributes, model=m).items()
        }
        for name in needed:
            if name not in attrs and name in m.columns:
                attrs[name] = column(m, name, f"attribute {name!r}")
        air = t == 0
        for name, values in attrs.items():
            if np.any(np.isinf(values)):
                raise InvalidInput(f"attribute {name!r} must be finite (use NaN for air)")
        if air.any():
            attrs = {name: np.where(air & np.isnan(values), 0.0, values) for name, values in attrs.items()}
        xyz = centroids(m) if need_coords else np.empty((0, 3), dtype=np.float64)
        return Blocks(xyz, t, attrs, m)

    if coords is None or tonnes is None:
        raise InvalidInput("pass block_model, or both coords and tonnes")
    xyz = as_floats(coords, "coords")
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise InvalidInput(f"coords must have shape (N, 3); got {xyz.shape}")
    t = as_floats(tonnes, "tonnes", shape=(len(xyz),))
    attrs = {
        str(name): as_floats(values, f"attribute {name!r}", shape=t.shape)
        for name, values in attribute_source(attributes).items()
    }
    return Blocks(xyz, t, attrs, None)


def lattice(coords: np.ndarray) -> tuple[tuple[int, int, int], tuple[float, float, float], np.ndarray]:
    """Parent grid count, block size, and linear cell index of centroids on a regular lattice."""
    coords = as_floats(coords, "coords", ndim=2, finite=True)
    if coords.shape[1] != 3 or coords.shape[0] == 0:
        raise InvalidInput(f"coords must be a non-empty (N, 3) array; got {coords.shape}")
    count, size, ijk = [], [], []
    for axis in range(3):
        u = np.unique(coords[:, axis])
        if len(u) == 1:
            count.append(1)
            size.append(1.0)
            ijk.append(np.zeros(len(coords), dtype=np.int64))
            continue
        step = float(np.min(np.diff(u)))
        if not np.isfinite(step) or step <= 0.0:
            raise InvalidInput(
                f"centroids are not on a regular lattice along axis {'xyz'[axis]}; pass grid_dims and block_size"
            )
        k = (coords[:, axis] - u[0]) / step
        rk = np.round(k)
        if not np.all(np.isfinite(k)) or np.any(np.abs(k - rk) > 1e-6):
            raise InvalidInput(
                f"centroids are not on a regular lattice along axis {'xyz'[axis]}; pass grid_dims and block_size"
            )
        count.append(int(rk.max()) + 1)
        size.append(step)
        ijk.append(rk.astype(np.int64))
    nx, ny, _ = count
    index = ijk[0] + nx * (ijk[1] + ny * ijk[2])
    if len(np.unique(index)) != len(index):
        raise InvalidInput("two blocks share a lattice cell")
    return (count[0], count[1], count[2]), (size[0], size[1], size[2]), index.astype(np.uint64)
