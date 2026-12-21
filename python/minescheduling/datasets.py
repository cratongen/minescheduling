"""Seeded synthetic block models and precedence patterns for examples and tests."""

from __future__ import annotations

from typing import Any

import numpy as np

from minescheduling._protocol import PROTOCOL
from minescheduling.errors import InvalidInput


def synthetic_section(
    nx: int,
    nz: int,
    *,
    ny: int = 1,
    seed: int = 0,
    block_size: tuple[float, float, float] = (10.0, 10.0, 10.0),
    density: float = 2.7,
    mean_grade: float = 0.6,
    grade_sigma: float = 0.6,
) -> dict[str, Any]:
    """A seeded regular block model dict with ``density`` (t/m3) and ``cu`` (%) columns.

    Grades are lognormal with a higher mean at depth near the middle of the section, so
    the best ore lies under waste and a pit must strip to reach it.

    Parameters
    ----------
    nx, nz, ny
        Number of blocks along x, z, and y.
    seed
        Seed of the grade field.
    block_size
        Block size in metres.
    density
        Constant density in t/m3.
    mean_grade, grade_sigma
        Mean grade of the ore core and log standard deviation.

    Returns
    -------
    dict
        Protocol dict of kind ``block_model``, regular layout, columns shaped (nz, ny, nx).
    """
    for name, v in (("nx", nx), ("ny", ny), ("nz", nz)):
        if int(v) < 1:
            raise InvalidInput(f"{name} must be at least 1; got {v}")
    rng = np.random.default_rng(seed)
    iz, _, ix = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    centre = (nx - 1) / 2.0
    core = np.exp(-(((ix - centre) / max(1.0, nx / 3.0)) ** 2)) * (1.0 - iz / max(1, nz))
    grade = mean_grade * (0.2 + 1.6 * core) * rng.lognormal(-0.5 * grade_sigma**2, grade_sigma, size=iz.shape)
    return {
        "protocol": PROTOCOL,
        "kind": "block_model",
        "layout": "regular",
        "origin": (0.0, 0.0, 0.0),
        "size": tuple(float(s) for s in block_size),
        "count": (int(nx), int(ny), int(nz)),
        "rotation": (0.0, 0.0, 0.0),
        "columns": {"density": np.full(iz.shape, float(density)), "cu": grade},
        "units": {"density": "t/m3", "cu": "%"},
        "categories": {},
        "crs": None,
        "length_unit": "m",
    }


def cone_arcs(count: tuple[int, int, int]) -> np.ndarray:
    """One-block-step precedence on a regular grid: each block needs the 3 x 3 blocks above it.

    On cubic blocks this is a 45 degree slope. Rows are ``(block, predecessor)`` in the
    x-fastest block order of a regular grid with z rising with the bench index.

    Parameters
    ----------
    count
        Grid size ``(nx, ny, nz)``.

    Returns
    -------
    numpy.ndarray
        int64 array of shape (E, 2).
    """
    nx, ny, nz = (int(c) for c in count)
    if nz <= 1 or ny <= 0 or nx <= 0:
        return np.zeros((0, 2), dtype=np.int64)
    plane = nx * ny
    iy = np.arange(ny, dtype=np.int64)[:, None]
    ix = np.arange(nx, dtype=np.int64)[None, :]
    dy = np.array([-1, -1, -1, 0, 0, 0, 1, 1, 1], dtype=np.int64)
    dx = np.array([-1, 0, 1, -1, 0, 1, -1, 0, 1], dtype=np.int64)
    jy = iy[:, :, None] + dy[None, None, :]
    jx = ix[:, :, None] + dx[None, None, :]
    ok = (jx >= 0) & (jx < nx) & (jy >= 0) & (jy < ny)
    base_b = np.broadcast_to((iy * nx + ix)[:, :, None], ok.shape)[ok]
    base_p = (jy * nx + jx)[ok] + plane
    z_off = np.arange(nz - 1, dtype=np.int64) * plane
    arcs = np.empty((nz - 1, base_b.size, 2), dtype=np.int64)
    arcs[:, :, 0] = z_off[:, None] + base_b[None, :]
    arcs[:, :, 1] = z_off[:, None] + base_p[None, :]
    return arcs.reshape(-1, 2)
