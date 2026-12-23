"""Realistic synthetic mine scheduling deposits, MineLib loaders, and test fixtures.

Every synthetic generator is deterministic for a given ``seed`` and runs offline with
NumPy as its only dependency. ``porphyry_cu_au`` and ``orogenic_au_vein_schedule`` share
the same deposit geology, coordinates, and 2026 economic basis as ``mineplanning.datasets``
so open-pit and underground workflows carry seamlessly from design to production
scheduling. ``synthetic_section`` and ``cone_arcs`` remain available as compact
building blocks for unit tests.
"""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Any

import numpy as np

from minescheduling._minescheduling import (
    CapacityLimit,
    DestinationRule,
    Horizon,
    LaneConfig,
    LevelOpeningSpec,
    RateEntry,
    UndergroundCapacity,
)
from minescheduling._protocol import PROTOCOL
from minescheduling.errors import InvalidInput

__all__ = [
    "cone_arcs",
    "deep_porphyry_transition",
    "load_minelib",
    "orogenic_au_vein_schedule",
    "porphyry_cu_au",
    "synthetic_section",
]


def _gaussian_field_3d(
    shape: tuple[int, int, int],
    voxel_size: tuple[float, float, float],
    ranges: tuple[float, float, float],
    *,
    seed: int,
    azimuth_deg: float = 0.0,
) -> np.ndarray:
    """Zero-mean, unit-variance 3D anisotropic Gaussian random field via padded FFT."""
    nz, ny, nx = shape
    dx, dy, dz = voxel_size
    rx, ry, rz = ranges
    pz = max(nz + 16, int(2 ** np.ceil(np.log2(max(16, int(nz * 1.6))))))
    py = max(ny + 16, int(2 ** np.ceil(np.log2(max(16, int(ny * 1.6))))))
    px = max(nx + 16, int(2 ** np.ceil(np.log2(max(16, int(nx * 1.6))))))

    rng = np.random.default_rng(seed)
    white = rng.standard_normal((pz, py, px))
    spec = np.fft.rfftn(white)

    kz = 2.0 * np.pi * np.fft.fftfreq(pz, d=dz)
    ky = 2.0 * np.pi * np.fft.fftfreq(py, d=dy)
    kx = 2.0 * np.pi * np.fft.rfftfreq(px, d=dx)
    KZ, KY, KX = np.meshgrid(kz, ky, kx, indexing="ij")

    theta = np.radians(azimuth_deg)
    k_maj = KX * np.sin(theta) + KY * np.cos(theta)
    k_min = KX * np.cos(theta) - KY * np.sin(theta)

    q2 = (0.5 * rx * k_maj) ** 2 + (0.5 * ry * k_min) ** 2 + (0.5 * rz * KZ) ** 2
    filt = (1.0 + q2) ** (-1.25)
    filt[0, 0, 0] = 0.0

    field = np.fft.irfftn(spec * filt, s=(pz, py, px), axes=(0, 1, 2))[:nz, :ny, :nx]
    std = float(field.std())
    if std > 0.0:
        field = (field - float(field.mean())) / std
    return np.ascontiguousarray(field, dtype=np.float64)


def _porphyry_topo_z(x: np.ndarray, y: np.ndarray, x0: float, y0: float, z_top: float) -> np.ndarray:
    """Andean valley-and-ridge terrain matching mineplanning.datasets.porphyry_cu_au."""
    dx = (x - x0) / 450.0
    dy = (y - y0) / 450.0
    ridge = 16.0 * dx + 12.0 * dy
    valley = -10.0 * np.exp(-(((dx + 0.35) / 0.65) ** 2 + ((dy + 0.30) / 0.70) ** 2))
    undul = 3.5 * np.sin(1.7 * dx + 0.6) * np.cos(1.5 * dy - 0.4)
    return np.minimum(z_top - 12.0, z_top - 36.0 + ridge + valley + undul)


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


def porphyry_cu_au(
    seed: int = 2026,
    *,
    scale: str = "reblocked",
    n_periods: int = 10,
    n_realisations: int = 0,
) -> dict[str, Any]:
    """Build the Cordillera Cu-Au porphyry 3D block model and LOM scheduling inputs.

    Shares the Andean porphyry architecture, 3D valley-and-ridge topography, leached cap,
    supergene enrichment blanket, arsenic enargite corridor, and 2026 economic basis with
    ``mineplanning.datasets.porphyry_cu_au``.

    Parameters
    ----------
    seed
        Deterministic seed for the 3D anisotropic Gaussian fields and realisations.
    scale
        Grid resolution preset:
        - ``"reblocked"``: 18 x 18 x 10 blocks of 45 x 45 x 22.5 m (3,240 blocks,
          ~100 kt/block), sized for 10-year LOM direct block scheduling at ~20 Mt/yr mining.
        - ``"compact"``: 14 x 14 x 8 blocks of 48 x 48 x 24 m (1,568 blocks), suited to
          fast multi-realisation stochastic and short-term studies.
        - ``"stochastic"``: 10 x 10 x 6 blocks of 60 x 60 x 30 m (600 blocks), sized for
          two-stage stochastic scheduling with 20 realisations and period CVaR.
    n_periods
        Number of annual scheduling periods (default 10).
    n_realisations
        Number of spatially correlated 3D grade realisations (0 skips generation).

    Returns
    -------
    dict
        Bundle containing ``model`` (``__minetypes__`` regular block model dict),
        ``arcs`` (int64 ``(E, 2)`` slope precedence), ``horizon``, ``destinations``,
        ``capacities``, ``attributes`` (``arsenic_ppm``, ``truck_hours_per_t``),
        ``lane_stages`` (dict with ``tonnes``, ``grades``, ``config``), and optionally
        ``realisations`` (``{"cu": (N, S), "truck_hours": (N, S)}``).
    """
    presets: dict[str, tuple[tuple[int, int, int], tuple[float, float, float], float, float]] = {
        "reblocked": ((18, 18, 10), (45.0, 45.0, 22.5), 24.0e6, 11.0e6),
        "compact": ((14, 14, 8), (48.0, 48.0, 24.0), 18.0e6, 8.5e6),
        "stochastic": ((10, 10, 6), (60.0, 60.0, 30.0), 22.0e6, 10.0e6),
    }
    if scale not in presets:
        raise InvalidInput(f"scale must be one of {sorted(presets)}; got {scale!r}")
    if n_periods < 1:
        raise InvalidInput(f"n_periods must be >= 1; got {n_periods}")
    if n_realisations < 0:
        raise InvalidInput(f"n_realisations must be >= 0; got {n_realisations}")

    (nx, ny, nz), (dx, dy, dz), mine_cap, mill_cap = presets[scale]
    lx, ly, lz = nx * dx, ny * dy, nz * dz
    x_origin, y_origin = 512000.0, 7418000.0
    z_top = 2490.0
    z_origin = z_top - lz
    xc_mid = x_origin + 0.5 * lx
    yc_mid = y_origin + 0.5 * ly

    iz, iy, ix = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    cx = x_origin + (ix + 0.5) * dx
    cy = y_origin + (iy + 0.5) * dy
    cz = z_origin + (iz + 0.5) * dz

    z_surf = _porphyry_topo_z(cx, cy, xc_mid, yc_mid, z_top)
    depth = z_surf - cz
    is_air = depth < 0.0

    ang = np.radians(315.0)
    z_ref = z_origin + 0.5 * lz
    x_shift = (cx - xc_mid) - 0.14 * (cz - z_ref)
    y_shift = (cy - yc_mid) - 0.08 * (cz - z_ref)
    u_maj = x_shift * np.sin(ang) + y_shift * np.cos(ang)
    v_min = x_shift * np.cos(ang) - y_shift * np.sin(ang)

    core_env = np.exp(-0.5 * (((u_maj + 95.0) / 115.0) ** 2 + ((v_min - 20.0) / 90.0) ** 2))
    lobe_env = np.exp(-0.5 * (((u_maj - 100.0) / 120.0) ** 2 + ((v_min + 25.0) / 95.0) ** 2)) * np.clip(
        (depth - 45.0) / 60.0, 0.15, 1.0
    )
    halo_env = np.exp(-0.5 * ((u_maj / 225.0) ** 2 + (v_min / 170.0) ** 2))

    gf_cu = _gaussian_field_3d((nz, ny, nx), (dx, dy, dz), (110.0, 80.0, 55.0), seed=seed, azimuth_deg=315.0)
    gf_as = _gaussian_field_3d(
        (nz, ny, nx), (dx, dy, dz), (120.0, 70.0, 45.0), seed=seed + 31, azimuth_deg=25.0
    )

    weathering = np.where(is_air, 0, np.where(depth < 40.0, 1, np.where(depth < 85.0, 2, 3))).astype(np.int32)
    depth_factor = np.where(
        weathering == 1,
        0.10,
        np.where(weathering == 2, 1.35, 0.92 + 0.22 * np.clip((depth - 85.0) / 130.0, 0.0, 1.0)),
    )
    cu_trend = (0.02 + 0.16 * halo_env + 0.88 * core_env + 0.56 * lobe_env) * depth_factor
    cu = np.where(is_air, 0.0, np.clip(cu_trend * np.exp(0.30 * gf_cu - 0.5 * 0.30**2), 0.0, 3.8))

    # Enargite arsenic corridor in upper-east phyllic zone (ppm)
    as_corr = np.exp(-0.5 * (((cx - (xc_mid + 80.0)) / 135.0) ** 2 + ((depth - 65.0) / 60.0) ** 2))
    as_ppm = np.where(
        is_air,
        0.0,
        np.clip((45.0 + 310.0 * as_corr) * np.exp(0.32 * gf_as - 0.5 * 0.32**2), 10.0, 950.0),
    )

    density = np.where(
        is_air,
        0.0,
        np.where(weathering == 1, 2.35, np.where(weathering == 2, 2.56, 2.74)),
    ).astype(np.float64)

    # Haulage cycle intensity (truck-hours per tonne mined), rising with depth (~0.0020-0.0045 hr/t -> ~40-80k truck hrs/yr)
    truck_hr_per_t = np.where(is_air, 0.0, 0.0018 + 0.000014 * np.maximum(depth, 0.0))

    model: dict[str, Any] = {
        "protocol": PROTOCOL,
        "kind": "block_model",
        "layout": "regular",
        "origin": (x_origin, y_origin, z_origin),
        "size": (dx, dy, dz),
        "count": (nx, ny, nz),
        "rotation": (0.0, 0.0, 0.0),
        "columns": {
            "density": density,
            "cu": cu,
            "as_ppm": as_ppm,
            "weathering": weathering,
        },
        "units": {"density": "t/m3", "cu": "%", "as_ppm": "ppm"},
        "categories": {"weathering": {0: "air", 1: "leached", 2: "supergene", 3: "hypogene"}},
        "crs": None,
        "length_unit": "m",
    }

    arcs = cone_arcs((nx, ny, nz))
    horizon = Horizon([1.0] * n_periods, discount_rate=0.08)
    # 2026 Cu economics: $9,200/t Cu - $650/t TC/RC = $8,550/t -> $85.50 per (% Cu * tonne)
    destinations = [
        DestinationRule(
            "mill",
            "mill",
            metal_attribute="cu",
            recovery=0.89,
            net_price=85.50,
            processing_cost_per_t=15.50,
            mining_cost_per_t=2.85,
        ),
        DestinationRule(
            "leach",
            "leach",
            metal_attribute="cu",
            recovery=0.58,
            net_price=85.50,
            processing_cost_per_t=5.40,
            mining_cost_per_t=2.85,
        ),
        DestinationRule("waste", "waste", mining_cost_per_t=2.85),
    ]
    capacities = [
        CapacityLimit("mining", "total_tonnes", upper=[mine_cap] * n_periods),
        CapacityLimit("milling", "destination_tonnes:mill", upper=[mill_cap] * n_periods),
    ]

    # 5-stage grade-tonnage summary for Lane cut-off optimization (matching Cordillera LOM scale)
    l_rng = np.random.default_rng(seed + 501)
    stage_grades = np.sort(l_rng.lognormal(mean=-0.75, sigma=0.62, size=(5, 16)), axis=1)
    stage_w = l_rng.uniform(0.65, 1.35, size=(5, 16))
    stage_tonnes = stage_w / stage_w.sum(axis=1, keepdims=True) * 36.0e6
    lane_cfg = LaneConfig(
        price=92.0,
        selling_cost=6.5,
        milling_cost_per_t=15.50,
        mining_cost_per_t=2.85,
        fixed_cost_per_year=28.0e6,
        recovery=0.89,
        mining_capacity_tpy=mine_cap,
        milling_capacity_tpy=mill_cap,
        refining_capacity_py=95000.0 * 100.0,  # 95 kt/yr Cu cathode in (% * t) units
        discount_rate=0.08,
    )

    bundle: dict[str, Any] = {
        "model": model,
        "arcs": arcs,
        "horizon": horizon,
        "destinations": destinations,
        "capacities": capacities,
        "attributes": {
            "arsenic_ppm": as_ppm.ravel(),
            "truck_hours_per_t": truck_hr_per_t.ravel(),
        },
        "lane_stages": {
            "tonnes": stage_tonnes,
            "grades": stage_grades,
            "config": lane_cfg,
        },
        "meta": {
            "name": "Cordillera Porphyry Cu-Au",
            "scale": scale,
            "seed": seed,
            "n_blocks": nx * ny * nz,
            "n_rock_blocks": int((~is_air).sum()),
            "mine_cap_tpy": mine_cap,
            "mill_cap_tpy": mill_cap,
        },
    }

    if n_realisations > 0:
        n = nx * ny * nz
        cu_sims = np.empty((n, n_realisations), dtype=np.float64)
        base_cu = cu.ravel()
        air_flat = is_air.ravel()
        meta_rng = np.random.default_rng(seed + 9001)
        sigma = 0.36
        for s in range(n_realisations):
            f = _gaussian_field_3d(
                (nz, ny, nx), (dx, dy, dz), (140.0, 95.0, 70.0), seed=seed + 1000 + s, azimuth_deg=315.0
            ).ravel()
            swing = float(meta_rng.normal(0.0, 0.16))
            mult = np.exp(sigma * (0.78 * f + 0.62 * swing) - 0.5 * (sigma * 0.80) ** 2)
            cu_sims[:, s] = np.where(air_flat, 0.0, np.clip(base_cu * mult, 0.0, 4.5))
        mean_cu = cu_sims.mean(axis=1)
        cu_sims *= np.where(mean_cu > 1e-12, base_cu / np.maximum(mean_cu, 1e-12), 1.0)[:, None]
        block_vol = dx * dy * dz
        tonnes_flat = density.ravel() * block_vol
        truck_hours_rate = np.repeat(truck_hr_per_t.ravel()[:, None], n_realisations, axis=1)
        bundle["realisations"] = {
            "cu": cu_sims,
            "truck_hours": truck_hours_rate,
            "tonnes": tonnes_flat,
        }

    return bundle


def orogenic_au_vein_schedule(seed: int = 2026, *, n_levels: int = 5) -> dict[str, Any]:
    """Build strategic and monthly activity scheduling inputs for the Archean gold vein.

    Matches the six-level dipping shear geometry and 2026 underground gold economics
    ($90/g Au, 93% recovery, $65/t stoping, $32/t processing+G&A) of
    ``mineplanning.datasets.orogenic_au_vein``.

    Parameters
    ----------
    seed
        Deterministic seed controlling stope grades and tonnages along the plunging shoots.
    n_levels
        Number of 20 m sublevels in the strategic model (3 to 6; default 5).

    Returns
    -------
    dict
        Keys: ``strategic`` (multi-year strategic stope + level-opening + paste-fill
        inputs across 30 to 48 stopes), ``activity`` (24-month detailed development,
        stoping, and paste backfill Gantt inputs across 3 active levels), and ``meta``.
    """
    if not (3 <= n_levels <= 6):
        raise InvalidInput(f"n_levels must be between 3 and 6; got {n_levels}")

    rng = np.random.default_rng(seed)
    per_level = 8
    level_ids = [-200 - 20 * k for k in range(n_levels)]  # top-down: -200, -220, ..., -280 RL
    # Bottom-up level_id order for overhand mining (-280 -> -260 -> ... -> -200)
    level_ids_bottom_up = list(reversed(level_ids))
    n_stopes = n_levels * per_level

    stope_level = np.repeat(level_ids_bottom_up, per_level)
    # Plunging ore shoots along strike index 0..7
    u_idx = np.tile(np.arange(per_level, dtype=float), n_levels)
    lv_idx = np.repeat(np.arange(n_levels, dtype=float), per_level)
    shoot_a = np.exp(-0.5 * ((u_idx - 1.8 - 0.25 * lv_idx) / 1.4) ** 2)
    shoot_b = np.exp(-0.5 * ((u_idx - 5.5 - 0.20 * lv_idx) / 1.6) ** 2)
    env = np.clip(shoot_a + 1.05 * shoot_b, 0.15, 1.3)

    au = np.round(np.clip((1.4 + 5.8 * env) * rng.lognormal(-0.04, 0.22, n_stopes), 0.9, 12.5), 2)
    tonnes = np.round(24000.0 + 18000.0 * env + rng.uniform(-2500.0, 2500.0, n_stopes), -2)
    backfill_m3 = np.round(tonnes / 2.88 * 0.92, -1)

    faces = [
        [i * per_level + j, i * per_level + j + 1] for i in range(n_levels) for j in range(per_level - 1)
    ]
    vertical = [
        [i * per_level + j, (i + 1) * per_level + j] for i in range(n_levels - 1) for j in range(per_level)
    ]
    pred_levels = [(level_ids_bottom_up[k + 1], level_ids_bottom_up[k]) for k in range(n_levels - 1)]

    T_strat = 7
    strat_horizon = Horizon([1.0] * T_strat, discount_rate=0.08)
    levels_spec = LevelOpeningSpec(
        level_id=level_ids_bottom_up,
        capital_cost=[2.2e6 + 0.35e6 * k for k in range(n_levels)],
        access_metres=[420.0 + 35.0 * k for k in range(n_levels)],
        predecessor_levels=pred_levels,
        max_levels_opened_per_period=2,
    )
    destinations = [
        DestinationRule(
            "mill",
            "mill",
            metal_attribute="au",
            recovery=0.93,
            net_price=90.0,
            processing_cost_per_t=32.0,
        ),
        DestinationRule("waste", "waste", mining_cost_per_t=3.5),
    ]
    strat_caps = UndergroundCapacity(
        development_metres=[1800.0] * T_strat,
        hoisting_tonnes=[520000.0] * T_strat,
        backfill_m3=[165000.0] * T_strat,
        max_active_stopes_per_level=4,
    )

    # Detailed 24-month activity schedule across 3 production sublevels (-240, -220, -200 m RL)
    TM = 24
    act_horizon = Horizon([1.0 / 12.0] * TM, discount_rate=0.08)
    # 12 development headings: 4 decline legs, 3 level accesses, 5 footwall ore drives
    dev = {
        "dev_kind": [0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2],
        "dev_level": [-180, -200, -220, -240, -200, -220, -240, -200, -200, -220, -220, -240],
        "dev_length_m": [160.0, 155.0, 155.0, 160.0, 85.0, 95.0, 105.0, 140.0, 120.0, 150.0, 130.0, 170.0],
        "dev_cost_per_m": [6200.0] * 4 + [5200.0] * 3 + [4400.0] * 5,
        "dev_precedence_arcs": [
            [1, 0],
            [2, 1],
            [3, 2],
            [4, 1],
            [5, 2],
            [6, 3],
            [7, 4],
            [8, 7],
            [9, 5],
            [10, 9],
            [11, 6],
        ],
    }
    # 9 stopes (3 per active level) with realistic 25-40 kt sizes and 45-day paste cure lag
    act_tonnes = np.array([32000.0, 38000.0, 28000.0, 34000.0, 40000.0, 30000.0, 26000.0, 35000.0, 29000.0])
    act_au = np.array([6.4, 7.2, 5.1, 5.8, 6.9, 4.8, 5.4, 6.2, 4.6])
    act_val = act_tonnes * (act_au * 0.93 * 90.0 - 97.0)
    act_stopes = {
        "stope_level": [-240, -240, -240, -220, -220, -220, -200, -200, -200],
        "stope_tonnes": act_tonnes.tolist(),
        "stope_attributes": {"au_gpt": act_au},
        "stope_net_value": act_val.tolist(),
        "stope_backfill_m3": np.round(act_tonnes / 2.88 * 0.92, -1).tolist(),
        "stope_backfill_cost": (np.round(act_tonnes / 2.88 * 0.92, -1) * 18.0).tolist(),
        "stope_cure_lag_days": [45.0] * 9,
        "dev_to_stope_arcs": [
            [0, 6],
            [0, 11],
            [1, 11],
            [2, 11],
            [3, 5],
            [3, 9],
            [4, 9],
            [5, 10],
            [6, 4],
            [6, 7],
            [7, 7],
            [8, 8],
        ],
        "shared_stope_faces": [[0, 1], [1, 2], [3, 4], [4, 5], [6, 7], [7, 8]],
        "vertical_stope_arcs": [[3, 0], [4, 1], [5, 2], [6, 3], [7, 4], [8, 5]],
    }
    rates = [
        RateEntry("kind == 'decline' or kind == 'access' or kind == 'drive'", rate_per_period=120.0),
        RateEntry("kind == 'stope'", rate_per_period=28000.0),
        RateEntry("kind == 'backfill'", rate_per_period=12000.0),
    ]
    act_caps = UndergroundCapacity(
        development_metres=[340.0] * TM,
        hoisting_tonnes=[65000.0] * TM,
        backfill_m3=[32000.0] * TM,
        max_active_stopes_per_level=2,
    )

    return {
        "strategic": {
            "horizon": strat_horizon,
            "levels": levels_spec,
            "destinations": destinations,
            "capacities": strat_caps,
            "mill_limit": CapacityLimit("milling", "destination_tonnes:mill", upper=[450000.0] * T_strat),
            "drive_cost_per_m": 4400.0,
            "stope_level": stope_level,
            "stope_tonnes": tonnes,
            "stope_attributes": {"au": au},
            "stope_mining_cost_per_t": np.full(n_stopes, 65.0),
            "stope_backfill_m3": backfill_m3,
            "stope_backfill_cost_per_m3": np.full(n_stopes, 18.0),
            "stope_drive_metres": np.full(n_stopes, 85.0),
            "stope_cure_lag_days": np.full(n_stopes, 45.0),
            "shared_stope_faces": faces,
            "vertical_stope_arcs": vertical,
        },
        "activity": {
            "horizon": act_horizon,
            "rates": rates,
            "capacities": act_caps,
            "dev": dev,
            "stopes": act_stopes,
        },
        "meta": {
            "name": "Archean Orogenic Au Vein",
            "n_levels": n_levels,
            "n_strategic_stopes": n_stopes,
            "total_tonnes_kt": float(tonnes.sum() / 1e3),
            "mean_au_gpt": float((tonnes * au).sum() / tonnes.sum()),
        },
    }


def deep_porphyry_transition(seed: int = 2026, *, n_realisations: int = 12) -> dict[str, Any]:
    """Build a realistic open-pit to underground transition depth study on a deep gold pipe.

    Models a steep high-grade gold-rich pipe extending 420 m vertically (14 benches of 30 m
    height, 18 columns of 30 m width; 150 kt per block slice). Four candidate pit bottoms
    (depths 90 m, 150 m, 210 m, and 270 m) each leave a 60 m crown pillar above sublevel
    open stopes, with realistic haulage escalation with depth, $45M-$92M transition
    capital, and ``n_realisations`` spatially correlated grade realisations.

    Parameters
    ----------
    seed
        Deterministic seed for the correlated grade realisations.
    n_realisations
        Number of grade realisations (default 12).

    Returns
    -------
    dict
        Ready-to-pass arguments for ``optimize_transition_depth`` plus ``bottoms_m`` and
        ``shape`` for plotting.
    """
    if n_realisations < 1:
        raise InvalidInput(f"n_realisations must be >= 1; got {n_realisations}")

    tx, tz = 18, 14
    n = tx * tz
    gx, gz = np.meshgrid(np.arange(tx), np.arange(tz))
    gx, gz = gx.ravel(), gz.ravel()
    vein = (gx >= 7) & (gx <= 10)

    # Correlated 2D grade realisations along the vertical ore pipe
    rng = np.random.default_rng(seed)
    au_base = np.where(vein, 1.9 + 0.18 * gz, 0.08)
    au_sims = np.empty((n, n_realisations), dtype=np.float64)
    for s in range(n_realisations):
        gf = _gaussian_field_3d(
            (tz, 1, tx), (30.0, 30.0, 30.0), (90.0, 60.0, 90.0), seed=seed + 300 + s
        ).ravel()
        swing = float(rng.normal(0.0, 0.14))
        au_sims[:, s] = np.clip(
            au_base * np.exp(0.32 * (0.75 * gf + 0.65 * swing) - 0.5 * 0.30**2), 0.02, 18.0
        )

    # Each 30 x 30 x 60 m panel slice holds 150 kt of rock (density 2.78 t/m3)
    tonnes = np.full(n, 150_000.0, dtype=np.float64)
    arcs = np.array(
        [
            (i, (gz[i] - 1) * tx + gx[i] + dx)
            for i in range(n)
            if gz[i] > 0
            for dx in (-1, 0, 1)
            if 0 <= gx[i] + dx < tx
        ],
        dtype=np.int64,
    )

    bottoms = [2, 4, 6, 8]  # depths 90, 150, 210, 270 m
    shell = np.full(n, -1, dtype=np.int64)
    for k in reversed(range(len(bottoms))):
        reach = bottoms[k] - gz
        shell[(gz <= bottoms[k]) & (gx >= 7 - reach) & (gx <= 10 + reach)] = k
    pillars = np.array([vein & (gz > b) & (gz <= b + 2) for b in bottoms], dtype=bool)
    stope = np.where(vein & (gz >= 3), (gz - 3) // 2 * 2 + (gx >= 9), -1).astype(np.int64)
    v = int(stope.max()) + 1
    stope_arcs = np.array([(j, j - 1) for j in range(1, v, 2)], dtype=np.int64)

    T = 10
    horizon = Horizon([1.0] * T, discount_rate=0.08)
    mill = DestinationRule(
        "mill", "mill", metal_attribute="au", recovery=0.92, net_price=90.0, processing_cost_per_t=34.0
    )
    waste = DestinationRule("waste", "waste")

    return {
        "tonnes": tonnes,
        "realizations": {"au": au_sims},
        "arcs": arcs,
        "shell": shell,
        "pillars": pillars,
        "transition_capital": [92.0e6, 74.0e6, 58.0e6, 46.0e6],
        "transition_periods": [2, 3, 4, 5],
        "stope_of_block": stope,
        "horizon": horizon,
        "destinations": [mill, waste],
        "block_cost": tonnes * (3.0 + 3.60 * gz),  # escalating pit haulage & stripping cost with depth ($/t)
        "stope_cost": np.bincount(stope[stope >= 0], weights=tonnes[stope >= 0]) * 58.0,
        "stope_precedence_arcs": stope_arcs,
        "stope_arc_lag_periods": [0] * len(stope_arcs),
        "op_cap_tpy": 6.0e6,
        "ug_cap_tpy": 1.35e6,
        "ug_mill_target_tpy": 0.90e6,
        "bottoms_idx": bottoms,
        "bottoms_m": [(b + 1) * 30 for b in bottoms],
        "shape": (tz, tx),
    }


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def load_minelib(
    blocks_path: str | Path,
    prec_path: str | Path,
    *,
    upit_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load a local MineLib open-pit benchmark instance (Espinoza et al., 2013).

    MineLib instances (``newman1``, ``zuck_small``, ``kd``, ``marvin``, ``sm2``) are
    published for open academic research at ``https://mansci-web.uai.cl/minelib/``.
    Because MineLib carries research-only terms without an explicit MIT/CC0 redistribution
    license, this loader parses user-supplied local ``.blocks``, ``.prec``, and optional
    ``.upit`` files (plain or ``.gz``) into NumPy arrays ready for ``minescheduling``.

    Parameters
    ----------
    blocks_path
        Path to a MineLib ``.blocks`` (or ``.blocks.gz``) file.
    prec_path
        Path to the matching ``.prec`` (or ``.prec.gz``) precedence file.
    upit_path
        Optional path to the matching ``.upit`` (or ``.upit.gz``) block-value file.

    Returns
    -------
    dict
        Keys: ``block_ids``, ``ijk`` (int64 ``(N, 3)``), ``arcs`` (int64 ``(E, 2)``),
        ``extra_columns`` (list of float64 arrays), ``values`` (float64 array or ``None``),
        and ``meta``.
    """
    bpath, ppath = Path(blocks_path), Path(prec_path)
    if not bpath.is_file():
        raise InvalidInput(f"MineLib blocks file not found: {bpath}")
    if not ppath.is_file():
        raise InvalidInput(f"MineLib prec file not found: {ppath}")

    ids: list[int] = []
    ijk_rows: list[tuple[int, int, int]] = []
    extras: list[list[float]] = []
    with _open_text(bpath) as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith(("%", "#")):
                continue
            parts = s.split()
            if len(parts) < 4:
                continue
            ids.append(int(parts[0]))
            ijk_rows.append((int(parts[1]), int(parts[2]), int(parts[3])))
            extras.append([float(tok) for tok in parts[4:]])
    if not ids:
        raise InvalidInput(f"No block rows found in {bpath}")

    id_to_idx = {bid: i for i, bid in enumerate(ids)}
    arc_list: list[tuple[int, int]] = []
    with _open_text(ppath) as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith(("%", "#")):
                continue
            parts = s.split()
            if len(parts) < 2:
                continue
            b_idx = id_to_idx[int(parts[0])]
            k = int(parts[1])
            for tok in parts[2 : 2 + k]:
                arc_list.append((b_idx, id_to_idx[int(tok)]))

    values = None
    meta: dict[str, Any] = {
        "n_blocks": len(ids),
        "n_arcs": len(arc_list),
        "citation": "Espinoza, Goycoolea, Moreno & Newman (2013), MineLib, Annals of Operations Research 206(1), 93-114",
    }
    if upit_path is not None:
        upath = Path(upit_path)
        if not upath.is_file():
            raise InvalidInput(f"MineLib upit file not found: {upath}")
        values = np.zeros(len(ids), dtype=np.float64)
        in_obj = False
        with _open_text(upath) as fh:
            for line in fh:
                s = line.strip()
                if not s or s.startswith(("%", "#")):
                    continue
                if s.startswith("NAME:"):
                    meta["name"] = s.split(":", 1)[1].strip()
                elif s.startswith("OBJECTIVE_FUNCTION:"):
                    in_obj = True
                elif s.startswith("EOF"):
                    break
                elif in_obj:
                    parts = s.split()
                    if len(parts) >= 2:
                        values[id_to_idx[int(parts[0])]] = float(parts[1])

    n_extra = min(len(row) for row in extras)
    return {
        "block_ids": np.asarray(ids, dtype=np.int64),
        "ijk": np.asarray(ijk_rows, dtype=np.int64),
        "arcs": np.asarray(arc_list, dtype=np.int64).reshape(-1, 2),
        "extra_columns": [np.array([row[c] for row in extras], dtype=np.float64) for c in range(n_extra)],
        "values": values,
        "meta": meta,
    }
