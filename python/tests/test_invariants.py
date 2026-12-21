"""Adversarial FFI, protocol, immutability, validation, and end-to-end invariant tests.

Every randomized property test uses a deterministic, zero-dependency NumPy
``SeedSequence`` runner (:func:`run_property`) so any failure reproduces exactly.
"""

from __future__ import annotations

import math
import pickle
import warnings
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import minescheduling as ms
import numpy as np
import pytest
from minescheduling import _minescheduling as _ext
from minescheduling._protocol import lattice, tonnes_from_density
from minescheduling._report import _stochastic
from minescheduling._validate import as_arcs, as_codes, as_ints

NO_ARCS = np.zeros((0, 2), dtype=np.int64)


def run_property(
    name: str,
    check: Callable[[np.random.Generator, int], None],
    *,
    trials: int,
    seed: int,
) -> None:
    """Run ``check(rng, trial)`` across ``trials`` deterministic spawned RNG streams."""
    ss = np.random.SeedSequence(seed)
    for trial, child in enumerate(ss.spawn(trials)):
        rng = np.random.default_rng(child)
        try:
            check(rng, trial)
        except Exception as exc:
            raise AssertionError(
                f"Invariant {name!r} failed on trial {trial}/{trials} "
                f"(base_seed={seed}, child_entropy={child.entropy}, spawn_key={child.spawn_key}): {exc}"
            ) from exc


def _mill_waste(
    *,
    attr: str = "cu",
    net_price: float = 50.0,
    recovery: float = 0.9,
    processing_cost: float = 12.0,
    mining_cost: float = 2.0,
) -> list[ms.DestinationRule]:
    return [
        ms.DestinationRule(
            "mill",
            "mill",
            metal_attribute=attr,
            recovery=recovery,
            net_price=net_price,
            processing_cost_per_t=processing_cost,
            mining_cost_per_t=mining_cost,
        ),
        ms.DestinationRule("waste", "waste", mining_cost_per_t=mining_cost),
    ]


def _make_model(
    rng: np.random.Generator,
    count: tuple[int, int, int],
    *,
    size: tuple[float, float, float] = (10.0, 10.0, 10.0),
    attrs: tuple[str, ...] = ("cu",),
) -> dict[str, Any]:
    nx, ny, nz = count
    shape = (nz, ny, nx)
    cols: dict[str, np.ndarray] = {"density": rng.uniform(2.3, 3.0, size=shape)}
    for name in attrs:
        cols[name] = rng.uniform(0.05, 1.5, size=shape)
    return {
        "protocol": 1,
        "kind": "block_model",
        "layout": "regular",
        "origin": (0.0, 0.0, 0.0),
        "size": size,
        "count": count,
        "rotation": (0.0, 0.0, 0.0),
        "columns": cols,
        "units": {"density": "t/m3"},
        "categories": {},
        "crs": None,
        "length_unit": "m",
    }


# ---------------------------------------------------------------------------------------------
# 1. Malformed arc shapes & dtypes (Python validator + direct Rust FFI read_arcs)
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_arcs",
    [
        np.zeros((3, 0), dtype=np.int64),
        np.zeros((3, 1), dtype=np.int64),
        np.zeros((3, 3), dtype=np.int64),
        np.zeros((0, 0), dtype=np.int64),
        np.zeros((0, 1), dtype=np.int64),
        np.zeros((0, 5), dtype=np.int64),
        np.zeros((0, 2, 1), dtype=np.int64),
        np.zeros((0, 2), dtype=np.float64),
        np.zeros((2, 2), dtype=np.float64),
        np.zeros((0, 2), dtype=bool),
        np.array([], dtype=np.float64),
        np.array([0, 1], dtype=np.int64),
    ],
)
def test_malformed_arcs_rejected_without_panic(bad_arcs: np.ndarray) -> None:
    """Malformed arc shapes/dtypes raise InvalidInput in Python and never panic in Rust."""
    with pytest.raises(ms.InvalidInput):
        as_arcs(bad_arcs)

    model = ms.datasets.synthetic_section(4, 2, seed=1)
    horizon = ms.Horizon([1.0, 1.0], discount_rate=0.1)
    dests = _mill_waste()
    with pytest.raises(ms.InvalidInput):
        ms.schedule_openpit_dbs(bad_arcs, horizon, dests, [], block_model=model)
    with pytest.raises(ms.InvalidInput):
        ms.colour_primary_secondary_stopes(4, bad_arcs)


@pytest.mark.parametrize("shape", [(0, 0), (0, 1), (0, 3), (2, 0), (2, 1), (2, 3), (4, 5)])
def test_rust_read_arcs_rejects_bad_ncols_directly(shape: tuple[int, int]) -> None:
    """Direct Rust FFI read_arcs strictly requires ncols == 2 even when rows == 0."""
    bad = np.zeros(shape, dtype=np.int64)
    with pytest.raises(ms.InvalidInput, match="shape"):
        _ext._colour_primary_secondary_stopes(4, bad, None)

    coords = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=np.float64)
    tonnes = np.array([100.0, 100.0], dtype=np.float64)
    attrs = {"cu": np.array([0.5, 0.5], dtype=np.float64)}
    with pytest.raises(ms.InvalidInput, match="shape"):
        _ext._schedule_openpit_dbs(
            coords,
            tonnes,
            attrs,
            bad,
            ms.Horizon([1.0], discount_rate=0.1),
            _mill_waste(),
            [],
            None,
            1e-6,
            50,
            [0.5],
            2,
            100,
            100,
            None,
            1,
            [],
        )


def test_valid_empty_arcs_and_ints_accepted() -> None:
    """Empty canonical arc/int forms remain accepted cleanly."""
    for empty in (None, [], (), np.array([], dtype=np.int64), np.zeros((0, 2), dtype=np.int64)):
        out = as_arcs(empty)
        assert out.shape == (0, 2) and out.dtype == np.int64

    for empty in ([], (), np.array([], dtype=np.int64)):
        out = as_ints(empty, "x")
        assert out.shape == (0,) and out.dtype == np.int64

    for bad_empty in (
        np.zeros(0, dtype=np.float64),
        np.zeros(0, dtype=bool),
        np.zeros((0, 5), dtype=np.int64),
    ):
        with pytest.raises(ms.InvalidInput):
            as_ints(bad_empty, "x")


# ---------------------------------------------------------------------------------------------
# 2. Non-contiguous strided 1D boolean views in ParentPeriodTarget
# ---------------------------------------------------------------------------------------------


def test_parent_period_target_noncontiguous_bool_views() -> None:
    """Strided/sliced non-contiguous 1D boolean views succeed in ParentPeriodTarget."""

    def check(rng: np.random.Generator, trial: int) -> None:
        n = int(rng.integers(4, 12))
        mat = rng.random((n, 3)) > 0.4
        if not mat[:, 0].any():
            mat[0, 0] = True
        col_view = mat[:, 0]
        assert not col_view.flags.c_contiguous

        doubled = np.empty(2 * n, dtype=bool)
        doubled[::2] = col_view
        doubled[1::2] = ~col_view
        strided_view = doubled[::2]
        assert not strided_view.flags.c_contiguous

        reversed_view = col_view[::-1]
        assert not reversed_view.flags.c_contiguous

        t_contig = ms.ParentPeriodTarget(0, np.ascontiguousarray(col_view))
        t_col = ms.ParentPeriodTarget(0, col_view)
        t_strided = ms.ParentPeriodTarget(0, strided_view)
        t_rev = ms.ParentPeriodTarget(0, reversed_view)

        assert t_col == t_contig
        assert t_strided == t_contig
        np.testing.assert_array_equal(t_col.unit_mask, col_view)
        np.testing.assert_array_equal(t_strided.unit_mask, col_view)
        np.testing.assert_array_equal(t_rev.unit_mask, col_view[::-1])
        assert not t_col.unit_mask.flags.writeable

        if trial == 0:
            cal = ms.AvailabilityCalendar(["W1", "W2"], [100.0, 100.0], [0, 0])
            res = ms.schedule_shortterm(
                NO_ARCS,
                cal,
                _mill_waste(),
                [ms.EquipmentRateLimit("shovel", "total_tonnes", 100.0)],
                tonnes=np.full(n, 100.0),
                attributes={"cu": np.full(n, 0.8)},
                parent_targets=[t_col],
            )
            assert res.verify() <= 1e-6

    run_property("parent_period_target_strided_views", check, trials=20, seed=4101)


# ---------------------------------------------------------------------------------------------
# 3. ±inf density and air-block attributes vs NaN/0 air blocks
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("bad_val", [np.inf, -np.inf])
def test_inf_density_and_air_attributes_rejected(bad_val: float) -> None:
    """±inf density or ±inf attributes (even on air blocks) raise InvalidInput; NaN/0 mark air."""
    model = ms.datasets.synthetic_section(4, 2, seed=2)
    arcs = ms.datasets.cone_arcs(model["count"])
    horizon = ms.Horizon([1.0, 1.0], discount_rate=0.1)
    dests = _mill_waste()

    # ±inf density must be rejected.
    bad_rho = model["columns"]["density"].copy()
    bad_rho[0, 0, 0] = bad_val
    bad_m = {**model, "columns": {**model["columns"], "density": bad_rho}}
    with pytest.raises(ms.InvalidInput, match="finite"):
        ms.schedule_openpit_dbs(arcs, horizon, dests, [], block_model=bad_m)
    with pytest.raises(ms.InvalidInput, match="finite"):
        tonnes_from_density(ms._protocol.read_model(bad_m), "density")

    # ±inf attribute on an air block must also be rejected.
    air_rho = model["columns"]["density"].copy()
    air_rho[1, 0, 0] = np.nan
    bad_cu = model["columns"]["cu"].copy()
    bad_cu[1, 0, 0] = bad_val
    bad_air_m = {**model, "columns": {"density": air_rho, "cu": bad_cu}}
    with pytest.raises(ms.InvalidInput, match="finite"):
        ms.schedule_openpit_dbs(arcs, horizon, dests, [], block_model=bad_air_m)

    # NaN density + NaN attribute on air block remains valid air (0 tonnes, 0 grade).
    nan_cu = model["columns"]["cu"].copy()
    nan_cu[1, 0, 0] = np.nan
    air_rho[1, 0, 1] = 0.0
    nan_cu[1, 0, 1] = np.nan
    good_air_m = {**model, "columns": {"density": air_rho, "cu": nan_cu}}
    res = ms.schedule_openpit_dbs(arcs, horizon, dests, [], block_model=good_air_m)
    assert res.tonnes[4] == 0.0 and res.tonnes[5] == 0.0
    assert res.attribute("cu")[4] == 0.0 and res.attribute("cu")[5] == 0.0


# ---------------------------------------------------------------------------------------------
# 4. aggregate_smu_realizations chunk key insertion order invariance
# ---------------------------------------------------------------------------------------------


def test_aggregate_smu_realizations_key_order_invariant() -> None:
    """Permuting attribute dict key insertion order across chunks gives bit-identical results."""

    def check(rng: np.random.Generator, trial: int) -> None:
        attr_names = ("cu", "au", "as_ppm")
        model = _make_model(rng, (4, 2, 2), size=(5.0, 5.0, 5.0), attrs=attr_names)
        dests = _mill_waste(attr="cu")
        units = ms.reblock_smus(
            model,
            dests,
            factor=(2, 1, 2),
            attributes={k: model["columns"][k] for k in attr_names},
        )
        n_smu = units.num_smus
        s = int(rng.integers(2, 5))
        full_attrs = {k: rng.uniform(0.05, 1.5, size=(n_smu, s)) for k in attr_names}
        split = int(rng.integers(1, n_smu))
        idx_a = np.arange(0, split, dtype=np.int64)
        idx_b = np.arange(split, n_smu, dtype=np.int64)

        canonical_chunks = [
            (idx_a, {k: full_attrs[k][idx_a] for k in attr_names}),
            (idx_b, {k: full_attrs[k][idx_b] for k in attr_names}),
        ]
        perm_a = list(rng.permutation(attr_names))
        perm_b = list(rng.permutation(attr_names))
        if perm_b == perm_a:
            perm_b = list(reversed(perm_a))
        permuted_chunks = [
            (idx_a, {k: full_attrs[k][idx_a] for k in perm_a}),
            (idx_b, {k: full_attrs[k][idx_b] for k in perm_b}),
        ]

        ref = ms.aggregate_smu_realizations(units, canonical_chunks)
        got = ms.aggregate_smu_realizations(units, permuted_chunks)
        assert got.verify_balance() <= 1e-9
        np.testing.assert_array_equal(got.tonnes, ref.tonnes)
        np.testing.assert_array_equal(got.value, ref.value)
        for k in attr_names:
            np.testing.assert_array_equal(got.metal(k), ref.metal(k))

        # Mismatched key set must still fail with InvalidInput.
        if trial == 0:
            bad_chunks = [
                (idx_a, {k: full_attrs[k][idx_a] for k in ("cu", "au")}),
                (idx_b, {k: full_attrs[k][idx_b] for k in ("cu", "as_ppm")}),
            ]
            with pytest.raises(ms.InvalidInput, match="attributes"):
                ms.aggregate_smu_realizations(units, bad_chunks)

    run_property("aggregate_smu_realizations_key_order", check, trials=15, seed=4102)


# ---------------------------------------------------------------------------------------------
# 5. Integer overflow bounds (int32 / int64 / uint64 / flow_source)
# ---------------------------------------------------------------------------------------------


def test_integer_overflow_rejected_never_wraps() -> None:
    """Out-of-range int32/int64/uint64 values raise InvalidInput instead of wrapping negative."""
    # Direct validator checks.
    for bad_i32 in (
        np.array([2**32 - 1], dtype=np.int64),
        np.array([2**32 - 1], dtype=np.uint32),
        np.array([2**31], dtype=np.int64),
        np.array([-(2**31) - 1], dtype=np.int64),
        np.array([2**63], dtype=np.uint64),
    ):
        with pytest.raises(ms.InvalidInput):
            as_ints(bad_i32, "phase_id", dtype=np.int32)
        with pytest.raises(ms.InvalidInput):
            as_codes(bad_i32, "domains")

    for bad_i64 in (
        np.array([2**63], dtype=np.uint64),
        np.array([2**64 - 1], dtype=np.uint64),
        [2**63],
        [2**64],
    ):
        with pytest.raises(ms.InvalidInput):
            as_ints(bad_i64, "ids", dtype=np.int64)

    for bad_arc in (
        np.array([[2**63, 0]], dtype=np.uint64),
        np.array([[0, 2**64 - 1]], dtype=np.uint64),
    ):
        with pytest.raises(ms.InvalidInput):
            as_arcs(bad_arc)

    # End-to-end phase_id and period checks (2**32 - 1 must never wrap to -1 = UNMINED).
    model = ms.datasets.synthetic_section(4, 2, seed=3)
    n = 8
    arcs = ms.datasets.cone_arcs(model["count"])
    horizon = ms.Horizon([1.0, 1.0], discount_rate=0.1)
    dests = _mill_waste()

    wrap_i32 = np.full(n, 2**32 - 1, dtype=np.int64)
    wrap_u32 = np.full(n, 2**32 - 1, dtype=np.uint32)
    wrap_u64 = np.full(n, 2**63, dtype=np.uint64)

    for bad in (wrap_i32, wrap_u32, wrap_u64):
        with pytest.raises(ms.InvalidInput):
            ms.schedule_phase_benches(bad, arcs, horizon, dests, [], block_model=model)
        with pytest.raises(ms.InvalidInput):
            ms.schedule_openpit_stockpiles_blending(
                arcs, horizon, dests, [], [], block_model=model, period=bad
            )

    with pytest.raises(ms.InvalidInput):
        ms.evaluate_fixed_schedule(
            wrap_u64,
            2,
            horizon,
            dests,
            [],
            tonnes=np.ones(n),
            realizations={"cu": np.ones((n, 2))},
        )

    # Rust FFI _summarize_periods flow_source bounds: [-1, i32::MAX] only.
    for bad_source in (-2, 2**31, 2**32 - 1, 2**62):
        with pytest.raises(ms.InvalidInput, match="flow_source"):
            _ext._summarize_periods(
                ["P1"],
                np.array([1.0]),
                np.array([1.0]),
                ["mill"],
                [True],
                ["cu"],
                [0.9],
                [],
                ["cu"],
                np.array([0], dtype=np.int64),
                np.array([bad_source], dtype=np.int64),
                np.array([0], dtype=np.int64),
                np.array([10.0]),
                np.array([[5.0]]),
                np.array([10.0]),
                np.array([[5.0]]),
                [],
                np.array([100.0]),
                100.0,
                [],
            )

    # Valid pit flow_source = -1 succeeds cleanly.
    rep = _ext._summarize_periods(
        ["P1"],
        np.array([1.0]),
        np.array([1.0]),
        ["mill"],
        [True],
        ["cu"],
        [0.9],
        [],
        ["cu"],
        np.array([0], dtype=np.int64),
        np.array([-1], dtype=np.int64),
        np.array([0], dtype=np.int64),
        np.array([10.0]),
        np.array([[5.0]]),
        np.array([10.0]),
        np.array([[5.0]]),
        [],
        np.array([100.0]),
        100.0,
        [],
    )
    assert rep.balance_error <= 1e-12


# ---------------------------------------------------------------------------------------------
# 6. Table immutability against caller mutations
# ---------------------------------------------------------------------------------------------


def test_table_immutability_against_caller_mutation() -> None:
    """Mutating caller arrays (or writable bases of read-only views) never mutates Table."""

    def check(rng: np.random.Generator, _trial: int) -> None:
        n = int(rng.integers(3, 12))
        a = rng.uniform(-100.0, 100.0, size=n)
        b = rng.integers(-50, 50, size=n, dtype=np.int64)
        c_base = rng.uniform(0.0, 10.0, size=n)
        c_ro_view = c_base.view()
        c_ro_view.flags.writeable = False

        snap_a, snap_b, snap_c = a.copy(), b.copy(), c_base.copy()
        table = ms.Table({"a": a, "b": b, "c": c_ro_view}, units={"a": "t"})

        # Direct mutation through Table must fail.
        for col in ("a", "b", "c"):
            assert not table[col].flags.writeable
            with pytest.raises(ValueError):
                table[col][0] = 0

        # Mutating caller's original arrays (and the writable base of c_ro_view) must not affect Table.
        a[:] = -9999.0
        b[:] = 123456
        c_base[:] = -777.0

        np.testing.assert_array_equal(table["a"], snap_a)
        np.testing.assert_array_equal(table["b"], snap_b)
        np.testing.assert_array_equal(table["c"], snap_c)

    run_property("table_immutability", check, trials=25, seed=4103)


# ---------------------------------------------------------------------------------------------
# 7. lattice() empty / NaN / Inf / malformed inputs + randomized round-trip
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_coords",
    [
        np.zeros((0, 3), dtype=np.float64),
        np.array([[np.nan, 0.0, 0.0], [10.0, 0.0, 0.0]]),
        np.array([[0.0, np.inf, 0.0], [10.0, 0.0, 0.0]]),
        np.array([[0.0, 0.0, -np.inf], [10.0, 0.0, 0.0]]),
        np.zeros((4, 2), dtype=np.float64),
        np.zeros((4,), dtype=np.float64),
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [23.3, 0.0, 0.0]]),
    ],
)
def test_lattice_rejects_empty_nonfinite_and_irregular(bad_coords: np.ndarray) -> None:
    """lattice() always raises InvalidInput on empty, non-finite, duplicate, or irregular coords."""
    with pytest.raises(ms.InvalidInput):
        lattice(bad_coords)


def test_lattice_randomized_round_trip() -> None:
    """Regular and masked centroids recover exact count, size, and linear index."""

    def check(rng: np.random.Generator, _trial: int) -> None:
        nx, ny, nz = (int(rng.integers(2, 5)) for _ in range(3))
        size = tuple(float(rng.choice([2.5, 5.0, 10.0])) for _ in range(3))
        origin = tuple(float(rng.uniform(-50.0, 50.0)) for _ in range(3))
        grid = np.mgrid[0:nz, 0:ny, 0:nx]
        iz, iy, ix = grid[0].ravel(), grid[1].ravel(), grid[2].ravel()
        coords = np.column_stack(
            [
                origin[0] + (ix + 0.5) * size[0],
                origin[1] + (iy + 0.5) * size[1],
                origin[2] + (iz + 0.5) * size[2],
            ]
        )
        got_count, got_size, got_idx = lattice(coords)
        assert got_count == (nx, ny, nz)
        np.testing.assert_allclose(got_size, size, rtol=1e-12)
        np.testing.assert_array_equal(got_idx, np.arange(nx * ny * nz, dtype=np.uint64))

    run_property("lattice_round_trip", check, trials=20, seed=4104)


# ---------------------------------------------------------------------------------------------
# 8. _report.py: stochastic tiny negative dust clamping & activity_gantt_table NaN level guard
# ---------------------------------------------------------------------------------------------


def test_stochastic_report_clamps_fp_dust_and_preserves_real_errors() -> None:
    """_stochastic clamps tiny -1e-13 reclaim subtraction dust to 0.0, preserving real errors."""
    hz = ms.Horizon([1.0, 1.0], discount_rate=0.1)
    dests = _mill_waste()

    def fake_res(dest_t: np.ndarray, dest_m: np.ndarray, reclaim_t: np.ndarray) -> Any:
        # 1 stockpile, 1 bin, 2 dests (mill=0, waste=1), 2 periods, 1 scenario.
        inflow = np.array([[[[100.0], [0.0]]]])
        reclaim = np.zeros((1, 1, 2, 2, 1))
        reclaim[0, 0, 0, :, 0] = reclaim_t
        closing = np.array([[[[100.0 - reclaim_t[0]], [100.0 - reclaim_t[0] - reclaim_t[1]]]]])
        in_m = inflow[:, :, None, :, :] * 0.5
        close_m = closing[:, :, None, :, :] * 0.5
        return SimpleNamespace(
            destination_names=["mill", "waste"],
            horizon=hz,
            num_periods=2,
            scenario_probabilities=np.array([1.0]),
            stockpile_names=["sp"],
            attribute_names=["cu"],
            destination_tonnes=dest_t,
            destination_metal=dest_m,
            bin_reclaim_tonnes=reclaim,
            bin_inflow_tonnes=inflow,
            bin_closing_tonnes=closing,
            bin_inflow_metal=in_m,
            bin_closing_metal=close_m,
            mined_tonnes=np.array([[100.0], [0.0]]),
            period_cash_flow_by_scenario=np.array([[10.0], [20.0]]),
            period_cvar=np.array([np.nan, np.nan]),
            lp_upper_bound=50.0,
        )

    # Case A: period 1 mill feed is 100% reclaimed, with -1e-13 float subtraction dust.
    dust = 1e-13
    dest_t_dust = np.array([[[0.0], [100.0 - dust]], [[0.0], [0.0]]])
    dest_m_dust = np.array([[[0.0], [50.0 - dust]], [[0.0], [0.0]]])
    rep = _stochastic(fake_res(dest_t_dust, dest_m_dust, np.array([0.0, 100.0])), dests)
    assert rep.balance_error <= 1e-9
    assert np.all(rep["ore_mined_tonnes_min"] >= 0.0)
    assert np.all(rep["ore_cu_metal_min"] >= 0.0)

    # Case B: real negative error (-1.0) must NOT be silently clamped to 0.0.
    dest_t_bad = np.array([[[0.0], [99.0]], [[0.0], [0.0]]])
    dest_m_bad = np.array([[[0.0], [49.5]], [[0.0], [0.0]]])
    with pytest.raises((ms.InvalidInput, ms.SolverError)):
        _stochastic(fake_res(dest_t_bad, dest_m_bad, np.array([0.0, 100.0])), dests)


def test_activity_gantt_table_guards_nan_and_inf_levels() -> None:
    """NaN in short-term 'level' never becomes INT64_MIN; ±inf raises InvalidInput."""
    cal = ms.AvailabilityCalendar(["W1", "W2"], [100.0, 100.0], [0, 0])
    base = ms.schedule_shortterm(
        NO_ARCS,
        cal,
        _mill_waste(),
        [ms.EquipmentRateLimit("shovel", "total_tonnes", 100.0)],
        tonnes=[500.0, 500.0],
        attributes={"cu": [0.8, 0.8], "level": [10.0, 20.0]},
    )

    # Wrap base to inject NaN and ±inf in attribute("level") as if deserialized or uninitialized.
    class _LevelOverride(ms.ShortTermScheduleResult):
        def __init__(self, inner: Any, levels: np.ndarray) -> None:
            super().__init__(inner)
            self._levels = levels

        def attribute(self, name: str) -> np.ndarray:
            return self._levels if name == "level" else super().attribute(name)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        gantt = ms.activity_gantt_table(_LevelOverride(base._inner, np.array([np.nan, 12.4])))
    assert np.all(gantt["level"] != np.iinfo(np.int64).min)
    assert sorted(gantt["level"].tolist()) == [0, 12]

    for bad_lvl in (np.array([np.inf, 1.0]), np.array([-np.inf, 1.0]), np.array([1e30, 1.0])):
        with pytest.raises(ms.InvalidInput):
            ms.activity_gantt_table(_LevelOverride(base._inner, bad_lvl))


# ---------------------------------------------------------------------------------------------
# 9. __minetypes__ protocol, Arrow, JSON, pickle, eq, and no leaked private PyO3 methods
# ---------------------------------------------------------------------------------------------


def _assert_table_protocol(obj: Any, *, expected_rows: int | None = None) -> None:
    d = obj.__minetypes__()
    assert d["protocol"] == 1
    assert d["kind"] == "table"
    cols = d["columns"]
    assert isinstance(cols, dict) and len(cols) > 0
    lengths = set()
    for name, arr in cols.items():
        assert isinstance(arr, np.ndarray), f"column {name!r} is not an ndarray"
        assert arr.ndim == 1, f"column {name!r} is not 1D"
        assert not arr.flags.writeable, f"column {name!r} is writable"
        lengths.add(len(arr))
    assert len(lengths) == 1
    if expected_rows is not None:
        assert next(iter(lengths)) == expected_rows
    assert set(d["units"]) <= set(cols)

    pa = pytest.importorskip("pyarrow")
    arrow_tbl = pa.table(obj)
    assert arrow_tbl.num_rows == next(iter(lengths))
    assert set(arrow_tbl.column_names) == set(cols)


def _assert_round_trip(obj: Any) -> None:
    again_json = type(obj).from_json(obj.to_json())
    again_pkl = pickle.loads(pickle.dumps(obj))
    assert again_json == obj and obj == again_json
    assert again_pkl == obj and obj == again_pkl
    assert obj != object()


def test_protocol_round_trip_and_no_leaked_methods_across_all_result_types() -> None:
    """All result types satisfy __minetypes__, read-only, JSON/pickle round-trip, and clean API."""
    # Ensure _shape is not leaked on PyStockpileSchedule.
    assert not hasattr(_ext._StockpileSchedule, "_shape")

    # 1. OpenPit + PhaseDesign + PhaseBenchmark + PeriodReport
    model = ms.datasets.synthetic_section(6, 3, seed=7)
    arcs = ms.datasets.cone_arcs(model["count"])
    hz = ms.Horizon([1.0, 1.0, 1.0], discount_rate=0.1)
    dests = _mill_waste()
    caps = [ms.CapacityLimit("mining", "total_tonnes", upper=[18000.0] * 3)]
    op = ms.schedule_openpit_dbs(arcs, hz, dests, caps, block_model=model, seed=1)
    _assert_table_protocol(op, expected_rows=op.num_blocks)
    _assert_table_protocol(op.period_table(), expected_rows=3)
    _assert_round_trip(op)

    rep_op = ms.summarize_period_schedule(op)
    _assert_table_protocol(rep_op, expected_rows=3)
    _assert_round_trip(rep_op)

    design = ms.generate_schedule_phases(
        op,
        arcs,
        block_model=model,
        min_mining_width_m=10.0,
        min_pushback_width_m=10.0,
        phase_tonnes_bounds=(0.0, 10.0),
    )
    _assert_round_trip(design)

    bench = ms.benchmark_designed_phases(op, arcs, design.phase_id, design.phase_id, bench_lag=1)
    _assert_round_trip(bench)

    # 2. LaneCutoffSchedule + StockpileScheduleResult
    cfg = ms.LaneConfig(
        price=10.0,
        selling_cost=1.0,
        milling_cost_per_t=4.0,
        mining_cost_per_t=1.0,
        fixed_cost_per_year=50.0,
        recovery=0.9,
        mining_capacity_tpy=100.0,
        milling_capacity_tpy=50.0,
        refining_capacity_py=float("inf"),
        discount_rate=0.1,
    )
    lane = ms.optimize_lane_cutoffs([[30.0, 30.0, 40.0]], [[0.2, 0.6, 1.5]], cfg, num_reserve_steps=4)
    _assert_table_protocol(lane, expected_rows=4)
    _assert_round_trip(lane)

    pile = ms.StockpileSpec("lg", "cu", num_bins=2, reclaim_cost_per_t=1.0)
    sp = ms.schedule_openpit_stockpiles_blending(arcs, hz, dests, [pile], caps, block_model=model, seed=1)
    _assert_table_protocol(sp, expected_rows=3)
    _assert_round_trip(sp)
    rep_sp = ms.summarize_period_schedule(sp)
    _assert_table_protocol(rep_sp, expected_rows=3)
    _assert_round_trip(rep_sp)

    # 3. UndergroundActivity + UndergroundStrategic
    ug_hz = ms.Horizon([0.5] * 6, discount_rate=0.1)
    rates = [ms.RateEntry("kind == 'drive'", rate_per_period=50.0), ms.RateEntry("true", rate_per_period=1e9)]
    ug = ms.schedule_underground_activities(
        ug_hz,
        rates,
        ms.UndergroundCapacity(),
        dev_kind=[2],
        dev_level=[0],
        dev_length_m=[50.0],
        dev_cost_per_m=[10.0],
        stope_level=[0],
        stope_tonnes=[2000.0],
        stope_net_value=[1e5],
        dev_to_stope_arcs=[[0, 0]],
    )
    _assert_table_protocol(ug, expected_rows=ug.num_activities)
    _assert_table_protocol(ms.activity_gantt_table(ug))
    _assert_round_trip(ug)

    levels = ms.LevelOpeningSpec([0], capital_cost=[1e4], access_metres=[100.0])
    strat = ms.schedule_underground_strategic(
        hz,
        levels,
        dests,
        ms.UndergroundCapacity(),
        stope_level=[0, 0],
        stope_tonnes=[2000.0, 2000.0],
        stope_attributes={"cu": [1.0, 0.8]},
        stope_backfill_m3=[500.0, 500.0],
        shared_stope_faces=[[0, 1]],
    )
    _assert_table_protocol(strat, expected_rows=2)
    _assert_table_protocol(ms.summarize_period_schedule(strat), expected_rows=3)
    _assert_round_trip(strat)

    # 4. Stochastic + Transition + ShortTerm + Dumps + Reblock
    st_cu = np.array([[0.3, 0.7], [0.8, 1.1]])
    rows = [ms.TargetDeviationRow("mining", "total_tonnes", upper=[150.0, 150.0], surplus_penalty=5.0)]
    st_hz = ms.Horizon([1.0, 1.0], discount_rate=0.1)
    st = ms.schedule_stochastic(
        2, 2, NO_ARCS, st_hz, dests, rows, tonnes=[100.0, 100.0], realizations={"cu": st_cu}, seed=1
    )
    _assert_table_protocol(st, expected_rows=4)
    _assert_table_protocol(ms.summarize_period_schedule(st, destinations=dests), expected_rows=2)
    _assert_round_trip(st)

    tr = ms.optimize_transition_depth(
        np.ones(4),
        {"cu": np.array([[1.0, 1.2], [0.1, 0.1], [0.8, 0.6], [1.5, 1.4]])},
        [[1, 0]],
        [0, 1, -1, -1],
        [[False, True, False, False], [False, False, True, False]],
        [20.0, 5.0],
        [1, 2],
        [-1, -1, 0, 1],
        hz,
        dests,
        [],
        [],
        stope_cost=[1.0, 1.0],
    )
    _assert_table_protocol(tr, expected_rows=2)
    _assert_round_trip(tr)

    cal = ms.AvailabilityCalendar(["W1", "W2"], [168.0, 168.0], [0, 0])
    sh = ms.schedule_shortterm(
        np.array([[1, 0]], dtype=np.int64),
        cal,
        dests,
        [ms.EquipmentRateLimit("shovel", "total_tonnes", 20.0)],
        tonnes=[500.0, 500.0],
        attributes={"cu": [0.8, 0.9]},
    )
    _assert_table_protocol(sh, expected_rows=2)
    _assert_table_protocol(ms.summarize_period_schedule(sh), expected_rows=2)
    _assert_round_trip(sh)
    # Inequality check for eq(or_json) classes: distinct results must not compare equal.
    sh2 = ms.schedule_shortterm(
        np.array([[1, 0]], dtype=np.int64),
        cal,
        dests,
        [ms.EquipmentRateLimit("shovel", "total_tonnes", 20.0)],
        tonnes=[500.0, 600.0],
        attributes={"cu": [0.8, 0.9]},
    )
    assert sh != sh2
    assert ms.summarize_period_schedule(sh) != ms.summarize_period_schedule(sh2)

    dump = ms.schedule_waste_dumps(
        [[5.0, 5.0]], [5.0, 10.0], np.array([[[1.0, 1.0], [2.0, 2.0]]]), lifts=[[0, 1]]
    )
    _assert_table_protocol(dump.table(), expected_rows=2)
    _assert_round_trip(dump)

    units = ms.reblock_smus(model, dests, factor=(2, 1, 1))
    _assert_round_trip(units)
    reals = ms.aggregate_smu_realizations(
        units, [(np.arange(units.num_smus), {"cu": np.full((units.num_smus, 2), 0.7)})]
    )
    _assert_round_trip(reals)


# ---------------------------------------------------------------------------------------------
# 10. Randomized end-to-end conservation & bound invariants across all subsystems
# ---------------------------------------------------------------------------------------------


def test_randomized_end_to_end_openpit_stockpile_reblock_report_invariants() -> None:
    """Randomized conservation, precedence, bound, and report balance across openpit/stockpile/reblock."""

    def check(rng: np.random.Generator, trial: int) -> None:
        count = (4, 1, 3)
        model = _make_model(rng, count, size=(5.0, 5.0, 5.0))
        arcs = ms.datasets.cone_arcs(count)
        tonnes = model["columns"]["density"].ravel() * 125.0
        t_periods = int(rng.integers(2, 4))
        hz = ms.Horizon([1.0] * t_periods, discount_rate=float(rng.uniform(0.05, 0.15)))
        dests = _mill_waste()
        cap_t = float(tonnes.sum() / t_periods * rng.uniform(0.85, 1.3))
        caps = [ms.CapacityLimit("mining", "total_tonnes", upper=[cap_t] * t_periods)]

        # Open-pit DBS
        op = ms.schedule_openpit_dbs(arcs, hz, dests, caps, block_model=model, seed=5000 + trial)
        assert op.verify_balance() <= 1e-9
        assert op.npv <= op.lp_upper_bound + 1e-6 * max(1.0, abs(op.lp_upper_bound))
        rep_op = ms.summarize_period_schedule(op)
        assert rep_op.balance_error <= 1e-9
        assert float(rep_op["discounted_cash_flow"].sum()) == pytest.approx(op.npv, rel=1e-9, abs=1e-6)
        assert float(rep_op["mined_tonnes"].sum()) == pytest.approx(
            float(tonnes[op.period >= 0].sum()), rel=1e-9, abs=1e-6
        )

        # Stockpile & blending
        pile = ms.StockpileSpec("sp", "cu", num_bins=2, reclaim_cost_per_t=0.5)
        mill_cap = [ms.CapacityLimit("mill", "destination_tonnes:mill", upper=[cap_t * 0.7] * t_periods)]
        sp = ms.schedule_openpit_stockpiles_blending(
            arcs,
            hz,
            dests,
            [pile],
            caps + mill_cap,
            block_model=model,
            run_mixing_pass=(trial % 2 == 0),
            seed=5100 + trial,
        )
        assert sp.verify_balance() <= 1e-9
        tol = 1e-6 * max(1.0, abs(sp.v_bin), abs(sp.v_mix_upper_bound))
        assert sp.v_bin <= sp.v_true_of_binned_plan + tol
        assert sp.v_true_of_binned_plan <= sp.v_bin + sp.delta_v_bound + tol
        assert sp.v_true_of_binned_plan <= sp.v_mix_upper_bound + tol
        if sp.v_mix is not None:
            assert sp.v_true_of_binned_plan - tol <= sp.v_mix <= sp.v_mix_upper_bound + tol
        rep_sp = ms.summarize_period_schedule(sp)
        assert rep_sp.balance_error <= 1e-9

        # Reblocking + reblocked scheduling
        units = ms.reblock_smus(model, dests, factor=(2, 1, 1))
        assert units.verify_balance() <= 1e-9
        assert float(units.tonnes.sum()) == pytest.approx(float(tonnes.sum()), rel=1e-9)
        u_arcs = ms.datasets.cone_arcs(units.unit_count)
        rb = ms.schedule_reblocked_units(units, u_arcs, hz, caps, seed=5200 + trial)
        assert rb.verify_balance() <= 1e-9
        assert rb.npv <= rb.lp_upper_bound + 1e-6 * max(1.0, abs(rb.lp_upper_bound))

    run_property("e2e_openpit_stockpile_reblock", check, trials=10, seed=4105)


def test_randomized_end_to_end_underground_stochastic_shortterm_dumps_invariants() -> None:
    """Randomized conservation, precedence, and bound invariants across UG, stochastic, ST, dumps."""

    def check(rng: np.random.Generator, trial: int) -> None:
        dests = _mill_waste()

        # 1. Underground strategic + report
        hz_ug = ms.Horizon([1.0] * 4, discount_rate=float(rng.uniform(0.05, 0.12)))
        levels = ms.LevelOpeningSpec([0, 100], capital_cost=[5e3, 5e3], access_metres=[40.0, 40.0])
        strat = ms.schedule_underground_strategic(
            hz_ug,
            levels,
            dests,
            ms.UndergroundCapacity(hoisting_tonnes=[4000.0] * 4),
            stope_level=[0, 0, 100, 100],
            stope_tonnes=rng.uniform(800.0, 1500.0, size=4),
            stope_attributes={"cu": rng.uniform(0.4, 1.5, size=4)},
            stope_backfill_m3=rng.uniform(200.0, 500.0, size=4),
            shared_stope_faces=[[0, 1], [2, 3]],
            vertical_stope_arcs=[[0, 2], [1, 3]],
            seed=6000 + trial,
        )
        assert strat.verify() <= 1e-9
        assert strat.npv <= strat.lp_upper_bound + 1e-6 * max(1.0, abs(strat.lp_upper_bound))
        rep_ug = ms.summarize_period_schedule(strat)
        assert rep_ug.balance_error <= 1e-9

        # 2. Stochastic + stockpile + report
        n, s, t_per = 4, 3, 2
        st_hz = ms.Horizon([1.0] * t_per, discount_rate=0.1)
        st_tonnes = rng.uniform(80.0, 140.0, size=(n, s))
        st_cu = rng.uniform(0.1, 1.2, size=(n, s))
        cap = float(st_tonnes.sum(axis=0).mean() * 0.65)
        rows = [
            ms.TargetDeviationRow("mining", "total_tonnes", upper=[cap] * t_per, surplus_penalty=3.0),
            ms.TargetDeviationRow("mill", "ore_tonnes:mill", upper=[cap * 0.6] * t_per, surplus_penalty=4.0),
        ]
        pile = ms.StockpileSpec("sp", "cu", num_bins=2, reclaim_cost_per_t=0.5)
        st = ms.schedule_stochastic(
            n,
            s,
            np.array([[1, 0], [3, 2]], dtype=np.int64),
            st_hz,
            dests,
            rows,
            tonnes=st_tonnes,
            realizations={"cu": st_cu},
            stockpiles=[pile],
            seed=6100 + trial,
        )
        assert st.verify() <= 1e-6
        assert st.objective <= st.lp_upper_bound + 1e-6 * max(1.0, abs(st.lp_upper_bound))
        rep_st = ms.summarize_period_schedule(st, destinations=dests)
        assert rep_st.balance_error <= 1e-9
        assert np.all(rep_st["ore_mined_tonnes_min"] >= 0.0)

        # 3. Short-term + report + gantt
        cal = ms.AvailabilityCalendar(
            ["B0", "B1", "B2"],
            [120.0, 120.0, 120.0],
            [0, 0, 0],
            resource_availability={"shovel": rng.uniform(0.6, 1.0, size=3).tolist()},
        )
        st_tonnes_u = rng.uniform(300.0, 600.0, size=4)
        sh = ms.schedule_shortterm(
            np.array([[1, 0], [3, 2]], dtype=np.int64),
            cal,
            dests,
            [ms.EquipmentRateLimit("shovel", "total_tonnes", 25.0)],
            tonnes=st_tonnes_u,
            attributes={"cu": rng.uniform(0.2, 1.2, size=4), "level": np.array([10.0, 10.0, 20.0, 20.0])},
            allow_partial_polygons=(trial % 2 == 0),
            seed=6200 + trial,
        )
        assert sh.verify() <= 1e-6
        assert sh.objective <= sh.lp_upper_bound + 1e-6 * max(1.0, abs(sh.lp_upper_bound))
        rep_sh = ms.summarize_period_schedule(sh)
        assert rep_sh.balance_error <= 1e-9
        gantt = ms.activity_gantt_table(sh)
        assert np.all(gantt["finish"] >= gantt["start"])

        # 4. Waste dumps conservation & bound
        vol = rng.uniform(2.0, 8.0, size=(2, 2))
        tot = float(vol.sum())
        cap_d = np.array([tot * 0.6, tot * 0.7, tot * 0.8])
        dist = rng.uniform(1.0, 5.0, size=(2, 3, 2))
        dump = ms.schedule_waste_dumps(vol, cap_d, dist, lifts=[[0, 1]], objective="work", seed=6300 + trial)
        assert dump.verify() <= 1e-6
        assert math.isfinite(dump.objective_value) and dump.bound <= dump.objective_value + 1e-6
        assert float(dump.flow.sum()) == pytest.approx(tot, rel=1e-9)

    run_property("e2e_ug_stochastic_shortterm_dumps", check, trials=10, seed=4106)
