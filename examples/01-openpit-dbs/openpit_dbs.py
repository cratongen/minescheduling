"""Schedule the 3D Cordillera Cu-Au porphyry, cut it into pushback phases, and schedule phase benches.

Run with ``mise run examples``. The asserts are the invariants every schedule must meet.
"""

from pathlib import Path

import minescheduling as ms
import numpy as np

HERE = Path(__file__).parent

T = 8
p = ms.datasets.porphyry_cu_au(seed=2026, scale="compact", n_periods=T)
model = p["model"]
arcs = p["arcs"]
horizon = p["horizon"]
destinations = p["destinations"]
capacities = p["capacities"]
nx, ny, nz = model["count"]
dx, _, dz = model["size"]
_, _, z0 = model["origin"]

res = ms.schedule_openpit_dbs(
    arcs,
    horizon,
    destinations,
    capacities,
    block_model=model,
    exact_threshold_block_periods=0,
    toposort_variants=range(1, 15),
    seed=2026,
)
print(res)
print(
    f"LP upper bound ${res.lp_upper_bound / 1e6:,.2f}M, schedule NPV ${res.npv / 1e6:,.2f}M, "
    f"gap {100 * res.gap_rel:.2f}%"
)

# Precedence: a mined block's predecessors are mined in the same or an earlier period.
period = res.period
i, j = arcs[:, 0], arcs[:, 1]
mined = period[i] >= 0
assert np.all(period[j][mined] >= 0) and np.all(period[j][mined] <= period[i][mined])

# Capacities, and mass balance between mined tonnes and destination tonnes.
table = res.period_table()
assert np.all(table["mined_tonnes"] <= p["meta"]["mine_cap_tpy"] * (1 + 1e-9))
assert np.all(table["mill_tonnes"] <= p["meta"]["mill_cap_tpy"] * (1 + 1e-9))
np.testing.assert_allclose(
    table["mill_tonnes"] + table["leach_tonnes"] + table["waste_tonnes"], table["mined_tonnes"], rtol=1e-12
)
assert res.verify_balance() <= 1e-9
assert res.npv <= res.lp_upper_bound + 1e-5
for name in ("period", "mined_tonnes", "mill_tonnes", "leach_tonnes", "waste_tonnes", "discounted_cash_flow"):
    values = table[name]
    shown = values if values.dtype.kind == "U" else np.round(values / 1e6, 2)
    print(f"{name:>22} (Mt/M$): {shown}")

# Expected extraction time never decreases down a precedence arc.
tbar = res.expected_extraction_time
assert np.all(tbar[i] >= tbar[j] - 1e-12)

design = ms.generate_schedule_phases(
    res, arcs, block_model=model, min_mining_width_m=48.0, min_pushback_width_m=48.0
)
print(design, "phase tonnes (Mt)", np.round(design.phase_tonnes / 1e6, 1).tolist())
phase = design.phase_id
for k in range(design.num_phases):
    inside = (phase >= 0) & (phase <= k)
    assert np.all(~inside[i] | inside[j]), f"phase {k} is not precedence-closed"

print(
    f"V_SD undesigned ${design.v_sd_undesigned / 1e6:,.1f}M, "
    f"at K - 1, K + 1 {[round(v / 1e6, 1) if np.isfinite(v) else None for v in design.v_sd_undesigned_k_pm1]}"
)
for v in (design.v_sd_undesigned, *design.v_sd_undesigned_k_pm1):
    assert np.isnan(v) or v <= design.v_lp + 1e-6 * max(1.0, abs(design.v_lp))

panels = ms.schedule_phase_benches(
    phase,
    arcs,
    horizon,
    destinations,
    capacities,
    block_model=model,
    capacity_probing=True,
    diamond_cuts=True,
    seed=2026,
)
assert np.all(panels.period[phase == -1] == -1)
assert panels.verify_balance() <= 1e-9
print(panels)

# Designed phases benchmarked against nested period shells under a seeded design factor.
fraction = np.random.default_rng(1059).uniform(0.82, 1.0, size=res.num_blocks)
bench = ms.benchmark_designed_phases(res, arcs, phase, res.period.astype(np.int32), design_fraction=fraction)
print(bench)
print(f"V_NS ${bench.v_ns / 1e6:,.1f}M under V_LP on the shells ${bench.v_lp_design_ns / 1e6:,.1f}M")

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from minescheduling import plot

    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight", "font.size": 9})

    iy = ny // 2
    air = model["columns"]["weathering"].reshape(nz, ny, nx)[:, iy, :] == 0
    x_e = np.arange(nx + 1) * dx
    z_e = z0 + np.arange(nz + 1) * dz

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.8), constrained_layout=True)
    p_cols = [
        "#e5e5e5",
        "#0072b2",
        "#2b8cbe",
        "#56b4e9",
        "#009e73",
        "#e69f00",
        "#d55e00",
        "#cc79a7",
        "#6a51a3",
    ][: T + 1]
    cmap_p = ListedColormap(p_cols).copy()
    cmap_p.set_bad("#f7f7f7")
    norm_p = BoundaryNorm(np.arange(-1.5, T, 1.0), cmap_p.N)
    im0 = axes[0].pcolormesh(
        x_e,
        z_e,
        np.where(air, np.nan, period.reshape(nz, ny, nx)[:, iy, :].astype(float)),
        cmap=cmap_p,
        norm=norm_p,
    )
    axes[0].set_title("Cordillera 3D DBS periods (E-W section)")
    axes[0].set_xlabel("Local Easting (m)")
    axes[0].set_ylabel("Elevation (m RL)")
    fig.colorbar(im0, ax=axes[0], ticks=range(-1, T), label="Year (-1 unmined)", fraction=0.046, pad=0.04)

    base_pal = ["#0072b2", "#56b4e9", "#009e73", "#e69f00", "#d55e00", "#cc79a7", "#6a51a3", "#8c564b"]
    cmap_ph = ListedColormap(
        ["#e5e5e5"] + [base_pal[k % len(base_pal)] for k in range(design.num_phases)]
    ).copy()
    cmap_ph.set_bad("#f7f7f7")
    norm_ph = BoundaryNorm(np.arange(-1.5, design.num_phases + 0.5, 1.0), cmap_ph.N)
    im1 = axes[1].pcolormesh(
        x_e,
        z_e,
        np.where(air, np.nan, phase.reshape(nz, ny, nx)[:, iy, :].astype(float)),
        cmap=cmap_ph,
        norm=norm_ph,
    )
    axes[1].set_title(f"Precedence-closed pushback phases (K={design.num_phases})")
    axes[1].set_xlabel("Local Easting (m)")
    axes[1].set_ylabel("Elevation (m RL)")
    fig.colorbar(im1, ax=axes[1], ticks=range(-1, design.num_phases), label="Phase", fraction=0.046, pad=0.04)
    fig.savefig(HERE / "pit_section.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6), constrained_layout=True)
    plot.plot_period_tonnage_grade(res, grade_attribute="cu", ax=axes[0])
    axes[0].set_title("Annual rock and ore movement")
    plot.plot_cumulative_npv(res, ax=axes[1])
    axes[1].set_title("Cumulative NPV vs LP upper bound")
    fig.savefig(HERE / "tonnage_npv.png")
    plt.close(fig)
except ImportError:
    pass
