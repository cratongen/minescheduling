"""Generate all Matplotlib figures for the Learn track in docs/learn/images/.

Uses the realistic 3D deposits in ``ms.datasets`` (Cordillera Cu-Au Porphyry and Archean
Orogenic Au Vein) so every conceptual tutorial figure matches real-world mining scales.

Run directly when refreshing figures:
    python docs/learn/render.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import minescheduling as ms
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from minescheduling import plot

OUT = Path(__file__).parent / "images"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    }
)


def render_l01() -> None:
    T = 8
    p = ms.datasets.porphyry_cu_au(seed=2026, scale="compact", n_periods=T)
    rates = [0.0, 0.08, 0.15]
    npvs, bounds = [], []
    for d in rates:
        res = ms.schedule_openpit_dbs(
            p["arcs"],
            ms.Horizon([1.0] * T, discount_rate=d),
            p["destinations"],
            p["capacities"],
            block_model=p["model"],
            exact_threshold_block_periods=0,
            seed=2026,
        )
        assert res.verify_balance() <= 1e-9
        npvs.append(res.npv / 1e6)
        bounds.append(res.lp_upper_bound / 1e6)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.7), constrained_layout=True)
    years = np.arange(1, 11)
    for d, col, ls in ((0.0, "#8c8c8c", ":"), (0.08, "#0072b2", "-"), (0.15, "#d55e00", "--")):
        axes[0].plot(
            years, (1.0 + d) ** (-years), color=col, ls=ls, marker="o", lw=2, label=f"d = {int(100 * d)}%"
        )
    axes[0].set_xlabel("Year")
    axes[0].set_ylabel("Discount factor")
    axes[0].set_title("Discount factor decay over 10 years")
    axes[0].legend()

    x = np.arange(len(rates))
    w = 0.34
    axes[1].bar(x - w / 2, npvs, width=w, color="#0072b2", label="Schedule NPV")
    axes[1].bar(x + w / 2, bounds, width=w, color="#bdbdbd", label="BZ LP upper bound")
    axes[1].set_xticks(x, [f"{int(100 * d)}%" for d in rates])
    axes[1].set_xlabel("Annual discount rate")
    axes[1].set_ylabel("Discounted value (M$)")
    axes[1].set_title("Cordillera porphyry NPV vs LP upper bound")
    axes[1].legend()
    fig.savefig(OUT / "l01_discounting_and_gap.png")
    plt.close(fig)
    print(f"L01: rates={rates}, npvs={[round(v, 1) for v in npvs]}, bounds={[round(b, 1) for b in bounds]}")


def render_l02() -> None:
    T = 10
    p = ms.datasets.porphyry_cu_au(seed=2026, scale="reblocked", n_periods=T)
    model, arcs = p["model"], p["arcs"]
    nx, ny, nz = model["count"]
    dx, _, dz = model["size"]
    _, _, z0 = model["origin"]

    res = ms.schedule_openpit_dbs(
        arcs,
        p["horizon"],
        p["destinations"],
        p["capacities"],
        block_model=model,
        exact_threshold_block_periods=0,
        seed=2026,
    )
    design = ms.generate_schedule_phases(
        res, arcs, block_model=model, min_mining_width_m=45.0, min_pushback_width_m=45.0
    )
    assert res.verify_balance() <= 1e-9

    iy = ny // 2
    air = model["columns"]["weathering"].reshape(nz, ny, nx)[:, iy, :] == 0
    x_e = np.arange(nx + 1) * dx
    z_e = z0 + np.arange(nz + 1) * dz

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.8), constrained_layout=True)
    tbar = np.where(air, np.nan, res.expected_extraction_time.reshape(nz, ny, nx)[:, iy, :])
    cmap_t = plt.get_cmap("cividis").copy()
    cmap_t.set_bad("#f7f7f7")
    im0 = axes[0].pcolormesh(x_e, z_e, tbar, cmap=cmap_t)
    axes[0].set_title("Expected extraction year t_bar from BZ LP")
    axes[0].set_xlabel("Local Easting (m)")
    axes[0].set_ylabel("Elevation (m RL)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04, label="t_bar (year)")

    base_pal = [
        "#0072b2",
        "#56b4e9",
        "#009e73",
        "#e69f00",
        "#d55e00",
        "#cc79a7",
        "#6a51a3",
        "#8c564b",
        "#17becf",
        "#bcbd22",
    ]
    ph_cols = ["#e5e5e5"] + [base_pal[k % len(base_pal)] for k in range(design.num_phases)]
    cmap_ph = ListedColormap(ph_cols).copy()
    cmap_ph.set_bad("#f7f7f7")
    norm_ph = BoundaryNorm(np.arange(-1.5, design.num_phases + 0.5, 1.0), cmap_ph.N)
    ph_sec = np.where(air, np.nan, design.phase_id.reshape(nz, ny, nx)[:, iy, :].astype(float))
    im1 = axes[1].pcolormesh(x_e, z_e, ph_sec, cmap=cmap_ph, norm=norm_ph)
    axes[1].set_title("Precedence-closed pushback phases (section)")
    axes[1].set_xlabel("Local Easting (m)")
    axes[1].set_ylabel("Elevation (m RL)")
    fig.colorbar(im1, ax=axes[1], ticks=range(-1, design.num_phases), fraction=0.046, pad=0.04, label="Phase")
    fig.savefig(OUT / "l02_dbs_and_phases.png")
    plt.close(fig)
    print(f"L02: npv=${res.npv / 1e6:.1f}M, lp=${res.lp_upper_bound / 1e6:.1f}M, phases={design.num_phases}")


def render_l03() -> None:
    T = 6
    p = ms.datasets.porphyry_cu_au(seed=2026, scale="stochastic", n_periods=T)
    lane_s = p["lane_stages"]
    lane = ms.optimize_lane_cutoffs(
        lane_s["tonnes"], lane_s["grades"], lane_s["config"], num_reserve_steps=200
    )

    dests = [p["destinations"][0], p["destinations"][2]]
    sp = ms.StockpileSpec(
        "low_grade",
        "cu",
        num_bins=3,
        min_grade=0.18,
        max_grade=0.45,
        holding_cost_per_t=0.15,
        reclaim_cost_per_t=1.20,
    )
    res = ms.schedule_openpit_stockpiles_blending(
        p["arcs"],
        p["horizon"],
        dests,
        [sp],
        p["capacities"],
        [ms.BlendingConstraint("mill", "arsenic_ppm", max_grade=180.0)],
        block_model=p["model"],
        attributes={"arsenic_ppm": p["attributes"]["arsenic_ppm"]},
        run_mixing_pass=True,
        seed=2026,
    )
    assert res.verify_balance() <= 1e-9
    tab = res.table()

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.8), constrained_layout=True)
    steps = np.arange(len(lane.cutoff_dp))
    axes[0].plot(steps, lane.cutoff_dp, color="#0072b2", lw=2, label="DP optimal cut-off")
    axes[0].plot(steps, lane.cutoff_lane, color="#d55e00", lw=1.8, ls="--", label="Lane fixed point")
    axes[0].set_xlabel("Reserve step")
    axes[0].set_ylabel("Cut-off grade (% Cu)")
    axes[0].set_title("Declining cut-off grade over mine life")
    axes[0].legend()

    x = np.arange(T)
    axes[1].bar(x, np.asarray(tab["mill_direct_tonnes"]) / 1e6, color="#0072b2", label="Mill direct")
    axes[1].bar(
        x,
        np.asarray(tab["mill_reclaim_tonnes"]) / 1e6,
        bottom=np.asarray(tab["mill_direct_tonnes"]) / 1e6,
        color="#56b4e9",
        label="Stockpile reclaim",
    )
    axes[1].set_xticks(x, [f"Y{t + 1}" for t in range(T)])
    axes[1].set_ylabel("Mill feed (Mt/yr)")
    axes[1].set_title("Direct feed, reclaim, and arsenic blend cap")
    axes[1].legend(loc="upper left", fontsize=8)
    ax2 = axes[1].twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, np.asarray(tab["mill_arsenic_ppm_grade"]), color="#d55e00", marker="o", lw=1.8)
    ax2.axhline(180.0, color="#d55e00", ls=":", lw=1.2)
    ax2.set_ylabel("Mill arsenic (ppm)", color="#d55e00")
    ax2.set_ylim(0, 220)
    fig.savefig(OUT / "l03_cutoff_and_stockpile.png")
    plt.close(fig)
    print(
        f"L03: lane_dp=${lane.npv_dp / 1e6:.1f}M, v_bin=${res.v_bin / 1e6:.1f}M, v_mix=${res.v_mix / 1e6:.1f}M"
    )


def render_l04() -> None:
    bundle = ms.datasets.orogenic_au_vein_schedule(seed=2026, n_levels=5)
    act = bundle["activity"]
    ug = ms.schedule_underground_activities(
        act["horizon"], act["rates"], act["capacities"], seed=42, **act["dev"], **act["stopes"]
    )
    assert ug.verify() <= 1e-9

    fig, ax = plt.subplots(figsize=(9.8, 4.9), constrained_layout=True)
    plt.rcParams["axes.prop_cycle"] = plt.cycler(
        color=["#0072b2", "#56b4e9", "#009e73", "#d55e00", "#8c8c8c"]
    )
    plot.plot_underground_gantt(ug, ax=ax)
    ax.set_title(f"Archean gold vein 24-month activity schedule (NPV ${ug.npv / 1e6:.1f}M, 45 d cure)")
    ax.set_xlabel("Monthly period")
    fig.savefig(OUT / "l04_underground_and_transition.png")
    plt.close(fig)
    print(f"L04: ug_npv=${ug.npv / 1e6:.2f}M, primary={np.flatnonzero(ug.stope_is_primary).tolist()}")


def render_l05() -> None:
    T, S = 6, 16
    p = ms.datasets.porphyry_cu_au(seed=2026, scale="stochastic", n_periods=T, n_realisations=S)
    n = p["meta"]["n_blocks"]
    arcs = p["arcs"]
    cu = p["realisations"]["cu"]
    tonnes = p["realisations"]["tonnes"]
    horizon = ms.Horizon([1.0] * T, discount_rate=0.08, geological_risk_rate=0.14)
    dests = [
        ms.DestinationRule(
            "mill",
            "mill",
            metal_attribute="cu",
            recovery=0.89,
            net_price=85.5,
            processing_cost_per_t=15.5,
            mining_cost_per_t=2.85,
        ),
        ms.DestinationRule("waste", "waste", mining_cost_per_t=2.85),
    ]
    targets = [
        ms.TargetDeviationRow("mining", "total_tonnes", upper=[22.0e6] * T, surplus_penalty=45.0),
        ms.TargetDeviationRow(
            "milling",
            "ore_tonnes:mill",
            lower=[8.0e6] * T,
            upper=[10.5e6] * T,
            shortfall_penalty=22.0,
            surplus_penalty=22.0,
        ),
    ]
    sto = ms.schedule_stochastic(
        n, S, arcs, horizon, dests, targets, tonnes=tonnes, realizations={"cu": cu}, seed=42
    )
    det = ms.schedule_stochastic(
        n,
        1,
        arcs,
        horizon,
        dests,
        targets,
        tonnes=tonnes,
        realizations={"cu": cu.mean(axis=1, keepdims=True)},
        seed=42,
    )
    ev_sto = ms.evaluate_fixed_schedule(
        sto.period, S, horizon, dests, targets, tonnes=tonnes, realizations={"cu": cu}
    )
    ev_det = ms.evaluate_fixed_schedule(
        det.period, S, horizon, dests, targets, tonnes=tonnes, realizations={"cu": cu}
    )
    r_sto = ms.summarize_period_schedule(ev_sto, destinations=dests)
    r_det = ms.summarize_period_schedule(ev_det, destinations=dests)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8), constrained_layout=True)
    x = np.arange(T)
    for rep, name, col, ls in ((r_sto, "Stochastic", "#0072b2", "-"), (r_det, "Mean-model", "#d55e00", "--")):
        axes[0].fill_between(
            x,
            np.asarray(rep["cumulative_npv_p10"]) / 1e6,
            np.asarray(rep["cumulative_npv_p90"]) / 1e6,
            color=col,
            alpha=0.2,
        )
        axes[0].plot(
            x, np.asarray(rep["cumulative_npv"]) / 1e6, color=col, ls=ls, marker="o", lw=2, label=name
        )
    axes[0].set_xticks(x, [f"Y{t + 1}" for t in range(T)])
    axes[0].set_ylabel("Cumulative NPV (M$)")
    axes[0].set_title(
        f"Stochastic vs mean-model P10-P90 (VSS ${(ev_sto.objective - ev_det.objective) / 1e6:+.1f}M)"
    )
    axes[0].legend()

    # Short-term monthly disaggregation of the first 2 years of Cordillera Porphyry with Month 4 crusher reline
    p2 = ms.datasets.porphyry_cu_au(seed=2026, scale="stochastic", n_periods=2)
    dbs = ms.schedule_openpit_dbs(
        p2["arcs"],
        ms.Horizon([1.0, 1.0], discount_rate=0.08),
        p2["destinations"],
        [ms.CapacityLimit("mining", "total_tonnes", upper=[18.0e6, 18.0e6])],
        block_model=p2["model"],
        exact_threshold_block_periods=0,
        seed=2026,
    )
    keep = np.flatnonzero(dbs.period >= 0)
    idx = -np.ones(dbs.num_blocks, dtype=np.int64)
    idx[keep] = np.arange(len(keep))
    u_arcs = np.array(
        [(idx[a], idx[b]) for a, b in p2["arcs"] if idx[a] >= 0 and idx[b] >= 0], dtype=np.int64
    )
    year = dbs.period[keep]
    poly = {
        "protocol": 1,
        "kind": "table",
        "columns": {
            "x": dbs.x[keep],
            "y": dbs.y[keep],
            "z": dbs.z[keep],
            "tonnes": dbs.tonnes[keep],
            "cu": dbs.attribute("cu")[keep],
        },
    }
    crusher = [1.0] * 24
    crusher[3] = 0.25
    cal = ms.AvailabilityCalendar(
        [f"M{b + 1:02d}" for b in range(24)],
        [730.0] * 24,
        [b // 12 for b in range(24)],
        resource_availability={"crusher": crusher},
        discount_rate_annual=0.08,
    )
    ut = dbs.tonnes[keep]
    rock = max(ut[year == t].sum() for t in (0, 1))
    st_res = ms.schedule_shortterm(
        u_arcs,
        cal,
        p2["destinations"],
        [
            ms.EquipmentRateLimit("shovel", "total_tonnes", 1.35 * rock / 12 / 730.0),
            ms.EquipmentRateLimit("crusher", "destination_tonnes:mill", 0.85 * rock / 12 / 730.0),
        ],
        polygons_table=poly,
        parent_targets=[ms.ParentPeriodTarget(t, year == t) for t in (0, 1)],
    )
    assert st_res.verify() <= 1e-9
    st_rep = st_res.period_table()
    xm = np.arange(24)
    axes[1].bar(xm, np.asarray(st_rep["mill_tonnes"]) / 1e6, color="#0072b2", label="Mill feed")
    axes[1].bar(
        xm,
        np.asarray(st_rep["waste_tonnes"]) / 1e6,
        bottom=np.asarray(st_rep["mill_tonnes"]) / 1e6,
        color="#bdbdbd",
        label="Waste",
    )
    axes[1].set_xticks(xm[::3], [f"M{b + 1}" for b in range(0, 24, 3)])
    axes[1].set_ylabel("Monthly rock (Mt/mo)")
    axes[1].set_title("24-month short-term plan (M04 crusher reline 25%)")
    axes[1].legend(fontsize=8)
    fig.savefig(OUT / "l05_stochastic_and_shortterm.png")
    plt.close(fig)
    print(
        f"L05: vss=${(ev_sto.objective - ev_det.objective) / 1e6:+.1f}M, st_obj=${st_res.objective / 1e6:.1f}M"
    )


if __name__ == "__main__":
    render_l01()
    render_l02()
    render_l03()
    render_l04()
    render_l05()
