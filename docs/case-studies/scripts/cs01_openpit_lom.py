"""Case study 1: Cordillera Cu-Au porphyry life-of-mine plan from 3D DBS to dumps.

Runs the full open-pit scheduling chain on ms.datasets.porphyry_cu_au(scale="reblocked",
n_periods=10): 3D direct block scheduling (Bienstock-Zuckerberg + TopoSort), width-enforced
pushback phases + phase-bench scheduling with capacity probing & diamond cuts, Lane cut-off
policy, grade-binned low-grade stockpile + arsenic blending cap, and multi-lift waste dump
landform placement.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import minescheduling as ms
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

OUT = Path(__file__).resolve().parents[1] / "images"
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


def main() -> None:
    T = 8
    p = ms.datasets.porphyry_cu_au(seed=2026, scale="stochastic", n_periods=T)
    model = p["model"]
    arcs = p["arcs"]
    horizon = p["horizon"]
    destinations = [p["destinations"][0], p["destinations"][2]]  # mill + waste
    capacities = p["capacities"]
    nx, ny, nz = model["count"]
    dx, _, dz = model["size"]
    _, _, z0 = model["origin"]

    # 1. 3D Direct block schedule over 10-year LOM (24 Mt/yr mining, 11 Mt/yr mill)
    dbs = ms.schedule_openpit_dbs(
        arcs,
        horizon,
        destinations,
        capacities,
        block_model=model,
        exact_threshold_block_periods=0,
        toposort_variants=range(1, 15),
        seed=2026,
    )
    assert dbs.verify_balance() <= 1e-9
    assert dbs.npv <= dbs.lp_upper_bound * (1 + 1e-7)
    dbs_tab = dbs.period_table()
    print(
        f"DBS (3D {nx}x{ny}x{nz}): mined={int((dbs.period >= 0).sum())}/{p['meta']['n_rock_blocks']} rock blocks, "
        f"total_rock={np.asarray(dbs_tab['mined_tonnes']).sum() / 1e6:.1f} Mt, "
        f"npv=${dbs.npv / 1e6:,.1f}M, lp=${dbs.lp_upper_bound / 1e6:,.1f}M, gap={100 * dbs.gap_rel:.2f}%"
    )

    # 2. Pushback phase design (exact width MIP) + phase-bench schedule with probing & diamond cuts
    phases = ms.generate_schedule_phases(
        dbs,
        arcs,
        block_model=model,
        min_mining_width_m=60.0,
        min_pushback_width_m=60.0,
        exact_width_mip=True,
    )
    i, j = arcs[:, 0], arcs[:, 1]
    for k in range(phases.num_phases):
        inside = (phases.phase_id >= 0) & (phases.phase_id <= k)
        assert np.all(~inside[i] | inside[j])
    pb_plain = ms.schedule_phase_benches(
        phases.phase_id, arcs, horizon, destinations, capacities, block_model=model, bench_lag=0, seed=2026
    )
    pb_tight = ms.schedule_phase_benches(
        phases.phase_id,
        arcs,
        horizon,
        destinations,
        capacities,
        block_model=model,
        bench_lag=0,
        capacity_probing=True,
        diamond_cuts=True,
        seed=2026,
    )
    assert pb_tight.verify_balance() <= 1e-9
    assert pb_tight.lp_upper_bound <= pb_plain.lp_upper_bound * (1 + 1e-9)
    print(
        f"Phases: K={phases.num_phases}, tonnes={np.round(phases.phase_tonnes / 1e6, 1).tolist()} Mt, "
        f"width_loss={phases.width_loss_tonnes / 1e6:.1f} Mt, exact_mip={phases.width_mip_optimal}"
    )
    print(
        f"Phase-bench: npv=${pb_tight.npv / 1e6:,.1f}M, LP plain=${pb_plain.lp_upper_bound / 1e6:,.1f}M, "
        f"LP tight=${pb_tight.lp_upper_bound / 1e6:,.1f}M, gap={100 * pb_tight.gap_rel:.2f}%"
    )

    # 2b. Lane cut-off policy over 5 deposit stages (36 Mt/stage)
    lane_s = p["lane_stages"]
    lane = ms.optimize_lane_cutoffs(
        lane_s["tonnes"], lane_s["grades"], lane_s["config"], num_reserve_steps=150
    )
    assert lane.npv_dp >= lane.npv_lane_fixed_point - 1e-9
    assert lane.npv_dp >= lane.npv_breakeven - 1e-9
    print(
        f"Lane cut-offs: DP=${lane.npv_dp / 1e6:,.1f}M, Lane=${lane.npv_lane_fixed_point / 1e6:,.1f}M, "
        f"Breakeven=${lane.npv_breakeven / 1e6:,.1f}M, start_cutoff={lane.cutoff_dp[0]:.3f} % Cu"
    )

    # 3. Low-grade stockpile (3 grade bins) + enargite arsenic blending cap (<= 180 ppm to concentrator)
    arsenic = p["attributes"]["arsenic_ppm"]
    pile = ms.StockpileSpec(
        "low_grade",
        "cu",
        num_bins=3,
        min_grade=0.18,
        max_grade=0.45,
        holding_cost_per_t=0.15,
        reclaim_cost_per_t=1.20,
    )
    blend = [ms.BlendingConstraint("mill", "arsenic_ppm", max_grade=180.0)]
    sp = ms.schedule_openpit_stockpiles_blending(
        arcs,
        horizon,
        destinations,
        [pile],
        capacities,
        blend,
        block_model=model,
        attributes={"arsenic_ppm": arsenic},
        toposort_variants=range(1, 15),
        run_mixing_pass=True,
        seed=2026,
    )
    assert sp.verify_balance() <= 1e-9
    sp_tab = sp.table()
    assert np.all(np.nan_to_num(sp_tab["mill_arsenic_ppm_grade"]) <= 180.0 + 1e-6)
    print(
        f"Stockpile+Blend: v_bin=${sp.v_bin / 1e6:,.1f}M, v_true=${sp.v_true_of_binned_plan / 1e6:,.1f}M, "
        f"v_mix=${sp.v_mix / 1e6:,.1f}M, lp=${sp.lp_upper_bound / 1e6:,.1f}M"
    )

    # 4. Multi-lift waste dump placement from stripped waste (loose Mm3 at swell 1.35 / density 2.65)
    waste_vol = np.asarray(sp_tab["waste_direct_tonnes"]) / 2.65 * 1.35 / 1e6
    gm_vol = np.array([0.8, 0.7, 0.5, 0.4, 0.0, 0.0, 0.0, 0.0])
    vol_mat = np.vstack([waste_vol * 0.55, waste_vol * 0.45, gm_vol])
    d_names = ["TSF buttress", "West L1", "West L2", "South L1", "South L2", "Topsoil pile", "Rehab cap"]
    tot_w = float(waste_vol.sum())
    d_cap = np.array(
        [max(4.0, 0.14 * tot_w), 0.28 * tot_w, 0.24 * tot_w, 0.30 * tot_w, 0.26 * tot_w, 3.0, 2.8]
    )
    lifts = np.array([[1, 2], [3, 4], [2, 6]])
    full_by = np.array([2, -1, -1, -1, -1, -1, -1])
    is_pile = np.arange(7) == 5
    dist = np.full((3, 7, T), np.nan)
    dist[0, :5] = np.array([2.4, 1.6, 1.9, 2.9, 3.3])[:, None]
    dist[1, :5] = np.array([2.1, 2.8, 3.1, 1.7, 2.0])[:, None]
    dist[:2, 3:5, 0] = np.nan  # South valley pad permitted from Year 2
    dist[2, 5] = 1.2
    rehandle = np.full((7, 7, T), np.nan)
    rehandle[5, 6] = 2.2
    dumps = {
        obj: ms.schedule_waste_dumps(
            vol_mat,
            d_cap,
            dist,
            lifts=lifts,
            full_by=full_by,
            stockpile=is_pile,
            rehandle_distance=rehandle,
            objective=obj,
        )
        for obj in ("work", "balance", "weighted")
    }
    assert all(r.verify() <= 1e-9 for r in dumps.values())
    for obj, r in dumps.items():
        print(
            f"Dump ({obj:8s}): total_work={r.total_work:.1f} Mm3*km, total_change={r.total_deviation:.1f}, peak={r.work.max():.1f}"
        )

    # Figure 1: Central E-W section of 3D DBS schedule and width-enforced phases beneath terrain
    iy_mid = ny // 2
    w_3d = model["columns"]["weathering"].reshape(nz, ny, nx)
    air_sec = w_3d[:, iy_mid, :] == 0
    x_e = np.arange(nx + 1) * dx
    z_e = z0 + np.arange(nz + 1) * dz

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0), constrained_layout=True)
    per_sec = np.where(air_sec, np.nan, dbs.period.reshape(nz, ny, nx)[:, iy_mid, :].astype(float))
    cmap_p = ListedColormap(
        [
            "#e5e5e5",
            "#0072b2",
            "#2b8cbe",
            "#56b4e9",
            "#009e73",
            "#66c2a4",
            "#e69f00",
            "#f4a582",
            "#d55e00",
            "#cc79a7",
            "#6a51a3",
        ][: T + 1]
    ).copy()
    cmap_p.set_bad("#f7f7f7")
    norm_p = BoundaryNorm(np.arange(-1.5, T, 1.0), cmap_p.N)
    im0 = axes[0].pcolormesh(x_e, z_e, per_sec, cmap=cmap_p, norm=norm_p)
    axes[0].set_title(f"3D DBS section (NPV ${dbs.npv / 1e6:,.0f}M, gap {100 * dbs.gap_rel:.1f}%)")
    axes[0].set_xlabel("Local Easting (m)")
    axes[0].set_ylabel("Elevation (m RL)")
    fig.colorbar(
        im0, ax=axes[0], ticks=range(-1, T, 2), fraction=0.046, pad=0.04, label="Mining year (-1 = unmined)"
    )

    ph_sec = np.where(air_sec, np.nan, phases.phase_id.reshape(nz, ny, nx)[:, iy_mid, :].astype(float))
    ph_cols = ["#e5e5e5", "#0072b2", "#56b4e9", "#e69f00", "#d55e00", "#009e73", "#cc79a7"][
        : phases.num_phases + 1
    ]
    cmap_ph = ListedColormap(ph_cols).copy()
    cmap_ph.set_bad("#f7f7f7")
    norm_ph = BoundaryNorm(np.arange(-1.5, phases.num_phases, 1.0), cmap_ph.N)
    im1 = axes[1].pcolormesh(x_e, z_e, ph_sec, cmap=cmap_ph, norm=norm_ph)
    axes[1].set_title(f"Width-enforced pushback phases ({phases.num_phases} phases, exact MIP)")
    axes[1].set_xlabel("Local Easting (m)")
    axes[1].set_ylabel("Elevation (m RL)")
    fig.colorbar(im1, ax=axes[1], ticks=range(-1, phases.num_phases), fraction=0.046, pad=0.04, label="Phase")
    fig.savefig(OUT / "cs01_pit_and_phases.png")
    plt.close(fig)

    # Figure 2: Stockpile + arsenic blending + cumulative NPV vs LP bounds
    fig2, axes2 = plt.subplots(1, 2, figsize=(10.8, 3.9), constrained_layout=True)
    x = np.arange(T)
    p_lbl = [f"Y{t + 1}" for t in range(T)]
    md = np.asarray(sp_tab["mill_direct_tonnes"]) / 1e6
    mr = np.asarray(sp_tab["mill_reclaim_tonnes"]) / 1e6
    lg_in = np.asarray(sp_tab["low_grade_inflow_tonnes"]) / 1e6
    ws = np.asarray(sp_tab["waste_direct_tonnes"]) / 1e6
    axes2[0].bar(x, md, color="#0072b2", label="Mill direct")
    axes2[0].bar(x, mr, bottom=md, color="#56b4e9", label="Stockpile reclaim")
    axes2[0].bar(x, lg_in, bottom=md + mr, color="#e69f00", label="To low-grade pile")
    axes2[0].bar(x, ws, bottom=md + mr + lg_in, color="#bdbdbd", label="Waste")
    axes2[0].set_xticks(x, p_lbl)
    axes2[0].set_ylabel("Annual tonnes (Mt)")
    axes2[0].set_title("Ore routing, stockpile reclaim, and arsenic blend cap")
    axes2[0].legend(loc="upper right", fontsize=7.2)
    ax_as = axes2[0].twinx()
    ax_as.spines["top"].set_visible(False)
    ax_as.plot(x, np.asarray(sp_tab["mill_arsenic_ppm_grade"]), color="#d55e00", marker="o", lw=1.8)
    ax_as.axhline(180.0, color="#d55e00", ls=":", lw=1.3)
    ax_as.set_ylabel("Mill feed As (ppm)", color="#d55e00")
    ax_as.set_ylim(0, 220)

    dbs_cum = np.cumsum(np.asarray(dbs_tab["discounted_cash_flow"])) / 1e6
    sp_cum = np.cumsum(np.asarray(sp_tab["discounted_cash_flow"])) / 1e6
    axes2[1].plot(x, dbs_cum, color="#0072b2", marker="o", lw=2, label="DBS (unblended)")
    axes2[1].plot(x, sp_cum, color="#d55e00", marker="s", lw=2, label="Stockpile + As blend")
    axes2[1].axhline(dbs.lp_upper_bound / 1e6, color="#0072b2", ls="--", lw=1.1, label="DBS LP bound")
    axes2[1].axhline(sp.lp_upper_bound / 1e6, color="#d55e00", ls=":", lw=1.2, label="Stockpile LP bound")
    axes2[1].set_xticks(x, p_lbl)
    axes2[1].set_ylabel("Cumulative NPV (M$)")
    axes2[1].set_title("Cumulative discounted cash flow vs LP bounds")
    axes2[1].legend(fontsize=7.5)
    fig2.savefig(OUT / "cs01_stockpile_and_npv.png")
    plt.close(fig2)

    # Figure 3: Waste dumps
    fig3, axes3 = plt.subplots(1, 2, figsize=(10.8, 3.8), constrained_layout=True)
    for name, col, ls in (
        ("work", "#0072b2", "-"),
        ("balance", "#009e73", "--"),
        ("weighted", "#d55e00", "-."),
    ):
        axes3[0].plot(
            x,
            dumps[name].work,
            color=col,
            ls=ls,
            marker="o",
            lw=2,
            label=f"{name} ({dumps[name].total_work:.1f} Mm3*km)",
        )
    axes3[0].set_xticks(x, p_lbl)
    axes3[0].set_ylabel("Annual haulage work (Mm3*km)")
    axes3[0].set_title("Waste haulage work by dump objective")
    axes3[0].legend(fontsize=7.8)

    w_res = dumps["weighted"]
    pal = ["#1a1a1a", "#0072b2", "#56b4e9", "#009e73", "#cc79a7", "#e69f00", "#d55e00"]
    bot = np.zeros(T)
    for j_idx, nm in enumerate(d_names):
        vals = w_res.content[j_idx]
        if vals.max() > 0:
            axes3[1].bar(x, vals, bottom=bot, color=pal[j_idx], label=nm)
            bot = bot + vals
    axes3[1].set_xticks(x, p_lbl)
    axes3[1].set_ylabel("Cumulative dump volume (Mm3 loose)")
    axes3[1].set_title("Weighted landform build-out by lift")
    axes3[1].legend(fontsize=7.2, ncol=2, loc="upper left")
    fig3.savefig(OUT / "cs01_waste_dumps.png")
    plt.close(fig3)


if __name__ == "__main__":
    main()
