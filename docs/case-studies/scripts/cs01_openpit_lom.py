"""Case study 1: Open-pit life-of-mine plan from DBS and phases to stockpiles and waste dumps."""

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
        "savefig.dpi": 150,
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
    T, NX, NZ = 6, 18, 6
    model = ms.datasets.synthetic_section(NX, NZ, seed=301)
    arcs = ms.datasets.cone_arcs(model["count"])
    horizon = ms.Horizon([1.0] * T, discount_rate=0.10)
    destinations = [
        ms.DestinationRule(
            "mill",
            "mill",
            metal_attribute="cu",
            recovery=0.88,
            net_price=42.0,
            processing_cost_per_t=12.0,
            mining_cost_per_t=2.0,
        ),
        ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
    ]
    capacities = [
        ms.CapacityLimit("mining", "total_tonnes", upper=[45000.0] * T),
        ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[22000.0] * T),
    ]

    # 1. Direct block schedule
    dbs = ms.schedule_openpit_dbs(
        arcs,
        horizon,
        destinations,
        capacities,
        block_model=model,
        exact_threshold_block_periods=0,
        toposort_variants=range(1, 15),
        seed=301,
    )
    assert dbs.verify_balance() <= 1e-9
    assert dbs.npv <= dbs.lp_upper_bound * (1 + 1e-7)
    print(
        f"DBS: mined={int((dbs.period >= 0).sum())}/{dbs.num_blocks}, npv={dbs.npv:,.0f}, lp={dbs.lp_upper_bound:,.0f}, gap={100 * dbs.gap_rel:.2f}%"
    )

    # 2. Pushback phase design and exact width MIP + phase-bench schedule with probing & cuts
    phases = ms.generate_schedule_phases(
        dbs, arcs, block_model=model, min_mining_width_m=20.0, min_pushback_width_m=20.0, exact_width_mip=True
    )
    i, j = arcs[:, 0], arcs[:, 1]
    for k in range(phases.num_phases):
        inside = (phases.phase_id >= 0) & (phases.phase_id <= k)
        assert np.all(~inside[i] | inside[j])
    pb_plain = ms.schedule_phase_benches(
        phases.phase_id, arcs, horizon, destinations, capacities, block_model=model, bench_lag=0, seed=301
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
        seed=301,
    )
    assert pb_tight.verify_balance() <= 1e-9
    assert pb_tight.lp_upper_bound <= pb_plain.lp_upper_bound * (1 + 1e-9)
    print(
        f"Phases: K={phases.num_phases}, tonnes={np.round(phases.phase_tonnes / 1e3, 1).tolist()} kt, "
        f"width_loss={phases.width_loss_tonnes / 1e3:.1f} kt, exact_mip={phases.width_mip_optimal}"
    )
    print(
        f"Phase-bench: npv={pb_tight.npv:,.0f}, LP plain={pb_plain.lp_upper_bound:,.0f}, "
        f"LP tight={pb_tight.lp_upper_bound:,.0f}, gap={100 * pb_tight.gap_rel:.2f}%"
    )

    # 2b. Lane cut-off policy over 5 deposit stages
    l_rng = np.random.default_rng(301)
    stage_grades = l_rng.lognormal(mean=-0.3, sigma=0.65, size=(5, 12))
    stage_w = l_rng.uniform(0.6, 1.4, size=(5, 12))
    stage_t = stage_w / stage_w.sum(axis=1, keepdims=True) * 40000.0
    lane_cfg = ms.LaneConfig(
        price=42.0,
        selling_cost=2.0,
        milling_cost_per_t=12.0,
        mining_cost_per_t=2.0,
        fixed_cost_per_year=12000.0,
        recovery=0.88,
        mining_capacity_tpy=45000.0,
        milling_capacity_tpy=22000.0,
        refining_capacity_py=18000.0,
        discount_rate=0.10,
    )
    lane = ms.optimize_lane_cutoffs(stage_t, stage_grades, lane_cfg, num_reserve_steps=150)
    assert lane.npv_dp >= lane.npv_lane_fixed_point - 1e-9
    assert lane.npv_dp >= lane.npv_breakeven - 1e-9
    print(
        f"Lane cut-offs: DP={lane.npv_dp:,.0f}, Lane={lane.npv_lane_fixed_point:,.0f}, "
        f"Breakeven={lane.npv_breakeven:,.0f}, start_cutoff={lane.cutoff_dp[0]:.3f}"
    )

    # 3. Stockpile and arsenic blending pass
    arsenic = np.random.default_rng(77).uniform(45.0, 310.0, size=NX * NZ)
    pile = ms.StockpileSpec("low_grade", "cu", num_bins=4, holding_cost_per_t=0.1, reclaim_cost_per_t=0.6)
    blend = [ms.BlendingConstraint("mill", "arsenic_ppm", max_grade=200.0)]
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
        seed=301,
    )
    assert sp.verify_balance() <= 1e-9
    sp_tab = sp.table()
    assert np.all(np.nan_to_num(sp_tab["mill_arsenic_ppm_grade"]) <= 200.0 + 1e-6)
    print(
        f"Stockpile+Blend: v_bin={sp.v_bin:,.0f}, v_true={sp.v_true_of_binned_plan:,.0f}, "
        f"v_mix={sp.v_mix:,.0f}, lp={sp.lp_upper_bound:,.0f}"
    )
    print(
        sp_tab.to_pandas()[
            [
                "period",
                "mined_tonnes",
                "mill_direct_tonnes",
                "mill_reclaim_tonnes",
                "waste_direct_tonnes",
                "low_grade_closing_tonnes",
                "mill_arsenic_ppm_grade",
                "discounted_cash_flow",
            ]
        ]
        .round(1)
        .to_string()
    )

    # 4. Waste dump placement from the stripped waste stream (converted to loose k m3 at swell 1.35 / density 2.7)
    waste_vol = np.asarray(sp_tab["waste_direct_tonnes"]) / 2.7 * 1.35 / 1e3
    gm_vol = np.array([2.0, 1.5, 1.0, 0.0, 0.0, 0.0])
    vol_mat = np.vstack([waste_vol * 0.6, waste_vol * 0.4, gm_vol])
    d_names = ["TSF wall", "East L1", "East L2", "West L1", "West L2", "GM pile", "GM cap"]
    d_cap = np.array([10.0, 12.0, 11.0, 24.0, 16.0, 6.0, 4.5])
    lifts = np.array([[1, 2], [3, 4], [2, 6]])
    full_by = np.array([1, -1, -1, -1, -1, -1, -1])
    is_pile = np.arange(7) == 5
    dist = np.full((3, 7, T), np.nan)
    dist[0, :5] = np.array([2.2, 1.5, 1.8, 2.8, 3.1])[:, None]
    dist[1, :5] = np.array([1.9, 2.7, 3.0, 1.6, 1.9])[:, None]
    dist[:2, 3:5, 0] = np.nan
    dist[2, 5] = 1.1
    rehandle = np.full((7, 7, T), np.nan)
    rehandle[5, 6] = 2.0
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
            f"Dump ({obj}): total_work={r.total_work:.2f}, total_change={r.total_deviation:.2f}, peak={r.work.max():.2f}"
        )

    # Figure 1: DBS section and designed phases
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), constrained_layout=True)
    cmap_p = ListedColormap(["#e5e5e5", "#0072b2", "#56b4e9", "#009e73", "#e69f00", "#d55e00", "#cc79a7"])
    norm_p = BoundaryNorm(np.arange(-1.5, T, 1.0), cmap_p.N)
    im0 = axes[0].imshow(dbs.period.reshape(NZ, NX)[::-1], cmap=cmap_p, norm=norm_p, aspect="auto")
    axes[0].set_title(f"Direct block schedule (NPV {dbs.npv / 1e3:,.0f} k$, gap {100 * dbs.gap_rel:.1f}%)")
    axes[0].set_xlabel("x block index")
    axes[0].set_ylabel("bench (top = 0)")
    fig.colorbar(im0, ax=axes[0], ticks=range(-1, T), fraction=0.046, pad=0.04, label="period")

    ph_cols = ["#e5e5e5", "#0072b2", "#56b4e9", "#e69f00", "#d55e00", "#009e73"][: phases.num_phases + 1]
    cmap_ph = ListedColormap(ph_cols)
    norm_ph = BoundaryNorm(np.arange(-1.5, phases.num_phases, 1.0), cmap_ph.N)
    im1 = axes[1].imshow(phases.phase_id.reshape(NZ, NX)[::-1], cmap=cmap_ph, norm=norm_ph, aspect="auto")
    axes[1].set_title(f"Pushback phases ({phases.num_phases} phases, exact width MIP)")
    axes[1].set_xlabel("x block index")
    axes[1].set_ylabel("bench (top = 0)")
    fig.colorbar(im1, ax=axes[1], ticks=range(-1, phases.num_phases), fraction=0.046, pad=0.04, label="phase")
    fig.savefig(OUT / "cs01_pit_and_phases.png")
    plt.close(fig)

    # Figure 2: Stockpile + blending + cumulative NPV
    fig2, axes2 = plt.subplots(1, 2, figsize=(10.5, 3.8), constrained_layout=True)
    x = np.arange(T)
    p_lbl = list(sp_tab["period"])
    md = np.asarray(sp_tab["mill_direct_tonnes"]) / 1e3
    mr = np.asarray(sp_tab["mill_reclaim_tonnes"]) / 1e3
    lg_in = np.asarray(sp_tab["low_grade_inflow_tonnes"]) / 1e3
    ws = np.asarray(sp_tab["waste_direct_tonnes"]) / 1e3
    axes2[0].bar(x, md, color="#0072b2", label="mill direct")
    axes2[0].bar(x, mr, bottom=md, color="#56b4e9", label="reclaim")
    axes2[0].bar(x, lg_in, bottom=md + mr, color="#e69f00", label="to stockpile")
    axes2[0].bar(x, ws, bottom=md + mr + lg_in, color="#bdbdbd", label="waste")
    axes2[0].set_xticks(x, p_lbl)
    axes2[0].set_ylabel("tonnes (kt)")
    axes2[0].set_title("Blended ore routing and arsenic cap")
    axes2[0].legend(loc="upper left", fontsize=7.5)
    ax_as = axes2[0].twinx()
    ax_as.spines["top"].set_visible(False)
    ax_as.plot(x, np.asarray(sp_tab["mill_arsenic_ppm_grade"]), color="#d55e00", marker="o", lw=1.8)
    ax_as.axhline(200.0, color="#d55e00", ls=":", lw=1.2)
    ax_as.set_ylabel("mill As (ppm)", color="#d55e00")
    ax_as.set_ylim(0, 240)

    dbs_cum = np.cumsum(np.asarray(dbs.period_table()["discounted_cash_flow"])) / 1e3
    sp_cum = np.cumsum(np.asarray(sp_tab["discounted_cash_flow"])) / 1e3
    axes2[1].plot(x, dbs_cum, color="#0072b2", marker="o", lw=2, label="DBS (unblended)")
    axes2[1].plot(x, sp_cum, color="#d55e00", marker="s", lw=2, label="Stockpile + As blend")
    axes2[1].axhline(dbs.lp_upper_bound / 1e3, color="#0072b2", ls="--", lw=1.1, label="DBS LP bound")
    axes2[1].axhline(sp.lp_upper_bound / 1e3, color="#d55e00", ls=":", lw=1.2, label="Stockpile LP bound")
    axes2[1].set_xticks(x, p_lbl)
    axes2[1].set_ylabel("cumulative NPV (k$)")
    axes2[1].set_title("Cumulative NPV vs LP bounds")
    axes2[1].legend(fontsize=7.5)
    fig2.savefig(OUT / "cs01_stockpile_and_npv.png")
    plt.close(fig2)

    # Figure 3: Waste dumps
    fig3, axes3 = plt.subplots(1, 2, figsize=(10.5, 3.7), constrained_layout=True)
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
            label=f"{name} ({dumps[name].total_work:.1f})",
        )
    axes3[0].set_xticks(x, p_lbl)
    axes3[0].set_ylabel("haulage work (km units)")
    axes3[0].set_title("Waste haulage work by objective")
    axes3[0].legend(fontsize=8)

    w_res = dumps["weighted"]
    pal = ["#1a1a1a", "#0072b2", "#56b4e9", "#009e73", "#cc79a7", "#e69f00", "#d55e00"]
    bot = np.zeros(T)
    for j_idx, nm in enumerate(d_names):
        vals = w_res.content[j_idx]
        if vals.max() > 0:
            axes3[1].bar(x, vals, bottom=bot, color=pal[j_idx], label=nm)
            bot = bot + vals
    axes3[1].set_xticks(x, p_lbl)
    axes3[1].set_ylabel("cumulative dump volume")
    axes3[1].set_title("Weighted landform build-out by lift")
    axes3[1].legend(fontsize=7.5, ncol=2, loc="upper left")
    fig3.savefig(OUT / "cs01_waste_dumps.png")
    plt.close(fig3)


if __name__ == "__main__":
    main()
