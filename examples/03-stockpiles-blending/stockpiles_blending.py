"""Optimize Lane cut-offs and route the 3D Cordillera porphyry through a stockpile under an arsenic cap.

Run with ``mise run examples``. The asserts are the invariants every result must meet.
"""

from pathlib import Path

import minescheduling as ms
import numpy as np

HERE = Path(__file__).parent

T = 6
p = ms.datasets.porphyry_cu_au(seed=2026, scale="stochastic", n_periods=T)

# --- Lane's cut-off policy on the 5-stage Cordillera reserve (36 Mt/stage) ------------
lane_s = p["lane_stages"]
lane = ms.optimize_lane_cutoffs(lane_s["tonnes"], lane_s["grades"], lane_s["config"], num_reserve_steps=200)
print(lane)
assert lane.npv_dp >= lane.npv_lane_fixed_point - 1e-9
assert lane.npv_dp >= lane.npv_breakeven - 1e-9
open_steps = ~np.isnan(lane.cutoff_dp)
print("DP cut-off (% Cu), first 5 steps:", np.round(lane.cutoff_dp[:5], 3))
print("Lane cut-off (% Cu), first 5 steps:", np.round(lane.cutoff_lane[:5], 3))
print(
    f"DP NPV ${lane.npv_dp / 1e6:,.1f}M vs Lane ${lane.npv_lane_fixed_point / 1e6:,.1f}M "
    f"vs breakeven ${lane.npv_breakeven / 1e6:,.1f}M; mine life {lane.mine_life_years_dp:.2f} yr"
)

# --- Stockpile bin edges on the Cordillera rock Cu grades ------------------------------
model = p["model"]
rock = model["columns"]["density"].ravel() > 0.0
cu_rock = model["columns"]["cu"].ravel()[rock]
t_rock = model["columns"]["density"].ravel()[rock] * float(np.prod(model["size"]))
lg_mask = (cu_rock >= 0.18) & (cu_rock <= 0.45)
edges, proxy = ms.stockpile_bin_edges(cu_rock[lg_mask], t_rock[lg_mask], 3)
_, quantile_proxy = ms.stockpile_bin_edges(cu_rock[lg_mask], t_rock[lg_mask], 3, method="quantile")
print(
    "DP bin edges (% Cu):",
    np.round(edges, 3),
    f"proxy {proxy / 1e6:,.2f} vs quantile {quantile_proxy / 1e6:,.2f}",
)
assert proxy <= quantile_proxy + 1e-9

# --- 3D pit routing with 3-bin low-grade stockpile and 180 ppm arsenic blend cap -------
dests = [p["destinations"][0], p["destinations"][2]]  # mill + waste
stockpile = ms.StockpileSpec(
    "low_grade",
    "cu",
    num_bins=3,
    min_grade=0.18,
    max_grade=0.45,
    holding_cost_per_t=0.15,
    reclaim_cost_per_t=1.20,
)
blending = [ms.BlendingConstraint("mill", "arsenic_ppm", max_grade=180.0)]
res = ms.schedule_openpit_stockpiles_blending(
    p["arcs"],
    p["horizon"],
    dests,
    [stockpile],
    p["capacities"],
    blending,
    block_model=model,
    attributes={"arsenic_ppm": p["attributes"]["arsenic_ppm"]},
    run_mixing_pass=True,
    seed=2026,
)
print(res)
print(
    f"V_bin ${res.v_bin / 1e6:,.1f}M <= V_true ${res.v_true_of_binned_plan / 1e6:,.1f}M "
    f"<= V_bin + dV ${(res.v_bin + res.delta_v_bound) / 1e6:,.1f}M; "
    f"V_mix ${res.v_mix / 1e6:,.1f}M <= ${res.v_mix_upper_bound / 1e6:,.1f}M; "
    f"LP bound ${res.lp_upper_bound / 1e6:,.1f}M"
)

assert res.v_bin <= res.v_true_of_binned_plan + 1e-5
assert res.v_true_of_binned_plan <= res.v_bin + res.delta_v_bound + 1e-5
assert res.v_mix >= res.v_true_of_binned_plan - 1e-5
assert res.v_mix <= res.lp_upper_bound + 1e-5
assert res.verify_balance() <= 1e-9

table = res.table()
as_grade = np.nan_to_num(table["mill_arsenic_ppm_grade"])
assert np.all(as_grade <= 180.0 + 1e-6)
print(
    table.to_pandas()[
        [
            "period",
            "mined_tonnes",
            "mill_direct_tonnes",
            "mill_reclaim_tonnes",
            "low_grade_closing_tonnes",
            "mill_arsenic_ppm_grade",
        ]
    ].round(1)
)

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight", "font.size": 9})

    fig, ax = plt.subplots(figsize=(7.6, 3.6), constrained_layout=True)
    steps = np.arange(len(lane.cutoff_dp))
    ax.plot(steps, lane.cutoff_dp, color="#0072b2", lw=2.0, label=f"DP optimal (${lane.npv_dp / 1e6:,.0f}M)")
    ax.plot(
        steps,
        lane.cutoff_lane,
        color="#d55e00",
        lw=1.7,
        ls="--",
        label=f"Lane fixed point (${lane.npv_lane_fixed_point / 1e6:,.0f}M)",
    )
    ax.set_xlabel("Reserve step")
    ax.set_ylabel("Cut-off grade (% Cu)")
    ax.set_title("Cordillera porphyry Lane cut-off trajectory")
    ax.legend()
    fig.savefig(HERE / "lane_cutoffs.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.7), constrained_layout=True)
    x = np.arange(T)
    lbls = [f"Y{t + 1}" for t in range(T)]
    md = np.asarray(table["mill_direct_tonnes"]) / 1e6
    mr = np.asarray(table["mill_reclaim_tonnes"]) / 1e6
    lg = np.asarray(table["low_grade_inflow_tonnes"]) / 1e6
    axes[0].bar(x, md, color="#0072b2", label="Mill direct")
    axes[0].bar(x, mr, bottom=md, color="#56b4e9", label="Reclaim")
    axes[0].bar(x, lg, bottom=md + mr, color="#e69f00", label="To stockpile")
    axes[0].set_xticks(x, lbls)
    axes[0].set_ylabel("Annual tonnes (Mt)")
    axes[0].set_title("Mill feed and low-grade stockpile routing")
    axes[0].legend(fontsize=8)

    axes[1].plot(
        x,
        np.asarray(table["mill_arsenic_ppm_grade"]),
        color="#d55e00",
        marker="o",
        lw=2.0,
        label="Mill As (ppm)",
    )
    axes[1].axhline(180.0, color="#1a1a1a", ls="--", lw=1.2, label="Smelter cap (180 ppm)")
    axes[1].set_xticks(x, lbls)
    axes[1].set_ylabel("Arsenic (ppm)")
    axes[1].set_ylim(0, 220)
    axes[1].set_title("Concentrator feed arsenic compliance")
    axes[1].legend(fontsize=8)
    fig.savefig(HERE / "stockpile_blend.png")
    plt.close(fig)
except ImportError:
    pass
