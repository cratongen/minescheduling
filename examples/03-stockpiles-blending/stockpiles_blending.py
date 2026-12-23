"""Choose a cut-off policy with Lane's three capacities, then route a seeded pit through a
grade-binned stockpile under head-grade limits.

Run with ``mise run examples``. The asserts are the invariants every result must meet.
"""

from pathlib import Path

import minescheduling as ms
import numpy as np

HERE = Path(__file__).parent

# --- Lane's cut-off policy on a five-stage reserve -------------------------------------
rng = np.random.default_rng(1059)
stage_grades = rng.lognormal(mean=-0.3, sigma=0.7, size=(5, 12))
weights = rng.uniform(0.5, 1.5, size=(5, 12))
stage_tonnes = weights / weights.sum(axis=1, keepdims=True) * 2000.0
config = ms.LaneConfig(
    price=12.0,
    selling_cost=2.0,
    milling_cost_per_t=6.0,
    mining_cost_per_t=1.5,
    fixed_cost_per_year=400.0,
    recovery=0.9,
    mining_capacity_tpy=1000.0,
    milling_capacity_tpy=450.0,
    refining_capacity_py=300.0,
    discount_rate=0.12,
)
lane = ms.optimize_lane_cutoffs(stage_tonnes, stage_grades, config, num_reserve_steps=200)
print(lane)
# The DP is exact over threshold policies, so neither Lane's fixed point nor breakeven beats it.
assert lane.npv_dp >= lane.npv_lane_fixed_point - 1e-9
assert lane.npv_dp >= lane.npv_breakeven - 1e-9
open_steps = ~np.isnan(lane.cutoff_dp)
print("DP cut-off, first 5 steps:", np.round(lane.cutoff_dp[:5], 3))
print("Lane cut-off, first 5 steps:", np.round(lane.cutoff_lane[:5], 3))
print(f"mine life {lane.mine_life_years_dp:.2f} years over {open_steps.sum()} open steps")

# --- Stockpile bin edges ---------------------------------------------------------------
grades = np.round(rng.lognormal(-0.5, 0.6, size=200), 3)
tonnes = rng.uniform(100.0, 400.0, size=200)
edges, proxy = ms.stockpile_bin_edges(grades, tonnes, 4)
_, quantile_proxy = ms.stockpile_bin_edges(grades, tonnes, 4, method="quantile")
print("DP edges", np.round(edges, 3), f"proxy {proxy:,.0f} vs quantile {quantile_proxy:,.0f}")
assert proxy <= quantile_proxy + 1e-9

# --- Routing with a stockpile and blending ---------------------------------------------
T = 5
model = ms.datasets.synthetic_section(14, 5, seed=1040)
arcs = ms.datasets.cone_arcs(model["count"])
arsenic = np.random.default_rng(7).uniform(40.0, 320.0, size=int(np.prod(model["count"])))
horizon = ms.Horizon([1.0] * T, discount_rate=0.10)
destinations = [
    ms.DestinationRule(
        "mill",
        "mill",
        metal_attribute="cu",
        recovery=0.88,
        net_price=40.0,
        processing_cost_per_t=12.0,
        mining_cost_per_t=2.0,
    ),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
]
stockpile = ms.StockpileSpec("low_grade", "cu", num_bins=4, holding_cost_per_t=0.1, reclaim_cost_per_t=0.6)
capacities = [
    ms.CapacityLimit("mining", "total_tonnes", upper=[30000.0] * T),
    ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[12000.0] * T),
]
blending = [ms.BlendingConstraint("mill", "arsenic_ppm", max_grade=200.0)]
res = ms.schedule_openpit_stockpiles_blending(
    arcs,
    horizon,
    destinations,
    [stockpile],
    capacities,
    blending,
    block_model=model,
    attributes={"arsenic_ppm": arsenic},
    run_mixing_pass=True,
    seed=1040,
)
print(res)
print(
    f"V_bin {res.v_bin:,.0f} <= V_true {res.v_true_of_binned_plan:,.0f} <= V_bin + dV "
    f"{res.v_bin + res.delta_v_bound:,.0f}; V_mix {res.v_mix:,.0f} <= {res.v_mix_upper_bound:,.0f}; "
    f"LP bound {res.lp_upper_bound:,.0f}"
)
scale = 1e-9 * abs(res.v_bin)
assert res.v_bin <= res.v_true_of_binned_plan + scale
assert res.v_true_of_binned_plan <= res.v_bin + res.delta_v_bound + scale
assert res.v_true_of_binned_plan <= res.v_mix + scale
assert res.v_mix <= res.v_mix_upper_bound + 1e-6 * abs(res.v_mix_upper_bound)
assert res.v_bin <= res.lp_upper_bound + 1e-6 * abs(res.lp_upper_bound)

# Precedence, capacity, the head-grade limit at true mixed grades, and the balances.
period = res.period
i, j = arcs[:, 0], arcs[:, 1]
mined = period[i] >= 0
assert np.all(period[j][mined] >= 0) and np.all(period[j][mined] <= period[i][mined])
table = res.table()
feed = table["mill_direct_tonnes"] + table["mill_reclaim_tonnes"]
assert np.all(table["mined_tonnes"] <= 30000.0 * (1 + 1e-9))
assert np.all(feed <= 12000.0 * (1 + 1e-9))
assert np.all(np.nan_to_num(table["mill_arsenic_ppm_grade"]) <= 200.0 + 1e-6)
assert res.verify_balance() <= 1e-9
for name in table.column_names:
    values = table[name]
    shown = values if values.dtype.kind == "U" else np.round(values, 2)
    print(f"{name:>28}: {shown}")

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7), constrained_layout=True)
    steps = np.arange(len(lane.cutoff_dp))
    axes[0].plot(steps, lane.cutoff_dp, color="#0072b2", lw=2, label="DP optimal cut-off")
    axes[0].plot(steps, lane.cutoff_lane, color="#d55e00", lw=1.8, ls="--", label="Lane fixed-point")
    axes[0].set_title("Cut-off grade trajectory over depleting reserve")
    axes[0].set_xlabel("reserve step")
    axes[0].set_ylabel("cut-off grade")
    axes[0].legend()

    labels = ["Breakeven", "Lane fixed-point", "Exact DP"]
    vals = [lane.npv_breakeven, lane.npv_lane_fixed_point, lane.npv_dp]
    bars = axes[1].bar(labels, vals, color=["#8c8c8c", "#d55e00", "#0072b2"], width=0.55)
    axes[1].set_ylim(min(vals) * 0.96, max(vals) * 1.02)
    axes[1].set_title("Policy NPV comparison")
    axes[1].set_ylabel("discounted value")
    for b, v in zip(bars, vals, strict=True):
        axes[1].text(b.get_x() + b.get_width() / 2, v, f"{v:,.1f}", ha="center", va="bottom", fontsize=8)
    fig.savefig(HERE / "lane_cutoffs.png", dpi=150, bbox_inches="tight")

    fig2, axes2 = plt.subplots(1, 2, figsize=(10.5, 3.8), constrained_layout=True)
    x = np.arange(T)
    p_labels = list(table["period"])
    md = np.asarray(table["mill_direct_tonnes"]) / 1e3
    mr = np.asarray(table["mill_reclaim_tonnes"]) / 1e3
    lg_in = np.asarray(table["low_grade_inflow_tonnes"]) / 1e3
    ws = np.asarray(table["waste_direct_tonnes"]) / 1e3
    axes2[0].bar(x, md, label="mill direct", color="#0072b2")
    axes2[0].bar(x, mr, bottom=md, label="mill reclaim", color="#56b4e9")
    axes2[0].bar(x, lg_in, bottom=md + mr, label="to stockpile", color="#e69f00")
    axes2[0].bar(x, ws, bottom=md + mr + lg_in, label="waste", color="#bdbdbd")
    axes2[0].set_xticks(x, p_labels)
    axes2[0].set_ylabel("tonnes (kt)")
    axes2[0].set_title("Material routing and arsenic blend")
    axes2[0].legend(loc="upper left", fontsize=8)
    ax_as = axes2[0].twinx()
    ax_as.spines["top"].set_visible(False)
    ax_as.plot(
        x, np.asarray(table["mill_arsenic_ppm_grade"]), color="#d55e00", marker="o", lw=1.8, label="As ppm"
    )
    ax_as.axhline(200.0, color="#d55e00", ls=":", lw=1.2, label="200 ppm cap")
    ax_as.set_ylabel("mill arsenic (ppm)", color="#d55e00")
    ax_as.set_ylim(0, 240)

    closing = np.asarray(table["low_grade_closing_tonnes"]) / 1e3
    cum_npv = np.cumsum(np.asarray(table["discounted_cash_flow"])) / 1e3
    axes2[1].bar(x, closing, color="#e69f00", alpha=0.55, width=0.5, label="stockpile closing (kt)")
    axes2[1].set_xticks(x, p_labels)
    axes2[1].set_ylabel("stockpile inventory (kt)")
    axes2[1].set_title("Stockpile balance and cumulative NPV")
    axes2[1].legend(loc="upper left", fontsize=8)
    ax_v = axes2[1].twinx()
    ax_v.spines["top"].set_visible(False)
    ax_v.plot(x, cum_npv, color="#0072b2", marker="s", lw=2, label="cumulative NPV (k$)")
    ax_v.axhline(res.lp_upper_bound / 1e3, color="#525252", ls="--", lw=1.3, label="LP upper bound")
    ax_v.set_ylabel("discounted cash flow (k$)", color="#0072b2")
    ax_v.legend(loc="lower right", fontsize=8)
    fig2.savefig(HERE / "stockpile_blend.png", dpi=150, bbox_inches="tight")
    plt.close("all")
except ImportError:
    pass
