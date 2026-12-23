"""Round a multi-destination pit schedule with the 14 TopoSort variants, alone and together.

Run with ``mise run examples``. The asserts are the invariants every schedule must meet.
"""

from pathlib import Path

import minescheduling as ms
import numpy as np

HERE = Path(__file__).parent

T, NX, NZ, SEED = 8, 30, 8, 2020
model = ms.datasets.synthetic_section(NX, NZ, seed=SEED)
model["columns"]["cu"][NZ - 2 :] = 0.02  # two barren benches over the ore
arcs = ms.datasets.cone_arcs(model["count"])  # each block needs the 3 blocks above it
horizon = ms.Horizon([1.0] * T, discount_rate=0.10)
destinations = [
    ms.DestinationRule(
        "mill",
        "mill",
        metal_attribute="cu",
        recovery=0.88,
        net_price=40.0,  # $ per % grade per tonne
        processing_cost_per_t=12.0,
        mining_cost_per_t=2.0,
    ),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
]
tonnes = model["columns"]["density"].ravel() * 1000.0
ore = model["columns"]["cu"].ravel() * 0.88 * 40.0 > 12.0
MINING = 0.9 * tonnes.sum() / T  # the horizon can move 90% of the rock
MILLING = 0.8 * tonnes[ore].sum() / T  # and mill 80% of the ore
capacities = [
    ms.CapacityLimit("mining", "total_tonnes", upper=[MINING] * T),
    ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[MILLING] * T),
]
print(
    f"{tonnes.size} blocks, {int(ore.sum())} of ore, mining {MINING / 1e3:.1f} kt and mill {MILLING / 1e3:.1f} kt a period"
)


def route(**options):
    """Periods from the joint LP, then the routing LP that picks the destinations."""
    return ms.schedule_openpit_stockpiles_blending(
        arcs, horizon, destinations, [], capacities, block_model=model, seed=SEED, **options
    )


def check(res):
    """Precedence, both limits, the balance, and the LP bound."""
    period = res.period
    i, j = arcs[:, 0], arcs[:, 1]
    mined = period[i] >= 0
    assert np.all(period[j][mined] >= 0) and np.all(period[j][mined] <= period[i][mined])
    table = res.table()
    assert np.all(table["mined_tonnes"] <= MINING * (1 + 1e-9))
    assert np.all(table["mill_direct_tonnes"] <= MILLING * (1 + 1e-7))
    assert res.verify_balance() <= 1e-9
    assert res.v_bin <= res.lp_upper_bound * (1 + 1e-9)


def gap(res):
    return 100.0 * (1.0 - res.v_bin / res.lp_upper_bound)


# The thresholds alone, then each row of Table 3 as the only source of periods.
plain = route()
check(plain)
print(f"LP bound {plain.lp_upper_bound / 1e3:,.0f} k$")
print(f"{'periods from':>14} {'value k$':>9} {'gap %':>6} {'blocks mined':>13}")
print(f"{'thresholds':>14} {plain.v_bin / 1e3:9,.0f} {gap(plain):6.1f} {int(np.sum(plain.period >= 0)):13d}")
alone = []
for row in range(1, 15):
    res = route(alpha_points=(), toposort_variants=[row])
    assert res.method == "toposort_variant"
    check(res)
    print(
        f"{f'variant {row}':>14} {res.v_bin / 1e3:9,.0f} {gap(res):6.1f} {int(np.sum(res.period >= 0)):13d}"
    )
    alone.append(res)

# The portfolio: thresholds and variants together. The best routing LP wins.
best = route(toposort_variants=range(1, 15))
check(best)
assert best.v_bin >= max(plain.v_bin, *(res.v_bin for res in alone))
winner = best.toposort_variant  # place in the list passed, None when a threshold wins
print(f"{'portfolio':>14} {best.v_bin / 1e3:9,.0f} {gap(best):6.1f} {int(np.sum(best.period >= 0)):13d}")
print(f"winner: {best.method}, variant {winner + 1}")

# A variant of your own: the Middle weighting with the LP usage as a guide.
custom = {"weighting": "middle", "capacity": "lp_guided", "guide": True, "ore_first": True}
res = route(alpha_points=(), toposort_variants=[custom])
check(res)
print(f"{'middle, guide':>14} {res.v_bin / 1e3:9,.0f} {gap(res):6.1f} {int(np.sum(res.period >= 0)):13d}")

# The block schedule keeps each block at its best destination, and the variants join its
# rounding before the local search and the window MIPs.
for variants in ((), range(1, 15)):
    dbs = ms.schedule_openpit_dbs(
        arcs,
        horizon,
        destinations,
        capacities,
        block_model=model,
        exact_threshold_block_periods=0,
        seed=SEED,
        toposort_variants=variants,
    )
    table = dbs.period_table()
    assert np.all(table["mined_tonnes"] <= MINING * (1 + 1e-9))
    assert np.all(table["mill_tonnes"] <= MILLING * (1 + 1e-9))
    assert dbs.verify_balance() <= 1e-9
    assert dbs.npv <= dbs.lp_upper_bound * (1 + 1e-9)
    print(
        f"block schedule with {len(variants):2d} variants: NPV {dbs.npv / 1e3:,.0f} k$, "
        f"LP bound {dbs.lp_upper_bound / 1e3:,.0f} k$, gap {100 * dbs.gap_rel:.1f}%"
    )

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

    labels = ["thresholds", *[f"variant {r}" for r in range(1, 15)], "middle, guide", "portfolio"]
    vals = [plain.v_bin / 1e3, *[r.v_bin / 1e3 for r in alone], res.v_bin / 1e3, best.v_bin / 1e3]
    colors = ["#8c8c8c"] + ["#56b4e9"] * 14 + ["#e69f00", "#0072b2"]
    colors[1 + winner] = "#d55e00"
    fig, ax = plt.subplots(figsize=(8.8, 5.2), constrained_layout=True)
    y = np.arange(len(labels))
    bars = ax.barh(y, vals, color=colors, height=0.72)
    lp_k = plain.lp_upper_bound / 1e3
    ax.axvline(lp_k, color="#1a1a1a", ls="--", lw=1.4, label=f"LP upper bound ({lp_k:,.0f} k$)")
    for b, v in zip(bars, vals, strict=True):
        ax.text(v + 12, b.get_y() + b.get_height() / 2, f"{v:,.0f} k$", va="center", fontsize=7.5)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, lp_k * 1.12)
    ax.set_xlabel("schedule value (k$)")
    ax.set_title("Rounding value across thresholds, 14 TopoSort variants, and portfolio")
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(HERE / "toposort_variants.png", dpi=150, bbox_inches="tight")
    plt.close("all")
except ImportError:
    pass
