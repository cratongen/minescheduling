"""Schedule the development and stopes of a two-level underground mine.

Run with ``mise run examples``. The asserts are the invariants every schedule must meet.
"""

from pathlib import Path

import minescheduling as ms
import numpy as np

HERE = Path(__file__).parent

T = 20
horizon = ms.Horizon([1.0 / 12.0] * T, discount_rate=0.10)  # monthly periods

# Development: decline segments 0..3, level accesses 4 (upper) and 5 (lower), ore drives
# 6, 7 (upper) and 8, 9 (lower). Kind codes: 0 decline, 1 access, 2 drive.
dev = {
    "dev_kind": [0, 0, 0, 0, 1, 1, 2, 2, 2, 2],
    "dev_level": [0, -100, -150, -200, -100, -200, -100, -100, -200, -200],
    "dev_length_m": [100.0] * 4 + [50.0, 50.0] + [150.0] * 4,
    "dev_cost_per_m": [5000.0] * 6 + [4000.0] * 4,
    # (successor, predecessor): each segment waits for the one it starts from.
    "dev_precedence_arcs": [[1, 0], [2, 1], [3, 2], [4, 1], [5, 3], [6, 4], [7, 6], [8, 5], [9, 8]],
}
# Stopes 0..2 on the lower level, 3..5 above them. Row (stope, segment): the stope needs
# that segment finished.
stopes = {
    "stope_level": [-200, -200, -200, -100, -100, -100],
    "stope_tonnes": [20000.0, 20000.0, 40000.0, 20000.0, 20000.0, 20000.0],
    "stope_attributes": {"au_gpt": np.array([3.1, 2.4, 4.0, 2.2, 1.9, 3.5])},
    "stope_net_value": [2.0e6, 2.0e6, 4.0e6, 2.0e6, 2.0e6, 2.0e6],
    "stope_backfill_m3": [8000.0] * 6,
    "stope_backfill_cost": [1.0e5] * 6,
    "stope_cure_lag_days": [45.0] * 6,  # 45 days of curing: 2 whole monthly periods
    "dev_to_stope_arcs": [[0, 5], [0, 8], [1, 8], [2, 8], [2, 9], [3, 4], [3, 6], [4, 6], [5, 6], [5, 7]],
    "shared_stope_faces": [[0, 1], [1, 2], [3, 4], [4, 5]],
    "vertical_stope_arcs": [[3, 0], [4, 1], [5, 2]],
}
rates = [
    ms.RateEntry("kind == 'decline' or kind == 'access' or kind == 'drive'", rate_per_period=100.0),
    ms.RateEntry("kind == 'stope'", rate_per_period=25000.0),
    ms.RateEntry("kind == 'backfill'", rate_per_period=10000.0),
]
caps = ms.UndergroundCapacity(
    development_metres=[350.0] * T,
    hoisting_tonnes=[60000.0] * T,
    backfill_m3=[35000.0] * T,
    max_active_stopes_per_level=2,
)

res = ms.schedule_underground_activities(horizon, rates, caps, seed=42, **dev, **stopes)
print(res)
print("primary stopes", np.flatnonzero(res.stope_is_primary).tolist())
names = np.array(["decline", "access", "drive", "stope", "backfill"])[res.activity_kind]
for a in range(res.num_activities):
    print(
        f"{a:>2} {names[a]:>8} {res.external_id[a]:>2}: periods {res.start_period[a]:>2}..{res.finish_period[a]:>2},"
        f" total float {res.total_float[a]:.0f}"
    )

# Finish-to-start: every successor starts after its predecessor's finish plus the lag.
start, finish = res.start_period, res.finish_period
for (s, p), lag in zip(res.precedence_arcs, res.arc_lag_periods):
    if start[s] >= 0:
        assert finish[p] >= 0 and start[s] >= finish[p] + 1 + lag

# Rates, capacities, and balance against the stope reserves.
w = res.progress_fractions
assert np.all(w <= res.rate_fractions + 1e-9)
table = res.period_table()
assert np.all(table["development_metres"] <= 350.0 * (1 + 1e-9))
assert np.all(table["hoisting_tonnes"] <= 60000.0 * (1 + 1e-9))
mined = finish[res.num_dev : res.num_dev + res.num_stopes] >= 0
tonnes = np.asarray(stopes["stope_tonnes"])
grade = stopes["stope_attributes"]["au_gpt"]
np.testing.assert_allclose(table["hoisting_tonnes"].sum(), tonnes[mined].sum(), rtol=1e-9)
np.testing.assert_allclose(table["au_gpt_metal"].sum(), (tonnes * grade)[mined].sum(), rtol=1e-9)
assert res.npv <= res.lp_upper_bound * (1 + 1e-7) + 1e-6
assert res.verify() <= 1e-9
print(f"NPV {res.npv:,.0f}, LP upper bound {res.lp_upper_bound:,.0f}, method {res.method}")

# The same mine as mineplanning hands it over: one precedence_arcs array over the segments
# (0..9) and the stopes (10 + k). This time the stopes under stope 5 form an underhand block:
# stope 2 waits for the fill and cure of stope 5 above it, while pairs (3, 0) and (4, 1) stay
# overhand.
d = len(dev["dev_kind"])
combined = dev["dev_precedence_arcs"] + [[d + s, g] for s, g in stopes["dev_to_stope_arcs"]]
mixed_stopes = {k: v for k, v in stopes.items() if k != "dev_to_stope_arcs"}
mixed_dev = {k: v for k, v in dev.items() if k != "dev_precedence_arcs"}
mixed = ms.schedule_underground_activities(
    horizon,
    rates,
    caps,
    precedence_arcs=combined,
    level_progression=["overhand", "overhand", "underhand"],
    seed=42,
    **mixed_dev,
    **mixed_stopes,
)
p_start = mixed.start_period[mixed.num_dev : mixed.num_dev + mixed.num_stopes]
print("mixed blocks: stope start periods", p_start.tolist())
print(f"NPV {mixed.npv:,.0f}, LP upper bound {mixed.lp_upper_bound:,.0f}, method {mixed.method}")

for (s, p), lag in zip(mixed.precedence_arcs, mixed.arc_lag_periods):
    if mixed.start_period[s] >= 0:
        assert mixed.finish_period[p] >= 0 and mixed.start_period[s] >= mixed.finish_period[p] + 1 + lag
# Stope 2 starts only after the fill of stope 5 and two periods of curing.
fill5 = mixed.num_dev + mixed.num_stopes + 5
assert p_start[2] >= mixed.finish_period[fill5] + 1 + 2
mt = mixed.period_table()
done = mixed.finish_period[mixed.num_dev : mixed.num_dev + mixed.num_stopes] >= 0
np.testing.assert_allclose(mt["hoisting_tonnes"].sum(), tonnes[done].sum(), rtol=1e-9)
np.testing.assert_allclose(mt["au_gpt_metal"].sum(), (tonnes * grade)[done].sum(), rtol=1e-9)
assert mixed.verify() <= 1e-9

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from minescheduling import plot

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.prop_cycle": plt.cycler(color=["#0072b2", "#56b4e9", "#009e73", "#d55e00", "#8c8c8c"]),
            "legend.frameon": False,
        }
    )

    fig, axes = plt.subplots(2, 1, figsize=(9.5, 7.6), sharex=True, constrained_layout=True)
    plot.plot_underground_gantt(res, ax=axes[0])
    axes[0].set_title(f"Overhand sequence (22/22 activities, NPV ${res.npv / 1e6:.2f}M)")
    axes[0].set_xlabel("")
    plot.plot_underground_gantt(mixed, ax=axes[1])
    axes[1].set_title(f"Mixed overhand/underhand sequence (NPV ${mixed.npv / 1e6:.2f}M)")
    axes[1].set_xlabel("monthly period")
    fig.savefig(HERE / "gantt_comparison.png", dpi=150, bbox_inches="tight")
    plt.close("all")
except ImportError:
    pass
