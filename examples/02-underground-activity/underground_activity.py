"""Schedule 24 months of underground development, stoping, and paste backfill on the Archean gold vein.

Run with ``mise run examples``. The asserts are the invariants every schedule must meet.
"""

from pathlib import Path

import minescheduling as ms
import numpy as np

HERE = Path(__file__).parent

bundle = ms.datasets.orogenic_au_vein_schedule(seed=2026, n_levels=5)
act = bundle["activity"]
horizon = act["horizon"]
rates = act["rates"]
caps = act["capacities"]
dev = act["dev"]
stopes = act["stopes"]

res = ms.schedule_underground_activities(horizon, rates, caps, seed=42, **dev, **stopes)
print(res)
print("primary stopes", np.flatnonzero(res.stope_is_primary).tolist())
names = np.array(["decline", "access", "drive", "stope", "backfill"])[res.activity_kind]
for a in range(res.num_activities):
    print(
        f"{a:>2} {names[a]:>8} {res.external_id[a]:>2}: months {res.start_period[a]:>2}..{res.finish_period[a]:>2},"
        f" total float {res.total_float[a]:.0f}"
    )

# Finish-to-start with 45-day paste-fill cure lag (2 whole monthly periods).
start, finish = res.start_period, res.finish_period
for (s, p), lag in zip(res.precedence_arcs, res.arc_lag_periods):
    if start[s] >= 0:
        assert finish[p] >= 0 and start[s] >= finish[p] + 1 + lag

w = res.progress_fractions
assert np.all(w <= res.rate_fractions + 1e-9)
table = res.period_table()
assert np.all(table["development_metres"] <= 340.0 * (1 + 1e-9))
assert np.all(table["hoisting_tonnes"] <= 65000.0 * (1 + 1e-9))
mined = finish[res.num_dev : res.num_dev + res.num_stopes] >= 0
tonnes = np.asarray(stopes["stope_tonnes"])
grade = stopes["stope_attributes"]["au_gpt"]
np.testing.assert_allclose(table["hoisting_tonnes"].sum(), tonnes[mined].sum(), rtol=1e-9)
np.testing.assert_allclose(table["au_gpt_metal"].sum(), (tonnes * grade)[mined].sum(), rtol=1e-9)
assert res.npv <= res.lp_upper_bound * (1 + 1e-7) + 1e-6
assert res.verify() <= 1e-9
print(
    f"Overhand NPV ${res.npv / 1e6:,.2f}M, LP upper bound ${res.lp_upper_bound / 1e6:,.2f}M, method {res.method}"
)

# Compare with mixed overhand/underhand progression (upper -200 RL sublevel mined underhand).
d = len(dev["dev_kind"])
combined = dev["dev_precedence_arcs"] + [[d + s, g] for s, g in stopes["dev_to_stope_arcs"]]
mixed_stopes = {k: v for k, v in stopes.items() if k != "dev_to_stope_arcs"}
mixed_dev = {k: v for k, v in dev.items() if k != "dev_precedence_arcs"}
mixed = ms.schedule_underground_activities(
    horizon,
    rates,
    caps,
    precedence_arcs=combined,
    level_progression=["overhand", "overhand", "overhand", "underhand", "underhand", "underhand"],
    seed=42,
    **mixed_dev,
    **mixed_stopes,
)
assert mixed.verify() <= 1e-9
print(
    f"Mixed    NPV ${mixed.npv / 1e6:,.2f}M, LP upper bound ${mixed.lp_upper_bound / 1e6:,.2f}M, method {mixed.method}"
)

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from minescheduling import plot

    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight", "font.size": 9})
    fig, axes = plt.subplots(2, 1, figsize=(10.2, 8.2), sharex=True, constrained_layout=True)
    plot.plot_underground_gantt(res, ax=axes[0])
    axes[0].set_title(f"Archean gold vein: overhand 24-month Gantt (NPV ${res.npv / 1e6:.2f}M)")
    plot.plot_underground_gantt(mixed, ax=axes[1])
    axes[1].set_title(f"Mixed overhand / upper-level underhand Gantt (NPV ${mixed.npv / 1e6:.2f}M)")
    fig.savefig(HERE / "gantt_comparison.png")
    plt.close(fig)
except ImportError:
    pass
