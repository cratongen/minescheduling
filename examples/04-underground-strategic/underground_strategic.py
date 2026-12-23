"""Strategic multi-level stope, paste backfill, and level-opening schedule on the Archean gold vein.

Run with ``mise run examples``. The asserts are the invariants every schedule must meet.
"""

from pathlib import Path

import minescheduling as ms

HERE = Path(__file__).parent

bundle = ms.datasets.orogenic_au_vein_schedule(seed=2026, n_levels=5)
st = bundle["strategic"]
lg = ms.StockpileSpec("lg", "au", num_bins=2, min_grade=1.4, max_grade=3.2, reclaim_cost_per_t=2.5)

res = ms.schedule_underground_strategic(
    st["horizon"],
    st["levels"],
    st["destinations"],
    st["capacities"],
    stockpiles=[lg],
    destination_limits=[st["mill_limit"]],
    drive_cost_per_m=st["drive_cost_per_m"],
    max_active_levels_per_period=2,
    stope_level=st["stope_level"],
    stope_tonnes=st["stope_tonnes"],
    stope_attributes=st["stope_attributes"],
    stope_mining_cost_per_t=st["stope_mining_cost_per_t"],
    stope_backfill_m3=st["stope_backfill_m3"],
    stope_backfill_cost_per_m3=st["stope_backfill_cost_per_m3"],
    stope_drive_metres=st["stope_drive_metres"],
    stope_cure_lag_days=st["stope_cure_lag_days"],
    shared_stope_faces=st["shared_stope_faces"],
    vertical_stope_arcs=st["vertical_stope_arcs"],
    seed=42,
)
print(res)
print("level IDs:", res.level_id.tolist(), "opening periods:", res.level_open_period.tolist())

level = st["stope_level"]
au = st["stope_attributes"]["au"]
tonnes = st["stope_tonnes"]
mined = res.stope_period >= 0
print(
    f"scheduled {int(mined.sum())}/{len(level)} stopes: "
    f"{tonnes[mined].sum() / 1e3:.1f} kt @ {(tonnes[mined] * au[mined]).sum() / tonnes[mined].sum():.2f} g/t Au, "
    f"NPV ${res.npv / 1e6:.2f}M (LP ${res.lp_upper_bound / 1e6:.2f}M)"
)

# Level order, cure lags, and full invariant check.
open_at = dict(zip(res.level_id.tolist(), res.level_open_period.tolist(), strict=True))
for succ, pred in st["levels"].predecessor_levels:
    if open_at[succ] >= 0:
        assert 0 <= open_at[pred] <= open_at[succ]
p, f = res.stope_period, res.fill_period
for k in range(len(level)):
    if p[k] >= 0:
        assert 0 <= open_at[int(level[k])] <= p[k] < f[k]
res.verify()

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight", "font.size": 9})
    fig, ax = plt.subplots(figsize=(8.6, 5.0), constrained_layout=True)
    for k in range(len(level)):
        if p[k] >= 0:
            col = "#0072b2" if res.is_primary[k] else "#009e73"
            lbl = "Primary stope" if res.is_primary[k] else "Secondary stope"
            ax.barh(k, 0.78, left=p[k], color=col, height=0.72, label=lbl)
            ax.barh(k, 0.78, left=f[k], color="#e69f00", height=0.72, label="Paste backfill")
        else:
            ax.barh(k, 0.2, left=0, color="#e5e5e5", height=0.55)
    h, lab = ax.get_legend_handles_labels()
    uniq = dict(zip(lab, h, strict=True))
    ax.legend(uniq.values(), uniq.keys(), loc="lower right", fontsize=8)
    for lv_i in range(1, 5):
        ax.axhline(lv_i * 8 - 0.5, color="#8c8c8c", lw=0.7, ls=":")
    ax.set_yticks([4 + 8 * k for k in range(5)], [f"{lv} RL" for lv in st["levels"].level_id])
    ax.set_xlabel("Year")
    ax.set_title(f"Archean gold vein strategic 40-stope schedule (NPV ${res.npv / 1e6:.2f}M)")
    ax.invert_yaxis()
    fig.savefig(HERE / "stope_schedule.png")
    plt.close(fig)
except ImportError:
    pass
