"""Open-pit to underground transition depth on a deep gold pipe (AASMP ch. 37 and ch. 19).

Uses ``ms.datasets.deep_porphyry_transition(n_realisations=12)`` across four candidate pit
depths (90, 150, 210, and 270 m), each leaving a 60 m crown pillar above sublevel open
stopes mined after pit completion. Evaluates expected NPV, P10, and P90 across 12
spatially correlated grade realisations.
"""

from pathlib import Path

import minescheduling as ms
import numpy as np

HERE = Path(__file__).parent

tr = ms.datasets.deep_porphyry_transition(seed=2026, n_realisations=12)
T = 10
op_rows = [
    ms.TargetDeviationRow("op_mining", "total_tonnes", upper=[tr["op_cap_tpy"]] * T, surplus_penalty=1e4)
]
ug_rows = [
    ms.TargetDeviationRow("ug_mining", "total_tonnes", upper=[tr["ug_cap_tpy"]] * T, surplus_penalty=1e4),
    ms.TargetDeviationRow(
        "ug_mill", "ore_tonnes:mill", lower=[tr["ug_mill_target_tpy"]] * T, shortfall_penalty=5.0
    ),
]

study = ms.optimize_transition_depth(
    tr["tonnes"],
    tr["realizations"],
    tr["arcs"],
    tr["shell"],
    tr["pillars"],
    transition_capital=tr["transition_capital"],
    transition_periods=tr["transition_periods"],
    stope_of_block=tr["stope_of_block"],
    horizon=tr["horizon"],
    destinations=tr["destinations"],
    op_target_rows=op_rows,
    ug_target_rows=ug_rows,
    block_cost=tr["block_cost"],
    stope_cost=tr["stope_cost"],
    stope_precedence_arcs=tr["stope_precedence_arcs"],
    stope_arc_lag_periods=tr["stope_arc_lag_periods"],
    seed=7,
)

t = study.table()
bottoms_m = tr["bottoms_m"]
print("shell  depth(m)  u  stopes   E[OP]   E[UG]  capital   E[NPV]     P10     P90  (M$)")
for k in range(study.num_candidates):
    print(
        f"{k:5d} {bottoms_m[k]:8d} {int(t['transition_period'][k]):2d} {int(t['scheduled_stopes'][k]):7d} "
        f"{t['op_value'][k] / 1e6:7.1f} {t['ug_value'][k] / 1e6:7.1f} {t['transition_capital'][k] / 1e6:8.1f} "
        f"{t['expected_npv'][k] / 1e6:8.1f} {t['npv_p10'][k] / 1e6:7.1f} {t['npv_p90'][k] / 1e6:7.1f}"
    )
print(f"best transition: shell {study.best_candidate}, pit depth {bottoms_m[study.best_candidate]} m")
bal = study.balance
for name in ("pit", "pillar", "stope", "other"):
    print(f"{name:>6} Mt by shell: {np.round(bal[name + '_tonnes'][:, 0] / 1e6, 2).tolist()}")
assert np.allclose(bal["op_mined_tonnes"], bal["pit_tonnes"])
assert study.verify() <= 1e-9

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight", "font.size": 9})
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0), constrained_layout=True)

    best = study.best_candidate
    tz, tx = tr["shape"]
    shell, pillars, stope = tr["shell"], tr["pillars"], tr["stope_of_block"]
    layout = np.zeros(tx * tz, dtype=int)
    in_pit = (shell >= 0) & (shell <= best)
    in_pil = pillars[best]
    in_ug = (stope >= 0) & ~in_pit & ~in_pil
    layout[in_pit], layout[in_pil], layout[in_ug] = 1, 2, 3
    cmap = ListedColormap(["#efefef", "#56b4e9", "#d55e00", "#0072b2"])
    axes[0].imshow(
        layout.reshape(tz, tx), cmap=cmap, vmin=0, vmax=3, aspect="auto", extent=[0, tx * 30, tz * 30, 0]
    )
    axes[0].set_title(f"Winning transition: shell {best} ({bottoms_m[best]} m pit depth)")
    axes[0].set_xlabel("Distance across ore pipe (m)")
    axes[0].set_ylabel("Depth below surface (m)")
    axes[0].legend(
        handles=[
            Patch(color="#56b4e9", label="Open pit"),
            Patch(color="#d55e00", label="60 m crown pillar"),
            Patch(color="#0072b2", label="UG stopes"),
            Patch(color="#efefef", label="Host rock"),
        ],
        loc="lower right",
        fontsize=7.6,
    )

    ks = np.arange(study.num_candidates)
    wb = 0.25
    axes[1].bar(ks - wb, t["op_value"] / 1e6, width=wb, color="#56b4e9", label="E[OP]")
    axes[1].bar(ks, t["ug_value"] / 1e6, width=wb, color="#0072b2", label="E[UG]")
    axes[1].bar(ks + wb, -t["transition_capital"] / 1e6, width=wb, color="#8c8c8c", label="-Capital")
    enpv = np.asarray(t["expected_npv"]) / 1e6
    p10 = np.asarray(t["npv_p10"]) / 1e6
    p90 = np.asarray(t["npv_p90"]) / 1e6
    axes[1].errorbar(
        ks,
        enpv,
        yerr=[enpv - p10, p90 - enpv],
        fmt="o-",
        color="#d55e00",
        lw=2,
        capsize=4,
        label="E[NPV] (P10-P90)",
    )
    axes[1].axhline(0.0, color="#1a1a1a", lw=0.8)
    axes[1].set_xticks(ks, [f"Shell {k}\n({bottoms_m[k]} m)" for k in ks])
    axes[1].set_ylabel("Value (M$)")
    axes[1].set_title("Transition depth value and P10-P90 spread")
    axes[1].legend(fontsize=7.5, ncol=2)
    fig.savefig(HERE / "transition_study.png")
    plt.close(fig)
except ImportError:
    pass
