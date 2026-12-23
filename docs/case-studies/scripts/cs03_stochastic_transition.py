"""Case study 3: Stochastic risk profiles, CVaR, fleet smoothing, and OP-to-UG transition depth.

Uses ms.datasets.porphyry_cu_au(scale="stochastic", n_realisations=20) for two-stage
stochastic open-pit scheduling with period CVaR and haulage fleet smoothing, and
ms.datasets.deep_porphyry_transition(n_realisations=12) for the open-pit to underground
transition depth study.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import minescheduling as ms
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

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
    # Part 1: Two-stage stochastic schedule vs mean-model schedule on Cordillera Porphyry (20 3D realisations)
    T, S = 6, 20
    p = ms.datasets.porphyry_cu_au(seed=2026, scale="stochastic", n_periods=T, n_realisations=S)
    n = p["meta"]["n_blocks"]
    arcs = p["arcs"]
    cu = p["realisations"]["cu"]
    tonnes = p["realisations"]["tonnes"]
    hours = p["realisations"]["truck_hours"]
    horizon = ms.Horizon([1.0] * T, discount_rate=0.08, geological_risk_rate=0.14)
    destinations = [
        ms.DestinationRule(
            "mill",
            "mill",
            metal_attribute="cu",
            recovery=0.89,
            net_price=85.50,
            processing_cost_per_t=15.50,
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
    cvar = ms.PeriodCvarConfig(0.25, weight=0.30)

    sto = ms.schedule_stochastic(
        n,
        S,
        arcs,
        horizon,
        destinations,
        targets,
        tonnes=tonnes,
        realizations={"cu": cu},
        period_cvar=cvar,
        seed=42,
    )
    det = ms.schedule_stochastic(
        n,
        1,
        arcs,
        horizon,
        destinations,
        targets,
        tonnes=tonnes,
        realizations={"cu": cu.mean(axis=1, keepdims=True)},
        seed=42,
    )
    ev_sto = ms.evaluate_fixed_schedule(
        sto.period,
        S,
        horizon,
        destinations,
        targets,
        tonnes=tonnes,
        realizations={"cu": cu},
        period_cvar=cvar,
    )
    ev_det = ms.evaluate_fixed_schedule(
        det.period,
        S,
        horizon,
        destinations,
        targets,
        tonnes=tonnes,
        realizations={"cu": cu},
        period_cvar=cvar,
    )
    assert sto.verify() <= 1e-9 and ev_sto.verify() <= 1e-9 and ev_det.verify() <= 1e-9
    rep_sto = ms.summarize_period_schedule(ev_sto, destinations=destinations)
    rep_det = ms.summarize_period_schedule(ev_det, destinations=destinations)
    vss = ev_sto.objective - ev_det.objective
    print(
        f"Stochastic (3D porphyry, S={S}, CVaR): obj=${ev_sto.objective / 1e6:,.1f}M, "
        f"mean-model=${ev_det.objective / 1e6:,.1f}M, VSS=${vss / 1e6:+,.1f}M"
    )
    print(f"Period CVaR (M$): {np.round(ev_sto.period_cvar / 1e6, 1).tolist()}")

    # Haulage truck-hours smoothing comparison
    fleet_row = ms.TargetDeviationRow("fleet", "attribute:truck_hours", smooth=True, shortfall_penalty=1800.0)
    sto_smooth = ms.schedule_stochastic(
        n,
        S,
        arcs,
        horizon,
        destinations,
        [*targets, fleet_row],
        tonnes=tonnes,
        realizations={"cu": cu, "truck_hours": hours},
        period_cvar=cvar,
        exact_threshold_unit_periods=0,
        seed=42,
    )
    before_fleet = ms.evaluate_fixed_schedule(
        sto.period,
        S,
        horizon,
        destinations,
        [
            *targets,
            ms.TargetDeviationRow("fleet", "attribute:truck_hours", smooth=True, shortfall_penalty=0.0),
        ],
        tonnes=tonnes,
        realizations={"cu": cu, "truck_hours": hours},
        period_cvar=cvar,
    )
    assert sto_smooth.verify() <= 1e-9
    print(
        f"Truck hours (k hrs): unsmoothed={np.round(before_fleet.row_quantity('fleet')[:, 0] / 1e3, 1).tolist()}, "
        f"smoothed={np.round(sto_smooth.row_quantity('fleet')[:, 0] / 1e3, 1).tolist()}"
    )

    # Part 2: Open-pit to underground transition depth across 4 candidate pit depths (90 to 270 m)
    tr = ms.datasets.deep_porphyry_transition(seed=2026, n_realisations=12)
    T_tr = 10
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
        op_target_rows=[
            ms.TargetDeviationRow(
                "op_mining", "total_tonnes", upper=[tr["op_cap_tpy"]] * T_tr, surplus_penalty=1e4
            )
        ],
        ug_target_rows=[
            ms.TargetDeviationRow(
                "ug_mining", "total_tonnes", upper=[tr["ug_cap_tpy"]] * T_tr, surplus_penalty=1e4
            ),
            ms.TargetDeviationRow(
                "ug_mill", "ore_tonnes:mill", lower=[tr["ug_mill_target_tpy"]] * T_tr, shortfall_penalty=5.0
            ),
        ],
        block_cost=tr["block_cost"],
        stope_cost=tr["stope_cost"],
        stope_precedence_arcs=tr["stope_precedence_arcs"],
        stope_arc_lag_periods=tr["stope_arc_lag_periods"],
        seed=7,
    )
    assert study.verify() <= 1e-9
    st_tab = study.table()
    bottoms_m = tr["bottoms_m"]
    print(f"Best transition: shell {study.best_candidate} (pit depth {bottoms_m[study.best_candidate]} m)")
    for k in range(study.num_candidates):
        print(
            f"  shell {k} ({bottoms_m[k]} m, u=Y{int(st_tab['transition_period'][k])}): "
            f"OP=${st_tab['op_value'][k] / 1e6:,.1f}M, UG=${st_tab['ug_value'][k] / 1e6:,.1f}M, "
            f"cap=${st_tab['transition_capital'][k] / 1e6:,.1f}M, E[NPV]=${st_tab['expected_npv'][k] / 1e6:,.1f}M "
            f"[${st_tab['npv_p10'][k] / 1e6:,.1f}M, ${st_tab['npv_p90'][k] / 1e6:,.1f}M]"
        )

    # Figure 1: Cumulative NPV P10-P90 fan and period cash flow vs CVaR
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.9), constrained_layout=True)
    x = np.arange(T)
    for rep, name, col, ls in (
        (rep_sto, "Stochastic + CVaR", "#0072b2", "-"),
        (rep_det, "Mean-model", "#d55e00", "--"),
    ):
        axes[0].fill_between(
            x,
            np.asarray(rep["cumulative_npv_p10"]) / 1e6,
            np.asarray(rep["cumulative_npv_p90"]) / 1e6,
            color=col,
            alpha=0.18,
        )
        axes[0].plot(
            x, np.asarray(rep["cumulative_npv"]) / 1e6, color=col, ls=ls, marker="o", lw=2, label=name
        )
    axes[0].set_xticks(x, [f"Y{t + 1}" for t in range(T)])
    axes[0].set_ylabel("Cumulative NPV (M$)")
    axes[0].set_title(f"P10-P90 cumulative NPV (VSS ${vss / 1e6:+.1f}M)")
    axes[0].legend(fontsize=8)

    cf = ev_sto.period_cash_flow_by_scenario / 1e6
    axes[1].fill_between(
        x,
        np.percentile(cf, 10, axis=1),
        np.percentile(cf, 90, axis=1),
        color="#56b4e9",
        alpha=0.3,
        label="P10 to P90",
    )
    axes[1].plot(x, cf.mean(axis=1), color="#0072b2", marker="o", lw=2, label="Expected cash flow")
    axes[1].plot(
        x, ev_sto.period_cvar / 1e6, color="#d55e00", marker="s", ls="--", lw=1.8, label="Period CVaR (25%)"
    )
    axes[1].set_xticks(x, [f"Y{t + 1}" for t in range(T)])
    axes[1].set_ylabel("Period cash flow (M$)")
    axes[1].set_title("Expected annual cash flow vs downside CVaR")
    axes[1].legend(fontsize=8)
    fig.savefig(OUT / "cs03_risk_and_vss.png")
    plt.close(fig)

    # Figure 2: Mill feed stability and haulage fleet smoothing
    fig2, axes2 = plt.subplots(1, 2, figsize=(10.8, 3.8), constrained_layout=True)
    axes2[0].axhspan(8.0, 10.5, color="#009e73", alpha=0.10, label="Mill target [8.0, 10.5] Mt/yr")
    for rep, name, col, ls in (
        (rep_sto, "Stochastic", "#0072b2", "-"),
        (rep_det, "Mean-model", "#d55e00", "--"),
    ):
        axes2[0].fill_between(
            x,
            np.asarray(rep["ore_mined_tonnes_min"]) / 1e6,
            np.asarray(rep["ore_mined_tonnes_max"]) / 1e6,
            color=col,
            alpha=0.18,
        )
        axes2[0].plot(
            x, np.asarray(rep["ore_mined_tonnes_mean"]) / 1e6, color=col, ls=ls, marker="o", lw=2, label=name
        )
    axes2[0].set_xticks(x, [f"Y{t + 1}" for t in range(T)])
    axes2[0].set_ylabel("Mill feed (Mt/yr)")
    axes2[0].set_title(f"Mill feed stability across {S} 3D realisations")
    axes2[0].legend(fontsize=8)

    w = 0.35
    axes2[1].bar(
        x - w / 2,
        before_fleet.row_quantity("fleet")[:, 0] / 1e3,
        width=w,
        color="#bdbdbd",
        label="Unsmoothed",
    )
    axes2[1].bar(
        x + w / 2,
        sto_smooth.row_quantity("fleet")[:, 0] / 1e3,
        width=w,
        color="#0072b2",
        label="Fleet smooth row",
    )
    axes2[1].set_xticks(x, [f"Y{t + 1}" for t in range(T)])
    axes2[1].set_ylabel("Truck haulage hours (k hrs/yr)")
    axes2[1].set_title("Haulage fleet smoothing over the 6-year horizon")
    axes2[1].legend(fontsize=8)
    fig2.savefig(OUT / "cs03_fleet_and_mill.png")
    plt.close(fig2)

    # Figure 3: Transition depth layout and economics
    fig3, axes3 = plt.subplots(1, 2, figsize=(10.8, 4.0), constrained_layout=True)
    best = study.best_candidate
    tz, tx = tr["shape"]
    shell, pillars, stope = tr["shell"], tr["pillars"], tr["stope_of_block"]
    layout = np.zeros(tx * tz, dtype=int)
    in_pit = (shell >= 0) & (shell <= best)
    in_pil = pillars[best]
    in_ug = (stope >= 0) & ~in_pit & ~in_pil
    layout[in_pit] = 1
    layout[in_pil] = 2
    layout[in_ug] = 3
    cmap = ListedColormap(["#efefef", "#56b4e9", "#d55e00", "#0072b2"])
    axes3[0].imshow(
        layout.reshape(tz, tx), cmap=cmap, vmin=0, vmax=3, aspect="auto", extent=[0, tx * 30, tz * 30, 0]
    )
    axes3[0].set_title(f"Winning transition: shell {best} ({bottoms_m[best]} m pit depth)")
    axes3[0].set_xlabel("Distance across ore pipe (m)")
    axes3[0].set_ylabel("Depth below surface (m)")
    axes3[0].legend(
        handles=[
            Patch(color="#56b4e9", label="Open pit"),
            Patch(color="#d55e00", label="60 m crown pillar"),
            Patch(color="#0072b2", label="UG sublevel stopes"),
            Patch(color="#efefef", label="Host rock"),
        ],
        loc="lower right",
        fontsize=7.5,
    )

    ks = np.arange(study.num_candidates)
    wb = 0.25
    axes3[1].bar(ks - wb, st_tab["op_value"] / 1e6, width=wb, color="#56b4e9", label="E[OP]")
    axes3[1].bar(ks, st_tab["ug_value"] / 1e6, width=wb, color="#0072b2", label="E[UG]")
    axes3[1].bar(ks + wb, -st_tab["transition_capital"] / 1e6, width=wb, color="#8c8c8c", label="-Capital")
    enpv = np.asarray(st_tab["expected_npv"]) / 1e6
    p10 = np.asarray(st_tab["npv_p10"]) / 1e6
    p90 = np.asarray(st_tab["npv_p90"]) / 1e6
    axes3[1].errorbar(
        ks,
        enpv,
        yerr=[enpv - p10, p90 - enpv],
        fmt="o-",
        color="#d55e00",
        lw=2,
        capsize=4,
        label="E[NPV] (P10-P90)",
    )
    axes3[1].axhline(0.0, color="#1a1a1a", lw=0.8)
    axes3[1].set_xticks(ks, [f"Shell {k}\n({bottoms_m[k]} m)" for k in ks])
    axes3[1].set_ylabel("Value (M$)")
    axes3[1].set_title("Transition depth value and P10-P90 spread")
    axes3[1].legend(fontsize=7.5, ncol=2)
    fig3.savefig(OUT / "cs03_transition_depth.png")
    plt.close(fig3)


if __name__ == "__main__":
    main()
