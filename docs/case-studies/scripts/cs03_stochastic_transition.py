"""Case study 3: Stochastic risk profiles, CVaR, fleet smoothing, and OP-to-UG transition depth."""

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
    # Part 1: Two-stage stochastic schedule vs mean-model schedule over 20 realizations
    # (alpha = 0.25 with S = 20 keeps alpha * S = 5 >= 5, avoiding the small_tail_sample warning).
    T, S = 4, 20
    nx, nz = 10, 5
    n = nx * nz
    arcs = np.array(
        [
            (k * nx + i, (k - 1) * nx + i + di)
            for k in range(1, nz)
            for i in range(nx)
            for di in (-1, 0, 1)
            if 0 <= i + di < nx
        ],
        dtype=np.int64,
    )
    rng = np.random.default_rng(2026)
    depth = np.repeat(np.arange(nz), nx)
    cu = (0.25 + 0.12 * depth)[:, None] * rng.lognormal(0.0, 0.5, size=(n, S))
    tonnes = np.full(n, 1000.0)
    hours = np.repeat((0.010 + 0.004 * depth)[:, None], S, axis=1)
    horizon = ms.Horizon([1.0] * T, discount_rate=0.08, geological_risk_rate=0.15)
    destinations = [
        ms.DestinationRule(
            "mill", "mill", metal_attribute="cu", recovery=0.88, net_price=60.0, processing_cost_per_t=12.0
        ),
        ms.DestinationRule("waste", "waste", mining_cost_per_t=3.0),
    ]
    targets = [
        ms.TargetDeviationRow("mining", "total_tonnes", upper=[14000.0] * T, surplus_penalty=50.0),
        ms.TargetDeviationRow(
            "milling",
            "ore_tonnes:mill",
            lower=[8000.0] * T,
            upper=[10000.0] * T,
            shortfall_penalty=20.0,
            surplus_penalty=20.0,
        ),
    ]
    cvar = ms.PeriodCvarConfig(0.25, weight=0.3)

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
        f"Stochastic (with CVaR): obj={ev_sto.objective:,.0f}, mean-model={ev_det.objective:,.0f}, VSS={vss:,.0f}"
    )
    print(f"Period CVaR (k$): {np.round(ev_sto.period_cvar / 1e3, 1).tolist()}")

    # Fleet smoothing comparison
    fleet_row = ms.TargetDeviationRow("fleet", "attribute:truck_hours", smooth=True, shortfall_penalty=2000.0)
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
        f"Truck hours: unsmoothed={before_fleet.row_quantity('fleet')[:, 0].round(1).tolist()}, "
        f"smoothed={sto_smooth.row_quantity('fleet')[:, 0].round(1).tolist()}"
    )

    # Part 2: Open-pit to underground transition depth across 4 candidate shells
    tx, tz, ts = 18, 14, 12
    rng_t = np.random.default_rng(20261214)
    gx, gz = np.meshgrid(np.arange(tx), np.arange(tz))
    gx, gz = gx.ravel(), gz.ravel()
    vein = (gx >= 7) & (gx <= 10)
    au_t = np.where(vein, 1.7 + 0.12 * gz, 0.05)[:, None] * rng_t.lognormal(-0.08, 0.4, size=(tx * tz, ts))
    tonnes_t = np.full(tx * tz, 10.0)
    t_arcs = [
        (i, (gz[i] - 1) * tx + gx[i] + dx)
        for i in range(tx * tz)
        if gz[i] > 0
        for dx in (-1, 0, 1)
        if 0 <= gx[i] + dx < tx
    ]
    bottoms = [2, 4, 6, 8]
    shell = np.full(tx * tz, -1)
    for k in reversed(range(len(bottoms))):
        reach = bottoms[k] - gz
        shell[(gz <= bottoms[k]) & (gx >= 7 - reach) & (gx <= 10 + reach)] = k
    pillars = np.array([vein & (gz > b) & (gz <= b + 2) for b in bottoms])
    stope = np.where(vein & (gz >= 3), (gz - 3) // 2 * 2 + (gx >= 9), -1)
    v = stope.max() + 1
    stope_arcs = [(j, j - 1) for j in range(1, v, 2)]
    t_horizon = ms.Horizon([1.0] * 9, discount_rate=0.08)
    mill_au = ms.DestinationRule(
        "mill", "mill", metal_attribute="au", recovery=0.9, net_price=40.0, processing_cost_per_t=30.0
    )
    waste_au = ms.DestinationRule("waste", "waste")
    study = ms.optimize_transition_depth(
        tonnes_t,
        {"au": au_t},
        t_arcs,
        shell,
        pillars,
        transition_capital=[10000.0, 7600.0, 5800.0, 4600.0],
        transition_periods=[2, 3, 4, 5],
        stope_of_block=stope,
        horizon=t_horizon,
        destinations=[mill_au, waste_au],
        op_target_rows=[
            ms.TargetDeviationRow("op_mining", "total_tonnes", upper=[700.0] * 9, surplus_penalty=1e4)
        ],
        ug_target_rows=[
            ms.TargetDeviationRow("ug_mining", "total_tonnes", upper=[120.0] * 9, surplus_penalty=1e4),
            ms.TargetDeviationRow("ug_mill", "ore_tonnes:mill", lower=[80.0] * 9, shortfall_penalty=5.0),
        ],
        block_cost=tonnes_t * (2.0 + 3.0 * gz),
        stope_cost=np.bincount(stope[stope >= 0], weights=tonnes_t[stope >= 0]) * 15.0,
        stope_precedence_arcs=stope_arcs,
        stope_arc_lag_periods=[0] * len(stope_arcs),
        seed=7,
    )
    assert study.verify() <= 1e-9
    st_tab = study.table()
    print(f"Best transition: shell {study.best_candidate} (bottom level {bottoms[study.best_candidate]})")
    for k in range(study.num_candidates):
        print(
            f"  shell {k} (L{bottoms[k]}, u={st_tab['transition_period'][k]}): "
            f"OP={st_tab['op_value'][k]:,.0f}, UG={st_tab['ug_value'][k]:,.0f}, "
            f"cap={st_tab['transition_capital'][k]:,.0f}, E[NPV]={st_tab['expected_npv'][k]:,.0f} "
            f"[{st_tab['npv_p10'][k]:,.0f}, {st_tab['npv_p90'][k]:,.0f}]"
        )

    # Figure 1: Cumulative NPV P10-P90 fan and period cash flow vs CVaR
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), constrained_layout=True)
    x = np.arange(T)
    for rep, name, col, ls in (
        (rep_sto, "stochastic + CVaR", "#0072b2", "-"),
        (rep_det, "mean-model", "#d55e00", "--"),
    ):
        axes[0].fill_between(
            x,
            np.asarray(rep["cumulative_npv_p10"]) / 1e3,
            np.asarray(rep["cumulative_npv_p90"]) / 1e3,
            color=col,
            alpha=0.18,
        )
        axes[0].plot(
            x, np.asarray(rep["cumulative_npv"]) / 1e3, color=col, ls=ls, marker="o", lw=2, label=name
        )
    axes[0].set_xticks(x, [f"Y{t + 1}" for t in range(T)])
    axes[0].set_ylabel("cumulative NPV (k$)")
    axes[0].set_title(f"P10-P90 cumulative NPV (VSS +{vss / 1e3:.1f} k$)")
    axes[0].legend(fontsize=8)

    cf = ev_sto.period_cash_flow_by_scenario / 1e3
    axes[1].fill_between(
        x,
        np.percentile(cf, 10, axis=1),
        np.percentile(cf, 90, axis=1),
        color="#56b4e9",
        alpha=0.3,
        label="P10 to P90",
    )
    axes[1].plot(x, cf.mean(axis=1), color="#0072b2", marker="o", lw=2, label="expected cash flow")
    axes[1].plot(
        x, ev_sto.period_cvar / 1e3, color="#d55e00", marker="s", ls="--", lw=1.8, label="period CVaR (25%)"
    )
    axes[1].set_xticks(x, [f"Y{t + 1}" for t in range(T)])
    axes[1].set_ylabel("period cash flow (k$)")
    axes[1].set_title("Expected period cash flow vs downside CVaR")
    axes[1].legend(fontsize=8)
    fig.savefig(OUT / "cs03_risk_and_vss.png")
    plt.close(fig)

    # Figure 2: Mill feed risk profile and fleet smoothing
    fig2, axes2 = plt.subplots(1, 2, figsize=(10.5, 3.7), constrained_layout=True)
    axes2[0].axhspan(8.0, 10.0, color="#009e73", alpha=0.10, label="mill target [8, 10] kt")
    for rep, name, col, ls in (
        (rep_sto, "stochastic", "#0072b2", "-"),
        (rep_det, "mean-model", "#d55e00", "--"),
    ):
        axes2[0].fill_between(
            x,
            np.asarray(rep["ore_mined_tonnes_min"]) / 1e3,
            np.asarray(rep["ore_mined_tonnes_max"]) / 1e3,
            color=col,
            alpha=0.18,
        )
        axes2[0].plot(
            x, np.asarray(rep["ore_mined_tonnes_mean"]) / 1e3, color=col, ls=ls, marker="o", lw=2, label=name
        )
    axes2[0].set_xticks(x, [f"Y{t + 1}" for t in range(T)])
    axes2[0].set_ylabel("mill feed (kt)")
    axes2[0].set_title(f"Mill feed stability across {S} realizations")
    axes2[0].legend(fontsize=8)

    w = 0.35
    axes2[1].bar(
        x - w / 2, before_fleet.row_quantity("fleet")[:, 0], width=w, color="#bdbdbd", label="unsmoothed"
    )
    axes2[1].bar(
        x + w / 2, sto_smooth.row_quantity("fleet")[:, 0], width=w, color="#0072b2", label="fleet smooth row"
    )
    axes2[1].set_xticks(x, [f"Y{t + 1}" for t in range(T)])
    axes2[1].set_ylabel("truck hours")
    axes2[1].set_title("Haulage fleet smoothing over the 4-year horizon")
    axes2[1].legend(fontsize=8)
    fig2.savefig(OUT / "cs03_fleet_and_mill.png")
    plt.close(fig2)

    # Figure 3: Transition depth layout and economics
    fig3, axes3 = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
    best = study.best_candidate
    layout = np.zeros(tx * tz, dtype=int)
    in_pit = (shell >= 0) & (shell <= best)
    in_pil = pillars[best]
    in_ug = (stope >= 0) & ~in_pit & ~in_pil
    layout[in_pit] = 1
    layout[in_pil] = 2
    layout[in_ug] = 3
    cmap = ListedColormap(["#efefef", "#56b4e9", "#d55e00", "#0072b2"])
    axes3[0].imshow(layout.reshape(tz, tx), cmap=cmap, vmin=0, vmax=3, aspect="auto")
    axes3[0].set_title(f"Winning transition: shell {best} (bottom L{bottoms[best]})")
    axes3[0].set_xlabel("x column")
    axes3[0].set_ylabel("depth level (0 = top)")
    axes3[0].legend(
        handles=[
            Patch(color="#56b4e9", label="open pit"),
            Patch(color="#d55e00", label="crown pillar"),
            Patch(color="#0072b2", label="UG stopes"),
            Patch(color="#efefef", label="host rock"),
        ],
        loc="lower right",
        fontsize=7.5,
    )

    ks = np.arange(study.num_candidates)
    wb = 0.25
    axes3[1].bar(ks - wb, st_tab["op_value"], width=wb, color="#56b4e9", label="E[OP]")
    axes3[1].bar(ks, st_tab["ug_value"], width=wb, color="#0072b2", label="E[UG]")
    axes3[1].bar(ks + wb, -st_tab["transition_capital"], width=wb, color="#8c8c8c", label="-capital")
    enpv = np.asarray(st_tab["expected_npv"])
    p10 = np.asarray(st_tab["npv_p10"])
    p90 = np.asarray(st_tab["npv_p90"])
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
    axes3[1].set_xticks(ks, [f"Shell {k}\n(L{bottoms[k]})" for k in ks])
    axes3[1].set_ylabel("value (k$)")
    axes3[1].set_title("Transition depth value and P10-P90 spread")
    axes3[1].legend(fontsize=7.5, ncol=2)
    fig3.savefig(OUT / "cs03_transition_depth.png")
    plt.close(fig3)


if __name__ == "__main__":
    main()
