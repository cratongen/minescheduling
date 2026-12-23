"""Case study 2: Underground mine-to-mill schedule from strategic levels to monthly Gantt and buckets."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import minescheduling as ms
import numpy as np
from minescheduling import plot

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
    # 1. Strategic multi-level schedule (6 years, 3 levels, 12 stopes, low-grade stockpile)
    T = 6
    horizon = ms.Horizon([1.0] * T, discount_rate=0.08)
    levels = ms.LevelOpeningSpec(
        level_id=[-300, -250, -200],
        capital_cost=[1.5e6, 1.5e6, 3.8e6],
        access_metres=[400.0, 350.0, 350.0],
        predecessor_levels=[(-250, -300), (-200, -250)],
        max_levels_opened_per_period=1,
    )
    rng = np.random.default_rng(2026)
    per = 4
    level = np.repeat([-300, -250, -200], per)
    m = level.size
    au = np.round(rng.uniform(1.8, 6.8, m), 2)
    au[8:] = np.round(rng.uniform(0.7, 1.5, per), 2)
    faces = [[i * per + j, i * per + j + 1] for i in range(3) for j in range(per - 1)]
    vertical = [[i * per + j, (i + 1) * per + j] for i in range(2) for j in range(per)]
    destinations = [
        ms.DestinationRule(
            "mill", "mill", metal_attribute="au", recovery=0.92, net_price=45.0, processing_cost_per_t=22.0
        ),
        ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
    ]
    lg = ms.StockpileSpec("lg", "au", num_bins=2, min_grade=0.8, max_grade=2.5, reclaim_cost_per_t=1.5)
    strat = ms.schedule_underground_strategic(
        horizon,
        levels,
        destinations,
        ms.UndergroundCapacity(
            development_metres=[700.0] * T,
            hoisting_tonnes=[180000.0] * T,
            backfill_m3=[50000.0] * T,
            max_active_stopes_per_level=2,
        ),
        stockpiles=[lg],
        destination_limits=[ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[150000.0] * T)],
        drive_cost_per_m=3000.0,
        max_active_levels_per_period=2,
        stope_level=level,
        stope_tonnes=np.full(m, 60000.0),
        stope_attributes={"au": au},
        stope_mining_cost_per_t=np.full(m, 25.0),
        stope_backfill_m3=np.full(m, 22000.0),
        stope_backfill_cost_per_m3=np.full(m, 12.0),
        stope_drive_metres=np.full(m, 120.0),
        stope_cure_lag_days=np.full(m, 120.0),
        shared_stope_faces=faces,
        vertical_stope_arcs=vertical,
        seed=42,
    )
    strat.verify()
    s_tab = strat.period_table()
    print(
        f"Strategic: mined={int((strat.stope_period >= 0).sum())}/{m}, levels={strat.level_open_period.tolist()}, "
        f"npv={strat.npv:,.0f}, lp={strat.lp_upper_bound:,.0f}, method={strat.method}"
    )

    # 2. Detailed monthly activity schedule on the two active levels (overhand vs mixed)
    TM = 20
    m_horizon = ms.Horizon([1.0 / 12.0] * TM, discount_rate=0.10)
    dev = {
        "dev_kind": [0, 0, 0, 0, 1, 1, 2, 2, 2, 2],
        "dev_level": [0, -100, -150, -200, -100, -200, -100, -100, -200, -200],
        "dev_length_m": [100.0] * 4 + [50.0, 50.0] + [150.0] * 4,
        "dev_cost_per_m": [5000.0] * 6 + [4000.0] * 4,
        "dev_precedence_arcs": [[1, 0], [2, 1], [3, 2], [4, 1], [5, 3], [6, 4], [7, 6], [8, 5], [9, 8]],
    }
    act_stopes = {
        "stope_level": [-200, -200, -200, -100, -100, -100],
        "stope_tonnes": [20000.0, 20000.0, 40000.0, 20000.0, 20000.0, 20000.0],
        "stope_attributes": {"au_gpt": np.array([3.1, 2.4, 4.0, 2.2, 1.9, 3.5])},
        "stope_net_value": [2.0e6, 2.0e6, 4.0e6, 2.0e6, 2.0e6, 2.0e6],
        "stope_backfill_m3": [8000.0] * 6,
        "stope_backfill_cost": [1.0e5] * 6,
        "stope_cure_lag_days": [45.0] * 6,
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
        development_metres=[350.0] * TM,
        hoisting_tonnes=[60000.0] * TM,
        backfill_m3=[35000.0] * TM,
        max_active_stopes_per_level=2,
    )
    overhand = ms.schedule_underground_activities(m_horizon, rates, caps, seed=42, **dev, **act_stopes)
    assert overhand.verify() <= 1e-9

    d = len(dev["dev_kind"])
    combined = dev["dev_precedence_arcs"] + [[d + s, g] for s, g in act_stopes["dev_to_stope_arcs"]]
    mixed = ms.schedule_underground_activities(
        m_horizon,
        rates,
        caps,
        precedence_arcs=combined,
        level_progression=["overhand", "overhand", "underhand"],
        seed=42,
        **{k: v for k, v in dev.items() if k != "dev_precedence_arcs"},
        **{k: v for k, v in act_stopes.items() if k != "dev_to_stope_arcs"},
    )
    assert mixed.verify() <= 1e-9
    print(
        f"Activity overhand: npv={overhand.npv:,.0f}, lp={overhand.lp_upper_bound:,.0f}, "
        f"primaries={np.flatnonzero(overhand.stope_is_primary).tolist()}"
    )
    print(f"Activity mixed:    npv={mixed.npv:,.0f}, lp={mixed.lp_upper_bound:,.0f}")

    # 3. Short-term monthly mill-feed disaggregation with crusher overhaul in month 4
    st_keep = np.flatnonzero(strat.stope_period >= 0)
    st_years = strat.stope_period[st_keep]
    # Re-index active years to contiguous 0..K-1 parent periods
    uniq_y = np.unique(st_years)
    parent_idx = np.searchsorted(uniq_y, st_years)
    n_parents = len(uniq_y)
    n_buckets = 4 * n_parents  # quarterly buckets per active year
    hours = [2190.0] * n_buckets
    crusher = [1.0] * n_buckets
    crusher[1] = 0.35  # planned Q2 crusher reline
    cal = ms.AvailabilityCalendar(
        [f"Y{uniq_y[b // 4] + 1}-Q{1 + b % 4}" for b in range(n_buckets)],
        hours,
        [b // 4 for b in range(n_buckets)],
        resource_availability={"crusher": crusher},
        discount_rate_annual=0.08,
    )
    st_tonnes = np.full(len(st_keep), 60000.0)
    st_au = au[st_keep]
    poly = {
        "protocol": 1,
        "kind": "table",
        "columns": {
            "x": np.arange(len(st_keep), dtype=float) * 30.0,
            "y": np.zeros(len(st_keep), dtype=float),
            "z": level[st_keep].astype(float),
            "tonnes": st_tonnes,
            "au": st_au,
        },
    }
    max_yr = max(st_tonnes[parent_idx == t].sum() for t in range(n_parents))
    st_limits = [
        ms.EquipmentRateLimit("hoist", "total_tonnes", 1.5 * max_yr / 4 / 2190.0),
        ms.EquipmentRateLimit("crusher", "destination_tonnes:mill", 1.25 * max_yr / 4 / 2190.0),
    ]
    st_targets = [ms.ParentPeriodTarget(t, parent_idx == t) for t in range(n_parents)]
    st_res = ms.schedule_shortterm(
        np.empty((0, 2), dtype=np.int64),
        cal,
        destinations,
        st_limits,
        polygons_table=poly,
        parent_targets=st_targets,
    )
    assert st_res.verify() <= 1e-9
    st_rep = st_res.period_table()
    print(f"Short-term: {st_res}, verify={st_res.verify():.1e}")

    # Figure 1: Strategic level/stope schedule + yearly ore routing & NPV
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
    for k in range(m):
        if strat.stope_period[k] >= 0:
            col = "#0072b2" if strat.is_primary[k] else "#009e73"
            lbl = "primary" if strat.is_primary[k] else "secondary"
            axes[0].barh(k, 0.8, left=strat.stope_period[k], color=col, height=0.65, label=lbl)
            axes[0].barh(k, 0.8, left=strat.fill_period[k], color="#e69f00", height=0.65, label="backfill")
        else:
            axes[0].barh(k, 0.25, left=0, color="#e5e5e5", height=0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    uniq = dict(zip(labels, handles, strict=True))
    axes[0].legend(uniq.values(), uniq.keys(), loc="lower right", fontsize=8)
    axes[0].set_yticks(range(m), [f"S{k} (L{level[k]}, {au[k]:.1f}g/t)" for k in range(m)], fontsize=7.5)
    axes[0].set_xlabel("year")
    axes[0].set_title(f"Strategic stope & fill timing (NPV ${strat.npv / 1e6:.2f}M)")
    axes[0].invert_yaxis()

    x = np.arange(T)
    md = np.asarray(s_tab["mill_direct_tonnes"]) / 1e3
    mr = np.asarray(s_tab["mill_reclaim_tonnes"]) / 1e3
    lg_in = np.asarray(s_tab["lg_inflow_tonnes"]) / 1e3
    axes[1].bar(x, md, color="#0072b2", label="mill direct")
    axes[1].bar(x, mr, bottom=md, color="#56b4e9", label="reclaim")
    axes[1].bar(x, lg_in, bottom=md + mr, color="#e69f00", label="to stockpile")
    axes[1].set_xticks(x, [f"Y{t + 1}" for t in range(T)])
    axes[1].set_ylabel("tonnes (kt)")
    axes[1].set_title("Yearly hoisted ore routing and cumulative NPV")
    axes[1].legend(loc="upper left", fontsize=7.5)
    ax_v = axes[1].twinx()
    ax_v.spines["top"].set_visible(False)
    ax_v.plot(
        x,
        np.cumsum(np.asarray(s_tab["discounted_cash_flow"])) / 1e6,
        color="#d55e00",
        marker="o",
        lw=2,
        label="cum. NPV",
    )
    ax_v.axhline(strat.lp_upper_bound / 1e6, color="#525252", ls="--", lw=1.2, label="LP bound")
    ax_v.set_ylabel("NPV ($M)", color="#d55e00")
    ax_v.legend(loc="lower right", fontsize=7.5)
    fig.savefig(OUT / "cs02_strategic_levels.png")
    plt.close(fig)

    # Figure 2: Activity Gantt comparison
    plt.rcParams["axes.prop_cycle"] = plt.cycler(
        color=["#0072b2", "#56b4e9", "#009e73", "#d55e00", "#8c8c8c"]
    )
    fig2, axes2 = plt.subplots(2, 1, figsize=(9.6, 7.2), sharex=True, constrained_layout=True)
    plot.plot_underground_gantt(overhand, ax=axes2[0])
    axes2[0].set_title(f"Overhand activity schedule (NPV ${overhand.npv / 1e6:.2f}M)")
    axes2[0].set_xlabel("")
    plot.plot_underground_gantt(mixed, ax=axes2[1])
    axes2[1].set_title(f"Mixed overhand/underhand schedule (NPV ${mixed.npv / 1e6:.2f}M)")
    axes2[1].set_xlabel("monthly period")
    fig2.savefig(OUT / "cs02_activity_gantt.png")
    plt.close(fig2)

    # Figure 3: Short-term quarterly mill feed and cumulative NPV
    fig3, axes3 = plt.subplots(1, 2, figsize=(10.5, 3.7), constrained_layout=True)
    xb = np.arange(n_buckets)
    axes3[0].bar(xb, np.asarray(st_rep["mill_tonnes"]) / 1e3, color="#0072b2", label="mill feed")
    axes3[0].set_xticks(xb, list(st_rep.labels), rotation=45, ha="right", fontsize=7.5)
    axes3[0].set_ylabel("tonnes (kt)")
    axes3[0].set_title("Quarterly mill feed (Q2 crusher reline at 35%)")
    axes3[0].legend(fontsize=8)
    axes3[1].plot(
        xb,
        np.asarray(st_rep["cumulative_npv"]) / 1e6,
        color="#d55e00",
        marker="o",
        lw=2,
        label="cumulative NPV",
    )
    axes3[1].set_xticks(xb, list(st_rep.labels), rotation=45, ha="right", fontsize=7.5)
    axes3[1].set_ylabel("cumulative NPV ($M)")
    axes3[1].set_title("Short-term cumulative discounted cash flow")
    axes3[1].legend(fontsize=8)
    fig3.savefig(OUT / "cs02_shortterm_feed.png")
    plt.close(fig3)


if __name__ == "__main__":
    main()
