"""Case study 2: Archean orogenic gold underground mine-to-mill schedule.

Runs the strategic multi-level stope & backfill schedule (5 sublevels, 40 stopes, ~1.4 Mt),
the 24-month detailed activity Gantt comparison (overhand vs mixed progression across 3
levels), and quarterly short-term mill-feed disaggregation with a planned crusher reline.
"""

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
    bundle = ms.datasets.orogenic_au_vein_schedule(seed=2026, n_levels=5)
    st = bundle["strategic"]
    act = bundle["activity"]

    # 1. Strategic multi-level schedule (7 years, 5 sublevels, 40 stopes, low-grade stockpile)
    lg = ms.StockpileSpec("lg", "au", num_bins=2, min_grade=1.4, max_grade=3.2, reclaim_cost_per_t=2.5)
    strat = ms.schedule_underground_strategic(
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
    strat.verify()
    s_tab = strat.period_table()
    m = len(st["stope_level"])
    mined_mask = strat.stope_period >= 0
    au = st["stope_attributes"]["au"]
    tonnes = st["stope_tonnes"]
    print(
        f"Strategic (40 stopes, 5 levels): mined={int(mined_mask.sum())}/{m} "
        f"({tonnes[mined_mask].sum() / 1e3:.0f} kt @ {(tonnes[mined_mask] * au[mined_mask]).sum() / tonnes[mined_mask].sum():.2f} g/t), "
        f"levels={strat.level_open_period.tolist()}, npv=${strat.npv / 1e6:.2f}M, lp=${strat.lp_upper_bound / 1e6:.2f}M"
    )

    # 2. Detailed 24-month activity schedule across 3 production sublevels (overhand vs mixed)
    dev, act_stopes = act["dev"], act["stopes"]
    overhand = ms.schedule_underground_activities(
        act["horizon"], act["rates"], act["capacities"], seed=42, **dev, **act_stopes
    )
    assert overhand.verify() <= 1e-9

    d = len(dev["dev_kind"])
    combined = dev["dev_precedence_arcs"] + [[d + s, g] for s, g in act_stopes["dev_to_stope_arcs"]]
    mixed = ms.schedule_underground_activities(
        act["horizon"],
        act["rates"],
        act["capacities"],
        precedence_arcs=combined,
        level_progression=["overhand", "overhand", "overhand", "underhand", "underhand", "underhand"],
        seed=42,
        **{k: v for k, v in dev.items() if k != "dev_precedence_arcs"},
        **{k: v for k, v in act_stopes.items() if k != "dev_to_stope_arcs"},
    )
    assert mixed.verify() <= 1e-9
    print(
        f"Activity overhand: npv=${overhand.npv / 1e6:.2f}M, lp=${overhand.lp_upper_bound / 1e6:.2f}M, "
        f"primaries={np.flatnonzero(overhand.stope_is_primary).tolist()}"
    )
    print(f"Activity mixed:    npv=${mixed.npv / 1e6:.2f}M, lp=${mixed.lp_upper_bound / 1e6:.2f}M")

    # 3. Short-term quarterly mill-feed disaggregation with planned Q2 SAG-mill/crusher reline
    st_keep = np.flatnonzero(mined_mask)
    st_years = strat.stope_period[st_keep]
    uniq_y = np.unique(st_years)
    parent_idx = np.searchsorted(uniq_y, st_years)
    n_parents = len(uniq_y)
    n_buckets = 4 * n_parents
    hours = [2190.0] * n_buckets
    crusher = [1.0] * n_buckets
    crusher[1] = 0.45  # planned Q2 major crusher & SAG reline
    cal = ms.AvailabilityCalendar(
        [f"Y{uniq_y[b // 4] + 1}-Q{1 + b % 4}" for b in range(n_buckets)],
        hours,
        [b // 4 for b in range(n_buckets)],
        resource_availability={"crusher": crusher},
        discount_rate_annual=0.08,
    )
    st_t = tonnes[st_keep]
    poly = {
        "protocol": 1,
        "kind": "table",
        "columns": {
            "x": np.arange(len(st_keep), dtype=float) * 22.0,
            "y": np.zeros(len(st_keep), dtype=float),
            "z": st["stope_level"][st_keep].astype(float),
            "tonnes": st_t,
            "au": au[st_keep],
        },
    }
    max_yr = max(st_t[parent_idx == t].sum() for t in range(n_parents))
    st_limits = [
        ms.EquipmentRateLimit("hoist", "total_tonnes", 1.55 * max_yr / 4 / 2190.0),
        ms.EquipmentRateLimit("crusher", "destination_tonnes:mill", 1.30 * max_yr / 4 / 2190.0),
    ]
    st_targets = [ms.ParentPeriodTarget(t, parent_idx == t) for t in range(n_parents)]
    st_res = ms.schedule_shortterm(
        np.empty((0, 2), dtype=np.int64),
        cal,
        st["destinations"],
        st_limits,
        polygons_table=poly,
        parent_targets=st_targets,
    )
    assert st_res.verify() <= 1e-9
    st_rep = st_res.period_table()
    print(
        f"Short-term ({n_buckets} quarters): obj=${st_res.objective / 1e6:.2f}M, verify={st_res.verify():.1e}"
    )

    # Figure 1: Strategic level/stope schedule + yearly hoisted ore routing & NPV
    T = 7
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), constrained_layout=True)
    # Plot stope timing grouped by level (5 levels x 8 stopes)
    for k in range(m):
        if strat.stope_period[k] >= 0:
            col = "#0072b2" if strat.is_primary[k] else "#009e73"
            lbl = "Primary stope" if strat.is_primary[k] else "Secondary stope"
            axes[0].barh(k, 0.78, left=strat.stope_period[k], color=col, height=0.72, label=lbl)
            axes[0].barh(
                k, 0.78, left=strat.fill_period[k], color="#e69f00", height=0.72, label="Paste backfill"
            )
        else:
            axes[0].barh(k, 0.2, left=0, color="#e5e5e5", height=0.55)
    handles, labels = axes[0].get_legend_handles_labels()
    uniq = dict(zip(labels, handles, strict=True))
    axes[0].legend(uniq.values(), uniq.keys(), loc="lower right", fontsize=7.5)
    for lv_i in range(1, 5):
        axes[0].axhline(lv_i * 8 - 0.5, color="#8c8c8c", lw=0.7, ls=":")
    axes[0].set_yticks(
        [4 + 8 * k for k in range(5)], [f"{lv} RL" for lv in st["levels"].level_id], fontsize=8
    )
    axes[0].set_xlabel("Year")
    axes[0].set_title(f"Strategic 40-stope & paste-fill sequence (NPV ${strat.npv / 1e6:.1f}M)")
    axes[0].invert_yaxis()

    x = np.arange(T)
    md = np.asarray(s_tab["mill_direct_tonnes"]) / 1e3
    mr = np.asarray(s_tab["mill_reclaim_tonnes"]) / 1e3
    lg_in = np.asarray(s_tab["lg_inflow_tonnes"]) / 1e3
    axes[1].bar(x, md, color="#0072b2", label="Mill direct")
    axes[1].bar(x, mr, bottom=md, color="#56b4e9", label="Stockpile reclaim")
    axes[1].bar(x, lg_in, bottom=md + mr, color="#e69f00", label="To low-grade pile")
    axes[1].set_xticks(x, [f"Y{t + 1}" for t in range(T)])
    axes[1].set_ylabel("Hoisted ore (kt/yr)")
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
        label="Cum. NPV",
    )
    ax_v.axhline(strat.lp_upper_bound / 1e6, color="#525252", ls="--", lw=1.2, label="LP bound")
    ax_v.set_ylabel("NPV (M$)", color="#d55e00")
    ax_v.legend(loc="lower right", fontsize=7.5)
    fig.savefig(OUT / "cs02_strategic_levels.png")
    plt.close(fig)

    # Figure 2: 24-month activity Gantt comparison
    plt.rcParams["axes.prop_cycle"] = plt.cycler(
        color=["#0072b2", "#56b4e9", "#009e73", "#d55e00", "#8c8c8c"]
    )
    fig2, axes2 = plt.subplots(2, 1, figsize=(10.2, 8.2), sharex=True, constrained_layout=True)
    plot.plot_underground_gantt(overhand, ax=axes2[0])
    axes2[0].set_title(f"Overhand 24-month activity schedule (NPV ${overhand.npv / 1e6:.2f}M)")
    axes2[0].set_xlabel("")
    plot.plot_underground_gantt(mixed, ax=axes2[1])
    axes2[1].set_title(f"Mixed overhand/underhand schedule (NPV ${mixed.npv / 1e6:.2f}M)")
    axes2[1].set_xlabel("Monthly period")
    fig2.savefig(OUT / "cs02_activity_gantt.png")
    plt.close(fig2)

    # Figure 3: Short-term quarterly mill feed and cumulative NPV
    fig3, axes3 = plt.subplots(1, 2, figsize=(10.8, 3.8), constrained_layout=True)
    xb = np.arange(n_buckets)
    axes3[0].bar(xb, np.asarray(st_rep["mill_tonnes"]) / 1e3, color="#0072b2", label="Mill feed (kt/qtr)")
    axes3[0].set_xticks(
        xb[::2],
        [list(st_rep.labels)[i] for i in range(0, n_buckets, 2)],
        rotation=45,
        ha="right",
        fontsize=7.5,
    )
    axes3[0].set_ylabel("Tonnes (kt)")
    axes3[0].set_title("Quarterly mill feed (Y1-Q2 crusher reline at 45%)")
    axes3[0].legend(fontsize=8)
    axes3[1].plot(
        xb,
        np.asarray(st_rep["cumulative_npv"]) / 1e6,
        color="#d55e00",
        marker="o",
        ms=4,
        lw=2,
        label="Cumulative NPV",
    )
    axes3[1].set_xticks(
        xb[::2],
        [list(st_rep.labels)[i] for i in range(0, n_buckets, 2)],
        rotation=45,
        ha="right",
        fontsize=7.5,
    )
    axes3[1].set_ylabel("Cumulative NPV (M$)")
    axes3[1].set_title("Short-term cumulative discounted cash flow")
    axes3[1].legend(fontsize=8)
    fig3.savefig(OUT / "cs02_shortterm_feed.png")
    plt.close(fig3)


if __name__ == "__main__":
    main()
