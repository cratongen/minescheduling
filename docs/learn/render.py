"""Generate all Matplotlib figures for the Learn track in docs/learn/images/.

Excluded from the MkDocs build; run directly when refreshing figures:
    python docs/learn/render.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import minescheduling as ms
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from minescheduling import plot

OUT = Path(__file__).parent / "images"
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


def render_l01() -> None:
    model = ms.datasets.synthetic_section(12, 4, seed=101)
    arcs = ms.datasets.cone_arcs(model["count"])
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
    T = 4
    rates = [0.0, 0.08, 0.15]
    npvs, bounds = [], []
    for d in rates:
        res = ms.schedule_openpit_dbs(
            arcs,
            ms.Horizon([1.0] * T, discount_rate=d),
            destinations,
            [ms.CapacityLimit("mining", "total_tonnes", upper=[32000.0] * T)],
            block_model=model,
            seed=101,
        )
        assert res.verify_balance() <= 1e-9
        npvs.append(res.npv / 1e3)
        bounds.append(res.lp_upper_bound / 1e3)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6), constrained_layout=True)
    years = np.arange(1, 11)
    for d, col, ls in ((0.0, "#8c8c8c", ":"), (0.08, "#0072b2", "-"), (0.15, "#d55e00", "--")):
        axes[0].plot(
            years, (1.0 + d) ** (-years), color=col, ls=ls, marker="o", lw=2, label=f"d = {int(100 * d)}%"
        )
    axes[0].set_xlabel("year")
    axes[0].set_ylabel("discount factor")
    axes[0].set_title("Discount factor decay over 10 years")
    axes[0].legend()

    x = np.arange(len(rates))
    w = 0.34
    axes[1].bar(x - w / 2, npvs, width=w, color="#0072b2", label="schedule NPV (exact)")
    axes[1].bar(x + w / 2, bounds, width=w, color="#bdbdbd", label="LP upper bound")
    axes[1].set_xticks(x, [f"{int(100 * d)}%" for d in rates])
    axes[1].set_xlabel("annual discount rate")
    axes[1].set_ylabel("discounted value (k$)")
    axes[1].set_title("Schedule NPV vs LP upper bound by discount rate")
    axes[1].legend()
    fig.savefig(OUT / "l01_discounting_and_gap.png")
    plt.close(fig)
    print(f"L01: rates={rates}, npvs={[round(v, 1) for v in npvs]}, bounds={[round(b, 1) for b in bounds]}")


def render_l02() -> None:
    T = 5
    model = ms.datasets.synthetic_section(14, 5, seed=1040)
    arcs = ms.datasets.cone_arcs(model["count"])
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
    capacities = [
        ms.CapacityLimit("mining", "total_tonnes", upper=[30000.0] * T),
        ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[18000.0] * T),
    ]
    res = ms.schedule_openpit_dbs(
        arcs,
        ms.Horizon([1.0] * T, discount_rate=0.10),
        destinations,
        capacities,
        block_model=model,
        exact_threshold_block_periods=0,
        seed=1040,
    )
    design = ms.generate_schedule_phases(
        res, arcs, block_model=model, min_mining_width_m=20.0, min_pushback_width_m=20.0
    )
    assert res.verify_balance() <= 1e-9

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), constrained_layout=True)
    tbar = res.expected_extraction_time.reshape(5, 14)[::-1]
    im0 = axes[0].imshow(tbar, cmap="cividis", aspect="auto")
    axes[0].set_title("Expected extraction time t_bar from BZ LP")
    axes[0].set_xlabel("x block index")
    axes[0].set_ylabel("bench (top = 0)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04, label="t_bar (period)")

    cmap_ph = ListedColormap(["#e5e5e5", "#0072b2", "#e69f00", "#d55e00"])
    norm_ph = BoundaryNorm(np.arange(-1.5, design.num_phases, 1.0), cmap_ph.N)
    im1 = axes[1].imshow(design.phase_id.reshape(5, 14)[::-1], cmap=cmap_ph, norm=norm_ph, aspect="auto")
    axes[1].set_title("Precedence-closed pushback phases")
    axes[1].set_xlabel("x block index")
    axes[1].set_ylabel("bench (top = 0)")
    fig.colorbar(im1, ax=axes[1], ticks=range(-1, design.num_phases), fraction=0.046, pad=0.04, label="phase")
    fig.savefig(OUT / "l02_dbs_and_phases.png")
    plt.close(fig)
    print(f"L02: npv={res.npv:.0f}, lp={res.lp_upper_bound:.0f}, phases={design.num_phases}")


def render_l03() -> None:
    rng = np.random.default_rng(1059)
    stage_grades = rng.lognormal(mean=-0.3, sigma=0.7, size=(5, 12))
    weights = rng.uniform(0.5, 1.5, size=(5, 12))
    stage_tonnes = weights / weights.sum(axis=1, keepdims=True) * 2000.0
    cfg = ms.LaneConfig(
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
    lane = ms.optimize_lane_cutoffs(stage_tonnes, stage_grades, cfg, num_reserve_steps=200)

    T = 5
    model = ms.datasets.synthetic_section(14, 5, seed=1040)
    arcs = ms.datasets.cone_arcs(model["count"])
    arsenic = np.random.default_rng(7).uniform(40.0, 320.0, size=int(np.prod(model["count"])))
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
    sp = ms.StockpileSpec("low_grade", "cu", num_bins=4, holding_cost_per_t=0.1, reclaim_cost_per_t=0.6)
    res = ms.schedule_openpit_stockpiles_blending(
        arcs,
        ms.Horizon([1.0] * T, discount_rate=0.10),
        destinations,
        [sp],
        [
            ms.CapacityLimit("mining", "total_tonnes", upper=[30000.0] * T),
            ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[12000.0] * T),
        ],
        [ms.BlendingConstraint("mill", "arsenic_ppm", max_grade=200.0)],
        block_model=model,
        attributes={"arsenic_ppm": arsenic},
        run_mixing_pass=True,
        seed=1040,
    )
    assert res.verify_balance() <= 1e-9
    tab = res.table()

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7), constrained_layout=True)
    steps = np.arange(len(lane.cutoff_dp))
    axes[0].plot(steps, lane.cutoff_dp, color="#0072b2", lw=2, label="DP optimal cut-off")
    axes[0].plot(steps, lane.cutoff_lane, color="#d55e00", lw=1.8, ls="--", label="Lane fixed point")
    axes[0].set_xlabel("reserve step")
    axes[0].set_ylabel("cut-off grade")
    axes[0].set_title("Declining cut-off grade over mine life")
    axes[0].legend()

    x = np.arange(T)
    axes[1].bar(x, np.asarray(tab["mill_direct_tonnes"]) / 1e3, color="#0072b2", label="mill direct")
    axes[1].bar(
        x,
        np.asarray(tab["mill_reclaim_tonnes"]) / 1e3,
        bottom=np.asarray(tab["mill_direct_tonnes"]) / 1e3,
        color="#56b4e9",
        label="stockpile reclaim",
    )
    axes[1].set_xticks(x, list(tab["period"]))
    axes[1].set_ylabel("mill feed (kt)")
    axes[1].set_title("Direct feed, reclaim, and arsenic blend cap")
    axes[1].legend(loc="upper left", fontsize=8)
    ax2 = axes[1].twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, np.asarray(tab["mill_arsenic_ppm_grade"]), color="#d55e00", marker="o", lw=1.8)
    ax2.axhline(200.0, color="#d55e00", ls=":", lw=1.2)
    ax2.set_ylabel("mill arsenic (ppm)", color="#d55e00")
    ax2.set_ylim(0, 240)
    fig.savefig(OUT / "l03_cutoff_and_stockpile.png")
    plt.close(fig)
    print(f"L03: lane_dp={lane.npv_dp:.2f}, v_bin={res.v_bin:.0f}, v_mix={res.v_mix:.0f}")


def render_l04() -> None:
    T = 20
    horizon = ms.Horizon([1.0 / 12.0] * T, discount_rate=0.10)
    dev = {
        "dev_kind": [0, 0, 0, 0, 1, 1, 2, 2, 2, 2],
        "dev_level": [0, -100, -150, -200, -100, -200, -100, -100, -200, -200],
        "dev_length_m": [100.0] * 4 + [50.0, 50.0] + [150.0] * 4,
        "dev_cost_per_m": [5000.0] * 6 + [4000.0] * 4,
        "dev_precedence_arcs": [[1, 0], [2, 1], [3, 2], [4, 1], [5, 3], [6, 4], [7, 6], [8, 5], [9, 8]],
    }
    stopes = {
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
        development_metres=[350.0] * T,
        hoisting_tonnes=[60000.0] * T,
        backfill_m3=[35000.0] * T,
        max_active_stopes_per_level=2,
    )
    ug = ms.schedule_underground_activities(horizon, rates, caps, seed=42, **dev, **stopes)
    assert ug.verify() <= 1e-9

    fig, ax = plt.subplots(figsize=(9.5, 4.6), constrained_layout=True)
    plt.rcParams["axes.prop_cycle"] = plt.cycler(
        color=["#0072b2", "#56b4e9", "#009e73", "#d55e00", "#8c8c8c"]
    )
    plot.plot_underground_gantt(ug, ax=ax)
    ax.set_title(f"Two-level underground activity schedule (NPV ${ug.npv / 1e6:.2f}M, cure lag 45 d)")
    ax.set_xlabel("monthly period")
    fig.savefig(OUT / "l04_underground_and_transition.png")
    plt.close(fig)
    print(f"L04: ug_npv={ug.npv:.0f}, primary={np.flatnonzero(ug.stope_is_primary).tolist()}")


def render_l05() -> None:
    T, S = 4, 10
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
    sto = ms.schedule_stochastic(
        n, S, arcs, horizon, destinations, targets, tonnes=tonnes, realizations={"cu": cu}, seed=42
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
        sto.period, S, horizon, destinations, targets, tonnes=tonnes, realizations={"cu": cu}
    )
    ev_det = ms.evaluate_fixed_schedule(
        det.period, S, horizon, destinations, targets, tonnes=tonnes, realizations={"cu": cu}
    )
    r_sto = ms.summarize_period_schedule(ev_sto, destinations=destinations)
    r_det = ms.summarize_period_schedule(ev_det, destinations=destinations)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7), constrained_layout=True)
    x = np.arange(T)
    for rep, name, col, ls in ((r_sto, "stochastic", "#0072b2", "-"), (r_det, "mean-model", "#d55e00", "--")):
        axes[0].fill_between(
            x,
            np.asarray(rep["cumulative_npv_p10"]) / 1e3,
            np.asarray(rep["cumulative_npv_p90"]) / 1e3,
            color=col,
            alpha=0.2,
        )
        axes[0].plot(
            x, np.asarray(rep["cumulative_npv"]) / 1e3, color=col, ls=ls, marker="o", lw=2, label=name
        )
    axes[0].set_xticks(x, [f"Y{t + 1}" for t in range(T)])
    axes[0].set_ylabel("cumulative NPV (k$)")
    axes[0].set_title(
        f"Stochastic vs mean-model P10-P90 (VSS +{(ev_sto.objective - ev_det.objective) / 1e3:.1f} k$)"
    )
    axes[0].legend()

    # Short-term monthly disaggregation with maintenance in month 4
    model = ms.datasets.synthetic_section(8, 4, seed=3)
    m_arcs = ms.datasets.cone_arcs(model["count"])
    st_dests = [
        ms.DestinationRule(
            "mill",
            "mill",
            metal_attribute="cu",
            recovery=0.9,
            net_price=60.0,
            processing_cost_per_t=12.0,
            mining_cost_per_t=2.0,
        ),
        ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
    ]
    block_t = 2700.0
    dbs = ms.schedule_openpit_dbs(
        m_arcs,
        ms.Horizon([1.0, 1.0], discount_rate=0.1),
        st_dests,
        [ms.CapacityLimit("mining", "total_tonnes", upper=[8 * block_t] * 2)],
        block_model=model,
    )
    keep = np.flatnonzero(dbs.period >= 0)
    idx = -np.ones(dbs.num_blocks, dtype=np.int64)
    idx[keep] = np.arange(len(keep))
    u_arcs = np.array([(idx[p], idx[q]) for p, q in m_arcs if idx[p] >= 0], dtype=np.int64)
    year = dbs.period[keep]
    poly = {
        "protocol": 1,
        "kind": "table",
        "columns": {
            "x": dbs.x[keep],
            "y": dbs.y[keep],
            "z": dbs.z[keep],
            "tonnes": dbs.tonnes[keep],
            "cu": dbs.attribute("cu")[keep],
        },
    }
    crusher = [1.0] * 24
    crusher[3] = 0.2
    cal = ms.AvailabilityCalendar(
        [f"M{b + 1:02d}" for b in range(24)],
        [730.0] * 24,
        [b // 12 for b in range(24)],
        resource_availability={"crusher": crusher},
        discount_rate_annual=0.1,
    )
    ut = dbs.tonnes[keep]
    rock = max(ut[year == t].sum() for t in (0, 1))
    st_res = ms.schedule_shortterm(
        u_arcs,
        cal,
        st_dests,
        [
            ms.EquipmentRateLimit("shovel", "total_tonnes", 1.3 * rock / 12 / 730.0),
            ms.EquipmentRateLimit("crusher", "destination_tonnes:mill", 0.75 * rock / 12 / 730.0),
        ],
        polygons_table=poly,
        parent_targets=[ms.ParentPeriodTarget(t, year == t) for t in (0, 1)],
    )
    assert st_res.verify() <= 1e-9
    st_rep = st_res.period_table()
    xm = np.arange(24)
    axes[1].bar(xm, np.asarray(st_rep["mill_tonnes"]) / 1e3, color="#0072b2", label="mill feed")
    axes[1].bar(
        xm,
        np.asarray(st_rep["waste_tonnes"]) / 1e3,
        bottom=np.asarray(st_rep["mill_tonnes"]) / 1e3,
        color="#bdbdbd",
        label="waste",
    )
    axes[1].annotate(
        "crusher 20%",
        xy=(3, 1.0),
        xytext=(5.5, 2.0),
        arrowprops={"arrowstyle": "->", "color": "#d55e00"},
        color="#d55e00",
        fontsize=8,
    )
    axes[1].set_xticks(xm[::3], [f"M{b + 1}" for b in range(0, 24, 3)])
    axes[1].set_ylabel("monthly tonnes (kt)")
    axes[1].set_title("Short-term disaggregation over 24 monthly buckets")
    axes[1].legend(fontsize=8)
    fig.savefig(OUT / "l05_stochastic_and_shortterm.png")
    plt.close(fig)
    print(f"L05: vss={ev_sto.objective - ev_det.objective:.0f}, st_obj={st_res.objective:.0f}")


if __name__ == "__main__":
    render_l01()
    render_l02()
    render_l03()
    render_l04()
    render_l05()
