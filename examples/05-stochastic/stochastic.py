"""Schedule a section of blocks against grade realizations with recourse routing.

Run with ``mise run examples``. The asserts are the invariants every schedule must meet.
"""

from pathlib import Path

import minescheduling as ms
import numpy as np

HERE = Path(__file__).parent

T = 4
S = 20
horizon = ms.Horizon([1.0] * T, discount_rate=0.08, geological_risk_rate=0.15)

# A vertical section of 5 benches, 10 blocks wide, top bench first. A block needs the
# three blocks above it (a 45 degree slope on cubic blocks).
nx, nz = 10, 5
n = nx * nz
arcs = []
for k in range(1, nz):
    for i in range(nx):
        for di in (-1, 0, 1):
            if 0 <= i + di < nx:
                arcs.append(((k * nx + i), ((k - 1) * nx + i + di)))
arcs = np.array(arcs, dtype=np.int64)

# Equally probable copper realizations: a shared trend plus block noise, deeper is richer.
rng = np.random.default_rng(2026)
depth = np.repeat(np.arange(nz), nx)
trend = 0.25 + 0.12 * depth
cu = trend[:, None] * rng.lognormal(0.0, 0.5, size=(n, S))
tonnes = np.full(n, 1000.0)

destinations = [
    ms.DestinationRule(
        "mill", "mill", metal_attribute="cu", recovery=0.88, net_price=60.0, processing_cost_per_t=12.0
    ),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=3.0),
]
targets = [
    ms.TargetDeviationRow("mining", "total_tonnes", upper=[14000.0] * T, surplus_penalty=50.0),
    ms.TargetDeviationRow("milling", "ore_tonnes:mill", lower=[8000.0] * T, upper=[10000.0] * T),
    ms.TargetDeviationRow(
        "head", "grade:mill:cu", lower=[0.45] * T, shortfall_penalty=200.0, surplus_penalty=0.0
    ),
]
cvar = ms.PeriodCvarConfig(0.2, weight=0.3)

res = ms.schedule_stochastic(
    n,
    S,
    arcs,
    horizon,
    destinations,
    targets,
    tonnes=tonnes,
    realizations={"cu": cu},
    period_cvar=cvar,
    destination_stage="both",
    # 50 blocks x 4 periods: branch and bound would run here; the move search is enough.
    exact_threshold_unit_periods=0,
    seed=42,
)
print(res)
print("periods by bench (-1 left in place)")
print(res.period.reshape(nz, nx))
print("penalties per unit (shortfall, surplus):", res.resolved_penalties)
print("value of recourse information:", round(res.value_of_recourse_information, 1))
for t in range(T):
    print(
        f"period {t}: expected cash flow {res.period_cash_flow_by_scenario[t].mean():>10.0f},"
        f" CVaR {res.period_cvar[t]:>10.0f}, mill tonnes {res.destination_tonnes[0, t].min():.0f}"
        f" to {res.destination_tonnes[0, t].max():.0f}"
    )

# Precedence: a mined block's three supporting blocks are mined no later.
for i, j in arcs:
    if res.period[i] >= 0:
        assert 0 <= res.period[j] <= res.period[i]
# Mass balance in every period and scenario, and the report adds up.
for t in range(T):
    mined = tonnes[res.period == t].sum()
    assert np.allclose(res.mined_tonnes[t], mined)
    assert np.allclose(res.destination_tonnes[:, t].sum(axis=0), mined)
assert res.verify() <= 1e-9
assert res.objective <= res.lp_upper_bound + 1e-6 * abs(res.lp_upper_bound)
assert np.all(res.recourse_value >= res.first_stage_value - 1e-9)
assert res.value_of_recourse_information >= 0.0

# The same section with a low-grade stockpile, on the first 10 realizations only. In each
# realization, ore that would overfill the mill in one year can wait in the stockpile for a
# year with room. A geostatistical check flagged realization 3; the warning follows it.
pile = ms.StockpileSpec(
    "low_grade",
    "cu",
    num_bins=3,
    min_grade=0.3,
    max_grade=0.7,
    max_capacity_tonnes=6000.0,
    reclaim_cost_per_t=0.6,
)
flagged = [(3, "variogram_misfit", "realization 3 misses the model variogram at short lags")]
sp = ms.schedule_stochastic(
    n,
    S,
    arcs,
    horizon,
    destinations,
    targets,
    tonnes=tonnes,
    realizations={"cu": cu},
    stockpiles=[pile],
    scenarios=list(range(10)),
    scenario_warnings=flagged,
    period_cvar=cvar,
    exact_threshold_unit_periods=0,
    seed=42,
)
print("stockpile bin edges:", np.round(sp.bin_edges[0], 3))
mean = sp.scenario_probabilities
for t in range(T):
    print(
        f"period {t}: into stockpile {sp.bin_inflow_tonnes[0, :, t].sum(axis=0) @ mean:>7.0f} t,"
        f" reclaimed {sp.bin_reclaim_tonnes[0, :, :, t].sum(axis=(0, 1)) @ mean:>7.0f} t"
    )
print(
    f"binned value {sp.v_bin @ mean:.0f}, true mixed value {sp.v_true_of_binned_plan @ mean:.0f},"
    f" mean bound {sp.mean_delta_v_bound:.0f}"
)
print("scenario warnings:", sp.scenario_warnings)

# Per realization: mined tonnes reach a destination or the stockpile, and mixing can only
# lift the binned value, by at most the bound.
for t in range(T):
    mined = tonnes[sp.period == t].sum()
    held = sp.bin_inflow_tonnes[0, :, t].sum(axis=0) - sp.bin_reclaim_tonnes[0, :, :, t].sum(axis=(0, 1))
    assert np.allclose(sp.destination_tonnes[:, t].sum(axis=0) + held, mined)
gap = sp.v_true_of_binned_plan - sp.v_bin
assert np.all(gap >= -1e-6) and np.all(gap <= sp.delta_v_bound + 1e-6)
assert sp.verify() <= 1e-9
assert sp.scenario_warnings == flagged and sp.provenance["scenarios"] == list(range(10))
# The LP relaxation holds the stockpile flows of every realization, so it bounds this objective.
print(f"objective {sp.objective:.0f}, LP bound with the stockpile {sp.lp_upper_bound:.0f}")
assert sp.objective <= sp.lp_upper_bound + 1e-6 * abs(sp.lp_upper_bound)

# The period report: expected stockpile flows and their spread over the 10 realizations.
report = ms.summarize_period_schedule(sp, destinations=destinations)
print(
    report.table()
    .to_pandas()[
        [
            "low_grade_inflow_tonnes",
            "low_grade_closing_tonnes",
            "low_grade_closing_tonnes_p10",
            "low_grade_closing_tonnes_p90",
        ]
    ]
    .round(0)
    .to_string()
)
assert report.balance_error <= 1e-9
mined = sp.mined_tonnes @ mean
assert np.allclose(
    report["ore_mined_tonnes"] + report["waste_mined_tonnes"] + report["low_grade_inflow_tonnes"], mined
)
# Replaying the periods with the stockpile gives back the same second stage.
replay = ms.evaluate_fixed_schedule(
    sp.period,
    10,
    horizon,
    destinations,
    targets,
    tonnes=tonnes,
    realizations={"cu": cu[:, :10]},
    stockpiles=[pile],
    period_cvar=cvar,
)
assert np.array_equal(replay.period_cash_flow_by_scenario, sp.period_cash_flow_by_scenario)

# Truck hours: hauling from deeper benches takes longer, so each tonne carries more hours.
# A smooth row on the fleet hours charges each fall from one year to the next, so the
# schedule does not leave trucks parked after an early peak. Rises cost nothing here.
hours = np.repeat((0.010 + 0.004 * depth)[:, None], S, axis=1)
fleet = ms.TargetDeviationRow("fleet", "attribute:truck_hours", smooth=True, shortfall_penalty=2000.0)
sm = ms.schedule_stochastic(
    n,
    S,
    arcs,
    horizon,
    destinations,
    [*targets, fleet],
    tonnes=tonnes,
    realizations={"cu": cu, "truck_hours": hours},
    period_cvar=cvar,
    exact_threshold_unit_periods=0,
    seed=42,
)
# The same truck hours of the first schedule, measured but not charged.
before = ms.evaluate_fixed_schedule(
    res.period,
    S,
    horizon,
    destinations,
    [*targets, ms.TargetDeviationRow("fleet", "attribute:truck_hours", smooth=True, shortfall_penalty=0.0)],
    tonnes=tonnes,
    realizations={"cu": cu, "truck_hours": hours},
    period_cvar=cvar,
)
print("truck hours per year without the fleet row:", before.row_quantity("fleet")[:, 0].round(1))
print("truck hours per year with the fleet row:   ", sm.row_quantity("fleet")[:, 0].round(1))
print(
    "mean yearly fall in truck hours, without and with:",
    before.shortfall("fleet").mean().round(1),
    sm.shortfall("fleet").mean().round(1),
)

# The fleet row sums tonnes times hours per tonne over the blocks mined in each year. Its
# surplus is the rise over the year before and its shortfall the fall.
for r in (before, sm):
    q = r.row_quantity("fleet")
    for t in range(T):
        assert np.allclose(q[t], (tonnes[:, None] * hours)[r.period == t].sum(axis=0))
    change = np.diff(q, axis=0, prepend=q[:1])
    assert np.allclose(r.surplus("fleet"), np.maximum(0.0, change))
    assert np.allclose(r.shortfall("fleet"), np.maximum(0.0, -change))
assert sm.verify() <= 1e-9
assert sm.objective <= sm.lp_upper_bound + 1e-6 * abs(sm.lp_upper_bound)

# Underground stopes along strike, as units of the same two-stage model. Primary stopes 0, 2,
# 4, 6 go first; each secondary stope waits for both touching primaries to be mined, filled,
# and cured. With arc_lag_periods every arc is finish-to-start: a secondary may start only
# 1 + lag years after the primary, here 1 + 1.
m = 8
faces = [(k, k + 1) for k in range(m - 1)]
ug_arcs = np.array([(b, a) if a % 2 == 0 else (a, b) for a, b in faces], dtype=np.int64)
cure = np.ones(len(ug_arcs), dtype=np.int64)
ug_t = 6
ug_tonnes = np.full(m, 20000.0)
ug_cu = (0.6 + 0.05 * np.arange(m))[:, None] * rng.lognormal(0.0, 0.3, size=(m, S))
ug = ms.schedule_stochastic(
    m,
    S,
    ug_arcs,
    ms.Horizon([1.0] * ug_t, discount_rate=0.08),
    destinations,
    [ms.TargetDeviationRow("hoist", "total_tonnes", upper=[40000.0] * ug_t, surplus_penalty=100.0)],
    arc_lag_periods=cure,
    tonnes=ug_tonnes,
    realizations={"cu": ug_cu},
    seed=42,
)
print("stope periods (primaries 0, 2, 4, 6):", ug.period.tolist(), ug.method)

for (i, j), lag in zip(ug_arcs, cure):
    if ug.period[i] >= 0:
        assert ug.period[j] >= 0 and ug.period[i] >= ug.period[j] + 1 + lag
route = ug.destination_by_scenario
contained = ug_tonnes[:, None] * ug_cu
for t in range(ug_t):
    at = ug.period == t
    assert np.allclose(ug.destination_tonnes[:, t].sum(axis=0), ug_tonnes[at].sum())
    to_mill = (contained * (at[:, None] & (route == 0))).sum(axis=0)
    to_waste = (contained * (at[:, None] & (route == 1))).sum(axis=0)
    assert np.allclose(ug.destination_metal[0, t], to_mill)
    assert np.allclose(to_mill + to_waste, contained[at].sum(axis=0))
assert ug.verify() <= 1e-9
assert ug.objective <= ug.lp_upper_bound + 1e-6 * abs(ug.lp_upper_bound)

# Pushback phases from the first-stage LP fractions of a stochastic schedule. Extraction is the
# same in every realization, so the LP gives one t_bar per block. A rich pod in the west makes
# the LP mine that side first. The schedule holds no centroids, so the grid goes in by hand.
pod_cu = cu * np.where(np.tile(np.arange(nx), nz) < 4, 2.5, 0.3)[:, None]
pod = ms.schedule_stochastic(
    n,
    S,
    arcs,
    horizon,
    destinations,
    targets[:1],
    tonnes=tonnes,
    realizations={"cu": pod_cu},
    exact_threshold_unit_periods=0,
    seed=42,
)
phases = ms.generate_schedule_phases(
    pod,
    arcs,
    tonnes=tonnes,
    grid_dims=(nx, 1, nz),
    block_size=(10.0, 10.0, 10.0),
    min_mining_width_m=20.0,
    min_pushback_width_m=20.0,
)
print(phases, "phase tonnes", phases.phase_tonnes, "emptied", phases.empty_phases)
print(phases.phase_id.reshape(nz, nx))
for k in range(phases.num_phases):
    inside = (phases.phase_id >= 0) & (phases.phase_id <= k)
    assert np.all(~inside[arcs[:, 0]] | inside[arcs[:, 1]]), f"phase {k} is not precedence-closed"
tbar = 1.0 + np.sum(1.0 - pod.lp_fractions, axis=1)
in_horizon = tonnes[tbar <= T + 0.5].sum()
assert abs(phases.phase_tonnes.sum() + phases.width_loss_tonnes - in_horizon) <= 1e-9 * in_horizon

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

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

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), constrained_layout=True)
    cmap = ListedColormap(["#0072b2", "#56b4e9", "#009e73", "#e69f00"])
    norm = BoundaryNorm(np.arange(-0.5, T, 1.0), cmap.N)
    im = axes[0].imshow(res.period.reshape(nz, nx), cmap=cmap, norm=norm, aspect="auto")
    axes[0].set_title("First-stage extraction periods (shared across 20 realizations)")
    axes[0].set_xlabel("x block index")
    axes[0].set_ylabel("bench (0 = top)")
    cb = fig.colorbar(im, ax=axes[0], ticks=range(T), fraction=0.046, pad=0.04)
    cb.set_label("period")

    x = np.arange(T)
    cf = res.period_cash_flow_by_scenario / 1e3
    axes[1].fill_between(
        x,
        np.percentile(cf, 10, axis=1),
        np.percentile(cf, 90, axis=1),
        color="#56b4e9",
        alpha=0.35,
        label="P10 to P90",
    )
    axes[1].plot(x, cf.mean(axis=1), color="#0072b2", marker="o", lw=2, label="expected cash flow")
    axes[1].plot(
        x, res.period_cvar / 1e3, color="#d55e00", marker="s", lw=1.8, ls="--", label="period CVaR (20%)"
    )
    axes[1].axhline(0.0, color="#8c8c8c", lw=0.9)
    axes[1].set_xticks(x, [f"Y{t + 1}" for t in range(T)])
    axes[1].set_ylabel("cash flow (k$)")
    axes[1].set_title("Expected cash flow vs lower-tail period CVaR")
    axes[1].legend(fontsize=8)
    fig.savefig(HERE / "stochastic_pit_and_cvar.png", dpi=150, bbox_inches="tight")

    fig2, axes2 = plt.subplots(1, 2, figsize=(10.5, 3.7), constrained_layout=True)
    c_mean = np.asarray(report["low_grade_closing_tonnes"]) / 1e3
    c_p10 = np.asarray(report["low_grade_closing_tonnes_p10"]) / 1e3
    c_p90 = np.asarray(report["low_grade_closing_tonnes_p90"]) / 1e3
    axes2[0].fill_between(x, c_p10, c_p90, color="#e69f00", alpha=0.3, label="P10 to P90")
    axes2[0].plot(x, c_mean, color="#d55e00", marker="o", lw=2, label="mean closing inventory")
    axes2[0].set_xticks(x, [f"Y{t + 1}" for t in range(T)])
    axes2[0].set_ylabel("stockpile inventory (kt)")
    axes2[0].set_title("Stochastic stockpile inventory spread (10 realizations)")
    axes2[0].legend(fontsize=8)

    h_before = before.row_quantity("fleet")[:, 0]
    h_after = sm.row_quantity("fleet")[:, 0]
    w = 0.35
    axes2[1].bar(x - w / 2, h_before, width=w, color="#bdbdbd", label="without fleet smoothing")
    axes2[1].bar(x + w / 2, h_after, width=w, color="#0072b2", label="with fleet smoothing")
    axes2[1].set_xticks(x, [f"Y{t + 1}" for t in range(T)])
    axes2[1].set_ylabel("truck hours")
    axes2[1].set_title("Yearly fleet demand with and without smooth row")
    axes2[1].legend(fontsize=8)
    fig2.savefig(HERE / "stockpile_and_fleet.png", dpi=150, bbox_inches="tight")
    plt.close("all")
except ImportError:
    pass
