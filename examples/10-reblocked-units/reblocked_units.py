"""Schedule 10 m units that keep the detail of their 2 m SMUs, on grades and on realizations.

Run with ``mise run examples``. The asserts are the invariants every schedule must meet.
"""

from pathlib import Path

import minescheduling as ms
import numpy as np

HERE = Path(__file__).parent

T, S = 4, 12
NX, NY, NZ, SMU = 30, 20, 15, 2.0
rng = np.random.default_rng(2026)

# A seeded model of 2 m SMUs: a copper zone that dips east, with short-range noise, and air
# above a surface that falls to the north.
z, y, x = np.meshgrid(np.arange(NZ), np.arange(NY), np.arange(NX), indexing="ij")
zone = np.exp(-(((z - (11.0 - 0.3 * x)) / 2.5) ** 2) - ((y - 9.5) / 6.0) ** 2)
cu = 1.1 * zone * rng.lognormal(0.0, 0.6, size=zone.shape)
density = np.full(zone.shape, 2.7)
density[z > 13.5 - 0.1 * y] = 0.0
model = {
    "origin": (0.0, 0.0, 0.0),
    "size": (SMU, SMU, SMU),
    "count": (NX, NY, NZ),
    "columns": {"density": density, "cu": cu},
}
# The selected pit: a cone on the SMU lattice. A pit optimizer gives this mask in practice.
in_pit = np.hypot(x - 14.5, y - 9.5) <= 5.0 + 1.0 * z

RECOVERY, PRICE, PROCESSING, MINING = 0.88, 60.0, 14.0, 2.5
destinations = [
    ms.DestinationRule(
        "mill",
        "mill",
        metal_attribute="cu",
        recovery=RECOVERY,
        net_price=PRICE,
        processing_cost_per_t=PROCESSING,
        mining_cost_per_t=MINING,
    ),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=MINING),
]

# Each SMU goes to its own best destination, then 5 x 5 x 5 SMUs sum into one 10 m unit.
units = ms.reblock_smus(model, destinations, factor=(5, 5, 5), in_pit=in_pit)
assert units.verify_balance() <= 1e-9
members = np.bincount(units.smu_unit)
mill_t = units.destination_tonnes[:, 0]
print(units)
print(f"units cut by the pit shell or the surface: {(members < 125).sum()} of {units.num_units}")
print(f"units that send SMUs to both the mill and the dump: {((mill_t > 0) & (mill_t < units.tonnes)).sum()}")

# The same units routed whole, on their mean grade, lose the selectivity of the SMUs.
mean_cu = units.attribute("cu")
at_mill = units.tonnes * (mean_cu * RECOVERY * PRICE - PROCESSING - MINING)
whole = at_mill > -MINING * units.tonnes
whole_value = np.where(whole, at_mill, -MINING * units.tonnes).sum()
metal = units.destination_metal("cu")[:, 0]
print("                 mill kt   head cu %   value k$")
print(
    f"SMU detail    {mill_t.sum() / 1e3:10.1f}  {metal.sum() / mill_t.sum():10.3f}  {units.value.sum() / 1e3:9.0f}"
)
print(
    f"whole units   {units.tonnes[whole].sum() / 1e3:10.1f}  "
    f"{(units.tonnes * mean_cu)[whole].sum() / units.tonnes[whole].sum():10.3f}  {whole_value / 1e3:9.0f}"
)

# Unit precedence on the unit lattice: a unit needs the nine units above it (45 degrees on
# 10 m cubes). With mineplanning, build the arcs from the slope table on units.unit_model().
arcs = ms.datasets.cone_arcs(units.unit_count)
unit_arcs = units.unit_arcs(arcs)
horizon = ms.Horizon([1.0] * T, discount_rate=0.10)
mining, milling = 1.25 * units.tonnes.sum() / T, 1.25 * mill_t.sum() / T
capacities = [
    ms.CapacityLimit("mining", "total_tonnes", upper=[mining] * T),
    ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[milling] * T),
]
det = ms.schedule_reblocked_units(units, arcs, horizon, capacities)


def check_precedence(unit_period):
    i, j = unit_arcs[:, 0], unit_arcs[:, 1]
    mined = unit_period[i] >= 0
    assert np.all((unit_period[j][mined] >= 0) & (unit_period[j][mined] <= unit_period[i][mined]))


# The result has one row per SMU: the period of its unit and its own destination.
period = np.asarray(det.period)
unit_period = period[np.unique(units.smu_unit, return_index=True)[1]]
assert np.array_equal(period, units.to_smus(unit_period))
check_precedence(unit_period)
assert det.verify_balance() <= 1e-9 and det.npv <= det.lp_upper_bound * (1 + 1e-7)
table = det.period_table()
smu_t, ore = units.smu_tonnes, units.smu_destination == 0
print(f"deterministic: NPV {det.npv / 1e3:.0f} k$, LP bound {det.lp_upper_bound / 1e3:.0f} k$, {det.method}")
print("period  units   mined kt   mill kt   head cu %")
for t in range(T):
    assert np.isclose(table["mined_tonnes"][t], smu_t[period == t].sum(), rtol=1e-9)
    assert np.isclose(table["mill_tonnes"][t], smu_t[(period == t) & ore].sum(), rtol=1e-9)
    assert table["mill_tonnes"][t] <= milling * (1 + 1e-9)
    head = table["mill_cu_metal"][t] / table["mill_tonnes"][t]
    print(
        f"{t:6d}  {(unit_period == t).sum():5d}  {table['mined_tonnes'][t] / 1e3:9.1f}  "
        f"{table['mill_tonnes'][t] / 1e3:8.1f}  {head:10.3f}"
    )

# Realizations exist only for the SMUs near the copper zone. They arrive in chunks of 500
# SMUs; the other SMUs keep their grade in every realization.
smu_cu = cu.ravel()[units.smu_cell]
near = np.flatnonzero(smu_cu > 0.1)


def chunks():
    for start in range(0, near.size, 500):
        smu = near[start : start + 500]
        yield smu, {"cu": smu_cu[smu, None] * rng.lognormal(-0.08, 0.4, size=(smu.size, S))}


reals = ms.aggregate_smu_realizations(units, chunks())
assert reals.verify_balance() <= 1e-9
assert np.allclose(reals.tonnes.sum(axis=(0, 2)), smu_t.sum(), rtol=1e-9)
by_scenario = reals.tonnes[:, :, 0].sum(axis=0) / 1e3
print(f"realizations on {reals.realized_smus} of {units.num_smus} SMUs, {S} realizations")
print(f"mill kt by realization: {by_scenario.min():.1f} to {by_scenario.max():.1f}")

targets = [
    ms.TargetDeviationRow("mining", "total_tonnes", upper=[mining] * T, surplus_penalty=20.0),
    ms.TargetDeviationRow(
        "milling", "ore_tonnes:mill", lower=[0.6 * milling] * T, upper=[milling] * T, shortfall_penalty=15.0
    ),
]
sto = ms.schedule_reblocked_stochastic(units, reals, arcs, horizon, targets)
assert sto.verify() <= 1e-6
check_precedence(np.asarray(sto.period))
smu_period = units.to_smus(sto.period)
assert smu_period.shape == (units.num_smus,)
print(
    f"stochastic: objective {sto.objective / 1e3:.0f} k$, LP bound {sto.lp_upper_bound / 1e3:.0f} k$, {sto.method}"
)
print("period  units   mill kt: mean    min    max   short of target in")
for t in range(T):
    mill = sto.destination_tonnes[0, t] / 1e3
    short = int((sto.shortfall("milling")[t] > 0).sum())
    print(
        f"{t:6d}  {(np.asarray(sto.period) == t).sum():5d}  {mill.mean():13.1f}  {mill.min():5.1f}  "
        f"{mill.max():5.1f}   {short:2d} of {S}"
    )
print(
    f"units in another period than on the deterministic grades: {(np.asarray(sto.period) != unit_period).sum()}"
)

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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
    metrics = ["Mill feed\n(kt)", "Head Cu\n(0.1 %)", "Undiscounted\nvalue (100 k$)"]
    smu_vals = [mill_t.sum() / 1e3, 10.0 * metal.sum() / mill_t.sum(), units.value.sum() / 1e5]
    whole_vals = [
        units.tonnes[whole].sum() / 1e3,
        10.0 * (units.tonnes * mean_cu)[whole].sum() / units.tonnes[whole].sum(),
        whole_value / 1e5,
    ]
    xm = np.arange(len(metrics))
    w = 0.35
    axes[0].bar(xm - w / 2, smu_vals, width=w, color="#0072b2", label="SMU-detail reblocking")
    axes[0].bar(xm + w / 2, whole_vals, width=w, color="#bdbdbd", label="whole-unit routing")
    axes[0].set_xticks(xm, metrics)
    axes[0].set_title("Value of preserving 2 m SMU selectivity")
    axes[0].legend(fontsize=8)

    xp = np.arange(T)
    det_mill = np.asarray(table["mill_tonnes"]) / 1e3
    sto_mill = sto.destination_tonnes[0] / 1e3
    sto_mean = sto_mill.mean(axis=1)
    sto_min = sto_mill.min(axis=1)
    sto_max = sto_mill.max(axis=1)
    axes[1].axhspan(0.6 * milling / 1e3, milling / 1e3, color="#009e73", alpha=0.10, label="target band")
    axes[1].plot(xp, det_mill, color="#8c8c8c", ls="--", marker="s", lw=1.8, label="deterministic")
    axes[1].fill_between(xp, sto_min, sto_max, color="#0072b2", alpha=0.22, label="stochastic min-max")
    axes[1].plot(xp, sto_mean, color="#0072b2", marker="o", lw=2, label="stochastic mean")
    axes[1].set_xticks(xp, [f"Y{t + 1}" for t in range(T)])
    axes[1].set_ylabel("mill feed (kt)")
    axes[1].set_title("Deterministic vs stochastic mill feed by period")
    axes[1].legend(fontsize=8)
    fig.savefig(HERE / "reblocked_comparison.png", dpi=150, bbox_inches="tight")
    plt.close("all")
except ImportError:
    pass
