"""Split a two-year block schedule into monthly buckets, then report and plot it.

Run with ``mise run examples``. The asserts are the invariants every schedule must meet.
"""

from pathlib import Path

import minescheduling as ms
import numpy as np

HERE = Path(__file__).parent

# A two-year direct block schedule of a seeded section, 8 blocks a year at most.
model = ms.datasets.synthetic_section(8, 4, seed=3)
arcs = ms.datasets.cone_arcs(model["count"])
destinations = [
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
block_t = 10.0 * 10.0 * 10.0 * 2.7
dbs = ms.schedule_openpit_dbs(
    arcs,
    ms.Horizon([1.0, 1.0], discount_rate=0.1),
    destinations,
    [ms.CapacityLimit("mining", "total_tonnes", upper=[8 * block_t] * 2)],
    block_model=model,
)
print(dbs)

# The mined blocks become short-term units, passed as a protocol kind "table" object.
keep = np.flatnonzero(dbs.period >= 0)
index = -np.ones(dbs.num_blocks, dtype=np.int64)
index[keep] = np.arange(len(keep))
unit_arcs = np.array([(index[p], index[q]) for p, q in arcs if index[p] >= 0], dtype=np.int64)
year = dbs.period[keep]


class Polygons:
    def __minetypes__(self):
        return {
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


# 24 months of 730 hours; the crusher works 20% of month 4 (maintenance).
hours = [730.0] * 24
crusher = [1.0] * 24
crusher[3] = 0.2
calendar = ms.AvailabilityCalendar(
    [f"Y{1 + b // 12}-M{1 + b % 12:02d}" for b in range(24)],
    hours,
    [b // 12 for b in range(24)],
    resource_availability={"crusher": crusher},
    discount_rate_annual=0.1,
)
tonnes = dbs.tonnes[keep]
rock = max(tonnes[year == t].sum() for t in (0, 1))
limits = [
    ms.EquipmentRateLimit("shovel", "total_tonnes", 1.3 * rock / 12 / 730.0),
    ms.EquipmentRateLimit("crusher", "destination_tonnes:mill", 0.75 * rock / 12 / 730.0),
]
# Strict reconciliation: every block of year t is mined inside the months of year t.
targets = [ms.ParentPeriodTarget(t, year == t) for t in (0, 1)]
res = ms.schedule_shortterm(
    unit_arcs, calendar, destinations, limits, polygons_table=Polygons(), parent_targets=targets
)
print(res)
assert res.verify() <= 1e-9

report = res.period_table()
print(report.to_pandas()[["period", "mined_tonnes", "mill_tonnes", "mill_cu_grade", "cumulative_npv"]])

# Reconciliation: each year's months mine exactly the year's tonnes and metal.
ext = res.extraction_fractions
cu = res.attribute("cu")
for t in (0, 1):
    months = slice(12 * t, 12 * t + 12)
    assert abs(report["mined_tonnes"][months].sum() - tonnes[year == t].sum()) <= 1e-9 * tonnes.sum()
    metal = (tonnes[:, None] * cu[:, None] * ext)[:, months].sum()
    assert abs(metal - (tonnes * cu)[year == t].sum()) <= 1e-9 * (tonnes * cu).sum()
# Capacity: month 4 feeds the mill no more than the crusher allows.
cap = limits[1].capacity(calendar)
assert res.destination_tonnes[0, 3] <= cap[3] * (1 + 1e-6)
# Precedence: a unit never has more mined than its predecessor at the end of any month.
y = np.cumsum(ext, axis=1)
assert all(np.all(y[p] <= y[q] + 1e-6) for p, q in unit_arcs)
# The discounted cash flow of the report is the LP objective, which is also its bound.
assert abs(report["discounted_cash_flow"].sum() - res.objective) <= 1e-9 * abs(res.objective)
assert res.gap_abs <= 1e-9 * abs(res.objective)

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from minescheduling import plot

    fig, ax = plot.plot_period_tonnage_grade(report)
    fig.set_size_inches(9, 4)
    ax.tick_params(axis="x", labelrotation=90)
    fig.savefig(HERE / "tonnage_grade.png", dpi=100, bbox_inches="tight")
    fig2, ax2 = plot.plot_cumulative_npv(report)
    fig2.set_size_inches(9, 4)
    ax2.tick_params(axis="x", labelrotation=90)
    fig2.savefig(HERE / "cumulative_npv.png", dpi=100, bbox_inches="tight")
    fig3, ax3 = plot.plot_underground_gantt(res)
    fig3.set_size_inches(9, 5)
    fig3.savefig(HERE / "gantt.png", dpi=100, bbox_inches="tight")
    plt.close("all")
except ImportError:
    print("matplotlib not installed; plots skipped")
