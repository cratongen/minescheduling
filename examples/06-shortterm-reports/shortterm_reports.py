"""Disaggregate two years of the 3D Cordillera porphyry into 24 monthly operational buckets.

Run with ``mise run examples``. The asserts are the invariants every schedule must meet.
"""

from pathlib import Path

import minescheduling as ms
import numpy as np

HERE = Path(__file__).parent

p = ms.datasets.porphyry_cu_au(seed=2026, scale="stochastic", n_periods=2)
model = p["model"]
arcs = p["arcs"]
destinations = p["destinations"]

dbs = ms.schedule_openpit_dbs(
    arcs,
    ms.Horizon([1.0, 1.0], discount_rate=0.08),
    destinations,
    [ms.CapacityLimit("mining", "total_tonnes", upper=[18.0e6, 18.0e6])],
    block_model=model,
    exact_threshold_block_periods=0,
    seed=2026,
)
print(dbs)

# The mined panels become short-term scheduling polygons passed as protocol kind "table".
keep = np.flatnonzero(dbs.period >= 0)
index = -np.ones(dbs.num_blocks, dtype=np.int64)
index[keep] = np.arange(len(keep))
unit_arcs = np.array(
    [(index[a], index[b]) for a, b in arcs if index[a] >= 0 and index[b] >= 0], dtype=np.int64
)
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


# 24 monthly buckets of 730 hours; primary crusher drops to 25% availability in Month 4 (reline).
hours = [730.0] * 24
crusher = [1.0] * 24
crusher[3] = 0.25
calendar = ms.AvailabilityCalendar(
    [f"Y{1 + b // 12}-M{1 + b % 12:02d}" for b in range(24)],
    hours,
    [b // 12 for b in range(24)],
    resource_availability={"crusher": crusher},
    discount_rate_annual=0.08,
)
tonnes = dbs.tonnes[keep]
rock = max(tonnes[year == t].sum() for t in (0, 1))
limits = [
    ms.EquipmentRateLimit("shovel", "total_tonnes", 1.35 * rock / 12 / 730.0),
    ms.EquipmentRateLimit("crusher", "destination_tonnes:mill", 0.85 * rock / 12 / 730.0),
]
targets = [ms.ParentPeriodTarget(t, year == t) for t in (0, 1)]
res = ms.schedule_shortterm(
    unit_arcs, calendar, destinations, limits, polygons_table=Polygons(), parent_targets=targets
)
print(res)
assert res.verify() <= 1e-9

report = res.period_table()
print(
    report.to_pandas()[["period", "mined_tonnes", "mill_tonnes", "mill_cu_grade", "cumulative_npv"]].head(8)
)

# Exact annual reconciliation across every 12-month parent year.
ext = res.extraction_fractions
for y in (0, 1):
    months = np.arange(y * 12, (y + 1) * 12)
    np.testing.assert_allclose(ext[year == y][:, months].sum(axis=1), 1.0, atol=1e-7)
    np.testing.assert_allclose(report["mined_tonnes"][months].sum(), tonnes[year == y].sum(), rtol=1e-7)

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from minescheduling import plot

    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight", "font.size": 9})

    fig, ax = plt.subplots(figsize=(9.2, 3.6), constrained_layout=True)
    plot.plot_period_tonnage_grade(report, grade_attribute="cu", ax=ax)
    ax.set_title("Cordillera 24-month short-term tonnage and mill Cu grade (Y1-M04 reline)")
    fig.savefig(HERE / "tonnage_grade.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.6, 3.4), constrained_layout=True)
    plot.plot_cumulative_npv(report, ax=ax)
    ax.set_title("Short-term cumulative discounted cash flow")
    fig.savefig(HERE / "cumulative_npv.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.2, 4.0), constrained_layout=True)
    act = ms.datasets.orogenic_au_vein_schedule(seed=2026)["activity"]
    ug = ms.schedule_underground_activities(
        act["horizon"], act["rates"], act["capacities"], seed=42, **act["dev"], **act["stopes"]
    )
    plot.plot_underground_gantt(ug, ax=ax)
    ax.set_title("Companion 24-month underground Gantt")
    fig.savefig(HERE / "gantt.png")
    plt.close(fig)
except ImportError:
    pass
