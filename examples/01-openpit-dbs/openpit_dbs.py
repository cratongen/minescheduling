"""Schedule a seeded open-pit section, cut it into phases, and schedule the phase benches.

Run with ``mise run examples``. The asserts are the invariants every schedule must meet.
"""

import minescheduling as ms
import numpy as np

T = 5
model = ms.datasets.synthetic_section(14, 5, seed=1040)
arcs = ms.datasets.cone_arcs(model["count"])  # each block needs the 3 blocks above it
horizon = ms.Horizon([1.0] * T, discount_rate=0.10)
destinations = [
    ms.DestinationRule(
        "mill",
        "mill",
        metal_attribute="cu",
        recovery=0.88,
        net_price=40.0,  # $ per % grade per tonne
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
    arcs, horizon, destinations, capacities, block_model=model, exact_threshold_block_periods=0, seed=1040
)
print(res)
print(f"LP upper bound {res.lp_upper_bound:,.0f}, schedule NPV {res.npv:,.0f}, gap {100 * res.gap_rel:.1f}%")

# Precedence: a mined block's predecessors are mined in the same or an earlier period.
period = res.period
i, j = arcs[:, 0], arcs[:, 1]
mined = period[i] >= 0
assert np.all(period[j][mined] >= 0) and np.all(period[j][mined] <= period[i][mined])

# Capacities, and mass balance between mined tonnes and destination tonnes.
table = res.period_table()
assert np.all(table["mined_tonnes"] <= 30000.0 * (1 + 1e-9))
assert np.all(table["mill_tonnes"] <= 18000.0 * (1 + 1e-9))
np.testing.assert_allclose(table["mill_tonnes"] + table["waste_tonnes"], table["mined_tonnes"], rtol=1e-12)
assert res.verify_balance() <= 1e-9
assert res.npv <= res.lp_upper_bound + 1e-7
for name in table.column_names:
    values = table[name]
    shown = values if values.dtype.kind == "U" else np.round(values, 1)
    print(f"{name:>22}: {shown}")

# Expected extraction time never decreases down a precedence arc.
tbar = res.expected_extraction_time
assert np.all(tbar[i] >= tbar[j] - 1e-12)

design = ms.generate_schedule_phases(
    res, arcs, block_model=model, min_mining_width_m=20.0, min_pushback_width_m=20.0
)
print(design, "phase tonnes", np.round(design.phase_tonnes))
phase = design.phase_id
for k in range(design.num_phases):
    inside = (phase >= 0) & (phase <= k)
    assert np.all(~inside[i] | inside[j]), f"phase {k} is not precedence-closed"

# Phase-bench NPV of the clustered phases before the width rule, at K and at K - 1, K + 1.
# Each is a feasible block schedule under the DBS capacities, so none beats the LP bound.
print(
    "V_SD undesigned",
    round(design.v_sd_undesigned),
    "at K - 1, K + 1",
    np.round(design.v_sd_undesigned_k_pm1),
)
for v in (design.v_sd_undesigned, *design.v_sd_undesigned_k_pm1):
    assert np.isnan(v) or v <= design.v_lp + 1e-6 * max(1.0, abs(design.v_lp))

# Every connected component of a phase increment can become its own sub-phase.
split = ms.generate_schedule_phases(
    res, arcs, block_model=model, min_mining_width_m=20.0, min_pushback_width_m=20.0, split_components=True
)
print("component tonnes per phase", [np.round(c) for c in split.component_tonnes])
for k in range(split.num_phases):
    inside = (split.phase_id >= 0) & (split.phase_id <= k)
    assert np.all(~inside[i] | inside[j]), f"sub-phase {k} is not precedence-closed"

panels = ms.schedule_phase_benches(
    phase,
    arcs,
    horizon,
    destinations,
    [ms.CapacityLimit("mining", "total_tonnes", upper=[1e6] * T)],
    block_model=model,
)
assert np.all(panels.period[phase == -1] == -1)
assert panels.verify_balance() <= 1e-9
print(panels)

# The exact width rule: one MIP per bench keeps or defers each block at least cost, where a
# block costs its tonnes times the distance of its t_bar from the phase mean it joins.
exact = ms.generate_schedule_phases(
    res, arcs, block_model=model, min_mining_width_m=20.0, min_pushback_width_m=20.0, exact_width_mip=True
)
print(exact, "emptied", exact.empty_phases, "proven optimal", exact.width_mip_optimal)
print("width loss value", round(design.width_loss_value), "exact", round(exact.width_loss_value))
for k in range(exact.num_phases):
    inside = (exact.phase_id >= 0) & (exact.phase_id <= k)
    assert np.all(~inside[i] | inside[j]), f"exact phase {k} is not precedence-closed"

# Designed phases against nested shells. A seeded fraction per block stands in for a pit
# design from mineplanning, and the cumulative periods of the block schedule stand in for its
# nested shells. Each panel NPV stays below the LP bound on its own designed block set.
fraction = np.random.default_rng(1059).uniform(0.7, 1.0, size=res.num_blocks)
bench = ms.benchmark_designed_phases(res, arcs, phase, res.period.astype(np.int32), design_fraction=fraction)
print(bench)
print(f"V_NS {bench.v_ns:,.0f} under V_LP on the shells {bench.v_lp_design_ns:,.0f}")
assert bench.v_sd <= bench.v_lp_design + 1e-6 * abs(bench.v_lp_design)
assert bench.v_ns <= bench.v_lp_design_ns + 1e-6 * abs(bench.v_lp_design_ns)
blocks = bench.design_blocks
np.testing.assert_allclose(bench.design_schedule.tonnes, fraction[blocks] * res.tonnes[blocks], rtol=1e-12)
assert bench.design_schedule.verify_balance() <= 1e-9

out = res.to_block_model(model)
assert "period" not in model["columns"] and out["columns"]["period"].shape == (5, 1, 14)
