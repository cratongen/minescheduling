"""Tests for minescheduling.datasets realistic deposit bundles and MineLib loader."""

from __future__ import annotations

import gzip
from pathlib import Path

import minescheduling as ms
import numpy as np
import pytest


def test_porphyry_cu_au_schedules_cleanly():
    p = ms.datasets.porphyry_cu_au(seed=2026, scale="compact", n_periods=6)
    p2 = ms.datasets.porphyry_cu_au(seed=2026, scale="compact", n_periods=6)
    np.testing.assert_array_equal(p["model"]["columns"]["cu"], p2["model"]["columns"]["cu"])

    res = ms.schedule_openpit_dbs(
        p["arcs"],
        p["horizon"],
        p["destinations"],
        p["capacities"],
        block_model=p["model"],
        exact_threshold_block_periods=0,
        seed=2026,
    )
    assert res.verify_balance() <= 1e-9
    assert res.npv > 200e6
    assert (res.period >= 0).sum() > 200


def test_orogenic_au_vein_schedule_solves_strategic_and_activity():
    v = ms.datasets.orogenic_au_vein_schedule(seed=2026, n_levels=4)
    st = v["strategic"]
    strat = ms.schedule_underground_strategic(
        st["horizon"],
        st["levels"],
        st["destinations"],
        st["capacities"],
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
    assert strat.npv > 100e6

    act = v["activity"]
    ug = ms.schedule_underground_activities(
        act["horizon"], act["rates"], act["capacities"], seed=42, **act["dev"], **act["stopes"]
    )
    assert ug.verify() <= 1e-9
    assert ug.npv > 50e6


def test_deep_porphyry_transition_bundle():
    tr = ms.datasets.deep_porphyry_transition(seed=2026, n_realisations=8)
    T = 10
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
                "op_mining", "total_tonnes", upper=[tr["op_cap_tpy"]] * T, surplus_penalty=1e4
            )
        ],
        ug_target_rows=[
            ms.TargetDeviationRow(
                "ug_mining", "total_tonnes", upper=[tr["ug_cap_tpy"]] * T, surplus_penalty=1e4
            ),
            ms.TargetDeviationRow(
                "ug_mill", "ore_tonnes:mill", lower=[tr["ug_mill_target_tpy"]] * T, shortfall_penalty=5.0
            ),
        ],
        block_cost=tr["block_cost"],
        stope_cost=tr["stope_cost"],
        stope_precedence_arcs=tr["stope_precedence_arcs"],
        stope_arc_lag_periods=tr["stope_arc_lag_periods"],
        seed=7,
    )
    assert study.verify() <= 1e-9
    assert study.num_candidates == 4


def test_load_minelib_roundtrip(tmp_path: Path):
    b_path = tmp_path / "mini.blocks"
    p_path = tmp_path / "mini.prec.gz"
    u_path = tmp_path / "mini.upit"
    b_path.write_text("0 0 0 0 2700\n1 1 0 0 2700\n2 0 0 1 2700\n", encoding="utf-8")
    with gzip.open(p_path, "wt", encoding="utf-8") as fh:
        fh.write("0 0\n1 0\n2 2 0 1\n")
    u_path.write_text("NAME: mini\nOBJECTIVE_FUNCTION:\n0 -4.0\n1 -4.0\n2 20.0\nEOF\n", encoding="utf-8")
    data = ms.datasets.load_minelib(b_path, p_path, upit_path=u_path)
    assert data["meta"]["name"] == "mini"
    assert data["arcs"].shape == (2, 2)
    assert data["values"].tolist() == [-4.0, -4.0, 20.0]


def test_datasets_reject_invalid_arguments():
    with pytest.raises(ms.InvalidInput):
        ms.datasets.porphyry_cu_au(scale="bogus")
    with pytest.raises(ms.InvalidInput):
        ms.datasets.orogenic_au_vein_schedule(n_levels=10)
