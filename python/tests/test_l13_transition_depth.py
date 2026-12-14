"""L13: open-pit to underground transition depth over nested shells.

The oracle is the exact enumeration of mining-kb
`literature/kb/scheduling-extensions/py/test_op_ug_transition.py` (AASMP ch. 37 has no case study
and ch. 19 prints no formulation). Its toy has six pit blocks in three nested shells and six
one-block stopes A to F; the totals below are what that check prints.
"""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys

import minescheduling as ms
import numpy as np
import pytest

# (open pit, underground, net) per shell, from the KB check's exact enumeration.
KB = [
    (262.1818181818182, 624.4554480585149, 626.637266240333),
    (391.5454545454545, 454.76391934194, 706.3093738873945),
    (323.9534184823441, 145.41800657724906, 379.37142505959315),
]
GRADES = np.array(
    [
        [2.2, 2.0, 2.4],
        [2.0, 2.1, 1.9],
        [2.6, 2.5, 2.7],
        [0.2, 0.2, 0.2],
        [0.1, 0.1, 0.1],
        [0.1, 0.1, 0.1],
        [3.0, 2.8, 3.2],  # stope A
        [2.9, 3.1, 2.7],  # B
        [3.1, 3.0, 2.9],  # C
        [2.8, 2.9, 3.0],  # D
        [2.9, 3.1, 2.8],  # E
        [3.2, 3.0, 3.1],  # F
    ]
)
SHELL = np.array([0, 0, 1, 1, 2, 2, -1, -1, -1, -1, -1, -1])
STOPE = np.array([-1] * 6 + [0, 1, 2, 3, 4, 5])
BLOCK_ARCS = np.array([[1, 0], [2, 1], [3, 0], [4, 2], [4, 3], [5, 3]])
# B after A and C, D after B and C: no two adjacent stopes in one period (eq. 12), and the two
# neighbours of C in different periods (the backfill exposure cap of the KB check).
STOPE_ARCS = np.array([[1, 0], [1, 2], [3, 1], [3, 2], [4, 2], [4, 5]])
# Stope adjacency of each candidate's layout in the KB check.
ADJACENT = [[(0, 1), (1, 2), (2, 3)], [(2, 4), (4, 5)], []]


def _pillars() -> np.ndarray:
    pillars = np.zeros((3, 12), dtype=bool)
    pillars[1, [6, 7]] = True  # A and B under shell 1
    pillars[2, [6, 7, 8, 10]] = True  # A, B, C, and E under shell 2
    return pillars


def _rows(prefix: str, grade: float, cap: float) -> list[ms.TargetDeviationRow]:
    return [
        ms.TargetDeviationRow(
            f"{prefix}_ore",
            "ore_tonnes:mill",
            lower=[1.5] * 4,
            upper=[1.5] * 4,
            shortfall_penalty=10.0,
            surplus_penalty=10.0,
        ),
        ms.TargetDeviationRow(
            f"{prefix}_grade",
            "grade:mill:au",
            lower=[grade] * 4,
            upper=[grade] * 4,
            shortfall_penalty=5.0,
            surplus_penalty=5.0,
        ),
        ms.TargetDeviationRow(f"{prefix}_capacity", "total_tonnes", upper=[cap] * 4, surplus_penalty=1e6),
    ]


def _stope_cost() -> float:
    r = 1.1
    return 10.0 + 5.0 / r**0.5 + 12.0 / r**0.75 + 8.0 / r**1.25


def run_toy(**kw: object) -> ms.TransitionStudyResult:
    layouts = np.ones((3, 6), dtype=bool)
    layouts[0, [4, 5]] = False  # shell 0 has the four-stope layout A to D
    mill = ms.DestinationRule(
        "mill", "mill", metal_attribute="au", recovery=0.9, net_price=100.0, processing_cost_per_t=25.0
    )
    waste = ms.DestinationRule("waste", "waste")
    return ms.optimize_transition_depth(
        np.ones(12),
        {"au": GRADES},
        BLOCK_ARCS,
        SHELL,
        _pillars(),
        [260.0, 140.0, 90.0],
        [1, 2, 3],
        STOPE,
        ms.Horizon([1.0] * 4, discount_rate=0.1, geological_risk_rate=0.0),
        [mill, waste],
        _rows("op", 2.2, 2.5),
        _rows("ug", 3.0, 2.0),
        block_cost=[15.0, 18.0, 22.0, 22.0, 35.0, 35.0] + [0.0] * 6,
        stope_cost=[_stope_cost()] * 6,
        stope_precedence_arcs=STOPE_ARCS,
        stope_arc_lag_periods=[0] * 6,
        stope_layouts=layouts,
        **kw,
    )


@pytest.fixture(scope="module")
def toy() -> ms.TransitionStudyResult:
    return run_toy()


def test_toy_matches_the_kb_check(toy: ms.TransitionStudyResult) -> None:
    op, ug, net = (np.array(x) for x in zip(*KB, strict=True))
    np.testing.assert_allclose(toy.op_value, op, rtol=0, atol=1e-6)
    np.testing.assert_allclose(toy.ug_value, ug, rtol=0, atol=1e-6)
    np.testing.assert_allclose(toy.expected_npv, net, rtol=0, atol=1e-6)
    assert toy.best_candidate == 1
    for z in range(3):
        assert toy.op_schedule(z).method == "exact"
        assert toy.ug_schedule(z).method == "exact"


def test_stope_bookkeeping_and_the_kb_stope_constraints(toy: ms.TransitionStudyResult) -> None:
    assert toy.stope_status.tolist() == [[0, 0, 0, 0, -1, -1], [1, 1, 0, 2, 0, 0], [1, 1, 1, 2, 1, 0]]
    for z, pairs in enumerate(ADJACENT):
        ug = toy.ug_schedule(z)
        stopes = toy.ug_units(z).tolist()
        period = dict(zip(stopes, ug.period.tolist(), strict=True))
        assert all(p >= toy.transition_periods[z] for p in period.values())
        for a, b in pairs:
            assert period[a] != period[b], (z, a, b)
        # Exposure cap: after a stope is mined, at most one neighbour is mined in any later period.
        for j in stopes:
            nbrs = [b if a == j else a for a, b in pairs if j in (a, b)]
            for t in range(period[j] + 1, 4):
                assert sum(period[h] == t for h in nbrs) <= 1


def test_mass_and_metal_balance_close(toy: ms.TransitionStudyResult) -> None:
    assert toy.verify() <= 1e-9
    bal = toy.balance
    pillars = _pillars()
    status = toy.stope_status
    for z in range(3):
        pit = (SHELL >= 0) & (SHELL <= z)
        pillar = pillars[z]
        scheduled = (STOPE >= 0) & (status[z][np.maximum(STOPE, 0)] == 0)
        assert not (pit & pillar).any() and not (pit & scheduled).any() and not (pillar & scheduled).any()
        other = ~(pit | pillar | scheduled)
        for name, mask in (("pit", pit), ("pillar", pillar), ("stope", scheduled), ("other", other)):
            np.testing.assert_allclose(bal[f"{name}_tonnes"][z], mask.sum())
            np.testing.assert_allclose(bal[f"{name}_metal"][z, 0], GRADES[mask].sum(axis=0))
        parts = sum(bal[f"{name}_tonnes"][z] for name in ("pit", "pillar", "stope", "other"))
        np.testing.assert_allclose(parts, bal["total_tonnes"][z])
        np.testing.assert_allclose(bal["op_mined_tonnes"][z], bal["pit_tonnes"][z])
        np.testing.assert_allclose(bal["op_mined_metal"][z], bal["pit_metal"][z])
        assert (bal["ug_mined_tonnes"][z] <= bal["stope_tonnes"][z] + 1e-12).all()
        assert (toy.op_schedule(z).period >= 0).all()


def test_npv_distribution(toy: ms.TransitionStudyResult) -> None:
    npv = toy.npv_by_scenario
    assert npv.shape == (3, 3)
    np.testing.assert_allclose(npv @ toy.scenario_probabilities, toy.expected_npv, rtol=1e-12)
    table = toy.table()
    assert table.__minetypes__()["kind"] == "table"
    np.testing.assert_allclose(table["npv_min"], npv.min(axis=1))
    assert (table["npv_p10"] <= table["npv_p90"]).all()
    assert table["scheduled_stopes"].tolist() == [4, 3, 1]


def test_round_trips(toy: ms.TransitionStudyResult) -> None:
    back = ms.TransitionStudyResult.from_json(toy.to_json())
    assert back == toy
    assert pickle.loads(pickle.dumps(toy)) == toy
    assert back.verify() <= 1e-9


def test_forced_open_pit_on_the_decomposition_path(toy: ms.TransitionStudyResult) -> None:
    heur = run_toy(exact_threshold_unit_periods=0)
    assert heur.verify() <= 1e-9
    for z in range(3):
        op = heur.op_schedule(z)
        assert op.method == "heuristic"
        assert (op.period >= 0).all()
        assert op.lp_upper_bound + 1e-6 >= toy.op_value[z] >= op.objective - 1e-6


def test_same_seed_same_study(toy: ms.TransitionStudyResult) -> None:
    assert run_toy() == toy


def test_shells_from_a_nested_shells_object() -> None:
    class Shells:
        shell_of_block = SHELL.astype(np.int32)

    study = ms.optimize_transition_depth(
        np.ones(12),
        {"au": GRADES},
        BLOCK_ARCS,
        Shells(),
        _pillars(),
        [260.0, 140.0, 90.0],
        [1, 2, 3],
        STOPE,
        ms.Horizon([1.0] * 4, discount_rate=0.1),
        [_mill()],
        [],
        [],
    )
    assert study.num_candidates == 3


def _mill() -> ms.DestinationRule:
    return ms.DestinationRule("mill", "mill", metal_attribute="au", recovery=0.9, net_price=100.0)


def _fingerprint(threads: str) -> str:
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import test_l13_transition_depth as t; "
        "print(t.run_toy(exact_threshold_unit_periods=0).to_json())"
    )
    run = subprocess.run(
        [sys.executable, "-c", code, os.path.dirname(__file__)],
        env=dict(os.environ, RAYON_NUM_THREADS=threads),
        capture_output=True,
        text=True,
        check=True,
    )
    return run.stdout.strip().splitlines()[-1]


def test_result_does_not_depend_on_thread_count() -> None:
    one, four = _fingerprint("1"), _fingerprint("4")
    assert json.loads(one) == json.loads(four)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"crown_pillars": np.ones((3, 12), dtype=bool)}, "both the pit and the crown pillar"),
        ({"precedence_arcs": [[0, 2]]}, "not closed"),
        ({"transition_periods": [1, 2, 4]}, "1 <= u < 4"),
        ({"stope_of_block": np.array([-1] * 6 + [0, 1, 2, 3, 4, 6])}, "stope 5 has no block"),
        ({"crown_pillars": np.zeros((2, 12), dtype=bool)}, "crown_pillars must be a boolean array"),
    ],
)
def test_rejects_bad_inputs(change: dict[str, object], message: str) -> None:
    args: dict[str, object] = {
        "tonnes": np.ones(12),
        "realizations": {"au": GRADES},
        "precedence_arcs": BLOCK_ARCS,
        "shells": SHELL,
        "crown_pillars": _pillars(),
        "transition_capital": [0.0, 0.0, 0.0],
        "transition_periods": [1, 2, 3],
        "stope_of_block": STOPE,
        "horizon": ms.Horizon([1.0] * 4, discount_rate=0.1),
        "destinations": [_mill()],
        "op_target_rows": [],
        "ug_target_rows": [],
    }
    args.update(change)
    with pytest.raises(ms.InvalidInput, match=message):
        ms.optimize_transition_depth(**args)


def test_docstring_example_runs() -> None:
    import doctest

    from minescheduling import _transition

    failures, _ = doctest.testmod(_transition)
    assert failures == 0


def test_rejects_smooth_rows() -> None:
    smooth = ms.TargetDeviationRow("s", "total_tonnes", smooth=True, surplus_penalty=1.0)
    with pytest.raises(ms.InvalidInput, match="smooth"):
        ms.optimize_transition_depth(
            np.ones(12),
            {"au": GRADES},
            BLOCK_ARCS,
            SHELL,
            _pillars(),
            [0.0] * 3,
            [1, 2, 3],
            STOPE,
            ms.Horizon([1.0] * 4, discount_rate=0.1),
            [_mill()],
            [smooth],
            [],
        )
