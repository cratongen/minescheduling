//! Adversarial invariant and bug-regression property tests for `minescheduling-core`.
//!
//! Deterministic SplitMix64 runner covering core mathematical invariants and concrete
//! counterexamples for verified bug fixes.

use std::collections::BTreeMap;

use mineplanning_solver::{LpModel, LpStatus, Sense};
use minescheduling_core::balance::{rel_err, verify_mass_and_metal_balance};
use minescheduling_core::bz::TimeExpandedGraph;
use minescheduling_core::cuts::tighten;
use minescheduling_core::problem::CAP_TOL;
use minescheduling_core::search::{cone_moves, local_search};
use minescheduling_core::toposort::{
    clean_fractions, cone_orders, expected_extraction_time, repair_upper, reverse_topological,
    threshold_round, toposort_round,
};
use minescheduling_core::{
    BzSettings, PrecedenceGraph, Problem, SchedulingError, SideRow, UNMINED, UnitSettings,
    schedule_units, solve_bz, topo_order,
};

#[derive(Clone, Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn range_f64(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }

    fn range_usize(&mut self, lo: usize, hi: usize) -> usize {
        assert!(lo < hi);
        lo + (self.next_u64() as usize) % (hi - lo)
    }

    fn chance(&mut self, p: f64) -> bool {
        self.unit() < p
    }
}

fn run_property<F>(name: &str, seed: u64, trials: usize, mut check: F)
where
    F: FnMut(&mut SplitMix64, usize),
{
    for trial in 0..trials {
        let trial_seed = seed.wrapping_add((trial as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            ^ 0xa076_1d64_78bd_642f;
        let mut rng = SplitMix64::new(trial_seed);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            check(&mut rng, trial);
        }));
        if let Err(payload) = result {
            let msg = payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied())
                .unwrap_or("<non-string panic>");
            panic!(
                "invariant {name:?} failed on trial {trial}/{trials} \
                 (base_seed={seed:#x}, trial_seed={trial_seed:#x}): {msg}"
            );
        }
    }
}

fn random_dag(
    rng: &mut SplitMix64,
    n: usize,
    edge_prob: f64,
) -> (PrecedenceGraph, Vec<(u32, u32)>) {
    let mut arcs = Vec::new();
    for i in 1..n {
        for j in 0..i {
            if rng.chance(edge_prob) {
                arcs.push((i as u32, j as u32));
            }
        }
    }
    let graph = PrecedenceGraph::from_arcs(n as u32, arcs.clone()).unwrap();
    (graph, arcs)
}

fn full_lp(p: &Problem) -> f64 {
    let (n, t) = (p.n(), p.t());
    let mut lp = LpModel::new(Sense::Maximize);
    for i in 0..n {
        for s in 0..t {
            let ub = if s >= p.earliest[i] { 1.0 } else { 0.0 };
            lp.add_col(p.cumulative_coefficient(i, s), 0.0, ub).unwrap();
        }
    }
    for i in 0..n {
        for s in 0..t {
            if s + 1 < t {
                lp.add_row(
                    f64::NEG_INFINITY,
                    0.0,
                    &[(i * t + s, 1.0), (i * t + s + 1, -1.0)],
                )
                .unwrap();
            }
            for (j, off) in p.lagged_predecessors(i) {
                let mut e = vec![(i * t + s, 1.0)];
                if s >= off {
                    e.push((j * t + s - off, -1.0));
                }
                lp.add_row(f64::NEG_INFINITY, 0.0, &e).unwrap();
            }
        }
    }
    for row in &p.rows {
        for s in 0..t {
            let mut e = Vec::new();
            for i in 0..n {
                e.push((i * t + s, row.q[i]));
                if s > 0 {
                    e.push((i * t + s - 1, -row.q[i]));
                }
            }
            let lower = if row.lower[s] > 0.0 {
                row.lower[s]
            } else {
                f64::NEG_INFINITY
            };
            lp.add_row(lower, row.upper[s], &e).unwrap();
        }
    }
    let sol = lp.solve().unwrap();
    assert_eq!(sol.status, LpStatus::Optimal);
    sol.objective
}

// ---------------------------------------------------------------------------
// 1. Problem::new input validation (non-finite discount, row.lower, row.upper)
// ---------------------------------------------------------------------------

#[test]
fn inv_problem_rejects_nonfinite_and_invalid_bounds() {
    let g = PrecedenceGraph::from_arcs(2, vec![(1, 0)]).unwrap();
    let valid_row = || SideRow {
        name: "cap".into(),
        q: vec![10.0, 10.0],
        upper: vec![20.0, 20.0],
        lower: vec![0.0, 0.0],
    };

    // Non-finite discount values must be rejected.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let err = Problem::new(
            g.clone(),
            vec![10.0, 20.0],
            vec![1.0, bad],
            vec![valid_row()],
            vec![0, 0],
            vec![0, 1],
        );
        assert!(err.is_err(), "discount {bad} should be rejected");
    }

    // Non-finite row.lower values must be rejected.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut row = valid_row();
        row.lower[1] = bad;
        let err = Problem::new(
            g.clone(),
            vec![10.0, 20.0],
            vec![1.0, 0.9],
            vec![row],
            vec![0, 0],
            vec![0, 1],
        );
        assert!(err.is_err(), "row.lower {bad} should be rejected");
    }

    // NaN, -inf, and negative row.upper values must be rejected.
    for bad in [f64::NAN, f64::NEG_INFINITY, -1e-12, -5.0] {
        let mut row = valid_row();
        row.upper[0] = bad;
        let err = Problem::new(
            g.clone(),
            vec![10.0, 20.0],
            vec![1.0, 0.9],
            vec![row],
            vec![0, 0],
            vec![0, 1],
        );
        assert!(err.is_err(), "row.upper {bad} should be rejected");
    }

    // Valid edge cases: +inf upper, 0.0 upper, -0.0 lower, negative discount, and lower > upper
    // (which produces InfeasibleSchedule during solving) must still construct cleanly.
    let mut row = valid_row();
    row.upper = vec![0.0, f64::INFINITY];
    row.lower = vec![-0.0, 5.0];
    assert!(
        Problem::new(
            g.clone(),
            vec![10.0, 20.0],
            vec![1.0, -0.5],
            vec![row],
            vec![0, 0],
            vec![0, 1],
        )
        .is_ok()
    );

    let mut inv_bounds = valid_row();
    inv_bounds.lower = vec![30.0, 0.0];
    inv_bounds.upper = vec![20.0, 20.0];
    let p_infeas = Problem::new(
        g,
        vec![10.0, 20.0],
        vec![1.0, 0.9],
        vec![inv_bounds],
        vec![0, 0],
        vec![0, 1],
    )
    .unwrap();
    let res = schedule_units(
        &p_infeas,
        &UnitSettings {
            exact_threshold: 0,
            ..UnitSettings::default()
        },
    );
    assert!(matches!(
        res,
        Err(SchedulingError::InfeasibleSchedule { .. })
    ));
}

// ---------------------------------------------------------------------------
// 2. cone_moves comparator: violation-reducing move never overwritten by
//    zero-violation move
// ---------------------------------------------------------------------------

#[test]
fn inv_cone_moves_never_overwrites_violation_reduction_with_zero_violation_move() {
    // Concrete counterexample:
    // 1 unit, 3 periods, discount = [0.5, 0.8, 1.0] (higher NPV in period 1 than 0).
    // Row has lower = [10.0, 0.0, 0.0], upper = [20.0, 20.0, 20.0].
    // Unit 0 starts in period 2 (value = 100, q = 10), so period 0 violates lower limit by 10.
    // Earlier options for unit 0 are `to = 0` then `to = 1`:
    //   - `to = 0`: reduces violation to 0 (violation_delta = -1.0), npv_delta = -50.0.
    //   - `to = 1`: does NOT reduce violation (violation_delta = 0.0), npv_delta = -20.0 > -50.0!
    // The buggy comparator `violation <= best.0.max(0.0) && npv > best.1` let `to = 1`
    // overwrite `to = 0`, leaving the schedule violated forever!
    let g = PrecedenceGraph::from_arcs(1, vec![]).unwrap();
    let row = SideRow {
        name: "min_feed".into(),
        q: vec![10.0],
        upper: vec![20.0, 20.0, 20.0],
        lower: vec![10.0, 0.0, 0.0],
    };
    let p = Problem::new(
        g,
        vec![100.0],
        vec![0.5, 0.8, 1.0],
        vec![row],
        vec![0],
        vec![0],
    )
    .unwrap();

    let mut period = vec![2];
    let mut usage = p.usage(&period);
    assert!(p.violation(&usage) > 0.0);

    cone_moves(&p, &mut period, &mut usage);
    assert_eq!(period, vec![0], "must pick the violation-reducing move");
    assert_eq!(p.violation(&usage), 0.0);
    assert!(p.precedence_feasible(&period));

    // Randomized adversarial property: on violated random instances with non-monotone discounts
    // and both lower & upper limits, `cone_moves` never increases violation, keeps precedence,
    // and whenever a single-unit violation-reducing move exists it strictly reduces violation.
    run_property(
        "cone_moves_violation_monotone",
        0xc0ae_0001,
        80,
        |rng, _| {
            let n = rng.range_usize(3, 12);
            let t = rng.range_usize(3, 6);
            let (graph, _) = random_dag(rng, n, 0.25);
            let value: Vec<f64> = (0..n).map(|_| rng.range_f64(-50.0, 150.0)).collect();
            let discount: Vec<f64> = (0..t).map(|_| rng.range_f64(0.3, 1.2)).collect();
            let q: Vec<f64> = (0..n).map(|_| rng.range_f64(5.0, 30.0)).collect();
            let avg: f64 = q.iter().sum::<f64>() / t as f64;
            let upper: Vec<f64> = (0..t).map(|_| avg * rng.range_f64(0.8, 1.5)).collect();
            let lower: Vec<f64> = (0..t)
                .map(|s| {
                    if rng.chance(0.5) {
                        upper[s] * rng.range_f64(0.3, 0.8)
                    } else {
                        0.0
                    }
                })
                .collect();
            let row = SideRow {
                name: "r".into(),
                q,
                upper,
                lower,
            };
            let p =
                Problem::new(graph, value, discount, vec![row], vec![0; n], vec![0; n]).unwrap();

            // Build a random precedence-feasible starting schedule.
            let mut period = vec![UNMINED; n];
            for &u in &p.order {
                let u = u as usize;
                let preds = p.graph.predecessors(u as u32);
                if preds.iter().all(|&j| period[j as usize] >= 0) && rng.chance(0.8) {
                    let lo = preds
                        .iter()
                        .map(|&j| period[j as usize] as usize)
                        .max()
                        .unwrap_or(0);
                    period[u] = rng.range_usize(lo, t) as i32;
                }
            }
            assert!(p.precedence_feasible(&period));
            let mut usage = p.usage(&period);
            let v_before = p.violation(&usage);

            // Check if any single independent unit move reduces violation.
            let mut single_reduces = false;
            if v_before > 1e-9 {
                'outer: for i in 0..n {
                    for to in 0..=t {
                        let target = if to < t { to as i32 } else { UNMINED };
                        if target == period[i] {
                            continue;
                        }
                        let mut cand = period.clone();
                        cand[i] = target;
                        if p.precedence_feasible(&cand) {
                            let v_cand = p.violation(&p.usage(&cand));
                            if v_cand < v_before - 1e-9 {
                                single_reduces = true;
                                break 'outer;
                            }
                        }
                    }
                }
            }

            cone_moves(&p, &mut period, &mut usage);
            assert!(p.precedence_feasible(&period));
            let recomputed = p.usage(&period);
            for (a, b) in usage.iter().zip(&recomputed) {
                assert!((a - b).abs() <= 1e-9 * b.abs().max(1.0));
            }
            let v_after = p.violation(&recomputed);
            assert!(
                v_after <= v_before + 1e-12,
                "cone_moves increased violation: {v_before} -> {v_after}"
            );
            if single_reduces {
                assert!(
                    v_after < v_before - 1e-12,
                    "cone_moves missed a single-unit violation-reducing move: before={v_before}, after={v_after}"
                );
            }
        },
    );
}

// ---------------------------------------------------------------------------
// 3. pair_moves with oversized cones (> MAX_CONE) on lower-limit-only problems
// ---------------------------------------------------------------------------

#[test]
fn inv_pair_moves_handles_oversized_cones_on_lower_limit_only_problem() {
    // Build a chain of 270 units (> MAX_CONE = 256) plus 4 independent small units.
    // Only lower limits exist (upper == +inf), so the old `delta.fill(f64::INFINITY)` scored
    // every oversized-cone pair as violation == 0.0 and flooded `PAIR_TRIES = 64` with invalid
    // pairs, starving valid pairs.
    let chain = 270usize;
    let extra = 4usize;
    let n = chain + extra;
    let t = 2usize;
    let mut arcs = Vec::with_capacity(chain - 1);
    for i in 1..chain {
        arcs.push((i as u32, (i - 1) as u32));
    }
    let graph = PrecedenceGraph::from_arcs(n as u32, arcs).unwrap();

    // Row 0 has lower = [100.0, 100.0], upper = [+inf, +inf].
    // Chain units have q = 0.0 (so moving them cannot help row 0, and moving chain[0] later
    // drags all 270 units -> oversized cone > 256).
    // Extra units have q = [60, 40, 60, 40] -> sum = 200, cleanly split as 100 in t=0 and 100 in t=1.
    let mut q0 = vec![0.0; n];
    q0[chain] = 60.0;
    q0[chain + 1] = 40.0;
    q0[chain + 2] = 60.0;
    q0[chain + 3] = 40.0;

    // Row 1 ALSO has lower-limit-only [10.0, 10.0], upper = [+inf, +inf] where extra[0..4]
    // have q1 = [10, 0, 0, 10] so swapping across periods requires coordinated moves.
    let mut q1 = vec![0.0; n];
    q1[chain] = 10.0;
    q1[chain + 3] = 10.0;

    let value = vec![10.0; n];
    let rows = vec![
        SideRow {
            name: "r0".into(),
            q: q0,
            upper: vec![f64::INFINITY; t],
            lower: vec![100.0, 100.0],
        },
        SideRow {
            name: "r1".into(),
            q: q1,
            upper: vec![f64::INFINITY; t],
            lower: vec![10.0, 10.0],
        },
    ];
    let p = Problem::new(graph, value, vec![1.0, 0.9], rows, vec![0; n], vec![0; n]).unwrap();

    // Start with entire chain in period 0 (so moving chain[0..14] to period 1 or UNMINED creates
    // many oversized cones > 256) and all extra units in period 0 (violating period 1 lower limits).
    let mut period = vec![0i32; n];
    let mut usage = p.usage(&period);
    assert!(p.violation(&usage) > 0.0);

    let y = vec![1.0; n * t];
    let tbar = expected_extraction_time(&y, t);
    local_search(&p, &mut period, &mut usage, &y, &tbar, 42);

    assert!(p.precedence_feasible(&period));
    assert_eq!(
        p.violation(&p.usage(&period)),
        0.0,
        "local_search/pair_moves must repair lower-limit-only problem despite oversized cones"
    );
}

// ---------------------------------------------------------------------------
// 4. repair_upper respects lagged precedence (p.offset)
// ---------------------------------------------------------------------------

#[test]
fn inv_repair_upper_respects_lagged_precedence() {
    // Concrete counterexample: chain 0 -> 1 (lag 0 => offset 1) -> 2 (lag 1 => offset 2).
    // T = 5, initial schedule period = [0, 1, 3], upper[0] = 5.0 while q[0] = 10.0.
    // Pushing unit 0 from 0 to 1 MUST pull unit 1 from 1 to 2 and unit 2 from 3 to 4!
    let arcs = vec![(1, 0), (2, 1)];
    let lags = vec![0, 1];
    let g = PrecedenceGraph::from_arcs(3, arcs.clone()).unwrap();
    let row = SideRow {
        name: "cap".into(),
        q: vec![10.0, 1.0, 1.0],
        upper: vec![5.0, 20.0, 20.0, 20.0, 20.0],
        lower: vec![0.0; 5],
    };
    let p = Problem::new(
        g,
        vec![10.0, 10.0, 10.0],
        vec![1.0, 0.9, 0.8, 0.7, 0.6],
        vec![row],
        vec![0, 0, 0],
        vec![0, 1, 2],
    )
    .unwrap()
    .with_lags(&arcs, &lags)
    .unwrap();

    let mut period = vec![0, 1, 3];
    assert!(p.precedence_feasible(&period));
    let reverse = vec![2, 1, 0];
    repair_upper(&p, &mut period, &reverse);
    assert!(
        p.precedence_feasible(&period),
        "repair_upper broke lagged precedence: {period:?}"
    );
    assert_eq!(period, vec![1, 2, 4]);
    assert_eq!(p.violation(&p.usage(&period)), 0.0);

    // Same chain with T = 4: unit 2 is pushed past horizon and must become UNMINED.
    let g4 = PrecedenceGraph::from_arcs(3, arcs.clone()).unwrap();
    let row4 = SideRow {
        name: "cap".into(),
        q: vec![10.0, 1.0, 1.0],
        upper: vec![5.0, 20.0, 20.0, 20.0],
        lower: vec![0.0; 4],
    };
    let p4 = Problem::new(
        g4,
        vec![10.0, 10.0, 10.0],
        vec![1.0, 0.9, 0.8, 0.7],
        vec![row4],
        vec![0, 0, 0],
        vec![0, 1, 2],
    )
    .unwrap()
    .with_lags(&arcs, &lags)
    .unwrap();
    let mut period4 = vec![0, 1, 3];
    repair_upper(&p4, &mut period4, &reverse);
    assert!(p4.precedence_feasible(&period4));
    assert_eq!(period4, vec![1, 2, UNMINED]);
    assert_eq!(p4.violation(&p4.usage(&period4)), 0.0);

    // Randomized adversarial property across lagged DAGs.
    run_property("repair_upper_lagged_dags", 0x1a66_0001, 120, |rng, _| {
        let n = rng.range_usize(4, 24);
        let t = rng.range_usize(3, 8);
        let (graph, arcs) = random_dag(rng, n, 0.25);
        let lags: Vec<u32> = (0..arcs.len())
            .map(|_| rng.range_usize(0, 3) as u32)
            .collect();
        let value: Vec<f64> = (0..n).map(|_| rng.range_f64(-20.0, 80.0)).collect();
        let discount: Vec<f64> = (0..t).map(|s| 0.92f64.powi(s as i32)).collect();
        let nrows = rng.range_usize(1, 3);
        let mut rows = Vec::with_capacity(nrows);
        for r in 0..nrows {
            let q: Vec<f64> = (0..n).map(|_| rng.range_f64(0.0, 30.0)).collect();
            let avg = q.iter().sum::<f64>() / t as f64;
            let upper: Vec<f64> = (0..t)
                .map(|_| match rng.range_usize(0, 6) {
                    0 => 0.0,
                    1 => f64::INFINITY,
                    _ => avg * rng.range_f64(0.2, 1.0),
                })
                .collect();
            rows.push(SideRow {
                name: format!("r{r}"),
                q,
                upper,
                lower: vec![0.0; t],
            });
        }
        let p = Problem::new(graph, value, discount, rows, vec![0; n], vec![0; n])
            .unwrap()
            .with_lags(&arcs, &lags)
            .unwrap();

        // Generate a lagged-precedence-feasible starting schedule that may violate upper limits.
        let mut period = vec![UNMINED; n];
        for &u in &p.order {
            let u = u as usize;
            let mut lo = p.earliest[u];
            let mut ok = true;
            for (j, off) in p.lagged_predecessors(u) {
                if period[j] < 0 {
                    ok = false;
                    break;
                }
                lo = lo.max(period[j] as usize + off);
            }
            if ok && lo < t && rng.chance(0.85) {
                period[u] = rng.range_usize(lo, t) as i32;
            }
        }
        assert!(p.precedence_feasible(&period));

        let mut reverse = p.order.clone();
        reverse.reverse();
        repair_upper(&p, &mut period, &reverse);

        assert!(
            p.precedence_feasible(&period),
            "repair_upper violated lagged precedence: {period:?}"
        );
        let usage = p.usage(&period);
        for (r, row) in p.rows.iter().enumerate() {
            for s in 0..t {
                let u = row.upper[s];
                if u.is_finite() {
                    assert!(
                        usage[r * t + s] <= u + CAP_TOL * u.max(1.0) + 1e-12,
                        "row {r} period {s}: used {} > upper {u}",
                        usage[r * t + s]
                    );
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// 5. Slab::new zero upper capacity guard (no +inf share or 2*budget spin)
// ---------------------------------------------------------------------------

#[test]
fn inv_slab_zero_upper_capacity_completes_cleanly() {
    run_property("slab_zero_upper_cap", 0x51ab_0001, 24, |rng, trial| {
        let n = rng.range_usize(6, 20);
        let t = rng.range_usize(2, 5);
        let (graph, _) = random_dag(rng, n, 0.25);
        let value: Vec<f64> = (0..n).map(|_| rng.range_f64(-10.0, 50.0)).collect();
        let discount: Vec<f64> = (0..t).map(|s| 0.9f64.powi(s as i32)).collect();
        let q0: Vec<f64> = (0..n).map(|_| rng.range_f64(1.0, 20.0)).collect();

        // Mode 0: all periods have upper == 0.0.
        // Mode 1: first half of periods have upper == 0.0 (ramp-up), second half positive.
        // Mode 2: row 0 has all 0.0 upper, row 1 has positive upper.
        let rows = match trial % 3 {
            0 => vec![SideRow {
                name: "zero".into(),
                q: q0,
                upper: vec![0.0; t],
                lower: vec![0.0; t],
            }],
            1 => {
                let half = t / 2;
                let upper = (0..t).map(|s| if s < half { 0.0 } else { 100.0 }).collect();
                vec![SideRow {
                    name: "ramp".into(),
                    q: q0,
                    upper,
                    lower: vec![0.0; t],
                }]
            }
            _ => {
                let q1: Vec<f64> = (0..n).map(|_| rng.range_f64(1.0, 20.0)).collect();
                vec![
                    SideRow {
                        name: "zero".into(),
                        q: q0,
                        upper: vec![0.0; t],
                        lower: vec![0.0; t],
                    },
                    SideRow {
                        name: "pos".into(),
                        q: q1,
                        upper: vec![100.0; t],
                        lower: vec![0.0; t],
                    },
                ]
            }
        };
        let p = Problem::new(graph, value, discount, rows, vec![0; n], vec![0; n]).unwrap();

        // Exercise cone_orders and toposort_round directly with y = 1.0 (every unit in slab).
        let y = vec![1.0; n * t];
        let tbar = expected_extraction_time(&y, t);
        let (fixed, noisy) = cone_orders(&p, &y, &tbar, 4, rng.next_u64());
        assert!(!fixed.is_empty());
        assert_eq!(noisy.len(), 4);
        for order in fixed.iter().chain(&noisy) {
            assert_eq!(order.len(), n);
        }

        let (period, _) = toposort_round(&p, &y, &tbar, &[0.5]);
        assert!(p.precedence_feasible(&period));
        assert_eq!(p.violation(&p.usage(&period)), 0.0);

        // Full heuristic schedule_units must succeed and satisfy zero-cap periods.
        let sched = schedule_units(
            &p,
            &UnitSettings {
                exact_threshold: 0,
                seed: rng.next_u64(),
                ..UnitSettings::default()
            },
        )
        .unwrap();
        assert!(sched.npv.is_finite());
        assert!(p.precedence_feasible(&sched.period));
        assert_eq!(p.violation(&p.usage(&sched.period)), 0.0);
    });
}

// ---------------------------------------------------------------------------
// 6. bz::side_rows skips unreachable units (earliest[i] >= T) with tiny q_i
// ---------------------------------------------------------------------------

#[test]
fn inv_bz_side_rows_skips_unreachable_units_with_tiny_q() {
    // Unit 0 and 1 are reachable in T = 2 with a positive lower limit.
    // Unit 2 is unreachable (`earliest[2] = 2 >= T`) and has huge |value| and tiny q = 1e-12.
    // Without skipping `earliest[i] >= T`, `ratio = 1e21` -> `penalty = 1e24`, destroying
    // precision in `sol.objective - penalty_const`!
    let g_clean = PrecedenceGraph::from_arcs(2, vec![(1, 0)]).unwrap();
    let p_clean = Problem::new(
        g_clean,
        vec![100.0, 250.0],
        vec![1.0, 0.9],
        vec![SideRow {
            name: "feed".into(),
            q: vec![10.0, 10.0],
            upper: vec![15.0, 15.0],
            lower: vec![5.0, 5.0],
        }],
        vec![0, 0],
        vec![0, 1],
    )
    .unwrap();

    let g_poison = PrecedenceGraph::from_arcs(3, vec![(1, 0)]).unwrap();
    let p_poison = Problem::new(
        g_poison,
        vec![100.0, 250.0, 1e9],
        vec![1.0, 0.9],
        vec![SideRow {
            name: "feed".into(),
            q: vec![10.0, 10.0, 1e-12],
            upper: vec![15.0, 15.0],
            lower: vec![5.0, 5.0],
        }],
        vec![0, 0, 2],
        vec![0, 1, 2],
    )
    .unwrap();

    let settings = BzSettings {
        rel_tol: 1e-9,
        max_iters: 200,
        ..BzSettings::default()
    };
    let te_clean = TimeExpandedGraph::build(&p_clean).unwrap();
    let bz_clean = solve_bz(&p_clean, &te_clean, &settings).unwrap();
    let te_poison = TimeExpandedGraph::build(&p_poison).unwrap();
    let bz_poison = solve_bz(&p_poison, &te_poison, &settings).unwrap();
    let lp_exact = full_lp(&p_clean);

    let tol = 1e-6 * lp_exact.abs().max(1.0);
    assert!(
        (bz_clean.lp_upper_bound - lp_exact).abs() <= tol,
        "clean BZ {} != exact LP {lp_exact}",
        bz_clean.lp_upper_bound
    );
    assert!(
        (bz_poison.lp_upper_bound - lp_exact).abs() <= tol,
        "BZ with unreachable tiny-q unit {} != exact LP {lp_exact}",
        bz_poison.lp_upper_bound
    );
    assert!(
        (bz_poison.master_lower_bound - lp_exact).abs() <= tol,
        "BZ master LB with unreachable tiny-q unit {} != exact LP {lp_exact}",
        bz_poison.master_lower_bound
    );
}

// ---------------------------------------------------------------------------
// 7. balance::rel_err and verify_mass_and_metal_balance NaN/Inf rejection
// ---------------------------------------------------------------------------

#[test]
fn inv_balance_rejects_nan_and_inf() {
    // rel_err never returns NaN and returns +inf for any non-finite input.
    for (a, b) in [
        (f64::NAN, 0.0),
        (0.0, f64::NAN),
        (f64::NAN, f64::NAN),
        (f64::INFINITY, f64::INFINITY),
        (f64::NEG_INFINITY, f64::NEG_INFINITY),
        (f64::INFINITY, 0.0),
        (0.0, f64::NEG_INFINITY),
    ] {
        let r = rel_err(a, b);
        assert!(
            r == f64::INFINITY,
            "rel_err({a}, {b}) must be +inf, got {r}"
        );
    }

    // verify_mass_and_metal_balance must reject NaN / +inf / -inf in mined tonnes or attributes.
    let period = vec![0, 1, UNMINED];
    let dest = vec![0, 1, UNMINED];
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let tonnes = vec![bad, 100.0, 50.0];
        let attrs = BTreeMap::from([("cu".to_string(), vec![1.0, 2.0, 0.5])]);
        assert!(
            verify_mass_and_metal_balance(&period, &dest, &tonnes, &attrs, 2, 2).is_err(),
            "non-finite mined tonnes {bad} must fail verify_mass_and_metal_balance"
        );

        let tonnes_ok = vec![100.0, 100.0, 50.0];
        let attrs_bad = BTreeMap::from([("cu".to_string(), vec![1.0, bad, 0.5])]);
        assert!(
            verify_mass_and_metal_balance(&period, &dest, &tonnes_ok, &attrs_bad, 2, 2).is_err(),
            "non-finite mined attribute {bad} must fail verify_mass_and_metal_balance"
        );
    }

    // Length mismatches must fail instead of panicking or silently truncating.
    let attrs_short = BTreeMap::from([("cu".to_string(), vec![1.0])]);
    assert!(
        verify_mass_and_metal_balance(&period, &dest, &[10.0, 20.0, 30.0], &attrs_short, 2, 2)
            .is_err()
    );
    assert!(
        verify_mass_and_metal_balance(
            &period,
            &[0, 1],
            &[10.0, 20.0, 30.0],
            &BTreeMap::new(),
            2,
            2
        )
        .is_err()
    );

    // Randomized valid schedules always pass within 1e-9.
    run_property("balance_valid_schedules", 0xba1a_0001, 64, |rng, _| {
        let n = rng.range_usize(1, 40);
        let tt = rng.range_usize(1, 6);
        let nd = rng.range_usize(1, 4);
        let mut period = Vec::with_capacity(n);
        let mut dest = Vec::with_capacity(n);
        let mut tonnes = Vec::with_capacity(n);
        let mut cu = Vec::with_capacity(n);
        let mut au = Vec::with_capacity(n);
        for _ in 0..n {
            if rng.chance(0.75) {
                period.push(rng.range_usize(0, tt) as i32);
                dest.push(rng.range_usize(0, nd) as i32);
            } else {
                period.push(UNMINED);
                dest.push(UNMINED);
            }
            tonnes.push(rng.range_f64(0.0, 5000.0));
            cu.push(rng.range_f64(0.0, 5.0));
            au.push(rng.range_f64(0.0, 20.0));
        }
        let attrs = BTreeMap::from([("cu".to_string(), cu), ("au".to_string(), au)]);
        let err = verify_mass_and_metal_balance(&period, &dest, &tonnes, &attrs, nd, tt).unwrap();
        assert!(err.is_finite() && err <= 1e-9);
    });
}

// ---------------------------------------------------------------------------
// 8. Core DAG, BZ LP bound, and cuts soundness invariants
// ---------------------------------------------------------------------------

#[test]
fn inv_core_dag_bz_and_cuts_soundness() {
    run_property("core_dag_bz_cuts_soundness", 0xc01e_0001, 32, |rng, _| {
        let n = rng.range_usize(5, 11);
        let t = rng.range_usize(2, 4);
        let (graph, arcs) = random_dag(rng, n, 0.3);

        // Topological order invariant: every predecessor appears strictly before its successor.
        let (order, depth) = topo_order(&graph);
        assert_eq!(order.len(), n);
        let mut pos = vec![0usize; n];
        for (k, &u) in order.iter().enumerate() {
            pos[u as usize] = k;
        }
        for &(i, j) in &arcs {
            assert!(pos[j as usize] < pos[i as usize]);
            assert!(depth[i as usize] > depth[j as usize]);
        }

        let value: Vec<f64> = (0..n).map(|_| rng.range_f64(-40.0, 120.0)).collect();
        let discount: Vec<f64> = (0..t).map(|s| 0.9f64.powi(s as i32)).collect();
        let q: Vec<f64> = (0..n).map(|_| rng.range_f64(10.0, 40.0)).collect();
        let cap = q.iter().sum::<f64>() / t as f64 * rng.range_f64(0.5, 1.0);
        let row = SideRow {
            name: "mining".into(),
            q,
            upper: vec![cap; t],
            lower: vec![0.0; t],
        };
        let p = Problem::new(graph, value, discount, vec![row], vec![0; n], vec![0; n]).unwrap();

        let te = TimeExpandedGraph::build(&p).unwrap();
        let bz = solve_bz(
            &p,
            &te,
            &BzSettings {
                rel_tol: 1e-9,
                max_iters: 300,
                ..BzSettings::default()
            },
        )
        .unwrap();
        let lp = full_lp(&p);
        let tol = 1e-6 * lp.abs().max(1.0);
        assert!(bz.master_lower_bound <= bz.lp_upper_bound + tol);
        assert!((bz.lp_upper_bound - lp).abs() <= tol);

        // Probing + diamond cuts must tighten or preserve the LP bound and stay >= exact NPV.
        let tight = tighten(p.clone(), true, true, None).unwrap();
        let te_t = TimeExpandedGraph::build(&tight).unwrap();
        let bz_t = solve_bz(
            &tight,
            &te_t,
            &BzSettings {
                rel_tol: 1e-9,
                max_iters: 300,
                ..BzSettings::default()
            },
        )
        .unwrap();
        assert!(bz_t.lp_upper_bound <= bz.lp_upper_bound + tol);

        let exact = schedule_units(
            &p,
            &UnitSettings {
                exact_threshold: 2000,
                seed: rng.next_u64(),
                ..UnitSettings::default()
            },
        )
        .unwrap();
        assert!(p.precedence_feasible(&exact.period));
        assert_eq!(p.violation(&p.usage(&exact.period)), 0.0);
        assert!(exact.npv <= bz_t.lp_upper_bound + tol);

        // Cleaned LP fractions are monotone in time and along every precedence arc.
        let mut y = bz.y_lp.clone();
        clean_fractions(&p, &mut y);
        for i in 0..n {
            for s in 0..t {
                let v = y[i * t + s];
                assert!((0.0..=1.0).contains(&v));
                if s > 0 {
                    assert!(v >= y[i * t + s - 1]);
                }
                for (j, off) in p.lagged_predecessors(i) {
                    let cap_y = if s >= off { y[j * t + s - off] } else { 0.0 };
                    assert!(v <= cap_y);
                }
            }
        }

        // Threshold rounding + repair produces a feasible integer schedule bounded by LP UB.
        let tbar = expected_extraction_time(&y, t);
        let reverse = reverse_topological(&p, &tbar);
        let mut rounded = threshold_round(&p, &y, 0.5);
        repair_upper(&p, &mut rounded, &reverse);
        assert!(p.precedence_feasible(&rounded));
        assert_eq!(p.violation(&p.usage(&rounded)), 0.0);
        assert!(p.npv(&rounded) <= bz_t.lp_upper_bound + tol);
    });
}
