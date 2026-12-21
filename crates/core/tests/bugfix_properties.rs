//! Randomized property-based regression tests for historical bug fixes in `minescheduling-core`.
//!
//! Uses a self-contained deterministic seeded SplitMix64 PRNG and property runner so every
//! failure reports the exact property name, trial number, and seed needed to reproduce it.

use mineplanning_solver::pseudoflow::solve_max_closure;
use mineplanning_solver::{LpModel, LpStatus, MipStatus, SelectionRule, Sense};
use minescheduling_core::bz::TimeExpandedGraph;
use minescheduling_core::cuts::tighten;
use minescheduling_core::schedule::estimate_bytes;
use minescheduling_core::search::{SearchSettings, exact_schedule};
use minescheduling_core::toposort::{
    TABLE3, clean_fractions, expected_extraction_time, toposort_portfolio, variant_schedules,
};
use minescheduling_core::{
    BzSettings, PrecedenceGraph, Problem, SchedulingError, SequencedBins, SideRow,
    SplitContraction, UNMINED, UnitSettings, schedule_sequenced_bins, schedule_units, solve_bz,
    solve_bz_contracted,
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
                "property {name:?} failed on trial {trial}/{trials} \
                 (base_seed={seed:#x}, trial_seed={trial_seed:#x}): {msg}"
            );
        }
    }
}

/// Builds a 2D pit section (`nx` wide, `nz` benches deep, 45-degree walls) with randomized
/// tonnes, ore/waste values, and bench indices.
fn random_section_dag(
    rng: &mut SplitMix64,
    nx: usize,
    nz: usize,
    ore_prob: f64,
    value_shift: f64,
) -> (PrecedenceGraph, Vec<f64>, Vec<f64>, Vec<f64>, Vec<i64>) {
    let n = nx * nz;
    let mut arcs = Vec::new();
    for iz in 1..nz {
        for ix in 0..nx {
            for jx in ix.saturating_sub(1)..(ix + 2).min(nx) {
                arcs.push(((iz * nx + ix) as u32, ((iz - 1) * nx + jx) as u32));
            }
        }
    }
    let graph = PrecedenceGraph::from_arcs(n as u32, arcs).unwrap();
    let tonnes: Vec<f64> = (0..n).map(|_| rng.range_f64(700.0, 1300.0)).collect();
    let value: Vec<f64> = (0..n)
        .map(|i| {
            let grade_val = if rng.chance(ore_prob) {
                rng.range_f64(5.0, 18.0)
            } else {
                rng.range_f64(-4.0, -1.0)
            };
            tonnes[i] * grade_val + value_shift
        })
        .collect();
    let ore: Vec<f64> = (0..n)
        .map(|i| if value[i] > 0.0 { tonnes[i] } else { 0.0 })
        .collect();
    let bench = (0..n).map(|i| (i / nx) as i64).collect();
    (graph, tonnes, ore, value, bench)
}

/// Builds a random layered DAG where every node in layer `l > 0` depends on 1..=3 nodes in
/// earlier layers (always acyclic, with `bench[i] = layer`).
fn random_layered_dag(
    rng: &mut SplitMix64,
    layers: usize,
    width_lo: usize,
    width_hi: usize,
    ore_prob: f64,
) -> (PrecedenceGraph, Vec<f64>, Vec<f64>, Vec<f64>, Vec<i64>) {
    let mut starts = vec![0usize];
    let mut bench = Vec::new();
    for l in 0..layers {
        let w = rng.range_usize(width_lo, width_hi + 1);
        for _ in 0..w {
            bench.push(l as i64);
        }
        starts.push(bench.len());
    }
    let n = bench.len();
    let mut arcs = Vec::new();
    for l in 1..layers {
        let prev_end = starts[l];
        let prev_start = starts[l - 1];
        for u in starts[l]..starts[l + 1] {
            let deg = rng.range_usize(1, (prev_end - prev_start).min(3) + 1);
            for _ in 0..deg {
                let p = if rng.chance(0.8) {
                    rng.range_usize(prev_start, prev_end)
                } else {
                    rng.range_usize(0, prev_end)
                };
                arcs.push((u as u32, p as u32));
            }
        }
    }
    arcs.sort_unstable();
    arcs.dedup();
    let graph = PrecedenceGraph::from_arcs(n as u32, arcs).unwrap();
    let tonnes: Vec<f64> = (0..n).map(|_| rng.range_f64(700.0, 1300.0)).collect();
    let value: Vec<f64> = (0..n)
        .map(|i| {
            let mult = if rng.chance(ore_prob) {
                rng.range_f64(5.0, 18.0)
            } else {
                rng.range_f64(-4.0, -1.0)
            };
            tonnes[i] * mult
        })
        .collect();
    let ore: Vec<f64> = (0..n)
        .map(|i| if value[i] > 0.0 { tonnes[i] } else { 0.0 })
        .collect();
    (graph, tonnes, ore, value, bench)
}

fn non_increasing_discounts(rng: &mut SplitMix64, t: usize) -> Vec<f64> {
    let rate = rng.range_f64(0.05, 0.18);
    (1..=t).map(|k| (1.0 + rate).powi(-(k as i32))).collect()
}

/// Direct full cumulative LP solved by the simplex solver as an independent oracle.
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

/// Direct full LP for a `SequencedBins` instance, including two-period span constraints.
fn full_sequenced_lp(sb: &SequencedBins) -> f64 {
    let p = &sb.problem;
    let (n, t) = (p.n(), p.t());
    let mut lp = LpModel::new(Sense::Maximize);
    for i in 0..n {
        for s in 0..t {
            let open = if s >= p.earliest[i] { 1.0 } else { 0.0 };
            lp.add_col(p.cumulative_coefficient(i, s), 0.0, open)
                .unwrap();
        }
    }
    let mut le = |a: usize, b: usize| {
        lp.add_row(f64::NEG_INFINITY, 0.0, &[(a, 1.0), (b, -1.0)])
            .unwrap();
    };
    for i in 0..n {
        for s in 0..t {
            if s + 1 < t {
                le(i * t + s, i * t + s + 1);
            }
            for &j in p.graph.predecessors(i as u32) {
                le(i * t + s, j as usize * t + s);
            }
        }
    }
    for c in 0..sb.num_clusters() {
        let (first, last) = (sb.start[c], sb.start[c + 1] - 1);
        if first != last {
            for s in 0..t.saturating_sub(1) {
                le(first * t + s, last * t + s + 1);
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
            lp.add_row(f64::NEG_INFINITY, row.upper[s], &e).unwrap();
        }
    }
    let sol = lp.solve().unwrap();
    assert_eq!(sol.status, LpStatus::Optimal);
    sol.objective
}

/// Generates a precedence-feasible witness schedule by assigning every node in topological
/// order to a period `>= max(predecessor periods)`, spreading nodes across `0..t`.
fn witness_schedule(rng: &mut SplitMix64, graph: &PrecedenceGraph, t: usize) -> Vec<i32> {
    let (order, _) = minescheduling_core::topo_order(graph);
    let n = order.len();
    let mut period = vec![UNMINED; n];
    for (idx, &u) in order.iter().enumerate() {
        let u = u as usize;
        let earliest = graph
            .predecessors(u as u32)
            .iter()
            .map(|&j| period[j as usize] as usize)
            .max()
            .unwrap_or(0);
        // Target period guided by topological rank so every period gets material.
        let ideal = (idx * t) / n.max(1);
        let target = ideal.max(earliest).min(t - 1);
        let p = if rng.chance(0.25) && target + 1 < t {
            target + 1
        } else {
            target
        };
        period[u] = p as i32;
    }
    period
}

/// Brute-force visits every precedence- and upper-capacity-feasible integer schedule.
fn each_feasible_schedule(p: &Problem, visit: &mut impl FnMut(&[i32])) {
    fn go(
        p: &Problem,
        k: usize,
        period: &mut Vec<i32>,
        used: &mut Vec<f64>,
        visit: &mut impl FnMut(&[i32]),
    ) {
        let tt = p.t();
        if k == p.n() {
            visit(period);
            return;
        }
        let i = p.order[k] as usize;
        go(p, k + 1, period, used, visit);
        let preds = p.graph.predecessors(i as u32);
        if preds.iter().any(|&j| period[j as usize] < 0) {
            return;
        }
        let from = preds
            .iter()
            .map(|&j| period[j as usize] as usize)
            .fold(p.earliest[i], usize::max);
        for t in from..tt {
            let fits = (0..p.rows.len())
                .all(|r| p.row_violation(r, t, used[r * tt + t] + p.rows[r].q[i]) == 0.0);
            if fits {
                for r in 0..p.rows.len() {
                    used[r * tt + t] += p.rows[r].q[i];
                }
                period[i] = t as i32;
                go(p, k + 1, period, used, visit);
                period[i] = UNMINED;
                for r in 0..p.rows.len() {
                    used[r * tt + t] -= p.rows[r].q[i];
                }
            }
        }
    }
    let mut period = vec![UNMINED; p.n()];
    let mut used = vec![0.0; p.rows.len() * p.t()];
    go(p, 0, &mut period, &mut used, visit);
}

// ---------------------------------------------------------------------------
// 1. Commit d7cef0f:
//    "fix: meet tight lower limits with paced list schedules and paired cone moves"
// ---------------------------------------------------------------------------

/// Commit `d7cef0f`: On randomized 2D pit sections and random layered DAGs with witness-feasible
/// tight positive lower and upper capacity limits, the heuristic path (`exact_threshold = 0`)
/// finds a schedule meeting all lower and upper bounds, precedence, and `npv <= lp_upper_bound`.
#[test]
fn prop_d7cef0f_tight_lower_limits_heuristic_meets_bounds() {
    run_property(
        "d7cef0f_tight_lower_limits",
        0xd7ce_f0f1,
        48,
        |rng, trial| {
            let t = rng.range_usize(3, 5);
            let (graph, tonnes, ore, value, bench) = if trial % 2 == 0 {
                let nx = rng.range_usize(5, 8);
                let nz = rng.range_usize(3, 5);
                random_section_dag(rng, nx, nz, 0.5, 0.0)
            } else {
                let layers = rng.range_usize(3, 5);
                random_layered_dag(rng, layers, 3, 5, 0.5)
            };
            let n = tonnes.len();
            let witness = witness_schedule(rng, &graph, t);

            // Compute witness usage for mining (and optionally milling when ore is spread across periods).
            let mut w_mine = vec![0.0; t];
            let mut w_ore = vec![0.0; t];
            for i in 0..n {
                let p = witness[i] as usize;
                w_mine[p] += tonnes[i];
                w_ore[p] += ore[i];
            }

            let lo_frac = rng.range_f64(0.65, 0.88);
            let hi_frac = rng.range_f64(1.08, 1.30);
            let mine_lower: Vec<f64> = w_mine.iter().map(|&u| u * lo_frac).collect();
            let mine_upper: Vec<f64> = w_mine.iter().map(|&u| (u * hi_frac).max(1200.0)).collect();

            let mut rows = vec![SideRow {
                name: "mining".into(),
                q: tonnes,
                upper: mine_upper,
                lower: mine_lower,
            }];
            let ore_lo_frac = rng.range_f64(0.55, 0.80);
            let ore_lower: Vec<f64> = w_ore.iter().map(|&u| u * ore_lo_frac).collect();
            let ore_upper: Vec<f64> = w_ore.iter().map(|&u| (u * hi_frac).max(1200.0)).collect();
            rows.push(SideRow {
                name: "milling".into(),
                q: ore,
                upper: ore_upper,
                lower: ore_lower,
            });

            let discount = non_increasing_discounts(rng, t);
            let p = Problem::new(graph, value, discount, rows, vec![0; n], bench).unwrap();
            assert!(
                p.has_lower_limits(),
                "generated instance must have positive lower limits"
            );
            assert!(p.precedence_feasible(&witness));
            assert_eq!(p.violation(&p.usage(&witness)), 0.0);

            let settings = UnitSettings {
                exact_threshold: 0,
                seed: rng.next_u64(),
                ..UnitSettings::default()
            };
            let sched = schedule_units(&p, &settings)
                .expect("witness-feasible tight lower-limit instance must be solved by heuristic");
            assert_eq!(sched.method, "heuristic");
            assert!(p.precedence_feasible(&sched.period));
            let usage = p.usage(&sched.period);
            assert_eq!(
                p.violation(&usage),
                0.0,
                "capacity violation {:?} on usage {:?}",
                p.worst_violation(&usage),
                usage
            );
            let tol = 1e-6 * sched.lp_upper_bound.abs().max(1.0);
            assert!(
                sched.npv <= sched.lp_upper_bound + tol,
                "npv {} exceeded lp_upper_bound {}",
                sched.npv,
                sched.lp_upper_bound
            );
        },
    );
}

/// Commit `d7cef0f`: `Problem::has_lower_limits()` is exact across all combinations of zero,
/// `-0.0`, and positive lower limits, and `estimate_bytes(p, thresholds)` is monotonically
/// non-decreasing in `thresholds`.
#[test]
fn prop_d7cef0f_has_lower_limits_and_estimate_bytes_monotonic() {
    run_property(
        "d7cef0f_has_lower_limits_and_estimate_bytes",
        0xd7ce_f0f2,
        160,
        |rng, _| {
            let t = rng.range_usize(1, 7);
            let layers = rng.range_usize(2, 5);
            let (graph, tonnes, ore, value, bench) = random_layered_dag(rng, layers, 2, 5, 0.45);
            let n = tonnes.len();
            let nrows = rng.range_usize(0, 4);
            let mut rows = Vec::with_capacity(nrows);
            for r in 0..nrows {
                let q = if r % 2 == 0 {
                    tonnes.clone()
                } else {
                    ore.clone()
                };
                let upper = (0..t)
                    .map(|_| {
                        if rng.chance(0.2) {
                            f64::INFINITY
                        } else {
                            rng.range_f64(500.0, 5000.0)
                        }
                    })
                    .collect();
                let lower = (0..t)
                    .map(|_| match rng.range_usize(0, 6) {
                        0 => -0.0,
                        1..=4 => 0.0,
                        _ => rng.range_f64(1e-6, 500.0),
                    })
                    .collect();
                rows.push(SideRow {
                    name: format!("r{r}"),
                    q,
                    upper,
                    lower,
                });
            }
            let discount = non_increasing_discounts(rng, t);
            let p = Problem::new(graph, value, discount, rows, vec![0; n], bench).unwrap();

            let expected_has_lower = p.rows.iter().any(|r| r.lower.iter().any(|&l| l > 0.0));
            assert_eq!(p.has_lower_limits(), expected_has_lower);

            let thresholds = [
                0usize,
                1,
                rng.range_usize(1, 8),
                rng.range_usize(8, 32),
                rng.range_usize(32, 256),
                rng.range_usize(256, 2048),
            ];
            let mut prev = estimate_bytes(&p, thresholds[0]);
            assert!(prev > 0);
            for &th in &thresholds[1..] {
                let cur = estimate_bytes(&p, th);
                assert!(
                    cur >= prev,
                    "estimate_bytes decreased at threshold {th}: {cur} < {prev}"
                );
                prev = cur;
            }
        },
    );
}

// ---------------------------------------------------------------------------
// 2. Commits e09e4a3 / 81cf23e:
//    "docs(design): fix milestone formulations" — M1 lower-bound Phase-I big-M & unmined precedence
// ---------------------------------------------------------------------------

/// Commits `e09e4a3` / `81cf23e`: Adding feasible positive lower bounds never raises the BZ LP
/// upper bound (`lp(with lower) <= lp(without lower) + tol`) and matches the direct full LP;
/// impossible lower bounds strictly return `SchedulingError::InfeasibleSchedule`.
#[test]
fn prop_e09e4a3_lower_bounds_lp_monotonicity_and_infeasibility() {
    run_property(
        "e09e4a3_lower_bounds_lp_and_infeasibility",
        0xe09e_4a31,
        48,
        |rng, trial| {
            let t = rng.range_usize(2, 5);
            let (graph, tonnes, ore, value, bench) = if trial % 2 == 0 {
                let nx = rng.range_usize(3, 6);
                let nz = rng.range_usize(2, 4);
                random_section_dag(rng, nx, nz, 0.5, 0.0)
            } else {
                let layers = rng.range_usize(2, 4);
                random_layered_dag(rng, layers, 3, 5, 0.5)
            };
            let n = tonnes.len();
            let witness = witness_schedule(rng, &graph, t);
            let mut w_mine = vec![0.0; t];
            let mut w_ore = vec![0.0; t];
            for i in 0..n {
                let p = witness[i] as usize;
                w_mine[p] += tonnes[i];
                w_ore[p] += ore[i];
            }

            let discount = non_increasing_discounts(rng, t);
            let rows_no_lower = vec![
                SideRow {
                    name: "mining".into(),
                    q: tonnes.clone(),
                    upper: w_mine.iter().map(|&u| u * 1.25 + 100.0).collect(),
                    lower: vec![0.0; t],
                },
                SideRow {
                    name: "milling".into(),
                    q: ore.clone(),
                    upper: w_ore.iter().map(|&u| u * 1.25 + 100.0).collect(),
                    lower: vec![0.0; t],
                },
            ];
            let p_plain = Problem::new(
                graph.clone(),
                value.clone(),
                discount.clone(),
                rows_no_lower.clone(),
                vec![0; n],
                bench.clone(),
            )
            .unwrap();

            let bz_settings = BzSettings {
                rel_tol: 1e-9,
                max_iters: 400,
                ..BzSettings::default()
            };
            let te_plain = TimeExpandedGraph::build(&p_plain).unwrap();
            let bz_plain = solve_bz(&p_plain, &te_plain, &bz_settings).unwrap();

            // Add feasible positive lower bounds derived from the witness schedule.
            let mut rows_lower = rows_no_lower.clone();
            let frac = rng.range_f64(0.5, 0.95);
            for s in 0..t {
                rows_lower[0].lower[s] = w_mine[s] * frac;
            }
            let p_lower = Problem::new(
                graph.clone(),
                value.clone(),
                discount.clone(),
                rows_lower,
                vec![0; n],
                bench.clone(),
            )
            .unwrap();
            let te_lower = TimeExpandedGraph::build(&p_lower).unwrap();
            let bz_lower = solve_bz(&p_lower, &te_lower, &bz_settings).unwrap();
            let direct_lp = full_lp(&p_lower);

            let tol = 1e-6 * bz_plain.lp_upper_bound.abs().max(direct_lp.abs()).max(1.0);
            assert!(
                bz_lower.lp_upper_bound <= bz_plain.lp_upper_bound + tol,
                "lower bounds raised LP bound: {} > {}",
                bz_lower.lp_upper_bound,
                bz_plain.lp_upper_bound
            );
            assert!(
                (bz_lower.lp_upper_bound - direct_lp).abs() <= tol,
                "BZ with lower bounds {} != direct LP {direct_lp}",
                bz_lower.lp_upper_bound
            );

            // Construct impossible lower bounds: either lower > total available resource or lower > upper.
            let mut rows_imp = rows_no_lower;
            let bad_t = rng.range_usize(0, t);
            let total_q: f64 = tonnes.iter().sum();
            if trial % 2 == 0 {
                rows_imp[0].lower[bad_t] = total_q + rng.range_f64(10.0, 500.0);
                rows_imp[0].upper[bad_t] = rows_imp[0].lower[bad_t] + 1000.0;
            } else {
                rows_imp[0].lower[bad_t] = rows_imp[0].upper[bad_t] + rng.range_f64(10.0, 500.0);
            }
            let p_imp = Problem::new(graph, value, discount, rows_imp, vec![0; n], bench).unwrap();

            // Phase-I big-M BZ penalizes the impossible shortfall far below the feasible LP bound.
            let te_imp = TimeExpandedGraph::build(&p_imp).unwrap();
            let bz_imp = solve_bz(&p_imp, &te_imp, &BzSettings::default()).unwrap();
            assert!(
                bz_imp.lp_upper_bound < bz_plain.lp_upper_bound - 1e3,
                "impossible lower bound must trigger big-M penalty: imp={} vs plain={}",
                bz_imp.lp_upper_bound,
                bz_plain.lp_upper_bound
            );

            // Direct MIP confirms infeasibility immediately on every `lower > total_q` trial.
            if trial % 2 == 0 {
                let start = vec![UNMINED; n];
                let mip_res = exact_schedule(
                    &p_imp,
                    &start,
                    &SearchSettings {
                        window_periods: 2,
                        max_window_free_vars: 2000,
                        seed: rng.next_u64(),
                        threads: 1,
                    },
                )
                .unwrap()
                .expect("small instance must run exact MIP");
                assert_eq!(mip_res.1, MipStatus::Infeasible);
            }

            // End-to-end `schedule_units` strictly returns `InfeasibleSchedule` on both exact
            // (`lower > total_q`) and heuristic (`lower > upper`) paths.
            if trial < 2 {
                let exact_threshold = if trial == 0 { 2000 } else { 0 };
                let err = schedule_units(
                    &p_imp,
                    &UnitSettings {
                        exact_threshold,
                        max_window_free_vars: 16,
                        seed: rng.next_u64(),
                        ..UnitSettings::default()
                    },
                )
                .unwrap_err();
                assert!(
                    matches!(err, SchedulingError::InfeasibleSchedule { .. }),
                    "expected InfeasibleSchedule (exact_threshold={exact_threshold}), got {err:?}"
                );
            }
        },
    );
}

/// Commits `e09e4a3` / `81cf23e`: Mined successors always require mined predecessors with
/// `period[pred] + offset <= period[succ]`, while unmined successors (`-1`) may freely have
/// mined predecessors.
#[test]
fn prop_e09e4a3_unmined_and_lagged_precedence_semantics() {
    run_property(
        "e09e4a3_unmined_and_lagged_precedence",
        0xe09e_4a32,
        160,
        |rng, trial| {
            let t = rng.range_usize(3, 7);
            let layers = rng.range_usize(2, 5);
            let (graph, _, _, value, bench) = random_layered_dag(rng, layers, 2, 5, 0.5);
            let n = value.len();
            let discount = non_increasing_discounts(rng, t);
            let mut p =
                Problem::new(graph, value, discount, Vec::new(), vec![0; n], bench).unwrap();

            let arcs: Vec<(u32, u32)> = (0..n as u32)
                .flat_map(|i| p.graph.predecessors(i).iter().map(move |&j| (i, j)))
                .collect();
            if trial % 2 == 1 && !arcs.is_empty() {
                let lags: Vec<u32> = (0..arcs.len())
                    .map(|_| rng.range_usize(0, 2) as u32)
                    .collect();
                p = p.with_lags(&arcs, &lags).unwrap();
            }

            // Build a partially mined valid schedule: mine a closed subset, leave the rest unmined.
            let mut valid = vec![UNMINED; n];
            let mut mined_arcs = Vec::new();
            let mut unmined_with_mined_pred = 0usize;
            for &u in &p.order {
                let u = u as usize;
                let preds: Vec<(usize, usize)> = p.lagged_predecessors(u).collect();
                let all_preds_mined = preds.iter().all(|&(j, _)| valid[j] >= 0);
                if all_preds_mined {
                    let min_t = preds
                        .iter()
                        .map(|&(j, off)| valid[j] as usize + off)
                        .fold(p.earliest[u], usize::max);
                    if min_t < t && rng.chance(0.7) {
                        let chosen = rng.range_usize(min_t, t);
                        valid[u] = chosen as i32;
                        for &(j, off) in &preds {
                            mined_arcs.push((u, j, off));
                        }
                    } else if preds.iter().any(|&(j, _)| valid[j] >= 0) {
                        unmined_with_mined_pred += 1;
                    }
                }
            }
            assert!(
                p.precedence_feasible(&valid),
                "closed partial schedule with {unmined_with_mined_pred} unmined successors of \
                 mined predecessors must be feasible"
            );

            // Explicitly test unmined successor with mined predecessor: unmining any mined leaf
            // (a mined node with no mined successors) keeps feasibility.
            let mut leaf_trimmed = valid.clone();
            for i in 0..n {
                if leaf_trimmed[i] >= 0
                    && p.graph
                        .successors(i as u32)
                        .iter()
                        .all(|&s| leaf_trimmed[s as usize] == UNMINED)
                {
                    leaf_trimmed[i] = UNMINED;
                    assert!(p.precedence_feasible(&leaf_trimmed));
                    break;
                }
            }

            // Breaking any mined arc (either unmining predecessor or mining predecessor too late)
            // must be rejected by `precedence_feasible`.
            if !mined_arcs.is_empty() {
                let (succ, pred, off) = mined_arcs[rng.range_usize(0, mined_arcs.len())];
                let mut broken_unmined = valid.clone();
                broken_unmined[pred] = UNMINED;
                assert!(
                    !p.precedence_feasible(&broken_unmined),
                    "mined successor {succ} with unmined predecessor {pred} must be infeasible"
                );

                let bad_pred_period = (valid[succ] as usize + 1).saturating_sub(off);
                if bad_pred_period < t && bad_pred_period as i32 > valid[pred] {
                    let mut broken_late = valid.clone();
                    broken_late[pred] = bad_pred_period as i32;
                    assert!(
                        !p.precedence_feasible(&broken_late),
                        "predecessor {pred} at {} violates succ {succ} at {} with offset {off}",
                        broken_late[pred],
                        broken_late[succ]
                    );
                }
            }

            // Random schedule must match the exact mathematical specification bit-for-bit.
            let random_sched: Vec<i32> = (0..n)
                .map(|_| {
                    if rng.chance(0.35) {
                        UNMINED
                    } else {
                        rng.range_usize(0, t) as i32
                    }
                })
                .collect();
            let spec_ok = (0..n).all(|i| {
                let pi = random_sched[i];
                if pi == UNMINED {
                    return true;
                }
                (pi as usize) >= p.earliest[i]
                    && (pi as usize) < t
                    && p.lagged_predecessors(i).all(|(j, off)| {
                        let pj = random_sched[j];
                        pj >= 0 && pj as usize + off <= pi as usize
                    })
            });
            assert_eq!(p.precedence_feasible(&random_sched), spec_ok);
        },
    );
}

// ---------------------------------------------------------------------------
// 3. Commit 714ccd3:
//    "perf(bz): start coarse, merge cells along the master basis, warm-start pricing,
//     and restrict to the ultimate pit"
// ---------------------------------------------------------------------------

/// Commit `714ccd3`: On randomized DAGs with `lower == 0` and non-increasing non-negative
/// discounts, `restrict_to_ultimate_pit()` preserves both LP upper bound and exact optimal NPV,
/// forces excluded units to `UNMINED`, and becomes a no-op when lower limits or rising discounts
/// are present.
#[test]
fn prop_714ccd3_ultimate_pit_restriction_preserves_lp_and_optimum() {
    let mut total_dropped = 0usize;
    run_property(
        "714ccd3_ultimate_pit_restriction",
        0x714c_cd31,
        32,
        |rng, trial| {
            let t = rng.range_usize(2, 4);
            let (graph, tonnes, ore, value, bench) = if trial % 2 == 0 {
                random_section_dag(rng, 4, 3, 0.35, -1400.0)
            } else {
                let (g, tn, or, mut val, b) = random_layered_dag(rng, 3, 3, 4, 0.35);
                for v in &mut val {
                    *v -= 1400.0;
                }
                (g, tn, or, val, b)
            };
            let n = tonnes.len();
            let discount = non_increasing_discounts(rng, t);
            let cap_mine = tonnes.iter().sum::<f64>() / t as f64 * rng.range_f64(0.65, 1.0);
            let cap_ore = ore.iter().sum::<f64>().max(500.0) / t as f64 * rng.range_f64(0.7, 1.1);
            let rows = vec![
                SideRow {
                    name: "mining".into(),
                    q: tonnes,
                    upper: vec![cap_mine; t],
                    lower: vec![0.0; t],
                },
                SideRow {
                    name: "milling".into(),
                    q: ore,
                    upper: vec![cap_ore; t],
                    lower: vec![0.0; t],
                },
            ];
            let p = Problem::new(graph, value, discount, rows, vec![0; n], bench).unwrap();

            let r = p.clone().restrict_to_ultimate_pit().unwrap();
            let outside: Vec<usize> = (0..n).filter(|&i| r.earliest[i] >= t).collect();
            total_dropped += outside.len();

            let lp_plain = full_lp(&p);
            let te_r = TimeExpandedGraph::build(&r).unwrap();
            let bz_r = solve_bz(
                &r,
                &te_r,
                &BzSettings {
                    rel_tol: 1e-9,
                    max_iters: 400,
                    ..BzSettings::default()
                },
            )
            .unwrap();
            let tol = 1e-6 * lp_plain.abs().max(1.0);
            assert!(
                (bz_r.lp_upper_bound - lp_plain).abs() <= tol,
                "restricted LP {} != plain LP {lp_plain}",
                bz_r.lp_upper_bound
            );

            let s_plain = schedule_units(&p, &UnitSettings::default()).unwrap();
            let s_restr = schedule_units(&r, &UnitSettings::default()).unwrap();
            assert_eq!(s_plain.method, "exact");
            assert_eq!(s_restr.method, "exact");
            assert!(
                (s_restr.npv - s_plain.npv).abs() <= tol,
                "restricted exact NPV {} != plain exact NPV {}",
                s_restr.npv,
                s_plain.npv
            );
            for i in outside {
                assert_eq!(s_restr.period[i], UNMINED);
                assert!(s_restr.y_lp[i * t..(i + 1) * t].iter().all(|&y| y == 0.0));
            }

            // Guard: positive lower limit disables ultimate-pit restriction.
            let mut p_with_lo = p.clone();
            p_with_lo.rows[0].lower[0] = 1.0;
            let kept_lo = p_with_lo.clone().restrict_to_ultimate_pit().unwrap();
            assert_eq!(kept_lo.earliest, p_with_lo.earliest);
            assert_eq!(kept_lo.pit_slack, 0.0);

            // Guard: rising discount factor disables ultimate-pit restriction.
            let mut p_rising = p;
            p_rising.discount[t - 1] = p_rising.discount[0] + 0.1;
            let kept_rise = p_rising.clone().restrict_to_ultimate_pit().unwrap();
            assert_eq!(kept_rise.earliest, p_rising.earliest);
            assert_eq!(kept_rise.pit_slack, 0.0);
        },
    );
    assert!(
        total_dropped > 0,
        "at least one trial must drop units outside the ultimate pit"
    );
}

/// Commit `714ccd3`: Coarse-start + basis-merged (`consolidate_above = 0` and `4`) + warm-started
/// BZ LP bound matches unmerged BZ (`consolidate_above = usize::MAX`) and the direct full LP
/// across randomized DAGs with lower limits, multiple rows, infinite upper limits, and arc lags.
#[test]
fn prop_714ccd3_coarse_basis_merged_warm_started_bz_matches_full_lp() {
    run_property(
        "714ccd3_bz_basis_merge_warm_start",
        0x714c_cd32,
        48,
        |rng, trial| {
            let t = rng.range_usize(3, 5);
            let (graph, tonnes, ore, value, bench) = if trial % 2 == 0 {
                let nx = rng.range_usize(4, 7);
                let nz = rng.range_usize(2, 4);
                random_section_dag(rng, nx, nz, 0.45, 0.0)
            } else {
                let layers = rng.range_usize(3, 5);
                random_layered_dag(rng, layers, 3, 5, 0.45)
            };
            let n = tonnes.len();
            let witness = witness_schedule(rng, &graph, t);
            let mut w_mine = vec![0.0; t];
            let mut w_ore = vec![0.0; t];
            for i in 0..n {
                let p = witness[i] as usize;
                w_mine[p] += tonnes[i];
                w_ore[p] += ore[i];
            }
            let use_lower = trial % 3 == 0;
            let mine_lower = if use_lower {
                w_mine
                    .iter()
                    .map(|&u| u * rng.range_f64(0.4, 0.75))
                    .collect()
            } else {
                vec![0.0; t]
            };
            let mut rows = vec![
                SideRow {
                    name: "mining".into(),
                    q: tonnes,
                    upper: w_mine
                        .iter()
                        .map(|&u| u * rng.range_f64(1.05, 1.35) + 50.0)
                        .collect(),
                    lower: mine_lower,
                },
                SideRow {
                    name: "milling".into(),
                    q: ore,
                    upper: (0..t)
                        .map(|s| {
                            if rng.chance(0.25) {
                                f64::INFINITY
                            } else {
                                w_ore[s] * rng.range_f64(0.85, 1.3) + 100.0
                            }
                        })
                        .collect(),
                    lower: vec![0.0; t],
                },
            ];
            if trial % 4 == 0 {
                let hours: Vec<f64> = (0..n).map(|_| rng.range_f64(0.5, 4.0)).collect();
                let avg = hours.iter().sum::<f64>() / t as f64;
                rows.push(SideRow {
                    name: "hours".into(),
                    q: hours,
                    upper: vec![avg * 1.15; t],
                    lower: vec![0.0; t],
                });
            }
            let discount = non_increasing_discounts(rng, t);
            let mut p = Problem::new(graph, value, discount, rows, vec![0; n], bench).unwrap();
            if !use_lower && trial % 5 == 0 {
                let arcs: Vec<(u32, u32)> = (0..n as u32)
                    .flat_map(|i| p.graph.predecessors(i).iter().map(move |&j| (i, j)))
                    .collect();
                let lags: Vec<u32> = (0..arcs.len()).map(|_| (rng.chance(0.4)) as u32).collect();
                p = p.with_lags(&arcs, &lags).unwrap();
            }

            let lp = full_lp(&p);
            let te = TimeExpandedGraph::build(&p).unwrap();
            let tol = 1e-6 * lp.abs().max(1.0);
            for consolidate_above in [usize::MAX, 4, 0] {
                let bz = solve_bz(
                    &p,
                    &te,
                    &BzSettings {
                        rel_tol: 1e-9,
                        max_iters: 500,
                        consolidate_above,
                    },
                )
                .unwrap();
                assert!(
                    (bz.lp_upper_bound - lp).abs() <= tol,
                    "consolidate_above={consolidate_above}: UB {} vs full LP {lp}",
                    bz.lp_upper_bound
                );
                assert!(
                    (bz.master_lower_bound - lp).abs() <= tol,
                    "consolidate_above={consolidate_above}: LB {} vs full LP {lp}",
                    bz.master_lower_bound
                );
            }
        },
    );
}

// ---------------------------------------------------------------------------
// 4. Commit 58a33dd:
//    "feat(openpit): add sequenced bins for the mining direction and a contracted BZ pricing graph"
// ---------------------------------------------------------------------------

fn random_sequenced_bins(
    rng: &mut SplitMix64,
    nc: usize,
    max_bins: usize,
    t: usize,
) -> SequencedBins {
    let sizes: Vec<usize> = (0..nc).map(|_| rng.range_usize(1, max_bins + 1)).collect();
    let mut arcs = Vec::new();
    for c in 1..nc {
        for prev in 0..c {
            let prob = if prev + 1 == c {
                0.55
            } else if prev + 2 == c {
                0.25
            } else {
                0.05
            };
            if rng.chance(prob) {
                arcs.push((c as u32, prev as u32));
            }
        }
    }
    let n: usize = sizes.iter().sum();
    let tonnes: Vec<f64> = (0..n).map(|_| rng.range_f64(700.0, 1300.0)).collect();
    let value: Vec<f64> = (0..n)
        .map(|i| {
            tonnes[i]
                * if rng.chance(0.45) {
                    rng.range_f64(5.0, 16.0)
                } else {
                    rng.range_f64(-3.5, -1.0)
                }
        })
        .collect();
    let ore: Vec<f64> = (0..n)
        .map(|i| if value[i] > 0.0 { tonnes[i] } else { 0.0 })
        .collect();
    let mining = tonnes.iter().sum::<f64>() / t as f64 * rng.range_f64(0.55, 0.95);
    let rows = vec![
        SideRow {
            name: "mining".into(),
            q: tonnes,
            upper: vec![mining; t],
            lower: vec![0.0; t],
        },
        SideRow {
            name: "milling".into(),
            q: ore,
            upper: vec![0.6 * mining; t],
            lower: vec![0.0; t],
        },
    ];
    let late = rng.chance(0.5);
    let earliest: Vec<usize> = (0..nc)
        .map(|c| if late && 2 * c >= nc { 1 } else { 0 })
        .collect();
    let discount = non_increasing_discounts(rng, t);
    SequencedBins::new(&sizes, arcs, value, discount, rows, &earliest, &vec![0; nc]).unwrap()
}

/// Commit `58a33dd`: `SplitContraction` produces the exact same max-closure weight and lifted
/// closure as the uncontracted `TimeExpandedGraph`, and `solve_bz_contracted` matches
/// uncontracted `solve_bz` and the direct full LP.
#[test]
fn prop_58a33dd_split_contraction_matches_uncontracted_closure_and_bz() {
    run_property(
        "58a33dd_contracted_max_closure",
        0x58a3_3dd1,
        64,
        |rng, _| {
            let nc = rng.range_usize(4, 9);
            let max_bins = rng.range_usize(2, 7);
            let t = rng.range_usize(2, 5);
            let sb = random_sequenced_bins(rng, nc, max_bins, t);
            let te = sb.time_expanded().unwrap();
            let mut contraction = SplitContraction::new(&sb).unwrap();
            let w: Vec<f64> = (0..te.gid.len())
                .map(|_| rng.range_f64(-15.0, 15.0))
                .collect();

            let (_, want, _) =
                solve_max_closure(&te.graph, &w, SelectionRule::LowestLabel).unwrap();
            contraction.price(&te, &w);
            let (closure, got, _) = solve_max_closure(
                &contraction.graph,
                &contraction.weights,
                SelectionRule::LowestLabel,
            )
            .unwrap();
            let tol = 1e-9 * want.abs().max(1.0);
            assert!(
                (got - want).abs() <= tol,
                "contracted max-closure {got} != uncontracted {want}"
            );
            let mask = contraction.lift(&te, &closure);
            assert!(te.graph.is_closed(&mask), "lifted mask is not a closure");
            let lifted: f64 = (0..w.len()).filter(|&u| mask[u]).map(|u| w[u]).sum();
            assert!(
                (lifted - want).abs() <= tol,
                "lifted weight {lifted} != uncontracted {want}"
            );
        },
    );

    run_property("58a33dd_contracted_bz", 0x58a3_3dd2, 32, |rng, _| {
        let nc = rng.range_usize(4, 7);
        let max_bins = rng.range_usize(2, 5);
        let t = rng.range_usize(2, 5);
        let sb = random_sequenced_bins(rng, nc, max_bins, t);
        let te = sb.time_expanded().unwrap();
        let mut contraction = SplitContraction::new(&sb).unwrap();
        let settings = BzSettings {
            rel_tol: 1e-9,
            max_iters: 500,
            ..BzSettings::default()
        };
        let contracted =
            solve_bz_contracted(&sb.problem, &te, &settings, Some(&mut contraction)).unwrap();
        let uncontracted = solve_bz(&sb.problem, &te, &settings).unwrap();
        let lp = full_sequenced_lp(&sb);
        let tol = 1e-6 * lp.abs().max(1.0);
        assert!(
            (contracted.lp_upper_bound - lp).abs() <= tol,
            "contracted UB {} vs LP {lp}",
            contracted.lp_upper_bound
        );
        assert!(
            (uncontracted.lp_upper_bound - lp).abs() <= tol,
            "uncontracted UB {} vs LP {lp}",
            uncontracted.lp_upper_bound
        );
        assert!(
            (contracted.lp_upper_bound - uncontracted.lp_upper_bound).abs() <= tol,
            "contracted UB {} != uncontracted UB {}",
            contracted.lp_upper_bound,
            uncontracted.lp_upper_bound
        );
    });
}

/// Commit `58a33dd`: Every schedule from `schedule_sequenced_bins` (exact and heuristic) mines
/// a prefix of each cluster's bins in 1 or 2 consecutive periods (only leaving a suffix unmined
/// when the first period is the final horizon period `T - 1`), respects cluster precedence and
/// capacities, and stays at or below `lp_upper_bound`.
#[test]
fn prop_58a33dd_sequenced_bins_prefix_in_one_or_two_consecutive_periods() {
    run_property(
        "58a33dd_sequenced_bins_schedule",
        0x58a3_3dd3,
        32,
        |rng, trial| {
            let t = rng.range_usize(2, 5);
            let (nc, max_bins, exact_threshold) = if trial % 2 == 0 {
                (rng.range_usize(4, 7), rng.range_usize(2, 4), 2000usize)
            } else {
                (rng.range_usize(10, 18), rng.range_usize(2, 6), 0usize)
            };
            let sb = random_sequenced_bins(rng, nc, max_bins, t);
            let sched = schedule_sequenced_bins(
                &sb,
                &UnitSettings {
                    exact_threshold,
                    seed: rng.next_u64(),
                    ..UnitSettings::default()
                },
            )
            .unwrap();
            let p = &sb.problem;
            assert!(sb.feasible(&sched.period));
            assert_eq!(p.violation(&p.usage(&sched.period)), 0.0);
            let tol = 1e-6 * sched.lp_upper_bound.abs().max(1.0);
            assert!(sched.npv <= sched.lp_upper_bound + tol);

            // Independently check the bin-prefix-in-1-or-2-consecutive-periods rule per cluster.
            let mut cluster_finish = vec![UNMINED; sb.num_clusters()];
            for c in 0..sb.num_clusters() {
                let bins = &sched.period[sb.start[c]..sb.start[c + 1]];
                if bins.iter().all(|&x| x == UNMINED) {
                    continue;
                }
                let first = bins[0];
                assert!(
                    first >= p.earliest[sb.start[c]] as i32 && (first as usize) < t,
                    "cluster {c}: first bin period {first} out of range"
                );
                let mut split_at = bins.len();
                for (k, &bk) in bins.iter().enumerate() {
                    if bk != first {
                        split_at = k;
                        break;
                    }
                }
                if split_at == bins.len() {
                    cluster_finish[c] = first;
                } else {
                    let second = bins[split_at];
                    if first as usize == t - 1 {
                        assert!(
                            bins[split_at..].iter().all(|&x| x == UNMINED),
                            "cluster {c}: bins after last-period prefix must stay unmined: {bins:?}"
                        );
                    } else {
                        assert_eq!(
                            second,
                            first + 1,
                            "cluster {c}: split bins must move to consecutive period {}: {bins:?}",
                            first + 1
                        );
                        assert!(
                            bins[split_at..].iter().all(|&x| x == second),
                            "cluster {c}: cluster spanned more than 2 consecutive periods: {bins:?}"
                        );
                        cluster_finish[c] = second;
                    }
                }
                for &pred in sb.clusters.predecessors(c as u32) {
                    let pf = cluster_finish[pred as usize];
                    assert!(
                        pf >= 0 && pf <= first,
                        "cluster {c} starts in {first} before predecessor {pred} finishes in {pf}"
                    );
                }
            }
        },
    );
}

// ---------------------------------------------------------------------------
// 5. Commit df18d25:
//    "feat(openpit): add a TopoSort variant portfolio and an optimised-destinations pass"
// ---------------------------------------------------------------------------

/// Commit `df18d25`: Across randomized problems, every schedule from the 14 `TABLE3` TopoSort
/// variants, the combined portfolio, and `schedule_units` with `TABLE3` satisfies precedence,
/// capacity upper limits, and `npv <= lp_upper_bound + tol`.
#[test]
fn prop_df18d25_toposort_variant_portfolio_feasibility_and_bound() {
    run_property(
        "df18d25_toposort_variant_portfolio",
        0xdf18_d251,
        32,
        |rng, trial| {
            let t = rng.range_usize(3, 6);
            let (graph, tonnes, ore, value, bench) = if trial % 2 == 0 {
                let nx = rng.range_usize(6, 12);
                let nz = rng.range_usize(3, 6);
                random_section_dag(rng, nx, nz, 0.45, 0.0)
            } else {
                let layers = rng.range_usize(3, 5);
                random_layered_dag(rng, layers, 4, 8, 0.45)
            };
            let n = tonnes.len();
            let mine_cap = tonnes.iter().sum::<f64>() / t as f64 * rng.range_f64(0.5, 0.9);
            let ore_cap = ore.iter().sum::<f64>().max(500.0) / t as f64 * rng.range_f64(0.5, 0.9);
            let rows = vec![
                SideRow {
                    name: "mining".into(),
                    q: tonnes,
                    upper: vec![mine_cap; t],
                    lower: vec![0.0; t],
                },
                SideRow {
                    name: "milling".into(),
                    q: ore,
                    upper: vec![ore_cap; t],
                    lower: vec![0.0; t],
                },
            ];
            let discount = non_increasing_discounts(rng, t);
            let p = Problem::new(graph, value, discount, rows, vec![0; n], bench)
                .unwrap()
                .with_extraction_rows(vec![true, false])
                .unwrap();

            let te = TimeExpandedGraph::build(&p).unwrap();
            let bz = solve_bz(&p, &te, &BzSettings::default()).unwrap();
            let mut y = bz.y_lp.clone();
            clean_fractions(&p, &mut y);
            let tbar = expected_extraction_time(&y, t);
            let tol = 1e-6 * bz.lp_upper_bound.abs().max(1.0);

            let schedules = variant_schedules(&p, &y, &TABLE3, false);
            assert_eq!(schedules.len(), TABLE3.len());
            let mut best_variant_npv = f64::NEG_INFINITY;
            for (k, period) in schedules.iter().enumerate() {
                assert!(
                    p.precedence_feasible(period),
                    "variant {} broke precedence",
                    k + 1
                );
                assert_eq!(
                    p.violation(&p.usage(period)),
                    0.0,
                    "variant {} broke capacity limits",
                    k + 1
                );
                let npv = p.npv(period);
                assert!(
                    npv <= bz.lp_upper_bound + tol,
                    "variant {} npv {npv} > bound {}",
                    k + 1,
                    bz.lp_upper_bound
                );
                best_variant_npv = best_variant_npv.max(npv);
            }

            let alphas = UnitSettings::default().alpha_points;
            let (plain, _) = toposort_portfolio(&p, &y, &tbar, &alphas, &[]);
            let (portfolio, _) = toposort_portfolio(&p, &y, &tbar, &alphas, &TABLE3);
            assert!(p.precedence_feasible(&portfolio));
            assert_eq!(p.violation(&p.usage(&portfolio)), 0.0);
            let port_npv = p.npv(&portfolio);
            assert!(port_npv >= best_variant_npv.max(p.npv(&plain)) - tol);
            assert!(port_npv <= bz.lp_upper_bound + tol);

            let sched = schedule_units(
                &p,
                &UnitSettings {
                    exact_threshold: 0,
                    toposort_variants: TABLE3.to_vec(),
                    seed: rng.next_u64(),
                    ..UnitSettings::default()
                },
            )
            .unwrap();
            assert!(p.precedence_feasible(&sched.period));
            assert_eq!(p.violation(&p.usage(&sched.period)), 0.0);
            assert!(sched.npv <= sched.lp_upper_bound + 1e-6 * sched.lp_upper_bound.abs().max(1.0));
        },
    );
}

// ---------------------------------------------------------------------------
// 6. Commit fee479a:
//    "wip: checkpoint existing uncommitted work on main" — probing + diamond cuts
// ---------------------------------------------------------------------------

/// Commit `fee479a`: On randomized small DAGs with varying capacities, `cuts::tighten`
/// (capacity probing and diamond cuts) NEVER cuts off any feasible integer schedule (verified by
/// exhaustive enumeration), and satisfies `opt_npv <= tightened_lp <= probed_lp <= plain_lp`.
#[test]
fn prop_fee479a_probing_and_diamond_cuts_never_cut_feasible_schedules() {
    let mut total_raised = 0usize;
    let mut total_cuts = 0usize;
    let mut total_schedules = 0usize;

    run_property(
        "fee479a_probing_and_diamond_cuts",
        0xfee4_79a1,
        28,
        |rng, trial| {
            let t = rng.range_usize(3, 5);
            let (graph, tonnes, ore, value, bench) = if trial % 2 == 0 {
                random_section_dag(rng, 4, 3, 0.45, 0.0)
            } else {
                random_layered_dag(rng, 3, 3, 4, 0.45)
            };
            let n = tonnes.len();
            // Vary capacities across periods so window capacities differ by period.
            let mining: Vec<f64> = (0..t).map(|_| rng.range_f64(1900.0, 2900.0)).collect();
            let milling: Vec<f64> = (0..t).map(|_| rng.range_f64(1100.0, 1800.0)).collect();
            let rows = vec![
                SideRow {
                    name: "mining".into(),
                    q: tonnes,
                    upper: mining,
                    lower: vec![0.0; t],
                },
                SideRow {
                    name: "milling".into(),
                    q: ore,
                    upper: milling,
                    lower: vec![0.0; t],
                },
            ];
            let discount = non_increasing_discounts(rng, t);
            let sinking = rng.chance(0.5);
            let earliest: Vec<usize> = bench
                .iter()
                .map(|&b| if sinking { b as usize } else { 0 })
                .collect();
            let p = Problem::new(graph, value, discount, rows, earliest, bench).unwrap();

            let probed = tighten(p.clone(), true, false, None).unwrap();
            let diamond = tighten(p.clone(), false, true, None).unwrap();
            let both = tighten(p.clone(), true, true, None).unwrap();

            assert!(probed.cuts.is_empty());
            for i in 0..n {
                assert!(probed.earliest[i] >= p.earliest[i]);
                assert!(both.earliest[i] >= probed.earliest[i]);
                assert!(diamond.earliest[i] >= p.earliest[i]);
            }
            total_raised += (0..n)
                .filter(|&i| probed.earliest[i] > p.earliest[i])
                .count();
            total_cuts += both.cuts.len();

            let mut opt_npv = 0.0_f64;
            each_feasible_schedule(&p, &mut |period| {
                total_schedules += 1;
                opt_npv = opt_npv.max(p.npv(period));
                for (label, q) in [("probed", &probed), ("diamond", &diamond), ("both", &both)] {
                    for i in 0..n {
                        assert!(
                            period[i] < 0 || period[i] as usize >= q.earliest[i],
                            "{label} cut off feasible schedule: unit {i} mined in {} < earliest {}",
                            period[i],
                            q.earliest[i]
                        );
                    }
                    for c in &q.cuts {
                        let (b, a) = (period[c.unit as usize], period[c.needs as usize]);
                        assert!(
                            b < 0 || b > c.period as i32 || (0..=c.by as i32).contains(&a),
                            "{label} cut {c:?} violated by feasible schedule (unit={b}, needs={a})"
                        );
                    }
                }
            });

            let bz_bound = |q: &Problem| {
                let te = TimeExpandedGraph::build(q).unwrap();
                solve_bz(
                    q,
                    &te,
                    &BzSettings {
                        rel_tol: 1e-9,
                        max_iters: 400,
                        ..BzSettings::default()
                    },
                )
                .unwrap()
                .lp_upper_bound
            };
            let plain_lp = bz_bound(&p);
            let probed_lp = bz_bound(&probed);
            let diamond_lp = bz_bound(&diamond);
            let both_lp = bz_bound(&both);
            let tol = 1e-6 * plain_lp.abs().max(1.0);
            assert!(
                opt_npv <= both_lp + tol,
                "opt {opt_npv} > tightened LP {both_lp}"
            );
            assert!(
                opt_npv <= diamond_lp + tol,
                "opt {opt_npv} > diamond-only LP {diamond_lp}"
            );
            assert!(
                both_lp <= probed_lp + tol && probed_lp <= plain_lp + tol,
                "ordering violated: both={both_lp}, probed={probed_lp}, plain={plain_lp}"
            );
            assert!(
                diamond_lp <= plain_lp + tol,
                "diamond LP {diamond_lp} > plain LP {plain_lp}"
            );
        },
    );

    assert!(
        total_raised > 0,
        "probing must raise at least one earliest period"
    );
    assert!(total_cuts > 0, "diamond cuts must emit at least one cut");
    assert!(
        total_schedules > 1000,
        "enumeration must check many schedules"
    );
}
