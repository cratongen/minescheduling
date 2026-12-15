//! Engine checks against independent oracles: the full LP solved directly by the simplex
//! solver, and exhaustive enumeration of integer schedules.

use mineplanning_solver::{LpModel, LpStatus, Sense};
use minescheduling_core::bz::TimeExpandedGraph;
use minescheduling_core::search::{cone_moves, resequence};
use minescheduling_core::toposort::{
    expected_extraction_time, repair_upper, reverse_topological, threshold_round, toposort_round,
};
use minescheduling_core::{
    BzSettings, PrecedenceGraph, Problem, SchedulingError, SideRow, UnitSettings,
    Xoshiro256PlusPlus, schedule_units, solve_bz,
};
use rayon::prelude::*;

/// A seeded 2D section, `nx` wide and `nz` deep, with one-bench 45 degree precedence.
fn section(nx: usize, nz: usize, seed: u64, t: usize) -> Problem {
    let n = nx * nz;
    let mut rng = Xoshiro256PlusPlus::seed(seed);
    let mut unit = || (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
    let mut arcs = Vec::new();
    // Row iz = 0 is the top bench.
    for iz in 1..nz {
        for ix in 0..nx {
            for dx in [-1i64, 0, 1] {
                let jx = ix as i64 + dx;
                if (0..nx as i64).contains(&jx) {
                    arcs.push(((iz * nx + ix) as u32, ((iz - 1) * nx + jx as usize) as u32));
                }
            }
        }
    }
    let graph = PrecedenceGraph::from_arcs(n as u32, arcs).unwrap();
    let tonnes: Vec<f64> = (0..n).map(|_| 900.0 + 200.0 * unit()).collect();
    let value: Vec<f64> = (0..n)
        .map(|i| {
            tonnes[i]
                * (if unit() < 0.4 {
                    6.0 + 10.0 * unit()
                } else {
                    -2.0
                })
        })
        .collect();
    let ore: Vec<f64> = (0..n)
        .map(|i| if value[i] > 0.0 { tonnes[i] } else { 0.0 })
        .collect();
    let discount: Vec<f64> = (1..=t).map(|k| 1.1f64.powi(-(k as i32))).collect();
    let rows = vec![
        SideRow {
            name: "mining".into(),
            q: tonnes,
            upper: vec![3200.0; t],
            lower: vec![0.0; t],
        },
        SideRow {
            name: "milling".into(),
            q: ore,
            upper: vec![1500.0; t],
            lower: vec![0.0; t],
        },
    ];
    let bench = (0..n).map(|i| (i / nx) as i64).collect();
    Problem::new(graph, value, discount, rows, vec![0; n], bench).unwrap()
}

/// The cumulative LP built in full and solved by the simplex solver.
fn full_lp(p: &Problem) -> f64 {
    let (n, t) = (p.n(), p.t());
    let mut lp = LpModel::new(Sense::Maximize);
    for i in 0..n {
        for s in 0..t {
            lp.add_col(p.cumulative_coefficient(i, s), 0.0, 1.0)
                .unwrap();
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

/// Best NPV over every precedence- and capacity-feasible integer schedule, by depth-first
/// enumeration of period assignments in topological order.
fn brute_force(p: &Problem) -> f64 {
    fn go(p: &Problem, k: usize, period: &mut Vec<i32>, used: &mut Vec<f64>, best: &mut f64) {
        let t = p.t();
        if k == p.n() {
            *best = best.max(p.npv(period));
            return;
        }
        let i = p.order[k] as usize;
        let earliest = p
            .graph
            .predecessors(i as u32)
            .iter()
            .map(|&j| period[j as usize])
            .max()
            .unwrap_or(0);
        let mut options = vec![-1];
        if p.graph
            .predecessors(i as u32)
            .iter()
            .all(|&j| period[j as usize] >= 0)
        {
            options.extend(earliest.max(0)..t as i32);
        }
        for o in options {
            let fits = o < 0
                || p.rows.iter().enumerate().all(|(r, row)| {
                    used[r * t + o as usize] + row.q[i] <= row.upper[o as usize] + 1e-9
                });
            if !fits {
                continue;
            }
            period[i] = o;
            if o >= 0 {
                for (r, row) in p.rows.iter().enumerate() {
                    used[r * t + o as usize] += row.q[i];
                }
            }
            go(p, k + 1, period, used, best);
            if o >= 0 {
                for (r, row) in p.rows.iter().enumerate() {
                    used[r * t + o as usize] -= row.q[i];
                }
            }
            period[i] = -1;
        }
    }
    let mut best = f64::NEG_INFINITY;
    go(
        p,
        0,
        &mut vec![-1; p.n()],
        &mut vec![0.0; p.rows.len() * p.t()],
        &mut best,
    );
    best
}

#[test]
fn bz_bound_matches_the_full_lp() {
    for seed in 0..6 {
        let p = section(6, 3, seed, 3);
        let te = TimeExpandedGraph::build(&p).unwrap();
        let bz = solve_bz(
            &p,
            &te,
            &BzSettings {
                rel_tol: 1e-9,
                max_iters: 500,
                ..BzSettings::default()
            },
        )
        .unwrap();
        let lp = full_lp(&p);
        let tol = 1e-6 * lp.abs().max(1.0);
        assert!(
            bz.lp_upper_bound >= lp - tol,
            "seed {seed}: UB {} < LP {lp}",
            bz.lp_upper_bound
        );
        assert!(
            bz.master_lower_bound <= lp + tol,
            "seed {seed}: LB {} > LP {lp}",
            bz.master_lower_bound
        );
        assert!(
            (bz.lp_upper_bound - lp).abs() <= tol,
            "seed {seed}: UB {} vs LP {lp}",
            bz.lp_upper_bound
        );
    }
}

fn bz_bounds(p: &Problem) -> (f64, f64) {
    let te = TimeExpandedGraph::build(p).unwrap();
    // A partition that is never merged, and one merged after every iteration that can be.
    let [kept, merged] = [usize::MAX, 0].map(|consolidate_above| {
        let settings = BzSettings {
            rel_tol: 1e-9,
            max_iters: 500,
            consolidate_above,
        };
        let bz = solve_bz(p, &te, &settings).unwrap();
        assert!(bz.iterations < settings.max_iters);
        bz
    });
    (
        kept.master_lower_bound.min(merged.master_lower_bound),
        kept.lp_upper_bound.max(merged.lp_upper_bound),
    )
}

/// Lower limits, a third resource, and arc lags, alone and together.
#[test]
fn bz_bound_matches_the_full_lp_on_constrained_instances() {
    for seed in 0..6 {
        for case in 0..4 {
            let mut p = section(6, 3, 40 + seed, 4);
            if case != 1 {
                p.rows[0].lower = vec![1800.0, 1500.0, 0.0, 900.0];
            }
            if case != 0 {
                let q = (0..p.n()).map(|i| ((i * 7 + 3) % 5) as f64).collect();
                p.rows.push(SideRow {
                    name: "hours".into(),
                    q,
                    upper: vec![7.0, f64::INFINITY, 6.0, 5.0],
                    lower: vec![0.0; 4],
                });
            }
            if case == 3 {
                let arcs: Vec<(u32, u32)> = (0..p.n() as u32)
                    .flat_map(|i| p.graph.predecessors(i).iter().map(move |&j| (i, j)))
                    .collect();
                let lags: Vec<u32> = (0..arcs.len() as u32).map(|k| k % 2).collect();
                p = p.with_lags(&arcs, &lags).unwrap();
                p.rows[0].lower = vec![900.0, 0.0, 0.0, 0.0];
            }
            let lp = full_lp(&p);
            let (lb, ub) = bz_bounds(&p);
            let tol = 1e-6 * lp.abs().max(1.0);
            assert!(
                (ub - lp).abs() <= tol && (lb - lp).abs() <= tol,
                "seed {seed} case {case}: LB {lb}, UB {ub}, LP {lp}"
            );
        }
    }
}

#[test]
fn ultimate_pit_restriction_keeps_the_lp_and_the_integer_optimum() {
    let mut dropped = 0;
    for seed in 0..8 {
        let mut p = section(4, 3, 200 + seed, 3);
        for v in &mut p.value {
            *v -= 1500.0;
        }
        let lp = full_lp(&p);
        let opt = brute_force(&p);
        let r = p.clone().restrict_to_ultimate_pit().unwrap();
        let outside: Vec<usize> = (0..r.n()).filter(|&i| r.earliest[i] >= r.t()).collect();
        dropped += outside.len();
        let tol = 1e-6 * lp.abs().max(1.0);
        for q in [&p, &r] {
            let (lb, ub) = bz_bounds(q);
            assert!(
                (ub - lp).abs() <= tol && (lb - lp).abs() <= tol,
                "seed {seed}: LB {lb}, UB {ub}, LP {lp}"
            );
        }
        // Periods and fractions keep the index of every unit.
        let s = schedule_units(&r, &UnitSettings::default()).unwrap();
        assert!(
            (s.npv - opt).abs() <= tol,
            "seed {seed}: {} vs {opt}",
            s.npv
        );
        assert!(s.lp_upper_bound >= opt - tol);
        assert_eq!((s.period.len(), s.y_lp.len()), (p.n(), p.n() * p.t()));
        assert!(p.precedence_feasible(&s.period));
        for i in outside {
            assert_eq!(s.period[i], -1);
            assert!(s.y_lp[i * 3..i * 3 + 3].iter().all(|&y| y == 0.0));
        }

        // A lower limit can force units from outside the pit.
        p.rows[0].lower[0] = 1.0;
        let kept = p.clone().restrict_to_ultimate_pit().unwrap();
        assert_eq!((kept.earliest, kept.pit_slack), (p.earliest, 0.0));
    }
    assert!(dropped > 0, "no seed has a unit outside the ultimate pit");
}

#[test]
fn exact_and_heuristic_paths_against_enumeration() {
    for seed in 0..5 {
        let p = section(4, 3, 100 + seed, 3);
        let opt = brute_force(&p);
        let exact = schedule_units(&p, &UnitSettings::default()).unwrap();
        let heur = schedule_units(
            &p,
            &UnitSettings {
                exact_threshold: 0,
                ..UnitSettings::default()
            },
        )
        .unwrap();
        let tol = 1e-7 * opt.abs().max(1.0);
        assert_eq!(exact.method, "exact");
        assert!(
            (exact.npv - opt).abs() <= tol,
            "seed {seed}: exact {} vs {opt}",
            exact.npv
        );
        assert!(
            heur.npv <= opt + tol,
            "seed {seed}: heuristic {} above {opt}",
            heur.npv
        );
        assert!(
            opt <= exact.lp_upper_bound + tol,
            "seed {seed}: optimum above the LP bound"
        );
        for s in [&exact, &heur] {
            assert!(p.precedence_feasible(&s.period));
            assert_eq!(p.violation(&p.usage(&s.period)), 0.0);
        }
    }
}

#[test]
fn schedules_repeat_bit_for_bit() {
    // The second one only gets a schedule from the seeded restarts.
    for p in [section(7, 4, 9, 4), limited_section(10, 5, 3, 4, 0.8)] {
        repeats_bit_for_bit(&p);
    }
}

fn repeats_bit_for_bit(p: &Problem) {
    let s = UnitSettings {
        exact_threshold: 0,
        ..UnitSettings::default()
    };
    let a = schedule_units(p, &s).unwrap();
    let one_thread = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    for b in [
        schedule_units(p, &s).unwrap(),
        one_thread.install(|| schedule_units(p, &s)).unwrap(),
    ] {
        assert_eq!(a.period, b.period);
        assert_eq!(a.npv.to_bits(), b.npv.to_bits());
        assert_eq!(a.lp_upper_bound.to_bits(), b.lp_upper_bound.to_bits());
    }
}

/// Every stage of the integer phase keeps precedence and the limits, never lowers the NPV,
/// and keeps the usage it maintains equal to the one of the schedule.
#[test]
fn integer_stages_stay_feasible_and_only_improve() {
    for seed in 0..8 {
        let p = section(12, 5, 40 + seed, 5);
        let (n, tt) = (p.n(), p.t());
        // One cell mined in equal shares: every unit has the same expected time.
        let y: Vec<f64> = (0..n * tt)
            .map(|k| (k % tt + 1) as f64 / tt as f64)
            .collect();
        let tbar = expected_extraction_time(&y, tt);
        let thresholds = {
            let reverse = reverse_topological(&p, &tbar);
            let mut period = threshold_round(&p, &y, 0.5);
            repair_upper(&p, &mut period, &reverse);
            p.npv(&period)
        };
        let (mut period, _) = toposort_round(&p, &y, &tbar, &[0.5]);
        let mut usage = p.usage(&period);
        let mut npv = p.npv(&period);
        assert!(
            npv >= thresholds,
            "seed {seed}: the portfolio lost to a threshold"
        );
        for stage in 0..3 {
            if stage == 1 {
                resequence(&p, &mut period, &mut usage, &vec![true; n], &tbar, seed);
            } else {
                cone_moves(&p, &mut period, &mut usage);
            }
            assert!(p.precedence_feasible(&period), "seed {seed} stage {stage}");
            let fresh = p.usage(&period);
            assert_eq!(p.violation(&fresh), 0.0, "seed {seed} stage {stage}");
            for (a, b) in usage.iter().zip(&fresh) {
                assert!((a - b).abs() <= 1e-9 * b.abs().max(1.0));
            }
            let now = p.npv(&period);
            assert!(now >= npv - 1e-9 * npv.abs(), "seed {seed} stage {stage}");
            npv = now;
        }
    }
}

/// With every unit tied in expected time, the portfolio has to beat the bench by bench order
/// that a tie-break by depth gives.
#[test]
fn cone_orders_break_ties_of_the_expected_time() {
    let p = section(40, 8, 3, 8);
    let tt = p.t();
    let y: Vec<f64> = (0..p.n() * tt)
        .map(|k| (k % tt + 1) as f64 / tt as f64)
        .collect();
    let tbar = expected_extraction_time(&y, tt);
    let mut by_bench = threshold_round(&p, &y, 1e-9);
    repair_upper(&p, &mut by_bench, &reverse_topological(&p, &tbar));
    let (period, threshold) = toposort_round(&p, &y, &tbar, &[0.5]);
    assert_eq!(threshold, 0.0);
    assert!(p.npv(&period) > p.npv(&by_bench).max(0.0));
}

#[test]
fn memory_budget_is_checked_before_allocating() {
    let p = section(4, 3, 1, 3);
    let err = schedule_units(
        &p,
        &UnitSettings {
            max_memory_bytes: Some(1000),
            ..UnitSettings::default()
        },
    )
    .unwrap_err();
    assert!(err.to_string().contains("max_memory_bytes"), "{err}");
}

/// A section whose two rows hold 90% of the tonnes and of the ore, spread evenly over the
/// periods, with lower limits at `lo` of the upper ones.
fn limited_section(nx: usize, nz: usize, seed: u64, t: usize, lo: f64) -> Problem {
    let mut p = section(nx, nz, seed, t);
    for row in &mut p.rows {
        let cap = row.q.iter().sum::<f64>() / t as f64 * 0.9;
        row.upper = vec![cap; t];
        row.lower = vec![lo * cap; t];
    }
    p
}

/// Whether any integer schedule of a section meets every limit. A closed pit is a depth per
/// column, neighbours at most one bench apart, so a schedule is a chain of nested pits.
fn schedule_exists(p: &Problem, nx: usize, nz: usize) -> bool {
    fn pits(nx: usize, nz: usize, depth: &mut Vec<usize>, out: &mut Vec<u128>) {
        if depth.len() == nx {
            let units = (0..nx).flat_map(|x| (0..depth[x]).map(move |z| z * nx + x));
            out.push(units.fold(0, |pit, i| pit | 1 << i));
            return;
        }
        let (a, b) = depth
            .last()
            .map_or((0, nz), |&d| (d.saturating_sub(1), (d + 1).min(nz)));
        for d in a..=b {
            depth.push(d);
            pits(nx, nz, depth, out);
            depth.pop();
        }
    }
    let mut all = Vec::new();
    pits(nx, nz, &mut Vec::new(), &mut all);
    let mut all: Vec<(Vec<f64>, u128)> = all
        .into_iter()
        .map(|pit| {
            let used = |row: &SideRow| {
                let mined = (0..p.n()).filter(|&i| pit >> i & 1 == 1);
                mined.map(|i| row.q[i]).sum()
            };
            (p.rows.iter().map(used).collect(), pit)
        })
        .collect();
    all.sort_by(|a, b| a.0[0].total_cmp(&b.0[0]));
    let mut reached = vec![0];
    for t in 0..p.t() {
        let most = p.rows[0].upper[t] * (1.0 + 1e-6);
        reached = (0..all.len())
            .filter(|&b| {
                let (after, pit) = &all[b];
                let from = reached.partition_point(|&a: &usize| all[a].0[0] < after[0] - most);
                reached[from..]
                    .iter()
                    .map(|&a| &all[a])
                    .take_while(|(before, _)| before[0] <= after[0])
                    .any(|(before, inner)| {
                        inner & !pit == 0
                            && (0..after.len())
                                .all(|r| p.row_violation(r, t, after[r] - before[r]) == 0.0)
                    })
            })
            .collect();
    }
    !reached.is_empty()
}

/// Two hundred sections with lower limits at 60 to 90% of the upper ones: the heuristic path
/// finds a schedule wherever enumeration finds one, and the moves that raise the NPV keep it
/// within the limits.
#[test]
fn heuristic_meets_lower_limits_wherever_a_schedule_exists() {
    let sizes = [(6, 4, 3), (7, 4, 3), (8, 4, 4), (9, 5, 4), (10, 5, 4)];
    let cases: Vec<_> = sizes
        .into_iter()
        .flat_map(|size| [0.6, 0.7, 0.8, 0.9].map(|lo| (size, lo)))
        .flat_map(|(size, lo)| (0..10).map(move |seed| (size, lo, seed)))
        .collect();
    let heuristic = UnitSettings {
        exact_threshold: 0,
        ..UnitSettings::default()
    };
    let solved: Vec<bool> = cases
        .par_iter()
        .map(|&((nx, nz, t), lo, seed)| {
            let case = format!("{nx}x{nz}x{t} at {lo}, seed {seed}");
            let p = limited_section(nx, nz, seed, t, lo);
            let s = match schedule_units(&p, &heuristic) {
                Ok(s) => s,
                Err(SchedulingError::InfeasibleSchedule { .. }) => {
                    assert!(!schedule_exists(&p, nx, nz), "{case}: a schedule exists");
                    return false;
                }
                Err(e) => panic!("{case}: {e}"),
            };
            assert!(p.precedence_feasible(&s.period), "{case}");
            assert!(s.npv <= s.lp_upper_bound * (1.0 + 1e-9), "{case}");
            let (mut period, mut usage) = (s.period.clone(), p.usage(&s.period));
            assert_eq!(p.violation(&usage), 0.0, "{case}");
            cone_moves(&p, &mut period, &mut usage);
            resequence(
                &p,
                &mut period,
                &mut usage,
                &vec![true; p.n()],
                &s.tbar,
                seed,
            );
            assert_eq!(p.violation(&p.usage(&period)), 0.0, "{case}");
            assert!(p.npv(&period) >= s.npv - 1e-9 * s.npv.abs(), "{case}");
            true
        })
        .collect();
    let (feasible, all) = (solved.iter().filter(|&&s| s).count(), solved.len());
    assert!(all == 200 && feasible > 100 && feasible < all, "{feasible}");
    // Solved before the cone orders, lost by the first version of them.
    let lost = cases.iter().position(|&c| c == ((10, 5, 4), 0.8, 3));
    assert!(solved[lost.unwrap()]);
}
