//! Capacity probing and Diamond cuts on seeded sections: every schedule within the limits
//! meets them, so the LP bound they tighten stays above the best integer schedule.

use minescheduling_core::bz::TimeExpandedGraph;
use minescheduling_core::cuts::tighten;
use minescheduling_core::{
    BzSettings, PrecedenceGraph, Problem, SideRow, UnitSettings, Xoshiro256PlusPlus,
    schedule_units, solve_bz,
};

const NX: usize = 4;
const NZ: usize = 3;
const T: usize = 4;

/// A seeded 4 x 3 section with 45 degree walls, a mining row that takes about two blocks a
/// period and a milling row. With `sinking` a bench opens one period after the bench above.
fn section(seed: u64, sinking: bool) -> Problem {
    let n = NX * NZ;
    let mut rng = Xoshiro256PlusPlus::seed(seed);
    let mut unit = || (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
    let mut arcs = Vec::new();
    for iz in 1..NZ {
        for ix in 0..NX {
            for jx in ix.saturating_sub(1)..(ix + 2).min(NX) {
                arcs.push(((iz * NX + ix) as u32, ((iz - 1) * NX + jx) as u32));
            }
        }
    }
    let graph = PrecedenceGraph::from_arcs(n as u32, arcs).unwrap();
    let tonnes: Vec<f64> = (0..n).map(|_| 900.0 + 200.0 * unit()).collect();
    let value: Vec<f64> = (0..n)
        .map(|i| {
            let ore = unit() < 0.3 + 0.2 * (i / NX) as f64;
            tonnes[i] * if ore { 6.0 + 10.0 * unit() } else { -2.0 }
        })
        .collect();
    let ore: Vec<f64> = (0..n)
        .map(|i| if value[i] > 0.0 { tonnes[i] } else { 0.0 })
        .collect();
    // The mining limit varies by period, so a window's room depends on where it sits.
    let mining: Vec<f64> = (0..T).map(|t| 2300.0 + 500.0 * (t % 2) as f64).collect();
    let rows = vec![
        SideRow {
            name: "mining".into(),
            q: tonnes,
            upper: mining,
            lower: vec![0.0; T],
        },
        SideRow {
            name: "milling".into(),
            q: ore,
            upper: vec![1500.0; T],
            lower: vec![0.0; T],
        },
    ];
    let discount = (1..=T).map(|k| 1.1f64.powi(-(k as i32))).collect();
    let bench: Vec<i64> = (0..n).map(|i| (i / NX) as i64).collect();
    let earliest = (0..n).map(|i| if sinking { i / NX } else { 0 }).collect();
    Problem::new(graph, value, discount, rows, earliest, bench).unwrap()
}

/// Calls `visit` on every schedule that meets precedence, the earliest periods and the upper
/// limits of `p`, by depth-first assignment in topological order.
fn each_schedule(p: &Problem, visit: &mut impl FnMut(&[i32])) {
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
                period[i] = -1;
                for r in 0..p.rows.len() {
                    used[r * tt + t] -= p.rows[r].q[i];
                }
            }
        }
    }
    let mut period = vec![-1; p.n()];
    let mut used = vec![0.0; p.rows.len() * p.t()];
    go(p, 0, &mut period, &mut used, visit);
}

fn bound(p: &Problem) -> f64 {
    let te = TimeExpandedGraph::build(p).unwrap();
    let settings = BzSettings {
        rel_tol: 1e-9,
        ..BzSettings::default()
    };
    solve_bz(p, &te, &settings).unwrap().lp_upper_bound
}

#[test]
fn every_schedule_within_the_limits_meets_probing_and_the_diamond_cuts() {
    let (mut raised, mut cut_count, mut schedules) = (0usize, 0usize, 0usize);
    for seed in 0..6 {
        for sinking in [false, true] {
            let p = section(seed, sinking);
            let probed = tighten(p.clone(), true, false, None).unwrap();
            let cut = tighten(p.clone(), true, true, None).unwrap();
            let alone = tighten(p.clone(), false, true, None).unwrap();
            assert!(probed.cuts.is_empty());
            for i in 0..p.n() {
                assert!(probed.earliest[i] >= p.earliest[i]);
                assert!(cut.earliest[i] >= probed.earliest[i]);
                assert!(alone.earliest[i] >= p.earliest[i]);
            }
            raised += (0..p.n())
                .filter(|&i| probed.earliest[i] > p.earliest[i])
                .count();
            cut_count += cut.cuts.len();
            each_schedule(&p, &mut |period| {
                schedules += 1;
                for q in [&probed, &cut, &alone] {
                    for i in 0..p.n() {
                        assert!(
                            period[i] < 0 || period[i] as usize >= q.earliest[i],
                            "seed {seed}: unit {i} is mined in {} before {}",
                            period[i],
                            q.earliest[i]
                        );
                    }
                    for c in &q.cuts {
                        let (b, a) = (period[c.unit as usize], period[c.needs as usize]);
                        assert!(
                            b < 0 || b > c.period as i32 || (0..=c.by as i32).contains(&a),
                            "seed {seed}: {c:?} is broken by periods {b} and {a}"
                        );
                    }
                }
            });
        }
    }
    assert!(raised > 0 && cut_count > 0 && schedules > 1000);
}

#[test]
fn tightened_bounds_stay_above_the_best_schedule_and_do_not_rise() {
    let mut tighter = 0;
    for seed in 0..6 {
        for sinking in [false, true] {
            let p = section(seed, sinking);
            let mut best = 0.0f64;
            each_schedule(&p, &mut |period| best = best.max(p.npv(period)));
            let plain = bound(&p);
            let probed = bound(&tighten(p.clone(), true, false, None).unwrap());
            let cut = bound(&tighten(p.clone(), true, true, None).unwrap());
            let tol = 1e-6 * plain.abs().max(1.0);
            assert!(
                best <= cut + tol,
                "seed {seed}: cut bound {cut} under {best}"
            );
            assert!(
                best <= probed + tol,
                "seed {seed}: probed bound {probed} under {best}"
            );
            assert!(cut <= probed + tol && probed <= plain + tol);
            if cut < plain - 1e-3 * plain.abs().max(1.0) {
                tighter += 1;
            }
        }
    }
    assert!(tighter > 0, "no section had its bound tightened");
}

#[test]
fn schedules_with_probing_and_cuts_are_optimal_under_a_tighter_bound() {
    for seed in 0..4 {
        let p = section(seed, true);
        let mut best = 0.0f64;
        each_schedule(&p, &mut |period| best = best.max(p.npv(period)));
        let plain = schedule_units(&p, &UnitSettings::default()).unwrap();
        let tight = schedule_units(
            &p,
            &UnitSettings {
                capacity_probing: true,
                diamond_cuts: true,
                ..UnitSettings::default()
            },
        )
        .unwrap();
        let tol = 1e-6 * best.abs().max(1.0);
        assert!(p.precedence_feasible(&tight.period));
        assert_eq!(p.violation(&p.usage(&tight.period)), 0.0);
        assert_eq!(tight.method, "exact");
        assert!((tight.npv - best).abs() <= tol && (plain.npv - best).abs() <= tol);
        assert!(tight.npv <= tight.lp_upper_bound + tol);
        assert!(tight.lp_upper_bound <= plain.lp_upper_bound + tol);
    }
}

#[test]
fn diamond_cuts_check_the_memory_budget_first() {
    let p = section(0, false);
    let err = tighten(p, false, true, Some(8)).unwrap_err();
    assert!(err.to_string().contains("Diamond cuts"), "{err}");
}
