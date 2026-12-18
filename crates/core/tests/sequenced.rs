//! Sequenced bins against independent oracles: the uncontracted LP solved directly by the
//! simplex solver, the maximum closure of the uncontracted time-expanded graph, and
//! enumeration of the integer schedules cluster by cluster.

use mineplanning_solver::pseudoflow::solve_max_closure;
use mineplanning_solver::{LpModel, LpStatus, SelectionRule, Sense};
use minescheduling_core::{
    BzSettings, PrecedenceGraph, Problem, SchedulingError, SequencedBins, SideRow,
    SplitContraction, UnitSettings, Xoshiro256PlusPlus, schedule_sequenced_bins, schedule_units,
    solve_bz, solve_bz_contracted,
};

/// Seeded clusters of 1 to `max_bins` bins. Cluster `c` needs `c - 1` or `c - 2` now and then,
/// and the later half opens one period late when `late`.
fn instance(seed: u64, nc: usize, max_bins: usize, t: usize, late: bool) -> SequencedBins {
    sized(seed, nc, max_bins, t, late, 2600.0)
}

/// As `instance`, with `mining` tonnes of mining a period and 0.6 of it of milling.
fn sized(
    seed: u64,
    nc: usize,
    max_bins: usize,
    t: usize,
    late: bool,
    mining: f64,
) -> SequencedBins {
    let mut rng = Xoshiro256PlusPlus::seed(seed);
    let mut unit = || (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
    let sizes: Vec<usize> = (0..nc)
        .map(|_| 1 + (unit() * max_bins as f64) as usize)
        .collect();
    let mut arcs = Vec::new();
    for c in 1..nc {
        if unit() < 0.6 {
            arcs.push((c as u32, c as u32 - 1));
        }
        if c >= 2 && unit() < 0.3 {
            arcs.push((c as u32, c as u32 - 2));
        }
    }
    let n: usize = sizes.iter().sum();
    let tonnes: Vec<f64> = (0..n).map(|_| 900.0 + 200.0 * unit()).collect();
    let value: Vec<f64> = (0..n)
        .map(|i| {
            tonnes[i]
                * (if unit() < 0.45 {
                    6.0 + 10.0 * unit()
                } else {
                    -2.0
                })
        })
        .collect();
    let ore: Vec<f64> = (0..n)
        .map(|i| if value[i] > 0.0 { tonnes[i] } else { 0.0 })
        .collect();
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
    let earliest: Vec<usize> = (0..nc).map(|c| (late && 2 * c >= nc) as usize).collect();
    SequencedBins::new(
        &sizes,
        arcs,
        value,
        (1..=t).map(|k| 1.1f64.powi(-(k as i32))).collect(),
        rows,
        &earliest,
        &vec![0; nc],
    )
    .unwrap()
}

/// The uncontracted LP: one column per bin and period, the precedence rows of the bins, the
/// two-period rows, and the side rows.
fn full_lp(sb: &SequencedBins) -> f64 {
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
        for s in 0..t - 1 {
            if first != last {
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

/// Best NPV over every integer schedule, cluster by cluster: a cluster stays, goes whole into
/// one period, or puts a prefix of its bins in a period and the rest in the next one (nothing,
/// after the last period). It starts once the clusters it needs are finished.
fn brute_force(sb: &SequencedBins) -> f64 {
    struct Search<'a> {
        sb: &'a SequencedBins,
        order: Vec<usize>,
        finish: Vec<i32>,
        used: Vec<f64>,
        best: f64,
    }
    impl Search<'_> {
        /// Adds `sign` times the bins `bins` to period `s`; false when a row overflows.
        fn put(&mut self, bins: std::ops::Range<usize>, s: usize, sign: f64) -> bool {
            let p = &self.sb.problem;
            let t = p.t();
            let mut ok = true;
            for (r, row) in p.rows.iter().enumerate() {
                let q: f64 = bins.clone().map(|i| row.q[i]).sum();
                self.used[r * t + s] += sign * q;
                ok &= self.used[r * t + s] <= row.upper[s] + 1e-6;
            }
            ok
        }

        fn go(&mut self, k: usize, npv: f64) {
            let p = &self.sb.problem;
            let t = p.t();
            if k == self.order.len() {
                self.best = self.best.max(npv);
                return;
            }
            let c = self.order[k];
            let (a, b) = (self.sb.start[c], self.sb.start[c + 1]);
            self.go(k + 1, npv);
            let needs = self.sb.clusters.predecessors(c as u32);
            if needs.iter().any(|&d| self.finish[d as usize] < 0) {
                return;
            }
            let ready = needs
                .iter()
                .map(|&d| self.finish[d as usize] as usize)
                .fold(p.earliest[a], usize::max);
            let worth = |bins: std::ops::Range<usize>, s: usize| -> f64 {
                bins.map(|i| p.discount[s] * p.value[i]).sum()
            };
            for s in ready..t {
                for cut in a + 1..=b {
                    let mut ok = self.put(a..cut, s, 1.0);
                    let mut gain = worth(a..cut, s);
                    let tail = cut < b && s + 1 < t;
                    if tail {
                        ok &= self.put(cut..b, s + 1, 1.0);
                        gain += worth(cut..b, s + 1);
                    }
                    if ok {
                        if cut == b {
                            self.finish[c] = s as i32;
                        } else if tail {
                            self.finish[c] = s as i32 + 1;
                        }
                        self.go(k + 1, npv + gain);
                        self.finish[c] = -1;
                    }
                    self.put(a..cut, s, -1.0);
                    if tail {
                        self.put(cut..b, s + 1, -1.0);
                    }
                }
            }
        }
    }
    let p = &sb.problem;
    let first: Vec<usize> = sb.start[..sb.num_clusters()].to_vec();
    let order = p
        .order
        .iter()
        .filter_map(|&u| first.binary_search(&(u as usize)).ok())
        .collect();
    let mut search = Search {
        sb,
        order,
        finish: vec![-1; sb.num_clusters()],
        used: vec![0.0; p.rows.len() * p.t()],
        best: f64::NEG_INFINITY,
    };
    search.go(0, 0.0);
    search.best
}

fn tight() -> BzSettings {
    BzSettings {
        rel_tol: 1e-9,
        max_iters: 500,
        ..BzSettings::default()
    }
}

#[test]
fn pricing_graph_has_two_nodes_per_cluster_and_period() {
    let t = 4;
    let sb = SequencedBins::new(
        &[4, 2, 1, 3],
        vec![(1, 0), (3, 1)],
        vec![1.0; 10],
        vec![1.0; t],
        Vec::new(),
        &[0, 0, 0, 1],
        &[0; 4],
    )
    .unwrap();
    let te = sb.time_expanded().unwrap();
    let contraction = SplitContraction::new(&sb).unwrap();
    // The cluster of one bin has one node per period, and cluster 3 opens in period 1.
    assert_eq!(contraction.graph.n_nodes(), 2 * 4 + 2 * 4 + 4 + 2 * 3);
    assert_eq!(te.graph.n_nodes(), 4 * 4 + 2 * 4 + 4 + 3 * 3);
}

#[test]
fn contracted_closure_weighs_what_the_uncontracted_closure_weighs() {
    for seed in 0..40 {
        let sb = instance(seed, 7, 6, 4, seed % 2 == 0);
        let te = sb.time_expanded().unwrap();
        let mut contraction = SplitContraction::new(&sb).unwrap();
        let mut rng = Xoshiro256PlusPlus::seed(900 + seed);
        let w: Vec<f64> = (0..te.gid.len())
            .map(|_| (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64 * 20.0 - 11.0)
            .collect();
        let (_, want, _) = solve_max_closure(&te.graph, &w, SelectionRule::LowestLabel).unwrap();
        contraction.price(&te, &w);
        let (closure, got, _) = solve_max_closure(
            &contraction.graph,
            &contraction.weights,
            SelectionRule::LowestLabel,
        )
        .unwrap();
        assert!(
            (got - want).abs() <= 1e-9 * want.abs().max(1.0),
            "seed {seed}: contracted {got}, uncontracted {want}"
        );
        let mask = contraction.lift(&te, &closure);
        assert!(
            te.graph.is_closed(&mask),
            "seed {seed}: the lift is not a closure"
        );
        let lifted: f64 = (0..w.len()).filter(|&u| mask[u]).map(|u| w[u]).sum();
        assert!((lifted - want).abs() <= 1e-9 * want.abs().max(1.0));
    }
}

#[test]
fn contracted_bz_matches_the_uncontracted_bz_and_the_full_lp() {
    for seed in 0..12 {
        let sb = instance(seed, 6, 5, 4, seed % 3 == 0);
        let p = &sb.problem;
        let te = sb.time_expanded().unwrap();
        let mut contraction = SplitContraction::new(&sb).unwrap();
        let contracted = solve_bz_contracted(p, &te, &tight(), Some(&mut contraction)).unwrap();
        let plain = solve_bz(p, &te, &tight()).unwrap();
        let lp = full_lp(&sb);
        let tol = 1e-6 * lp.abs().max(1.0);
        for (name, bz) in [("contracted", &contracted), ("uncontracted", &plain)] {
            assert!(
                (bz.lp_upper_bound - lp).abs() <= tol,
                "seed {seed}: {name} bound {} against LP {lp}",
                bz.lp_upper_bound
            );
            assert!(bz.master_lower_bound <= lp + tol && bz.master_lower_bound >= lp - tol);
        }
    }
}

#[test]
fn exact_schedule_matches_enumeration_and_stays_under_the_bound() {
    for seed in 0..10 {
        let sb = instance(seed, 5, 4, 3, seed % 4 == 0);
        let s = schedule_sequenced_bins(&sb, &UnitSettings::default()).unwrap();
        assert_eq!(s.method, "exact", "seed {seed}");
        assert!(sb.feasible(&s.period));
        let best = brute_force(&sb);
        assert!(
            (s.npv - best).abs() <= 1e-6 * best.abs().max(1.0),
            "seed {seed}: schedule {} against enumeration {best}",
            s.npv
        );
        assert!(s.npv <= s.lp_upper_bound + 1e-6 * s.lp_upper_bound.abs().max(1.0));
        assert!(s.lp_upper_bound <= full_lp(&sb) * (1.0 + 2e-6) + 1e-6);
    }
}

#[test]
fn list_schedules_are_feasible_and_under_the_bound() {
    let heuristic = UnitSettings {
        exact_threshold: 0,
        ..UnitSettings::default()
    };
    for seed in 0..10 {
        let sb = sized(100 + seed, 40, 6, 8, seed % 2 == 0, 9000.0);
        let p = &sb.problem;
        let s = schedule_sequenced_bins(&sb, &heuristic).unwrap();
        assert_eq!(s.method, "heuristic");
        assert!(sb.feasible(&s.period), "seed {seed}");
        assert_eq!(p.violation(&p.usage(&s.period)), 0.0);
        assert!(
            s.npv > 0.0,
            "seed {seed}: the list schedule mines nothing of value"
        );
        assert!(s.npv <= s.lp_upper_bound + 1e-6 * s.lp_upper_bound.abs().max(1.0));
        assert_eq!(s, schedule_sequenced_bins(&sb, &heuristic).unwrap());
    }
}

#[test]
fn feasible_means_a_prefix_now_and_the_rest_next_period() {
    let sb = SequencedBins::new(
        &[4],
        Vec::new(),
        vec![1.0; 4],
        vec![1.0; 4],
        Vec::new(),
        &[0],
        &[0],
    )
    .unwrap();
    assert!(sb.feasible(&[1, 1, 1, 1]));
    assert!(sb.feasible(&[1, 1, 2, 2]));
    assert!(sb.feasible(&[-1, -1, -1, -1]));
    // The last period ends the horizon: the rest of the cluster stays.
    assert!(sb.feasible(&[3, 3, -1, -1]));
    assert!(!sb.feasible(&[1, 2, 3, 3]), "three periods");
    assert!(!sb.feasible(&[1, 1, 3, 3]), "a gap of one period");
    assert!(
        !sb.feasible(&[1, 1, -1, -1]),
        "left unfinished before the last period"
    );
    assert!(!sb.feasible(&[2, 1, 2, 2]), "out of sequence");
    assert!(!sb.feasible(&[-1, 1, 1, 1]), "not a prefix");
}

#[test]
fn one_bin_per_cluster_is_the_same_rate_problem() {
    for seed in 0..6 {
        let sb = instance(seed, 9, 1, 4, false);
        let p = &sb.problem;
        let arcs: Vec<(u32, u32)> = sb.clusters.arcs().iter().map(|a| (a[0], a[1])).collect();
        let plain = Problem::new(
            PrecedenceGraph::from_arcs(9, arcs).unwrap(),
            p.value.clone(),
            p.discount.clone(),
            p.rows.clone(),
            vec![0; 9],
            vec![0; 9],
        )
        .unwrap();
        let a = schedule_sequenced_bins(&sb, &UnitSettings::default()).unwrap();
        let b = schedule_units(&plain, &UnitSettings::default()).unwrap();
        assert_eq!((a.method.as_str(), b.method.as_str()), ("exact", "exact"));
        assert!(
            (a.npv - b.npv).abs() <= 1e-6 * b.npv.abs().max(1.0),
            "seed {seed}"
        );
        let tol = 2e-6 * b.lp_upper_bound.abs().max(1.0);
        assert!(
            (a.lp_upper_bound - b.lp_upper_bound).abs() <= tol,
            "seed {seed}"
        );
    }
}

#[test]
fn lower_limits_and_cyclic_clusters_are_rejected() {
    let row = |lower: f64| SideRow {
        name: "mining".into(),
        q: vec![1.0; 4],
        upper: vec![4.0; 2],
        lower: vec![lower; 2],
    };
    let build = |arcs: Vec<(u32, u32)>, lower: f64| {
        SequencedBins::new(
            &[2, 2],
            arcs,
            vec![1.0; 4],
            vec![1.0; 2],
            vec![row(lower)],
            &[0, 0],
            &[0, 0],
        )
    };
    assert!(build(vec![(1, 0)], 0.0).is_ok());
    let err = build(vec![(1, 0)], 1.0).unwrap_err();
    assert!(matches!(&err, SchedulingError::InvalidInput(m) if m.contains("upper limits only")));
    assert!(build(vec![(1, 0), (0, 1)], 0.0).is_err());
}
