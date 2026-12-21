//! Adversarial invariant and bug-regression property tests for `minescheduling-openpit`.
//!
//! Deterministic SplitMix64 runner covering stockpile bin edges, Lane cut-off optimality
//! (including `g_h < g_k`), NaN/Inf-proof verifiers (routing, dumps, reblock), JSON structural
//! validation, and mass/metal/routing conservation laws.

use std::collections::BTreeMap;

use mineplanning_solver::MipStatus;
use minescheduling_core::{CapacityLimit, DestinationKind, DestinationRule, Horizon, UnitSettings};
use minescheduling_openpit::stockpile::bin_of;
use minescheduling_openpit::{
    BlendingConstraint, BlockInput, DumpInputs, DumpObjective, DumpSettings, EdgeMethod,
    LaneConfig, ReblockedUnits, SlpSettings, SmuInput, StockpileSchedule, StockpileSettings,
    StockpileSpec, bin_edges, optimize_lane_cutoffs, reblock_smus,
    schedule_openpit_stockpiles_blending, schedule_waste_dumps,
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

fn mill_waste_dests() -> Vec<DestinationRule> {
    vec![
        DestinationRule::new(
            "mill".into(),
            DestinationKind::Mill,
            Some("cu".into()),
            0.9,
            60.0,
            12.0,
            2.0,
        )
        .unwrap(),
        DestinationRule::new(
            "waste".into(),
            DestinationKind::Waste,
            None,
            0.0,
            0.0,
            0.0,
            2.0,
        )
        .unwrap(),
    ]
}

fn sample_stockpile_schedule_with_empty_bin() -> StockpileSchedule {
    // 6 blocks, grades chosen so explicit bin_edges [0.3, 0.6, 1.0, 2.0] leave bin 1 ([0.6, 1.0))
    // completely empty (mixed_grade = NaN in that bin), while bin 0 and bin 2 are populated.
    // A second stockpile with 1 bin also exercises max_bins padding.
    let n = 6usize;
    let blocks = BlockInput {
        coords: (0..n).map(|i| [i as f64 * 10.0, 0.0, 0.0]).collect(),
        tonnes: vec![100.0; n],
        attributes: BTreeMap::from([
            ("cu".to_string(), vec![0.4, 0.5, 1.4, 1.6, 0.0, 0.0]),
            ("as".to_string(), vec![0.1, 0.2, 0.3, 0.4, 0.1, 0.1]),
        ]),
    };
    let horizon = Horizon::new(vec![1.0, 1.0], 0.1, None, None).unwrap();
    let dests = mill_waste_dests();
    let specs = vec![
        StockpileSpec {
            name: "sp1".into(),
            binning_attribute: "cu".into(),
            num_bins: 3,
            bin_edges: Some(vec![0.3, 0.6, 1.0, 2.0]),
            edge_method: EdgeMethod::Dp,
            min_grade: Some(0.3),
            max_grade: None,
            max_capacity_tonnes: None,
            holding_cost_per_t: 0.1,
            reclaim_destinations: vec!["mill".into()],
            reclaim_cost_per_t: 0.5,
        },
        StockpileSpec {
            name: "sp2".into(),
            binning_attribute: "cu".into(),
            num_bins: 1,
            bin_edges: Some(vec![0.3, 2.0]),
            edge_method: EdgeMethod::Dp,
            min_grade: Some(0.3),
            max_grade: None,
            max_capacity_tonnes: None,
            holding_cost_per_t: 0.1,
            reclaim_destinations: vec!["mill".into()],
            reclaim_cost_per_t: 0.5,
        },
    ];
    let caps = vec![
        CapacityLimit::new(
            "milling".into(),
            "destination_tonnes:mill".into(),
            vec![Some(200.0), Some(200.0)],
            None,
        )
        .unwrap(),
    ];
    let settings = StockpileSettings {
        period: Some(vec![0, 0, 0, 0, 1, 1]),
        alpha_points: vec![0.5],
        run_mixing_pass: true,
        slp: SlpSettings::default(),
        engine: UnitSettings::default(),
        restricted_milp: None,
        milp_node_limit: None,
    };
    schedule_openpit_stockpiles_blending(
        blocks,
        vec![],
        &horizon,
        &dests,
        &specs,
        &caps,
        &[],
        &settings,
    )
    .unwrap()
}

// ---------------------------------------------------------------------------
// 1. Stockpile bin_edges strict monotonicity & bin_of safety
// ---------------------------------------------------------------------------

#[test]
fn inv_stockpile_bin_edges_strictly_increasing_and_bin_of_safe() {
    // bin_of must never panic on empty/singleton slices or non-finite grades.
    assert_eq!(bin_of(&[], 1.0), None);
    assert_eq!(bin_of(&[1.0], 1.0), None);
    assert_eq!(bin_of(&[0.5, 1.0, 2.0], f64::NAN), None);
    assert_eq!(bin_of(&[0.5, 1.0, 2.0], f64::INFINITY), None);
    assert_eq!(bin_of(&[0.5, 1.0, 2.0], f64::NEG_INFINITY), None);

    // Concrete counterexamples where the top bin contains a single distinct grade:
    // previously emitted duplicate top edges `[1.0, 1.0]` / `[1.0, 2.0, 2.0]` / `[0.5, 10.0, 10.0]`,
    // which `StockpileSpec::validate()` rejected!
    let cases: &[(&[f64], &[f64], usize)] = &[
        (&[1.0], &[10.0], 1),
        (&[1.0], &[10.0], 3),
        (&[0.0], &[10.0], 1),
        (&[1.0, 2.0], &[10.0, 10.0], 2),
        (&[0.5, 1.0, 1.5, 10.0], &[10.0, 10.0, 10.0, 10.0], 2),
    ];
    for &(grades, tonnes, num_bins) in cases {
        for method in [EdgeMethod::Dp, EdgeMethod::Quantile] {
            let (edges, cost) = bin_edges(grades, tonnes, num_bins, method).unwrap();
            assert!(cost.is_finite() && cost >= 0.0);
            assert!(edges.len() >= 2);
            assert!(
                edges.windows(2).all(|w| w[0] < w[1]),
                "non-strict edges {edges:?} for grades={grades:?}, k={num_bins}, {method:?}"
            );
            let spec = StockpileSpec {
                name: "sp".into(),
                binning_attribute: "cu".into(),
                num_bins: edges.len() - 1,
                bin_edges: Some(edges.clone()),
                edge_method: method,
                min_grade: None,
                max_grade: None,
                max_capacity_tonnes: None,
                holding_cost_per_t: 0.0,
                reclaim_destinations: vec!["mill".into()],
                reclaim_cost_per_t: 0.0,
            };
            spec.validate()
                .expect("bin_edges output must pass validate()");
            for &g in grades {
                assert!(
                    bin_of(&edges, g).is_some(),
                    "grade {g} fell outside edges {edges:?}"
                );
            }
        }
    }

    // Randomized adversarial property across duplicate grades, zero tonnes, negative/zero grades.
    run_property(
        "stockpile_bin_edges_and_bin_of",
        0x570c_0001,
        200,
        |rng, _| {
            let n = rng.range_usize(1, 25);
            let pool_size = rng.range_usize(1, 10);
            let pool: Vec<f64> = (0..pool_size)
                .map(|_| match rng.range_usize(0, 6) {
                    0 => 0.0,
                    1 => rng.range_f64(-5.0, 0.0),
                    _ => rng.range_f64(0.0, 20.0),
                })
                .collect();
            let grades: Vec<f64> = (0..n)
                .map(|_| pool[rng.range_usize(0, pool_size)])
                .collect();
            let mut tonnes: Vec<f64> = (0..n)
                .map(|_| {
                    if rng.chance(0.15) {
                        0.0
                    } else {
                        rng.range_f64(1.0, 500.0)
                    }
                })
                .collect();
            if tonnes.iter().all(|&t| t == 0.0) {
                tonnes[0] = 10.0;
            }
            let num_bins = rng.range_usize(1, n + 4);
            for method in [EdgeMethod::Dp, EdgeMethod::Quantile] {
                let (edges, cost) = bin_edges(&grades, &tonnes, num_bins, method).unwrap();
                assert!(cost.is_finite() && cost >= 0.0);
                assert!(edges.len() >= 2);
                assert!(edges.iter().all(|e| e.is_finite()));
                assert!(
                    edges.windows(2).all(|w| w[0] < w[1]),
                    "edges not strictly increasing: {edges:?}"
                );
                let spec = StockpileSpec {
                    name: "sp".into(),
                    binning_attribute: "cu".into(),
                    num_bins: edges.len() - 1,
                    bin_edges: Some(edges.clone()),
                    edge_method: method,
                    min_grade: None,
                    max_grade: None,
                    max_capacity_tonnes: None,
                    holding_cost_per_t: 0.0,
                    reclaim_destinations: vec!["mill".into()],
                    reclaim_cost_per_t: 0.0,
                };
                spec.validate().unwrap();
                // Round-trip through JSON to verify strictly increasing edges survive serialization.
                let back = StockpileSpec::from_json(&spec.to_json().unwrap()).unwrap();
                assert_eq!(back, spec);

                let nbins = edges.len() - 1;
                let mut counts = vec![0usize; nbins];
                for (&g, &t) in grades.iter().zip(&tonnes) {
                    if t > 0.0 {
                        let b = bin_of(&edges, g).expect("positive-tonne grade must map to a bin");
                        assert!(b < nbins);
                        counts[b] += 1;
                    }
                }
                assert!(
                    counts.iter().all(|&c| c > 0),
                    "every bin should contain at least one grade: counts={counts:?}, edges={edges:?}"
                );
                assert_eq!(bin_of(&edges, edges[0].next_down()), None);
                assert_eq!(bin_of(&edges, edges[nbins].next_up()), None);
            }
        },
    );
}

// ---------------------------------------------------------------------------
// 2. Lane DP optimality & classic Lane median domain precondition (g_h < g_k)
// ---------------------------------------------------------------------------

#[test]
fn inv_lane_dp_optimal_and_gh_lt_gk_median_precondition_counterexample() {
    // Counterexample to the implicit claim that Lane's closed-form median `median(G_mh, G_hk, G_mk)`
    // is always optimal: when H = +inf and K < +inf, g_h = g_m < g_k so V_hk is bimodal and
    // median(G_mh, G_hk, G_mk) collapses to g_m, ignoring refining capacity K.
    // Meanwhile, the exact backward DP (`cutoff_dp` / `npv_dp`) strictly recovers the optimal
    // refining-limited cut-off and beats both breakeven and the closed-form median approximation.
    let cfg_inf_mill = LaneConfig {
        price: 10.0,
        selling_cost: 1.0,
        milling_cost_per_t: 4.0,
        mining_cost_per_t: 1.0,
        fixed_cost_per_year: 60.0,
        recovery: 0.9,
        mining_capacity_tpy: 100.0,
        milling_capacity_tpy: f64::INFINITY,
        refining_capacity_py: 20.0,
        discount_rate: 0.1,
    };
    let parcels = 40;
    let tonnes = vec![10.0; parcels];
    let grades: Vec<f64> = (0..parcels).map(|i| 0.1 + 0.08 * i as f64).collect();
    let res = optimize_lane_cutoffs(&tonnes, &grades, parcels, &cfg_inf_mill, 1).unwrap();
    let gm = res.limiting[0][0];
    let gh = res.limiting[1][0];
    let gk = res.limiting[2][0];
    assert!((gh - gm).abs() < 1e-12 && gh < gk);
    assert!(
        res.cutoff_dp[0] > gm + 0.1,
        "exact DP with H=+inf and tight refining must raise cutoff above gm={gm}, got {}",
        res.cutoff_dp[0]
    );
    assert!(
        res.npv_dp > res.npv_lane_fixed_point + 1.0,
        "exact DP ({}) must strictly beat Lane median ({}) on g_h < g_k counterexample",
        res.npv_dp,
        res.npv_lane_fixed_point
    );

    // Randomized property across g_h < g_k and g_h >= g_k regimes:
    // exact DP always matches brute-force single-step maximization over all parcel grades (+inf)
    // and dominates both `npv_lane_fixed_point` and `npv_breakeven`, while `cutoff_lane` obeys
    // its documented closed-form median `median(G_mh, G_hk, G_mk)` inside [gm, max(gh, gk)].
    let mut tested_gh_lt_gk = 0usize;
    run_property(
        "lane_dp_and_median_invariants",
        0x1a0e_0001,
        100,
        |rng, trial| {
            let selling_cost = rng.range_f64(0.0, 3.0);
            let price = selling_cost + rng.range_f64(6.0, 20.0);
            let milling_cost_per_t = rng.range_f64(1.0, 8.0);
            let mining_cost_per_t = rng.range_f64(0.2, 2.0);
            let recovery = rng.range_f64(0.6, 1.0);
            let mining_capacity_tpy = rng.range_f64(120.0, 500.0);
            let fixed_cost_per_year = rng.range_f64(40.0, 250.0);
            let milling_capacity_tpy = if trial % 2 == 0 {
                f64::INFINITY
            } else {
                rng.range_f64(80.0, 400.0)
            };
            let refining_capacity_py = rng.range_f64(12.0, 90.0);
            let cfg = LaneConfig {
                price,
                selling_cost,
                milling_cost_per_t,
                mining_cost_per_t,
                fixed_cost_per_year,
                recovery,
                mining_capacity_tpy,
                milling_capacity_tpy,
                refining_capacity_py,
                discount_rate: rng.range_f64(0.05, 0.2),
            };
            let p = 60usize;
            let t_vec: Vec<f64> = (0..p).map(|_| rng.range_f64(5.0, 15.0)).collect();
            let g_vec: Vec<f64> = (0..p).map(|i| 0.05 + 0.06 * i as f64).collect();
            let res = optimize_lane_cutoffs(&t_vec, &g_vec, p, &cfg, 1).unwrap();
            let gm = res.limiting[0][0];
            let gh = res.limiting[1][0];
            let gk = res.limiting[2][0];
            if gh < gk {
                tested_gh_lt_gk += 1;
            }
            // Exact DP dominates both Lane's closed-form median and breakeven policy.
            assert!(
                res.npv_dp + 1e-9 >= res.npv_lane_fixed_point,
                "npv_dp {} < npv_lane_fixed_point {}",
                res.npv_dp,
                res.npv_lane_fixed_point
            );
            assert!(
                res.npv_dp + 1e-9 >= res.npv_breakeven,
                "npv_dp {} < npv_breakeven {}",
                res.npv_dp,
                res.npv_breakeven
            );
            // Exact DP matches brute-force single-step discounted value over all parcel cut-offs.
            let rock: f64 = t_vec.iter().sum();
            let s = cfg.price - cfg.selling_cost;
            let step_npv = |g_cut: f64| -> f64 {
                let (mut ore, mut metal) = (0.0, 0.0);
                for (&t, &g) in t_vec.iter().zip(&g_vec) {
                    if g >= g_cut {
                        ore += t;
                        metal += t * g;
                    }
                }
                let rec = cfg.recovery * metal;
                let tau = (rock / cfg.mining_capacity_tpy)
                    .max(ore / cfg.milling_capacity_tpy)
                    .max(rec / cfg.refining_capacity_py);
                let cash = s * rec
                    - cfg.milling_cost_per_t * ore
                    - cfg.mining_cost_per_t * rock
                    - cfg.fixed_cost_per_year * tau;
                (cash * (-tau * cfg.discount_rate.ln_1p()).exp()).max(0.0)
            };
            let mut brute_best = step_npv(f64::INFINITY);
            for &g in &g_vec {
                brute_best = brute_best.max(step_npv(g));
            }
            assert!(
                (res.npv_dp - brute_best).abs() <= 1e-8 * brute_best.max(1.0),
                "npv_dp {} != brute_best {}",
                res.npv_dp,
                brute_best
            );
            // Lane's median cut-off always stays within [gm, max(gh, gk)].
            assert!(res.cutoff_lane[0] >= gm - 1e-10 * gm.max(1.0));
            assert!(res.cutoff_lane[0] <= gk.max(gh) + 1e-10 * gk.max(gh).clamp(1.0, 1e12));
        },
    );
    assert!(
        tested_gh_lt_gk >= 40,
        "too few g_h < g_k trials: {tested_gh_lt_gk}"
    );
}

// ---------------------------------------------------------------------------
// 3. Routing verify_balance NaN/Inf-proof + empty bin handling
// ---------------------------------------------------------------------------

#[test]
fn inv_routing_verify_balance_nan_inf_proof_and_empty_bins() {
    let base = sample_stockpile_schedule_with_empty_bin();
    // Confirm the empty bin (pile 0, bin 1) actually has NaN mixed_grade yet passes cleanly!
    let (tt, jj, nq) = (base.num_periods(), base.max_bins, base.attributes.len());
    let empty_idx = tt * nq;
    assert!(
        base.mixed_grade[empty_idx].is_nan(),
        "test setup must include an empty bin with NaN mixed_grade"
    );
    assert!(base.verify_balance().unwrap() <= 1e-9);
    let roundtrip = StockpileSchedule::from_json(&base.to_json().unwrap()).unwrap();
    assert!(roundtrip.verify_balance().unwrap() <= 1e-9);

    // Inject NaN / +inf / -inf into every numeric field -> MUST fail verify_balance!
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut s = base.clone();
        s.tonnes[0] = bad;
        assert!(s.verify_balance().is_err(), "tonnes={bad} must fail");

        let mut s = base.clone();
        s.routing[0] = bad;
        assert!(s.verify_balance().is_err(), "routing={bad} must fail");

        let mut s = base.clone();
        s.bin_inflow_tonnes[0] = bad;
        assert!(
            s.verify_balance().is_err(),
            "bin_inflow_tonnes={bad} must fail"
        );

        let mut s = base.clone();
        s.bin_reclaim_tonnes[0] = bad;
        assert!(
            s.verify_balance().is_err(),
            "bin_reclaim_tonnes={bad} must fail"
        );

        let mut s = base.clone();
        s.bin_closing_tonnes[0] = bad;
        assert!(
            s.verify_balance().is_err(),
            "bin_closing_tonnes={bad} must fail"
        );

        // Populated bin (pile 0, bin 0) MUST reject non-finite mixed_grade!
        let mut s = base.clone();
        s.mixed_grade[0] = bad;
        assert!(
            s.verify_balance().is_err(),
            "populated bin mixed_grade={bad} must fail"
        );

        // Populated bin attribute on a mined block MUST reject non-finite values!
        let mut s = base.clone();
        s.attributes.get_mut("cu").unwrap()[0] = bad;
        assert!(
            s.verify_balance().is_err(),
            "mined block attribute={bad} must fail"
        );
    }

    // Negative routing fraction or sum != 1 must fail.
    let mut s = base.clone();
    s.routing[0] = -0.5;
    s.routing[1] = 1.5;
    assert!(
        s.verify_balance().is_err(),
        "negative routing fraction must fail"
    );

    let mut s = base.clone();
    s.bin_closing_tonnes[0] += 1.0;
    assert!(
        s.verify_balance().is_err(),
        "closing tonnes mismatch must fail"
    );
    let _ = jj;
}

// ---------------------------------------------------------------------------
// 4. StockpileSchedule::from_json validates bin_upper, bin_edges, and shapes
// ---------------------------------------------------------------------------

#[test]
fn inv_stockpile_schedule_from_json_validates_all_arrays() {
    let base = sample_stockpile_schedule_with_empty_bin();

    // Corrupt bin_upper length
    let mut bad = base.clone();
    bad.bin_upper.pop();
    assert!(StockpileSchedule::from_json(&bad.to_json().unwrap()).is_err());

    // Corrupt bin_edges outer length
    let mut bad = base.clone();
    bad.bin_edges.pop();
    assert!(StockpileSchedule::from_json(&bad.to_json().unwrap()).is_err());

    // Corrupt bin_edges inner (singleton, non-increasing, too many bins)
    let mut bad = base.clone();
    bad.bin_edges[0] = vec![1.0];
    assert!(StockpileSchedule::from_json(&bad.to_json().unwrap()).is_err());

    let mut bad = base.clone();
    bad.bin_edges[0] = vec![0.3, 1.0, 1.0];
    assert!(StockpileSchedule::from_json(&bad.to_json().unwrap()).is_err());

    let mut bad = base.clone();
    bad.bin_edges[0] = vec![0.1, 0.2, 0.3, 0.4, 0.5]; // 4 bins > max_bins = 3
    assert!(StockpileSchedule::from_json(&bad.to_json().unwrap()).is_err());

    // Corrupt bin_lower length
    let mut bad = base.clone();
    bad.bin_lower.pop();
    assert!(StockpileSchedule::from_json(&bad.to_json().unwrap()).is_err());

    // Out-of-range period and bin_of
    let mut bad = base.clone();
    bad.period[0] = 99;
    assert!(StockpileSchedule::from_json(&bad.to_json().unwrap()).is_err());

    let mut bad = base.clone();
    bad.bin_of[0] = 99;
    assert!(StockpileSchedule::from_json(&bad.to_json().unwrap()).is_err());

    // Mismatched attribute column length
    let mut bad = base.clone();
    bad.attributes.get_mut("cu").unwrap().pop();
    assert!(StockpileSchedule::from_json(&bad.to_json().unwrap()).is_err());
}

// ---------------------------------------------------------------------------
// 5. Dumps verify() NaN/Inf-proof + randomized invariants
// ---------------------------------------------------------------------------

#[test]
fn inv_dumps_verify_nan_inf_proof_and_conservation() {
    let inputs = DumpInputs {
        num_sources: 1,
        num_dumps: 3,
        num_periods: 3,
        volume: vec![10.0, 10.0, 10.0],
        capacity: vec![10.0, 25.0, 20.0],
        distance: vec![
            1.0, 1.0, 1.0, // dump 0 (lower lift)
            2.0, 2.0, 2.0, // dump 1 (upper lift on 0)
            0.8, 0.8, 0.8, // dump 2 (stockpile)
        ],
        lifts: vec![(0, 1)],
        full_by: vec![0, -1, -1],
        stockpile: vec![false, false, true],
        rehandle_distance: vec![
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            1.5,
            1.5,
            1.5,
            f64::NAN,
            f64::NAN,
            f64::NAN,
        ],
    };
    let sched =
        schedule_waste_dumps(inputs, DumpObjective::Work, &DumpSettings::default()).unwrap();
    assert_eq!(sched.status, MipStatus::Optimal);
    assert!(sched.verify().unwrap() <= 1e-9);

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut s = sched.clone();
        s.flow[0] = bad;
        assert!(s.verify().is_err(), "flow={bad} must fail verify()");

        let mut s = sched.clone();
        s.rehandle[0] = bad;
        assert!(s.verify().is_err(), "rehandle={bad} must fail verify()");

        let mut s = sched.clone();
        s.work[0] = bad;
        assert!(s.verify().is_err(), "work={bad} must fail verify()");

        let mut s = sched.clone();
        s.inputs.volume[0] = bad;
        assert!(s.verify().is_err(), "volume={bad} must fail verify()");

        let mut s = sched.clone();
        s.inputs.capacity[0] = bad;
        assert!(s.verify().is_err(), "capacity={bad} must fail verify()");
    }
    let mut s = sched.clone();
    s.work.pop();
    assert!(s.verify().is_err(), "truncated work must fail verify()");

    // Randomized dump placement invariants across all 4 objective types.
    run_property("dumps_invariants", 0xd0a9_0001, 24, |rng, trial| {
        let ns = rng.range_usize(1, 3);
        let nj = rng.range_usize(3, 6);
        let nt = rng.range_usize(2, 5);
        let volume: Vec<f64> = (0..ns * nt).map(|_| rng.range_f64(2.0, 12.0)).collect();
        let total_v: f64 = volume.iter().sum();
        let mut stockpile = vec![false; nj];
        let has_pile = rng.chance(0.5);
        if has_pile {
            stockpile[nj - 1] = true;
        }
        let non_pile = nj - usize::from(has_pile);
        let capacity: Vec<f64> = (0..nj)
            .map(|j| {
                if stockpile[j] {
                    total_v * 0.5
                } else {
                    total_v / non_pile as f64 * rng.range_f64(1.3, 2.0)
                }
            })
            .collect();
        let distance: Vec<f64> = (0..ns * nj * nt).map(|_| rng.range_f64(0.5, 5.0)).collect();
        let rehandle_distance = if has_pile {
            let mut rd = vec![f64::NAN; nj * nj * nt];
            let k = nj - 1;
            for j in 0..non_pile {
                for t in 0..nt {
                    rd[(k * nj + j) * nt + t] = rng.range_f64(0.5, 4.0);
                }
            }
            rd
        } else {
            Vec::new()
        };
        let lifts = if non_pile >= 2
            && rng.chance(0.5)
            && capacity[0] <= volume.iter().take(nt).sum::<f64>()
        {
            vec![(0u32, 1u32)]
        } else {
            vec![]
        };
        let inputs = DumpInputs {
            num_sources: ns,
            num_dumps: nj,
            num_periods: nt,
            volume,
            capacity,
            distance,
            lifts,
            full_by: vec![-1; nj],
            stockpile,
            rehandle_distance,
        };
        let obj = match trial % 4 {
            0 => DumpObjective::Work,
            1 => DumpObjective::Balance,
            2 => DumpObjective::Weighted {
                balance_weight: rng.range_f64(0.2, 2.0),
            },
            _ => DumpObjective::Productivity,
        };
        if let Ok(out) = schedule_waste_dumps(inputs, obj, &DumpSettings::default()) {
            assert!(out.verify().unwrap() <= 1e-6);
            let content = out.content();
            for j in 0..nj {
                if out.inputs.stockpile[j] {
                    assert!(content[j * nt + nt - 1].abs() <= 1e-6);
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// 6. Reblock verify_balance NaN/Inf-proof + randomized SMU conservation
// ---------------------------------------------------------------------------

#[test]
fn inv_reblock_verify_balance_nan_inf_proof_and_conservation() {
    let make_smus = |rng: &mut SplitMix64, count: [usize; 3]| -> SmuInput {
        let [nx, ny, nz] = count;
        let mut cell = Vec::new();
        let mut tonnes = Vec::new();
        let mut cu = Vec::new();
        let mut au = Vec::new();
        for c in 0..(nx * ny * nz) as u64 {
            if rng.chance(0.75) {
                cell.push(c);
                tonnes.push(rng.range_f64(10.0, 100.0));
                cu.push(rng.range_f64(0.0, 2.5));
                au.push(rng.range_f64(0.0, 5.0));
            }
        }
        if cell.is_empty() {
            cell.push(0);
            tonnes.push(50.0);
            cu.push(1.0);
            au.push(0.5);
        }
        SmuInput {
            origin: [0.0, 0.0, 0.0],
            size: [5.0, 5.0, 5.0],
            count,
            cell,
            tonnes,
            attributes: BTreeMap::from([("cu".to_string(), cu), ("au".to_string(), au)]),
            values: None,
        }
    };

    let mut rng = SplitMix64::new(0x1eb1_0001);
    let base = reblock_smus(
        make_smus(&mut rng, [4, 4, 2]),
        [2, 2, 1],
        &mill_waste_dests(),
    )
    .unwrap();
    assert!(base.verify_balance().unwrap() <= 1e-9);

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut u = base.clone();
        u.tonnes[0] = bad;
        assert!(u.verify_balance().is_err(), "tonnes={bad} must fail");

        let mut u = base.clone();
        u.value[0] = bad;
        assert!(u.verify_balance().is_err(), "value={bad} must fail");

        let mut u = base.clone();
        u.destination_tonnes[0] = bad;
        assert!(u.verify_balance().is_err(), "dest_tonnes={bad} must fail");

        let mut u = base.clone();
        u.destination_metal[0] = bad;
        assert!(u.verify_balance().is_err(), "dest_metal={bad} must fail");

        let mut u = base.clone();
        u.smus.tonnes[0] = bad;
        assert!(u.verify_balance().is_err(), "smu tonnes={bad} must fail");

        let mut u = base.clone();
        u.smu_value[0] = bad;
        assert!(u.verify_balance().is_err(), "smu value={bad} must fail");

        let mut u = base.clone();
        u.smus.attributes.get_mut("cu").unwrap()[0] = bad;
        assert!(u.verify_balance().is_err(), "smu attr={bad} must fail");
    }

    run_property("reblock_conservation", 0x1eb1_0002, 40, |rng, _| {
        let count = [
            rng.range_usize(2, 7),
            rng.range_usize(2, 7),
            rng.range_usize(1, 5),
        ];
        let factor = [
            rng.range_usize(1, 4),
            rng.range_usize(1, 4),
            rng.range_usize(1, 3),
        ];
        let input = make_smus(rng, count);
        let units = reblock_smus(input, factor, &mill_waste_dests()).unwrap();
        assert!(units.verify_balance().unwrap() <= 1e-9);
        let back = ReblockedUnits::from_json(&units.to_json().unwrap()).unwrap();
        assert_eq!(back, units);
    });
}

// ---------------------------------------------------------------------------
// 7. End-to-end routing, stockpile conservation, and value bounding invariants
// ---------------------------------------------------------------------------

#[test]
fn inv_routing_conservation_and_value_bounds() {
    run_property(
        "routing_conservation_and_bounds",
        0x1007_0001,
        24,
        |rng, _| {
            let nx = rng.range_usize(4, 7);
            let nz = rng.range_usize(2, 4);
            let n = nx * nz;
            let t = rng.range_usize(2, 4);
            let mut arcs = Vec::new();
            for iz in 1..nz {
                for ix in 0..nx {
                    for jx in ix.saturating_sub(1)..(ix + 2).min(nx) {
                        arcs.push(((iz * nx + ix) as u32, ((iz - 1) * nx + jx) as u32));
                    }
                }
            }
            let coords: Vec<[f64; 3]> = (0..n)
                .map(|i| [(i % nx) as f64 * 10.0, 0.0, -((i / nx) as f64) * 10.0])
                .collect();
            let tonnes: Vec<f64> = (0..n).map(|_| rng.range_f64(150.0, 350.0)).collect();
            let cu: Vec<f64> = (0..n)
                .map(|_| {
                    if rng.chance(0.6) {
                        rng.range_f64(0.3, 2.2)
                    } else {
                        rng.range_f64(0.0, 0.2)
                    }
                })
                .collect();
            let total_t: f64 = tonnes.iter().sum();
            let blocks = BlockInput {
                coords,
                tonnes: tonnes.clone(),
                attributes: BTreeMap::from([("cu".to_string(), cu)]),
            };
            let horizon = Horizon::new(vec![1.0; t], 0.1, None, None).unwrap();
            let dests = mill_waste_dests();
            let specs = vec![StockpileSpec {
                name: "lg".into(),
                binning_attribute: "cu".into(),
                num_bins: rng.range_usize(1, 4),
                bin_edges: None,
                edge_method: if rng.chance(0.5) {
                    EdgeMethod::Dp
                } else {
                    EdgeMethod::Quantile
                },
                min_grade: Some(0.25),
                max_grade: None,
                max_capacity_tonnes: if rng.chance(0.5) {
                    Some(total_t * 0.5)
                } else {
                    None
                },
                holding_cost_per_t: rng.range_f64(0.0, 0.2),
                reclaim_destinations: vec!["mill".into()],
                reclaim_cost_per_t: rng.range_f64(0.2, 1.0),
            }];
            let caps = vec![
                CapacityLimit::new(
                    "mining".into(),
                    "total_tonnes".into(),
                    vec![Some(total_t / t as f64 * rng.range_f64(0.7, 1.1)); t],
                    None,
                )
                .unwrap(),
                CapacityLimit::new(
                    "milling".into(),
                    "destination_tonnes:mill".into(),
                    vec![Some(total_t / t as f64 * rng.range_f64(0.35, 0.7)); t],
                    None,
                )
                .unwrap(),
            ];
            let blending = if rng.chance(0.4) {
                vec![BlendingConstraint {
                    destination: "mill".into(),
                    attribute: "cu".into(),
                    min_grade: vec![Some(0.35); t],
                    max_grade: vec![None; t],
                    soft_penalty_per_unit: Some(25.0),
                }]
            } else {
                vec![]
            };
            let settings = StockpileSettings {
                period: None,
                alpha_points: vec![0.25, 0.5, 0.75],
                run_mixing_pass: rng.chance(0.5),
                slp: SlpSettings::default(),
                engine: UnitSettings {
                    exact_threshold: 0,
                    seed: rng.next_u64(),
                    ..UnitSettings::default()
                },
                restricted_milp: None,
                milp_node_limit: None,
            };
            let sched = schedule_openpit_stockpiles_blending(
                blocks, arcs, &horizon, &dests, &specs, &caps, &blending, &settings,
            )
            .unwrap();

            assert!(sched.verify_balance().unwrap() <= 1e-9);
            let back = StockpileSchedule::from_json(&sched.to_json().unwrap()).unwrap();
            assert!(back.verify_balance().unwrap() <= 1e-9);

            // Routing fractions in [0, 1] and sum to 1 (mined) or 0 (unmined).
            let ns = dests.len() + specs.len();
            for i in 0..n {
                let row = &sched.routing[i * ns..(i + 1) * ns];
                for &f in row {
                    assert!((-1e-12..=1.0 + 1e-12).contains(&f));
                }
                let sum: f64 = row.iter().sum();
                let want = if sched.period[i] >= 0 { 1.0 } else { 0.0 };
                assert!((sum - want).abs() <= 1e-9);
            }

            // Value hierarchy: v_bin <= v_true_of_binned_plan <= v_mix_upper_bound and v_bin <= lp_upper_bound.
            let tol = 1e-6
                * sched
                    .v_bin
                    .abs()
                    .max(sched.v_true_of_binned_plan.abs())
                    .max(sched.lp_upper_bound.abs())
                    .max(1.0);
            assert!(
                sched.v_bin <= sched.v_true_of_binned_plan + tol,
                "v_bin {} > v_true {}",
                sched.v_bin,
                sched.v_true_of_binned_plan
            );
            assert!(
                sched.v_true_of_binned_plan <= sched.v_mix_upper_bound + tol,
                "v_true {} > v_mix_ub {}",
                sched.v_true_of_binned_plan,
                sched.v_mix_upper_bound
            );
            assert!(
                sched.v_bin <= sched.lp_upper_bound + tol,
                "v_bin {} > lp_ub {}",
                sched.v_bin,
                sched.lp_upper_bound
            );
        },
    );
}
