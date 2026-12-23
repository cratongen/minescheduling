//! Adversarial invariant and bug-regression property tests for `minescheduling-underground`.
//!
//! Covers:
//! - U1: non-uniform horizons with preempted activity progress (`fewest_active_periods` cut
//!   validity: LP relaxation never cuts off valid preempted integer schedules, `npv <= lp_upper_bound`).
//! - Strategic `Builder::finish` hard-blending + closure interaction and `window_sweep`
//!   variable budget compliance when `nl * window_periods >= max_window_free_vars`.
//! - Randomized invariants for both activity and strategic underground schedulers:
//!   level opening/progression order, stope production -> backfill -> cure lag precedence,
//!   resource capacities, active level/stope caps, primary/secondary bipartite colouring,
//!   `verify()`, and JSON round-trip.

use std::collections::BTreeMap;

use minescheduling_core::{CapacityLimit, DestinationKind, DestinationRule, Horizon};
use minescheduling_openpit::BlendingConstraint;
use minescheduling_underground::{
    ActivityNetwork, ActivitySettings, DevelopmentInput, LevelOpeningSpec, LevelProgression,
    RateEntry, SequenceInput, StopeAttributes, StopeInput, StrategicSettings, StrategicStopes,
    UndergroundCapacity, UndergroundSchedule, UndergroundStrategicSchedule,
    colour_primary_secondary, schedule_underground_activities, schedule_underground_strategic,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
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

    fn range_usize(&mut self, lo: usize, hi_exclusive: usize) -> usize {
        lo + (self.next_u64() as usize) % (hi_exclusive - lo)
    }

    fn gen_bool(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }

    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.range_usize(0, items.len())]
    }
}

fn run_property(
    name: &str,
    base_seed: u64,
    trials: usize,
    mut prop: impl FnMut(&mut SplitMix64, usize) -> Result<(), String>,
) {
    for trial in 0..trials {
        let trial_seed = base_seed.wrapping_add((trial as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let mut rng = SplitMix64::new(trial_seed);
        if let Err(msg) = prop(&mut rng, trial) {
            panic!(
                "property {name:?} failed on trial {trial}/{trials} \
                 (base_seed={base_seed:#x}, trial_seed={trial_seed:#x}): {msg}"
            );
        }
    }
}

fn mill_dest() -> DestinationRule {
    DestinationRule::new(
        "mill".into(),
        DestinationKind::Mill,
        Some("au".into()),
        0.9,
        50.0,
        15.0,
        0.0,
    )
    .unwrap()
}

fn waste_dest() -> DestinationRule {
    DestinationRule::new(
        "waste".into(),
        DestinationKind::Waste,
        None,
        0.0,
        0.0,
        0.0,
        5.0,
    )
    .unwrap()
}

// ---------------------------------------------------------------------------------------------
// Bug 1 (U1): Non-uniform horizon + preempted schedule counterexample & property test
// ---------------------------------------------------------------------------------------------

#[test]
fn u1_nonuniform_horizon_preempted_schedule_respects_lp_bound() {
    // Non-uniform period_years = [1.0, 0.5, 0.5, 1.0, 1.0] (5 periods; period 4 allows backfill).
    // Stope 0 has rate_per_year = 6000 t/yr on 10_000 t => rho = [0.6, 0.3, 0.3, 0.6, 0.6].
    //   In periods 0..=3, Stope 0 can finish in 2 active periods (t=0 and t=3: 0.6 + 0.4 = 1.0),
    //   pausing during periods 1 and 2! The old backward_duration cut yielded fewest = 3 at t=3.
    // Stope 1 has rate_per_period = 5000 t/period on 10_000 t => rho = [0.5, 0.5, 0.5, 0.5, 0.5].
    //   Stope 1 finishes in 2 active periods (t=1 and t=2: 0.5 + 0.5 = 1.0), backfilling at t=3.
    // With max_active_stopes_per_level = Some(1), periods 0..=3 have 4 active slots in total:
    //   2 (Stope 0 at t=0,3) + 2 (Stope 1 at t=1,2) = 4 <= 4, so BOTH stopes complete!
    // Under the invalid backward_duration cut (3*c[0,3] + 2*c[1,3] <= 4), the LP cut off the
    // valid 2-stope schedule, making npv > lp_upper_bound and cutting the optimal MIP solution.
    let dev = DevelopmentInput::default();
    let stopes = StopeInput {
        stope_id: vec![0, 1],
        level: vec![0, 0],
        tonnes: vec![10_000.0, 10_000.0],
        net_value: vec![1_000_000.0, 1_000_000.0],
        backfill_m3: vec![100.0, 100.0],
        backfill_cost: vec![0.0, 0.0],
        cure_lag_periods: vec![0, 0],
    };
    let seq = SequenceInput {
        dev_to_stope: vec![],
        shared_faces: vec![],
        vertical: vec![],
        primary: None,
        progression: vec![LevelProgression::Overhand],
    };
    let net = ActivityNetwork::build(&dev, &stopes, &seq).unwrap();
    let horizon = Horizon::new(vec![1.0, 0.5, 0.5, 1.0, 1.0], 0.05, None, None).unwrap();
    let rates = [
        RateEntry::new("kind == 'stope' and id == 0", Some(6000.0), None).unwrap(),
        RateEntry::new("kind == 'stope' and id == 1", None, Some(5000.0)).unwrap(),
        RateEntry::new("true", None, Some(1.0e9)).unwrap(),
    ];
    let cap = UndergroundCapacity::new(vec![], vec![], vec![], Some(1)).unwrap();

    // Exact solve must schedule BOTH stopes using the preempted pattern and satisfy npv <= bound.
    let exact = schedule_underground_activities(
        net.clone(),
        StopeAttributes::new(),
        &horizon,
        &rates,
        &cap,
        &ActivitySettings::default(),
    )
    .unwrap();
    assert!(exact.verify().unwrap() <= 1e-9);
    assert_eq!(exact.method, "exact");
    let p0 = exact.network.production(0);
    let p1 = exact.network.production(1);
    assert!(
        exact.finish_period[p0] >= 0 && exact.finish_period[p1] >= 0,
        "both stopes must be scheduled: finish = {:?}",
        exact.finish_period
    );
    // Verify Stope 0 actually uses only 2 active periods (preempted across t=1,2).
    let tt = exact.num_periods();
    let active_p0 = (0..tt)
        .filter(|&t| exact.progress[p0 * tt + t] > 0.0)
        .count();
    assert_eq!(
        active_p0,
        2,
        "stope 0 should complete in 2 preempted periods; progress = {:?}",
        &exact.progress[p0 * tt..(p0 + 1) * tt]
    );
    let tol = 1e-6 * exact.lp_upper_bound.abs().max(1.0);
    assert!(
        exact.npv <= exact.lp_upper_bound + tol,
        "exact npv {} exceeded lp_upper_bound {}",
        exact.npv,
        exact.lp_upper_bound
    );
    // Expected preempted NPV (Stope 0 at t=0,3 + Stope 1 at t=1,2) must be near 1.85e6 (> old 1.67e6 bound).
    let df = &horizon.economic_df;
    let preempted_npv = 1_000_000.0 * (0.6 * df[0] + 0.4 * df[3] + 0.5 * df[1] + 0.5 * df[2]);
    assert!(
        exact.npv >= preempted_npv - 1.0,
        "exact npv {} is below the valid preempted schedule NPV {preempted_npv}",
        exact.npv
    );

    // Heuristic path must also obey npv <= lp_upper_bound and verify().
    let heur = schedule_underground_activities(
        net,
        StopeAttributes::new(),
        &horizon,
        &rates,
        &cap,
        &ActivitySettings {
            max_window_free_vars: 0,
            ..ActivitySettings::default()
        },
    )
    .unwrap();
    assert!(heur.verify().unwrap() <= 1e-9);
    assert!(heur.npv <= heur.lp_upper_bound + tol);
    assert!(heur.npv <= exact.npv + 1e-6 * exact.npv.abs().max(1.0));
}

#[test]
fn prop_u1_nonuniform_preempted_lp_never_cuts_valid_schedules() {
    run_property(
        "u1_nonuniform_preempted_lp_never_cuts_valid_schedules",
        0x0001_0001_55AA,
        24,
        |rng, trial| {
            let tt = rng.range_usize(5, 8);
            // Oscillate short and long periods to provoke preemption opportunities.
            let period_years: Vec<f64> = (0..tt)
                .map(|t| {
                    if t % 3 == 1 || (t > 0 && t % 3 == 2) {
                        rng.range_f64(0.25, 0.55)
                    } else {
                        rng.range_f64(0.85, 1.35)
                    }
                })
                .collect();
            let horizon = Horizon::new(period_years, rng.range_f64(0.04, 0.14), None, None)
                .map_err(|e| format!("horizon: {e}"))?;

            let m = rng.range_usize(2, 5);
            let stopes = StopeInput {
                stope_id: (0..m as u32).collect(),
                level: vec![0; m],
                tonnes: vec![10_000.0; m],
                net_value: (0..m).map(|_| rng.range_f64(4e5, 1.2e6)).collect(),
                backfill_m3: vec![1000.0; m],
                backfill_cost: vec![1e4; m],
                cure_lag_periods: (0..m).map(|_| rng.range_usize(0, 2) as u16).collect(),
            };
            let seq = SequenceInput {
                dev_to_stope: vec![],
                shared_faces: if m >= 3 && rng.gen_bool() {
                    vec![(0, 1)]
                } else {
                    vec![]
                },
                vertical: vec![],
                primary: None,
                progression: vec![LevelProgression::Overhand],
            };
            let net = ActivityNetwork::build(&DevelopmentInput::default(), &stopes, &seq)
                .map_err(|e| format!("net: {e}"))?;

            // Mix per-year (non-uniform rho) and per-period (constant rho) stope rates.
            let r_year = rng.range_f64(5000.0, 8500.0);
            let r_period = rng.range_f64(4000.0, 6500.0);
            let rates = [
                RateEntry::new("kind == 'stope' and id <= 1", Some(r_year), None).unwrap(),
                RateEntry::new("kind == 'stope'", None, Some(r_period)).unwrap(),
                RateEntry::new("true", None, Some(1.0e9)).unwrap(),
            ];
            let cap = UndergroundCapacity::new(
                vec![],
                vec![],
                vec![],
                Some(rng.range_usize(1, 3) as u32),
            )
            .unwrap();

            let exact = schedule_underground_activities(
                net.clone(),
                StopeAttributes::new(),
                &horizon,
                &rates,
                &cap,
                &ActivitySettings {
                    max_window_free_vars: 600,
                    node_limit: 5000,
                    seed: 1000 + trial as u64,
                    ..ActivitySettings::default()
                },
            )
            .map_err(|e| format!("exact solve: {e}"))?;
            exact.verify().map_err(|e| format!("exact verify: {e}"))?;

            let heur = schedule_underground_activities(
                net,
                StopeAttributes::new(),
                &horizon,
                &rates,
                &cap,
                &ActivitySettings {
                    max_window_free_vars: 0,
                    node_limit: 500,
                    seed: 1000 + trial as u64,
                    ..ActivitySettings::default()
                },
            )
            .map_err(|e| format!("heur solve: {e}"))?;
            heur.verify().map_err(|e| format!("heur verify: {e}"))?;

            let tol_lp = 1e-6 * exact.lp_upper_bound.abs().max(1.0);
            if exact.npv > exact.lp_upper_bound + tol_lp {
                return Err(format!(
                    "exact npv {} > lp_upper_bound {}",
                    exact.npv, exact.lp_upper_bound
                ));
            }
            if heur.npv > exact.lp_upper_bound + tol_lp {
                return Err(format!(
                    "heur npv {} > lp_upper_bound {}",
                    heur.npv, exact.lp_upper_bound
                ));
            }
            if exact.method == "exact" {
                let tol_opt = 1e-6 * exact.npv.abs().max(1.0);
                if heur.npv > exact.npv + tol_opt {
                    return Err(format!(
                        "heuristic npv {} beat proven exact optimum {}",
                        heur.npv, exact.npv
                    ));
                }
            }
            Ok(())
        },
    );
}

// ---------------------------------------------------------------------------------------------
// Bug 2: Strategic Builder::finish hard blending + closure, and window_sweep variable cap
// ---------------------------------------------------------------------------------------------

#[test]
fn strategic_blending_slack_stope_and_infeasible_solo_stope() {
    let horizon = Horizon::new(vec![1.0; 3], 0.1, None, None).unwrap();
    let levels = LevelOpeningSpec::new(vec![0], vec![0.0], vec![0.0], vec![], None).unwrap();

    // Case A: Stope 0 (low grade, slightly negative on its own) provides blending slack for
    // Stope 1 (high grade, very profitable) under a hard max_grade = 5.0 on mill.
    // With mill revenue = 0.9 * 50 * au - 15 - mining_cost(20) = 45 * au - 35:
    //   Stope 0 (au = 0.5): mill value = -12.5/t -> -125_000 (waste = -250_000, so mill preferred!)
    //   Stope 1 (au = 8.0): mill value = +325/t  -> +3_250_000, but au = 8.0 > max_grade 5.0 alone!
    //   Together in period 0: avg grade = (0.5 + 8.0) / 2 = 4.25 <= 5.0 -> net value > +2.8M!
    let stopes = StrategicStopes {
        stope_id: vec![0, 1],
        coords: vec![[0.0; 3]; 2],
        level: vec![0, 0],
        tonnes: vec![10_000.0, 10_000.0],
        attributes: BTreeMap::from([("au".to_string(), vec![0.5, 8.0])]),
        mining_cost_per_t: vec![20.0, 20.0],
        backfill_m3: vec![1000.0, 1000.0],
        backfill_cost_per_m3: vec![0.0, 0.0],
        drive_metres: vec![0.0, 0.0],
        cure_lag_periods: vec![0, 0],
        cure_lag_days: None,
    };
    let blend = [BlendingConstraint {
        destination: "mill".into(),
        attribute: "au".into(),
        min_grade: vec![None; 3],
        max_grade: vec![Some(5.0); 3],
        soft_penalty_per_unit: None,
    }];
    let settings = StrategicSettings {
        exact_threshold_stope_periods: 0, // Exercise heuristic list_schedule / Builder::finish
        node_limit: 200,
        ..StrategicSettings::default()
    };
    let sched = schedule_underground_strategic(
        &horizon,
        &levels,
        stopes,
        &[mill_dest(), waste_dest()],
        &[],
        &[],
        &blend,
        &UndergroundCapacity::default(),
        &settings,
    )
    .unwrap();
    assert!(sched.verify().unwrap() <= 1e-9);
    assert!(
        sched.npv > 2.0e6,
        "expected blended pair to earn > 2.0M; got npv = {}, periods = {:?}",
        sched.npv,
        sched.stope_period
    );
    assert!(sched.npv <= sched.lp_upper_bound + 1e-6 * sched.lp_upper_bound.abs().max(1.0));

    // Case B: High-grade stope ALONE with NO waste destination and hard max_grade = 5.0.
    // Must not score the infeasible stope as positive; returns empty feasible schedule (npv = 0).
    let solo = StrategicStopes {
        stope_id: vec![0],
        coords: vec![[0.0; 3]],
        level: vec![0],
        tonnes: vec![10_000.0],
        attributes: BTreeMap::from([("au".to_string(), vec![8.0])]),
        mining_cost_per_t: vec![20.0],
        backfill_m3: vec![1000.0],
        backfill_cost_per_m3: vec![0.0],
        drive_metres: vec![0.0],
        cure_lag_periods: vec![0],
        cure_lag_days: None,
    };
    let solo_sched = schedule_underground_strategic(
        &horizon,
        &levels,
        solo,
        &[mill_dest()],
        &[],
        &[],
        &blend,
        &UndergroundCapacity::default(),
        &settings,
    )
    .unwrap();
    assert!(solo_sched.verify().unwrap() <= 1e-9);
    assert_eq!(solo_sched.stope_period, vec![-1]);
    assert!(solo_sched.npv.abs() <= 1e-9);
}

#[test]
fn strategic_window_sweep_respects_max_window_free_vars_when_many_levels() {
    // 8 levels, window_periods = 2 => nl * window_periods = 16 > max_window_free_vars = 12,
    // with max_active_levels_per_period = Some(2). Previously window_sweep freed all 16 v[l, t]
    // columns unconditionally and skipped every window because chosen was empty.
    let nl = 8usize;
    let per = 2usize;
    let m = nl * per;
    let tt = 6usize;
    let ids: Vec<i32> = (0..nl).map(|l| -(l as i32)).collect();
    let levels = LevelOpeningSpec::new(
        ids.clone(),
        vec![5e4; nl],
        vec![30.0; nl],
        ids.windows(2).map(|w| (w[1], w[0])).collect(),
        Some(2),
    )
    .unwrap();
    let stopes = StrategicStopes {
        stope_id: (0..m as u32).collect(),
        coords: (0..m)
            .map(|k| [20.0 * (k % per) as f64, 0.0, f64::from(ids[k / per])])
            .collect(),
        level: (0..m).map(|k| ids[k / per]).collect(),
        tonnes: vec![8e3; m],
        attributes: BTreeMap::from([(
            "au".to_string(),
            (0..m).map(|k| 2.0 + 0.35 * (k as f64)).collect(),
        )]),
        mining_cost_per_t: vec![20.0; m],
        backfill_m3: vec![2500.0; m],
        backfill_cost_per_m3: vec![5.0; m],
        drive_metres: vec![20.0; m],
        cure_lag_periods: vec![0; m],
        cure_lag_days: None,
    };
    let horizon = Horizon::new(vec![0.5; tt], 0.1, None, None).unwrap();
    let cap = UndergroundCapacity::new(
        vec![Some(150.0); tt],
        vec![Some(2.5e4); tt],
        vec![Some(1.0e4); tt],
        Some(2),
    )
    .unwrap();
    let settings = StrategicSettings {
        shared_faces: (0..nl)
            .map(|l| ((l * per) as u32, (l * per + 1) as u32))
            .collect(),
        max_active_levels_per_period: Some(2),
        exact_threshold_stope_periods: 0,
        window_periods: 2,
        max_window_free_vars: 12, // strictly less than nl * window_periods = 16
        node_limit: 500,
        seed: 77,
        ..StrategicSettings::default()
    };
    let sched = schedule_underground_strategic(
        &horizon,
        &levels,
        stopes,
        &[mill_dest(), waste_dest()],
        &[],
        &[],
        &[],
        &cap,
        &settings,
    )
    .unwrap();
    assert!(sched.verify().unwrap() <= 1e-9);
    assert!(sched.npv > 0.0);
    assert!(sched.npv <= sched.lp_upper_bound + 1e-6 * sched.lp_upper_bound.abs().max(1.0));
    let sum = sched.summary().unwrap();
    assert!(sum.active_levels.iter().all(|&a| a <= 2));
}

// ---------------------------------------------------------------------------------------------
// Randomized invariants for activity & strategic underground schedules
// ---------------------------------------------------------------------------------------------

#[test]
fn prop_underground_activity_invariants_and_json_roundtrip() {
    run_property(
        "underground_activity_invariants_and_json_roundtrip",
        0x00A1_7711_0001,
        16,
        |rng, trial| {
            let levels = rng.range_usize(2, 4);
            let per_level = rng.range_usize(2, 4);
            let num_stopes = levels * per_level;
            let tt = rng.range_usize(8, 12);

            let (mut faces, mut vertical) = (Vec::new(), Vec::new());
            for l in 0..levels {
                for j in 0..per_level {
                    let k = (l * per_level + j) as u32;
                    if j + 1 < per_level {
                        faces.push((k, k + 1));
                    }
                    if l + 1 < levels {
                        vertical.push((k, k + per_level as u32));
                    }
                }
            }

            // Bipartite primary/secondary colouring invariant: no shared face connects two primaries
            // or two secondaries.
            let ids: Vec<u32> = (0..num_stopes as u32).collect();
            let colours = colour_primary_secondary(num_stopes, &faces, None, Some(&ids))
                .map_err(|e| format!("colouring failed: {e}"))?;
            for &(u, v) in &faces {
                if colours[u as usize] == colours[v as usize] {
                    return Err(format!("shared face ({u}, {v}) got identical colour"));
                }
            }

            let mut dev = DevelopmentInput::default();
            let mut dev_to_stope = Vec::new();
            let mut prev_dec = None;
            for l in 0..levels {
                let z = -100 - 40 * l as i32;
                let dec = dev.segment_id.len() as u32;
                dev.segment_id.push(dec);
                dev.kind.push(0);
                dev.level.push(z);
                dev.length_m.push(rng.range_f64(30.0, 80.0));
                dev.cost_per_m.push(3000.0);
                if let Some(p) = prev_dec {
                    dev.arcs.push((dec, p));
                }
                prev_dec = Some(dec);

                let drv = dev.segment_id.len() as u32;
                dev.segment_id.push(drv);
                dev.kind.push(2);
                dev.level.push(z);
                dev.length_m.push(rng.range_f64(30.0, 70.0));
                dev.cost_per_m.push(2500.0);
                dev.arcs.push((drv, dec));
                for j in 0..per_level {
                    dev_to_stope.push(((l * per_level + j) as u32, drv));
                }
            }

            let tonnes: Vec<f64> = (0..num_stopes).map(|_| rng.range_f64(10e3, 25e3)).collect();
            let au: Vec<f64> = (0..num_stopes).map(|_| rng.range_f64(2.5, 6.5)).collect();
            let stopes = StopeInput {
                stope_id: ids,
                level: (0..num_stopes)
                    .map(|k| -100 - 40 * (k / per_level) as i32)
                    .collect(),
                net_value: (0..num_stopes)
                    .map(|k| tonnes[k] * (au[k] * 40.0 - 50.0))
                    .collect(),
                backfill_m3: tonnes.iter().map(|t| t / 2.8).collect(),
                backfill_cost: tonnes.iter().map(|t| 8.0 * t / 2.8).collect(),
                cure_lag_periods: (0..num_stopes)
                    .map(|_| rng.range_usize(0, 3) as u16)
                    .collect(),
                tonnes,
            };
            let seq = SequenceInput {
                dev_to_stope,
                shared_faces: faces,
                vertical,
                primary: None,
                progression: vec![
                    rng.pick(&[LevelProgression::Overhand, LevelProgression::Underhand]),
                ],
            };
            let net = ActivityNetwork::build(&dev, &stopes, &seq)
                .map_err(|e| format!("network build: {e}"))?;
            let period_years: Vec<f64> = (0..tt).map(|_| rng.range_f64(0.3, 1.1)).collect();
            let horizon = Horizon::new(period_years, rng.range_f64(0.05, 0.12), None, None)
                .map_err(|e| format!("horizon: {e}"))?;
            let rates = [
                RateEntry::new("kind == 'stope'", Some(rng.range_f64(45e3, 95e3)), None).unwrap(),
                RateEntry::new("kind == 'backfill'", None, Some(rng.range_f64(12e3, 30e3)))
                    .unwrap(),
                RateEntry::new("true", Some(rng.range_f64(220.0, 500.0)), None).unwrap(),
            ];
            let max_active = rng.pick(&[None, Some(1), Some(2)]);
            let dev_cap = rng.range_f64(150.0, 400.0);
            let hoist_cap = rng.range_f64(40e3, 95e3);
            let fill_cap = rng.range_f64(14e3, 35e3);
            let cap = UndergroundCapacity::new(
                vec![Some(dev_cap); tt],
                vec![Some(hoist_cap); tt],
                vec![Some(fill_cap); tt],
                max_active,
            )
            .unwrap();
            let sched = schedule_underground_activities(
                net,
                StopeAttributes::from([("au".to_string(), au)]),
                &horizon,
                &rates,
                &cap,
                &ActivitySettings {
                    max_window_free_vars: if trial % 2 == 0 { 600 } else { 0 },
                    node_limit: 1000,
                    seed: 4200 + trial as u64,
                    ..ActivitySettings::default()
                },
            )
            .map_err(|e| format!("schedule_underground_activities: {e}"))?;

            sched.verify().map_err(|e| format!("verify: {e}"))?;
            let tol = 1e-6 * sched.lp_upper_bound.abs().max(1.0);
            if sched.npv > sched.lp_upper_bound + tol {
                return Err(format!(
                    "npv {} > lp_upper_bound {}",
                    sched.npv, sched.lp_upper_bound
                ));
            }
            let sum = sched.summary();
            for t in 0..tt {
                if sum.development_metres[t] > dev_cap * (1.0 + 1e-8) + 1e-8
                    || sum.hoisting_tonnes[t] > hoist_cap * (1.0 + 1e-8) + 1e-8
                    || sum.backfill_m3[t] > fill_cap * (1.0 + 1e-8) + 1e-8
                {
                    return Err(format!("resource cap exceeded in period {t}"));
                }
                if let Some(lim) = max_active
                    && sum.max_active_stopes[t] > lim
                {
                    return Err(format!(
                        "active stopes {} > {lim} in period {t}",
                        sum.max_active_stopes[t]
                    ));
                }
            }
            let round = UndergroundSchedule::from_json(
                &sched.to_json().map_err(|e| format!("to_json: {e}"))?,
            )
            .map_err(|e| format!("from_json: {e}"))?;
            if round != sched {
                return Err("UndergroundSchedule JSON round-trip mismatch".into());
            }
            Ok(())
        },
    );
}

#[test]
fn prop_underground_strategic_invariants_and_json_roundtrip() {
    run_property(
        "underground_strategic_invariants_and_json_roundtrip",
        0x00A1_7711_0002,
        16,
        |rng, trial| {
            let levels = rng.range_usize(2, 5);
            let per_level = rng.range_usize(2, 4);
            let m = levels * per_level;
            let tt = rng.range_usize(6, 10);

            let (mut faces, mut vertical) = (Vec::new(), Vec::new());
            for l in 0..levels {
                for j in 0..per_level {
                    let k = (l * per_level + j) as u32;
                    if j + 1 < per_level {
                        faces.push((k, k + 1));
                    }
                    if l + 1 < levels {
                        vertical.push((k, k + per_level as u32));
                    }
                }
            }
            let ids: Vec<i32> = (0..levels).map(|l| -100 - 50 * l as i32).collect();
            let max_open = rng.pick(&[None, Some(1), Some(2)]);
            let spec = LevelOpeningSpec::new(
                ids.clone(),
                (0..levels).map(|_| rng.range_f64(5e4, 2.5e5)).collect(),
                (0..levels).map(|_| rng.range_f64(40.0, 120.0)).collect(),
                ids.windows(2).map(|w| (w[1], w[0])).collect(),
                max_open,
            )
            .unwrap();
            let tonnes: Vec<f64> = (0..m).map(|_| rng.range_f64(8e3, 18e3)).collect();
            let au: Vec<f64> = (0..m).map(|_| rng.range_f64(0.4, 7.0)).collect();
            let stopes = StrategicStopes {
                stope_id: (0..m as u32).collect(),
                coords: (0..m)
                    .map(|k| {
                        [
                            25.0 * (k % per_level) as f64,
                            0.0,
                            f64::from(ids[k / per_level]),
                        ]
                    })
                    .collect(),
                level: (0..m).map(|k| ids[k / per_level]).collect(),
                attributes: BTreeMap::from([("au".to_string(), au)]),
                mining_cost_per_t: vec![20.0; m],
                backfill_m3: tonnes.iter().map(|t| t / 2.8).collect(),
                backfill_cost_per_m3: vec![6.0; m],
                drive_metres: vec![rng.range_f64(20.0, 45.0); m],
                cure_lag_periods: (0..m).map(|_| rng.range_usize(0, 2) as u16).collect(),
                cure_lag_days: None,
                tonnes,
            };
            let max_active_levels = rng.pick(&[None, Some(1), Some(2)]);
            let max_active_stopes = rng.pick(&[None, Some(1), Some(2)]);
            let dev_cap = rng.range_f64(180.0, 400.0);
            let hoist_cap = rng.range_f64(2.5e4, 6.0e4);
            let fill_cap = rng.range_f64(1.0e4, 2.5e4);
            let cap = UndergroundCapacity::new(
                vec![Some(dev_cap); tt],
                vec![Some(hoist_cap); tt],
                vec![Some(fill_cap); tt],
                max_active_stopes,
            )
            .unwrap();
            let limits = [CapacityLimit::new(
                "milling".into(),
                "destination_tonnes:mill".into(),
                vec![Some(rng.range_f64(2.0e4, 5.0e4)); tt],
                None,
            )
            .unwrap()];
            let blending = if rng.gen_bool() {
                vec![BlendingConstraint {
                    destination: "mill".into(),
                    attribute: "au".into(),
                    min_grade: vec![Some(2.0); tt],
                    max_grade: vec![Some(5.5); tt],
                    soft_penalty_per_unit: rng.pick(&[None, Some(5.0)]),
                }]
            } else {
                vec![]
            };
            let settings = StrategicSettings {
                shared_faces: faces,
                vertical,
                progression: vec![
                    rng.pick(&[LevelProgression::Overhand, LevelProgression::Underhand]),
                ],
                max_active_levels_per_period: max_active_levels,
                exact_threshold_stope_periods: if trial % 3 == 0 { 2000 } else { 0 },
                window_periods: 2,
                max_window_free_vars: if trial % 2 == 0 { 8 } else { 600 },
                node_limit: 500,
                seed: 5200 + trial as u64,
                ..StrategicSettings::default()
            };
            let horizon = Horizon::new(vec![0.5; tt], 0.1, None, None).unwrap();
            let sched = schedule_underground_strategic(
                &horizon,
                &spec,
                stopes,
                &[mill_dest(), waste_dest()],
                &[],
                &limits,
                &blending,
                &cap,
                &settings,
            )
            .map_err(|e| format!("schedule_underground_strategic: {e}"))?;

            sched.verify().map_err(|e| format!("verify: {e}"))?;
            let tol = 1e-6 * sched.lp_upper_bound.abs().max(1.0);
            if sched.npv > sched.lp_upper_bound + tol {
                return Err(format!(
                    "npv {} > lp_upper_bound {}",
                    sched.npv, sched.lp_upper_bound
                ));
            }
            let sum = sched.summary().map_err(|e| format!("summary: {e}"))?;
            for t in 0..tt {
                if let Some(lim) = max_open
                    && sum.levels_opened[t] > lim
                {
                    return Err(format!("levels opened {} > {lim}", sum.levels_opened[t]));
                }
                if let Some(lim) = max_active_levels
                    && sum.active_levels[t] > lim
                {
                    return Err(format!("active levels {} > {lim}", sum.active_levels[t]));
                }
                if let Some(lim) = max_active_stopes
                    && sum.max_active_stopes[t] > lim
                {
                    return Err(format!(
                        "active stopes {} > {lim}",
                        sum.max_active_stopes[t]
                    ));
                }
            }
            let json = sched.to_json().map_err(|e| format!("to_json: {e}"))?;
            let round = UndergroundStrategicSchedule::from_json(&json)
                .map_err(|e| format!("from_json: {e}"))?;
            round.verify().map_err(|e| format!("round verify: {e}"))?;
            if round.stope_period != sched.stope_period
                || round.fill_period != sched.fill_period
                || round.level_open_period != sched.level_open_period
                || round.arcs != sched.arcs
                || round.is_primary != sched.is_primary
                || round.method != sched.method
                || (round.npv - sched.npv).abs() > 1e-12 * sched.npv.abs().max(1.0)
                || (round.lp_upper_bound - sched.lp_upper_bound).abs()
                    > 1e-12 * sched.lp_upper_bound.abs().max(1.0)
                || round.to_json().map_err(|e| format!("re-json: {e}"))? != json
            {
                return Err("UndergroundStrategicSchedule JSON round-trip mismatch".into());
            }
            Ok(())
        },
    );
}
