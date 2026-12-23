//! Randomized property-based regression tests for historical bug fixes in
//! `minescheduling-underground`.
//!
//! Uses a self-contained deterministic seeded SplitMix64 property runner (no external
//! `proptest` dependency) with explicit seed and trial diagnostics on failure.

use std::collections::BTreeMap;

use minescheduling_core::{
    CapacityLimit, DestinationKind, DestinationRule, Horizon, SchedulingError,
};
use minescheduling_openpit::{BlendingConstraint, EdgeMethod, StockpileSpec};
use minescheduling_underground::{
    ActivityKind, ActivityNetwork, ActivityNode, ActivitySettings, DevelopmentInput,
    LevelOpeningSpec, LevelProgression, RateEntry, SequenceInput, StopeAttributes, StopeInput,
    StrategicSettings, StrategicStopes, UndergroundCapacity, colour_primary_secondary,
    period_rates, schedule_underground_activities, schedule_underground_strategic,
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

type Pairs = Vec<(u32, u32)>;

fn grid_pairs(levels: usize, per_level: usize) -> (Pairs, Pairs) {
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
    (faces, vertical)
}

fn mill_and_waste() -> [DestinationRule; 2] {
    [
        DestinationRule::new(
            "mill".into(),
            DestinationKind::Mill,
            Some("au".into()),
            0.92,
            45.0,
            20.0,
            0.0,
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

// ---------------------------------------------------------------------------------------------
// Bug fix e09e4a3 / 08c848a:
// "docs(design): fix milestone formulations" & M2 underground activity scheduling.
// Fixes finish-to-start lag off-by-one (successor j must start at >= finish[i] + 1 + lag,
// with zero same-period overlap even when lag == 0; backfill strictly after production)
// and RateEntry per-year vs per-period rate unit scaling across non-uniform horizons.
// ---------------------------------------------------------------------------------------------

#[test]
fn prop_m2_finish_to_start_lags_and_nonuniform_horizon() {
    run_property(
        "m2_finish_to_start_lags_and_nonuniform_horizon",
        0xE09E_4A30_0001,
        48,
        |rng, trial| {
            let levels = rng.range_usize(2, 4);
            let per_level = rng.range_usize(2, 4);
            let num_stopes = levels * per_level;
            let periods = rng.range_usize(10, 15);
            let (shared_faces, vertical) = grid_pairs(levels, per_level);

            let mut dev = DevelopmentInput::default();
            let mut dev_to_stope = Vec::new();
            let mut prev_decline = None;
            for l in 0..levels {
                let z = -100 - 50 * l as i32;
                let mut push = |kind: u8, len: f64, cost: f64, pred: Option<u32>| {
                    let s = dev.segment_id.len() as u32;
                    dev.segment_id.push(s);
                    dev.kind.push(kind);
                    dev.level.push(z);
                    dev.length_m.push(len);
                    dev.cost_per_m.push(cost);
                    if let Some(p) = pred {
                        dev.arcs.push((s, p));
                    }
                    s
                };
                let dec = push(0, rng.range_f64(40.0, 120.0), 4000.0, prev_decline);
                prev_decline = Some(dec);
                let mut prev = push(1, rng.range_f64(25.0, 70.0), 3500.0, Some(dec));
                for j in 0..per_level {
                    if j % 2 == 0 {
                        prev = push(2, rng.range_f64(25.0, 80.0), 3000.0, Some(prev));
                    }
                    dev_to_stope.push(((l * per_level + j) as u32, prev));
                }
            }

            let tonnes: Vec<f64> = (0..num_stopes).map(|_| rng.range_f64(15e3, 35e3)).collect();
            let au: Vec<f64> = (0..num_stopes).map(|_| rng.range_f64(2.5, 7.0)).collect();
            let cure_lags: Vec<u16> = (0..num_stopes)
                .map(|_| rng.range_usize(0, 4) as u16)
                .collect();
            let stopes = StopeInput {
                stope_id: (0..num_stopes as u32).collect(),
                level: (0..num_stopes)
                    .map(|k| -100 - 50 * (k / per_level) as i32)
                    .collect(),
                net_value: (0..num_stopes)
                    .map(|k| tonnes[k] * (au[k] * 0.92 * 48.0 - 55.0))
                    .collect(),
                backfill_m3: tonnes.iter().map(|t| t / 2.8).collect(),
                backfill_cost: tonnes.iter().map(|t| 10.0 * t / 2.8).collect(),
                cure_lag_periods: cure_lags,
                tonnes,
            };

            let prog = if rng.gen_bool() {
                vec![rng.pick(&[LevelProgression::Overhand, LevelProgression::Underhand])]
            } else {
                // Consistent direction per strike column keeps the vertical + face graph acyclic.
                (0..vertical.len())
                    .map(|idx| {
                        if (idx % per_level) % 2 == 0 {
                            LevelProgression::Overhand
                        } else {
                            LevelProgression::Underhand
                        }
                    })
                    .collect()
            };
            let seq = SequenceInput {
                dev_to_stope,
                shared_faces,
                vertical,
                primary: None,
                progression: prog,
            };
            let network = ActivityNetwork::build(&dev, &stopes, &seq)
                .map_err(|e| format!("network build failed: {e}"))?;

            // Non-uniform period lengths in years.
            let period_years: Vec<f64> = (0..periods).map(|_| rng.range_f64(0.25, 1.25)).collect();
            let horizon = Horizon::new(period_years, rng.range_f64(0.05, 0.15), None, None)
                .map_err(|e| format!("horizon error: {e}"))?;

            let rates = [
                RateEntry::new("kind == 'stope'", Some(rng.range_f64(50e3, 120e3)), None).unwrap(),
                RateEntry::new("kind == 'backfill'", None, Some(rng.range_f64(15e3, 35e3)))
                    .unwrap(),
                RateEntry::new("true", Some(rng.range_f64(250.0, 600.0)), None).unwrap(),
            ];
            let cap = UndergroundCapacity::new(
                vec![Some(rng.range_f64(180.0, 450.0)); periods],
                vec![Some(rng.range_f64(45e3, 110e3)); periods],
                vec![Some(rng.range_f64(16e3, 45e3)); periods],
                rng.pick(&[None, Some(1), Some(2)]),
            )
            .unwrap();
            let settings = ActivitySettings {
                // Exercise both exact MIP and heuristic/window paths across trials.
                max_window_free_vars: if trial % 3 == 0 { 600 } else { 0 },
                node_limit: 2000,
                seed: 100 + trial as u64,
                ..ActivitySettings::default()
            };

            let sched = schedule_underground_activities(
                network,
                StopeAttributes::from([("au".to_string(), au)]),
                &horizon,
                &rates,
                &cap,
                &settings,
            )
            .map_err(|e| format!("schedule_underground_activities failed: {e}"))?;

            let err = sched
                .verify()
                .map_err(|e| format!("verify() failed: {e}"))?;
            if err > 1e-6 {
                return Err(format!("verify() residual {err} > 1e-6"));
            }

            // Finish-to-start lag invariant (e09e4a3): strictly start[j] >= finish[i] + 1 + lag,
            // even when lag == 0 (no same-period overlap).
            for arc in &sched.network.arcs {
                let (i, j) = (arc.pred as usize, arc.succ as usize);
                let sj = sched.start_period[j];
                if sj >= 0 {
                    let fi = sched.finish_period[i];
                    if fi < 0 {
                        return Err(format!(
                            "successor {} started at {sj} while predecessor {} is unscheduled",
                            sched.network.label(j),
                            sched.network.label(i)
                        ));
                    }
                    let min_start = fi + 1 + i32::from(arc.lag_periods);
                    if sj < min_start {
                        return Err(format!(
                            "arc ({} -> {}, lag={}) violated: start[{j}]={sj} < finish[{i}]+1+lag={min_start}",
                            sched.network.label(i),
                            sched.network.label(j),
                            arc.lag_periods
                        ));
                    }
                }
            }

            // Backfill must start and finish strictly after stope production finishes.
            for m in 0..sched.network.num_stopes {
                let (p, b) = (sched.network.production(m), sched.network.backfill(m));
                if sched.finish_period[p] >= 0
                    && (sched.start_period[b] < sched.finish_period[p] + 1
                        || sched.finish_period[b] <= sched.finish_period[p])
                {
                    return Err(format!(
                        "stope {m}: prod finish {}, backfill ({}, {})",
                        sched.finish_period[p], sched.start_period[b], sched.finish_period[b]
                    ));
                }
            }

            let tol = 1e-6 * sched.lp_upper_bound.abs().max(1.0);
            if sched.npv > sched.lp_upper_bound + tol {
                return Err(format!(
                    "npv {} exceeds lp_upper_bound {}",
                    sched.npv, sched.lp_upper_bound
                ));
            }
            Ok(())
        },
    );
}

#[test]
fn prop_m2_rate_unit_invariance_and_dt_scaling() {
    run_property(
        "m2_rate_unit_invariance_and_dt_scaling",
        0xE09E_4A30_0002,
        128,
        |rng, trial| {
            let kinds = [
                ActivityKind::Decline,
                ActivityKind::LevelAccess,
                ActivityKind::OreDrive,
                ActivityKind::StopeProduction,
                ActivityKind::Backfill,
            ];
            let n_nodes = rng.range_usize(3, 12);
            let nodes: Vec<ActivityNode> = (0..n_nodes)
                .map(|i| ActivityNode {
                    id: i as u32,
                    external_id: i as u32,
                    kind: rng.pick(&kinds),
                    level: -50 * (rng.range_usize(1, 6) as i32),
                    quantity: rng.range_f64(50.0, 5000.0),
                    net_value: rng.range_f64(-1e4, 1e5),
                    primary: None,
                })
                .collect();

            let tt = rng.range_usize(3, 10);
            let dt = rng.range_f64(0.1, 2.0);
            let rate_per_year = rng.range_f64(10.0, 400.0);

            // 1) Uniform horizon: rate_per_year(r) == rate_per_period(r * dt).
            let uniform = Horizon::new(vec![dt; tt], 0.1, None, None).unwrap();
            let tbl_year = [RateEntry::new("true", Some(rate_per_year), None).unwrap()];
            let tbl_period = [RateEntry::new("true", None, Some(rate_per_year * dt)).unwrap()];
            let rho_year = period_rates(&tbl_year, &nodes, &uniform).unwrap();
            let rho_period = period_rates(&tbl_period, &nodes, &uniform).unwrap();
            for (k, (&a, &b)) in rho_year.iter().zip(&rho_period).enumerate() {
                if (a - b).abs() > 1e-12 {
                    return Err(format!(
                        "uniform horizon mismatch at {k}: per_year={a} vs per_period={b}"
                    ));
                }
            }

            // 2) Non-uniform horizon: uncapped rho[a, t] scales proportionally with dt[t].
            let dts: Vec<f64> = (0..tt).map(|_| rng.range_f64(0.15, 1.8)).collect();
            let non_uniform = Horizon::new(dts.clone(), 0.1, None, None).unwrap();
            let rho_nu = period_rates(&tbl_year, &nodes, &non_uniform).unwrap();
            for (a, node) in nodes.iter().enumerate() {
                for (t, &dt_t) in dts.iter().enumerate() {
                    let expected = ((rate_per_year * dt_t) / node.quantity).min(1.0);
                    let got = rho_nu[a * tt + t];
                    if (got - expected).abs() > 1e-12 {
                        return Err(format!(
                            "non-uniform scaling mismatch node={a} t={t}: got={got} expected={expected}"
                        ));
                    }
                    // When uncapped (< 1.0), rho / dt_t must equal rate_per_year / quantity.
                    if got < 1.0 - 1e-12 {
                        let ratio = got / dt_t;
                        let target = rate_per_year / node.quantity;
                        if (ratio - target).abs() > 1e-12 * target.max(1.0) {
                            return Err(format!(
                                "proportionality failed node={a} t={t}: rho/dt={ratio} != r/q={target}"
                            ));
                        }
                    }
                }
            }

            // 3) End-to-end schedule equivalence on uniform horizons (subset of trials for speed).
            if trial < 16 {
                let dev = DevelopmentInput {
                    segment_id: vec![0, 1],
                    kind: vec![0, 2],
                    level: vec![-100, -100],
                    length_m: vec![rng.range_f64(60.0, 180.0), rng.range_f64(40.0, 120.0)],
                    cost_per_m: vec![2000.0, 1500.0],
                    arcs: vec![(1, 0)],
                };
                let stopes = StopeInput {
                    stope_id: vec![0, 1],
                    level: vec![-100, -100],
                    tonnes: vec![15e3, 18e3],
                    net_value: vec![1.2e6, 1.4e6],
                    backfill_m3: vec![5e3, 6e3],
                    backfill_cost: vec![5e4, 6e4],
                    cure_lag_periods: vec![0, 1],
                };
                let seq = SequenceInput {
                    dev_to_stope: vec![(0, 1), (1, 1)],
                    shared_faces: vec![(0, 1)],
                    vertical: vec![],
                    primary: None,
                    progression: vec![LevelProgression::Overhand],
                };
                let net = ActivityNetwork::build(&dev, &stopes, &seq).unwrap();
                let h = Horizon::new(vec![dt; 8], 0.1, None, None).unwrap();
                let r_dev = rng.range_f64(150.0, 300.0);
                let r_stope = rng.range_f64(40e3, 80e3);
                let r_fill = rng.range_f64(15e3, 35e3);
                let rates_yr = [
                    RateEntry::new("kind == 'stope'", Some(r_stope), None).unwrap(),
                    RateEntry::new("kind == 'backfill'", Some(r_fill), None).unwrap(),
                    RateEntry::new("true", Some(r_dev), None).unwrap(),
                ];
                let rates_per = [
                    RateEntry::new("kind == 'stope'", None, Some(r_stope * dt)).unwrap(),
                    RateEntry::new("kind == 'backfill'", None, Some(r_fill * dt)).unwrap(),
                    RateEntry::new("true", None, Some(r_dev * dt)).unwrap(),
                ];
                let cap = UndergroundCapacity::default();
                let s_yr = schedule_underground_activities(
                    net.clone(),
                    StopeAttributes::new(),
                    &h,
                    &rates_yr,
                    &cap,
                    &ActivitySettings::default(),
                )
                .unwrap();
                let s_per = schedule_underground_activities(
                    net,
                    StopeAttributes::new(),
                    &h,
                    &rates_per,
                    &cap,
                    &ActivitySettings::default(),
                )
                .unwrap();
                if s_yr.start_period != s_per.start_period
                    || s_yr.finish_period != s_per.finish_period
                    || (s_yr.npv - s_per.npv).abs() > 1e-9 * s_yr.npv.abs().max(1.0)
                {
                    return Err(format!(
                        "schedule mismatch between per_year and per_period: npv {} vs {}",
                        s_yr.npv, s_per.npv
                    ));
                }
            }

            Ok(())
        },
    );
}

// ---------------------------------------------------------------------------------------------
// Bug fix 5e1ac85:
// "perf(underground): search list schedules, bound the strategic LP by decomposition,
// and open deep levels over several periods"
// Verifies that deep levels requiring multiple periods of development / level openings
// produce feasible schedules passing verify() with npv <= lp_upper_bound, and that the
// strategic decomposition LP bound matches the full simplex LP bound when lower <= 0.
// ---------------------------------------------------------------------------------------------

#[test]
fn prop_strategic_deep_levels_open_over_multiple_periods() {
    let mut multi_period_openings_observed = 0usize;
    run_property(
        "strategic_deep_levels_open_over_multiple_periods",
        0x5E1A_C850_0001,
        40,
        |rng, trial| {
            let levels = rng.range_usize(3, 6);
            let per_level = rng.range_usize(2, 4);
            let m = levels * per_level;
            let periods = rng.range_usize(12, 18);
            let (shared_faces, vertical) = grid_pairs(levels, per_level);

            let ids: Vec<i32> = (0..levels).map(|l| -100 - 50 * l as i32).collect();
            let dev_limit = rng.range_f64(220.0, 320.0);
            // Each level's access fits within one period, but consecutive levels combined exceed
            // dev_limit_per_period, forcing deep levels to open across several periods.
            let access_metres: Vec<f64> = (0..levels)
                .map(|_| rng.range_f64(0.60 * dev_limit, 0.85 * dev_limit))
                .collect();
            let total_access: f64 = access_metres.iter().sum();
            if total_access <= dev_limit {
                return Err("generator bug: total access must exceed dev_limit".into());
            }

            let spec = LevelOpeningSpec::new(
                ids.clone(),
                (0..levels).map(|_| rng.range_f64(0.1e6, 0.5e6)).collect(),
                access_metres,
                ids.windows(2).map(|w| (w[1], w[0])).collect(),
                rng.pick(&[None, Some(1)]),
            )
            .unwrap();

            // Make deeper levels rich so the optimizer genuinely wants to open deep levels.
            let tonnes: Vec<f64> = (0..m).map(|_| rng.range_f64(15e3, 28e3)).collect();
            let au: Vec<f64> = (0..m)
                .map(|k| {
                    let depth_bonus = 1.0 + 0.4 * (k / per_level) as f64;
                    rng.range_f64(3.0, 5.5) + depth_bonus
                })
                .collect();
            let stopes = StrategicStopes {
                stope_id: (0..m as u32).collect(),
                coords: (0..m)
                    .map(|k| {
                        [
                            30.0 * (k % per_level) as f64,
                            0.0,
                            f64::from(ids[k / per_level]),
                        ]
                    })
                    .collect(),
                level: (0..m).map(|k| ids[k / per_level]).collect(),
                attributes: BTreeMap::from([("au".to_string(), au)]),
                mining_cost_per_t: vec![20.0; m],
                backfill_m3: tonnes.iter().map(|t| t / 2.8).collect(),
                backfill_cost_per_m3: vec![10.0; m],
                drive_metres: vec![rng.range_f64(30.0, 55.0); m],
                cure_lag_periods: (0..m).map(|_| rng.range_usize(0, 3) as u16).collect(),
                cure_lag_days: None,
                tonnes,
            };

            let dests = mill_and_waste();
            let limits = [CapacityLimit::new(
                "milling".into(),
                "destination_tonnes:mill".into(),
                vec![Some(rng.range_f64(60e3, 120e3)); periods],
                None,
            )
            .unwrap()];
            let cap = UndergroundCapacity::new(
                vec![Some(dev_limit); periods],
                vec![Some(rng.range_f64(60e3, 120e3)); periods],
                vec![Some(rng.range_f64(25e3, 50e3)); periods],
                rng.pick(&[None, Some(2)]),
            )
            .unwrap();
            let settings = StrategicSettings {
                shared_faces,
                vertical,
                progression: vec![
                    rng.pick(&[LevelProgression::Overhand, LevelProgression::Underhand]),
                ],
                drive_cost_per_m: 2000.0,
                max_active_levels_per_period: rng.pick(&[None, Some(2)]),
                // Test heuristic list schedule search directly (the 5e1ac85 path).
                exact_threshold_stope_periods: 0,
                node_limit: 500,
                seed: 200 + trial as u64,
                ..StrategicSettings::default()
            };
            let horizon = Horizon::new(vec![0.25; periods], 0.10, None, None).unwrap();

            let sched = schedule_underground_strategic(
                &horizon,
                &spec,
                stopes,
                &dests,
                &[],
                &limits,
                &[],
                &cap,
                &settings,
            )
            .map_err(|e| format!("schedule_underground_strategic failed: {e}"))?;

            let err = sched
                .verify()
                .map_err(|e| format!("verify() failed: {e}"))?;
            if err > 1e-6 {
                return Err(format!("verify() balance residual {err} > 1e-6"));
            }

            // Check level opening progression order.
            for &(succ_id, pred_id) in &spec.predecessor_levels {
                let si = spec.index_of(succ_id).unwrap();
                let pi = spec.index_of(pred_id).unwrap();
                let (os, op) = (sched.level_open_period[si], sched.level_open_period[pi]);
                if os >= 0 && (op < 0 || op > os) {
                    return Err(format!(
                        "level {succ_id} opened at {os} before predecessor {pred_id} at {op}"
                    ));
                }
            }

            // Check stope cure lags.
            for &(succ, pred, lag) in &sched.arcs {
                let ps = sched.stope_period[succ as usize];
                if ps >= 0 {
                    let fp = sched.fill_period[pred as usize];
                    if fp < 0 || ps < fp + 1 + i32::from(lag) {
                        return Err(format!(
                            "stope {succ} mined at {ps} before pred {pred} fill {fp} + 1 + lag {lag}"
                        ));
                    }
                }
            }

            let tol = 1e-6 * sched.lp_upper_bound.abs().max(1.0);
            if sched.npv > sched.lp_upper_bound + tol {
                return Err(format!(
                    "npv {} exceeds lp_upper_bound {}",
                    sched.npv, sched.lp_upper_bound
                ));
            }

            let max_open = sched
                .level_open_period
                .iter()
                .copied()
                .filter(|&o| o >= 0)
                .max();
            if max_open.is_some_and(|o| o >= 2) {
                multi_period_openings_observed += 1;
            }
            Ok(())
        },
    );
    assert!(
        multi_period_openings_observed >= 20,
        "expected deep levels to open across >=3 periods in at least half of trials, got {multi_period_openings_observed}"
    );
}

#[test]
fn prop_strategic_decomposition_lp_matches_full_lp() {
    let mut positive_instances = 0usize;
    run_property(
        "strategic_decomposition_lp_matches_full_lp",
        0x5E1A_C850_0002,
        32,
        |rng, trial| {
            let levels = rng.range_usize(3, 5);
            let per_level = rng.range_usize(2, 4);
            let m = levels * per_level;
            let periods = rng.range_usize(8, 11);
            let (shared_faces, vertical) = grid_pairs(levels, per_level);

            let ids: Vec<i32> = (0..levels).map(|l| -100 - 50 * l as i32).collect();
            let dev_cap = rng.range_f64(250.0, 500.0);
            let spec = LevelOpeningSpec::new(
                ids.clone(),
                (0..levels).map(|_| rng.range_f64(1e5, 8e5)).collect(),
                (0..levels).map(|_| rng.range_f64(60.0, 220.0)).collect(),
                ids.windows(2).map(|w| (w[1], w[0])).collect(),
                rng.pick(&[None, Some(1)]),
            )
            .unwrap();

            let tonnes: Vec<f64> = (0..m).map(|_| rng.range_f64(8e3, 22e3)).collect();
            let au: Vec<f64> = (0..m).map(|_| rng.range_f64(1.0, 6.5)).collect();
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
                attributes: BTreeMap::from([("au".to_string(), au.clone())]),
                mining_cost_per_t: vec![25.0; m],
                backfill_m3: tonnes.iter().map(|t| t / 2.8).collect(),
                backfill_cost_per_m3: vec![6.0; m],
                drive_metres: vec![45.0; m],
                cure_lag_periods: (0..m).map(|_| rng.range_usize(0, 2) as u16).collect(),
                cure_lag_days: None,
                tonnes: tonnes.clone(),
            };

            let dests = mill_and_waste();
            let piles = if rng.gen_bool() {
                vec![StockpileSpec {
                    name: "pile".into(),
                    binning_attribute: "au".into(),
                    num_bins: 2,
                    bin_edges: Some(vec![0.0, 3.0, 7.0]),
                    edge_method: EdgeMethod::Dp,
                    min_grade: None,
                    max_grade: None,
                    max_capacity_tonnes: Some(3e4),
                    holding_cost_per_t: 0.1,
                    reclaim_destinations: vec!["mill".into()],
                    reclaim_cost_per_t: 1.0,
                }]
            } else {
                vec![]
            };
            // Capacity limits have lower = None (lower <= 0), so ClosureLp decomposition applies.
            let limits = [CapacityLimit::new(
                "milling".into(),
                "destination_tonnes:mill".into(),
                vec![Some(rng.range_f64(1.5e4, 4.5e4)); periods],
                None,
            )
            .unwrap()];
            let blending = if rng.gen_bool() {
                vec![BlendingConstraint {
                    destination: "mill".into(),
                    attribute: "au".into(),
                    min_grade: vec![Some(2.8); periods],
                    max_grade: vec![Some(5.2); periods],
                    soft_penalty_per_unit: rng.pick(&[None, Some(4.0)]),
                }]
            } else {
                vec![]
            };
            let cap = UndergroundCapacity::new(
                vec![Some(dev_cap); periods],
                vec![Some(rng.range_f64(2.5e4, 5.5e4)); periods],
                vec![Some(rng.range_f64(6e3, 1.8e4)); periods],
                rng.pick(&[None, Some(1), Some(2)]),
            )
            .unwrap();
            let settings = StrategicSettings {
                shared_faces,
                vertical,
                progression: vec![
                    rng.pick(&[LevelProgression::Overhand, LevelProgression::Underhand]),
                ],
                max_active_levels_per_period: rng.pick(&[None, Some(1), Some(2)]),
                exact_threshold_stope_periods: 0,
                node_limit: 500,
                seed: 300 + trial as u64,
                ..StrategicSettings::default()
            };
            let horizon = Horizon::new(vec![0.5; periods], 0.10, None, None).unwrap();

            // Full simplex LP path: m * periods <= 2000 (DIRECT_LP).
            let full = schedule_underground_strategic(
                &horizon,
                &spec,
                stopes.clone(),
                &dests,
                &piles,
                &limits,
                &blending,
                &cap,
                &settings,
            )
            .map_err(|e| format!("full LP solve failed: {e}"))?;

            // Decomposition LP path: append one unreachable dummy level whose access_metres
            // exceeds total horizon development capacity, holding enough dummy stopes so
            // (m + m_pad) * periods > 2000 (DIRECT_LP). Every dummy stope gets mine_from == T,
            // contributing zero closure nodes and leaving the exact LP value unchanged while
            // routing through `strat.relax` (ClosureLp BZ decomposition).
            let m_pad = (2001usize).div_ceil(periods).saturating_sub(m).max(1);
            let dummy_level = -999_999;
            let mut pad_ids = spec.level_id.clone();
            pad_ids.push(dummy_level);
            let mut pad_cap_cost = spec.capital_cost.clone();
            pad_cap_cost.push(0.0);
            let mut pad_access = spec.access_metres.clone();
            pad_access.push(dev_cap * (periods as f64) * 10.0 + 1e6);
            let pad_spec = LevelOpeningSpec::new(
                pad_ids,
                pad_cap_cost,
                pad_access,
                spec.predecessor_levels.clone(),
                spec.max_levels_opened_per_period,
            )
            .unwrap();

            let mut pad_stopes = stopes;
            for k in 0..m_pad {
                pad_stopes.stope_id.push((m + k) as u32);
                pad_stopes.coords.push([0.0, 0.0, f64::from(dummy_level)]);
                pad_stopes.level.push(dummy_level);
                pad_stopes.tonnes.push(1.0);
                pad_stopes.attributes.get_mut("au").unwrap().push(0.0);
                pad_stopes.mining_cost_per_t.push(0.0);
                pad_stopes.backfill_m3.push(0.0);
                pad_stopes.backfill_cost_per_m3.push(0.0);
                pad_stopes.drive_metres.push(0.0);
                pad_stopes.cure_lag_periods.push(0);
            }

            let decomp = schedule_underground_strategic(
                &horizon, &pad_spec, pad_stopes, &dests, &piles, &limits, &blending, &cap,
                &settings,
            )
            .map_err(|e| format!("decomposition LP solve failed: {e}"))?;

            full.verify().map_err(|e| format!("full verify: {e}"))?;
            decomp.verify().map_err(|e| format!("decomp verify: {e}"))?;

            let scale = full.lp_upper_bound.abs().max(1.0);
            let diff = decomp.lp_upper_bound - full.lp_upper_bound;
            if !(-1e-7 * scale..=1e-5 * scale).contains(&diff) {
                return Err(format!(
                    "LP bound mismatch: decomp={} vs full={} (diff={diff}, scale={scale})",
                    decomp.lp_upper_bound, full.lp_upper_bound
                ));
            }
            if full.lp_upper_bound > 0.0 {
                positive_instances += 1;
            }
            Ok(())
        },
    );
    assert!(
        positive_instances >= 24,
        "expected most randomized strategic instances to be profitable, got {positive_instances}"
    );
}

// ---------------------------------------------------------------------------------------------
// Bug fix 8f1c953:
// "feat(underground,stochastic): add per-pair level progression, combined precedence_arcs"
// Verifies acyclic per-pair level progressions (top-down, bottom-up, mixed), rejection of
// injected cycles with InvalidInput, primary/secondary 2-colouring on random bipartite grids,
// and rejection of injected odd cycles.
// ---------------------------------------------------------------------------------------------

#[test]
fn prop_per_pair_level_progression_and_cycle_rejection() {
    run_property(
        "per_pair_level_progression_and_cycle_rejection",
        0x8F1C_9530_0001,
        64,
        |rng, trial| {
            let levels = rng.range_usize(2, 5);
            let cols = rng.range_usize(2, 4);
            let m = levels * cols;
            let (shared_faces, vertical) = grid_pairs(levels, cols);

            // Pick top-down (Underhand), bottom-up (Overhand), or mixed per column.
            let mode = trial % 3;
            let col_dirs: Vec<LevelProgression> = (0..cols)
                .map(|_| match mode {
                    0 => LevelProgression::Overhand,
                    1 => LevelProgression::Underhand,
                    _ => rng.pick(&[LevelProgression::Overhand, LevelProgression::Underhand]),
                })
                .collect();
            let per_pair_prog: Vec<LevelProgression> = vertical
                .iter()
                .map(|&(a, _)| col_dirs[a as usize % cols])
                .collect();

            // Build acyclic network with per-pair vertical progressions (no shared faces when
            // adjacent columns have opposing vertical directions, to guarantee acyclicity).
            let faces_acyclic: Vec<(u32, u32)> = if mode == 2 {
                shared_faces
                    .iter()
                    .copied()
                    .filter(|&(a, b)| col_dirs[a as usize % cols] == col_dirs[b as usize % cols])
                    .collect()
            } else {
                shared_faces.clone()
            };

            let dev = DevelopmentInput {
                segment_id: vec![0],
                kind: vec![0],
                level: vec![-100],
                length_m: vec![40.0],
                cost_per_m: vec![1000.0],
                arcs: vec![],
            };
            let cure_lags: Vec<u16> = (0..m).map(|_| rng.range_usize(0, 2) as u16).collect();
            let stopes = StopeInput {
                stope_id: (0..m as u32).collect(),
                level: (0..m).map(|k| -100 - 50 * (k / cols) as i32).collect(),
                tonnes: vec![10e3; m],
                net_value: (0..m).map(|_| rng.range_f64(5e5, 2e6)).collect(),
                backfill_m3: vec![3e3; m],
                backfill_cost: vec![2e4; m],
                cure_lag_periods: cure_lags.clone(),
            };
            let seq = SequenceInput {
                dev_to_stope: (0..m as u32).map(|k| (k, 0)).collect(),
                shared_faces: faces_acyclic,
                vertical: vertical.clone(),
                primary: None,
                progression: per_pair_prog.clone(),
            };
            let net = ActivityNetwork::build(&dev, &stopes, &seq)
                .map_err(|e| format!("acyclic per-pair network rejected: {e}"))?;

            // Verify every vertical pair generated the exact P6 arc direction and lag.
            for (row, &(a, b)) in vertical.iter().enumerate() {
                let (lower, upper) = if stopes.level[a as usize] < stopes.level[b as usize] {
                    (a as usize, b as usize)
                } else {
                    (b as usize, a as usize)
                };
                let (first, second) = match per_pair_prog[row] {
                    LevelProgression::Overhand => (lower, upper),
                    LevelProgression::Underhand => (upper, lower),
                };
                let want_pred = net.backfill(first) as u32;
                let want_succ = net.production(second) as u32;
                let arc = net
                    .arcs
                    .iter()
                    .find(|x| x.pred == want_pred && x.succ == want_succ)
                    .ok_or_else(|| {
                        format!(
                            "missing vertical arc {first} -> {second} for {:?}",
                            per_pair_prog[row]
                        )
                    })?;
                if arc.lag_periods < cure_lags[first] {
                    return Err(format!(
                        "vertical arc lag {} < cure_lag {}",
                        arc.lag_periods, cure_lags[first]
                    ));
                }
            }

            // Schedule a subset of trials to verify runtime order matches per-pair direction.
            if trial < 18 {
                let periods = levels * 4 + 4;
                let horizon = Horizon::new(vec![0.5; periods], 0.1, None, None).unwrap();
                let rates = [RateEntry::new("true", None, Some(1e9)).unwrap()];
                let sched = schedule_underground_activities(
                    net,
                    StopeAttributes::new(),
                    &horizon,
                    &rates,
                    &UndergroundCapacity::default(),
                    &ActivitySettings {
                        max_window_free_vars: 0,
                        seed: 400 + trial as u64,
                        ..ActivitySettings::default()
                    },
                )
                .map_err(|e| format!("schedule failed: {e}"))?;
                sched.verify().map_err(|e| format!("verify failed: {e}"))?;
                for (row, &(a, b)) in vertical.iter().enumerate() {
                    let (lower, upper) = if stopes.level[a as usize] < stopes.level[b as usize] {
                        (a as usize, b as usize)
                    } else {
                        (b as usize, a as usize)
                    };
                    let (first, second) = match per_pair_prog[row] {
                        LevelProgression::Overhand => (lower, upper),
                        LevelProgression::Underhand => (upper, lower),
                    };
                    let s2 = sched.start_period[sched.network.production(second)];
                    let f1 = sched.finish_period[sched.network.backfill(first)];
                    if s2 >= 0 && (f1 < 0 || s2 < f1 + 1 + i32::from(cure_lags[first])) {
                        return Err(format!(
                            "scheduled order broke {:?}: first fill {f1}, second start {s2}",
                            per_pair_prog[row]
                        ));
                    }
                }
            }

            // Cycle injection 1: LevelOpeningSpec with a random directed cycle -> InvalidInput.
            let cycle_len = rng.range_usize(2, levels + 1);
            let lvl_ids: Vec<i32> = (0..levels).map(|l| -100 - 50 * l as i32).collect();
            let mut pred_pairs: Vec<(i32, i32)> = (0..cycle_len)
                .map(|k| (lvl_ids[(k + 1) % cycle_len], lvl_ids[k]))
                .collect();
            // Add an extra acyclic edge if levels > cycle_len.
            if levels > cycle_len {
                pred_pairs.push((lvl_ids[cycle_len], lvl_ids[0]));
            }
            match LevelOpeningSpec::new(
                lvl_ids,
                vec![0.0; levels],
                vec![0.0; levels],
                pred_pairs,
                None,
            ) {
                Err(SchedulingError::InvalidInput(_)) => {}
                other => {
                    return Err(format!(
                        "expected InvalidInput for cyclic LevelOpeningSpec, got {other:?}"
                    ));
                }
            }

            // Cycle injection 2: mixed Overhand/Underhand vertical arcs coupled with
            // primary/secondary shared faces forming a 4-stope directed cycle -> InvalidInput.
            // Stopes: 0 (L0, primary), 1 (L0, secondary), 2 (L1, secondary), 3 (L1, primary).
            // Faces: (0, 1) => 0 -> 1; (2, 3) => 3 -> 2.
            // Vertical: (0, 2) Underhand => 0 -> 2? Wait: we want 1 -> 3 -> 2 -> 0 -> 1!
            // L0 = -100 (upper), L1 = -150 (lower):
            //   (0, 2): Overhand => lower(2) -> upper(0)
            //   (1, 3): Underhand => upper(1) -> lower(3)
            // Cycle: 0 -> 1 (P5) -> 3 (P6 underhand) -> 2 (P5) -> 0 (P6 overhand)!
            let cyc_stopes = StopeInput {
                stope_id: vec![0, 1, 2, 3],
                level: vec![-100, -100, -150, -150],
                tonnes: vec![10e3; 4],
                net_value: vec![1e6; 4],
                backfill_m3: vec![3e3; 4],
                backfill_cost: vec![1e4; 4],
                cure_lag_periods: vec![rng.range_usize(0, 3) as u16; 4],
            };
            let cyc_seq = SequenceInput {
                dev_to_stope: vec![],
                shared_faces: vec![(0, 1), (2, 3)],
                vertical: vec![(0, 2), (1, 3)],
                primary: Some(vec![true, false, false, true]),
                progression: vec![LevelProgression::Overhand, LevelProgression::Underhand],
            };
            match ActivityNetwork::build(&DevelopmentInput::default(), &cyc_stopes, &cyc_seq) {
                Err(SchedulingError::InvalidInput(_)) => {}
                other => {
                    return Err(format!(
                        "expected InvalidInput for cyclic mixed progression, got {other:?}"
                    ));
                }
            }

            Ok(())
        },
    );
}

#[test]
fn prop_primary_secondary_bipartite_colouring_and_odd_cycle_rejection() {
    run_property(
        "primary_secondary_bipartite_colouring_and_odd_cycle_rejection",
        0x8F1C_9530_0002,
        96,
        |rng, trial| {
            let rows = rng.range_usize(2, 6);
            let cols = rng.range_usize(2, 6);
            let n = rows * cols;

            // Random subgraph of a 2D grid (always bipartite).
            let mut faces = Vec::new();
            for r in 0..rows {
                for c in 0..cols {
                    let u = (r * cols + c) as u32;
                    if c + 1 < cols && rng.unit() < 0.75 {
                        faces.push((u, u + 1));
                    }
                    if r + 1 < rows && rng.unit() < 0.75 {
                        faces.push((u, u + cols as u32));
                    }
                }
            }

            let order: Vec<f64> = (0..n).map(|_| rng.range_f64(-100.0, 100.0)).collect();
            let ids: Vec<u32> = (0..n as u32).map(|k| 1000 + k).collect();
            let primary = colour_primary_secondary(n, &faces, Some(&order), Some(&ids))
                .map_err(|e| format!("bipartite grid colouring failed: {e}"))?;

            if primary.len() != n {
                return Err(format!("colouring length {} != {n}", primary.len()));
            }
            for &(a, b) in &faces {
                if primary[a as usize] == primary[b as usize] {
                    return Err(format!(
                        "adjacent stopes ({a}, {b}) got identical colour {}",
                        primary[a as usize]
                    ));
                }
            }

            // Build ActivityNetwork on a smaller bipartite grid and verify every secondary
            // waits for adjacent primary backfill + cure lag when scheduled.
            if trial < 20 && !faces.is_empty() {
                let cure_lags: Vec<u16> = (0..n).map(|_| rng.range_usize(0, 3) as u16).collect();
                let stopes = StopeInput {
                    stope_id: ids.clone(),
                    level: vec![-100; n],
                    tonnes: vec![10e3; n],
                    net_value: vec![1e6; n],
                    backfill_m3: vec![3e3; n],
                    backfill_cost: vec![1e4; n],
                    cure_lag_periods: cure_lags.clone(),
                };
                let seq = SequenceInput {
                    dev_to_stope: vec![],
                    shared_faces: faces.clone(),
                    vertical: vec![],
                    primary: None,
                    progression: vec![LevelProgression::Overhand],
                };
                let net = ActivityNetwork::build(&DevelopmentInput::default(), &stopes, &seq)
                    .map_err(|e| format!("ActivityNetwork::build failed: {e}"))?;
                let horizon = Horizon::new(vec![0.5; 10], 0.1, None, None).unwrap();
                let rates = [RateEntry::new("true", None, Some(1e9)).unwrap()];
                let sched = schedule_underground_activities(
                    net,
                    StopeAttributes::new(),
                    &horizon,
                    &rates,
                    &UndergroundCapacity::default(),
                    &ActivitySettings {
                        max_window_free_vars: 0,
                        seed: 500 + trial as u64,
                        ..ActivitySettings::default()
                    },
                )
                .map_err(|e| format!("schedule failed: {e}"))?;
                sched.verify().map_err(|e| format!("verify failed: {e}"))?;

                for &(a, b) in &faces {
                    let pa = sched.network.nodes[sched.network.production(a as usize)]
                        .primary
                        .unwrap();
                    let pb = sched.network.nodes[sched.network.production(b as usize)]
                        .primary
                        .unwrap();
                    if pa == pb {
                        return Err(format!("stopes ({a}, {b}) share primary flag {pa}"));
                    }
                    let (prim, sec) = if pa {
                        (a as usize, b as usize)
                    } else {
                        (b as usize, a as usize)
                    };
                    let s_sec = sched.start_period[sched.network.production(sec)];
                    let f_prim_fill = sched.finish_period[sched.network.backfill(prim)];
                    let need = f_prim_fill + 1 + i32::from(cure_lags[prim]);
                    if s_sec >= 0 && (f_prim_fill < 0 || s_sec < need) {
                        return Err(format!(
                            "secondary {sec} starts at {s_sec} before primary {prim} fill {f_prim_fill} + 1 + lag {}",
                            cure_lags[prim]
                        ));
                    }
                }
            }

            // Inject a random odd cycle (length 3, 5, or 7) into a random vertex set and verify
            // colour_primary_secondary ALWAYS rejects it with InvalidInput.
            let odd_len = 3 + 2 * rng.range_usize(0, 3); // 3, 5, or 7
            let total_v = odd_len + rng.range_usize(0, 5);
            let mut perm: Vec<u32> = (0..total_v as u32).collect();
            for i in (1..total_v).rev() {
                let j = rng.range_usize(0, i + 1);
                perm.swap(i, j);
            }
            let mut odd_faces: Vec<(u32, u32)> = (0..odd_len)
                .map(|k| (perm[k], perm[(k + 1) % odd_len]))
                .collect();
            // Optionally attach extra leaves to the cycle.
            for k in odd_len..total_v {
                let attach = perm[rng.range_usize(0, odd_len)];
                odd_faces.push((perm[k], attach));
            }
            match colour_primary_secondary(total_v, &odd_faces, None, None) {
                Err(SchedulingError::InvalidInput(_)) => {}
                other => {
                    return Err(format!(
                        "expected InvalidInput for injected {odd_len}-cycle, got {other:?}"
                    ));
                }
            }

            Ok(())
        },
    );
}
