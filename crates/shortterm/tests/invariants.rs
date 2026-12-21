//! Adversarial invariant and bug-regression property tests for `minescheduling-shortterm`.
//!
//! Covers:
//! - Strict parent-period targets mixed with profitable unmasked units (no false
//!   `SolverError` in `verify()`, exact reconciliation on masked units).
//! - Elastic infeasibility diagnosis for zero-tonne strict development units (no bogus
//!   `integer_buckets` violation `0.0`).
//! - Long-calendar extraction drift (>1,200 buckets) never failing `verify()`'s 1e-9 check.
//! - Attributes ending in `_processed` (key `"{t}:{attr}_metal"` ending in `_processed_metal`)
//!   classified cleanly against actual `target_metal` entries in `verify()`.
//! - Randomized property tests for availability-scaled capacities, shutdown buckets, arc lags,
//!   reconciliation conservation, LP/MIP bound consistency, and JSON round-trip.

use std::collections::BTreeMap;

use minescheduling_core::{DestinationKind, DestinationRule, SchedulingError};
use minescheduling_shortterm::{
    AvailabilityCalendar, EquipmentRateLimit, ParentPeriodTarget, ShortTermInput,
    ShortTermSchedule, ShortTermSettings, schedule_shortterm,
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

fn dests() -> Vec<DestinationRule> {
    vec![
        DestinationRule::new(
            "mill".into(),
            DestinationKind::Mill,
            Some("cu".into()),
            0.9,
            80.0,
            15.0,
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

// ---------------------------------------------------------------------------------------------
// Regression 1: Strict parent-period targets + profitable unmasked units
// ---------------------------------------------------------------------------------------------

#[test]
fn strict_parent_target_with_profitable_unmasked_units() {
    let cal = AvailabilityCalendar::new(
        vec!["B0".into(), "B1".into(), "B2".into(), "B3".into()],
        vec![100.0; 4],
        vec![0, 0, 1, 1],
        BTreeMap::new(),
        0.1,
    )
    .unwrap();
    // Units 0 and 1 are in strict parent period 0; unit 2 is unmasked (optional in any bucket)
    // and highly profitable, so the optimizer mines it in bucket 0 (inside parent period 0).
    let input = ShortTermInput {
        coords: vec![[0.0; 3]; 3],
        tonnes: vec![100.0, 100.0, 120.0],
        attributes: BTreeMap::from([("cu".to_string(), vec![0.8, 0.7, 1.5])]),
        arcs: vec![],
        arc_lags: vec![],
        calendar: cal,
        destinations: dests(),
        limits: vec![EquipmentRateLimit::new("shovel".into(), "total_tonnes", 5.0, 1).unwrap()],
        blending: vec![],
        targets: vec![
            ParentPeriodTarget::new(
                0,
                vec![true, true, false],
                BTreeMap::new(),
                BTreeMap::new(),
                true,
            )
            .unwrap(),
        ],
    };

    for allow_partial in [true, false] {
        let sched = schedule_shortterm(
            input.clone(),
            &ShortTermSettings {
                allow_partial,
                ..ShortTermSettings::default()
            },
        )
        .unwrap();
        assert!(sched.verify().unwrap() <= 1e-9);
        // Unmasked unit 2 should be mined in bucket 0 for earliest discounting.
        assert_eq!(sched.bucket[2], 0);
        assert!(sched.reconciliation["0:rock_tonnes"] <= 1e-9);
        assert!(sched.reconciliation["0:cu_metal"] <= 1e-9);
        let back = ShortTermSchedule::from_json(&sched.to_json().unwrap()).unwrap();
        assert_eq!(back, sched);
    }
}

// ---------------------------------------------------------------------------------------------
// Regression 2: Elastic infeasibility diagnosis on zero-tonne strict development units
// ---------------------------------------------------------------------------------------------

#[test]
fn zero_tonne_strict_dev_unit_gets_real_elastic_diagnosis() {
    let cal = AvailabilityCalendar::new(
        vec!["B0".into(), "B1".into()],
        vec![10.0, 10.0],
        vec![0, 0],
        BTreeMap::new(),
        0.1,
    )
    .unwrap();
    // Two zero-tonne strict development segments: unit 0 (80 m) and unit 1 (20 m).
    // Arc (1, 0) with lag 1 forces unit 0 to finish in bucket 0 so unit 1 can mine in bucket 1.
    // Jumbo capacity is 60 m/bucket (total 120 m >= 100 m, so pre-solve check_capacity passes!),
    // but bucket 0 only offers 60 m < 80 m needed for unit 0 -> infeasible!
    let input = ShortTermInput {
        coords: vec![[0.0; 3]; 2],
        tonnes: vec![0.0, 0.0],
        attributes: BTreeMap::from([
            ("cu".to_string(), vec![0.0, 0.0]),
            ("dev_metres".to_string(), vec![80.0, 20.0]),
        ]),
        arcs: vec![(1, 0)],
        arc_lags: vec![1],
        calendar: cal,
        destinations: dests(),
        limits: vec![EquipmentRateLimit::new("jumbo".into(), "dev_metres", 6.0, 1).unwrap()],
        blending: vec![],
        targets: vec![
            ParentPeriodTarget::new(0, vec![true, true], BTreeMap::new(), BTreeMap::new(), true)
                .unwrap(),
        ],
    };

    for allow_partial in [true, false] {
        let err = schedule_shortterm(
            input.clone(),
            &ShortTermSettings {
                allow_partial,
                ..ShortTermSettings::default()
            },
        )
        .unwrap_err();
        match err {
            SchedulingError::InfeasibleSchedule {
                period: _,
                row,
                violation,
            } => {
                assert_ne!(
                    row, "integer_buckets",
                    "zero-tonne strict unit must not produce bogus integer_buckets diagnosis"
                );
                assert!(
                    violation > 0.0 && violation.is_finite(),
                    "expected positive finite elastic violation, got {violation} on {row:?}"
                );
                assert!(
                    row == "jumbo" || row == "reconciliation",
                    "unexpected diagnosed row: {row:?}"
                );
            }
            other => panic!("expected InfeasibleSchedule, got {other:?}"),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Regression 3: Long calendar (>1,200 buckets) extraction without cumulative drift
// ---------------------------------------------------------------------------------------------

#[test]
fn long_calendar_no_extraction_drift() {
    // 1,250 buckets where capacity forces one strict unit to spread across >1,200 buckets.
    // Even if individual buckets contribute tiny fractions, extract() must not drop increments
    // while advancing `prev` and break verify()'s 1e-9 completion check.
    let nb = 1250usize;
    let labels: Vec<String> = (0..nb).map(|b| format!("S{b}")).collect();
    let hours = vec![1.0; nb];
    let parent_period = vec![0u16; nb];
    let cal =
        AvailabilityCalendar::new(labels, hours, parent_period, BTreeMap::new(), 0.05).unwrap();

    // Unit 0 has 1,240 t and shovel capacity is 1.0 t/bucket, requiring 1,240 buckets to complete.
    let input = ShortTermInput {
        coords: vec![[0.0; 3]],
        tonnes: vec![1240.0],
        attributes: BTreeMap::from([("cu".to_string(), vec![1.0])]),
        arcs: vec![],
        arc_lags: vec![],
        calendar: cal,
        destinations: dests(),
        limits: vec![EquipmentRateLimit::new("shovel".into(), "total_tonnes", 1.0, 1).unwrap()],
        blending: vec![],
        targets: vec![
            ParentPeriodTarget::new(0, vec![true], BTreeMap::new(), BTreeMap::new(), true).unwrap(),
        ],
    };

    let sched = schedule_shortterm(input, &ShortTermSettings::default()).unwrap();
    assert!(sched.verify().unwrap() <= 1e-9);
    let total: f64 = sched.extraction.iter().sum();
    assert!(
        (total - 1.0).abs() <= 1e-12,
        "cumulative extracted fraction drifted to {total}"
    );

    // Direct counterexample to the < 1e-12 creep bug: 2,000 buckets where the first 1,999
    // buckets each permit 6e-13 of the unit (total creep = 1.1994e-9 > BALANCE_TOL = 1e-9)
    // and the final bucket completes the rest. Previously `extract()` dropped each 6e-13 step
    // while advancing `prev = y`, causing `verify()` to fail with SolverError.
    let nb2 = 2000usize;
    let mut hours2 = vec![6.0e-13; nb2];
    hours2[nb2 - 1] = 10.0;
    let cal2 = AvailabilityCalendar::new(
        (0..nb2).map(|b| format!("T{b}")).collect(),
        hours2,
        vec![0u16; nb2],
        BTreeMap::new(),
        0.10,
    )
    .unwrap();
    let input2 = ShortTermInput {
        coords: vec![[0.0; 3]],
        tonnes: vec![1.0],
        attributes: BTreeMap::from([("cu".to_string(), vec![1.0])]),
        arcs: vec![],
        arc_lags: vec![],
        calendar: cal2,
        destinations: dests(),
        limits: vec![EquipmentRateLimit::new("shovel".into(), "total_tonnes", 1.0, 1).unwrap()],
        blending: vec![],
        targets: vec![
            ParentPeriodTarget::new(0, vec![true], BTreeMap::new(), BTreeMap::new(), true).unwrap(),
        ],
    };
    let sched2 = schedule_shortterm(input2, &ShortTermSettings::default()).unwrap();
    assert!(sched2.verify().unwrap() <= 1e-9);
    let total2: f64 = sched2.extraction.iter().sum();
    assert!(
        (total2 - 1.0).abs() <= 1e-12,
        "sub-1e-12 creep over 2,000 buckets drifted to {total2}"
    );
}

// ---------------------------------------------------------------------------------------------
// Regression 4: Attribute ending in `_processed` must not collide with target tolerance check
// ---------------------------------------------------------------------------------------------

#[test]
fn attribute_ending_in_processed_does_not_misclassify_as_target() {
    let cal = AvailabilityCalendar::new(
        vec!["B0".into(), "B1".into()],
        vec![10.0, 10.0],
        vec![0, 0],
        BTreeMap::new(),
        0.1,
    )
    .unwrap();
    // Attribute named "cu_processed" creates reconciliation key "0:cu_processed_metal".
    // Under non-strict reconciliation with tight capacity (only 1 of 2 units mined) and NO
    // target_metal, "0:cu_processed_metal" has error ~0.5 and MUST NOT be rejected as a target!
    let input_nonstrict = ShortTermInput {
        coords: vec![[0.0; 3]; 2],
        tonnes: vec![100.0, 100.0],
        attributes: BTreeMap::from([
            ("cu".to_string(), vec![1.0, 0.8]),
            ("cu_processed".to_string(), vec![0.5, 0.4]),
        ]),
        arcs: vec![],
        arc_lags: vec![],
        calendar: cal.clone(),
        destinations: dests(),
        limits: vec![EquipmentRateLimit::new("shovel".into(), "total_tonnes", 5.0, 1).unwrap()],
        blending: vec![],
        targets: vec![
            ParentPeriodTarget::new(0, vec![true, true], BTreeMap::new(), BTreeMap::new(), false)
                .unwrap(),
        ],
    };
    let sched = schedule_shortterm(input_nonstrict, &ShortTermSettings::default()).unwrap();
    assert!(sched.verify().unwrap() <= 1e-9);
    assert!(
        sched.reconciliation["0:cu_processed_metal"] > 0.1,
        "expected partial mining error on non-strict parent balance"
    );

    // Under strict reconciliation with NO target_metal, "0:cu_processed_metal" MUST be checked
    // against BALANCE_TOL (1e-9), NOT ROW_TOL (1e-6).
    let input_strict = ShortTermInput {
        coords: vec![[0.0; 3]; 2],
        tonnes: vec![100.0, 100.0],
        attributes: BTreeMap::from([
            ("cu".to_string(), vec![1.0, 0.8]),
            ("cu_processed".to_string(), vec![0.5, 0.4]),
        ]),
        arcs: vec![],
        arc_lags: vec![],
        calendar: cal,
        destinations: dests(),
        limits: vec![EquipmentRateLimit::new("shovel".into(), "total_tonnes", 15.0, 1).unwrap()],
        blending: vec![],
        targets: vec![
            ParentPeriodTarget::new(0, vec![true, true], BTreeMap::new(), BTreeMap::new(), true)
                .unwrap(),
        ],
    };
    let mut strict_sched = schedule_shortterm(input_strict, &ShortTermSettings::default()).unwrap();
    assert!(strict_sched.verify().unwrap() <= 1e-9);
    strict_sched
        .reconciliation
        .insert("0:cu_processed_metal".into(), 5e-7);
    assert!(
        matches!(strict_sched.verify(), Err(SchedulingError::SolverError(_))),
        "strict parent-period balance '0:cu_processed_metal' must fail at 5e-7 > BALANCE_TOL"
    );
}

// ---------------------------------------------------------------------------------------------
// Randomized invariants: mixed masked/unmasked, zero-tonne dev, availability, lags, conservation
// ---------------------------------------------------------------------------------------------

#[test]
fn prop_shortterm_invariants_mixed_targets_lags_availability_and_conservation() {
    run_property(
        "shortterm_invariants_mixed_targets_lags_availability_and_conservation",
        0x5400_7E21_0001,
        36,
        |rng, trial| {
            let num_parents = 2usize;
            let bpp = rng.range_usize(3, 6);
            let nb = num_parents * bpp;
            let masked_per_parent = rng.range_usize(2, 4);
            let unmasked_units = rng.range_usize(1, 3);
            let dev_units = usize::from(trial % 2 == 0);
            let n = num_parents * masked_per_parent + unmasked_units + dev_units;

            let hours: Vec<f64> = (0..nb).map(|_| rng.range_f64(24.0, 120.0)).collect();
            let parent_period: Vec<u16> = (0..nb).map(|b| (b / bpp) as u16).collect();
            let mut shovel_avail: Vec<f64> = (0..nb).map(|_| rng.range_f64(0.5, 1.0)).collect();
            let shut = if trial % 3 == 0 {
                let s = bpp + 1;
                shovel_avail[s] = 0.0;
                Some(s)
            } else {
                None
            };
            let mut avail = BTreeMap::new();
            avail.insert("shovel".to_string(), shovel_avail.clone());
            let cal = AvailabilityCalendar::new(
                (0..nb).map(|b| format!("B{b}")).collect(),
                hours.clone(),
                parent_period,
                avail,
                rng.range_f64(0.05, 0.18),
            )
            .unwrap();

            let mut tonnes: Vec<f64> = (0..n).map(|_| rng.range_f64(40.0, 120.0)).collect();
            let mut cu: Vec<f64> = (0..n).map(|_| rng.range_f64(0.15, 1.5)).collect();
            let mut dev_m = vec![0.0; n];
            if dev_units == 1 {
                let d_idx = n - 1;
                tonnes[d_idx] = 0.0;
                cu[d_idx] = 0.0;
                dev_m[d_idx] = rng.range_f64(15.0, 40.0);
            }

            let mut mask0 = vec![false; n];
            let mut mask1 = vec![false; n];
            for p in 0..masked_per_parent {
                mask0[p] = true;
                mask1[masked_per_parent + p] = true;
            }
            if dev_units == 1 {
                // Attach the zero-tonne development unit to parent 0.
                mask0[n - 1] = true;
            }

            // Build feasible DAG with lags inside parent 0 and parent 1.
            let mut arcs = Vec::new();
            let mut arc_lags = Vec::new();
            if masked_per_parent >= 2 {
                arcs.push((1u32, 0u32));
                arc_lags.push(rng.range_usize(0, 2) as u32);
                arcs.push(((masked_per_parent + 1) as u32, masked_per_parent as u32));
                arc_lags.push(rng.range_usize(0, 2) as u32);
            }
            if dev_units == 1 {
                // First rock unit in parent 0 depends on the zero-tonne dev unit (lag 0).
                arcs.push((0u32, (n - 1) as u32));
                arc_lags.push(0);
            }

            let total_t: f64 = tonnes.iter().sum();
            let min_eff_h = (0..nb)
                .map(|b| hours[b] * shovel_avail[b])
                .filter(|&v| v > 0.0)
                .fold(f64::INFINITY, f64::min);
            let mut limits = vec![
                EquipmentRateLimit::new(
                    "shovel".into(),
                    "total_tonnes",
                    (total_t * 1.1) / min_eff_h,
                    1,
                )
                .unwrap(),
            ];
            if dev_units == 1 {
                let min_h = hours.iter().copied().fold(f64::INFINITY, f64::min);
                limits.push(
                    EquipmentRateLimit::new("jumbo".into(), "dev_metres", 80.0 / min_h, 1).unwrap(),
                );
            }

            let strict1 = rng.gen_bool();
            let targets = vec![
                ParentPeriodTarget::new(0, mask0.clone(), BTreeMap::new(), BTreeMap::new(), true)
                    .unwrap(),
                ParentPeriodTarget::new(
                    1,
                    mask1.clone(),
                    BTreeMap::new(),
                    BTreeMap::new(),
                    strict1,
                )
                .unwrap(),
            ];

            let mut attrs = BTreeMap::from([("cu".to_string(), cu.clone())]);
            if dev_units == 1 {
                attrs.insert("dev_metres".to_string(), dev_m);
            }
            if trial % 4 == 0 {
                // Exercise attribute name ending in `_processed` alongside targets.
                attrs.insert(
                    "au_processed".to_string(),
                    (0..n).map(|_| rng.range_f64(0.1, 2.0)).collect(),
                );
            }

            let input = ShortTermInput {
                coords: vec![[0.0; 3]; n],
                tonnes: tonnes.clone(),
                attributes: attrs,
                arcs: arcs.clone(),
                arc_lags: arc_lags.clone(),
                calendar: cal.clone(),
                destinations: dests(),
                limits: limits.clone(),
                blending: vec![],
                targets,
            };

            let lp = schedule_shortterm(
                input.clone(),
                &ShortTermSettings {
                    allow_partial: true,
                    seed: 7000 + trial as u64,
                    ..ShortTermSettings::default()
                },
            )
            .map_err(|e| format!("LP failed: {e}"))?;
            let mip = schedule_shortterm(
                input,
                &ShortTermSettings {
                    allow_partial: false,
                    node_limit: Some(50_000),
                    seed: 7000 + trial as u64,
                    ..ShortTermSettings::default()
                },
            )
            .map_err(|e| format!("MIP failed: {e}"))?;

            lp.verify().map_err(|e| format!("LP verify: {e}"))?;
            mip.verify().map_err(|e| format!("MIP verify: {e}"))?;

            if let Some(s) = shut
                && (lp.mined_tonnes()[s] > 1e-9 || mip.mined_tonnes()[s] > 1e-9)
            {
                return Err(format!("mined positive tonnes in shutdown bucket {s}"));
            }

            // Availability-scaled capacities & strict masked reconciliation on both LP and MIP.
            for (tag, sc) in [("LP", &lp), ("MIP", &mip)] {
                for (l, lim) in limits.iter().enumerate() {
                    let cap = lim.capacity(&cal);
                    for b in 0..nb {
                        let used = sc.limit_usage[l * nb + b];
                        if used > cap[b] + 1e-6 * cap[b].max(1.0) {
                            return Err(format!(
                                "{tag} limit {} exceeded at bucket {b}: {used} > {}",
                                lim.resource_name, cap[b]
                            ));
                        }
                    }
                }
                let (b0, b1) = cal.window(0).unwrap();
                let want_t: f64 = (0..n).filter(|&p| mask0[p]).map(|p| tonnes[p]).sum();
                let got_t: f64 = (0..n)
                    .filter(|&p| mask0[p])
                    .map(|p| tonnes[p] * (b0..=b1).map(|b| sc.extraction[p * nb + b]).sum::<f64>())
                    .sum();
                if (got_t - want_t).abs() > 1e-9 * want_t.max(1.0) {
                    return Err(format!("{tag} masked rock mismatch: {got_t} vs {want_t}"));
                }
                for (a, &(p, q)) in arcs.iter().enumerate() {
                    let (p, q, lag) = (p as usize, q as usize, arc_lags[a] as isize);
                    for b in 0..nb as isize {
                        let yp: f64 = (0..=b as usize).map(|u| sc.extraction[p * nb + u]).sum();
                        let yq: f64 = if b - lag < 0 {
                            0.0
                        } else {
                            (0..=(b - lag) as usize)
                                .map(|u| sc.extraction[q * nb + u])
                                .sum()
                        };
                        if yp > yq + 1e-8 {
                            return Err(format!(
                                "{tag} lag precedence broken on ({p}, {q}) lag {lag} at {b}: {yp} > {yq}"
                            ));
                        }
                    }
                }
            }

            let tol = 1e-6 * lp.objective.abs().max(1.0);
            if mip.objective > lp.objective + tol {
                return Err(format!(
                    "MIP objective {} > LP objective {}",
                    mip.objective, lp.objective
                ));
            }
            let back =
                ShortTermSchedule::from_json(&mip.to_json().map_err(|e| format!("to_json: {e}"))?)
                    .map_err(|e| format!("from_json: {e}"))?;
            if back != mip {
                return Err("ShortTermSchedule JSON round-trip mismatch".into());
            }
            Ok(())
        },
    );
}
