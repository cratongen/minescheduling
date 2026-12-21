//! Randomized property-based regression tests for historical bug fixes in
//! `minescheduling-shortterm`.
//!
//! Uses a self-contained deterministic seeded SplitMix64 property runner (no external
//! `proptest` dependency) with explicit seed and trial diagnostics on failure.

use std::collections::BTreeMap;

use minescheduling_core::{DestinationKind, DestinationRule, SchedulingError};
use minescheduling_openpit::BlendingConstraint;
use minescheduling_shortterm::{
    AvailabilityCalendar, EquipmentRateLimit, ParentPeriodTarget, ShortTermInput,
    ShortTermSettings, schedule_shortterm,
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
            18.0,
            3.0,
        )
        .unwrap(),
        DestinationRule::new(
            "waste".into(),
            DestinationKind::Waste,
            None,
            0.0,
            0.0,
            0.0,
            3.0,
        )
        .unwrap(),
    ]
}

// ---------------------------------------------------------------------------------------------
// Bug fix e09e4a3 / 7cc2746:
// "docs(design): fix milestone formulations" & M6 short-term scheduling.
// Covers:
// 1. Finish-to-start bucket lag off-by-one: for integer buckets with finish-to-start lag L
//    in 0..=2 (encoded as bucket offset 1 + L), bucket_start[succ] >= bucket_finish[pred] + 1 + L
//    (strictly no same-bucket overlap even when L == 0), and cumulative y[p, b] <= y[q, b - lag].
// 2. Availability-scaled equipment capacity: U[e, b] = H_b * alpha[b, e] * K_e * R_e,
//    zero usage in shutdown buckets (alpha == 0), and CapacityShortfall when a strict parent
//    period exceeds available capacity.
// 3. Strict parent-period reconciliation: rock tonnes and contained metal across each parent
//    period's buckets equal the masked units' exact totals within 1e-9 relative.
// ---------------------------------------------------------------------------------------------

#[test]
fn prop_m6_finish_to_start_bucket_lags_capacity_and_strict_reconciliation() {
    run_property(
        "m6_finish_to_start_bucket_lags_capacity_and_strict_reconciliation",
        0xE09E_4A36_0001,
        64,
        |rng, trial| {
            let num_parents = 2usize;
            let buckets_per_parent = rng.range_usize(4, 7); // 4..=6 buckets per parent period
            let nb = num_parents * buckets_per_parent;
            let units_per_parent = rng.range_usize(4, 7);
            let n = num_parents * units_per_parent;

            let labels: Vec<String> = (0..nb).map(|b| format!("B{b}")).collect();
            let bucket_hours: Vec<f64> = (0..nb).map(|_| rng.range_f64(12.0, 168.0)).collect();
            let parent_period: Vec<u16> =
                (0..nb).map(|b| (b / buckets_per_parent) as u16).collect();

            // Variable availabilities per resource; inject an interior maintenance shutdown
            // (availability = 0.0) on half the trials while keeping boundary buckets available
            // so finish-to-start chains up to lag 2 always remain feasible.
            let mut shovel_avail: Vec<f64> = (0..nb).map(|_| rng.range_f64(0.45, 1.0)).collect();
            let mut crusher_avail: Vec<f64> = (0..nb).map(|_| rng.range_f64(0.50, 1.0)).collect();
            if trial % 2 == 0 {
                // Shut down an interior bucket in parent 0 or parent 1.
                let shut_parent = (trial / 2) % num_parents;
                let shut_b = shut_parent * buckets_per_parent + 1;
                shovel_avail[shut_b] = 0.0;
                crusher_avail[shut_b] = 0.0;
            }
            let mut availability = BTreeMap::new();
            availability.insert("shovel".to_string(), shovel_avail.clone());
            availability.insert("crusher".to_string(), crusher_avail.clone());
            let discount_rate = rng.range_f64(0.05, 0.20);
            let calendar = AvailabilityCalendar::new(
                labels,
                bucket_hours.clone(),
                parent_period,
                availability,
                discount_rate,
            )
            .map_err(|e| format!("calendar failed: {e}"))?;

            let tonnes: Vec<f64> = (0..n).map(|_| rng.range_f64(50.0, 150.0)).collect();
            let cu: Vec<f64> = (0..n).map(|_| rng.range_f64(0.15, 1.4)).collect();
            let au: Vec<f64> = (0..n).map(|_| rng.range_f64(0.5, 4.0)).collect();

            // Build 2-layer DAG inside each parent period + cross-parent arcs from parent 0 to 1.
            // Use finish-to-start lag fs_lag in 0..=2, encoded as bucket offset `1 + fs_lag`.
            let mut arcs = Vec::new();
            let mut fs_lags: Vec<u32> = Vec::new();
            let mut arc_lags = Vec::new();
            for t in 0..num_parents {
                let base = t * units_per_parent;
                let split = units_per_parent / 2;
                let max_fs_lag = (buckets_per_parent - 2).min(2);
                for i in split..units_per_parent {
                    let pred = rng.range_usize(0, split);
                    let fs_lag = rng.range_usize(0, max_fs_lag + 1) as u32;
                    arcs.push(((base + i) as u32, (base + pred) as u32));
                    fs_lags.push(fs_lag);
                    // Finish-to-start lag L: successor bucket >= predecessor bucket + 1 + L.
                    arc_lags.push(1 + fs_lag);
                }
            }
            // Add a cross-parent finish-to-start arc from parent 0 layer 0 to parent 1 layer 1.
            if rng.gen_bool() {
                let fs_lag = rng.range_usize(0, 3) as u32;
                let pred = 0u32;
                let succ = (units_per_parent + units_per_parent / 2) as u32;
                arcs.push((succ, pred));
                fs_lags.push(fs_lag);
                arc_lags.push(1 + fs_lag);
            }

            // Size nominal equipment rates so the minimum active bucket has comfortable room for
            // each layer's units, guaranteeing integer feasibility while keeping capacity tight
            // enough to bind in buckets with low hours or availability.
            let min_active_shovel = (0..nb)
                .map(|b| bucket_hours[b] * shovel_avail[b])
                .filter(|&v| v > 0.0)
                .fold(f64::INFINITY, f64::min);
            let min_active_crusher = (0..nb)
                .map(|b| bucket_hours[b] * crusher_avail[b])
                .filter(|&v| v > 0.0)
                .fold(f64::INFINITY, f64::min);
            let max_parent_tonnes = (0..num_parents)
                .map(|t| {
                    tonnes[t * units_per_parent..(t + 1) * units_per_parent]
                        .iter()
                        .sum::<f64>()
                })
                .fold(0.0f64, f64::max);

            let shovel_units = rng.range_usize(1, 4) as u32;
            let crusher_units = rng.range_usize(1, 3) as u32;
            let shovel_rate =
                (max_parent_tonnes * 1.15) / (min_active_shovel * f64::from(shovel_units));
            let crusher_rate =
                (max_parent_tonnes * 1.15) / (min_active_crusher * f64::from(crusher_units));
            let limits = vec![
                EquipmentRateLimit::new("shovel".into(), "total_tonnes", shovel_rate, shovel_units)
                    .unwrap(),
                EquipmentRateLimit::new(
                    "crusher".into(),
                    "destination_tonnes:mill",
                    crusher_rate,
                    crusher_units,
                )
                .unwrap(),
            ];

            // Strict parent-period targets for both parent periods.
            let mut targets = Vec::new();
            for t in 0..num_parents {
                let mask: Vec<bool> = (0..n).map(|p| p / units_per_parent == t).collect();
                targets.push(
                    ParentPeriodTarget::new(t, mask, BTreeMap::new(), BTreeMap::new(), true)
                        .unwrap(),
                );
            }

            let input = ShortTermInput {
                coords: (0..n).map(|p| [p as f64 * 10.0, 0.0, 0.0]).collect(),
                tonnes: tonnes.clone(),
                attributes: BTreeMap::from([
                    ("cu".to_string(), cu.clone()),
                    ("au".to_string(), au.clone()),
                ]),
                arcs: arcs.clone(),
                arc_lags: arc_lags.clone(),
                calendar: calendar.clone(),
                destinations: dests(),
                limits: limits.clone(),
                blending: vec![],
                targets: targets.clone(),
            };

            // Solve integer-bucket MIP (`allow_partial: false`) to check discrete finish-to-start
            // bucket lags AND LP (`allow_partial: true`) on alternate trials.
            let settings = ShortTermSettings {
                allow_partial: false,
                node_limit: Some(50_000),
                max_memory_bytes: None,
                seed: 9000 + trial as u64,
            };
            let sched = schedule_shortterm(input.clone(), &settings)
                .map_err(|e| format!("MIP schedule_shortterm failed: {e}"))?;

            let err = sched
                .verify()
                .map_err(|e| format!("verify() failed: {e}"))?;
            if err > 1e-6 {
                return Err(format!("verify() residual {err} > 1e-6"));
            }

            // 1. Finish-to-start bucket lag check for integer buckets:
            //    bucket_start[succ] >= bucket_finish[pred] + 1 + fs_lag (no same-bucket overlap).
            let bucket_span = |p: usize| -> Option<(i32, i32)> {
                let row = &sched.extraction[p * nb..(p + 1) * nb];
                let first = row.iter().position(|&w| w > 1e-9)?;
                let last = row.iter().rposition(|&w| w > 1e-9)?;
                Some((first as i32, last as i32))
            };
            for (a, &(succ, pred)) in arcs.iter().enumerate() {
                let (s, p) = (succ as usize, pred as usize);
                if let Some((start_s, finish_s)) = bucket_span(s) {
                    if start_s != finish_s {
                        return Err(format!(
                            "integer bucket unit {s} split across [{start_s}, {finish_s}]"
                        ));
                    }
                    let Some((_, finish_p)) = bucket_span(p) else {
                        return Err(format!(
                            "successor {s} scheduled at {start_s} while pred {p} unscheduled"
                        ));
                    };
                    let min_start = finish_p + 1 + fs_lags[a] as i32;
                    if start_s < min_start {
                        return Err(format!(
                            "arc ({s}, {p}) fs_lag={}: bucket_start[{s}]={start_s} < bucket_finish[{p}]+1+lag={min_start}",
                            fs_lags[a]
                        ));
                    }
                }
            }

            // 2. Availability-scaled equipment capacity: hours * availability * units * rate.
            for (l, lim) in limits.iter().enumerate() {
                let cap_vec = lim.capacity(&calendar);
                for b in 0..nb {
                    let expected_cap = bucket_hours[b]
                        * calendar.alpha(&lim.resource_name, b)
                        * f64::from(lim.max_units_active)
                        * lim.nominal_rate_per_hour;
                    if (cap_vec[b] - expected_cap).abs() > 1e-12 * expected_cap.max(1.0) {
                        return Err(format!(
                            "capacity mismatch for {} bucket {b}: {} vs {expected_cap}",
                            lim.resource_name, cap_vec[b]
                        ));
                    }
                    let used = sched.limit_usage[l * nb + b];
                    if used > expected_cap + 1e-6 * expected_cap.max(1.0) {
                        return Err(format!(
                            "{} usage {used} exceeds availability-scaled capacity {expected_cap} in bucket {b}",
                            lim.resource_name
                        ));
                    }
                    if calendar.alpha(&lim.resource_name, b) == 0.0 && used > 1e-9 {
                        return Err(format!(
                            "{} used {used} in zero-availability shutdown bucket {b}",
                            lim.resource_name
                        ));
                    }
                }
            }

            // 3. Strict parent-period reconciliation for rock tonnes and contained metal (<= 1e-9).
            for t in 0..num_parents {
                let (b0, b1) = calendar.window(t).unwrap();
                let mut want_rock = 0.0;
                let mut want_cu = 0.0;
                let mut want_au = 0.0;
                for p in 0..n {
                    if targets[t].unit_mask[p] {
                        want_rock += tonnes[p];
                        want_cu += tonnes[p] * cu[p];
                        want_au += tonnes[p] * au[p];
                        // No extraction outside its parent period window.
                        for b in 0..nb {
                            if (b < b0 || b > b1) && sched.extraction[p * nb + b] > 1e-12 {
                                return Err(format!(
                                    "unit {p} of parent {t} extracted in bucket {b} outside [{b0}, {b1}]"
                                ));
                            }
                        }
                    }
                }
                let mut got_rock = 0.0;
                let mut got_cu = 0.0;
                let mut got_au = 0.0;
                for p in 0..n {
                    let frac: f64 = (b0..=b1).map(|b| sched.extraction[p * nb + b]).sum();
                    got_rock += tonnes[p] * frac;
                    got_cu += tonnes[p] * cu[p] * frac;
                    got_au += tonnes[p] * au[p] * frac;
                }
                for (label, got, want) in [
                    ("rock", got_rock, want_rock),
                    ("cu_metal", got_cu, want_cu),
                    ("au_metal", got_au, want_au),
                ] {
                    let rel = (got - want).abs() / want.max(1.0);
                    if rel > 1e-9 {
                        return Err(format!(
                            "parent {t} {label} reconciliation error {rel} > 1e-9 (got={got}, want={want})"
                        ));
                    }
                }
            }

            // Also verify LP relaxation bounds MIP objective on every trial.
            let lp_sched = schedule_shortterm(
                input,
                &ShortTermSettings {
                    allow_partial: true,
                    ..settings
                },
            )
            .map_err(|e| format!("LP schedule_shortterm failed: {e}"))?;
            lp_sched
                .verify()
                .map_err(|e| format!("LP verify() failed: {e}"))?;
            let tol = 1e-6 * lp_sched.objective.abs().max(1.0);
            if sched.objective > lp_sched.objective + tol {
                return Err(format!(
                    "MIP objective {} exceeds LP objective {}",
                    sched.objective, lp_sched.objective
                ));
            }
            Ok(())
        },
    );
}

#[test]
fn prop_m6_zero_availability_shutdown_and_capacity_shortfall_rejection() {
    run_property(
        "m6_zero_availability_shutdown_and_capacity_shortfall_rejection",
        0x7CC2_7460_0001,
        64,
        |rng, trial| {
            let nb = rng.range_usize(3, 7);
            let n = rng.range_usize(3, 8);
            let hours: Vec<f64> = (0..nb).map(|_| rng.range_f64(10.0, 100.0)).collect();
            let mut avail: Vec<f64> = (0..nb).map(|_| rng.range_f64(0.3, 1.0)).collect();
            let shut = rng.range_usize(0, nb);
            avail[shut] = 0.0;

            let mut map = BTreeMap::new();
            map.insert("shovel".to_string(), avail.clone());
            let cal = AvailabilityCalendar::new(
                (0..nb).map(|b| format!("S{b}")).collect(),
                hours.clone(),
                vec![0; nb],
                map,
                rng.range_f64(0.05, 0.2),
            )
            .unwrap();

            let tonnes: Vec<f64> = (0..n).map(|_| rng.range_f64(60.0, 140.0)).collect();
            let cu: Vec<f64> = (0..n).map(|_| rng.range_f64(0.3, 1.5)).collect();
            let total_tonnes: f64 = tonnes.iter().sum();

            let units = rng.range_usize(1, 4) as u32;
            let eff_hours: f64 = (0..nb).map(|b| hours[b] * avail[b]).sum();

            // Case A: non-strict schedule with shutdown bucket -> zero tonnes mined in shutdown bucket.
            let ample_rate = (total_tonnes * 1.2) / (eff_hours * f64::from(units));
            let ample_lim =
                EquipmentRateLimit::new("shovel".into(), "total_tonnes", ample_rate, units)
                    .unwrap();
            let input_ok = ShortTermInput {
                coords: vec![[0.0; 3]; n],
                tonnes: tonnes.clone(),
                attributes: BTreeMap::from([("cu".to_string(), cu.clone())]),
                arcs: vec![],
                arc_lags: vec![],
                calendar: cal.clone(),
                destinations: dests(),
                limits: vec![ample_lim],
                blending: vec![],
                targets: vec![
                    ParentPeriodTarget::new(
                        0,
                        vec![true; n],
                        BTreeMap::new(),
                        BTreeMap::new(),
                        false,
                    )
                    .unwrap(),
                ],
            };
            let res = schedule_shortterm(
                input_ok,
                &ShortTermSettings {
                    allow_partial: trial % 2 == 0,
                    seed: 10_000 + trial as u64,
                    ..ShortTermSettings::default()
                },
            )
            .map_err(|e| format!("non-strict schedule failed: {e}"))?;
            res.verify().map_err(|e| format!("verify failed: {e}"))?;
            if res.mined_tonnes()[shut] > 1e-9 {
                return Err(format!(
                    "mined {} t in shutdown bucket {shut}",
                    res.mined_tonnes()[shut]
                ));
            }

            // Case B: strict parent target where total availability-scaled capacity is strictly
            // below required tonnes -> MUST return CapacityShortfall with exact available total.
            let shortfall_factor = rng.range_f64(0.3, 0.85);
            let tight_rate = (total_tonnes * shortfall_factor) / (eff_hours * f64::from(units));
            let tight_lim =
                EquipmentRateLimit::new("shovel".into(), "total_tonnes", tight_rate, units)
                    .unwrap();
            let expected_avail: f64 = tight_lim.capacity(&cal).iter().sum();
            let input_short = ShortTermInput {
                coords: vec![[0.0; 3]; n],
                tonnes,
                attributes: BTreeMap::from([("cu".to_string(), cu)]),
                arcs: vec![],
                arc_lags: vec![],
                calendar: cal,
                destinations: dests(),
                limits: vec![tight_lim],
                blending: vec![],
                targets: vec![
                    ParentPeriodTarget::new(
                        0,
                        vec![true; n],
                        BTreeMap::new(),
                        BTreeMap::new(),
                        true,
                    )
                    .unwrap(),
                ],
            };
            match schedule_shortterm(input_short, &ShortTermSettings::default()) {
                Err(SchedulingError::CapacityShortfall {
                    period,
                    resource,
                    required,
                    available,
                }) => {
                    if period != 0 || resource != "shovel" {
                        return Err(format!(
                            "wrong shortfall identity: period={period}, resource={resource:?}"
                        ));
                    }
                    if (required - total_tonnes).abs() > 1e-9 * total_tonnes.max(1.0)
                        || (available - expected_avail).abs() > 1e-9 * expected_avail.max(1.0)
                        || required <= available
                    {
                        return Err(format!(
                            "shortfall values mismatch: req={required} (want {total_tonnes}), avail={available} (want {expected_avail})"
                        ));
                    }
                }
                other => {
                    return Err(format!("expected CapacityShortfall, got {other:?}"));
                }
            }
            Ok(())
        },
    );
}

#[test]
fn prop_m6_direct_arc_lags_blending_and_ore_metal_targets() {
    run_property(
        "m6_direct_arc_lags_blending_and_ore_metal_targets",
        0x7CC2_7460_0002,
        48,
        |rng, trial| {
            let nb = rng.range_usize(4, 7);
            let n = rng.range_usize(5, 9);
            let hours: Vec<f64> = (0..nb).map(|_| rng.range_f64(24.0, 120.0)).collect();
            let avail: Vec<f64> = (0..nb).map(|_| rng.range_f64(0.6, 1.0)).collect();
            let mut map = BTreeMap::new();
            map.insert("fleet".to_string(), avail);
            let cal = AvailabilityCalendar::new(
                (0..nb).map(|b| format!("W{b}")).collect(),
                hours.clone(),
                vec![0; nb],
                map,
                rng.range_f64(0.05, 0.15),
            )
            .unwrap();

            let tonnes: Vec<f64> = (0..n).map(|_| rng.range_f64(60.0, 130.0)).collect();
            let cu: Vec<f64> = (0..n).map(|_| rng.range_f64(0.2, 1.4)).collect();
            let split = n / 2;
            let mut arcs = Vec::new();
            let mut arc_lags = Vec::new();
            for i in split..n {
                let q = rng.range_usize(0, split);
                arcs.push((i as u32, q as u32));
                arc_lags.push(rng.range_usize(0, 3) as u32); // 0..=2 direct bucket lags
            }

            let d = dests();
            // Compute feasible parent-period ore tonnes & metal targets from unconstrained routing.
            let mut want_ore = 0.0;
            let mut want_metal = 0.0;
            for p in 0..n {
                if d[0].value(tonnes[p], cu[p]) > d[1].value(tonnes[p], 0.0) {
                    want_ore += tonnes[p];
                    want_metal += tonnes[p] * cu[p];
                }
            }
            let total_tonnes: f64 = tonnes.iter().sum();
            let min_eff_h = (0..nb)
                .map(|b| hours[b] * cal.alpha("fleet", b))
                .fold(f64::INFINITY, f64::min);
            let lim = EquipmentRateLimit::new(
                "fleet".into(),
                "total_tonnes",
                (total_tonnes * 1.2) / min_eff_h,
                1,
            )
            .unwrap();

            let mut target_ore = BTreeMap::new();
            let mut target_metal = BTreeMap::new();
            if want_ore > 0.0 && trial % 2 == 0 {
                target_ore.insert("mill".to_string(), want_ore);
                target_metal.insert("cu".to_string(), want_metal);
            }
            let blending = if trial % 3 == 0 {
                vec![BlendingConstraint {
                    destination: "mill".into(),
                    attribute: "cu".into(),
                    min_grade: vec![Some(0.45); nb],
                    max_grade: vec![Some(1.2); nb],
                    soft_penalty_per_unit: Some(2.0),
                }]
            } else {
                vec![]
            };

            let input = ShortTermInput {
                coords: vec![[0.0; 3]; n],
                tonnes,
                attributes: BTreeMap::from([("cu".to_string(), cu)]),
                arcs: arcs.clone(),
                arc_lags: arc_lags.clone(),
                calendar: cal,
                destinations: d,
                limits: vec![lim],
                blending,
                targets: vec![
                    ParentPeriodTarget::new(0, vec![true; n], target_ore, target_metal, true)
                        .unwrap(),
                ],
            };

            let lp = schedule_shortterm(
                input.clone(),
                &ShortTermSettings {
                    allow_partial: true,
                    seed: 11_000 + trial as u64,
                    ..ShortTermSettings::default()
                },
            )
            .map_err(|e| format!("LP failed: {e}"))?;
            let mip = schedule_shortterm(
                input,
                &ShortTermSettings {
                    allow_partial: false,
                    node_limit: Some(50_000),
                    seed: 11_000 + trial as u64,
                    ..ShortTermSettings::default()
                },
            )
            .map_err(|e| format!("MIP failed: {e}"))?;

            if lp.verify().map_err(|e| format!("LP verify: {e}"))? > 1e-6 {
                return Err("LP verify residual > 1e-6".into());
            }
            if mip.verify().map_err(|e| format!("MIP verify: {e}"))? > 1e-6 {
                return Err("MIP verify residual > 1e-6".into());
            }

            // Cumulative precedence for LP & integer bucket precedence for MIP.
            for (a, &(p, q)) in arcs.iter().enumerate() {
                let (p, q, lag) = (p as usize, q as usize, arc_lags[a] as isize);
                for b in 0..nb as isize {
                    let yp: f64 = (0..=b as usize).map(|u| lp.extraction[p * nb + u]).sum();
                    let yq: f64 = if b - lag < 0 {
                        0.0
                    } else {
                        (0..=(b - lag) as usize)
                            .map(|u| lp.extraction[q * nb + u])
                            .sum()
                    };
                    if yp > yq + 1e-8 {
                        return Err(format!(
                            "LP arc ({p}, {q}) lag {lag} broken at bucket {b}: {yp} > {yq}"
                        ));
                    }
                }
                let (bp, bq) = (mip.bucket[p], mip.bucket[q]);
                if bp >= 0 && (bq < 0 || bp < bq + lag as i32) {
                    return Err(format!(
                        "MIP arc ({p}, {q}) lag {lag} broken: bucket[{p}]={bp} < bucket[{q}]+lag={}",
                        bq + lag as i32
                    ));
                }
            }

            let tol = 1e-6 * lp.objective.abs().max(1.0);
            if mip.objective > lp.objective + tol {
                return Err(format!(
                    "MIP objective {} > LP objective {}",
                    mip.objective, lp.objective
                ));
            }
            if mip.objective > mip.lp_upper_bound + 1e-6 * mip.lp_upper_bound.abs().max(1.0) {
                return Err(format!(
                    "MIP objective {} > mip.lp_upper_bound {}",
                    mip.objective, mip.lp_upper_bound
                ));
            }
            Ok(())
        },
    );
}
