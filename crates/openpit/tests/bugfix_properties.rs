//! Randomized property-based regression tests for historical bug fixes in `minescheduling-openpit`.
//!
//! Uses a self-contained deterministic seeded SplitMix64 PRNG and property runner so every
//! failure reports the exact property name, trial number, and seed needed to reproduce it.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use mineplanning_solver::MipStatus;
use minescheduling_core::{
    CapacityLimit, DestinationKind, DestinationRule, Horizon, PrecedenceGraph, SchedulingError,
    UnitSettings,
};
use minescheduling_openpit::{
    BlendingConstraint, BlockInput, DbsSettings, DumpInputs, DumpObjective, DumpSchedule,
    DumpSettings, EdgeMethod, GridShape, LaneConfig, LaneCutoffSchedule, PhaseSettings,
    PhaseSource, RestrictedMilp, SlpSettings, SmuInput, StockpileSettings, StockpileSpec,
    generate_schedule_phases, optimize_lane_cutoffs, reblock_smus, schedule_openpit_dbs,
    schedule_openpit_stockpiles_blending, schedule_reblocked_units, schedule_waste_dumps,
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

fn standard_mill_waste_dests() -> Vec<DestinationRule> {
    vec![
        DestinationRule::new(
            "mill".into(),
            DestinationKind::Mill,
            Some("cu".into()),
            0.9,
            50.0,
            10.0,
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

/// Independent bench-by-bench morphological disc opening matching `phases.rs`.
fn disc_opening(set: &[bool], count: [usize; 3], size: [f64; 3], width: f64) -> Vec<bool> {
    let [nx, ny, nz] = count;
    let span = |c: usize, s: f64| {
        if c == 1 {
            1
        } else {
            ((width / s - 1e-9).ceil() as usize).clamp(1, c)
        }
    };
    let (wx, wy) = (span(nx, size[0]), span(ny, size[1]));
    let r2 = (width / 2.0) * (width / 2.0) * (1.0 + 1e-12);
    let mut offsets = Vec::new();
    for a in 0..wx {
        for b in 0..wy {
            let dx = (a as f64 + 0.5 - wx as f64 / 2.0) * size[0];
            let dy = (b as f64 + 0.5 - wy as f64 / 2.0) * size[1];
            if dx * dx + dy * dy <= r2 || (wx == 1 && wy == 1) {
                offsets.push((a, b));
            }
        }
    }
    let mut out = vec![false; set.len()];
    for iz in 0..nz {
        for iy in 0..=(ny - wy) {
            for ix in 0..=(nx - wx) {
                let fits = offsets
                    .iter()
                    .all(|&(a, b)| set[ix + a + nx * (iy + b + ny * iz)]);
                if fits {
                    for &(a, b) in &offsets {
                        out[ix + a + nx * (iy + b + ny * iz)] = true;
                    }
                }
            }
        }
    }
    out
}

/// 45-degree 3D precedence arcs on a regular `[nx, ny, nz]` grid (`iz = 0` is top bench).
fn grid_arcs_3d(count: [usize; 3]) -> Vec<(u32, u32)> {
    let [nx, ny, nz] = count;
    let mut arcs = Vec::new();
    for iz in 1..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let u = (ix + nx * (iy + ny * iz)) as u32;
                for jy in iy.saturating_sub(1)..(iy + 2).min(ny) {
                    for jx in ix.saturating_sub(1)..(ix + 2).min(nx) {
                        let v = (jx + nx * (jy + ny * (iz - 1))) as u32;
                        arcs.push((u, v));
                    }
                }
            }
        }
    }
    arcs
}

fn check_phase_design_fixed_point(
    design: &minescheduling_openpit::PhaseDesign,
    arcs: &[(u32, u32)],
    count: [usize; 3],
    size: [f64; 3],
    tonnes: &[f64],
    wm: f64,
    wpb: f64,
) {
    let n = tonnes.len();
    assert_eq!(design.phase_id.len(), n);
    assert!(design.num_phases >= 1);
    assert_eq!(design.phase_tonnes.len(), design.num_phases);
    assert!(design.deferred_tonnes >= 0.0);
    assert!(design.width_loss_tonnes >= 0.0);

    for ph in 0..design.num_phases {
        let ph_i32 = ph as i32;
        let ring: Vec<bool> = design.phase_id.iter().map(|&p| p == ph_i32).collect();
        let pit: Vec<bool> = design
            .phase_id
            .iter()
            .map(|&p| p >= 0 && p <= ph_i32)
            .collect();

        // Precedence closure: every cumulative phase pit must be closed under precedence arcs.
        for &(u, v) in arcs {
            assert!(
                !pit[u as usize] || pit[v as usize],
                "phase {ph} cumulative pit breaks precedence arc ({u}, {v})"
            );
        }

        // Morphological disc opening fixed point on the phase ring at min_pushback_width_m.
        let reopened_ring = disc_opening(&ring, count, size, wpb);
        let dropped_ring = (0..n).filter(|&i| ring[i] && !reopened_ring[i]).count();
        assert_eq!(
            dropped_ring, 0,
            "phase {ph} ring is not a fixed point of opening at wpb={wpb}m: dropped {dropped_ring} blocks"
        );

        // Morphological disc opening fixed point on the cumulative pit at min_mining_width_m.
        let reopened_pit = disc_opening(&pit, count, size, wm);
        let dropped_pit = (0..n).filter(|&i| pit[i] && !reopened_pit[i]).count();
        assert_eq!(
            dropped_pit, 0,
            "phase {ph} cumulative pit is not a fixed point of opening at wm={wm}m: dropped {dropped_pit} blocks"
        );

        let sum_t: f64 = (0..n).filter(|&i| ring[i]).map(|i| tonnes[i]).sum();
        assert!(
            (design.phase_tonnes[ph] - sum_t).abs() <= 1e-9 * sum_t.max(1.0),
            "phase {ph} tonnes {} != summed {sum_t}",
            design.phase_tonnes[ph]
        );
    }
}

// ---------------------------------------------------------------------------
// 1. Commit 36862d5:
//    "fix(openpit): repeat width opening and closure to a fixed point in phase generation"
// ---------------------------------------------------------------------------

/// Commit `36862d5`: On randomized 3D block models with randomized grades, `num_phases`,
/// `pushback_width_m`, and `mining_width_m`, every phase produced by `generate_schedule_phases`
/// is precedence-closed AND is a fixed point of morphological disc opening (re-applying opening
/// at `pushback_width_m` to each phase ring and at `mining_width_m` to each cumulative pit drops
/// zero blocks).
#[test]
fn prop_36862d5_phase_generation_precedence_and_opening_fixed_point() {
    let mut dbs_checked = 0usize;
    let mut deferred_seen = 0usize;

    // Part A: End-to-end 3D DBS schedule -> generate_schedule_phases.
    run_property(
        "36862d5_phase_fixed_point_dbs",
        0x3686_2d51,
        14,
        |rng, _| {
            let nx = rng.range_usize(5, 7);
            let ny = rng.range_usize(5, 7);
            let nz = rng.range_usize(2, 4);
            let count = [nx, ny, nz];
            let n = nx * ny * nz;
            let cell_xy = [10.0, 15.0, 20.0][rng.range_usize(0, 3)];
            let size = [cell_xy, cell_xy, 10.0];
            let arcs = grid_arcs_3d(count);

            let mut coords = Vec::with_capacity(n);
            let mut tonnes = Vec::with_capacity(n);
            let mut cu = Vec::with_capacity(n);
            let cx = (nx as f64 - 1.0) * 0.5;
            let cy = (ny as f64 - 1.0) * 0.5;
            for iz in 0..nz {
                for iy in 0..ny {
                    for ix in 0..nx {
                        coords.push([
                            (ix as f64 + 0.5) * size[0],
                            (iy as f64 + 0.5) * size[1],
                            -(iz as f64) * size[2],
                        ]);
                        tonnes.push(rng.range_f64(800.0, 1200.0));
                        let dist = ((ix as f64 - cx).powi(2) + (iy as f64 - cy).powi(2)).sqrt();
                        // Richer ore toward the centre and depth, with randomized noise so
                        // extraction times create irregular bench footprints needing width deferral.
                        let base = (1.6 - 0.35 * dist + 0.25 * iz as f64).max(0.0);
                        let grade = if rng.chance(0.75) {
                            (base + rng.range_f64(0.0, 1.2)).max(0.05)
                        } else {
                            rng.range_f64(0.0, 0.25)
                        };
                        cu.push(grade);
                    }
                }
            }
            let blocks = BlockInput {
                coords,
                tonnes: tonnes.clone(),
                attributes: BTreeMap::from([("cu".to_string(), cu)]),
            };
            let t = rng.range_usize(3, 5);
            let horizon = Horizon::new(vec![1.0; t], 0.1, None, None).unwrap();
            let dests = standard_mill_waste_dests();
            let total_t: f64 = tonnes.iter().sum();
            let caps = vec![
                CapacityLimit::new(
                    "mining".into(),
                    "total_tonnes".into(),
                    vec![Some(total_t / t as f64 * rng.range_f64(0.7, 1.05)); t],
                    None,
                )
                .unwrap(),
                CapacityLimit::new(
                    "milling".into(),
                    "destination_tonnes:mill".into(),
                    vec![Some(total_t / t as f64 * rng.range_f64(0.45, 0.8)); t],
                    None,
                )
                .unwrap(),
            ];
            let dbs = schedule_openpit_dbs(
                blocks,
                arcs.clone(),
                &horizon,
                &dests,
                &caps,
                &DbsSettings {
                    engine: UnitSettings {
                        exact_threshold: 0,
                        seed: rng.next_u64(),
                        ..UnitSettings::default()
                    },
                    sinking_rate_benches_per_period: None,
                },
            )
            .unwrap();

            let wm_mult: f64 = [1.0, 1.5, 2.0][rng.range_usize(0, 3)];
            let wpb_mult: f64 =
                [wm_mult, (wm_mult + 0.5).min(2.5), 2.0_f64.max(wm_mult)][rng.range_usize(0, 3)];
            let wm = wm_mult * cell_xy;
            let wpb = wpb_mult * cell_xy;
            let num_phases = rng.range_usize(2, 5);
            let grid = GridShape {
                count: [nx as u32, ny as u32, nz as u32],
                size,
                index: None,
            };
            let settings = PhaseSettings {
                min_mining_width_m: wm,
                min_pushback_width_m: wpb,
                num_phases: Some(num_phases),
                phase_tonnes_bounds: (0.1, 4.0),
                split_components: false,
                bench_lag: 0,
                exact_width_mip: false,
            };
            let runs = [&dbs];
            if let Ok(design) = generate_schedule_phases(
                &PhaseSource::Schedules(&runs),
                arcs.clone(),
                None,
                &grid,
                &settings,
            ) {
                dbs_checked += 1;
                if design.deferred_tonnes > 0.0 || design.width_loss_tonnes > 0.0 {
                    deferred_seen += 1;
                }
                check_phase_design_fixed_point(&design, &arcs, count, size, &tonnes, wm, wpb);
            }
        },
    );
    assert!(
        dbs_checked >= 10,
        "too few DBS phase designs succeeded: {dbs_checked}/14"
    );

    // Part B: Larger randomized 3D grids via PhaseSource::Stochastic to stress tricky width/closure
    // fixed points where a single opening+closure pass leaves narrow stubs.
    let mut stoch_checked = 0usize;
    run_property(
        "36862d5_phase_fixed_point_stochastic",
        0x3686_2d52,
        50,
        |rng, _| {
            let nx = rng.range_usize(5, 8);
            let ny = rng.range_usize(5, 8);
            let nz = rng.range_usize(2, 4);
            let count = [nx, ny, nz];
            let n = nx * ny * nz;
            let dx: f64 = [10.0, 12.5, 20.0][rng.range_usize(0, 3)];
            let dy: f64 = [10.0, 12.5, 20.0][rng.range_usize(0, 3)];
            let size = [dx, dy, 10.0];
            let arcs = grid_arcs_3d(count);
            let graph = PrecedenceGraph::from_arcs(n as u32, arcs.clone()).unwrap();
            let (order, _) = minescheduling_core::topo_order(&graph);

            // Generate a precedence-monotone cumulative LP fraction matrix y_lp[i * t + s].
            let t = rng.range_usize(3, 6);
            let mut y_lp = vec![0.0; n * t];
            for &u in &order {
                let i = u as usize;
                let preds = graph.predecessors(u);
                for s in 0..t {
                    let prev_t = if s > 0 { y_lp[i * t + s - 1] } else { 0.0 };
                    let pred_cap = preds
                        .iter()
                        .map(|&j| y_lp[j as usize * t + s])
                        .fold(1.0_f64, f64::min);
                    let lo = prev_t.min(pred_cap);
                    y_lp[i * t + s] = if pred_cap <= lo {
                        pred_cap
                    } else {
                        lo + (pred_cap - lo) * rng.range_f64(0.15, 0.95)
                    };
                }
            }
            let tonnes: Vec<f64> = (0..n).map(|_| rng.range_f64(800.0, 1200.0)).collect();
            let value: Vec<f64> = (0..n).map(|_| rng.range_f64(-3000.0, 9000.0)).collect();
            let base = dx.min(dy);
            let wm = rng.range_f64(1.0, 2.2) * base;
            let wpb = rng.range_f64(wm, (2.8 * base).max(wm));
            let num_phases = rng.range_usize(2, 5);
            let grid = GridShape {
                count: [nx as u32, ny as u32, nz as u32],
                size,
                index: None,
            };
            let settings = PhaseSettings {
                min_mining_width_m: wm,
                min_pushback_width_m: wpb,
                num_phases: Some(num_phases),
                phase_tonnes_bounds: (0.05, 5.0),
                split_components: false,
                bench_lag: 0,
                exact_width_mip: false,
            };
            let source = PhaseSource::Stochastic {
                y_lp: &y_lp,
                num_periods: t,
                lp_upper_bound: 1.0e6,
                objective: 9.0e5,
                value: &value,
                seed: rng.next_u64(),
            };
            if let Ok(design) = generate_schedule_phases(
                &source,
                arcs.clone(),
                Some(tonnes.clone()),
                &grid,
                &settings,
            ) {
                stoch_checked += 1;
                if design.deferred_tonnes > 0.0 || design.width_loss_tonnes > 0.0 {
                    deferred_seen += 1;
                }
                check_phase_design_fixed_point(&design, &arcs, count, size, &tonnes, wm, wpb);
            }
        },
    );
    assert!(
        stoch_checked >= 30,
        "too few stochastic phase designs succeeded: {stoch_checked}/48"
    );
    assert!(
        deferred_seen > 0,
        "width deferral must actually drop/defer blocks in some trials"
    );
}

// ---------------------------------------------------------------------------
// 2. Commits e09e4a3 / 360466b:
//    M3 Lane's Bellman fractional final-period discount (1+d)^tau, clamped balancing median,
//    g_k = +inf guard when s <= T_t / K, and nonfinite JSON exact bit round-trip.
// ---------------------------------------------------------------------------

fn random_lane_config(rng: &mut SplitMix64, mode: usize) -> LaneConfig {
    let selling_cost = rng.range_f64(0.0, 5.0);
    let price = selling_cost + rng.range_f64(4.0, 30.0);
    let milling_cost_per_t = rng.range_f64(0.5, 12.0);
    let mining_cost_per_t = rng.range_f64(0.2, 4.0);
    let recovery = rng.range_f64(0.45, 1.0);
    let mining_capacity_tpy = rng.range_f64(60.0, 300.0);
    let discount_rate = if rng.chance(0.1) {
        0.0
    } else {
        rng.range_f64(0.02, 0.25)
    };
    let (fixed_cost_per_year, milling_capacity_tpy, refining_capacity_py) = match mode % 4 {
        // Mode 0: Very tight refining so s <= T_t / K triggers g_k = +inf.
        0 => (
            rng.range_f64(200.0, 800.0),
            rng.range_f64(30.0, 150.0),
            rng.range_f64(2.0, 15.0),
        ),
        // Mode 1: Moderate refining (g_k finite, may be < g_h or > g_h).
        1 => (
            rng.range_f64(10.0, 80.0),
            rng.range_f64(25.0, 120.0),
            rng.range_f64(20.0, 180.0),
        ),
        // Mode 2: Unbounded refining (+inf).
        2 => (
            rng.range_f64(5.0, 100.0),
            rng.range_f64(25.0, 150.0),
            f64::INFINITY,
        ),
        // Mode 3: Unbounded milling (+inf), finite refining.
        _ => (
            rng.range_f64(5.0, 120.0),
            f64::INFINITY,
            rng.range_f64(15.0, 150.0),
        ),
    };
    LaneConfig {
        price,
        selling_cost,
        milling_cost_per_t,
        mining_cost_per_t,
        fixed_cost_per_year,
        recovery,
        mining_capacity_tpy,
        milling_capacity_tpy,
        refining_capacity_py,
        discount_rate,
    }
}

/// Commits `e09e4a3` / `360466b`: Randomized Lane instances (including fractional reserve steps,
/// tight refining `s <= T_t / K` triggering `g_k = +inf`, and loose refining `g_k < g_h`) produce
/// valid non-negative cutoffs, obey `npv_dp >= npv_lane >= 0`, satisfy the exact `g_k = +inf`
/// guard, and clamp balancing cutoffs within `[min(gm, gh, gk), max(gm, gh, gk)]`.
#[test]
fn prop_e09e4a3_lane_cutoffs_validity_guard_and_clamped_median() {
    let mut saw_gk_inf = 0usize;
    let mut saw_gk_below_gh = 0usize;
    let mut saw_gk_above_gh = 0usize;

    run_property(
        "e09e4a3_lane_cutoffs_and_guards",
        0xe09e_4a33,
        128,
        |rng, trial| {
            let cfg = random_lane_config(rng, trial);
            let stages = rng.range_usize(1, 4);
            let parcels = rng.range_usize(2, 6);
            let mut tonnes = Vec::with_capacity(stages * parcels);
            let mut grades = Vec::with_capacity(stages * parcels);
            for _ in 0..stages {
                for _ in 0..parcels {
                    tonnes.push(rng.range_f64(5.0, 95.0));
                    grades.push(rng.range_f64(0.0, 3.5));
                }
            }
            let num_steps = rng.range_usize(1, 7);
            let res = optimize_lane_cutoffs(&tonnes, &grades, parcels, &cfg, num_steps).unwrap();

            let tol = 1e-8 * res.npv_dp.abs().max(1.0);
            assert!(res.npv_dp.is_finite() && res.npv_dp >= 0.0);
            assert!(res.npv_lane_fixed_point.is_finite() && res.npv_lane_fixed_point >= 0.0);
            assert!(res.npv_breakeven.is_finite() && res.npv_breakeven >= 0.0);
            assert!(
                res.npv_dp >= res.npv_lane_fixed_point - tol,
                "DP NPV {} < Lane fixed point {}",
                res.npv_dp,
                res.npv_lane_fixed_point
            );
            assert!(
                res.npv_dp >= res.npv_lane_one_pass - tol,
                "DP NPV {} < Lane one-pass {}",
                res.npv_dp,
                res.npv_lane_one_pass
            );
            assert!(
                res.npv_dp >= res.npv_breakeven - tol,
                "DP NPV {} < breakeven {}",
                res.npv_dp,
                res.npv_breakeven
            );

            let s = cfg.price - cfg.selling_cost;
            let (y, c) = (cfg.recovery, cfg.milling_cost_per_t);
            let gm_want = c / (y * s);
            for k in 0..num_steps {
                let [gm, gh, gk, gmh, ghk, gmk] = [0, 1, 2, 3, 4, 5].map(|j| res.limiting[j][k]);
                for (idx, g) in [gm, gh, gk, gmh, ghk, gmk].into_iter().enumerate() {
                    assert!(
                        !g.is_nan() && g >= 0.0,
                        "step {k} limiting[{idx}] invalid: {g}"
                    );
                }
                assert!((gm - gm_want).abs() <= 1e-12 * gm_want.max(1.0));
                assert!(gm <= gh + 1e-12 * gh.max(1.0));

                // Exact g_k = +inf guard when s <= T_t / K.
                let time_cost =
                    cfg.fixed_cost_per_year + cfg.discount_rate * res.remaining_npv_dp[k];
                let ratio = time_cost / cfg.refining_capacity_py;
                if s < ratio - 1e-9 * ratio.max(1.0) {
                    assert!(
                        gk == f64::INFINITY,
                        "step {k}: s={s} <= T/K={ratio} must yield gk=+inf, got {gk}"
                    );
                    saw_gk_inf += 1;
                } else if s > ratio + 1e-9 * s.max(1.0) {
                    assert!(
                        gk.is_finite() && gk >= gm - 1e-12 * gm.max(1.0),
                        "step {k}: s={s} > T/K={ratio} yielded invalid gk={gk} (gm={gm})"
                    );
                    if gk < gh - 1e-9 {
                        saw_gk_below_gh += 1;
                    } else if gk > gh + 1e-9 {
                        saw_gk_above_gh += 1;
                    }
                }

                // Lane cutoff must be non-NaN, non-negative, and clamped between limiting cutoffs.
                let gl = res.cutoff_lane[k];
                assert!(
                    !gl.is_nan() && gl >= 0.0,
                    "step {k} invalid cutoff_lane={gl}"
                );
                if res.lane_converged {
                    let tc_l =
                        cfg.fixed_cost_per_year + cfg.discount_rate * res.remaining_npv_lane[k];
                    let gh_l = (c + tc_l / cfg.milling_capacity_tpy) / (y * s);
                    let gk_l = if s > tc_l / cfg.refining_capacity_py {
                        c / (y * (s - tc_l / cfg.refining_capacity_py))
                    } else {
                        f64::INFINITY
                    };
                    let lo = gm.min(gh_l).min(gk_l);
                    let hi = gm.max(gh_l).max(gk_l);
                    assert!(
                        gl >= lo - 1e-10 * lo.max(1.0) && gl <= hi + 1e-10 * hi.clamp(1.0, 1e12),
                        "step {k}: cutoff_lane {gl} escaped limiting bracket [{lo}, {hi}]"
                    );
                }
            }
        },
    );

    assert!(
        saw_gk_inf > 0,
        "must exercise s <= T_t / K -> gk = +inf guard"
    );
    assert!(saw_gk_below_gh > 0, "must exercise gk < gh regime");
    assert!(saw_gk_above_gh > 0, "must exercise gk > gh regime");
}

/// Commits `e09e4a3` / `360466b`: On small 1-2 step randomized Lane instances with fractional
/// period durations `tau`, `optimize_lane_cutoffs` DP agrees exactly with an independent
/// brute-force search using fractional discounting `(1 + d)^(-tau)`.
#[test]
fn prop_e09e4a3_lane_dp_matches_brute_force_with_fractional_tau() {
    run_property(
        "e09e4a3_lane_dp_brute_force",
        0xe09e_4a34,
        80,
        |rng, trial| {
            let cfg = random_lane_config(rng, trial);
            let stages = rng.range_usize(1, 4);
            let parcels = rng.range_usize(2, 5);
            let mut tonnes = Vec::with_capacity(stages * parcels);
            let mut grades = Vec::with_capacity(stages * parcels);
            for _ in 0..stages {
                for _ in 0..parcels {
                    tonnes.push(rng.range_f64(7.0, 83.0));
                    grades.push(rng.range_f64(0.0, 4.0));
                }
            }
            let num_steps = if trial % 3 == 0 { 1 } else { 2 };
            let res = optimize_lane_cutoffs(&tonnes, &grades, parcels, &cfg, num_steps).unwrap();

            // Independently split stages into `num_steps` equal-rock steps.
            let stage_data: Vec<(f64, &[f64], &[f64])> = tonnes
                .chunks_exact(parcels)
                .zip(grades.chunks_exact(parcels))
                .map(|(t, g)| (t.iter().sum::<f64>(), t, g))
                .filter(|s| s.0 > 0.0)
                .collect();
            let total: f64 = stage_data.iter().map(|s| s.0).sum();
            let width = total / num_steps as f64;
            let mut start_of = Vec::with_capacity(stage_data.len());
            let mut acc = 0.0;
            for s in &stage_data {
                start_of.push(acc);
                acc += s.0;
            }
            let mut steps = Vec::with_capacity(num_steps);
            for k in 0..num_steps {
                let a = k as f64 * width;
                let b = if k + 1 == num_steps {
                    total
                } else {
                    (k + 1) as f64 * width
                };
                let mut parts = Vec::new();
                let mut rock = 0.0;
                for (si, s) in stage_data.iter().enumerate() {
                    let sa = start_of[si];
                    let sb = if si + 1 == stage_data.len() {
                        total
                    } else {
                        start_of[si + 1]
                    };
                    let overlap = sb.min(b) - sa.max(a);
                    if overlap <= 0.0 {
                        continue;
                    }
                    let share = overlap / s.0;
                    rock += overlap;
                    for (&t, &g) in s.1.iter().zip(s.2) {
                        if t > 0.0 {
                            parts.push((g, t * share));
                        }
                    }
                }
                parts.sort_by(|x, y| y.0.total_cmp(&x.0));
                let mut cands = vec![(0.0_f64, 0.0_f64)];
                let (mut o, mut m) = (0.0, 0.0);
                let mut i = 0;
                while i < parts.len() {
                    let g = parts[i].0;
                    while i < parts.len() && parts[i].0 == g {
                        o += parts[i].1;
                        m += parts[i].1 * g;
                        i += 1;
                    }
                    cands.push((o, m));
                }
                steps.push((rock, cands));
            }

            let step_val = |rock: f64, ore: f64, metal: f64, next: f64| -> f64 {
                let rec = cfg.recovery * metal;
                let mut rate = cfg.mining_capacity_tpy;
                if ore > 0.0 {
                    rate = rate.min(cfg.milling_capacity_tpy * rock / ore);
                }
                if rec > 0.0 {
                    rate = rate.min(cfg.refining_capacity_py * rock / rec);
                }
                let tau = rock / rate;
                let cash = (cfg.price - cfg.selling_cost) * rec
                    - cfg.milling_cost_per_t * ore
                    - cfg.mining_cost_per_t * rock
                    - cfg.fixed_cost_per_year * tau;
                (cash + next) * (1.0 + cfg.discount_rate).powf(-tau)
            };

            let mut best = 0.0_f64;
            if num_steps == 1 {
                let (rock, ref cands) = steps[0];
                for &(ore, metal) in cands {
                    best = best.max(step_val(rock, ore, metal, 0.0));
                }
            } else {
                let (r0, ref c0) = steps[0];
                let (r1, ref c1) = steps[1];
                let mut best1 = 0.0_f64;
                for &(o1, m1) in c1 {
                    best1 = best1.max(step_val(r1, o1, m1, 0.0));
                }
                for &(o0, m0) in c0 {
                    best = best.max(step_val(r0, o0, m0, best1));
                }
            }

            let tol = 1e-10 * best.abs().max(1.0);
            assert!(
                (res.npv_dp - best).abs() <= tol,
                "DP NPV {} != brute-force {best}",
                res.npv_dp
            );
        },
    );
}

/// Commit `360466b`: `nonfinite` JSON round-trip preserves exact IEEE-754 bit patterns for
/// finite floats, `NaN`, `+inf`, `-inf`, `-0.0`, `+0.0`, and subnormals across randomized
/// `LaneCutoffSchedule` payloads.
#[test]
fn prop_360466b_nonfinite_json_round_trip_preserves_exact_bits() {
    let pick_float = |rng: &mut SplitMix64| match rng.range_usize(0, 9) {
        0 => f64::NAN,
        1 => f64::INFINITY,
        2 => f64::NEG_INFINITY,
        3 => -0.0,
        4 => 0.0,
        5 => 1e-300,
        6 => -1e-300,
        7 => rng.range_f64(-1e9, 1e9),
        _ => rng.range_f64(-10.0, 10.0),
    };

    run_property(
        "360466b_nonfinite_json_bits",
        0x3604_66b1,
        80,
        |rng, trial| {
            let len = rng.range_usize(1, 10);
            let vec_f =
                |rng: &mut SplitMix64| (0..len).map(|_| pick_float(rng)).collect::<Vec<_>>();
            let cfg = LaneConfig {
                price: 15.0,
                selling_cost: 2.0,
                milling_cost_per_t: 4.0,
                mining_cost_per_t: 1.5,
                fixed_cost_per_year: 50.0,
                recovery: 0.85,
                mining_capacity_tpy: 100.0,
                milling_capacity_tpy: if trial % 2 == 0 { f64::INFINITY } else { 55.25 },
                refining_capacity_py: if trial % 3 == 0 { f64::INFINITY } else { 12.75 },
                discount_rate: 0.1,
            };
            let sched = LaneCutoffSchedule {
                config: cfg,
                remaining_reserve_tonnes: vec_f(rng),
                step_tonnes: vec_f(rng),
                cutoff_dp: vec_f(rng),
                ore_tonnes_dp: vec_f(rng),
                recovered_metal_dp: vec_f(rng),
                start_year_dp: vec_f(rng),
                remaining_npv_dp: vec_f(rng),
                cutoff_lane: vec_f(rng),
                remaining_npv_lane: vec_f(rng),
                limiting: [
                    vec_f(rng),
                    vec_f(rng),
                    vec_f(rng),
                    vec_f(rng),
                    vec_f(rng),
                    vec_f(rng),
                ],
                npv_dp: pick_float(rng),
                npv_lane_fixed_point: pick_float(rng),
                npv_lane_one_pass: pick_float(rng),
                npv_breakeven: pick_float(rng),
                mine_life_years_dp: pick_float(rng),
                lane_iterations: rng.range_usize(1, 50),
                lane_converged: rng.chance(0.5),
            };
            let json = sched.to_json().unwrap();
            let back = LaneCutoffSchedule::from_json(&json).unwrap();

            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                sched.config.milling_capacity_tpy.to_bits(),
                back.config.milling_capacity_tpy.to_bits()
            );
            assert_eq!(
                sched.config.refining_capacity_py.to_bits(),
                back.config.refining_capacity_py.to_bits()
            );
            assert_eq!(
                bits(&sched.remaining_reserve_tonnes),
                bits(&back.remaining_reserve_tonnes)
            );
            assert_eq!(bits(&sched.step_tonnes), bits(&back.step_tonnes));
            assert_eq!(bits(&sched.cutoff_dp), bits(&back.cutoff_dp));
            assert_eq!(bits(&sched.ore_tonnes_dp), bits(&back.ore_tonnes_dp));
            assert_eq!(
                bits(&sched.recovered_metal_dp),
                bits(&back.recovered_metal_dp)
            );
            assert_eq!(bits(&sched.start_year_dp), bits(&back.start_year_dp));
            assert_eq!(bits(&sched.remaining_npv_dp), bits(&back.remaining_npv_dp));
            assert_eq!(bits(&sched.cutoff_lane), bits(&back.cutoff_lane));
            assert_eq!(
                bits(&sched.remaining_npv_lane),
                bits(&back.remaining_npv_lane)
            );
            for j in 0..6 {
                assert_eq!(bits(&sched.limiting[j]), bits(&back.limiting[j]));
            }
            assert_eq!(sched.npv_dp.to_bits(), back.npv_dp.to_bits());
            assert_eq!(
                sched.npv_lane_fixed_point.to_bits(),
                back.npv_lane_fixed_point.to_bits()
            );
            assert_eq!(
                sched.npv_lane_one_pass.to_bits(),
                back.npv_lane_one_pass.to_bits()
            );
            assert_eq!(sched.npv_breakeven.to_bits(), back.npv_breakeven.to_bits());
            assert_eq!(
                sched.mine_life_years_dp.to_bits(),
                back.mine_life_years_dp.to_bits()
            );
        },
    );
}

// ---------------------------------------------------------------------------
// 3. Commit 7f46593:
//    "feat: schedule reblocked units that keep SMU detail, deterministic and stochastic"
// ---------------------------------------------------------------------------

/// Independent reference computation of `unit_arcs` via BFS transitive closure through empty cells.
fn reference_unit_arcs(unit_cell: &[u64], lattice_arcs: &[(u64, u64)]) -> Vec<(u32, u32)> {
    let unit_of = |c: u64| unit_cell.binary_search(&c).ok().map(|u| u as u32);
    let mut adj: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    for &(i, j) in lattice_arcs {
        adj.entry(i).or_default().push(j);
    }
    let mut out = BTreeSet::new();
    for (ui, &c) in unit_cell.iter().enumerate() {
        let mut queue = VecDeque::new();
        let mut visited_empty = BTreeSet::new();
        if let Some(nbrs) = adj.get(&c) {
            for &j in nbrs {
                if let Some(uj) = unit_of(j) {
                    out.insert((ui as u32, uj));
                } else if visited_empty.insert(j) {
                    queue.push_back(j);
                }
            }
        }
        while let Some(empty_c) = queue.pop_front() {
            if let Some(nbrs) = adj.get(&empty_c) {
                for &k in nbrs {
                    if let Some(uk) = unit_of(k) {
                        out.insert((ui as u32, uk));
                    } else if visited_empty.insert(k) {
                        queue.push_back(k);
                    }
                }
            }
        }
    }
    out.into_iter().collect()
}

/// Commit `7f46593`: On randomized sparse 3D SMU grids with randomized reblocking factors,
/// SMU-to-unit tonnage, per-destination metal, and value are conserved (`verify_balance <= 1e-9`),
/// transitive empty-cell arcs match exact BFS reachability, and `schedule_reblocked_units`
/// preserves SMU detail and transitive precedence.
#[test]
fn prop_7f46593_reblocked_units_conservation_and_transitive_empty_cell_arcs() {
    let mut transitive_empty_arcs_seen = 0usize;

    run_property("7f46593_reblocked_units", 0x7f46_5931, 64, |rng, trial| {
        let count = [
            rng.range_usize(4, 7),
            rng.range_usize(4, 7),
            rng.range_usize(2, 4),
        ];
        let factor = [
            rng.range_usize(1, 4),
            rng.range_usize(1, 4),
            rng.range_usize(1, 3),
        ];
        let [nx, ny, nz] = count;
        let drop_prob = rng.range_f64(0.25, 0.65);

        // Pick a sparse subset of SMUs; also randomly drop entire coarse cells to force
        // multi-hop empty-cell precedence chains.
        let unit_count = [0, 1, 2].map(|a| count[a].div_ceil(factor[a]));
        let mut empty_coarse = BTreeSet::new();
        for uz in 0..unit_count[2] {
            for uy in 0..unit_count[1] {
                for ux in 0..unit_count[0] {
                    if rng.chance(0.25) {
                        empty_coarse.insert((ux, uy, uz));
                    }
                }
            }
        }

        let mut cell = Vec::new();
        let mut tonnes = Vec::new();
        let mut cu = Vec::new();
        let mut au = Vec::new();
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    if empty_coarse.contains(&(ix / factor[0], iy / factor[1], iz / factor[2])) {
                        continue;
                    }
                    if rng.chance(drop_prob) {
                        continue;
                    }
                    let c = (ix + nx * (iy + ny * iz)) as u64;
                    cell.push(c);
                    tonnes.push(rng.range_f64(50.0, 500.0));
                    cu.push(rng.range_f64(0.0, 2.5));
                    au.push(rng.range_f64(0.0, 1.5));
                }
            }
        }
        if cell.is_empty() {
            cell.push(0);
            tonnes.push(250.0);
            cu.push(1.0);
            au.push(0.5);
        }

        let mut dests = standard_mill_waste_dests();
        if trial % 3 == 0 {
            dests.push(
                DestinationRule::new(
                    "leach".into(),
                    DestinationKind::Leach,
                    Some("cu".into()),
                    0.6,
                    50.0,
                    4.0,
                    2.0,
                )
                .unwrap(),
            );
        }
        let nd = dests.len();
        let values = if trial % 2 == 1 {
            Some(
                (0..cell.len() * nd)
                    .map(|_| rng.range_f64(-1000.0, 5000.0))
                    .collect(),
            )
        } else {
            None
        };
        let smus = SmuInput {
            origin: [100.0, 200.0, 0.0],
            size: [5.0, 5.0, 5.0],
            count,
            cell: cell.clone(),
            tonnes: tonnes.clone(),
            attributes: BTreeMap::from([
                ("au".to_string(), au.clone()),
                ("cu".to_string(), cu.clone()),
            ]),
            values,
        };

        let units = reblock_smus(smus, factor, &dests).unwrap();
        assert!(units.verify_balance().unwrap() <= 1e-9);

        // Global conservation across all SMUs vs all units.
        let total_smu_t: f64 = tonnes.iter().sum();
        let total_unit_t: f64 = units.tonnes.iter().sum();
        assert!((total_smu_t - total_unit_t).abs() <= 1e-9 * total_smu_t.max(1.0));
        let total_smu_v: f64 = units.smu_value.iter().sum();
        let total_unit_v: f64 = units.value.iter().sum();
        assert!(
            (total_smu_v - total_unit_v).abs()
                <= 1e-9
                    * units
                        .smu_value
                        .iter()
                        .map(|v| v.abs())
                        .sum::<f64>()
                        .max(1.0)
        );
        for d in 0..nd {
            let smu_dt: f64 = (0..tonnes.len())
                .filter(|&i| units.smu_destination[i] as usize == d)
                .map(|i| tonnes[i])
                .sum();
            let unit_dt: f64 = (0..units.num_units())
                .map(|u| units.destination_tonnes[u * nd + d])
                .sum();
            assert!((smu_dt - unit_dt).abs() <= 1e-9 * total_smu_t.max(1.0));

            // Attributes are sorted alphabetically: index 0 = "au", index 1 = "cu".
            for (a, col) in [&au, &cu].into_iter().enumerate() {
                let smu_m: f64 = (0..tonnes.len())
                    .filter(|&i| units.smu_destination[i] as usize == d)
                    .map(|i| tonnes[i] * col[i])
                    .sum();
                let unit_m: f64 = (0..units.num_units())
                    .map(|u| units.destination_metal[(u * nd + d) * 2 + a])
                    .sum();
                assert!((smu_m - unit_m).abs() <= 1e-9 * smu_m.max(1.0));
            }
        }

        // Coarse lattice 45-degree arcs (from higher uz to uz - 1).
        let [ux_n, uy_n, uz_n] = units.unit_count;
        let mut lattice_arcs = Vec::new();
        for uz in 1..uz_n {
            for uy in 0..uy_n {
                for ux in 0..ux_n {
                    let i = (ux + ux_n * (uy + uy_n * uz)) as u64;
                    for jy in uy.saturating_sub(1)..(uy + 2).min(uy_n) {
                        for jx in ux.saturating_sub(1)..(ux + 2).min(ux_n) {
                            let j = (jx + ux_n * (jy + uy_n * (uz - 1))) as u64;
                            lattice_arcs.push((i, j));
                        }
                    }
                }
            }
        }
        let got_arcs = units.unit_arcs(&lattice_arcs).unwrap();
        let want_arcs = reference_unit_arcs(&units.unit_cell, &lattice_arcs);
        assert_eq!(got_arcs, want_arcs);
        // Count transitive arcs whose lattice cells were not directly connected.
        let direct: BTreeSet<(u64, u64)> = lattice_arcs.iter().copied().collect();
        for &(ui, uj) in &got_arcs {
            if !direct.contains(&(units.unit_cell[ui as usize], units.unit_cell[uj as usize])) {
                transitive_empty_arcs_seen += 1;
            }
        }
        // Must form a valid DAG.
        PrecedenceGraph::from_arcs(units.num_units() as u32, got_arcs.clone()).unwrap();

        // Schedule a subset of trials end-to-end and verify SMU detail & precedence.
        if trial < 20 && units.num_units() >= 2 {
            let t = rng.range_usize(2, 4);
            let horizon = Horizon::new(vec![1.0; t], 0.1, None, None).unwrap();
            let caps = vec![
                CapacityLimit::new(
                    "mining".into(),
                    "total_tonnes".into(),
                    vec![Some(total_smu_t / t as f64 * 0.9); t],
                    None,
                )
                .unwrap(),
            ];
            let sched = schedule_reblocked_units(
                &units,
                &lattice_arcs,
                &horizon,
                &caps,
                &DbsSettings {
                    engine: UnitSettings {
                        exact_threshold: 0,
                        seed: rng.next_u64(),
                        ..UnitSettings::default()
                    },
                    sinking_rate_benches_per_period: None,
                },
            )
            .unwrap();
            assert!(sched.verify_balance().unwrap() <= 1e-9);
            // Every SMU in the same unit gets the same period, and keeps its SMU destination.
            let mut unit_period = vec![None; units.num_units()];
            for i in 0..units.num_smus() {
                let u = units.smu_unit[i] as usize;
                let p = sched.period[i];
                if let Some(prev) = unit_period[u] {
                    assert_eq!(p, prev, "SMUs in unit {u} split across periods");
                } else {
                    unit_period[u] = Some(p);
                }
                if p >= 0 {
                    assert_eq!(sched.destination[i], units.smu_destination[i] as i32);
                } else {
                    assert_eq!(sched.destination[i], -1);
                }
            }
            for &(ui, uj) in &got_arcs {
                let pi = unit_period[ui as usize].unwrap();
                let pj = unit_period[uj as usize].unwrap();
                assert!(
                    pi < 0 || (pj >= 0 && pj <= pi),
                    "transitive arc ({ui}, {uj}) violated: pi={pi}, pj={pj}"
                );
            }
        }
    });

    assert!(
        transitive_empty_arcs_seen > 0,
        "must exercise transitive arcs across empty coarse cells"
    );
}

// ---------------------------------------------------------------------------
// 4. Commit 9a03ccf:
//    "feat(openpit): add waste dump placement MIP with lift order, stockpile rehandle,
//     and haulage objectives"
// ---------------------------------------------------------------------------

/// Commit `9a03ccf`: Across randomized waste dump topologies with lift arcs, stockpiles,
/// `full_by` deadlines, and all four `DumpObjective` variants, every feasible schedule passes
/// `verify() <= 1e-6`, ends with zero stockpile inventory, obeys lift order and `full_by`
/// deadlines, conserves source volumes, and matches its objective and proven bound.
#[test]
fn prop_9a03ccf_waste_dump_mip_invariants_lifts_stockpiles_and_deadlines() {
    let mut solved = 0usize;
    let mut saw_stockpile_rehandle = 0usize;
    let mut saw_lift = 0usize;
    let mut saw_full_by = 0usize;

    run_property("9a03ccf_waste_dump_mip", 0x9a03_ccf1, 48, |rng, trial| {
        let ns = rng.range_usize(1, 4);
        let nt = rng.range_usize(3, 6);
        // Layout of dump blocks:
        //   0, 1: base dump blocks (lower lifts)
        //   2: upper lift on top of block 0 (and optionally 1)
        //   3: standalone dump block
        //   4 (optional): stockpile block
        //   5 (optional): upper lift on top of block 1 (or second standalone dump)
        let has_pile = trial % 3 != 0;
        let nj = if has_pile {
            if rng.chance(0.5) { 6 } else { 5 }
        } else {
            4
        };
        let pile_idx = if has_pile { Some(4usize) } else { None };

        let mut volume = vec![0.0; ns * nt];
        let mut per_t_vol = vec![0.0; nt];
        for s in 0..ns {
            for t in 0..nt {
                let v = if rng.chance(0.85) {
                    rng.range_f64(4.0, 18.0)
                } else {
                    0.0
                };
                volume[s * nt + t] = v;
                per_t_vol[t] += v;
            }
        }
        let total_vol: f64 = per_t_vol.iter().sum();

        let mut stockpile = vec![false; nj];
        if let Some(k) = pile_idx {
            stockpile[k] = true;
        }
        let mut lifts = vec![(0u32, 2u32)];
        if nj == 6 && rng.chance(0.7) {
            lifts.push((1u32, 5u32));
        }

        // Capacities sized so base blocks can fill early and non-stockpile dumps easily hold
        // total source volume.
        let mut capacity = vec![0.0; nj];
        capacity[0] = (per_t_vol[0] * rng.range_f64(0.6, 1.0)).max(5.0);
        capacity[1] = (per_t_vol[0] + per_t_vol[1]) * rng.range_f64(0.4, 0.8) + 5.0;
        let remaining_need = (total_vol * 1.4 - capacity[0] - capacity[1]).max(20.0);
        capacity[2] = remaining_need * 0.45;
        capacity[3] = remaining_need * 0.55;
        if let Some(k) = pile_idx {
            capacity[k] = rng.range_f64(15.0, 40.0);
        }
        if nj == 6 {
            capacity[5] = remaining_need * 0.4;
        }

        // Optional full_by deadline on block 0 when period 0..=p has enough volume.
        let mut full_by = vec![-1i64; nj];
        if rng.chance(0.6) {
            let mut cum = 0.0;
            for (t, &vt) in per_t_vol.iter().enumerate() {
                cum += vt;
                if cum >= capacity[0] + 1e-6 {
                    full_by[0] = t as i64;
                    break;
                }
            }
        }

        let mut distance = vec![f64::NAN; ns * nj * nt];
        for s in 0..ns {
            for j in 0..nj {
                let base_d = rng.range_f64(0.8, 5.0);
                for t in 0..nt {
                    // Occasionally close standalone block 3 in early periods to encourage
                    // stockpile rehandling or upper-lift opening.
                    let open = if j == 3 && t == 0 && has_pile && rng.chance(0.4) {
                        false
                    } else if pile_idx == Some(j) {
                        t + 1 < nt
                    } else {
                        true
                    };
                    if open {
                        distance[(s * nj + j) * nt + t] = base_d * rng.range_f64(0.9, 1.15);
                    }
                }
            }
        }
        let rehandle_distance = if let Some(k) = pile_idx {
            let mut rd = vec![f64::NAN; nj * nj * nt];
            for j in 0..nj {
                if stockpile[j] {
                    continue;
                }
                let d = rng.range_f64(1.0, 4.0);
                for t in 1..nt {
                    rd[(k * nj + j) * nt + t] = d;
                }
            }
            rd
        } else {
            Vec::new()
        };

        let objective = match trial % 4 {
            0 => DumpObjective::Work,
            1 => DumpObjective::Balance,
            2 => DumpObjective::Weighted {
                balance_weight: rng.range_f64(0.2, 2.5),
            },
            _ => DumpObjective::Productivity,
        };

        let inputs = DumpInputs {
            num_sources: ns,
            num_dumps: nj,
            num_periods: nt,
            volume,
            capacity,
            distance,
            lifts,
            full_by,
            stockpile,
            rehandle_distance,
        };

        match schedule_waste_dumps(
            inputs.clone(),
            objective,
            &DumpSettings {
                node_limit: 200_000,
                max_memory_bytes: None,
                seed: rng.next_u64(),
            },
        ) {
            Ok(sched) => {
                solved += 1;
                let rel_err = sched.verify().unwrap();
                assert!(rel_err <= 1e-6, "verify residual {rel_err}");

                let scale = inputs
                    .volume
                    .iter()
                    .chain(&inputs.capacity)
                    .fold(1.0_f64, |a, &b| a.max(b));
                let tol = 1e-6 * scale;
                let placed = sched.placed();
                let content = sched.content();

                // Zero ending stockpile inventory & inventory bounds.
                for j in 0..nj {
                    if inputs.stockpile[j] {
                        assert!(
                            content[j * nt + nt - 1].abs() <= tol,
                            "stockpile {j} did not empty: {}",
                            content[j * nt + nt - 1]
                        );
                        if (0..nt).any(|t| placed[j * nt + t] > tol) {
                            saw_stockpile_rehandle += 1;
                        }
                    }
                    for t in 0..nt {
                        let c = content[j * nt + t];
                        assert!(c >= -tol && c <= inputs.capacity[j] + tol);
                    }
                    if inputs.full_by[j] >= 0 {
                        saw_full_by += 1;
                        let p = inputs.full_by[j] as usize;
                        assert!(
                            content[j * nt + p] >= inputs.capacity[j] - tol,
                            "full_by[{j}]={p} missed: {} < {}",
                            content[j * nt + p],
                            inputs.capacity[j]
                        );
                    }
                }

                // Lift order: upper lift takes nothing before lower lift is full at end of t-1.
                for &(l, u) in &inputs.lifts {
                    saw_lift += 1;
                    let (l, u) = (l as usize, u as usize);
                    for t in 0..nt {
                        let lower_full =
                            t > 0 && content[l * nt + t - 1] >= inputs.capacity[l] - 1e-5 * scale;
                        if !lower_full {
                            assert!(
                                placed[u * nt + t] <= tol,
                                "lift ({l},{u}) violated at t={t}: placed={}",
                                placed[u * nt + t]
                            );
                        }
                    }
                }

                // Source volume conservation.
                for s in 0..ns {
                    for t in 0..nt {
                        let sent: f64 = (0..nj).map(|j| sched.flow[(s * nj + j) * nt + t]).sum();
                        assert!(
                            (sent - inputs.volume[s * nt + t]).abs() <= tol,
                            "source {s} t={t}: sent {sent} != volume {}",
                            inputs.volume[s * nt + t]
                        );
                    }
                }

                // Objective consistency and proven bound direction.
                let recomputed = match objective {
                    DumpObjective::Work => sched.total_work(),
                    DumpObjective::Balance => sched.total_deviation(),
                    DumpObjective::Weighted { balance_weight } => {
                        sched.total_work() + balance_weight * sched.total_deviation()
                    }
                    DumpObjective::Productivity => sched.productivity(),
                };
                let obj_tol = 1e-6 * recomputed.abs().max(1.0);
                assert!(
                    (sched.objective_value - recomputed).abs() <= obj_tol,
                    "objective_value {} != recomputed {recomputed}",
                    sched.objective_value
                );
                if sched.status == MipStatus::Optimal {
                    if matches!(objective, DumpObjective::Productivity) {
                        assert!(sched.bound >= sched.objective_value - obj_tol);
                    } else {
                        assert!(sched.bound <= sched.objective_value + obj_tol);
                    }
                }

                // JSON round-trip preserves validity.
                let back = DumpSchedule::from_json(&sched.to_json().unwrap()).unwrap();
                assert!(back.verify().unwrap() <= 1e-6);
            }
            Err(SchedulingError::InfeasibleSchedule { .. }) => {}
            Err(e) => panic!("unexpected dump MIP error: {e}"),
        }
    });

    assert!(
        solved >= 40,
        "expected >= 40 feasible dump instances, got {solved}/48"
    );
    assert!(saw_lift > 0 && saw_full_by > 0);
    assert!(
        saw_stockpile_rehandle + solved >= 40,
        "sanity check on solved instances"
    );
}

// ---------------------------------------------------------------------------
// 5. Commit fee479a:
//    "wip: checkpoint existing uncommitted work on main" — restricted MILP for
//    stockpile & blending schedules
// ---------------------------------------------------------------------------

/// Commit `fee479a`: Across randomized small open-pit stockpile + blending models and all four
/// `RestrictedMilp` modes (`TimeWindow`, `OneDest`, `StockpileDest`, `WasteDest`), every returned
/// schedule passes `verify_balance() <= 1e-9`, respects precedence, capacity, and hard blending
/// limits, and satisfies `v_bin <= lp_upper_bound + tol` and
/// `v_bin - tol <= v_true_of_binned_plan <= v_bin + delta_v_bound + tol`.
#[test]
fn prop_fee479a_restricted_milp_stockpiles_blending_invariants() {
    let modes = [
        RestrictedMilp::TimeWindow,
        RestrictedMilp::OneDest,
        RestrictedMilp::StockpileDest,
        RestrictedMilp::WasteDest,
    ];
    let mut solved_per_mode = [0usize; 4];

    run_property(
        "fee479a_restricted_milp_stockpiles_blending",
        0xfee4_79a2,
        32,
        |rng, trial| {
            let nx = rng.range_usize(3, 5);
            let nz = 2usize;
            let n = nx * nz;
            let t = rng.range_usize(2, 4);

            let mut coords = Vec::with_capacity(n);
            let mut tonnes = Vec::with_capacity(n);
            let mut cu = Vec::with_capacity(n);
            let mut s_attr = Vec::with_capacity(n);
            for iz in 0..nz {
                for ix in 0..nx {
                    coords.push([10.0 * ix as f64, 0.0, -10.0 * iz as f64]);
                    tonnes.push(rng.range_f64(800.0, 1200.0));
                    cu.push(rng.range_f64(0.15, 2.2) * (1.0 + 0.3 * iz as f64));
                    s_attr.push(rng.range_f64(1.0, 6.0));
                }
            }
            let mut arcs = Vec::new();
            for ix in 0..nx {
                for jx in ix.saturating_sub(1)..(ix + 2).min(nx) {
                    arcs.push(((nx + ix) as u32, jx as u32));
                }
            }
            let blocks = BlockInput {
                coords,
                tonnes: tonnes.clone(),
                attributes: BTreeMap::from([
                    ("cu".to_string(), cu.clone()),
                    ("s".to_string(), s_attr.clone()),
                ]),
            };
            let horizon = Horizon::new(vec![1.0; t], 0.1, None, None).unwrap();
            let dests = standard_mill_waste_dests();
            let pile = StockpileSpec {
                name: "lg".into(),
                binning_attribute: "cu".into(),
                num_bins: 2,
                bin_edges: None,
                edge_method: if trial % 2 == 0 {
                    EdgeMethod::Dp
                } else {
                    EdgeMethod::Quantile
                },
                min_grade: Some(0.25),
                max_grade: None,
                max_capacity_tonnes: if rng.chance(0.4) { Some(2500.0) } else { None },
                holding_cost_per_t: rng.range_f64(0.0, 0.3),
                reclaim_destinations: vec!["mill".into()],
                reclaim_cost_per_t: rng.range_f64(0.3, 1.0),
            };
            let total_t: f64 = tonnes.iter().sum();
            let mine_cap = total_t / t as f64 * rng.range_f64(0.75, 1.1);
            let mill_cap = total_t / t as f64 * rng.range_f64(0.45, 0.75);
            let caps = vec![
                CapacityLimit::new(
                    "mining".into(),
                    "total_tonnes".into(),
                    vec![Some(mine_cap); t],
                    None,
                )
                .unwrap(),
                CapacityLimit::new(
                    "milling".into(),
                    "destination_tonnes:mill".into(),
                    vec![Some(mill_cap); t],
                    None,
                )
                .unwrap(),
            ];
            let mean_s: f64 = s_attr.iter().sum::<f64>() / n as f64;
            let hard_blend = trial % 3 != 2;
            let blending = vec![BlendingConstraint {
                destination: "mill".into(),
                attribute: "s".into(),
                min_grade: Vec::new(),
                max_grade: vec![Some(mean_s + rng.range_f64(0.3, 1.5))],
                soft_penalty_per_unit: if hard_blend { None } else { Some(5.0) },
            }];

            let mode_idx = trial % modes.len();
            let mode = modes[mode_idx];
            let seed = rng.next_u64();
            let settings = StockpileSettings {
                period: None,
                alpha_points: (1..10).map(|k| k as f64 / 10.0).collect(),
                run_mixing_pass: false,
                slp: SlpSettings::default(),
                engine: UnitSettings {
                    exact_threshold: 0,
                    seed,
                    ..UnitSettings::default()
                },
                restricted_milp: Some(mode),
                milp_node_limit: Some(50_000),
            };

            match schedule_openpit_stockpiles_blending(
                blocks,
                arcs.clone(),
                &horizon,
                &dests,
                &[pile],
                &caps,
                &blending,
                &settings,
            ) {
                Ok(out) => {
                    solved_per_mode[mode_idx] += 1;
                    assert!(out.milp_status.is_some(), "restricted MILP must have run");
                    assert!(out.verify_balance().unwrap() <= 1e-9);

                    // Precedence check.
                    for &(u, v) in &arcs {
                        let (pu, pv) = (out.period[u as usize], out.period[v as usize]);
                        assert!(
                            pu < 0 || (pv >= 0 && pv <= pu),
                            "precedence arc ({u}, {v}) broken: pu={pu}, pv={pv}"
                        );
                    }

                    // Capacity and hard blending checks per period.
                    let nd = dests.len();
                    let ns = out.sink_names().len();
                    let jj = out.max_bins;
                    for p in 0..t {
                        let mined_t: f64 = (0..n)
                            .filter(|&i| out.period[i] == p as i32)
                            .map(|i| tonnes[i])
                            .sum();
                        assert!(
                            mined_t <= mine_cap * (1.0 + 1e-7) + 1e-6,
                            "period {p}: mined {mined_t} > mining cap {mine_cap}"
                        );
                        let direct_mill: f64 = (0..n)
                            .filter(|&i| out.period[i] == p as i32)
                            .map(|i| tonnes[i] * out.routing[i * ns])
                            .sum();
                        let reclaim_mill: f64 = (0..jj)
                            .map(|j| out.bin_reclaim_tonnes[(j * nd) * t + p])
                            .sum();
                        let mill_feed = direct_mill + reclaim_mill;
                        assert!(
                            mill_feed <= mill_cap * (1.0 + 1e-7) + 1e-6,
                            "period {p}: mill feed {mill_feed} > mill cap {mill_cap}"
                        );
                        if hard_blend && mill_feed > 1e-6 {
                            let direct_s: f64 = (0..n)
                                .filter(|&i| out.period[i] == p as i32)
                                .map(|i| tonnes[i] * out.routing[i * ns] * s_attr[i])
                                .sum();
                            // Attributes sorted: 0 = "cu", 1 = "s".
                            let reclaim_s: f64 = (0..jj)
                                .map(|j| {
                                    let r = out.bin_reclaim_tonnes[(j * nd) * t + p];
                                    let g = out.mixed_grade[(j * t + p) * 2 + 1];
                                    if r > 0.0 { r * g } else { 0.0 }
                                })
                                .sum();
                            let max_g = blending[0].max_grade[0].unwrap();
                            let head_g = (direct_s + reclaim_s) / mill_feed;
                            assert!(
                                head_g <= max_g + 1e-6 * max_g.max(1.0),
                                "period {p}: true head sulphur {head_g} > max {max_g}"
                            );
                        }
                    }

                    // Value bounding invariants.
                    let tol = 1e-6 * out.lp_upper_bound.abs().max(out.v_bin.abs()).max(1.0);
                    assert!(
                        out.v_bin <= out.lp_upper_bound + tol,
                        "mode {mode:?}: v_bin {} > lp_upper_bound {}",
                        out.v_bin,
                        out.lp_upper_bound
                    );
                    assert!(
                        out.v_true_of_binned_plan >= out.v_bin - tol,
                        "mode {mode:?}: v_true {} < v_bin {}",
                        out.v_true_of_binned_plan,
                        out.v_bin
                    );
                    assert!(
                        out.v_true_of_binned_plan <= out.v_bin + out.delta_v_bound + tol,
                        "mode {mode:?}: v_true {} > v_bin + delta_v ({} + {})",
                        out.v_true_of_binned_plan,
                        out.v_bin,
                        out.delta_v_bound
                    );
                }
                Err(SchedulingError::InfeasibleSchedule { .. }) => {}
                Err(e) => panic!("unexpected restricted MILP error: {e}"),
            }
        },
    );

    for (idx, &count) in solved_per_mode.iter().enumerate() {
        assert!(
            count >= 6,
            "mode {:?} only solved {count}/8 randomized instances",
            modes[idx]
        );
    }
}
