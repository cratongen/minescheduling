//! Seeded synthetic workloads behind `mise run bench` (`benches/scale.rs`), one per row
//! of the performance table in `README.md`.
//!
//! Each builder makes its inputs, runs the work once, checks the result (precedence,
//! capacities, mass and metal balance, the LP bound), and returns the timed work as a
//! closure. The tests below run every builder on a small model.

pub mod reblock;

use std::collections::BTreeMap;

use minescheduling_core::bz::TimeExpandedGraph;
use minescheduling_core::{
    BzSettings, CapacityLimit, DestinationKind, DestinationRule, Horizon, PrecedenceGraph, Problem,
    Result, SchedulingError, Xoshiro256PlusPlus, capacity_rows, evaluate_blocks, solve_bz,
};
use minescheduling_openpit::{
    BlendingConstraint, BlockInput, DbsSettings, EdgeMethod, SlpSettings, StockpileSettings,
    StockpileSpec, schedule_openpit_dbs, schedule_openpit_stockpiles_blending,
};
use minescheduling_shortterm::{
    AvailabilityCalendar, EquipmentRateLimit, ParentPeriodTarget, ShortTermInput,
    ShortTermSettings, schedule_shortterm,
};
use minescheduling_stochastic::{
    DenseRealizations, DestinationStage, StochasticSettings, TargetRow, schedule_stochastic,
};
use minescheduling_underground::{
    ActivityNetwork, ActivitySettings, DevelopmentInput, LevelOpeningSpec, LevelProgression,
    RateEntry, SequenceInput, StopeAttributes, StopeInput, StrategicSettings, StrategicStopes,
    UndergroundCapacity, schedule_underground_activities, schedule_underground_strategic,
};

/// One benchmark: what it runs on, what the checked run produced, and the timed work.
pub struct Workload {
    pub name: &'static str,
    pub dataset: String,
    pub summary: String,
    /// Runs the work once and returns a count from its result.
    pub run: Box<dyn Fn() -> usize>,
}

fn fail<T>(message: String) -> Result<T> {
    Err(SchedulingError::SolverError(format!(
        "benchmark check failed: {message}"
    )))
}

/// Uniform draws in [0, 1) from one seeded stream.
fn uniforms(seed: u64, n: usize) -> Vec<f64> {
    let mut rng = Xoshiro256PlusPlus::seed(seed);
    (0..n)
        .map(|_| (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64)
        .collect()
}

/// Standard normal draws by Box-Muller from one seeded stream.
fn normals(seed: u64, n: usize) -> Vec<f64> {
    let u = uniforms(seed, 2 * n);
    (0..n)
        .map(|k| {
            (-2.0 * (1.0 - u[2 * k]).ln()).sqrt() * (std::f64::consts::TAU * u[2 * k + 1]).cos()
        })
        .collect()
}

fn mill(recovery: f64, net_price: f64) -> Result<DestinationRule> {
    DestinationRule::new(
        "mill".into(),
        DestinationKind::Mill,
        Some("cu".into()),
        recovery,
        net_price,
        12.0,
        2.0,
    )
}

fn waste() -> Result<DestinationRule> {
    DestinationRule::new(
        "waste".into(),
        DestinationKind::Waste,
        None,
        0.0,
        0.0,
        0.0,
        2.0,
    )
}

fn limit(name: &str, target: &str, upper: f64, periods: usize) -> Result<CapacityLimit> {
    CapacityLimit::new(name.into(), target.into(), vec![Some(upper); periods], None)
}

/// A seeded open pit of 10 m blocks (2,700 t) in an `nx x ny x nz` grid, x fastest and z
/// rising with the bench index, with the 3 x 3 one-bench cone precedence of
/// `minescheduling.datasets.cone_arcs` and a lognormal copper grade that is richest at
/// depth under the centre (the 3D version of `datasets.synthetic_section`).
pub struct PitModel {
    pub count: [usize; 3],
    pub blocks: BlockInput,
    /// `(block, predecessor)`: the block needs the predecessor mined first.
    pub arcs: Vec<(u32, u32)>,
    pub horizon: Horizon,
    pub dests: Vec<DestinationRule>,
    /// Mining, milling, and contained-copper limits per period.
    pub caps: Vec<CapacityLimit>,
}

pub const BLOCK_TONNES: f64 = 2700.0;

pub fn pit_model(nx: usize, ny: usize, nz: usize, periods: usize) -> Result<PitModel> {
    let n = nx * ny * nz;
    let noise = normals(20261214, n);
    let sigma: f64 = 0.6;
    let (cx, cy) = (0.5 * (nx as f64 - 1.0), 0.5 * (ny as f64 - 1.0));
    let (sx, sy) = ((nx as f64 / 3.0).max(1.0), (ny as f64 / 3.0).max(1.0));
    let mut coords = Vec::with_capacity(n);
    let mut cu = Vec::with_capacity(n);
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let i = ix + nx * (iy + ny * iz);
                let (dx, dy) = ((ix as f64 - cx) / sx, (iy as f64 - cy) / sy);
                let core = (-(dx * dx + dy * dy)).exp() * (1.0 - iz as f64 / nz as f64);
                let lognormal = (sigma * noise[i] - 0.5 * sigma * sigma).exp();
                cu.push(0.6 * (0.2 + 1.6 * core) * lognormal);
                coords.push([
                    10.0 * ix as f64 + 5.0,
                    10.0 * iy as f64 + 5.0,
                    10.0 * iz as f64 + 5.0,
                ]);
            }
        }
    }
    let mut arcs = Vec::with_capacity(9 * n);
    for iz in 0..nz.saturating_sub(1) {
        for iy in 0..ny {
            for ix in 0..nx {
                let i = ix + nx * (iy + ny * iz);
                for jy in iy.saturating_sub(1)..(iy + 2).min(ny) {
                    for jx in ix.saturating_sub(1)..(ix + 2).min(nx) {
                        arcs.push((i as u32, (jx + nx * (jy + ny * (iz + 1))) as u32));
                    }
                }
            }
        }
    }
    let total = n as f64 * BLOCK_TONNES;
    let caps = vec![
        limit("mining", "total_tonnes", 0.08 * total, periods)?,
        limit("milling", "destination_tonnes:mill", 0.03 * total, periods)?,
        limit("copper", "metal:cu", 0.025 * total, periods)?,
    ];
    Ok(PitModel {
        count: [nx, ny, nz],
        blocks: BlockInput {
            coords,
            tonnes: vec![BLOCK_TONNES; n],
            attributes: BTreeMap::from([("cu".to_string(), cu)]),
        },
        arcs,
        horizon: Horizon::new(vec![1.0; periods], 0.10, None, None)?,
        dests: vec![mill(0.88, 40.0)?, waste()?],
        caps,
    })
}

fn pit_dataset(m: &PitModel) -> String {
    let [nx, ny, nz] = m.count;
    format!(
        "{nx} x {ny} x {nz} blocks ({}), {} arcs, {} periods, {} capacities",
        nx * ny * nz,
        m.arcs.len(),
        m.horizon.num_periods(),
        m.caps.len()
    )
}

/// The PCPSP the DBS engine solves, built from the same inputs.
pub fn pit_problem(m: &PitModel) -> Result<Problem> {
    let n = m.blocks.tonnes.len();
    let econ = evaluate_blocks(&m.dests, &m.blocks.tonnes, &m.blocks.attributes)?;
    let rows = capacity_rows(
        &m.caps,
        &m.dests,
        &econ,
        &m.blocks.tonnes,
        &m.blocks.attributes,
        m.horizon.num_periods(),
    )?;
    // Benches count down from the top; block centres sit at 10 iz + 5.
    let nz = m.count[2] as i64;
    let bench = m
        .blocks
        .coords
        .iter()
        .map(|c| nz - 1 - (c[2] / 10.0) as i64)
        .collect();
    Problem::new(
        PrecedenceGraph::from_arcs(n as u32, m.arcs.clone())?,
        econ.value,
        m.horizon.economic_df.clone(),
        rows,
        vec![0; n],
        bench,
    )
}

/// The LP relaxation alone: the ultimate pit, the time-expanded graph, and the
/// Bienstock-Zuckerberg loop.
pub fn openpit_bz_lp(m: &PitModel) -> Result<Workload> {
    let p = pit_problem(m)?;
    let solve = |p: &Problem| -> Result<_> {
        let p = p.clone().restrict_to_ultimate_pit()?;
        let te = TimeExpandedGraph::build(&p)?;
        solve_bz(&p, &te, &BzSettings::default())
    };
    let bz = solve(&p)?;
    let tol = 1e-6 * bz.lp_upper_bound.abs().max(1.0);
    if !(bz.lp_upper_bound.is_finite() && bz.master_lower_bound <= bz.lp_upper_bound + tol) {
        return fail(format!(
            "BZ bounds LB {} above UB {}",
            bz.master_lower_bound, bz.lp_upper_bound
        ));
    }
    if bz.y_lp.iter().any(|y| !(-1e-9..=1.0 + 1e-9).contains(y)) {
        return fail("BZ fractions leave [0, 1]".into());
    }
    Ok(Workload {
        name: "openpit_bz_lp",
        dataset: pit_dataset(m),
        summary: format!(
            "UB {:.6e}, LB {:.6e}, {} iterations, {} cells",
            bz.lp_upper_bound, bz.master_lower_bound, bz.iterations, bz.cells
        ),
        run: Box::new(move || solve(&p).unwrap().iterations),
    })
}

/// The whole direct block schedule: BZ, TopoSort rounding, single-unit moves, and
/// 2-period window repair (the exact MIP is switched off).
pub fn openpit_dbs(m: PitModel) -> Result<Workload> {
    let p = pit_problem(&m)?;
    let settings = DbsSettings {
        engine: minescheduling_core::UnitSettings {
            exact_threshold: 0,
            ..Default::default()
        },
        sinking_rate_benches_per_period: None,
    };
    let solve = move |m: &PitModel| {
        schedule_openpit_dbs(
            m.blocks.clone(),
            m.arcs.clone(),
            &m.horizon,
            &m.dests,
            &m.caps,
            &settings,
        )
    };
    let s = solve(&m)?;
    let residual = s.verify_balance()?;
    if !p.precedence_feasible(&s.period) {
        return fail("the schedule breaks precedence".into());
    }
    if p.violation(&p.usage(&s.period)) > 0.0 {
        return fail("the schedule breaks a capacity".into());
    }
    if s.npv > s.lp_upper_bound + 1e-7 * s.lp_upper_bound.abs().max(1.0) {
        return fail(format!(
            "NPV {} above the LP bound {}",
            s.npv, s.lp_upper_bound
        ));
    }
    let mined = s.period.iter().filter(|&&t| t >= 0).count();
    Ok(Workload {
        name: "openpit_dbs_window_repair",
        dataset: pit_dataset(&m),
        summary: format!(
            "{mined} blocks mined, NPV {:.6e}, gap {:.2} %, method {}, balance residual {residual:.1e}",
            s.npv,
            100.0 * s.gap_rel,
            s.method
        ),
        run: Box::new(move || {
            solve(&m)
                .unwrap()
                .period
                .iter()
                .filter(|&&t| t >= 0)
                .count()
        }),
    })
}

/// Ore and low-grade stockpile routing with a mill head-grade floor on a fixed
/// bench-by-bench extraction sequence: bench `t` from the top is mined in period `t`.
pub fn stockpile_blending(m: PitModel) -> Result<Workload> {
    let [nx, ny, nz] = m.count;
    let tt = m.horizon.num_periods();
    if nz < tt {
        return fail(format!("{nz} benches cannot fill {tt} periods"));
    }
    let n = nx * ny * nz;
    let per_bench = nx * ny;
    let period: Vec<i32> = (0..n)
        .map(|i| {
            let from_top = nz - 1 - i / per_bench;
            if from_top < tt { from_top as i32 } else { -1 }
        })
        .collect();
    let bench_tonnes = per_bench as f64 * BLOCK_TONNES;
    let caps = vec![
        limit("mining", "total_tonnes", bench_tonnes, tt)?,
        limit(
            "milling",
            "destination_tonnes:mill",
            0.25 * bench_tonnes,
            tt,
        )?,
    ];
    let spec = StockpileSpec {
        name: "lg".into(),
        binning_attribute: "cu".into(),
        num_bins: 4,
        bin_edges: None,
        edge_method: EdgeMethod::Dp,
        min_grade: Some(0.25),
        max_grade: None,
        max_capacity_tonnes: None,
        holding_cost_per_t: 0.1,
        reclaim_destinations: vec!["mill".into()],
        reclaim_cost_per_t: 1.0,
    };
    let blend = BlendingConstraint {
        destination: "mill".into(),
        attribute: "cu".into(),
        min_grade: vec![Some(0.5); tt],
        max_grade: vec![None; tt],
        soft_penalty_per_unit: Some(1.0e3),
    };
    let settings = StockpileSettings {
        period: Some(period),
        alpha_points: (1..10).map(|k| k as f64 / 10.0).collect(),
        run_mixing_pass: false,
        slp: SlpSettings::default(),
        engine: Default::default(),
        restricted_milp: None,
        milp_node_limit: None,
    };
    let solve = move |m: &PitModel| {
        schedule_openpit_stockpiles_blending(
            m.blocks.clone(),
            m.arcs.clone(),
            &m.horizon,
            &m.dests,
            std::slice::from_ref(&spec),
            &caps,
            std::slice::from_ref(&blend),
            &settings,
        )
    };
    let s = solve(&m)?;
    let residual = s.verify_balance()?;
    let reclaimed: f64 = s.bin_reclaim_tonnes.iter().sum();
    let mined = s.period.iter().filter(|&&t| t >= 0).count();
    Ok(Workload {
        name: "stockpile_blending",
        dataset: format!(
            "{nx} x {ny} x {nz} blocks ({n}), {mined} mined bench by bench over {tt} periods, 1 stockpile of 4 bins, mill head-grade floor"
        ),
        summary: format!(
            "v_bin {:.6e}, {reclaimed:.4e} t reclaimed, method {}, balance residual {residual:.1e}",
            s.v_bin, s.method
        ),
        run: Box::new(move || solve(&m).unwrap().period.len()),
    })
}

/// `levels` levels 50 m apart with `per_level` stopes in a row along strike, deepest level
/// first (overhand), with seeded gold grades; neighbours share a face and stopes stack
/// vertically.
struct Mine {
    level: Vec<i32>,
    tonnes: Vec<f64>,
    au: Vec<f64>,
    faces: Vec<(u32, u32)>,
    vertical: Vec<(u32, u32)>,
}

fn mine(levels: usize, per_level: usize) -> Mine {
    let m = levels * per_level;
    let u = uniforms(2026, 2 * m);
    let level = (0..m).map(|k| -50 * (k / per_level) as i32 - 100).collect();
    let tonnes = (0..m).map(|k| 20000.0 + 20000.0 * u[2 * k]).collect();
    let au = (0..m).map(|k| 1.0 + 6.0 * u[2 * k + 1]).collect();
    let mut faces = Vec::new();
    let mut vertical = Vec::new();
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
    Mine {
        level,
        tonnes,
        au,
        faces,
        vertical,
    }
}

/// An activity network of `levels` levels mined top down (underhand): one decline segment
/// and one level access per level, three footwall drive headings of `heading` chained 30 m
/// segments, and two chained 15 m crosscuts from the footwall drive to each of the
/// `per_level` stopes, over `periods` monthly periods.
pub fn underground_activities(
    levels: usize,
    per_level: usize,
    heading: usize,
    periods: usize,
) -> Result<Workload> {
    let mn = mine(levels, per_level);
    let m = mn.level.len();
    let mut dev = DevelopmentInput::default();
    let mut arcs = Vec::new();
    let mut push = |kind: u8, level: i32, length: f64, pred: Option<u32>| {
        let s = dev.segment_id.len() as u32;
        dev.segment_id.push(s);
        dev.kind.push(kind);
        dev.level.push(level);
        dev.length_m.push(length);
        dev.cost_per_m.push(if kind == 0 { 5000.0 } else { 4000.0 });
        if let Some(p) = pred {
            arcs.push((s, p));
        }
        s
    };
    let mut dev_to_stope = Vec::new();
    let mut decline = None;
    for l in 0..levels {
        let z = mn.level[l * per_level];
        let d = push(0, z, 50.0, decline);
        decline = Some(d);
        let access = push(1, z, 50.0, Some(d));
        let footwall: Vec<Vec<u32>> = (0..3)
            .map(|_| {
                let mut prev = access;
                (0..heading)
                    .map(|_| {
                        prev = push(2, z, 30.0, Some(prev));
                        prev
                    })
                    .collect()
            })
            .collect();
        for j in 0..per_level {
            let along = (j / 3) * heading / per_level.div_ceil(3);
            let first = push(2, z, 15.0, Some(footwall[j % 3][along]));
            let second = push(2, z, 15.0, Some(first));
            dev_to_stope.push(((l * per_level + j) as u32, second));
        }
    }
    dev.arcs = arcs;
    let stopes = StopeInput {
        stope_id: (0..m as u32).collect(),
        level: mn.level.clone(),
        tonnes: mn.tonnes.clone(),
        net_value: (0..m)
            .map(|k| mn.tonnes[k] * (mn.au[k] * 0.92 * 45.0 - 70.0))
            .collect(),
        backfill_m3: mn.tonnes.iter().map(|t| t / 2.8).collect(),
        backfill_cost: mn.tonnes.iter().map(|t| 12.0 * t / 2.8).collect(),
        cure_lag_periods: vec![1; m],
    };
    let seq = SequenceInput {
        dev_to_stope,
        shared_faces: mn.faces,
        vertical: mn.vertical,
        primary: None,
        progression: vec![LevelProgression::Underhand],
    };
    let network = ActivityNetwork::build(&dev, &stopes, &seq)?;
    let attributes = StopeAttributes::from([("au".to_string(), mn.au.clone())]);
    let horizon = Horizon::new(vec![1.0 / 12.0; periods], 0.10, None, None)?;
    let rates = [
        RateEntry::new(
            "kind == 'decline' or kind == 'access' or kind == 'drive'",
            None,
            Some(150.0),
        )?,
        RateEntry::new("kind == 'stope'", None, Some(25000.0))?,
        RateEntry::new("kind == 'backfill'", None, Some(10000.0))?,
    ];
    let cap = UndergroundCapacity::new(
        vec![Some(1500.0); periods],
        vec![Some(400000.0); periods],
        vec![Some(150000.0); periods],
        Some(2),
    )?;
    let settings = ActivitySettings::default();
    let activities = network.len();
    let dataset = format!(
        "{levels} levels, {} development segments, {m} stopes, {activities} activities, {} arcs, {periods} monthly periods",
        network.num_dev,
        network.arcs.len()
    );
    let solve = move || {
        schedule_underground_activities(
            network.clone(),
            attributes.clone(),
            &horizon,
            &rates,
            &cap,
            &settings,
        )
    };
    let s = solve()?;
    let residual = s.verify()?;
    if s.npv > s.lp_upper_bound * (1.0 + 1e-7) + 1e-6 {
        return fail(format!(
            "NPV {} above the LP bound {}",
            s.npv, s.lp_upper_bound
        ));
    }
    let done = s.finish_period.iter().filter(|&&p| p >= 0).count();
    Ok(Workload {
        name: "underground_activities",
        dataset,
        summary: format!(
            "{done} activities finished, NPV {:.6e}, LP bound {:.6e}, method {}, residual {residual:.1e}",
            s.npv, s.lp_upper_bound, s.method
        ),
        run: Box::new(move || solve().unwrap().finish_period.len()),
    })
}

/// Strategic stope and level-opening periods for the stopes of `underground_activities`
/// over `periods` periods, with a mill limit.
pub fn underground_strategic(levels: usize, per_level: usize, periods: usize) -> Result<Workload> {
    let mn = mine(levels, per_level);
    let m = mn.level.len();
    let ids: Vec<i32> = (0..levels).map(|l| mn.level[l * per_level]).collect();
    let spec = LevelOpeningSpec::new(
        ids.clone(),
        vec![2.0e6; levels],
        vec![300.0; levels],
        ids.windows(2).map(|w| (w[1], w[0])).collect(),
        Some(2),
    )?;
    let stopes = StrategicStopes {
        stope_id: (0..m as u32).collect(),
        coords: (0..m)
            .map(|k| [30.0 * (k % per_level) as f64, 0.0, mn.level[k] as f64])
            .collect(),
        level: mn.level.clone(),
        tonnes: mn.tonnes.clone(),
        attributes: BTreeMap::from([("au".to_string(), mn.au.clone())]),
        mining_cost_per_t: vec![25.0; m],
        backfill_m3: mn.tonnes.iter().map(|t| t / 2.8).collect(),
        backfill_cost_per_m3: vec![12.0; m],
        drive_metres: vec![60.0; m],
        cure_lag_periods: vec![1; m],
    };
    let dests = [
        DestinationRule::new(
            "mill".into(),
            DestinationKind::Mill,
            Some("au".into()),
            0.92,
            45.0,
            22.0,
            0.0,
        )?,
        DestinationRule::new(
            "waste".into(),
            DestinationKind::Waste,
            None,
            0.0,
            0.0,
            0.0,
            2.0,
        )?,
    ];
    let mill_limit = [limit(
        "milling",
        "destination_tonnes:mill",
        400000.0,
        periods,
    )?];
    let cap = UndergroundCapacity::new(
        vec![Some(2000.0); periods],
        vec![Some(450000.0); periods],
        vec![Some(150000.0); periods],
        Some(2),
    )?;
    let horizon = Horizon::new(vec![1.0 / 12.0; periods], 0.10, None, None)?;
    let settings = StrategicSettings {
        shared_faces: mn.faces,
        vertical: mn.vertical,
        drive_cost_per_m: 3000.0,
        max_active_levels_per_period: Some(4),
        ..StrategicSettings::default()
    };
    let solve = move || {
        schedule_underground_strategic(
            &horizon,
            &spec,
            stopes.clone(),
            &dests,
            &[],
            &mill_limit,
            &[],
            &cap,
            &settings,
        )
    };
    let s = solve()?;
    s.verify()?;
    if s.npv > s.lp_upper_bound * (1.0 + 1e-7) + 1e-6 {
        return fail(format!(
            "NPV {} above the LP bound {}",
            s.npv, s.lp_upper_bound
        ));
    }
    let mined = s.stope_period.iter().filter(|&&p| p >= 0).count();
    Ok(Workload {
        name: "underground_strategic",
        dataset: format!("{levels} levels, {m} stopes, {periods} monthly periods"),
        summary: format!(
            "{mined} stopes mined, NPV {:.6e}, gap {:.2} %, method {}",
            s.npv,
            100.0 * s.gap_rel,
            s.method
        ),
        run: Box::new(move || solve().unwrap().stope_period.len()),
    })
}

/// A two-stage stochastic schedule of `m` with `scenarios` seeded lognormal copper
/// realizations around its grade, a soft mining limit, a soft mill feed floor, and a soft
/// mill head-grade band.
pub fn stochastic(m: PitModel, scenarios: usize) -> Result<Workload> {
    let n = m.blocks.tonnes.len();
    let tt = m.horizon.num_periods();
    let noise = normals(5050, n * scenarios);
    let base = &m.blocks.attributes["cu"];
    let sigma: f64 = 0.3;
    let cu: Vec<f64> = (0..n * scenarios)
        .map(|k| base[k / scenarios] * (sigma * noise[k] - 0.5 * sigma * sigma).exp())
        .collect();
    let total = n as f64 * BLOCK_TONNES;
    let rows = vec![
        TargetRow::new(
            "mining".into(),
            "total_tonnes".into(),
            None,
            Some(vec![Some(0.06 * total); tt]),
            None,
            Some(9.0),
            None,
            false,
        )?,
        TargetRow::new(
            "mill".into(),
            "ore_tonnes:mill".into(),
            Some(vec![Some(0.01 * total); tt]),
            None,
            Some(4.0),
            None,
            None,
            false,
        )?,
        TargetRow::new(
            "head".into(),
            "grade:mill:cu".into(),
            Some(vec![Some(0.5); tt]),
            Some(vec![Some(1.5); tt]),
            Some(2.0),
            Some(3.0),
            None,
            false,
        )?,
    ];
    let settings = StochasticSettings::default();
    let [nx, ny, nz] = m.count;
    let dataset = format!(
        "{nx} x {ny} x {nz} blocks ({n}), {} arcs, {scenarios} realizations, {tt} periods",
        m.arcs.len()
    );
    let solve = move || {
        let src = DenseRealizations::new(
            n,
            scenarios,
            &m.blocks.tonnes,
            vec![("cu".into(), &cu)],
            None,
        )?;
        schedule_stochastic(
            &src,
            None,
            &m.arcs,
            None,
            &m.horizon,
            &m.dests,
            &rows,
            &[],
            None,
            DestinationStage::Recourse,
            &BTreeMap::new(),
            None,
            &[],
            &settings,
        )
    };
    let s = solve()?;
    let residual = s.verify()?;
    let mined = s.period.iter().filter(|&&t| t >= 0).count();
    Ok(Workload {
        name: "stochastic",
        dataset,
        summary: format!(
            "{mined} blocks mined, objective {:.6e}, LP bound {:?}, method {}, residual {residual:.1e}",
            s.objective, s.lp_upper_bound, s.method
        ),
        run: Box::new(move || solve().unwrap().period.len()),
    })
}

/// `benches` benches of `per_bench` grade-control polygons, bench `b` mined in month
/// `b` over `weeks` weekly buckets, each polygon under the one above it, with shovel and
/// mill rates, strict reconciliation, and the LP (partial polygons) model.
pub fn shortterm(benches: usize, per_bench: usize, weeks: usize) -> Result<Workload> {
    if !weeks.is_multiple_of(benches) {
        return fail(format!("{weeks} weeks do not split into {benches} months"));
    }
    let n = benches * per_bench;
    let u = uniforms(612, 2 * n);
    let tonnes: Vec<f64> = (0..n).map(|i| 4000.0 + 2000.0 * u[2 * i]).collect();
    let cu: Vec<f64> = (0..n)
        .map(|i| (0.8 * u[2 * i + 1] + 0.4 * u[(2 * i + 3) % (2 * n)]).max(0.05))
        .collect();
    let arcs = (per_bench..n)
        .map(|i| (i as u32, (i - per_bench) as u32))
        .collect();
    let per_month = weeks / benches;
    let calendar = AvailabilityCalendar::new(
        (0..weeks).map(|b| format!("w{}", b + 1)).collect(),
        vec![168.0; weeks],
        (0..weeks).map(|b| (b / per_month) as u16).collect(),
        BTreeMap::from([
            ("shovel".to_string(), vec![0.85; weeks]),
            ("mill".to_string(), vec![0.92; weeks]),
        ]),
        0.10,
    )?;
    let targets = (0..benches)
        .map(|b| {
            ParentPeriodTarget::new(
                b,
                (0..n).map(|i| i / per_bench == b).collect(),
                BTreeMap::new(),
                BTreeMap::new(),
                true,
            )
        })
        .collect::<Result<_>>()?;
    let bench_tonnes = tonnes.iter().sum::<f64>() / benches as f64;
    let shovel_rate = 1.5 * bench_tonnes / (per_month as f64 * 168.0 * 0.85 * 3.0);
    let input = ShortTermInput {
        coords: (0..n)
            .map(|i| {
                let j = i % per_bench;
                [
                    25.0 * (j % 25) as f64,
                    25.0 * (j / 25) as f64,
                    -10.0 * (i / per_bench) as f64,
                ]
            })
            .collect(),
        tonnes,
        attributes: BTreeMap::from([("cu".to_string(), cu)]),
        arcs,
        arc_lags: vec![],
        calendar,
        destinations: vec![mill(0.88, 40.0)?, waste()?],
        limits: vec![
            EquipmentRateLimit::new("shovel".into(), "total_tonnes", shovel_rate, 3)?,
            EquipmentRateLimit::new(
                "mill".into(),
                "destination_tonnes:mill",
                0.4 * shovel_rate * 3.0,
                1,
            )?,
        ],
        blending: vec![],
        targets,
    };
    let settings = ShortTermSettings::default();
    let solve = move || schedule_shortterm(input.clone(), &settings);
    let s = solve()?;
    let residual = s.verify()?;
    let mined: f64 = s.mined_tonnes().iter().sum();
    let reserve: f64 = s.input.tonnes.iter().sum();
    if (mined - reserve).abs() > 1e-9 * reserve {
        return fail(format!(
            "{mined} t mined of {reserve} t under strict reconciliation"
        ));
    }
    Ok(Workload {
        name: "shortterm",
        dataset: format!(
            "{n} polygons on {benches} benches, {weeks} weekly buckets in {benches} months, LP"
        ),
        summary: format!(
            "objective {:.6e}, LP bound {:.6e}, method {}, residual {residual:.1e}",
            s.objective, s.lp_upper_bound, s.method
        ),
        run: Box::new(move || solve().unwrap().bucket.len()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn runs(w: Result<Workload>) {
        let w = w.unwrap();
        assert!((w.run)() > 0, "{}: {}", w.name, w.summary);
    }

    #[test]
    fn openpit_bz_runs() {
        runs(openpit_bz_lp(&pit_model(8, 8, 5, 4).unwrap()));
    }

    #[test]
    fn openpit_dbs_runs() {
        runs(openpit_dbs(pit_model(4, 4, 3, 3).unwrap()));
    }

    #[test]
    fn stockpile_runs() {
        runs(stockpile_blending(pit_model(6, 6, 4, 3).unwrap()));
    }

    #[test]
    fn stochastic_runs() {
        // Above the 2,000 unit-period threshold of the extensive-form MIP.
        runs(stochastic(pit_model(12, 12, 5, 3).unwrap(), 5));
    }

    #[test]
    fn underground_and_shortterm_workloads_build_check_and_run() {
        runs(underground_activities(2, 3, 1, 6));
        runs(underground_strategic(2, 3, 6));
        runs(shortterm(2, 30, 4));
    }

    #[test]
    fn models_repeat_bit_for_bit() {
        let (a, b) = (
            pit_model(6, 5, 4, 3).unwrap(),
            pit_model(6, 5, 4, 3).unwrap(),
        );
        assert_eq!(a.blocks, b.blocks);
        assert_eq!(a.arcs, b.arcs);
        // 16 x-neighbour counts times 13 y-neighbour counts on each of the 3 lower benches.
        assert_eq!(a.arcs.len(), 16 * 13 * 3);
    }
}
