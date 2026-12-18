//! The chain behind `mise run bench:reblock`: a synthetic model of 2 m SMUs goes through
//! slope precedence and the ultimate pit, the SMUs of the pit are reblocked into
//! 10 x 10 x 10 m units, and the units are scheduled twice: on the deterministic grades, and
//! against seeded realizations that cover only the SMUs around the ore.
//!
//! The model is the one of `mineplanning`'s `bench:large`: a thin dipping copper lens,
//! seven slope domains at 57 and 35 degrees, and air above an uneven surface. Slope
//! precedence comes from `mineplanning-pit` on both lattices, with the same slope table.

use std::collections::BTreeMap;

use mineplanning_core::{AzimuthInterp, BlockGrid, SlopeSectorRow, SlopeSectorTable};
use mineplanning_pit::{PrecedenceBuild, build_slope_precedence};
use mineplanning_solver::{SelectionRule, solve_max_closure};
use minescheduling_core::{Horizon, Result, UnitSettings};
use minescheduling_openpit::{
    DbsSettings, ReblockedUnits, SmuInput, reblock_smus, schedule_reblocked_units,
};
use minescheduling_stochastic::{
    RealizationAggregator, SmuChunkView, StochasticSettings, TargetRow,
    schedule_reblocked_stochastic,
};

use crate::{fail, limit, mill, waste};

const SMU: f64 = 2.0;
const DENSITY: f64 = 2.7;
/// SMUs per realization chunk.
const CHUNK: usize = 1 << 16;

/// Size of one run. `count` is the SMU lattice.
#[derive(Clone, Copy, Debug)]
pub struct ReblockCase {
    pub count: [u32; 3],
    pub factor: [usize; 3],
    pub periods: usize,
    pub scenarios: usize,
}

/// Checked figures of one run.
#[derive(Clone, Debug)]
pub struct ReblockRun {
    pub pit_smus: usize,
    pub units: usize,
    pub cut_units: usize,
    pub unit_arcs: usize,
    pub realized_smus: usize,
    pub reblock_residual: f64,
    pub realization_residual: f64,
    pub deterministic_gap: f64,
    pub stochastic_gap: f64,
}

/// Depth below the surface, depth of the lens, and slope domain of a cell, in SMU cells.
fn geology(count: [u32; 3], ix: u32, iy: u32, iz: u32) -> (f64, f64, i32) {
    let [nx, ny, nz] = count.map(f64::from);
    let (x, y) = (f64::from(ix) / nx, f64::from(iy) / ny);
    let surface = nz - 4.0 - 3.0 * (9.0 * x).sin() * (7.0 * y).cos();
    let depth = surface - f64::from(iz);
    let lens = 5.0 + 1.1 * nz * (x - 0.1);
    // Weathered rock on top, fresh rock below, each cut into bands.
    let domain = if depth < 15.0 {
        5 + (3.0 * x) as i32
    } else {
        1 + (4.0 * (0.5 * x + 0.5 * y)) as i32
    };
    (depth, lens, domain)
}

/// Copper in percent of a cell whose depth is `offset` cells from the middle of the lens.
fn lens_grade(count: [u32; 3], ix: u32, iy: u32, offset: f64) -> f64 {
    let (x, y) = (
        f64::from(ix) / f64::from(count[0]),
        f64::from(iy) / f64::from(count[1]),
    );
    if (0.1..0.9).contains(&x) && (y - 0.5).abs() < 0.2 && offset.abs() < 1.0 {
        2.0 + (23.0 * x).sin() * (19.0 * y).cos()
    } else {
        0.0
    }
}

/// A uniform draw in [0, 1) from a counter (SplitMix64).
fn uniform(k: u64) -> f64 {
    let mut z = k.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

/// Copper of a cell in scenario `sc`: the contact of the lens moves up or down by up to 1.5
/// cells along smooth waves, and the grade takes a regional factor and lognormal noise.
fn realized_grade(count: [u32; 3], cell: u64, ix: u32, iy: u32, offset: f64, sc: usize) -> f64 {
    let (x, y) = (
        f64::from(ix) / f64::from(count[0]),
        f64::from(iy) / f64::from(count[1]),
    );
    let tau = std::f64::consts::TAU;
    let (phase_x, phase_y) = (uniform(7 * sc as u64 + 1), uniform(7 * sc as u64 + 2));
    let shift = 1.5 * (tau * (3.0 * x + phase_x)).sin() * (tau * (2.0 * y + phase_y)).cos();
    let base = lens_grade(count, ix, iy, offset - shift);
    if base == 0.0 {
        return 0.0;
    }
    let k = cell.wrapping_mul(131).wrapping_add(sc as u64);
    let (u, v) = (
        uniform(2 * k + 1_000_000_007),
        uniform(2 * k + 1_000_000_008),
    );
    let normal = (-2.0 * (1.0 - u).ln()).sqrt() * (tau * v).cos();
    let regional = 0.85 + 0.3 * uniform(7 * sc as u64 + 3);
    base * regional * (0.35 * normal - 0.06).exp()
}

fn slope_row(domain: i32, face: f64, beta: f64) -> SlopeSectorRow {
    let cot = |deg: f64| 1.0 / deg.to_radians().tan();
    SlopeSectorRow {
        domain,
        azimuth_deg: 0.0,
        face_angle_deg: face,
        bench_height_m: 10.0,
        berm_width_m: 10.0 * (cot(beta) - cot(face)),
        min_berm_width_m: 3.0,
        inter_ramp_deg: None,
        ramp_allowance_deg: None,
    }
}

fn build(max_bench_span: u32) -> PrecedenceBuild {
    PrecedenceBuild {
        max_bench_span,
        use_ramp_allowance: false,
        reduce: true,
        memory_budget_bytes: None,
    }
}

/// The SMUs of the ultimate pit of the deterministic model.
fn pit_smus(case: &ReblockCase, slopes: &SlopeSectorTable) -> Result<(SmuInput, usize)> {
    let count = case.count;
    let grid = BlockGrid::regular([0.0; 3], [SMU; 3], count, [0.0; 3], None, Some("m".into()))?;
    let n = grid.n_blocks();
    let tonnes = DENSITY * SMU * SMU * SMU;
    let (mill, waste) = (mill(0.88, 80.0)?, waste()?);
    let (mut density, mut domain, mut cu, mut value) =
        (vec![0.0; n], vec![0; n], vec![0.0; n], vec![0.0; n]);
    for node in 0..n {
        let (ix, iy, iz) = grid.ijk_of_node(node);
        let (depth, lens, code) = geology(count, ix, iy, iz);
        domain[node] = code;
        if depth > 0.0 {
            density[node] = DENSITY;
            cu[node] = lens_grade(count, ix, iy, depth - lens);
            value[node] = mill.value(tonnes, cu[node]).max(waste.value(tonnes, 0.0));
        }
    }
    let seeds: Vec<bool> = value.iter().map(|&v| v > 0.0).collect();
    let graph = build_slope_precedence(
        &grid,
        &domain,
        Some(&density),
        slopes,
        Some(&seeds),
        &build(8),
    )?;
    let arcs = graph.n_arcs();
    let (mask, _, _) = solve_max_closure(&graph, &value, SelectionRule::Race)?;
    if !graph.is_closed(&mask) {
        return fail("the ultimate pit is not closed under precedence".into());
    }
    let inside: Vec<usize> = (0..n).filter(|&i| mask[i] && density[i] > 0.0).collect();
    if inside.is_empty() {
        return fail("the ultimate pit is empty".into());
    }
    let smus = SmuInput {
        origin: [0.0; 3],
        size: [SMU; 3],
        count: count.map(|c| c as usize),
        cell: inside.iter().map(|&i| i as u64).collect(),
        tonnes: vec![tonnes; inside.len()],
        attributes: BTreeMap::from([("cu".to_string(), inside.iter().map(|&i| cu[i]).collect())]),
        values: None,
    };
    Ok((smus, arcs))
}

/// Slope arcs between the cells of the unit lattice that hold a unit; the other cells are air.
fn unit_lattice_arcs(
    case: &ReblockCase,
    units: &ReblockedUnits,
    slopes: &SlopeSectorTable,
) -> Result<Vec<(u64, u64)>> {
    let count = units.unit_count.map(|c| c as u32);
    let grid = BlockGrid::regular(
        [0.0; 3],
        units.unit_size(),
        count,
        [0.0; 3],
        None,
        Some("m".into()),
    )?;
    let n = grid.n_blocks();
    let mut density = vec![0.0; n];
    for &cell in &units.unit_cell {
        density[cell as usize] = DENSITY;
    }
    // The domain of a unit is the one at its middle SMU.
    let domain: Vec<i32> = (0..n)
        .map(|node| {
            let (ix, iy, iz) = grid.ijk_of_node(node);
            let mid = |u: u32, a: usize| {
                (u * case.factor[a] as u32 + case.factor[a] as u32 / 2).min(case.count[a] - 1)
            };
            geology(case.count, mid(ix, 0), mid(iy, 1), mid(iz, 2)).2
        })
        .collect();
    let graph = build_slope_precedence(&grid, &domain, Some(&density), slopes, None, &build(3))?;
    let mut arcs = Vec::with_capacity(graph.n_arcs());
    for node in 0..n as u32 {
        arcs.extend(
            graph
                .predecessors(node)
                .iter()
                .map(|&p| (u64::from(node), u64::from(p))),
        );
    }
    Ok(arcs)
}

fn check_precedence(arcs: &[(u32, u32)], period: &[i32]) -> Result<()> {
    for &(i, j) in arcs {
        let (pi, pj) = (period[i as usize], period[j as usize]);
        if pi >= 0 && !(0..=pi).contains(&pj) {
            return fail(format!(
                "unit {i} is mined in period {pi} before unit {j} (period {pj})"
            ));
        }
    }
    Ok(())
}

/// Runs the chain once and checks every step. `stage` is called at the end of each step with
/// its name and what it produced, so a caller can time the steps and read the memory.
pub fn reblock_chain(
    case: &ReblockCase,
    stage: &mut dyn FnMut(&str, String),
) -> Result<ReblockRun> {
    let slopes = SlopeSectorTable::new(
        (1..=7)
            .map(|d| {
                if d < 5 {
                    slope_row(d, 75.0, 57.0)
                } else {
                    slope_row(d, 60.0, 35.0)
                }
            })
            .collect(),
        AzimuthInterp::Cosine,
    )?;
    let dests = vec![mill(0.88, 80.0)?, waste()?];
    let (smus, smu_arcs) = pit_smus(case, &slopes)?;
    let n = smus.cell.len();
    let cells: u64 = case.count.iter().map(|&c| u64::from(c)).product();
    stage(
        "ultimate pit on the SMUs",
        format!("{cells} cells, {smu_arcs} arcs, {n} SMUs in the pit"),
    );

    let units = reblock_smus(smus, case.factor, &dests)?;
    let reblock_residual = units.verify_balance()?;
    let nu = units.num_units();
    let full = case.factor.iter().product::<usize>();
    let mut members = vec![0usize; nu];
    for &u in &units.smu_unit {
        members[u as usize] += 1;
    }
    let cut_units = members.iter().filter(|&&m| m < full).count();
    let total: f64 = units.tonnes.iter().sum();
    let ore: f64 = units.destination_tonnes.iter().step_by(2).sum();
    stage(
        "reblock",
        format!(
            "{nu} units, {cut_units} of them cut, {:.1} Mt with {:.2} Mt to the mill, balance residual {reblock_residual:.1e}",
            total / 1e6,
            ore / 1e6
        ),
    );

    let lattice = unit_lattice_arcs(case, &units, &slopes)?;
    let arcs = units.unit_arcs(&lattice)?;
    stage("unit slope precedence", format!("{} arcs", arcs.len()));

    let tt = case.periods;
    let horizon = Horizon::new(vec![1.0; tt], 0.10, None, None)?;
    let (mining, milling) = (total / (0.8 * tt as f64), ore / (0.8 * tt as f64));
    let caps = vec![
        limit("mining", "total_tonnes", mining, tt)?,
        limit("milling", "destination_tonnes:mill", milling, tt)?,
    ];
    let settings = DbsSettings {
        engine: UnitSettings::default(),
        sinking_rate_benches_per_period: None,
    };
    let det = schedule_reblocked_units(&units, &lattice, &horizon, &caps, &settings)?;
    det.verify_balance()?;
    let mut unit_period = vec![-1; nu];
    for (i, &u) in units.smu_unit.iter().enumerate() {
        unit_period[u as usize] = det.period[i];
    }
    if (0..n).any(|i| det.period[i] != unit_period[units.smu_unit[i] as usize]) {
        return fail("two SMUs of one unit have different periods".into());
    }
    check_precedence(&arcs, &unit_period)?;
    let summary = det.summary();
    for t in 0..tt {
        let (mined, milled) = (summary.mined_tonnes[t], summary.destination_tonnes[t * 2]);
        if mined > mining * (1.0 + 1e-9) || milled > milling * (1.0 + 1e-9) {
            return fail(format!(
                "period {t} mines {mined} t and mills {milled} t, above a limit"
            ));
        }
    }
    if det.npv > det.lp_upper_bound + 1e-7 * det.lp_upper_bound.abs().max(1.0) {
        return fail(format!(
            "NPV {} above the LP bound {}",
            det.npv, det.lp_upper_bound
        ));
    }
    let mined = unit_period.iter().filter(|&&p| p >= 0).count();
    stage(
        "deterministic schedule",
        format!(
            "{mined} units mined over {tt} periods, NPV {:.6e}, gap {:.2} %, method {}",
            det.npv,
            100.0 * det.gap_rel,
            det.method
        ),
    );
    let deterministic_gap = det.gap_rel;
    drop(det);

    // Realizations for the pit SMUs within 2.5 cells of the lens, streamed chunk by chunk.
    let s = case.scenarios;
    let mut agg = RealizationAggregator::new(&units, &["cu".to_string()], s, None)?;
    let (mut smu, mut cu) = (Vec::with_capacity(CHUNK), Vec::with_capacity(CHUNK * s));
    let (nx, ny) = (u64::from(case.count[0]), u64::from(case.count[1]));
    for (i, &cell) in units.smus.cell.iter().enumerate() {
        let (ix, iy, iz) = (
            (cell % nx) as u32,
            ((cell / nx) % ny) as u32,
            (cell / (nx * ny)) as u32,
        );
        let (depth, lens, _) = geology(case.count, ix, iy, iz);
        if (depth - lens).abs() < 2.5 {
            smu.push(i as u64);
            cu.extend((0..s).map(|sc| realized_grade(case.count, cell, ix, iy, depth - lens, sc)));
        }
        if smu.len() == CHUNK || (i + 1 == n && !smu.is_empty()) {
            agg.add(SmuChunkView {
                smu: &smu,
                attributes: &[&cu],
                values: None,
            })?;
            smu.clear();
            cu.clear();
        }
    }
    let reals = agg.finish()?;
    let realization_residual = reals.verify_balance()?;
    let ore_by_scenario: Vec<f64> = (0..s).map(|sc| reals.smu_tonnes[sc * 2] / 1e6).collect();
    let (lo, hi) = ore_by_scenario
        .iter()
        .fold((f64::INFINITY, 0.0f64), |(lo, hi), &o| {
            (lo.min(o), hi.max(o))
        });
    stage(
        "realizations into units",
        format!(
            "{} SMUs with {s} realizations, {lo:.2} to {hi:.2} Mt to the mill by scenario, balance residual {realization_residual:.1e}",
            reals.realized_smus
        ),
    );

    let row = |name: &str, kind: &str, lower: Option<f64>, upper: f64| {
        TargetRow::new(
            name.into(),
            kind.into(),
            lower.map(|l| vec![Some(l); tt]),
            Some(vec![Some(upper); tt]),
            None,
            None,
            None,
            false,
        )
    };
    let rows = vec![
        row("mining", "total_tonnes", None, mining)?,
        row("milling", "ore_tonnes:mill", Some(0.5 * milling), milling)?,
    ];
    let sto = schedule_reblocked_stochastic(
        &units,
        &reals,
        &lattice,
        None,
        &horizon,
        &rows,
        None,
        &StochasticSettings::default(),
    )?;
    sto.verify()?;
    check_precedence(&arcs, &sto.period)?;
    let mined = sto.period.iter().filter(|&&p| p >= 0).count();
    let stochastic_gap = sto.gap_rel();
    stage(
        "stochastic schedule",
        format!(
            "{mined} units mined over {tt} periods, objective {:.6e}, gap {:.2} %, method {}",
            sto.objective,
            100.0 * stochastic_gap,
            sto.method
        ),
    );
    Ok(ReblockRun {
        pit_smus: n,
        units: nu,
        cut_units,
        unit_arcs: arcs.len(),
        realized_smus: reals.realized_smus,
        reblock_residual,
        realization_residual,
        deterministic_gap,
        stochastic_gap,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_chain_runs_and_checks() {
        let case = ReblockCase {
            count: [80, 50, 30],
            factor: [5, 5, 5],
            periods: 4,
            scenarios: 6,
        };
        let mut stages = Vec::new();
        let run = reblock_chain(&case, &mut |name, _| stages.push(name.to_string())).unwrap();
        assert_eq!(stages.len(), 6);
        assert!(run.units > 0 && run.cut_units > 0 && run.realized_smus > 0);
        assert!(run.realized_smus < run.pit_smus);
        assert!(run.reblock_residual <= 1e-9 && run.realization_residual <= 1e-9);
    }
}
