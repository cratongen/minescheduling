//! Designed-phase and nested-shell benchmarks: the DBS LP bound on each designed block set
//! and the phase-bench schedule of each designed phase set, under the horizon, destinations,
//! capacities, sinking rate, memory budget, and seed of a block schedule.

use minescheduling_core::bz::{TimeExpandedGraph, solve_bz};
use minescheduling_core::error::invalid;
use minescheduling_core::memory::ensure_budget;
use minescheduling_core::schedule::estimate_bytes;
use minescheduling_core::{Problem, Result, UnitSettings, impl_json};
use serde::{Deserialize, Serialize};

use crate::dbs::{
    BlockInput, DbsSettings, OpenPitSchedule, earliest_from_bench, extraction_rows, feasible_only,
    inherited_settings, prepare, schedule_openpit_dbs,
};
use crate::panels::schedule_phase_benches;

/// One phase path on its designed block set `B_D`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DesignedPath {
    /// Blocks of `B_D` in ascending order: in a phase, with a positive design fraction.
    pub blocks: Vec<u32>,
    /// `sum_b f_b m_b` over `B_D`.
    pub tonnes: f64,
    /// BZ LP bound of the block schedule on `B_D`, `None` when that schedule is infeasible.
    pub v_lp_design: Option<f64>,
    /// Phase-bench schedule of `B_D`, its blocks in the order of `blocks`; `None` when
    /// the panel problem is infeasible.
    pub schedule: Option<OpenPitSchedule>,
}

impl DesignedPath {
    pub fn npv(&self) -> Option<f64> {
        self.schedule.as_ref().map(|s| s.npv)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhaseBenchmark {
    /// LP bound of the block schedule on the original block set.
    pub v_lp: f64,
    pub schedule_driven: DesignedPath,
    pub nested_shell: DesignedPath,
    pub bench_lag: usize,
}

impl PhaseBenchmark {
    /// `v_lp_design - v_lp`; either sign.
    pub fn design_effect(&self) -> Option<f64> {
        self.schedule_driven.v_lp_design.map(|v| v - self.v_lp)
    }

    fn check_json(&self) -> Result<()> {
        for path in [&self.schedule_driven, &self.nested_shell] {
            if let Some(s) = &path.schedule {
                if s.num_blocks() != path.blocks.len() {
                    return Err(invalid(
                        "phase benchmark from_json: schedule and block list disagree",
                    ));
                }
                s.verify_balance()?;
            }
        }
        Ok(())
    }
}

impl_json!(
    PhaseBenchmark,
    "phase benchmark",
    PhaseBenchmark::check_json
);

struct PreparedPath {
    blocks: Vec<u32>,
    tonnes: f64,
    input: BlockInput,
    sub_arcs: Vec<(u32, u32)>,
    sub_phase: Vec<i32>,
}

fn prepare_path(
    sched: &OpenPitSchedule,
    arcs: &[(u32, u32)],
    phase: &[i32],
    fraction: &[f64],
    what: &str,
) -> Result<PreparedPath> {
    let n = sched.num_blocks();
    if phase.len() != n || fraction.len() != n {
        return Err(invalid(format!(
            "{what} has {} phase ids and {} fractions; the schedule has {n} blocks",
            phase.len(),
            fraction.len()
        )));
    }
    if let Some(i) = phase.iter().position(|&p| p < -1) {
        return Err(invalid(format!(
            "{what} phase id [{i}] = {} is below -1",
            phase[i]
        )));
    }
    if let Some(i) = fraction
        .iter()
        .position(|f| !(f.is_finite() && (0.0..=1.0).contains(f)))
    {
        return Err(invalid(format!(
            "{what} fraction [{i}] = {} is outside [0, 1]",
            fraction[i]
        )));
    }
    let blocks: Vec<u32> = (0..n)
        .filter(|&i| phase[i] >= 0 && fraction[i] > 0.0)
        .map(|i| i as u32)
        .collect();
    if blocks.is_empty() {
        return Err(invalid(format!(
            "{what} puts no block with a positive fraction in a phase"
        )));
    }
    let mut sub = vec![u32::MAX; n];
    for (s, &b) in blocks.iter().enumerate() {
        sub[b as usize] = s as u32;
    }
    let pick = |v: &[f64]| -> Vec<f64> { blocks.iter().map(|&b| v[b as usize]).collect() };
    // The design fraction scales tonnes; contained metal and value follow from the tonnes.
    let input = BlockInput {
        coords: blocks.iter().map(|&b| sched.coords[b as usize]).collect(),
        tonnes: blocks
            .iter()
            .map(|&b| fraction[b as usize] * sched.tonnes[b as usize])
            .collect(),
        attributes: sched
            .attributes
            .iter()
            .map(|(k, v)| (k.clone(), pick(v)))
            .collect(),
    };
    let tonnes = input.tonnes.iter().sum();
    let sub_arcs: Vec<(u32, u32)> = arcs
        .iter()
        .filter(|&&(i, j)| sub[i as usize] != u32::MAX && sub[j as usize] != u32::MAX)
        .map(|&(i, j)| (sub[i as usize], sub[j as usize]))
        .collect();
    let sub_phase: Vec<i32> = blocks.iter().map(|&b| phase[b as usize]).collect();
    Ok(PreparedPath {
        blocks,
        tonnes,
        input,
        sub_arcs,
        sub_phase,
    })
}

fn solve_design_lp(
    sched: &OpenPitSchedule,
    mut input: BlockInput,
    sub_arcs: Vec<(u32, u32)>,
    has_lower_bounds: bool,
    panel_settings: &DbsSettings,
) -> Result<Option<f64>> {
    let lp_settings = DbsSettings {
        engine: UnitSettings {
            exact_threshold: 0,
            ..panel_settings.engine.clone()
        },
        ..panel_settings.clone()
    };
    if !has_lower_bounds {
        // Without positive lower capacity bounds, the all-unmined schedule is always feasible,
        // so the BZ LP relaxation directly gives the exact `v_lp_design` without running
        // TopoSort, local search, or window MIPs only to discard the integer schedule.
        let prep = prepare(
            &mut input,
            sub_arcs,
            &sched.horizon,
            &sched.destinations,
            &sched.capacities,
        )?;
        let earliest =
            earliest_from_bench(&prep.bench, lp_settings.sinking_rate_benches_per_period)?;
        let problem = Problem::new(
            prep.graph,
            prep.econ.value,
            sched.horizon.economic_df.clone(),
            prep.rows,
            earliest,
            prep.bench,
        )?
        .restrict_to_ultimate_pit()?
        .with_extraction_rows(extraction_rows(&sched.capacities))?;
        ensure_budget(
            estimate_bytes(&problem, lp_settings.engine.alpha_points.len()),
            lp_settings.engine.max_memory_bytes,
            "the time-expanded schedule",
        )?;
        let te = TimeExpandedGraph::build(&problem)?;
        let bz = solve_bz(&problem, &te, &lp_settings.engine.bz)?;
        return Ok(Some(bz.lp_upper_bound));
    }
    Ok(feasible_only(schedule_openpit_dbs(
        input,
        sub_arcs,
        &sched.horizon,
        &sched.destinations,
        &sched.capacities,
        &lp_settings,
    ))?
    .map(|s| s.lp_upper_bound))
}

/// Schedules designed schedule-driven phases and designed nested-shell phases as phase-bench
/// panels, each on its designed set with the slope arcs whose two blocks are in that set, and
/// bounds each by the DBS LP on the same set. Phase id `-1` and fraction 0 leave a block out.
pub fn benchmark_designed_phases(
    sched: &OpenPitSchedule,
    arcs: &[(u32, u32)],
    design: (&[i32], &[f64]),
    nested_shell: (&[i32], &[f64]),
    bench_lag: usize,
) -> Result<PhaseBenchmark> {
    let n = sched.num_blocks() as u32;
    if let Some(&(i, j)) = arcs.iter().find(|&&(i, j)| i >= n || j >= n) {
        return Err(invalid(format!(
            "precedence arc ({i}, {j}) is outside [0, {n})"
        )));
    }
    let sd = prepare_path(sched, arcs, design.0, design.1, "design")?;
    let ns = prepare_path(sched, arcs, nested_shell.0, nested_shell.1, "nested_shell")?;
    let panel_settings = inherited_settings(sched);
    let has_lower_bounds = sched.capacities.iter().any(|c| {
        c.lower
            .as_ref()
            .is_some_and(|lo| lo.iter().any(|v| v.is_some_and(|x| x > 0.0)))
    });

    let sd_lp_task = || {
        solve_design_lp(
            sched,
            sd.input.clone(),
            sd.sub_arcs.clone(),
            has_lower_bounds,
            &panel_settings,
        )
    };
    let ns_lp_task = || {
        solve_design_lp(
            sched,
            ns.input.clone(),
            ns.sub_arcs.clone(),
            has_lower_bounds,
            &panel_settings,
        )
    };
    let sd_sched_task = || {
        feasible_only(schedule_phase_benches(
            sd.input.clone(),
            &sd.sub_phase,
            sd.sub_arcs.clone(),
            &sched.horizon,
            &sched.destinations,
            &sched.capacities,
            bench_lag,
            &panel_settings,
        ))
    };
    let ns_sched_task = || {
        feasible_only(schedule_phase_benches(
            ns.input.clone(),
            &ns.sub_phase,
            ns.sub_arcs.clone(),
            &sched.horizon,
            &sched.destinations,
            &sched.capacities,
            bench_lag,
            &panel_settings,
        ))
    };

    let (sd_lp, sd_sched, ns_lp, ns_sched) = if sched.max_memory_bytes.is_none() {
        let ((sd_lp, ns_lp), (sd_sched, ns_sched)) = rayon::join(
            || rayon::join(sd_lp_task, ns_lp_task),
            || rayon::join(sd_sched_task, ns_sched_task),
        );
        (sd_lp?, sd_sched?, ns_lp?, ns_sched?)
    } else {
        (
            sd_lp_task()?,
            sd_sched_task()?,
            ns_lp_task()?,
            ns_sched_task()?,
        )
    };

    Ok(PhaseBenchmark {
        v_lp: sched.lp_upper_bound,
        schedule_driven: DesignedPath {
            blocks: sd.blocks,
            tonnes: sd.tonnes,
            v_lp_design: sd_lp,
            schedule: sd_sched,
        },
        nested_shell: DesignedPath {
            blocks: ns.blocks,
            tonnes: ns.tonnes,
            v_lp_design: ns_lp,
            schedule: ns_sched,
        },
        bench_lag,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use minescheduling_core::{CapacityLimit, DestinationKind, DestinationRule, Horizon};

    use super::*;

    #[test]
    fn direct_bz_lp_design_bound_matches_dbs_schedule_lp_bound() {
        let (nx, ny, nz) = (4usize, 3usize, 2usize);
        let n = nx * ny * nz;
        let mut coords = Vec::with_capacity(n);
        let mut tonnes = Vec::with_capacity(n);
        let mut cu = Vec::with_capacity(n);
        let mut arcs = Vec::new();
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let i = ix + nx * (iy + ny * iz);
                    coords.push([ix as f64 * 10.0, iy as f64 * 10.0, -(iz as f64) * 10.0]);
                    tonnes.push(1000.0);
                    cu.push(if (ix + iy + iz) % 2 == 0 { 1.4 } else { 0.1 });
                    if iz > 0 {
                        let above = ix + nx * (iy + ny * (iz - 1));
                        arcs.push((i as u32, above as u32));
                    }
                }
            }
        }
        let blocks = BlockInput {
            coords,
            tonnes,
            attributes: BTreeMap::from([("cu".to_string(), cu)]),
        };
        let horizon = Horizon::new(vec![1.0; 3], 0.1, None, None).unwrap();
        let dests = vec![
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
        ];
        let caps = vec![
            CapacityLimit::new(
                "mining".into(),
                "total_tonnes".into(),
                vec![Some(9000.0); 3],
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
            &DbsSettings::default(),
        )
        .unwrap();
        let phase: Vec<i32> = (0..n).map(|i| if i % nx < 2 { 0 } else { 1 }).collect();
        let frac = vec![1.0; n];
        let bm =
            benchmark_designed_phases(&dbs, &arcs, (&phase, &frac), (&phase, &frac), 1).unwrap();
        assert_eq!(bm.schedule_driven.v_lp_design, Some(dbs.lp_upper_bound));
        assert_eq!(bm.nested_shell.v_lp_design, Some(dbs.lp_upper_bound));
        assert!(bm.schedule_driven.schedule.is_some());
    }
}
