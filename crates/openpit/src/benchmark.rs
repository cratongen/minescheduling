//! Designed-phase and nested-shell benchmarks: the DBS LP bound on each designed block set
//! and the phase-bench schedule of each designed phase set, under the horizon, destinations,
//! capacities, sinking rate, memory budget, and seed of a block schedule.

use minescheduling_core::{Result, SchedulingError, UnitSettings};
use serde::{Deserialize, Serialize};

use crate::dbs::{BlockInput, DbsSettings, OpenPitSchedule, schedule_openpit_dbs};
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

    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string(self)
            .map_err(|e| SchedulingError::InvalidInput(format!("phase benchmark to_json: {e}")))
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let out: Self = serde_json::from_str(text).map_err(|e| {
            SchedulingError::InvalidInput(format!("phase benchmark from_json: {e}"))
        })?;
        for path in [&out.schedule_driven, &out.nested_shell] {
            if let Some(s) = &path.schedule {
                if s.num_blocks() != path.blocks.len() {
                    return Err(SchedulingError::InvalidInput(
                        "phase benchmark from_json: schedule and block list disagree".into(),
                    ));
                }
                s.verify_balance()?;
            }
        }
        Ok(out)
    }
}

/// `None` for an infeasible schedule, the error for anything else.
fn feasible<T>(r: Result<T>) -> Result<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(SchedulingError::InfeasibleSchedule { .. }) => Ok(None),
        Err(e) => Err(e),
    }
}

fn designed_path(
    sched: &OpenPitSchedule,
    arcs: &[(u32, u32)],
    phase: &[i32],
    fraction: &[f64],
    what: &str,
    bench_lag: usize,
) -> Result<DesignedPath> {
    let n = sched.num_blocks();
    if phase.len() != n || fraction.len() != n {
        return Err(SchedulingError::InvalidInput(format!(
            "{what} has {} phase ids and {} fractions; the schedule has {n} blocks",
            phase.len(),
            fraction.len()
        )));
    }
    if let Some(i) = phase.iter().position(|&p| p < -1) {
        return Err(SchedulingError::InvalidInput(format!(
            "{what} phase id [{i}] = {} is below -1",
            phase[i]
        )));
    }
    if let Some(i) = fraction
        .iter()
        .position(|f| !(f.is_finite() && (0.0..=1.0).contains(f)))
    {
        return Err(SchedulingError::InvalidInput(format!(
            "{what} fraction [{i}] = {} is outside [0, 1]",
            fraction[i]
        )));
    }
    let blocks: Vec<u32> = (0..n)
        .filter(|&i| phase[i] >= 0 && fraction[i] > 0.0)
        .map(|i| i as u32)
        .collect();
    if blocks.is_empty() {
        return Err(SchedulingError::InvalidInput(format!(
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
    let engine = UnitSettings {
        max_memory_bytes: sched.max_memory_bytes,
        seed: sched.seed,
        ..UnitSettings::default()
    };
    // Only the LP bound of the block schedule is reported, so skip its exact MIP.
    let lp_settings = DbsSettings {
        engine: UnitSettings {
            exact_threshold: 0,
            ..engine.clone()
        },
        sinking_rate_benches_per_period: sched.sinking_rate_benches_per_period,
    };
    let v_lp_design = feasible(schedule_openpit_dbs(
        input.clone(),
        sub_arcs.clone(),
        &sched.horizon,
        &sched.destinations,
        &sched.capacities,
        &lp_settings,
    ))?
    .map(|s| s.lp_upper_bound);
    let panel_settings = DbsSettings {
        engine,
        sinking_rate_benches_per_period: sched.sinking_rate_benches_per_period,
    };
    let schedule = feasible(schedule_phase_benches(
        input,
        &sub_phase,
        sub_arcs,
        &sched.horizon,
        &sched.destinations,
        &sched.capacities,
        bench_lag,
        &panel_settings,
    ))?;
    Ok(DesignedPath {
        blocks,
        tonnes,
        v_lp_design,
        schedule,
    })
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
        return Err(SchedulingError::InvalidInput(format!(
            "precedence arc ({i}, {j}) is outside [0, {n})"
        )));
    }
    Ok(PhaseBenchmark {
        v_lp: sched.lp_upper_bound,
        schedule_driven: designed_path(sched, arcs, design.0, design.1, "design", bench_lag)?,
        nested_shell: designed_path(
            sched,
            arcs,
            nested_shell.0,
            nested_shell.1,
            "nested_shell",
            bench_lag,
        )?,
        bench_lag,
    })
}
