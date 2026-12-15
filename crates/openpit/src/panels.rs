//! Phase-bench panel scheduling: every (phase, bench) panel is one scheduling unit.

use std::collections::BTreeMap;

use minescheduling_core::{
    CapacityLimit, DestinationRule, Horizon, PrecedenceGraph, Problem, Result, SchedulingError,
    SideRow, schedule_units,
};

use crate::dbs::{
    BlockInput, DbsSettings, OpenPitSchedule, assemble, earliest_from_bench, prepare,
};

/// Schedules the panels of `phase_id` (`-1` outside every phase).
///
/// A panel needs every panel its blocks' precedence arcs reach, and panel `(k, b)` of phase
/// `k` also needs the deepest bench no deeper than `b + bench_lag` of the previous phase, so
/// an earlier pushback leads the next one by `bench_lag` benches.
pub fn schedule_phase_benches(
    mut blocks: BlockInput,
    phase_id: &[i32],
    arcs: Vec<(u32, u32)>,
    horizon: &Horizon,
    dests: &[DestinationRule],
    caps: &[CapacityLimit],
    bench_lag: usize,
    settings: &DbsSettings,
) -> Result<OpenPitSchedule> {
    let n = blocks.tonnes.len();
    if phase_id.len() != n {
        return Err(SchedulingError::InvalidInput(format!(
            "phase_id has {} entries; there are {n} blocks",
            phase_id.len()
        )));
    }
    if let Some(i) = phase_id.iter().position(|&p| p < -1) {
        return Err(SchedulingError::InvalidInput(format!(
            "phase_id[{i}] = {} is below -1",
            phase_id[i]
        )));
    }
    let prep = prepare(&mut blocks, arcs, horizon, dests, caps)?;
    let tt = horizon.num_periods();

    let mut panel_of_key: BTreeMap<(i32, i64), u32> = BTreeMap::new();
    for i in 0..n {
        if phase_id[i] >= 0 {
            panel_of_key.insert((phase_id[i], prep.bench[i]), 0);
        }
    }
    if panel_of_key.is_empty() {
        return Err(SchedulingError::InvalidInput(
            "phase_id puts no block in a phase".into(),
        ));
    }
    let keys: Vec<(i32, i64)> = panel_of_key.keys().copied().collect();
    for (id, key) in keys.iter().enumerate() {
        panel_of_key.insert(*key, id as u32);
    }
    let np = keys.len();
    let panel: Vec<u32> = (0..n)
        .map(|i| {
            if phase_id[i] >= 0 {
                panel_of_key[&(phase_id[i], prep.bench[i])]
            } else {
                u32::MAX
            }
        })
        .collect();

    let mut arcs = Vec::new();
    for i in 0..n {
        for &j in prep.graph.predecessors(i as u32) {
            let j = j as usize;
            if panel[i] == u32::MAX {
                continue;
            }
            if panel[j] == u32::MAX {
                return Err(SchedulingError::InvalidInput(format!(
                    "block {i} in phase {} needs block {j}, which is outside every phase",
                    phase_id[i]
                )));
            }
            if panel[i] != panel[j] {
                arcs.push((panel[i], panel[j]));
            }
        }
    }
    let mut benches: BTreeMap<i32, Vec<i64>> = BTreeMap::new();
    for &(ph, b) in &keys {
        benches.entry(ph).or_default().push(b);
    }
    for (id, &(ph, b)) in keys.iter().enumerate() {
        if let Some((_, prev)) = benches.range(..ph).next_back()
            && let Some(&lead) = prev.iter().rev().find(|&&pb| pb <= b + bench_lag as i64)
        {
            let prev_phase = *benches.range(..ph).next_back().unwrap().0;
            arcs.push((id as u32, panel_of_key[&(prev_phase, lead)]));
        }
    }
    let graph = PrecedenceGraph::from_arcs(np as u32, arcs).map_err(|e| match e {
        mineplanning_core::MineplanningError::PrecedenceCycle { cycle, .. } => {
            let named: Vec<(i32, i64)> = cycle.iter().map(|&c| keys[c as usize]).collect();
            SchedulingError::InvalidInput(format!(
                "phase_id and bench_lag give cyclic panel precedence through (phase, bench) panels {named:?}"
            ))
        }
        other => other.into(),
    })?;

    let mut value = vec![0.0; np];
    for i in 0..n {
        if panel[i] != u32::MAX {
            value[panel[i] as usize] += prep.econ.value[i];
        }
    }
    let rows: Vec<SideRow> = prep
        .rows
        .iter()
        .map(|row| {
            let mut q = vec![0.0; np];
            for i in 0..n {
                if panel[i] != u32::MAX {
                    q[panel[i] as usize] += row.q[i];
                }
            }
            SideRow {
                name: row.name.clone(),
                q,
                upper: row.upper.clone(),
                lower: row.lower.clone(),
            }
        })
        .collect();
    let bench: Vec<i64> = keys.iter().map(|k| k.1).collect();
    let earliest = earliest_from_bench(&bench, settings.sinking_rate_benches_per_period)?;
    let problem = Problem::new(
        graph,
        value,
        horizon.economic_df.clone(),
        rows,
        earliest,
        bench,
    )?
    .restrict_to_ultimate_pit()?;
    let unit = schedule_units(&problem, &settings.engine)?;

    let mut period = vec![-1; n];
    let mut lp = vec![0.0; n * tt];
    let mut tbar = vec![tt as f64 + 1.0; n];
    for i in 0..n {
        let p = panel[i];
        if p != u32::MAX {
            let p = p as usize;
            period[i] = unit.period[p];
            lp[i * tt..(i + 1) * tt].copy_from_slice(&unit.y_lp[p * tt..(p + 1) * tt]);
            tbar[i] = unit.tbar[p];
        }
    }
    assemble(
        blocks, horizon, dests, &prep.econ, period, lp, tbar, &unit, caps, settings,
    )
}
