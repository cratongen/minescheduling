use std::collections::BTreeMap;

use mineplanning_core::NeumaierSum;
use minescheduling_core::balance::{
    PeriodSummary, summarize_periods, verify_mass_and_metal_balance,
};
use minescheduling_core::economics::{CapacityTarget, check_blocks, check_destinations};
use minescheduling_core::{
    BlockEconomics, CapacityLimit, DestinationRule, Horizon, PrecedenceGraph, Problem, Result,
    SchedulingError, SideRow, UNMINED, UnitSchedule, UnitSettings, capacity_rows, evaluate_blocks,
    schedule_units,
};
use serde::{Deserialize, Serialize};

/// Block centroids, tonnes, and attribute columns (grades), in block order.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockInput {
    pub coords: Vec<[f64; 3]>,
    pub tonnes: Vec<f64>,
    pub attributes: BTreeMap<String, Vec<f64>>,
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct DbsSettings {
    pub engine: UnitSettings,
    /// At most this many new benches per period, counted from the top bench of the model.
    pub sinking_rate_benches_per_period: Option<u32>,
}

/// A block schedule with its LP relaxation bound and the inputs needed to report it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OpenPitSchedule {
    pub coords: Vec<[f64; 3]>,
    pub tonnes: Vec<f64>,
    pub attributes: BTreeMap<String, Vec<f64>>,
    pub horizon: Horizon,
    pub destinations: Vec<DestinationRule>,
    /// Capacity limits the schedule was built with.
    pub capacities: Vec<CapacityLimit>,
    /// Sinking-rate limit the schedule was built with.
    pub sinking_rate_benches_per_period: Option<u32>,
    /// Memory budget the schedule was built with; `None` used 70% of the available RAM.
    pub max_memory_bytes: Option<u64>,
    /// Undiscounted value at the best destination.
    pub value: Vec<f64>,
    /// `-1` unmined, else `0..T-1`.
    pub period: Vec<i32>,
    /// Index into `destinations`, `-1` for unmined blocks.
    pub destination: Vec<i32>,
    /// Cumulative LP fraction mined by the end of each period, indexed `i * T + t`.
    pub lp_fractions: Vec<f64>,
    pub expected_extraction_time: Vec<f64>,
    pub npv: f64,
    pub lp_upper_bound: f64,
    pub master_lower_bound: f64,
    pub gap_abs: f64,
    pub gap_rel: f64,
    pub bz_iterations: usize,
    pub method: String,
    pub mip_status: Option<String>,
    pub toposort_threshold: f64,
    pub seed: u64,
}

impl OpenPitSchedule {
    pub fn num_blocks(&self) -> usize {
        self.tonnes.len()
    }

    pub fn num_periods(&self) -> usize {
        self.horizon.num_periods()
    }

    pub fn destination_names(&self) -> Vec<String> {
        self.destinations.iter().map(|d| d.name.clone()).collect()
    }

    pub fn summary(&self) -> PeriodSummary {
        summarize_periods(
            &self.period,
            &self.destination,
            &self.tonnes,
            &self.attributes,
            &self.value,
            &self.destination_names(),
            &self.horizon.economic_df,
        )
    }

    pub fn verify_balance(&self) -> Result<f64> {
        verify_mass_and_metal_balance(
            &self.period,
            &self.destination,
            &self.tonnes,
            &self.attributes,
            self.destinations.len(),
            self.num_periods(),
        )
    }

    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string(self)
            .map_err(|e| SchedulingError::InvalidInput(format!("schedule to_json: {e}")))
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let s: Self = serde_json::from_str(text)
            .map_err(|e| SchedulingError::InvalidInput(format!("schedule from_json: {e}")))?;
        let (n, t) = (s.num_blocks(), s.num_periods());
        let lens = [
            s.coords.len(),
            s.value.len(),
            s.period.len(),
            s.destination.len(),
            s.expected_extraction_time.len(),
        ];
        if lens.iter().any(|&l| l != n) || s.lp_fractions.len() != n * t {
            return Err(SchedulingError::InvalidInput(
                "schedule from_json: array lengths disagree".into(),
            ));
        }
        s.verify_balance()?;
        Ok(s)
    }
}

/// Validated inputs shared by block and panel scheduling.
pub(crate) struct Prepared {
    pub graph: PrecedenceGraph,
    pub econ: BlockEconomics,
    pub rows: Vec<SideRow>,
    pub bench: Vec<i64>,
}

pub(crate) fn prepare(
    blocks: &mut BlockInput,
    arcs: Vec<(u32, u32)>,
    horizon: &Horizon,
    dests: &[DestinationRule],
    caps: &[CapacityLimit],
) -> Result<Prepared> {
    let n = blocks.tonnes.len();
    if blocks.coords.len() != n {
        return Err(SchedulingError::InvalidInput(format!(
            "coords has {} rows; tonnes has {n}",
            blocks.coords.len()
        )));
    }
    if n > u32::MAX as usize {
        return Err(SchedulingError::InvalidInput(format!(
            "{n} blocks exceed the u32 node ids of a precedence graph"
        )));
    }
    if let Some(i) = blocks
        .coords
        .iter()
        .position(|c| c.iter().any(|v| !v.is_finite()))
    {
        return Err(SchedulingError::InvalidInput(format!(
            "coords[{i}] is not finite"
        )));
    }
    check_destinations(dests)?;
    let mut needed: Vec<String> = dests
        .iter()
        .filter_map(|d| d.metal_attribute.clone())
        .collect();
    needed.extend(caps.iter().filter_map(CapacityLimit::attribute));
    check_blocks(&blocks.tonnes, &mut blocks.attributes, &needed)?;
    // Mineplanning's Tarjan check names the strongly connected component.
    let graph = PrecedenceGraph::from_arcs(n as u32, arcs)?;
    let econ = evaluate_blocks(dests, &blocks.tonnes, &blocks.attributes)?;
    let rows = capacity_rows(
        caps,
        dests,
        &econ,
        &blocks.tonnes,
        &blocks.attributes,
        horizon.num_periods(),
    )?;
    let bench = bench_ranks(&blocks.coords);
    Ok(Prepared {
        graph,
        econ,
        rows,
        bench,
    })
}

/// Bench index of every block: 0 for the highest centroid elevation, rising downward.
/// Elevations equal to a micrometre share a bench.
pub(crate) fn bench_ranks(coords: &[[f64; 3]]) -> Vec<i64> {
    let keys: Vec<i64> = coords.iter().map(|c| (c[2] * 1e6).round() as i64).collect();
    let mut levels = keys.clone();
    levels.sort_unstable_by(|a, b| b.cmp(a));
    levels.dedup();
    keys.iter()
        .map(|k| levels.binary_search_by(|l| k.cmp(l)).expect("level exists") as i64)
        .collect()
}

pub(crate) fn earliest_from_bench(bench: &[i64], rate: Option<u32>) -> Result<Vec<usize>> {
    match rate {
        None => Ok(vec![0; bench.len()]),
        Some(0) => Err(SchedulingError::InvalidInput(
            "sinking_rate_benches_per_period must be at least 1".into(),
        )),
        Some(k) => Ok(bench.iter().map(|&b| b as usize / k as usize).collect()),
    }
}

/// Builds the result from per-block periods and LP fractions, and runs the balance check.
pub(crate) fn assemble(
    blocks: BlockInput,
    horizon: &Horizon,
    dests: &[DestinationRule],
    econ: &BlockEconomics,
    period: Vec<i32>,
    lp_fractions: Vec<f64>,
    tbar: Vec<f64>,
    unit: &UnitSchedule,
    caps: &[CapacityLimit],
    settings: &DbsSettings,
) -> Result<OpenPitSchedule> {
    let destination: Vec<i32> = period
        .iter()
        .zip(&econ.destination)
        .map(|(&p, &d)| if p == UNMINED { -1 } else { d as i32 })
        .collect();
    let mut npv = NeumaierSum::new();
    for (i, &p) in period.iter().enumerate() {
        if p >= 0 {
            npv.add(horizon.economic_df[p as usize] * econ.value[i]);
        }
    }
    let npv = npv.total();
    let gap_abs = unit.lp_upper_bound - npv;
    let out = OpenPitSchedule {
        coords: blocks.coords,
        tonnes: blocks.tonnes,
        attributes: blocks.attributes,
        horizon: horizon.clone(),
        destinations: dests.to_vec(),
        capacities: caps.to_vec(),
        sinking_rate_benches_per_period: settings.sinking_rate_benches_per_period,
        max_memory_bytes: settings.engine.max_memory_bytes,
        value: econ.value.clone(),
        period,
        destination,
        lp_fractions,
        expected_extraction_time: tbar,
        npv,
        lp_upper_bound: unit.lp_upper_bound,
        master_lower_bound: unit.master_lower_bound,
        gap_abs,
        gap_rel: gap_abs / unit.lp_upper_bound.abs().max(1.0),
        bz_iterations: unit.bz_iterations,
        method: unit.method.clone(),
        mip_status: unit.mip_status.clone(),
        toposort_threshold: unit.toposort_threshold,
        seed: settings.engine.seed,
    };
    out.verify_balance()?;
    Ok(out)
}

/// The capacities that limit extraction: the `total_tonnes` ones.
pub(crate) fn extraction_rows(caps: &[CapacityLimit]) -> Vec<bool> {
    caps.iter()
        .map(|c| c.parsed_target() == CapacityTarget::TotalTonnes)
        .collect()
}

/// Direct block scheduling: every block is a scheduling unit. The TopoSort variants of
/// `settings.engine` join the rounding portfolio with the best destination of each block
/// fixed: `rearrange` does nothing, and the variants that fill the extraction rows alone get
/// their other rows repaired by delay.
pub fn schedule_openpit_dbs(
    mut blocks: BlockInput,
    arcs: Vec<(u32, u32)>,
    horizon: &Horizon,
    dests: &[DestinationRule],
    caps: &[CapacityLimit],
    settings: &DbsSettings,
) -> Result<OpenPitSchedule> {
    let prep = prepare(&mut blocks, arcs, horizon, dests, caps)?;
    let earliest = earliest_from_bench(&prep.bench, settings.sinking_rate_benches_per_period)?;
    let problem = Problem::new(
        prep.graph,
        prep.econ.value.clone(),
        horizon.economic_df.clone(),
        prep.rows,
        earliest,
        prep.bench,
    )?
    .restrict_to_ultimate_pit()?
    .with_extraction_rows(extraction_rows(caps))?;
    let unit = schedule_units(&problem, &settings.engine)?;
    assemble(
        blocks,
        horizon,
        dests,
        &prep.econ,
        unit.period.clone(),
        unit.y_lp.clone(),
        unit.tbar.clone(),
        &unit,
        caps,
        settings,
    )
}
