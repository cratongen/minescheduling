use std::collections::{BTreeMap, HashMap};

use mineplanning_core::NeumaierSum;
use minescheduling_core::balance::{
    PeriodSummary, summarize_periods, verify_mass_and_metal_balance,
};
use minescheduling_core::economics::{CapacityTarget, check_blocks, check_destinations};
use minescheduling_core::error::{check_len, invalid};
use minescheduling_core::{
    BlockEconomics, CapacityLimit, DestinationRule, Horizon, PrecedenceGraph, Problem, Result,
    SchedulingError, SideRow, UNMINED, UnitSchedule, UnitSettings, capacity_rows, evaluate_blocks,
    impl_json, schedule_units,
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

    fn check_json(&self) -> Result<()> {
        let (n, t) = (self.num_blocks(), self.num_periods());
        let lens = [
            self.coords.len(),
            self.value.len(),
            self.period.len(),
            self.destination.len(),
            self.expected_extraction_time.len(),
        ];
        if lens.iter().any(|&l| l != n) || self.lp_fractions.len() != n * t {
            return Err(invalid("schedule from_json: array lengths disagree"));
        }
        self.verify_balance()?;
        Ok(())
    }
}

impl_json!(OpenPitSchedule, "schedule", OpenPitSchedule::check_json);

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
    check_len(blocks.coords.len(), n, "coords")?;
    if n > u32::MAX as usize {
        return Err(invalid(format!(
            "{n} blocks exceed the u32 node ids of a precedence graph"
        )));
    }
    if let Some(i) = blocks
        .coords
        .iter()
        .position(|c| c.iter().any(|v| !v.is_finite()))
    {
        return Err(invalid(format!("coords[{i}] is not finite")));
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
/// Elevations equal to a micrometre share a bench. `O(N + B log B)` time for `B` benches.
pub(crate) fn bench_ranks(coords: &[[f64; 3]]) -> Vec<i64> {
    let n = coords.len();
    if n == 0 {
        return Vec::new();
    }
    let mut levels: Vec<i64> = Vec::new();
    let mut map: HashMap<i64, u32> = HashMap::new();
    let mut raw_id = Vec::with_capacity(n);
    let mut last_key = i64::MIN;
    let mut last_id = 0u32;
    let mut has_last = false;
    for c in coords {
        let key = (c[2] * 1e6).round() as i64;
        if has_last && key == last_key {
            raw_id.push(last_id);
        } else {
            let id = *map.entry(key).or_insert_with(|| {
                let id = levels.len() as u32;
                levels.push(key);
                id
            });
            last_key = key;
            last_id = id;
            has_last = true;
            raw_id.push(id);
        }
    }
    let b = levels.len();
    let mut order: Vec<usize> = (0..b).collect();
    order.sort_unstable_by(|&a, &c| levels[c].cmp(&levels[a]));
    let mut rank_of_raw = vec![0i64; b];
    for (rank, &id) in order.iter().enumerate() {
        rank_of_raw[id] = rank as i64;
    }
    raw_id
        .into_iter()
        .map(|id| rank_of_raw[id as usize])
        .collect()
}

pub(crate) fn earliest_from_bench(bench: &[i64], rate: Option<u32>) -> Result<Vec<usize>> {
    match rate {
        None => Ok(vec![0; bench.len()]),
        Some(0) => Err(invalid(
            "sinking_rate_benches_per_period must be at least 1",
        )),
        Some(k) => Ok(bench.iter().map(|&b| b as usize / k as usize).collect()),
    }
}

pub(crate) fn inherited_settings(sched: &OpenPitSchedule) -> DbsSettings {
    DbsSettings {
        engine: UnitSettings {
            max_memory_bytes: sched.max_memory_bytes,
            seed: sched.seed,
            ..UnitSettings::default()
        },
        sinking_rate_benches_per_period: sched.sinking_rate_benches_per_period,
    }
}

/// `None` for an infeasible schedule, the error for anything else.
pub(crate) fn feasible_only<T>(r: Result<T>) -> Result<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(SchedulingError::InfeasibleSchedule { .. }) => Ok(None),
        Err(e) => Err(e),
    }
}

/// Aggregates block-level side rows onto units (`unit_of[i] == u32::MAX` is skipped).
pub(crate) fn aggregate_rows(rows: &[SideRow], unit_of: &[u32], nu: usize) -> Vec<SideRow> {
    rows.iter()
        .map(|row| {
            let mut q = vec![0.0; nu];
            for (i, &u) in unit_of.iter().enumerate() {
                if u != u32::MAX {
                    q[u as usize] += row.q[i];
                }
            }
            SideRow {
                name: row.name.clone(),
                q,
                upper: row.upper.clone(),
                lower: row.lower.clone(),
            }
        })
        .collect()
}

/// Expands a unit-level schedule back to blocks (`unit_of[i] == u32::MAX` stays unmined).
pub(crate) fn expand_schedule(
    unit: &UnitSchedule,
    unit_of: &[u32],
    tt: usize,
) -> (Vec<i32>, Vec<f64>, Vec<f64>) {
    let n = unit_of.len();
    let mut period = vec![UNMINED; n];
    let mut lp = vec![0.0; n * tt];
    let mut tbar = vec![tt as f64 + 1.0; n];
    for (i, &u) in unit_of.iter().enumerate() {
        if u != u32::MAX {
            let u = u as usize;
            period[i] = unit.period[u];
            lp[i * tt..(i + 1) * tt].copy_from_slice(&unit.y_lp[u * tt..(u + 1) * tt]);
            tbar[i] = unit.tbar[u];
        }
    }
    (period, lp, tbar)
}

/// Builds a unit-level `Problem`, restricts to the ultimate pit, and schedules it.
pub(crate) fn solve_unit_problem(
    graph: PrecedenceGraph,
    value: Vec<f64>,
    horizon: &Horizon,
    rows: Vec<SideRow>,
    bench: Vec<i64>,
    extraction: Option<Vec<bool>>,
    settings: &DbsSettings,
) -> Result<UnitSchedule> {
    let earliest = earliest_from_bench(&bench, settings.sinking_rate_benches_per_period)?;
    let mut problem = Problem::new(
        graph,
        value,
        horizon.economic_df.clone(),
        rows,
        earliest,
        bench,
    )?
    .restrict_to_ultimate_pit()?;
    if let Some(flags) = extraction {
        problem = problem.with_extraction_rows(flags)?;
    }
    schedule_units(&problem, &settings.engine)
}

/// Builds the result from per-block periods and LP fractions, and runs the balance check.
#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble(
    blocks: BlockInput,
    horizon: &Horizon,
    dests: &[DestinationRule],
    econ: BlockEconomics,
    period: Vec<i32>,
    lp_fractions: Vec<f64>,
    tbar: Vec<f64>,
    unit: UnitSchedule,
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
        value: econ.value,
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
        method: unit.method,
        mip_status: unit.mip_status,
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
    let mut unit = solve_unit_problem(
        prep.graph,
        prep.econ.value.clone(),
        horizon,
        prep.rows,
        prep.bench,
        Some(extraction_rows(caps)),
        settings,
    )?;
    let period = std::mem::take(&mut unit.period);
    let y_lp = std::mem::take(&mut unit.y_lp);
    let tbar = std::mem::take(&mut unit.tbar);
    assemble(
        blocks, horizon, dests, prep.econ, period, y_lp, tbar, unit, caps, settings,
    )
}
