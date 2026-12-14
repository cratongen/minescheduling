//! Schedule-driven phase generation: expected extraction times (one schedule or the mean over
//! realizations), exact 1D dynamic-programming clustering into phases, and bench-by-bench width
//! deferral by morphological opening or by an exact minimum-width MIP.

use mineplanning_solver::{BranchAndBoundSolver, MipModel, MipStatus, Sense};
use minescheduling_core::search::mip_settings;
use minescheduling_core::toposort::expected_extraction_time;
use minescheduling_core::{PrecedenceGraph, Result, SchedulingError, UnitSettings, topo_order};
use serde::{Deserialize, Serialize};

use crate::dbs::{BlockInput, DbsSettings, OpenPitSchedule};
use crate::panels::schedule_phase_benches;

/// Regular parent grid of the scheduled blocks: `count` cells of `size` metres, and the
/// parent linear index of each block when the model is masked.
#[derive(Clone, Debug, PartialEq)]
pub struct GridShape {
    pub count: [u32; 3],
    pub size: [f64; 3],
    pub index: Option<Vec<u64>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PhaseSettings {
    pub min_mining_width_m: f64,
    pub min_pushback_width_m: f64,
    /// Defaults to the number of periods.
    pub num_phases: Option<usize>,
    /// Phase tonnage bounds as multiples of the mean phase tonnage.
    pub phase_tonnes_bounds: (f64, f64),
    /// Promote every connected component of each phase increment to its own sub-phase.
    pub split_components: bool,
    /// Bench lag of the phase-bench schedules behind `v_sd_undesigned`.
    pub bench_lag: usize,
    /// Replace the morphological opening by the exact minimum-width MIP on every bench.
    pub exact_width_mip: bool,
}

/// The schedule or schedules the phases are cut from.
#[derive(Clone, Copy, Debug)]
pub enum PhaseSource<'a> {
    /// One block schedule, or one per equally probable realization of the same blocks. The
    /// expected extraction time is the mean of theirs, and the LP bound, the NPV, the block
    /// value, the default tonnes, and the phase-bench NPVs are means as well.
    Schedules(&'a [&'a OpenPitSchedule]),
    /// The first-stage LP of a two-stage stochastic schedule: cumulative fractions `y_lp`
    /// indexed `i * T + t`, the LP bound and the objective, and the expected undiscounted
    /// block value. It carries no blocks, so no phase-bench NPV is computed.
    Stochastic {
        y_lp: &'a [f64],
        num_periods: usize,
        lp_upper_bound: f64,
        objective: f64,
        value: &'a [f64],
        seed: u64,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhaseDesign {
    /// `-1` outside every phase, else `0..K-1`.
    pub phase_id: Vec<i32>,
    /// Largest quantized expected extraction time of each clustered phase.
    pub thresholds: Vec<f64>,
    /// Tonnes of each phase after width deferral (and component splitting).
    pub phase_tonnes: Vec<f64>,
    /// Clustered phase each final phase comes from; the identity unless components were split.
    pub parent_phase: Vec<i32>,
    /// Tonnes of the connected components of each clustered phase increment, in the order
    /// of their tonnage-weighted mean expected extraction time.
    pub component_tonnes: Vec<Vec<f64>>,
    /// Tonnes the width rule moved to a later phase.
    pub deferred_tonnes: f64,
    /// Tonnes the width rule pushed out of the last phase.
    pub width_loss_tonnes: f64,
    /// Undiscounted value of those blocks at their best destination.
    pub width_loss_value: f64,
    /// Clustered phases the width rule emptied; they are dropped from `phase_id`.
    pub empty_phases: Vec<usize>,
    /// Whether every bench MIP of the exact width rule was proven optimal; `None` when the
    /// morphological opening ran.
    pub width_mip_optimal: Option<bool>,
    /// Within-phase weighted variance of the clustering, `sum_k sum_v m(v) (v - mu_k)^2`.
    pub clustering_cost: f64,
    pub v_lp: f64,
    pub v_dbs: f64,
    /// Phase-bench schedule NPV of the clustered phases before the width rule, `None` when
    /// that panel problem is infeasible.
    pub v_sd_undesigned: Option<f64>,
    /// The same with `K - 1` and `K + 1` clustered phases, `None` where that phase count
    /// is out of range, admits no split within the tonnage bounds, or is infeasible.
    pub v_sd_undesigned_k_pm1: (Option<f64>, Option<f64>),
    pub num_phases: usize,
}

impl PhaseDesign {
    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string(self)
            .map_err(|e| SchedulingError::InvalidInput(format!("phase design to_json: {e}")))
    }

    pub fn from_json(text: &str) -> Result<Self> {
        serde_json::from_str(text)
            .map_err(|e| SchedulingError::InvalidInput(format!("phase design from_json: {e}")))
    }
}

/// Exact partition of sorted values into `k` contiguous segments minimizing the weighted
/// within-segment variance, each segment's mass in `[lower, upper]`. Returns the exclusive end
/// index of each segment and the cost. `O(k n^2)` time.
pub fn cluster_1d(
    values: &[f64],
    masses: &[f64],
    k: usize,
    lower: f64,
    upper: f64,
) -> Result<(Vec<usize>, f64)> {
    let n = values.len();
    if masses.len() != n {
        return Err(SchedulingError::InvalidInput(format!(
            "cluster_1d got {n} values and {} masses",
            masses.len()
        )));
    }
    if k == 0 || k > n {
        return Err(SchedulingError::InvalidInput(format!(
            "cannot split {n} distinct values into {k} phases"
        )));
    }
    if values.windows(2).any(|w| !(w[0] < w[1])) {
        return Err(SchedulingError::InvalidInput(
            "cluster_1d values must be strictly increasing".into(),
        ));
    }
    let total: f64 = masses.iter().sum();
    let shift = if total > 0.0 {
        values.iter().zip(masses).map(|(v, m)| v * m).sum::<f64>() / total
    } else {
        0.0
    };
    let mut pm = vec![0.0; n + 1];
    let mut p1 = vec![0.0; n + 1];
    let mut p2 = vec![0.0; n + 1];
    for i in 0..n {
        let v = values[i] - shift;
        pm[i + 1] = pm[i] + masses[i];
        p1[i + 1] = p1[i] + masses[i] * v;
        p2[i + 1] = p2[i] + masses[i] * v * v;
    }
    let mass = |a: usize, b: usize| pm[b] - pm[a];
    let cost = |a: usize, b: usize| {
        let m = mass(a, b);
        if m > 0.0 {
            let s = p1[b] - p1[a];
            (p2[b] - p2[a] - s * s / m).max(0.0)
        } else {
            0.0
        }
    };
    let fits = |a: usize, b: usize| {
        let m = mass(a, b);
        m >= lower * (1.0 - 1e-12) && m <= upper * (1.0 + 1e-12)
    };
    let inf = f64::INFINITY;
    let mut f = vec![inf; (k + 1) * (n + 1)];
    let mut from = vec![usize::MAX; (k + 1) * (n + 1)];
    f[0] = 0.0;
    for j in 1..=k {
        for b in j..=n {
            let mut best = inf;
            let mut arg = usize::MAX;
            for a in (j - 1)..b {
                let prev = f[(j - 1) * (n + 1) + a];
                if prev < inf && fits(a, b) {
                    let c = prev + cost(a, b);
                    if c < best {
                        best = c;
                        arg = a;
                    }
                }
            }
            f[j * (n + 1) + b] = best;
            from[j * (n + 1) + b] = arg;
        }
    }
    if f[k * (n + 1) + n] == inf {
        return Err(SchedulingError::InvalidInput(format!(
            "no split of {n} distinct expected extraction times into {k} phases keeps every phase \
             within [{lower}, {upper}] t; widen phase_tonnes_bounds or lower num_phases"
        )));
    }
    let mut ends = vec![0; k];
    let mut b = n;
    for j in (1..=k).rev() {
        ends[j - 1] = b;
        b = from[j * (n + 1) + b];
    }
    // Report the cost of the chosen segments summed directly, not from prefix differences.
    let mut total_cost = 0.0;
    let mut a = 0;
    for &e in &ends {
        let m: f64 = masses[a..e].iter().sum();
        if m > 0.0 {
            let mu = values[a..e]
                .iter()
                .zip(&masses[a..e])
                .map(|(v, w)| v * w)
                .sum::<f64>()
                / m;
            total_cost += values[a..e]
                .iter()
                .zip(&masses[a..e])
                .map(|(v, w)| w * (v - mu) * (v - mu))
                .sum::<f64>();
        }
        a = e;
    }
    Ok((ends, total_cost))
}

struct Layout {
    count: [usize; 3],
    /// Block of every parent cell, `u32::MAX` where the mask has none.
    block_of_cell: Vec<u32>,
}

fn layout(grid: &GridShape, n: usize) -> Result<Layout> {
    let count = grid.count.map(|c| c as usize);
    if count.contains(&0) || grid.size.iter().any(|s| !(s.is_finite() && *s > 0.0)) {
        return Err(SchedulingError::InvalidInput(format!(
            "grid count {:?} and size {:?} must be positive",
            grid.count, grid.size
        )));
    }
    let cells = count[0] * count[1] * count[2];
    let mut block_of_cell = vec![u32::MAX; cells];
    let cell_of_block: Vec<usize> = match &grid.index {
        None => {
            if cells != n {
                return Err(SchedulingError::InvalidInput(format!(
                    "a {:?} grid has {cells} cells; the schedule has {n} blocks",
                    grid.count
                )));
            }
            (0..n).collect()
        }
        Some(index) => {
            if index.len() != n {
                return Err(SchedulingError::InvalidInput(format!(
                    "masked index has {} rows; the schedule has {n} blocks",
                    index.len()
                )));
            }
            if let Some(i) = index.iter().position(|&c| c as usize >= cells) {
                return Err(SchedulingError::InvalidInput(format!(
                    "masked index[{i}] is outside the {cells}-cell grid"
                )));
            }
            index.iter().map(|&c| c as usize).collect()
        }
    };
    for (b, &c) in cell_of_block.iter().enumerate() {
        if block_of_cell[c] != u32::MAX {
            return Err(SchedulingError::InvalidInput(format!(
                "masked index names cell {c} twice"
            )));
        }
        block_of_cell[c] = b as u32;
    }
    Ok(Layout {
        count,
        block_of_cell,
    })
}

/// Cells `(dx, dy)` of the footprint of a disc of diameter `width` metres inside its
/// `wx` by `wy` bounding box.
fn footprint(lay: &Layout, size: [f64; 3], width: f64) -> (usize, usize, Vec<(usize, usize)>) {
    let [nx, ny, _] = lay.count;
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
    (wx, wy, offsets)
}

/// Bench-by-bench opening of `set` by a disc of diameter `width` metres: the union of every
/// placement of the disc footprint that fits inside the set on its bench.
fn opening(set: &[bool], lay: &Layout, size: [f64; 3], width: f64) -> Vec<bool> {
    let [nx, ny, nz] = lay.count;
    let (wx, wy, offsets) = footprint(lay, size, width);
    let inside = |ix: usize, iy: usize, iz: usize| {
        let b = lay.block_of_cell[ix + nx * (iy + ny * iz)];
        b != u32::MAX && set[b as usize]
    };
    let mut out = vec![false; set.len()];
    for iz in 0..nz {
        for iy in 0..=(ny - wy) {
            for ix in 0..=(nx - wx) {
                if offsets.iter().all(|&(a, b)| inside(ix + a, iy + b, iz)) {
                    for &(a, b) in &offsets {
                        let blk = lay.block_of_cell[ix + a + nx * (iy + b + ny * iz)];
                        out[blk as usize] = true;
                    }
                }
            }
        }
    }
    out
}

/// Block ids of every placement of footprint `fp` on bench `iz` whose cells all satisfy `keep`.
fn placements(
    lay: &Layout,
    fp: &(usize, usize, Vec<(usize, usize)>),
    iz: usize,
    keep: impl Fn(usize) -> bool,
) -> Vec<Vec<usize>> {
    let [nx, ny, _] = lay.count;
    let (wx, wy, offsets) = fp;
    let mut out = Vec::new();
    for iy in 0..=(ny - wy) {
        for ix in 0..=(nx - wx) {
            let cells: Option<Vec<usize>> = offsets
                .iter()
                .map(|&(a, b)| {
                    let blk = lay.block_of_cell[ix + a + nx * (iy + b + ny * iz)];
                    (blk != u32::MAX && keep(blk as usize)).then_some(blk as usize)
                })
                .collect();
            out.extend(cells);
        }
    }
    out
}

/// Exact width rule, one MIP per bench: keep the subset of `ring` that is a union of
/// pushback-width discs inside the kept ring and is covered by mining-width discs inside the
/// kept ring plus `prev`, at least cost. Keeping block `b` costs `m_b |t_b - mu|`, deferring
/// it costs `m_b |t_b - mu_next|`, and ties keep it. Returns the kept ring and whether every
/// bench MIP was proven optimal.
fn width_mip(
    ring: &[bool],
    prev: &[bool],
    lay: &Layout,
    size: [f64; 3],
    (wm, wpb): (f64, f64),
    tonnes: &[f64],
    tbar: &[f64],
    (mu, mu_next): (f64, f64),
    seed: u64,
) -> Result<(Vec<bool>, bool)> {
    let [nx, ny, nz] = lay.count;
    let fp_pb = footprint(lay, size, wpb);
    let fp_m = footprint(lay, size, wm);
    let solver = BranchAndBoundSolver::new(mip_settings(seed, 0, Some(1_000_000)));
    let mut kept = vec![false; ring.len()];
    let mut optimal = true;
    for iz in 0..nz {
        let blocks: Vec<usize> = (0..nx * ny)
            .map(|c| lay.block_of_cell[c + nx * ny * iz])
            .filter(|&b| b != u32::MAX && ring[b as usize])
            .map(|b| b as usize)
            .collect();
        if blocks.is_empty() {
            continue;
        }
        let mean_t = blocks.iter().map(|&b| tonnes[b]).sum::<f64>() / blocks.len() as f64;
        // Far below the cost of moving a block by the 0.01-period quantum of t_bar.
        let tie = 1e-6 * mean_t.max(1.0);
        let mut mip = MipModel::new(Sense::Minimize);
        let mut col = std::collections::BTreeMap::new();
        for &b in &blocks {
            let keep = tonnes[b] * (tbar[b] - mu).abs();
            let defer = tonnes[b] * (tbar[b] - mu_next).abs();
            col.insert(b, mip.add_binary(keep - defer - tie)?);
        }
        for (fp, with_prev) in [(&fp_pb, false), (&fp_m, true)] {
            let mut cover: std::collections::BTreeMap<usize, Vec<(usize, f64)>> =
                blocks.iter().map(|&b| (b, vec![(col[&b], 1.0)])).collect();
            for cells in placements(lay, fp, iz, |b| ring[b] || (with_prev && prev[b])) {
                if !cells.iter().any(|&b| ring[b]) {
                    continue;
                }
                let p = mip.add_binary(0.0)?;
                for &b in cells.iter().filter(|&&b| ring[b]) {
                    mip.add_row(f64::NEG_INFINITY, 0.0, &[(p, 1.0), (col[&b], -1.0)])?;
                    cover.get_mut(&b).expect("ring block").push((p, -1.0));
                }
            }
            // A kept block lies in at least one chosen placement.
            for entries in cover.values() {
                mip.add_row(f64::NEG_INFINITY, 0.0, entries)?;
            }
        }
        let start = vec![0.0; mip.num_cols()];
        let sol = solver.solve_with_start(&mip, Some(&start))?;
        let x = sol.x.ok_or_else(|| {
            SchedulingError::SolverError(format!(
                "the width MIP of bench {iz} returned no solution ({})",
                sol.report.status.as_str()
            ))
        })?;
        optimal &= sol.report.status == MipStatus::Optimal;
        for &b in &blocks {
            kept[b] = x[col[&b]] > 0.5;
        }
    }
    Ok((kept, optimal))
}

/// Raises phase ids along arcs so every cumulative phase is precedence-closed: a block takes
/// at least its predecessors' phase, and leaves every phase when a predecessor is outside.
/// Only floating-point noise in the expected extraction times makes this change anything.
fn close_assignment(phase: &mut [i32], graph: &PrecedenceGraph, order: &[u32]) {
    for &u in order {
        let i = u as usize;
        for &j in graph.predecessors(u) {
            let pj = phase[j as usize];
            if pj < 0 {
                phase[i] = -1;
            } else if phase[i] >= 0 {
                phase[i] = phase[i].max(pj);
            }
        }
    }
}

/// NPV of the phase-bench schedule of `phase` under the schedule's own horizon,
/// destinations, capacities, sinking rate, memory budget, and seed.
fn phase_bench_npv(
    sched: &OpenPitSchedule,
    arcs: &[(u32, u32)],
    phase: &[i32],
    bench_lag: usize,
) -> Result<Option<f64>> {
    let blocks = BlockInput {
        coords: sched.coords.clone(),
        tonnes: sched.tonnes.clone(),
        attributes: sched.attributes.clone(),
    };
    let settings = DbsSettings {
        engine: UnitSettings {
            max_memory_bytes: sched.max_memory_bytes,
            seed: sched.seed,
            ..UnitSettings::default()
        },
        sinking_rate_benches_per_period: sched.sinking_rate_benches_per_period,
    };
    match schedule_phase_benches(
        blocks,
        phase,
        arcs.to_vec(),
        &sched.horizon,
        &sched.destinations,
        &sched.capacities,
        bench_lag,
        &settings,
    ) {
        Ok(s) => Ok(Some(s.npv)),
        Err(SchedulingError::InfeasibleSchedule { .. }) => Ok(None),
        Err(e) => Err(e),
    }
}

/// Connected components of each phase increment in the undirected precedence graph, each
/// as its blocks in ascending order, sorted by tonnage-weighted mean expected extraction
/// time and then by first block.
fn increment_components(
    phase_id: &[i32],
    k: usize,
    graph: &PrecedenceGraph,
    tonnes: &[f64],
    tbar: &[f64],
) -> Vec<Vec<Vec<usize>>> {
    let n = phase_id.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut a: usize) -> usize {
        while parent[a] != a {
            parent[a] = parent[parent[a]];
            a = parent[a];
        }
        a
    }
    for i in 0..n {
        if phase_id[i] < 0 {
            continue;
        }
        for &j in graph.predecessors(i as u32) {
            let j = j as usize;
            if phase_id[j] == phase_id[i] {
                let (a, b) = (find(&mut parent, i), find(&mut parent, j));
                // Keep the smaller index as root so the result does not depend on arc order.
                if a != b {
                    let (lo, hi) = (a.min(b), a.max(b));
                    parent[hi] = lo;
                }
            }
        }
    }
    let mut by_root: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
    for i in 0..n {
        if phase_id[i] >= 0 {
            let r = find(&mut parent, i);
            by_root.entry(r).or_default().push(i);
        }
    }
    let mut out = vec![Vec::new(); k];
    for (_, blocks) in by_root {
        out[phase_id[blocks[0]] as usize].push(blocks);
    }
    let mean = |c: &Vec<usize>| {
        let w: f64 = c.iter().map(|&i| tonnes[i]).sum();
        if w > 0.0 {
            c.iter().map(|&i| tonnes[i] * tbar[i]).sum::<f64>() / w
        } else {
            c.iter().map(|&i| tbar[i]).sum::<f64>() / c.len() as f64
        }
    };
    for comps in &mut out {
        comps.sort_by(|a, b| mean(a).total_cmp(&mean(b)).then(a[0].cmp(&b[0])));
    }
    out
}

/// Mean over equally weighted runs, summed in run order.
fn mean_of(runs: &[&OpenPitSchedule], f: impl Fn(&OpenPitSchedule) -> f64) -> f64 {
    runs.iter().map(|s| f(s)).sum::<f64>() / runs.len() as f64
}

/// Per-block mean over equally weighted runs, summed in run order.
fn block_mean(runs: &[&OpenPitSchedule], f: impl Fn(&OpenPitSchedule) -> &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; runs[0].num_blocks()];
    for s in runs {
        for (o, v) in out.iter_mut().zip(f(s)) {
            *o += v;
        }
    }
    let r = runs.len() as f64;
    out.iter_mut().for_each(|o| *o /= r);
    out
}

/// What phase generation reads from its source: `(t_bar, periods, default tonnes, block
/// value, v_lp, v_dbs, seed)`.
type SourceView = (Vec<f64>, usize, Option<Vec<f64>>, Vec<f64>, f64, f64, u64);

fn read_source(source: &PhaseSource) -> Result<SourceView> {
    match *source {
        PhaseSource::Schedules(runs) => {
            let Some(first) = runs.first() else {
                return Err(SchedulingError::InvalidInput(
                    "phase generation needs at least one schedule".into(),
                ));
            };
            let (n, tt) = (first.num_blocks(), first.num_periods());
            for (r, s) in runs.iter().enumerate() {
                if s.num_blocks() != n || s.num_periods() != tt || s.coords != first.coords {
                    return Err(SchedulingError::InvalidInput(format!(
                        "schedule {r} has {} blocks over {} periods or other block centroids; \
                         schedule 0 has {n} blocks over {tt} periods",
                        s.num_blocks(),
                        s.num_periods()
                    )));
                }
            }
            Ok((
                block_mean(runs, |s| &s.expected_extraction_time),
                tt,
                Some(block_mean(runs, |s| &s.tonnes)),
                block_mean(runs, |s| &s.value),
                mean_of(runs, |s| s.lp_upper_bound),
                mean_of(runs, |s| s.npv),
                first.seed,
            ))
        }
        PhaseSource::Stochastic {
            y_lp,
            num_periods: tt,
            lp_upper_bound,
            objective,
            value,
            seed,
        } => {
            if tt == 0 || y_lp.len() % tt != 0 || value.len() * tt != y_lp.len() {
                return Err(SchedulingError::InvalidInput(format!(
                    "a stochastic source needs N * T LP fractions and N values; got {} fractions, \
                     {} values, and T = {tt}",
                    y_lp.len(),
                    value.len()
                )));
            }
            if let Some(i) = y_lp.iter().position(|y| !y.is_finite()) {
                return Err(SchedulingError::InvalidInput(format!(
                    "stochastic LP fraction {i} is not finite"
                )));
            }
            Ok((
                expected_extraction_time(y_lp, tt),
                tt,
                None,
                value.to_vec(),
                lp_upper_bound,
                objective,
                seed,
            ))
        }
    }
}

/// Clusters expected extraction times into nested phases and applies the minimum mining and
/// pushback widths.
pub fn generate_schedule_phases(
    source: &PhaseSource,
    arcs: Vec<(u32, u32)>,
    tonnes: Option<Vec<f64>>,
    grid: &GridShape,
    settings: &PhaseSettings,
) -> Result<PhaseDesign> {
    let (tbar, tt, default_tonnes, value, v_lp, v_dbs, seed) = read_source(source)?;
    let n = tbar.len();
    let tonnes = match (tonnes, default_tonnes) {
        (Some(t), _) | (None, Some(t)) => t,
        (None, None) => {
            return Err(SchedulingError::InvalidInput(
                "a stochastic schedule carries no tonnes; pass them".into(),
            ));
        }
    };
    if tonnes.len() != n {
        return Err(SchedulingError::InvalidInput(format!(
            "tonnes has {} entries; the schedule has {n} blocks",
            tonnes.len()
        )));
    }
    if let Some(i) = tonnes.iter().position(|t| !(t.is_finite() && *t >= 0.0)) {
        return Err(SchedulingError::InvalidInput(format!(
            "tonnes[{i}] must be finite and >= 0"
        )));
    }
    let (wm, wpb) = (settings.min_mining_width_m, settings.min_pushback_width_m);
    if !(wm.is_finite() && wm > 0.0 && wpb.is_finite() && wpb > 0.0) {
        return Err(SchedulingError::InvalidInput(format!(
            "minimum widths must be finite and > 0; got {wm} and {wpb}"
        )));
    }
    if wpb < wm {
        return Err(SchedulingError::InvalidInput(format!(
            "min_pushback_width_m ({wpb}) must be at least min_mining_width_m ({wm})"
        )));
    }
    let (lo, hi) = settings.phase_tonnes_bounds;
    if !(lo.is_finite() && hi.is_finite() && lo >= 0.0 && hi > 0.0 && lo <= hi) {
        return Err(SchedulingError::InvalidInput(format!(
            "phase_tonnes_bounds must satisfy 0 <= lower <= upper; got ({lo}, {hi})"
        )));
    }
    let lay = layout(grid, n)?;
    let graph = PrecedenceGraph::from_arcs(n as u32, arcs.clone())?;
    let (order, _) = topo_order(&graph);

    // Quantize t_bar to 0.01 periods (halves up) and drop blocks the LP leaves unmined.
    let cutoff = tt as f64 + 0.5;
    let key: Vec<Option<i64>> = tbar
        .iter()
        .map(|&t| (t <= cutoff).then(|| (t * 100.0 + 0.5).floor() as i64))
        .collect();
    let mut levels: Vec<i64> = key.iter().flatten().copied().collect();
    levels.sort_unstable();
    levels.dedup();
    if levels.is_empty() {
        return Err(SchedulingError::InvalidInput(
            "no block has an expected extraction time inside the horizon".into(),
        ));
    }
    let k = match settings.num_phases {
        Some(0) => {
            return Err(SchedulingError::InvalidInput(
                "num_phases must be at least 1".into(),
            ));
        }
        Some(k) if k > levels.len() => {
            return Err(SchedulingError::InvalidInput(format!(
                "num_phases {k} exceeds the {} distinct expected extraction times",
                levels.len()
            )));
        }
        Some(k) => Some(k),
        None => None,
    };
    let mut masses = vec![0.0; levels.len()];
    let level_of = |kk: i64| levels.binary_search(&kk).expect("level exists");
    for i in 0..n {
        if let Some(kk) = key[i] {
            masses[level_of(kk)] += tonnes[i];
        }
    }
    let total: f64 = masses.iter().sum();
    let values: Vec<f64> = levels.iter().map(|&l| l as f64 / 100.0).collect();
    let split = |k: usize| {
        let mean = total / k as f64;
        cluster_1d(&values, &masses, k, lo * mean, hi * mean)
    };
    // Without num_phases, the most phases up to T whose tonnage bounds admit a split.
    let (k, (ends, clustering_cost)) = match k {
        Some(k) => (k, split(k)?),
        None => {
            let mut found = None;
            let mut last = None;
            for k in (1..=tt.min(levels.len())).rev() {
                match split(k) {
                    Ok(s) => {
                        found = Some((k, s));
                        break;
                    }
                    Err(e) => last = Some(e),
                }
            }
            match found {
                Some(f) => f,
                None => return Err(last.expect("at least one phase count was tried")),
            }
        }
    };
    let mut segment_of_level = vec![0usize; levels.len()];
    let mut start = 0;
    for (s, &e) in ends.iter().enumerate() {
        for l in start..e {
            segment_of_level[l] = s;
        }
        start = e;
    }
    let thresholds = ends.iter().map(|&e| values[e - 1]).collect();
    let assign = |segment_of_level: &[usize]| {
        let mut phase: Vec<i32> = key
            .iter()
            .map(|kk| kk.map_or(-1, |kk| segment_of_level[level_of(kk)] as i32))
            .collect();
        close_assignment(&mut phase, &graph, &order);
        phase
    };

    // Phase-bench NPV of a phase assignment: the mean over the source schedules, None when
    // one of those panel problems is infeasible or the source has no blocks.
    let bench_npv = |phase: &[i32]| -> Result<Option<f64>> {
        let PhaseSource::Schedules(runs) = *source else {
            return Ok(None);
        };
        let mut sum = 0.0;
        for s in runs {
            match phase_bench_npv(s, &arcs, phase, settings.bench_lag)? {
                Some(v) => sum += v,
                None => return Ok(None),
            }
        }
        Ok(Some(sum / runs.len() as f64))
    };

    // Phase-bench NPV of the clustered phases before the width rule, at K and K +/- 1.
    let undesigned = |kk: usize| -> Result<Option<f64>> {
        if kk == 0 || kk > levels.len() {
            return Ok(None);
        }
        let ends = match split(kk) {
            Ok((ends, _)) => ends,
            Err(_) => return Ok(None),
        };
        let mut seg = vec![0usize; levels.len()];
        let mut start = 0;
        for (s, &e) in ends.iter().enumerate() {
            seg[start..e].fill(s);
            start = e;
        }
        bench_npv(&assign(&seg))
    };
    let v_sd_undesigned = undesigned(k)?;
    let v_sd_undesigned_k_pm1 = (undesigned(k - 1)?, undesigned(k + 1)?);

    // Width deferral, phase by phase; repeat opening and closure to a fixed point so no
    // bench increment run stays narrower than the pushback width after closure drops blocks.
    let mut target = assign(&segment_of_level);
    let mut phase_id = vec![-1i32; n];
    let mut prev = vec![false; n];
    let mut deferred_tonnes = 0.0;
    let mut width_loss_tonnes = 0.0;
    let mut width_loss_value = 0.0;
    // Tonnage-weighted mean quantized t_bar of each clustered phase; past the last phase the
    // virtual period T + 1 of unmined blocks.
    let mu: Vec<f64> = (0..k)
        .map(|s| {
            let a = if s == 0 { 0 } else { ends[s - 1] };
            let (v, m) = (&values[a..ends[s]], &masses[a..ends[s]]);
            let w: f64 = m.iter().sum();
            if w > 0.0 {
                v.iter().zip(m).map(|(v, m)| v * m).sum::<f64>() / w
            } else {
                v.iter().sum::<f64>() / v.len() as f64
            }
        })
        .chain([tt as f64 + 1.0])
        .collect();
    let mut width_mip_optimal = settings.exact_width_mip.then_some(true);
    for ph in 0..k as i32 {
        let ring: Vec<bool> = target.iter().map(|&t| t == ph).collect();
        let mut cur_ring = ring.clone();
        let closed = loop {
            let keep = if settings.exact_width_mip {
                let (keep, optimal) = width_mip(
                    &cur_ring,
                    &prev,
                    &lay,
                    grid.size,
                    (wm, wpb),
                    &tonnes,
                    &tbar,
                    (mu[ph as usize], mu[ph as usize + 1]),
                    seed,
                )?;
                width_mip_optimal = Some(width_mip_optimal == Some(true) && optimal);
                keep
            } else {
                let pit: Vec<bool> = (0..n).map(|i| prev[i] || cur_ring[i]).collect();
                let open_pb = opening(&cur_ring, &lay, grid.size, wpb);
                let open_m = opening(&pit, &lay, grid.size, wm);
                (0..n)
                    .map(|i| cur_ring[i] && open_pb[i] && open_m[i])
                    .collect()
            };
            let mut closed: Vec<bool> = (0..n).map(|i| prev[i] || keep[i]).collect();
            for &u in &order {
                let i = u as usize;
                if closed[i] && graph.predecessors(u).iter().any(|&j| !closed[j as usize]) {
                    closed[i] = false;
                }
            }
            let next_ring: Vec<bool> = (0..n).map(|i| closed[i] && !prev[i]).collect();
            if next_ring == cur_ring {
                break closed;
            }
            cur_ring = next_ring;
        };
        for i in 0..n {
            if !ring[i] {
                continue;
            }
            if closed[i] {
                phase_id[i] = ph;
            } else {
                deferred_tonnes += tonnes[i];
                if ph + 1 < k as i32 {
                    target[i] = ph + 1;
                } else {
                    target[i] = -1;
                    width_loss_tonnes += tonnes[i];
                    width_loss_value += value[i];
                }
            }
        }
        prev = closed;
    }
    // Components of one increment share no arc, so the previous phases plus any union of
    // them stay precedence-closed, whatever order the sub-phases take.
    let comps = increment_components(&phase_id, k, &graph, &tonnes, &tbar);
    let empty_phases: Vec<usize> = (0..k).filter(|&ph| comps[ph].is_empty()).collect();
    if empty_phases.len() == k {
        return Err(SchedulingError::InvalidInput(format!(
            "the width rule (mining {wm} m, pushback {wpb} m) leaves no block in any of the {k} \
             phases; lower the widths"
        )));
    }
    let component_tonnes: Vec<Vec<f64>> = comps
        .iter()
        .map(|cs| {
            cs.iter()
                .map(|c| c.iter().map(|&i| tonnes[i]).sum())
                .collect()
        })
        .collect();
    let parent_phase: Vec<i32> = if settings.split_components {
        let mut parent = Vec::new();
        for (ph, cs) in comps.iter().enumerate() {
            for c in cs {
                let id = parent.len() as i32;
                for &i in c {
                    phase_id[i] = id;
                }
                parent.push(ph as i32);
            }
        }
        parent
    } else {
        // Drop the emptied phases and renumber the rest in order.
        let kept: Vec<i32> = (0..k as i32)
            .filter(|ph| !empty_phases.contains(&(*ph as usize)))
            .collect();
        let mut new_id = vec![-1i32; k];
        for (id, &ph) in kept.iter().enumerate() {
            new_id[ph as usize] = id as i32;
        }
        for p in phase_id.iter_mut().filter(|p| **p >= 0) {
            *p = new_id[*p as usize];
        }
        kept
    };
    let mut phase_tonnes = vec![0.0; parent_phase.len()];
    for i in 0..n {
        if phase_id[i] >= 0 {
            phase_tonnes[phase_id[i] as usize] += tonnes[i];
        }
    }
    Ok(PhaseDesign {
        phase_id,
        thresholds,
        num_phases: parent_phase.len(),
        phase_tonnes,
        parent_phase,
        component_tonnes,
        deferred_tonnes,
        width_loss_tonnes,
        width_loss_value,
        empty_phases,
        width_mip_optimal,
        clustering_cost,
        v_lp,
        v_dbs,
        v_sd_undesigned,
        v_sd_undesigned_k_pm1,
    })
}

#[cfg(test)]
mod tests {
    use super::cluster_1d;

    fn brute(values: &[f64], masses: &[f64], k: usize, lo: f64, hi: f64) -> f64 {
        let n = values.len();
        let mut best = f64::INFINITY;
        // Every choice of k - 1 cut positions among the n - 1 gaps.
        for mask in 0u32..(1 << (n - 1)) {
            if mask.count_ones() as usize != k - 1 {
                continue;
            }
            let mut cost = 0.0;
            let mut ok = true;
            let mut a = 0;
            for b in 1..=n {
                if b == n || mask & (1 << (b - 1)) != 0 {
                    let m: f64 = masses[a..b].iter().sum();
                    if m < lo || m > hi {
                        ok = false;
                    }
                    let mu = values[a..b]
                        .iter()
                        .zip(&masses[a..b])
                        .map(|(v, w)| v * w)
                        .sum::<f64>()
                        / m;
                    cost += values[a..b]
                        .iter()
                        .zip(&masses[a..b])
                        .map(|(v, w)| w * (v - mu).powi(2))
                        .sum::<f64>();
                    a = b;
                }
            }
            if ok {
                best = best.min(cost);
            }
        }
        best
    }

    #[test]
    fn dp_matches_enumeration() {
        let mut state = 7u64;
        let mut unit = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for trial in 0..40 {
            let n = 4 + trial % 9;
            let mut values: Vec<f64> = (0..n).map(|i| i as f64 + 0.5 * unit()).collect();
            values.sort_by(f64::total_cmp);
            let masses: Vec<f64> = (0..n).map(|_| 1.0 + 9.0 * unit()).collect();
            let k = 1 + trial % 4;
            let mean = masses.iter().sum::<f64>() / k as f64;
            let (lo, hi) = (0.5 * mean, 2.0 * mean);
            let want = brute(&values, &masses, k, lo, hi);
            match cluster_1d(&values, &masses, k, lo, hi) {
                Ok((_, cost)) => assert!(
                    (cost - want).abs() <= 1e-9 * want.max(1.0),
                    "trial {trial}: {cost} vs {want}"
                ),
                Err(_) => assert!(
                    want.is_infinite(),
                    "trial {trial}: DP infeasible, enumeration {want}"
                ),
            }
        }
    }
}
