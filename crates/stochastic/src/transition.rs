//! Open-pit to underground transition depth over nested shells (MacNeil and Dimitrakopoulos
//! in AASMP ch. 37; the scenario loop of AASMP ch. 19).
//!
//! Each nested shell `z` is a candidate transition pit. Its blocks form an open-pit schedule
//! over the periods before the transition period `u_z`, with every block mined. The stopes of
//! the layout of `z` that touch neither the pit nor the crown pillar of `z`, and need no stope
//! that does, form an underground schedule from `u_z` on. Both are two-stage stochastic
//! schedules over the same realizations, and the candidate is worth
//! `E[NPV_OP] + E[NPV_UG] - C_z`, where each expectation is the schedule's objective (discounted
//! cash flow net of the risk-discounted deviation penalties) and `C_z` the transition capital.
//! The study returns that value per candidate, its value per realization, and the tonnes and
//! metal of the pit, crown pillar, stope, and remaining block sets.

use std::collections::{BTreeMap, VecDeque};

use minescheduling_core::balance::rel_err;
use minescheduling_core::error::{check_all_nonneg, check_len, invalid};
use minescheduling_core::memory::ensure_budget;
use minescheduling_core::{DestinationRule, Horizon, Result, SchedulingError, UNMINED, impl_json};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::model::{DestinationStage, TargetRow};
use crate::schedule::{StochasticSchedule, StochasticSettings, UnitTerms, schedule_with};
use crate::store::{ChunkedRealizationSource, DenseRealizations, stream};

/// Stope status codes of `TransitionStudy::stope_status`.
pub const STOPE_NOT_DESIGNED: i8 = -1;
pub const STOPE_SCHEDULED: i8 = 0;
pub const STOPE_IN_PIT_OR_PILLAR: i8 = 1;
pub const STOPE_CUT_OFF: i8 = 2;

/// Blocks, nested shells, crown pillars, and stopes of a transition study. `N` blocks are the
/// units of the realization source; `W` candidates are the shells `0..W`; `V` stopes are the
/// ids `0..V` of `stope_of_block`.
pub struct TransitionInputs<'a> {
    /// Smallest shell that holds each block, -1 for none; the pit of candidate `z` is every
    /// block with `0 <= shell <= z`.
    pub shell_of_block: &'a [i32],
    /// Crown pillar blocks of each candidate at `z * N + b`.
    pub crown_pillar: &'a [bool],
    /// Transition capital of each candidate, subtracted as given.
    pub transition_capital: &'a [f64],
    /// First underground period of each candidate; the open pit has the periods before it.
    pub transition_period: &'a [usize],
    /// Slope precedence: `(i, j)` means block `i` needs block `j` mined in the same or an
    /// earlier period.
    pub block_arcs: &'a [(u32, u32)],
    /// Undiscounted cost of mining each block, whatever its destination.
    pub block_cost: Option<&'a [f64]>,
    /// Stope of each block, -1 for none.
    pub stope_of_block: &'a [i32],
    /// Stope sequence: `(i, j)` means stope `i` needs stope `j`, finish-to-start with
    /// `stope_lags` and in the same or an earlier period without them.
    pub stope_arcs: &'a [(u32, u32)],
    pub stope_lags: Option<&'a [u32]>,
    /// Undiscounted cost of each stope (development, drilling, extraction, and fill).
    pub stope_cost: Option<&'a [f64]>,
    /// Stopes designed for each candidate at `z * V + v`; None designs every stope for all.
    pub stope_layout: Option<&'a [bool]>,
}

/// Value of every candidate transition depth and the bookkeeping behind it. Arrays per
/// candidate and scenario are `z * S + s`; per candidate, attribute, and scenario
/// `(z * Q + q) * S + s`; per candidate and stope `z * V + v`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TransitionStudy {
    pub num_candidates: usize,
    pub num_scenarios: usize,
    pub num_stopes: usize,
    pub attribute_names: Vec<String>,
    pub probabilities: Vec<f64>,
    pub transition_period: Vec<usize>,
    pub transition_capital: Vec<f64>,
    /// Objectives of the open-pit and underground schedules (0 without a stope to schedule).
    pub op_value: Vec<f64>,
    pub ug_value: Vec<f64>,
    /// `op_value + ug_value - transition_capital`.
    pub expected_npv: Vec<f64>,
    /// Cash flow net of penalties over both schedules, less the capital, per scenario.
    pub npv_by_scenario: Vec<f64>,
    /// Candidate of highest `expected_npv`, the shallowest on a tie.
    pub best: usize,
    /// `STOPE_*` code of each stope for each candidate.
    pub stope_status: Vec<i8>,
    /// Block ids of the open-pit units and stope ids of the underground units, in unit order.
    pub op_units: Vec<Vec<u32>>,
    pub ug_units: Vec<Vec<u32>>,
    pub op_schedules: Vec<StochasticSchedule>,
    pub ug_schedules: Vec<Option<StochasticSchedule>>,
    /// Tonnes of every block, of the pit, of the crown pillar, of the blocks of the scheduled
    /// stopes, and of the other blocks.
    pub total_tonnes: Vec<f64>,
    pub pit_tonnes: Vec<f64>,
    pub pillar_tonnes: Vec<f64>,
    pub stope_tonnes: Vec<f64>,
    pub other_tonnes: Vec<f64>,
    /// `tonnes * attribute` of the same sets.
    pub total_metal: Vec<f64>,
    pub pit_metal: Vec<f64>,
    pub pillar_metal: Vec<f64>,
    pub stope_metal: Vec<f64>,
    pub other_metal: Vec<f64>,
    /// Tonnes and `tonnes * attribute` of the units each schedule mines.
    pub op_mined_tonnes: Vec<f64>,
    pub ug_mined_tonnes: Vec<f64>,
    pub op_mined_metal: Vec<f64>,
    pub ug_mined_metal: Vec<f64>,
}

impl_json!(TransitionStudy, "transition study");

impl TransitionStudy {
    /// Rechecks the study: per candidate and scenario, the pit, crown pillar, stope, and other
    /// sets add up to every block in tonnes and in each attribute's metal; the open-pit schedule
    /// mines the whole pit before the transition period; the underground schedule mines no
    /// more than the scheduled stopes hold, from the transition period on; every schedule
    /// passes its own check; the values add up; and `best` is the highest. Returns the largest
    /// relative residual.
    pub fn verify(&self) -> Result<f64> {
        let (w, s, q) = (
            self.num_candidates,
            self.num_scenarios,
            self.attribute_names.len(),
        );
        let fail = |m: String| SchedulingError::SolverError(format!("transition study: {m}"));
        let mut worst: f64 = 0.0;
        let mut sched_worst: f64 = 0.0;
        let check = |worst: &mut f64, what: String, a: f64, b: f64| -> Result<()> {
            if !a.is_finite() || !b.is_finite() {
                return Err(fail(format!("{what}: non-finite value ({a} against {b})")));
            }
            let r = rel_err(a, b);
            if !r.is_finite() || r > 1e-9 {
                return Err(fail(format!("{what}: {a} against {b}")));
            }
            *worst = worst.max(r);
            Ok(())
        };
        let check_sets = |worst: &mut f64,
                          label: &str,
                          z: usize,
                          total: f64,
                          sets: [f64; 4],
                          op: f64,
                          ug: f64|
         -> Result<()> {
            let [pit, pillar, stope, other] = sets;
            if sets.iter().any(|v| !v.is_finite()) {
                return Err(fail(format!(
                    "{label} of the sets of candidate {z} contains a non-finite value"
                )));
            }
            check(
                worst,
                format!("{label} of the sets of candidate {z}"),
                pit + pillar + stope + other,
                total,
            )?;
            check(worst, format!("open-pit {label} of candidate {z}"), op, pit)?;
            if !ug.is_finite() || !stope.is_finite() || ug - stope > 1e-9 * stope.abs().max(1.0) {
                return Err(fail(format!(
                    "candidate {z} mines {ug} underground {label} from stopes of {stope}"
                )));
            }
            Ok(())
        };
        for z in 0..w {
            for sc in 0..s {
                let k = z * s + sc;
                check_sets(
                    &mut worst,
                    "tonnes",
                    z,
                    self.total_tonnes[k],
                    [
                        self.pit_tonnes[k],
                        self.pillar_tonnes[k],
                        self.stope_tonnes[k],
                        self.other_tonnes[k],
                    ],
                    self.op_mined_tonnes[k],
                    self.ug_mined_tonnes[k],
                )?;
                for a in 0..q {
                    let j = (z * q + a) * s + sc;
                    check_sets(
                        &mut worst,
                        &format!("{:?} metal", self.attribute_names[a]),
                        z,
                        self.total_metal[j],
                        [
                            self.pit_metal[j],
                            self.pillar_metal[j],
                            self.stope_metal[j],
                            self.other_metal[j],
                        ],
                        self.op_mined_metal[j],
                        self.ug_mined_metal[j],
                    )?;
                }
            }
            let u = self.transition_period[z];
            let op = &self.op_schedules[z];
            sched_worst = sched_worst.max(op.verify()?);
            if op.period.iter().any(|&p| p < 0 || p as usize >= u) {
                return Err(fail(format!(
                    "the open pit of candidate {z} leaves a block unmined or mines one at or after period {u}"
                )));
            }
            let mut ug_cash = vec![0.0; s];
            if let Some(ug) = &self.ug_schedules[z] {
                sched_worst = sched_worst.max(ug.verify()?);
                if ug.period.iter().any(|&p| p != UNMINED && (p as usize) < u) {
                    return Err(fail(format!(
                        "candidate {z} mines a stope before its transition period {u}"
                    )));
                }
                for (sc, c) in ug_cash.iter_mut().enumerate() {
                    *c = (0..ug.num_periods())
                        .map(|t| ug.period_cash_flow[t * s + sc])
                        .sum();
                }
            }
            check(
                &mut worst,
                format!("expected NPV of candidate {z}"),
                self.expected_npv[z],
                self.op_value[z] + self.ug_value[z] - self.transition_capital[z],
            )?;
            let mut mean = 0.0;
            for sc in 0..s {
                let op_cash: f64 = (0..op.num_periods())
                    .map(|t| op.period_cash_flow[t * s + sc])
                    .sum();
                check(
                    &mut worst,
                    format!("NPV of candidate {z} in scenario {sc}"),
                    self.npv_by_scenario[z * s + sc],
                    op_cash + ug_cash[sc] - self.transition_capital[z],
                )?;
                mean += self.probabilities[sc] * self.npv_by_scenario[z * s + sc];
            }
            check(
                &mut worst,
                format!("expected and scenario NPVs of candidate {z}"),
                mean,
                self.expected_npv[z],
            )?;
        }
        if w > 0
            && (self.best >= w
                || !self.expected_npv[self.best].is_finite()
                || (0..w).any(|z| {
                    !self.expected_npv[z].is_finite()
                        || self.expected_npv[z] > self.expected_npv[self.best]
                }))
        {
            return Err(fail(format!("candidate {} is not the best", self.best)));
        }
        Ok(worst.max(sched_worst))
    }
}

/// Status of every stope for every candidate: designed, then removed when a block is in the pit
/// or the crown pillar, then removed when it needs a removed stope via O(V + |E|) reverse-CSR BFS.
fn stope_status(inputs: &TransitionInputs, n: usize, w: usize, v: usize) -> Vec<i8> {
    if v == 0 {
        return Vec::new();
    }
    // Build reverse adjacency CSR `j -> list of i` where `(i, j)` means `i` needs `j`.
    let mut rev_start = vec![0usize; v + 1];
    for &(_, j) in inputs.stope_arcs {
        rev_start[j as usize + 1] += 1;
    }
    for j in 0..v {
        rev_start[j + 1] += rev_start[j];
    }
    let mut at = rev_start.clone();
    let mut rev_edges = vec![0u32; inputs.stope_arcs.len()];
    for &(i, j) in inputs.stope_arcs {
        let ju = j as usize;
        rev_edges[at[ju]] = i;
        at[ju] += 1;
    }

    // Precompute smallest shell touching each stope so pit-exclusion is O(V) per candidate
    // instead of O(N) per candidate.
    let mut stope_min_shell = vec![i32::MAX; v];
    for b in 0..n {
        let sv = inputs.stope_of_block[b];
        let sh = inputs.shell_of_block[b];
        if sv >= 0 && sh >= 0 {
            let su = sv as usize;
            if sh < stope_min_shell[su] {
                stope_min_shell[su] = sh;
            }
        }
    }

    let mut status = vec![STOPE_SCHEDULED; w * v];
    status
        .par_chunks_exact_mut(v)
        .enumerate()
        .for_each(|(z, st)| {
            if let Some(layout) = inputs.stope_layout {
                for (x, &d) in st.iter_mut().zip(&layout[z * v..(z + 1) * v]) {
                    if !d {
                        *x = STOPE_NOT_DESIGNED;
                    }
                }
            }
            for sv in 0..v {
                if st[sv] == STOPE_SCHEDULED && stope_min_shell[sv] <= z as i32 {
                    st[sv] = STOPE_IN_PIT_OR_PILLAR;
                }
            }
            let pillar_z = &inputs.crown_pillar[z * n..(z + 1) * n];
            for (b, &in_pillar) in pillar_z.iter().enumerate() {
                if in_pillar {
                    let sv = inputs.stope_of_block[b];
                    if sv >= 0 && st[sv as usize] == STOPE_SCHEDULED {
                        st[sv as usize] = STOPE_IN_PIT_OR_PILLAR;
                    }
                }
            }
            let mut queue = VecDeque::new();
            for (sv, &code) in st.iter().enumerate() {
                if code != STOPE_SCHEDULED {
                    queue.push_back(sv as u32);
                }
            }
            while let Some(j) = queue.pop_front() {
                let ju = j as usize;
                for &i in &rev_edges[rev_start[ju]..rev_start[ju + 1]] {
                    let iu = i as usize;
                    if st[iu] == STOPE_SCHEDULED {
                        st[iu] = STOPE_CUT_OFF;
                        queue.push_back(i);
                    }
                }
            }
        });
    status
}

fn check_rows(rows: &[TargetRow], tt: usize, what: &str) -> Result<()> {
    for row in rows {
        if row.smooth {
            return Err(invalid(format!(
                "{what} target row {:?} is smooth; the transition study takes bounded rows only",
                row.name
            )));
        }
        for side in [&row.lower, &row.upper].into_iter().flatten() {
            if side.len() != tt {
                return Err(invalid(format!(
                    "{what} target row {:?} has {} periods; the horizon has {tt}",
                    row.name,
                    side.len()
                )));
            }
        }
    }
    Ok(())
}

/// `row` with the bounds of the periods `keep` accepts and `len` periods.
fn masked_row(row: &TargetRow, len: usize, keep: impl Fn(usize) -> bool) -> Result<TargetRow> {
    let cut = |side: &Option<Vec<Option<f64>>>| {
        side.as_ref().map(|v| {
            (0..len)
                .map(|t| if keep(t) { v[t] } else { None })
                .collect()
        })
    };
    TargetRow::new(
        row.name.clone(),
        row.kind.clone(),
        cut(&row.lower),
        cut(&row.upper),
        row.shortfall_penalty,
        row.surplus_penalty,
        row.auto_penalty_weight,
        false,
    )
}

fn validate(inputs: &TransitionInputs, n: usize, tt: usize) -> Result<(usize, usize)> {
    let check_ids = |ids: &[i32], name: &str, what: &str| -> Result<usize> {
        check_len(ids.len(), n, name)?;
        if let Some(b) = ids.iter().position(|&x| x < -1) {
            return Err(invalid(format!(
                "{name}[{b}] = {} must be a {what} index or -1",
                ids[b]
            )));
        }
        Ok(ids.iter().max().map_or(0, |&m| (m + 1).max(0) as usize))
    };
    let w = check_ids(inputs.shell_of_block, "shell_of_block", "shell")?;
    if w == 0 {
        return Err(invalid("no block lies in a candidate shell"));
    }
    if !inputs.shell_of_block.contains(&0) {
        return Err(invalid("shell 0 holds no block, so candidate 0 has no pit"));
    }
    check_len(inputs.crown_pillar.len(), w * n, "crown_pillars")?;
    check_len(inputs.transition_capital.len(), w, "transition_capital")?;
    check_len(inputs.transition_period.len(), w, "transition_periods")?;
    check_all_nonneg(inputs.transition_capital, "transition_capital")?;
    if let Some(z) = inputs
        .transition_period
        .iter()
        .position(|&u| u == 0 || u >= tt)
    {
        return Err(invalid(format!(
            "transition_periods[{z}] = {} must leave the open pit and the underground at least one period each: 1 <= u < {tt}",
            inputs.transition_period[z]
        )));
    }
    for z in 0..w {
        if let Some(b) = (0..n).find(|&b| {
            let sh = inputs.shell_of_block[b];
            inputs.crown_pillar[z * n + b] && sh >= 0 && sh as usize <= z
        }) {
            return Err(invalid(format!(
                "block {b} is in both the pit and the crown pillar of candidate {z}"
            )));
        }
    }
    for &(i, j) in inputs.block_arcs {
        if i as usize >= n || j as usize >= n {
            return Err(invalid(format!(
                "precedence arc ({i}, {j}) names a block outside [0, {n})"
            )));
        }
        let (si, sj) = (
            inputs.shell_of_block[i as usize],
            inputs.shell_of_block[j as usize],
        );
        if si >= 0 && (sj < 0 || sj > si) {
            return Err(invalid(format!(
                "shell {si} is not closed under precedence: block {i} needs block {j}, which is outside it"
            )));
        }
    }
    if let Some(c) = inputs.block_cost {
        check_len(c.len(), n, "block_cost")?;
    }
    let v = check_ids(inputs.stope_of_block, "stope_of_block", "stope")?;
    let mut size = vec![0usize; v];
    for &sv in inputs.stope_of_block {
        if sv >= 0 {
            size[sv as usize] += 1;
        }
    }
    if let Some(k) = size.iter().position(|&c| c == 0) {
        return Err(invalid(format!(
            "stope {k} has no block; number the stopes 0..{v} without gaps"
        )));
    }
    for &(i, j) in inputs.stope_arcs {
        if i as usize >= v || j as usize >= v {
            return Err(invalid(format!(
                "stope arc ({i}, {j}) names a stope outside [0, {v})"
            )));
        }
    }
    if let Some(l) = inputs.stope_lags {
        check_len(l.len(), inputs.stope_arcs.len(), "stope_arc_lag_periods")?;
    }
    if let Some(c) = inputs.stope_cost {
        check_len(c.len(), v, "stope_cost")?;
    }
    if let Some(l) = inputs.stope_layout {
        check_len(l.len(), w * v, "stope_layouts")?;
    }
    Ok((w, v))
}

/// Schedules every candidate transition depth; see the module documentation.
/// `op_rows` and `ug_rows` span the whole horizon: the open-pit rows apply in the periods
/// before each candidate's transition period and the underground rows from it on.
pub fn optimize_transition_depth(
    source: &dyn ChunkedRealizationSource,
    scenario_probabilities: Option<&[f64]>,
    inputs: &TransitionInputs,
    horizon: &Horizon,
    dests: &[DestinationRule],
    op_rows: &[TargetRow],
    ug_rows: &[TargetRow],
    settings: &StochasticSettings,
) -> Result<TransitionStudy> {
    let (n, s) = (source.num_units(), source.num_scenarios());
    let tt = horizon.num_periods();
    if n == 0 || s == 0 {
        return Err(invalid(
            "the study needs at least one block and one scenario",
        ));
    }
    let (w, v) = validate(inputs, n, tt)?;
    check_rows(op_rows, tt, "open-pit")?;
    check_rows(ug_rows, tt, "underground")?;
    let names = source.attribute_names().to_vec();
    let q = names.len();
    let status = stope_status(inputs, n, w, v);
    let shell = inputs.shell_of_block;
    let in_shell: Vec<u32> = (0..n as u32).filter(|&b| shell[b as usize] >= 0).collect();
    let ns = in_shell.len();
    ensure_budget(
        ((ns + v) * s * (1 + q) * 2 + 5 * w * s * (1 + q) + w * v) as u64 * 8,
        settings.max_memory_bytes,
        "the transition study",
    )?;

    // One pass: parallel min-index validation, deepest-shell blocks, stope sums, and O(N + W)
    // shell/pillar sums accumulated scenario-parallel.
    let index_map = |cap: usize, ids: &[u32]| {
        let mut map = vec![u32::MAX; cap];
        for (k, &id) in ids.iter().enumerate() {
            map[id as usize] = k as u32;
        }
        map
    };
    let local = index_map(n, &in_shell);

    // Sparse CSR `block b -> candidate z indices where crown_pillar[z * n + b] is true`.
    let mut pil_start = vec![0usize; n + 1];
    for z in 0..w {
        let row = &inputs.crown_pillar[z * n..(z + 1) * n];
        for (b, &flag) in row.iter().enumerate() {
            if flag {
                pil_start[b + 1] += 1;
            }
        }
    }
    for b in 0..n {
        pil_start[b + 1] += pil_start[b];
    }
    let mut pil_at = pil_start.clone();
    let mut pil_zs = vec![0u32; pil_start[n]];
    for z in 0..w {
        let row = &inputs.crown_pillar[z * n..(z + 1) * n];
        for (b, &flag) in row.iter().enumerate() {
            if flag {
                pil_zs[pil_at[b]] = z as u32;
                pil_at[b] += 1;
            }
        }
    }

    // Scenario-major accumulators during streaming.
    let mut sh_t_s = vec![0.0; s * ns];
    let mut sh_g_s = vec![0.0; s * q * ns];
    let mut st_t_s = vec![0.0; s * v];
    let mut st_m_s = vec![0.0; s * q * v];
    let mut tot_t_s = vec![0.0; s];
    let mut tot_m_s = vec![0.0; s * q];
    let mut by_sh_t_s = vec![0.0; s * w];
    let mut by_sh_m_s = vec![0.0; s * w * q];
    let mut pil_t_s = vec![0.0; s * w];
    let mut pil_m_s = vec![0.0; s * w * q];

    #[derive(Clone, Copy)]
    enum BadVal {
        Tonnes(f64),
        Attr(usize, f64),
    }

    #[cold]
    #[inline(never)]
    fn format_bad_block(b: usize, sc: usize, bad: BadVal, names: &[String]) -> SchedulingError {
        match bad {
            BadVal::Tonnes(val) => invalid(format!(
                "tonnes of block {b} in scenario {sc} must be finite and >= 0; got {val}"
            )),
            BadVal::Attr(a, val) => invalid(format!(
                "attribute {:?} of block {b} in scenario {sc} must be finite and >= 0; got {val}",
                names[a]
            )),
        }
    }

    stream(source, settings.chunk_units, &mut |view| {
        let nu = view.num_units;
        let first = view.first_unit;
        let per_scenario_tonnes = view.tonnes.len() != nu;

        // Parallel min-index validation across blocks with zero `format!()` on valid data.
        let check_u = |u: usize| -> Option<((usize, usize, usize), BadVal)> {
            let base = u * s;
            for sc in 0..s {
                let idx = base + sc;
                let t = if per_scenario_tonnes {
                    view.tonnes[idx]
                } else {
                    view.tonnes[u]
                };
                if !(t >= 0.0 && t.is_finite()) {
                    return Some(((u, sc, 0), BadVal::Tonnes(t)));
                }
                for a in 0..q {
                    let val = view.attributes[a][idx];
                    if !(val >= 0.0 && val.is_finite()) {
                        return Some(((u, sc, 1 + a), BadVal::Attr(a, val)));
                    }
                }
            }
            None
        };
        let bad = if nu * s >= 512 {
            (0..nu)
                .into_par_iter()
                .filter_map(check_u)
                .reduce_with(|a, b| if a.0 <= b.0 { a } else { b })
        } else {
            (0..nu).find_map(check_u)
        };
        if let Some(((u, sc, _), kind)) = bad {
            return Err(format_bad_block(first + u, sc, kind, &names));
        }

        // Scenario-parallel O(nu) accumulation (safe even when `v == 0`, `ns == 0`, or `q == 0`).
        fn split_sc_mut<T>(slice: &mut [T], chunk_len: usize, s: usize) -> Vec<&mut [T]> {
            if chunk_len == 0 {
                (0..s).map(|_| &mut [][..]).collect()
            } else {
                slice.chunks_exact_mut(chunk_len).collect()
            }
        }
        let mut sh_t_chunks = split_sc_mut(&mut sh_t_s, ns, s);
        let mut sh_g_chunks = split_sc_mut(&mut sh_g_s, q * ns, s);
        let mut st_t_chunks = split_sc_mut(&mut st_t_s, v, s);
        let mut st_m_chunks = split_sc_mut(&mut st_m_s, q * v, s);
        let tot_t_chunks = tot_t_s.par_iter_mut();
        let mut tot_m_chunks = split_sc_mut(&mut tot_m_s, q, s);
        let mut by_sh_t_chunks = split_sc_mut(&mut by_sh_t_s, w, s);
        let mut by_sh_m_chunks = split_sc_mut(&mut by_sh_m_s, w * q, s);
        let mut pil_t_chunks = split_sc_mut(&mut pil_t_s, w, s);
        let mut pil_m_chunks = split_sc_mut(&mut pil_m_s, w * q, s);

        let local_ref = local.as_slice();
        let pil_start_ref = pil_start.as_slice();
        let pil_zs_ref = pil_zs.as_slice();
        let stope_of_block = inputs.stope_of_block;

        sh_t_chunks
            .par_iter_mut()
            .zip(sh_g_chunks.par_iter_mut())
            .zip(st_t_chunks.par_iter_mut())
            .zip(st_m_chunks.par_iter_mut())
            .zip(tot_t_chunks)
            .zip(tot_m_chunks.par_iter_mut())
            .zip(by_sh_t_chunks.par_iter_mut())
            .zip(by_sh_m_chunks.par_iter_mut())
            .zip(pil_t_chunks.par_iter_mut())
            .zip(pil_m_chunks.par_iter_mut())
            .enumerate()
            .for_each(
                |(
                    sc,
                    (
                        (
                            (
                                (
                                    (((((sh_t_c, sh_g_c), st_t_c), st_m_c), tot_t_c), tot_m_c),
                                    by_sh_t_c,
                                ),
                                by_sh_m_c,
                            ),
                            pil_t_c,
                        ),
                        pil_m_c,
                    ),
                )| {
                    for u in 0..nu {
                        let b = first + u;
                        let idx = u * s + sc;
                        let t = if per_scenario_tonnes {
                            view.tonnes[idx]
                        } else {
                            view.tonnes[u]
                        };
                        *tot_t_c += t;
                        for a in 0..q {
                            tot_m_c[a] += t * view.attributes[a][idx];
                        }
                        let k = local_ref[b];
                        if k != u32::MAX {
                            let ku = k as usize;
                            sh_t_c[ku] = t;
                            for a in 0..q {
                                sh_g_c[a * ns + ku] = view.attributes[a][idx];
                            }
                            let sh = shell[b] as usize;
                            by_sh_t_c[sh] += t;
                            for a in 0..q {
                                by_sh_m_c[sh * q + a] += t * view.attributes[a][idx];
                            }
                        }
                        let sv = stope_of_block[b];
                        if sv >= 0 {
                            let svu = sv as usize;
                            st_t_c[svu] += t;
                            for a in 0..q {
                                st_m_c[a * v + svu] += t * view.attributes[a][idx];
                            }
                        }
                        let p0 = pil_start_ref[b];
                        let p1 = pil_start_ref[b + 1];
                        if p0 < p1 {
                            for &z in &pil_zs_ref[p0..p1] {
                                let zu = z as usize;
                                pil_t_c[zu] += t;
                                for a in 0..q {
                                    pil_m_c[zu * q + a] += t * view.attributes[a][idx];
                                }
                            }
                        }
                    }
                },
            );
        Ok(())
    })?;

    // Transpose shell & stope sums to block/stope-major arrays.
    let mut sh_t = vec![0.0; ns * s];
    let mut sh_g = vec![0.0; q * ns * s];
    for k in 0..ns {
        for sc in 0..s {
            sh_t[k * s + sc] = sh_t_s[sc * ns + k];
            for a in 0..q {
                sh_g[(a * ns + k) * s + sc] = sh_g_s[sc * q * ns + a * ns + k];
            }
        }
    }
    let mut st_t = vec![0.0; v * s];
    let mut st_m = vec![0.0; q * v * s];
    for sv in 0..v {
        for sc in 0..s {
            st_t[sv * s + sc] = st_t_s[sc * v + sv];
            for a in 0..q {
                st_m[(a * v + sv) * s + sc] = st_m_s[sc * q * v + a * v + sv];
            }
        }
    }

    // Assemble the 5 candidate set sums in O(W * (V + S * Q)) via shell prefix sums.
    let mut total_tonnes = vec![0.0; w * s];
    let mut pit_tonnes = vec![0.0; w * s];
    let mut pillar_tonnes = vec![0.0; w * s];
    let mut stope_tonnes = vec![0.0; w * s];
    let mut other_tonnes = vec![0.0; w * s];
    let mut total_metal = vec![0.0; w * q * s];
    let mut pit_metal = vec![0.0; w * q * s];
    let mut pillar_metal = vec![0.0; w * q * s];
    let mut stope_metal = vec![0.0; w * q * s];
    let mut other_metal = vec![0.0; w * q * s];

    for sc in 0..s {
        let tot_t = tot_t_s[sc];
        let mut cum_pit_t = 0.0;
        let mut cum_pit_m = vec![0.0; q];
        for z in 0..w {
            cum_pit_t += by_sh_t_s[sc * w + z];
            let pil_t = pil_t_s[sc * w + z];
            let mut st_sum_t = 0.0;
            for sv in 0..v {
                if status[z * v + sv] == STOPE_SCHEDULED {
                    st_sum_t += st_t_s[sc * v + sv];
                }
            }
            let idx = z * s + sc;
            total_tonnes[idx] = tot_t;
            pit_tonnes[idx] = cum_pit_t;
            pillar_tonnes[idx] = pil_t;
            stope_tonnes[idx] = st_sum_t;
            other_tonnes[idx] = (tot_t - (cum_pit_t + pil_t + st_sum_t)).max(0.0);

            for a in 0..q {
                let tot_m = tot_m_s[sc * q + a];
                cum_pit_m[a] += by_sh_m_s[(sc * w + z) * q + a];
                let pil_m = pil_m_s[(sc * w + z) * q + a];
                let mut st_sum_m = 0.0;
                for sv in 0..v {
                    if status[z * v + sv] == STOPE_SCHEDULED {
                        st_sum_m += st_m_s[sc * q * v + a * v + sv];
                    }
                }
                let midx = (z * q + a) * s + sc;
                total_metal[midx] = tot_m;
                pit_metal[midx] = cum_pit_m[a];
                pillar_metal[midx] = pil_m;
                stope_metal[midx] = st_sum_m;
                other_metal[midx] = (tot_m - (cum_pit_m[a] + pil_m + st_sum_m)).max(0.0);
            }
        }
    }

    let no_domains = BTreeMap::new();
    let run_sub_local = |m: usize,
                         t_sub: &[f64],
                         g_sub: &[Vec<f64>],
                         arcs: &[(u32, u32)],
                         lags: Option<&[u32]>,
                         h: &Horizon,
                         rows: &[TargetRow],
                         terms: &UnitTerms|
     -> Result<(StochasticSchedule, Vec<f64>, Vec<f64>)> {
        let attrs: Vec<(String, &[f64])> = names
            .iter()
            .cloned()
            .zip(g_sub.iter().map(Vec::as_slice))
            .collect();
        let src = DenseRealizations::new(m, s, t_sub, attrs, None)?;
        let sched = schedule_with(
            &src,
            scenario_probabilities,
            arcs,
            lags,
            h,
            dests,
            rows,
            &[],
            None,
            DestinationStage::Recourse,
            &no_domains,
            None,
            &[],
            settings,
            terms,
        )?;
        let mut out_t = vec![0.0; s];
        let mut out_m = vec![0.0; q * s];
        mined(&sched.period, t_sub, g_sub, s, 0, q, &mut out_t, &mut out_m);
        Ok((sched, out_t, out_m))
    };

    // Build all `2 * W` independent `(z, OP)` and `(z, UG)` tasks and execute in parallel.
    enum TaskOut {
        Op {
            z: usize,
            units: Vec<u32>,
            sched: StochasticSchedule,
            mined_t: Vec<f64>,
            mined_m: Vec<f64>,
        },
        Ug {
            z: usize,
            stopes: Vec<u32>,
            sched: Option<StochasticSchedule>,
            mined_t: Vec<f64>,
            mined_m: Vec<f64>,
        },
    }

    let tasks: Vec<(usize, bool)> = (0..w).flat_map(|z| [(z, false), (z, true)]).collect();
    let task_results: Vec<TaskOut> = tasks
        .into_par_iter()
        .map(|(z, is_ug)| -> Result<TaskOut> {
            let u = inputs.transition_period[z];
            if !is_ug {
                // Open pit: every block of shell z, mined in the periods before u.
                let units: Vec<u32> = in_shell
                    .iter()
                    .copied()
                    .filter(|&b| shell[b as usize] as usize <= z)
                    .collect();
                let m = units.len();
                let pos = index_map(n, &units);
                let mut t_z = Vec::with_capacity(m * s);
                let mut g_z = vec![Vec::with_capacity(m * s); q];
                for &b in &units {
                    let k = local[b as usize] as usize;
                    t_z.extend_from_slice(&sh_t[k * s..(k + 1) * s]);
                    for a in 0..q {
                        g_z[a].extend_from_slice(&sh_g[(a * ns + k) * s..(a * ns + k + 1) * s]);
                    }
                }
                let arcs: Vec<(u32, u32)> = inputs
                    .block_arcs
                    .iter()
                    .filter(|&&(i, _)| pos[i as usize] != u32::MAX)
                    .map(|&(i, j)| (pos[i as usize], pos[j as usize]))
                    .collect();
                let cost: Option<Vec<f64>> = inputs
                    .block_cost
                    .map(|c| units.iter().map(|&b| c[b as usize]).collect());
                let h_op = Horizon::new(
                    horizon.period_years[..u].to_vec(),
                    horizon.discount_rate,
                    Some(horizon.geological_risk_rate),
                    Some(horizon.labels[..u].to_vec()),
                )?;
                let rows_op = op_rows
                    .iter()
                    .map(|r| masked_row(r, u, |_| true))
                    .collect::<Result<Vec<_>>>()?;
                let (sched, mined_t, mined_m) = run_sub_local(
                    m,
                    &t_z,
                    &g_z,
                    &arcs,
                    None,
                    &h_op,
                    &rows_op,
                    &UnitTerms {
                        cost: cost.as_deref(),
                        earliest: None,
                        mine_all: true,
                    },
                )?;
                Ok(TaskOut::Op {
                    z,
                    units,
                    sched,
                    mined_t,
                    mined_m,
                })
            } else {
                // Underground: the scheduled stopes, from period u on.
                let stopes: Vec<u32> = (0..v as u32)
                    .filter(|&j| status[z * v + j as usize] == STOPE_SCHEDULED)
                    .collect();
                if stopes.is_empty() {
                    return Ok(TaskOut::Ug {
                        z,
                        stopes,
                        sched: None,
                        mined_t: vec![0.0; s],
                        mined_m: vec![0.0; q * s],
                    });
                }
                let m = stopes.len();
                let pos = index_map(v, &stopes);
                let mut t_u = Vec::with_capacity(m * s);
                let mut g_u = vec![Vec::with_capacity(m * s); q];
                for &j in &stopes {
                    let j = j as usize;
                    for sc in 0..s {
                        let t = st_t[j * s + sc];
                        t_u.push(t);
                        for a in 0..q {
                            let metal = st_m[(a * v + j) * s + sc];
                            g_u[a].push(if t > 0.0 { metal / t } else { 0.0 });
                        }
                    }
                }
                let (mut arcs, mut lags) = (Vec::new(), Vec::new());
                for (e, &(i, j)) in inputs.stope_arcs.iter().enumerate() {
                    if pos[i as usize] != u32::MAX {
                        arcs.push((pos[i as usize], pos[j as usize]));
                        if let Some(l) = inputs.stope_lags {
                            lags.push(l[e]);
                        }
                    }
                }
                let cost: Option<Vec<f64>> = inputs
                    .stope_cost
                    .map(|c| stopes.iter().map(|&j| c[j as usize]).collect());
                let rows_ug = ug_rows
                    .iter()
                    .map(|r| masked_row(r, tt, |t| t >= u))
                    .collect::<Result<Vec<_>>>()?;
                let earliest = vec![u; m];
                let (sched, mined_t, mined_m) = run_sub_local(
                    m,
                    &t_u,
                    &g_u,
                    &arcs,
                    inputs.stope_lags.map(|_| lags.as_slice()),
                    horizon,
                    &rows_ug,
                    &UnitTerms {
                        cost: cost.as_deref(),
                        earliest: Some(&earliest),
                        mine_all: false,
                    },
                )?;
                Ok(TaskOut::Ug {
                    z,
                    stopes,
                    sched: Some(sched),
                    mined_t,
                    mined_m,
                })
            }
        })
        .collect::<Result<Vec<_>>>()?;

    let mut op_slots: Vec<Option<(Vec<u32>, StochasticSchedule, Vec<f64>, Vec<f64>)>> =
        (0..w).map(|_| None).collect();
    let mut ug_slots: Vec<Option<(Vec<u32>, Option<StochasticSchedule>, Vec<f64>, Vec<f64>)>> =
        (0..w).map(|_| None).collect();
    for res in task_results {
        match res {
            TaskOut::Op {
                z,
                units,
                sched,
                mined_t,
                mined_m,
            } => op_slots[z] = Some((units, sched, mined_t, mined_m)),
            TaskOut::Ug {
                z,
                stopes,
                sched,
                mined_t,
                mined_m,
            } => ug_slots[z] = Some((stopes, sched, mined_t, mined_m)),
        }
    }

    let mut out = TransitionStudy {
        num_candidates: w,
        num_scenarios: s,
        num_stopes: v,
        attribute_names: names,
        probabilities: Vec::new(),
        transition_period: inputs.transition_period.to_vec(),
        transition_capital: inputs.transition_capital.to_vec(),
        op_value: Vec::with_capacity(w),
        ug_value: Vec::with_capacity(w),
        expected_npv: Vec::with_capacity(w),
        npv_by_scenario: vec![0.0; w * s],
        best: 0,
        stope_status: status,
        op_units: Vec::with_capacity(w),
        ug_units: Vec::with_capacity(w),
        op_schedules: Vec::with_capacity(w),
        ug_schedules: Vec::with_capacity(w),
        total_tonnes,
        pit_tonnes,
        pillar_tonnes,
        stope_tonnes,
        other_tonnes,
        total_metal,
        pit_metal,
        pillar_metal,
        stope_metal,
        other_metal,
        op_mined_tonnes: vec![0.0; w * s],
        ug_mined_tonnes: vec![0.0; w * s],
        op_mined_metal: vec![0.0; w * q * s],
        ug_mined_metal: vec![0.0; w * q * s],
    };

    for z in 0..w {
        let (units, op, op_t, op_m) = op_slots[z].take().expect("op task present");
        let (stopes, ug, ug_t, ug_m) = ug_slots[z].take().expect("ug task present");
        out.op_mined_tonnes[z * s..(z + 1) * s].copy_from_slice(&op_t);
        out.ug_mined_tonnes[z * s..(z + 1) * s].copy_from_slice(&ug_t);
        out.op_mined_metal[z * q * s..(z + 1) * q * s].copy_from_slice(&op_m);
        out.ug_mined_metal[z * q * s..(z + 1) * q * s].copy_from_slice(&ug_m);

        let capital = inputs.transition_capital[z];
        let ug_value = ug.as_ref().map_or(0.0, |g| g.objective);
        for sc in 0..s {
            let mut cash = -capital;
            for sched in std::iter::once(&op).chain(ug.as_ref()) {
                for t in 0..sched.num_periods() {
                    cash += sched.period_cash_flow[t * s + sc];
                }
            }
            out.npv_by_scenario[z * s + sc] = cash;
        }
        if z == 0 {
            out.probabilities.clone_from(&op.probabilities);
        }
        out.op_value.push(op.objective);
        out.ug_value.push(ug_value);
        out.expected_npv.push(op.objective + ug_value - capital);
        out.op_units.push(units);
        out.ug_units.push(stopes);
        out.op_schedules.push(op);
        out.ug_schedules.push(ug);
    }
    out.best = (0..w).fold(0, |best, z| {
        if out.expected_npv[z] > out.expected_npv[best] {
            z
        } else {
            best
        }
    });
    Ok(out)
}

/// Adds the tonnes and metal of the mined units of one schedule to candidate `z`.
fn mined(
    period: &[i32],
    tonnes: &[f64],
    grades: &[Vec<f64>],
    s: usize,
    z: usize,
    q: usize,
    out_t: &mut [f64],
    out_m: &mut [f64],
) {
    for (i, &p) in period.iter().enumerate() {
        if p < 0 {
            continue;
        }
        for sc in 0..s {
            let t = tonnes[i * s + sc];
            out_t[z * s + sc] += t;
            for a in 0..q {
                out_m[(z * q + a) * s + sc] += t * grades[a][i * s + sc];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use minescheduling_core::DestinationKind;

    /// Values of the KB check `literature/kb/scheduling-extensions/py/test_op_ug_transition.py`
    /// (mining-kb), printed by its exact enumeration: open pit, underground, and net per shell.
    const KB: [(f64, f64, f64); 3] = [
        (262.1818181818182, 624.4554480585149, 626.637266240333),
        (391.5454545454545, 454.76391934194, 706.3093738873945),
        (323.9534184823441, 145.41800657724906, 379.37142505959315),
    ];

    struct Toy {
        tonnes: Vec<f64>,
        au: Vec<f64>,
        shell: Vec<i32>,
        pillar: Vec<bool>,
        stope: Vec<i32>,
        layout: Vec<bool>,
        block_cost: Vec<f64>,
        stope_cost: Vec<f64>,
    }

    /// The KB toy: six pit blocks in three nested shells and the six stopes A to F (one block
    /// each). Shell 0 has the four-stope layout A to D; the deeper shells share all six, and
    /// their crown pillars take A and B (shell 1) and A, B, C, and E (shell 2).
    fn toy() -> Toy {
        let grades: [[f64; 3]; 12] = [
            [2.2, 2.0, 2.4],
            [2.0, 2.1, 1.9],
            [2.6, 2.5, 2.7],
            [0.2, 0.2, 0.2],
            [0.1, 0.1, 0.1],
            [0.1, 0.1, 0.1],
            [3.0, 2.8, 3.2],
            [2.9, 3.1, 2.7],
            [3.1, 3.0, 2.9],
            [2.8, 2.9, 3.0],
            [2.9, 3.1, 2.8],
            [3.2, 3.0, 3.1],
        ];
        let mut pillar = vec![false; 3 * 12];
        for (z, blocks) in [(1, &[6, 7][..]), (2, &[6, 7, 8, 10][..])] {
            for &b in blocks {
                pillar[z * 12 + b] = true;
            }
        }
        let mut layout = vec![true; 3 * 6];
        layout[4] = false;
        layout[5] = false;
        let r: f64 = 1.1;
        let mc = 10.0 + 5.0 / r.powf(0.5) + 12.0 / r.powf(0.75) + 8.0 / r.powf(1.25);
        Toy {
            tonnes: vec![1.0; 12],
            au: grades.iter().flatten().copied().collect(),
            shell: vec![0, 0, 1, 1, 2, 2, -1, -1, -1, -1, -1, -1],
            pillar,
            stope: vec![-1, -1, -1, -1, -1, -1, 0, 1, 2, 3, 4, 5],
            layout,
            block_cost: vec![
                15.0, 18.0, 22.0, 22.0, 35.0, 35.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            stope_cost: vec![mc; 6],
        }
    }

    fn rows(prefix: &str, grade: f64, cap: f64) -> Vec<TargetRow> {
        let both = |x: f64| Some(vec![Some(x); 4]);
        vec![
            TargetRow::new(
                format!("{prefix}_ore"),
                "ore_tonnes:mill".into(),
                both(1.5),
                both(1.5),
                Some(10.0),
                Some(10.0),
                None,
                false,
            )
            .unwrap(),
            TargetRow::new(
                format!("{prefix}_grade"),
                "grade:mill:au".into(),
                both(grade),
                both(grade),
                Some(5.0),
                Some(5.0),
                None,
                false,
            )
            .unwrap(),
            TargetRow::new(
                format!("{prefix}_capacity"),
                "total_tonnes".into(),
                None,
                both(cap),
                None,
                Some(1e6),
                None,
                false,
            )
            .unwrap(),
        ]
    }

    fn run(c: &Toy, exact_threshold: usize) -> TransitionStudy {
        let src =
            DenseRealizations::new(12, 3, &c.tonnes, vec![("au".into(), &c.au)], None).unwrap();
        let dests = vec![
            DestinationRule::new(
                "mill".into(),
                DestinationKind::Mill,
                Some("au".into()),
                0.9,
                100.0,
                25.0,
                0.0,
            )
            .unwrap(),
            DestinationRule::new(
                "waste".into(),
                DestinationKind::Waste,
                None,
                1.0,
                0.0,
                0.0,
                0.0,
            )
            .unwrap(),
        ];
        let horizon = Horizon::new(vec![1.0; 4], 0.1, Some(0.0), None).unwrap();
        let inputs = TransitionInputs {
            shell_of_block: &c.shell,
            crown_pillar: &c.pillar,
            transition_capital: &[260.0, 140.0, 90.0],
            transition_period: &[1, 2, 3],
            block_arcs: &[(1, 0), (2, 1), (3, 0), (4, 2), (4, 3), (5, 3)],
            block_cost: Some(&c.block_cost),
            stope_of_block: &c.stope,
            // B after A and C, D after B and C: no two adjacent stopes in one period, and the
            // two neighbours of C in different periods (the backfill exposure cap).
            stope_arcs: &[(1, 0), (1, 2), (3, 1), (3, 2), (4, 2), (4, 5)],
            stope_lags: Some(&[0; 6]),
            stope_cost: Some(&c.stope_cost),
            stope_layout: Some(&c.layout),
        };
        let settings = StochasticSettings {
            exact_threshold,
            ..Default::default()
        };
        optimize_transition_depth(
            &src,
            None,
            &inputs,
            &horizon,
            &dests,
            &rows("op", 2.2, 2.5),
            &rows("ug", 3.0, 2.0),
            &settings,
        )
        .unwrap()
    }

    #[test]
    fn toy_matches_the_kb_check() {
        let c = toy();
        let study = run(&c, 2000);
        for z in 0..3 {
            assert_eq!(study.op_schedules[z].method, "exact");
            let (op, ug, net) = KB[z];
            assert!(
                (study.op_value[z] - op).abs() < 1e-6,
                "{z}: {}",
                study.op_value[z]
            );
            assert!(
                (study.ug_value[z] - ug).abs() < 1e-6,
                "{z}: {}",
                study.ug_value[z]
            );
            assert!((study.expected_npv[z] - net).abs() < 1e-6, "{z}");
        }
        assert_eq!(study.best, 1);
        assert_eq!(
            study.stope_status,
            vec![0, 0, 0, 0, -1, -1, 1, 1, 0, 2, 0, 0, 1, 1, 1, 2, 1, 0]
        );
        study.verify().unwrap();
        let back = TransitionStudy::from_json(&study.to_json().unwrap()).unwrap();
        assert_eq!(back, study);
    }

    #[test]
    fn forced_extraction_holds_on_the_decomposition_path() {
        let c = toy();
        let exact = run(&c, 2000);
        let heuristic = run(&c, 0);
        heuristic.verify().unwrap();
        for z in 0..3 {
            let op = &heuristic.op_schedules[z];
            assert_eq!(op.method, "heuristic");
            assert!(op.period.iter().all(|&p| p >= 0));
            // The certified bound of the forced relaxation covers the exact optimum.
            let ub = op.lp_upper_bound.unwrap();
            assert!(
                ub + 1e-6 >= exact.op_value[z],
                "{z}: {ub} < {}",
                exact.op_value[z]
            );
            assert!(op.objective <= exact.op_value[z] + 1e-6);
        }
    }

    #[test]
    fn rejects_a_pillar_inside_the_pit_and_an_open_shell() {
        let mut c = toy();
        c.pillar[2 * 12] = true;
        let src =
            DenseRealizations::new(12, 3, &c.tonnes, vec![("au".into(), &c.au)], None).unwrap();
        let horizon = Horizon::new(vec![1.0; 4], 0.1, None, None).unwrap();
        let mut inputs = TransitionInputs {
            shell_of_block: &c.shell,
            crown_pillar: &c.pillar,
            transition_capital: &[0.0; 3],
            transition_period: &[1, 2, 3],
            block_arcs: &[],
            block_cost: None,
            stope_of_block: &c.stope,
            stope_arcs: &[],
            stope_lags: None,
            stope_cost: None,
            stope_layout: None,
        };
        let go = |inputs: &TransitionInputs| {
            optimize_transition_depth(
                &src,
                None,
                inputs,
                &horizon,
                &[],
                &[],
                &[],
                &StochasticSettings::default(),
            )
            .unwrap_err()
            .to_string()
        };
        assert!(go(&inputs).contains("both the pit and the crown pillar"));
        let ok_pillar = vec![false; 36];
        inputs.crown_pillar = &ok_pillar;
        inputs.block_arcs = &[(0, 2)];
        assert!(go(&inputs).contains("not closed"));
    }
}
