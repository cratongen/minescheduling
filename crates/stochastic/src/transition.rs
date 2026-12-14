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

use std::collections::BTreeMap;

use minescheduling_core::memory::ensure_budget;
use minescheduling_core::{DestinationRule, Horizon, Result, SchedulingError, UNMINED};
use serde::{Deserialize, Serialize};

use crate::model::{DestinationStage, TargetRow, invalid};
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

fn residual(a: f64, b: f64) -> f64 {
    (a - b).abs() / a.abs().max(b.abs()).max(1.0)
}

impl TransitionStudy {
    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string(self).map_err(|e| invalid(format!("transition study to_json: {e}")))
    }

    pub fn from_json(text: &str) -> Result<Self> {
        serde_json::from_str(text).map_err(|e| invalid(format!("transition study from_json: {e}")))
    }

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
        let mut check = |what: String, a: f64, b: f64| -> Result<()> {
            let r = residual(a, b);
            worst = worst.max(r);
            if r > 1e-9 {
                return Err(fail(format!("{what}: {a} against {b}")));
            }
            Ok(())
        };
        for z in 0..w {
            for sc in 0..s {
                let k = z * s + sc;
                let parts = self.pit_tonnes[k]
                    + self.pillar_tonnes[k]
                    + self.stope_tonnes[k]
                    + self.other_tonnes[k];
                check(
                    format!("tonnes of the sets of candidate {z}"),
                    parts,
                    self.total_tonnes[k],
                )?;
                check(
                    format!("open-pit tonnes of candidate {z}"),
                    self.op_mined_tonnes[k],
                    self.pit_tonnes[k],
                )?;
                if self.ug_mined_tonnes[k] - self.stope_tonnes[k]
                    > 1e-9 * self.stope_tonnes[k].abs().max(1.0)
                {
                    return Err(fail(format!(
                        "candidate {z} mines {} underground tonnes from stopes of {}",
                        self.ug_mined_tonnes[k], self.stope_tonnes[k]
                    )));
                }
                for a in 0..q {
                    let j = (z * q + a) * s + sc;
                    let name = &self.attribute_names[a];
                    let parts = self.pit_metal[j]
                        + self.pillar_metal[j]
                        + self.stope_metal[j]
                        + self.other_metal[j];
                    check(
                        format!("{name:?} metal of the sets of candidate {z}"),
                        parts,
                        self.total_metal[j],
                    )?;
                    check(
                        format!("open-pit {name:?} metal of candidate {z}"),
                        self.op_mined_metal[j],
                        self.pit_metal[j],
                    )?;
                    if self.ug_mined_metal[j] - self.stope_metal[j]
                        > 1e-9 * self.stope_metal[j].abs().max(1.0)
                    {
                        return Err(fail(format!(
                            "candidate {z} mines more underground {name:?} metal than its stopes hold"
                        )));
                    }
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
                    format!("NPV of candidate {z} in scenario {sc}"),
                    self.npv_by_scenario[z * s + sc],
                    op_cash + ug_cash[sc] - self.transition_capital[z],
                )?;
                mean += self.probabilities[sc] * self.npv_by_scenario[z * s + sc];
            }
            check(
                format!("expected and scenario NPVs of candidate {z}"),
                mean,
                self.expected_npv[z],
            )?;
        }
        if (0..w).any(|z| self.expected_npv[z] > self.expected_npv[self.best]) {
            return Err(fail(format!("candidate {} is not the best", self.best)));
        }
        Ok(worst.max(sched_worst))
    }
}

/// Status of every stope for every candidate: designed, then removed when a block is in the pit
/// or the crown pillar, then removed when it needs a removed stope.
fn stope_status(inputs: &TransitionInputs, n: usize, w: usize, v: usize) -> Vec<i8> {
    let mut status = vec![STOPE_SCHEDULED; w * v];
    for z in 0..w {
        let st = &mut status[z * v..(z + 1) * v];
        if let Some(layout) = inputs.stope_layout {
            for (x, &d) in st.iter_mut().zip(&layout[z * v..(z + 1) * v]) {
                if !d {
                    *x = STOPE_NOT_DESIGNED;
                }
            }
        }
        for b in 0..n {
            let sv = inputs.stope_of_block[b];
            let shell = inputs.shell_of_block[b];
            let in_pit = shell >= 0 && shell as usize <= z;
            if sv >= 0
                && st[sv as usize] == STOPE_SCHEDULED
                && (in_pit || inputs.crown_pillar[z * n + b])
            {
                st[sv as usize] = STOPE_IN_PIT_OR_PILLAR;
            }
        }
        let mut changed = true;
        while changed {
            changed = false;
            for &(i, j) in inputs.stope_arcs {
                if st[i as usize] == STOPE_SCHEDULED && st[j as usize] != STOPE_SCHEDULED {
                    st[i as usize] = STOPE_CUT_OFF;
                    changed = true;
                }
            }
        }
    }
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
    if inputs.shell_of_block.len() != n {
        return Err(invalid(format!(
            "shell_of_block has {} values; there are {n} blocks",
            inputs.shell_of_block.len()
        )));
    }
    if let Some(b) = inputs.shell_of_block.iter().position(|&x| x < -1) {
        return Err(invalid(format!(
            "shell_of_block[{b}] = {} must be a shell index or -1",
            inputs.shell_of_block[b]
        )));
    }
    let w = inputs
        .shell_of_block
        .iter()
        .max()
        .map_or(0, |&m| (m + 1) as usize);
    if w == 0 {
        return Err(invalid("no block lies in a candidate shell"));
    }
    if !inputs.shell_of_block.contains(&0) {
        return Err(invalid("shell 0 holds no block, so candidate 0 has no pit"));
    }
    if inputs.crown_pillar.len() != w * n {
        return Err(invalid(format!(
            "crown_pillars has {} values; expected {w} candidates x {n} blocks",
            inputs.crown_pillar.len()
        )));
    }
    for (what, len) in [
        ("transition_capital", inputs.transition_capital.len()),
        ("transition_periods", inputs.transition_period.len()),
    ] {
        if len != w {
            return Err(invalid(format!(
                "{what} has {len} values; there are {w} candidate shells"
            )));
        }
    }
    if let Some(z) = inputs
        .transition_capital
        .iter()
        .position(|c| !(c.is_finite() && *c >= 0.0))
    {
        return Err(invalid(format!(
            "transition_capital[{z}] must be finite and >= 0; got {}",
            inputs.transition_capital[z]
        )));
    }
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
    if let Some(c) = inputs.block_cost
        && c.len() != n
    {
        return Err(invalid(format!(
            "block_cost has {} values; there are {n} blocks",
            c.len()
        )));
    }
    if inputs.stope_of_block.len() != n {
        return Err(invalid(format!(
            "stope_of_block has {} values; there are {n} blocks",
            inputs.stope_of_block.len()
        )));
    }
    if let Some(b) = inputs.stope_of_block.iter().position(|&x| x < -1) {
        return Err(invalid(format!(
            "stope_of_block[{b}] = {} must be a stope index or -1",
            inputs.stope_of_block[b]
        )));
    }
    let v = inputs
        .stope_of_block
        .iter()
        .max()
        .map_or(0, |&m| (m + 1).max(0) as usize);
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
    if let Some(l) = inputs.stope_lags
        && l.len() != inputs.stope_arcs.len()
    {
        return Err(invalid(format!(
            "stope_arc_lag_periods has {} entries; there are {} stope arcs",
            l.len(),
            inputs.stope_arcs.len()
        )));
    }
    if let Some(c) = inputs.stope_cost
        && c.len() != v
    {
        return Err(invalid(format!(
            "stope_cost has {} values; there are {v} stopes",
            c.len()
        )));
    }
    if let Some(l) = inputs.stope_layout
        && l.len() != w * v
    {
        return Err(invalid(format!(
            "stope_layouts has {} values; expected {w} candidates x {v} stopes",
            l.len()
        )));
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

    // One pass: the blocks of the deepest shell, the stope sums, and the set sums.
    let mut local = vec![u32::MAX; n];
    for (k, &b) in in_shell.iter().enumerate() {
        local[b as usize] = k as u32;
    }
    let mut sh_t = vec![0.0; ns * s];
    let mut sh_g = vec![0.0; q * ns * s];
    let mut st_t = vec![0.0; v * s];
    let mut st_m = vec![0.0; q * v * s];
    // Sets: 0 total, 1 pit, 2 pillar, 3 scheduled stopes, 4 other.
    let mut set_t = vec![0.0; 5 * w * s];
    let mut set_m = vec![0.0; 5 * w * q * s];
    stream(source, settings.chunk_units, &mut |view| {
        for u in 0..view.num_units {
            let b = view.first_unit + u;
            let sv = inputs.stope_of_block[b];
            for sc in 0..s {
                let t = view.tonnes(u, sc);
                if !(t.is_finite() && t >= 0.0) {
                    return Err(invalid(format!(
                        "tonnes of block {b} in scenario {sc} must be finite and >= 0; got {t}"
                    )));
                }
                for (a, name) in names.iter().enumerate() {
                    let g = view.attributes[a][u * s + sc];
                    if !(g.is_finite() && g >= 0.0) {
                        return Err(invalid(format!(
                            "attribute {name:?} of block {b} in scenario {sc} must be finite and >= 0; got {g}"
                        )));
                    }
                }
                let k = local[b];
                if k != u32::MAX {
                    let k = k as usize;
                    sh_t[k * s + sc] = t;
                    for a in 0..q {
                        sh_g[(a * ns + k) * s + sc] = view.attributes[a][u * s + sc];
                    }
                }
                if sv >= 0 {
                    let sv = sv as usize;
                    st_t[sv * s + sc] += t;
                    for a in 0..q {
                        st_m[(a * v + sv) * s + sc] += t * view.attributes[a][u * s + sc];
                    }
                }
                for z in 0..w {
                    let set = if shell[b] >= 0 && shell[b] as usize <= z {
                        1
                    } else if inputs.crown_pillar[z * n + b] {
                        2
                    } else if sv >= 0 && status[z * v + sv as usize] == STOPE_SCHEDULED {
                        3
                    } else {
                        4
                    };
                    for k in [0, set] {
                        set_t[(k * w + z) * s + sc] += t;
                        for a in 0..q {
                            set_m[((k * w + z) * q + a) * s + sc] +=
                                t * view.attributes[a][u * s + sc];
                        }
                    }
                }
            }
        }
        Ok(())
    })?;

    let rec = DestinationStage::Recourse;
    let no_domains = BTreeMap::new();
    let mut out = TransitionStudy {
        num_candidates: w,
        num_scenarios: s,
        num_stopes: v,
        attribute_names: names.clone(),
        probabilities: Vec::new(),
        transition_period: inputs.transition_period.to_vec(),
        transition_capital: inputs.transition_capital.to_vec(),
        op_value: Vec::with_capacity(w),
        ug_value: Vec::with_capacity(w),
        expected_npv: Vec::with_capacity(w),
        npv_by_scenario: vec![0.0; w * s],
        best: 0,
        stope_status: status.clone(),
        op_units: Vec::with_capacity(w),
        ug_units: Vec::with_capacity(w),
        op_schedules: Vec::with_capacity(w),
        ug_schedules: Vec::with_capacity(w),
        total_tonnes: set_t[..w * s].to_vec(),
        pit_tonnes: set_t[w * s..2 * w * s].to_vec(),
        pillar_tonnes: set_t[2 * w * s..3 * w * s].to_vec(),
        stope_tonnes: set_t[3 * w * s..4 * w * s].to_vec(),
        other_tonnes: set_t[4 * w * s..].to_vec(),
        total_metal: set_m[..w * q * s].to_vec(),
        pit_metal: set_m[w * q * s..2 * w * q * s].to_vec(),
        pillar_metal: set_m[2 * w * q * s..3 * w * q * s].to_vec(),
        stope_metal: set_m[3 * w * q * s..4 * w * q * s].to_vec(),
        other_metal: set_m[4 * w * q * s..].to_vec(),
        op_mined_tonnes: vec![0.0; w * s],
        ug_mined_tonnes: vec![0.0; w * s],
        op_mined_metal: vec![0.0; w * q * s],
        ug_mined_metal: vec![0.0; w * q * s],
    };
    for z in 0..w {
        let u = inputs.transition_period[z];

        // Open pit: every block of shell z, mined in the periods before u.
        let units: Vec<u32> = in_shell
            .iter()
            .copied()
            .filter(|&b| shell[b as usize] as usize <= z)
            .collect();
        let m = units.len();
        let mut pos = vec![u32::MAX; n];
        for (k, &b) in units.iter().enumerate() {
            pos[b as usize] = k as u32;
        }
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
        let attrs: Vec<(String, &[f64])> = names
            .iter()
            .cloned()
            .zip(g_z.iter().map(Vec::as_slice))
            .collect();
        let src = DenseRealizations::new(m, s, &t_z, attrs, None)?;
        let op = schedule_with(
            &src,
            scenario_probabilities,
            &arcs,
            None,
            &h_op,
            dests,
            &rows_op,
            &[],
            None,
            rec,
            &no_domains,
            None,
            &[],
            settings,
            &UnitTerms {
                cost: cost.as_deref(),
                earliest: None,
                mine_all: true,
            },
        )?;
        mined(
            &op.period,
            &t_z,
            &g_z,
            s,
            z,
            q,
            &mut out.op_mined_tonnes,
            &mut out.op_mined_metal,
        );

        // Underground: the scheduled stopes, from period u on.
        let stopes: Vec<u32> = (0..v as u32)
            .filter(|&j| status[z * v + j as usize] == STOPE_SCHEDULED)
            .collect();
        let ug = if stopes.is_empty() {
            None
        } else {
            let m = stopes.len();
            let mut pos = vec![u32::MAX; v];
            for (k, &j) in stopes.iter().enumerate() {
                pos[j as usize] = k as u32;
            }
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
            let mut arcs = Vec::new();
            let mut lags = Vec::new();
            for (e, &(i, j)) in inputs.stope_arcs.iter().enumerate() {
                if pos[i as usize] != u32::MAX {
                    // A scheduled stope needs only scheduled stopes (see stope_status).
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
            let attrs: Vec<(String, &[f64])> = names
                .iter()
                .cloned()
                .zip(g_u.iter().map(Vec::as_slice))
                .collect();
            let src = DenseRealizations::new(m, s, &t_u, attrs, None)?;
            let ug = schedule_with(
                &src,
                scenario_probabilities,
                &arcs,
                inputs.stope_lags.map(|_| lags.as_slice()),
                horizon,
                dests,
                &rows_ug,
                &[],
                None,
                rec,
                &no_domains,
                None,
                &[],
                settings,
                &UnitTerms {
                    cost: cost.as_deref(),
                    earliest: Some(&earliest),
                    mine_all: false,
                },
            )?;
            mined(
                &ug.period,
                &t_u,
                &g_u,
                s,
                z,
                q,
                &mut out.ug_mined_tonnes,
                &mut out.ug_mined_metal,
            );
            Some(ug)
        };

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
