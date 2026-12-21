//! Target rows, the CVaR configuration, and the per-scenario evaluation of each unit.

use std::collections::BTreeMap;
use std::mem::MaybeUninit;

use mineplanning_core::NeumaierSum;
use minescheduling_core::economics::{check_destinations, tie_order};
use minescheduling_core::error::{check_finite, check_nonneg, check_pos, invalid};
use minescheduling_core::{DestinationRule, Horizon, Result, SchedulingError, impl_json};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::stockpile::Pile;
use crate::store::{ChunkedRealizationSource, RealizationChunkView, RoutedView, stream};

pub(crate) const NONE: usize = usize::MAX;

/// What a target row measures in each period and scenario.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TargetKind {
    /// Rock tonnes mined.
    TotalTonnes,
    /// Tonnes routed to the named destination.
    OreTonnes(String),
    /// Contained metal (`tonnes * attribute`) routed to processing destinations.
    Metal(String),
    /// Head grade of `attribute` at the named destination, linearized: the row bounds
    /// `sum tonnes * (grade - G)` at the grade bound `G`.
    Grade {
        destination: String,
        attribute: String,
    },
    /// `tonnes * attribute` of the units mined, or only of those routed to `destination`.
    Attribute {
        attribute: String,
        destination: Option<String>,
    },
}

impl TargetKind {
    pub fn parse(kind: &str) -> Result<Self> {
        if kind == "total_tonnes" {
            return Ok(Self::TotalTonnes);
        }
        if let Some(d) = kind.strip_prefix("ore_tonnes:")
            && !d.is_empty()
        {
            return Ok(Self::OreTonnes(d.to_string()));
        }
        if let Some(a) = kind.strip_prefix("metal:")
            && !a.is_empty()
            && !a.contains(':')
        {
            return Ok(Self::Metal(a.to_string()));
        }
        if let Some(rest) = kind.strip_prefix("grade:")
            && let Some((d, a)) = rest.split_once(':')
            && !d.is_empty()
            && !a.is_empty()
        {
            return Ok(Self::Grade {
                destination: d.to_string(),
                attribute: a.to_string(),
            });
        }
        if let Some(rest) = kind.strip_prefix("attribute:") {
            let (a, d) = match rest.split_once(':') {
                Some((a, d)) => (a, Some(d)),
                None => (rest, None),
            };
            if !a.is_empty() && d.is_none_or(|d| !d.is_empty()) {
                return Ok(Self::Attribute {
                    attribute: a.to_string(),
                    destination: d.map(str::to_string),
                });
            }
        }
        Err(invalid(format!(
            "target kind {kind:?} is not \"total_tonnes\", \"ore_tonnes:<destination>\", \"metal:<attribute>\", \"grade:<destination>:<attribute>\", or \"attribute:<attribute>[:<destination>]\""
        )))
    }
}

/// A soft periodic target: surplus above `upper` and shortfall below `lower` cost a penalty
/// per unit, discounted by the geological-risk factor of the period. A `smooth` row has no
/// bounds: from the second period on, the rise of its quantity over the period before is the
/// surplus and the fall is the shortfall.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TargetRow {
    pub name: String,
    pub kind: String,
    pub lower: Option<Vec<Option<f64>>>,
    pub upper: Option<Vec<Option<f64>>>,
    pub shortfall_penalty: Option<f64>,
    pub surplus_penalty: Option<f64>,
    pub auto_penalty_weight: Option<f64>,
    #[serde(default)]
    pub smooth: bool,
}

impl TargetRow {
    pub fn new(
        name: String,
        kind: String,
        lower: Option<Vec<Option<f64>>>,
        upper: Option<Vec<Option<f64>>>,
        shortfall_penalty: Option<f64>,
        surplus_penalty: Option<f64>,
        auto_penalty_weight: Option<f64>,
        smooth: bool,
    ) -> Result<Self> {
        let out = Self {
            name,
            kind,
            lower,
            upper,
            shortfall_penalty,
            surplus_penalty,
            auto_penalty_weight,
            smooth,
        };
        out.validate()?;
        Ok(out)
    }

    fn validate(&self) -> Result<()> {
        let name = &self.name;
        if name.is_empty() {
            return Err(invalid("a target row needs a non-empty name"));
        }
        let parsed = TargetKind::parse(&self.kind)?;
        if self.smooth {
            if matches!(parsed, TargetKind::Grade { .. }) {
                return Err(invalid(format!(
                    "target row {name:?} is a grade row, which cannot be smooth"
                )));
            }
            if self.lower.is_some() || self.upper.is_some() {
                return Err(invalid(format!(
                    "smooth target row {name:?} takes no lower or upper bounds"
                )));
            }
            if self.shortfall_penalty.is_none() && self.surplus_penalty.is_none() {
                return Err(invalid(format!(
                    "smooth target row {name:?} needs shortfall_penalty or surplus_penalty"
                )));
            }
        } else if self.lower.is_none() && self.upper.is_none() {
            return Err(invalid(format!(
                "target row {name:?} needs lower or upper bounds"
            )));
        }
        if let (Some(l), Some(u)) = (&self.lower, &self.upper) {
            if l.len() != u.len() {
                return Err(invalid(format!(
                    "target row {name:?} has {} lower and {} upper bounds",
                    l.len(),
                    u.len()
                )));
            }
            for (t, (l, u)) in l.iter().zip(u).enumerate() {
                if let (Some(l), Some(u)) = (l, u)
                    && l > u
                {
                    return Err(invalid(format!(
                        "target row {name:?} in period {t} has lower {l} above upper {u}"
                    )));
                }
            }
        }
        for (what, side) in [("lower", &self.lower), ("upper", &self.upper)] {
            for (t, v) in side.iter().flatten().enumerate() {
                if let Some(v) = v {
                    check_nonneg(*v, &format!("target row {name:?} {what}[{t}]"))?;
                }
            }
        }
        for (what, v) in [
            ("shortfall_penalty", self.shortfall_penalty),
            ("surplus_penalty", self.surplus_penalty),
        ] {
            if let Some(v) = v {
                check_nonneg(v, &format!("target row {name:?} {what}"))?;
            }
        }
        if let Some(w) = self.auto_penalty_weight {
            check_pos(w, &format!("target row {name:?} auto_penalty_weight"))?;
        }
        Ok(())
    }

    pub fn parsed_kind(&self) -> TargetKind {
        TargetKind::parse(&self.kind).expect("validated in new")
    }

    fn periods(&self) -> usize {
        self.lower
            .as_ref()
            .or(self.upper.as_ref())
            .map_or(0, Vec::len)
    }

    fn bound(&self, upper: bool, t: usize) -> Option<f64> {
        let side = if upper { &self.upper } else { &self.lower };
        side.as_ref().and_then(|v| v[t])
    }
}

impl_json!(TargetRow, "TargetRow", TargetRow::validate);

/// Lower-tail CVaR of period cash flow: an objective weight and optional per-period floors.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PeriodCvar {
    pub alpha: f64,
    pub weight: f64,
    pub floor_per_period: Option<Vec<Option<f64>>>,
}

impl PeriodCvar {
    pub fn new(
        alpha: f64,
        weight: f64,
        floor_per_period: Option<Vec<Option<f64>>>,
    ) -> Result<Self> {
        let out = Self {
            alpha,
            weight,
            floor_per_period,
        };
        out.validate()?;
        Ok(out)
    }

    fn validate(&self) -> Result<()> {
        if !(self.alpha.is_finite() && self.alpha > 0.0 && self.alpha <= 1.0) {
            return Err(invalid(format!(
                "CVaR alpha must lie in (0, 1]; got {}",
                self.alpha
            )));
        }
        if !(self.weight.is_finite() && (0.0..1.0).contains(&self.weight)) {
            return Err(invalid(format!(
                "CVaR weight must lie in [0, 1); got {}",
                self.weight
            )));
        }
        for (t, v) in self.floor_per_period.iter().flatten().enumerate() {
            if let Some(v) = v {
                check_finite(*v, &format!("CVaR floor[{t}]"))?;
            }
        }
        Ok(())
    }
}

impl_json!(PeriodCvar, "PeriodCvarConfig", PeriodCvar::validate);

/// When the destination of a mined unit is decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DestinationStage {
    /// Grade control sees each realization and routes to its best destination.
    Recourse,
    /// One destination per unit, best in expectation, for every realization.
    FirstStage,
    /// Schedule with recourse and also report the value of recourse information.
    Both,
}

impl DestinationStage {
    pub fn parse(stage: &str) -> Result<Self> {
        match stage {
            "recourse" => Ok(Self::Recourse),
            "first_stage" => Ok(Self::FirstStage),
            "both" => Ok(Self::Both),
            other => Err(invalid(format!(
                "destination_stage {other:?} is not \"recourse\", \"first_stage\", or \"both\""
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Recourse => "recourse",
            Self::FirstStage => "first_stage",
            Self::Both => "both",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Measure {
    Tonnes,
    Dest(usize),
    Metal(usize),
    Grade(usize, usize),
    /// Attribute, and the destination the units must reach (any when None).
    Attr(usize, Option<usize>),
}

/// Precomputed branchless parameters for a destination's undiscounted value per tonne,
/// matching `DestinationRule::value` to 0 ULP.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DestAffine {
    pub attr: usize,
    pub recovery: f64,
    pub net_price: f64,
    pub proc_cost: f64,
    pub mining_cost: f64,
    pub intercept: f64,
    pub processing: bool,
}

impl DestAffine {
    #[inline]
    pub fn from_rule(d: &DestinationRule, attr: Option<usize>) -> Self {
        if d.kind.is_processing() {
            Self {
                attr: attr.unwrap_or(NONE),
                recovery: d.recovery,
                net_price: d.net_price,
                proc_cost: d.processing_cost_per_t,
                mining_cost: d.mining_cost_per_t,
                intercept: -d.processing_cost_per_t - d.mining_cost_per_t,
                processing: true,
            }
        } else {
            Self {
                attr: NONE,
                recovery: 0.0,
                net_price: 0.0,
                proc_cost: d.processing_cost_per_t,
                mining_cost: d.mining_cost_per_t,
                intercept: -(d.mining_cost_per_t + d.processing_cost_per_t),
                processing: false,
            }
        }
    }

    #[inline(always)]
    pub fn value(self, tonnes: f64, grade: f64) -> f64 {
        if tonnes == 0.0 {
            0.0
        } else if self.attr != NONE {
            tonnes * (grade * self.recovery * self.net_price - self.proc_cost - self.mining_cost)
        } else {
            tonnes * self.intercept
        }
    }
}

/// Flat lookup table replacing `BTreeMap<i32, Vec<bool>>` in hot per-scenario loops.
/// Uses a `u64` bitmask whenever `D <= 64`, with a direct table for dense codes (`0..=4096`)
/// and a sorted slice fallback for sparse codes.
pub(crate) enum DomainLut {
    Empty,
    Dense64 { table: Vec<u64>, all: u64 },
    Sparse64 { entries: Vec<(i32, u64)>, all: u64 },
    Wide { entries: Vec<(i32, Vec<bool>)> },
}

impl DomainLut {
    pub fn build(allowed: &BTreeMap<i32, Vec<bool>>, nd: usize) -> Self {
        if allowed.is_empty() {
            return Self::Empty;
        }
        if nd <= 64 {
            let all = if nd == 64 { u64::MAX } else { (1u64 << nd) - 1 };
            let to_mask = |v: &[bool]| -> u64 {
                let mut m = 0u64;
                for (d, &ok) in v.iter().enumerate() {
                    if ok {
                        m |= 1u64 << d;
                    }
                }
                m
            };
            let min_code = *allowed.keys().next().unwrap();
            let max_code = *allowed.keys().next_back().unwrap();
            if min_code >= 0 && max_code <= 4096 {
                let mut table = vec![all; max_code as usize + 1];
                for (&code, v) in allowed {
                    table[code as usize] = to_mask(v);
                }
                Self::Dense64 { table, all }
            } else {
                let entries = allowed
                    .iter()
                    .map(|(&code, v)| (code, to_mask(v)))
                    .collect();
                Self::Sparse64 { entries, all }
            }
        } else {
            let entries = allowed.iter().map(|(&code, v)| (code, v.clone())).collect();
            Self::Wide { entries }
        }
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    #[inline(always)]
    pub fn all_mask(&self, nd: usize) -> u64 {
        if nd >= 64 { u64::MAX } else { (1u64 << nd) - 1 }
    }

    /// Returns the `u64` allowed-destination bitmask for `code`. Only valid when `nd <= 64`.
    #[inline(always)]
    pub fn mask_u64(&self, code: i32, all: u64) -> u64 {
        match self {
            Self::Empty => all,
            Self::Dense64 { table, all } => {
                if (code as u32) < table.len() as u32 {
                    table[code as usize]
                } else {
                    *all
                }
            }
            Self::Sparse64 { entries, all } => match entries.binary_search_by_key(&code, |e| e.0) {
                Ok(i) => entries[i].1,
                Err(_) => *all,
            },
            Self::Wide { .. } => unreachable!("mask_u64 requires nd <= 64"),
        }
    }

    #[inline]
    pub fn wide_mask(&self, code: i32) -> Option<&[bool]> {
        match self {
            Self::Wide { entries } => entries
                .binary_search_by_key(&code, |e| e.0)
                .ok()
                .map(|i| entries[i].1.as_slice()),
            _ => None,
        }
    }

    /// True iff `code` allows every destination listed in `dests` (`dests_mask` for `nd <= 64`).
    #[inline(always)]
    pub fn allows_all(&self, code: i32, nd: usize, dests_mask: u64, dests: &[usize]) -> bool {
        match self {
            Self::Empty => true,
            Self::Dense64 { .. } | Self::Sparse64 { .. } => {
                let m = self.mask_u64(code, self.all_mask(nd));
                (m & dests_mask) == dests_mask
            }
            Self::Wide { .. } => self
                .wide_mask(code)
                .is_none_or(|m| dests.iter().all(|&d| m[d])),
        }
    }
}

/// Controls whether `Model::unit` computes `first_stage_dest()` when `stage != FirstStage`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChunkMode {
    /// Scheduling passes (`prepare`, `bz`, `search`, `exact`, `relaxation`): skip
    /// `first_stage_dest()` whenever `stage != FirstStage`.
    Schedule,
    /// Report pass: compute `first_stage_dest()` for `first_stage_value` and VRI.
    Report,
}

/// The compiled problem: destinations, rows, probabilities, discounting, and the layout of the
/// per-unit coefficient records.
pub(crate) struct Model {
    pub n: usize,
    pub s: usize,
    pub tt: usize,
    pub nr: usize,
    /// Number of `Measure::Grade` target rows (`R_grade`).
    pub ng: usize,
    /// Compact grade-row slot `0..ng` for row `r`, or `NONE` for non-grade rows.
    pub grade_slot: Vec<usize>,
    /// Row index `r` for each compact grade slot `0..ng`.
    pub grade_rows: Vec<usize>,
    pub probs: Vec<f64>,
    pub uniform_probs: bool,
    pub df: Vec<f64>,
    pub rf: Vec<f64>,
    pub dests: Vec<DestinationRule>,
    /// Destinations in tie-break order: waste first, then the list order.
    pub order: Vec<usize>,
    pub dest_attr: Vec<Option<usize>>,
    /// Precomputed affine FMA constants per destination index `d`.
    pub dest_affine: Vec<DestAffine>,
    /// `(d, DestAffine)` in tie-break `order` for sequential cache-local routing.
    pub ordered_dests: Vec<(usize, DestAffine)>,
    pub allowed: BTreeMap<i32, Vec<bool>>,
    pub domain_lut: DomainLut,
    pub stage: DestinationStage,
    pub row_names: Vec<String>,
    pub measure: Vec<Measure>,
    /// A smooth row measures `q_t - q_{t-1}`, with zero bounds from the second period on.
    pub smooth: Vec<bool>,
    pub has_smooth: bool,
    /// Indexed `r * T + t`. The upper side is `A - gu B <= uc`, the lower `A - gl B >= lc`.
    pub has_up: Vec<bool>,
    pub gu: Vec<f64>,
    pub uc: Vec<f64>,
    pub has_lo: Vec<bool>,
    pub gl: Vec<f64>,
    pub lc: Vec<f64>,
    pub c_plus: Vec<f64>,
    pub c_minus: Vec<f64>,
    pub cvar: Option<PeriodCvar>,
    pub lambda: f64,
    pub alpha: f64,
    pub floor: Vec<Option<f64>>,
    /// True when the LP carries the Rockafellar-Uryasev rows.
    pub cvar_rows: bool,
    /// Number of realization attributes.
    pub nq: usize,
    pub attribute_names: Vec<String>,
    pub piles: Vec<Pile>,
    /// Most bins of any pile.
    pub jmax: usize,
    /// Undiscounted cost of each unit, charged in the period it is mined whatever its
    /// destination; empty when no unit has one.
    pub unit_cost: Vec<f64>,
    /// Every unit must be mined within the horizon.
    pub mine_all: bool,
}

/// Offsets of a unit's compact coefficient record (`K` floats).
///
/// The leading `M = (1 + nr + ng) * s` floats hold `[v | a | b_grade]` contiguously, so
/// `bz::aggregate`, `bz::price`, `search`, and `CompactCache` share the exact same prefix.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Layout {
    pub s: usize,
    pub nr: usize,
    pub ng: usize,
}

impl Layout {
    /// Width of the compact `[v | a | b_grade]` prefix.
    #[inline(always)]
    pub fn m(&self) -> usize {
        (1 + self.nr + self.ng) * self.s
    }
    #[inline(always)]
    pub fn k(&self) -> usize {
        (3 + self.nr + self.ng) * self.s + 3
    }
    #[inline(always)]
    pub fn v(&self) -> usize {
        0
    }
    #[inline(always)]
    pub fn a(&self, r: usize) -> usize {
        self.s + r * self.s
    }
    #[inline(always)]
    pub fn b_grade(&self, g: usize) -> usize {
        (1 + self.nr + g) * self.s
    }
    #[inline(always)]
    pub fn ton(&self) -> usize {
        (1 + self.nr + self.ng) * self.s
    }
    #[inline(always)]
    pub fn met(&self) -> usize {
        (2 + self.nr + self.ng) * self.s
    }
    /// Expected value at the scheduling stage, then with recourse, then first-stage.
    #[inline(always)]
    pub fn ev(&self) -> usize {
        (3 + self.nr + self.ng) * self.s
    }
}

/// Parallel first-touch resize without single-threaded zeroing on reuse.
/// On growth, only newly exposed capacity is initialized in parallel across Rayon threads;
/// on shrink or equal length, simply truncates in O(1).
pub(crate) fn resize_par_fast<T: Copy + Send + Sync>(buf: &mut Vec<T>, new_len: usize, fill: T) {
    let cur = buf.len();
    if new_len <= cur {
        buf.truncate(new_len);
        return;
    }
    buf.reserve(new_len - cur);
    let extra = new_len - cur;
    let spare = &mut buf.spare_capacity_mut()[..extra];
    if extra >= 16_384 {
        spare.par_chunks_mut(4096).for_each(|chunk| {
            chunk.fill(MaybeUninit::new(fill));
        });
    } else {
        spare.fill(MaybeUninit::new(fill));
    }
    // SAFETY: Every element in `spare[..extra]` was initialized above.
    unsafe {
        buf.set_len(new_len);
    }
}

/// Optional budget-respecting in-memory cache of compact unit records `[v | a | b_grade]`
/// (stride `M = (1 + R + R_grade) * S` per unit) for `bz::solve`, rounding, and `search::improve`.
pub(crate) struct CompactCache {
    /// Length `N * M`, row `u` is `&data[u * m_stride..(u + 1) * m_stride]`.
    pub data: Vec<f64>,
    pub m_stride: usize,
    /// Optional per-unit tonnes (`N * S`) and stockpile bin index (`N * S`, `u32::MAX` for none)
    /// held only during `bz::solve` when stockpiles are enabled.
    pub ton: Vec<f64>,
    pub bins: Vec<u32>,
}

impl CompactCache {
    /// Builds the compact cache in one streaming pass if its footprint fits safely inside
    /// `max_memory_bytes` (`<= 25%` of budget when set, or `<= 256 MiB` when `None`).
    /// Returns `Ok(None)` seamlessly when over budget so callers fall back to streaming.
    pub fn try_build(
        m: &Model,
        src: &dyn ChunkedRealizationSource,
        chunk_units: usize,
        max_memory_bytes: Option<u64>,
        with_piles: bool,
    ) -> Result<Option<Self>> {
        let lay = m.layout();
        let m_stride = lay.m();
        let data_elems = match m.n.checked_mul(m_stride) {
            Some(x) => x,
            None => return Ok(None),
        };
        let data_bytes = match (data_elems as u64).checked_mul(8) {
            Some(x) => x,
            None => return Ok(None),
        };
        let pile_elems = if with_piles {
            match m.n.checked_mul(m.s) {
                Some(x) => x,
                None => return Ok(None),
            }
        } else {
            0
        };
        let pile_bytes = match (pile_elems as u64).checked_mul(12) {
            Some(x) => x,
            None => return Ok(None),
        };
        let total_bytes = match data_bytes.checked_add(pile_bytes) {
            Some(x) => x,
            None => return Ok(None),
        };
        let limit = match max_memory_bytes {
            Some(b) => b / 4,
            None => 256 * 1024 * 1024,
        };
        if total_bytes > limit {
            return Ok(None);
        }
        let mut data = Vec::new();
        resize_par_fast(&mut data, data_elems, 0.0);
        let mut ton = Vec::new();
        let mut bins = Vec::new();
        if with_piles {
            resize_par_fast(&mut ton, pile_elems, 0.0);
            resize_par_fast(&mut bins, pile_elems, u32::MAX);
        }
        let s = m.s;
        stream(src, chunk_units, &mut |view| {
            let first = view.first_unit;
            let count = view.num_units;
            let data_slice = &mut data[first * m_stride..(first + count) * m_stride];
            if with_piles {
                let ton_slice = &mut ton[first * s..(first + count) * s];
                let bin_slice = &mut bins[first * s..(first + count) * s];
                data_slice
                    .par_chunks_exact_mut(m_stride)
                    .zip(ton_slice.par_chunks_exact_mut(s))
                    .zip(bin_slice.par_chunks_exact_mut(s))
                    .enumerate()
                    .for_each(|(u, ((out, out_ton), out_bin))| {
                        m.unit_compact(&view, u, out, Some((out_ton, out_bin)));
                    });
            } else {
                data_slice
                    .par_chunks_exact_mut(m_stride)
                    .enumerate()
                    .for_each(|(u, out)| {
                        m.unit_compact(&view, u, out, None);
                    });
            }
            Ok(())
        })?;
        Ok(Some(Self {
            data,
            m_stride,
            ton,
            bins,
        }))
    }

    /// Drops the stockpile-only `ton` and `bins` arrays after `bz::solve`.
    pub fn drop_piles(&mut self) {
        self.ton = Vec::new();
        self.bins = Vec::new();
    }

    #[inline(always)]
    pub fn row(&self, u: usize) -> &[f64] {
        &self.data[u * self.m_stride..(u + 1) * self.m_stride]
    }
}

impl Model {
    pub fn new(
        n: usize,
        s: usize,
        horizon: &Horizon,
        dests: &[DestinationRule],
        attribute_names: &[String],
        rows: &[TargetRow],
        probs: Vec<f64>,
        cvar: Option<PeriodCvar>,
        stage: DestinationStage,
        domain_destinations: &BTreeMap<i32, Vec<String>>,
    ) -> Result<Self> {
        check_destinations(dests)?;
        let tt = horizon.num_periods();
        let attr = |name: &str, what: &str| -> Result<usize> {
            attribute_names
                .iter()
                .position(|a| a == name)
                .ok_or_else(|| {
                    SchedulingError::MissingColumn(format!(
                        "{what} reads attribute {name:?}, which is not among the realizations ({attribute_names:?})"
                    ))
                })
        };
        let dest = |name: &str, what: &str| -> Result<usize> {
            dests.iter().position(|d| d.name == name).ok_or_else(|| {
                invalid(format!(
                    "{what} names destination {name:?}, which is not in the destination list"
                ))
            })
        };
        let mut dest_attr = Vec::with_capacity(dests.len());
        for d in dests {
            dest_attr.push(match &d.metal_attribute {
                Some(a) => Some(attr(a, &format!("destination {:?}", d.name))?),
                None => None,
            });
        }
        let order = tie_order(dests);
        let mut allowed = BTreeMap::new();
        for (code, names) in domain_destinations {
            if names.is_empty() {
                return Err(invalid(format!(
                    "domain {code} allows no destination; list at least one"
                )));
            }
            let mut mask = vec![false; dests.len()];
            for name in names {
                mask[dest(name, &format!("domain {code}"))?] = true;
            }
            allowed.insert(*code, mask);
        }

        let nr = rows.len();
        let mut row_names = Vec::with_capacity(nr);
        let mut measure = Vec::with_capacity(nr);
        let mut has_up = vec![false; nr * tt];
        let mut gu = vec![0.0; nr * tt];
        let mut uc = vec![0.0; nr * tt];
        let mut has_lo = vec![false; nr * tt];
        let mut gl = vec![0.0; nr * tt];
        let mut lc = vec![0.0; nr * tt];
        for (r, row) in rows.iter().enumerate() {
            if rows[..r].iter().any(|o| o.name == row.name) {
                return Err(invalid(format!(
                    "target row name {:?} appears twice",
                    row.name
                )));
            }
            if !row.smooth && row.periods() != tt {
                return Err(invalid(format!(
                    "target row {:?} has {} periods; the horizon has {tt}",
                    row.name,
                    row.periods()
                )));
            }
            let what = format!("target row {:?}", row.name);
            let m = match row.parsed_kind() {
                TargetKind::TotalTonnes => Measure::Tonnes,
                TargetKind::OreTonnes(d) => Measure::Dest(dest(&d, &what)?),
                TargetKind::Metal(a) => Measure::Metal(attr(&a, &what)?),
                TargetKind::Grade {
                    destination,
                    attribute,
                } => Measure::Grade(dest(&destination, &what)?, attr(&attribute, &what)?),
                TargetKind::Attribute {
                    attribute,
                    destination,
                } => Measure::Attr(
                    attr(&attribute, &what)?,
                    match destination {
                        Some(d) => Some(dest(&d, &what)?),
                        None => None,
                    },
                ),
            };
            let grade = matches!(m, Measure::Grade(..));
            for t in 0..tt {
                let k = r * tt + t;
                if let Some(u) = row.bound(true, t) {
                    has_up[k] = true;
                    if grade {
                        gu[k] = u;
                    } else {
                        uc[k] = u;
                    }
                }
                if let Some(l) = row.bound(false, t)
                    && l > 0.0
                {
                    has_lo[k] = true;
                    if grade {
                        gl[k] = l;
                    } else {
                        lc[k] = l;
                    }
                }
            }
            if row.smooth {
                for t in 1..tt {
                    has_up[r * tt + t] = true;
                    has_lo[r * tt + t] = true;
                }
            }
            row_names.push(row.name.clone());
            measure.push(m);
        }
        let (lambda, alpha, floor) = match &cvar {
            Some(c) => {
                let floor = match &c.floor_per_period {
                    Some(f) if f.len() != tt => {
                        return Err(invalid(format!(
                            "the CVaR floor has {} periods; the horizon has {tt}",
                            f.len()
                        )));
                    }
                    Some(f) => f.clone(),
                    None => vec![None; tt],
                };
                (c.weight, c.alpha, floor)
            }
            None => (0.0, 1.0, vec![None; tt]),
        };
        let cvar_rows = cvar.is_some() && (lambda > 0.0 || floor.iter().any(Option::is_some));
        let mut grade_slot = vec![NONE; nr];
        let mut grade_rows = Vec::new();
        for (r, m) in measure.iter().enumerate() {
            if matches!(m, Measure::Grade(..)) {
                grade_slot[r] = grade_rows.len();
                grade_rows.push(r);
            }
        }
        let ng = grade_rows.len();
        let dest_affine: Vec<DestAffine> = dests
            .iter()
            .zip(&dest_attr)
            .map(|(d, &a)| DestAffine::from_rule(d, a))
            .collect();
        let ordered_dests: Vec<(usize, DestAffine)> =
            order.iter().map(|&d| (d, dest_affine[d])).collect();
        let domain_lut = DomainLut::build(&allowed, dests.len());
        let uniform_probs = s > 0 && probs[0] > 0.0 && probs.iter().all(|&p| p == probs[0]);
        let smooth: Vec<bool> = rows.iter().map(|r| r.smooth).collect();
        let has_smooth = smooth.contains(&true);
        Ok(Self {
            n,
            s,
            tt,
            nr,
            ng,
            grade_slot,
            grade_rows,
            probs,
            uniform_probs,
            df: horizon.economic_df.clone(),
            rf: horizon.risk_df.clone(),
            dests: dests.to_vec(),
            order,
            dest_attr,
            dest_affine,
            ordered_dests,
            allowed,
            domain_lut,
            stage,
            row_names,
            measure,
            smooth,
            has_smooth,
            has_up,
            gu,
            uc,
            has_lo,
            gl,
            lc,
            c_plus: vec![0.0; nr],
            c_minus: vec![0.0; nr],
            cvar,
            lambda,
            alpha,
            floor,
            cvar_rows,
            nq: attribute_names.len(),
            attribute_names: attribute_names.to_vec(),
            piles: Vec::new(),
            jmax: 0,
            unit_cost: Vec::new(),
            mine_all: false,
        })
    }

    #[inline(always)]
    pub fn layout(&self) -> Layout {
        Layout {
            s: self.s,
            nr: self.nr,
            ng: self.ng,
        }
    }

    #[inline(always)]
    fn value_affine(
        &self,
        aff: DestAffine,
        view: &RealizationChunkView<'_>,
        idx: usize,
        tonnes: f64,
    ) -> f64 {
        if tonnes == 0.0 {
            return 0.0;
        }
        if aff.attr != NONE {
            tonnes
                * (view.attributes[aff.attr][idx] * aff.recovery * aff.net_price
                    - aff.proc_cost
                    - aff.mining_cost)
        } else {
            tonnes * aff.intercept
        }
    }

    #[inline]
    fn has_any_first_stage_dest(&self, view: &RealizationChunkView<'_>, u: usize) -> bool {
        let Some(domains) = view.domains else {
            return true;
        };
        if self.domain_lut.is_empty() {
            return true;
        }
        let s = self.s;
        let nd = self.dests.len();
        if nd <= 64 {
            let all = self.domain_lut.all_mask(nd);
            let mut common = all;
            for sc in 0..s {
                common &= self.domain_lut.mask_u64(domains[u * s + sc], all);
                if common == 0 {
                    return false;
                }
            }
            true
        } else {
            self.order.iter().any(|&d| {
                !(0..s).any(|sc| {
                    self.domain_lut
                        .wide_mask(domains[u * s + sc])
                        .is_some_and(|m| !m[d])
                })
            })
        }
    }

    /// Checks one chunk in parallel across units, reducing to the lexicographically smallest
    /// failing `(u, sc, sub)` index so the exact first bad value in unit then scenario order
    /// is reported with zero `format!()` allocations on valid data.
    pub fn validate_chunk(&self, view: &RealizationChunkView<'_>, names: &[String]) -> Result<()> {
        #[derive(Clone, Copy)]
        enum Bad {
            Tonnes(f64),
            Attr(usize, f64),
            Domain(i32),
            NoFirstStage,
        }

        #[cold]
        #[inline(never)]
        fn format_bad(
            first_unit: usize,
            u: usize,
            sc: usize,
            bad: Bad,
            names: &[String],
        ) -> SchedulingError {
            let unit = first_unit + u;
            match bad {
                Bad::Tonnes(val) => invalid(format!(
                    "tonnes of unit {unit} in scenario {sc} must be finite and >= 0; got {val}"
                )),
                Bad::Attr(a, val) => invalid(format!(
                    "attribute {:?} of unit {unit} in scenario {sc} must be finite and >= 0; got {val}",
                    names[a]
                )),
                Bad::Domain(code) => invalid(format!(
                    "domain code of unit {unit} in scenario {sc} is {code}; codes are >= 0, or -1 for missing"
                )),
                Bad::NoFirstStage => invalid(format!(
                    "unit {unit} has no destination its domains allow in every scenario, which a first-stage destination needs"
                )),
            }
        }

        let s = self.s;
        if let Some(r) = &view.routed {
            if self.stage != DestinationStage::Recourse
                || !self.piles.is_empty()
                || !self.allowed.is_empty()
            {
                return Err(invalid(
                    "reblocked units are routed per SMU and realization: they take destination_stage \"recourse\", no stockpiles, and no domain destinations",
                ));
            }
            let cells = view.num_units * s * self.dests.len();
            if r.tonnes.len() != cells
                || r.metal.len() != cells * self.nq
                || r.value.len() != view.num_units * s
            {
                return Err(invalid(format!(
                    "the routed chunk at unit {} has arrays of the wrong length",
                    view.first_unit
                )));
            }
            let bad_nonneg = |v: &f64| !(*v >= 0.0 && v.is_finite());
            if r.tonnes.par_iter().any(bad_nonneg)
                || r.metal.par_iter().any(bad_nonneg)
                || r.value.par_iter().any(|v| !v.is_finite())
            {
                return Err(invalid(format!(
                    "the routed chunk at unit {} holds a negative or non-finite tonnage, attribute mass, or value",
                    view.first_unit
                )));
            }
        }

        let na = names.len();
        let check_fs = self.stage != DestinationStage::Recourse
            && !self.domain_lut.is_empty()
            && view.domains.is_some();
        let per_scenario_tonnes = view.tonnes.len() != view.num_units;

        let check_unit = |u: usize| -> Option<((usize, usize, usize), Bad)> {
            let base = u * s;
            for sc in 0..s {
                let idx = base + sc;
                let t = if per_scenario_tonnes {
                    view.tonnes[idx]
                } else {
                    view.tonnes[u]
                };
                if !(t >= 0.0 && t.is_finite()) {
                    return Some(((u, sc, 0), Bad::Tonnes(t)));
                }
                for a in 0..na {
                    let v = view.attributes[a][idx];
                    if !(v >= 0.0 && v.is_finite()) {
                        return Some(((u, sc, 1 + a), Bad::Attr(a, v)));
                    }
                }
                if let Some(d) = view.domains {
                    let code = d[idx];
                    if code < -1 {
                        return Some(((u, sc, 1 + na), Bad::Domain(code)));
                    }
                }
            }
            if check_fs && !self.has_any_first_stage_dest(view, u) {
                return Some(((u, s, 0), Bad::NoFirstStage));
            }
            None
        };

        let first_err = if view.num_units * s >= 512 {
            (0..view.num_units)
                .into_par_iter()
                .filter_map(check_unit)
                .reduce_with(|a, b| if a.0 <= b.0 { a } else { b })
        } else {
            (0..view.num_units).find_map(check_unit)
        };
        if let Some(((u, sc, _), bad)) = first_err {
            return Err(format_bad(view.first_unit, u, sc, bad, names));
        }
        Ok(())
    }

    /// Best destination in expectation among those every scenario allows, with its value.
    fn first_stage_dest(&self, view: &RealizationChunkView<'_>, u: usize) -> Option<(usize, f64)> {
        let s = self.s;
        let nd = self.dests.len();
        let domains = view.domains;
        let use_lut64 = !self.domain_lut.is_empty() && domains.is_some() && nd <= 64;
        let common_mask = if use_lut64 {
            let doms = domains.unwrap();
            let all = self.domain_lut.all_mask(nd);
            let mut m = all;
            for sc in 0..s {
                m &= self.domain_lut.mask_u64(doms[u * s + sc], all);
                if m == 0 {
                    return None;
                }
            }
            m
        } else {
            u64::MAX
        };
        let use_wide = !self.domain_lut.is_empty() && domains.is_some() && nd > 64;
        let mut best: Option<(usize, f64)> = None;
        for &(d, aff) in &self.ordered_dests {
            if use_lut64 {
                if (common_mask & (1u64 << d)) == 0 {
                    continue;
                }
            } else if use_wide {
                let doms = domains.unwrap();
                if (0..s).any(|sc| {
                    self.domain_lut
                        .wide_mask(doms[u * s + sc])
                        .is_some_and(|m| !m[d])
                }) {
                    continue;
                }
            }
            let mut ev = NeumaierSum::new();
            for sc in 0..s {
                let idx = u * s + sc;
                ev.add(self.probs[sc] * self.value_affine(aff, view, idx, view.tonnes(u, sc)));
            }
            let ev = ev.total();
            if best.is_none_or(|(_, b)| ev > b) {
                best = Some((d, ev));
            }
        }
        best
    }

    /// Writes the compact `(a, b_grade)` measure slots for scenario `sc` into `out`.
    #[inline(always)]
    fn write_measures(
        &self,
        lay: &Layout,
        sc: usize,
        out: &mut [f64],
        total_t: f64,
        dest_t: impl Fn(usize) -> f64,
        proc_mass: impl Fn(usize) -> f64,
        dest_mass: impl Fn(usize, usize) -> f64,
        all_mass: impl Fn(usize) -> f64,
    ) {
        let mut g = 0usize;
        for (r, m) in self.measure.iter().enumerate() {
            match *m {
                Measure::Tonnes => {
                    out[lay.a(r) + sc] = total_t;
                }
                Measure::Dest(d0) => {
                    out[lay.a(r) + sc] = dest_t(d0);
                }
                Measure::Metal(at) => {
                    out[lay.a(r) + sc] = proc_mass(at);
                }
                Measure::Grade(d0, at) => {
                    out[lay.a(r) + sc] = dest_mass(d0, at);
                    out[lay.b_grade(g) + sc] = dest_t(d0);
                    g += 1;
                }
                Measure::Attr(at, Some(d0)) => {
                    out[lay.a(r) + sc] = dest_mass(d0, at);
                }
                Measure::Attr(at, None) => {
                    out[lay.a(r) + sc] = all_mass(at);
                }
            }
        }
    }

    /// Best recourse destination and its value for local unit `u`, scenario `sc`.
    #[inline(always)]
    fn best_recourse(&self, view: &RealizationChunkView<'_>, idx: usize, t: f64) -> (usize, f64) {
        let mut best = f64::NEG_INFINITY;
        let mut rec = usize::MAX;
        let has_domains = !self.domain_lut.is_empty() && view.domains.is_some();
        if !has_domains {
            for &(d, aff) in &self.ordered_dests {
                let v = self.value_affine(aff, view, idx, t);
                if v > best {
                    best = v;
                    rec = d;
                }
            }
        } else if self.dests.len() <= 64 {
            let code = view.domains.unwrap()[idx];
            let mask = self
                .domain_lut
                .mask_u64(code, self.domain_lut.all_mask(self.dests.len()));
            for &(d, aff) in &self.ordered_dests {
                if (mask & (1u64 << d)) == 0 {
                    continue;
                }
                let v = self.value_affine(aff, view, idx, t);
                if v > best {
                    best = v;
                    rec = d;
                }
            }
        } else {
            let code = view.domains.unwrap()[idx];
            let mask = self.domain_lut.wide_mask(code);
            for &(d, aff) in &self.ordered_dests {
                if mask.is_some_and(|m| !m[d]) {
                    continue;
                }
                let v = self.value_affine(aff, view, idx, t);
                if v > best {
                    best = v;
                    rec = d;
                }
            }
        }
        (rec, best)
    }

    /// Fills the coefficient record and per-scenario destinations of local unit `u`.
    pub fn unit_mode(
        &self,
        view: &RealizationChunkView<'_>,
        u: usize,
        mode: ChunkMode,
        out: &mut [f64],
        dest: &mut [u32],
    ) {
        if let Some(r) = &view.routed {
            return self.routed_unit(r, view.first_unit + u, u, out, dest);
        }
        let s = self.s;
        let lay = self.layout();
        let need_fs = mode == ChunkMode::Report || self.stage == DestinationStage::FirstStage;
        let fs = if need_fs {
            self.first_stage_dest(view, u)
        } else {
            None
        };
        // The unit cost is the same for every destination, so it never changes a routing.
        let cost = self
            .unit_cost
            .get(view.first_unit + u)
            .copied()
            .unwrap_or(0.0);
        let (mut ev, mut ev_rec) = (NeumaierSum::new(), NeumaierSum::new());
        let first_stage = self.stage == DestinationStage::FirstStage;
        let fs_d = if first_stage {
            fs.expect("validated").0
        } else {
            0
        };
        let fs_aff = if first_stage {
            self.dest_affine[fs_d]
        } else {
            self.dest_affine[0]
        };
        let need_ev_rec = mode == ChunkMode::Report;
        let per_scenario_tonnes = view.tonnes.len() != view.num_units;
        for sc in 0..s {
            let idx = u * s + sc;
            let t = if per_scenario_tonnes {
                view.tonnes[idx]
            } else {
                view.tonnes[u]
            };
            let (d, v) = if first_stage {
                if need_ev_rec {
                    let (rec, best) = self.best_recourse(view, idx, t);
                    ev_rec.add(self.probs[sc] * (best - cost));
                    let v = if fs_d == rec {
                        best
                    } else {
                        self.value_affine(fs_aff, view, idx, t)
                    } - cost;
                    (fs_d, v)
                } else {
                    (fs_d, self.value_affine(fs_aff, view, idx, t) - cost)
                }
            } else {
                let (rec, best) = self.best_recourse(view, idx, t);
                let v = best - cost;
                if need_ev_rec {
                    ev_rec.add(self.probs[sc] * v);
                }
                (rec, v)
            };
            ev.add(self.probs[sc] * v);
            dest[sc] = d as u32;
            out[lay.v() + sc] = v;
            out[lay.ton() + sc] = t;
            let aff = self.dest_affine[d];
            let processing = aff.processing;
            out[lay.met() + sc] = if processing && aff.attr != NONE {
                t * view.attributes[aff.attr][idx]
            } else {
                0.0
            };
            self.write_measures(
                &lay,
                sc,
                out,
                t,
                |d0| if d == d0 { t } else { 0.0 },
                |at| {
                    if processing {
                        t * view.attributes[at][idx]
                    } else {
                        0.0
                    }
                },
                |d0, at| {
                    if d == d0 {
                        t * view.attributes[at][idx]
                    } else {
                        0.0
                    }
                },
                |at| t * view.attributes[at][idx],
            );
        }
        let ev_total = ev.total();
        out[lay.ev()] = ev_total;
        out[lay.ev() + 1] = if need_ev_rec {
            ev_rec.total()
        } else {
            ev_total
        };
        out[lay.ev() + 2] = fs.map_or(f64::NAN, |(_, v)| v - cost);
    }

    /// Fills ONLY the compact `[v | a | b_grade]` prefix (`M` floats) of local unit `u`, and
    /// optionally its per-scenario tonnes and stockpile bin indices.
    pub fn unit_compact(
        &self,
        view: &RealizationChunkView<'_>,
        u: usize,
        out: &mut [f64],
        mut pile_out: Option<(&mut [f64], &mut [u32])>,
    ) {
        let s = self.s;
        let lay = self.layout();
        let cost = self
            .unit_cost
            .get(view.first_unit + u)
            .copied()
            .unwrap_or(0.0);
        if let Some(r) = &view.routed {
            let (nd, na) = (self.dests.len(), self.nq);
            for sc in 0..s {
                let k = (u * s + sc) * nd;
                let ton = &r.tonnes[k..k + nd];
                let mass = |d: usize, a: usize| r.metal[(k + d) * na + a];
                let v = r.value[u * s + sc] - cost;
                let total_t: f64 = ton.iter().sum();
                out[lay.v() + sc] = v;
                self.write_measures(
                    &lay,
                    sc,
                    out,
                    total_t,
                    |d0| ton[d0],
                    |at| {
                        (0..nd)
                            .filter(|&d| self.dest_affine[d].processing)
                            .map(|d| mass(d, at))
                            .sum()
                    },
                    mass,
                    |at| (0..nd).map(|d| mass(d, at)).sum(),
                );
            }
            return;
        }
        let first_stage = self.stage == DestinationStage::FirstStage;
        let fs_d = if first_stage {
            self.first_stage_dest(view, u).expect("validated").0
        } else {
            0
        };
        let fs_aff = if first_stage {
            self.dest_affine[fs_d]
        } else {
            self.dest_affine[0]
        };
        let per_scenario_tonnes = view.tonnes.len() != view.num_units;
        for sc in 0..s {
            let idx = u * s + sc;
            let t = if per_scenario_tonnes {
                view.tonnes[idx]
            } else {
                view.tonnes[u]
            };
            let (d, v) = if first_stage {
                (fs_d, self.value_affine(fs_aff, view, idx, t) - cost)
            } else {
                let (rec, best) = self.best_recourse(view, idx, t);
                (rec, best - cost)
            };
            out[lay.v() + sc] = v;
            let processing = self.dest_affine[d].processing;
            self.write_measures(
                &lay,
                sc,
                out,
                t,
                |d0| if d == d0 { t } else { 0.0 },
                |at| {
                    if processing {
                        t * view.attributes[at][idx]
                    } else {
                        0.0
                    }
                },
                |d0, at| {
                    if d == d0 {
                        t * view.attributes[at][idx]
                    } else {
                        0.0
                    }
                },
                |at| t * view.attributes[at][idx],
            );
            if let Some((ref mut ton_out, ref mut bin_out)) = pile_out {
                ton_out[sc] = t;
                bin_out[sc] = self
                    .bin(view, u, sc)
                    .map_or(u32::MAX, |(pk, j)| (pk * self.jmax + j) as u32);
            }
        }
    }

    /// Tonnes and metal (the mass of the destination's metal attribute, 0 at waste) that
    /// routed local unit `u` sends to destination `d` in scenario `sc`.
    pub(crate) fn routed_to(
        &self,
        r: &RoutedView<'_>,
        u: usize,
        sc: usize,
        d: usize,
    ) -> (f64, f64) {
        let k = (u * self.s + sc) * self.dests.len() + d;
        let aff = self.dest_affine[d];
        let metal = if aff.processing && aff.attr != NONE {
            r.metal[k * self.nq + aff.attr]
        } else {
            0.0
        };
        (r.tonnes[k], metal)
    }

    /// The record of a unit whose SMUs were routed one by one: every entry is a sum over the
    /// destinations the unit feeds. `dest` gets the destination that takes most of its tonnes.
    fn routed_unit(
        &self,
        r: &RoutedView<'_>,
        unit: usize,
        u: usize,
        out: &mut [f64],
        dest: &mut [u32],
    ) {
        let (s, nd, na) = (self.s, self.dests.len(), self.nq);
        let lay = self.layout();
        let cost = self.unit_cost.get(unit).copied().unwrap_or(0.0);
        let mut ev = NeumaierSum::new();
        for sc in 0..s {
            let k = (u * s + sc) * nd;
            let ton = &r.tonnes[k..k + nd];
            let mass = |d: usize, a: usize| r.metal[(k + d) * na + a];
            let v = r.value[u * s + sc] - cost;
            ev.add(self.probs[sc] * v);
            let major = (1..nd).fold(0, |m, d| if ton[d] > ton[m] { d } else { m });
            let total_t: f64 = ton.iter().sum();
            dest[sc] = major as u32;
            out[lay.v() + sc] = v;
            out[lay.ton() + sc] = total_t;
            out[lay.met() + sc] = (0..nd).map(|d| self.routed_to(r, u, sc, d).1).sum();
            self.write_measures(
                &lay,
                sc,
                out,
                total_t,
                |d0| ton[d0],
                |at| {
                    (0..nd)
                        .filter(|&d| self.dest_affine[d].processing)
                        .map(|d| mass(d, at))
                        .sum()
                },
                mass,
                |at| (0..nd).map(|d| mass(d, at)).sum(),
            );
        }
        out[lay.ev()] = ev.total();
        out[lay.ev() + 1] = ev.total();
        out[lay.ev() + 2] = f64::NAN;
    }

    /// Coefficient records and destinations of every unit of a chunk, computed in parallel
    /// over units; each record depends on its unit alone, so the thread count does not matter.
    pub fn chunk_mode(
        &self,
        view: &RealizationChunkView<'_>,
        mode: ChunkMode,
        coef: &mut Vec<f64>,
        dest: &mut Vec<u32>,
    ) {
        let k = self.layout().k();
        let s = self.s.max(1);
        resize_par_fast(coef, view.num_units * k, 0.0);
        resize_par_fast(dest, view.num_units * self.s, 0);
        coef.par_chunks_exact_mut(k)
            .zip(dest.par_chunks_exact_mut(s))
            .enumerate()
            .for_each(|(u, (out, d))| self.unit_mode(view, u, mode, out, d));
    }
}
