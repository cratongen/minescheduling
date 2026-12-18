//! Target rows, the CVaR configuration, and the per-scenario evaluation of each unit.

use std::collections::BTreeMap;

use mineplanning_core::NeumaierSum;
use minescheduling_core::economics::check_destinations;
use minescheduling_core::{DestinationRule, Horizon, Result, SchedulingError};
use serde::{Deserialize, Serialize};

use crate::stockpile::Pile;
use crate::store::{RealizationChunkView, RoutedView};

pub(crate) fn invalid(m: impl Into<String>) -> SchedulingError {
    SchedulingError::InvalidInput(m.into())
}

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
        if name.is_empty() {
            return Err(invalid("a target row needs a non-empty name"));
        }
        let parsed = TargetKind::parse(&kind)?;
        if smooth {
            if matches!(parsed, TargetKind::Grade { .. }) {
                return Err(invalid(format!(
                    "target row {name:?} is a grade row, which cannot be smooth"
                )));
            }
            if lower.is_some() || upper.is_some() {
                return Err(invalid(format!(
                    "smooth target row {name:?} takes no lower or upper bounds"
                )));
            }
            if shortfall_penalty.is_none() && surplus_penalty.is_none() {
                return Err(invalid(format!(
                    "smooth target row {name:?} needs shortfall_penalty or surplus_penalty"
                )));
            }
        } else if lower.is_none() && upper.is_none() {
            return Err(invalid(format!(
                "target row {name:?} needs lower or upper bounds"
            )));
        }
        if let (Some(l), Some(u)) = (&lower, &upper)
            && l.len() != u.len()
        {
            return Err(invalid(format!(
                "target row {name:?} has {} lower and {} upper bounds",
                l.len(),
                u.len()
            )));
        }
        for (what, side) in [("lower", &lower), ("upper", &upper)] {
            for (t, v) in side.iter().flatten().enumerate() {
                if let Some(v) = v
                    && !(v.is_finite() && *v >= 0.0)
                {
                    return Err(invalid(format!(
                        "target row {name:?} {what}[{t}] must be finite and >= 0; got {v}"
                    )));
                }
            }
        }
        if let (Some(l), Some(u)) = (&lower, &upper) {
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
        for (what, v) in [
            ("shortfall_penalty", shortfall_penalty),
            ("surplus_penalty", surplus_penalty),
        ] {
            if let Some(v) = v
                && !(v.is_finite() && v >= 0.0)
            {
                return Err(invalid(format!(
                    "target row {name:?} {what} must be finite and >= 0; got {v}"
                )));
            }
        }
        if let Some(w) = auto_penalty_weight
            && !(w.is_finite() && w > 0.0)
        {
            return Err(invalid(format!(
                "target row {name:?} auto_penalty_weight must be finite and > 0; got {w}"
            )));
        }
        Ok(Self {
            name,
            kind,
            lower,
            upper,
            shortfall_penalty,
            surplus_penalty,
            auto_penalty_weight,
            smooth,
        })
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

    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string(self).map_err(|e| invalid(format!("TargetRow to_json: {e}")))
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let r: Self =
            serde_json::from_str(text).map_err(|e| invalid(format!("TargetRow from_json: {e}")))?;
        Self::new(
            r.name,
            r.kind,
            r.lower,
            r.upper,
            r.shortfall_penalty,
            r.surplus_penalty,
            r.auto_penalty_weight,
            r.smooth,
        )
    }
}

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
        if !(alpha.is_finite() && alpha > 0.0 && alpha <= 1.0) {
            return Err(invalid(format!(
                "CVaR alpha must lie in (0, 1]; got {alpha}"
            )));
        }
        if !(weight.is_finite() && (0.0..1.0).contains(&weight)) {
            return Err(invalid(format!(
                "CVaR weight must lie in [0, 1); got {weight}"
            )));
        }
        for (t, v) in floor_per_period.iter().flatten().enumerate() {
            if let Some(v) = v
                && !v.is_finite()
            {
                return Err(invalid(format!("CVaR floor[{t}] must be finite; got {v}")));
            }
        }
        Ok(Self {
            alpha,
            weight,
            floor_per_period,
        })
    }

    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string(self).map_err(|e| invalid(format!("PeriodCvarConfig to_json: {e}")))
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let c: Self = serde_json::from_str(text)
            .map_err(|e| invalid(format!("PeriodCvarConfig from_json: {e}")))?;
        Self::new(c.alpha, c.weight, c.floor_per_period)
    }
}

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

/// The compiled problem: destinations, rows, probabilities, discounting, and the layout of the
/// per-unit coefficient records.
pub(crate) struct Model {
    pub n: usize,
    pub s: usize,
    pub tt: usize,
    pub nr: usize,
    pub probs: Vec<f64>,
    pub df: Vec<f64>,
    pub rf: Vec<f64>,
    pub dests: Vec<DestinationRule>,
    /// Destinations in tie-break order: waste first, then the list order.
    pub order: Vec<usize>,
    pub dest_attr: Vec<Option<usize>>,
    pub allowed: BTreeMap<i32, Vec<bool>>,
    pub stage: DestinationStage,
    pub row_names: Vec<String>,
    pub measure: Vec<Measure>,
    /// A smooth row measures `q_t - q_{t-1}`, with zero bounds from the second period on.
    pub smooth: Vec<bool>,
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

/// Offsets of a unit's coefficient record (`K` floats).
pub(crate) struct Layout {
    pub s: usize,
    pub nr: usize,
}

impl Layout {
    pub fn k(&self) -> usize {
        3 * self.s + 2 * self.nr * self.s + 3
    }
    pub fn v(&self) -> usize {
        0
    }
    pub fn ton(&self) -> usize {
        self.s
    }
    pub fn met(&self) -> usize {
        2 * self.s
    }
    pub fn a(&self, r: usize) -> usize {
        3 * self.s + r * self.s
    }
    pub fn b(&self, r: usize) -> usize {
        3 * self.s + self.nr * self.s + r * self.s
    }
    /// Expected value at the scheduling stage, then with recourse, then first-stage.
    pub fn ev(&self) -> usize {
        3 * self.s + 2 * self.nr * self.s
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
        let mut order: Vec<usize> = (0..dests.len())
            .filter(|&d| !dests[d].kind.is_processing())
            .collect();
        order.extend((0..dests.len()).filter(|&d| dests[d].kind.is_processing()));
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
        Ok(Self {
            n,
            s,
            tt,
            nr,
            probs,
            df: horizon.economic_df.clone(),
            rf: horizon.risk_df.clone(),
            dests: dests.to_vec(),
            order,
            dest_attr,
            allowed,
            stage,
            row_names,
            measure,
            smooth: rows.iter().map(|r| r.smooth).collect(),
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

    pub fn layout(&self) -> Layout {
        Layout {
            s: self.s,
            nr: self.nr,
        }
    }

    pub(crate) fn mask<'a>(
        &'a self,
        view: &RealizationChunkView<'_>,
        idx: usize,
    ) -> Option<&'a [bool]> {
        let code = view.domains?[idx];
        self.allowed.get(&code).map(Vec::as_slice)
    }

    fn value(&self, d: usize, view: &RealizationChunkView<'_>, idx: usize, tonnes: f64) -> f64 {
        if tonnes == 0.0 {
            return 0.0;
        }
        let g = self.dest_attr[d].map_or(0.0, |a| view.attributes[a][idx]);
        self.dests[d].value(tonnes, g)
    }

    /// Checks one chunk sequentially so the first bad value, in unit then scenario order,
    /// is the one reported.
    pub fn validate_chunk(&self, view: &RealizationChunkView<'_>, names: &[String]) -> Result<()> {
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
            let bad = |v: &&f64| !(v.is_finite() && **v >= 0.0);
            if r.tonnes.iter().any(|v| bad(&v))
                || r.metal.iter().any(|v| bad(&v))
                || r.value.iter().any(|v| !v.is_finite())
            {
                return Err(invalid(format!(
                    "the routed chunk at unit {} holds a negative or non-finite tonnage, attribute mass, or value",
                    view.first_unit
                )));
            }
        }
        for u in 0..view.num_units {
            let unit = view.first_unit + u;
            for sc in 0..s {
                let idx = u * s + sc;
                let t = view.tonnes(u, sc);
                if !(t.is_finite() && t >= 0.0) {
                    return Err(invalid(format!(
                        "tonnes of unit {unit} in scenario {sc} must be finite and >= 0; got {t}"
                    )));
                }
                for (a, name) in names.iter().enumerate() {
                    let g = view.attributes[a][idx];
                    if !(g.is_finite() && g >= 0.0) {
                        return Err(invalid(format!(
                            "attribute {name:?} of unit {unit} in scenario {sc} must be finite and >= 0; got {g}"
                        )));
                    }
                }
                if let Some(d) = view.domains
                    && d[idx] < -1
                {
                    return Err(invalid(format!(
                        "domain code of unit {unit} in scenario {sc} is {}; codes are >= 0, or -1 for missing",
                        d[idx]
                    )));
                }
            }
            if self.stage != DestinationStage::Recourse && self.first_stage_dest(view, u).is_none()
            {
                return Err(invalid(format!(
                    "unit {unit} has no destination its domains allow in every scenario, which a first-stage destination needs"
                )));
            }
        }
        Ok(())
    }

    /// Best destination in expectation among those every scenario allows, with its value.
    fn first_stage_dest(&self, view: &RealizationChunkView<'_>, u: usize) -> Option<(usize, f64)> {
        let s = self.s;
        let mut best: Option<(usize, f64)> = None;
        for &d in &self.order {
            if (0..s).any(|sc| self.mask(view, u * s + sc).is_some_and(|m| !m[d])) {
                continue;
            }
            let mut ev = NeumaierSum::new();
            for sc in 0..s {
                let idx = u * s + sc;
                ev.add(self.probs[sc] * self.value(d, view, idx, view.tonnes(u, sc)));
            }
            let ev = ev.total();
            if best.is_none_or(|(_, b)| ev > b) {
                best = Some((d, ev));
            }
        }
        best
    }

    /// Fills the coefficient record and per-scenario destinations of local unit `u`.
    pub fn unit(
        &self,
        view: &RealizationChunkView<'_>,
        u: usize,
        out: &mut [f64],
        dest: &mut [u32],
    ) {
        if let Some(r) = &view.routed {
            return self.routed_unit(r, view.first_unit + u, u, out, dest);
        }
        let s = self.s;
        let lay = self.layout();
        let fs = self.first_stage_dest(view, u);
        // The unit cost is the same for every destination, so it never changes a routing.
        let cost = self
            .unit_cost
            .get(view.first_unit + u)
            .copied()
            .unwrap_or(0.0);
        let mut ev = NeumaierSum::new();
        let mut ev_rec = NeumaierSum::new();
        for sc in 0..s {
            let idx = u * s + sc;
            let t = view.tonnes(u, sc);
            let mask = self.mask(view, idx);
            let mut best = f64::NEG_INFINITY;
            let mut rec = usize::MAX;
            for &d in &self.order {
                if mask.is_some_and(|m| !m[d]) {
                    continue;
                }
                let v = self.value(d, view, idx, t);
                if v > best {
                    best = v;
                    rec = d;
                }
            }
            ev_rec.add(self.probs[sc] * (best - cost));
            let d = match self.stage {
                DestinationStage::FirstStage => fs.expect("validated").0,
                _ => rec,
            };
            let v = if d == rec {
                best
            } else {
                self.value(d, view, idx, t)
            } - cost;
            ev.add(self.probs[sc] * v);
            dest[sc] = d as u32;
            out[lay.v() + sc] = v;
            out[lay.ton() + sc] = t;
            let processing = self.dests[d].kind.is_processing();
            out[lay.met() + sc] = match self.dest_attr[d] {
                Some(a) if processing => t * view.attributes[a][idx],
                _ => 0.0,
            };
            for (r, m) in self.measure.iter().enumerate() {
                let (a, b) = match *m {
                    Measure::Tonnes => (t, 0.0),
                    Measure::Dest(d0) => (if d == d0 { t } else { 0.0 }, 0.0),
                    Measure::Metal(at) => (
                        if processing {
                            t * view.attributes[at][idx]
                        } else {
                            0.0
                        },
                        0.0,
                    ),
                    Measure::Grade(d0, at) => {
                        if d == d0 {
                            (t * view.attributes[at][idx], t)
                        } else {
                            (0.0, 0.0)
                        }
                    }
                    Measure::Attr(at, d0) => (
                        if d0.is_none_or(|d0| d == d0) {
                            t * view.attributes[at][idx]
                        } else {
                            0.0
                        },
                        0.0,
                    ),
                };
                out[lay.a(r) + sc] = a;
                out[lay.b(r) + sc] = b;
            }
        }
        out[lay.ev()] = ev.total();
        out[lay.ev() + 1] = ev_rec.total();
        out[lay.ev() + 2] = fs.map_or(f64::NAN, |(_, v)| v - cost);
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
        let metal = match self.dest_attr[d] {
            Some(a) if self.dests[d].kind.is_processing() => r.metal[k * self.nq + a],
            _ => 0.0,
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
            // Attribute mass over the processing destinations.
            let processed = |a: usize| -> f64 {
                (0..nd)
                    .filter(|&d| self.dests[d].kind.is_processing())
                    .map(|d| mass(d, a))
                    .sum()
            };
            let v = r.value[u * s + sc] - cost;
            ev.add(self.probs[sc] * v);
            let mut major = 0;
            for d in 1..nd {
                if ton[d] > ton[major] {
                    major = d;
                }
            }
            dest[sc] = major as u32;
            out[lay.v() + sc] = v;
            out[lay.ton() + sc] = ton.iter().sum();
            out[lay.met() + sc] = (0..nd).map(|d| self.routed_to(r, u, sc, d).1).sum();
            for (row, m) in self.measure.iter().enumerate() {
                let (a, b) = match *m {
                    Measure::Tonnes => (ton.iter().sum(), 0.0),
                    Measure::Dest(d0) => (ton[d0], 0.0),
                    Measure::Metal(at) => (processed(at), 0.0),
                    Measure::Grade(d0, at) => (mass(d0, at), ton[d0]),
                    Measure::Attr(at, Some(d0)) => (mass(d0, at), 0.0),
                    Measure::Attr(at, None) => ((0..nd).map(|d| mass(d, at)).sum(), 0.0),
                };
                out[lay.a(row) + sc] = a;
                out[lay.b(row) + sc] = b;
            }
        }
        out[lay.ev()] = ev.total();
        out[lay.ev() + 1] = ev.total();
        out[lay.ev() + 2] = f64::NAN;
    }

    /// Coefficient records and destinations of every unit of a chunk, computed in parallel
    /// over units; each record depends on its unit alone, so the thread count does not matter.
    pub fn chunk(&self, view: &RealizationChunkView<'_>, coef: &mut Vec<f64>, dest: &mut Vec<u32>) {
        use rayon::prelude::*;
        let k = self.layout().k();
        let s = self.s.max(1);
        coef.clear();
        coef.resize(view.num_units * k, 0.0);
        dest.clear();
        dest.resize(view.num_units * self.s, 0);
        coef.par_chunks_mut(k)
            .zip(dest.par_chunks_mut(s))
            .enumerate()
            .for_each(|(u, (out, d))| self.unit(view, u, out, d));
    }
}
