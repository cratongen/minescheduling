use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{Result, SchedulingError, invalid};
use crate::problem::SideRow;

/// What a destination does with the material it receives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DestinationKind {
    Mill,
    Leach,
    Waste,
}

impl DestinationKind {
    pub fn parse(kind: &str) -> Result<Self> {
        match kind {
            "mill" => Ok(Self::Mill),
            "leach" => Ok(Self::Leach),
            "waste" => Ok(Self::Waste),
            other => Err(invalid(format!(
                "destination kind {other:?} is not \"mill\", \"leach\", or \"waste\""
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mill => "mill",
            Self::Leach => "leach",
            Self::Waste => "waste",
        }
    }

    pub fn is_processing(self) -> bool {
        !matches!(self, Self::Waste)
    }
}

/// One material sink and its undiscounted value function.
///
/// A mill or leach destination earns
/// `tonnes * (grade * recovery * net_price - processing_cost_per_t - mining_cost_per_t)`.
/// A waste destination earns `-tonnes * (mining_cost_per_t + processing_cost_per_t)`,
/// where the processing cost is the dumping cost.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DestinationRule {
    pub name: String,
    pub kind: DestinationKind,
    pub metal_attribute: Option<String>,
    pub recovery: f64,
    pub net_price: f64,
    pub processing_cost_per_t: f64,
    pub mining_cost_per_t: f64,
}

impl DestinationRule {
    pub fn new(
        name: String,
        kind: DestinationKind,
        metal_attribute: Option<String>,
        recovery: f64,
        net_price: f64,
        processing_cost_per_t: f64,
        mining_cost_per_t: f64,
    ) -> Result<Self> {
        if name.is_empty() {
            return Err(invalid("a destination needs a non-empty name"));
        }
        match (kind.is_processing(), &metal_attribute) {
            (true, None) => {
                return Err(invalid(format!(
                    "{} destination {name:?} needs a metal_attribute",
                    kind.as_str()
                )));
            }
            (false, Some(_)) => {
                return Err(invalid(format!(
                    "waste destination {name:?} takes no metal_attribute"
                )));
            }
            _ => {}
        }
        if !(recovery.is_finite() && (0.0..=1.0).contains(&recovery)) {
            return Err(invalid(format!(
                "recovery of {name:?} must be in [0, 1]; got {recovery}"
            )));
        }
        for (what, v) in [
            ("net_price", net_price),
            ("processing_cost_per_t", processing_cost_per_t),
            ("mining_cost_per_t", mining_cost_per_t),
        ] {
            if !(v.is_finite() && v >= 0.0) {
                return Err(invalid(format!(
                    "{what} of {name:?} must be finite and >= 0; got {v}"
                )));
            }
        }
        Ok(Self {
            name,
            kind,
            metal_attribute,
            recovery,
            net_price,
            processing_cost_per_t,
            mining_cost_per_t,
        })
    }

    /// Undiscounted value of sending `tonnes` at `grade` here.
    pub fn value(&self, tonnes: f64, grade: f64) -> f64 {
        if self.kind.is_processing() {
            tonnes
                * (grade * self.recovery * self.net_price
                    - self.processing_cost_per_t
                    - self.mining_cost_per_t)
        } else {
            -tonnes * (self.mining_cost_per_t + self.processing_cost_per_t)
        }
    }
}

/// Best destination and its value per block.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockEconomics {
    pub value: Vec<f64>,
    pub destination: Vec<u32>,
}

/// Checks the destination list: at least one, unique names.
pub fn check_destinations(dests: &[DestinationRule]) -> Result<()> {
    if dests.is_empty() {
        return Err(invalid("pass at least one destination"));
    }
    for (a, da) in dests.iter().enumerate() {
        if dests[..a].iter().any(|db| db.name == da.name) {
            return Err(invalid(format!(
                "destination name {:?} appears twice",
                da.name
            )));
        }
    }
    Ok(())
}

/// Checks block tonnes and the attribute columns the destinations and capacities read,
/// and zeroes the attributes of zero-tonne (air) blocks.
pub fn check_blocks(
    tonnes: &[f64],
    attributes: &mut BTreeMap<String, Vec<f64>>,
    needed: &[String],
) -> Result<()> {
    for (i, &t) in tonnes.iter().enumerate() {
        if !(t.is_finite() && t >= 0.0) {
            return Err(invalid(format!(
                "tonnes[{i}] must be finite and >= 0; got {t}"
            )));
        }
    }
    for name in needed {
        if !attributes.contains_key(name) {
            let have: Vec<&String> = attributes.keys().collect();
            return Err(SchedulingError::MissingColumn(format!(
                "attribute {name:?} is not among the attributes passed ({have:?})"
            )));
        }
    }
    for (name, values) in attributes.iter_mut() {
        if values.len() != tonnes.len() {
            return Err(invalid(format!(
                "attribute {name:?} has {} values; there are {} blocks",
                values.len(),
                tonnes.len()
            )));
        }
        for (i, g) in values.iter_mut().enumerate() {
            if tonnes[i] == 0.0 {
                *g = 0.0;
            } else if !(g.is_finite() && *g >= 0.0) {
                return Err(invalid(format!(
                    "attribute {name:?} at block {i} must be finite and >= 0; got {g}"
                )));
            }
        }
    }
    Ok(())
}

/// Routes every block to its best destination. Ties go to waste first, then to the
/// earlier destination in the list.
pub fn evaluate_blocks(
    dests: &[DestinationRule],
    tonnes: &[f64],
    attributes: &BTreeMap<String, Vec<f64>>,
) -> Result<BlockEconomics> {
    check_destinations(dests)?;
    let mut order: Vec<usize> = (0..dests.len())
        .filter(|&d| !dests[d].kind.is_processing())
        .collect();
    order.extend((0..dests.len()).filter(|&d| dests[d].kind.is_processing()));
    let mut grades: Vec<Option<&[f64]>> = Vec::with_capacity(dests.len());
    for d in dests {
        grades.push(match &d.metal_attribute {
            None => None,
            Some(attr) => Some(attributes.get(attr).map(Vec::as_slice).ok_or_else(|| {
                SchedulingError::MissingColumn(format!(
                    "destination {:?} reads attribute {attr:?}, which was not passed",
                    d.name
                ))
            })?),
        });
    }
    let n = tonnes.len();
    let mut value = vec![0.0; n];
    let mut destination = vec![order[0] as u32; n];
    for i in 0..n {
        let mut best = f64::NEG_INFINITY;
        for &d in &order {
            let g = grades[d].map_or(0.0, |col| col[i]);
            let v = dests[d].value(tonnes[i], g);
            if v > best {
                best = v;
                destination[i] = d as u32;
            }
        }
        value[i] = if tonnes[i] == 0.0 { 0.0 } else { best };
    }
    Ok(BlockEconomics { value, destination })
}

/// What a capacity row measures.
#[derive(Clone, Debug, PartialEq)]
pub enum CapacityTarget {
    /// Rock tonnes mined.
    TotalTonnes,
    /// Tonnes sent to the named destination.
    DestinationTonnes(String),
    /// Contained metal (`tonnes * attribute`) sent to processing destinations.
    Metal(String),
}

impl CapacityTarget {
    pub fn parse(target: &str) -> Result<Self> {
        if target == "total_tonnes" {
            return Ok(Self::TotalTonnes);
        }
        if let Some(name) = target.strip_prefix("destination_tonnes:")
            && !name.is_empty()
        {
            return Ok(Self::DestinationTonnes(name.to_string()));
        }
        if let Some(attr) = target.strip_prefix("metal:")
            && !attr.is_empty()
        {
            return Ok(Self::Metal(attr.to_string()));
        }
        Err(invalid(format!(
            "capacity target {target:?} is not \"total_tonnes\", \"destination_tonnes:<name>\", or \"metal:<attribute>\""
        )))
    }
}

/// Upper and optional lower limits on one measured quantity in every period.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CapacityLimit {
    pub name: String,
    pub target: String,
    pub upper: Vec<Option<f64>>,
    pub lower: Option<Vec<Option<f64>>>,
}

impl CapacityLimit {
    pub fn new(
        name: String,
        target: String,
        upper: Vec<Option<f64>>,
        lower: Option<Vec<Option<f64>>>,
    ) -> Result<Self> {
        CapacityTarget::parse(&target)?;
        if name.is_empty() {
            return Err(invalid("a capacity needs a non-empty name"));
        }
        if let Some(lo) = &lower
            && lo.len() != upper.len()
        {
            return Err(invalid(format!(
                "capacity {name:?} has {} upper and {} lower limits",
                upper.len(),
                lo.len()
            )));
        }
        for (t, u) in upper.iter().enumerate() {
            let l = lower.as_ref().and_then(|lo| lo[t]);
            for (what, v) in [("upper", *u), ("lower", l)] {
                if let Some(v) = v
                    && !(v.is_finite() && v >= 0.0)
                {
                    return Err(invalid(format!(
                        "capacity {name:?} {what}[{t}] must be finite and >= 0; got {v}"
                    )));
                }
            }
            if let (Some(u), Some(l)) = (*u, l)
                && l > u
            {
                return Err(invalid(format!(
                    "capacity {name:?} in period {t} has lower {l} above upper {u}"
                )));
            }
        }
        Ok(Self {
            name,
            target,
            upper,
            lower,
        })
    }

    pub fn parsed_target(&self) -> CapacityTarget {
        CapacityTarget::parse(&self.target).expect("validated in new")
    }

    /// Attribute this capacity reads, if any.
    pub fn attribute(&self) -> Option<String> {
        match self.parsed_target() {
            CapacityTarget::Metal(attr) => Some(attr),
            _ => None,
        }
    }
}

/// Per-block consumption `q_{r,i}` and per-period limits of every capacity.
pub fn capacity_rows(
    caps: &[CapacityLimit],
    dests: &[DestinationRule],
    econ: &BlockEconomics,
    tonnes: &[f64],
    attributes: &BTreeMap<String, Vec<f64>>,
    num_periods: usize,
) -> Result<Vec<SideRow>> {
    let mut rows = Vec::with_capacity(caps.len());
    for (r, cap) in caps.iter().enumerate() {
        if caps[..r].iter().any(|c| c.name == cap.name) {
            return Err(invalid(format!(
                "capacity name {:?} appears twice",
                cap.name
            )));
        }
        if cap.upper.len() != num_periods {
            return Err(invalid(format!(
                "capacity {:?} has {} periods; the horizon has {num_periods}",
                cap.name,
                cap.upper.len()
            )));
        }
        let q: Vec<f64> = match cap.parsed_target() {
            CapacityTarget::TotalTonnes => tonnes.to_vec(),
            CapacityTarget::DestinationTonnes(name) => {
                let d = dests.iter().position(|d| d.name == name).ok_or_else(|| {
                    invalid(format!(
                        "capacity {:?} names destination {name:?}, which is not in the destination list",
                        cap.name
                    ))
                })? as u32;
                (0..tonnes.len())
                    .map(|i| {
                        if econ.destination[i] == d {
                            tonnes[i]
                        } else {
                            0.0
                        }
                    })
                    .collect()
            }
            CapacityTarget::Metal(attr) => {
                let g = attributes.get(&attr).ok_or_else(|| {
                    SchedulingError::MissingColumn(format!(
                        "capacity {:?} reads attribute {attr:?}, which was not passed",
                        cap.name
                    ))
                })?;
                (0..tonnes.len())
                    .map(|i| {
                        if dests[econ.destination[i] as usize].kind.is_processing() {
                            tonnes[i] * g[i]
                        } else {
                            0.0
                        }
                    })
                    .collect()
            }
        };
        let upper = cap
            .upper
            .iter()
            .map(|u| u.unwrap_or(f64::INFINITY))
            .collect();
        let lower = match &cap.lower {
            Some(lo) => lo.iter().map(|l| l.unwrap_or(0.0)).collect(),
            None => vec![0.0; num_periods],
        };
        rows.push(SideRow {
            name: cap.name.clone(),
            q,
            upper,
            lower,
        });
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dests() -> Vec<DestinationRule> {
        vec![
            DestinationRule::new(
                "mill".into(),
                DestinationKind::Mill,
                Some("cu".into()),
                0.9,
                100.0,
                10.0,
                2.0,
            )
            .unwrap(),
            DestinationRule::new(
                "waste".into(),
                DestinationKind::Waste,
                None,
                1.0,
                0.0,
                0.0,
                2.0,
            )
            .unwrap(),
        ]
    }

    #[test]
    fn best_destination_with_ties_to_waste() {
        let tonnes = vec![100.0, 100.0, 0.0];
        // 10 / (0.9 * 100) is the grade where milling pays the same as waste.
        let mut attrs = BTreeMap::from([("cu".to_string(), vec![0.5, 10.0 / 90.0, f64::NAN])]);
        check_blocks(&tonnes, &mut attrs, &["cu".to_string()]).unwrap();
        let e = evaluate_blocks(&dests(), &tonnes, &attrs).unwrap();
        assert_eq!(e.destination[0], 0);
        assert!((e.value[0] - 100.0 * (0.5 * 90.0 - 12.0)).abs() < 1e-9);
        assert_eq!(e.destination[2], 1);
        assert_eq!(e.value[2], 0.0);
        assert!(e.value[1] <= -200.0 + 1e-9);
    }

    #[test]
    fn capacity_targets_parse() {
        assert_eq!(
            CapacityTarget::parse("total_tonnes").unwrap(),
            CapacityTarget::TotalTonnes
        );
        assert!(CapacityTarget::parse("destination_tonnes:").is_err());
        assert!(CapacityTarget::parse("tonnes").is_err());
        assert!(
            CapacityLimit::new(
                "m".into(),
                "total_tonnes".into(),
                vec![Some(1.0)],
                Some(vec![Some(2.0)])
            )
            .is_err()
        );
    }
}
