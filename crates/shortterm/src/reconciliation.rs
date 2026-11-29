//! Parent-period windows, the pre-solve capacity check, and reconciliation errors.

use std::collections::BTreeMap;

use minescheduling_core::{Result, SchedulingError};
use serde::{Deserialize, Serialize};

use crate::calendar::{AvailabilityCalendar, EquipmentRateLimit, RateTarget};

fn bad(message: impl Into<String>) -> SchedulingError {
    SchedulingError::InvalidInput(message.into())
}

/// The units a long-term schedule mines in `parent_period`, and the totals the short-term
/// buckets of that period must deliver.
///
/// `target_ore_tonnes[d]` fixes the tonnes sent to destination `d` over the period's
/// buckets; `target_metal[a]` fixes the contained metal (tonnes times attribute `a`) sent
/// to processing destinations. Under `strict_reconciliation` every unit of the mask is
/// mined out by the period's last bucket; otherwise units may stay partly in place.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParentPeriodTarget {
    pub parent_period: usize,
    pub unit_mask: Vec<bool>,
    pub target_ore_tonnes: BTreeMap<String, f64>,
    pub target_metal: BTreeMap<String, f64>,
    pub strict_reconciliation: bool,
}

impl ParentPeriodTarget {
    pub fn new(
        parent_period: usize,
        unit_mask: Vec<bool>,
        target_ore_tonnes: BTreeMap<String, f64>,
        target_metal: BTreeMap<String, f64>,
        strict_reconciliation: bool,
    ) -> Result<Self> {
        for (what, map) in [
            ("target_ore_tonnes", &target_ore_tonnes),
            ("target_metal", &target_metal),
        ] {
            for (k, v) in map {
                if !(v.is_finite() && *v >= 0.0) {
                    return Err(bad(format!(
                        "{what}[{k:?}] of parent period {parent_period} must be finite and >= 0; got {v}"
                    )));
                }
            }
        }
        Ok(Self {
            parent_period,
            unit_mask,
            target_ore_tonnes,
            target_metal,
            strict_reconciliation,
        })
    }

    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string(self).map_err(|e| bad(format!("ParentPeriodTarget to_json: {e}")))
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let s: Self = serde_json::from_str(text)
            .map_err(|e| bad(format!("ParentPeriodTarget from_json: {e}")))?;
        Self::new(
            s.parent_period,
            s.unit_mask,
            s.target_ore_tonnes,
            s.target_metal,
            s.strict_reconciliation,
        )
    }
}

/// Bucket window `[start, end]` of every unit, its target index, and whether it must be
/// mined out by `end`. Units outside every mask may go in any bucket and are optional.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Windows {
    pub start: Vec<usize>,
    pub end: Vec<usize>,
    pub target: Vec<Option<usize>>,
    pub strict: Vec<bool>,
}

pub(crate) fn unit_windows(
    n: usize,
    calendar: &AvailabilityCalendar,
    targets: &[ParentPeriodTarget],
) -> Result<Windows> {
    let last = calendar.num_buckets() - 1;
    let mut w = Windows {
        start: vec![0; n],
        end: vec![last; n],
        target: vec![None; n],
        strict: vec![false; n],
    };
    for (k, tg) in targets.iter().enumerate() {
        if tg.unit_mask.len() != n {
            return Err(bad(format!(
                "unit_mask of parent period {} has {} entries; there are {n} units",
                tg.parent_period,
                tg.unit_mask.len()
            )));
        }
        if targets[..k]
            .iter()
            .any(|o| o.parent_period == tg.parent_period)
        {
            return Err(bad(format!(
                "parent period {} has two targets",
                tg.parent_period
            )));
        }
        let (s, e) = calendar.window(tg.parent_period).ok_or_else(|| {
            bad(format!(
                "no calendar bucket belongs to parent period {}",
                tg.parent_period
            ))
        })?;
        for p in (0..n).filter(|&p| tg.unit_mask[p]) {
            if let Some(other) = w.target[p] {
                return Err(bad(format!(
                    "unit {p} is in the masks of parent periods {} and {}",
                    targets[other].parent_period, tg.parent_period
                )));
            }
            w.start[p] = s;
            w.end[p] = e;
            w.target[p] = Some(k);
            w.strict[p] = tg.strict_reconciliation;
        }
    }
    Ok(w)
}

/// `CapacityShortfall` when a strict parent period needs more of a limit than its buckets
/// offer: total tonnes or an attribute of its units, or a fixed destination target.
pub(crate) fn check_capacity(
    calendar: &AvailabilityCalendar,
    targets: &[ParentPeriodTarget],
    limits: &[EquipmentRateLimit],
    tonnes: &[f64],
    attributes: &BTreeMap<String, Vec<f64>>,
) -> Result<()> {
    for tg in targets.iter().filter(|t| t.strict_reconciliation) {
        let Some((s, e)) = calendar.window(tg.parent_period) else {
            continue;
        };
        for lim in limits {
            let required: f64 = match &lim.target {
                RateTarget::TotalTonnes => (0..tonnes.len())
                    .filter(|&p| tg.unit_mask[p])
                    .map(|p| tonnes[p])
                    .sum(),
                RateTarget::Attribute(a) => {
                    let col = &attributes[a];
                    (0..tonnes.len())
                        .filter(|&p| tg.unit_mask[p])
                        .map(|p| col[p])
                        .sum()
                }
                RateTarget::DestinationTonnes(d) => {
                    tg.target_ore_tonnes.get(d).copied().unwrap_or(0.0)
                }
            };
            let available: f64 = lim.capacity(calendar)[s..=e].iter().sum();
            if required > available + 1e-9 * available.max(1.0) {
                return Err(SchedulingError::CapacityShortfall {
                    period: tg.parent_period,
                    resource: lim.resource_name.clone(),
                    required,
                    available,
                });
            }
        }
    }
    Ok(())
}
