//! Parent-period windows, the pre-solve capacity check, and reconciliation errors.

use std::collections::BTreeMap;

use minescheduling_core::error::{check_len, check_nonneg, invalid};
use minescheduling_core::{Result, SchedulingError, impl_json};
use serde::{Deserialize, Serialize};

use crate::calendar::{AvailabilityCalendar, EquipmentRateLimit, RateTarget};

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
    fn validate(&self) -> Result<()> {
        for (what, map) in [
            ("target_ore_tonnes", &self.target_ore_tonnes),
            ("target_metal", &self.target_metal),
        ] {
            for (k, &v) in map {
                check_nonneg(
                    v,
                    &format!("{what}[{k:?}] of parent period {}", self.parent_period),
                )?;
            }
        }
        Ok(())
    }

    pub fn new(
        parent_period: usize,
        unit_mask: Vec<bool>,
        target_ore_tonnes: BTreeMap<String, f64>,
        target_metal: BTreeMap<String, f64>,
        strict_reconciliation: bool,
    ) -> Result<Self> {
        let out = Self {
            parent_period,
            unit_mask,
            target_ore_tonnes,
            target_metal,
            strict_reconciliation,
        };
        out.validate()?;
        Ok(out)
    }
}

impl_json!(
    ParentPeriodTarget,
    "ParentPeriodTarget",
    ParentPeriodTarget::validate
);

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
    let mut w = Windows {
        start: vec![0; n],
        end: vec![calendar.num_buckets() - 1; n],
        target: vec![None; n],
        strict: vec![false; n],
    };
    for (k, tg) in targets.iter().enumerate() {
        check_len(
            tg.unit_mask.len(),
            n,
            &format!("unit_mask of parent period {}", tg.parent_period),
        )?;
        if targets[..k]
            .iter()
            .any(|o| o.parent_period == tg.parent_period)
        {
            return Err(invalid(format!(
                "parent period {} has two targets",
                tg.parent_period
            )));
        }
        let (s, e) = calendar.window(tg.parent_period).ok_or_else(|| {
            invalid(format!(
                "no calendar bucket belongs to parent period {}",
                tg.parent_period
            ))
        })?;
        for p in (0..n).filter(|&p| tg.unit_mask[p]) {
            if let Some(other) = w.target[p] {
                return Err(invalid(format!(
                    "unit {p} is in the masks of parent periods {} and {}",
                    targets[other].parent_period, tg.parent_period
                )));
            }
            (w.start[p], w.end[p], w.target[p], w.strict[p]) =
                (s, e, Some(k), tg.strict_reconciliation);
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
    caps: &[Vec<f64>],
    tonnes: &[f64],
    attributes: &BTreeMap<String, Vec<f64>>,
) -> Result<()> {
    for tg in targets.iter().filter(|t| t.strict_reconciliation) {
        let Some((s, e)) = calendar.window(tg.parent_period) else {
            continue;
        };
        let masked_sum = |col: &[f64]| -> f64 {
            col.iter()
                .zip(&tg.unit_mask)
                .filter(|&(_, &m)| m)
                .map(|(&v, _)| v)
                .sum()
        };
        for (l, lim) in limits.iter().enumerate() {
            let required = match &lim.target {
                RateTarget::TotalTonnes => masked_sum(tonnes),
                RateTarget::Attribute(a) => masked_sum(&attributes[a]),
                RateTarget::DestinationTonnes(d) => {
                    tg.target_ore_tonnes.get(d).copied().unwrap_or(0.0)
                }
            };
            let available: f64 = caps[l][s..=e].iter().sum();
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
