//! The availability calendar and bucket capacities `U[e, b] = H_b * alpha[b, e] * K_e * R_e`.

use std::collections::BTreeMap;

use minescheduling_core::error::{check_len, check_nonneg, check_pos, invalid};
use minescheduling_core::{Result, impl_json};
use serde::{Deserialize, Serialize};

/// Hours in a Julian year (365.25 days), which converts bucket hours to discounting years.
pub const HOURS_PER_YEAR: f64 = 8766.0;

/// Ordered calendar buckets, the long-term period each one belongs to, and the fraction
/// of each bucket every named resource is available.
///
/// Bucket `b` ends at `tau_b = sum_{u <= b} hours[u] / 8766` years and is discounted by
/// `(1 + r)^(-tau_b)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AvailabilityCalendar {
    pub labels: Vec<String>,
    pub bucket_hours: Vec<f64>,
    pub parent_period: Vec<u16>,
    pub discount_rate_annual: f64,
    pub discount_factors: Vec<f64>,
    /// Availability in [0, 1] per resource and bucket; key order is deterministic.
    pub availability: BTreeMap<String, Vec<f64>>,
}

#[derive(Deserialize)]
struct CalendarDto {
    labels: Vec<String>,
    bucket_hours: Vec<f64>,
    parent_period: Vec<u16>,
    discount_rate_annual: f64,
    availability: BTreeMap<String, Vec<f64>>,
}

impl AvailabilityCalendar {
    /// Parent periods must be non-decreasing, so every parent period owns one contiguous run
    /// of buckets.
    pub fn new(
        labels: Vec<String>,
        bucket_hours: Vec<f64>,
        parent_period: Vec<u16>,
        availability: BTreeMap<String, Vec<f64>>,
        discount_rate_annual: f64,
    ) -> Result<Self> {
        let nb = bucket_hours.len();
        if nb == 0 {
            return Err(invalid("a calendar needs at least one bucket"));
        }
        check_len(labels.len(), nb, "bucket_labels")?;
        check_len(parent_period.len(), nb, "parent_period_index")?;
        for (b, &h) in bucket_hours.iter().enumerate() {
            check_pos(h, &format!("bucket_hours[{b}]"))?;
        }
        if let Some(b) = (1..nb).find(|&b| parent_period[b] < parent_period[b - 1]) {
            return Err(invalid(format!(
                "parent_period_index must be non-decreasing; bucket {b} goes back from {} to {}",
                parent_period[b - 1],
                parent_period[b]
            )));
        }
        for (name, values) in &availability {
            check_len(values.len(), nb, &format!("availability of {name:?}"))?;
            if let Some(b) = values.iter().position(|a| !(0.0..=1.0).contains(a)) {
                return Err(invalid(format!(
                    "availability of {name:?} in bucket {b} must lie in [0, 1]; got {}",
                    values[b]
                )));
            }
        }
        check_nonneg(discount_rate_annual, "discount_rate_annual")?;
        let mut tau = 0.0;
        let discount_factors = bucket_hours
            .iter()
            .map(|h| {
                tau += h / HOURS_PER_YEAR;
                (1.0 + discount_rate_annual).powf(-tau)
            })
            .collect();
        Ok(Self {
            labels,
            bucket_hours,
            parent_period,
            discount_rate_annual,
            discount_factors,
            availability,
        })
    }

    pub fn num_buckets(&self) -> usize {
        self.bucket_hours.len()
    }

    /// Bucket duration in years.
    pub fn bucket_years(&self) -> Vec<f64> {
        self.bucket_hours
            .iter()
            .map(|h| h / HOURS_PER_YEAR)
            .collect()
    }

    /// First and last bucket of parent period `t`, or None when no bucket maps to it.
    pub fn window(&self, t: usize) -> Option<(usize, usize)> {
        let target = u16::try_from(t).ok()?;
        let first = self.parent_period.partition_point(|&p| p < target);
        if first == self.parent_period.len() || self.parent_period[first] != target {
            return None;
        }
        let len = self.parent_period[first..].partition_point(|&p| p <= target);
        Some((first, first + len - 1))
    }

    /// Availability of `resource` in bucket `b`; 1 for resources the calendar does not list.
    pub fn alpha(&self, resource: &str, b: usize) -> f64 {
        self.availability.get(resource).map_or(1.0, |v| v[b])
    }

    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string(self)
            .map_err(|e| invalid(format!("AvailabilityCalendar to_json: {e}")))
    }

    /// Rebuilds from the stored inputs, so the discount factors are recomputed.
    pub fn from_json(text: &str) -> Result<Self> {
        let d: CalendarDto = serde_json::from_str(text)
            .map_err(|e| invalid(format!("AvailabilityCalendar from_json: {e}")))?;
        Self::new(
            d.labels,
            d.bucket_hours,
            d.parent_period,
            d.availability,
            d.discount_rate_annual,
        )
    }
}

/// What an equipment or plant limit consumes per unit extracted.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RateTarget {
    /// Rock tonnes mined.
    TotalTonnes,
    /// Tonnes sent to the named destination.
    DestinationTonnes(String),
    /// The named per-unit quantity (development metres, backfill cubic metres, ...).
    Attribute(String),
}

impl RateTarget {
    /// `"total_tonnes"`, `"destination_tonnes:<name>"`, `"attribute:<name>"`, or the
    /// shorthands `"dev_metres"` and `"backfill_m3"` for the attributes of those names.
    pub fn parse(target: &str) -> Result<Self> {
        if target == "total_tonnes" {
            return Ok(Self::TotalTonnes);
        }
        if matches!(target, "dev_metres" | "backfill_m3") {
            return Ok(Self::Attribute(target.to_string()));
        }
        if let Some(name) = target.strip_prefix("destination_tonnes:")
            && !name.is_empty()
        {
            return Ok(Self::DestinationTonnes(name.to_string()));
        }
        if let Some(name) = target.strip_prefix("attribute:")
            && !name.is_empty()
        {
            return Ok(Self::Attribute(name.to_string()));
        }
        Err(invalid(format!(
            "rate target {target:?} is not \"total_tonnes\", \"destination_tonnes:<name>\", \
             \"attribute:<name>\", \"dev_metres\", or \"backfill_m3\""
        )))
    }

    pub fn as_string(&self) -> String {
        match self {
            Self::TotalTonnes => "total_tonnes".into(),
            Self::DestinationTonnes(d) => format!("destination_tonnes:{d}"),
            Self::Attribute(a) if matches!(a.as_str(), "dev_metres" | "backfill_m3") => a.clone(),
            Self::Attribute(a) => format!("attribute:{a}"),
        }
    }
}

/// A resource that processes `nominal_rate_per_hour` per active unit while available.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EquipmentRateLimit {
    pub resource_name: String,
    pub target: RateTarget,
    pub nominal_rate_per_hour: f64,
    pub max_units_active: u32,
}

impl EquipmentRateLimit {
    fn validate(&self) -> Result<()> {
        if self.resource_name.is_empty() {
            return Err(invalid(
                "an equipment limit needs a non-empty resource_name",
            ));
        }
        check_nonneg(
            self.nominal_rate_per_hour,
            &format!("nominal_rate_per_hour of {:?}", self.resource_name),
        )?;
        if self.max_units_active == 0 {
            return Err(invalid(format!(
                "max_units_active of {:?} must be at least 1",
                self.resource_name
            )));
        }
        RateTarget::parse(&self.target.as_string())?;
        Ok(())
    }

    pub fn new(
        resource_name: String,
        target: &str,
        nominal_rate_per_hour: f64,
        max_units_active: u32,
    ) -> Result<Self> {
        let out = Self {
            target: RateTarget::parse(target)?,
            resource_name,
            nominal_rate_per_hour,
            max_units_active,
        };
        out.validate()?;
        Ok(out)
    }

    /// `U[b] = H_b * alpha[b] * K * R` for every bucket.
    pub fn capacity(&self, calendar: &AvailabilityCalendar) -> Vec<f64> {
        let units = self.max_units_active as f64;
        let rate = self.nominal_rate_per_hour;
        match calendar.availability.get(&self.resource_name) {
            Some(avail) => calendar
                .bucket_hours
                .iter()
                .zip(avail.iter())
                .map(|(&h, &a)| h * a * units * rate)
                .collect(),
            None => calendar
                .bucket_hours
                .iter()
                .map(|&h| h * units * rate)
                .collect(),
        }
    }
}

impl_json!(
    EquipmentRateLimit,
    "EquipmentRateLimit",
    EquipmentRateLimit::validate
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capacity_scales_by_hours_availability_units_and_rate() {
        let mut avail = BTreeMap::new();
        avail.insert("shovel".to_string(), vec![0.5, 0.0, 1.0]);
        let cal = AvailabilityCalendar::new(
            vec!["a".into(), "b".into(), "c".into()],
            vec![100.0, 100.0, 50.0],
            vec![0, 0, 1],
            avail,
            0.1,
        )
        .unwrap();
        let lim = EquipmentRateLimit::new("shovel".into(), "total_tonnes", 10.0, 2).unwrap();
        assert_eq!(lim.capacity(&cal), vec![1000.0, 0.0, 1000.0]);
        assert_eq!(cal.window(0), Some((0, 1)));
        assert_eq!(cal.window(1), Some((2, 2)));
        assert_eq!(cal.window(2), None);
        let tau = 200.0 / HOURS_PER_YEAR;
        assert!((cal.discount_factors[1] - 1.1f64.powf(-tau)).abs() < 1e-15);
        let back = AvailabilityCalendar::from_json(&cal.to_json().unwrap()).unwrap();
        assert_eq!(back, cal);
    }

    #[test]
    fn rejects_bad_calendars_and_targets() {
        let one = |h: f64, p: Vec<u16>| {
            AvailabilityCalendar::new(
                vec!["a".into(); p.len()],
                vec![h; p.len()],
                p,
                BTreeMap::new(),
                0.0,
            )
        };
        assert!(one(-1.0, vec![0]).is_err());
        assert!(one(1.0, vec![1, 0]).is_err());
        let mut avail = BTreeMap::new();
        avail.insert("x".to_string(), vec![1.5]);
        assert!(
            AvailabilityCalendar::new(vec!["a".into()], vec![1.0], vec![0], avail, 0.0).is_err()
        );
        assert!(RateTarget::parse("metres").is_err());
        assert_eq!(
            RateTarget::parse("dev_metres").unwrap(),
            RateTarget::Attribute("dev_metres".into())
        );
        assert!(EquipmentRateLimit::new("e".into(), "total_tonnes", 1.0, 0).is_err());
    }
}
