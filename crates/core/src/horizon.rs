use serde::{Deserialize, Serialize};

use crate::error::{Result, invalid};

/// Ordered strategic periods with end-of-period discount factors.
///
/// Period `t` ends at `tau_t = sum_{u <= t} period_years[u]`. The economic discount factor
/// is `(1 + d)^(-tau_t)` and the geological-risk factor is `(1 + r_g)^(-tau_t)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Horizon {
    pub period_years: Vec<f64>,
    pub cumulative_years: Vec<f64>,
    pub discount_rate: f64,
    pub geological_risk_rate: f64,
    pub economic_df: Vec<f64>,
    pub risk_df: Vec<f64>,
    pub labels: Vec<String>,
}

#[derive(Deserialize)]
struct HorizonDto {
    period_years: Vec<f64>,
    discount_rate: f64,
    geological_risk_rate: f64,
    labels: Vec<String>,
}

impl Horizon {
    /// `geological_risk_rate` defaults to `discount_rate`; labels default to `P1..PT`.
    pub fn new(
        period_years: Vec<f64>,
        discount_rate: f64,
        geological_risk_rate: Option<f64>,
        labels: Option<Vec<String>>,
    ) -> Result<Self> {
        if period_years.is_empty() {
            return Err(invalid("a horizon needs at least one period"));
        }
        if period_years.len() > u16::MAX as usize {
            return Err(invalid(format!(
                "a horizon holds at most {} periods; got {}",
                u16::MAX,
                period_years.len()
            )));
        }
        for (t, &d) in period_years.iter().enumerate() {
            if !(d.is_finite() && d > 0.0) {
                return Err(invalid(format!(
                    "period_years[{t}] must be finite and > 0; got {d}"
                )));
            }
        }
        let risk = geological_risk_rate.unwrap_or(discount_rate);
        for (name, rate) in [
            ("discount_rate", discount_rate),
            ("geological_risk_rate", risk),
        ] {
            if !(rate.is_finite() && rate >= 0.0) {
                return Err(invalid(format!(
                    "{name} must be finite and >= 0; got {rate}"
                )));
            }
        }
        let n = period_years.len();
        let labels = match labels {
            Some(l) if l.len() != n => {
                return Err(invalid(format!(
                    "labels has {} entries; the horizon has {n} periods",
                    l.len()
                )));
            }
            Some(l) => l,
            None => (1..=n).map(|t| format!("P{t}")).collect(),
        };
        let mut cumulative_years = Vec::with_capacity(n);
        let mut tau = 0.0;
        for &d in &period_years {
            tau += d;
            cumulative_years.push(tau);
        }
        let economic_df = cumulative_years
            .iter()
            .map(|&tau| (1.0 + discount_rate).powf(-tau))
            .collect();
        let risk_df = cumulative_years
            .iter()
            .map(|&tau| (1.0 + risk).powf(-tau))
            .collect();
        Ok(Self {
            period_years,
            cumulative_years,
            discount_rate,
            geological_risk_rate: risk,
            economic_df,
            risk_df,
            labels,
        })
    }

    pub fn num_periods(&self) -> usize {
        self.period_years.len()
    }

    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string(self).map_err(|e| invalid(format!("Horizon to_json: {e}")))
    }

    /// Rebuilds from the stored periods, rates, and labels, so the factors are recomputed.
    pub fn from_json(text: &str) -> Result<Self> {
        let dto: HorizonDto =
            serde_json::from_str(text).map_err(|e| invalid(format!("Horizon from_json: {e}")))?;
        Self::new(
            dto.period_years,
            dto.discount_rate,
            Some(dto.geological_risk_rate),
            Some(dto.labels),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::Horizon;

    #[test]
    fn discount_factors_follow_cumulative_time() {
        let h = Horizon::new(vec![1.0, 0.5, 2.0], 0.1, Some(0.2), None).unwrap();
        assert_eq!(h.cumulative_years, vec![1.0, 1.5, 3.5]);
        for (t, &tau) in [1.0f64, 1.5, 3.5].iter().enumerate() {
            assert!((h.economic_df[t] - 1.1f64.powf(-tau)).abs() < 1e-15);
            assert!((h.risk_df[t] - 1.2f64.powf(-tau)).abs() < 1e-15);
        }
        assert_eq!(h.labels, vec!["P1", "P2", "P3"]);
        let back = Horizon::from_json(&h.to_json().unwrap()).unwrap();
        assert_eq!(back, h);
    }

    #[test]
    fn rejects_bad_periods() {
        assert!(Horizon::new(vec![], 0.1, None, None).is_err());
        assert!(Horizon::new(vec![1.0, 0.0], 0.1, None, None).is_err());
        assert!(Horizon::new(vec![1.0], -0.1, None, None).is_err());
        assert!(Horizon::new(vec![1.0], 0.1, None, Some(vec![])).is_err());
    }
}
