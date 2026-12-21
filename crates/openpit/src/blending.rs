//! Linearized head-grade blending bounds at processing destinations.

use minescheduling_core::error::{check_nonneg, check_pos, invalid};
use minescheduling_core::{Result, impl_json};
use serde::{Deserialize, Serialize};

/// Lower and upper head-grade bounds on one attribute of one processing destination.
///
/// A bound list is empty (no bound), one value for every period, or one value per period,
/// where None leaves that period unbounded. With a penalty the bounds are soft: each unit of
/// excess attribute mass (tonnes times grade) costs `soft_penalty_per_unit`, discounted.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BlendingConstraint {
    pub destination: String,
    pub attribute: String,
    pub min_grade: Vec<Option<f64>>,
    pub max_grade: Vec<Option<f64>>,
    pub soft_penalty_per_unit: Option<f64>,
}

impl BlendingConstraint {
    pub fn validate(&self) -> Result<()> {
        let what = format!(
            "blending bound on {:?} at {:?}",
            self.attribute, self.destination
        );
        if self.destination.is_empty() || self.attribute.is_empty() {
            return Err(invalid(format!(
                "{what} needs a destination and an attribute"
            )));
        }
        let all = self.min_grade.iter().chain(&self.max_grade);
        if !all.clone().any(Option::is_some) {
            return Err(invalid(format!(
                "{what} has neither a min_grade nor a max_grade"
            )));
        }
        for &v in all.flatten() {
            check_nonneg(v, &format!("{what} grade bound"))?;
        }
        if let Some(p) = self.soft_penalty_per_unit {
            check_pos(p, &format!("{what} soft_penalty_per_unit"))?;
        }
        Ok(())
    }

    /// The bounds of `list` spread over `num_periods`.
    pub fn per_period(&self, list: &[Option<f64>], num_periods: usize) -> Result<Vec<Option<f64>>> {
        match list.len() {
            0 => Ok(vec![None; num_periods]),
            1 => Ok(vec![list[0]; num_periods]),
            l if l == num_periods => Ok(list.to_vec()),
            l => Err(invalid(format!(
                "blending bound on {:?} at {:?} has {l} periods; the horizon has {num_periods}",
                self.attribute, self.destination
            ))),
        }
    }
}

impl_json!(BlendingConstraint, "blending", BlendingConstraint::validate);
