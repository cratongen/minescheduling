//! Grade-binned stockpiles: exact 1D bin-edge optimization, equal-tonnage quantile edges, and
//! the stockpile specification.

use minescheduling_core::error::{check_finite, check_len, check_nonneg, invalid};
use minescheduling_core::{DestinationRule, Result, impl_json};
use serde::{Deserialize, Serialize};

/// How default bin edges are chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EdgeMethod {
    /// Least `sum_j h_j m_j` (grade range times tonnes per bin), by exact dynamic programming.
    Dp,
    /// Equal-tonnage quantiles.
    Quantile,
}

impl EdgeMethod {
    pub fn parse(method: &str) -> Result<Self> {
        match method {
            "dp" => Ok(Self::Dp),
            "quantile" => Ok(Self::Quantile),
            other => Err(invalid(format!(
                "edge_method {other:?} is not \"dp\" or \"quantile\""
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dp => "dp",
            Self::Quantile => "quantile",
        }
    }
}

/// Distinct ascending grades and their summed tonnes, ignoring zero-tonne entries.
fn distinct(grades: &[f64], tonnes: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
    check_len(grades.len(), tonnes.len(), "grades")?;
    let mut pairs = Vec::with_capacity(grades.len());
    for (i, (&g, &t)) in grades.iter().zip(tonnes).enumerate() {
        if !(t.is_finite() && t >= 0.0) {
            check_nonneg(t, &format!("tonnes[{i}]"))?;
        }
        if t > 0.0 {
            if !g.is_finite() {
                check_finite(g, &format!("grades[{i}]"))?;
            }
            pairs.push((g, t));
        }
    }
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let (mut v, mut m): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
    for (g, t) in pairs {
        if v.last() == Some(&g) {
            *m.last_mut().unwrap() += t;
        } else {
            v.push(g);
            m.push(t);
        }
    }
    Ok((v, m))
}

/// Cost `(v[b-1] - v[a]) * (S[b] - S[a])` of the group of values `a..b`.
#[inline]
fn group_cost(v: &[f64], s: &[f64], a: usize, b: usize) -> f64 {
    (v[b - 1] - v[a]) * (s[b] - s[a])
}

/// Group starts of the least-cost split of the sorted values into `bins` non-empty groups.
///
/// The group cost satisfies the quadrangle inequality (for `a <= b <= c <= d` the difference
/// `w(a, d) + w(b, c) - w(a, c) - w(b, d)` expands to `(v_b - v_a)(S_d - S_c) + (v_d - v_c)(S_b - S_a) >= 0`),
/// so the leftmost optimal split point is monotone and divide and conquer finds the exact
/// optimum of each layer in `O(n log n)`.
fn optimal_starts(v: &[f64], s: &[f64], bins: usize) -> Vec<usize> {
    let n = v.len();
    if bins == 1 {
        return vec![0];
    }
    let stride = n + 1;
    let mut prev = vec![f64::INFINITY; stride];
    let mut cur = vec![f64::INFINITY; stride];
    for b in 1..=n {
        prev[b] = group_cost(v, s, 0, b);
    }
    let mut arg = vec![0usize; bins * stride];
    let mut stack: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(64);
    for j in 2..=bins {
        let row_off = (j - 1) * stride;
        if j == bins {
            let (mut best, mut best_a) = (f64::INFINITY, j - 1);
            for a in (j - 1)..n {
                let c = prev[a] + group_cost(v, s, a, n);
                if c < best {
                    best = c;
                    best_a = a;
                }
            }
            arg[row_off + n] = best_a;
            break;
        }
        let b_lo = j;
        let b_hi = n - (bins - j);
        cur[b_lo..=b_hi].fill(f64::INFINITY);
        stack.clear();
        stack.push((b_lo, b_hi, j - 1, b_hi - 1));
        while let Some((lo, hi, alo, ahi)) = stack.pop() {
            if lo > hi {
                continue;
            }
            let mid = lo + (hi - lo) / 2;
            let (mut best, mut best_a) = (f64::INFINITY, alo);
            for a in alo..=ahi.min(mid - 1) {
                let c = prev[a] + group_cost(v, s, a, mid);
                if c < best {
                    best = c;
                    best_a = a;
                }
            }
            cur[mid] = best;
            arg[row_off + mid] = best_a;
            if mid > lo {
                stack.push((lo, mid - 1, alo, best_a));
            }
            if mid < hi {
                stack.push((mid + 1, hi, best_a, ahi));
            }
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    let mut starts = vec![0usize; bins];
    let mut b = n;
    for j in (1..bins).rev() {
        let a = arg[j * stride + b];
        starts[j] = a;
        b = a;
    }
    starts
}

fn quantile_starts(s: &[f64], bins: usize) -> Vec<usize> {
    let n = s.len() - 1;
    let total = s[n];
    let mut starts = vec![0usize; bins];
    for j in 1..bins {
        let target = total * j as f64 / bins as f64;
        let b = (1 + s[1..=n].partition_point(|&x| x < target)).min(n);
        starts[j] = b.max(starts[j - 1] + 1).min(n - (bins - j));
    }
    starts
}

/// Bin edges of the grades and the error proxy `sum_j (max_j - min_j) * tonnes_j`.
///
/// The edges `a_0 < ... < a_J` put grade `g` in bin `j` when `a_j <= g < a_{j+1}`, the last bin
/// closed at `a_J`. Each `a_j` for `j < J` is the lowest grade of bin `j`, and `a_J` is the highest grade.
/// With fewer distinct grades than bins, every grade gets its own bin.
pub fn bin_edges(
    grades: &[f64],
    tonnes: &[f64],
    num_bins: usize,
    method: EdgeMethod,
) -> Result<(Vec<f64>, f64)> {
    if num_bins == 0 {
        return Err(invalid("num_bins must be at least 1"));
    }
    let (v, m) = distinct(grades, tonnes)?;
    if v.is_empty() {
        return Err(invalid("no grade has positive tonnes to bin"));
    }
    let n = v.len();
    let bins = num_bins.min(n);
    let mut s = vec![0.0; n + 1];
    for (b, &t) in m.iter().enumerate() {
        s[b + 1] = s[b] + t;
    }
    let starts = match method {
        EdgeMethod::Dp => optimal_starts(&v, &s, bins),
        EdgeMethod::Quantile => quantile_starts(&s, bins),
    };
    let mut edges: Vec<f64> = starts.iter().map(|&a| v[a]).collect();
    let mut top = v[n - 1];
    if let Some(&last_start) = edges.last()
        && !(last_start < top)
    {
        top = last_start.next_up();
        if !top.is_finite() {
            return Err(invalid("top bin edge overflows f64"));
        }
    }
    edges.push(top);
    let mut cost = 0.0;
    for j in 0..bins {
        let b = if j + 1 < bins { starts[j + 1] } else { n };
        cost += group_cost(&v, &s, starts[j], b);
    }
    Ok((edges, cost))
}

/// Bin of grade `g` under `edges`, or None outside `[a_0, a_J]`.
pub fn bin_of(edges: &[f64], g: f64) -> Option<usize> {
    if edges.len() < 2 {
        return None;
    }
    let jmax = edges.len() - 1;
    if !(g >= edges[0] && g <= edges[jmax]) {
        return None;
    }
    Some(edges[1..jmax].partition_point(|&e| e <= g))
}

/// A grade-binned stockpile.
///
/// A block can enter the stockpile when its `binning_attribute` lies in `[min_grade, max_grade]`
/// and inside the bin edges. Stockpiled tonnes pay the mining cost of the first reclaim
/// destination when mined, `holding_cost_per_t` per tonne of closing inventory each period,
/// and `reclaim_cost_per_t` plus the destination's processing cost when reclaimed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StockpileSpec {
    pub name: String,
    pub binning_attribute: String,
    pub num_bins: usize,
    pub bin_edges: Option<Vec<f64>>,
    pub edge_method: EdgeMethod,
    #[serde(with = "crate::nonfinite")]
    pub min_grade: Option<f64>,
    #[serde(with = "crate::nonfinite")]
    pub max_grade: Option<f64>,
    #[serde(with = "crate::nonfinite")]
    pub max_capacity_tonnes: Option<f64>,
    pub holding_cost_per_t: f64,
    pub reclaim_destinations: Vec<String>,
    pub reclaim_cost_per_t: f64,
}

impl StockpileSpec {
    pub fn validate(&self) -> Result<()> {
        let name = &self.name;
        if name.is_empty() || self.binning_attribute.is_empty() {
            return Err(invalid("a stockpile needs a name and a binning_attribute"));
        }
        if self.num_bins == 0 {
            return Err(invalid(format!("stockpile {name:?} needs num_bins >= 1")));
        }
        if let Some(e) = &self.bin_edges
            && (e.len() < 2
                || e.iter().any(|v| !v.is_finite())
                || e.windows(2).any(|w| !(w[0] < w[1])))
        {
            return Err(invalid(format!(
                "bin_edges of {name:?} must be at least 2 finite, strictly increasing values"
            )));
        }
        for (what, v) in [("min_grade", self.min_grade), ("max_grade", self.max_grade)] {
            if let Some(v) = v
                && !v.is_finite()
            {
                check_finite(v, &format!("{what} of {name:?}"))?;
            }
        }
        if let Some(c) = self.max_capacity_tonnes
            && !(c.is_finite() && c >= 0.0)
        {
            check_nonneg(c, &format!("max_capacity_tonnes of {name:?}"))?;
        }
        if !(self.holding_cost_per_t.is_finite() && self.holding_cost_per_t >= 0.0) {
            check_nonneg(
                self.holding_cost_per_t,
                &format!("holding_cost_per_t of {name:?}"),
            )?;
        }
        if !(self.reclaim_cost_per_t.is_finite() && self.reclaim_cost_per_t >= 0.0) {
            check_nonneg(
                self.reclaim_cost_per_t,
                &format!("reclaim_cost_per_t of {name:?}"),
            )?;
        }
        if self.reclaim_destinations.is_empty() {
            return Err(invalid(format!(
                "stockpile {name:?} needs a reclaim destination"
            )));
        }
        Ok(())
    }

    /// Resolves `self.reclaim_destinations` to indices in `dests`, checking each exists,
    /// is a processing destination, and appears once.
    pub fn resolve_reclaim(&self, dests: &[DestinationRule]) -> Result<Vec<usize>> {
        let name = &self.name;
        let mut reclaim = Vec::with_capacity(self.reclaim_destinations.len());
        for rd in &self.reclaim_destinations {
            let d = dests.iter().position(|d| &d.name == rd).ok_or_else(|| {
                invalid(format!(
                    "stockpile {name:?} reclaims to {rd:?}, which is not a destination"
                ))
            })?;
            if !dests[d].kind.is_processing() {
                return Err(invalid(format!(
                    "stockpile {name:?} reclaims to waste destination {rd:?}"
                )));
            }
            if reclaim.contains(&d) {
                return Err(invalid(format!("stockpile {name:?} names {rd:?} twice")));
            }
            reclaim.push(d);
        }
        Ok(reclaim)
    }

    /// Default lower grade floor: `min_grade` if given, else the breakeven reclaim grade of
    /// the best reclaim destination paying for binning attribute `q` (or `-inf` if none pays).
    pub fn default_floor(
        &self,
        dests: &[DestinationRule],
        reclaim: &[usize],
        dest_attr: &[Option<usize>],
        q: usize,
    ) -> f64 {
        self.min_grade.unwrap_or_else(|| {
            reclaim
                .iter()
                .filter(|&&d| dest_attr[d] == Some(q))
                .map(|&d| {
                    let pay = dests[d].recovery * dests[d].net_price;
                    if pay > 0.0 {
                        (dests[d].processing_cost_per_t + self.reclaim_cost_per_t) / pay
                    } else {
                        f64::INFINITY
                    }
                })
                .fold(f64::NEG_INFINITY, |a, b| {
                    if a == f64::NEG_INFINITY { b } else { a.min(b) }
                })
        })
    }
}

impl_json!(StockpileSpec, "stockpile", StockpileSpec::validate);

#[cfg(test)]
mod tests {
    use super::*;

    /// Every split of `n` sorted values into `k` non-empty groups.
    fn brute(v: &[f64], s: &[f64], k: usize, a: usize) -> f64 {
        let n = v.len();
        if k == 1 {
            return group_cost(v, s, a, n);
        }
        (a + 1..=n - (k - 1))
            .map(|b| group_cost(v, s, a, b) + brute(v, s, k - 1, b))
            .fold(f64::INFINITY, f64::min)
    }

    #[test]
    fn dp_matches_enumeration() {
        let mut rng = mineplanning_core::rng::Xoshiro256PlusPlus::seed(7);
        let mut uniform = || (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        for _ in 0..20 {
            let g: Vec<f64> = (0..12).map(|_| (uniform() * 30.0).round() / 10.0).collect();
            let t: Vec<f64> = (0..12).map(|_| 1.0 + uniform()).collect();
            let (v, m) = distinct(&g, &t).unwrap();
            let mut s = vec![0.0];
            for x in &m {
                s.push(s.last().unwrap() + x);
            }
            for k in 1..=4 {
                let (_, cost) = bin_edges(&g, &t, k, EdgeMethod::Dp).unwrap();
                let (_, q) = bin_edges(&g, &t, k, EdgeMethod::Quantile).unwrap();
                let best = brute(&v, &s, k, 0);
                assert!(
                    (cost - best).abs() <= 1e-12 * best.max(1.0),
                    "{cost} vs {best}"
                );
                assert!(cost <= q + 1e-12);
            }
        }
    }

    #[test]
    fn bins_of_edges() {
        let e = [0.5, 1.0, 2.0];
        assert_eq!(bin_of(&e, 0.4), None);
        assert_eq!(bin_of(&e, 0.5), Some(0));
        assert_eq!(bin_of(&e, 1.0), Some(1));
        assert_eq!(bin_of(&e, 2.0), Some(1));
        assert_eq!(bin_of(&e, 2.1), None);
    }
}
