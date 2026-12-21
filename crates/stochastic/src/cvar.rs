//! Lower-tail conditional value-at-risk of discrete outcomes (Rockafellar and Uryasev 2000).

use mineplanning_core::NeumaierSum;

/// `(CVaR_alpha, VaR_alpha)` of outcomes `x` with probabilities `p` (summing to 1) at tail
/// probability `alpha` in (0, 1].
///
/// `CVaR_alpha = max_eta { eta - (1 / alpha) sum_s p_s max(0, eta - x_s) }`, the mean of the
/// lowest `alpha` of the probability mass. The outcomes are sorted ascending (ties by index)
/// and mass is taken from the bottom until `alpha` is used; the boundary outcome gets the
/// fractional weight that is left, so `alpha * S` is never rounded to a whole scenario.
/// `VaR_alpha` is that boundary outcome, a maximizer `eta` of the formula above.
///
/// Returns `(0.0, 0.0)` when `x` or `p` is empty, and the worst-case positive-probability
/// outcome `(min_x, min_x)` when `alpha <= 0.0` (the `alpha -> 0+` limit) without dividing
/// by zero.
pub fn lower_tail(x: &[f64], p: &[f64], alpha: f64) -> (f64, f64) {
    debug_assert_eq!(x.len(), p.len());
    if x.is_empty() || p.is_empty() {
        return (0.0, 0.0);
    }
    let mut order: Vec<usize> = (0..x.len().min(p.len())).collect();
    order.sort_by(|&a, &b| x[a].total_cmp(&x[b]).then(a.cmp(&b)));
    if alpha <= 0.0 {
        let min_x = order
            .iter()
            .copied()
            .find(|&k| p[k] > 0.0)
            .map_or(x[order[0]], |k| x[k]);
        return (min_x, min_x);
    }
    let mut left = alpha;
    let mut acc = NeumaierSum::new();
    let mut var = x[order[0]];
    for &k in &order {
        if left <= 0.0 {
            break;
        }
        let w = p[k].min(left);
        acc.add(w * x[k]);
        left -= w;
        var = x[k];
    }
    // Rounding can leave a sliver of mass when alpha is 1; it belongs to the top outcome.
    if left > 0.0 {
        acc.add(left * var);
    }
    (acc.total() / alpha, var)
}

/// The Rockafellar-Uryasev objective `eta - (1 / alpha) sum_s p_s max(0, eta - x_s)` at `eta`.
pub fn rockafellar_uryasev(x: &[f64], p: &[f64], alpha: f64, eta: f64) -> f64 {
    let mut acc = NeumaierSum::new();
    for (xs, ps) in x.iter().zip(p) {
        acc.add(ps * (eta - xs).max(0.0));
    }
    eta - acc.total() / alpha
}

#[cfg(test)]
mod tests {
    use super::{lower_tail, rockafellar_uryasev};

    #[test]
    fn sorted_tail_mean_matches_the_linear_formula() {
        let x = [3.0, -1.0, 7.0, 2.0, 2.0, 10.0, -4.0, 5.0];
        let p = [0.125; 8];
        for &alpha in &[0.05, 0.125, 0.25, 0.3, 0.5, 0.71, 1.0] {
            let (cvar, var) = lower_tail(&x, &p, alpha);
            // The RU objective is concave and piecewise linear with breakpoints at the outcomes.
            let best = x
                .iter()
                .map(|&eta| rockafellar_uryasev(&x, &p, alpha, eta))
                .fold(f64::NEG_INFINITY, f64::max);
            assert!(
                (cvar - best).abs() < 1e-12,
                "alpha {alpha}: {cvar} vs {best}"
            );
            assert!((rockafellar_uryasev(&x, &p, alpha, var) - best).abs() < 1e-12);
        }
        // alpha = 1 is the mean; alpha * S = 2.4 puts 0.4 of a scenario on the third lowest.
        assert!((lower_tail(&x, &p, 1.0).0 - 24.0 / 8.0).abs() < 1e-12);
        let want = (-0.5 - 0.125 + 0.1) / 0.3;
        assert!((lower_tail(&x, &p, 0.3).0 - want).abs() < 1e-12);
    }
}
