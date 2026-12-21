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
    let n = x.len().min(p.len());
    if n == 0 {
        return (0.0, 0.0);
    }
    let uniform_p = n >= 16 && p[0] > 0.0 && p[..n].iter().all(|&q| q == p[0]);
    let mut order = Vec::with_capacity(if alpha <= 0.0 { 0 } else { n });
    lower_tail_with_scratch(x, p, alpha, &mut order, uniform_p)
}

/// Zero-allocation [`lower_tail`] reusing `order` as scratch.
///
/// When `uniform_p` is true and the required tail length `k < n / 2`, uses
/// `select_nth_unstable_by` in O(S) and sorts only `..k` in O(k log k), preserving the exact
/// `(x, idx)` tie-break and bit-exact ascending `NeumaierSum` order.
pub(crate) fn lower_tail_with_scratch(
    x: &[f64],
    p: &[f64],
    alpha: f64,
    order: &mut Vec<usize>,
    uniform_p: bool,
) -> (f64, f64) {
    debug_assert_eq!(x.len(), p.len());
    let n = x.len().min(p.len());
    if n == 0 {
        return (0.0, 0.0);
    }
    let cmp = |&a: &usize, &b: &usize| x[a].total_cmp(&x[b]).then(a.cmp(&b));
    if alpha <= 0.0 {
        let mut best_pos: Option<usize> = None;
        let mut best_any = 0usize;
        for i in 0..n {
            if cmp(&i, &best_any).is_lt() {
                best_any = i;
            }
            if p[i] > 0.0 && best_pos.is_none_or(|b| cmp(&i, &b).is_lt()) {
                best_pos = Some(i);
            }
        }
        let min_x = x[best_pos.unwrap_or(best_any)];
        return (min_x, min_x);
    }
    order.clear();
    order.extend(0..n);
    let prefix = if uniform_p && p[0] > 0.0 {
        // +1 margin covers any floating-point subtraction sliver at the tail boundary.
        let k = ((alpha / p[0]).ceil() as usize).saturating_add(1).min(n);
        if k > 0 && k < n / 2 {
            order.select_nth_unstable_by(k - 1, cmp);
            order[..k].sort_unstable_by(cmp);
            k
        } else {
            order.sort_unstable_by(cmp);
            n
        }
    } else {
        order.sort_unstable_by(cmp);
        n
    };
    let mut left = alpha;
    let mut acc = NeumaierSum::new();
    let mut var = x[order[0]];
    for &k in &order[..prefix] {
        if left <= 0.0 {
            break;
        }
        let w = p[k].min(left);
        acc.add(w * x[k]);
        left -= w;
        var = x[k];
    }
    // Safety fallback if rounding left mass beyond `prefix` when `prefix < n`.
    if left > 0.0 && prefix < n {
        order[prefix..].sort_unstable_by(cmp);
        for &k in &order[prefix..] {
            if left <= 0.0 {
                break;
            }
            let w = p[k].min(left);
            acc.add(w * x[k]);
            left -= w;
            var = x[k];
        }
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

    #[test]
    fn quickselect_uniform_tail_is_bit_identical_to_full_sort() {
        let s = 64;
        let x: Vec<f64> = (0..s)
            .map(|i| (((i * 37 + 13) % 19) as f64 - 9.0) * 1.25)
            .collect();
        let p = vec![1.0 / s as f64; s];
        let mut scratch = Vec::new();
        for &alpha in &[0.0, 0.01, 0.05, 0.1, 0.15, 0.25, 0.49, 0.5, 0.75, 1.0] {
            let (c_fast, v_fast) =
                super::lower_tail_with_scratch(&x, &p, alpha, &mut scratch, true);
            let (c_full, v_full) =
                super::lower_tail_with_scratch(&x, &p, alpha, &mut scratch, false);
            assert_eq!(
                c_fast.to_bits(),
                c_full.to_bits(),
                "cvar mismatch at alpha={alpha}"
            );
            assert_eq!(
                v_fast.to_bits(),
                v_full.to_bits(),
                "var mismatch at alpha={alpha}"
            );
        }
    }
}
