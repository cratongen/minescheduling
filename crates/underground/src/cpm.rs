//! Critical-path early and late times over discrete periods.

/// Completion is tested at `W >= 1 - DONE_TOL` and snapped to 1, so sums such as
/// `1/3 + 1/3 + 1/3` never cost an extra period.
pub const DONE_TOL: f64 = 1e-9;

/// Periods an activity with per-period fractions `rho` needs from period `start`, or None
/// when it cannot finish within the horizon.
pub fn forward_duration(rho: &[f64], start: usize) -> Option<usize> {
    let mut cum = 0.0;
    for (k, &r) in rho.iter().enumerate().skip(start) {
        cum += r;
        if cum >= 1.0 - DONE_TOL {
            return Some(k + 1 - start);
        }
    }
    None
}

/// Periods an activity needs to finish in period `finish`, counting backwards.
pub fn backward_duration(rho: &[f64], finish: usize) -> Option<usize> {
    let mut cum = 0.0;
    for k in 0..=finish.min(rho.len().saturating_sub(1)) {
        cum += rho[finish - k];
        if cum >= 1.0 - DONE_TOL {
            return Some(k + 1);
        }
    }
    None
}

/// Earliest start and finish periods under unlimited period capacities: `ES_a = max(EF_i +
/// 1 + L_ai)` over predecessors (0 without), `EF_a = ES_a + D_a - 1` with `D_a` counted
/// from `ES_a`. None where an activity cannot finish within the horizon.
#[derive(Clone, Debug, PartialEq)]
pub struct EarlyTimes {
    pub es: Vec<Option<usize>>,
    pub ef: Vec<Option<usize>>,
}

/// `rho` is indexed `a * T + t`; `order` is a topological order.
pub fn early_times(
    preds: &[Vec<(usize, u16)>],
    order: &[usize],
    rho: &[f64],
    num_periods: usize,
) -> EarlyTimes {
    let n = preds.len();
    let tt = num_periods;
    let mut es = vec![None; n];
    let mut ef = vec![None; n];
    for &a in order {
        let mut start = Some(0usize);
        for &(i, lag) in &preds[a] {
            start = match (start, ef[i]) {
                (Some(s), Some(f)) => Some(s.max(f + 1 + lag as usize)),
                _ => None,
            };
        }
        let Some(s) = start.filter(|&s| s < tt) else {
            continue;
        };
        if let Some(d) = forward_duration(&rho[a * tt..(a + 1) * tt], s) {
            es[a] = Some(s);
            ef[a] = Some(s + d - 1);
        }
    }
    EarlyTimes { es, ef }
}

/// Latest start of each scheduled activity (`finish >= 0`) such that every scheduled
/// activity still finishes by the schedule's last finish period under the same arcs:
/// `LF_a = min(LS_j - 1 - L_ja)` over scheduled successors (the last finish without),
/// `LS_a = LF_a - D_a + 1` with `D_a` counted back from `LF_a`. None for unscheduled
/// activities.
pub fn late_starts(
    succs: &[Vec<(usize, u16)>],
    order: &[usize],
    rho: &[f64],
    num_periods: usize,
    finish: &[i32],
) -> Vec<Option<usize>> {
    let tt = num_periods;
    let n = succs.len();
    let mut ls: Vec<Option<usize>> = vec![None; n];
    let Some(end) = finish.iter().copied().filter(|&f| f >= 0).max() else {
        return ls;
    };
    for &a in order.iter().rev() {
        if finish[a] < 0 {
            continue;
        }
        let mut lf = end as i64;
        for &(j, lag) in &succs[a] {
            if finish[j] >= 0
                && let Some(s) = ls[j]
            {
                lf = lf.min(s as i64 - 1 - lag as i64);
            }
        }
        if lf < 0 {
            continue;
        }
        let lf = lf as usize;
        if let Some(d) = backward_duration(&rho[a * tt..(a + 1) * tt], lf) {
            ls[a] = Some(lf + 1 - d);
        }
    }
    ls
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thirds_take_three_periods() {
        let rho = [1.0 / 3.0; 5];
        assert_eq!(forward_duration(&rho, 0), Some(3));
        assert_eq!(forward_duration(&rho, 3), None);
        assert_eq!(backward_duration(&rho, 4), Some(3));
        assert_eq!(backward_duration(&rho, 1), None);
    }

    #[test]
    fn chain_with_lag() {
        // 0 -> 1 with lag 2; 0 takes two periods, 1 takes one.
        let preds = vec![vec![], vec![(0, 2)]];
        let succs = vec![vec![(1, 2)], vec![]];
        let rho = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let e = early_times(&preds, &[0, 1], &rho, 6);
        assert_eq!(e.es, vec![Some(0), Some(4)]);
        assert_eq!(e.ef, vec![Some(1), Some(4)]);
        let ls = late_starts(&succs, &[0, 1], &rho, 6, &[1, 5]);
        assert_eq!(ls, vec![Some(1), Some(5)]);
    }
}
