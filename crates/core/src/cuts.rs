//! Capacity probing and Diamond cuts: two tightenings of the LP relaxation that every integer
//! schedule within the upper limits already meets, so the LP bound stays a bound.
//!
//! Probing. A unit mined by period `t` has its cone (itself and every unit it needs) mined by
//! `t`, and no unit `u` goes before `earliest[u]`. So for every `tau <= t` the cone units that
//! open at `tau` or later fit under the upper limits of `tau..=t`. Probing raises `earliest`
//! to the first `t` where that holds on every row.
//!
//! Diamond cuts. The diamond `D(a, b)` of a unit `b` and a unit `a` it needs holds `a`, `b`,
//! and every unit that needs `a` and that `b` needs. With `a` mined in period `s` or later and
//! `b` by `t`, all of `D(a, b)` is mined in `s..=t`, each unit from its own earliest period.
//! Where the limits of `s..=t` cannot take that, `y[b, t] <= y[a, s - 1]`. For each
//! `(a, b, t)` the least such `s` gives the cut that implies the others. It is an arc of the
//! time-expanded graph, so the Bienstock-Zuckerberg pricing stays a maximum closure and the
//! master gains no row. A sinking rate enters through `earliest`: a diamond that reaches a
//! deep bench has less room in the periods before that bench opens.
//!
//! Rudge, Hill, Place and Poblete (Strategic Mine Planning 2026, p. 491) add probing and
//! Diamond cuts to bench-based models for extraction capacity and sinking rate, and do not
//! state their form. The form above is this crate's.

use crate::error::Result;
use crate::memory::ensure_budget;
use crate::problem::{CAP_TOL, Problem};

/// `y[unit, period] <= y[needs, by]`: `unit` mined by `period` has `needs` mined by `by`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimeCut {
    pub unit: u32,
    pub period: u32,
    pub needs: u32,
    pub by: u32,
}

/// `q` is over `room` by more than the tolerance the capacity check gives a schedule.
fn exceeds(q: f64, room: f64) -> bool {
    q > room + 1e-9 * room.max(1.0)
}

/// Consumption of the units in `members` that open at each period or later, per row:
/// `suf[k * (T + 1) + tau]`.
fn suffix_use(
    p: &Problem,
    rows: &[usize],
    earliest: &[usize],
    members: impl Iterator<Item = usize>,
    suf: &mut [f64],
) {
    let w = p.t() + 1;
    suf.fill(0.0);
    for u in members {
        for (k, &r) in rows.iter().enumerate() {
            suf[k * w + earliest[u]] += p.rows[r].q[u];
        }
    }
    for k in 0..rows.len() {
        for tau in (0..w - 1).rev() {
            suf[k * w + tau] += suf[k * w + tau + 1];
        }
    }
}

/// `p` with `earliest` raised by capacity probing and, with `diamonds`, by the diamonds that
/// fit in no window, and with the Diamond cuts in `cuts`. Work grows with units x cone, and
/// with units x cone^2 and a units x units bit table for the diamonds, so the diamonds are
/// for bench or panel models.
pub fn tighten(
    mut p: Problem,
    probing: bool,
    diamonds: bool,
    max_memory_bytes: Option<u64>,
) -> Result<Problem> {
    let (n, tt) = (p.n(), p.t());
    let w = tt + 1;
    // A row with a negative coefficient bounds no cone: a unit outside it can make room.
    let rows: Vec<usize> = (0..p.rows.len())
        .filter(|&r| {
            p.rows[r].upper.iter().any(|u| u.is_finite()) && p.rows[r].q.iter().all(|&q| q >= 0.0)
        })
        .collect();
    if rows.is_empty() || !(probing || diamonds) {
        return Ok(p);
    }
    // The room of a period: its limit with twice the slack `Problem::row_violation` allows.
    let room: Vec<f64> = rows
        .iter()
        .flat_map(|&r| {
            p.rows[r]
                .upper
                .iter()
                .map(|&u| u + 2.0 * CAP_TOL * u.max(1.0))
        })
        .collect();
    let least_room: Vec<f64> = (0..rows.len())
        .map(|k| {
            room[k * tt..(k + 1) * tt]
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min)
        })
        .collect();
    let words = n.div_ceil(64);
    if diamonds {
        ensure_budget((n * words * 8) as u64, max_memory_bytes, "the Diamond cuts")?;
    }
    // anc[u] holds u and every unit it needs.
    let mut anc = vec![0u64; if diamonds { n * words } else { 0 }];
    let mut earliest = std::mem::take(&mut p.earliest);
    let mut cuts = Vec::new();
    let mut stamp = vec![u32::MAX; n];
    let (mut cone, mut stack) = (Vec::new(), Vec::new());
    let mut suf = vec![0.0; rows.len() * w];
    let mut run = vec![0.0; rows.len()];
    let mut total = vec![0.0; rows.len()];
    for &b in &p.order {
        let b = b as usize;
        for &j in p.graph.predecessors(b as u32) {
            let j = j as usize;
            earliest[b] = earliest[b].max(earliest[j]);
            for k in 0..if diamonds { words } else { 0 } {
                anc[b * words + k] |= anc[j * words + k];
            }
        }
        if diamonds {
            anc[b * words + b / 64] |= 1 << (b % 64);
        }
        if earliest[b] >= tt {
            continue;
        }
        cone.clear();
        stack.push(b);
        stamp[b] = b as u32;
        while let Some(u) = stack.pop() {
            cone.push(u);
            for &j in p.graph.predecessors(u as u32) {
                if stamp[j as usize] != b as u32 {
                    stamp[j as usize] = b as u32;
                    stack.push(j as usize);
                }
            }
        }
        cone.sort_unstable();
        if probing {
            suffix_use(&p, &rows, &earliest, cone.iter().copied(), &mut suf);
            let mut e = earliest[b];
            while e < tt {
                run.fill(0.0);
                let mut fits = true;
                for tau in (0..=e).rev() {
                    for k in 0..rows.len() {
                        run[k] += room[k * tt + tau];
                        fits &= !exceeds(suf[k * w + tau], run[k]);
                    }
                }
                if fits {
                    break;
                }
                e += 1;
            }
            earliest[b] = e;
        }
        if !diamonds || earliest[b] >= tt {
            continue;
        }
        let first_cut = cuts.len();
        let mut opens = earliest[b];
        for &a in cone.iter().filter(|&&a| a != b) {
            let inside = |u: usize| anc[u * words + a / 64] >> (a % 64) & 1 == 1;
            total.fill(0.0);
            for &u in cone.iter().filter(|&&u| inside(u)) {
                for (k, &r) in rows.iter().enumerate() {
                    total[k] += p.rows[r].q[u];
                }
            }
            // A diamond that fits in every single period cuts nothing.
            if (0..rows.len()).all(|k| !exceeds(total[k], least_room[k])) {
                continue;
            }
            suffix_use(
                &p,
                &rows,
                &earliest,
                cone.iter().copied().filter(|&u| inside(u)),
                &mut suf,
            );
            for t in earliest[b]..tt {
                // The latest period `s` of `a` from which the diamond fits by `t`: all of it
                // in `s..=t`, and the units that open at `tau > s` or later in `tau..=t`.
                run.fill(0.0);
                let mut latest = None;
                for s in (earliest[a]..=t).rev() {
                    for k in 0..rows.len() {
                        run[k] += room[k * tt + s];
                    }
                    if (0..rows.len()).all(|k| !exceeds(suf[k * w], run[k])) {
                        latest = Some(s);
                        break;
                    }
                    if (0..rows.len()).any(|k| exceeds(suf[k * w + s], run[k])) {
                        break;
                    }
                }
                match latest {
                    Some(s) if s < t => cuts.push(TimeCut {
                        unit: b as u32,
                        period: t as u32,
                        needs: a as u32,
                        by: s as u32,
                    }),
                    Some(_) => {}
                    None => opens = opens.max(t + 1),
                }
            }
        }
        earliest[b] = opens;
        let mut kept = first_cut;
        for c in first_cut..cuts.len() {
            if cuts[c].period as usize >= opens {
                cuts[kept] = cuts[c];
                kept += 1;
            }
        }
        cuts.truncate(kept);
    }
    p.earliest = earliest;
    p.cuts = cuts;
    Ok(p)
}
