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

use rayon::prelude::*;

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
#[inline]
fn exceeds(q: f64, room: f64) -> bool {
    q > room + 1e-9 * room.max(1.0)
}

struct CutScratch {
    cone_stamp: Vec<u32>,
    cone_mark: u32,
    d_stamp: Vec<u32>,
    d_mark: u32,
    cone: Vec<usize>,
    stack: Vec<usize>,
    d_stack: Vec<usize>,
    suf: Vec<f64>,
    run: Vec<f64>,
}

impl CutScratch {
    fn new(n: usize, nr: usize, w: usize) -> Self {
        Self {
            cone_stamp: vec![0u32; n],
            cone_mark: 0,
            d_stamp: vec![0u32; n],
            d_mark: 0,
            cone: Vec::new(),
            stack: Vec::new(),
            d_stack: Vec::new(),
            suf: vec![0.0; nr * w],
            run: vec![0.0; nr],
        }
    }

    #[inline]
    fn next_cone_mark(&mut self) -> u32 {
        if self.cone_mark == u32::MAX {
            self.cone_stamp.fill(0);
            self.cone_mark = 0;
        }
        self.cone_mark += 1;
        self.cone_mark
    }

    #[inline]
    fn next_d_mark(&mut self) -> u32 {
        if self.d_mark == u32::MAX {
            self.d_stamp.fill(0);
            self.d_mark = 0;
        }
        self.d_mark += 1;
        self.d_mark
    }
}

#[allow(clippy::too_many_arguments)]
fn tighten_unit(
    p: &Problem,
    earliest: &[usize],
    q_by_unit: &[f64],
    room: &[f64],
    least_room: &[f64],
    nr: usize,
    tt: usize,
    w: usize,
    probing: bool,
    diamonds: bool,
    pos: usize,
    b: usize,
    sc: &mut CutScratch,
) -> (usize, usize, usize, Vec<TimeCut>) {
    let mut e_b = earliest[b];
    for &j in p.graph.predecessors(b as u32) {
        e_b = e_b.max(earliest[j as usize]);
    }
    if e_b >= tt {
        return (pos, b, e_b, Vec::new());
    }
    let cone_mark = sc.next_cone_mark();
    sc.cone.clear();
    sc.stack.clear();
    sc.stack.push(b);
    sc.cone_stamp[b] = cone_mark;
    while let Some(u) = sc.stack.pop() {
        sc.cone.push(u);
        for &j in p.graph.predecessors(u as u32) {
            let j = j as usize;
            if sc.cone_stamp[j] != cone_mark {
                sc.cone_stamp[j] = cone_mark;
                sc.stack.push(j);
            }
        }
    }
    if diamonds {
        sc.cone.sort_unstable();
    }
    if probing {
        sc.suf.fill(0.0);
        for &u in &sc.cone {
            let eu = if u == b { e_b } else { earliest[u] };
            let q = &q_by_unit[u * nr..(u + 1) * nr];
            for k in 0..nr {
                sc.suf[k * w + eu] += q[k];
            }
        }
        for k in 0..nr {
            let base = k * w;
            for tau in (0..w - 1).rev() {
                sc.suf[base + tau] += sc.suf[base + tau + 1];
            }
        }
        let mut e = e_b;
        while e < tt {
            sc.run.fill(0.0);
            let mut fits = true;
            for tau in (0..=e).rev() {
                for k in 0..nr {
                    sc.run[k] += room[k * tt + tau];
                    if exceeds(sc.suf[k * w + tau], sc.run[k]) {
                        fits = false;
                        break;
                    }
                }
                if !fits {
                    break;
                }
            }
            if fits {
                break;
            }
            e += 1;
        }
        e_b = e;
    }
    if !diamonds || e_b >= tt {
        return (pos, b, e_b, Vec::new());
    }
    let mut unit_cuts = Vec::new();
    let mut opens = e_b;
    let cone_len = sc.cone.len();
    for idx in 0..cone_len {
        let a = sc.cone[idx];
        if a == b {
            continue;
        }
        let d_mark = sc.next_d_mark();
        sc.d_stack.clear();
        sc.d_stack.push(a);
        sc.d_stamp[a] = d_mark;
        sc.suf.fill(0.0);
        while let Some(u) = sc.d_stack.pop() {
            let eu = if u == b { e_b } else { earliest[u] };
            let q = &q_by_unit[u * nr..(u + 1) * nr];
            for k in 0..nr {
                sc.suf[k * w + eu] += q[k];
            }
            for &v in p.graph.successors(u as u32) {
                let v = v as usize;
                if sc.cone_stamp[v] == cone_mark && sc.d_stamp[v] != d_mark {
                    sc.d_stamp[v] = d_mark;
                    sc.d_stack.push(v);
                }
            }
        }
        for k in 0..nr {
            let base = k * w;
            for tau in (0..w - 1).rev() {
                sc.suf[base + tau] += sc.suf[base + tau + 1];
            }
        }
        // A diamond that fits in every single period cuts nothing (`suf[k * w]` is its total).
        if (0..nr).all(|k| !exceeds(sc.suf[k * w], least_room[k])) {
            continue;
        }
        let mut prev_latest: Option<usize> = None;
        let mut s_lo = earliest[a];
        let t_start = opens;
        for t in t_start..tt {
            // The latest period `s` of `a` from which the diamond fits by `t`: all of it
            // in `s..=t`, and the units that open at `tau > s` or later in `tau..=t`.
            sc.run.fill(0.0);
            let mut latest = None;
            for s in (s_lo..=t).rev() {
                for k in 0..nr {
                    sc.run[k] += room[k * tt + s];
                }
                if (0..nr).all(|k| !exceeds(sc.suf[k * w], sc.run[k])) {
                    latest = Some(s);
                    break;
                }
                if (0..nr).any(|k| exceeds(sc.suf[k * w + s], sc.run[k])) {
                    break;
                }
            }
            if latest.is_none() && prev_latest.is_some() {
                latest = prev_latest;
            }
            match latest {
                Some(s) => {
                    prev_latest = Some(s);
                    s_lo = s;
                    if s < t {
                        unit_cuts.push(TimeCut {
                            unit: b as u32,
                            period: t as u32,
                            needs: a as u32,
                            by: s as u32,
                        });
                    }
                }
                None => opens = opens.max(t + 1),
            }
        }
    }
    unit_cuts.retain(|c| c.period as usize >= opens);
    (pos, b, opens, unit_cuts)
}

/// `p` with `earliest` raised by capacity probing and, with `diamonds`, by the diamonds that
/// fit in no window, and with the Diamond cuts in `cuts`. Work grows with units x cone, and
/// with units x cone x diamond size for the diamonds.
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
    if rows.is_empty() || !(probing || diamonds) || n == 0 {
        return Ok(p);
    }
    let nr = rows.len();
    if diamonds {
        let needed = (n * (16 + nr * 8) + nr * w * 8) as u64;
        ensure_budget(needed, max_memory_bytes, "the Diamond cuts")?;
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
    let least_room: Vec<f64> = (0..nr)
        .map(|k| {
            room[k * tt..(k + 1) * tt]
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min)
        })
        .collect();
    let mut q_by_unit = vec![0.0; n * nr];
    for (k, &r) in rows.iter().enumerate() {
        let q_row = &p.rows[r].q;
        for u in 0..n {
            q_by_unit[u * nr + k] = q_row[u];
        }
    }
    let max_depth = p.depth.iter().copied().max().unwrap_or(0) as usize;
    let mut levels: Vec<Vec<(usize, usize)>> = vec![Vec::new(); max_depth + 1];
    for (pos, &b) in p.order.iter().enumerate() {
        let b = b as usize;
        levels[p.depth[b] as usize].push((pos, b));
    }
    let mut earliest = std::mem::take(&mut p.earliest);
    let mut cuts_by_pos: Vec<Vec<TimeCut>> = vec![Vec::new(); p.order.len()];
    let mut seq_scratch = CutScratch::new(n, nr, w);
    let par_thresh = if diamonds { 4 } else { 32 };
    for level in levels {
        if level.len() < par_thresh {
            for (pos, b) in level {
                let (pos, b, new_e, unit_cuts) = tighten_unit(
                    &p,
                    &earliest,
                    &q_by_unit,
                    &room,
                    &least_room,
                    nr,
                    tt,
                    w,
                    probing,
                    diamonds,
                    pos,
                    b,
                    &mut seq_scratch,
                );
                earliest[b] = new_e;
                cuts_by_pos[pos] = unit_cuts;
            }
        } else {
            let results: Vec<(usize, usize, usize, Vec<TimeCut>)> = level
                .par_iter()
                .map_init(
                    || CutScratch::new(n, nr, w),
                    |sc, &(pos, b)| {
                        tighten_unit(
                            &p,
                            &earliest,
                            &q_by_unit,
                            &room,
                            &least_room,
                            nr,
                            tt,
                            w,
                            probing,
                            diamonds,
                            pos,
                            b,
                            sc,
                        )
                    },
                )
                .collect();
            for (pos, b, new_e, unit_cuts) in results {
                earliest[b] = new_e;
                cuts_by_pos[pos] = unit_cuts;
            }
        }
    }
    let total_cuts: usize = cuts_by_pos.iter().map(Vec::len).sum();
    let mut cuts = Vec::with_capacity(total_cuts);
    for mut v in cuts_by_pos {
        cuts.append(&mut v);
    }
    p.earliest = earliest;
    p.cuts = cuts;
    Ok(p)
}
