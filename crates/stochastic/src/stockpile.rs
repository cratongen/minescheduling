//! Grade-binned stockpiles as second-stage recourse.
//!
//! The bin edges of a stockpile are global: given, or chosen once from every eligible
//! (unit, realization) grade weighted by probability times tonnes. In realization `s`, a mined
//! unit belongs to bin `j` of the first stockpile listed whose grade window and edges hold its
//! binning grade, when its domain allows every reclaim destination of that stockpile. With the
//! first stage fixed, a small LP per realization then decides
//!
//! ```text
//! theta[k,j,t] in [0, 1]   share of the members of bin (k, j) mined in t sent to the stockpile
//! r[k,j,d,t] >= 0          tonnes reclaimed from bin (k, j) to processing destination d
//! c[k,j,t] = c[k,j,t-1] + theta[k,j,t] E[k,j,t] - sum_d r[k,j,d,t] >= 0,   sum_j c[k,j,t] <= cap_k
//! ```
//!
//! maximizing that realization's discounted cash flow net of the target penalties. Diverted
//! tonnes pay the mining cost of the first reclaim destination, closing inventory pays the
//! holding cost, and reclaimed tonnes pay the reclaim and processing costs. Reclaimed material
//! enters the value and the target rows at a conservative edge of its bin: the lowest member
//! grade where a higher grade pays or on a shortfall side, the highest on a surplus side. Perfect
//! mixing keeps the true reclaimed grade between the two, so the true value of the plan is at
//! least its binned value and exceeds it by at most `delta`.
//!
//! ## Recourse LP optimality scope under `PeriodCvar`
//!
//! Each realization's recourse LP maximizes `sum_t CF_{t,s}` independently of the other
//! realizations, so `v_bin[s] >= sum_t CF_{t,s}^{no-stockpile}` holds scenario by scenario and
//! the stockpile BZ relaxation remains a valid upper bound (`objective <= lp_upper_bound`).
//! When `PeriodCvar` has weight `lambda > 0`, maximizing unweighted `sum_t CF_{t,s}` per
//! realization can move cash out of a lower-tail period `t1` into a non-tail period `t2`,
//! raising `v_bin[s]` while lowering the scenario-coupled objective
//! `(1 - lambda) E[sum_t CF_t] + lambda sum_t CVaR_alpha(CF_t)` relative to zero stockpile use.
//! Period CVaR is therefore measured on the per-realization cash-flow-optimal recourse plan
//! rather than jointly coupling scenarios inside the stockpile LP.

use mineplanning_solver::{LpModel, LpSettings, LpStatus, Sense, SimplexSolver};
use minescheduling_core::error::invalid;
use minescheduling_core::{DestinationRule, Result, SchedulingError};
use minescheduling_openpit::stockpile::{EdgeMethod, StockpileSpec, bin_of};
use rayon::prelude::*;

use crate::bz::RowIndex;
use crate::eval::Agg;
use crate::model::{ChunkMode, Measure, Model, NONE};
use crate::store::{ChunkedRealizationSource, RealizationChunkView, stream};

/// A validated stockpile.
#[derive(Clone, Debug)]
pub(crate) struct Pile {
    pub name: String,
    /// Index of the binning attribute among the realizations.
    pub q: usize,
    pub floor: f64,
    pub ceiling: f64,
    pub num_bins: usize,
    pub method: EdgeMethod,
    /// Global edges; empty when no eligible grade exists.
    pub edges: Vec<f64>,
    /// True when the edges come from the realizations, not from the specification.
    pub default_edges: bool,
    pub capacity: f64,
    pub holding: f64,
    pub reclaim_cost: f64,
    pub reclaim: Vec<usize>,
    /// Bitmask of `reclaim` destinations when `D <= 64`.
    pub reclaim_mask: u64,
    pub mine_cost: f64,
}

impl Pile {
    pub fn bins(&self) -> usize {
        self.edges.len().saturating_sub(1)
    }

    /// Most bins the pile can have, before default edges are chosen.
    pub fn max_bins(&self) -> usize {
        if self.default_edges {
            self.num_bins
        } else {
            self.bins()
        }
    }
}

/// Checks the specifications against the destinations and the realization attributes.
pub(crate) fn compile(
    specs: &[StockpileSpec],
    dests: &[DestinationRule],
    dest_attr: &[Option<usize>],
    names: &[String],
) -> Result<Vec<Pile>> {
    let mut out = Vec::with_capacity(specs.len());
    for (k, spec) in specs.iter().enumerate() {
        spec.validate()?;
        let name = &spec.name;
        if specs[..k].iter().any(|o| &o.name == name) || dests.iter().any(|d| &d.name == name) {
            return Err(invalid(format!(
                "stockpile name {name:?} repeats another stockpile or destination name"
            )));
        }
        let q = names
            .iter()
            .position(|a| a == &spec.binning_attribute)
            .ok_or_else(|| {
                SchedulingError::MissingColumn(format!(
                    "stockpile {name:?} bins on attribute {:?}, which is not among the realizations ({names:?})",
                    spec.binning_attribute
                ))
            })?;
        let reclaim = spec.resolve_reclaim(dests)?;
        let mut reclaim_mask = 0u64;
        if dests.len() <= 64 {
            for &d in &reclaim {
                reclaim_mask |= 1u64 << d;
            }
        }
        let floor = spec.default_floor(dests, &reclaim, dest_attr, q);
        out.push(Pile {
            name: name.clone(),
            q,
            floor,
            ceiling: spec.max_grade.unwrap_or(f64::INFINITY),
            num_bins: spec.num_bins,
            method: spec.edge_method,
            edges: spec.bin_edges.clone().unwrap_or_default(),
            default_edges: spec.bin_edges.is_none(),
            capacity: spec.max_capacity_tonnes.unwrap_or(f64::INFINITY),
            holding: spec.holding_cost_per_t,
            reclaim_cost: spec.reclaim_cost_per_t,
            mine_cost: dests[reclaim[0]].mining_cost_per_t,
            reclaim,
            reclaim_mask,
        });
    }
    Ok(out)
}

/// Value per tonne of metal grade at a processing destination.
#[inline(always)]
fn payable(d: &DestinationRule) -> f64 {
    d.recovery * d.net_price
}

/// Offsets of a compact bin record: tonnes, value, row `a`, grade-row `b`, tonnes and metal by
/// destination, and attribute mass, summed over the members mined in one period.
#[derive(Clone, Copy)]
struct Rec {
    nr: usize,
    ng: usize,
    nd: usize,
    nq: usize,
}

impl Rec {
    const E: usize = 0;
    const V: usize = 1;
    #[inline(always)]
    fn a(&self, r: usize) -> usize {
        2 + r
    }
    #[inline(always)]
    fn b_grade(&self, g: usize) -> usize {
        2 + self.nr + g
    }
    #[inline(always)]
    fn dt(&self, d: usize) -> usize {
        2 + self.nr + self.ng + d
    }
    #[inline(always)]
    fn dm(&self, d: usize) -> usize {
        2 + self.nr + self.ng + self.nd + d
    }
    #[inline(always)]
    fn mass(&self, q: usize) -> usize {
        2 + self.nr + self.ng + 2 * self.nd + q
    }
    #[inline(always)]
    fn width(&self) -> usize {
        2 + self.nr + self.ng + 2 * self.nd + self.nq
    }
}

/// Sums over the mined members of every bin, per period and realization, and the attribute
/// range of those members per realization, stored **scenario-major** so each scenario `sc`
/// owns a contiguous slice for lock-free parallel accumulation and cache-local LP solves.
pub(crate) struct BinSums {
    rec: Rec,
    nkj: usize,
    jj: usize,
    tt: usize,
    s: usize,
    /// Record of realization `sc`, bin `(k, j)`, period `t` at `((sc * nkj + kj) * T + t) * W`.
    sums: Vec<f64>,
    /// At `(sc * nkj + kj) * Q + q`.
    lo: Vec<f64>,
    hi: Vec<f64>,
}

/// Mutable view of one scenario's slice inside [`BinSums`].
pub(crate) struct ScenarioBinSumsMut<'a> {
    rec: Rec,
    jj: usize,
    tt: usize,
    sums: &'a mut [f64],
    lo: &'a mut [f64],
    hi: &'a mut [f64],
}

impl ScenarioBinSumsMut<'_> {
    /// Adds local unit `u`, mined in period `t`, to bin `(k, j)` in realization `sc`.
    #[inline]
    pub fn add(
        &mut self,
        m: &Model,
        view: &RealizationChunkView<'_>,
        u: usize,
        (k, j, t, sc): (usize, usize, usize, usize),
        unit: &[f64],
        d: usize,
    ) {
        let lay = m.layout();
        let idx = u * m.s + sc;
        let ton = unit[lay.ton() + sc];
        let kj = k * self.jj + j;
        let w = self.rec.width();
        let o = (kj * self.tt + t) * w;
        let rec = &self.rec;
        let x = &mut self.sums[o..o + w];
        x[Rec::E] += ton;
        x[Rec::V] += unit[lay.v() + sc];
        for (r, meas) in m.measure.iter().enumerate() {
            // Diverted tonnes are still mined, so they stay in a row over every mined unit.
            if !matches!(meas, Measure::Tonnes | Measure::Attr(_, None)) {
                x[rec.a(r)] += unit[lay.a(r) + sc];
                let gs = m.grade_slot[r];
                if gs != NONE {
                    x[rec.b_grade(gs)] += unit[lay.b_grade(gs) + sc];
                }
            }
        }
        x[rec.dt(d)] += ton;
        x[rec.dm(d)] += unit[lay.met() + sc];
        let ob = kj * rec.nq;
        for q in 0..rec.nq {
            let g = view.attributes[q][idx];
            x[rec.mass(q)] += ton * g;
            self.lo[ob + q] = self.lo[ob + q].min(g);
            self.hi[ob + q] = self.hi[ob + q].max(g);
        }
    }
}

impl BinSums {
    pub fn new(m: &Model) -> Self {
        let rec = Rec {
            nr: m.nr,
            ng: m.ng,
            nd: m.dests.len(),
            nq: m.nq,
        };
        let nkj = m.piles.len() * m.jmax;
        Self {
            sums: vec![0.0; m.s * nkj * m.tt * rec.width()],
            lo: vec![f64::INFINITY; m.s * nkj * m.nq],
            hi: vec![f64::NEG_INFINITY; m.s * nkj * m.nq],
            nkj,
            jj: m.jmax,
            tt: m.tt,
            s: m.s,
            rec,
        }
    }

    #[inline(always)]
    fn at(&self, kj: usize, t: usize, sc: usize) -> &[f64] {
        let w = self.rec.width();
        let o = ((sc * self.nkj + kj) * self.tt + t) * w;
        &self.sums[o..o + w]
    }

    #[inline(always)]
    fn range(&self, kj: usize, sc: usize) -> (&[f64], &[f64]) {
        let nq = self.rec.nq;
        let o = (sc * self.nkj + kj) * nq;
        (&self.lo[o..o + nq], &self.hi[o..o + nq])
    }

    /// Splits `BinSums` into `S` disjoint per-scenario mutable handles for parallel filling.
    pub fn scenario_handles(&mut self) -> Vec<ScenarioBinSumsMut<'_>> {
        let w_sc = self.nkj * self.tt * self.rec.width();
        let q_sc = self.nkj * self.rec.nq;
        let rec = self.rec;
        let (jj, tt) = (self.jj, self.tt);
        if w_sc == 0 || q_sc == 0 {
            return (0..self.s)
                .map(|_| ScenarioBinSumsMut {
                    rec,
                    jj,
                    tt,
                    sums: &mut [],
                    lo: &mut [],
                    hi: &mut [],
                })
                .collect();
        }
        self.sums
            .chunks_exact_mut(w_sc)
            .zip(self.lo.chunks_exact_mut(q_sc))
            .zip(self.hi.chunks_exact_mut(q_sc))
            .map(|((sums, lo), hi)| ScenarioBinSumsMut {
                rec,
                jj,
                tt,
                sums,
                lo,
                hi,
            })
            .collect()
    }
}

impl Model {
    /// Whether local unit `u` may enter pile `k` in realization `sc`: positive tonnes, a binning
    /// grade inside the pile's window, and a domain that allows every reclaim destination.
    #[inline]
    pub(crate) fn eligible(
        &self,
        k: usize,
        view: &RealizationChunkView<'_>,
        u: usize,
        sc: usize,
    ) -> bool {
        let idx = u * self.s + sc;
        let p = &self.piles[k];
        let g = view.attributes[p.q][idx];
        if !(view.tonnes(u, sc) > 0.0 && g >= p.floor && g <= p.ceiling) {
            return false;
        }
        if self.domain_lut.is_empty() {
            return true;
        }
        let Some(domains) = view.domains else {
            return true;
        };
        self.domain_lut
            .allows_all(domains[idx], self.dests.len(), p.reclaim_mask, &p.reclaim)
    }

    /// Bin `(k, j)` of local unit `u` in realization `sc`: the first eligible pile whose edges hold
    /// its binning grade.
    #[inline]
    pub(crate) fn bin(
        &self,
        view: &RealizationChunkView<'_>,
        u: usize,
        sc: usize,
    ) -> Option<(usize, usize)> {
        for (k, p) in self.piles.iter().enumerate() {
            if p.edges.len() < 2 || !self.eligible(k, view, u, sc) {
                continue;
            }
            if let Some(j) = bin_of(&p.edges, view.attributes[p.q][u * self.s + sc]) {
                return Some((k, j));
            }
        }
        None
    }

    /// `(a, b)` coefficients of one reclaimed tonne to destination `d` in target row `r`, at
    /// the attribute grades `g`.
    #[inline]
    fn reclaim_terms(&self, r: usize, d: usize, g: &[f64]) -> (f64, f64) {
        match self.measure[r] {
            Measure::Tonnes | Measure::Attr(_, None) => (0.0, 0.0),
            Measure::Dest(d0) => (if d == d0 { 1.0 } else { 0.0 }, 0.0),
            Measure::Attr(q, Some(d0)) => (if d == d0 { g[q] } else { 0.0 }, 0.0),
            Measure::Metal(q) => (g[q], 0.0),
            Measure::Grade(d0, q) => {
                if d == d0 {
                    (g[q], 1.0)
                } else {
                    (0.0, 0.0)
                }
            }
        }
    }

    /// Metal attribute index of processing destination `d`.
    #[inline(always)]
    fn dest_grade_attr(&self, d: usize) -> usize {
        self.dest_attr[d].expect("processing destinations have a metal attribute")
    }

    /// Iterates `(pile_idx, pile, flat_bin_idx)` over every active bin of every stockpile.
    fn pile_bins(&self) -> impl Iterator<Item = (usize, &Pile, usize)> {
        let jj = self.jmax;
        self.piles
            .iter()
            .enumerate()
            .flat_map(move |(k, p)| (0..p.bins()).map(move |j| (k, p, k * jj + j)))
    }

    /// Value of one reclaimed tonne to destination `d` from pile `k` at metal grade `g`; mining was
    /// paid when the tonne entered the pile.
    #[inline(always)]
    fn reclaim_value(&self, k: usize, d: usize, g: f64) -> f64 {
        let dest = &self.dests[d];
        payable(dest) * g - dest.processing_cost_per_t - self.piles[k].reclaim_cost
    }

    /// The conservative metal grade of destination `d`'s attribute `q`.
    #[inline(always)]
    fn value_edge(&self, d: usize, q: usize, lo: &[f64], hi: &[f64]) -> f64 {
        if payable(&self.dests[d]) >= 0.0 {
            lo[q]
        } else {
            hi[q]
        }
    }
}

/// The stockpile columns of the LP relaxation, per bin `kj = k J + j` and realization `s`, from
/// every member of the bin whether mined or not. A share of the members mined in a period is
/// diverted, so per diverted tonne its value and row terms lie between the extremes of the
/// members per tonne; the relaxation takes the favourable extreme, and reclaim enters at the
/// optimistic edges of the members' grades. Every plan of `plan_scenario` is then feasible in
/// the relaxation at no lower cash flow, which makes its optimum an upper bound.
pub(crate) struct Relaxation {
    /// Member tonnes at `kj S + s`.
    pub tonnes: Vec<f64>,
    /// Lowest and highest undiscounted direct value per member tonne.
    pub v_lo: Vec<f64>,
    pub v_hi: Vec<f64>,
    /// Attribute range of the members at `(kj S + s) Q + q`.
    pub lo: Vec<f64>,
    pub hi: Vec<f64>,
    /// Per member tonne, the largest `a - gu b` and the smallest `a - gl b` of row `r` in
    /// period `t`, at `((kj S + s) R + r) T + t`; 0 for rows that keep diverted tonnes.
    pub up: Vec<f64>,
    pub dn: Vec<f64>,
}

/// One streamed pass over the realizations for the relaxation data of every bin,
/// parallelized across scenarios with non-grade `T`-loops hoisted out.
pub(crate) fn relaxation(
    m: &Model,
    src: &dyn ChunkedRealizationSource,
    chunk_units: usize,
) -> Result<Relaxation> {
    let (s, nq, nr, ng, tt) = (m.s, m.nq, m.nr, m.ng, m.tt);
    let nkj = m.piles.len() * m.jmax;
    let (inf, ninf) = (f64::INFINITY, f64::NEG_INFINITY);
    // Scenario-major accumulators for lock-free per-scenario parallel accumulation.
    let mut tonnes_s = vec![0.0; s * nkj];
    let mut v_lo_s = vec![inf; s * nkj];
    let mut v_hi_s = vec![ninf; s * nkj];
    let mut lo_s = vec![inf; s * nkj * nq];
    let mut hi_s = vec![ninf; s * nkj * nq];
    // Non-grade rows have gu = gl = 0 for all t, so track one (max, min) per (sc, kj, r).
    let mut up_ng_s = vec![ninf; s * nkj * nr];
    let mut dn_ng_s = vec![inf; s * nkj * nr];
    // Grade rows depend on (gu[r*T+t], gl[r*T+t]).
    let mut up_gr_s = vec![ninf; s * nkj * ng * tt];
    let mut dn_gr_s = vec![inf; s * nkj * ng * tt];

    let lay = m.layout();
    let k_stride = lay.k();
    let (mut coef, mut dest) = (Vec::new(), Vec::new());
    stream(src, chunk_units, &mut |view| {
        m.chunk_mode(&view, ChunkMode::Schedule, &mut coef, &mut dest);
        let n_u = view.num_units;
        if nkj == 0 {
            return Ok(());
        }
        let sc_ton = tonnes_s.par_chunks_exact_mut(nkj);
        let sc_vlo = v_lo_s.par_chunks_exact_mut(nkj);
        let sc_vhi = v_hi_s.par_chunks_exact_mut(nkj);
        let sc_lo = lo_s.par_chunks_exact_mut(nkj * nq);
        let sc_hi = hi_s.par_chunks_exact_mut(nkj * nq);
        let sc_up_ng = up_ng_s.par_chunks_exact_mut((nkj * nr).max(1));
        let sc_dn_ng = dn_ng_s.par_chunks_exact_mut((nkj * nr).max(1));
        let sc_up_gr = up_gr_s.par_chunks_exact_mut((nkj * ng * tt).max(1));
        let sc_dn_gr = dn_gr_s.par_chunks_exact_mut((nkj * ng * tt).max(1));

        let coef_ref = coef.as_slice();
        if nr == 0 {
            sc_ton
                .zip(sc_vlo)
                .zip(sc_vhi)
                .zip(sc_lo)
                .zip(sc_hi)
                .enumerate()
                .for_each(|(sc, ((((t_sc, vlo_sc), vhi_sc), lo_sc), hi_sc))| {
                    for u in 0..n_u {
                        let Some((pk, j)) = m.bin(&view, u, sc) else {
                            continue;
                        };
                        let rec = &coef_ref[u * k_stride..(u + 1) * k_stride];
                        let kj = pk * m.jmax + j;
                        let ton = rec[lay.ton() + sc];
                        t_sc[kj] += ton;
                        let v = rec[lay.v() + sc] / ton;
                        vlo_sc[kj] = vlo_sc[kj].min(v);
                        vhi_sc[kj] = vhi_sc[kj].max(v);
                        for q in 0..nq {
                            let g = view.attributes[q][u * s + sc];
                            lo_sc[kj * nq + q] = lo_sc[kj * nq + q].min(g);
                            hi_sc[kj * nq + q] = hi_sc[kj * nq + q].max(g);
                        }
                    }
                });
        } else if ng == 0 {
            sc_ton
                .zip(sc_vlo)
                .zip(sc_vhi)
                .zip(sc_lo)
                .zip(sc_hi)
                .zip(sc_up_ng)
                .zip(sc_dn_ng)
                .enumerate()
                .for_each(
                    |(sc, ((((((t_sc, vlo_sc), vhi_sc), lo_sc), hi_sc), up_ng), dn_ng))| {
                        for u in 0..n_u {
                            let Some((pk, j)) = m.bin(&view, u, sc) else {
                                continue;
                            };
                            let rec = &coef_ref[u * k_stride..(u + 1) * k_stride];
                            let kj = pk * m.jmax + j;
                            let ton = rec[lay.ton() + sc];
                            t_sc[kj] += ton;
                            let v = rec[lay.v() + sc] / ton;
                            vlo_sc[kj] = vlo_sc[kj].min(v);
                            vhi_sc[kj] = vhi_sc[kj].max(v);
                            for q in 0..nq {
                                let g = view.attributes[q][u * s + sc];
                                lo_sc[kj * nq + q] = lo_sc[kj * nq + q].min(g);
                                hi_sc[kj * nq + q] = hi_sc[kj * nq + q].max(g);
                            }
                            for (r, meas) in m.measure.iter().enumerate() {
                                let a = if matches!(meas, Measure::Tonnes | Measure::Attr(_, None))
                                {
                                    0.0
                                } else {
                                    rec[lay.a(r) + sc] / ton
                                };
                                let o = kj * nr + r;
                                up_ng[o] = up_ng[o].max(a);
                                dn_ng[o] = dn_ng[o].min(a);
                            }
                        }
                    },
                );
        } else {
            sc_ton
                .zip(sc_vlo)
                .zip(sc_vhi)
                .zip(sc_lo)
                .zip(sc_hi)
                .zip(sc_up_ng)
                .zip(sc_dn_ng)
                .zip(sc_up_gr)
                .zip(sc_dn_gr)
                .enumerate()
                .for_each(
                    |(
                        sc,
                        (
                            (((((((t_sc, vlo_sc), vhi_sc), lo_sc), hi_sc), up_ng), dn_ng), up_gr),
                            dn_gr,
                        ),
                    )| {
                        for u in 0..n_u {
                            let Some((pk, j)) = m.bin(&view, u, sc) else {
                                continue;
                            };
                            let rec = &coef_ref[u * k_stride..(u + 1) * k_stride];
                            let kj = pk * m.jmax + j;
                            let ton = rec[lay.ton() + sc];
                            t_sc[kj] += ton;
                            let v = rec[lay.v() + sc] / ton;
                            vlo_sc[kj] = vlo_sc[kj].min(v);
                            vhi_sc[kj] = vhi_sc[kj].max(v);
                            for q in 0..nq {
                                let g = view.attributes[q][u * s + sc];
                                lo_sc[kj * nq + q] = lo_sc[kj * nq + q].min(g);
                                hi_sc[kj * nq + q] = hi_sc[kj * nq + q].max(g);
                            }
                            for (r, meas) in m.measure.iter().enumerate() {
                                let gs = m.grade_slot[r];
                                if gs == NONE {
                                    let a =
                                        if matches!(meas, Measure::Tonnes | Measure::Attr(_, None))
                                        {
                                            0.0
                                        } else {
                                            rec[lay.a(r) + sc] / ton
                                        };
                                    let o = kj * nr + r;
                                    up_ng[o] = up_ng[o].max(a);
                                    dn_ng[o] = dn_ng[o].min(a);
                                } else {
                                    let a = rec[lay.a(r) + sc] / ton;
                                    let bb = rec[lay.b_grade(gs) + sc] / ton;
                                    let base = (kj * ng + gs) * tt;
                                    for t in 0..tt {
                                        let q_rt = r * tt + t;
                                        up_gr[base + t] = up_gr[base + t].max(a - m.gu[q_rt] * bb);
                                        dn_gr[base + t] = dn_gr[base + t].min(a - m.gl[q_rt] * bb);
                                    }
                                }
                            }
                        }
                    },
                );
        }
        Ok(())
    })?;

    let nks = nkj * s;
    let mut x = Relaxation {
        tonnes: vec![0.0; nks],
        v_lo: vec![inf; nks],
        v_hi: vec![ninf; nks],
        lo: vec![inf; nks * nq],
        hi: vec![ninf; nks * nq],
        up: vec![ninf; nks * nr * tt],
        dn: vec![inf; nks * nr * tt],
    };
    for kj in 0..nkj {
        for sc in 0..s {
            let b = kj * s + sc;
            let src_idx = sc * nkj + kj;
            x.tonnes[b] = tonnes_s[src_idx];
            x.v_lo[b] = v_lo_s[src_idx];
            x.v_hi[b] = v_hi_s[src_idx];
            for q in 0..nq {
                x.lo[b * nq + q] = lo_s[src_idx * nq + q];
                x.hi[b * nq + q] = hi_s[src_idx * nq + q];
            }
            for r in 0..nr {
                let gs = m.grade_slot[r];
                let dst_base = (b * nr + r) * tt;
                if gs == NONE {
                    let u_val = up_ng_s[src_idx * nr + r];
                    let d_val = dn_ng_s[src_idx * nr + r];
                    x.up[dst_base..dst_base + tt].fill(u_val);
                    x.dn[dst_base..dst_base + tt].fill(d_val);
                } else {
                    let src_base = (src_idx * ng + gs) * tt;
                    x.up[dst_base..dst_base + tt]
                        .copy_from_slice(&up_gr_s[src_base..src_base + tt]);
                    x.dn[dst_base..dst_base + tt]
                        .copy_from_slice(&dn_gr_s[src_base..src_base + tt]);
                }
            }
        }
    }
    Ok(x)
}

/// Rows of the stockpile part of the relaxation, indexed `(kj T + t) S + s` (`NONE` where the bin
/// has no member in `s`): the link `f - E(x) <= 0` of the diverted tonnes `f` to the bin tonnes
/// `E` mined in `t`, and the inventory balance `c_t - c_{t-1} - f_t + sum_d r_t = 0`. Capacity
/// rows `sum_j c[k,j,t] <= cap_k` are at `(k T + t) S + s`.
pub(crate) struct PileRows {
    pub link: Vec<usize>,
    pub stock: Vec<usize>,
    pub cap: Vec<usize>,
}

/// Flat CSR storage of the stockpile columns of the relaxation: objective, upper bound, and
/// row-coefficient entries without per-column heap allocations.
pub(crate) struct PileCols {
    pub obj: Vec<f64>,
    pub ub: Vec<f64>,
    pub offsets: Vec<usize>,
    pub rows: Vec<usize>,
    pub vals: Vec<f64>,
}

impl PileCols {
    fn with_capacity(ncols: usize, nnz: usize) -> Self {
        let mut offsets = Vec::with_capacity(ncols + 1);
        offsets.push(0);
        Self {
            obj: Vec::with_capacity(ncols),
            ub: Vec::with_capacity(ncols),
            offsets,
            rows: Vec::with_capacity(nnz),
            vals: Vec::with_capacity(nnz),
        }
    }

    #[inline]
    fn push(&mut self, obj: f64, ub: f64, entries: &[(usize, f64)]) {
        self.obj.push(obj);
        self.ub.push(ub);
        for &(r, v) in entries {
            self.rows.push(r);
            self.vals.push(v);
        }
        self.offsets.push(self.rows.len());
    }
}

/// Adds the stockpile rows. `link` holds the entries of the first-stage columns in each link
/// row when those columns already exist; otherwise they come later.
pub(crate) fn pile_rows(
    m: &Model,
    rel: &Relaxation,
    lp: &mut LpModel,
    link: Option<&[Vec<(usize, f64)>]>,
) -> Result<PileRows> {
    let (tt, s, jj) = (m.tt, m.s, m.jmax);
    let nkj = m.piles.len() * jj;
    let mut out = PileRows {
        link: vec![NONE; nkj * tt * s],
        stock: vec![NONE; nkj * tt * s],
        cap: vec![NONE; m.piles.len() * tt * s],
    };
    for kj in 0..nkj {
        for sc in 0..s {
            if rel.tonnes[kj * s + sc] == 0.0 {
                continue;
            }
            for t in 0..tt {
                let i = (kj * tt + t) * s + sc;
                out.link[i] = lp.add_row(f64::NEG_INFINITY, 0.0, link.map_or(&[], |l| &l[i]))?;
                out.stock[i] = lp.add_row(0.0, 0.0, &[])?;
            }
        }
    }
    for (k, p) in m.piles.iter().enumerate() {
        if !p.capacity.is_finite() {
            continue;
        }
        for sc in 0..s {
            if (0..p.bins()).all(|j| rel.tonnes[(k * jj + j) * s + sc] == 0.0) {
                continue;
            }
            for t in 0..tt {
                out.cap[(k * tt + t) * s + sc] = lp.add_row(f64::NEG_INFINITY, p.capacity, &[])?;
            }
        }
    }
    Ok(out)
}

/// Entries of a first-stage column of period `tk` whose members of bin `kj` weigh `e[kj S + s]`
/// tonnes: the column enters `x` of `tk` with +1 and of `tk + 1` with -1.
pub(crate) fn link_entries(
    m: &Model,
    rows: &PileRows,
    tk: usize,
    e: &[f64],
    out: &mut Vec<(usize, f64)>,
) {
    let (tt, s) = (m.tt, m.s);
    for (b, &w) in e.iter().enumerate() {
        if w == 0.0 {
            continue;
        }
        let (kj, sc) = (b / s, b % s);
        out.push((rows.link[(kj * tt + tk) * s + sc], -w));
        if tk + 1 < tt {
            out.push((rows.link[(kj * tt + tk + 1) * s + sc], w));
        }
    }
}

/// Adds the diverted tonnes `f`, reclaim `r`, and closing inventory `c` of every bin, period,
/// and realization, each boxed by the bin's member tonnes, with their entries in the target
/// (`up`, `lo`) and CVaR (`cv`) rows of their period and in the stockpile rows.
pub(crate) fn pile_columns(
    m: &Model,
    rel: &Relaxation,
    lp: &mut LpModel,
    rows: &PileRows,
    idx: &RowIndex,
) -> Result<PileCols> {
    let (tt, s, nr, nq) = (m.tt, m.s, m.nr, m.nq);
    let est_cols = m.piles.len() * m.jmax * tt * s * 3;
    let mut cols = PileCols::with_capacity(est_cols, est_cols * (nr + 3));
    let mut e: Vec<(usize, f64)> = Vec::with_capacity(2 * nr + 5);
    for (k, p, kj) in m.pile_bins() {
        for sc in 0..s {
            let b = kj * s + sc;
            let ub = rel.tonnes[b];
            if ub == 0.0 {
                continue;
            }
            let (glo, ghi) = (&rel.lo[b * nq..(b + 1) * nq], &rel.hi[b * nq..(b + 1) * nq]);
            for t in 0..tt {
                let i = (kj * tt + t) * s + sc;
                // Diverted tonnes: the least value and the row terms that help most.
                e.clear();
                e.push((rows.link[i], 1.0));
                e.push((rows.stock[i], -1.0));
                for r in 0..nr {
                    let (q, o) = (r * tt + t, (b * nr + r) * tt + t);
                    if m.has_up[q] {
                        e.push((idx.up[q * s + sc], -rel.up[o]));
                    }
                    if m.has_lo[q] {
                        e.push((idx.lo[q * s + sc], rel.dn[o]));
                    }
                }
                let cash = m.df[t] * (-p.mine_cost - rel.v_lo[b]);
                if m.cvar_rows {
                    e.push((idx.cv[t * s + sc], -cash));
                }
                let obj = (1.0 - m.lambda) * m.probs[sc] * cash;
                lp.add_col_with(obj, 0.0, ub, &e)?;
                cols.push(obj, ub, &e);

                for &d in &p.reclaim {
                    let q = m.dest_grade_attr(d);
                    let g = m.value_edge(d, q, ghi, glo);
                    e.clear();
                    e.push((rows.stock[i], 1.0));
                    for r in 0..nr {
                        let qr = r * tt + t;
                        if m.has_up[qr] {
                            let (ca, cb) = m.reclaim_terms(r, d, glo);
                            e.push((idx.up[qr * s + sc], ca - m.gu[qr] * cb));
                        }
                        if m.has_lo[qr] {
                            let (ca, cb) = m.reclaim_terms(r, d, ghi);
                            e.push((idx.lo[qr * s + sc], -(ca - m.gl[qr] * cb)));
                        }
                    }
                    let cash = m.df[t] * m.reclaim_value(k, d, g);
                    if m.cvar_rows {
                        e.push((idx.cv[t * s + sc], -cash));
                    }
                    let obj = (1.0 - m.lambda) * m.probs[sc] * cash;
                    lp.add_col_with(obj, 0.0, ub, &e)?;
                    cols.push(obj, ub, &e);
                }

                e.clear();
                e.push((rows.stock[i], 1.0));
                if t + 1 < tt {
                    e.push((rows.stock[i + s], -1.0));
                }
                let cap = rows.cap[(k * tt + t) * s + sc];
                if cap != NONE {
                    e.push((cap, 1.0));
                }
                let cash = -m.df[t] * p.holding;
                if m.cvar_rows {
                    e.push((idx.cv[t * s + sc], -cash));
                }
                let obj = (1.0 - m.lambda) * m.probs[sc] * cash;
                lp.add_col_with(obj, 0.0, ub, &e)?;
                cols.push(obj, ub, &e);
            }
        }
    }
    Ok(cols)
}

/// Lagrangian value of the stockpile columns at the row multipliers `y` (non-negative on the
/// link and capacity rows): each column sits at its upper bound when its reduced cost is
/// positive, plus the capacity terms. Valid for any such multipliers.
pub(crate) fn pile_lagrangian(m: &Model, rows: &PileRows, cols: &PileCols, y: &[f64]) -> f64 {
    let mut out = 0.0;
    for j in 0..cols.obj.len() {
        let start = cols.offsets[j];
        let end = cols.offsets[j + 1];
        let mut dot = 0.0;
        for (&r, &a) in cols.rows[start..end].iter().zip(&cols.vals[start..end]) {
            dot += y[r] * a;
        }
        let rc = cols.obj[j] - dot;
        out += rc.max(0.0) * cols.ub[j];
    }
    for (kt, &row) in rows.cap.iter().enumerate() {
        if row != NONE {
            out += y[row] * m.piles[kt / (m.tt * m.s)].capacity;
        }
    }
    out
}

/// Widens the box of `eta_t` by the most the stockpile columns can move one realization's cash
/// flow in period `t`: per member tonne, the diverted value and mining cost, the reclaim value,
/// the holding cost, and the penalties of the row terms of diverted and reclaimed tonnes.
pub(crate) fn widen_eta(m: &Model, rel: &Relaxation, lo: &mut [f64], hi: &mut [f64]) {
    let (tt, s, nr, nq) = (m.tt, m.s, m.nr, m.nq);
    for t in 0..tt {
        let mut most = 0.0f64;
        for sc in 0..s {
            let mut sum = 0.0;
            for (k, p, kj) in m.pile_bins() {
                let b = kj * s + sc;
                if rel.tonnes[b] == 0.0 {
                    continue;
                }
                let (glo, ghi) = (&rel.lo[b * nq..(b + 1) * nq], &rel.hi[b * nq..(b + 1) * nq]);
                let mut value = p.mine_cost + rel.v_lo[b].abs().max(rel.v_hi[b].abs()) + p.holding;
                let mut rows = 0.0;
                for &d in &p.reclaim {
                    let q = m.dest_grade_attr(d);
                    value += m
                        .reclaim_value(k, d, glo[q])
                        .abs()
                        .max(m.reclaim_value(k, d, ghi[q]).abs());
                }
                for r in 0..nr {
                    let (q, o) = (r * tt + t, (b * nr + r) * tt + t);
                    let mut move_ = rel.up[o].abs().max(rel.dn[o].abs());
                    for &d in &p.reclaim {
                        for g in [glo, ghi] {
                            let (ca, cb) = m.reclaim_terms(r, d, g);
                            move_ += (ca - m.gu[q] * cb).abs().max((ca - m.gl[q] * cb).abs());
                        }
                    }
                    rows += (m.c_plus[r] + m.c_minus[r]) * move_;
                }
                sum += rel.tonnes[b] * (m.df[t] * value + m.rf[t] * rows);
            }
            most = most.max(sum);
        }
        lo[t] -= most;
        hi[t] += most;
    }
}

/// Stockpile flows and cash-flow terms of one realization.
pub(crate) struct ScenarioPlan {
    /// At `(k J + j) T + t`.
    pub theta: Vec<f64>,
    pub inflow: Vec<f64>,
    pub closing: Vec<f64>,
    /// At `((k J + j) D + d) T + t`.
    pub reclaim: Vec<f64>,
    /// At `((k J + j) Q + q) T + t`.
    pub inflow_mass: Vec<f64>,
    pub closing_mass: Vec<f64>,
    /// Per period: discounted value and risk-discounted penalty at the conservative edges, and
    /// the cash flow at the true mixed grades.
    pub value_bin: Vec<f64>,
    pub penalty_bin: Vec<f64>,
    pub cash_true: Vec<f64>,
    /// Per period: the bound on true minus binned cash flow.
    pub delta: Vec<f64>,
    /// Change of the tonnes and metal per destination, at `d T + t`.
    pub dest_tonnes: Vec<f64>,
    pub dest_metal: Vec<f64>,
    /// Row quantities at the true mixed grades, and the deviations at the edges, at `r T + t`.
    pub row_a: Vec<f64>,
    pub row_b: Vec<f64>,
    pub surplus: Vec<f64>,
    pub shortfall: Vec<f64>,
}

fn solve_lp(m: &Model, sums: &BinSums, agg: &Agg, sc: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    let (tt, s, nr, ng, nd, jj) = (m.tt, m.s, m.nr, m.ng, m.dests.len(), m.jmax);
    let rec = &sums.rec;
    let nkj = m.piles.len() * jj;
    let inf = f64::INFINITY;
    let mut lp = LpModel::new(Sense::Maximize);
    let mut th: Vec<Option<usize>> = vec![None; nkj * tt];
    let mut rc: Vec<Option<usize>> = vec![None; nkj * nd * tt];
    let mut row: Vec<(usize, f64)> = Vec::with_capacity(nd + 4);
    let mut terms: Vec<(usize, f64)> = Vec::new();
    for (k, p) in m.piles.iter().enumerate() {
        let mut cap: Vec<Vec<(usize, f64)>> = vec![Vec::new(); tt];
        for j in 0..p.bins() {
            let kj = k * jj + j;
            if (0..tt).all(|t| sums.at(kj, t, sc)[Rec::E] == 0.0) {
                continue;
            }
            let (lo, hi) = sums.range(kj, sc);
            let mut prev = None;
            for t in 0..tt {
                let x = sums.at(kj, t, sc);
                let e = x[Rec::E];
                row.clear();
                if e > 0.0 {
                    let c = lp.add_col(m.df[t] * (-e * p.mine_cost - x[Rec::V]), 0.0, 1.0)?;
                    th[kj * tt + t] = Some(c);
                    row.push((c, -e));
                }
                for &d in &p.reclaim {
                    let q = m.dest_grade_attr(d);
                    let g = m.value_edge(d, q, lo, hi);
                    let c = lp.add_col(m.df[t] * m.reclaim_value(k, d, g), 0.0, inf)?;
                    rc[(kj * nd + d) * tt + t] = Some(c);
                    row.push((c, 1.0));
                }
                let c = lp.add_col(-m.df[t] * p.holding, 0.0, inf)?;
                row.push((c, 1.0));
                if let Some(pc) = prev {
                    row.push((pc, -1.0));
                }
                // Closing inventory: c_t - c_{t-1} - theta_t E_t + sum_d r_t = 0.
                lp.add_row(0.0, 0.0, &row)?;
                prev = Some(c);
                cap[t].push((c, 1.0));
            }
        }
        if p.capacity.is_finite() {
            for cap_row in cap.iter().filter(|r| !r.is_empty()) {
                lp.add_row(f64::NEG_INFINITY, p.capacity, cap_row)?;
            }
        }
    }
    for r in 0..nr {
        let gs = m.grade_slot[r];
        for t in 0..tt {
            let key = r * tt + t;
            let a0 = agg.a[(t * nr + r) * s + sc];
            let b0 = if gs != NONE {
                agg.b[(t * ng + gs) * s + sc]
            } else {
                0.0
            };
            for upper in [true, false] {
                let (has, pen, g) = if upper {
                    (m.has_up[key], m.c_plus[r], m.gu[key])
                } else {
                    (m.has_lo[key], m.c_minus[r], m.gl[key])
                };
                if !has || pen <= 0.0 {
                    continue;
                }
                // Terms of the row quantity A - g B in the stockpile columns.
                terms.clear();
                for (_, p, kj) in m.pile_bins() {
                    if let Some(c) = th[kj * tt + t] {
                        let x = sums.at(kj, t, sc);
                        let xb = if gs != NONE { x[rec.b_grade(gs)] } else { 0.0 };
                        let v = -(x[rec.a(r)] - g * xb);
                        if v != 0.0 {
                            terms.push((c, v));
                        }
                    }
                    let (lo, hi) = sums.range(kj, sc);
                    for &d in &p.reclaim {
                        if let Some(c) = rc[(kj * nd + d) * tt + t] {
                            let (ca, cb) = m.reclaim_terms(r, d, if upper { hi } else { lo });
                            let v = ca - g * cb;
                            if v != 0.0 {
                                terms.push((c, v));
                            }
                        }
                    }
                }
                if terms.is_empty() {
                    continue;
                }
                // Surplus: dev >= (A - g B) - U. Shortfall: dev >= L - (A - g B).
                let q0 = a0 - g * b0;
                let (sign, rhs) = if upper {
                    (1.0, q0 - m.uc[key])
                } else {
                    (-1.0, m.lc[key] - q0)
                };
                let dev = lp.add_col(-m.rf[t] * pen, 0.0, inf)?;
                row.clear();
                row.push((dev, 1.0));
                row.extend(terms.iter().map(|&(c, v)| (c, -sign * v)));
                lp.add_row(rhs, inf, &row)?;
            }
        }
    }
    let sol = SimplexSolver::new(LpSettings {
        primal_tol: 1e-9,
        dual_tol: 1e-9,
        ..LpSettings::default()
    })
    .solve(&lp)?;
    if sol.status != LpStatus::Optimal {
        return Err(SchedulingError::SolverError(format!(
            "the stockpile recourse LP of scenario {sc} ended {}",
            sol.status.as_str()
        )));
    }
    let theta = th
        .iter()
        .map(|c| c.map_or(0.0, |c| sol.x[c].clamp(0.0, 1.0)))
        .collect();
    let reclaim = rc
        .iter()
        .map(|c| c.map_or(0.0, |c| sol.x[c].max(0.0)))
        .collect();
    Ok((theta, reclaim))
}

/// Solves the stockpile LP of realization `sc` and evaluates its plan by forward perfect mixing.
pub(crate) fn plan_scenario(
    m: &Model,
    sums: &BinSums,
    agg: &Agg,
    sc: usize,
) -> Result<ScenarioPlan> {
    let (theta, mut reclaim) = solve_lp(m, sums, agg, sc)?;
    let (tt, s, nr, ng, nd, nq, jj) = (m.tt, m.s, m.nr, m.ng, m.dests.len(), m.nq, m.jmax);
    let rec = &sums.rec;
    let nkj = m.piles.len() * jj;
    let mut inflow = vec![0.0; nkj * tt];
    let mut closing = vec![0.0; nkj * tt];
    let mut inflow_mass = vec![0.0; nkj * nq * tt];
    let mut closing_mass = vec![0.0; nkj * nq * tt];
    let mut v_bin = vec![0.0; tt];
    let mut v_true = vec![0.0; tt];
    let mut delta = vec![0.0; tt];
    let mut dest_tonnes = vec![0.0; nd * tt];
    let mut dest_metal = vec![0.0; nd * tt];
    let mut a_up = vec![0.0; nr * tt];
    let mut b = vec![0.0; nr * tt];
    for r in 0..nr {
        let gs = m.grade_slot[r];
        for t in 0..tt {
            a_up[r * tt + t] = agg.a[(t * nr + r) * s + sc];
            if gs != NONE {
                b[r * tt + t] = agg.b[(t * ng + gs) * s + sc];
            }
        }
    }
    let (mut a_lo, mut a_true) = (a_up.clone(), a_up.clone());
    // Edge-priced row quantity of reclaim minus its quantity at the lower edges, the bound on
    // how far the true row quantity moves.
    let mut spread = vec![0.0; nr * tt];
    let mut grade = vec![0.0; nq];
    for (k, p, kj) in m.pile_bins() {
        if (0..tt).all(|t| sums.at(kj, t, sc)[Rec::E] == 0.0) {
            continue;
        }
        let (lo, hi) = sums.range(kj, sc);
        let mut close = 0.0;
        let mut close_mass = vec![0.0; nq];
        for t in 0..tt {
            let x = sums.at(kj, t, sc);
            let th = theta[kj * tt + t];
            let into = th * x[Rec::E];
            let diverted = th * (-x[Rec::E] * p.mine_cost - x[Rec::V]);
            v_bin[t] += diverted;
            v_true[t] += diverted;
            for r in 0..nr {
                let da = th * x[rec.a(r)];
                let gs = m.grade_slot[r];
                let db = if gs != NONE {
                    th * x[rec.b_grade(gs)]
                } else {
                    0.0
                };
                a_up[r * tt + t] -= da;
                a_lo[r * tt + t] -= da;
                a_true[r * tt + t] -= da;
                b[r * tt + t] -= db;
            }
            for d in 0..nd {
                dest_tonnes[d * tt + t] -= th * x[rec.dt(d)];
                dest_metal[d * tt + t] -= th * x[rec.dm(d)];
            }
            let avail = close + into;
            for q in 0..nq {
                let mass = th * x[rec.mass(q)];
                inflow_mass[(kj * nq + q) * tt + t] = mass;
                let total = close_mass[q] + mass;
                grade[q] = if avail > 0.0 { total / avail } else { 0.0 };
            }
            // Solver tolerance can overdraw a bin by a sliver; scale the reclaim back.
            let want: f64 = p
                .reclaim
                .iter()
                .map(|&d| reclaim[(kj * nd + d) * tt + t])
                .sum();
            if want > avail {
                let f = if want > 0.0 { avail / want } else { 0.0 };
                for &d in &p.reclaim {
                    reclaim[(kj * nd + d) * tt + t] *= f;
                }
            }
            let mut out = 0.0;
            for &d in &p.reclaim {
                let r_kd = reclaim[(kj * nd + d) * tt + t];
                if r_kd == 0.0 {
                    continue;
                }
                out += r_kd;
                let q = m.dest_grade_attr(d);
                let pay = payable(&m.dests[d]);
                v_bin[t] += r_kd * m.reclaim_value(k, d, m.value_edge(d, q, lo, hi));
                v_true[t] += r_kd * m.reclaim_value(k, d, grade[q]);
                delta[t] += m.df[t] * r_kd * pay.abs() * (hi[q] - lo[q]);
                dest_tonnes[d * tt + t] += r_kd;
                dest_metal[d * tt + t] += r_kd * grade[q];
                for r in 0..nr {
                    let (cu, cb) = m.reclaim_terms(r, d, hi);
                    let (cl, _) = m.reclaim_terms(r, d, lo);
                    let (ct, _) = m.reclaim_terms(r, d, &grade);
                    a_up[r * tt + t] += r_kd * cu;
                    a_lo[r * tt + t] += r_kd * cl;
                    a_true[r * tt + t] += r_kd * ct;
                    b[r * tt + t] += r_kd * cb;
                    spread[r * tt + t] += r_kd * (cu - cl);
                }
            }
            close = (avail - out).max(0.0);
            inflow[kj * tt + t] = into;
            closing[kj * tt + t] = close;
            for q in 0..nq {
                close_mass[q] = grade[q] * close;
                closing_mass[(kj * nq + q) * tt + t] = close_mass[q];
            }
            v_bin[t] -= p.holding * close;
            v_true[t] -= p.holding * close;
        }
    }
    let mut value_bin = vec![0.0; tt];
    let mut penalty_bin = vec![0.0; tt];
    let mut cash_true = vec![0.0; tt];
    let mut surplus = vec![0.0; nr * tt];
    let mut shortfall = vec![0.0; nr * tt];
    for t in 0..tt {
        let base = agg.v[t * s + sc];
        let (mut pen_bin, mut pen_true) = (0.0, 0.0);
        for r in 0..nr {
            let key = r * tt + t;
            let (up, _) = m.deviation(r, t, a_up[key], b[key]);
            let (_, lo) = m.deviation(r, t, a_lo[key], b[key]);
            let (up_t, lo_t) = m.deviation(r, t, a_true[key], b[key]);
            surplus[key] = up;
            shortfall[key] = lo;
            pen_bin += m.c_plus[r] * up + m.c_minus[r] * lo;
            pen_true += m.c_plus[r] * up_t + m.c_minus[r] * lo_t;
            let sides = if m.has_up[key] { m.c_plus[r] } else { 0.0 }
                + if m.has_lo[key] { m.c_minus[r] } else { 0.0 };
            delta[t] += m.rf[t] * sides * spread[key];
        }
        value_bin[t] = m.df[t] * (base + v_bin[t]);
        penalty_bin[t] = m.rf[t] * pen_bin;
        cash_true[t] = m.df[t] * (base + v_true[t]) - m.rf[t] * pen_true;
    }
    Ok(ScenarioPlan {
        theta,
        inflow,
        closing,
        reclaim,
        inflow_mass,
        closing_mass,
        value_bin,
        penalty_bin,
        cash_true,
        delta,
        dest_tonnes,
        dest_metal,
        row_a: a_true,
        row_b: b,
        surplus,
        shortfall,
    })
}
