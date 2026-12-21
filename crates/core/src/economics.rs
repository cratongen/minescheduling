use std::collections::BTreeMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{Result, SchedulingError, check_len, check_nonneg, invalid};
use crate::problem::SideRow;

const BLOCK_CHUNK: usize = 16_384;

/// What a destination does with the material it receives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DestinationKind {
    Mill,
    Leach,
    Waste,
}

impl DestinationKind {
    pub fn parse(kind: &str) -> Result<Self> {
        match kind {
            "mill" => Ok(Self::Mill),
            "leach" => Ok(Self::Leach),
            "waste" => Ok(Self::Waste),
            other => Err(invalid(format!(
                "destination kind {other:?} is not \"mill\", \"leach\", or \"waste\""
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mill => "mill",
            Self::Leach => "leach",
            Self::Waste => "waste",
        }
    }

    pub fn is_processing(self) -> bool {
        !matches!(self, Self::Waste)
    }
}

/// One material sink and its undiscounted value function.
///
/// A mill or leach destination earns
/// `tonnes * (grade * recovery * net_price - processing_cost_per_t - mining_cost_per_t)`.
/// A waste destination earns `-tonnes * (mining_cost_per_t + processing_cost_per_t)`,
/// where the processing cost is the dumping cost.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DestinationRule {
    pub name: String,
    pub kind: DestinationKind,
    pub metal_attribute: Option<String>,
    pub recovery: f64,
    pub net_price: f64,
    pub processing_cost_per_t: f64,
    pub mining_cost_per_t: f64,
}

impl DestinationRule {
    pub fn new(
        name: String,
        kind: DestinationKind,
        metal_attribute: Option<String>,
        recovery: f64,
        net_price: f64,
        processing_cost_per_t: f64,
        mining_cost_per_t: f64,
    ) -> Result<Self> {
        if name.is_empty() {
            return Err(invalid("a destination needs a non-empty name"));
        }
        match (kind.is_processing(), &metal_attribute) {
            (true, None) => {
                return Err(invalid(format!(
                    "{} destination {name:?} needs a metal_attribute",
                    kind.as_str()
                )));
            }
            (false, Some(_)) => {
                return Err(invalid(format!(
                    "waste destination {name:?} takes no metal_attribute"
                )));
            }
            _ => {}
        }
        if !(recovery.is_finite() && (0.0..=1.0).contains(&recovery)) {
            return Err(invalid(format!(
                "recovery of {name:?} must be in [0, 1]; got {recovery}"
            )));
        }
        for (what, v) in [
            ("net_price", net_price),
            ("processing_cost_per_t", processing_cost_per_t),
            ("mining_cost_per_t", mining_cost_per_t),
        ] {
            check_nonneg(v, &format!("{what} of {name:?}"))?;
        }
        Ok(Self {
            name,
            kind,
            metal_attribute,
            recovery,
            net_price,
            processing_cost_per_t,
            mining_cost_per_t,
        })
    }

    /// Undiscounted value of sending `tonnes` at `grade` here.
    pub fn value(&self, tonnes: f64, grade: f64) -> f64 {
        if self.kind.is_processing() {
            tonnes
                * (grade * self.recovery * self.net_price
                    - self.processing_cost_per_t
                    - self.mining_cost_per_t)
        } else {
            -tonnes * (self.mining_cost_per_t + self.processing_cost_per_t)
        }
    }
}

/// Best destination and its value per block.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockEconomics {
    pub value: Vec<f64>,
    pub destination: Vec<u32>,
}

/// Checks the destination list: at least one, unique names.
pub fn check_destinations(dests: &[DestinationRule]) -> Result<()> {
    if dests.is_empty() {
        return Err(invalid("pass at least one destination"));
    }
    for (a, da) in dests.iter().enumerate() {
        if dests[..a].iter().any(|db| db.name == da.name) {
            return Err(invalid(format!(
                "destination name {:?} appears twice",
                da.name
            )));
        }
    }
    Ok(())
}

/// Checks block tonnes and the attribute columns the destinations and capacities read,
/// and zeroes the attributes of zero-tonne (air) blocks.
pub fn check_blocks(
    tonnes: &[f64],
    attributes: &mut BTreeMap<String, Vec<f64>>,
    needed: &[String],
) -> Result<()> {
    let n = tonnes.len();
    let bad_tonne = if n < BLOCK_CHUNK {
        tonnes
            .iter()
            .enumerate()
            .find(|(_, v)| !(v.is_finite() && **v >= 0.0))
            .map(|(i, &v)| (i, v))
    } else {
        tonnes
            .par_chunks(BLOCK_CHUNK)
            .enumerate()
            .filter_map(|(c, chunk)| {
                let base = c * BLOCK_CHUNK;
                chunk
                    .iter()
                    .enumerate()
                    .find(|(_, v)| !(v.is_finite() && **v >= 0.0))
                    .map(|(j, &v)| (base + j, v))
            })
            .min_by_key(|&(i, _)| i)
    };
    if let Some((i, v)) = bad_tonne {
        return Err(invalid(format!(
            "tonnes[{i}] must be finite and >= 0; got {v}"
        )));
    }
    for name in needed {
        if !attributes.contains_key(name) {
            let have: Vec<&String> = attributes.keys().collect();
            return Err(SchedulingError::MissingColumn(format!(
                "attribute {name:?} is not among the attributes passed ({have:?})"
            )));
        }
    }
    for (name, values) in attributes.iter_mut() {
        if values.len() != n {
            check_len(values.len(), n, &format!("attribute {name:?}"))?;
        }
        let bad = if n < BLOCK_CHUNK {
            let mut found = None;
            for (i, g) in values.iter_mut().enumerate() {
                if tonnes[i] == 0.0 {
                    *g = 0.0;
                } else if !(g.is_finite() && *g >= 0.0) {
                    found = Some((i, *g));
                    break;
                }
            }
            found
        } else {
            values
                .par_chunks_mut(BLOCK_CHUNK)
                .zip(tonnes.par_chunks(BLOCK_CHUNK))
                .enumerate()
                .filter_map(|(c, (v_chunk, t_chunk))| {
                    let base = c * BLOCK_CHUNK;
                    let mut first_bad = None;
                    for (j, (g, &t)) in v_chunk.iter_mut().zip(t_chunk).enumerate() {
                        if t == 0.0 {
                            *g = 0.0;
                        } else if !(g.is_finite() && *g >= 0.0) && first_bad.is_none() {
                            first_bad = Some((base + j, *g));
                        }
                    }
                    first_bad
                })
                .min_by_key(|&(i, _)| i)
        };
        if let Some((i, v)) = bad {
            check_nonneg(v, &format!("attribute {name:?} at block {i}"))?;
        }
    }
    Ok(())
}

/// Destinations in tie-break order: waste first, then the list order.
pub fn tie_order(dests: &[DestinationRule]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..dests.len())
        .filter(|&d| !dests[d].kind.is_processing())
        .collect();
    order.extend((0..dests.len()).filter(|&d| dests[d].kind.is_processing()));
    order
}

/// Routes every block to the destination maximizing `value_at(block, dest)`.
/// Ties go to waste first, then to the earlier destination in the list.
pub fn evaluate_with(
    dests: &[DestinationRule],
    tonnes: &[f64],
    value_at: impl Fn(usize, usize) -> f64,
) -> BlockEconomics {
    let order = tie_order(dests);
    let n = tonnes.len();
    let mut value = vec![0.0; n];
    let mut destination = vec![order[0] as u32; n];
    for i in 0..n {
        let mut best = f64::NEG_INFINITY;
        for &d in &order {
            let v = value_at(i, d);
            if v > best {
                best = v;
                destination[i] = d as u32;
            }
        }
        value[i] = if tonnes[i] == 0.0 { 0.0 } else { best };
    }
    BlockEconomics { value, destination }
}

struct EvalDest<'a> {
    id: u32,
    slope: f64,
    neg_cost: f64,
    grades: Option<&'a [f64]>,
}

fn eval_chunk_scalar(
    dests: &[EvalDest<'_>],
    tonnes: &[f64],
    offset: usize,
    out_val: &mut [f64],
    out_dest: &mut [u32],
) {
    let first_id = dests[0].id;
    for (k, &t) in tonnes.iter().enumerate() {
        let idx = offset + k;
        let mut best = f64::NEG_INFINITY;
        let mut best_d = first_id;
        for d in dests {
            let per_t = match d.grades {
                Some(gcol) => gcol[idx].mul_add(d.slope, d.neg_cost),
                None => d.neg_cost,
            };
            let v = t * per_t;
            if v > best {
                best = v;
                best_d = d.id;
            }
        }
        out_val[k] = if t == 0.0 { 0.0 } else { best };
        out_dest[k] = best_d;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn eval_chunk_avx2(
    dests: &[EvalDest<'_>],
    tonnes: &[f64],
    offset: usize,
    out_val: &mut [f64],
    out_dest: &mut [u32],
) {
    use std::arch::x86_64::*;
    let len = tonnes.len();
    let first_id = dests[0].id;
    let zero = _mm256_setzero_pd();
    let neg_inf = _mm256_set1_pd(f64::NEG_INFINITY);
    let first_id_bits = _mm256_castsi256_pd(_mm256_set1_epi64x(first_id as i64));
    let mut i = 0;
    while i + 4 <= len {
        let t = unsafe { _mm256_loadu_pd(tonnes.as_ptr().add(i)) };
        let mut best = neg_inf;
        let mut best_d = first_id_bits;
        for d in dests {
            let per_t = if let Some(gcol) = d.grades {
                let g = unsafe { _mm256_loadu_pd(gcol.as_ptr().add(offset + i)) };
                _mm256_fmadd_pd(g, _mm256_set1_pd(d.slope), _mm256_set1_pd(d.neg_cost))
            } else {
                _mm256_set1_pd(d.neg_cost)
            };
            let v = _mm256_mul_pd(t, per_t);
            let gt = _mm256_cmp_pd::<_CMP_GT_OQ>(v, best);
            best = _mm256_blendv_pd(best, v, gt);
            let d_bits = _mm256_castsi256_pd(_mm256_set1_epi64x(d.id as i64));
            best_d = _mm256_blendv_pd(best_d, d_bits, gt);
        }
        let is_zero = _mm256_cmp_pd::<_CMP_EQ_OQ>(t, zero);
        best = _mm256_blendv_pd(best, zero, is_zero);
        unsafe { _mm256_storeu_pd(out_val.as_mut_ptr().add(i), best) };
        let mut ids = [0i64; 4];
        unsafe { _mm256_storeu_si256(ids.as_mut_ptr().cast(), _mm256_castpd_si256(best_d)) };
        out_dest[i] = ids[0] as u32;
        out_dest[i + 1] = ids[1] as u32;
        out_dest[i + 2] = ids[2] as u32;
        out_dest[i + 3] = ids[3] as u32;
        i += 4;
    }
    if i < len {
        eval_chunk_scalar(
            dests,
            &tonnes[i..],
            offset + i,
            &mut out_val[i..],
            &mut out_dest[i..],
        );
    }
}

/// Routes every block to its best destination. Ties go to waste first, then to the
/// earlier destination in the list.
pub fn evaluate_blocks(
    dests: &[DestinationRule],
    tonnes: &[f64],
    attributes: &BTreeMap<String, Vec<f64>>,
) -> Result<BlockEconomics> {
    check_destinations(dests)?;
    let mut grades: Vec<Option<&[f64]>> = Vec::with_capacity(dests.len());
    for d in dests {
        grades.push(match &d.metal_attribute {
            None => None,
            Some(attr) => Some(attributes.get(attr).map(Vec::as_slice).ok_or_else(|| {
                SchedulingError::MissingColumn(format!(
                    "destination {:?} reads attribute {attr:?}, which was not passed",
                    d.name
                ))
            })?),
        });
    }
    let order = tie_order(dests);
    let eval_dests: Vec<EvalDest<'_>> = order
        .iter()
        .map(|&d| {
            let rule = &dests[d];
            let is_proc = rule.kind.is_processing();
            EvalDest {
                id: d as u32,
                slope: if is_proc {
                    rule.recovery * rule.net_price
                } else {
                    0.0
                },
                neg_cost: -(rule.mining_cost_per_t + rule.processing_cost_per_t),
                grades: if is_proc { grades[d] } else { None },
            }
        })
        .collect();
    let n = tonnes.len();
    let mut value = vec![0.0; n];
    let mut destination = vec![0u32; n];
    if n == 0 {
        return Ok(BlockEconomics { value, destination });
    }
    let grades_cover_n = eval_dests
        .iter()
        .all(|d| d.grades.is_none_or(|g| g.len() >= n));
    #[cfg(target_arch = "x86_64")]
    let use_avx2 =
        grades_cover_n && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = {
        let _ = grades_cover_n;
        false
    };

    let run_chunk = |offset: usize, t_chunk: &[f64], v_chunk: &mut [f64], d_chunk: &mut [u32]| {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: AVX2+FMA detected at runtime and `grades_cover_n` checked `g.len() >= n`.
            unsafe { eval_chunk_avx2(&eval_dests, t_chunk, offset, v_chunk, d_chunk) };
            return;
        }
        let _ = use_avx2;
        eval_chunk_scalar(&eval_dests, t_chunk, offset, v_chunk, d_chunk);
    };

    if n < BLOCK_CHUNK {
        run_chunk(0, tonnes, &mut value, &mut destination);
    } else {
        value
            .par_chunks_mut(BLOCK_CHUNK)
            .zip(destination.par_chunks_mut(BLOCK_CHUNK))
            .zip(tonnes.par_chunks(BLOCK_CHUNK))
            .enumerate()
            .for_each(|(c, ((v_chunk, d_chunk), t_chunk))| {
                run_chunk(c * BLOCK_CHUNK, t_chunk, v_chunk, d_chunk);
            });
    }
    Ok(BlockEconomics { value, destination })
}

/// What a capacity row measures.
#[derive(Clone, Debug, PartialEq)]
pub enum CapacityTarget {
    /// Rock tonnes mined.
    TotalTonnes,
    /// Tonnes sent to the named destination.
    DestinationTonnes(String),
    /// Contained metal (`tonnes * attribute`) sent to processing destinations.
    Metal(String),
}

impl CapacityTarget {
    pub fn parse(target: &str) -> Result<Self> {
        if target == "total_tonnes" {
            return Ok(Self::TotalTonnes);
        }
        if let Some(name) = target.strip_prefix("destination_tonnes:")
            && !name.is_empty()
        {
            return Ok(Self::DestinationTonnes(name.to_string()));
        }
        if let Some(attr) = target.strip_prefix("metal:")
            && !attr.is_empty()
        {
            return Ok(Self::Metal(attr.to_string()));
        }
        Err(invalid(format!(
            "capacity target {target:?} is not \"total_tonnes\", \"destination_tonnes:<name>\", or \"metal:<attribute>\""
        )))
    }
}

/// Upper and optional lower limits on one measured quantity in every period.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CapacityLimit {
    pub name: String,
    pub target: String,
    pub upper: Vec<Option<f64>>,
    pub lower: Option<Vec<Option<f64>>>,
}

impl CapacityLimit {
    pub fn new(
        name: String,
        target: String,
        upper: Vec<Option<f64>>,
        lower: Option<Vec<Option<f64>>>,
    ) -> Result<Self> {
        CapacityTarget::parse(&target)?;
        if name.is_empty() {
            return Err(invalid("a capacity needs a non-empty name"));
        }
        if let Some(lo) = &lower
            && lo.len() != upper.len()
        {
            return Err(invalid(format!(
                "capacity {name:?} has {} upper and {} lower limits",
                upper.len(),
                lo.len()
            )));
        }
        for (t, u) in upper.iter().enumerate() {
            let l = lower.as_ref().and_then(|lo| lo[t]);
            for (what, v) in [("upper", *u), ("lower", l)] {
                if let Some(v) = v {
                    check_nonneg(v, &format!("capacity {name:?} {what}[{t}]"))?;
                }
            }
            if let (Some(u), Some(l)) = (*u, l)
                && l > u
            {
                return Err(invalid(format!(
                    "capacity {name:?} in period {t} has lower {l} above upper {u}"
                )));
            }
        }
        Ok(Self {
            name,
            target,
            upper,
            lower,
        })
    }

    pub fn parsed_target(&self) -> CapacityTarget {
        CapacityTarget::parse(&self.target).expect("validated in new")
    }

    /// Attribute this capacity reads, if any.
    pub fn attribute(&self) -> Option<String> {
        match self.parsed_target() {
            CapacityTarget::Metal(attr) => Some(attr),
            _ => None,
        }
    }
}

/// Per-block consumption `q_{r,i}` and per-period limits of every capacity.
pub fn capacity_rows(
    caps: &[CapacityLimit],
    dests: &[DestinationRule],
    econ: &BlockEconomics,
    tonnes: &[f64],
    attributes: &BTreeMap<String, Vec<f64>>,
    num_periods: usize,
) -> Result<Vec<SideRow>> {
    let is_proc: Vec<u8> = dests
        .iter()
        .map(|d| u8::from(d.kind.is_processing()))
        .collect();
    let n = tonnes.len();
    let mut rows = Vec::with_capacity(caps.len());
    for (r, cap) in caps.iter().enumerate() {
        if caps[..r].iter().any(|c| c.name == cap.name) {
            return Err(invalid(format!(
                "capacity name {:?} appears twice",
                cap.name
            )));
        }
        if cap.upper.len() != num_periods {
            return Err(invalid(format!(
                "capacity {:?} has {} periods; the horizon has {num_periods}",
                cap.name,
                cap.upper.len()
            )));
        }
        let q: Vec<f64> = match cap.parsed_target() {
            CapacityTarget::TotalTonnes => tonnes.to_vec(),
            CapacityTarget::DestinationTonnes(name) => {
                let d = dests.iter().position(|d| d.name == name).ok_or_else(|| {
                    invalid(format!(
                        "capacity {:?} names destination {name:?}, which is not in the destination list",
                        cap.name
                    ))
                })? as u32;
                let mut q = vec![0.0; n];
                if n < BLOCK_CHUNK {
                    for ((out, &t), &dest) in q.iter_mut().zip(tonnes).zip(&econ.destination) {
                        if dest == d {
                            *out = t;
                        }
                    }
                } else {
                    q.par_chunks_mut(BLOCK_CHUNK)
                        .zip(tonnes.par_chunks(BLOCK_CHUNK))
                        .zip(econ.destination.par_chunks(BLOCK_CHUNK))
                        .for_each(|((q_c, t_c), d_c)| {
                            for ((out, &t), &dest) in q_c.iter_mut().zip(t_c).zip(d_c) {
                                if dest == d {
                                    *out = t;
                                }
                            }
                        });
                }
                q
            }
            CapacityTarget::Metal(attr) => {
                let g = attributes.get(&attr).ok_or_else(|| {
                    SchedulingError::MissingColumn(format!(
                        "capacity {:?} reads attribute {attr:?}, which was not passed",
                        cap.name
                    ))
                })?;
                let mut q = vec![0.0; n];
                if n < BLOCK_CHUNK {
                    for (((out, &t), &gv), &dest) in
                        q.iter_mut().zip(tonnes).zip(g).zip(&econ.destination)
                    {
                        if is_proc[dest as usize] != 0 {
                            *out = t * gv;
                        }
                    }
                } else {
                    q.par_chunks_mut(BLOCK_CHUNK)
                        .zip(tonnes.par_chunks(BLOCK_CHUNK))
                        .zip(g.par_chunks(BLOCK_CHUNK))
                        .zip(econ.destination.par_chunks(BLOCK_CHUNK))
                        .for_each(|(((q_c, t_c), g_c), d_c)| {
                            for (((out, &t), &gv), &dest) in
                                q_c.iter_mut().zip(t_c).zip(g_c).zip(d_c)
                            {
                                if is_proc[dest as usize] != 0 {
                                    *out = t * gv;
                                }
                            }
                        });
                }
                q
            }
        };
        let upper = cap
            .upper
            .iter()
            .map(|u| u.unwrap_or(f64::INFINITY))
            .collect();
        let lower = match &cap.lower {
            Some(lo) => lo.iter().map(|l| l.unwrap_or(0.0)).collect(),
            None => vec![0.0; num_periods],
        };
        rows.push(SideRow {
            name: cap.name.clone(),
            q,
            upper,
            lower,
        });
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dests() -> Vec<DestinationRule> {
        vec![
            DestinationRule::new(
                "mill".into(),
                DestinationKind::Mill,
                Some("cu".into()),
                0.9,
                100.0,
                10.0,
                2.0,
            )
            .unwrap(),
            DestinationRule::new(
                "waste".into(),
                DestinationKind::Waste,
                None,
                1.0,
                0.0,
                0.0,
                2.0,
            )
            .unwrap(),
        ]
    }

    #[test]
    fn best_destination_with_ties_to_waste() {
        let tonnes = vec![100.0, 100.0, 0.0];
        // 10 / (0.9 * 100) is the grade where milling pays the same as waste.
        let mut attrs = BTreeMap::from([("cu".to_string(), vec![0.5, 10.0 / 90.0, f64::NAN])]);
        check_blocks(&tonnes, &mut attrs, &["cu".to_string()]).unwrap();
        let e = evaluate_blocks(&dests(), &tonnes, &attrs).unwrap();
        assert_eq!(e.destination[0], 0);
        assert!((e.value[0] - 100.0 * (0.5 * 90.0 - 12.0)).abs() < 1e-9);
        assert_eq!(e.destination[2], 1);
        assert_eq!(e.value[2], 0.0);
        assert!(e.value[1] <= -200.0 + 1e-9);
    }

    #[test]
    fn capacity_targets_parse() {
        assert_eq!(
            CapacityTarget::parse("total_tonnes").unwrap(),
            CapacityTarget::TotalTonnes
        );
        assert!(CapacityTarget::parse("destination_tonnes:").is_err());
        assert!(CapacityTarget::parse("tonnes").is_err());
        assert!(
            CapacityLimit::new(
                "m".into(),
                "total_tonnes".into(),
                vec![Some(1.0)],
                Some(vec![Some(2.0)])
            )
            .is_err()
        );
    }
}
