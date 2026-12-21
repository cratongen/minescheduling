//! Scheduling units reblocked from the SMUs of a selected pit.
//!
//! The pit is selected on a fine SMU lattice and scheduled on a coarser one. A unit is the set
//! of selected SMUs that fall in one cell of the coarse lattice, so a unit the pit shell or the
//! topography cuts keeps the tonnes of the SMUs it holds and no more. Every SMU is routed to
//! its own best destination first; the unit then carries the sums of tonnes, attribute mass
//! and value over its SMUs, by destination. A unit can send part of its rock to the mill and
//! the rest to waste, which a unit valued at its mean grade cannot.

use std::collections::{BTreeMap, HashMap};

use mineplanning_core::NeumaierSum;
pub use minescheduling_core::economics::tie_order;
use minescheduling_core::economics::{check_blocks, check_destinations, evaluate_with};
use minescheduling_core::error::{check_len, invalid};
use minescheduling_core::{
    BlockEconomics, CapacityLimit, CapacityTarget, DestinationRule, Horizon, PrecedenceGraph,
    Result, SchedulingError, SideRow, evaluate_blocks, impl_json,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::dbs::{
    BlockInput, DbsSettings, OpenPitSchedule, assemble, bench_ranks, expand_schedule,
    solve_unit_problem,
};

/// The SMUs of the selected pit on a regular lattice. The origin is the minimum corner of
/// cell (0, 0, 0) and x runs fastest.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SmuInput {
    pub origin: [f64; 3],
    pub size: [f64; 3],
    pub count: [usize; 3],
    /// Lattice cell of each SMU, `ix + nx * (iy + ny * iz)`.
    pub cell: Vec<u64>,
    pub tonnes: Vec<f64>,
    pub attributes: BTreeMap<String, Vec<f64>>,
    /// Caller-computed value of each SMU at each destination, at `i * D + d`. They replace
    /// the value formula of the destination rules, for example when recovery depends on grade.
    pub values: Option<Vec<f64>>,
}

/// Units on the coarse lattice with the routed sums of their SMUs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReblockedUnits {
    /// The SMUs. `values` is taken out once every SMU is routed.
    pub smus: SmuInput,
    /// SMUs per unit along x, y and z.
    pub factor: [usize; 3],
    /// Cells of the unit lattice, which shares the origin of the SMU lattice.
    pub unit_count: [usize; 3],
    pub destinations: Vec<DestinationRule>,
    /// The SMU values came from the caller and not from the destination rules.
    pub caller_values: bool,
    /// Unit-lattice cell of each unit, ascending.
    pub unit_cell: Vec<u64>,
    pub smu_unit: Vec<u32>,
    /// Best destination of each SMU and its undiscounted value there.
    pub smu_destination: Vec<u32>,
    pub smu_value: Vec<f64>,
    pub tonnes: Vec<f64>,
    pub value: Vec<f64>,
    /// Tonnes of unit `u` routed to destination `d`, at `u * D + d`.
    pub destination_tonnes: Vec<f64>,
    /// Tonnes times attribute `a` (attributes in name order), at `(u * D + d) * A + a`.
    pub destination_metal: Vec<f64>,
}

const DENSE_CELL_LIMIT: u64 = 16_777_216;
const PAR_SMU_THRESHOLD: usize = 16_384;

#[inline]
fn ijk(cell: u64, count: [usize; 3]) -> [usize; 3] {
    let (nx, ny) = (count[0] as u64, count[1] as u64);
    let q1 = cell / nx;
    let ix = cell - q1 * nx;
    let iz = q1 / ny;
    let iy = q1 - iz * ny;
    [ix as usize, iy as usize, iz as usize]
}

#[inline]
fn smu_to_unit_cell_u32(
    cell: u32,
    nx: u32,
    ny: u32,
    fx: u32,
    fy: u32,
    fz: u32,
    ux: u32,
    uy: u32,
) -> u32 {
    let q1 = cell / nx;
    let ix = cell - q1 * nx;
    let iz = q1 / ny;
    let iy = q1 - iz * ny;
    (ix / fx) + ux * ((iy / fy) + uy * (iz / fz))
}

#[inline]
fn smu_to_unit_cell_u64(
    cell: u64,
    nx: u64,
    ny: u64,
    fx: u64,
    fy: u64,
    fz: u64,
    ux: u64,
    uy: u64,
) -> u64 {
    let q1 = cell / nx;
    let ix = cell - q1 * nx;
    let iz = q1 / ny;
    let iy = q1 - iz * ny;
    (ix / fx) + ux * ((iy / fy) + uy * (iz / fz))
}

#[inline]
fn centre(cell: u64, count: [usize; 3], origin: [f64; 3], size: [f64; 3]) -> [f64; 3] {
    let k = ijk(cell, count);
    [0, 1, 2].map(|a| origin[a] + (k[a] as f64 + 0.5) * size[a])
}

/// Builds a CSR mapping each unit `u in 0..nu` to its SMUs in exact ascending SMU index order.
fn build_unit_csr(smu_unit: &[u32], nu: usize) -> (Vec<usize>, Vec<u32>) {
    let n = smu_unit.len();
    let mut offsets = vec![0usize; nu + 1];
    for &u in smu_unit {
        offsets[u as usize + 1] += 1;
    }
    for u in 0..nu {
        offsets[u + 1] += offsets[u];
    }
    let mut cursor = offsets[..nu].to_vec();
    let mut smu_idx = vec![0u32; n];
    for (i, &u) in smu_unit.iter().enumerate() {
        let pos = cursor[u as usize];
        smu_idx[pos] = i as u32;
        cursor[u as usize] = pos + 1;
    }
    (offsets, smu_idx)
}

/// Routes every SMU to the destination of highest caller-computed value.
fn route_values(
    dests: &[DestinationRule],
    tonnes: &[f64],
    values: &[f64],
) -> Result<BlockEconomics> {
    let (n, nd) = (tonnes.len(), dests.len());
    check_len(values.len(), n * nd, "values")?;
    if let Some(k) = values.iter().position(|v| !v.is_finite()) {
        return Err(invalid(format!(
            "the value of SMU {} at destination {:?} is not finite",
            k / nd,
            dests[k % nd].name
        )));
    }
    Ok(evaluate_with(dests, tonnes, |i, d| values[i * nd + d]))
}

/// Routes each SMU to its best destination and sums the SMUs into units of `factor` SMUs
/// along x, y and z.
pub fn reblock_smus(
    mut smus: SmuInput,
    factor: [usize; 3],
    dests: &[DestinationRule],
) -> Result<ReblockedUnits> {
    let n = smus.tonnes.len();
    if n == 0 {
        return Err(invalid("pass at least one SMU"));
    }
    check_len(smus.cell.len(), n, "cell")?;
    if smus.count.contains(&0) || factor.contains(&0) {
        return Err(invalid(format!(
            "count {:?} and factor {factor:?} must be at least 1 along every axis",
            smus.count
        )));
    }
    if smus.origin.iter().chain(&smus.size).any(|v| !v.is_finite())
        || smus.size.iter().any(|&s| s <= 0.0)
    {
        return Err(invalid("origin must be finite and size positive"));
    }
    let cells = smus
        .count
        .iter()
        .try_fold(1u64, |acc, &c| acc.checked_mul(c as u64))
        .ok_or_else(|| invalid("count overflows the cell index"))?;
    let mut strictly_increasing = true;
    let mut prev_cell = 0u64;
    for (i, &c) in smus.cell.iter().enumerate() {
        if c >= cells {
            return Err(invalid(format!(
                "cell[{i}] = {c} is outside the lattice of {cells} cells"
            )));
        }
        if i > 0 && c <= prev_cell {
            strictly_increasing = false;
        }
        prev_cell = c;
    }
    if !strictly_increasing {
        if cells <= (n as u64).saturating_mul(8) && cells <= (1u64 << 30) {
            let mut seen = vec![0u64; (cells as usize).div_ceil(64)];
            for &c in &smus.cell {
                let idx = (c >> 6) as usize;
                let mask = 1u64 << (c & 63);
                if seen[idx] & mask != 0 {
                    return Err(invalid(format!("two SMUs share lattice cell {c}")));
                }
                seen[idx] |= mask;
            }
        } else {
            let mut sorted = smus.cell.clone();
            sorted.par_sort_unstable();
            if let Some(w) = sorted.windows(2).find(|w| w[0] == w[1]) {
                return Err(invalid(format!("two SMUs share lattice cell {}", w[0])));
            }
        }
    }
    check_destinations(dests)?;
    let needed: Vec<String> = dests
        .iter()
        .filter_map(|d| d.metal_attribute.clone())
        .collect();
    check_blocks(&smus.tonnes, &mut smus.attributes, &needed)?;
    let values = smus.values.take();
    let econ = match &values {
        Some(values) => route_values(dests, &smus.tonnes, values)?,
        None => evaluate_blocks(dests, &smus.tonnes, &smus.attributes)?,
    };

    let unit_count = [0, 1, 2].map(|a| smus.count[a].div_ceil(factor[a]));
    let u_cells = unit_count
        .iter()
        .try_fold(1u64, |acc, &c| acc.checked_mul(c as u64))
        .unwrap_or(u64::MAX);
    let identity_factor = factor == [1, 1, 1];
    let fits_u32 = cells <= u32::MAX as u64;

    let (unit_cell, smu_unit): (Vec<u64>, Vec<u32>) = if u_cells <= DENSE_CELL_LIMIT {
        let smu_ucell: Vec<u32> = if identity_factor {
            if n >= PAR_SMU_THRESHOLD {
                smus.cell.par_iter().map(|&c| c as u32).collect()
            } else {
                smus.cell.iter().map(|&c| c as u32).collect()
            }
        } else if fits_u32 {
            let (nx, ny) = (smus.count[0] as u32, smus.count[1] as u32);
            let (fx, fy, fz) = (factor[0] as u32, factor[1] as u32, factor[2] as u32);
            let (ux, uy) = (unit_count[0] as u32, unit_count[1] as u32);
            if n >= PAR_SMU_THRESHOLD {
                smus.cell
                    .par_iter()
                    .map(|&c| smu_to_unit_cell_u32(c as u32, nx, ny, fx, fy, fz, ux, uy))
                    .collect()
            } else {
                smus.cell
                    .iter()
                    .map(|&c| smu_to_unit_cell_u32(c as u32, nx, ny, fx, fy, fz, ux, uy))
                    .collect()
            }
        } else {
            let (nx, ny) = (smus.count[0] as u64, smus.count[1] as u64);
            let (fx, fy, fz) = (factor[0] as u64, factor[1] as u64, factor[2] as u64);
            let (ux, uy) = (unit_count[0] as u64, unit_count[1] as u64);
            if n >= PAR_SMU_THRESHOLD {
                smus.cell
                    .par_iter()
                    .map(|&c| smu_to_unit_cell_u64(c, nx, ny, fx, fy, fz, ux, uy) as u32)
                    .collect()
            } else {
                smus.cell
                    .iter()
                    .map(|&c| smu_to_unit_cell_u64(c, nx, ny, fx, fy, fz, ux, uy) as u32)
                    .collect()
            }
        };
        let mut present = vec![0u64; (u_cells as usize).div_ceil(64)];
        for &uc in &smu_ucell {
            present[(uc >> 6) as usize] |= 1u64 << (uc & 63);
        }
        let nu: usize = present.iter().map(|w| w.count_ones() as usize).sum();
        let mut unit_cell = Vec::with_capacity(nu);
        let mut lut = vec![u32::MAX; u_cells as usize];
        for (w_idx, &word) in present.iter().enumerate() {
            let mut w = word;
            let base = (w_idx as u64) << 6;
            while w != 0 {
                let uc = base + w.trailing_zeros() as u64;
                lut[uc as usize] = unit_cell.len() as u32;
                unit_cell.push(uc);
                w &= w - 1;
            }
        }
        let smu_unit: Vec<u32> = if n >= PAR_SMU_THRESHOLD {
            smu_ucell.par_iter().map(|&uc| lut[uc as usize]).collect()
        } else {
            smu_ucell.iter().map(|&uc| lut[uc as usize]).collect()
        };
        (unit_cell, smu_unit)
    } else {
        let lattice: Vec<u64> = if identity_factor {
            smus.cell.clone()
        } else if fits_u32 {
            let (nx, ny) = (smus.count[0] as u32, smus.count[1] as u32);
            let (fx, fy, fz) = (factor[0] as u32, factor[1] as u32, factor[2] as u32);
            let (ux, uy) = (unit_count[0] as u32, unit_count[1] as u32);
            if n >= PAR_SMU_THRESHOLD {
                smus.cell
                    .par_iter()
                    .map(|&c| smu_to_unit_cell_u32(c as u32, nx, ny, fx, fy, fz, ux, uy) as u64)
                    .collect()
            } else {
                smus.cell
                    .iter()
                    .map(|&c| smu_to_unit_cell_u32(c as u32, nx, ny, fx, fy, fz, ux, uy) as u64)
                    .collect()
            }
        } else {
            let (nx, ny) = (smus.count[0] as u64, smus.count[1] as u64);
            let (fx, fy, fz) = (factor[0] as u64, factor[1] as u64, factor[2] as u64);
            let (ux, uy) = (unit_count[0] as u64, unit_count[1] as u64);
            if n >= PAR_SMU_THRESHOLD {
                smus.cell
                    .par_iter()
                    .map(|&c| smu_to_unit_cell_u64(c, nx, ny, fx, fy, fz, ux, uy))
                    .collect()
            } else {
                smus.cell
                    .iter()
                    .map(|&c| smu_to_unit_cell_u64(c, nx, ny, fx, fy, fz, ux, uy))
                    .collect()
            }
        };
        let mut unit_cell = lattice.clone();
        unit_cell.par_sort_unstable();
        unit_cell.dedup();
        if unit_cell.len() > u32::MAX as usize {
            return Err(invalid(format!(
                "{} units exceed the u32 node ids of a precedence graph",
                unit_cell.len()
            )));
        }
        let smu_unit: Vec<u32> = if n >= PAR_SMU_THRESHOLD {
            lattice
                .par_iter()
                .map(|c| unit_cell.binary_search(c).expect("unit exists") as u32)
                .collect()
        } else {
            lattice
                .iter()
                .map(|c| unit_cell.binary_search(c).expect("unit exists") as u32)
                .collect()
        };
        (unit_cell, smu_unit)
    };
    let nu = unit_cell.len();
    if nu > u32::MAX as usize {
        return Err(invalid(format!(
            "{nu} units exceed the u32 node ids of a precedence graph"
        )));
    }

    let (nd, na) = (dests.len(), smus.attributes.len());
    let mut tonnes = vec![0.0; nu];
    let mut value = vec![0.0; nu];
    let mut destination_tonnes = vec![0.0; nu * nd];
    let mut destination_metal = vec![0.0; nu * nd * na];
    {
        let columns: Vec<&[f64]> = smus.attributes.values().map(Vec::as_slice).collect();
        if n >= PAR_SMU_THRESHOLD && nu >= 256 {
            // CSR preserves exact ascending SMU index within every unit -> 0-ULP bit-identical
            // to sequential accumulation regardless of thread count.
            let (offsets, smu_idx) = build_unit_csr(&smu_unit, nu);
            let chunk = (nu / (rayon::current_num_threads().max(1) * 4)).max(64);
            let smu_tonnes = &smus.tonnes;
            let smu_val = &econ.value;
            let smu_dest = &econ.destination;
            if na > 0 {
                tonnes
                    .par_chunks_mut(chunk)
                    .zip(value.par_chunks_mut(chunk))
                    .zip(destination_tonnes.par_chunks_mut(chunk * nd))
                    .zip(destination_metal.par_chunks_mut(chunk * nd * na))
                    .enumerate()
                    .for_each(|(cidx, (((tc, vc), dtc), dmc))| {
                        let u0 = cidx * chunk;
                        for lu in 0..tc.len() {
                            let u = u0 + lu;
                            let mut t_sum = 0.0;
                            let mut v_sum = 0.0;
                            for &i_u32 in &smu_idx[offsets[u]..offsets[u + 1]] {
                                let i = i_u32 as usize;
                                let d = smu_dest[i] as usize;
                                let t = smu_tonnes[i];
                                t_sum += t;
                                v_sum += smu_val[i];
                                let k = lu * nd + d;
                                dtc[k] += t;
                                let m_off = k * na;
                                for (a, col) in columns.iter().enumerate() {
                                    dmc[m_off + a] += t * col[i];
                                }
                            }
                            tc[lu] = t_sum;
                            vc[lu] = v_sum;
                        }
                    });
            } else {
                tonnes
                    .par_chunks_mut(chunk)
                    .zip(value.par_chunks_mut(chunk))
                    .zip(destination_tonnes.par_chunks_mut(chunk * nd))
                    .enumerate()
                    .for_each(|(cidx, ((tc, vc), dtc))| {
                        let u0 = cidx * chunk;
                        for lu in 0..tc.len() {
                            let u = u0 + lu;
                            let mut t_sum = 0.0;
                            let mut v_sum = 0.0;
                            for &i_u32 in &smu_idx[offsets[u]..offsets[u + 1]] {
                                let i = i_u32 as usize;
                                let d = smu_dest[i] as usize;
                                let t = smu_tonnes[i];
                                t_sum += t;
                                v_sum += smu_val[i];
                                dtc[lu * nd + d] += t;
                            }
                            tc[lu] = t_sum;
                            vc[lu] = v_sum;
                        }
                    });
            }
        } else {
            for i in 0..n {
                let u = smu_unit[i] as usize;
                let k = u * nd + econ.destination[i] as usize;
                let t = smus.tonnes[i];
                tonnes[u] += t;
                value[u] += econ.value[i];
                destination_tonnes[k] += t;
                let m_off = k * na;
                for (a, col) in columns.iter().enumerate() {
                    destination_metal[m_off + a] += t * col[i];
                }
            }
        }
    }
    Ok(ReblockedUnits {
        smus,
        factor,
        unit_count,
        destinations: dests.to_vec(),
        caller_values: values.is_some(),
        unit_cell,
        smu_unit,
        smu_destination: econ.destination,
        smu_value: econ.value,
        tonnes,
        value,
        destination_tonnes,
        destination_metal,
    })
}

fn residual(a: f64, b: f64, scale: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() || !scale.is_finite() {
        return f64::INFINITY;
    }
    (a - b).abs() / scale.abs().max(1.0)
}

impl ReblockedUnits {
    pub fn num_smus(&self) -> usize {
        self.smu_unit.len()
    }

    pub fn num_units(&self) -> usize {
        self.unit_cell.len()
    }

    pub fn unit_size(&self) -> [f64; 3] {
        [0, 1, 2].map(|a| self.smus.size[a] * self.factor[a] as f64)
    }

    pub fn attribute_names(&self) -> Vec<String> {
        self.smus.attributes.keys().cloned().collect()
    }

    /// Centre of the lattice cell of every unit. A cut unit keeps the centre of its cell.
    pub fn unit_centres(&self) -> Vec<[f64; 3]> {
        let size = self.unit_size();
        self.unit_cell
            .iter()
            .map(|&c| centre(c, self.unit_count, self.smus.origin, size))
            .collect()
    }

    /// Checks the units against their SMUs: each SMU lies inside the lattice cell of its unit,
    /// and the tonnes, the attribute mass by destination and the value of every unit equal the
    /// compensated sums over its SMUs within `1e-9` relative. Returns the largest residual.
    pub fn verify_balance(&self) -> Result<f64> {
        let fail = |m: String| SchedulingError::SolverError(format!("reblock balance: {m}"));
        let (n, nu, nd) = (self.num_smus(), self.num_units(), self.destinations.len());
        let columns: Vec<&[f64]> = self.smus.attributes.values().map(Vec::as_slice).collect();
        let na = columns.len();
        let (offsets, smu_idx) = build_unit_csr(&self.smu_unit, nu);
        let verify_unit_range = |u_start: usize, u_end: usize| -> Result<f64> {
            let mut dt = vec![NeumaierSum::new(); nd];
            let mut dm = vec![NeumaierSum::new(); nd * na];
            let mut worst: f64 = 0.0;
            let mut check = |what: &str, u: usize, got: f64, want: f64, scale: f64| -> Result<()> {
                if !got.is_finite() || !want.is_finite() || !scale.is_finite() {
                    return Err(fail(format!(
                        "{what} of unit {u} has non-finite value ({got} vs {want})"
                    )));
                }
                let r = residual(got, want, scale);
                if !(r <= 1e-9) {
                    return Err(fail(format!(
                        "{what} of unit {u} is {got}; its SMUs sum to {want}"
                    )));
                }
                worst = worst.max(r);
                Ok(())
            };
            for u in u_start..u_end {
                let unit = ijk(self.unit_cell[u], self.unit_count);
                let mut t_sum = NeumaierSum::new();
                let mut v_sum = NeumaierSum::new();
                let mut scale = 0.0;
                dt.fill(NeumaierSum::new());
                dm.fill(NeumaierSum::new());
                for &i_u32 in &smu_idx[offsets[u]..offsets[u + 1]] {
                    let i = i_u32 as usize;
                    let cell = ijk(self.smus.cell[i], self.smus.count);
                    if cell[0] / self.factor[0] != unit[0]
                        || cell[1] / self.factor[1] != unit[1]
                        || cell[2] / self.factor[2] != unit[2]
                    {
                        return Err(fail(format!("SMU {i} lies outside the cell of unit {u}")));
                    }
                    let d = self.smu_destination[i] as usize;
                    let w = self.smus.tonnes[i];
                    t_sum.add(w);
                    v_sum.add(self.smu_value[i]);
                    scale += self.smu_value[i].abs();
                    dt[d].add(w);
                    let m_off = d * na;
                    for (a, col) in columns.iter().enumerate() {
                        dm[m_off + a].add(w * col[i]);
                    }
                }
                let tonnes = t_sum.total();
                check("tonnes", u, self.tonnes[u], tonnes, tonnes)?;
                check("value", u, self.value[u], v_sum.total(), scale)?;
                let mut routed = NeumaierSum::new();
                for d in 0..nd {
                    let k = u * nd + d;
                    let want = dt[d].total();
                    routed.add(self.destination_tonnes[k]);
                    check(
                        "destination tonnes",
                        u,
                        self.destination_tonnes[k],
                        want,
                        tonnes,
                    )?;
                    let m_off = d * na;
                    for a in 0..na {
                        let want = dm[m_off + a].total();
                        check("metal", u, self.destination_metal[k * na + a], want, want)?;
                    }
                }
                check("routed tonnes", u, routed.total(), tonnes, tonnes)?;
            }
            Ok(worst)
        };
        if n >= PAR_SMU_THRESHOLD && nu >= 256 {
            let chunk = (nu / (rayon::current_num_threads().max(1) * 4)).max(64);
            let n_chunks = nu.div_ceil(chunk);
            let results: Vec<Result<f64>> = (0..n_chunks)
                .into_par_iter()
                .map(|c| verify_unit_range(c * chunk, ((c + 1) * chunk).min(nu)))
                .collect();
            let mut worst = 0.0f64;
            for r in results {
                worst = worst.max(r?);
            }
            Ok(worst)
        } else {
            verify_unit_range(0, nu)
        }
    }

    /// Precedence arcs between units from arcs between cells of the unit lattice, where arc
    /// `(i, j)` means cell `i` needs cell `j` mined first.
    ///
    /// A cell that holds no SMU of the pit has nothing to mine, so an arc into it is followed
    /// to the units that cell needs: a unit keeps every unit a chain of empty cells leads to.
    pub fn unit_arcs(&self, lattice_arcs: &[(u64, u64)]) -> Result<Vec<(u32, u32)>> {
        let cells = self.unit_count.iter().map(|&c| c as u64).product::<u64>();
        if let Some(&(i, j)) = lattice_arcs.iter().find(|a| a.0 >= cells || a.1 >= cells) {
            return Err(invalid(format!(
                "precedence arc ({i}, {j}) names a cell outside the unit lattice of {cells} cells"
            )));
        }
        let nu = self.num_units();
        if nu == 0 || lattice_arcs.is_empty() {
            return Ok(Vec::new());
        }

        // Dense LUT fast path when the unit lattice fits in memory; high bit tags empty-cell ids.
        const EMPTY_TAG: u32 = 0x8000_0000;
        if cells <= DENSE_CELL_LIMIT {
            let mut lut = vec![u32::MAX; cells as usize];
            for (u, &uc) in self.unit_cell.iter().enumerate() {
                lut[uc as usize] = u as u32;
            }
            let mut u_deg = vec![0usize; nu];
            let mut empty_cell_of: Vec<u64> = Vec::new();
            let mut empty_deg: Vec<usize> = Vec::new();
            for &(i, _) in lattice_arcs {
                let code = lut[i as usize];
                if code == u32::MAX {
                    let eid = empty_cell_of.len() as u32;
                    lut[i as usize] = EMPTY_TAG | eid;
                    empty_cell_of.push(i);
                    empty_deg.push(1);
                } else if code & EMPTY_TAG != 0 {
                    empty_deg[(code & !EMPTY_TAG) as usize] += 1;
                } else {
                    u_deg[code as usize] += 1;
                }
            }
            let n_empty = empty_cell_of.len();
            let mut u_off = vec![0usize; nu + 1];
            for u in 0..nu {
                u_off[u + 1] = u_off[u] + u_deg[u];
            }
            let mut u_cur = u_off[..nu].to_vec();
            let mut u_dst = vec![0u32; u_off[nu]];

            let mut e_off = vec![0usize; n_empty + 1];
            for e in 0..n_empty {
                e_off[e + 1] = e_off[e] + empty_deg[e];
            }
            let mut e_cur = e_off[..n_empty].to_vec();
            let mut e_dst = vec![0u32; e_off[n_empty]];

            for &(i, j) in lattice_arcs {
                let src = lut[i as usize];
                let dst = lut[j as usize];
                if src & EMPTY_TAG != 0 {
                    let eid = (src & !EMPTY_TAG) as usize;
                    let pos = e_cur[eid];
                    e_dst[pos] = dst;
                    e_cur[eid] = pos + 1;
                } else {
                    let ui = src as usize;
                    let pos = u_cur[ui];
                    u_dst[pos] = dst;
                    u_cur[ui] = pos + 1;
                }
            }

            // state: 0 = unvisited, 1 = on stack, 2 = resolved
            let mut state = vec![0u8; n_empty];
            let mut reach: Vec<Vec<u32>> = vec![Vec::new(); n_empty];
            let mut stack: Vec<usize> = Vec::new();
            let mut seen = vec![0u32; nu];
            let mut stamp = 0u32;
            let next_stamp = |seen: &mut [u32], stamp: &mut u32| -> u32 {
                if *stamp == u32::MAX {
                    seen.fill(0);
                    *stamp = 0;
                }
                *stamp += 1;
                *stamp
            };
            let mut out = Vec::with_capacity(u_dst.len());
            for ui in 0..nu {
                let slice = &u_dst[u_off[ui]..u_off[ui + 1]];
                if slice.is_empty() {
                    continue;
                }
                // Resolve any empty cells reachable from `ui` before marking `seen` for `ui`.
                for &dst in slice {
                    if dst == u32::MAX || dst & EMPTY_TAG == 0 {
                        continue;
                    }
                    let root = (dst & !EMPTY_TAG) as usize;
                    if state[root] == 2 {
                        continue;
                    }
                    stack.clear();
                    stack.push(root);
                    while let Some(&eid) = stack.last() {
                        if state[eid] == 2 {
                            stack.pop();
                            continue;
                        }
                        state[eid] = 1;
                        let mut ready = true;
                        for &k_code in &e_dst[e_off[eid]..e_off[eid + 1]] {
                            if k_code != u32::MAX && k_code & EMPTY_TAG != 0 {
                                let keid = (k_code & !EMPTY_TAG) as usize;
                                match state[keid] {
                                    2 => {}
                                    1 => {
                                        return Err(invalid(format!(
                                            "precedence arcs form a cycle through unit-lattice cell {}",
                                            empty_cell_of[keid]
                                        )));
                                    }
                                    _ => {
                                        stack.push(keid);
                                        ready = false;
                                    }
                                }
                            }
                        }
                        if ready {
                            let s = next_stamp(&mut seen, &mut stamp);
                            let mut units = Vec::new();
                            for &k_code in &e_dst[e_off[eid]..e_off[eid + 1]] {
                                if k_code == u32::MAX {
                                    continue;
                                }
                                if k_code & EMPTY_TAG == 0 {
                                    if seen[k_code as usize] != s {
                                        seen[k_code as usize] = s;
                                        units.push(k_code);
                                    }
                                } else {
                                    let keid = (k_code & !EMPTY_TAG) as usize;
                                    for &u in &reach[keid] {
                                        if seen[u as usize] != s {
                                            seen[u as usize] = s;
                                            units.push(u);
                                        }
                                    }
                                }
                            }
                            reach[eid] = units;
                            state[eid] = 2;
                            stack.pop();
                        }
                    }
                }
                let s = next_stamp(&mut seen, &mut stamp);
                let start = out.len();
                let ui_u32 = ui as u32;
                for &dst in slice {
                    if dst == u32::MAX {
                        continue;
                    }
                    if dst & EMPTY_TAG == 0 {
                        if seen[dst as usize] != s {
                            seen[dst as usize] = s;
                            out.push((ui_u32, dst));
                        }
                    } else {
                        let eid = (dst & !EMPTY_TAG) as usize;
                        for &u in &reach[eid] {
                            if seen[u as usize] != s {
                                seen[u as usize] = s;
                                out.push((ui_u32, u));
                            }
                        }
                    }
                }
                out[start..].sort_unstable_by_key(|a| a.1);
            }
            return Ok(out);
        }

        // Sparse fallback when unit lattice exceeds DENSE_CELL_LIMIT.
        let unit_of = |c: u64| self.unit_cell.binary_search(&c).ok().map(|u| u as u32);
        let mut empty_id: HashMap<u64, usize> = HashMap::new();
        let mut empty_cell_of: Vec<u64> = Vec::new();
        let mut empty_deg: Vec<usize> = Vec::new();
        let mut u_deg = vec![0usize; nu];
        for &(i, _) in lattice_arcs {
            if let Some(ui) = unit_of(i) {
                u_deg[ui as usize] += 1;
            } else {
                let eid = *empty_id.entry(i).or_insert_with(|| {
                    let id = empty_cell_of.len();
                    empty_cell_of.push(i);
                    empty_deg.push(0);
                    id
                });
                empty_deg[eid] += 1;
            }
        }
        let n_empty = empty_cell_of.len();
        let mut u_off = vec![0usize; nu + 1];
        for u in 0..nu {
            u_off[u + 1] = u_off[u] + u_deg[u];
        }
        let mut u_cur = u_off[..nu].to_vec();
        let mut u_dst = vec![0u64; u_off[nu]];

        let mut e_off = vec![0usize; n_empty + 1];
        for e in 0..n_empty {
            e_off[e + 1] = e_off[e] + empty_deg[e];
        }
        let mut e_cur = e_off[..n_empty].to_vec();
        let mut e_dst = vec![0u64; e_off[n_empty]];

        for &(i, j) in lattice_arcs {
            if let Some(ui) = unit_of(i) {
                let pos = u_cur[ui as usize];
                u_dst[pos] = j;
                u_cur[ui as usize] = pos + 1;
            } else {
                let eid = empty_id[&i];
                let pos = e_cur[eid];
                e_dst[pos] = j;
                e_cur[eid] = pos + 1;
            }
        }
        let mut state = vec![0u8; n_empty];
        let mut reach: Vec<Vec<u32>> = vec![Vec::new(); n_empty];
        let mut stack: Vec<usize> = Vec::new();
        let mut seen = vec![0u32; nu];
        let mut stamp = 0u32;
        let next_stamp = |seen: &mut [u32], stamp: &mut u32| -> u32 {
            if *stamp == u32::MAX {
                seen.fill(0);
                *stamp = 0;
            }
            *stamp += 1;
            *stamp
        };
        let mut out = Vec::with_capacity(u_dst.len());
        for ui in 0..nu {
            let slice = &u_dst[u_off[ui]..u_off[ui + 1]];
            if slice.is_empty() {
                continue;
            }
            for &j in slice {
                if unit_of(j).is_some() {
                    continue;
                }
                let Some(&root) = empty_id.get(&j) else {
                    continue;
                };
                if state[root] == 2 {
                    continue;
                }
                stack.clear();
                stack.push(root);
                while let Some(&eid) = stack.last() {
                    if state[eid] == 2 {
                        stack.pop();
                        continue;
                    }
                    state[eid] = 1;
                    let mut ready = true;
                    for &k in &e_dst[e_off[eid]..e_off[eid + 1]] {
                        if unit_of(k).is_none()
                            && let Some(&keid) = empty_id.get(&k)
                        {
                            match state[keid] {
                                2 => {}
                                1 => {
                                    return Err(invalid(format!(
                                        "precedence arcs form a cycle through unit-lattice cell {k}"
                                    )));
                                }
                                _ => {
                                    stack.push(keid);
                                    ready = false;
                                }
                            }
                        }
                    }
                    if ready {
                        let s = next_stamp(&mut seen, &mut stamp);
                        let mut units = Vec::new();
                        for &k in &e_dst[e_off[eid]..e_off[eid + 1]] {
                            if let Some(uk) = unit_of(k) {
                                if seen[uk as usize] != s {
                                    seen[uk as usize] = s;
                                    units.push(uk);
                                }
                            } else if let Some(&keid) = empty_id.get(&k) {
                                for &u in &reach[keid] {
                                    if seen[u as usize] != s {
                                        seen[u as usize] = s;
                                        units.push(u);
                                    }
                                }
                            }
                        }
                        reach[eid] = units;
                        state[eid] = 2;
                        stack.pop();
                    }
                }
            }
            let s = next_stamp(&mut seen, &mut stamp);
            let start = out.len();
            let ui_u32 = ui as u32;
            for &j in slice {
                if let Some(uj) = unit_of(j) {
                    if seen[uj as usize] != s {
                        seen[uj as usize] = s;
                        out.push((ui_u32, uj));
                    }
                } else if let Some(&eid) = empty_id.get(&j) {
                    for &u in &reach[eid] {
                        if seen[u as usize] != s {
                            seen[u as usize] = s;
                            out.push((ui_u32, u));
                        }
                    }
                }
            }
            out[start..].sort_unstable_by_key(|a| a.1);
        }
        Ok(out)
    }

    fn check_json(&self) -> Result<()> {
        let (n, nu, nd) = (
            self.smus.tonnes.len(),
            self.unit_cell.len(),
            self.destinations.len(),
        );
        let na = self.smus.attributes.len();
        let per_smu = [
            self.smus.cell.len(),
            self.smu_unit.len(),
            self.smu_destination.len(),
            self.smu_value.len(),
        ];
        if per_smu.iter().any(|&l| l != n)
            || self.smus.attributes.values().any(|c| c.len() != n)
            || self.tonnes.len() != nu
            || self.value.len() != nu
            || self.destination_tonnes.len() != nu * nd
            || self.destination_metal.len() != nu * nd * na
            || self.smu_unit.iter().any(|&k| k as usize >= nu)
            || self.smu_destination.iter().any(|&d| d as usize >= nd)
            || self.factor.contains(&0)
            || self.smus.count.contains(&0)
            || self.unit_count.contains(&0)
        {
            return Err(invalid(
                "units from_json: array lengths or indices disagree",
            ));
        }
        self.verify_balance()?;
        Ok(())
    }
}

impl_json!(ReblockedUnits, "units", ReblockedUnits::check_json);

/// Builds unit-level capacity rows directly from `ReblockedUnits`'s pre-aggregated tonnes,
/// destination tonnes, and destination metal, avoiding an `O(R * N_SMU)` scan.
fn unit_capacity_rows(
    units: &ReblockedUnits,
    caps: &[CapacityLimit],
    num_periods: usize,
) -> Result<Vec<SideRow>> {
    let (nu, nd, na) = (
        units.num_units(),
        units.destinations.len(),
        units.smus.attributes.len(),
    );
    let dests = &units.destinations;
    let proc_dests: Vec<usize> = (0..nd).filter(|&d| dests[d].kind.is_processing()).collect();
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
            CapacityTarget::TotalTonnes => units.tonnes.clone(),
            CapacityTarget::DestinationTonnes(name) => {
                let d = dests.iter().position(|d| d.name == name).ok_or_else(|| {
                    invalid(format!(
                        "capacity {:?} names destination {name:?}, which is not in the destination list",
                        cap.name
                    ))
                })?;
                (0..nu)
                    .map(|u| units.destination_tonnes[u * nd + d])
                    .collect()
            }
            CapacityTarget::Metal(attr) => {
                let a = units
                    .smus
                    .attributes
                    .keys()
                    .position(|k| k == &attr)
                    .ok_or_else(|| {
                        SchedulingError::MissingColumn(format!(
                            "capacity {:?} reads attribute {attr:?}, which was not passed",
                            cap.name
                        ))
                    })?;
                if proc_dests.len() == 1 {
                    let d = proc_dests[0];
                    (0..nu)
                        .map(|u| units.destination_metal[(u * nd + d) * na + a])
                        .collect()
                } else {
                    (0..nu)
                        .map(|u| {
                            let base = u * nd;
                            let mut s = 0.0;
                            for &d in &proc_dests {
                                s += units.destination_metal[(base + d) * na + a];
                            }
                            s
                        })
                        .collect()
                }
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

/// Schedules the units and returns the schedule on the SMUs: every SMU takes the period of its
/// unit and keeps its own destination, so the period sums carry the SMU detail.
///
/// `lattice_arcs` are arcs between cells of the unit lattice (see
/// [`ReblockedUnits::unit_arcs`]). The capacities measure the SMUs: tonnes to a destination
/// and metal to the plants are the sums over the SMUs routed there, whatever the mean grade of
/// the unit.
pub fn schedule_reblocked_units(
    units: &ReblockedUnits,
    lattice_arcs: &[(u64, u64)],
    horizon: &Horizon,
    caps: &[CapacityLimit],
    settings: &DbsSettings,
) -> Result<OpenPitSchedule> {
    let (nu, tt) = (units.num_units(), horizon.num_periods());
    let dests = &units.destinations;
    let graph = PrecedenceGraph::from_arcs(nu as u32, units.unit_arcs(lattice_arcs)?)?;
    let econ = BlockEconomics {
        value: units.smu_value.clone(),
        destination: units.smu_destination.clone(),
    };
    let smus = &units.smus;
    let rows = unit_capacity_rows(units, caps, tt)?;
    let bench = bench_ranks(&units.unit_centres());
    let unit = solve_unit_problem(
        graph,
        units.value.clone(),
        horizon,
        rows,
        bench,
        None,
        settings,
    )?;
    let (period, lp, tbar) = expand_schedule(&unit, &units.smu_unit, tt);
    let blocks = BlockInput {
        coords: smus
            .cell
            .iter()
            .map(|&c| centre(c, smus.count, smus.origin, smus.size))
            .collect(),
        tonnes: smus.tonnes.clone(),
        attributes: smus.attributes.clone(),
    };
    assemble(
        blocks, horizon, dests, econ, period, lp, tbar, unit, caps, settings,
    )
}

#[cfg(test)]
mod tests {
    use minescheduling_core::{DestinationKind, UnitSettings};

    use super::*;
    use crate::dbs::schedule_openpit_dbs;

    fn dests() -> Vec<DestinationRule> {
        let rule = |name: &str, kind, attr: Option<&str>, price, proc| {
            DestinationRule::new(
                name.into(),
                kind,
                attr.map(String::from),
                0.9,
                price,
                proc,
                2.0,
            )
            .unwrap()
        };
        vec![
            rule("mill", DestinationKind::Mill, Some("cu"), 50.0, 12.0),
            rule("waste", DestinationKind::Waste, None, 0.0, 0.0),
        ]
    }

    /// A seeded lattice of 2 m SMUs with a rich core; `keep` selects the pit.
    fn smus(count: [usize; 3], keep: impl Fn([usize; 3]) -> bool) -> SmuInput {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let (mut cell, mut tonnes, mut cu) = (Vec::new(), Vec::new(), Vec::new());
        for c in 0..(count[0] * count[1] * count[2]) as u64 {
            let k = ijk(c, count);
            let (u, w) = (next(), next());
            if !keep(k) {
                continue;
            }
            let mid = (k[0] as f64 - 0.5 * count[0] as f64).abs() / count[0] as f64;
            cell.push(c);
            tonnes.push(20.0 + 2.0 * w);
            cu.push(if mid < 0.2 { 1.5 * u } else { 0.3 * u });
        }
        SmuInput {
            origin: [100.0, 200.0, 300.0],
            size: [2.0; 3],
            count,
            cell,
            tonnes,
            attributes: BTreeMap::from([("cu".to_string(), cu)]),
            values: None,
        }
    }

    /// One-bench 3 x 3 cone arcs on a lattice, z rising with the index.
    fn cone(count: [usize; 3]) -> Vec<(u64, u64)> {
        let [nx, ny, nz] = count;
        let mut arcs = Vec::new();
        for iz in 0..nz.saturating_sub(1) {
            for iy in 0..ny {
                for ix in 0..nx {
                    let i = ix + nx * (iy + ny * iz);
                    for jy in iy.saturating_sub(1)..(iy + 2).min(ny) {
                        for jx in ix.saturating_sub(1)..(ix + 2).min(nx) {
                            arcs.push((i as u64, (jx + nx * (jy + ny * (iz + 1))) as u64));
                        }
                    }
                }
            }
        }
        arcs
    }

    #[test]
    fn units_carry_the_routed_sums_of_their_smus_and_cut_units_keep_part() {
        // 11 x 9 x 7 SMUs in units of 5 x 5 x 5: the far units are cut by the lattice edge,
        // and a sloping shell cuts more.
        let count = [11, 9, 7];
        let input = smus(count, |k| k[2] + k[0] / 2 >= 3);
        let units = reblock_smus(input.clone(), [5, 5, 5], &dests()).unwrap();
        assert_eq!(units.unit_count, [3, 2, 2]);
        assert!(units.verify_balance().unwrap() <= 1e-9);
        let cu = &input.attributes["cu"];
        let dests = dests();
        for u in 0..units.num_units() {
            let members: Vec<usize> = (0..input.cell.len())
                .filter(|&i| units.smu_unit[i] as usize == u)
                .collect();
            assert!(!members.is_empty() && members.len() <= 125);
            let tonnes: f64 = members.iter().map(|&i| input.tonnes[i]).sum();
            assert!((units.tonnes[u] - tonnes).abs() <= 1e-9 * tonnes);
            // Mill tonnes are the SMUs that pay at the mill, not the unit at its mean grade.
            let (mut mill, mut metal, mut value) = (0.0, 0.0, 0.0);
            for &i in &members {
                let (m, w) = (
                    dests[0].value(input.tonnes[i], cu[i]),
                    dests[1].value(input.tonnes[i], 0.0),
                );
                if m > w {
                    mill += input.tonnes[i];
                    metal += input.tonnes[i] * cu[i];
                }
                value += m.max(w);
            }
            assert!((units.destination_tonnes[u * 2] - mill).abs() <= 1e-9 * tonnes);
            assert!((units.destination_metal[u * 2] - metal).abs() <= 1e-9 * metal.max(1.0));
            assert!((units.value[u] - value).abs() <= 1e-9 * value.abs().max(1.0));
        }
        let cut = (0..units.num_units())
            .filter(|&u| units.smu_unit.iter().filter(|&&k| k as usize == u).count() < 125)
            .count();
        assert!(cut > 0, "no unit is cut");
        // Some unit splits between the mill and the dump.
        assert!((0..units.num_units()).any(|u| {
            units.destination_tonnes[u * 2] > 0.0 && units.destination_tonnes[u * 2 + 1] > 0.0
        }));
        let back = ReblockedUnits::from_json(&units.to_json().unwrap()).unwrap();
        assert_eq!(back, units);
    }

    #[test]
    fn unit_size_one_gives_the_block_schedule() {
        let count = [6, 5, 4];
        let input = smus(count, |_| true);
        let n = input.cell.len();
        let lattice = cone(count);
        let horizon = Horizon::new(vec![1.0; 4], 0.1, None, None).unwrap();
        let total: f64 = input.tonnes.iter().sum();
        let caps = vec![
            CapacityLimit::new(
                "mining".into(),
                "total_tonnes".into(),
                vec![Some(0.3 * total); 4],
                None,
            )
            .unwrap(),
            CapacityLimit::new(
                "milling".into(),
                "destination_tonnes:mill".into(),
                vec![Some(0.1 * total); 4],
                None,
            )
            .unwrap(),
            CapacityLimit::new(
                "copper".into(),
                "metal:cu".into(),
                vec![Some(0.1 * total); 4],
                None,
            )
            .unwrap(),
        ];
        for exact_threshold in [0, 2000] {
            let settings = DbsSettings {
                engine: UnitSettings {
                    exact_threshold,
                    ..Default::default()
                },
                sinking_rate_benches_per_period: Some(2),
            };
            let units = reblock_smus(input.clone(), [1, 1, 1], &dests()).unwrap();
            assert_eq!(units.num_units(), n);
            let got =
                schedule_reblocked_units(&units, &lattice, &horizon, &caps, &settings).unwrap();
            let blocks = BlockInput {
                coords: input
                    .cell
                    .iter()
                    .map(|&c| centre(c, count, input.origin, input.size))
                    .collect(),
                tonnes: input.tonnes.clone(),
                attributes: input.attributes.clone(),
            };
            let arcs = lattice.iter().map(|&(i, j)| (i as u32, j as u32)).collect();
            let want =
                schedule_openpit_dbs(blocks, arcs, &horizon, &dests(), &caps, &settings).unwrap();
            assert_eq!(got, want);
            assert!(got.period.iter().any(|&p| p >= 0));
        }
    }

    #[test]
    fn caller_values_route_the_smus() {
        let count = [4, 4, 2];
        let mut input = smus(count, |_| true);
        let n = input.cell.len();
        // The mill pays on every second SMU only, whatever the grade.
        let values: Vec<f64> = (0..n)
            .flat_map(|i| [if i % 2 == 0 { 5.0 } else { -50.0 }, -1.0])
            .collect();
        input.values = Some(values);
        let units = reblock_smus(input, [2, 2, 2], &dests()).unwrap();
        assert!(units.caller_values && units.smus.values.is_none());
        for i in 0..n {
            assert_eq!(units.smu_destination[i], (i % 2) as u32);
            assert_eq!(units.smu_value[i], if i % 2 == 0 { 5.0 } else { -1.0 });
        }
        assert!(units.verify_balance().unwrap() <= 1e-9);
        let total: f64 = units.value.iter().sum();
        assert!((total - (n / 2) as f64 * 4.0).abs() < 1e-9);
    }

    #[test]
    fn arcs_follow_empty_cells_to_the_units_they_need() {
        // A column of three unit cells with the middle one outside the pit: the bottom unit
        // still needs the top one.
        let input = smus([1, 1, 3], |k| k[2] != 1);
        let units = reblock_smus(input, [1, 1, 1], &dests()).unwrap();
        assert_eq!(units.unit_cell, vec![0, 2]);
        assert_eq!(units.unit_arcs(&[(0, 1), (1, 2)]).unwrap(), vec![(0, 1)]);
        assert_eq!(units.unit_arcs(&[(0, 1)]).unwrap(), vec![]);
        assert!(units.unit_arcs(&[(0, 1), (1, 1)]).is_err());
        assert!(units.unit_arcs(&[(0, 3)]).is_err());
    }

    #[test]
    fn bad_input_is_named() {
        let input = smus([4, 4, 2], |_| true);
        let err = |s: SmuInput, f| reblock_smus(s, f, &dests()).unwrap_err().to_string();
        assert!(err(input.clone(), [0, 1, 1]).contains("factor"));
        let mut twice = input.clone();
        twice.cell[1] = twice.cell[0];
        assert!(err(twice, [2, 2, 2]).contains("share lattice cell"));
        let mut outside = input.clone();
        outside.cell[0] = 32;
        assert!(err(outside, [2, 2, 2]).contains("outside the lattice"));
        let mut short = input.clone();
        short.values = Some(vec![0.0; 3]);
        assert!(err(short, [2, 2, 2]).contains("values has 3 entries"));
        let mut tampered = reblock_smus(input, [2, 2, 2], &dests()).unwrap();
        tampered.tonnes[0] += 1.0;
        assert!(tampered.verify_balance().is_err());
    }

    #[test]
    fn parallel_csr_reblock_is_bit_identical_to_sequential() {
        // 32 x 32 x 20 = 20,480 SMUs (> PAR_SMU_THRESHOLD = 16,384) to exercise parallel CSR
        // accumulation, dense coarse bitset + LUT, and parallel verify_balance.
        let count = [32, 32, 20];
        let input = smus(count, |k| (k[0] + k[1] + k[2]) % 7 != 0);
        assert!(input.cell.len() >= PAR_SMU_THRESHOLD);
        let dests = dests();
        let units = reblock_smus(input.clone(), [2, 2, 2], &dests).unwrap();
        assert!(units.verify_balance().unwrap() <= 1e-12);
        // Re-accumulate sequentially in ascending SMU order and assert 0-ULP bit equality.
        let (nu, nd, na) = (units.num_units(), dests.len(), input.attributes.len());
        let cols: Vec<&[f64]> = input.attributes.values().map(Vec::as_slice).collect();
        let mut seq_t = vec![0.0; nu];
        let mut seq_v = vec![0.0; nu];
        let mut seq_dt = vec![0.0; nu * nd];
        let mut seq_dm = vec![0.0; nu * nd * na];
        for i in 0..units.num_smus() {
            let u = units.smu_unit[i] as usize;
            let k = u * nd + units.smu_destination[i] as usize;
            let t = input.tonnes[i];
            seq_t[u] += t;
            seq_v[u] += units.smu_value[i];
            seq_dt[k] += t;
            for (a, col) in cols.iter().enumerate() {
                seq_dm[k * na + a] += t * col[i];
            }
        }
        assert_eq!(units.tonnes, seq_t);
        assert_eq!(units.value, seq_v);
        assert_eq!(units.destination_tonnes, seq_dt);
        assert_eq!(units.destination_metal, seq_dm);
    }
}
