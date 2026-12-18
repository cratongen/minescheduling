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
use minescheduling_core::economics::{check_blocks, check_destinations};
use minescheduling_core::{
    BlockEconomics, CapacityLimit, DestinationRule, Horizon, PrecedenceGraph, Problem, Result,
    SchedulingError, SideRow, capacity_rows, evaluate_blocks, schedule_units,
};
use serde::{Deserialize, Serialize};

use crate::dbs::{
    BlockInput, DbsSettings, OpenPitSchedule, assemble, bench_ranks, earliest_from_bench,
};

fn invalid<T>(message: String) -> Result<T> {
    Err(SchedulingError::InvalidInput(message))
}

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

fn ijk(cell: u64, count: [usize; 3]) -> [usize; 3] {
    let (nx, ny) = (count[0] as u64, count[1] as u64);
    [
        (cell % nx) as usize,
        ((cell / nx) % ny) as usize,
        (cell / (nx * ny)) as usize,
    ]
}

fn centre(cell: u64, count: [usize; 3], origin: [f64; 3], size: [f64; 3]) -> [f64; 3] {
    let k = ijk(cell, count);
    [0, 1, 2].map(|a| origin[a] + (k[a] as f64 + 0.5) * size[a])
}

/// Destinations in tie-break order: waste first, then the list order.
pub fn tie_order(dests: &[DestinationRule]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..dests.len())
        .filter(|&d| !dests[d].kind.is_processing())
        .collect();
    order.extend((0..dests.len()).filter(|&d| dests[d].kind.is_processing()));
    order
}

/// Routes every SMU to the destination of highest caller-computed value.
fn route_values(
    dests: &[DestinationRule],
    tonnes: &[f64],
    values: &[f64],
) -> Result<BlockEconomics> {
    let (n, nd) = (tonnes.len(), dests.len());
    if values.len() != n * nd {
        return invalid(format!(
            "values has {} entries; expected {n} SMUs x {nd} destinations",
            values.len()
        ));
    }
    if let Some(k) = values.iter().position(|v| !v.is_finite()) {
        return invalid(format!(
            "the value of SMU {} at destination {:?} is not finite",
            k / nd,
            dests[k % nd].name
        ));
    }
    let order = tie_order(dests);
    let mut value = vec![0.0; n];
    let mut destination = vec![order[0] as u32; n];
    for i in 0..n {
        let mut best = f64::NEG_INFINITY;
        for &d in &order {
            let v = values[i * nd + d];
            if v > best {
                best = v;
                destination[i] = d as u32;
            }
        }
        value[i] = if tonnes[i] == 0.0 { 0.0 } else { best };
    }
    Ok(BlockEconomics { value, destination })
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
        return invalid("pass at least one SMU".into());
    }
    if smus.cell.len() != n {
        return invalid(format!(
            "cell has {} entries; tonnes has {n}",
            smus.cell.len()
        ));
    }
    if smus.count.contains(&0) || factor.contains(&0) {
        return invalid(format!(
            "count {:?} and factor {factor:?} must be at least 1 along every axis",
            smus.count
        ));
    }
    if smus.origin.iter().chain(&smus.size).any(|v| !v.is_finite())
        || smus.size.iter().any(|&s| s <= 0.0)
    {
        return invalid("origin must be finite and size positive".into());
    }
    let cells = smus
        .count
        .iter()
        .try_fold(1u64, |acc, &c| acc.checked_mul(c as u64))
        .ok_or_else(|| SchedulingError::InvalidInput("count overflows the cell index".into()))?;
    if let Some(i) = smus.cell.iter().position(|&c| c >= cells) {
        return invalid(format!(
            "cell[{i}] = {} is outside the lattice of {cells} cells",
            smus.cell[i]
        ));
    }
    let mut sorted = smus.cell.clone();
    sorted.sort_unstable();
    if let Some(w) = sorted.windows(2).find(|w| w[0] == w[1]) {
        return invalid(format!("two SMUs share lattice cell {}", w[0]));
    }
    drop(sorted);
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
    let lattice: Vec<u64> = smus
        .cell
        .iter()
        .map(|&c| {
            let k = ijk(c, smus.count);
            let u = [0, 1, 2].map(|a| (k[a] / factor[a]) as u64);
            u[0] + unit_count[0] as u64 * (u[1] + unit_count[1] as u64 * u[2])
        })
        .collect();
    let mut unit_cell = lattice.clone();
    unit_cell.sort_unstable();
    unit_cell.dedup();
    let nu = unit_cell.len();
    if nu > u32::MAX as usize {
        return invalid(format!(
            "{nu} units exceed the u32 node ids of a precedence graph"
        ));
    }
    let smu_unit: Vec<u32> = lattice
        .iter()
        .map(|c| unit_cell.binary_search(c).expect("unit exists") as u32)
        .collect();
    drop(lattice);

    let (nd, na) = (dests.len(), smus.attributes.len());
    let mut tonnes = vec![0.0; nu];
    let mut value = vec![0.0; nu];
    let mut destination_tonnes = vec![0.0; nu * nd];
    let mut destination_metal = vec![0.0; nu * nd * na];
    {
        let columns: Vec<&Vec<f64>> = smus.attributes.values().collect();
        for i in 0..n {
            let u = smu_unit[i] as usize;
            let k = u * nd + econ.destination[i] as usize;
            let t = smus.tonnes[i];
            tonnes[u] += t;
            value[u] += econ.value[i];
            destination_tonnes[k] += t;
            for (a, col) in columns.iter().enumerate() {
                destination_metal[k * na + a] += t * col[i];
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
        let columns: Vec<&Vec<f64>> = self.smus.attributes.values().collect();
        let na = columns.len();
        let sums = |k: usize| -> Vec<NeumaierSum> { (0..k).map(|_| NeumaierSum::new()).collect() };
        let (mut t, mut v, mut dt, mut dm) =
            (sums(nu), sums(nu), sums(nu * nd), sums(nu * nd * na));
        let mut scale = vec![0.0; nu];
        for i in 0..n {
            let u = self.smu_unit[i] as usize;
            let cell = ijk(self.smus.cell[i], self.smus.count);
            let unit = ijk(self.unit_cell[u], self.unit_count);
            if (0..3).any(|a| cell[a] / self.factor[a] != unit[a]) {
                return Err(fail(format!("SMU {i} lies outside the cell of unit {u}")));
            }
            let k = u * nd + self.smu_destination[i] as usize;
            let w = self.smus.tonnes[i];
            t[u].add(w);
            v[u].add(self.smu_value[i]);
            scale[u] += self.smu_value[i].abs();
            dt[k].add(w);
            for (a, col) in columns.iter().enumerate() {
                dm[k * na + a].add(w * col[i]);
            }
        }
        let mut worst: f64 = 0.0;
        let mut check = |what: &str, u: usize, got: f64, want: f64, scale: f64| -> Result<()> {
            let r = residual(got, want, scale);
            worst = worst.max(r);
            if r > 1e-9 {
                return Err(fail(format!(
                    "{what} of unit {u} is {got}; its SMUs sum to {want}"
                )));
            }
            Ok(())
        };
        for u in 0..nu {
            let tonnes = t[u].total();
            check("tonnes", u, self.tonnes[u], tonnes, tonnes)?;
            check("value", u, self.value[u], v[u].total(), scale[u])?;
            let mut routed = NeumaierSum::new();
            for d in 0..nd {
                let k = u * nd + d;
                let want = dt[k].total();
                routed.add(self.destination_tonnes[k]);
                check(
                    "destination tonnes",
                    u,
                    self.destination_tonnes[k],
                    want,
                    tonnes,
                )?;
                for a in 0..na {
                    let want = dm[k * na + a].total();
                    check("metal", u, self.destination_metal[k * na + a], want, want)?;
                }
            }
            check("routed tonnes", u, routed.total(), tonnes, tonnes)?;
        }
        Ok(worst)
    }

    /// Precedence arcs between units from arcs between cells of the unit lattice, where arc
    /// `(i, j)` means cell `i` needs cell `j` mined first.
    ///
    /// A cell that holds no SMU of the pit has nothing to mine, so an arc into it is followed
    /// to the units that cell needs: a unit keeps every unit a chain of empty cells leads to.
    pub fn unit_arcs(&self, lattice_arcs: &[(u64, u64)]) -> Result<Vec<(u32, u32)>> {
        let cells = self.unit_count.iter().map(|&c| c as u64).product::<u64>();
        if let Some(&(i, j)) = lattice_arcs.iter().find(|a| a.0 >= cells || a.1 >= cells) {
            return invalid(format!(
                "precedence arc ({i}, {j}) names a cell outside the unit lattice of {cells} cells"
            ));
        }
        let unit = |c: u64| self.unit_cell.binary_search(&c).ok().map(|u| u as u32);
        // Arcs that leave an empty cell, sorted by that cell.
        let mut empty: Vec<(u64, u64)> = lattice_arcs
            .iter()
            .filter(|a| unit(a.0).is_none())
            .copied()
            .collect();
        empty.sort_unstable();
        let needs = |c: u64| {
            let lo = empty.partition_point(|a| a.0 < c);
            let hi = empty.partition_point(|a| a.0 <= c);
            &empty[lo..hi]
        };
        // Units each empty cell leads to; None while the cell is on the stack.
        let mut reach: HashMap<u64, Option<Vec<u32>>> = HashMap::new();
        let mut out = Vec::with_capacity(lattice_arcs.len());
        for &(i, j) in lattice_arcs {
            let Some(ui) = unit(i) else { continue };
            if let Some(uj) = unit(j) {
                out.push((ui, uj));
                continue;
            }
            let mut stack = vec![j];
            while let Some(&c) = stack.last() {
                if matches!(reach.get(&c), Some(Some(_))) {
                    stack.pop();
                    continue;
                }
                reach.insert(c, None);
                let mut ready = true;
                for &(_, k) in needs(c) {
                    if unit(k).is_none() {
                        match reach.get(&k) {
                            Some(Some(_)) => {}
                            Some(None) => {
                                return invalid(format!(
                                    "precedence arcs form a cycle through unit-lattice cell {k}"
                                ));
                            }
                            None => {
                                stack.push(k);
                                ready = false;
                            }
                        }
                    }
                }
                if ready {
                    let mut units = Vec::new();
                    for &(_, k) in needs(c) {
                        match unit(k) {
                            Some(uk) => units.push(uk),
                            None => units.extend(reach[&k].as_ref().expect("resolved")),
                        }
                    }
                    units.sort_unstable();
                    units.dedup();
                    reach.insert(c, Some(units));
                    stack.pop();
                }
            }
            out.extend(
                reach[&j]
                    .as_ref()
                    .expect("resolved")
                    .iter()
                    .map(|&u| (ui, u)),
            );
        }
        out.sort_unstable();
        out.dedup();
        Ok(out)
    }

    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string(self)
            .map_err(|e| SchedulingError::InvalidInput(format!("units to_json: {e}")))
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let u: Self = serde_json::from_str(text)
            .map_err(|e| SchedulingError::InvalidInput(format!("units from_json: {e}")))?;
        let (n, nu, nd) = (u.smus.tonnes.len(), u.unit_cell.len(), u.destinations.len());
        let na = u.smus.attributes.len();
        let per_smu = [
            u.smus.cell.len(),
            u.smu_unit.len(),
            u.smu_destination.len(),
            u.smu_value.len(),
        ];
        if per_smu.iter().any(|&l| l != n)
            || u.smus.attributes.values().any(|c| c.len() != n)
            || u.tonnes.len() != nu
            || u.value.len() != nu
            || u.destination_tonnes.len() != nu * nd
            || u.destination_metal.len() != nu * nd * na
            || u.smu_unit.iter().any(|&k| k as usize >= nu)
            || u.smu_destination.iter().any(|&d| d as usize >= nd)
            || u.factor.contains(&0)
            || u.smus.count.contains(&0)
            || u.unit_count.contains(&0)
        {
            return invalid("units from_json: array lengths or indices disagree".into());
        }
        u.verify_balance()?;
        Ok(u)
    }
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
    let (n, nu, tt) = (units.num_smus(), units.num_units(), horizon.num_periods());
    let dests = &units.destinations;
    let graph = PrecedenceGraph::from_arcs(nu as u32, units.unit_arcs(lattice_arcs)?)?;
    let econ = BlockEconomics {
        value: units.smu_value.clone(),
        destination: units.smu_destination.clone(),
    };
    let smus = &units.smus;
    let rows: Vec<SideRow> = capacity_rows(caps, dests, &econ, &smus.tonnes, &smus.attributes, tt)?
        .into_iter()
        .map(|row| {
            let mut q = vec![0.0; nu];
            for i in 0..n {
                q[units.smu_unit[i] as usize] += row.q[i];
            }
            SideRow { q, ..row }
        })
        .collect();
    let bench = bench_ranks(&units.unit_centres());
    let earliest = earliest_from_bench(&bench, settings.sinking_rate_benches_per_period)?;
    let problem = Problem::new(
        graph,
        units.value.clone(),
        horizon.economic_df.clone(),
        rows,
        earliest,
        bench,
    )?
    .restrict_to_ultimate_pit()?;
    let unit = schedule_units(&problem, &settings.engine)?;

    let mut period = Vec::with_capacity(n);
    let mut lp = Vec::with_capacity(n * tt);
    let mut tbar = Vec::with_capacity(n);
    for &u in &units.smu_unit {
        let u = u as usize;
        period.push(unit.period[u]);
        lp.extend_from_slice(&unit.y_lp[u * tt..(u + 1) * tt]);
        tbar.push(unit.tbar[u]);
    }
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
        blocks, horizon, dests, &econ, period, lp, tbar, &unit, caps, settings,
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
}
