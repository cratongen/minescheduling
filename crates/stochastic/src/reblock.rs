//! Realizations on the SMUs of reblocked units, summed into the units.
//!
//! Realizations can cover a subset of the SMUs; the rest keep their deterministic attributes
//! in every scenario. Chunks of SMU realizations pass through [`RealizationAggregator`] once:
//! each SMU is routed to its best destination in each scenario, and its tonnes, attribute mass
//! and value are added to its unit. Only the unit sums stay in memory. The scheduler reads them
//! as routed units (see [`RoutedView`]).

use mineplanning_core::NeumaierSum;
use minescheduling_core::economics::tie_order;
use minescheduling_core::error::{check_finite, check_nonneg, invalid};
use minescheduling_core::memory::ensure_budget;
use minescheduling_core::{Horizon, Result, SchedulingError, impl_json};
use minescheduling_openpit::reblock::ReblockedUnits;
use serde::{Deserialize, Serialize};

use crate::model::{DestinationStage, PeriodCvar, TargetRow};
use crate::schedule::{StochasticSchedule, StochasticSettings, schedule_stochastic};
use crate::store::{ChunkedRealizationSource, RealizationChunkView, RoutedView};

/// Realizations of some SMUs. Arrays are SMU-major: SMU `k` of the chunk in scenario `s`
/// sits at `k * S + s`.
#[derive(Clone, Copy, Debug)]
pub struct SmuChunkView<'a> {
    /// Index of each SMU among the SMUs of the reblocked units.
    pub smu: &'a [u64],
    /// One slice per realized attribute, in the aggregator's attribute order.
    pub attributes: &'a [&'a [f64]],
    /// Caller-computed value at each destination, at `(k * S + s) * D + d`.
    pub values: Option<&'a [f64]>,
}

/// Unit sums of the routed SMUs in every scenario, and the totals over the SMUs they must
/// balance against.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnitRealizations {
    pub num_units: usize,
    pub num_scenarios: usize,
    pub num_destinations: usize,
    /// Every attribute of the units, realized or not, in name order.
    pub attribute_names: Vec<String>,
    /// SMUs that came with realizations.
    pub realized_smus: usize,
    /// Tonnes of unit `u` to destination `d` in scenario `s`, at `(u * S + s) * D + d`.
    pub tonnes: Vec<f64>,
    /// Tonnes times attribute `a`, at `((u * S + s) * D + d) * A + a`.
    pub metal: Vec<f64>,
    /// Undiscounted value, at `u * S + s`.
    pub value: Vec<f64>,
    /// Sums over the SMUs, one by one, per scenario: tonnes at `s * D + d`, attribute mass
    /// at `(s * D + d) * A + a`, value and absolute value at `s`.
    pub smu_tonnes: Vec<f64>,
    pub smu_metal: Vec<f64>,
    pub smu_value: Vec<f64>,
    pub smu_abs_value: Vec<f64>,
}

/// Sums chunks of SMU realizations into [`UnitRealizations`].
pub struct RealizationAggregator<'a> {
    units: &'a ReblockedUnits,
    /// Deterministic column of each unit attribute.
    columns: Vec<&'a [f64]>,
    /// Slot of each unit attribute in the chunks; None for a deterministic attribute.
    slot: Vec<Option<usize>>,
    num_realized: usize,
    order: Vec<usize>,
    /// Metal attribute of each destination among the unit attributes.
    dest_attr: Vec<Option<usize>>,
    covered: Vec<bool>,
    smu_tonnes: Vec<NeumaierSum>,
    smu_metal: Vec<NeumaierSum>,
    smu_value: Vec<NeumaierSum>,
    smu_abs_value: Vec<NeumaierSum>,
    out: UnitRealizations,
}

fn sums(k: usize) -> Vec<NeumaierSum> {
    (0..k).map(|_| NeumaierSum::new()).collect()
}

impl<'a> RealizationAggregator<'a> {
    /// `realized` names the attributes the chunks carry, in chunk order; each must be an
    /// attribute of the units. Fails before allocating when the unit sums exceed the budget.
    pub fn new(
        units: &'a ReblockedUnits,
        realized: &[String],
        num_scenarios: usize,
        max_memory_bytes: Option<u64>,
    ) -> Result<Self> {
        if num_scenarios == 0 {
            return Err(invalid("num_scenarios must be at least 1"));
        }
        let names = units.attribute_names();
        for (k, name) in realized.iter().enumerate() {
            if !names.contains(name) {
                return Err(SchedulingError::MissingColumn(format!(
                    "realized attribute {name:?} is not an attribute of the SMUs ({names:?}); the SMUs without realizations need its deterministic value"
                )));
            }
            if realized[..k].contains(name) {
                return Err(invalid(format!(
                    "realized attribute {name:?} appears twice"
                )));
            }
        }
        let (nu, n, s) = (units.num_units(), units.num_smus(), num_scenarios);
        let (nd, na) = (units.destinations.len(), names.len());
        let cells = nu
            .checked_mul(s)
            .and_then(|c| c.checked_mul(nd * (na + 1) + 1))
            .ok_or_else(|| invalid("units x scenarios x destinations overflows"))?;
        ensure_budget(
            cells as u64 * 8 + n as u64 + (nu * (nd * (na + 1) + 1)) as u64 * 8,
            max_memory_bytes,
            "the unit sums of the realizations",
        )?;
        let dest_attr = units
            .destinations
            .iter()
            .map(|d| {
                d.metal_attribute.as_ref().map(|a| {
                    names
                        .iter()
                        .position(|x| x == a)
                        .expect("checked at reblock")
                })
            })
            .collect();
        Ok(Self {
            units,
            columns: units.smus.attributes.values().map(Vec::as_slice).collect(),
            slot: names
                .iter()
                .map(|x| realized.iter().position(|r| r == x))
                .collect(),
            num_realized: realized.len(),
            order: tie_order(&units.destinations),
            dest_attr,
            covered: vec![false; n],
            smu_tonnes: sums(s * nd),
            smu_metal: sums(s * nd * na),
            smu_value: sums(s),
            smu_abs_value: sums(s),
            out: UnitRealizations {
                num_units: nu,
                num_scenarios: s,
                num_destinations: nd,
                attribute_names: names,
                realized_smus: 0,
                tonnes: vec![0.0; nu * s * nd],
                metal: vec![0.0; nu * s * nd * na],
                value: vec![0.0; nu * s],
                smu_tonnes: Vec::new(),
                smu_metal: Vec::new(),
                smu_value: Vec::new(),
                smu_abs_value: Vec::new(),
            },
        })
    }

    /// Routes the SMUs of one chunk in every scenario and adds them to their units.
    pub fn add(&mut self, chunk: SmuChunkView<'_>) -> Result<()> {
        let units = self.units;
        let (s, nd, na) = (
            self.out.num_scenarios,
            self.out.num_destinations,
            self.columns.len(),
        );
        let k = chunk.smu.len();
        if chunk.attributes.len() != self.num_realized
            || chunk.attributes.iter().any(|a| a.len() != k * s)
        {
            return Err(invalid(format!(
                "a realization chunk needs {} attribute arrays of {k} SMUs x {s} scenarios",
                self.num_realized
            )));
        }
        match chunk.values {
            Some(v) if !units.caller_values => {
                let _ = v;
                return Err(invalid(
                    "the chunk carries values but the units were reblocked from the destination rules; pass values to both or to neither",
                ));
            }
            None if units.caller_values => {
                return Err(invalid(
                    "the units were reblocked with caller-computed values, so every realization chunk needs values too",
                ));
            }
            Some(v) if v.len() != k * s * nd => {
                return Err(invalid(format!(
                    "chunk values have {} entries; expected {k} SMUs x {s} scenarios x {nd} destinations",
                    v.len()
                )));
            }
            _ => {}
        }
        let dests = &units.destinations;
        let mut grade = vec![0.0; na];
        for (row, &smu) in chunk.smu.iter().enumerate() {
            let i = smu as usize;
            if smu >= self.covered.len() as u64 {
                return Err(invalid(format!(
                    "a realization chunk names SMU {smu}; there are {} SMUs",
                    self.covered.len()
                )));
            }
            if std::mem::replace(&mut self.covered[i], true) {
                return Err(invalid(format!("SMU {smu} has realizations in two chunks")));
            }
            let u = units.smu_unit[i] as usize;
            let t = units.smus.tonnes[i];
            for sc in 0..s {
                let at = row * s + sc;
                for a in 0..na {
                    grade[a] = match self.slot[a] {
                        None if t == 0.0 => 0.0,
                        None => self.columns[a][i],
                        Some(_) if t == 0.0 => 0.0,
                        Some(q) => {
                            let g = chunk.attributes[q][at];
                            check_nonneg(
                                g,
                                &format!(
                                    "attribute {:?} of SMU {smu} in scenario {sc}",
                                    self.out.attribute_names[a]
                                ),
                            )?;
                            g
                        }
                    };
                }
                let mut best = f64::NEG_INFINITY;
                let mut to = self.order[0];
                for &d in &self.order {
                    let v = match chunk.values {
                        Some(values) => {
                            let v = values[at * nd + d];
                            check_finite(
                                v,
                                &format!(
                                    "the value of SMU {smu} in scenario {sc} at destination {:?}",
                                    dests[d].name
                                ),
                            )?;
                            v
                        }
                        None if t == 0.0 => 0.0,
                        None => dests[d].value(t, self.dest_attr[d].map_or(0.0, |a| grade[a])),
                    };
                    if v > best {
                        best = v;
                        to = d;
                    }
                }
                let v = if t == 0.0 { 0.0 } else { best };
                let cell = (u * s + sc) * nd + to;
                self.out.tonnes[cell] += t;
                self.out.value[u * s + sc] += v;
                self.smu_tonnes[sc * nd + to].add(t);
                self.smu_value[sc].add(v);
                self.smu_abs_value[sc].add(v.abs());
                for a in 0..na {
                    self.out.metal[cell * na + a] += t * grade[a];
                    self.smu_metal[(sc * nd + to) * na + a].add(t * grade[a]);
                }
            }
        }
        self.out.realized_smus += k;
        Ok(())
    }

    /// Adds the SMUs without realizations to every scenario, at their deterministic
    /// destination and value, and checks the balance.
    pub fn finish(mut self) -> Result<UnitRealizations> {
        let units = self.units;
        let (s, nd, na) = (
            self.out.num_scenarios,
            self.out.num_destinations,
            self.columns.len(),
        );
        let nu = units.num_units();
        let mut tonnes = vec![0.0; nu * nd];
        let mut metal = vec![0.0; nu * nd * na];
        let mut value = vec![0.0; nu];
        let (mut st, mut sm) = (sums(nd), sums(nd * na));
        let (mut sv, mut sabs) = (NeumaierSum::new(), NeumaierSum::new());
        for i in (0..units.num_smus()).filter(|&i| !self.covered[i]) {
            let (u, d) = (
                units.smu_unit[i] as usize,
                units.smu_destination[i] as usize,
            );
            let (t, v) = (units.smus.tonnes[i], units.smu_value[i]);
            tonnes[u * nd + d] += t;
            value[u] += v;
            st[d].add(t);
            sv.add(v);
            sabs.add(v.abs());
            for a in 0..na {
                let mass = if t == 0.0 {
                    0.0
                } else {
                    t * self.columns[a][i]
                };
                metal[(u * nd + d) * na + a] += mass;
                sm[d * na + a].add(mass);
            }
        }
        for u in 0..nu {
            for sc in 0..s {
                self.out.value[u * s + sc] += value[u];
                for d in 0..nd {
                    let cell = (u * s + sc) * nd + d;
                    self.out.tonnes[cell] += tonnes[u * nd + d];
                    for a in 0..na {
                        self.out.metal[cell * na + a] += metal[(u * nd + d) * na + a];
                    }
                }
            }
        }
        for sc in 0..s {
            self.smu_value[sc].add(sv.total());
            self.smu_abs_value[sc].add(sabs.total());
            for d in 0..nd {
                self.smu_tonnes[sc * nd + d].add(st[d].total());
                for a in 0..na {
                    self.smu_metal[(sc * nd + d) * na + a].add(sm[d * na + a].total());
                }
            }
        }
        let total = |v: Vec<NeumaierSum>| v.into_iter().map(NeumaierSum::total).collect();
        self.out.smu_tonnes = total(self.smu_tonnes);
        self.out.smu_metal = total(self.smu_metal);
        self.out.smu_value = total(self.smu_value);
        self.out.smu_abs_value = total(self.smu_abs_value);
        self.out.verify_balance()?;
        Ok(self.out)
    }
}

impl UnitRealizations {
    /// Checks, in every scenario, that the tonnes and the attribute mass at each destination
    /// and the value summed over the units equal the sums over the SMUs within `1e-9`
    /// relative (the value against the sum of absolute SMU values). Returns the largest
    /// residual.
    pub fn verify_balance(&self) -> Result<f64> {
        let (nu, s, nd) = (self.num_units, self.num_scenarios, self.num_destinations);
        let na = self.attribute_names.len();
        let mut worst: f64 = 0.0;
        let mut check = |what: String, got: f64, want: f64, scale: f64| -> Result<()> {
            if !got.is_finite() || !want.is_finite() || !scale.is_finite() {
                return Err(SchedulingError::SolverError(format!(
                    "reblock balance: {what} is non-finite ({got} over the units, {want} over the SMUs)"
                )));
            }
            let r = (got - want).abs() / scale.abs().max(1.0);
            if !r.is_finite() || r > 1e-9 {
                return Err(SchedulingError::SolverError(format!(
                    "reblock balance: {what} is {got} over the units and {want} over the SMUs"
                )));
            }
            worst = worst.max(r);
            Ok(())
        };
        let sum_u = |f: &dyn Fn(usize) -> f64| {
            let mut acc = NeumaierSum::new();
            for u in 0..nu {
                acc.add(f(u));
            }
            acc.total()
        };
        for sc in 0..s {
            check(
                format!("the value in scenario {sc}"),
                sum_u(&|u| self.value[u * s + sc]),
                self.smu_value[sc],
                self.smu_abs_value[sc],
            )?;
            for d in 0..nd {
                let want = self.smu_tonnes[sc * nd + d];
                check(
                    format!("tonnes to destination {d} in scenario {sc}"),
                    sum_u(&|u| self.tonnes[(u * s + sc) * nd + d]),
                    want,
                    want,
                )?;
                for a in 0..na {
                    let want = self.smu_metal[(sc * nd + d) * na + a];
                    check(
                        format!(
                            "{:?} mass to destination {d} in scenario {sc}",
                            self.attribute_names[a]
                        ),
                        sum_u(&|u| self.metal[((u * s + sc) * nd + d) * na + a]),
                        want,
                        want,
                    )?;
                }
            }
        }
        Ok(worst)
    }

    fn check_json(&self) -> Result<()> {
        let (cells, na) = (
            self.num_units * self.num_scenarios * self.num_destinations,
            self.attribute_names.len(),
        );
        let per_scenario = self.num_scenarios * self.num_destinations;
        if self.tonnes.len() != cells
            || self.metal.len() != cells * na
            || self.value.len() != self.num_units * self.num_scenarios
            || self.smu_tonnes.len() != per_scenario
            || self.smu_metal.len() != per_scenario * na
            || self.smu_value.len() != self.num_scenarios
            || self.smu_abs_value.len() != self.num_scenarios
        {
            return Err(invalid("realizations from_json: array lengths disagree"));
        }
        self.verify_balance()?;
        Ok(())
    }
}

impl_json!(
    UnitRealizations,
    "realizations",
    UnitRealizations::check_json
);

impl ChunkedRealizationSource for UnitRealizations {
    fn num_units(&self) -> usize {
        self.num_units
    }

    fn num_scenarios(&self) -> usize {
        self.num_scenarios
    }

    fn attribute_names(&self) -> &[String] {
        &self.attribute_names
    }

    fn for_each_chunk(
        &self,
        chunk_units: usize,
        f: &mut dyn FnMut(RealizationChunkView<'_>) -> Result<()>,
    ) -> Result<()> {
        let (n, s, nd) = (self.num_units, self.num_scenarios, self.num_destinations);
        let na = self.attribute_names.len();
        let step = chunk_units.max(1);
        let mut tonnes = Vec::new();
        let mut grades: Vec<Vec<f64>> = vec![Vec::new(); na];
        let mut first = 0;
        while first < n {
            let end = (first + step).min(n);
            // Unit totals and mean grades, for the steps that do not read the routing.
            tonnes.clear();
            grades.iter_mut().for_each(Vec::clear);
            for cell in first * s..end * s {
                let t: f64 = self.tonnes[cell * nd..(cell + 1) * nd].iter().sum();
                tonnes.push(t);
                for (a, g) in grades.iter_mut().enumerate() {
                    let mass: f64 = (0..nd).map(|d| self.metal[(cell * nd + d) * na + a]).sum();
                    g.push(if t > 0.0 { mass / t } else { 0.0 });
                }
            }
            let slices: Vec<&[f64]> = grades.iter().map(Vec::as_slice).collect();
            f(RealizationChunkView {
                first_unit: first,
                num_units: end - first,
                num_scenarios: s,
                tonnes: &tonnes,
                attributes: &slices,
                domains: None,
                routed: Some(RoutedView {
                    tonnes: &self.tonnes[first * s * nd..end * s * nd],
                    metal: &self.metal[first * s * nd * na..end * s * nd * na],
                    value: &self.value[first * s..end * s],
                }),
            })?;
            first = end;
        }
        Ok(())
    }
}

/// Two-stage stochastic schedule of reblocked units: the extraction period of each unit is
/// shared by every scenario, and each SMU goes to its own best destination in each scenario.
///
/// `lattice_arcs` are arcs between cells of the unit lattice (see
/// [`ReblockedUnits::unit_arcs`]). The schedule is indexed by unit; `units.smu_unit` maps it
/// back to the SMUs.
pub fn schedule_reblocked_stochastic(
    units: &ReblockedUnits,
    realizations: &UnitRealizations,
    lattice_arcs: &[(u64, u64)],
    scenario_probabilities: Option<&[f64]>,
    horizon: &Horizon,
    rows: &[TargetRow],
    period_cvar: Option<PeriodCvar>,
    settings: &StochasticSettings,
) -> Result<StochasticSchedule> {
    if realizations.num_units != units.num_units()
        || realizations.num_destinations != units.destinations.len()
        || realizations.attribute_names != units.attribute_names()
    {
        return Err(invalid(
            "the realizations were not aggregated on these units",
        ));
    }
    schedule_stochastic(
        realizations,
        scenario_probabilities,
        &units.unit_arcs(lattice_arcs)?,
        None,
        horizon,
        &units.destinations,
        rows,
        &[],
        period_cvar,
        DestinationStage::Recourse,
        &Default::default(),
        None,
        &[],
        settings,
    )
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use minescheduling_core::{DestinationKind, DestinationRule};
    use minescheduling_openpit::reblock::{SmuInput, reblock_smus};

    use super::*;
    use crate::store::DenseRealizations;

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

    /// A uniform draw in [0, 1) from a counter (SplitMix64).
    fn uniform(k: u64) -> f64 {
        let mut z = k.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn smus(count: [usize; 3]) -> SmuInput {
        let n = count[0] * count[1] * count[2];
        SmuInput {
            origin: [0.0; 3],
            size: [2.0; 3],
            count,
            cell: (0..n as u64).collect(),
            tonnes: (0..n as u64).map(|i| 20.0 + 2.0 * uniform(3 * i)).collect(),
            attributes: BTreeMap::from([
                (
                    "cu".to_string(),
                    (0..n as u64).map(|i| 0.8 * uniform(3 * i + 1)).collect(),
                ),
                (
                    "hours".to_string(),
                    (0..n as u64).map(|i| 0.05 * uniform(3 * i + 2)).collect(),
                ),
            ]),
            values: None,
        }
    }

    /// Copper of SMU `i` in scenario `sc`: the deterministic grade times a seeded factor.
    fn realized(units: &ReblockedUnits, i: usize, sc: usize, s: usize) -> f64 {
        units.smus.attributes["cu"][i] * (0.4 + 1.2 * uniform(1_000_003 + (i * s + sc) as u64))
    }

    /// Sums the chunks `parts` of SMU indices with realized copper.
    fn aggregate(units: &ReblockedUnits, s: usize, parts: &[Vec<u64>]) -> UnitRealizations {
        let mut agg = RealizationAggregator::new(units, &["cu".to_string()], s, None).unwrap();
        for smu in parts {
            let cu: Vec<f64> = smu
                .iter()
                .flat_map(|&i| (0..s).map(move |sc| realized(units, i as usize, sc, s)))
                .collect();
            agg.add(SmuChunkView {
                smu,
                attributes: &[&cu],
                values: None,
            })
            .unwrap();
        }
        agg.finish().unwrap()
    }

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

    /// One row of every kind, sized on `total` tonnes over `tt` periods.
    fn rows(tt: usize, total: f64) -> Vec<TargetRow> {
        let per = total / tt as f64;
        let row = |name: &str, kind: &str, lower: Option<f64>, upper: Option<f64>| {
            TargetRow::new(
                name.into(),
                kind.into(),
                lower.map(|l| vec![Some(l); tt]),
                upper.map(|u| vec![Some(u); tt]),
                Some(3.0),
                Some(2.0),
                None,
                false,
            )
            .unwrap()
        };
        vec![
            row("mining", "total_tonnes", None, Some(0.7 * per)),
            row("ore", "ore_tonnes:mill", Some(0.1 * per), Some(0.3 * per)),
            row("metal", "metal:cu", None, Some(0.1 * per)),
            row("head", "grade:mill:cu", Some(0.5), None),
            row("hours", "attribute:hours", None, Some(0.02 * per)),
            row(
                "mill_hours",
                "attribute:hours:mill",
                None,
                Some(0.004 * per),
            ),
        ]
    }

    #[test]
    fn unit_sums_balance_against_the_smus_in_every_scenario() {
        let (s, units) = (
            4,
            reblock_smus(smus([10, 8, 6]), [4, 3, 4], &dests()).unwrap(),
        );
        let n = units.num_smus();
        // Two SMUs in three carry realizations; the rest are deterministic.
        let some: Vec<u64> = (0..n as u64).filter(|i| i % 3 != 0).collect();
        let whole = aggregate(&units, s, std::slice::from_ref(&some));
        let split = aggregate(
            &units,
            s,
            &[
                some[..7].to_vec(),
                some[7..100].to_vec(),
                some[100..].to_vec(),
            ],
        );
        assert_eq!(whole, split);
        assert_eq!(whole.realized_smus, some.len());
        assert!(whole.verify_balance().unwrap() <= 1e-9);
        assert_eq!(
            UnitRealizations::from_json(&whole.to_json().unwrap()).unwrap(),
            whole
        );

        let dests = dests();
        let (nu, nd, na) = (units.num_units(), 2, 2);
        for sc in 0..s {
            let mut tonnes = vec![0.0; nu * nd];
            let mut metal = vec![0.0; nu * nd * na];
            let mut value = vec![0.0; nu];
            for i in 0..n {
                let cu = if i % 3 != 0 {
                    realized(&units, i, sc, s)
                } else {
                    units.smus.attributes["cu"][i]
                };
                let t = units.smus.tonnes[i];
                let (mill, waste) = (dests[0].value(t, cu), dests[1].value(t, 0.0));
                let d = usize::from(mill <= waste);
                let k = units.smu_unit[i] as usize * nd + d;
                tonnes[k] += t;
                metal[k * na] += t * cu;
                metal[k * na + 1] += t * units.smus.attributes["hours"][i];
                value[units.smu_unit[i] as usize] += mill.max(waste);
            }
            let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0);
            for u in 0..nu {
                assert!(close(whole.value[u * s + sc], value[u]));
                for d in 0..nd {
                    let k = (u * s + sc) * nd + d;
                    assert!(close(whole.tonnes[k], tonnes[u * nd + d]));
                    for a in 0..na {
                        assert!(close(whole.metal[k * na + a], metal[(u * nd + d) * na + a]));
                    }
                }
            }
        }
        // The scenarios differ, and some unit feeds both destinations.
        assert!(whole.smu_value.windows(2).any(|w| w[0] != w[1]));
        assert!((0..nu * s).any(|k| whole.tonnes[k * nd] > 0.0 && whole.tonnes[k * nd + 1] > 0.0));

        let mut tampered = whole.clone();
        tampered.tonnes[0] += 1.0;
        assert!(tampered.verify_balance().is_err());
    }

    #[test]
    fn unit_size_one_gives_the_schedule_of_the_dense_realizations() {
        let (s, tt, count) = (5, 3, [5, 4, 3]);
        let units = reblock_smus(smus(count), [1, 1, 1], &dests()).unwrap();
        let n = units.num_smus();
        let all: Vec<u64> = (0..n as u64).collect();
        let reals = aggregate(&units, s, &[all]);
        let cu: Vec<f64> = (0..n * s)
            .map(|k| realized(&units, k / s, k % s, s))
            .collect();
        let hours: Vec<f64> = (0..n * s)
            .map(|k| units.smus.attributes["hours"][k / s])
            .collect();
        let dense = DenseRealizations::new(
            n,
            s,
            &units.smus.tonnes,
            vec![("cu".into(), &cu), ("hours".into(), &hours)],
            None,
        )
        .unwrap();
        let lattice = cone(count);
        let arcs: Vec<(u32, u32)> = lattice.iter().map(|&(i, j)| (i as u32, j as u32)).collect();
        let horizon = Horizon::new(vec![1.0; tt], 0.1, Some(0.2), None).unwrap();
        let rows = rows(tt, units.tonnes.iter().sum());
        for (exact_threshold, cvar) in [
            (0, None),
            (2000, Some(PeriodCvar::new(0.4, 0.3, None).unwrap())),
        ] {
            let settings = StochasticSettings {
                exact_threshold,
                ..Default::default()
            };
            let got = schedule_reblocked_stochastic(
                &units,
                &reals,
                &lattice,
                None,
                &horizon,
                &rows,
                cvar.clone(),
                &settings,
            )
            .unwrap();
            let want = schedule_stochastic(
                &dense,
                None,
                &arcs,
                None,
                &horizon,
                &dests(),
                &rows,
                &[],
                cvar,
                DestinationStage::Recourse,
                &BTreeMap::new(),
                None,
                &[],
                &settings,
            )
            .unwrap();
            assert!(got.period.iter().any(|&p| p >= 0));
            assert_eq!(got.period, want.period);
            assert_eq!(got.destination, want.destination);
            assert_eq!(got.objective, want.objective);
            assert_eq!(got.lp_upper_bound, want.lp_upper_bound);
            assert_eq!(got.period_cash_flow, want.period_cash_flow);
            assert_eq!(got.mined_tonnes, want.mined_tonnes);
            assert_eq!(got.destination_tonnes, want.destination_tonnes);
            assert_eq!(got.destination_metal, want.destination_metal);
            assert_eq!((&got.row_a, &got.row_b), (&want.row_a, &want.row_b));
            assert_eq!(got.surplus, want.surplus);
            assert_eq!(got.shortfall, want.shortfall);
            got.verify().unwrap();
        }
    }

    #[test]
    fn the_report_sums_the_smus_of_the_units_mined_in_each_period() {
        let (s, tt, count, factor) = (4, 3, [8, 6, 6], [2, 2, 2]);
        let units = reblock_smus(smus(count), factor, &dests()).unwrap();
        let n = units.num_smus();
        let some: Vec<u64> = (0..n as u64).filter(|i| i % 4 != 1).collect();
        let reals = aggregate(&units, s, &[some]);
        let lattice = cone(units.unit_count);
        let horizon = Horizon::new(vec![1.0; tt], 0.1, None, None).unwrap();
        let rows = rows(tt, units.tonnes.iter().sum());
        let res = schedule_reblocked_stochastic(
            &units,
            &reals,
            &lattice,
            None,
            &horizon,
            &rows,
            None,
            &StochasticSettings::default(),
        )
        .unwrap();
        res.verify().unwrap();
        assert_eq!(res.num_units, units.num_units());
        for &(i, j) in &units.unit_arcs(&lattice).unwrap() {
            let (pi, pj) = (res.period[i as usize], res.period[j as usize]);
            assert!(pi < 0 || (0..=pi).contains(&pj));
        }
        let dests = dests();
        let (mut tonnes, mut metal) = (vec![0.0; 2 * tt * s], vec![0.0; 2 * tt * s]);
        for i in 0..n {
            let p = res.period[units.smu_unit[i] as usize];
            if p < 0 {
                continue;
            }
            for sc in 0..s {
                let cu = if i % 4 != 1 {
                    realized(&units, i, sc, s)
                } else {
                    units.smus.attributes["cu"][i]
                };
                let t = units.smus.tonnes[i];
                let d = usize::from(dests[0].value(t, cu) <= dests[1].value(t, 0.0));
                tonnes[(d * tt + p as usize) * s + sc] += t;
                if d == 0 {
                    metal[(p as usize) * s + sc] += t * cu;
                }
            }
        }
        assert!(tonnes.iter().any(|&t| t > 0.0));
        for k in 0..2 * tt * s {
            assert!((res.destination_tonnes[k] - tonnes[k]).abs() <= 1e-9 * tonnes[k].max(1.0));
            assert!((res.destination_metal[k] - metal[k]).abs() <= 1e-9 * metal[k].max(1.0));
        }
    }

    #[test]
    fn bad_chunks_and_unsupported_options_are_named() {
        let units = reblock_smus(smus([4, 4, 2]), [2, 2, 2], &dests()).unwrap();
        let names = ["cu".to_string()];
        let new = || RealizationAggregator::new(&units, &names, 2, None).unwrap();
        let err = |r: Result<()>| r.unwrap_err().to_string();
        let cu = [0.1, 0.2];
        let chunk = |smu: &'static [u64]| SmuChunkView {
            smu,
            attributes: &[&[0.1, 0.2]],
            values: None,
        };
        let mut agg = new();
        agg.add(chunk(&[3])).unwrap();
        assert!(err(agg.add(chunk(&[3]))).contains("two chunks"));
        assert!(err(new().add(chunk(&[32]))).contains("names SMU 32"));
        assert!(
            err(new().add(SmuChunkView {
                smu: &[0],
                attributes: &[&cu],
                values: Some(&[0.0; 4]),
            }))
            .contains("pass values to both")
        );
        assert!(
            err(new().add(SmuChunkView {
                smu: &[0],
                attributes: &[&[0.1, f64::NAN]],
                values: None,
            }))
            .contains("must be finite")
        );
        assert!(RealizationAggregator::new(&units, &["au".to_string()], 2, None).is_err());
        assert!(RealizationAggregator::new(&units, &names, 2, Some(8)).is_err());

        // Units reblocked with caller values need values in the chunks too.
        let mut valued = smus([4, 4, 2]);
        valued.values = Some(
            (0..64)
                .map(|k| if k % 2 == 0 { 1.0 } else { -1.0 })
                .collect(),
        );
        let valued = reblock_smus(valued, [2, 2, 2], &dests()).unwrap();
        let mut agg = RealizationAggregator::new(&valued, &names, 2, None).unwrap();
        assert!(err(agg.add(chunk(&[0]))).contains("needs values too"));
        // The mill pays in the first scenario and the dump in the second.
        agg.add(SmuChunkView {
            smu: &[0],
            attributes: &[&cu],
            values: Some(&[7.0, -1.0, -9.0, -1.0]),
        })
        .unwrap();
        let reals = agg.finish().unwrap();
        // Every other SMU of the unit pays at the mill in both scenarios.
        let (t, unit) = (valued.smus.tonnes[0], valued.tonnes[0]);
        for (got, want) in reals.tonnes[..4].iter().zip([unit, 0.0, unit - t, t]) {
            assert!((got - want).abs() < 1e-9, "{got} vs {want}");
        }
        assert!((reals.value[0] - reals.value[1] - 8.0).abs() < 1e-9);

        // A routed source takes recourse routing only, and no scenario subset.
        let reals = aggregate(&units, 2, &[vec![0, 1]]);
        let horizon = Horizon::new(vec![1.0; 2], 0.1, None, None).unwrap();
        let run = |stage, scenarios: Option<&[usize]>| {
            schedule_stochastic(
                &reals,
                None,
                &[],
                None,
                &horizon,
                &dests(),
                &[],
                &[],
                None,
                stage,
                &BTreeMap::new(),
                scenarios,
                &[],
                &StochasticSettings::default(),
            )
        };
        assert!(run(DestinationStage::Recourse, None).is_ok());
        let e = run(DestinationStage::FirstStage, None)
            .unwrap_err()
            .to_string();
        assert!(e.contains("routed per SMU"), "{e}");
        let e = run(DestinationStage::Recourse, Some(&[0]))
            .unwrap_err()
            .to_string();
        assert!(e.contains("scenario subsets"), "{e}");
    }
}
