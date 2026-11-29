//! Period summary columns and the balance check.

use std::collections::BTreeMap;

use mineplanning_core::NeumaierSum;
use minescheduling_core::{Result, SchedulingError};
use serde::{Deserialize, Serialize};

/// Relative tolerance of the mass, metal, and inventory balances.
pub const BALANCE_TOL: f64 = 1e-9;

fn bad(message: impl Into<String>) -> SchedulingError {
    SchedulingError::InvalidInput(message.into())
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / a.abs().max(b.abs()).max(1.0)
}

/// A destination as the report sees it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReportDestination {
    pub name: String,
    pub processing: bool,
    pub metal_attribute: Option<String>,
    pub recovery: f64,
}

/// Flows of one schedule over `T` periods.
///
/// Flow `f` moves `flow_tonnes[f]` and `flow_metal[f * A + a]` in period `flow_period[f]`
/// from `flow_source[f]` (-1 the pit, `k` stockpile `k`) to `flow_sink[f]` (`d < D` a
/// destination, `D + k` stockpile `k`). `mined_tonnes` and `mined_metal[t * A + a]` are
/// the schedule's own mined totals, and `stockpile_bin_closing[k][j * T + t]` the closing
/// inventory of bin `j` of stockpile `k`. Inventories open at zero.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReportInput {
    pub labels: Vec<String>,
    pub duration_years: Vec<f64>,
    pub discount: Vec<f64>,
    pub destinations: Vec<ReportDestination>,
    pub stockpiles: Vec<String>,
    pub attributes: Vec<String>,
    pub flow_period: Vec<u32>,
    pub flow_source: Vec<i32>,
    pub flow_sink: Vec<u32>,
    pub flow_tonnes: Vec<f64>,
    pub flow_metal: Vec<f64>,
    pub mined_tonnes: Vec<f64>,
    pub mined_metal: Vec<f64>,
    pub stockpile_bin_closing: Vec<Vec<f64>>,
    pub cash_flow: Vec<f64>,
    /// NaN when the schedule has no bound.
    pub lp_upper_bound: f64,
    /// Further per-period columns appended as given (scenario quantiles, CVaR).
    #[serde(default)]
    pub extra: Vec<(String, Vec<f64>)>,
}

/// Named per-period columns in a fixed order, their units, and the worst balance error.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PeriodReport {
    pub labels: Vec<String>,
    pub columns: Vec<(String, Vec<f64>)>,
    pub units: BTreeMap<String, String>,
    pub balance_error: f64,
}

impl PeriodReport {
    pub fn column(&self, name: &str) -> Option<&[f64]> {
        self.columns
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_slice())
    }

    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string(self).map_err(|e| bad(format!("PeriodReport to_json: {e}")))
    }

    pub fn from_json(text: &str) -> Result<Self> {
        serde_json::from_str(text).map_err(|e| bad(format!("PeriodReport from_json: {e}")))
    }
}

fn check(inp: &ReportInput) -> Result<(usize, usize, usize, usize)> {
    let tt = inp.labels.len();
    let (nd, nk, na) = (
        inp.destinations.len(),
        inp.stockpiles.len(),
        inp.attributes.len(),
    );
    if tt == 0 {
        return Err(bad("a report needs at least one period"));
    }
    for (what, len, want) in [
        ("duration_years", inp.duration_years.len(), tt),
        ("discount", inp.discount.len(), tt),
        ("mined_tonnes", inp.mined_tonnes.len(), tt),
        ("mined_metal", inp.mined_metal.len(), tt * na),
        ("cash_flow", inp.cash_flow.len(), tt),
        ("stockpile_bin_closing", inp.stockpile_bin_closing.len(), nk),
        ("flow_source", inp.flow_source.len(), inp.flow_period.len()),
        ("flow_sink", inp.flow_sink.len(), inp.flow_period.len()),
        ("flow_tonnes", inp.flow_tonnes.len(), inp.flow_period.len()),
        (
            "flow_metal",
            inp.flow_metal.len(),
            inp.flow_period.len() * na,
        ),
    ] {
        if len != want {
            return Err(bad(format!("{what} has {len} entries; expected {want}")));
        }
    }
    for (k, bins) in inp.stockpile_bin_closing.iter().enumerate() {
        if bins.is_empty() || bins.len() % tt != 0 {
            return Err(bad(format!(
                "closing inventory of stockpile {k} has {} entries, not a positive multiple of {tt}",
                bins.len()
            )));
        }
    }
    for f in 0..inp.flow_period.len() {
        let (t, src, sink) = (
            inp.flow_period[f] as usize,
            inp.flow_source[f],
            inp.flow_sink[f] as usize,
        );
        if t >= tt || sink >= nd + nk || src < -1 || src >= nk as i32 {
            return Err(bad(format!(
                "flow {f} (period {t}, source {src}, sink {sink}) is out of range"
            )));
        }
        if src >= 0 && sink >= nd {
            return Err(bad(format!(
                "flow {f} moves stockpile material into a stockpile"
            )));
        }
        if !(inp.flow_tonnes[f].is_finite() && inp.flow_tonnes[f] >= 0.0) {
            return Err(bad(format!("flow {f} has tonnes {}", inp.flow_tonnes[f])));
        }
    }
    for d in &inp.destinations {
        if let Some(a) = &d.metal_attribute
            && !inp.attributes.contains(a)
        {
            return Err(SchedulingError::MissingColumn(format!(
                "destination {:?} recovers attribute {a:?}, which the report does not carry",
                d.name
            )));
        }
    }
    Ok((tt, nd, nk, na))
}

/// The period summary of a schedule.
///
/// Columns: `period_index`, `duration_years`, `discount_factor`, `mined_tonnes`,
/// `ore_mined_tonnes` and `waste_mined_tonnes` (mined tonnes sent straight to processing and to waste),
/// `<dest>_tonnes` (all feed, reclaim included), `<dest>_<attr>_grade` at processing
/// destinations (NaN without feed), `mined_<attr>_metal`, `recovered_<attr>_metal`
/// (recovery times the metal fed to the destinations that recover that attribute),
/// `<pile>_inflow_tonnes`, `<pile>_reclaim_tonnes`, `<pile>_closing_tonnes`,
/// `<pile>_bin<j>_closing_tonnes`, `cash_flow`, `discounted_cash_flow`,
/// `cumulative_npv`, and `lp_upper_bound` (the same in every row).
///
/// # Errors
///
/// `InvalidInput` for inconsistent lengths, out-of-range flows, or clashing column names;
/// `SolverError` when per period mined tonnes or metal differ from the pit flows, or a
/// stockpile's closing inventory differs from opening plus inflow minus reclaim, by more
/// than 1e-9 relative.
pub fn summarize(inp: &ReportInput) -> Result<PeriodReport> {
    let (tt, nd, nk, na) = check(inp)?;
    let sums = |k: usize| -> Vec<NeumaierSum> { (0..k).map(|_| NeumaierSum::new()).collect() };
    let mut pit_t = sums(tt);
    let mut pit_m = sums(tt * na);
    let mut ore = sums(tt);
    let mut waste = sums(tt);
    let mut feed = sums(tt * nd);
    let mut feed_m = sums(tt * nd * na);
    let mut inflow = sums(tt * nk);
    let mut reclaim = sums(tt * nk);
    for f in 0..inp.flow_period.len() {
        let (t, src, sink) = (
            inp.flow_period[f] as usize,
            inp.flow_source[f],
            inp.flow_sink[f] as usize,
        );
        let tonnes = inp.flow_tonnes[f];
        let metal = &inp.flow_metal[f * na..(f + 1) * na];
        if src < 0 {
            pit_t[t].add(tonnes);
            for a in 0..na {
                pit_m[t * na + a].add(metal[a]);
            }
        } else {
            reclaim[t * nk + src as usize].add(tonnes);
        }
        if sink < nd {
            feed[t * nd + sink].add(tonnes);
            for a in 0..na {
                feed_m[(t * nd + sink) * na + a].add(metal[a]);
            }
            if src < 0 {
                if inp.destinations[sink].processing {
                    ore[t].add(tonnes);
                } else {
                    waste[t].add(tonnes);
                }
            }
        } else {
            inflow[t * nk + sink - nd].add(tonnes);
        }
    }
    let total =
        |v: Vec<NeumaierSum>| -> Vec<f64> { v.into_iter().map(NeumaierSum::total).collect() };
    let (pit_t, pit_m, ore, waste) = (total(pit_t), total(pit_m), total(ore), total(waste));
    let (feed, feed_m, inflow, reclaim) =
        (total(feed), total(feed_m), total(inflow), total(reclaim));

    let mut worst = 0.0f64;
    let fail = |msg: String| Err(SchedulingError::SolverError(msg));
    for t in 0..tt {
        let e = rel(inp.mined_tonnes[t], pit_t[t]);
        worst = worst.max(e);
        if e > BALANCE_TOL {
            return fail(format!(
                "period {t} mines {} t but its flows leave the pit with {} t",
                inp.mined_tonnes[t], pit_t[t]
            ));
        }
        for a in 0..na {
            let e = rel(inp.mined_metal[t * na + a], pit_m[t * na + a]);
            worst = worst.max(e);
            if e > BALANCE_TOL {
                return fail(format!(
                    "period {t} mines {} of {} metal but its flows carry {}",
                    inp.mined_metal[t * na + a],
                    inp.attributes[a],
                    pit_m[t * na + a]
                ));
            }
        }
    }
    let mut closing = vec![vec![0.0; tt]; nk];
    for k in 0..nk {
        let bins = &inp.stockpile_bin_closing[k];
        let nj = bins.len() / tt;
        for t in 0..tt {
            closing[k][t] = (0..nj).map(|j| bins[j * tt + t]).sum();
            let open = if t == 0 { 0.0 } else { closing[k][t - 1] };
            let expect = open + inflow[t * nk + k] - reclaim[t * nk + k];
            let scale = open.max(inflow[t * nk + k]).max(closing[k][t]).max(1.0);
            let e = (closing[k][t] - expect).abs() / scale;
            worst = worst.max(e);
            if e > BALANCE_TOL {
                return fail(format!(
                    "stockpile {:?} closes period {t} with {} t; opening plus inflow minus \
                     reclaim is {expect} t",
                    inp.stockpiles[k], closing[k][t]
                ));
            }
        }
    }

    let mut cols: Vec<(String, Vec<f64>)> = Vec::new();
    let mut units = BTreeMap::new();
    let mut push = |name: String, values: Vec<f64>, unit: Option<&str>| {
        if let Some(u) = unit {
            units.insert(name.clone(), u.to_string());
        }
        cols.push((name, values));
    };
    push(
        "period_index".into(),
        (0..tt).map(|t| t as f64).collect(),
        None,
    );
    push(
        "duration_years".into(),
        inp.duration_years.clone(),
        Some("yr"),
    );
    push("discount_factor".into(), inp.discount.clone(), None);
    push("mined_tonnes".into(), inp.mined_tonnes.clone(), Some("t"));
    push("ore_mined_tonnes".into(), ore, Some("t"));
    push("waste_mined_tonnes".into(), waste, Some("t"));
    for (d, dest) in inp.destinations.iter().enumerate() {
        push(
            format!("{}_tonnes", dest.name),
            (0..tt).map(|t| feed[t * nd + d]).collect(),
            Some("t"),
        );
    }
    for (d, dest) in inp
        .destinations
        .iter()
        .enumerate()
        .filter(|(_, d)| d.processing)
    {
        for (a, attr) in inp.attributes.iter().enumerate() {
            let g = (0..tt)
                .map(|t| {
                    let f = feed[t * nd + d];
                    if f > 1e-9 {
                        feed_m[(t * nd + d) * na + a] / f
                    } else {
                        f64::NAN
                    }
                })
                .collect();
            push(format!("{}_{attr}_grade", dest.name), g, None);
        }
    }
    for (a, attr) in inp.attributes.iter().enumerate() {
        push(
            format!("mined_{attr}_metal"),
            (0..tt).map(|t| inp.mined_metal[t * na + a]).collect(),
            None,
        );
        let rec = (0..tt)
            .map(|t| {
                inp.destinations
                    .iter()
                    .enumerate()
                    .filter(|(_, d)| d.processing && d.metal_attribute.as_deref() == Some(attr))
                    .map(|(d, dest)| dest.recovery * feed_m[(t * nd + d) * na + a])
                    .sum()
            })
            .collect();
        push(format!("recovered_{attr}_metal"), rec, None);
    }
    for (k, name) in inp.stockpiles.iter().enumerate() {
        push(
            format!("{name}_inflow_tonnes"),
            (0..tt).map(|t| inflow[t * nk + k]).collect(),
            Some("t"),
        );
        push(
            format!("{name}_reclaim_tonnes"),
            (0..tt).map(|t| reclaim[t * nk + k]).collect(),
            Some("t"),
        );
        push(
            format!("{name}_closing_tonnes"),
            closing[k].clone(),
            Some("t"),
        );
        let bins = &inp.stockpile_bin_closing[k];
        for j in 0..bins.len() / tt {
            push(
                format!("{name}_bin{j}_closing_tonnes"),
                bins[j * tt..(j + 1) * tt].to_vec(),
                Some("t"),
            );
        }
    }
    let dcf: Vec<f64> = (0..tt)
        .map(|t| inp.cash_flow[t] * inp.discount[t])
        .collect();
    let mut npv = NeumaierSum::new();
    let cum = dcf
        .iter()
        .map(|v| {
            npv.add(*v);
            npv.total()
        })
        .collect();
    push("cash_flow".into(), inp.cash_flow.clone(), None);
    push("discounted_cash_flow".into(), dcf, None);
    push("cumulative_npv".into(), cum, None);
    push("lp_upper_bound".into(), vec![inp.lp_upper_bound; tt], None);
    for (name, values) in &inp.extra {
        if values.len() != tt {
            return Err(bad(format!(
                "extra column {name:?} has {} entries; the report has {tt} periods",
                values.len()
            )));
        }
        push(name.clone(), values.clone(), None);
    }
    for (i, (name, _)) in cols.iter().enumerate() {
        if cols[..i].iter().any(|(n, _)| n == name) {
            return Err(bad(format!(
                "two report columns are named {name:?}; rename a destination, stockpile, or attribute"
            )));
        }
    }
    Ok(PeriodReport {
        labels: inp.labels.clone(),
        columns: cols,
        units,
        balance_error: worst,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input() -> ReportInput {
        // Period 0: 100 t mined, 60 t to mill (2 metal), 30 t to waste, 10 t to the pile.
        // Period 1: 50 t mined to mill (1 metal), 10 t reclaimed to mill (0.2 metal).
        ReportInput {
            labels: vec!["Y1".into(), "Y2".into()],
            duration_years: vec![1.0, 1.0],
            discount: vec![0.9, 0.81],
            destinations: vec![
                ReportDestination {
                    name: "mill".into(),
                    processing: true,
                    metal_attribute: Some("cu".into()),
                    recovery: 0.5,
                },
                ReportDestination {
                    name: "waste".into(),
                    processing: false,
                    metal_attribute: None,
                    recovery: 0.0,
                },
            ],
            stockpiles: vec!["lg".into()],
            attributes: vec!["cu".into()],
            flow_period: vec![0, 0, 0, 1, 1],
            flow_source: vec![-1, -1, -1, -1, 0],
            flow_sink: vec![0, 1, 2, 0, 0],
            flow_tonnes: vec![60.0, 30.0, 10.0, 50.0, 10.0],
            flow_metal: vec![2.0, 0.0, 0.2, 1.0, 0.2],
            mined_tonnes: vec![100.0, 50.0],
            mined_metal: vec![2.2, 1.0],
            stockpile_bin_closing: vec![vec![10.0, 0.0]],
            cash_flow: vec![10.0, 20.0],
            lp_upper_bound: 30.0,
            extra: vec![("p50".into(), vec![1.0, 2.0])],
        }
    }

    #[test]
    fn columns_add_up_by_hand() {
        let r = summarize(&input()).unwrap();
        assert_eq!(r.column("ore_mined_tonnes").unwrap(), &[60.0, 50.0]);
        assert_eq!(r.column("waste_mined_tonnes").unwrap(), &[30.0, 0.0]);
        assert_eq!(r.column("waste_tonnes").unwrap(), &[30.0, 0.0]);
        assert_eq!(r.column("mill_tonnes").unwrap(), &[60.0, 60.0]);
        assert_eq!(r.column("lg_reclaim_tonnes").unwrap(), &[0.0, 10.0]);
        assert_eq!(r.column("lg_closing_tonnes").unwrap(), &[10.0, 0.0]);
        let rec = r.column("recovered_cu_metal").unwrap();
        assert!((rec[0] - 1.0).abs() < 1e-15 && (rec[1] - 0.6).abs() < 1e-15);
        let g = r.column("mill_cu_grade").unwrap();
        assert!((g[1] - 1.2 / 60.0).abs() < 1e-15);
        let cum = r.column("cumulative_npv").unwrap();
        assert!((cum[1] - (9.0 + 16.2)).abs() < 1e-12);
        let back = PeriodReport::from_json(&r.to_json().unwrap()).unwrap();
        assert_eq!(back.labels, r.labels);
    }

    #[test]
    fn unbalanced_inputs_fail() {
        let mut a = input();
        a.mined_tonnes[0] = 101.0;
        assert!(matches!(
            summarize(&a),
            Err(SchedulingError::SolverError(_))
        ));
        let mut b = input();
        b.stockpile_bin_closing[0][1] = 5.0;
        assert!(matches!(
            summarize(&b),
            Err(SchedulingError::SolverError(_))
        ));
        let mut c = input();
        c.flow_sink[0] = 7;
        assert!(matches!(
            summarize(&c),
            Err(SchedulingError::InvalidInput(_))
        ));
    }
}
