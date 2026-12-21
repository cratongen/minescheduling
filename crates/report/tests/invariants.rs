//! Adversarial invariant and bug-regression property tests for `minescheduling-report`.
//!
//! Covers:
//! - Adversarial rejection of NaN, +/-Inf, and negative stockpile bins (including a negative bin
//!   cancelling a positive bin to match the expected total closing tonnage).
//! - NaN/Inf-proof balance checks in `summarize()` (e.g. finite flows overflowing to +Inf).
//! - Randomized conservation invariants:
//!   - `mined_tonnes[t] == ore_mined_tonnes[t] + waste_mined_tonnes[t] + sum(inflows[t])`
//!   - Stockpile recurrence `closing[k, t] == closing[k, t-1] + inflow[k, t] - reclaim[k, t]`
//!   - Bin sum `closing[k, t] == sum_j bin_closing[k, j, t]` and non-negativity
//!   - Metal conservation, head grades, recovered metal, cumulative NPV, and JSON round-trip
//!   - Perturbation rejection (`SolverError`) when any balance is broken.

use minescheduling_core::SchedulingError;
use minescheduling_report::{PeriodReport, ReportDestination, ReportInput, summarize};

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn range_f64(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }

    fn range_usize(&mut self, lo: usize, hi_exclusive: usize) -> usize {
        lo + (self.next_u64() as usize) % (hi_exclusive - lo)
    }
}

fn run_property(
    name: &str,
    base_seed: u64,
    trials: usize,
    mut prop: impl FnMut(&mut SplitMix64, usize) -> Result<(), String>,
) {
    for trial in 0..trials {
        let trial_seed = base_seed.wrapping_add((trial as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let mut rng = SplitMix64::new(trial_seed);
        if let Err(msg) = prop(&mut rng, trial) {
            panic!(
                "property {name:?} failed on trial {trial}/{trials} \
                 (base_seed={base_seed:#x}, trial_seed={trial_seed:#x}): {msg}"
            );
        }
    }
}

fn base_input() -> ReportInput {
    // Period 0: 100 t mined -> 60 t mill (2.0 cu), 30 t waste (0.0 cu), 10 t stockpile (0.2 cu).
    // Period 1: 50 t mined -> 50 t mill (1.0 cu); 10 t reclaimed from pile -> mill (0.2 cu).
    // Two stockpile bins: bin0 closes [6.0, 0.0], bin1 closes [4.0, 0.0] (total [10.0, 0.0]).
    ReportInput {
        labels: vec!["Y1".into(), "Y2".into()],
        duration_years: vec![1.0, 1.0],
        discount: vec![0.9, 0.81],
        destinations: vec![
            ReportDestination {
                name: "mill".into(),
                processing: true,
                metal_attribute: Some("cu".into()),
                recovery: 0.85,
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
        stockpile_bin_closing: vec![vec![6.0, 0.0, 4.0, 0.0]],
        cash_flow: vec![100.0, 200.0],
        lp_upper_bound: 300.0,
        extra: vec![],
    }
}

// ---------------------------------------------------------------------------------------------
// Adversarial NaN / Inf / negative-bin rejection tests
// ---------------------------------------------------------------------------------------------

#[test]
fn rejects_nan_inf_and_cancelling_negative_stockpile_bins() {
    // Baseline must succeed.
    let ok = summarize(&base_input()).unwrap();
    assert!(ok.balance_error <= 1e-9);

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut inp = base_input();
        inp.flow_metal[0] = bad;
        assert!(
            matches!(summarize(&inp), Err(SchedulingError::InvalidInput(_))),
            "flow_metal={bad} must be rejected as InvalidInput"
        );

        let mut inp = base_input();
        inp.mined_tonnes[0] = bad;
        assert!(
            matches!(summarize(&inp), Err(SchedulingError::InvalidInput(_))),
            "mined_tonnes={bad} must be rejected as InvalidInput"
        );

        let mut inp = base_input();
        inp.mined_metal[0] = bad;
        assert!(
            matches!(summarize(&inp), Err(SchedulingError::InvalidInput(_))),
            "mined_metal={bad} must be rejected as InvalidInput"
        );

        let mut inp = base_input();
        inp.stockpile_bin_closing[0][0] = bad;
        assert!(
            matches!(summarize(&inp), Err(SchedulingError::InvalidInput(_))),
            "stockpile_bin_closing={bad} must be rejected as InvalidInput"
        );
    }

    // Negative bin cancelling positive bin: bin0 = +15.0, bin1 = -5.0 => sum = 10.0 == inflow!
    // Must be rejected even though the sum matches the total stockpile closing inventory.
    let mut neg_bin = base_input();
    neg_bin.stockpile_bin_closing = vec![vec![15.0, 0.0, -5.0, 0.0]];
    assert!(
        matches!(summarize(&neg_bin), Err(SchedulingError::InvalidInput(_))),
        "negative stockpile bin cancelling a positive bin must be rejected"
    );

    // Overflow to +Inf from finite flows causes rel_err to produce NaN: check_bal must reject
    // with SolverError rather than silently letting `worst.max(NaN)` return 0.0.
    let overflow = ReportInput {
        labels: vec!["Y1".into()],
        duration_years: vec![1.0],
        discount: vec![0.9],
        destinations: vec![ReportDestination {
            name: "mill".into(),
            processing: true,
            metal_attribute: None,
            recovery: 0.0,
        }],
        stockpiles: vec![],
        attributes: vec![],
        flow_period: vec![0, 0],
        flow_source: vec![-1, -1],
        flow_sink: vec![0, 0],
        flow_tonnes: vec![1.0e308, 1.0e308],
        flow_metal: vec![],
        mined_tonnes: vec![1.0e308],
        mined_metal: vec![],
        stockpile_bin_closing: vec![],
        cash_flow: vec![0.0],
        lp_upper_bound: f64::NAN,
        extra: vec![],
    };
    assert!(
        matches!(summarize(&overflow), Err(SchedulingError::SolverError(_))),
        "overflowing finite flows producing NaN rel_err must fail with SolverError"
    );

    // Stockpile bin sum overflowing to +Inf from finite bins must also fail with SolverError.
    let pile_overflow = ReportInput {
        labels: vec!["Y1".into()],
        duration_years: vec![1.0],
        discount: vec![0.9],
        destinations: vec![ReportDestination {
            name: "mill".into(),
            processing: true,
            metal_attribute: None,
            recovery: 0.0,
        }],
        stockpiles: vec!["sp".into()],
        attributes: vec![],
        flow_period: vec![0],
        flow_source: vec![-1],
        flow_sink: vec![1],
        flow_tonnes: vec![1.0e308],
        flow_metal: vec![],
        mined_tonnes: vec![1.0e308],
        mined_metal: vec![],
        stockpile_bin_closing: vec![vec![1.0e308, 1.0e308]],
        cash_flow: vec![0.0],
        lp_upper_bound: f64::NAN,
        extra: vec![],
    };
    assert!(
        matches!(
            summarize(&pile_overflow),
            Err(SchedulingError::SolverError(_))
        ),
        "overflowing stockpile bins producing NaN balance error must fail with SolverError"
    );
}

// ---------------------------------------------------------------------------------------------
// Randomized conservation invariants
// ---------------------------------------------------------------------------------------------

#[test]
fn prop_report_mass_metal_and_stockpile_conservation() {
    run_property(
        "report_mass_metal_and_stockpile_conservation",
        0x2E90_7700_0001,
        80,
        |rng, trial| {
            let tt = rng.range_usize(1, 10);
            let na = rng.range_usize(1, 4);
            let nk = rng.range_usize(0, 4);
            let nd_proc = rng.range_usize(1, 3);
            let nd_waste = 1usize;
            let nd = nd_proc + nd_waste;

            let attributes: Vec<String> = (0..na).map(|a| format!("m{a}")).collect();
            let mut destinations = Vec::with_capacity(nd);
            for d in 0..nd_proc {
                destinations.push(ReportDestination {
                    name: format!("plant{d}"),
                    processing: true,
                    metal_attribute: Some(attributes[d % na].clone()),
                    recovery: rng.range_f64(0.65, 0.98),
                });
            }
            destinations.push(ReportDestination {
                name: "waste".into(),
                processing: false,
                metal_attribute: None,
                recovery: 0.0,
            });
            let stockpiles: Vec<String> = (0..nk).map(|k| format!("sp{k}")).collect();
            let bins_per_pile: Vec<usize> = (0..nk).map(|_| rng.range_usize(1, 4)).collect();

            let mut flow_period = Vec::new();
            let mut flow_source = Vec::new();
            let mut flow_sink = Vec::new();
            let mut flow_tonnes = Vec::new();
            let mut flow_metal = Vec::new();

            let mut mined_tonnes = vec![0.0; tt];
            let mut mined_metal = vec![0.0; tt * na];
            let mut bin_state: Vec<Vec<f64>> =
                bins_per_pile.iter().map(|&nj| vec![0.0; nj]).collect();
            let mut stockpile_bin_closing: Vec<Vec<f64>> =
                bins_per_pile.iter().map(|&nj| vec![0.0; nj * tt]).collect();

            // Expected totals for independent checking.
            let mut expect_ore = vec![0.0; tt];
            let mut expect_waste = vec![0.0; tt];
            let mut expect_inflow = vec![vec![0.0; tt]; nk];
            let mut expect_reclaim = vec![vec![0.0; tt]; nk];
            let mut expect_dest_t = vec![vec![0.0; tt]; nd];
            let mut expect_dest_m = vec![vec![0.0; tt * na]; nd];

            for t in 0..tt {
                // Direct pit -> destination flows.
                for d in 0..nd {
                    let tonnes = if rng.unit() < 0.8 {
                        rng.range_f64(10.0, 500.0)
                    } else {
                        0.0
                    };
                    if tonnes == 0.0 {
                        continue;
                    }
                    let grades: Vec<f64> = (0..na).map(|_| rng.range_f64(0.05, 5.0)).collect();
                    flow_period.push(t as u32);
                    flow_source.push(-1);
                    flow_sink.push(d as u32);
                    flow_tonnes.push(tonnes);
                    mined_tonnes[t] += tonnes;
                    expect_dest_t[d][t] += tonnes;
                    if destinations[d].processing {
                        expect_ore[t] += tonnes;
                    } else {
                        expect_waste[t] += tonnes;
                    }
                    for a in 0..na {
                        let m = tonnes * grades[a];
                        flow_metal.push(m);
                        mined_metal[t * na + a] += m;
                        expect_dest_m[d][t * na + a] += m;
                    }
                }

                // Pit -> stockpile inflows and stockpile -> processing reclaims.
                for k in 0..nk {
                    let nj = bins_per_pile[k];
                    for j in 0..nj {
                        let in_t = if rng.unit() < 0.7 {
                            rng.range_f64(5.0, 200.0)
                        } else {
                            0.0
                        };
                        if in_t > 0.0 {
                            let grades: Vec<f64> =
                                (0..na).map(|_| rng.range_f64(0.05, 3.0)).collect();
                            flow_period.push(t as u32);
                            flow_source.push(-1);
                            flow_sink.push((nd + k) as u32);
                            flow_tonnes.push(in_t);
                            mined_tonnes[t] += in_t;
                            expect_inflow[k][t] += in_t;
                            bin_state[k][j] += in_t;
                            for a in 0..na {
                                let m = in_t * grades[a];
                                flow_metal.push(m);
                                mined_metal[t * na + a] += m;
                            }
                        }
                        if bin_state[k][j] > 0.0 && rng.unit() < 0.5 {
                            let rec_t = bin_state[k][j] * rng.range_f64(0.1, 1.0);
                            let d = rng.range_usize(0, nd_proc);
                            let grades: Vec<f64> =
                                (0..na).map(|_| rng.range_f64(0.05, 3.0)).collect();
                            flow_period.push(t as u32);
                            flow_source.push(k as i32);
                            flow_sink.push(d as u32);
                            flow_tonnes.push(rec_t);
                            expect_reclaim[k][t] += rec_t;
                            expect_dest_t[d][t] += rec_t;
                            bin_state[k][j] = (bin_state[k][j] - rec_t).max(0.0);
                            for a in 0..na {
                                let m = rec_t * grades[a];
                                flow_metal.push(m);
                                expect_dest_m[d][t * na + a] += m;
                            }
                        }
                        stockpile_bin_closing[k][j * tt + t] = bin_state[k][j];
                    }
                }
            }

            let duration_years: Vec<f64> = (0..tt).map(|_| rng.range_f64(0.25, 1.0)).collect();
            let mut cum_yr = 0.0;
            let discount: Vec<f64> = duration_years
                .iter()
                .map(|&yr| {
                    cum_yr += yr;
                    1.1f64.powf(-cum_yr)
                })
                .collect();
            let cash_flow: Vec<f64> = (0..tt).map(|_| rng.range_f64(-1e4, 5e4)).collect();

            let inp = ReportInput {
                labels: (0..tt).map(|t| format!("P{t}")).collect(),
                duration_years,
                discount: discount.clone(),
                destinations: destinations.clone(),
                stockpiles: stockpiles.clone(),
                attributes: attributes.clone(),
                flow_period,
                flow_source,
                flow_sink,
                flow_tonnes,
                flow_metal,
                mined_tonnes: mined_tonnes.clone(),
                mined_metal: mined_metal.clone(),
                stockpile_bin_closing: stockpile_bin_closing.clone(),
                cash_flow: cash_flow.clone(),
                lp_upper_bound: if trial % 2 == 0 { 1e6 } else { f64::NAN },
                extra: vec![],
            };

            let rep = summarize(&inp).map_err(|e| format!("summarize failed: {e}"))?;
            if !rep.balance_error.is_finite() || rep.balance_error > 1e-9 {
                return Err(format!("bad balance_error {}", rep.balance_error));
            }

            let mined_col = rep.column("mined_tonnes").unwrap();
            let ore_col = rep.column("ore_mined_tonnes").unwrap();
            let waste_col = rep.column("waste_mined_tonnes").unwrap();
            for t in 0..tt {
                let inflow_sum: f64 = (0..nk)
                    .map(|k| {
                        rep.column(&format!("{}_inflow_tonnes", stockpiles[k]))
                            .unwrap()[t]
                    })
                    .sum();
                let rhs = ore_col[t] + waste_col[t] + inflow_sum;
                let scale = mined_col[t].abs().max(1.0);
                if (mined_col[t] - rhs).abs() > 1e-9 * scale {
                    return Err(format!(
                        "t={t}: mined {} != ore+waste+inflow {rhs}",
                        mined_col[t]
                    ));
                }
                if (ore_col[t] - expect_ore[t]).abs() > 1e-9 * expect_ore[t].max(1.0)
                    || (waste_col[t] - expect_waste[t]).abs() > 1e-9 * expect_waste[t].max(1.0)
                {
                    return Err(format!("t={t}: ore/waste split mismatch"));
                }
            }

            // Stockpile recurrence and bin sum conservation.
            for k in 0..nk {
                let name = &stockpiles[k];
                let inf = rep.column(&format!("{name}_inflow_tonnes")).unwrap();
                let rec = rep.column(&format!("{name}_reclaim_tonnes")).unwrap();
                let cls = rep.column(&format!("{name}_closing_tonnes")).unwrap();
                let nj = bins_per_pile[k];
                for t in 0..tt {
                    let open = if t == 0 { 0.0 } else { cls[t - 1] };
                    let expect_cls = open + inf[t] - rec[t];
                    let scale = open.max(inf[t]).max(cls[t]).max(1.0);
                    if (cls[t] - expect_cls).abs() > 1e-9 * scale {
                        return Err(format!(
                            "pile {name} t={t}: closing {} != {expect_cls}",
                            cls[t]
                        ));
                    }
                    let bin_sum: f64 = (0..nj)
                        .map(|j| {
                            let v = rep
                                .column(&format!("{name}_bin{j}_closing_tonnes"))
                                .unwrap()[t];
                            assert!(v >= 0.0);
                            v
                        })
                        .sum();
                    if (bin_sum - cls[t]).abs() > 1e-9 * scale {
                        return Err(format!(
                            "pile {name} t={t}: bin_sum {bin_sum} != closing {}",
                            cls[t]
                        ));
                    }
                    if (inf[t] - expect_inflow[k][t]).abs() > 1e-9 * scale
                        || (rec[t] - expect_reclaim[k][t]).abs() > 1e-9 * scale
                    {
                        return Err(format!("pile {name} t={t}: inflow/reclaim mismatch"));
                    }
                }
            }

            // Metal conservation, head grades, and recovered metal.
            for (a, attr) in attributes.iter().enumerate() {
                let mined_m_col = rep.column(&format!("mined_{attr}_metal")).unwrap();
                let rec_m_col = rep.column(&format!("recovered_{attr}_metal")).unwrap();
                for t in 0..tt {
                    let want_mm = mined_metal[t * na + a];
                    if (mined_m_col[t] - want_mm).abs() > 1e-9 * want_mm.abs().max(1.0) {
                        return Err(format!("t={t} attr={attr}: mined metal mismatch"));
                    }
                    let want_rec: f64 = destinations
                        .iter()
                        .enumerate()
                        .filter(|(_, d)| {
                            d.processing && d.metal_attribute.as_deref() == Some(attr.as_str())
                        })
                        .map(|(d, dest)| dest.recovery * expect_dest_m[d][t * na + a])
                        .sum();
                    if (rec_m_col[t] - want_rec).abs() > 1e-9 * want_rec.abs().max(1.0) {
                        return Err(format!("t={t} attr={attr}: recovered metal mismatch"));
                    }
                }
                for (d, dest) in destinations
                    .iter()
                    .enumerate()
                    .filter(|(_, d)| d.processing)
                {
                    let grade_col = rep.column(&format!("{}_{attr}_grade", dest.name)).unwrap();
                    for t in 0..tt {
                        let feed = expect_dest_t[d][t];
                        if feed > 1e-9 {
                            let want_g = expect_dest_m[d][t * na + a] / feed;
                            if (grade_col[t] - want_g).abs() > 1e-9 * want_g.abs().max(1.0) {
                                return Err(format!(
                                    "t={t} dest={} attr={attr}: grade mismatch",
                                    dest.name
                                ));
                            }
                        } else if !grade_col[t].is_nan() {
                            return Err(format!(
                                "t={t} dest={} attr={attr}: expected NaN grade on zero feed",
                                dest.name
                            ));
                        }
                    }
                }
            }

            // Cumulative NPV conservation.
            let cum_col = rep.column("cumulative_npv").unwrap();
            let mut running = 0.0;
            for t in 0..tt {
                running += cash_flow[t] * discount[t];
                if (cum_col[t] - running).abs() > 1e-9 * running.abs().max(1.0) {
                    return Err(format!("t={t}: cumulative_npv {} != {running}", cum_col[t]));
                }
            }

            // JSON round-trip when every column entry is finite (serde_json encodes NaN grades as null).
            let all_finite = rep
                .columns
                .iter()
                .all(|(_, col)| col.iter().all(|v| v.is_finite()));
            if all_finite {
                let back =
                    PeriodReport::from_json(&rep.to_json().map_err(|e| format!("to_json: {e}"))?)
                        .map_err(|e| format!("from_json: {e}"))?;
                if back != rep {
                    return Err("PeriodReport JSON round-trip mismatch".into());
                }
            }

            // Perturbation rejection: breaking mined_tonnes conservation MUST raise SolverError.
            let mut broken = inp;
            broken.mined_tonnes[0] += 1.0 + 1e-4 * broken.mined_tonnes[0].abs();
            if !matches!(summarize(&broken), Err(SchedulingError::SolverError(_))) {
                return Err("broken mined_tonnes balance was not rejected with SolverError".into());
            }

            Ok(())
        },
    );
}
