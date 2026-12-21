//! Randomized property-based regression tests for historical bug fixes in
//! `minescheduling-stochastic`.
//!
//! Uses a self-contained deterministic seeded SplitMix64 property runner (no external
//! `proptest` dependency) with explicit seed and trial diagnostics on failure.

use std::collections::BTreeMap;

use mineplanning_solver::{LpModel, LpStatus, Sense, SimplexSolver};
use minescheduling_core::{DestinationKind, DestinationRule, Horizon, UNMINED};
use minescheduling_openpit::{EdgeMethod, SmuInput, StockpileSpec, reblock_smus};
use minescheduling_stochastic::{
    DenseRealizations, DestinationStage, PeriodCvar, RealizationAggregator, SmuChunkView,
    StochasticSettings, TargetKind, TargetRow, TransitionInputs, evaluate_fixed_schedule,
    optimize_transition_depth, schedule_reblocked_stochastic, schedule_stochastic,
};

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

    fn gen_bool(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }

    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.range_usize(0, items.len())]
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

fn mill_waste_dests() -> Vec<DestinationRule> {
    vec![
        DestinationRule::new(
            "mill".into(),
            DestinationKind::Mill,
            Some("cu".into()),
            0.9,
            100.0,
            25.0,
            5.0,
        )
        .unwrap(),
        DestinationRule::new(
            "waste".into(),
            DestinationKind::Waste,
            None,
            0.0,
            0.0,
            0.0,
            5.0,
        )
        .unwrap(),
    ]
}

fn random_probs(rng: &mut SplitMix64, s: usize) -> Vec<f64> {
    let raw: Vec<f64> = (0..s).map(|_| rng.range_f64(0.1, 1.0)).collect();
    let sum: f64 = raw.iter().sum();
    raw.into_iter().map(|v| v / sum).collect()
}

/// Layered random precedence DAG: unit `i` can only depend on earlier layers `j < i`.
fn random_dag(rng: &mut SplitMix64, n: usize, edge_prob: f64) -> Vec<(u32, u32)> {
    let mut arcs = Vec::new();
    let split = n / 2;
    for i in split..n {
        let mut has_pred = false;
        for j in 0..split {
            if rng.unit() < edge_prob {
                arcs.push((i as u32, j as u32));
                has_pred = true;
            }
        }
        if !has_pred && split > 0 {
            arcs.push((i as u32, rng.range_usize(0, split) as u32));
        }
    }
    arcs
}

/// Independent reference builder for the M5 extensive-form two-stage LP relaxation
/// (cumulative `y_{i,t}` in `[0, 1]`, target deviations `d+`/`d-`, smooth rows, and
/// Rockafellar-Uryasev period CVaR with optional per-period floor constraints).
#[allow(clippy::too_many_arguments)]
fn solve_reference_extensive_lp(
    tonnes: &[f64],
    cu: &[f64],
    s: usize,
    probs: &[f64],
    arcs: &[(u32, u32)],
    arc_lags: Option<&[u32]>,
    horizon: &Horizon,
    dests: &[DestinationRule],
    rows: &[TargetRow],
    resolved_penalties: &[(String, f64, f64)],
    cvar: Option<&PeriodCvar>,
) -> Result<f64, String> {
    let n = tonnes.len();
    let tt = horizon.num_periods();
    let df = &horizon.economic_df;
    let rf = &horizon.risk_df;
    let nr = rows.len();

    // Recourse routing per unit & scenario (waste first tie-break, matching tie_order).
    let mut best_d = vec![0usize; n * s];
    let mut best_v = vec![0.0; n * s];
    let mut order: Vec<usize> = (0..dests.len())
        .filter(|&d| dests[d].kind == DestinationKind::Waste)
        .chain((0..dests.len()).filter(|&d| dests[d].kind != DestinationKind::Waste))
        .collect();
    if order.is_empty() {
        order = (0..dests.len()).collect();
    }
    for i in 0..n {
        for sc in 0..s {
            let g = cu[i * s + sc];
            let mut bv = f64::NEG_INFINITY;
            let mut bd = order[0];
            for &d in &order {
                let v = dests[d].value(
                    tonnes[i],
                    if dests[d].metal_attribute.is_some() {
                        g
                    } else {
                        0.0
                    },
                );
                if v > bv {
                    bv = v;
                    bd = d;
                }
            }
            best_d[i * s + sc] = bd;
            best_v[i * s + sc] = bv;
        }
    }

    let (lambda, alpha, floors) = match cvar {
        Some(c) => (
            c.weight,
            c.alpha,
            c.floor_per_period.clone().unwrap_or_else(|| vec![None; tt]),
        ),
        None => (0.0, 1.0, vec![None; tt]),
    };
    let cvar_active = cvar.is_some() && (lambda > 0.0 || floors.iter().any(Option::is_some));

    let mut lp = LpModel::new(Sense::Maximize);
    // y[i * tt + t]
    for _ in 0..(n * tt) {
        lp.add_col(0.0, 0.0, 1.0).map_err(|e| format!("col: {e}"))?;
    }
    // Monotonicity y[i, t-1] <= y[i, t]
    for i in 0..n {
        for t in 1..tt {
            lp.add_row(
                f64::NEG_INFINITY,
                0.0,
                &[(i * tt + t - 1, 1.0), (i * tt + t, -1.0)],
            )
            .map_err(|e| format!("mono: {e}"))?;
        }
    }
    // Precedence (with optional finish-to-start lags).
    for (idx_arc, &(i, j)) in arcs.iter().enumerate() {
        let off = match arc_lags {
            Some(lags) => 1 + lags[idx_arc] as usize,
            None => 0,
        };
        for t in 0..tt {
            if t < off {
                lp.set_col_bounds(i as usize * tt + t, 0.0, 0.0)
                    .map_err(|e| format!("fix lag: {e}"))?;
            } else {
                lp.add_row(
                    f64::NEG_INFINITY,
                    0.0,
                    &[
                        (i as usize * tt + t, 1.0),
                        (j as usize * tt + t - off, -1.0),
                    ],
                )
                .map_err(|e| format!("prec: {e}"))?;
            }
        }
    }

    // Add d+ / d- variables per (row, t, sc) and store their column indices.
    let mut dp_col = vec![None; nr * tt * s];
    let mut dm_col = vec![None; nr * tt * s];
    for (r, row) in rows.iter().enumerate() {
        let (_, c_minus, c_plus) = resolved_penalties[r];
        for t in 0..tt {
            let has_up = if row.smooth {
                t >= 1
            } else {
                row.upper.as_ref().and_then(|v| v[t]).is_some()
            };
            let has_lo = if row.smooth {
                t >= 1
            } else {
                row.lower
                    .as_ref()
                    .and_then(|v| v[t])
                    .is_some_and(|v| v > 0.0)
            };
            for sc in 0..s {
                let key = (r * tt + t) * s + sc;
                if has_up {
                    let obj = -(1.0 - lambda) * probs[sc] * rf[t] * c_plus;
                    dp_col[key] = Some(
                        lp.add_col(obj, 0.0, f64::INFINITY)
                            .map_err(|e| format!("dp: {e}"))?,
                    );
                }
                if has_lo {
                    let obj = -(1.0 - lambda) * probs[sc] * rf[t] * c_minus;
                    dm_col[key] = Some(
                        lp.add_col(obj, 0.0, f64::INFINITY)
                            .map_err(|e| format!("dm: {e}"))?,
                    );
                }
            }
        }
    }

    // Add CVaR columns eta_t and u_{t,s}.
    let mut eta_col = vec![0usize; tt];
    let mut u_col = vec![0usize; tt * s];
    if cvar_active {
        for t in 0..tt {
            eta_col[t] = lp
                .add_col(lambda, f64::NEG_INFINITY, f64::INFINITY)
                .map_err(|e| format!("eta: {e}"))?;
            for sc in 0..s {
                u_col[t * s + sc] = lp
                    .add_col(-lambda * probs[sc] / alpha, 0.0, f64::INFINITY)
                    .map_err(|e| format!("u: {e}"))?;
            }
        }
    }

    // Objective coefficients on y[i, t] from (1 - lambda) * sum_s p_s df[t] v[i, s] x[i, t].
    for i in 0..n {
        for t in 0..tt {
            let mut coef = 0.0;
            let ev_i: f64 = (0..s).map(|sc| probs[sc] * best_v[i * s + sc]).sum();
            coef += (1.0 - lambda) * df[t] * ev_i;
            if t + 1 < tt {
                coef -= (1.0 - lambda) * df[t + 1] * ev_i;
            }
            lp.set_objective(i * tt + t, coef)
                .map_err(|e| format!("obj: {e}"))?;
        }
    }

    // Helper: per-unit (a, b) for row r and scenario sc.
    let unit_ab = |r: usize, i: usize, sc: usize| -> (f64, f64) {
        let d = best_d[i * s + sc];
        let ton = tonnes[i];
        let g = cu[i * s + sc];
        match rows[r].parsed_kind() {
            TargetKind::TotalTonnes => (ton, 0.0),
            TargetKind::OreTonnes(ref name) => {
                if dests[d].name == *name {
                    (ton, 0.0)
                } else {
                    (0.0, 0.0)
                }
            }
            TargetKind::Metal(_) => {
                if dests[d].kind.is_processing() {
                    (ton * g, 0.0)
                } else {
                    (0.0, 0.0)
                }
            }
            TargetKind::Grade {
                ref destination, ..
            } => {
                if dests[d].name == *destination {
                    (ton * g, ton)
                } else {
                    (0.0, 0.0)
                }
            }
            TargetKind::Attribute {
                ref destination, ..
            } => match destination {
                Some(name) if dests[d].name != *name => (0.0, 0.0),
                _ => (ton * g, 0.0),
            },
        }
    };

    // Target rows.
    for (r, row) in rows.iter().enumerate() {
        let is_grade = matches!(row.parsed_kind(), TargetKind::Grade { .. });
        for t in 0..tt {
            for sc in 0..s {
                let key = (r * tt + t) * s + sc;
                // Upper row
                if let Some(dp) = dp_col[key] {
                    let (gu, uc) = if row.smooth {
                        (0.0, 0.0)
                    } else {
                        let bound = row.upper.as_ref().unwrap()[t].unwrap();
                        if is_grade { (bound, 0.0) } else { (0.0, bound) }
                    };
                    let mut entries = Vec::new();
                    for i in 0..n {
                        let (a, b) = unit_ab(r, i, sc);
                        let q = a - gu * b;
                        if q == 0.0 {
                            continue;
                        }
                        if row.smooth {
                            // x[i, t] - x[i, t-1] = y[i, t] - 2 y[i, t-1] + y[i, t-2]
                            entries.push((i * tt + t, q));
                            entries.push((i * tt + t - 1, -2.0 * q));
                            if t >= 2 {
                                entries.push((i * tt + t - 2, q));
                            }
                        } else {
                            entries.push((i * tt + t, q));
                            if t >= 1 {
                                entries.push((i * tt + t - 1, -q));
                            }
                        }
                    }
                    entries.push((dp, -1.0));
                    lp.add_row(f64::NEG_INFINITY, uc, &entries)
                        .map_err(|e| format!("up row: {e}"))?;
                }
                // Lower row
                if let Some(dm) = dm_col[key] {
                    let (gl, lc) = if row.smooth {
                        (0.0, 0.0)
                    } else {
                        let bound = row.lower.as_ref().unwrap()[t].unwrap();
                        if is_grade { (bound, 0.0) } else { (0.0, bound) }
                    };
                    let mut entries = Vec::new();
                    for i in 0..n {
                        let (a, b) = unit_ab(r, i, sc);
                        let q = a - gl * b;
                        if q == 0.0 {
                            continue;
                        }
                        if row.smooth {
                            entries.push((i * tt + t, -q));
                            entries.push((i * tt + t - 1, 2.0 * q));
                            if t >= 2 {
                                entries.push((i * tt + t - 2, -q));
                            }
                        } else {
                            entries.push((i * tt + t, -q));
                            if t >= 1 {
                                entries.push((i * tt + t - 1, q));
                            }
                        }
                    }
                    entries.push((dm, -1.0));
                    lp.add_row(f64::NEG_INFINITY, -lc, &entries)
                        .map_err(|e| format!("lo row: {e}"))?;
                }
            }
        }
    }

    // CVaR rows: eta_t - CF_{t,s} - u_{t,s} <= 0, and optional floor.
    if cvar_active {
        for t in 0..tt {
            for sc in 0..s {
                let mut entries = Vec::new();
                entries.push((eta_col[t], 1.0));
                entries.push((u_col[t * s + sc], -1.0));
                for i in 0..n {
                    let coef = df[t] * best_v[i * s + sc];
                    if coef != 0.0 {
                        entries.push((i * tt + t, -coef));
                        if t >= 1 {
                            entries.push((i * tt + t - 1, coef));
                        }
                    }
                }
                for r in 0..nr {
                    let (_, c_minus, c_plus) = resolved_penalties[r];
                    let key = (r * tt + t) * s + sc;
                    if let Some(dp) = dp_col[key]
                        && c_plus != 0.0
                    {
                        entries.push((dp, rf[t] * c_plus));
                    }
                    if let Some(dm) = dm_col[key]
                        && c_minus != 0.0
                    {
                        entries.push((dm, rf[t] * c_minus));
                    }
                }
                lp.add_row(f64::NEG_INFINITY, 0.0, &entries)
                    .map_err(|e| format!("cvar row: {e}"))?;
            }
            if let Some(fl) = floors[t] {
                let mut entries = vec![(eta_col[t], 1.0)];
                for sc in 0..s {
                    entries.push((u_col[t * s + sc], -probs[sc] / alpha));
                }
                lp.add_row(fl, f64::INFINITY, &entries)
                    .map_err(|e| format!("cvar floor row: {e}"))?;
            }
        }
    }

    let sol = SimplexSolver::default()
        .solve(&lp)
        .map_err(|e| format!("simplex failed: {e}"))?;
    if sol.status != LpStatus::Optimal {
        return Err(format!("reference LP status: {}", sol.status.as_str()));
    }
    Ok(sol.objective)
}

// ---------------------------------------------------------------------------------------------
// Bug fix e09e4a3 / 637123b / 714ccd3 / d653a43 / 8f1c953:
// M5 CVaR floor dual multiplier xi_t >= 0, BZ decomposition bound vs extensive LP,
// attribute & smooth target rows, cell consolidation, and lagged stochastic precedence.
// ---------------------------------------------------------------------------------------------

#[test]
fn prop_bz_decomposition_matches_extensive_lp_with_cvar_floors_rows_and_lags() {
    let mut active_floor_trials = 0usize;
    run_property(
        "bz_decomposition_matches_extensive_lp_with_cvar_floors_rows_and_lags",
        0xE09E_4A35_0001,
        36,
        |rng, trial| {
            let n = rng.range_usize(6, 11);
            let s = rng.range_usize(3, 6);
            let tt = rng.range_usize(2, 4);
            let tonnes: Vec<f64> = (0..n).map(|_| rng.range_f64(60.0, 140.0)).collect();
            let cu: Vec<f64> = (0..n * s).map(|_| rng.range_f64(0.15, 1.4)).collect();
            let probs = random_probs(rng, s);
            let arcs = random_dag(rng, n, 0.45);
            let use_lags = trial % 3 == 0 && tt >= 3;
            let lags: Vec<u32> = (0..arcs.len())
                .map(|_| rng.range_usize(0, 2) as u32)
                .collect();
            let arc_lags = use_lags.then_some(lags.as_slice());

            let horizon = Horizon::new(
                vec![1.0; tt],
                rng.range_f64(0.05, 0.15),
                Some(rng.range_f64(0.05, 0.25)),
                None,
            )
            .unwrap();
            let dests = mill_waste_dests();
            let total_t: f64 = tonnes.iter().sum();
            let per_t = total_t / tt as f64;

            let mut rows = vec![
                TargetRow::new(
                    "mine_cap".into(),
                    "total_tonnes".into(),
                    Some(vec![Some(0.2 * per_t); tt]),
                    Some(vec![Some(0.95 * per_t); tt]),
                    Some(rng.range_f64(2.0, 8.0)),
                    Some(rng.range_f64(4.0, 12.0)),
                    None,
                    false,
                )
                .unwrap(),
                TargetRow::new(
                    "mill_ore".into(),
                    "ore_tonnes:mill".into(),
                    None,
                    Some(vec![Some(0.75 * per_t); tt]),
                    None,
                    Some(rng.range_f64(5.0, 15.0)),
                    None,
                    false,
                )
                .unwrap(),
            ];
            // Include attribute and smooth target rows (d653a43).
            if trial % 2 == 0 {
                rows.push(
                    TargetRow::new(
                        "cu_attr".into(),
                        if rng.gen_bool() {
                            "attribute:cu:mill".into()
                        } else {
                            "attribute:cu".into()
                        },
                        None,
                        Some(vec![Some(0.45 * per_t); tt]),
                        None,
                        Some(rng.range_f64(3.0, 10.0)),
                        None,
                        false,
                    )
                    .unwrap(),
                );
            }
            if trial % 2 == 1 {
                rows.push(
                    TargetRow::new(
                        "smooth_rock".into(),
                        "total_tonnes".into(),
                        None,
                        None,
                        Some(rng.range_f64(1.0, 5.0)),
                        Some(rng.range_f64(1.0, 5.0)),
                        None,
                        true,
                    )
                    .unwrap(),
                );
            }
            if trial % 4 == 0 {
                rows.push(
                    TargetRow::new(
                        "mill_grade".into(),
                        "grade:mill:cu".into(),
                        Some(vec![Some(0.45); tt]),
                        Some(vec![Some(1.1); tt]),
                        Some(rng.range_f64(4.0, 12.0)),
                        Some(rng.range_f64(4.0, 12.0)),
                        None,
                        false,
                    )
                    .unwrap(),
                );
            }

            let src =
                DenseRealizations::new(n, s, &tonnes, vec![("cu".into(), &cu)], None).unwrap();

            let alpha = rng.range_f64(0.25, 0.75);
            let weight = rng.range_f64(0.05, 0.45);

            // First run without a floor to calibrate a feasible (sometimes binding) CVaR floor
            // on even trials, so xi_t > 0 is genuinely exercised without infeasible random draws.
            let mut floor_vec = vec![None; tt];
            if trial % 2 == 0 {
                let probe_sched = schedule_stochastic(
                    &src,
                    Some(&probs),
                    &arcs,
                    arc_lags,
                    &horizon,
                    &dests,
                    &rows,
                    &[],
                    Some(PeriodCvar::new(alpha, weight, None).unwrap()),
                    DestinationStage::Recourse,
                    &BTreeMap::new(),
                    None,
                    &[],
                    &StochasticSettings {
                        exact_threshold: 0,
                        seed: 1000 + trial as u64,
                        ..StochasticSettings::default()
                    },
                )
                .map_err(|e| format!("probe solve failed: {e}"))?;
                // Pick period 0 floor right at or slightly below probe's period 0 CVaR
                // (guaranteed integer-feasible since probe schedule already achieves it!).
                let c0 = probe_sched.period_cvar[0];
                floor_vec[0] = Some(c0 - 1e-3 * c0.abs().max(1.0));
                active_floor_trials += 1;
            }
            let cvar = Some(
                PeriodCvar::new(
                    alpha,
                    weight,
                    if floor_vec.iter().any(Option::is_some) {
                        Some(floor_vec)
                    } else {
                        None
                    },
                )
                .unwrap(),
            );

            let mut settings = StochasticSettings {
                exact_threshold: if trial % 2 == 0 { 2000 } else { 0 },
                node_limit: 5000,
                seed: 2000 + trial as u64,
                ..StochasticSettings::default()
            };
            // Exercise BZ cell consolidation settings (714ccd3).
            settings.bz.consolidate_above = rng.pick(&[0, 2, usize::MAX]);
            settings.bz.rel_tol = 1e-6;

            let res = schedule_stochastic(
                &src,
                Some(&probs),
                &arcs,
                arc_lags,
                &horizon,
                &dests,
                &rows,
                &[],
                cvar.clone(),
                DestinationStage::Recourse,
                &BTreeMap::new(),
                None,
                &[],
                &settings,
            )
            .map_err(|e| format!("schedule_stochastic failed: {e}"))?;

            let err = res.verify().map_err(|e| format!("verify() failed: {e}"))?;
            if err > 1e-6 {
                return Err(format!("verify() residual {err} > 1e-6"));
            }

            let ext_lp = solve_reference_extensive_lp(
                &tonnes,
                &cu,
                s,
                &probs,
                &arcs,
                arc_lags,
                &horizon,
                &dests,
                &rows,
                &res.resolved_penalties,
                cvar.as_ref(),
            )?;

            let bz_ub = res.lp_upper_bound.ok_or("missing lp_upper_bound")?;
            let scale = ext_lp.abs().max(1.0);
            let rel_diff = (bz_ub - ext_lp).abs() / scale;
            if rel_diff > 1e-4 {
                return Err(format!(
                    "BZ bound {bz_ub} disagrees with extensive LP {ext_lp} (rel_diff={rel_diff})"
                ));
            }
            if res.objective > bz_ub + 1e-5 * bz_ub.abs().max(1.0) {
                return Err(format!(
                    "objective {} exceeds lp_upper_bound {bz_ub}",
                    res.objective
                ));
            }

            // Check lagged / unlagged precedence on scheduled periods.
            for (idx_arc, &(i, j)) in arcs.iter().enumerate() {
                let (pi, pj) = (res.period[i as usize], res.period[j as usize]);
                if pi >= 0 {
                    let min_gap = match arc_lags {
                        Some(lags) => 1 + lags[idx_arc] as i32,
                        None => 0,
                    };
                    if pj < 0 || pi < pj + min_gap {
                        return Err(format!(
                            "arc ({i}, {j}) violated: pi={pi}, pj={pj}, min_gap={min_gap}"
                        ));
                    }
                }
            }

            // Check smooth row deviation equations if present.
            for (r, row) in rows.iter().enumerate() {
                if !row.smooth {
                    continue;
                }
                for t in 1..tt {
                    for sc in 0..s {
                        let k = (r * tt + t) * s + sc;
                        let delta = res.row_a[k] - res.row_a[k - s];
                        if (res.surplus[k] - delta.max(0.0)).abs() > 1e-7
                            || (res.shortfall[k] - (-delta).max(0.0)).abs() > 1e-7
                        {
                            return Err(format!(
                                "smooth row mismatch r={r} t={t} sc={sc}: delta={delta} sur={} sh={}",
                                res.surplus[k], res.shortfall[k]
                            ));
                        }
                    }
                }
            }

            Ok(())
        },
    );
    assert!(active_floor_trials >= 15);
}

// ---------------------------------------------------------------------------------------------
// Bug fix d7cef0f:
// "fix: meet tight lower limits with paced list schedules and paired cone moves"
// Verifies feasibility, non-anticipativity (scenario-independent extraction period),
// lagged precedence, and verify() on tight lower targets with high shortfall penalties.
// ---------------------------------------------------------------------------------------------

#[test]
fn prop_tight_lower_targets_non_anticipativity_and_precedence() {
    run_property(
        "tight_lower_targets_non_anticipativity_and_precedence",
        0xD7CE_F0F0_0001,
        40,
        |rng, trial| {
            let n = rng.range_usize(8, 15);
            let s = rng.range_usize(3, 6);
            let tt = rng.range_usize(3, 5);
            let tonnes: Vec<f64> = (0..n).map(|_| rng.range_f64(80.0, 160.0)).collect();
            let cu: Vec<f64> = (0..n * s).map(|_| rng.range_f64(0.1, 1.5)).collect();
            let probs = random_probs(rng, s);
            let arcs = random_dag(rng, n, 0.4);
            let use_lags = trial % 2 == 0;
            let lags: Vec<u32> = (0..arcs.len())
                .map(|_| rng.range_usize(0, 2) as u32)
                .collect();
            let arc_lags = use_lags.then_some(lags.as_slice());

            let total_t: f64 = tonnes.iter().sum();
            let per_t = total_t / tt as f64;
            // Tight lower limit close to upper limit with steep shortfall penalty.
            let rows = vec![
                TargetRow::new(
                    "tight_rock".into(),
                    "total_tonnes".into(),
                    Some(vec![Some(0.70 * per_t); tt]),
                    Some(vec![Some(0.85 * per_t); tt]),
                    Some(rng.range_f64(40.0, 120.0)),
                    Some(rng.range_f64(30.0, 100.0)),
                    None,
                    false,
                )
                .unwrap(),
                TargetRow::new(
                    "tight_ore".into(),
                    "ore_tonnes:mill".into(),
                    Some(vec![Some(0.35 * per_t); tt]),
                    Some(vec![Some(0.65 * per_t); tt]),
                    Some(rng.range_f64(25.0, 80.0)),
                    Some(rng.range_f64(25.0, 80.0)),
                    None,
                    false,
                )
                .unwrap(),
            ];

            let horizon = Horizon::new(vec![1.0; tt], 0.1, Some(0.15), None).unwrap();
            let dests = mill_waste_dests();
            let src =
                DenseRealizations::new(n, s, &tonnes, vec![("cu".into(), &cu)], None).unwrap();
            let stage = rng.pick(&[
                DestinationStage::Recourse,
                DestinationStage::FirstStage,
                DestinationStage::Both,
            ]);
            let settings = StochasticSettings {
                // Alternate heuristic (d7cef0f paced list schedules / cone moves) and exact MIP.
                exact_threshold: if trial % 3 == 0 { 2000 } else { 0 },
                node_limit: 4000,
                seed: 3000 + trial as u64,
                ..StochasticSettings::default()
            };

            let res = schedule_stochastic(
                &src,
                Some(&probs),
                &arcs,
                arc_lags,
                &horizon,
                &dests,
                &rows,
                &[],
                None,
                stage,
                &BTreeMap::new(),
                None,
                &[],
                &settings,
            )
            .map_err(|e| format!("schedule_stochastic failed: {e}"))?;

            let err = res.verify().map_err(|e| format!("verify() failed: {e}"))?;
            if err > 1e-6 {
                return Err(format!("verify() residual {err} > 1e-6"));
            }

            // Non-anticipativity: a single extraction period per unit shared across all scenarios.
            if res.period.len() != n {
                return Err(format!("period.len() {} != {n}", res.period.len()));
            }
            for sc in 0..s {
                let mut mined_by_t = vec![0.0; tt];
                for i in 0..n {
                    let p = res.period[i];
                    let d = res.destination[i * s + sc];
                    if p == UNMINED {
                        if d != -1 {
                            return Err(format!(
                                "unmined unit {i} has destination {d} in scenario {sc}"
                            ));
                        }
                    } else {
                        if d < 0 || d as usize >= dests.len() {
                            return Err(format!(
                                "mined unit {i} has invalid destination {d} in scenario {sc}"
                            ));
                        }
                        mined_by_t[p as usize] += tonnes[i];
                    }
                }
                for (t, &got) in mined_by_t.iter().enumerate() {
                    let reported = res.mined_tonnes[t * s + sc];
                    if (got - reported).abs() > 1e-9 * got.max(1.0) {
                        return Err(format!(
                            "non-anticipative mined_tonnes mismatch t={t} sc={sc}: {got} vs {reported}"
                        ));
                    }
                }
            }

            // First-stage destinations must also be scenario-independent when stage == FirstStage.
            if stage == DestinationStage::FirstStage {
                for i in 0..n {
                    let d0 = res.destination[i * s];
                    for sc in 1..s {
                        if res.destination[i * s + sc] != d0 {
                            return Err(format!(
                                "FirstStage unit {i} routed differently across scenarios: {d0} vs {}",
                                res.destination[i * s + sc]
                            ));
                        }
                    }
                }
            }

            if stage == DestinationStage::Both
                && let Some(vri) = res.value_of_recourse_information
                && vri < -1e-9
            {
                return Err(format!("value_of_recourse_information {vri} < 0"));
            }

            // Precedence (with optional lags).
            for (idx_arc, &(i, j)) in arcs.iter().enumerate() {
                let (pi, pj) = (res.period[i as usize], res.period[j as usize]);
                if pi >= 0 {
                    let gap = match arc_lags {
                        Some(lags) => 1 + lags[idx_arc] as i32,
                        None => 0,
                    };
                    if pj < 0 || pi < pj + gap {
                        return Err(format!(
                            "precedence ({i}, {j}) gap {gap} violated: pi={pi}, pj={pj}"
                        ));
                    }
                }
            }

            Ok(())
        },
    );
}

// ---------------------------------------------------------------------------------------------
// Bug fix 5fcb76c / bc4fa6e:
// "feat(stochastic): stockpile recourse, scenario subsets, and stockpile BZ relaxation"
// Verifies v_bin <= v_true <= v_bin + delta_v_bound in every scenario, non-negative stockpile
// inventories and mass conservation, LP bound validity, and exact equivalence between
// scenario subsets and sliced realizations.
// ---------------------------------------------------------------------------------------------

#[test]
fn prop_stockpile_recourse_bounds_and_nonneg_inventory() {
    run_property(
        "stockpile_recourse_bounds_and_nonneg_inventory",
        0x5FCB_76C0_0001,
        32,
        |rng, trial| {
            let n = rng.range_usize(6, 11);
            let s = rng.range_usize(3, 5);
            let tt = rng.range_usize(3, 5);
            let tonnes: Vec<f64> = (0..n).map(|_| rng.range_f64(80.0, 150.0)).collect();
            let cu: Vec<f64> = (0..n * s).map(|_| rng.range_f64(0.2, 1.3)).collect();
            let probs = random_probs(rng, s);
            let arcs = random_dag(rng, n, 0.4);

            let total_t: f64 = tonnes.iter().sum();
            let per_t = total_t / tt as f64;
            let rows = vec![
                TargetRow::new(
                    "mill_cap".into(),
                    "ore_tonnes:mill".into(),
                    None,
                    Some(vec![Some(0.55 * per_t); tt]),
                    None,
                    Some(rng.range_f64(15.0, 40.0)),
                    None,
                    false,
                )
                .unwrap(),
            ];
            let pile = StockpileSpec {
                name: "lg".into(),
                binning_attribute: "cu".into(),
                num_bins: rng.range_usize(2, 4),
                bin_edges: None,
                edge_method: EdgeMethod::Dp,
                min_grade: Some(0.25),
                max_grade: Some(1.1),
                max_capacity_tonnes: Some(rng.range_f64(250.0, 600.0)),
                holding_cost_per_t: rng.range_f64(0.05, 0.3),
                reclaim_destinations: vec!["mill".into()],
                reclaim_cost_per_t: rng.range_f64(0.2, 1.5),
            };
            let cvar = if trial % 2 == 0 {
                Some(
                    PeriodCvar::new(rng.range_f64(0.3, 0.7), rng.range_f64(0.1, 0.4), None)
                        .unwrap(),
                )
            } else {
                None
            };
            let horizon = Horizon::new(vec![1.0; tt], 0.1, Some(0.2), None).unwrap();
            let dests = mill_waste_dests();
            let src =
                DenseRealizations::new(n, s, &tonnes, vec![("cu".into(), &cu)], None).unwrap();
            let settings = StochasticSettings {
                exact_threshold: if trial % 2 == 0 { 2000 } else { 0 },
                node_limit: 4000,
                seed: 4000 + trial as u64,
                ..StochasticSettings::default()
            };

            let res = schedule_stochastic(
                &src,
                Some(&probs),
                &arcs,
                None,
                &horizon,
                &dests,
                &rows,
                &[pile],
                cvar.clone(),
                DestinationStage::Recourse,
                &BTreeMap::new(),
                None,
                &[],
                &settings,
            )
            .map_err(|e| format!("schedule_stochastic with stockpile failed: {e}"))?;

            let err = res.verify().map_err(|e| format!("verify() failed: {e}"))?;
            if err > 1e-6 {
                return Err(format!("verify() residual {err} > 1e-6"));
            }

            // Bracket invariant in every scenario: v_bin <= v_true <= v_bin + delta_v_bound.
            for sc in 0..s {
                let scale = res.v_bin[sc].abs().max(res.v_true[sc].abs()).max(1.0);
                let tol = 1e-9 * scale;
                if res.delta_v_bound[sc] < -tol {
                    return Err(format!(
                        "scenario {sc}: negative delta_v_bound {}",
                        res.delta_v_bound[sc]
                    ));
                }
                if res.v_true[sc] < res.v_bin[sc] - tol {
                    return Err(format!(
                        "scenario {sc}: v_true {} < v_bin {}",
                        res.v_true[sc], res.v_bin[sc]
                    ));
                }
                if res.v_true[sc] > res.v_bin[sc] + res.delta_v_bound[sc] + tol {
                    return Err(format!(
                        "scenario {sc}: v_true {} > v_bin {} + delta_v_bound {}",
                        res.v_true[sc], res.v_bin[sc], res.delta_v_bound[sc]
                    ));
                }
            }

            // Non-negative stockpile inventories and inflows/reclaims.
            for (k, &v) in res.bin_closing_tonnes.iter().enumerate() {
                if v < -1e-9 {
                    return Err(format!("bin_closing_tonnes[{k}] = {v} < 0"));
                }
            }
            for (k, &v) in res.bin_inflow_tonnes.iter().enumerate() {
                if v < -1e-9 {
                    return Err(format!("bin_inflow_tonnes[{k}] = {v} < 0"));
                }
            }
            for (k, &v) in res.bin_reclaim_tonnes.iter().enumerate() {
                if v < -1e-9 {
                    return Err(format!("bin_reclaim_tonnes[{k}] = {v} < 0"));
                }
            }
            for (k, &v) in res.bin_closing_metal.iter().enumerate() {
                if v < -1e-9 {
                    return Err(format!("bin_closing_metal[{k}] = {v} < 0"));
                }
            }

            // Stockpile BZ relaxation bounds the schedule objective.
            let ub = res.lp_upper_bound.ok_or("missing lp_upper_bound")?;
            if res.objective > ub + 1e-5 * ub.abs().max(1.0) {
                return Err(format!(
                    "stockpile objective {} exceeds lp_upper_bound {ub}",
                    res.objective
                ));
            }

            // Sending nothing to the stockpile is one feasible recourse plan, so v_bin >= plain CF.
            let plain = evaluate_fixed_schedule(
                &src,
                Some(&probs),
                &horizon,
                &dests,
                &rows,
                &[],
                cvar,
                DestinationStage::Recourse,
                &BTreeMap::new(),
                &res.period,
                4,
                None,
            )
            .map_err(|e| format!("plain eval failed: {e}"))?;
            for sc in 0..s {
                let plain_cf: f64 = (0..tt).map(|t| plain.period_cash_flow[t * s + sc]).sum();
                let tol = 1e-7 * plain_cf.abs().max(1.0);
                if res.v_bin[sc] < plain_cf - tol {
                    return Err(format!(
                        "scenario {sc}: stockpile v_bin {} < plain cash flow {plain_cf}",
                        res.v_bin[sc]
                    ));
                }
            }

            Ok(())
        },
    );
}

#[test]
fn prop_scenario_subset_equals_sliced_realizations() {
    run_property(
        "scenario_subset_equals_sliced_realizations",
        0x5FCB_76C0_0002,
        40,
        |rng, trial| {
            let n = rng.range_usize(5, 9);
            let s = rng.range_usize(4, 8);
            let tt = rng.range_usize(2, 4);
            let tonnes: Vec<f64> = (0..n).map(|_| rng.range_f64(70.0, 140.0)).collect();
            let cu: Vec<f64> = (0..n * s).map(|_| rng.range_f64(0.1, 1.4)).collect();
            let probs = random_probs(rng, s);
            let arcs = random_dag(rng, n, 0.4);

            // Random shuffled non-empty subset of scenarios.
            let mut perm: Vec<usize> = (0..s).collect();
            for i in (1..s).rev() {
                let j = rng.range_usize(0, i + 1);
                perm.swap(i, j);
            }
            let k_keep = rng.range_usize(1, s);
            let keep: Vec<usize> = perm[..k_keep].to_vec();

            let warnings: Vec<(usize, String, String)> = (0..s)
                .filter(|_| rng.gen_bool())
                .map(|sc| (sc, format!("warn_{sc}"), format!("msg_{sc}")))
                .collect();

            let total_t: f64 = tonnes.iter().sum();
            let rows = vec![
                TargetRow::new(
                    "cap".into(),
                    "total_tonnes".into(),
                    None,
                    Some(vec![Some(0.75 * total_t / tt as f64); tt]),
                    None,
                    Some(10.0),
                    None,
                    false,
                )
                .unwrap(),
            ];
            let horizon = Horizon::new(vec![1.0; tt], 0.1, Some(0.15), None).unwrap();
            let dests = mill_waste_dests();
            let cvar = if trial % 2 == 0 {
                Some(PeriodCvar::new(0.5, 0.25, None).unwrap())
            } else {
                None
            };
            let settings = StochasticSettings {
                exact_threshold: if trial % 2 == 0 { 2000 } else { 0 },
                node_limit: 3000,
                seed: 5000 + trial as u64,
                ..StochasticSettings::default()
            };

            let src =
                DenseRealizations::new(n, s, &tonnes, vec![("cu".into(), &cu)], None).unwrap();
            let sub_res = schedule_stochastic(
                &src,
                Some(&probs),
                &arcs,
                None,
                &horizon,
                &dests,
                &rows,
                &[],
                cvar.clone(),
                DestinationStage::Recourse,
                &BTreeMap::new(),
                Some(&keep),
                &warnings,
                &settings,
            )
            .map_err(|e| format!("subset solve failed: {e}"))?;

            // Manually slice realizations and renormalize probabilities.
            let cu_slice = cu.as_slice();
            let sliced_cu: Vec<f64> = (0..n)
                .flat_map(|i| keep.iter().map(move |&sc| cu_slice[i * s + sc]))
                .collect();
            let p_sum: f64 = keep.iter().map(|&sc| probs[sc]).sum();
            let sliced_probs: Vec<f64> = keep.iter().map(|&sc| probs[sc] / p_sum).collect();
            let sliced_src =
                DenseRealizations::new(n, k_keep, &tonnes, vec![("cu".into(), &sliced_cu)], None)
                    .unwrap();
            let direct_res = schedule_stochastic(
                &sliced_src,
                Some(&sliced_probs),
                &arcs,
                None,
                &horizon,
                &dests,
                &rows,
                &[],
                cvar,
                DestinationStage::Recourse,
                &BTreeMap::new(),
                None,
                &[],
                &settings,
            )
            .map_err(|e| format!("direct sliced solve failed: {e}"))?;

            if sub_res.period != direct_res.period {
                return Err(format!(
                    "period mismatch: subset {:?} vs direct {:?}",
                    sub_res.period, direct_res.period
                ));
            }
            let scale = direct_res.objective.abs().max(1.0);
            if (sub_res.objective - direct_res.objective).abs() > 1e-8 * scale {
                return Err(format!(
                    "objective mismatch: subset {} vs direct {}",
                    sub_res.objective, direct_res.objective
                ));
            }
            if (sub_res.expected_npv - direct_res.expected_npv).abs() > 1e-8 * scale {
                return Err(format!(
                    "expected_npv mismatch: subset {} vs direct {}",
                    sub_res.expected_npv, direct_res.expected_npv
                ));
            }
            if sub_res.scenario_ids != keep || sub_res.provenance.scenarios != keep {
                return Err(format!(
                    "scenario_ids mismatch: {:?} vs keep {:?}",
                    sub_res.scenario_ids, keep
                ));
            }
            let want_warnings: Vec<_> = warnings
                .into_iter()
                .filter(|w| keep.contains(&w.0))
                .collect();
            if sub_res.scenario_warnings != want_warnings {
                return Err(format!(
                    "scenario_warnings mismatch: {:?} vs {:?}",
                    sub_res.scenario_warnings, want_warnings
                ));
            }

            Ok(())
        },
    );
}

// ---------------------------------------------------------------------------------------------
// Bug fix 9471bc6 (evaluate_fixed_schedule), ae28d4a (transition depth study),
// and 7f46593 (reblocked stochastic units):
// - evaluate_fixed_schedule reproduces schedule_stochastic's objective, expected_npv, and
//   per-scenario cash flows.
// - Reblocked stochastic unit sums conserve SMU tonnes, per-destination metal, and value
//   in every scenario (verify_balance() <= 1e-9).
// - TransitionStudy conserves pit + pillar + stope + other == total and selects optimal depth.
// ---------------------------------------------------------------------------------------------

#[test]
fn prop_evaluate_fixed_schedule_reproduces_scheduled_metrics() {
    run_property(
        "evaluate_fixed_schedule_reproduces_scheduled_metrics",
        0x9471_BC60_0001,
        40,
        |rng, trial| {
            let n = rng.range_usize(6, 11);
            let s = rng.range_usize(3, 6);
            let tt = rng.range_usize(2, 4);
            let tonnes: Vec<f64> = (0..n).map(|_| rng.range_f64(70.0, 150.0)).collect();
            let cu: Vec<f64> = (0..n * s).map(|_| rng.range_f64(0.15, 1.4)).collect();
            let probs = random_probs(rng, s);
            let arcs = random_dag(rng, n, 0.4);
            let total_t: f64 = tonnes.iter().sum();
            let per_t = total_t / tt as f64;

            let mut rows = vec![
                TargetRow::new(
                    "mine".into(),
                    "total_tonnes".into(),
                    Some(vec![Some(0.3 * per_t); tt]),
                    Some(vec![Some(0.85 * per_t); tt]),
                    Some(8.0),
                    Some(12.0),
                    None,
                    false,
                )
                .unwrap(),
            ];
            let use_pile = trial % 3 == 0;
            if !use_pile && trial % 2 == 0 {
                rows.push(
                    TargetRow::new(
                        "smooth_ore".into(),
                        "ore_tonnes:mill".into(),
                        None,
                        None,
                        Some(3.0),
                        Some(3.0),
                        None,
                        true,
                    )
                    .unwrap(),
                );
            }
            let stage = if use_pile {
                DestinationStage::Recourse
            } else {
                rng.pick(&[
                    DestinationStage::Recourse,
                    DestinationStage::FirstStage,
                    DestinationStage::Both,
                ])
            };
            let piles = if use_pile {
                vec![StockpileSpec {
                    name: "sp".into(),
                    binning_attribute: "cu".into(),
                    num_bins: 2,
                    bin_edges: None,
                    edge_method: EdgeMethod::Dp,
                    min_grade: Some(0.25),
                    max_grade: Some(1.0),
                    max_capacity_tonnes: Some(300.0),
                    holding_cost_per_t: 0.1,
                    reclaim_destinations: vec!["mill".into()],
                    reclaim_cost_per_t: 0.5,
                }]
            } else {
                vec![]
            };
            let cvar = if trial % 2 == 1 {
                Some(
                    PeriodCvar::new(rng.range_f64(0.3, 0.7), rng.range_f64(0.1, 0.4), None)
                        .unwrap(),
                )
            } else {
                None
            };
            let horizon = Horizon::new(vec![1.0; tt], 0.1, Some(0.15), None).unwrap();
            let dests = mill_waste_dests();
            let src =
                DenseRealizations::new(n, s, &tonnes, vec![("cu".into(), &cu)], None).unwrap();
            let settings = StochasticSettings {
                chunk_units: rng.range_usize(1, n + 2),
                exact_threshold: if trial % 2 == 0 { 2000 } else { 0 },
                node_limit: 3000,
                seed: 6000 + trial as u64,
                ..StochasticSettings::default()
            };

            let res = schedule_stochastic(
                &src,
                Some(&probs),
                &arcs,
                None,
                &horizon,
                &dests,
                &rows,
                &piles,
                cvar.clone(),
                stage,
                &BTreeMap::new(),
                None,
                &[],
                &settings,
            )
            .map_err(|e| format!("schedule_stochastic failed: {e}"))?;

            let ev = evaluate_fixed_schedule(
                &src,
                Some(&probs),
                &horizon,
                &dests,
                &rows,
                &piles,
                cvar,
                stage,
                &BTreeMap::new(),
                &res.period,
                rng.range_usize(1, n + 2),
                None,
            )
            .map_err(|e| format!("evaluate_fixed_schedule failed: {e}"))?;

            if ev.method != "fixed" || ev.lp_upper_bound.is_some() {
                return Err(format!(
                    "expected method='fixed' and lp_upper_bound=None, got {} / {:?}",
                    ev.method, ev.lp_upper_bound
                ));
            }
            let scale = res.objective.abs().max(1.0);
            if (ev.objective - res.objective).abs() > 1e-9 * scale {
                return Err(format!(
                    "objective mismatch: fixed {} vs sched {}",
                    ev.objective, res.objective
                ));
            }
            if (ev.expected_npv - res.expected_npv).abs() > 1e-9 * res.expected_npv.abs().max(1.0) {
                return Err(format!(
                    "expected_npv mismatch: fixed {} vs sched {}",
                    ev.expected_npv, res.expected_npv
                ));
            }
            for (k, (&a, &b)) in ev
                .period_cash_flow
                .iter()
                .zip(&res.period_cash_flow)
                .enumerate()
            {
                if (a - b).abs() > 1e-9 * b.abs().max(1.0) {
                    return Err(format!("period_cash_flow[{k}] mismatch: {a} vs {b}"));
                }
            }
            if ev.destination != res.destination {
                return Err("destination mismatch between fixed eval and schedule".into());
            }
            ev.verify()
                .map_err(|e| format!("fixed eval verify() failed: {e}"))?;
            Ok(())
        },
    );
}

#[test]
fn prop_reblocked_stochastic_conserves_smu_tonnes_metal_and_value() {
    run_property(
        "reblocked_stochastic_conserves_smu_tonnes_metal_and_value",
        0x7F46_5930_0001,
        48,
        |rng, trial| {
            let count = [
                rng.range_usize(3, 6),
                rng.range_usize(3, 6),
                rng.range_usize(2, 5),
            ];
            let factor = [
                rng.range_usize(1, 4),
                rng.range_usize(1, 4),
                rng.range_usize(1, 3),
            ];
            let n = count[0] * count[1] * count[2];
            let s = rng.range_usize(2, 5);
            let dests = mill_waste_dests();

            let tonnes: Vec<f64> = (0..n).map(|_| rng.range_f64(50.0, 200.0)).collect();
            let det_cu: Vec<f64> = (0..n).map(|_| rng.range_f64(0.1, 1.3)).collect();
            let det_aux: Vec<f64> = (0..n).map(|_| rng.range_f64(0.5, 4.0)).collect();
            let smus = SmuInput {
                origin: [0.0, 0.0, 0.0],
                size: [10.0, 10.0, 10.0],
                count,
                cell: (0..n as u64).collect(),
                tonnes: tonnes.clone(),
                attributes: BTreeMap::from([
                    ("cu".to_string(), det_cu.clone()),
                    ("hardness".to_string(), det_aux.clone()),
                ]),
                values: None,
            };
            let units = reblock_smus(smus, factor, &dests)
                .map_err(|e| format!("reblock_smus failed: {e}"))?;

            // Randomly choose which SMUs receive realizations vs keep deterministic grades.
            let realized_mask: Vec<bool> = (0..n).map(|_| rng.unit() < 0.7).collect();
            let mut real_cu = vec![0.0; n * s];
            for i in 0..n {
                for sc in 0..s {
                    real_cu[i * s + sc] = if realized_mask[i] {
                        rng.range_f64(0.05, 1.6)
                    } else {
                        det_cu[i]
                    };
                }
            }

            let realized_ids: Vec<u64> = (0..n as u64)
                .filter(|&i| realized_mask[i as usize])
                .collect();

            // Aggregate in randomized multi-chunk splits and compare with single-chunk.
            let real_cu_slice = real_cu.as_slice();
            let agg_with = |chunks: &[&[u64]]| -> Result<_, String> {
                let mut agg = RealizationAggregator::new(&units, &["cu".to_string()], s, None)
                    .map_err(|e| format!("aggregator new: {e}"))?;
                for &ch in chunks {
                    let vals: Vec<f64> = ch
                        .iter()
                        .flat_map(|&smu| (0..s).map(move |sc| real_cu_slice[smu as usize * s + sc]))
                        .collect();
                    agg.add(SmuChunkView {
                        smu: ch,
                        attributes: &[&vals],
                        values: None,
                    })
                    .map_err(|e| format!("aggregator add: {e}"))?;
                }
                agg.finish().map_err(|e| format!("aggregator finish: {e}"))
            };

            let whole = agg_with(&[realized_ids.as_slice()])?;
            let split_a = realized_ids.len() / 3;
            let split_b = (2 * realized_ids.len()) / 3;
            let chunked = agg_with(&[
                &realized_ids[..split_a],
                &realized_ids[split_a..split_b],
                &realized_ids[split_b..],
            ])?;
            if whole != chunked {
                return Err("multi-chunk aggregation differs from single-chunk".into());
            }

            let bal = whole
                .verify_balance()
                .map_err(|e| format!("verify_balance failed: {e}"))?;
            if bal > 1e-9 {
                return Err(format!("verify_balance residual {bal} > 1e-9"));
            }

            // Independently sum SMU tonnes, per-destination metal, and value in every scenario.
            let (nu, nd, na) = (units.num_units(), dests.len(), whole.attribute_names.len());
            let cu_idx = whole
                .attribute_names
                .iter()
                .position(|a| a == "cu")
                .unwrap();
            let aux_idx = whole
                .attribute_names
                .iter()
                .position(|a| a == "hardness")
                .unwrap();
            for sc in 0..s {
                let mut want_t = vec![0.0; nu * nd];
                let mut want_m = vec![0.0; nu * nd * na];
                let mut want_v = vec![0.0; nu];
                for i in 0..n {
                    let t = tonnes[i];
                    let g = real_cu[i * s + sc];
                    let h = det_aux[i];
                    let v_mill = dests[0].value(t, g);
                    let v_waste = dests[1].value(t, 0.0);
                    // Waste breaks ties.
                    let (d, v) = if v_mill > v_waste {
                        (0, v_mill)
                    } else {
                        (1, v_waste)
                    };
                    let u = units.smu_unit[i] as usize;
                    want_t[u * nd + d] += t;
                    want_m[(u * nd + d) * na + cu_idx] += t * g;
                    want_m[(u * nd + d) * na + aux_idx] += t * h;
                    want_v[u] += v;
                }
                for u in 0..nu {
                    let v_got = whole.value[u * s + sc];
                    if (v_got - want_v[u]).abs() > 1e-9 * want_v[u].abs().max(1.0) {
                        return Err(format!("unit {u} sc {sc}: value {v_got} != {}", want_v[u]));
                    }
                    for d in 0..nd {
                        let k = (u * s + sc) * nd + d;
                        let t_got = whole.tonnes[k];
                        if (t_got - want_t[u * nd + d]).abs() > 1e-9 * want_t[u * nd + d].max(1.0) {
                            return Err(format!(
                                "unit {u} sc {sc} d {d}: tonnes {t_got} != {}",
                                want_t[u * nd + d]
                            ));
                        }
                        for a in 0..na {
                            let m_got = whole.metal[k * na + a];
                            let m_want = want_m[(u * nd + d) * na + a];
                            if (m_got - m_want).abs() > 1e-9 * m_want.max(1.0) {
                                return Err(format!(
                                    "unit {u} sc {sc} d {d} a {a}: metal {m_got} != {m_want}"
                                ));
                            }
                        }
                    }
                }
            }

            // End-to-end reblocked scheduling check on a subset of trials.
            if trial < 12 {
                let [ux, uy, uz] = units.unit_count;
                let mut lattice_arcs = Vec::new();
                for iz in 0..uz.saturating_sub(1) {
                    for iy in 0..uy {
                        for ix in 0..ux {
                            let child = (ix + ux * (iy + uy * iz)) as u64;
                            let parent = (ix + ux * (iy + uy * (iz + 1))) as u64;
                            lattice_arcs.push((child, parent));
                        }
                    }
                }
                let tt = 3;
                let horizon = Horizon::new(vec![1.0; tt], 0.1, None, None).unwrap();
                let total_t: f64 = units.tonnes.iter().sum();
                let rows = vec![
                    TargetRow::new(
                        "cap".into(),
                        "total_tonnes".into(),
                        None,
                        Some(vec![Some(0.6 * total_t); tt]),
                        None,
                        Some(5.0),
                        None,
                        false,
                    )
                    .unwrap(),
                ];
                let sched = schedule_reblocked_stochastic(
                    &units,
                    &whole,
                    &lattice_arcs,
                    None,
                    &horizon,
                    &rows,
                    None,
                    &StochasticSettings {
                        exact_threshold: 0,
                        seed: 7000 + trial as u64,
                        ..StochasticSettings::default()
                    },
                )
                .map_err(|e| format!("schedule_reblocked_stochastic failed: {e}"))?;
                let err = sched
                    .verify()
                    .map_err(|e| format!("reblocked sched verify failed: {e}"))?;
                if err > 1e-6 {
                    return Err(format!("reblocked sched verify residual {err} > 1e-6"));
                }
            }

            Ok(())
        },
    );
}

#[test]
fn prop_transition_depth_study_conserves_sets_and_picks_best() {
    run_property(
        "transition_depth_study_conserves_sets_and_picks_best",
        0xAE28_D4A0_0001,
        24,
        |rng, trial| {
            // Simple 4-bench x 2-column vertical block model (8 blocks):
            // Bench 0 (top, z=0): blocks 0, 1 -> shell 0
            // Bench 1 (z=1): blocks 2, 3 -> shell 1
            // Bench 2 (z=2): blocks 4, 5 -> crown pillar for shell 0 / stope 0, 1
            // Bench 3 (z=3): blocks 6, 7 -> stope 2, 3 (below stope 0, 1)
            let n = 8usize;
            let s = rng.range_usize(2, 5);
            let tt = 4usize;
            let tonnes: Vec<f64> = (0..n).map(|_| rng.range_f64(80.0, 150.0)).collect();
            let cu: Vec<f64> = (0..n * s).map(|_| rng.range_f64(0.2, 1.5)).collect();
            let probs = random_probs(rng, s);
            let src =
                DenseRealizations::new(n, s, &tonnes, vec![("cu".into(), &cu)], None).unwrap();

            // Two candidate shells:
            // Candidate 0: pit = {0, 1}, pillar = {2, 3}, underground stopes on {4, 5, 6, 7}.
            // Candidate 1: pit = {0, 1, 2, 3}, pillar = {4, 5}, underground stopes on {6, 7}.
            let shell_of_block = [0, 0, 1, 1, -1, -1, -1, -1];
            let mut crown_pillar = vec![false; 2 * n];
            crown_pillar[2] = true;
            crown_pillar[3] = true;
            crown_pillar[n + 4] = true;
            crown_pillar[n + 5] = true;

            let block_arcs = [(2, 0), (3, 1)];
            let stope_of_block = [-1, -1, -1, -1, 0, 1, 2, 3];
            // Stopes 0, 1 sit above 2, 3; underhand or overhand vertical stope arcs.
            let stope_arcs = if rng.gen_bool() {
                vec![(0, 2), (1, 3)]
            } else {
                vec![]
            };
            let stope_lags = vec![0u32; stope_arcs.len()];
            let transition_capital = [rng.range_f64(500.0, 3000.0), rng.range_f64(500.0, 3000.0)];
            let transition_period = [1usize, 2usize];
            let stope_cost: Vec<f64> = (0..4).map(|_| rng.range_f64(50.0, 400.0)).collect();

            let inputs = TransitionInputs {
                shell_of_block: &shell_of_block,
                crown_pillar: &crown_pillar,
                transition_capital: &transition_capital,
                transition_period: &transition_period,
                block_arcs: &block_arcs,
                block_cost: None,
                stope_of_block: &stope_of_block,
                stope_arcs: &stope_arcs,
                stope_lags: if stope_arcs.is_empty() {
                    None
                } else {
                    Some(&stope_lags)
                },
                stope_cost: Some(&stope_cost),
                stope_layout: None,
            };
            let horizon = Horizon::new(vec![1.0; tt], 0.1, None, None).unwrap();
            let dests = mill_waste_dests();
            let settings = StochasticSettings {
                exact_threshold: 0,
                seed: 8000 + trial as u64,
                ..StochasticSettings::default()
            };

            let study = optimize_transition_depth(
                &src,
                Some(&probs),
                &inputs,
                &horizon,
                &dests,
                &[],
                &[],
                &settings,
            )
            .map_err(|e| format!("optimize_transition_depth failed: {e}"))?;

            let err = study
                .verify()
                .map_err(|e| format!("transition study verify() failed: {e}"))?;
            if err > 1e-9 {
                return Err(format!("transition study verify residual {err} > 1e-9"));
            }

            // Confirm best candidate maximizes expected_npv (shallowest on tie).
            let best_val = study.expected_npv[study.best];
            for (z, &v) in study.expected_npv.iter().enumerate() {
                if v > best_val + 1e-9 * best_val.abs().max(1.0) {
                    return Err(format!(
                        "candidate {z} ({v}) beats reported best {} ({best_val})",
                        study.best
                    ));
                }
            }
            Ok(())
        },
    );
}
