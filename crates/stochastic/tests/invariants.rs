//! Adversarial invariant and regression tests for `minescheduling-stochastic`.
//!
//! Uses a deterministic seeded SplitMix64 generator (zero external dependencies) so every
//! failure is reproducible from its seed and trial index.

use std::collections::BTreeMap;

use minescheduling_core::{DestinationKind, DestinationRule, Horizon, UNMINED};
use minescheduling_openpit::{EdgeMethod, SmuInput, StockpileSpec, reblock_smus};
use minescheduling_stochastic::cvar::{lower_tail, rockafellar_uryasev};
use minescheduling_stochastic::{
    DenseRealizations, DestinationStage, PeriodCvar, RealizationAggregator, SmuChunkView,
    StochasticSettings, TargetRow, TransitionInputs, evaluate_fixed_schedule,
    optimize_transition_depth, schedule_stochastic,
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
                "invariant {name:?} failed on trial {trial}/{trials} \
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
    let raw: Vec<f64> = (0..s).map(|_| rng.range_f64(0.05, 1.0)).collect();
    let sum: f64 = raw.iter().sum();
    raw.into_iter().map(|v| v / sum).collect()
}

fn random_dag(rng: &mut SplitMix64, n: usize, edge_prob: f64) -> Vec<(u32, u32)> {
    let mut arcs = Vec::new();
    for i in 1..n {
        for j in 0..i {
            if rng.unit() < edge_prob {
                arcs.push((i as u32, j as u32));
            }
        }
    }
    arcs
}

// ---------------------------------------------------------------------------------------------
// 1. CVaR (`lower_tail`): boundary safety & coherent risk measure axioms
// ---------------------------------------------------------------------------------------------

#[test]
fn cvar_lower_tail_handles_empty_and_nonpositive_alpha() {
    // Empty inputs must never panic or produce NaN.
    assert_eq!(lower_tail(&[], &[], 0.1), (0.0, 0.0));
    assert_eq!(lower_tail(&[], &[], 0.0), (0.0, 0.0));
    assert_eq!(lower_tail(&[], &[], -1.0), (0.0, 0.0));

    // alpha <= 0 returns the worst-case positive-probability outcome without dividing by zero.
    let x = [10.0, -5.0, 3.0, -2.0];
    let p = [0.25; 4];
    for &alpha in &[0.0, -0.0, -0.1, -1e6] {
        let (cvar, var) = lower_tail(&x, &p, alpha);
        assert!(
            cvar.is_finite() && var.is_finite(),
            "alpha={alpha}: ({cvar}, {var})"
        );
        assert_eq!(cvar, -5.0);
        assert_eq!(var, -5.0);
    }

    // With a zero-probability worst outcome, alpha <= 0 matches the alpha -> 0+ limit.
    let x_zero = [-100.0, -2.0, 5.0];
    let p_zero = [0.0, 0.4, 0.6];
    assert_eq!(lower_tail(&x_zero, &p_zero, 0.0), (-2.0, -2.0));
    let (lim_cvar, _) = lower_tail(&x_zero, &p_zero, 1e-12);
    assert!((lim_cvar - (-2.0)).abs() < 1e-12);
}

#[test]
fn prop_cvar_lower_tail_coherent_risk_measure_axioms() {
    run_property(
        "cvar_lower_tail_coherent_risk_measure_axioms",
        0xC0AE_4E17_0001,
        200,
        |rng, trial| {
            let s = rng.range_usize(1, 20);
            let mut p = random_probs(rng, s);
            // Occasionally include a zero-probability scenario when s >= 2.
            if trial % 7 == 0 && s >= 2 {
                p[0] = 0.0;
                let sum: f64 = p.iter().sum();
                for v in &mut p {
                    *v /= sum;
                }
            }
            let x: Vec<f64> = (0..s).map(|_| rng.range_f64(-500.0, 500.0)).collect();
            let y: Vec<f64> = (0..s).map(|_| rng.range_f64(-500.0, 500.0)).collect();
            let xy: Vec<f64> = x.iter().zip(&y).map(|(a, b)| a + b).collect();

            let ex: f64 = x.iter().zip(&p).map(|(a, b)| a * b).sum();
            let min_pos_x = x
                .iter()
                .zip(&p)
                .filter(|(_, pr)| **pr > 0.0)
                .map(|(&v, _)| v)
                .fold(f64::INFINITY, f64::min);
            let scale = x.iter().map(|v| v.abs()).fold(1.0f64, f64::max);
            let tol = 1e-10 * scale;

            // alpha == 1.0 equals E[X].
            let (c1, _) = lower_tail(&x, &p, 1.0);
            if (c1 - ex).abs() > tol {
                return Err(format!("alpha=1.0 CVaR {c1} != E[X] {ex}"));
            }

            // alpha -> 0+ limit equals min(X) over positive-probability outcomes.
            let min_p = p
                .iter()
                .copied()
                .filter(|&pr| pr > 0.0)
                .fold(f64::INFINITY, f64::min);
            let tiny = (0.5 * min_p).min(1e-9);
            let (c_tiny, _) = lower_tail(&x, &p, tiny);
            if (c_tiny - min_pos_x).abs() > tol {
                return Err(format!("alpha->{tiny} CVaR {c_tiny} != min(X) {min_pos_x}"));
            }
            let (c_zero, _) = lower_tail(&x, &p, 0.0);
            if (c_zero - min_pos_x).abs() > tol {
                return Err(format!("alpha=0 CVaR {c_zero} != min(X) {min_pos_x}"));
            }

            // Monotonicity in alpha: CVaR_{a1}(X) <= CVaR_{a2}(X) <= E[X] for 0 < a1 <= a2 <= 1.
            let mut a1 = rng.range_f64(1e-4, 1.0);
            let mut a2 = rng.range_f64(1e-4, 1.0);
            if a1 > a2 {
                std::mem::swap(&mut a1, &mut a2);
            }
            let (ca1, var1) = lower_tail(&x, &p, a1);
            let (ca2, _) = lower_tail(&x, &p, a2);
            if ca1 > ca2 + tol || ca2 > ex + tol {
                return Err(format!(
                    "alpha monotonicity failed: a1={a1} c1={ca1}, a2={a2} c2={ca2}, E={ex}"
                ));
            }

            // Rockafellar-Uryasev optimality at breakpoints.
            let ru_best = x
                .iter()
                .map(|&eta| rockafellar_uryasev(&x, &p, a1, eta))
                .fold(f64::NEG_INFINITY, f64::max);
            if (ca1 - ru_best).abs() > 1e-8 * scale / a1.max(1e-3) {
                return Err(format!("RU mismatch at a1={a1}: {ca1} vs {ru_best}"));
            }
            let ru_var = rockafellar_uryasev(&x, &p, a1, var1);
            if (ru_var - ru_best).abs() > 1e-8 * scale / a1.max(1e-3) {
                return Err(format!(
                    "VaR {var1} is not RU maximizer: {ru_var} vs {ru_best}"
                ));
            }

            // Translation equivariance: CVaR(X + c) == CVaR(X) + c.
            let c = rng.range_f64(-1000.0, 1000.0);
            let x_shift: Vec<f64> = x.iter().map(|&v| v + c).collect();
            let (c_shift, var_shift) = lower_tail(&x_shift, &p, a1);
            let t_tol = 1e-10 * (scale + c.abs());
            if (c_shift - (ca1 + c)).abs() > t_tol || (var_shift - (var1 + c)).abs() > t_tol {
                return Err(format!(
                    "translation equivariance failed: c={c}, got ({c_shift}, {var_shift}) vs ({}, {})",
                    ca1 + c,
                    var1 + c
                ));
            }

            // Positive homogeneity: CVaR(k X) == k CVaR(X) for k >= 0.
            let k = if trial % 10 == 0 {
                0.0
            } else {
                rng.range_f64(0.01, 25.0)
            };
            let x_scaled: Vec<f64> = x.iter().map(|&v| k * v).collect();
            let (c_scaled, _) = lower_tail(&x_scaled, &p, a1);
            if (c_scaled - k * ca1).abs() > 1e-10 * (k * scale + 1.0) {
                return Err(format!(
                    "positive homogeneity failed: k={k}, got {c_scaled} vs {}",
                    k * ca1
                ));
            }

            // Monotonicity in outcomes: X <= Z pointwise => CVaR(X) <= CVaR(Z).
            let z: Vec<f64> = x.iter().map(|&v| v + rng.range_f64(0.0, 100.0)).collect();
            let (cz, _) = lower_tail(&z, &p, a1);
            if ca1 > cz + tol {
                return Err(format!("outcome monotonicity failed: {ca1} > {cz}"));
            }

            // Superadditivity (for lower-tail CVaR maximization): CVaR(X + Y) >= CVaR(X) + CVaR(Y).
            let (cy, _) = lower_tail(&y, &p, a1);
            let (cxy, _) = lower_tail(&xy, &p, a1);
            let s_tol = 1e-9 * (scale + y.iter().map(|v| v.abs()).fold(1.0f64, f64::max));
            if cxy + s_tol < ca1 + cy {
                return Err(format!(
                    "superadditivity failed at a1={a1}: CVaR(X+Y)={cxy} < CVaR(X)+CVaR(Y)={}",
                    ca1 + cy
                ));
            }

            Ok(())
        },
    );
}

// ---------------------------------------------------------------------------------------------
// 2. Non-anticipativity, lagged precedence, & objective decomposition identity
// ---------------------------------------------------------------------------------------------

#[test]
fn prop_non_anticipativity_lagged_precedence_and_objective_decomposition() {
    run_property(
        "non_anticipativity_lagged_precedence_and_objective_decomposition",
        0x1A66_ED00_0001,
        36,
        |rng, trial| {
            let n = rng.range_usize(6, 12);
            let s = rng.range_usize(3, 7);
            let tt = rng.range_usize(3, 6);
            let tonnes: Vec<f64> = (0..n).map(|_| rng.range_f64(60.0, 160.0)).collect();
            let cu: Vec<f64> = (0..n * s).map(|_| rng.range_f64(0.05, 1.6)).collect();
            let probs = random_probs(rng, s);
            let arcs = random_dag(rng, n, 0.22);
            let use_lags = trial % 2 == 0 && !arcs.is_empty();
            let lags: Vec<u32> = (0..arcs.len())
                .map(|_| rng.range_usize(0, 2) as u32)
                .collect();
            let arc_lags = use_lags.then_some(lags.as_slice());

            let total_t: f64 = tonnes.iter().sum();
            let per_t = total_t / tt as f64;
            let rows = vec![
                TargetRow::new(
                    "mine".into(),
                    "total_tonnes".into(),
                    Some(vec![Some(0.2 * per_t); tt]),
                    Some(vec![Some(0.85 * per_t); tt]),
                    Some(rng.range_f64(2.0, 12.0)),
                    Some(rng.range_f64(5.0, 20.0)),
                    None,
                    false,
                )
                .unwrap(),
                TargetRow::new(
                    "ore".into(),
                    "ore_tonnes:mill".into(),
                    None,
                    Some(vec![Some(0.65 * per_t); tt]),
                    None,
                    Some(rng.range_f64(4.0, 15.0)),
                    None,
                    false,
                )
                .unwrap(),
            ];
            let cvar = if trial % 3 != 0 {
                let alpha = rng.range_f64(0.15, 1.0);
                let weight = if trial % 6 == 1 {
                    0.0
                } else {
                    rng.range_f64(0.05, 0.85)
                };
                Some(PeriodCvar::new(alpha, weight, None).unwrap())
            } else {
                None
            };
            let stage = rng.pick(&[
                DestinationStage::Recourse,
                DestinationStage::FirstStage,
                DestinationStage::Both,
            ]);
            let horizon = Horizon::new(
                vec![1.0; tt],
                rng.range_f64(0.0, 0.15),
                Some(rng.range_f64(0.0, 0.25)),
                None,
            )
            .unwrap();
            let dests = mill_waste_dests();
            let src =
                DenseRealizations::new(n, s, &tonnes, vec![("cu".into(), &cu)], None).unwrap();
            let settings = StochasticSettings {
                exact_threshold: if trial % 2 == 0 { 0 } else { 2000 },
                node_limit: 4000,
                seed: 7000 + trial as u64,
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
                cvar.clone(),
                stage,
                &BTreeMap::new(),
                None,
                &[],
                &settings,
            )
            .map_err(|e| format!("schedule_stochastic failed: {e}"))?;

            res.verify().map_err(|e| format!("verify failed: {e}"))?;

            // Non-anticipativity: single first-stage period per unit across all scenarios.
            if res.period.len() != n {
                return Err(format!("period len {} != {n}", res.period.len()));
            }
            for sc in 0..s {
                let mut by_t = vec![0.0; tt];
                for i in 0..n {
                    let pi = res.period[i];
                    let di = res.destination[i * s + sc];
                    if pi == UNMINED {
                        if di != -1 {
                            return Err(format!("unmined unit {i} has dest {di} in sc {sc}"));
                        }
                    } else {
                        if pi < 0 || pi as usize >= tt {
                            return Err(format!("unit {i} period {pi} out of [0, {tt})"));
                        }
                        if di < 0 || di as usize >= dests.len() {
                            return Err(format!("mined unit {i} invalid dest {di} in sc {sc}"));
                        }
                        by_t[pi as usize] += tonnes[i];
                    }
                }
                for (t, &got) in by_t.iter().enumerate() {
                    let rep = res.mined_tonnes[t * s + sc];
                    if (got - rep).abs() > 1e-9 * got.max(1.0) {
                        return Err(format!(
                            "mined_tonnes mismatch t={t} sc={sc}: {got} vs {rep}"
                        ));
                    }
                }
            }
            if stage == DestinationStage::FirstStage {
                for i in 0..n {
                    let d0 = res.destination[i * s];
                    for sc in 1..s {
                        if res.destination[i * s + sc] != d0 {
                            return Err(format!("FirstStage unit {i} destination varies by sc"));
                        }
                    }
                }
            }

            // Precedence (including finish-to-start lags).
            for (k, &(i, j)) in arcs.iter().enumerate() {
                let (pi, pj) = (res.period[i as usize], res.period[j as usize]);
                if pi >= 0 {
                    let min_gap = match arc_lags {
                        Some(l) => 1 + l[k] as i32,
                        None => 0,
                    };
                    if pj < 0 || pi < pj + min_gap {
                        return Err(format!(
                            "arc ({i}, {j}) min_gap={min_gap} violated: pi={pi}, pj={pj}"
                        ));
                    }
                }
            }

            // Objective decomposition identity:
            // objective == (1 - lambda) * (expected_npv - expected_deviation_penalty) + lambda * sum(period_cvar)
            let lambda = cvar.as_ref().map_or(0.0, |c| c.weight);
            let expected_net_cf = res.expected_npv - res.expected_deviation_penalty;
            let cvar_sum: f64 = res.period_cvar.iter().sum();
            let scale = res
                .objective
                .abs()
                .max(expected_net_cf.abs())
                .max(cvar_sum.abs())
                .max(1.0);
            let want_cvar_term = if cvar.is_some() {
                lambda * cvar_sum
            } else {
                0.0
            };
            if (res.cvar_term - want_cvar_term).abs() > 1e-9 * scale {
                return Err(format!(
                    "cvar_term {} != lambda * sum(period_cvar) {want_cvar_term}",
                    res.cvar_term
                ));
            }
            let want_obj = (1.0 - lambda) * expected_net_cf + want_cvar_term;
            if (res.objective - want_obj).abs() > 1e-9 * scale {
                return Err(format!(
                    "objective {} != (1-lambda)*expected_net_cf + cvar_term = {want_obj}",
                    res.objective
                ));
            }
            let sum_per_obj: f64 = res.period_objective.iter().sum();
            if (res.objective - sum_per_obj).abs() > 1e-9 * scale {
                return Err(format!(
                    "objective {} != sum(period_objective) {sum_per_obj}",
                    res.objective
                ));
            }
            let ub = res.lp_upper_bound.ok_or("missing lp_upper_bound")?;
            if res.objective > ub + 1e-6 * ub.abs().max(1.0) {
                return Err(format!("objective {} > lp_upper_bound {ub}", res.objective));
            }

            Ok(())
        },
    );
}

#[test]
fn lagged_heuristic_fill_respects_lags_and_recovers_optimal_chain() {
    // Two parallel lagged chains (0 -> 1 -> 2, 3 -> 4 -> 5) with lag 1 (finish-to-start gap 2)
    // over 6 periods, solved purely on the heuristic path (exact_threshold = 0).
    let n = 6;
    let s = 3;
    let tt = 6;
    let tonnes = vec![100.0; n];
    let cu = vec![
        1.2, 1.0, 1.4, // 0
        1.3, 1.1, 1.5, // 1
        1.4, 1.2, 1.6, // 2
        1.1, 1.3, 0.9, // 3
        1.2, 1.4, 1.0, // 4
        1.5, 1.3, 1.2, // 5
    ];
    let arcs = vec![(1, 0), (2, 1), (4, 3), (5, 4)];
    let lags = vec![1u32, 1, 1, 1];
    let horizon = Horizon::new(vec![1.0; tt], 0.1, Some(0.1), None).unwrap();
    let dests = mill_waste_dests();
    let rows = vec![
        TargetRow::new(
            "hoist".into(),
            "total_tonnes".into(),
            None,
            Some(vec![Some(200.0); tt]),
            None,
            Some(50.0),
            None,
            false,
        )
        .unwrap(),
    ];
    let src = DenseRealizations::new(n, s, &tonnes, vec![("cu".into(), &cu)], None).unwrap();
    let heur = schedule_stochastic(
        &src,
        None,
        &arcs,
        Some(&lags),
        &horizon,
        &dests,
        &rows,
        &[],
        None,
        DestinationStage::Recourse,
        &BTreeMap::new(),
        None,
        &[],
        &StochasticSettings {
            exact_threshold: 0,
            seed: 42,
            ..Default::default()
        },
    )
    .unwrap();
    let exact = schedule_stochastic(
        &src,
        None,
        &arcs,
        Some(&lags),
        &horizon,
        &dests,
        &rows,
        &[],
        None,
        DestinationStage::Recourse,
        &BTreeMap::new(),
        None,
        &[],
        &StochasticSettings::default(),
    )
    .unwrap();
    for (&(i, j), &lag) in arcs.iter().zip(&lags) {
        let (pi, pj) = (heur.period[i as usize], heur.period[j as usize]);
        assert!(pi >= 0 && pj >= 0 && pi >= pj + 1 + lag as i32);
    }
    assert_eq!(heur.period, exact.period);
    assert!((heur.objective - exact.objective).abs() <= 1e-9);
    heur.verify().unwrap();
}

// ---------------------------------------------------------------------------------------------
// 3. Stockpiles: method honesty, recourse conservation, & PeriodCvar counterexample
// ---------------------------------------------------------------------------------------------

#[test]
fn stockpile_schedule_never_claims_exact_mip_optimality() {
    // Counterexample proving the stockpile-free MIP is strictly suboptimal when stockpiles are
    // enabled:
    // - Unit 0 (100 t, cu = 0.6, eligible for stockpile): direct mill value = 280, waste = -200.
    // - Unit 1 (100 t, cu = 2.0, needs unit 0): direct mill value = 2800.
    // - Mill target upper = [100, 100] with huge surplus penalty = 50/t.
    // - Without stockpile, [0, 1] earns 1.0*280 + 0.9*2800 = 2800 while [0, 0] pays 5000 penalty.
    // - With stockpile, [0, 0] mines both in period 0, mills unit 1 (+2800), diverts unit 0 (-200),
    //   and reclaims unit 0 in period 1 (+0.9 * 430 = +387) => 2987 > 2800!
    // Even with n * T = 4 <= exact_threshold, `schedule_stochastic` must NOT report `method = "exact"`.
    let dests = vec![
        DestinationRule::new(
            "mill".into(),
            DestinationKind::Mill,
            Some("cu".into()),
            0.9,
            20.0,
            6.0,
            2.0,
        )
        .unwrap(),
        DestinationRule::new(
            "waste".into(),
            DestinationKind::Waste,
            None,
            0.0,
            0.0,
            0.0,
            2.0,
        )
        .unwrap(),
    ];
    let tonnes = [100.0, 100.0];
    let cu = [0.6, 2.0];
    let arcs = [(1u32, 0u32)];
    let horizon = Horizon::new(vec![1.0, 1.0], 1.0 / 9.0, Some(1.0 / 9.0), None).unwrap();
    let rows = vec![
        TargetRow::new(
            "mill_cap".into(),
            "ore_tonnes:mill".into(),
            None,
            Some(vec![Some(100.0), Some(100.0)]),
            None,
            Some(50.0),
            None,
            false,
        )
        .unwrap(),
    ];
    let pile = StockpileSpec {
        name: "lg".into(),
        binning_attribute: "cu".into(),
        num_bins: 1,
        bin_edges: None,
        edge_method: EdgeMethod::Dp,
        min_grade: Some(0.5),
        max_grade: Some(1.0),
        max_capacity_tonnes: None,
        holding_cost_per_t: 0.0,
        reclaim_destinations: vec!["mill".into()],
        reclaim_cost_per_t: 0.5,
    };
    let src = DenseRealizations::new(2, 1, &tonnes, vec![("cu".into(), &cu)], None).unwrap();

    let sp = schedule_stochastic(
        &src,
        None,
        &arcs,
        None,
        &horizon,
        &dests,
        &rows,
        std::slice::from_ref(&pile),
        None,
        DestinationStage::Recourse,
        &BTreeMap::new(),
        None,
        &[],
        &StochasticSettings::default(),
    )
    .unwrap();
    assert_eq!(sp.method, "heuristic");
    assert_eq!(sp.mip_status, None);
    sp.verify().unwrap();

    // Verify that [0, 0] strictly beats [0, 1] under the stockpile recourse.
    let eval_01 = evaluate_fixed_schedule(
        &src,
        None,
        &horizon,
        &dests,
        &rows,
        std::slice::from_ref(&pile),
        None,
        DestinationStage::Recourse,
        &BTreeMap::new(),
        &[0, 1],
        8,
        None,
    )
    .unwrap();
    let eval_00 = evaluate_fixed_schedule(
        &src,
        None,
        &horizon,
        &dests,
        &rows,
        &[pile],
        None,
        DestinationStage::Recourse,
        &BTreeMap::new(),
        &[0, 0],
        8,
        None,
    )
    .unwrap();
    assert!(
        eval_00.objective > eval_01.objective + 100.0,
        "expected [0, 0] ({}) to strictly beat [0, 1] ({})",
        eval_00.objective,
        eval_01.objective
    );
    assert!(eval_00.objective <= sp.lp_upper_bound.unwrap() + 1e-6);
}

#[test]
fn prop_stockpile_conservation_brackets_and_method_honesty() {
    run_property(
        "stockpile_conservation_brackets_and_method_honesty",
        0x570C_4B1E_0001,
        24,
        |rng, trial| {
            let n = rng.range_usize(6, 10);
            let s = rng.range_usize(2, 5);
            let tt = rng.range_usize(3, 5);
            let tonnes: Vec<f64> = (0..n).map(|_| rng.range_f64(70.0, 140.0)).collect();
            let cu: Vec<f64> = (0..n * s).map(|_| rng.range_f64(0.15, 1.4)).collect();
            let probs = random_probs(rng, s);
            let arcs = random_dag(rng, n, 0.25);

            let total_t: f64 = tonnes.iter().sum();
            let per_t = total_t / tt as f64;
            let rows = vec![
                TargetRow::new(
                    "mill_cap".into(),
                    "ore_tonnes:mill".into(),
                    None,
                    Some(vec![Some(0.5 * per_t); tt]),
                    None,
                    Some(rng.range_f64(15.0, 35.0)),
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
                max_grade: Some(1.05),
                max_capacity_tonnes: Some(rng.range_f64(200.0, 500.0)),
                holding_cost_per_t: rng.range_f64(0.05, 0.25),
                reclaim_destinations: vec!["mill".into()],
                reclaim_cost_per_t: rng.range_f64(0.2, 1.2),
            };
            let cvar = if trial % 2 == 0 {
                Some(
                    PeriodCvar::new(rng.range_f64(0.25, 0.75), rng.range_f64(0.05, 0.45), None)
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
                node_limit: 3000,
                seed: 8000 + trial as u64,
                ..Default::default()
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
            .map_err(|e| format!("schedule failed: {e}"))?;

            // Method honesty: stockpiles never report "exact" or a MIP status.
            if res.method != "heuristic" || res.mip_status.is_some() {
                return Err(format!(
                    "stockpile schedule reported method={:?}, mip_status={:?}",
                    res.method, res.mip_status
                ));
            }
            res.verify().map_err(|e| format!("verify failed: {e}"))?;

            // Bracket and non-negativity.
            for sc in 0..s {
                let tol = 1e-9 * res.v_bin[sc].abs().max(res.v_true[sc].abs()).max(1.0);
                if res.v_true[sc] < res.v_bin[sc] - tol
                    || res.v_true[sc] > res.v_bin[sc] + res.delta_v_bound[sc] + tol
                {
                    return Err(format!(
                        "sc {sc}: bracket violated v_bin={} v_true={} delta={}",
                        res.v_bin[sc], res.v_true[sc], res.delta_v_bound[sc]
                    ));
                }
            }
            if res.bin_closing_tonnes.iter().any(|&v| v < -1e-9)
                || res.bin_inflow_tonnes.iter().any(|&v| v < -1e-9)
                || res.bin_reclaim_tonnes.iter().any(|&v| v < -1e-9)
                || res.bin_closing_metal.iter().any(|&v| v < -1e-9)
            {
                return Err("negative stockpile inventory or flow".into());
            }

            // Objective decomposition still holds with stockpiles + PeriodCvar.
            let lambda = cvar.as_ref().map_or(0.0, |c| c.weight);
            let expected_net = res.expected_npv - res.expected_deviation_penalty;
            let cvar_sum: f64 = res.period_cvar.iter().sum();
            let want = (1.0 - lambda) * expected_net + lambda * cvar_sum;
            let scale = res.objective.abs().max(want.abs()).max(1.0);
            if (res.objective - want).abs() > 1e-9 * scale {
                return Err(format!("objective {} != decomposed {want}", res.objective));
            }
            let ub = res.lp_upper_bound.ok_or("missing lp_upper_bound")?;
            if res.objective > ub + 1e-6 * ub.abs().max(1.0) {
                return Err(format!("objective {} > lp_upper_bound {ub}", res.objective));
            }

            Ok(())
        },
    );
}

#[test]
fn stockpile_period_cvar_recourse_scope_counterexample() {
    // Explicit counterexample characterizing the per-realization recourse LP scope under
    // `PeriodCvar` (lambda > 0):
    // - 3 units (100 t each), 2 periods (zero discount rate so df = rf = [1, 1]), 2 equal scenarios.
    // - Fixed schedule: units 0 and 1 in period 0, unit 2 in period 1.
    // - Mill: rec = 1.0, price = 100, proc = 10, mine = 10; Waste: mine = 10.
    // - Target: ore_tonnes:mill upper = [100, 200], surplus_penalty = 20.
    // - Stockpile: cu in [0.5, 1.0], zero holding & reclaim cost.
    // - Grades:
    //     Unit 0: sc0 = 0.8 (eligible ore), sc1 = 0.0 (waste)
    //     Unit 1: sc0 = 2.0 (ore),          sc1 = 5.0 (high-grade ore)
    //     Unit 2: sc0 = 5.0 (ore),          sc1 = 0.0 (waste)
    // - Without stockpile:
    //     sc0: CF = [22000, 48000] (sum = 70000); sc1: CF = [47000, -1000] (sum = 46000)
    //     E[CF] = [34500, 23500] (sum = 58000); CVaR_0.5 = [22000, -1000] (sum = 21000)
    //     At lambda = 0.3: objective = 0.7 * 58000 + 0.3 * 21000 = 46900.
    // - With stockpile (`solve_lp` maximizes sum_t CF_{t,s} per scenario):
    //     sc0 diverts unit 0 in t=0 and reclaims in t=1:
    //       CF = [17000, 55000] (sum = 72000 > 70000)
    //     sc1 is unchanged: CF = [47000, -1000] (sum = 46000)
    //     E[CF] = [32000, 27000] (sum = 59000); CVaR_0.5 = [17000, -1000] (sum = 16000)
    //     At lambda = 0.3: objective = 0.7 * 59000 + 0.3 * 16000 = 46100 < 46900!
    // Per-scenario dominance (v_bin[s] >= plain_cf[s]) holds, and verify() + LP bound hold,
    // while shifting cash from lower-tail t=0 to non-tail t=1 lowers the CVaR-blended objective.
    let dests = vec![
        DestinationRule::new(
            "mill".into(),
            DestinationKind::Mill,
            Some("cu".into()),
            1.0,
            100.0,
            10.0,
            10.0,
        )
        .unwrap(),
        DestinationRule::new(
            "waste".into(),
            DestinationKind::Waste,
            None,
            0.0,
            0.0,
            0.0,
            10.0,
        )
        .unwrap(),
    ];
    let tonnes = [100.0, 100.0, 100.0];
    let cu = [
        0.8, 0.0, // unit 0
        2.0, 5.0, // unit 1
        5.0, 0.0, // unit 2
    ];
    let horizon = Horizon::new(vec![1.0, 1.0], 0.0, Some(0.0), None).unwrap();
    let rows = vec![
        TargetRow::new(
            "mill_cap".into(),
            "ore_tonnes:mill".into(),
            None,
            Some(vec![Some(100.0), Some(200.0)]),
            None,
            Some(20.0),
            None,
            false,
        )
        .unwrap(),
    ];
    let pile = StockpileSpec {
        name: "lg".into(),
        binning_attribute: "cu".into(),
        num_bins: 1,
        bin_edges: None,
        edge_method: EdgeMethod::Dp,
        min_grade: Some(0.5),
        max_grade: Some(1.0),
        max_capacity_tonnes: None,
        holding_cost_per_t: 0.0,
        reclaim_destinations: vec!["mill".into()],
        reclaim_cost_per_t: 0.0,
    };
    let cvar = Some(PeriodCvar::new(0.5, 0.3, None).unwrap());
    let src = DenseRealizations::new(3, 2, &tonnes, vec![("cu".into(), &cu)], None).unwrap();
    let period = [0, 0, 1];

    let plain = evaluate_fixed_schedule(
        &src,
        None,
        &horizon,
        &dests,
        &rows,
        &[],
        cvar.clone(),
        DestinationStage::Recourse,
        &BTreeMap::new(),
        &period,
        8,
        None,
    )
    .unwrap();
    let sp = evaluate_fixed_schedule(
        &src,
        None,
        &horizon,
        &dests,
        &rows,
        std::slice::from_ref(&pile),
        cvar.clone(),
        DestinationStage::Recourse,
        &BTreeMap::new(),
        &period,
        8,
        None,
    )
    .unwrap();

    plain.verify().unwrap();
    sp.verify().unwrap();

    assert!((plain.v_bin[0] - 70_000.0).abs() < 1e-6);
    assert!((plain.v_bin[1] - 46_000.0).abs() < 1e-6);
    assert!((sp.v_bin[0] - 72_000.0).abs() < 1e-6);
    assert!((sp.v_bin[1] - 46_000.0).abs() < 1e-6);
    assert!(sp.v_bin[0] > plain.v_bin[0]);
    assert!((plain.objective - 46_900.0).abs() < 1e-6);
    assert!((sp.objective - 46_100.0).abs() < 1e-6);
    assert!(sp.objective < plain.objective);

    // The BZ relaxation with stockpile columns still upper-bounds the scheduled stockpile result.
    let sched = schedule_stochastic(
        &src,
        None,
        &[],
        None,
        &horizon,
        &dests,
        &rows,
        &[pile],
        cvar,
        DestinationStage::Recourse,
        &BTreeMap::new(),
        None,
        &[],
        &StochasticSettings::default(),
    )
    .unwrap();
    sched.verify().unwrap();
    assert!(sched.objective <= sched.lp_upper_bound.unwrap() + 1e-6);
}

// ---------------------------------------------------------------------------------------------
// 4. NaN and +/-inf rejection in verify / verify_balance
// ---------------------------------------------------------------------------------------------

#[test]
fn stochastic_schedule_verify_rejects_nan_and_infinity() {
    let tonnes = [100.0, 100.0, 100.0, 100.0];
    let cu = [0.6, 0.9, 1.2, 0.4, 0.5, 1.1, 0.8, 0.7];
    let arcs = [(2u32, 0u32), (3u32, 1u32)];
    let horizon = Horizon::new(vec![1.0, 1.0], 0.1, Some(0.15), None).unwrap();
    let dests = mill_waste_dests();
    let rows = vec![
        TargetRow::new(
            "mill".into(),
            "ore_tonnes:mill".into(),
            None,
            Some(vec![Some(150.0); 2]),
            None,
            Some(15.0),
            None,
            false,
        )
        .unwrap(),
    ];
    let pile = StockpileSpec {
        name: "lg".into(),
        binning_attribute: "cu".into(),
        num_bins: 2,
        bin_edges: None,
        edge_method: EdgeMethod::Dp,
        min_grade: Some(0.3),
        max_grade: Some(1.1),
        max_capacity_tonnes: Some(300.0),
        holding_cost_per_t: 0.1,
        reclaim_destinations: vec!["mill".into()],
        reclaim_cost_per_t: 0.5,
    };
    let cvar = Some(PeriodCvar::new(0.5, 0.25, None).unwrap());
    let src = DenseRealizations::new(4, 2, &tonnes, vec![("cu".into(), &cu)], None).unwrap();
    let base = schedule_stochastic(
        &src,
        None,
        &arcs,
        None,
        &horizon,
        &dests,
        &rows,
        &[pile],
        cvar,
        DestinationStage::Recourse,
        &BTreeMap::new(),
        None,
        &[],
        &StochasticSettings::default(),
    )
    .unwrap();
    base.verify().unwrap();

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut s = base.clone();
        s.objective = bad;
        assert!(s.verify().is_err(), "objective={bad} accepted");

        let mut s = base.clone();
        s.mined_tonnes[0] = bad;
        assert!(s.verify().is_err(), "mined_tonnes={bad} accepted");

        let mut s = base.clone();
        s.destination_tonnes[0] = bad;
        assert!(s.verify().is_err(), "destination_tonnes={bad} accepted");

        let mut s = base.clone();
        s.bin_inflow_tonnes[0] = bad;
        assert!(s.verify().is_err(), "bin_inflow_tonnes={bad} accepted");

        let mut s = base.clone();
        s.bin_reclaim_tonnes[0] = bad;
        assert!(s.verify().is_err(), "bin_reclaim_tonnes={bad} accepted");

        let mut s = base.clone();
        s.bin_closing_tonnes[0] = bad;
        assert!(s.verify().is_err(), "bin_closing_tonnes={bad} accepted");

        let mut s = base.clone();
        s.period_cash_flow[0] = bad;
        assert!(s.verify().is_err(), "period_cash_flow={bad} accepted");

        let mut s = base.clone();
        s.v_bin[0] = bad;
        assert!(s.verify().is_err(), "v_bin={bad} accepted");

        let mut s = base.clone();
        s.v_true[0] = bad;
        assert!(s.verify().is_err(), "v_true={bad} accepted");

        let mut s = base.clone();
        s.delta_v_bound[0] = bad;
        assert!(s.verify().is_err(), "delta_v_bound={bad} accepted");

        let mut s = base.clone();
        s.period_objective[0] = bad;
        assert!(s.verify().is_err(), "period_objective={bad} accepted");

        let mut s = base.clone();
        s.period_cvar[0] = bad;
        assert!(s.verify().is_err(), "period_cvar={bad} accepted");

        let mut s = base.clone();
        s.lp_upper_bound = Some(bad);
        assert!(s.verify().is_err(), "lp_upper_bound={bad} accepted");
    }
}

#[test]
fn unit_realizations_verify_balance_rejects_nan_and_handles_zero_tonne_smus() {
    let dests = mill_waste_dests();
    // 4 SMUs: SMU 0 is a zero-tonne air block; SMUs 1..4 have positive tonnes.
    let smus = SmuInput {
        origin: [0.0; 3],
        size: [2.0; 3],
        count: [2, 2, 1],
        cell: vec![0, 1, 2, 3],
        tonnes: vec![0.0, 100.0, 120.0, 80.0],
        attributes: BTreeMap::from([("cu".to_string(), vec![0.0, 0.8, 0.2, 1.1])]),
        values: None,
    };
    let units = reblock_smus(smus, [2, 2, 1], &dests).unwrap();

    // NaN on a zero-tonne air SMU is tolerated and balances cleanly.
    let mut agg = RealizationAggregator::new(&units, &["cu".to_string()], 2, None).unwrap();
    agg.add(SmuChunkView {
        smu: &[0, 1, 2, 3],
        attributes: &[&[f64::NAN, f64::NAN, 0.9, 0.7, 0.2, 0.3, 1.0, 1.2]],
        values: None,
    })
    .unwrap();
    let base = agg.finish().unwrap();
    assert!(base.verify_balance().unwrap() <= 1e-9);

    // NaN / +/-inf on a positive-tonne SMU must be rejected by `add`.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.1] {
        let mut bad_agg = RealizationAggregator::new(&units, &["cu".to_string()], 2, None).unwrap();
        let err = bad_agg.add(SmuChunkView {
            smu: &[1],
            attributes: &[&[bad, 0.5]],
            values: None,
        });
        assert!(err.is_err(), "positive-tonne SMU accepted grade={bad}");
    }

    // Tampering any field of `UnitRealizations` with NaN or +/-inf must fail `verify_balance`.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut r = base.clone();
        r.tonnes[0] = bad;
        assert!(r.verify_balance().is_err(), "tonnes={bad} accepted");

        let mut r = base.clone();
        r.metal[0] = bad;
        assert!(r.verify_balance().is_err(), "metal={bad} accepted");

        let mut r = base.clone();
        r.value[0] = bad;
        assert!(r.verify_balance().is_err(), "value={bad} accepted");

        let mut r = base.clone();
        r.smu_tonnes[0] = bad;
        assert!(r.verify_balance().is_err(), "smu_tonnes={bad} accepted");

        let mut r = base.clone();
        r.smu_metal[0] = bad;
        assert!(r.verify_balance().is_err(), "smu_metal={bad} accepted");

        let mut r = base.clone();
        r.smu_value[0] = bad;
        assert!(r.verify_balance().is_err(), "smu_value={bad} accepted");

        let mut r = base.clone();
        r.smu_abs_value[0] = bad;
        assert!(r.verify_balance().is_err(), "smu_abs_value={bad} accepted");
    }
}

#[test]
fn transition_study_verify_rejects_nan_and_infinity() {
    let dests = mill_waste_dests();
    let tonnes = vec![100.0; 4];
    let cu = vec![1.0, 1.2, 0.9, 1.1, 1.4, 1.3, 1.5, 1.2];
    let src = DenseRealizations::new(4, 2, &tonnes, vec![("cu".into(), &cu)], None).unwrap();
    let inputs = TransitionInputs {
        shell_of_block: &[0, 1, -1, -1],
        crown_pillar: &[false, false, false, false, false, false, true, false],
        transition_capital: &[50.0, 20.0],
        transition_period: &[1, 2],
        block_arcs: &[(1, 0)],
        block_cost: None,
        stope_of_block: &[-1, -1, 0, 1],
        stope_arcs: &[(1, 0)],
        stope_lags: Some(&[0]),
        stope_cost: None,
        stope_layout: None,
    };
    let horizon = Horizon::new(vec![1.0; 4], 0.1, Some(0.1), None).unwrap();
    let base = optimize_transition_depth(
        &src,
        None,
        &inputs,
        &horizon,
        &dests,
        &[],
        &[],
        &StochasticSettings::default(),
    )
    .unwrap();
    base.verify().unwrap();

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut t = base.clone();
        t.total_tonnes[0] = bad;
        assert!(t.verify().is_err(), "total_tonnes={bad} accepted");

        let mut t = base.clone();
        t.pit_tonnes[0] = bad;
        assert!(t.verify().is_err(), "pit_tonnes={bad} accepted");

        let mut t = base.clone();
        t.ug_mined_tonnes[0] = bad;
        assert!(t.verify().is_err(), "ug_mined_tonnes={bad} accepted");

        let mut t = base.clone();
        t.ug_mined_metal[0] = bad;
        assert!(t.verify().is_err(), "ug_mined_metal={bad} accepted");

        let mut t = base.clone();
        t.expected_npv[0] = bad;
        assert!(t.verify().is_err(), "expected_npv={bad} accepted");

        let mut t = base.clone();
        t.npv_by_scenario[0] = bad;
        assert!(t.verify().is_err(), "npv_by_scenario={bad} accepted");

        let mut t = base.clone();
        t.probabilities[0] = bad;
        assert!(t.verify().is_err(), "probabilities={bad} accepted");

        let mut t = base.clone();
        t.op_value[0] = bad;
        assert!(t.verify().is_err(), "op_value={bad} accepted");

        let mut t = base.clone();
        t.ug_value[0] = bad;
        assert!(t.verify().is_err(), "ug_value={bad} accepted");
    }

    let mut bad_best = base.clone();
    bad_best.best = bad_best.num_candidates;
    assert!(bad_best.verify().is_err());
}
