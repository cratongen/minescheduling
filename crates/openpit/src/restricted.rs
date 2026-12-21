//! Restricted MILPs on the joint routing LP (Rudge, Hill, Place and Poblete, Strategic Mine
//! Planning 2026, pp. 489-491): the cumulative extraction columns become binary, and the LP
//! solution cuts the model down until branch and bound can take it.
//!
//! Time windowing keeps every routing column free. A block the LP mines may not start before
//! the first period with an LP share, and is mined by the first period that completes the
//! share when there is one. A block the LP leaves in the ground has no window: its periods
//! stay free, and so does leaving it.
//!
//! The 1-Dest modes keep every period free and fix the split of each block across the sinks
//! to the split of its LP shares, summed over the periods. A block the LP leaves goes whole to
//! its best destination. `WasteDest` adds the waste destinations and `StockpileDest` the
//! stockpiles that take the block as sinks for any fraction of it, up to the whole block.
//! `OneDest` adds nothing.
//!
//! Every model is the joint LP with integrality and more rows, so its periods route under the
//! same limits and its value is at most the LP bound.

use mineplanning_solver::{BranchAndBoundSolver, LpModel, MipModel, MipStatus};
use minescheduling_core::error::invalid;
use minescheduling_core::memory::ensure_budget;
use minescheduling_core::search::{affordable_nodes, mip_settings};
use minescheduling_core::{BlockEconomics, Result, SchedulingError};

use crate::routing::{LpVars, Model};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RestrictedMilp {
    TimeWindow,
    OneDest,
    StockpileDest,
    WasteDest,
}

impl RestrictedMilp {
    pub fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "time_window" => Self::TimeWindow,
            "one_dest" => Self::OneDest,
            "stockpile_dest" => Self::StockpileDest,
            "waste_dest" => Self::WasteDest,
            other => {
                return Err(invalid(format!(
                    "restricted_milp must be \"time_window\", \"one_dest\", \"stockpile_dest\", or \"waste_dest\"; got {other:?}"
                )));
            }
        })
    }

    /// `StockpileSchedule::method` of a schedule whose periods this model gave.
    pub fn method(self) -> &'static str {
        match self {
            Self::TimeWindow => "milp_time_window",
            Self::OneDest => "milp_one_dest",
            Self::StockpileDest => "milp_stockpile_dest",
            Self::WasteDest => "milp_waste_dest",
        }
    }
}

/// LP share below which a block is not started, and this close to 1 complete.
const SHARE_TOL: f64 = 1e-6;

/// Fewest nodes a restricted MILP gets when no limit is given.
const MIN_NODES: u64 = 200;

/// Periods of the best integer solution, None when the search found none, and how it ended.
pub struct Restricted {
    pub period: Option<Vec<i32>>,
    pub status: MipStatus,
}

/// Solves the restricted MILP of `mode`. `lp`, `vars` and `x` are the joint LP with free
/// extraction and its optimum, `y` its cumulative fractions after projection (`i * T + t`),
/// and `econ` the best destination of each block. Without `node_limit` the search gets the
/// nodes the work budget of the exact MIP buys (`search::affordable_nodes`), 200 at least.
#[allow(clippy::too_many_arguments)]
pub fn solve_restricted(
    m: &Model,
    lp: &LpModel,
    vars: &LpVars,
    x: &[f64],
    y: &[f64],
    econ: &BlockEconomics,
    mode: RestrictedMilp,
    node_limit: Option<u64>,
    seed: u64,
    max_memory_bytes: Option<u64>,
) -> Result<Restricted> {
    solve_restricted_owned(
        m,
        lp.clone(),
        vars,
        x,
        y,
        econ,
        mode,
        node_limit,
        seed,
        max_memory_bytes,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_restricted_owned(
    m: &Model,
    lp: LpModel,
    vars: &LpVars,
    x: &[f64],
    y: &[f64],
    econ: &BlockEconomics,
    mode: RestrictedMilp,
    node_limit: Option<u64>,
    seed: u64,
    max_memory_bytes: Option<u64>,
) -> Result<Restricted> {
    let (n, tt, nd, ns) = (m.n(), m.tt, m.nd(), m.sinks());
    let nonzeros: usize = (0..lp.num_cols()).map(|j| lp.column(j).len()).sum();
    // The model again, the linking rows of the 1-Dest modes, and the factors of a node.
    ensure_budget(
        (2 * nonzeros + 4 * n * ns * tt) as u64 * 48 + (lp.num_rows() + lp.num_cols()) as u64 * 256,
        max_memory_bytes,
        "the restricted MILP",
    )?;
    let mut integer = vec![false; lp.num_cols()];
    for &c in &vars.y {
        integer[c] = true;
    }
    let mut mip = MipModel::from_lp(lp, integer)?;
    let mut split = vec![0.0; ns];
    let mut at_split = Vec::with_capacity(tt);
    let diverts = |s: usize| match mode {
        RestrictedMilp::WasteDest => s < nd && !m.dests[s].kind.is_processing(),
        RestrictedMilp::StockpileDest => s >= nd,
        _ => false,
    };
    for i in 0..n {
        if mode == RestrictedMilp::TimeWindow {
            let share = &y[i * tt..(i + 1) * tt];
            let Some(start) = share.iter().position(|&v| v > SHARE_TOL) else {
                continue;
            };
            let finish = share
                .iter()
                .position(|&v| v >= 1.0 - SHARE_TOL)
                .unwrap_or(tt);
            for t in 0..tt {
                if t < start {
                    mip.set_col_bounds(vars.y[i * tt + t], 0.0, 0.0)?;
                } else if t >= finish {
                    mip.set_col_bounds(vars.y[i * tt + t], 1.0, 1.0)?;
                }
            }
            for &(_, t, c) in &vars.w[i] {
                if t < start || t > finish {
                    mip.set_col_bounds(c, 0.0, 0.0)?;
                }
            }
            continue;
        }
        split.fill(0.0);
        for &(s, _, c) in &vars.w[i] {
            split[s] += x[c].max(0.0);
        }
        let mined: f64 = split.iter().sum();
        let mut nonzero_sinks = 0usize;
        let mut single_sink = 0usize;
        if mined > SHARE_TOL {
            let mut kept = 0.0;
            for (s, v) in split.iter_mut().enumerate() {
                if *v > 1e-9 * mined {
                    kept += *v;
                    nonzero_sinks += 1;
                    single_sink = s;
                } else {
                    *v = 0.0;
                }
            }
            for v in &mut split {
                *v /= kept;
            }
        } else {
            split.fill(0.0);
            let d = econ.destination[i] as usize;
            split[d] = 1.0;
            nonzero_sinks = 1;
            single_sink = d;
        }
        if nonzero_sinks <= 1 {
            // Single nonzero sink s*: at_split[t] would appear in at most one row per period
            // (w[i, s*, t] == at_split[t] or >= at_split[t]), which is always redundant.
            for &(s, _, c) in &vars.w[i] {
                if s != single_sink && !diverts(s) {
                    mip.set_col_bounds(c, 0.0, 0.0)?;
                }
            }
            continue;
        }
        // w[i, s, t] = split[s] * a[i, t] + d[i, s, t]: a[i, t] is the part of the block mined
        // in t at the LP split, and d >= 0 what a diverting sink takes above its share.
        at_split.clear();
        for _ in 0..tt {
            at_split.push(mip.add_col(0.0, 0.0, 1.0, false)?);
        }
        for &(s, t, c) in &vars.w[i] {
            let upper = if diverts(s) { f64::INFINITY } else { 0.0 };
            if split[s] > 0.0 {
                mip.add_row(0.0, upper, &[(c, 1.0), (at_split[t], -split[s])])?;
            } else if !diverts(s) {
                mip.set_col_bounds(c, 0.0, 0.0)?;
            }
        }
    }
    let nodes =
        node_limit.unwrap_or_else(|| affordable_nodes(mip.num_rows(), n * tt).max(MIN_NODES));
    let sol = BranchAndBoundSolver::new(mip_settings(seed, 0, Some(nodes))).solve(&mip)?;
    if sol.report.status == MipStatus::Unbounded {
        return Err(SchedulingError::SolverError(
            "the restricted MILP is unbounded".into(),
        ));
    }
    let period = sol.x.map(|x| {
        (0..n)
            .map(|i| {
                (0..tt)
                    .find(|&t| x[vars.y[i * tt + t]] > 0.5)
                    .map_or(-1, |t| t as i32)
            })
            .collect()
    });
    Ok(Restricted {
        period,
        status: sol.report.status,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use minescheduling_core::{
        CapacityLimit, DestinationKind, DestinationRule, Horizon, UnitSettings, evaluate_blocks,
    };

    use super::*;
    use crate::routing::{
        Edges, Extraction, StockpileSchedule, StockpileSettings, build_lp, prepare_model,
        schedule_openpit_stockpiles_blending, solve_lp,
    };
    use crate::{BlendingConstraint, BlockInput, EdgeMethod, SlpSettings, StockpileSpec};

    struct Case {
        blocks: BlockInput,
        arcs: Vec<(u32, u32)>,
        horizon: Horizon,
        dests: Vec<DestinationRule>,
        specs: Vec<StockpileSpec>,
        caps: Vec<CapacityLimit>,
        blending: Vec<BlendingConstraint>,
    }

    fn dests() -> Vec<DestinationRule> {
        vec![
            DestinationRule::new(
                "mill".into(),
                DestinationKind::Mill,
                Some("cu".into()),
                0.9,
                40.0,
                12.0,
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
        ]
    }

    /// Five clusters with the structure of Fig 6 of Rudge et al. (p. 490), numbers of our own.
    /// A, B and C lie on top with 2% sulphur, E under the three with 6% and most of the copper,
    /// and D beside them: 500 t at 8% sulphur and no copper, worth a little less than nothing.
    /// The mine moves 2500 t a period, and the mill wants 1000 t or more in the first two
    /// periods at a head grade of 3% sulphur or more. The LP mines five eighths of A, B, C and
    /// E in the first period and never touches D. Whole clusters make the grade there only
    /// with D in the feed.
    fn five_clusters() -> Case {
        let tonnes = vec![1000.0, 1000.0, 1000.0, 500.0, 1000.0];
        let cu = vec![1.0, 1.0, 1.0, 0.0, 3.0];
        let s = vec![2.0, 2.0, 2.0, 8.0, 6.0];
        Case {
            blocks: BlockInput {
                coords: (0..5)
                    .map(|i| [10.0 * i as f64, 0.0, if i == 4 { 0.0 } else { 10.0 }])
                    .collect(),
                tonnes,
                attributes: BTreeMap::from([("cu".to_string(), cu), ("s".to_string(), s)]),
            },
            arcs: vec![(4, 0), (4, 1), (4, 2)],
            horizon: Horizon::new(vec![1.0; 3], 0.1, None, None).unwrap(),
            dests: dests(),
            specs: Vec::new(),
            caps: vec![
                CapacityLimit::new(
                    "mining".into(),
                    "total_tonnes".into(),
                    vec![Some(2500.0); 3],
                    None,
                )
                .unwrap(),
                CapacityLimit::new(
                    "mill feed".into(),
                    "destination_tonnes:mill".into(),
                    vec![None; 3],
                    Some(vec![Some(1000.0), Some(1000.0), None]),
                )
                .unwrap(),
            ],
            blending: vec![BlendingConstraint {
                destination: "mill".into(),
                attribute: "s".into(),
                min_grade: vec![Some(3.0)],
                max_grade: Vec::new(),
                soft_penalty_per_unit: None,
            }],
        }
    }

    /// A seeded 3 x 2 section with a mill limit, a copper head-grade ceiling and a stockpile.
    fn small_section(seed: u64) -> Case {
        let mut rng = minescheduling_core::Xoshiro256PlusPlus::seed(seed);
        let mut unit = || (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        let cu: Vec<f64> = (0..6)
            .map(|i| 0.2 + 1.8 * unit() * (1 + i / 3) as f64 / 2.0)
            .collect();
        let pile = StockpileSpec {
            name: "lg".into(),
            binning_attribute: "cu".into(),
            num_bins: 2,
            bin_edges: None,
            edge_method: EdgeMethod::Dp,
            min_grade: Some(0.3),
            max_grade: None,
            max_capacity_tonnes: None,
            holding_cost_per_t: 0.0,
            reclaim_destinations: vec!["mill".into()],
            reclaim_cost_per_t: 0.6,
        };
        Case {
            blocks: BlockInput {
                coords: (0..6)
                    .map(|i| [10.0 * (i % 3) as f64, 0.0, -10.0 * (i / 3) as f64])
                    .collect(),
                tonnes: (0..6).map(|_| 900.0 + 200.0 * unit()).collect(),
                attributes: BTreeMap::from([("cu".to_string(), cu)]),
            },
            arcs: (3..6u32)
                .flat_map(|i| {
                    let x = i - 3;
                    (x.saturating_sub(1)..(x + 2).min(3)).map(move |j| (i, j))
                })
                .collect(),
            horizon: Horizon::new(vec![1.0; 3], 0.1, None, None).unwrap(),
            dests: dests(),
            specs: vec![pile],
            caps: vec![
                CapacityLimit::new(
                    "mining".into(),
                    "total_tonnes".into(),
                    vec![Some(2600.0); 3],
                    None,
                )
                .unwrap(),
                CapacityLimit::new(
                    "milling".into(),
                    "destination_tonnes:mill".into(),
                    vec![Some(1400.0); 3],
                    None,
                )
                .unwrap(),
            ],
            blending: vec![BlendingConstraint {
                destination: "mill".into(),
                attribute: "cu".into(),
                min_grade: Vec::new(),
                max_grade: vec![Some(1.1)],
                soft_penalty_per_unit: None,
            }],
        }
    }

    fn run(case: &Case, mode: Option<RestrictedMilp>) -> Result<StockpileSchedule> {
        schedule_openpit_stockpiles_blending(
            case.blocks.clone(),
            case.arcs.clone(),
            &case.horizon,
            &case.dests,
            &case.specs,
            &case.caps,
            &case.blending,
            &StockpileSettings {
                period: None,
                alpha_points: (1..10).map(|k| k as f64 / 10.0).collect(),
                run_mixing_pass: false,
                slp: SlpSettings::default(),
                engine: UnitSettings::default(),
                restricted_milp: mode,
                milp_node_limit: None,
            },
        )
    }

    /// The best binned value over every assignment of the blocks to periods, each routed by
    /// the LP with those periods fixed.
    fn brute_force(case: &Case) -> f64 {
        let mut blocks = case.blocks.clone();
        let m = prepare_model(
            &mut blocks,
            &case.horizon,
            &case.dests,
            &case.specs,
            &case.caps,
            &case.blending,
        )
        .unwrap();
        let (n, tt) = (m.n(), m.tt as i32);
        let mut period = vec![-1i32; n];
        let mut best = f64::NEG_INFINITY;
        loop {
            let holds = case.arcs.iter().all(|&(i, j)| {
                let (pi, pj) = (period[i as usize], period[j as usize]);
                pi < 0 || (0..=pi).contains(&pj)
            });
            if holds {
                let ext = Extraction::Fixed(&period);
                let (lp, _) = build_lp(&m, &ext, Edges::Conservative, None).unwrap();
                if let Ok((_, value)) = solve_lp(&lp) {
                    best = best.max(value);
                }
            }
            let Some(k) = period.iter().position(|&p| p + 1 < tt) else {
                return best;
            };
            period[k] += 1;
            period[..k].fill(-1);
        }
    }

    /// The cumulative fractions of the joint LP of `case`, and the status of the restricted
    /// MILP of `mode` alone.
    fn joint(case: &Case, mode: RestrictedMilp) -> (Vec<f64>, MipStatus) {
        let mut blocks = case.blocks.clone();
        let m = prepare_model(
            &mut blocks,
            &case.horizon,
            &case.dests,
            &case.specs,
            &case.caps,
            &case.blending,
        )
        .unwrap();
        let econ = evaluate_blocks(&case.dests, &blocks.tonnes, &blocks.attributes).unwrap();
        let (lp, vars) =
            build_lp(&m, &Extraction::Free(&case.arcs), Edges::Conservative, None).unwrap();
        let (x, _) = solve_lp(&lp).unwrap();
        let y: Vec<f64> = vars.y.iter().map(|&c| x[c].clamp(0.0, 1.0)).collect();
        let out = solve_restricted(&m, &lp, &vars, &x, &y, &econ, mode, None, 42, None).unwrap();
        (y, out.status)
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-7 * b.abs().max(1.0)
    }

    #[test]
    fn time_windowing_finds_the_optimum_where_fixed_destinations_find_nothing() {
        let case = five_clusters();
        let best = brute_force(&case);
        assert!(best > 0.0);
        // The thresholds round the extraction alone and no rounding can make the grade.
        assert!(matches!(
            run(&case, None),
            Err(SchedulingError::InfeasibleSchedule { .. })
        ));
        // D goes to waste in every 1-Dest model, so the first period has no feed at grade.
        for mode in [
            RestrictedMilp::OneDest,
            RestrictedMilp::WasteDest,
            RestrictedMilp::StockpileDest,
        ] {
            assert_eq!(joint(&case, mode).1, MipStatus::Infeasible, "{mode:?}");
            assert!(matches!(
                run(&case, Some(mode)),
                Err(SchedulingError::InfeasibleSchedule { .. })
            ));
        }
        let (y, status) = joint(&case, RestrictedMilp::TimeWindow);
        assert_eq!(status, MipStatus::Optimal);
        for i in [0, 1, 2, 4] {
            assert!(close(y[i * 3], 0.625) && close(y[i * 3 + 1], 1.0), "{y:?}");
        }
        assert_eq!(y[9..12], [0.0; 3]);
        let out = run(&case, Some(RestrictedMilp::TimeWindow)).unwrap();
        assert_eq!(out.method, "milp_time_window");
        assert_eq!(out.milp_status.as_deref(), Some("optimal"));
        assert!(close(out.v_bin, best), "{} against {best}", out.v_bin);
        assert!(out.v_bin <= out.lp_upper_bound * (1.0 + 1e-9));
        assert!(out.verify_balance().unwrap() <= 1e-9);
        // Two of A, B and C go to the mill in the first period with the 400 t of D that lift
        // them to grade, then the third with E.
        assert_eq!(out.period[3], 0);
        assert!(close(out.routing[3 * 2], 0.8), "{}", out.routing[3 * 2]);
        assert_eq!(out.period[4], 1);
        assert_eq!(out.period.iter().filter(|&&p| p == 0).count(), 3);
    }

    #[test]
    fn every_mode_routes_small_sections_under_the_bound() {
        let modes = [
            RestrictedMilp::TimeWindow,
            RestrictedMilp::OneDest,
            RestrictedMilp::StockpileDest,
            RestrictedMilp::WasteDest,
        ];
        let mut wins = 0;
        for seed in 0..4 {
            let case = small_section(seed);
            let best = brute_force(&case);
            let plain = run(&case, None).unwrap();
            assert_eq!(plain.milp_status, None);
            for mode in modes {
                let out = run(&case, Some(mode)).unwrap();
                assert_eq!(out.milp_status.as_deref(), Some("optimal"), "{mode:?}");
                assert!(out.verify_balance().unwrap() <= 1e-9);
                let tol = 1e-7 * best.abs().max(1.0);
                assert!(out.v_bin <= best + tol, "seed {seed} {mode:?}");
                assert!(out.v_bin >= plain.v_bin - tol, "seed {seed} {mode:?}");
                assert!(best <= out.lp_upper_bound + tol);
                assert_eq!(out.lp_upper_bound, plain.lp_upper_bound);
                if out.method == mode.method() {
                    wins += 1;
                }
                assert_eq!(out, run(&case, Some(mode)).unwrap());
            }
        }
        assert!(wins > 0);
    }

    #[test]
    fn fixed_periods_and_unknown_names_are_refused() {
        let case = small_section(0);
        let err = RestrictedMilp::parse("windows").unwrap_err();
        assert!(err.to_string().contains("time_window"), "{err}");
        let fixed = schedule_openpit_stockpiles_blending(
            case.blocks.clone(),
            case.arcs.clone(),
            &case.horizon,
            &case.dests,
            &case.specs,
            &case.caps,
            &case.blending,
            &StockpileSettings {
                period: Some(vec![-1; 6]),
                alpha_points: vec![0.5],
                run_mixing_pass: false,
                slp: SlpSettings::default(),
                engine: UnitSettings::default(),
                restricted_milp: Some(RestrictedMilp::TimeWindow),
                milp_node_limit: None,
            },
        );
        assert!(matches!(fixed, Err(SchedulingError::InvalidInput(_))));
    }
}
