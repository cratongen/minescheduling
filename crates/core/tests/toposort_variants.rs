//! The TopoSort variants of Rudge, Hill, Place and Poblete (Strategic Mine Planning 2026,
//! pp. 485-488) on a seeded pit with its ore under waste: feasibility of every variant, the
//! portfolio against variant 1, the LP bound, and the thread count.

use minescheduling_core::bz::TimeExpandedGraph;
use minescheduling_core::toposort::{
    CapacityMode, TABLE3, TopoSortVariant, Weighting, clean_fractions, expected_extraction_time,
    ore_first_rank, toposort_portfolio, variant_schedules,
};
use minescheduling_core::{
    BzSettings, PrecedenceGraph, Problem, SideRow, UnitSettings, Xoshiro256PlusPlus,
    schedule_units, solve_bz,
};

const NX: usize = 40;
const NZ: usize = 10;
const T: usize = 8;

/// A 40 x 10 section with 45 degree walls: three benches of waste, ore in half of the blocks
/// below, a mining row (extraction) and a milling row.
fn buried_pit(seed: u64) -> Problem {
    let n = NX * NZ;
    let mut rng = Xoshiro256PlusPlus::seed(seed);
    let mut unit = || (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
    let mut arcs = Vec::new();
    for iz in 1..NZ {
        for ix in 0..NX {
            for jx in ix.saturating_sub(1)..(ix + 2).min(NX) {
                arcs.push(((iz * NX + ix) as u32, ((iz - 1) * NX + jx) as u32));
            }
        }
    }
    let graph = PrecedenceGraph::from_arcs(n as u32, arcs).unwrap();
    let tonnes: Vec<f64> = (0..n).map(|_| 900.0 + 200.0 * unit()).collect();
    let value: Vec<f64> = (0..n)
        .map(|i| {
            let ore = i / NX >= 3 && unit() < 0.5;
            tonnes[i] * if ore { 8.0 + 14.0 * unit() } else { -2.0 }
        })
        .collect();
    let ore: Vec<f64> = (0..n)
        .map(|i| if value[i] > 0.0 { tonnes[i] } else { 0.0 })
        .collect();
    let limit = |q: &[f64], share: f64| vec![share * q.iter().sum::<f64>() / T as f64; T];
    let rows = vec![
        SideRow {
            name: "mining".into(),
            upper: limit(&tonnes, 0.6),
            q: tonnes,
            lower: vec![0.0; T],
        },
        SideRow {
            name: "milling".into(),
            upper: limit(&ore, 0.5),
            q: ore,
            lower: vec![0.0; T],
        },
    ];
    let discount = (1..=T).map(|k| 1.1f64.powi(-(k as i32))).collect();
    let bench = (0..n).map(|i| (i / NX) as i64).collect();
    Problem::new(graph, value, discount, rows, vec![0; n], bench)
        .unwrap()
        .restrict_to_ultimate_pit()
        .unwrap()
        .with_extraction_rows(vec![true, false])
        .unwrap()
}

/// The cleaned LP fractions and the LP upper bound.
fn relaxation(p: &Problem) -> (Vec<f64>, f64) {
    let te = TimeExpandedGraph::build(p).unwrap();
    let bz = solve_bz(p, &te, &BzSettings::default()).unwrap();
    let mut y = bz.y_lp;
    clean_fractions(p, &mut y);
    (y, bz.lp_upper_bound)
}

fn feasible(p: &Problem, period: &[i32]) -> bool {
    p.precedence_feasible(period) && p.violation(&p.usage(period)) == 0.0
}

#[test]
fn every_variant_is_feasible_and_the_portfolio_beats_variant_one() {
    for seed in [2020, 2021, 2022] {
        let p = buried_pit(seed);
        let (y, bound) = relaxation(&p);
        let schedules = variant_schedules(&p, &y, &TABLE3, false);
        assert_eq!(schedules.len(), 14);
        let mut distinct = Vec::new();
        for (k, period) in schedules.iter().enumerate() {
            assert!(feasible(&p, period), "seed {seed}: variant {}", k + 1);
            assert!(p.npv(period) <= bound, "seed {seed}: variant {}", k + 1);
            if !distinct.contains(&period) {
                distinct.push(period);
            }
        }
        // Destinations are fixed, so only the rearrangement of variant 3 has nothing to do.
        assert_eq!(schedules[2], schedules[1]);
        assert!(distinct.len() >= 8, "seed {seed}: {}", distinct.len());

        let first = p.npv(&schedules[0]);
        assert!(
            first < 0.98 * bound,
            "seed {seed}: variant 1 at {first} is within 2% of {bound}"
        );
        let tbar = expected_extraction_time(&y, T);
        let alphas = UnitSettings::default().alpha_points;
        let (plain, _) = toposort_portfolio(&p, &y, &tbar, &alphas, &[]);
        let (best, _) = toposort_portfolio(&p, &y, &tbar, &alphas, &TABLE3);
        assert!(feasible(&p, &best));
        let top = schedules.iter().map(|s| p.npv(s)).fold(first, f64::max);
        assert!(p.npv(&best) >= top.max(p.npv(&plain)));
        assert!(p.npv(&best) <= bound);
    }
}

#[test]
fn variants_do_not_depend_on_the_thread_count() {
    let p = buried_pit(2020);
    let (y, _) = relaxation(&p);
    let settings = UnitSettings {
        exact_threshold: 0,
        toposort_variants: TABLE3.to_vec(),
        ..UnitSettings::default()
    };
    let run = || {
        let unit = schedule_units(&p, &settings).unwrap();
        (
            variant_schedules(&p, &y, &TABLE3, false),
            unit.period,
            unit.npv.to_bits(),
        )
    };
    let want = run();
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        assert!(pool.install(run) == want, "{threads} threads");
    }
    assert!(feasible(&p, &want.1));
}

/// `n` units without arcs, of the values given, with the rows given.
fn loose(value: &[f64], rows: Vec<SideRow>, extraction: Vec<bool>, periods: usize) -> Problem {
    let n = value.len();
    let graph = PrecedenceGraph::from_arcs(n as u32, Vec::new()).unwrap();
    let discount = (1..=periods).map(|k| 0.9f64.powi(k as i32)).collect();
    Problem::new(
        graph,
        value.to_vec(),
        discount,
        rows,
        vec![0; n],
        vec![0; n],
    )
    .unwrap()
    .with_extraction_rows(extraction)
    .unwrap()
}

fn row(q: &[f64], upper: f64, periods: usize) -> SideRow {
    SideRow {
        name: "row".into(),
        q: q.to_vec(),
        upper: vec![upper; periods],
        lower: vec![0.0; periods],
    }
}

fn variant(weighting: Weighting, capacity: CapacityMode) -> TopoSortVariant {
    TopoSortVariant::new(weighting, capacity, false, false, false, false).unwrap()
}

#[test]
fn each_weighting_starts_a_unit_in_its_own_period() {
    let p = loose(&[1.0, 1.0], Vec::new(), Vec::new(), 4);
    // Shares 0.2, 0, 0.8, 0 and 0, 0.5, 0, 0 (half of the second unit stays).
    let y = [0.2, 0.2, 1.0, 1.0, 0.0, 0.5, 0.5, 0.5];
    let starts = [
        (Weighting::Regular, [1, 2]),
        (Weighting::First, [0, 1]),
        (Weighting::Middle, [1, 1]),
        (Weighting::Max, [2, 1]),
        (Weighting::Zero, [0, 0]),
    ];
    for (weighting, want) in starts {
        let got = variant_schedules(&p, &y, &[variant(weighting, CapacityMode::Regular)], false);
        assert_eq!(got[0], want, "{weighting:?}");
    }
}

#[test]
fn ore_first_peels_the_cheapest_unit_from_the_bottom() {
    // Unit 2 needs 0 and 1; unit 3 needs 1. Values: 0 waste, 1 waste, 2 ore, 3 poor ore.
    let arcs = vec![(2, 0), (2, 1), (3, 1)];
    let graph = PrecedenceGraph::from_arcs(4, arcs).unwrap();
    let value = vec![-3.0, -1.0, 9.0, 2.0];
    let p = Problem::new(
        graph,
        value,
        vec![0.9, 0.8],
        Vec::new(),
        vec![0; 4],
        vec![0; 4],
    )
    .unwrap();
    // The peel takes 3 (least of 2 and 3), then 2, then 0 (least of 0 and 1), then 1.
    assert_eq!(ore_first_rank(&p, &[true; 4]), [1, 0, 2, 3]);
    // Without unit 2 nothing needs the waste of unit 0, which then goes last.
    assert_eq!(ore_first_rank(&p, &[true, true, false, true]), [2, 0, 0, 1]);
}

#[test]
fn capacity_modes_guides_and_the_two_rules() {
    use CapacityMode as C;
    // Four units of 10 t at one weight, taken by descending value: 0, 2, 1, 3. The rock row
    // (extraction) takes 30 t a period; the mill row takes one of units 0 and 2 a period.
    let value = [9.0, 1.0, 8.0, 0.5];
    let rock = row(&[10.0; 4], 30.0, 3);
    let mill = row(&[10.0, 0.0, 10.0, 0.0], 10.0, 3);
    let p = loose(&value, vec![rock, mill], vec![true, false], 3);
    // The LP mines 3/8 of every unit in period 0 and the rest in period 1: 15 t and 25 t of
    // rock, 7.5 t and 12.5 t of mill feed.
    let y: Vec<f64> = (0..4).flat_map(|_| [0.375, 1.0, 1.0]).collect();
    let run =
        |v: TopoSortVariant, reroute: bool| variant_schedules(&p, &y, &[v], reroute).remove(0);
    let zero = |capacity| variant(Weighting::Zero, capacity);

    assert_eq!(run(zero(C::Regular), true), [0, 0, 1, 0]);
    // The LP usage as a limit: 15 t of rock and 7.5 t of feed in period 0, nothing in period 2.
    assert_eq!(run(zero(C::LpGuided), true), [1, 0, -1, 1]);
    // As a guide it only closes a row: the unit that crosses it has to fit under the limit.
    let guide = TopoSortVariant {
        guide: true,
        ..zero(C::LpGuided)
    };
    assert_eq!(run(guide, true), [0, 0, 1, 1]);
    // Extraction rows alone: both mill units in period 0, for a destination pass to route.
    assert_eq!(run(zero(C::Extraction), true), [0, 0, 0, 1]);
    assert_eq!(run(zero(C::LpGuidedExtraction), true), [0, 1, 1, -1]);
    // At fixed destinations the second mill unit moves to the next period.
    assert_eq!(run(zero(C::Extraction), false), [0, 0, 1, 1]);
    // Allow waste: the mill refuses unit 2 in period 0, so period 0 takes nothing more.
    let stop = TopoSortVariant {
        allow_waste: true,
        ..zero(C::Regular)
    };
    assert_eq!(run(stop, true), [0, 1, 1, 1]);
    // Rearrangement: unit 2 goes in period 0 anyway and leaves the mill row alone.
    let rearrange = TopoSortVariant {
        rearrange: true,
        ..zero(C::Regular)
    };
    assert_eq!(run(rearrange, true), [0, 0, 0, 1]);
    assert_eq!(run(rearrange, false), run(zero(C::Regular), false));
}

#[test]
fn waste_that_no_mined_unit_needs_is_left_out() {
    // Unit 1 (ore) needs unit 0 (waste); unit 3 (ore) needs unit 2 (waste) and never fits.
    let graph = PrecedenceGraph::from_arcs(4, vec![(1, 0), (3, 2)]).unwrap();
    let value = vec![-1.0, 5.0, -1.0, 5.0];
    let mill = row(&[0.0, 10.0, 0.0, 20.0], 10.0, 2);
    let p = Problem::new(
        graph,
        value,
        vec![0.9, 0.8],
        vec![mill],
        vec![0; 4],
        vec![0; 4],
    )
    .unwrap();
    let y = [1.0; 8];
    let zero = variant(Weighting::Zero, CapacityMode::Regular);
    assert_eq!(variant_schedules(&p, &y, &[zero], false)[0], [0, 0, -1, -1]);
}

#[test]
fn variant_inputs_are_checked() {
    assert_eq!(TopoSortVariant::table3(1).unwrap(), TABLE3[0]);
    assert_eq!(TopoSortVariant::table3(14).unwrap(), TABLE3[13]);
    for row in [0, 15] {
        let err = TopoSortVariant::table3(row).unwrap_err().to_string();
        assert!(err.contains("numbered 1 to 14"), "{err}");
    }
    assert!(Weighting::parse("last").is_err() && CapacityMode::parse("guided").is_err());
    let err = TopoSortVariant::new(
        Weighting::Max,
        CapacityMode::Extraction,
        true,
        false,
        false,
        false,
    );
    assert!(err.unwrap_err().to_string().contains("guide"));
}
