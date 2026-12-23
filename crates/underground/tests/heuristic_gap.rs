//! The heuristic schedules against branch and bound on small seeded instances that use every
//! constraint family, with the rules rechecked here from the inputs.

use std::collections::BTreeMap;

use minescheduling_core::{
    CapacityLimit, DestinationKind, DestinationRule, Horizon, Xoshiro256PlusPlus,
};
use minescheduling_underground::*;

struct Rng(Xoshiro256PlusPlus);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(Xoshiro256PlusPlus::seed(seed))
    }
    fn unit(&mut self) -> f64 {
        (self.0.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }
    fn below(&mut self, n: u64) -> u64 {
        self.0.next_u64() % n
    }
    fn pick<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.below(of.len() as u64) as usize]
    }
}

type Pairs = Vec<(u32, u32)>;

/// Stopes side by side on each level, joined along strike and to the level below.
fn grid(levels: usize, per: usize) -> (Pairs, Pairs) {
    let (mut faces, mut vertical) = (Vec::new(), Vec::new());
    for l in 0..levels {
        for j in 0..per {
            let k = (l * per + j) as u32;
            if j + 1 < per {
                faces.push((k, k + 1));
            }
            if l + 1 < levels {
                vertical.push((k, k + per as u32));
            }
        }
    }
    (faces, vertical)
}

fn progression(r: &mut Rng, pairs: usize) -> Vec<LevelProgression> {
    let modes = [LevelProgression::Overhand, LevelProgression::Underhand];
    if r.below(3) == 0 && pairs > 0 {
        // One block of the mine each way, split along strike.
        return (0..pairs).map(|k| modes[k % 2]).collect();
    }
    vec![r.pick(&modes)]
}

/// Solves strategic instance `seed` with at most `exact` stope-periods for the full MIP.
fn strategic(
    seed: u64,
    (levels, per, periods): (usize, usize, usize),
    exact: usize,
) -> UndergroundStrategicSchedule {
    let mut r = Rng::new(seed);
    let m = levels * per;
    let (faces, vertical) = grid(levels, per);
    let ids: Vec<i32> = (0..levels).map(|l| -100 - 50 * l as i32).collect();
    let spec = LevelOpeningSpec::new(
        ids.clone(),
        (0..levels).map(|_| r.range(0.1e6, 1.0e6)).collect(),
        (0..levels).map(|_| r.range(100.0, 300.0)).collect(),
        ids.windows(2).map(|w| (w[1], w[0])).collect(),
        r.pick(&[None, Some(1), Some(2)]),
    )
    .unwrap();
    let tonnes: Vec<f64> = (0..m).map(|_| r.range(20e3, 40e3)).collect();
    let stopes = StrategicStopes {
        stope_id: (0..m as u32).collect(),
        coords: (0..m)
            .map(|k| [30.0 * (k % per) as f64, 0.0, f64::from(ids[k / per])])
            .collect(),
        level: (0..m).map(|k| ids[k / per]).collect(),
        attributes: BTreeMap::from([(
            "au".to_string(),
            (0..m).map(|_| r.range(1.0, 6.0)).collect(),
        )]),
        mining_cost_per_t: vec![25.0; m],
        backfill_m3: tonnes.iter().map(|t| t / 2.8).collect(),
        backfill_cost_per_m3: vec![12.0; m],
        drive_metres: vec![60.0; m],
        cure_lag_periods: (0..m).map(|_| r.below(2) as u16).collect(),
        cure_lag_days: None,
        tonnes,
    };
    let rule = |name: &str, kind, metal: Option<&str>, rest: [f64; 4]| {
        let [recovery, price, processing, mining] = rest;
        DestinationRule::new(
            name.into(),
            kind,
            metal.map(String::from),
            recovery,
            price,
            processing,
            mining,
        )
        .unwrap()
    };
    let dests = [
        rule(
            "mill",
            DestinationKind::Mill,
            Some("au"),
            [0.92, 45.0, 22.0, 0.0],
        ),
        rule("waste", DestinationKind::Waste, None, [0.0, 0.0, 0.0, 2.0]),
    ];
    let mill = r.range(40e3, 90e3);
    let limits = [CapacityLimit::new(
        "milling".into(),
        "destination_tonnes:mill".into(),
        vec![Some(mill); periods],
        None,
    )
    .unwrap()];
    let cap = UndergroundCapacity::new(
        vec![Some(r.range(350.0, 600.0)); periods],
        vec![Some(r.range(60e3, 110e3)); periods],
        vec![Some(r.range(18e3, 40e3)); periods],
        r.pick(&[None, Some(1), Some(2)]),
    )
    .unwrap();
    let settings = StrategicSettings {
        shared_faces: faces,
        progression: progression(&mut r, vertical.len()),
        vertical,
        drive_cost_per_m: 3000.0,
        max_active_levels_per_period: r.pick(&[None, Some(1), Some(2)]),
        exact_threshold_stope_periods: exact,
        node_limit: 100_000,
        ..StrategicSettings::default()
    };
    let horizon = Horizon::new(vec![0.25; periods], 0.10, None, None).unwrap();
    schedule_underground_strategic(
        &horizon,
        &spec,
        stopes,
        &dests,
        &[],
        &limits,
        &[],
        &cap,
        &settings,
    )
    .unwrap()
}

fn chain_of_levels() -> UndergroundStrategicSchedule {
    let (n, periods) = (4, 12);
    let ids: Vec<i32> = (0..n).map(|l| -(l as i32)).collect();
    let spec = LevelOpeningSpec::new(
        ids.clone(),
        vec![1.0e5; n],
        vec![0.0; n],
        ids.windows(2).map(|w| (w[1], w[0])).collect(),
        Some(1),
    )
    .unwrap();
    let stopes = StrategicStopes {
        stope_id: (0..n as u32).collect(),
        coords: vec![[0.0; 3]; n],
        level: ids,
        tonnes: vec![1.0e4; n],
        attributes: BTreeMap::from([("au".to_string(), vec![5.0; n])]),
        mining_cost_per_t: vec![10.0; n],
        backfill_m3: vec![3.0e3; n],
        backfill_cost_per_m3: vec![1.0; n],
        drive_metres: vec![0.0; n],
        cure_lag_periods: vec![0; n],
        cure_lag_days: None,
    };
    let mill = DestinationRule::new(
        "mill".into(),
        DestinationKind::Mill,
        Some("au".into()),
        0.9,
        40.0,
        10.0,
        0.0,
    )
    .unwrap();
    let limit = CapacityLimit::new(
        "milling".into(),
        "destination_tonnes:mill".into(),
        vec![Some(1.0e5); periods],
        None,
    )
    .unwrap();
    let none = vec![None; periods];
    let cap = UndergroundCapacity::new(none.clone(), none.clone(), none, None).unwrap();
    let settings = StrategicSettings {
        vertical: vec![(0, 1), (1, 2), (2, 3)],
        progression: vec![LevelProgression::Overhand],
        exact_threshold_stope_periods: 0,
        ..StrategicSettings::default()
    };
    let horizon = Horizon::new(vec![0.25; periods], 0.10, None, None).unwrap();
    schedule_underground_strategic(
        &horizon,
        &spec,
        stopes,
        &[mill],
        &[],
        &[limit],
        &[],
        &cap,
        &settings,
    )
    .unwrap()
}

/// Solves activity instance `seed`; models of at most `exact` binaries go to the full MIP.
fn activities(
    seed: u64,
    (levels, per, periods): (usize, usize, usize),
    exact: usize,
) -> UndergroundSchedule {
    let mut r = Rng::new(seed);
    let m = levels * per;
    let (shared_faces, vertical) = grid(levels, per);
    let mut dev = DevelopmentInput::default();
    let mut dev_to_stope = Vec::new();
    let mut decline = None;
    for l in 0..levels {
        let z = -100 - 50 * l as i32;
        let mut push = |kind: u8, length: f64, cost: f64, pred: Option<u32>| {
            let s = dev.segment_id.len() as u32;
            dev.segment_id.push(s);
            dev.kind.push(kind);
            dev.level.push(z);
            dev.length_m.push(length);
            dev.cost_per_m.push(cost);
            dev.arcs.extend(pred.map(|p| (s, p)));
            s
        };
        let d = push(0, r.range(50.0, 250.0), 5000.0, decline);
        decline = Some(d);
        let mut prev = push(1, r.range(30.0, 100.0), 5000.0, Some(d));
        for j in 0..per {
            if j % 2 == 0 {
                prev = push(2, r.range(30.0, 120.0), 4000.0, Some(prev));
            }
            dev_to_stope.push(((l * per + j) as u32, prev));
        }
    }
    let tonnes: Vec<f64> = (0..m).map(|_| r.range(20e3, 60e3)).collect();
    let au: Vec<f64> = (0..m).map(|_| r.range(1.0, 6.0)).collect();
    let stopes = StopeInput {
        stope_id: (0..m as u32).collect(),
        level: (0..m).map(|k| -100 - 50 * (k / per) as i32).collect(),
        net_value: (0..m)
            .map(|k| tonnes[k] * (au[k] * 0.92 * 45.0 - 70.0))
            .collect(),
        backfill_m3: tonnes.iter().map(|t| t / 2.8).collect(),
        backfill_cost: tonnes.iter().map(|t| 12.0 * t / 2.8).collect(),
        cure_lag_periods: (0..m).map(|_| r.below(2) as u16).collect(),
        tonnes,
    };
    let seq = SequenceInput {
        dev_to_stope,
        shared_faces,
        progression: progression(&mut r, vertical.len()),
        vertical,
        primary: None,
    };
    let network = ActivityNetwork::build(&dev, &stopes, &seq).unwrap();
    let rates = [
        RateEntry::new("kind == 'stope'", None, Some(r.range(20e3, 50e3))).unwrap(),
        RateEntry::new("kind == 'backfill'", None, Some(r.range(9e3, 25e3))).unwrap(),
        RateEntry::new("true", None, Some(150.0)).unwrap(),
    ];
    let cap = UndergroundCapacity::new(
        vec![Some(r.range(150.0, 400.0)); periods],
        vec![Some(r.range(40e3, 100e3)); periods],
        vec![Some(r.range(10e3, 35e3)); periods],
        r.pick(&[None, Some(1), Some(2)]),
    )
    .unwrap();
    let settings = ActivitySettings {
        max_window_free_vars: exact,
        node_limit: 100_000,
        ..ActivitySettings::default()
    };
    let horizon = Horizon::new(vec![0.25; periods], 0.10, None, None).unwrap();
    let attributes = StopeAttributes::from([("au".to_string(), au)]);
    schedule_underground_activities(network, attributes, &horizon, &rates, &cap, &settings).unwrap()
}

const DIMS: [(usize, usize, usize); 2] = [(2, 3, 10), (3, 5, 14)];
const SEEDS: u64 = 12;

/// Prints the gaps to the optimum in percent and checks their median and maximum.
fn check_gaps(what: &str, mut gaps: Vec<f64>, median: f64, most: f64) {
    gaps.sort_by(f64::total_cmp);
    println!("{what}: {gaps:.3?}");
    assert!(gaps[0] >= -1e-7, "{what}: a schedule above the optimum");
    assert!(gaps[gaps.len() / 2] <= median, "{what}: {gaps:.3?}");
    assert!(gaps[gaps.len() - 1] <= most, "{what}: {gaps:.3?}");
}

fn gap(optimum: f64, npv: f64) -> f64 {
    100.0 * (optimum - npv) / optimum.abs().max(1.0)
}

fn recheck_strategic(s: &UndergroundStrategicSchedule) {
    s.verify().unwrap();
    assert!(s.lp_upper_bound >= s.npv - 1e-9 * s.npv.abs());
    let tt = s.horizon.num_periods();
    let (st, cap) = (&s.stopes, &s.capacity);
    let level = |k: usize| {
        s.levels
            .level_id
            .iter()
            .position(|&l| l == st.level[k])
            .unwrap()
    };
    for &(after, before, lag) in &s.arcs {
        let (p, f) = (
            s.stope_period[after as usize],
            s.fill_period[before as usize],
        );
        assert!(p < 0 || (f >= 0 && p > f + i32::from(lag)));
    }
    for &(l, above) in &s.levels.predecessor_levels {
        let open =
            |id| s.level_open_period[s.levels.level_id.iter().position(|&i| i == id).unwrap()];
        assert!(open(l) < 0 || (open(above) >= 0 && open(above) <= open(l)));
    }
    for k in 0..st.len() {
        let (p, f, o) = (
            s.stope_period[k],
            s.fill_period[k],
            s.level_open_period[level(k)],
        );
        assert!((p < 0 && f < 0) || (o >= 0 && o <= p && p < f && f < tt as i32));
    }
    for t in 0..tt {
        let at = |of: &[i32], q: &[f64]| -> f64 {
            (0..q.len())
                .filter(|&i| of[i] == t as i32)
                .map(|i| q[i])
                .sum()
        };
        let within = |used: f64, limit: &[Option<f64>]| {
            assert!(
                limit[t].is_none_or(|u| used <= u * (1.0 + 1e-6)),
                "period {t}: {used}"
            );
        };
        let opened = at(&s.level_open_period, &s.levels.access_metres);
        within(
            opened + at(&s.stope_period, &st.drive_metres),
            &cap.development_metres,
        );
        within(at(&s.stope_period, &st.tonnes), &cap.hoisting_tonnes);
        within(at(&s.fill_period, &st.backfill_m3), &cap.backfill_m3);
        let milled: f64 = (0..st.len())
            .filter(|&k| s.stope_period[k] == t as i32)
            .map(|k| st.tonnes[k] * s.routing.routing[k * s.routing.destinations.len()])
            .sum();
        within(milled, &s.routing.capacities[0].upper);
        let count = |l: usize| {
            (0..st.len())
                .filter(|&k| s.stope_period[k] == t as i32 && level(k) == l)
                .count() as u32
        };
        let active: Vec<u32> = (0..s.levels.level_id.len()).map(count).collect();
        assert!(
            cap.max_active_stopes_per_level
                .is_none_or(|n| active.iter().all(|&a| a <= n))
        );
        let levels = active.iter().filter(|&&a| a > 0).count() as u32;
        assert!(s.max_active_levels_per_period.is_none_or(|n| levels <= n));
        let opened = s
            .level_open_period
            .iter()
            .filter(|&&o| o == t as i32)
            .count() as u32;
        assert!(
            s.levels
                .max_levels_opened_per_period
                .is_none_or(|n| opened <= n)
        );
    }
}

#[test]
fn strategic_heuristic_is_close_to_the_optimum() {
    let mut gaps = Vec::new();
    for (seed, dims) in (0..SEEDS).flat_map(|s| DIMS.map(|d| (s, d))) {
        let exact = strategic(seed, dims, usize::MAX);
        let found = strategic(seed, dims, 0);
        assert_eq!((&*exact.method, &*found.method), ("exact", "heuristic"));
        recheck_strategic(&exact);
        recheck_strategic(&found);
        let same = (exact.lp_upper_bound - found.lp_upper_bound).abs();
        assert!(same <= 1e-9 * exact.lp_upper_bound);
        gaps.push(gap(exact.npv, found.npv));
    }
    check_gaps("strategic", gaps, 0.5, 3.0);
}

#[test]
fn activity_heuristic_is_close_to_the_optimum() {
    let mut gaps = Vec::new();
    for (seed, dims) in (0..SEEDS).flat_map(|s| DIMS.map(|d| (s, d))) {
        let exact = activities(seed, dims, usize::MAX);
        let found = activities(seed, dims, 0);
        assert_eq!((&*exact.method, &*found.method), ("exact", "heuristic"));
        for s in [&exact, &found] {
            assert!(s.verify().unwrap() <= 1e-9);
            assert!(s.npv >= 0.0 && s.lp_upper_bound >= s.npv - 1e-9 * s.npv);
        }
        gaps.push(gap(exact.npv, found.npv));
    }
    check_gaps("activities", gaps, 0.5, 3.0);
}

/// Four levels that wait on each other, one opening per period, and stopes mined upwards: the
/// deepest level opens in period 3, and no stope can start before it.
#[test]
fn deep_levels_open_over_several_periods() {
    let s = chain_of_levels();
    assert_eq!(s.method, "heuristic");
    assert_eq!(s.level_open_period, [0, 1, 2, 3]);
    assert_eq!(s.stope_period, [9, 7, 5, 3]);
    recheck_strategic(&s);
}

#[test]
fn schedules_do_not_depend_on_the_thread_count() {
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let text = |s: UndergroundSchedule| s.to_json().unwrap();
                (
                    strategic(3, DIMS[1], 0).to_json().unwrap(),
                    strategic(1, (6, 15, 24), 0).to_json().unwrap(),
                    text(activities(3, DIMS[1], 0)),
                    text(activities(1, (4, 10, 20), 0)),
                )
            })
    };
    let one = run(1);
    assert!(one == run(1) && one == run(5));
}
