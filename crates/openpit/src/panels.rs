//! Phase-bench panel scheduling: every (phase, bench) panel is one scheduling unit, or a
//! cluster of bins mined one after another along a mining direction.

use std::collections::BTreeMap;

use minescheduling_core::error::{check_len, invalid};
use minescheduling_core::{
    CapacityLimit, DestinationRule, Horizon, PrecedenceGraph, Result, SequencedBins,
    schedule_sequenced_bins,
};

use crate::dbs::{
    BlockInput, DbsSettings, OpenPitSchedule, aggregate_rows, assemble, earliest_from_bench,
    expand_schedule, prepare, solve_unit_problem,
};

/// Schedules the panels of `phase_id` (`-1` outside every phase).
///
/// A panel needs every panel its blocks' precedence arcs reach, and panel `(k, b)` of phase
/// `k` also needs the deepest bench no deeper than `b + bench_lag` of the previous phase, so
/// an earlier pushback leads the next one by `bench_lag` benches.
pub fn schedule_phase_benches(
    blocks: BlockInput,
    phase_id: &[i32],
    arcs: Vec<(u32, u32)>,
    horizon: &Horizon,
    dests: &[DestinationRule],
    caps: &[CapacityLimit],
    bench_lag: usize,
    settings: &DbsSettings,
) -> Result<OpenPitSchedule> {
    schedule_panels(
        blocks, phase_id, None, arcs, horizon, dests, caps, bench_lag, settings,
    )
}

/// As `schedule_phase_benches`, with the blocks of a panel mined in the order of
/// `bin_sequence` (Rudge et al., Strategic Mine Planning 2026, pp. 482-485). The blocks of a
/// panel with the same value are one bin, and the bins go in ascending value. A panel starts
/// once the panels it needs are finished, and takes one period or two consecutive ones: a
/// prefix of its bins, then the rest. A panel started in the last period may stop after any
/// bin. The capacities take upper limits only.
pub fn schedule_sequenced_phase_benches(
    blocks: BlockInput,
    phase_id: &[i32],
    bin_sequence: &[i32],
    arcs: Vec<(u32, u32)>,
    horizon: &Horizon,
    dests: &[DestinationRule],
    caps: &[CapacityLimit],
    bench_lag: usize,
    settings: &DbsSettings,
) -> Result<OpenPitSchedule> {
    schedule_panels(
        blocks,
        phase_id,
        Some(bin_sequence),
        arcs,
        horizon,
        dests,
        caps,
        bench_lag,
        settings,
    )
}

fn schedule_panels(
    mut blocks: BlockInput,
    phase_id: &[i32],
    bin_sequence: Option<&[i32]>,
    arcs: Vec<(u32, u32)>,
    horizon: &Horizon,
    dests: &[DestinationRule],
    caps: &[CapacityLimit],
    bench_lag: usize,
    settings: &DbsSettings,
) -> Result<OpenPitSchedule> {
    let n = blocks.tonnes.len();
    check_len(phase_id.len(), n, "phase_id")?;
    if let Some(seq) = bin_sequence {
        check_len(seq.len(), n, "bin_sequence")?;
    }
    if let Some(i) = phase_id.iter().position(|&p| p < -1) {
        return Err(invalid(format!(
            "phase_id[{i}] = {} is below -1",
            phase_id[i]
        )));
    }
    let prep = prepare(&mut blocks, arcs, horizon, dests, caps)?;
    let tt = horizon.num_periods();

    let mut max_phase = -1i32;
    let mut max_bench = -1i64;
    for i in 0..n {
        if phase_id[i] >= 0 {
            max_phase = max_phase.max(phase_id[i]);
            max_bench = max_bench.max(prep.bench[i]);
        }
    }
    if max_phase < 0 {
        return Err(invalid("phase_id puts no block in a phase"));
    }
    let num_phases_span = (max_phase as usize) + 1;
    let num_benches = (max_bench as usize) + 1;
    let dense_limit = (16usize.saturating_mul(n.max(1024))).min(4_194_304);
    let (keys, panel): (Vec<(i32, i64)>, Vec<u32>) = if let Some(grid_len) =
        num_phases_span.checked_mul(num_benches)
        && grid_len <= dense_limit
    {
        let mut grid = vec![u32::MAX; grid_len];
        for i in 0..n {
            let ph = phase_id[i];
            if ph >= 0 {
                grid[ph as usize * num_benches + prep.bench[i] as usize] = 1;
            }
        }
        let mut keys = Vec::new();
        for ph in 0..num_phases_span {
            let row_off = ph * num_benches;
            for b in 0..num_benches {
                if grid[row_off + b] != u32::MAX {
                    grid[row_off + b] = keys.len() as u32;
                    keys.push((ph as i32, b as i64));
                }
            }
        }
        let panel: Vec<u32> = (0..n)
            .map(|i| {
                let ph = phase_id[i];
                if ph >= 0 {
                    grid[ph as usize * num_benches + prep.bench[i] as usize]
                } else {
                    u32::MAX
                }
            })
            .collect();
        (keys, panel)
    } else {
        let mut panel_of_key: BTreeMap<(i32, i64), u32> = BTreeMap::new();
        for i in 0..n {
            if phase_id[i] >= 0 {
                panel_of_key.insert((phase_id[i], prep.bench[i]), 0);
            }
        }
        let keys: Vec<(i32, i64)> = panel_of_key.keys().copied().collect();
        for (id, key) in keys.iter().enumerate() {
            panel_of_key.insert(*key, id as u32);
        }
        let panel: Vec<u32> = (0..n)
            .map(|i| {
                if phase_id[i] >= 0 {
                    panel_of_key[&(phase_id[i], prep.bench[i])]
                } else {
                    u32::MAX
                }
            })
            .collect();
        (keys, panel)
    };
    let np = keys.len();

    // Group active blocks by panel (CSR) and deduplicate inter-panel arcs via generation stamp.
    let mut p_off = vec![0usize; np + 1];
    for &p in &panel {
        if p != u32::MAX {
            p_off[p as usize + 1] += 1;
        }
    }
    for p in 0..np {
        p_off[p + 1] += p_off[p];
    }
    let mut p_cur = p_off[..np].to_vec();
    let mut p_blocks = vec![0u32; p_off[np]];
    for (i, &p) in panel.iter().enumerate() {
        if p != u32::MAX {
            let pos = p_cur[p as usize];
            p_blocks[pos] = i as u32;
            p_cur[p as usize] = pos + 1;
        }
    }

    // Group `keys` (already sorted by `(phase, bench)`) into contiguous per-phase ranges for
    // O(log B) binary-search `bench_lag` lookup.
    let mut phase_ranges: Vec<(usize, usize)> = Vec::new();
    let mut idx = 0usize;
    while idx < np {
        let ph = keys[idx].0;
        let start = idx;
        idx += 1;
        while idx < np && keys[idx].0 == ph {
            idx += 1;
        }
        phase_ranges.push((start, idx));
    }
    let mut lead_of_panel = vec![u32::MAX; np];
    for w in phase_ranges.windows(2) {
        let (prev_start, prev_end) = w[0];
        let (cur_start, cur_end) = w[1];
        let prev_slice = &keys[prev_start..prev_end];
        for id in cur_start..cur_end {
            let target = keys[id].1.saturating_add(bench_lag as i64);
            let pp = prev_slice.partition_point(|&(_, pb)| pb <= target);
            if pp > 0 {
                lead_of_panel[id] = (prev_start + pp - 1) as u32;
            }
        }
    }

    let mut seen = vec![0u32; np];
    let mut stamp = 0u32;
    let mut arcs = Vec::with_capacity(np * 4);
    for p in 0..np {
        if stamp == u32::MAX {
            seen.fill(0);
            stamp = 0;
        }
        stamp += 1;
        let p_u32 = p as u32;
        for &i_u32 in &p_blocks[p_off[p]..p_off[p + 1]] {
            let i = i_u32 as usize;
            for &j_u32 in prep.graph.predecessors(i_u32) {
                let j = j_u32 as usize;
                let pj = panel[j];
                if pj == u32::MAX {
                    return Err(invalid(format!(
                        "block {i} in phase {} needs block {j}, which is outside every phase",
                        phase_id[i]
                    )));
                }
                if pj != p_u32 {
                    if seen[pj as usize] != stamp {
                        seen[pj as usize] = stamp;
                        arcs.push((p_u32, pj));
                    }
                } else if let Some(seq) = bin_sequence
                    && seq[i] < seq[j]
                {
                    return Err(invalid(format!(
                        "bin_sequence puts block {i} before block {j} of the same panel, which it needs"
                    )));
                }
            }
        }
        let lead = lead_of_panel[p];
        if lead != u32::MAX && seen[lead as usize] != stamp {
            seen[lead as usize] = stamp;
            arcs.push((p_u32, lead));
        }
    }
    let graph = PrecedenceGraph::from_arcs(np as u32, arcs).map_err(|e| match e {
        mineplanning_core::MineplanningError::PrecedenceCycle { cycle, .. } => {
            let named: Vec<(i32, i64)> = cycle.iter().map(|&c| keys[c as usize]).collect();
            invalid(format!(
                "phase_id and bench_lag give cyclic panel precedence through (phase, bench) panels {named:?}"
            ))
        }
        other => other.into(),
    })?;

    // The scheduling unit of each block: its panel, or its bin, numbered panel by panel in
    // mining order. `sizes` counts the bins of each panel.
    let (unit_of, sizes) = match bin_sequence {
        None => (panel, vec![1; np]),
        Some(seq) => {
            let mut bin_of_key: BTreeMap<(u32, i32), u32> = BTreeMap::new();
            for i in 0..n {
                if panel[i] != u32::MAX {
                    bin_of_key.insert((panel[i], seq[i]), 0);
                }
            }
            let mut sizes = vec![0; np];
            for (id, (key, bin)) in bin_of_key.iter_mut().enumerate() {
                *bin = id as u32;
                sizes[key.0 as usize] += 1;
            }
            let unit_of = (0..n)
                .map(|i| {
                    if panel[i] == u32::MAX {
                        u32::MAX
                    } else {
                        bin_of_key[&(panel[i], seq[i])]
                    }
                })
                .collect();
            (unit_of, sizes)
        }
    };
    let nu: usize = sizes.iter().sum();

    let mut value = vec![0.0; nu];
    for (i, &u) in unit_of.iter().enumerate() {
        if u != u32::MAX {
            value[u as usize] += prep.econ.value[i];
        }
    }
    let rows = aggregate_rows(&prep.rows, &unit_of, nu);
    let bench: Vec<i64> = keys.iter().map(|k| k.1).collect();
    let unit = if bin_sequence.is_some() {
        let earliest = earliest_from_bench(&bench, settings.sinking_rate_benches_per_period)?;
        let panel_arcs = graph.arcs().iter().map(|a| (a[0], a[1])).collect();
        let bins = SequencedBins::new(
            &sizes,
            panel_arcs,
            value,
            horizon.economic_df.clone(),
            rows,
            &earliest,
            &bench,
        )?;
        schedule_sequenced_bins(&bins, &settings.engine)?
    } else {
        solve_unit_problem(graph, value, horizon, rows, bench, None, settings)?
    };

    let (period, lp, tbar) = expand_schedule(&unit, &unit_of, tt);
    assemble(
        blocks, horizon, dests, prep.econ, period, lp, tbar, unit, caps, settings,
    )
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use mineplanning_solver::{
        BranchAndBoundSolver, LpModel, LpStatus, MipModel, MipSettings, MipStatus, Sense,
        SimplexSolver,
    };
    use minescheduling_core::{DestinationKind, SchedulingError, Xoshiro256PlusPlus};

    use super::*;

    const NX: usize = 8;
    const NY: usize = 2;
    const NZ: usize = 3;
    const T: usize = 8;
    const BINS: usize = 4;
    const MINING: f64 = 6500.0;
    const MILLING: f64 = 4500.0;

    /// Two phases of three benches, four bins of two blocks in every panel: phase 0 is the
    /// west half and phase 1 the east half, both advancing east.
    struct Model {
        blocks: BlockInput,
        phase: Vec<i32>,
        sequence: Vec<i32>,
        arcs: Vec<(u32, u32)>,
        horizon: Horizon,
        dests: Vec<DestinationRule>,
        caps: Vec<CapacityLimit>,
    }

    fn model(seed: u64) -> Model {
        let mut rng = Xoshiro256PlusPlus::seed(seed);
        let mut unit = || (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        let n = NX * NY * NZ;
        let (mut coords, mut tonnes, mut cu) = (Vec::new(), Vec::new(), Vec::new());
        let (mut phase, mut sequence, mut arcs) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..n {
            let (ix, iy, iz) = (i % NX, (i / NX) % NY, i / (NX * NY));
            coords.push([
                5.0 + 10.0 * ix as f64,
                5.0 + 10.0 * iy as f64,
                5.0 + 10.0 * iz as f64,
            ]);
            tonnes.push(1000.0 * (0.9 + 0.2 * unit()));
            cu.push(if unit() < 0.5 {
                0.3 + 1.2 * unit()
            } else {
                0.05
            });
            phase.push((ix / BINS) as i32);
            sequence.push((ix % BINS) as i32);
            if iz + 1 < NZ {
                arcs.push((i as u32, (i + NX * NY) as u32));
            }
        }
        let dests = vec![
            DestinationRule::new(
                "mill".into(),
                DestinationKind::parse("mill").unwrap(),
                Some("cu".into()),
                0.9,
                40.0,
                12.0,
                2.0,
            )
            .unwrap(),
            DestinationRule::new(
                "waste".into(),
                DestinationKind::parse("waste").unwrap(),
                None,
                0.0,
                0.0,
                0.0,
                2.0,
            )
            .unwrap(),
        ];
        let cap = |name: &str, target: &str, upper: f64| {
            CapacityLimit::new(name.into(), target.into(), vec![Some(upper); T], None).unwrap()
        };
        Model {
            blocks: BlockInput {
                coords,
                tonnes,
                attributes: BTreeMap::from([("cu".to_string(), cu)]),
            },
            phase,
            sequence,
            arcs,
            horizon: Horizon::new(vec![1.0; T], 0.1, None, None).unwrap(),
            dests,
            caps: vec![
                cap("mining", "total_tonnes", MINING),
                cap("milling", "destination_tonnes:mill", MILLING),
            ],
        }
    }

    /// Bin of a block: panels by phase then bench from the top, four bins in each.
    fn bin_of(m: &Model, i: usize) -> usize {
        let bench = NZ - 1 - i / (NX * NY);
        (m.phase[i] as usize * NZ + bench) * BINS + m.sequence[i] as usize
    }

    /// The uncontracted Sequenced-Bins model, built here from the blocks: one column per bin
    /// and period. Returns the LP and the mill tonnes of every bin.
    fn oracle(m: &Model, bench_lag: usize) -> LpModel {
        let nb = 2 * NZ * BINS;
        let (mut value, mut rock, mut ore) = (vec![0.0; nb], vec![0.0; nb], vec![0.0; nb]);
        for i in 0..m.blocks.tonnes.len() {
            let (t, g) = (m.blocks.tonnes[i], m.blocks.attributes["cu"][i]);
            let (mill, waste) = (m.dests[0].value(t, g), m.dests[1].value(t, g));
            let b = bin_of(m, i);
            value[b] += mill.max(waste);
            rock[b] += t;
            if mill > waste {
                ore[b] += t;
            }
        }
        let df = &m.horizon.economic_df;
        let mut lp = LpModel::new(Sense::Maximize);
        for b in 0..nb {
            for t in 0..T {
                let d = if t + 1 < T { df[t] - df[t + 1] } else { df[t] };
                lp.add_col(d * value[b], 0.0, 1.0).unwrap();
            }
        }
        let mut le = |a: usize, b: usize| {
            lp.add_row(f64::NEG_INFINITY, 0.0, &[(a, 1.0), (b, -1.0)])
                .unwrap();
        };
        let first = |phase: usize, bench: usize| (phase * NZ + bench) * BINS;
        for b in 0..nb {
            for t in 0..T {
                if t + 1 < T {
                    le(b * T + t, b * T + t + 1);
                }
                // The sequence: a bin after the one before it.
                if b % BINS > 0 {
                    le(b * T + t, (b - 1) * T + t);
                }
            }
        }
        for phase in 0..2 {
            for bench in 0..NZ {
                let (a, z) = (first(phase, bench), first(phase, bench) + BINS - 1);
                for t in 0..T {
                    // A panel starts once the bench above and the lead bench are finished.
                    if bench > 0 {
                        le(a * T + t, (first(phase, bench - 1) + BINS - 1) * T + t);
                    }
                    if phase == 1 {
                        let lead = first(0, (bench + bench_lag).min(NZ - 1)) + BINS - 1;
                        le(a * T + t, lead * T + t);
                    }
                    // Started by t, finished by t + 1.
                    if t + 1 < T {
                        le(a * T + t, z * T + t + 1);
                    }
                }
            }
        }
        for (q, upper) in [(&rock, MINING), (&ore, MILLING)] {
            for t in 0..T {
                let mut e = Vec::new();
                for b in 0..nb {
                    e.push((b * T + t, q[b]));
                    if t > 0 {
                        e.push((b * T + t - 1, -q[b]));
                    }
                }
                lp.add_row(f64::NEG_INFINITY, upper, &e).unwrap();
            }
        }
        lp
    }

    #[test]
    fn sequenced_bins_match_the_uncontracted_lp_and_the_binary_mip() {
        const { assert!(2 * NZ * BINS * T <= 200) };
        let mut split_panels = 0;
        for seed in 0..4 {
            let m = model(seed);
            let s = schedule_sequenced_phase_benches(
                m.blocks.clone(),
                &m.phase,
                &m.sequence,
                m.arcs.clone(),
                &m.horizon,
                &m.dests,
                &m.caps,
                1,
                &DbsSettings::default(),
            )
            .unwrap();

            let lp = oracle(&m, 1);
            let relaxed = SimplexSolver::default().solve(&lp).unwrap();
            assert_eq!(relaxed.status, LpStatus::Optimal);
            let want = relaxed.objective;
            assert!(
                (s.lp_upper_bound - want).abs() <= 1e-6 * want.abs().max(1.0),
                "seed {seed}: contracted BZ bound {} against the LP {want}",
                s.lp_upper_bound
            );
            assert!(s.npv <= s.lp_upper_bound + 1e-9 * s.lp_upper_bound.abs());

            let cols = lp.num_cols();
            let mip = MipModel::from_lp(lp, vec![true; cols]).unwrap();
            let best = BranchAndBoundSolver::new(MipSettings {
                rel_gap: 1e-9,
                abs_gap: 1e-9,
                ..MipSettings::default()
            })
            .solve(&mip)
            .unwrap();
            assert_eq!(best.report.status, MipStatus::Optimal);
            let optimum = best.report.incumbent.unwrap();
            assert_eq!(s.method, "exact", "seed {seed}");
            assert!(
                (s.npv - optimum).abs() <= 1e-6 * optimum.abs().max(1.0),
                "seed {seed}: schedule {} against the MIP {optimum}",
                s.npv
            );

            // A panel takes one period, or a prefix of its bins in one and the rest in the next.
            let mut bin_period = [None; 2 * NZ * BINS];
            for i in 0..s.period.len() {
                let b = bin_of(&m, i);
                assert!(
                    bin_period[b].is_none_or(|p| p == s.period[i]),
                    "a bin is split"
                );
                bin_period[b] = Some(s.period[i]);
            }
            for panel in bin_period.chunks(BINS) {
                let p: Vec<i32> = panel.iter().map(|p| p.unwrap()).collect();
                let mined = p.iter().take_while(|&&t| t >= 0).count();
                assert!(
                    p[mined..].iter().all(|&t| t < 0),
                    "the mined bins are no prefix"
                );
                if mined == 0 {
                    continue;
                }
                assert!(
                    p[..mined].windows(2).all(|w| w[0] <= w[1]),
                    "out of sequence"
                );
                assert!(p[mined - 1] - p[0] <= 1, "a panel over three periods");
                assert!(mined == BINS || p[0] == T as i32 - 1, "an unfinished panel");
                split_panels += (p[mined - 1] > p[0]) as usize;
            }

            assert!(s.verify_balance().unwrap() <= 1e-9);
            let table = s.summary();
            let mut rock = [0.0; T];
            for i in 0..s.period.len() {
                if s.period[i] >= 0 {
                    rock[s.period[i] as usize] += m.blocks.tonnes[i];
                }
            }
            for t in 0..T {
                assert!((table.mined_tonnes[t] - rock[t]).abs() <= 1e-9 * rock[t].max(1.0));
                assert!(rock[t] <= MINING * (1.0 + 1e-9));
                assert!(table.destination_tonnes[t * 2] <= MILLING * (1.0 + 1e-9));
            }
        }
        assert!(split_panels > 0, "no panel was split across two periods");
    }

    #[test]
    fn one_bin_per_panel_is_the_panel_schedule() {
        let m = model(7);
        let caps = [CapacityLimit::new(
            "mining".into(),
            "total_tonnes".into(),
            vec![Some(2.0 * MINING); T],
            None,
        )
        .unwrap()];
        let run = |sequence: Option<&[i32]>| {
            schedule_panels(
                m.blocks.clone(),
                &m.phase,
                sequence,
                m.arcs.clone(),
                &m.horizon,
                &m.dests,
                &caps,
                1,
                &DbsSettings::default(),
            )
            .unwrap()
        };
        let (panels, bins) = (run(None), run(Some(&vec![0; m.phase.len()])));
        assert_eq!(
            (panels.method.as_str(), bins.method.as_str()),
            ("exact", "exact")
        );
        assert!((panels.npv - bins.npv).abs() <= 1e-6 * panels.npv.abs());
        let tol = 2e-6 * panels.lp_upper_bound.abs();
        assert!((panels.lp_upper_bound - bins.lp_upper_bound).abs() <= tol);
    }

    #[test]
    fn a_sequence_against_the_arcs_of_a_panel_is_rejected() {
        let mut m = model(1);
        // Block 1 needs block 0 of its panel, which the sequence mines first.
        m.arcs.push((1, 0));
        let run = |m: &Model, sequence: &[i32]| {
            schedule_sequenced_phase_benches(
                m.blocks.clone(),
                &m.phase,
                sequence,
                m.arcs.clone(),
                &m.horizon,
                &m.dests,
                &m.caps,
                1,
                &DbsSettings::default(),
            )
        };
        assert!(run(&m, &m.sequence).is_ok());
        let mut reversed = m.sequence.clone();
        reversed.swap(0, 1);
        let err = run(&m, &reversed).unwrap_err();
        assert!(matches!(&err, SchedulingError::InvalidInput(e) if e.contains("bin_sequence")));
        let err = run(&m, &m.sequence[1..]).unwrap_err();
        assert!(matches!(&err, SchedulingError::InvalidInput(e) if e.contains("entries")));
    }
}
