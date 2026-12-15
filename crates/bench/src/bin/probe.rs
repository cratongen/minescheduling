//! Scale probe: runs one seeded workload of this crate once and prints one JSON line with
//! its time breakdown and counters.
//!
//! ```text
//! probe <workload> <size> [--periods N] [--realizations N] [--cap-seconds S] [--ultimate-pit]
//! ```
//!
//! `size` is a preset of the table in `PRESETS` or explicit dimensions (`30x30x15`). The line
//! holds the status (`ok`, `error`, or `did_not_finish` with the phase the run was in when the
//! cap stopped it), the wall time, the events of `minescheduling_core::probe` grouped by name,
//! the solver counters and top-level LP and MIP solves of `mineplanning_solver::stats`, the
//! CPU load before, every 60 s during, and after the run, and the peak working set and CPU
//! time of the process. The builders check every result (precedence, capacities, mass and
//! metal balance, the LP bound), so `ok` means a checked schedule. `--ultimate-pit` first
//! restricts a pit model to the maximum closure of its block values.
//!
//! Besides the workloads of the benches there are three that isolate one stage:
//! `pricing` (one cold pseudoflow on the time-expanded graph with the objective weights),
//! `rounding` (TopoSort rounding and the local search on the fractions of a greedy
//! bench-by-bench schedule, no LP), and `lu_identity` and `lu_bidiagonal` (one basis
//! factorization of that shape inside a simplex solve that needs no pivot).

use std::fmt::Write as _;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::process::Command;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use mineplanning_solver::pseudoflow::run_workspace;
use mineplanning_solver::{
    Basis, LpModel, LpStatus, PseudoflowWorkspace, SelectionRule, Sense, SimplexSolver, VarStatus,
    solve_max_closure,
};
use minescheduling_bench::{
    PitModel, Workload, openpit_bz_lp, openpit_dbs, pit_model, pit_problem, shortterm, stochastic,
    stockpile_blending, underground_activities, underground_strategic,
};
use minescheduling_core::bz::TimeExpandedGraph;
use minescheduling_core::probe::solver::Counter;
use minescheduling_core::schedule::estimate_bytes;
use minescheduling_core::search::local_search;
use minescheduling_core::toposort::{expected_extraction_time, toposort_round};
use minescheduling_core::{
    PrecedenceGraph, Result, SchedulingError, UNMINED, Xoshiro256PlusPlus, evaluate_blocks, probe,
};
use minescheduling_openpit::BlockInput;

/// Workload, default periods, what the dimensions are, and the size presets.
const PRESETS: [(&str, usize, &str, &[(&str, &[usize])]); 11] = [
    (
        "bz",
        15,
        "nx x ny x nz blocks",
        &[
            ("13500", &[30, 30, 15]),
            ("30000", &[45, 45, 15]),
            ("54000", &[60, 60, 15]),
            ("100000", &[82, 82, 15]),
            ("200000", &[100, 100, 20]),
            ("1000000", &[200, 250, 20]),
        ],
    ),
    (
        "dbs",
        10,
        "nx x ny x nz blocks",
        &[
            ("180", &[6, 6, 5]),
            ("600", &[10, 10, 6]),
            ("1800", &[15, 15, 8]),
            ("5000", &[25, 25, 8]),
        ],
    ),
    (
        "stochastic",
        10,
        "nx x ny x nz blocks",
        &[
            ("16000", &[40, 40, 10]),
            ("50000", &[71, 71, 10]),
            ("100000", &[100, 100, 10]),
        ],
    ),
    (
        "stockpile",
        10,
        "nx x ny x nz blocks",
        &[
            ("4000", &[20, 20, 10]),
            ("9000", &[30, 30, 10]),
            ("25000", &[50, 50, 10]),
            ("100000", &[100, 100, 10]),
        ],
    ),
    (
        "ug_activities",
        24,
        "levels x stopes per level x drive segments per heading",
        &[
            ("96", &[2, 10, 2]),
            ("240", &[5, 10, 2]),
            ("600", &[5, 25, 6]),
            ("2500", &[10, 50, 16]),
        ],
    ),
    (
        "ug_strategic",
        24,
        "levels x stopes per level",
        &[
            ("20", &[2, 10]),
            ("30", &[3, 10]),
            ("100", &[10, 10]),
            ("500", &[10, 50]),
        ],
    ),
    (
        "shortterm",
        12,
        "benches x polygons per bench",
        &[("2000", &[4, 500])],
    ),
    (
        "pricing",
        15,
        "nx x ny x nz blocks",
        &[
            ("13500", &[30, 30, 15]),
            ("200000", &[100, 100, 20]),
            ("1000000", &[200, 250, 20]),
        ],
    ),
    (
        "rounding",
        15,
        "nx x ny x nz blocks",
        &[
            ("13500", &[30, 30, 15]),
            ("200000", &[100, 100, 20]),
            ("1000000", &[200, 250, 20]),
        ],
    ),
    (
        "lu_identity",
        0,
        "rows",
        &[
            ("1000", &[1000]),
            ("10000", &[10000]),
            ("100000", &[100_000]),
        ],
    ),
    (
        "lu_bidiagonal",
        0,
        "rows",
        &[
            ("1000", &[1000]),
            ("10000", &[10000]),
            ("100000", &[100_000]),
        ],
    ),
];

fn usage() -> String {
    let mut text = String::from(
        "usage: probe <workload> <size> [--periods N] [--realizations N] [--cap-seconds S] [--ultimate-pit]\n",
    );
    for (name, periods, dims, sizes) in PRESETS {
        let presets: Vec<String> = sizes
            .iter()
            .map(|(size, d)| format!("{size} = {}", join(d, "x")))
            .collect();
        let _ = writeln!(
            text,
            "  {name}: {dims}, {periods} periods; sizes {}",
            presets.join(", ")
        );
    }
    text
}

fn join(values: &[usize], sep: &str) -> String {
    let parts: Vec<String> = values.iter().map(usize::to_string).collect();
    parts.join(sep)
}

struct Args {
    workload: String,
    size: String,
    dims: Vec<usize>,
    periods: usize,
    realizations: usize,
    cap_seconds: u64,
    ultimate_pit: bool,
}

fn parse() -> std::result::Result<Args, String> {
    let mut argv: Vec<String> = std::env::args().skip(1).collect();
    let all = argv.len();
    argv.retain(|a| a != "--ultimate-pit");
    let ultimate_pit = argv.len() < all;
    let mut plain = Vec::new();
    let mut options = [None; 3];
    let mut k = 0;
    while k < argv.len() {
        let slot = ["--periods", "--realizations", "--cap-seconds"]
            .iter()
            .position(|o| *o == argv[k]);
        match slot {
            Some(slot) => {
                let value = argv.get(k + 1).and_then(|v| v.parse::<u64>().ok());
                options[slot] = Some(value.ok_or(format!("{} needs a whole number", argv[k]))?);
                k += 2;
            }
            None => {
                plain.push(argv[k].clone());
                k += 1;
            }
        }
    }
    let [workload, size] = plain.as_slice() else {
        return Err("expected a workload and a size".into());
    };
    let Some((_, periods, _, sizes)) = PRESETS.iter().find(|p| p.0 == workload) else {
        return Err(format!("unknown workload {workload:?}"));
    };
    let dims = match sizes.iter().find(|s| s.0 == size) {
        Some((_, d)) => d.to_vec(),
        None => size
            .split('x')
            .map(|v| v.parse::<usize>().ok().filter(|&v| v > 0))
            .collect::<Option<Vec<usize>>>()
            .filter(|d| d.len() == sizes[0].1.len())
            .ok_or(format!(
                "{size:?} is not a preset or dimensions of {workload}"
            ))?,
    };
    Ok(Args {
        workload: workload.clone(),
        size: size.clone(),
        dims,
        periods: options[0].map_or(*periods, |v| v as usize),
        realizations: options[1].map_or(50, |v| v as usize),
        cap_seconds: options[2].unwrap_or(1200),
        ultimate_pit,
    })
}

fn fail<T>(message: String) -> Result<T> {
    Err(SchedulingError::SolverError(format!(
        "probe check failed: {message}"
    )))
}

/// `m` restricted to its ultimate pit: the maximum closure of the block values. The
/// capacities stay as they are.
fn ultimate_pit(m: &PitModel) -> Result<PitModel> {
    probe::phase("ultimate_pit");
    let n = m.blocks.tonnes.len();
    let econ = evaluate_blocks(&m.dests, &m.blocks.tonnes, &m.blocks.attributes)?;
    let graph = PrecedenceGraph::from_arcs(n as u32, m.arcs.clone())?;
    let clock = Instant::now();
    let (mask, _, _) = solve_max_closure(&graph, &econ.value, SelectionRule::LowestLabel)?;
    let seconds = clock.elapsed().as_secs_f64();
    if m.arcs
        .iter()
        .any(|&(i, j)| mask[i as usize] && !mask[j as usize])
    {
        return fail("the ultimate pit is not closed under precedence".into());
    }
    let mut id = vec![u32::MAX; n];
    let mut inside = 0u32;
    for i in 0..n {
        if mask[i] {
            id[i] = inside;
            inside += 1;
        }
    }
    let keep = |v: &[f64]| -> Vec<f64> { (0..n).filter(|&i| mask[i]).map(|i| v[i]).collect() };
    let arcs: Vec<(u32, u32)> = m
        .arcs
        .iter()
        .filter(|a| mask[a.0 as usize])
        .map(|&(i, j)| (id[i as usize], id[j as usize]))
        .collect();
    probe::emit(
        "ultimate_pit",
        &[
            ("seconds", seconds),
            ("blocks", n as f64),
            ("blocks_inside", f64::from(inside)),
            ("arcs", m.arcs.len() as f64),
            ("arcs_inside", arcs.len() as f64),
        ],
    );
    Ok(PitModel {
        count: m.count,
        blocks: BlockInput {
            coords: (0..n)
                .filter(|&i| mask[i])
                .map(|i| m.blocks.coords[i])
                .collect(),
            tonnes: keep(&m.blocks.tonnes),
            attributes: m
                .blocks
                .attributes
                .iter()
                .map(|(name, v)| (name.clone(), keep(v)))
                .collect(),
        },
        arcs,
        horizon: m.horizon.clone(),
        dests: m.dests.clone(),
        caps: m.caps.clone(),
    })
}

fn stage(name: &'static str, a: &Args, summary: String) -> Workload {
    Workload {
        name,
        dataset: format!(
            "{} = {}, {} periods",
            a.workload,
            join(&a.dims, " x "),
            a.periods
        ),
        summary,
        run: Box::new(|| 0),
    }
}

/// One cold pseudoflow on the time-expanded graph with the objective as weights (the first
/// pricing of a Lagrangian method with zero multipliers).
fn pricing(a: &Args, m: &PitModel) -> Result<Workload> {
    let p = pit_problem(m)?;
    let tt = p.t();
    let te = TimeExpandedGraph::build(&p)?;
    let w: Vec<f64> = te
        .gid
        .iter()
        .map(|&g| p.cumulative_coefficient(g as usize / tt, g as usize % tt))
        .collect();
    probe::phase("pseudoflow_init");
    let clock = Instant::now();
    let mut ws = PseudoflowWorkspace::new(&te.graph, &w)?;
    let init_s = clock.elapsed().as_secs_f64();
    probe::phase("pseudoflow_run");
    let record = run_workspace(&te.graph, &mut ws, SelectionRule::LowestLabel, false)?;
    probe::phase("closure_mask");
    let clock = Instant::now();
    let mask = ws.closure_mask(&te.graph);
    let weight = ws.closure_weight(&mask);
    let inside = mask.iter().filter(|&&k| k).count();
    probe::emit(
        "cold_pricing",
        &[
            ("pseudoflow_init_s", init_s),
            ("pseudoflow_run_s", record.solve_time_s),
            ("pseudoflow_mergers", record.mergers as f64),
            ("closure_mask_s", clock.elapsed().as_secs_f64()),
            ("closure_nodes", inside as f64),
            ("estimate_bytes", estimate_bytes(&p) as f64),
        ],
    );
    Ok(stage(
        "pricing",
        a,
        format!("closure of {inside} nodes, weight {weight:.6e}"),
    ))
}

/// TopoSort rounding and the local search on the 0-1 fractions of a greedy schedule that
/// fills each period bench by bench from the top until a limit would break. No LP runs.
fn rounding(a: &Args, m: &PitModel) -> Result<Workload> {
    let p = pit_problem(m)?;
    let (n, tt) = (p.n(), p.t());
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| (p.bench[i], i));
    let mut period = vec![UNMINED; n];
    let mut used = vec![0.0; p.rows.len()];
    let mut t = 0;
    for &i in &order {
        while t < tt
            && p.rows
                .iter()
                .zip(&used)
                .any(|(row, u)| u + row.q[i] > row.upper[t])
        {
            t += 1;
            used.fill(0.0);
        }
        if t == tt {
            break;
        }
        period[i] = t as i32;
        for (row, u) in p.rows.iter().zip(&mut used) {
            *u += row.q[i];
        }
    }
    if !p.precedence_feasible(&period) {
        return fail("the greedy schedule breaks precedence".into());
    }
    let mut y = vec![0.0; n * tt];
    for i in 0..n {
        if period[i] >= 0 {
            y[i * tt + period[i] as usize..(i + 1) * tt].fill(1.0);
        }
    }
    let greedy_npv = p.npv(&period);
    probe::phase("toposort_rounding");
    let clock = Instant::now();
    let tbar = expected_extraction_time(&y, tt);
    let alphas: Vec<f64> = (1..10).map(|k| f64::from(k) / 10.0).collect();
    let (mut period, _) = toposort_round(&p, &y, &tbar, &alphas);
    let mut usage = p.usage(&period);
    let round_s = clock.elapsed().as_secs_f64();
    let rounded = (p.npv(&period), p.violation(&usage));
    probe::phase("local_search");
    let clock = Instant::now();
    local_search(&p, &mut period, &mut usage, &y, &tbar, 42);
    probe::emit(
        "rounding",
        &[
            ("toposort_rounding_s", round_s),
            ("local_search_s", clock.elapsed().as_secs_f64()),
            ("npv_greedy", greedy_npv),
            ("npv_rounded", rounded.0),
            ("violation_rounded", rounded.1),
            ("npv_after_moves", p.npv(&period)),
            ("violation_after_moves", p.violation(&usage)),
        ],
    );
    if p.violation(&p.usage(&period)) > 0.0 {
        return fail("the schedule after the local search breaks a capacity".into());
    }
    if !p.precedence_feasible(&period) {
        return fail("the schedule after the local search breaks precedence".into());
    }
    let mined = period.iter().filter(|&&q| q >= 0).count();
    Ok(stage(
        "rounding",
        a,
        format!("{mined} of {n} blocks mined, NPV {:.6e}", p.npv(&period)),
    ))
}

/// One basis factorization of `m` rows inside a simplex solve that is optimal at its first
/// basis: the identity (a cold start), or a row- and column-permuted bidiagonal matrix (a
/// warm start, which also computes the exact steepest-edge weights).
fn lu(a: &Args, bidiagonal: bool) -> Result<Workload> {
    let m = a.dims[0];
    let mut lp = LpModel::new(Sense::Minimize);
    let bound = if bidiagonal { 0.0 } else { 1.0 };
    for _ in 0..m {
        lp.add_row(-bound, bound, &[])?;
    }
    let clock = Instant::now();
    let sol = if bidiagonal {
        let mut rng = Xoshiro256PlusPlus::seed(4242);
        let mut shuffled = || {
            let mut v: Vec<usize> = (0..m).collect();
            for i in (1..m).rev() {
                v.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
            }
            v
        };
        let (rows, chain) = (shuffled(), shuffled());
        for &k in &chain {
            let mut entries = vec![(rows[k], 1.0)];
            if k + 1 < m {
                entries.push((rows[k + 1], -0.5));
            }
            lp.add_col_with(0.0, -1.0, 1.0, &entries)?;
        }
        let mut status = vec![VarStatus::Basic; m];
        status.resize(2 * m, VarStatus::AtLower);
        SimplexSolver::default().solve_warm(&lp, &Basis { status })?
    } else {
        let entries: Vec<(usize, f64)> = (0..m).map(|i| (i, 1.0)).collect();
        lp.add_col_with(0.0, 0.0, 0.0, &entries)?;
        SimplexSolver::default().solve(&lp)?
    };
    if sol.status != LpStatus::Optimal || sol.iterations != 0 {
        return fail(format!(
            "the LP ended {} after {} pivots",
            sol.status.as_str(),
            sol.iterations
        ));
    }
    let seconds = |c| probe::solver::get(c) as f64 * 1e-9;
    probe::emit(
        "lu",
        &[
            ("rows", m as f64),
            ("solve_s", clock.elapsed().as_secs_f64()),
            ("factor_s", seconds(Counter::LpFactorNs)),
            ("exact_weights_s", seconds(Counter::LpWeightsNs)),
            (
                "factorizations",
                probe::solver::get(Counter::LpRefactorizations) as f64,
            ),
        ],
    );
    Ok(stage(
        if bidiagonal {
            "lu_bidiagonal"
        } else {
            "lu_identity"
        },
        a,
        format!("{m} rows, optimal with no pivot"),
    ))
}

fn build(a: &Args) -> Result<Workload> {
    let d = &a.dims;
    let pit = || -> Result<PitModel> {
        let m = pit_model(d[0], d[1], d[2], a.periods)?;
        if a.ultimate_pit {
            ultimate_pit(&m)
        } else {
            Ok(m)
        }
    };
    match a.workload.as_str() {
        "bz" => openpit_bz_lp(&pit()?),
        "dbs" => openpit_dbs(pit()?),
        "stochastic" => stochastic(pit()?, a.realizations),
        "stockpile" => stockpile_blending(pit()?),
        "pricing" => pricing(a, &pit()?),
        "rounding" => rounding(a, &pit()?),
        "ug_activities" => underground_activities(d[0], d[1], d[2], a.periods),
        "ug_strategic" => underground_strategic(d[0], d[1], a.periods),
        "lu_identity" => lu(a, false),
        "lu_bidiagonal" => lu(a, true),
        _ => shortterm(d[0], d[1], a.periods),
    }
}

fn powershell(command: &str) -> Option<String> {
    let out = Command::new("powershell")
        .args(["-NoProfile", "-Command", command])
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// CPU load right now, as `benches/scale.rs` reads it: `Win32_Processor.LoadPercentage` on
/// Windows, the 1-minute load average on Linux.
fn load() -> Option<f64> {
    if let Ok(text) = std::fs::read_to_string("/proc/loadavg") {
        return text.split_whitespace().next()?.parse().ok();
    }
    powershell(
        "(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average",
    )?
    .replace(',', ".")
    .parse()
    .ok()
}

/// Peak resident memory in bytes and CPU seconds of this process, where the system tells.
fn process_use() -> (Option<f64>, Option<f64>) {
    if let Ok(text) = std::fs::read_to_string("/proc/self/status") {
        let peak = text
            .lines()
            .find_map(|l| l.strip_prefix("VmHWM:"))
            .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<f64>().ok());
        return (peak.map(|kb| kb * 1024.0), None);
    }
    let text = powershell(&format!(
        "$p = Get-Process -Id {}; \"$($p.PeakWorkingSet64) $([long]$p.TotalProcessorTime.TotalMilliseconds)\"",
        std::process::id()
    ));
    let mut parts = text.iter().flat_map(|t| t.split_whitespace());
    let mut next = || parts.next().and_then(|v| v.parse::<f64>().ok());
    (next(), next().map(|ms| ms / 1e3))
}

fn num(v: f64) -> String {
    if v.is_finite() {
        format!("{v}")
    } else {
        "null".into()
    }
}

fn opt(v: Option<f64>) -> String {
    v.map_or("null".into(), num)
}

fn text(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn object(fields: &[(&str, String)]) -> String {
    let parts: Vec<String> = fields
        .iter()
        .map(|(k, v)| format!("{}:{v}", text(k)))
        .collect();
    format!("{{{}}}", parts.join(","))
}

/// Top-level solves listed one by one; the totals cover every solve.
const SOLVES_LISTED: usize = 300;

struct Run {
    args: Args,
    clock: Instant,
    load_before: Option<f64>,
    load_during: Mutex<Vec<f64>>,
    printed: Mutex<bool>,
}

impl Run {
    /// Prints the JSON line unless it is already out. Returns whether it printed.
    fn print(&self, status: &str, phase: &str, error: &str, w: Option<&Workload>) -> bool {
        let Ok(mut printed) = self.printed.lock() else {
            return false;
        };
        if *printed {
            return false;
        }
        *printed = true;
        let seconds = self.clock.elapsed().as_secs_f64();
        let a = &self.args;
        let mut events: Vec<(&str, Vec<String>)> = Vec::new();
        for e in probe::events() {
            let fields: Vec<(&str, String)> = e.fields.iter().map(|&(k, v)| (k, num(v))).collect();
            match events.iter_mut().find(|g| g.0 == e.name) {
                Some(group) => group.1.push(object(&fields)),
                None => events.push((e.name, vec![object(&fields)])),
            }
        }
        let events: Vec<(&str, String)> = events
            .into_iter()
            .map(|(name, list)| (name, format!("[{}]", list.join(","))))
            .collect();
        let solves = probe::solver::log();
        let mut totals = Vec::new();
        for kind in ["lp", "mip"] {
            let of: Vec<_> = solves.iter().filter(|s| s.kind == kind).collect();
            let max = |f: fn(&probe::solver::SolveLog) -> usize| {
                of.iter().map(|s| f(s)).max().unwrap_or(0).to_string()
            };
            totals.push((
                kind,
                object(&[
                    ("solves", of.len().to_string()),
                    (
                        "seconds",
                        num(of.iter().map(|s| s.seconds).sum::<f64>() + 0.0),
                    ),
                    (
                        "iterations",
                        of.iter().map(|s| s.iterations).sum::<u64>().to_string(),
                    ),
                    (
                        "refactorizations",
                        of.iter()
                            .map(|s| s.refactorizations)
                            .sum::<u64>()
                            .to_string(),
                    ),
                    ("nodes", of.iter().map(|s| s.nodes).sum::<u64>().to_string()),
                    ("max_rows", max(|s| s.rows)),
                    ("max_cols", max(|s| s.cols)),
                    ("max_nonzeros", max(|s| s.nonzeros)),
                ]),
            ));
        }
        let listed: Vec<String> = solves
            .iter()
            .take(SOLVES_LISTED)
            .map(|s| {
                object(&[
                    ("kind", text(s.kind)),
                    ("rows", s.rows.to_string()),
                    ("cols", s.cols.to_string()),
                    ("nonzeros", s.nonzeros.to_string()),
                    ("integers", s.integers.to_string()),
                    ("presolved_rows", s.presolved_rows.to_string()),
                    ("presolved_cols", s.presolved_cols.to_string()),
                    ("incumbents", s.incumbents.to_string()),
                    ("last_incumbent_node", s.last_incumbent_node.to_string()),
                    ("warm_start", s.warm_start.to_string()),
                    ("iterations", s.iterations.to_string()),
                    ("refactorizations", s.refactorizations.to_string()),
                    ("nodes", s.nodes.to_string()),
                    ("seconds", num(s.seconds)),
                    ("status", text(s.status)),
                ])
            })
            .collect();
        let counters: Vec<(&str, String)> = probe::solver::snapshot()
            .iter()
            .map(|&(k, v)| (k, v.to_string()))
            .collect();
        let during: Vec<String> = self
            .load_during
            .lock()
            .map(|l| l.iter().map(|&v| num(v)).collect())
            .unwrap_or_default();
        let (peak, cpu) = process_use();
        let line = object(&[
            ("workload", text(&a.workload)),
            ("size", text(&a.size)),
            ("dims", format!("[{}]", join(&a.dims, ","))),
            ("periods", a.periods.to_string()),
            ("realizations", a.realizations.to_string()),
            ("ultimate_pit", a.ultimate_pit.to_string()),
            ("status", text(status)),
            ("phase", text(phase)),
            ("error", text(error)),
            ("seconds", num(seconds)),
            ("cap_seconds", a.cap_seconds.to_string()),
            ("dataset", text(w.map_or("", |w| &w.dataset))),
            ("summary", text(w.map_or("", |w| &w.summary))),
            (
                "machine",
                object(&[
                    ("os", text(std::env::consts::OS)),
                    (
                        "hardware_threads",
                        std::thread::available_parallelism()
                            .map_or(0, |n| n.get())
                            .to_string(),
                    ),
                    (
                        "cpu",
                        text(&std::env::var("PROCESSOR_IDENTIFIER").unwrap_or_default()),
                    ),
                    (
                        "rayon_num_threads",
                        text(&std::env::var("RAYON_NUM_THREADS").unwrap_or("unset".into())),
                    ),
                ]),
            ),
            (
                "cpu_load_percent",
                object(&[
                    ("before", opt(self.load_before)),
                    ("during", format!("[{}]", during.join(","))),
                    ("after", opt(load())),
                ]),
            ),
            (
                "process",
                object(&[
                    ("peak_working_set_bytes", opt(peak)),
                    ("cpu_seconds", opt(cpu)),
                ]),
            ),
            ("solver", object(&counters)),
            ("events", object(&events)),
            ("solve_totals", object(&totals)),
            ("solves_listed", listed.len().to_string()),
            ("solves", format!("[{}]", listed.join(","))),
        ]);
        println!("{line}");
        true
    }
}

fn main() {
    let args = match parse() {
        Ok(a) => a,
        Err(message) => {
            eprintln!("{message}\n{}", usage());
            std::process::exit(64);
        }
    };
    probe::enable();
    let run = Run {
        load_before: load(),
        clock: Instant::now(),
        args,
        load_during: Mutex::new(Vec::new()),
        printed: Mutex::new(false),
    };
    let code = std::thread::scope(|scope| {
        scope.spawn(|| {
            let mut next_sample = 60;
            loop {
                std::thread::sleep(Duration::from_secs(1));
                let elapsed = run.clock.elapsed().as_secs();
                if elapsed >= run.args.cap_seconds {
                    if run.print("did_not_finish", probe::current_phase(), "", None) {
                        std::process::exit(2);
                    }
                    return;
                }
                if run.printed.lock().is_ok_and(|p| *p) {
                    return;
                }
                if elapsed >= next_sample {
                    next_sample += 60;
                    if let (Some(v), Ok(mut samples)) = (load(), run.load_during.lock()) {
                        samples.push(v);
                    }
                }
            }
        });
        probe::phase("build");
        let outcome = catch_unwind(AssertUnwindSafe(|| build(&run.args)));
        let phase = probe::current_phase();
        match outcome {
            Ok(Ok(w)) => {
                run.print("ok", "", "", Some(&w));
                0
            }
            Ok(Err(e)) => {
                run.print("error", phase, &e.to_string(), None);
                1
            }
            Err(_) => {
                run.print("error", phase, "the workload panicked", None);
                1
            }
        }
    });
    std::process::exit(code);
}
