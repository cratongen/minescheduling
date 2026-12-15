//! Scale benchmarks for the performance table in `README.md` (`mise run bench`).
//!
//! Every workload is built and checked once, then timed by criterion in flat sampling
//! mode, 10 samples per round. Rounds interleave the workloads (round 1 runs all of them,
//! then round 2, and so on), and the closing table gives the median of the per-round
//! medians with the range. `MS_BENCH_ROUNDS` sets the round count (default 3). A plain
//! argument (`mise run bench stochastic`) keeps only the workloads whose name contains it;
//! arguments starting with `-` go to criterion. Machine load is sampled before every round
//! and after the last one.

use std::cell::RefCell;
use std::hint::black_box;
use std::time::{Duration, Instant};

use criterion::{Criterion, SamplingMode};
use minescheduling_bench::{
    Workload, openpit_bz_lp, openpit_dbs, pit_model, shortterm, stochastic, stockpile_blending,
    underground_activities, underground_strategic,
};
use minescheduling_core::Result;

const SAMPLES: usize = 10;

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    let m = v.len() / 2;
    if v.len() % 2 == 1 {
        v[m]
    } else {
        0.5 * (v[m - 1] + v[m])
    }
}

fn secs(s: f64) -> String {
    if s < 1.0 {
        format!("{:.1} ms", s * 1e3)
    } else {
        format!("{s:.2} s")
    }
}

/// CPU load right now: the 1-minute load average on Linux, `Win32_Processor.LoadPercentage`
/// on Windows.
fn load() -> String {
    if let Ok(text) = std::fs::read_to_string("/proc/loadavg") {
        return format!(
            "load average {}",
            text.split_whitespace().next().unwrap_or("?")
        );
    }
    if cfg!(windows) {
        let out = std::process::Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average",
            ])
            .output();
        if let Ok(out) = out
            && out.status.success()
        {
            return format!("CPU load {} %", String::from_utf8_lossy(&out.stdout).trim());
        }
    }
    "load not available".into()
}

fn main() {
    let rounds: usize = std::env::var("MS_BENCH_ROUNDS")
        .ok()
        .map(|v| {
            v.parse()
                .expect("MS_BENCH_ROUNDS must be a positive integer")
        })
        .unwrap_or(3);
    assert!(rounds > 0, "MS_BENCH_ROUNDS must be a positive integer");
    let filters: Vec<String> = std::env::args()
        .skip(1)
        .filter(|a| !a.starts_with('-'))
        .collect();

    println!(
        "machine: {} {}, {} hardware threads, CPU {}, RAYON_NUM_THREADS {}",
        std::env::consts::OS,
        std::env::consts::ARCH,
        std::thread::available_parallelism().map_or(0, |n| n.get()),
        std::env::var("PROCESSOR_IDENTIFIER").unwrap_or_else(|_| "unknown".into()),
        std::env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "unset".into()),
    );

    let builders: Vec<(&str, Box<dyn Fn() -> Result<Workload>>)> = vec![
        (
            "openpit_bz_lp",
            Box::new(|| openpit_bz_lp(&pit_model(30, 30, 15, 15)?)),
        ),
        (
            "openpit_dbs_window_repair",
            Box::new(|| openpit_dbs(pit_model(6, 6, 5, 10)?)),
        ),
        (
            "underground_activities",
            Box::new(|| underground_activities(5, 10, 2, 12)),
        ),
        (
            "underground_strategic",
            Box::new(|| underground_strategic(2, 10, 24)),
        ),
        (
            "stockpile_blending",
            Box::new(|| stockpile_blending(pit_model(20, 20, 10, 10)?)),
        ),
        (
            "stochastic",
            Box::new(|| stochastic(pit_model(40, 40, 10, 10)?, 50)),
        ),
        ("shortterm", Box::new(|| shortterm(4, 500, 12))),
    ];
    let mut workloads = Vec::new();
    for (name, make) in builders {
        if !filters.is_empty() && !filters.iter().any(|f| name.contains(f.as_str())) {
            continue;
        }
        let t = Instant::now();
        let w = make().unwrap_or_else(|e| panic!("{name}: {e}"));
        println!(
            "built and checked {name} in {}: {}; {}",
            secs(t.elapsed().as_secs_f64()),
            w.dataset,
            w.summary
        );
        workloads.push(w);
    }
    assert!(!workloads.is_empty(), "no workload matches {filters:?}");

    let mut c = Criterion::default()
        .sample_size(SAMPLES)
        .warm_up_time(Duration::from_millis(1))
        .measurement_time(Duration::from_secs(1))
        .configure_from_args();
    let mut medians = vec![Vec::new(); workloads.len()];
    for round in 0..rounds {
        println!("round {} of {rounds}, {}", round + 1, load());
        let mut group = c.benchmark_group("scale");
        group.sampling_mode(SamplingMode::Flat);
        for (k, w) in workloads.iter().enumerate() {
            // Seconds per iteration of every criterion sample, warm-up included; in flat
            // mode the last SAMPLES entries are the measured samples.
            let per_iter = RefCell::new(Vec::new());
            group.bench_function(w.name, |b| {
                b.iter_custom(|iters| {
                    let t = Instant::now();
                    for _ in 0..iters {
                        black_box((w.run)());
                    }
                    let e = t.elapsed();
                    per_iter.borrow_mut().push(e.as_secs_f64() / iters as f64);
                    e
                })
            });
            let v = per_iter.into_inner();
            if v.len() >= SAMPLES {
                medians[k].push(median(&mut v[v.len() - SAMPLES..].to_vec()));
            }
        }
        group.finish();
    }
    println!("after round {rounds}, {}", load());

    println!("\n| Workload | Dataset | Median of round medians | Range | Rounds |");
    println!("| --- | --- | --- | --- | --- |");
    for (w, m) in workloads.iter().zip(&mut medians) {
        if m.is_empty() {
            continue;
        }
        let (lo, hi) = (
            m.iter().copied().fold(f64::INFINITY, f64::min),
            m.iter().copied().fold(0.0, f64::max),
        );
        println!(
            "| {} | {} | {} | {} to {} | {} |",
            w.name,
            w.dataset,
            secs(median(m)),
            secs(lo),
            secs(hi),
            m.len()
        );
    }
}
