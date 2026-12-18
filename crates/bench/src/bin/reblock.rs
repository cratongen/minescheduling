//! One run of the reblock chain on a synthetic model of 2 m SMUs
//! (`mise run bench:reblock [nx ny nz [scenarios [periods]]]`): ultimate pit on the SMUs,
//! units of 5 x 5 x 5 SMUs, a deterministic schedule, and a stochastic schedule on
//! realizations that cover the SMUs around the ore. It prints the time of each step, the
//! working set and the peak working set after it, and the CPU load before the run. Every step
//! is checked (see `minescheduling_bench::reblock`).

use std::time::Instant;

use minescheduling_bench::reblock::{ReblockCase, reblock_chain};

fn powershell(command: &str) -> Option<String> {
    let out = std::process::Command::new("powershell")
        .args(["-NoProfile", "-Command", command])
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Working set and peak working set of this process in GB.
fn memory() -> Option<(f64, f64)> {
    if let Ok(text) = std::fs::read_to_string("/proc/self/status") {
        let kb = |key: &str| -> Option<f64> {
            let line = text.lines().find_map(|l| l.strip_prefix(key))?;
            line.trim()
                .trim_end_matches("kB")
                .trim()
                .parse::<f64>()
                .ok()
        };
        return Some((kb("VmRSS:")? / 1e6, kb("VmHWM:")? / 1e6));
    }
    let text = powershell(&format!(
        "$p = Get-Process -Id {}; \"$($p.WorkingSet64) $($p.PeakWorkingSet64)\"",
        std::process::id()
    ))?;
    let mut parts = text.split_whitespace().map(|v| v.parse::<f64>().ok());
    Some((parts.next()?? / 1e9, parts.next()?? / 1e9))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<u32> = std::env::args()
        .skip(1)
        .map(|a| a.parse())
        .collect::<Result<_, _>>()?;
    let (count, scenarios, periods) = match args[..] {
        [] => ([800, 500, 65], 20, 10),
        [nx, ny, nz] => ([nx, ny, nz], 20, 10),
        [nx, ny, nz, s] => ([nx, ny, nz], s, 10),
        [nx, ny, nz, s, t] => ([nx, ny, nz], s, t),
        _ => {
            return Err(
                "pass nx ny nz [scenarios [periods]], or nothing for 800 500 65 20 10".into(),
            );
        }
    };
    let case = ReblockCase {
        count,
        factor: [5, 5, 5],
        periods: periods as usize,
        scenarios: scenarios as usize,
    };
    let load = powershell(
        "(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average",
    );
    println!(
        "{} hardware threads, CPU load before the run: {} %",
        std::thread::available_parallelism().map_or(0, |n| n.get()),
        load.unwrap_or("not read".into())
    );
    let start = Instant::now();
    let mut clock = Instant::now();
    let run = reblock_chain(&case, &mut |name, detail| {
        let seconds = clock.elapsed().as_secs_f64();
        let memory = match memory() {
            Some((now, peak)) => format!("working set {now:.2} GB, peak {peak:.2} GB"),
            None => "memory not read".into(),
        };
        println!("{name} in {seconds:.1} s: {detail}; {memory}");
        clock = Instant::now();
    })?;
    println!(
        "total {:.1} s; {} pit SMUs into {} units ({} cut), {} unit arcs, {} SMUs with realizations",
        start.elapsed().as_secs_f64(),
        run.pit_smus,
        run.units,
        run.cut_units,
        run.unit_arcs,
        run.realized_smus
    );
    Ok(())
}
