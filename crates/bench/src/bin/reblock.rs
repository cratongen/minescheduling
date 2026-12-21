//! One run of the reblock chain on a synthetic model of 2 m SMUs
//! (`mise run bench:reblock [nx ny nz [scenarios [periods]]]`): ultimate pit on the SMUs,
//! units of 5 x 5 x 5 SMUs, a deterministic schedule, and a stochastic schedule on
//! realizations that cover the SMUs around the ore. It prints the time of each step, the
//! working set and the peak working set after it, and the CPU load before the run. Every step
//! is checked (see `minescheduling_bench::reblock`).

use std::time::Instant;

use minescheduling_bench::reblock::{ReblockCase, reblock_chain};
use minescheduling_bench::sys;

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
    println!(
        "{} hardware threads, CPU load before the run: {} %",
        sys::hardware_threads(),
        sys::cpu_load().map_or_else(|| "not read".into(), |v| v.to_string())
    );
    let start = Instant::now();
    let mut clock = Instant::now();
    let run = reblock_chain(&case, &mut |name, detail| {
        let seconds = clock.elapsed().as_secs_f64();
        let memory = match sys::process_memory_gb() {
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
