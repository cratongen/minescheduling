//! Host telemetry shared by the scale benchmark, the scale probe, and the reblock runner.

use std::process::Command;

pub fn powershell(command: &str) -> Option<String> {
    let out = Command::new("powershell")
        .args(["-NoProfile", "-Command", command])
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

pub fn hardware_threads() -> usize {
    std::thread::available_parallelism().map_or(0, |n| n.get())
}

/// CPU load right now: 1-minute load average on Linux, `Win32_Processor.LoadPercentage` on Windows.
pub fn cpu_load() -> Option<f64> {
    if let Ok(text) = std::fs::read_to_string("/proc/loadavg") {
        return text.split_whitespace().next()?.parse().ok();
    }
    if cfg!(windows) {
        return powershell(
            "(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average",
        )?
        .replace(',', ".")
        .parse()
        .ok();
    }
    None
}

/// Human-readable CPU load string for benchmark logs.
pub fn load_label() -> String {
    match cpu_load() {
        Some(v) if cfg!(windows) => format!("CPU load {v} %"),
        Some(v) => format!("load average {v}"),
        None => "load not available".into(),
    }
}

fn proc_status_kb(text: &str, key: &str) -> Option<f64> {
    text.lines()
        .find_map(|l| l.strip_prefix(key))?
        .trim()
        .trim_end_matches("kB")
        .trim()
        .parse()
        .ok()
}

/// Current and peak working set of this process in GB.
pub fn process_memory_gb() -> Option<(f64, f64)> {
    if let Ok(text) = std::fs::read_to_string("/proc/self/status") {
        return Some((
            proc_status_kb(&text, "VmRSS:")? / 1e6,
            proc_status_kb(&text, "VmHWM:")? / 1e6,
        ));
    }
    let text = powershell(&format!(
        "$p = Get-Process -Id {}; \"$($p.WorkingSet64) $($p.PeakWorkingSet64)\"",
        std::process::id()
    ))?;
    let mut parts = text.split_whitespace().map(|v| v.parse::<f64>().ok());
    Some((parts.next()?? / 1e9, parts.next()?? / 1e9))
}

/// Peak resident memory in bytes and CPU seconds of this process, where the system tells.
pub fn process_use() -> (Option<f64>, Option<f64>) {
    if let Ok(text) = std::fs::read_to_string("/proc/self/status") {
        return (proc_status_kb(&text, "VmHWM:").map(|kb| kb * 1024.0), None);
    }
    let text = powershell(&format!(
        "$p = Get-Process -Id {}; \"$($p.PeakWorkingSet64) $([long]$p.TotalProcessorTime.TotalMilliseconds)\"",
        std::process::id()
    ));
    let mut parts = text.iter().flat_map(|t| t.split_whitespace());
    let mut next = || parts.next().and_then(|v| v.parse::<f64>().ok());
    (next(), next().map(|ms| ms / 1e3))
}
