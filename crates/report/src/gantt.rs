//! Gantt rows of activity, stope, or unit schedules.

use minescheduling_core::Result;
use minescheduling_core::error::{check_len, invalid};
use serde::{Deserialize, Serialize};

/// One bar: the activity occupies periods `start..=finish`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GanttRow {
    pub id: i64,
    pub kind: String,
    pub level: i64,
    pub start: i64,
    pub finish: i64,
}

/// Sorted indices of the scheduled activities (`start >= 0`), ordered by level, start, kind, and id.
///
/// # Errors
///
/// `InvalidInput` when the arrays differ in length or a scheduled activity finishes before
/// it starts.
pub fn gantt_order(
    id: &[i64],
    kind: &[String],
    level: &[i64],
    start: &[i64],
    finish: &[i64],
) -> Result<Vec<usize>> {
    let n = id.len();
    for (what, len) in [
        ("kind", kind.len()),
        ("level", level.len()),
        ("start", start.len()),
        ("finish", finish.len()),
    ] {
        check_len(len, n, what)?;
    }
    let mut indices = Vec::with_capacity(n);
    for i in 0..n {
        if start[i] >= 0 {
            if finish[i] < start[i] {
                return Err(invalid(format!(
                    "activity {} finishes in period {} before it starts in {}",
                    id[i], finish[i], start[i]
                )));
            }
            indices.push(i);
        }
    }
    indices.sort_by(|&a, &b| {
        (level[a], start[a], kind[a].as_str(), id[a]).cmp(&(
            level[b],
            start[b],
            kind[b].as_str(),
            id[b],
        ))
    });
    Ok(indices)
}

/// Bars of the scheduled activities (`start >= 0`), sorted by level, start, kind, and id.
///
/// # Errors
///
/// `InvalidInput` when the arrays differ in length or a scheduled activity finishes before
/// it starts.
pub fn gantt_rows(
    id: &[i64],
    kind: &[String],
    level: &[i64],
    start: &[i64],
    finish: &[i64],
) -> Result<Vec<GanttRow>> {
    let order = gantt_order(id, kind, level, start, finish)?;
    let mut rows = Vec::with_capacity(order.len());
    for i in order {
        rows.push(GanttRow {
            id: id[i],
            kind: kind[i].clone(),
            level: level[i],
            start: start[i],
            finish: finish[i],
        });
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drops_unscheduled_and_sorts() {
        let kind: Vec<String> = ["a", "b", "c"].iter().map(|s| s.to_string()).collect();
        let rows = gantt_rows(&[7, 8, 9], &kind, &[1, 0, 0], &[0, 2, -1], &[1, 3, -1]).unwrap();
        assert_eq!(rows.iter().map(|r| r.id).collect::<Vec<_>>(), vec![8, 7]);
        assert!(gantt_rows(&[1], &kind[..1], &[0], &[2], &[1]).is_err());
    }
}
