//! Activities and the finish-to-start network built from rules P1 to P6.

use mineplanning_core::MineplanningError;
use mineplanning_solver::PrecedenceGraph;
use minescheduling_core::error::{check_all_finite, check_all_nonneg, check_len, invalid};
use minescheduling_core::{Result, topo_order};
use serde::{Deserialize, Serialize};

use crate::colouring::{resolve_primary, sequence_stope_arcs};
use crate::order::kahn_order;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActivityKind {
    Decline = 0,
    LevelAccess = 1,
    OreDrive = 2,
    StopeProduction = 3,
    Backfill = 4,
}

impl ActivityKind {
    pub fn code(self) -> u8 {
        self as u8
    }

    /// The name rate-table filters use: `decline`, `access`, `drive`, `stope`, `backfill`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Decline => "decline",
            Self::LevelAccess => "access",
            Self::OreDrive => "drive",
            Self::StopeProduction => "stope",
            Self::Backfill => "backfill",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "decline" => Some(Self::Decline),
            "access" | "level_access" => Some(Self::LevelAccess),
            "drive" | "ore_drive" => Some(Self::OreDrive),
            "stope" | "stope_production" => Some(Self::StopeProduction),
            "backfill" | "fill" => Some(Self::Backfill),
            _ => None,
        }
    }

    /// Development kind of a segment code: 0 decline, 1 level access, 2 ore drive.
    pub fn from_dev_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Decline),
            1 => Some(Self::LevelAccess),
            2 => Some(Self::OreDrive),
            _ => None,
        }
    }

    pub fn is_development(self) -> bool {
        (self as u8) < 3
    }
}

/// One activity. `quantity` is metres for development, tonnes for stope production, and
/// cubic metres for backfill. `net_value` accrues in proportion to progress.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActivityNode {
    pub id: u32,
    pub external_id: u32,
    pub kind: ActivityKind,
    pub level: i32,
    pub quantity: f64,
    pub net_value: f64,
    pub primary: Option<bool>,
}

/// Finish-to-start arc: `succ` may start only in a period after `pred` finishes plus
/// `lag_periods` whole periods.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActivityArc {
    pub pred: u32,
    pub succ: u32,
    pub lag_periods: u16,
    pub rule: [u8; 2],
}

/// Direction of P6. `Overhand` mines a level after the level below is filled and cured;
/// `Underhand` mines it after the level above.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LevelProgression {
    Overhand,
    Underhand,
}

impl LevelProgression {
    pub fn parse(text: &str) -> Result<Self> {
        match text {
            "overhand" => Ok(Self::Overhand),
            "underhand" => Ok(Self::Underhand),
            other => Err(invalid(format!(
                "level_progression must be 'overhand' or 'underhand'; got {other:?}"
            ))),
        }
    }

    /// The direction of each of `pairs` vertical pairs from one mine-wide entry or one entry
    /// per pair.
    pub fn per_pair(list: &[Self], pairs: usize) -> Result<Vec<Self>> {
        match list.len() {
            1 => Ok(vec![list[0]; pairs]),
            k if k == pairs => Ok(list.to_vec()),
            k => Err(invalid(format!(
                "level_progression has {k} entries; give one for the whole mine or one per vertical_stope_arcs row ({pairs})"
            ))),
        }
    }
}

/// Development segments. `arcs` rows are `(succ, pred)` segment indices.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DevelopmentInput {
    pub segment_id: Vec<u32>,
    pub kind: Vec<u8>,
    pub level: Vec<i32>,
    pub length_m: Vec<f64>,
    pub cost_per_m: Vec<f64>,
    pub arcs: Vec<(u32, u32)>,
}

/// Stopes. `backfill_cost` is the total cost of filling a stope; `net_value` is the value
/// of mining it, net of mining cost.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StopeInput {
    pub stope_id: Vec<u32>,
    pub level: Vec<i32>,
    pub tonnes: Vec<f64>,
    pub net_value: Vec<f64>,
    pub backfill_m3: Vec<f64>,
    pub backfill_cost: Vec<f64>,
    pub cure_lag_periods: Vec<u16>,
}

/// Links between development and stopes. `dev_to_stope` rows are `(stope, segment)`;
/// `shared_faces` and `vertical` rows are unordered stope pairs. `progression` holds one
/// direction for the whole mine or one per row of `vertical`, so overhand and underhand
/// mining blocks can share a schedule.
#[derive(Clone, Debug, PartialEq)]
pub struct SequenceInput {
    pub dev_to_stope: Vec<(u32, u32)>,
    pub shared_faces: Vec<(u32, u32)>,
    pub vertical: Vec<(u32, u32)>,
    pub primary: Option<Vec<bool>>,
    pub progression: Vec<LevelProgression>,
}

/// Activities `0..D` are development segments, `D + m` the production of stope `m`, and
/// `D + M + m` its backfill.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActivityNetwork {
    pub nodes: Vec<ActivityNode>,
    pub arcs: Vec<ActivityArc>,
    pub num_dev: usize,
    pub num_stopes: usize,
}

impl ActivityNetwork {
    pub fn build(dev: &DevelopmentInput, stopes: &StopeInput, seq: &SequenceInput) -> Result<Self> {
        let (d, m) = (dev.segment_id.len(), stopes.stope_id.len());
        for (what, len, want) in [
            ("dev_kind", dev.kind.len(), d),
            ("dev_level", dev.level.len(), d),
            ("dev_length_m", dev.length_m.len(), d),
            ("dev_cost_per_m", dev.cost_per_m.len(), d),
            ("stope_level", stopes.level.len(), m),
            ("stope_tonnes", stopes.tonnes.len(), m),
            ("stope_net_value", stopes.net_value.len(), m),
            ("stope_backfill_m3", stopes.backfill_m3.len(), m),
            ("stope_backfill_cost", stopes.backfill_cost.len(), m),
            ("stope cure lags", stopes.cure_lag_periods.len(), m),
        ] {
            check_len(len, want, what)?;
        }
        check_all_nonneg(&dev.length_m, "dev_length_m")?;
        check_all_finite(&dev.cost_per_m, "dev_cost_per_m")?;
        check_all_nonneg(&stopes.tonnes, "stope_tonnes")?;
        check_all_finite(&stopes.net_value, "stope_net_value")?;
        check_all_nonneg(&stopes.backfill_m3, "stope_backfill_m3")?;
        check_all_finite(&stopes.backfill_cost, "stope_backfill_cost")?;

        let primary = resolve_primary(&stopes.stope_id, &seq.shared_faces, seq.primary.as_deref())?;
        let mut nodes = Vec::with_capacity(d + 2 * m);
        for s in 0..d {
            let kind = ActivityKind::from_dev_code(dev.kind[s]).ok_or_else(|| {
                invalid(format!(
                    "dev_kind[{s}] = {} is not 0 (decline), 1 (level access), or 2 (ore drive)",
                    dev.kind[s]
                ))
            })?;
            nodes.push(ActivityNode {
                id: s as u32,
                external_id: dev.segment_id[s],
                kind,
                level: dev.level[s],
                quantity: dev.length_m[s],
                net_value: -dev.length_m[s] * dev.cost_per_m[s],
                primary: None,
            });
        }
        for (offset, kind, qty, sign_val) in [
            (d, ActivityKind::StopeProduction, &stopes.tonnes, true),
            (d + m, ActivityKind::Backfill, &stopes.backfill_m3, false),
        ] {
            for k in 0..m {
                nodes.push(ActivityNode {
                    id: (offset + k) as u32,
                    external_id: stopes.stope_id[k],
                    kind,
                    level: stopes.level[k],
                    quantity: qty[k],
                    net_value: if sign_val {
                        stopes.net_value[k]
                    } else {
                        -stopes.backfill_cost[k]
                    },
                    primary: Some(primary[k]),
                });
            }
        }
        let prod = |k: usize| (d + k) as u32;
        let fill = |k: usize| (d + m + k) as u32;
        let stope_arcs = sequence_stope_arcs(
            &stopes.stope_id,
            &stopes.level,
            &stopes.cure_lag_periods,
            &primary,
            &seq.shared_faces,
            &seq.vertical,
            &seq.progression,
        )?;
        // (succ, pred, lag, rule); a repeated pair keeps its longest lag.
        let mut raw_arcs: Vec<(u32, u32, u16, [u8; 2])> =
            Vec::with_capacity(dev.arcs.len() + seq.dev_to_stope.len() + m + stope_arcs.len());
        for (row, &(succ, pred)) in dev.arcs.iter().enumerate() {
            if succ as usize >= d || pred as usize >= d {
                return Err(invalid(format!(
                    "dev_precedence_arcs row {row} = ({succ}, {pred}) names a segment outside [0, {d})"
                )));
            }
            let both_decline = nodes[succ as usize].kind == ActivityKind::Decline
                && nodes[pred as usize].kind == ActivityKind::Decline;
            raw_arcs.push((succ, pred, 0, if both_decline { *b"P1" } else { *b"P2" }));
        }
        for (row, &(stope, seg)) in seq.dev_to_stope.iter().enumerate() {
            if stope as usize >= m || seg as usize >= d {
                return Err(invalid(format!(
                    "dev_to_stope_arcs row {row} = ({stope}, {seg}) is outside {m} stopes and {d} segments"
                )));
            }
            raw_arcs.push((prod(stope as usize), seg, 0, *b"P3"));
        }
        for k in 0..m {
            raw_arcs.push((fill(k), prod(k), 0, *b"P4"));
        }
        for (s, p, lag, rule) in stope_arcs {
            raw_arcs.push((prod(s as usize), fill(p as usize), lag, rule));
        }
        raw_arcs.sort_unstable_by(|a, b| {
            (a.0, a.1)
                .cmp(&(b.0, b.1))
                .then(b.2.cmp(&a.2))
                .then(a.3.cmp(&b.3))
        });
        raw_arcs.dedup_by(|next, kept| next.0 == kept.0 && next.1 == kept.1);
        let arcs = raw_arcs
            .into_iter()
            .map(|(succ, pred, lag_periods, rule)| ActivityArc {
                pred,
                succ,
                lag_periods,
                rule,
            })
            .collect();
        let net = Self {
            nodes,
            arcs,
            num_dev: d,
            num_stopes: m,
        };
        net.graph()?;
        Ok(net)
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn production(&self, stope: usize) -> usize {
        self.num_dev + stope
    }

    pub fn backfill(&self, stope: usize) -> usize {
        self.num_dev + self.num_stopes + stope
    }

    /// Stope index of a production or backfill activity.
    pub fn stope_of(&self, a: usize) -> Option<usize> {
        (a >= self.num_dev).then(|| (a - self.num_dev) % self.num_stopes.max(1))
    }

    /// `"stope 12"`, `"backfill 12"`, `"decline 3"`, by external id.
    pub fn label(&self, a: usize) -> String {
        let n = &self.nodes[a];
        format!("{} {}", n.kind.name(), n.external_id)
    }

    /// Tarjan-checked precedence graph with arcs `(succ, pred)`. A cycle is `InvalidInput`
    /// naming its activities.
    pub fn graph(&self) -> Result<PrecedenceGraph> {
        let arcs = self.arcs.iter().map(|a| (a.succ, a.pred)).collect();
        PrecedenceGraph::from_arcs(self.len() as u32, arcs).map_err(|e| match e {
            MineplanningError::PrecedenceCycle { count, cycle } => {
                let names: Vec<String> = cycle.iter().map(|&a| self.label(a as usize)).collect();
                invalid(format!(
                    "the activity network has a cycle through {count} activities, for example [{}]",
                    names.join(", ")
                ))
            }
            other => other.into(),
        })
    }

    /// Predecessors `(pred, lag)` of each activity.
    pub fn predecessors(&self) -> Vec<Vec<(usize, u16)>> {
        let mut out = vec![Vec::new(); self.len()];
        for a in &self.arcs {
            out[a.succ as usize].push((a.pred as usize, a.lag_periods));
        }
        out
    }

    /// Successors `(succ, lag)` of each activity.
    pub fn successors(&self) -> Vec<Vec<(usize, u16)>> {
        let mut out = vec![Vec::new(); self.len()];
        for a in &self.arcs {
            out[a.pred as usize].push((a.succ as usize, a.lag_periods));
        }
        out
    }

    /// Topological order, predecessors first, ties by activity index.
    pub fn order(&self) -> Result<Vec<usize>> {
        let n = self.len();
        // Fast path when `arcs` is strictly sorted by `(succ, pred)` with in-range endpoints
        // (always true for networks built by `ActivityNetwork::build`): run Kahn directly without
        // rebuilding `PrecedenceGraph` and running Tarjan SCC a second time.
        let sorted_clean = self
            .arcs
            .iter()
            .all(|a| (a.succ as usize) < n && (a.pred as usize) < n)
            && self
                .arcs
                .windows(2)
                .all(|w| (w[0].succ, w[0].pred) < (w[1].succ, w[1].pred));
        if sorted_clean {
            let mut off = vec![0usize; n + 1];
            for a in &self.arcs {
                off[a.pred as usize + 1] += 1;
            }
            for i in 0..n {
                off[i + 1] += off[i];
            }
            let mut at = off[..n].to_vec();
            let mut succs = vec![0usize; self.arcs.len()];
            for a in &self.arcs {
                let p = a.pred as usize;
                succs[at[p]] = a.succ as usize;
                at[p] += 1;
            }
            if let Ok(order) = kahn_order(n, |u| succs[off[u]..off[u + 1]].iter().copied(), true) {
                return Ok(order);
            }
        }
        Ok(topo_order(&self.graph()?)
            .0
            .into_iter()
            .map(|a| a as usize)
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one_level() -> (DevelopmentInput, StopeInput) {
        let dev = DevelopmentInput {
            segment_id: vec![10, 11],
            kind: vec![0, 2],
            level: vec![0, 0],
            length_m: vec![100.0, 50.0],
            cost_per_m: vec![1.0, 1.0],
            arcs: vec![(1, 0)],
        };
        let stopes = StopeInput {
            stope_id: vec![0, 1],
            level: vec![0, 0],
            tonnes: vec![10.0, 10.0],
            net_value: vec![5.0, 5.0],
            backfill_m3: vec![4.0, 4.0],
            backfill_cost: vec![1.0, 1.0],
            cure_lag_periods: vec![2, 3],
        };
        (dev, stopes)
    }

    #[test]
    fn rules_p1_to_p5() {
        let (dev, stopes) = one_level();
        let seq = SequenceInput {
            dev_to_stope: vec![(0, 1), (1, 1)],
            shared_faces: vec![(0, 1)],
            vertical: vec![],
            primary: None,
            progression: vec![LevelProgression::Overhand],
        };
        let net = ActivityNetwork::build(&dev, &stopes, &seq).unwrap();
        let rules: Vec<(u32, u32, u16, [u8; 2])> = net
            .arcs
            .iter()
            .map(|a| (a.succ, a.pred, a.lag_periods, a.rule))
            .collect();
        assert!(rules.contains(&(1, 0, 0, *b"P2")));
        assert!(rules.contains(&(2, 1, 0, *b"P3")));
        assert!(rules.contains(&(4, 2, 0, *b"P4")));
        assert!(rules.contains(&(3, 4, 2, *b"P5")));
        assert_eq!(net.nodes[0].net_value, -100.0);
    }

    #[test]
    fn progression_per_vertical_pair_and_contradictions_cycle() {
        let stopes = StopeInput {
            stope_id: vec![0, 1, 2, 3],
            level: vec![0, 1, 0, 1],
            tonnes: vec![10.0; 4],
            net_value: vec![5.0; 4],
            backfill_m3: vec![4.0; 4],
            backfill_cost: vec![1.0; 4],
            cure_lag_periods: vec![0, 1, 2, 3],
        };
        let dev = DevelopmentInput::default();
        let mut seq = SequenceInput {
            dev_to_stope: vec![],
            shared_faces: vec![],
            vertical: vec![(0, 1), (3, 2)],
            primary: None,
            progression: vec![LevelProgression::Overhand, LevelProgression::Underhand],
        };
        let net = ActivityNetwork::build(&dev, &stopes, &seq).unwrap();
        let p6: Vec<(u32, u32, u16)> = net
            .arcs
            .iter()
            .filter(|a| a.rule == *b"P6")
            .map(|a| (a.succ, a.pred, a.lag_periods))
            .collect();
        // Overhand block: upper stope 1 after the fill of stope 0. Underhand block: lower
        // stope 2 after the fill of stope 3 and its cure.
        assert_eq!(p6, vec![(1, 4, 0), (2, 7, 3)]);
        seq.progression = vec![LevelProgression::Overhand; 3];
        let err = ActivityNetwork::build(&dev, &stopes, &seq).unwrap_err();
        assert!(err.to_string().contains("level_progression has 3 entries"));
        seq.vertical = vec![(0, 1), (1, 0)];
        seq.progression = vec![LevelProgression::Overhand, LevelProgression::Underhand];
        let err = ActivityNetwork::build(&dev, &stopes, &seq)
            .unwrap_err()
            .to_string();
        assert!(err.contains("cycle") && err.contains("stope 0"), "{err}");
    }

    #[test]
    fn cycles_name_activities() {
        let (mut dev, stopes) = one_level();
        dev.arcs.push((0, 1));
        let seq = SequenceInput {
            dev_to_stope: vec![],
            shared_faces: vec![],
            vertical: vec![],
            primary: None,
            progression: vec![LevelProgression::Overhand],
        };
        let err = ActivityNetwork::build(&dev, &stopes, &seq)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("decline 10") && err.contains("drive 11"),
            "{err}"
        );
    }
}
