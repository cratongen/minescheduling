//! Primary/secondary two-colouring of the shared-face graph of stopes.

use std::collections::{BTreeMap, VecDeque};

use minescheduling_core::Result;
use minescheduling_core::error::{check_all_finite, check_len, invalid};

use crate::activity::LevelProgression;

/// Sorted, duplicate-free neighbour lists of the undirected shared-face graph.
pub(crate) fn face_adjacency(num_stopes: usize, faces: &[(u32, u32)]) -> Result<Vec<Vec<usize>>> {
    let mut adj = vec![Vec::new(); num_stopes];
    for (row, &(a, b)) in faces.iter().enumerate() {
        let (a, b) = (a as usize, b as usize);
        if a >= num_stopes || b >= num_stopes {
            return Err(invalid(format!(
                "shared face {row} = ({a}, {b}) names a stope outside [0, {num_stopes})"
            )));
        }
        if a == b {
            return Err(invalid(format!(
                "shared face {row} joins stope {a} to itself"
            )));
        }
        adj[a].push(b);
        adj[b].push(a);
    }
    for list in &mut adj {
        list.sort_unstable();
        list.dedup();
    }
    Ok(adj)
}

/// Validates user-supplied primary flags against `shared_faces`, or two-colours them in
/// `stope_id` order when `primary` is `None`.
pub(crate) fn resolve_primary(
    stope_id: &[u32],
    shared_faces: &[(u32, u32)],
    primary: Option<&[bool]>,
) -> Result<Vec<bool>> {
    let m = stope_id.len();
    match primary {
        Some(p) => {
            check_len(p.len(), m, "primary_flags")?;
            let adj = face_adjacency(m, shared_faces)?;
            for (a, list) in adj.iter().enumerate() {
                for &b in list {
                    if a < b && p[a] == p[b] {
                        let which = if p[a] { "primary" } else { "secondary" };
                        return Err(invalid(format!(
                            "stopes {} and {} share a face but are both {which}",
                            stope_id[a], stope_id[b]
                        )));
                    }
                }
            }
            Ok(p.to_vec())
        }
        None => {
            let order: Vec<f64> = stope_id.iter().map(|&i| f64::from(i)).collect();
            colour_primary_secondary(m, shared_faces, Some(&order), Some(stope_id))
        }
    }
}

/// Primary/secondary (P5) and vertical (P6) stope arcs `(succ, pred, lag, rule)`, with
/// duplicate pairs keeping their longest lag.
pub(crate) fn sequence_stope_arcs(
    stope_id: &[u32],
    level: &[i32],
    cure_lag: &[u16],
    primary: &[bool],
    shared_faces: &[(u32, u32)],
    vertical: &[(u32, u32)],
    progression: &[LevelProgression],
) -> Result<Vec<(u32, u32, u16, [u8; 2])>> {
    let m = stope_id.len();
    let mut map: BTreeMap<(u32, u32), (u16, [u8; 2])> = BTreeMap::new();
    let mut add = |s: usize, p: usize, lag: u16, rule: [u8; 2]| {
        let e = map.entry((s as u32, p as u32)).or_insert((lag, rule));
        if lag > e.0 {
            *e = (lag, rule);
        }
    };
    for &(a, b) in shared_faces {
        let (a, b) = (a as usize, b as usize);
        let (p, s) = if primary[a] { (a, b) } else { (b, a) };
        add(s, p, cure_lag[p], *b"P5");
    }
    let progression = LevelProgression::per_pair(progression, vertical.len())?;
    for (row, &(a, b)) in vertical.iter().enumerate() {
        let (a, b) = (a as usize, b as usize);
        if a >= m || b >= m {
            return Err(invalid(format!(
                "vertical_stope_arcs row {row} = ({a}, {b}) names a stope outside [0, {m})"
            )));
        }
        let (la, lb) = (level[a], level[b]);
        if la == lb {
            return Err(invalid(format!(
                "vertical_stope_arcs row {row} joins stopes {} and {} on the same level {la}",
                stope_id[a], stope_id[b]
            )));
        }
        let (lower, upper) = if la < lb { (a, b) } else { (b, a) };
        let (first, second) = match progression[row] {
            LevelProgression::Overhand => (lower, upper),
            LevelProgression::Underhand => (upper, lower),
        };
        add(second, first, cure_lag[first], *b"P6");
    }
    Ok(map
        .into_iter()
        .map(|((s, p), (lag, rule))| (s, p, lag, rule))
        .collect())
}

/// Primary flags (`true`) of a two-colouring of the shared-face graph.
///
/// Each connected component starts primary at its stope of least `order` (ties, and every
/// stope when `order` is None, by index), and breadth-first search alternates the colour
/// across each shared face. An edge between two stopes of the same colour closes an odd
/// cycle, which no alternating pattern can satisfy: the error names the cycle's stopes by
/// `ids` (indices when `ids` is None), traced through the search tree to the lowest common
/// ancestor of the edge's ends.
pub fn colour_primary_secondary(
    num_stopes: usize,
    faces: &[(u32, u32)],
    order: Option<&[f64]>,
    ids: Option<&[u32]>,
) -> Result<Vec<bool>> {
    if let Some(o) = order {
        check_len(o.len(), num_stopes, "strike_order")?;
        check_all_finite(o, "strike_order")?;
    }
    let adj = face_adjacency(num_stopes, faces)?;
    let mut roots: Vec<usize> = (0..num_stopes).collect();
    if let Some(o) = order {
        roots.sort_by(|&a, &b| o[a].total_cmp(&o[b]).then(a.cmp(&b)));
    }
    const NONE: u8 = u8::MAX;
    let mut colour = vec![NONE; num_stopes];
    let mut parent = vec![usize::MAX; num_stopes];
    let mut depth = vec![0usize; num_stopes];
    let mut queue = VecDeque::new();
    for &root in &roots {
        if colour[root] != NONE {
            continue;
        }
        colour[root] = 0;
        queue.push_back(root);
        while let Some(u) = queue.pop_front() {
            for &v in &adj[u] {
                if colour[v] == NONE {
                    colour[v] = 1 - colour[u];
                    parent[v] = u;
                    depth[v] = depth[u] + 1;
                    queue.push_back(v);
                } else if colour[v] == colour[u] {
                    let cycle = odd_cycle(u, v, &parent, &depth);
                    let named: Vec<u32> = cycle
                        .iter()
                        .map(|&s| ids.map_or(s as u32, |ids| ids[s]))
                        .collect();
                    return Err(invalid(format!(
                        "stopes {named:?} form an odd cycle of shared faces, so they cannot \
                         alternate primary and secondary; pass primary_flags or remove a face"
                    )));
                }
            }
        }
    }
    Ok(colour.iter().map(|&c| c == 0).collect())
}

/// The cycle closed by edge `(u, v)`: `u` up to the lowest common ancestor, then down to `v`,
/// rotated to start at its least index.
fn odd_cycle(u: usize, v: usize, parent: &[usize], depth: &[usize]) -> Vec<usize> {
    let (mut a, mut b) = (u, v);
    let mut left = vec![a];
    let mut right = vec![b];
    while depth[a] > depth[b] {
        a = parent[a];
        left.push(a);
    }
    while depth[b] > depth[a] {
        b = parent[b];
        right.push(b);
    }
    while a != b {
        a = parent[a];
        b = parent[b];
        left.push(a);
        right.push(b);
    }
    right.pop();
    left.extend(right.into_iter().rev());
    let at = (0..left.len()).min_by_key(|&k| left[k]).unwrap_or(0);
    left.rotate_left(at);
    left
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_alternates_and_triangle_fails() {
        // 2 x 3 grid: 0 1 2 / 3 4 5.
        let faces = [(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)];
        let p = colour_primary_secondary(6, &faces, None, None).unwrap();
        assert_eq!(p, vec![true, false, true, false, true, false]);
        for &(a, b) in &faces {
            assert_ne!(p[a as usize], p[b as usize]);
        }
        let err = colour_primary_secondary(3, &[(0, 1), (1, 2), (2, 0)], None, None)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("[0, 1, 2]") || err.contains("[0, 2, 1]"),
            "{err}"
        );
    }

    #[test]
    fn strike_order_picks_the_root() {
        let p =
            colour_primary_secondary(3, &[(0, 1), (1, 2)], Some(&[5.0, 1.0, 9.0]), None).unwrap();
        assert_eq!(p, vec![false, true, false]);
    }
}
