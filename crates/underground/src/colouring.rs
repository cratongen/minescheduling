//! Primary/secondary two-colouring of the shared-face graph of stopes.

use std::collections::VecDeque;

use minescheduling_core::{Result, SchedulingError};

fn invalid(message: impl Into<String>) -> SchedulingError {
    SchedulingError::InvalidInput(message.into())
}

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
        if o.len() != num_stopes {
            return Err(invalid(format!(
                "strike_order has {} entries; there are {num_stopes} stopes",
                o.len()
            )));
        }
        if let Some(i) = o.iter().position(|v| !v.is_finite()) {
            return Err(invalid(format!("strike_order[{i}] is not finite")));
        }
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
