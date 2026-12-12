use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::core::Position;
use crate::types::ActivationId;

/// Multi-dimensional spatial trie indexing a single frame's base activations (`d = 1..dim_count`).
///
/// Each branch level keys on one spatial dimension's `Option<i32>` (`None` for channels that lack that
/// dimension, `Some(coord)` for concrete coordinates), and each leaf holds the base `ActivationId`s at
/// that exact position. Time-only boards (`dim_count == 1`) store a single `Leaf`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) enum PositionIndex {
    Leaf(Vec<ActivationId>),
    Branch(BTreeMap<Option<i32>, PositionIndex>),
}

impl PositionIndex {
    /// Create an empty index for a board with `dim_count` activation dimensions (including time at index `0`).
    pub(crate) fn new(dim_count: usize) -> Self {
        if dim_count <= 1 {
            PositionIndex::Leaf(Vec::new())
        } else {
            PositionIndex::Branch(BTreeMap::new())
        }
    }

    /// Insert `id` at `pos`'s spatial coordinates (`1..dim_count`).
    pub(crate) fn insert(&mut self, pos: &Position, dim_count: usize, id: ActivationId) {
        self.insert_at(1, dim_count, pos, id);
    }

    fn insert_at(&mut self, dim: usize, dim_count: usize, pos: &Position, id: ActivationId) {

        // Base case: we reached the leaf for this exact spatial coordinate tuple.
        if dim >= dim_count {
            match self {
                PositionIndex::Leaf(ids) => ids.push(id),
                PositionIndex::Branch(_) => unreachable!("PositionIndex depth mismatch"),
            }
            return;
        }

        // Descend into `pos.get(dim)` (`None` or `Some(v)`), creating the next level if needed.
        let PositionIndex::Branch(children) = self else {
            unreachable!("PositionIndex depth mismatch");
        };
        let child = children.entry(pos.get(dim)).or_insert_with(|| {
            if dim + 1 >= dim_count {
                PositionIndex::Leaf(Vec::new())
            } else {
                PositionIndex::Branch(BTreeMap::new())
            }
        });
        child.insert_at(dim + 1, dim_count, pos, id);
    }

    /// Remove `id` at `pos`'s spatial coordinates, pruning empty subtrees along the way.
    pub(crate) fn remove(&mut self, pos: &Position, id: ActivationId) {
        self.remove_at(1, pos, id);
    }

    fn remove_at(&mut self, dim: usize, pos: &Position, id: ActivationId) -> bool {
        match self {

            // Leaf: drop `id` and report whether the leaf is now empty.
            PositionIndex::Leaf(ids) => {
                ids.retain(|&x| x != id);
                ids.is_empty()
            }

            // Branch: recurse into `pos.get(dim)` and drop the child branch if it became empty.
            PositionIndex::Branch(children) => {
                let key = pos.get(dim);
                if let Some(child) = children.get_mut(&key) {
                    if child.remove_at(dim + 1, pos, id) {
                        children.remove(&key);
                    }
                }
                children.is_empty()
            }
        }
    }

    /// Append every indexed `ActivationId` within radius 1 of `pos` on all shared spatial dimensions (D5).
    pub(crate) fn collect_neighbors(&self, pos: &Position, out: &mut Vec<ActivationId>) {
        self.collect_at(1, pos, out);
    }

    fn collect_at(&self, dim: usize, pos: &Position, out: &mut Vec<ActivationId>) {
        match self {

            // Leaf: every activation reached here satisfies radius-1 adjacency on every shared dimension.
            PositionIndex::Leaf(ids) => out.extend_from_slice(ids),

            // Branch: concrete `Some(v)` probes `{v - 1, v, v + 1, None}`; `None` matches every occupied child.
            PositionIndex::Branch(children) => match pos.get(dim) {
                Some(v) => {
                    for key in [Some(v - 1), Some(v), Some(v + 1), None] {
                        if let Some(child) = children.get(&key) {
                            child.collect_at(dim + 1, pos, out);
                        }
                    }
                }
                None => {
                    for child in children.values() {
                        child.collect_at(dim + 1, pos, out);
                    }
                }
            },
        }
    }
}
