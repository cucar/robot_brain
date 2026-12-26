use serde::{Deserialize, Serialize};

use crate::core::{EdgeSnapshot, NeuronStack, Offset};
use crate::types::*;

/// A directed relation link along a function's continuous thread (`end_a -> end_b`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Relation {
    /// Local monotonic ID allocated from owning `Neuron.next_relation_id`.
    #[serde(alias = "rel_id")]
    pub relation_id: RelationId,
    /// Fixed direction-only base touch-point offset in `{-1, 0, +1}^d`, oriented `end_a -> end_b`.
    pub offset: Offset,
    /// Bottom (base) -> top `NeuronState`s at the near bead.
    pub end_a: NeuronStack,
    /// Bottom (base) -> top `NeuronState`s at the far bead.
    pub end_b: NeuronStack,
}

impl Relation {
    /// Topmost `NeuronState` frame on `end_a`.
    #[inline]
    pub fn top_a(&self) -> NeuronState {
        *self.end_a.top().expect("Relation.end_a must be non-empty")
    }

    /// Topmost `NeuronState` frame on `end_b`.
    #[inline]
    pub fn top_b(&self) -> NeuronState {
        *self.end_b.top().expect("Relation.end_b must be non-empty")
    }

    /// True iff both ends are bare base stacks with zero lower Call frames.
    #[inline]
    pub fn is_base_exact(&self) -> bool {
        self.end_a.is_bare_base() && self.end_b.is_bare_base()
    }

    /// Structural key (ignoring `relation_id`), used for exact equality / uniqueness checks.
    pub fn structural_eq(&self, other: &Relation) -> bool {
        self.offset == other.offset && self.end_a == other.end_a && self.end_b == other.end_b
    }

    /// Structural equality against either forward or reversed orientation of `other`.
    pub fn matches_undirected_exact(&self, other: &Relation) -> bool {
        self.structural_eq(other)
            || (self.offset == other.offset.negated() && self.end_a == other.end_b && self.end_b == other.end_a)
    }

    /// Build a `Relation` from an oriented concrete `EdgeSnapshot`.
    pub fn from_snap(relation_id: RelationId, snap: &EdgeSnapshot) -> Relation {

        // Copy the snapshot's offset and endpoint stacks under `relation_id`.
        Relation {
            relation_id,
            offset: snap.offset.clone(),
            end_a: snap.end_a.clone(),
            end_b: snap.end_b.clone(),
        }
    }

    /// Return a reversed copy (`end_b -> end_a`, `-offset`) keeping the same `relation_id`.
    pub fn reversed(&self) -> Relation {

        // Swap both endpoint stacks and negate the offset while keeping `relation_id`.
        Relation {
            relation_id: self.relation_id,
            offset: self.offset.negated(),
            end_a: self.end_b.clone(),
            end_b: self.end_a.clone(),
        }
    }

    /// Distinct stack depths from top (`0` = top) where `self` mentions `neuron_id` in `end_a` or `end_b`.
    pub fn stack_depths_of(&self, neuron_id: NeuronId) -> Vec<u32> {

        // Gather matching frame depths across both endpoint stacks.
        let mut depths = Vec::new();
        self.end_a.collect_depths_of(neuron_id, &mut depths);
        self.end_b.collect_depths_of(neuron_id, &mut depths);
        depths
    }

    /// Match `self` against an `EdgeSnapshot` in either orientation (forward or reversed).
    /// Returns `Some((error, is_forward))` picking the lower error if both match.
    pub fn match_snapshot(&self, snap: &EdgeSnapshot) -> Option<(f32, bool)> {

        // Score forward and reversed orientations and return the lower-error match.
        let fwd = self.match_oriented(&snap.end_a, &snap.end_b, &snap.offset);
        let rev = self.match_oriented(&snap.end_b, &snap.end_a, &snap.offset.negated());
        match (fwd, rev) {
            (Some(ef), Some(er)) => {
                if ef <= er {
                    Some((ef, true))
                }
                else {
                    Some((er, false))
                }
            }
            (Some(ef), None) => Some((ef, true)),
            (None, Some(er)) => Some((er, false)),
            (None, None) => None,
        }
    }

    /// Match `self` against an oriented concrete stack pair `(board_a, board_b, board_offset)` with zero allocation.
    ///
    /// Hard precondition (Static baseline):
    /// 1. `board_offset == self.offset`
    /// 2. Top `(neuron, phase_id, lap)` matches on both ends
    /// 3. Symmetric union stack error across both ends combined `< 0.5` (`1 - error > error`, strict majority match).
    ///
    /// Returns `Some(error)` in `[0.0, 0.5)` on match, else `None`.
    pub fn match_oriented<F: StackFrame>(
        &self,
        board_a: &[F],
        board_b: &[F],
        board_offset: &Offset,
    ) -> Option<f32> {

        // Require exact offset match and exact top `(neuron_id, phase_id, lap)` match on both ends.
        if board_offset != &self.offset {
            return None;
        }
        let relation_top_a = self.end_a.top()?;
        let relation_top_b = self.end_b.top()?;
        let board_top_a = board_a.last()?.neuron_state();
        let board_top_b = board_b.last()?.neuron_state();
        if board_top_a != *relation_top_a || board_top_b != *relation_top_b {
            return None;
        }

        // Fast path when both full stacks match identically (error = 0.0).
        if self.end_a.matches_slice(board_a) && self.end_b.matches_slice(board_b) {
            return Some(0.0);
        }

        // Score lower stacks via symmetric union error and accept strict majority match (`error < 0.5`).
        let (error_a, units_a) = self.end_a.score_lower_alignment(board_a);
        let (error_b, units_b) = self.end_b.score_lower_alignment(board_b);
        let total_units = (units_a + 1) + (units_b + 1);
        let total_error = error_a + error_b;
        let error = total_error / (total_units as f32);
        if error < 0.5 {
            Some(error)
        }
        else {
            None
        }
    }
}
