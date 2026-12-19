/// Per-key data stored inside `Neuron.edge_index`.
///
/// Each `EdgeIndexData` holds the outside-edge references sharing one
/// `(covered_by, top_a.phase_id, top_b.neuron_id, offset)` key, kept in non-decreasing
/// `ObservationId` order so:
/// - Evicting the oldest observation from `Neuron.history` is O(1) from the front.
/// - All entries belonging to the same observation stay contiguous, allowing single-pass
///   per-observation scoring and O(1) counting for bare base-to-base relations.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::core::{EdgeSnapshot, Offset};
use crate::types::*;

/// Key for `Neuron.edge_index`: `(covered_by, top_a.phase_id, top_b.neuron_id, offset)`.
///
/// Partitioning by `covered_by` keeps uncovered (`None`) observations separate from already-covered
/// (`Some(parent_id)`) ones; `top_a.phase_id`, `top_b.neuron_id`, and `offset` match the hard
/// orientation gate while still supporting self-stripping lookups (`top_b.neuron_id == owner_id`).
pub type EdgeIndexKey = (Option<NeuronId>, PhaseId, NeuronId, Offset);

/// Outside-edge references and summary counters stored under one `EdgeIndexKey`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EdgeIndexData {
    /// `(observation_id, edge_id, is_base_exact)` tuples in non-decreasing `observation_id` order.
    /// `is_base_exact` is `true` iff both ends are bare base activations with zero lower stack frames.
    entries: VecDeque<(ObservationId, EdgeId, bool)>,
    /// Count of distinct observations in `entries` holding at least one bare base-to-base edge.
    exact_base_observation_count: u32,
    /// Number of entries whose edge involves a Call or deeper stack (`!is_base_exact`).
    non_base_entries: u32,
}

impl EdgeIndexData {
    /// Insert `(observation_id, edge_id, is_base_exact)` in non-decreasing `ObservationId` order
    /// and update the base/non-base summary counters.
    pub(crate) fn insert(&mut self, observation_id: ObservationId, edge_id: EdgeId, is_base_exact: bool) {
        let insert_pos = self.find_insert_position(observation_id);

        // Update the distinct-observation base counter or lifted-entry counter before inserting.
        if is_base_exact {
            // Multiple base edges on the same observation count as one observation toward support.
            if !self.has_base_edge_for_observation(observation_id, insert_pos) {
                self.exact_base_observation_count += 1;
            }
        } else {
            self.non_base_entries += 1;
        }

        self.entries.insert(insert_pos, (observation_id, edge_id, is_base_exact));
    }

    /// Remove one `(observation_id, edge_id)` entry and update the summary counters.
    pub(crate) fn remove_edge(&mut self, observation_id: ObservationId, edge_id: EdgeId) {
        // Search from the back since recent observations are updated most frequently.
        let Some(pos) = self.entries.iter().rposition(|&(entry_observation_id, entry_edge_id, _)| {
            entry_observation_id == observation_id && entry_edge_id == edge_id
        }) else {
            return;
        };

        let (_, _, was_base) = self.entries.remove(pos).unwrap();

        // Decrement the distinct-observation base counter only if no other base edge remains for it.
        if was_base {
            if !self.has_base_edge_for_observation(observation_id, pos) {
                self.exact_base_observation_count -= 1;
            }
        } else {
            self.non_base_entries -= 1;
        }
    }

    /// Remove every entry belonging to `observation_id` (O(1) from the front for oldest eviction).
    pub(crate) fn remove_observation(&mut self, observation_id: ObservationId) {
        // Use O(1) front popping when evicting the oldest observation; fall back to full scan otherwise.
        let removed_base = if self.starts_with_observation(observation_id) {
            self.pop_front_observation(observation_id)
        } else {
            self.retain_excluding_observation(observation_id)
        };

        if removed_base {
            self.exact_base_observation_count -= 1;
        }
    }

    /// Ordered `(observation_id, edge_id, is_base_exact)` entries stored under this key.
    #[inline]
    pub(crate) fn entries(&self) -> &VecDeque<(ObservationId, EdgeId, bool)> {
        &self.entries
    }

    /// Distinct observations under this key that hold at least one bare base-to-base edge.
    #[inline]
    pub(crate) fn exact_base_observation_count(&self) -> u32 {
        self.exact_base_observation_count
    }

    /// True if any entry under this key involves a Call or deeper stack rather than bare base ends.
    #[inline]
    pub(crate) fn has_non_base_entries(&self) -> bool {
        self.non_base_entries > 0
    }

    /// True when no edge references remain under this key.
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Find the insertion index that preserves non-decreasing `ObservationId` order.
    fn find_insert_position(&self, observation_id: ObservationId) -> usize {
        // Common case: new observations arrive monotonically and append directly to the back.
        if self
            .entries
            .back()
            .map_or(true, |&(last_observation_id, _, _)| last_observation_id <= observation_id)
        {
            return self.entries.len();
        }

        // Rare out-of-order case (e.g. prior-frame edge lifting): walk back to the right slot.
        let mut idx = self.entries.len();

        while idx > 0 && self.entries[idx - 1].0 > observation_id {
            idx -= 1;
        }

        idx
    }

    /// True iff `self.entries` currently contains a `is_base_exact` entry for `observation_id`
    /// in the contiguous run surrounding `pivot` (called right before insert or right after remove).
    fn has_base_edge_for_observation(&self, observation_id: ObservationId, pivot: usize) -> bool {
        self.has_base_edge_left(observation_id, pivot) || self.has_base_edge_right(observation_id, pivot)
    }

    /// Scan left from `pivot` through contiguous entries sharing `observation_id` for a base-exact edge.
    fn has_base_edge_left(&self, observation_id: ObservationId, pivot: usize) -> bool {
        let mut left = pivot;

        // Walk backward while entries still belong to `observation_id`.
        while left > 0 && self.entries[left - 1].0 == observation_id {
            left -= 1;

            if self.entries[left].2 {
                return true;
            }
        }

        false
    }

    /// Scan right from `pivot` through contiguous entries sharing `observation_id` for a base-exact edge.
    fn has_base_edge_right(&self, observation_id: ObservationId, pivot: usize) -> bool {
        let mut right = pivot;

        // Walk forward while entries still belong to `observation_id`.
        while right < self.entries.len() && self.entries[right].0 == observation_id {
            if self.entries[right].2 {
                return true;
            }

            right += 1;
        }

        false
    }

    /// True iff the oldest entry at the front belongs to `observation_id`.
    #[inline]
    fn starts_with_observation(&self, observation_id: ObservationId) -> bool {
        self.entries
            .front()
            .map_or(false, |&(entry_observation_id, _, _)| entry_observation_id == observation_id)
    }

    /// Pop all contiguous entries for `observation_id` from the front; returns true if any was base-exact.
    fn pop_front_observation(&mut self, observation_id: ObservationId) -> bool {
        let mut removed_base = false;

        // Drain every front entry belonging to `observation_id` and update counters in one pass.
        while let Some(&(entry_observation_id, _, is_base)) = self.entries.front() {
            if entry_observation_id != observation_id {
                break;
            }

            self.entries.pop_front();

            if is_base {
                removed_base = true;
            } else {
                self.non_base_entries -= 1;
            }
        }

        removed_base
    }

    /// Filter out all entries for `observation_id` anywhere in the deque; returns true if any was base-exact.
    fn retain_excluding_observation(&mut self, observation_id: ObservationId) -> bool {
        let mut removed_base = false;

        // Retain all entries from other observations while tracking removed base and non-base counts.
        self.entries.retain(|&(entry_observation_id, _, is_base)| {
            if entry_observation_id == observation_id {
                if is_base {
                    removed_base = true;
                } else {
                    self.non_base_entries -= 1;
                }

                false
            } else {
                true
            }
        });

        removed_base
    }
}

/// True iff a single stack consists of one bare base frame (`phase_id == 0`, `lap == 0`).
#[inline]
fn is_bare_base_stack(stack: &[NeuronState]) -> bool {
    stack.len() == 1 && stack[0].phase_id == 0 && stack[0].lap == 0
}

/// True iff both ends are bare base stacks with zero lower Call frames.
#[inline]
pub(crate) fn is_base_exact_ends(end_a: &[NeuronState], end_b: &[NeuronState]) -> bool {
    is_bare_base_stack(end_a) && is_bare_base_stack(end_b)
}

/// Build the `EdgeIndexKey` for an edge snapshot belonging to an observation with `covered_by`.
#[inline]
pub(crate) fn edge_index_key(covered_by: Option<NeuronId>, snap: &EdgeSnapshot) -> Option<EdgeIndexKey> {
    let top_a = snap.top_a()?;
    let top_b = snap.top_b()?;
    Some((covered_by, top_a.phase_id, top_b.neuron_id, snap.offset.clone()))
}
