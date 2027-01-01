/// Per-key data stored inside `Neuron.edge_index`.
///
/// Each `EdgeIndexData` holds the outside-edge references sharing one
/// `(covered_by, top_a.phase_id, top_b.neuron_id, offset)` key, kept in non-decreasing
/// `ObservationId` order so:
/// - Single-entry keys live completely inline inside 16 bytes with zero heap allocation.
/// - Evicting the oldest observation from `Neuron.history` is O(1) from the front.
/// - All entries belonging to the same observation stay contiguous, allowing single-pass
///   per-observation scoring and O(1) counting for bare base-to-base relations.

use std::collections::VecDeque;

use crate::core::Offset;
use crate::types::*;

/// Top bit of `EdgeEntry.edge_id_hi` encodes `is_base_exact` (safe since `EdgeId < 2^63`).
const BASE_EXACT_HI_BIT: u32 = 1u32 << 31;

/// Key for `Neuron.edge_index`: `(covered_by, top_a.phase_id, top_b.neuron_id, offset)`.
///
/// Partitioning by `covered_by` keeps uncovered (`None`) observations separate from already-covered
/// (`Some(parent_id)`) ones; `top_a.phase_id`, `top_b.neuron_id`, and `offset` match the hard
/// orientation gate while still supporting self-stripping lookups (`top_b.neuron_id == owner_id`).
pub type EdgeIndexKey = (Option<NeuronId>, PhaseId, NeuronId, Offset);

/// Packed 12-byte `(ObservationId, EdgeId, is_base_exact)` entry (align 4, no trailing padding).
#[derive(Clone, Copy, Debug)]
struct EdgeEntry {
    observation_id: u32,
    edge_id_lo: u32,
    edge_id_hi: u32,
}

/// Heap-allocated multi-entry storage used only when a key holds 2 or more indexed edges.
#[derive(Clone, Debug)]
struct EdgeIndexMany {
    entries: VecDeque<EdgeEntry>,
    distinct_observations: u32,
    exact_base_observation_count: u32,
    non_base_entries: u32,
}

/// Inline storage for 0 or 1 entry (`16 bytes` total), spilling to `Many` only at `>= 2` entries.
#[derive(Clone, Debug, Default)]
enum EdgeIndexStorage {
    #[default]
    Empty,
    One(EdgeEntry),
    Many(Box<EdgeIndexMany>),
}

/// Outside-edge references and summary counters stored under one `EdgeIndexKey`.
#[derive(Clone, Debug, Default)]
pub struct EdgeIndexData {
    storage: EdgeIndexStorage,
}

impl EdgeIndexData {
    /// Insert `(observation_id, edge_id, is_base_exact)` in non-decreasing `ObservationId` order
    /// and update the base/non-base summary counters.
    pub(crate) fn insert(&mut self, observation_id: ObservationId, edge_id: EdgeId, is_base_exact: bool) {

        // Pack the entry and handle the zero-allocation `Empty -> One` fast path first.
        let entry = Self::pack_entry(observation_id, edge_id, is_base_exact);
        match &mut self.storage {
            EdgeIndexStorage::Empty => {
                self.storage = EdgeIndexStorage::One(entry);
            }
            EdgeIndexStorage::One(existing) => {
                let first = *existing;
                let mut many = Self::promote_single_to_many(first);
                Self::insert_into_many(&mut many, entry);
                self.storage = EdgeIndexStorage::Many(Box::new(many));
            }
            EdgeIndexStorage::Many(many) => {
                Self::insert_into_many(many, entry);
            }
        }
    }

    /// Promote a single inline entry into a minimal-capacity `EdgeIndexMany` before inserting a second entry.
    fn promote_single_to_many(existing: EdgeEntry) -> EdgeIndexMany {

        // Allocate a minimal 2-slot deque and seed its base/non-base counters from `existing`.
        let mut entries = VecDeque::with_capacity(2);
        entries.push_back(existing);
        let is_base = Self::entry_is_base(existing);
        EdgeIndexMany {
            entries,
            distinct_observations: 1,
            exact_base_observation_count: u32::from(is_base),
            non_base_entries: u32::from(!is_base),
        }
    }

    /// Insert `entry` into `many` in non-decreasing `observation_id` order and update counters.
    fn insert_into_many(many: &mut EdgeIndexMany, entry: EdgeEntry) {

        // Update distinct-observation, base-observation, and lifted-entry counters before inserting.
        let insert_pos = Self::find_insert_position(&many.entries, entry.observation_id);
        if !Self::has_observation_adjacent(&many.entries, entry.observation_id, insert_pos) {
            many.distinct_observations += 1;
        }
        let is_base = Self::entry_is_base(entry);
        if is_base && !Self::has_base_edge_for_observation(&many.entries, entry.observation_id, insert_pos) {
            many.exact_base_observation_count += 1;
        }
        else if !is_base {
            many.non_base_entries += 1;
        }
        many.entries.insert(insert_pos, entry);
    }

    /// Remove one `(observation_id, edge_id)` entry and update the summary counters.
    pub(crate) fn remove_edge(&mut self, observation_id: ObservationId, edge_id: EdgeId) {

        // Match directly on inline storage, or remove from `Many` and collapse back to `One`/`Empty`.
        let obs_u32 = observation_id as u32;
        match &mut self.storage {
            EdgeIndexStorage::Empty => {}
            EdgeIndexStorage::One(entry) => {
                if entry.observation_id == obs_u32 && Self::entry_edge_id(*entry) == edge_id {
                    self.storage = EdgeIndexStorage::Empty;
                }
            }
            EdgeIndexStorage::Many(many) => {
                Self::remove_edge_from_many(many, obs_u32, edge_id);
                self.collapse_if_small();
            }
        }
    }

    /// Remove one matching `(obs_u32, edge_id)` from `many` (searching from the back) and update counters.
    fn remove_edge_from_many(many: &mut EdgeIndexMany, obs_u32: u32, edge_id: EdgeId) {

        // Locate the entry from the back since recent observations are updated most frequently.
        let Some(pos) = many
            .entries
            .iter()
            .rposition(|&entry| entry.observation_id == obs_u32 && Self::entry_edge_id(entry) == edge_id)
        else {
            return;
        };
        let removed = many.entries.remove(pos).unwrap();
        if !Self::has_observation_adjacent(&many.entries, obs_u32, pos) {
            many.distinct_observations -= 1;
        }
        let was_base = Self::entry_is_base(removed);
        if was_base && !Self::has_base_edge_for_observation(&many.entries, obs_u32, pos) {
            many.exact_base_observation_count -= 1;
        }
        else if !was_base {
            many.non_base_entries -= 1;
        }
    }

    /// Remove every entry belonging to `observation_id` (O(1) from the front for oldest eviction).
    pub(crate) fn remove_observation(&mut self, observation_id: ObservationId) {

        // Match directly on inline storage, or drain from `Many` and collapse back to `One`/`Empty`.
        let obs_u32 = observation_id as u32;
        match &mut self.storage {
            EdgeIndexStorage::Empty => {}
            EdgeIndexStorage::One(entry) => {
                if entry.observation_id == obs_u32 {
                    self.storage = EdgeIndexStorage::Empty;
                }
            }
            EdgeIndexStorage::Many(many) => {
                Self::remove_observation_from_many(many, obs_u32);
                self.collapse_if_small();
            }
        }
    }

    /// Drain all entries for `obs_u32` from `many` (O(1) front pop for oldest eviction) and update counters.
    fn remove_observation_from_many(many: &mut EdgeIndexMany, obs_u32: u32) {

        // Use O(1) front popping when evicting the oldest observation; fall back to full scan otherwise.
        let (removed_any, removed_base) = if Self::starts_with_observation(&many.entries, obs_u32) {
            Self::pop_front_observation(many, obs_u32)
        }
        else {
            Self::retain_excluding_observation(many, obs_u32)
        };
        if removed_any {
            many.distinct_observations -= 1;
        }
        if removed_base {
            many.exact_base_observation_count -= 1;
        }
    }

    /// Collapse `Many` back into `Empty` or `One` whenever at most 1 entry remains, freeing the heap box.
    #[inline]
    fn collapse_if_small(&mut self) {

        // Inspect `Many`'s remaining count and replace `self.storage` when `<= 1`.
        let replacement = match &self.storage {
            EdgeIndexStorage::Many(many) if many.entries.is_empty() => Some(EdgeIndexStorage::Empty),
            EdgeIndexStorage::Many(many) if many.entries.len() == 1 => {
                Some(EdgeIndexStorage::One(many.entries[0]))
            }
            _ => None,
        };
        if let Some(compact) = replacement {
            self.storage = compact;
        }
    }

    /// Number of indexed edge entries stored under this key.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        match &self.storage {
            EdgeIndexStorage::Empty => 0,
            EdgeIndexStorage::One(_) => 1,
            EdgeIndexStorage::Many(many) => many.entries.len(),
        }
    }

    /// Zero-allocation iterator over `(ObservationId, EdgeId, is_base_exact)` in non-decreasing
    /// `ObservationId` order.
    #[inline]
    pub(crate) fn iter(&self) -> impl Iterator<Item = (ObservationId, EdgeId, bool)> + '_ {

        // Expose inline or ring-buffer backing slices and unpack each 12-byte entry on the fly.
        let (front, back) = match &self.storage {
            EdgeIndexStorage::Empty => (&[][..], &[][..]),
            EdgeIndexStorage::One(entry) => (std::slice::from_ref(entry), &[][..]),
            EdgeIndexStorage::Many(many) => many.entries.as_slices(),
        };
        front.iter().chain(back.iter()).map(|&entry| Self::unpack_entry(entry))
    }

    /// Exact count of distinct `ObservationId`s present under this key in O(1).
    #[inline]
    pub(crate) fn distinct_observations(&self) -> u32 {
        match &self.storage {
            EdgeIndexStorage::Empty => 0,
            EdgeIndexStorage::One(_) => 1,
            EdgeIndexStorage::Many(many) => many.distinct_observations,
        }
    }

    /// Distinct observations under this key that hold at least one bare base-to-base edge.
    #[inline]
    pub(crate) fn exact_base_observation_count(&self) -> u32 {
        match &self.storage {
            EdgeIndexStorage::Empty => 0,
            EdgeIndexStorage::One(entry) => u32::from(Self::entry_is_base(*entry)),
            EdgeIndexStorage::Many(many) => many.exact_base_observation_count,
        }
    }

    /// True if any entry under this key involves a Call or deeper stack rather than bare base ends.
    #[inline]
    pub(crate) fn has_non_base_entries(&self) -> bool {
        match &self.storage {
            EdgeIndexStorage::Empty => false,
            EdgeIndexStorage::One(entry) => !Self::entry_is_base(*entry),
            EdgeIndexStorage::Many(many) => many.non_base_entries > 0,
        }
    }

    /// Pack `(ObservationId, EdgeId, is_base_exact)` into a compact 12-byte `EdgeEntry`.
    #[inline]
    fn pack_entry(observation_id: ObservationId, edge_id: EdgeId, is_base_exact: bool) -> EdgeEntry {

        // Pack the 63-bit edge ID plus `is_base_exact` into two `u32` halves alongside `observation_id`.
        debug_assert!(observation_id <= u32::MAX as u64, "ObservationId exceeded u32 range");
        debug_assert!((edge_id >> 63) == 0, "EdgeId exceeded 63-bit range");
        let base_bit = if is_base_exact { BASE_EXACT_HI_BIT } else { 0 };
        EdgeEntry {
            observation_id: observation_id as u32,
            edge_id_lo: edge_id as u32,
            edge_id_hi: ((edge_id >> 32) as u32) | base_bit,
        }
    }

    /// Unpack an `EdgeEntry` back into `(ObservationId, EdgeId, is_base_exact)`.
    #[inline]
    fn unpack_entry(entry: EdgeEntry) -> (ObservationId, EdgeId, bool) {
        (entry.observation_id as ObservationId, Self::entry_edge_id(entry), Self::entry_is_base(entry))
    }

    /// Extract the 63-bit `EdgeId` from an `EdgeEntry`.
    #[inline]
    fn entry_edge_id(entry: EdgeEntry) -> EdgeId {
        let hi = (entry.edge_id_hi & !BASE_EXACT_HI_BIT) as u64;
        (hi << 32) | (entry.edge_id_lo as u64)
    }

    /// Extract the `is_base_exact` flag from an `EdgeEntry`.
    #[inline]
    fn entry_is_base(entry: EdgeEntry) -> bool {
        (entry.edge_id_hi & BASE_EXACT_HI_BIT) != 0
    }

    /// Find the insertion index that preserves non-decreasing `ObservationId` order.
    fn find_insert_position(entries: &VecDeque<EdgeEntry>, obs_u32: u32) -> usize {

        // Common case: new observations arrive monotonically and append directly to the back.
        if entries.back().map_or(true, |last| last.observation_id <= obs_u32) {
            return entries.len();
        }

        // Rare out-of-order case (e.g. prior-frame edge lifting): walk back to the right slot.
        let mut idx = entries.len();
        while idx > 0 && entries[idx - 1].observation_id > obs_u32 {
            idx -= 1;
        }
        idx
    }

    /// True iff `entries` already holds an entry for `obs_u32` immediately adjacent to `pivot`.
    #[inline]
    fn has_observation_adjacent(entries: &VecDeque<EdgeEntry>, obs_u32: u32, pivot: usize) -> bool {
        let left_matches = pivot > 0 && entries[pivot - 1].observation_id == obs_u32;
        let right_matches = pivot < entries.len() && entries[pivot].observation_id == obs_u32;
        left_matches || right_matches
    }

    /// True iff `entries` currently contains a base-exact entry for `obs_u32` around `pivot`.
    fn has_base_edge_for_observation(entries: &VecDeque<EdgeEntry>, obs_u32: u32, pivot: usize) -> bool {
        Self::has_base_edge_left(entries, obs_u32, pivot) || Self::has_base_edge_right(entries, obs_u32, pivot)
    }

    /// Scan left from `pivot` through contiguous entries sharing `obs_u32` for a base-exact edge.
    fn has_base_edge_left(entries: &VecDeque<EdgeEntry>, obs_u32: u32, pivot: usize) -> bool {

        // Walk backward while entries still belong to `obs_u32`.
        let mut left = pivot;
        while left > 0 && entries[left - 1].observation_id == obs_u32 {
            left -= 1;
            if Self::entry_is_base(entries[left]) { return true; }
        }
        false
    }

    /// Scan right from `pivot` through contiguous entries sharing `obs_u32` for a base-exact edge.
    fn has_base_edge_right(entries: &VecDeque<EdgeEntry>, obs_u32: u32, pivot: usize) -> bool {

        // Walk forward while entries still belong to `obs_u32`.
        let mut right = pivot;
        while right < entries.len() && entries[right].observation_id == obs_u32 {
            if Self::entry_is_base(entries[right]) { return true; }
            right += 1;
        }
        false
    }

    /// True iff the oldest entry at the front belongs to `obs_u32`.
    #[inline]
    fn starts_with_observation(entries: &VecDeque<EdgeEntry>, obs_u32: u32) -> bool {
        entries.front().map_or(false, |entry| entry.observation_id == obs_u32)
    }

    /// Pop all contiguous entries for `obs_u32` from the front; returns `(removed_any, removed_base)`.
    fn pop_front_observation(many: &mut EdgeIndexMany, obs_u32: u32) -> (bool, bool) {

        // Drain every front entry belonging to `obs_u32` and update counters in one pass.
        let mut removed_any = false;
        let mut removed_base = false;
        while let Some(&entry) = many.entries.front() {
            if entry.observation_id != obs_u32 { break; }
            many.entries.pop_front();
            removed_any = true;
            if Self::entry_is_base(entry) {
                removed_base = true;
            }
            else {
                many.non_base_entries -= 1;
            }
        }
        (removed_any, removed_base)
    }

    /// Filter out all entries for `obs_u32` anywhere in `many`; returns `(removed_any, removed_base)`.
    fn retain_excluding_observation(many: &mut EdgeIndexMany, obs_u32: u32) -> (bool, bool) {

        // Retain all entries from other observations while tracking removed base and non-base counts.
        let mut removed_any = false;
        let mut removed_base = false;
        many.entries.retain(|&entry| {
            if entry.observation_id != obs_u32 { return true; }
            removed_any = true;
            if Self::entry_is_base(entry) {
                removed_base = true;
            }
            else {
                many.non_base_entries -= 1;
            }
            false
        });
        (removed_any, removed_base)
    }
}
