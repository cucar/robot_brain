/// Per-`RelationId` summary index stored inside `Neuron.relation_index`.
///
/// Tracks each distinct observation containing a given `RelationId` in non-decreasing
/// `ObservationId` order alongside running `with_sum` and `without_count` counters so
/// steady-state `Neuron::count_inside_beside` queries return in O(1) without scanning `history`.

use std::collections::VecDeque;

use crate::types::ObservationId;

/// Aggregated inside-relation hit/miss summary for one `RelationId` across `Neuron.history`.
#[derive(Clone, Debug, Default)]
pub struct RelationIndexData {
    /// Distinct `(observation_id, score_sum)` entries in strictly increasing `ObservationId` order.
    entries: VecDeque<(ObservationId, f32)>,
    /// Sum of `score_sum` across all entries where `score_sum > 0.0` (stored in `f64` to avoid drift).
    with_sum: f64,
    /// Number of distinct observations where `score_sum <= 0.0` (missed observations).
    without_count: u32,
}

impl RelationIndexData {
    /// Number of distinct observations currently holding an entry for this relation.
    #[inline]
    pub(crate) fn observation_count(&self) -> usize {
        self.entries.len()
    }

    /// Total `with` score across all observations in `entries` with a positive summed score.
    #[inline]
    pub(crate) fn with_sum(&self) -> f32 {
        self.with_sum as f32
    }

    /// Number of observations in `entries` with zero summed score (`without`).
    #[inline]
    pub(crate) fn without_count(&self) -> u32 {
        self.without_count
    }

    /// True when no observations remain under this relation.
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Record one `(observation_id, score)` hit or miss, aggregating into an existing entry for
    /// `observation_id` (multi-lap Calls or live Call extensions) and updating summary counters.
    pub(crate) fn record_score(&mut self, observation_id: ObservationId, score: f32) {

        // Fast path: most records arrive for the latest observation at the back of the deque.
        if let Some(last) = self.entries.back_mut().filter(|entry| entry.0 == observation_id) {
            let old_sum = last.1;
            let new_sum = old_sum + score;
            last.1 = new_sum;
            self.apply_score_delta(old_sum, new_sum);
            return;
        }
        if self.entries.back().map_or(true, |entry| entry.0 < observation_id) {
            self.entries.push_back((observation_id, score));
            self.add_new_observation_score(score);
            return;
        }

        // Rare out-of-order path (live extension on an earlier board Call): update or insert in order.
        self.record_score_out_of_order(observation_id, score);
    }

    /// Remove `observation_id` from this relation's summary (O(1) from the front for oldest eviction).
    pub(crate) fn remove_observation(&mut self, observation_id: ObservationId) {

        // Fast path: normal ring-buffer eviction always removes the oldest observation at the front.
        if self.entries.front().is_some_and(|entry| entry.0 == observation_id) {
            let (_, removed_score) = self.entries.pop_front().unwrap();
            self.subtract_removed_score(removed_score);
            return;
        }

        // Fallback: locate and remove `observation_id` anywhere in the deque.
        let Some(pos) = self.entries.iter().position(|entry| entry.0 == observation_id) else {
            return;
        };
        let (_, removed_score) = self.entries.remove(pos).unwrap();
        self.subtract_removed_score(removed_score);
    }

    /// Add summary contribution for a brand-new observation entry.
    #[inline]
    fn add_new_observation_score(&mut self, score: f32) {
        if score > 0.0 {
            self.with_sum += score as f64;
        } else {
            self.without_count += 1;
        }
    }

    /// Adjust `with_sum` and `without_count` when an existing observation's score changes from `old_sum` to `new_sum`.
    #[inline]
    fn apply_score_delta(&mut self, old_sum: f32, new_sum: f32) {

        // Transition between `without` (`<= 0.0`) and `with` (`> 0.0`) or adjust `with_sum` in place.
        if old_sum > 0.0 {
            self.with_sum += (new_sum as f64) - (old_sum as f64);
            return;
        }
        if new_sum > 0.0 {
            self.without_count -= 1;
            self.with_sum += new_sum as f64;
        }
    }

    /// Subtract summary contribution for an evicted observation and reset counters when empty.
    #[inline]
    fn subtract_removed_score(&mut self, removed_score: f32) {

        // Reset both counters cleanly once the last observation leaves so floating-point zero stays exact.
        if self.entries.is_empty() {
            self.with_sum = 0.0;
            self.without_count = 0;
            return;
        }
        if removed_score > 0.0 {
            self.with_sum -= removed_score as f64;
        } else {
            self.without_count -= 1;
        }
    }

    /// Walk backward from the end of `entries` to update or insert an earlier `observation_id` in order.
    fn record_score_out_of_order(&mut self, observation_id: ObservationId, score: f32) {

        // Search from the back since live board extensions touch recent observations.
        let mut idx = self.entries.len();
        while idx > 0 && self.entries[idx - 1].0 > observation_id {
            idx -= 1;
        }
        if idx > 0 && self.entries[idx - 1].0 == observation_id {
            let old_sum = self.entries[idx - 1].1;
            let new_sum = old_sum + score;
            self.entries[idx - 1].1 = new_sum;
            self.apply_score_delta(old_sum, new_sum);
            return;
        }
        self.entries.insert(idx, (observation_id, score));
        self.add_new_observation_score(score);
    }
}
