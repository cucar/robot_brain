/// Per-`(holder_phase, offset_t)` reward outcome tallies indexed on a `Neuron`.

use rustc_hash::FxHashMap;

use crate::core::Offset;
use crate::storage::{OutcomeTally, OutcomeTarget};
use crate::types::PhaseId;

/// Lookup key into `Neuron.outcome_index`: `(holder_phase, temporal_offset)`.
pub type OutcomeIndexKey = (PhaseId, i32);

/// Running reward tallies for every `(OutcomeTarget, Offset)` recorded under one `(holder_phase, offset_t)`.
///
/// Tracks `non_zero_count` alongside `(count, total, abs_total)` so sums reset cleanly to exact `0.0`
/// whenever all remaining outcomes for a target carry zero reward.
#[derive(Clone, Debug, Default)]
pub struct OutcomeIndexData {
    tallies: FxHashMap<(OutcomeTarget, Offset), (u32, u32, f64, f64)>,
}

impl OutcomeIndexData {
    /// Whether no outcome tallies remain under this `(holder_phase, offset_t)` key.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tallies.is_empty()
    }

    /// Add one newly recorded outcome `(target, offset, reward)` into its running tally.
    pub fn record(&mut self, target: OutcomeTarget, offset: Offset, reward: f64) {

        // Increment total observation count and accumulate non-zero reward sums.
        let entry = self.tallies.entry((target, offset)).or_insert((0, 0, 0.0, 0.0));
        entry.0 += 1;
        if reward != 0.0 {
            entry.1 += 1;
            entry.2 += reward;
            entry.3 += reward.abs();
        }
    }

    /// Adjust an existing outcome's running tally when its reward changes from `old_reward` to `new_reward`.
    pub fn update_reward(&mut self, target: OutcomeTarget, offset: &Offset, old_reward: f64, new_reward: f64) {

        // Look up the existing target entry; skip if absent.
        let Some(entry) = self.tallies.get_mut(&(target, offset.clone())) else {
            return;
        };

        // Remove the old reward contribution if it was non-zero.
        if old_reward != 0.0 {
            entry.1 = entry.1.saturating_sub(1);
            entry.2 -= old_reward;
            entry.3 -= old_reward.abs();
        }

        // Add the updated reward contribution if it is non-zero, or reset exact zero when none remain.
        if new_reward != 0.0 {
            entry.1 += 1;
            entry.2 += new_reward;
            entry.3 += new_reward.abs();
        } else if entry.1 == 0 {
            entry.2 = 0.0;
            entry.3 = 0.0;
        }
    }

    /// Remove one evicted outcome `(target, offset, reward)` from its running tally, pruning empty entries.
    pub fn remove(&mut self, target: OutcomeTarget, offset: &Offset, reward: f64) {

        // Look up the target entry and remove it outright if this was its last occurrence.
        let key = (target, offset.clone());
        let Some(entry) = self.tallies.get_mut(&key) else {
            return;
        };
        if entry.0 <= 1 {
            self.tallies.remove(&key);
            return;
        }

        // Decrement count and subtract any non-zero reward, resetting to exact `0.0` when none remain.
        entry.0 -= 1;
        if reward != 0.0 {
            entry.1 = entry.1.saturating_sub(1);
            entry.2 -= reward;
            entry.3 -= reward.abs();
        }
        if entry.1 == 0 {
            entry.2 = 0.0;
            entry.3 = 0.0;
        }
    }

    /// Materialize all indexed `OutcomeTally` entries for `holder_phase`.
    pub fn to_tallies(&self, holder_phase: PhaseId) -> Vec<OutcomeTally> {

        // Convert each `(target, offset)` tally entry into an `OutcomeTally` with non-negative `abs_total`.
        self.tallies
            .iter()
            .map(|((target, offset), &(count, _, total, abs_total))| OutcomeTally {
                holder_phase,
                target: *target,
                offset: offset.clone(),
                count,
                total,
                abs_total: abs_total.max(0.0),
            })
            .collect()
    }
}
