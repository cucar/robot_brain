/// Per-`(holder_phase, offset_t)` consequence summaries indexed on a `Neuron`.

use rustc_hash::FxHashMap;

use crate::core::Offset;
use crate::storage::{ConsequenceSummary, ConsequenceTarget};
use crate::types::PhaseId;

/// Lookup key into `Neuron.consequence_index`: `(holder_phase, temporal_offset)`.
pub type ConsequenceIndexKey = (PhaseId, i32);

/// Running consequence summaries for every `(ConsequenceTarget, Offset)` recorded under one `(holder_phase, offset_t)`.
///
/// Tracks `non_zero_count` alongside `(count, total, abs_total)` so sums reset cleanly to exact `0.0`
/// whenever all remaining consequences for a target carry zero reward.
#[derive(Clone, Debug, Default)]
pub struct ConsequenceIndexData {
    summaries: FxHashMap<(ConsequenceTarget, Offset), (u32, u32, f64, f64)>,
}

impl ConsequenceIndexData {
    /// Whether no consequence summaries remain under this `(holder_phase, offset_t)` key.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.summaries.is_empty()
    }

    /// Add one newly recorded consequence `(target, offset, reward)` into its running summary.
    pub fn record(&mut self, target: ConsequenceTarget, offset: Offset, reward: f64) {

        // Increment total observation count and accumulate non-zero reward sums.
        let entry = self.summaries.entry((target, offset)).or_insert((0, 0, 0.0, 0.0));
        entry.0 += 1;
        if reward != 0.0 {
            entry.1 += 1;
            entry.2 += reward;
            entry.3 += reward.abs();
        }
    }

    /// Adjust an existing consequence's running summary when its reward changes from `old_reward` to `new_reward`.
    pub fn update_reward(&mut self, target: ConsequenceTarget, offset: &Offset, old_reward: f64, new_reward: f64) {

        // Look up the existing target entry; skip if absent.
        let Some(entry) = self.summaries.get_mut(&(target, offset.clone())) else { return; };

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
        }
        else if entry.1 == 0 {
            entry.2 = 0.0;
            entry.3 = 0.0;
        }
    }

    /// Remove one evicted consequence `(target, offset, reward)` from its running summary, pruning empty entries.
    pub fn remove(&mut self, target: ConsequenceTarget, offset: &Offset, reward: f64) {

        // Look up the target entry and remove it outright if this was its last occurrence.
        let key = (target, offset.clone());
        let Some(entry) = self.summaries.get_mut(&key) else { return; };
        if entry.0 <= 1 {
            self.summaries.remove(&key);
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

    /// Materialize all indexed `ConsequenceSummary` entries for `holder_phase`.
    pub fn to_summaries(&self, holder_phase: PhaseId) -> Vec<ConsequenceSummary> {

        // Convert each `(target, offset)` entry into a `ConsequenceSummary` with non-negative `abs_total`.
        self.summaries
            .iter()
            .map(|((target, offset), &(count, _, total, abs_total))| ConsequenceSummary {
                holder_phase,
                target: *target,
                offset: offset.clone(),
                count: count as f64,
                total,
                abs_total: abs_total.max(0.0),
            })
            .collect()
    }
}
