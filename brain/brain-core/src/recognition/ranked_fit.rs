use std::cmp::Ordering;

use super::candidate_fit::CandidateFit;
use crate::types::*;

/// Priority-queue wrapper for exact lazy Greedy Cover Election.
pub(super) struct RankedFit {
    pub(super) fit: CandidateFit,
    pub(super) same_channel_tiebreak: bool,
    pub(super) min_activation_id: ActivationId,
}

impl RankedFit {
    pub(super) fn new(fit: CandidateFit, same_channel_tiebreak: bool) -> Self {
        let min_activation_id = fit.min_activation_id();
        RankedFit { fit, same_channel_tiebreak, min_activation_id }
    }
}

impl PartialEq for RankedFit {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for RankedFit {}
impl PartialOrd for RankedFit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for RankedFit {
    fn cmp(&self, other: &Self) -> Ordering {
        // BinaryHeap pops the GREATEST element first:
        // 1. Higher net savings (`matches - misses`) wins
        let net_diff = self.fit.net_savings() - other.fit.net_savings();
        if net_diff.abs() > 1e-6 {
            return if net_diff > 0.0 { Ordering::Greater } else { Ordering::Less };
        }
        // 2. Fewer misses/errors wins
        let miss_diff = self.fit.misses - other.fit.misses;
        if miss_diff.abs() > 1e-6 {
            return if miss_diff < 0.0 { Ordering::Greater } else { Ordering::Less };
        }
        // 3. Optional `same_channel_tiebreak` (same-channel tie-break toggle)
        if self.same_channel_tiebreak && self.fit.same_channel != other.fit.same_channel {
            return self.fit.same_channel.cmp(&other.fit.same_channel);
        }
        // 4. Deterministic: lower `NeuronId`, `min_activation_id` wins (so reversed in max-heap)
        other
            .fit
            .interneuron_id
            .cmp(&self.fit.interneuron_id)
            .then_with(|| other.min_activation_id.cmp(&self.min_activation_id))
    }
}
