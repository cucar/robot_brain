use std::cmp::Reverse;

use super::fit::Fit;
use crate::types::*;

/// Strict total-order ranking key for a new-Call `Fit` indexed inside `FitIndex`.
///
/// Ordered so `BTreeSet::last` returns the highest-priority fit first:
/// 1. Higher net savings (`matches - misses`),
/// 2. Fewer misses / lower error,
/// 3. Same-channel tie-breaker (`true` before `false`),
/// 4. Lower `interneuron_id`,
/// 5. Lower `min_activation_id`,
/// 6. Lower `fit_id` (final unique tie-breaker so distinct fits never collide).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct FitRank {
    net_micros: i64,
    neg_miss_micros: i64,
    same_channel: bool,
    interneuron_id: Reverse<NeuronId>,
    min_activation_id: Reverse<ActivationId>,
    pub(super) fit_id: Reverse<FitId>,
}

impl FitRank {
    /// Build a `FitRank` from a brand-new Call `fit` and its unique `fit_id`.
    pub(super) fn from_fit(fit: &Fit, fit_id: FitId) -> Self {

        // Quantize float scores to micro-units (`1e-6`) for an exact, transitive total order.
        let net_micros = (fit.net_savings() * 1_000_000.0).round() as i64;
        let neg_miss_micros = -((fit.misses * 1_000_000.0).round() as i64);

        // TODO: same-channel tie-breaking may be an area of experimentation (e.g., whether cross-channel fits should compete equally).
        let same_channel = fit.same_channel;

        // Pack deterministic tie-breakers with `Reverse` so lower IDs sort last for `BTreeSet::last`.
        FitRank {
            net_micros,
            neg_miss_micros,
            same_channel,
            interneuron_id: Reverse(fit.interneuron_id),
            min_activation_id: Reverse(fit.min_activation_id()),
            fit_id: Reverse(fit_id),
        }
    }

    /// Return the ranking tuple without `fit_id` so two fits sharing a dedup key can be compared.
    pub(super) fn score_key(&self) -> (i64, i64, bool, Reverse<NeuronId>, Reverse<ActivationId>) {

        // Compare all priority fields except the unique `fit_id` tie-breaker.
        (
            self.net_micros,
            self.neg_miss_micros,
            self.same_channel,
            self.interneuron_id,
            self.min_activation_id,
        )
    }
}
