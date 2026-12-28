use std::sync::Arc;

use crate::dictionary::Function;
use crate::types::*;

/// One scored candidate new-Call fit on the active board.
#[derive(Clone, Debug)]
pub(super) struct Fit {
    pub interneuron_id: NeuronId,
    /// Function definition backing this candidate fit (moved onto the Call `Activation` if elected).
    pub function: Arc<Function>,
    /// Ordered child `(ActivationId, PhaseId, lap)` slots to cover.
    pub slots: Vec<(ActivationId, PhaseId, u32)>,
    /// Matched active board edges `(EdgeId, RelationId, error)` (every `error < 0.5`).
    pub matched_edges: Vec<(EdgeId, RelationId, f32)>,
    /// Total hit score `Σ(1 - error)`.
    pub matches: f32,
    /// Total miss score `Σ(error) + unmatched_count`.
    pub misses: f32,
    /// Whether all covered activations belong to a single channel (optional same-channel tie-break toggle).
    pub same_channel: bool,
}

impl Fit {
    /// Net savings (`matches - misses`) of this fit.
    #[inline]
    pub(super) fn net_savings(&self) -> f32 {
        self.matches - self.misses
    }

    /// Strict majority match: `matches > misses` (`net_savings > 0`) with at least one matched edge.
    #[inline]
    pub(super) fn is_eligible(&self) -> bool {
        self.matches > self.misses + 1e-6 && !self.matched_edges.is_empty()
    }

    /// Lowest `ActivationId` among `self.slots`, used as a deterministic tie-breaker.
    pub(super) fn min_activation_id(&self) -> ActivationId {
        self.slots.iter().map(|&(a, _, _)| a).min().unwrap_or(ActivationId::MAX)
    }

    /// Deduplication key `(interneuron_id, sorted_activation_ids)` for this fit.
    pub(super) fn dedup_key(&self) -> (NeuronId, Vec<ActivationId>) {
        let mut activations: Vec<ActivationId> = self.slots.iter().map(|&(a, _, _)| a).collect();
        activations.sort_unstable();
        (self.interneuron_id, activations)
    }
}
