use crate::types::*;

/// One candidate fit scored on the active board.
#[derive(Clone, Debug)]
pub struct CandidateFit {
    pub interneuron_id: NeuronId,
    /// `Some(call_id)` when extending an existing live Call in place via Self-Stripping.
    pub extend_call: Option<ActivationId>,
    /// Ordered child `(ActId, PhaseId, lap)` slots to cover (or append to `extend_call`).
    pub slots: Vec<(ActivationId, PhaseId, u32)>,
    /// Matched active board edges `(EdgeId, RelationId, error)` (every `error < 0.5`).
    pub matched_edges: Vec<(EdgeId, RelationId, f32)>,
    /// Unmatched `RelationId`s in `FuncDef.relations` (recorded as `(relation_id, 0.0)` in `HistoryRow.inner`).
    pub missed_relation_ids: Vec<RelationId>,
    /// Total hit score `Σ(1 - error)`.
    pub matches: f32,
    /// Total miss score `Σ(error) + unmatched_count`.
    pub misses: f32,
    /// Whether all covered activations belong to a single channel (optional same-channel tie-break toggle).
    pub same_channel: bool,
}

impl CandidateFit {
    #[inline]
    pub fn net_savings(&self) -> f32 {
        self.matches - self.misses
    }

    /// Strict majority match: `matches > misses` (`net_savings > 0`).
    #[inline]
    pub fn is_eligible(&self) -> bool {
        self.matches > self.misses + 1e-6 && !self.matched_edges.is_empty()
    }

    pub fn min_activation_id(&self) -> ActivationId {
        self.slots.iter().map(|&(a, _, _)| a).min().unwrap_or(ActivationId::MAX)
    }

    /// Build `HistoryRow.inner` vector for this fit (`(relation_id, 1.0 - err)` for hits, `(relation_id, 0.0)` for misses).
    pub fn build_inner(&self) -> Vec<(RelationId, f32)> {
        let mut inner = Vec::with_capacity(self.matched_edges.len() + self.missed_relation_ids.len());
        for &(_, relation_id, err) in &self.matched_edges {
            inner.push((relation_id, 1.0 - err));
        }
        for &relation_id in &self.missed_relation_ids {
            inner.push((relation_id, 0.0));
        }
        inner
    }
}
