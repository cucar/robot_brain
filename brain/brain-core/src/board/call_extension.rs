use crate::types::*;

/// Proposed 1-neighbor extension of an existing live Call on the board.
#[derive(Clone, Debug)]
pub(super) struct CallExtension {
    pub call_id: ActivationId,
    pub neighbor_id: ActivationId,
    pub target_phase: PhaseId,
    pub lap: i32,
    /// Matched active boundary edges `(EdgeId, RelationId, error)` connecting `call_id` to `neighbor_id`.
    pub matched_edges: Vec<(EdgeId, RelationId, f32)>,
}

impl CallExtension {
    /// Total hit score `Σ(1 - error)` across `self.matched_edges`.
    pub(super) fn matches(&self) -> f32 {
        self.matched_edges.iter().map(|&(_, _, error)| 1.0 - error).sum()
    }

    /// Total miss score `Σ(error)` across `self.matched_edges`.
    pub(super) fn misses(&self) -> f32 {
        self.matched_edges.iter().map(|&(_, _, error)| error).sum()
    }

    /// Net savings (`matches - misses`) of this extension.
    pub(super) fn net_savings(&self) -> f32 {
        self.matches() - self.misses()
    }

    /// Add `(edge_id, relation_id, error)` to this extension, or replace an existing match for the same
    /// `relation_id` when `(error, edge_id)` is strictly better, keeping `matched_edges` ordered by `edge_id`.
    pub(super) fn add_or_replace_edge(&mut self, edge_id: EdgeId, relation_id: RelationId, error: f32) {

        // Append a brand-new relation match and keep `matched_edges` ordered by `edge_id`.
        let Some(existing) = self.matched_edges.iter_mut().find(|entry| entry.1 == relation_id) else {
            self.matched_edges.push((edge_id, relation_id, error));
            self.matched_edges.sort_by_key(|&(id, _, _)| id);
            return;
        };

        // Otherwise replace the existing match for `relation_id` only when `(error, edge_id)` is better.
        let is_better = error < existing.2 - 1e-6 || ((error - existing.2).abs() <= 1e-6 && edge_id < existing.0);
        if is_better {
            *existing = (edge_id, relation_id, error);
            self.matched_edges.sort_by_key(|&(id, _, _)| id);
        }
    }
}
