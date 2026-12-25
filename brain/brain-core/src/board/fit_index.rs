use std::collections::BTreeSet;

use rustc_hash::{FxHashMap, FxHashSet};

use super::fit::Fit;
use super::fit_rank::FitRank;
use crate::types::*;

/// Deduplication key `(interneuron_id, extend_call, sorted_activation_ids)` for an indexed fit.
pub(super) type FitKey = (NeuronId, Option<ActivationId>, Vec<ActivationId>);

/// Build the deduplication key for `fit`.
pub(super) fn fit_dedup_key(fit: &Fit) -> FitKey {
    let mut activations: Vec<ActivationId> = fit.slots.iter().map(|&(a, _, _)| a).collect();
    activations.sort_unstable();
    (fit.interneuron_id, fit.extend_call, activations)
}

/// Remove `fit_id` from one inverted-index bucket and drop the bucket if it becomes empty.
fn remove_from_bucket<K: Eq + std::hash::Hash>(map: &mut FxHashMap<K, Vec<FitId>>, key: K, fit_id: FitId) {

    // Retain all other fit IDs in the bucket, then prune the map entry when empty.
    let Some(bucket) = map.get_mut(&key) else {
        return;
    };
    bucket.retain(|&id| id != fit_id);
    if bucket.is_empty() {
        map.remove(&key);
    }
}

/// ID-only secondary index over `Board.fits`.
///
/// Stores no `Fit` objects and no pending work queues — only `FitId` lookups by rank (`by_rank`),
/// deduplication key (`by_key`), activation (`by_activation`), and matched edge (`by_edge`).
#[derive(Clone, Debug, Default)]
pub(super) struct FitIndex {
    by_rank: BTreeSet<FitRank>,
    rank_by_id: FxHashMap<FitId, FitRank>,
    key_by_id: FxHashMap<FitId, FitKey>,
    by_key: FxHashMap<FitKey, FitId>,
    by_activation: FxHashMap<ActivationId, Vec<FitId>>,
    by_edge: FxHashMap<EdgeId, Vec<FitId>>,
}

impl FitIndex {
    /// Decide whether a fit with `(key, rank)` should be inserted:
    /// - `None`: an equal or better live fit already holds `key` (skip).
    /// - `Some(None)`: `key` is free (insert directly).
    /// - `Some(Some(old_id))`: incoming `rank` strictly beats `old_id` (remove `old_id`, then insert).
    pub(super) fn dedup_action(&self, key: &FitKey, rank: &FitRank) -> Option<Option<FitId>> {

        // Allow direct insertion when no live fit currently holds `key`.
        let Some(&existing_id) = self.by_key.get(key) else {
            return Some(None);
        };

        // Keep the existing fit unless the incoming fit strictly improves its score key.
        let existing_rank = self.rank_by_id[&existing_id];
        if rank.score_key() <= existing_rank.score_key() {
            return None;
        }
        Some(Some(existing_id))
    }

    /// Register `fit_id` in all secondary indexes for `fit`.
    pub(super) fn insert(&mut self, fit_id: FitId, fit: &Fit, rank: FitRank, key: FitKey) {

        // Index rank, dedup key, activations, and matched edges for `fit_id`.
        self.index_activations(fit_id, fit);
        self.index_edges(fit_id, fit);
        self.by_key.insert(key.clone(), fit_id);
        self.key_by_id.insert(fit_id, key);
        self.by_rank.insert(rank);
        self.rank_by_id.insert(fit_id, rank);
    }

    /// Remove `fit_id` from all secondary indexes for `fit`.
    pub(super) fn remove(&mut self, fit_id: FitId, fit: &Fit) {

        // Drop rank and dedup key entries for `fit_id`.
        if let Some(rank) = self.rank_by_id.remove(&fit_id) {
            self.by_rank.remove(&rank);
        }
        if let Some(key) = self.key_by_id.remove(&fit_id) {
            self.by_key.remove(&key);
        }

        // Clean up the activation and edge inverted indexes.
        self.unindex_activations(fit_id, fit);
        self.unindex_edges(fit_id, fit);
    }

    /// Return the `FitId` of the highest-ranked live fit, if any.
    pub(super) fn best_fit_id(&self) -> Option<FitId> {
        self.by_rank.last().map(|rank| rank.fit_id.0)
    }

    /// Return all distinct `FitId`s depending on any activation in `activations` or edge in `edges`,
    /// sorted in deterministic `FitId` order.
    pub(super) fn affected_fit_ids(&self, activations: &[ActivationId], edges: &[EdgeId]) -> Vec<FitId> {

        // Fast path when no live fits are currently indexed.
        if self.rank_by_id.is_empty() {
            return Vec::new();
        }

        // Gather unique affected fit IDs from both inverted indexes and sort deterministically.
        let mut affected_set: FxHashSet<FitId> = FxHashSet::default();
        self.collect_activation_fits(activations, &mut affected_set);
        self.collect_edge_fits(edges, &mut affected_set);
        let mut affected_ids: Vec<FitId> = affected_set.into_iter().collect();
        affected_ids.sort_unstable();
        affected_ids
    }

    /// Clear all secondary index maps and rank ordering.
    pub(super) fn clear(&mut self) {

        // Drop every rank, dedup, activation, and edge index entry.
        self.by_rank.clear();
        self.rank_by_id.clear();
        self.key_by_id.clear();
        self.by_key.clear();
        self.by_activation.clear();
        self.by_edge.clear();
    }

    /// Register `fit_id` in `by_activation` for `fit.extend_call` and every covered slot.
    fn index_activations(&mut self, fit_id: FitId, fit: &Fit) {

        // Index the extended Call itself (if any) plus every slot activation in `fit.slots`.
        if let Some(call_id) = fit.extend_call {
            self.by_activation.entry(call_id).or_default().push(fit_id);
        }
        for &(activation_id, _, _) in &fit.slots {
            self.by_activation.entry(activation_id).or_default().push(fit_id);
        }
    }

    /// Register `fit_id` in `by_edge` for every matched edge of `fit`.
    fn index_edges(&mut self, fit_id: FitId, fit: &Fit) {

        // Add `fit_id` to each matched edge's inverted bucket.
        for &(edge_id, _, _) in &fit.matched_edges {
            self.by_edge.entry(edge_id).or_default().push(fit_id);
        }
    }

    /// Remove `fit_id` from `by_activation` for `fit.extend_call` and every covered slot.
    fn unindex_activations(&mut self, fit_id: FitId, fit: &Fit) {

        // Unindex the extended Call (if any) and every slot activation in `fit.slots`.
        if let Some(call_id) = fit.extend_call {
            remove_from_bucket(&mut self.by_activation, call_id, fit_id);
        }
        for &(activation_id, _, _) in &fit.slots {
            remove_from_bucket(&mut self.by_activation, activation_id, fit_id);
        }
    }

    /// Remove `fit_id` from `by_edge` for every matched edge of `fit`.
    fn unindex_edges(&mut self, fit_id: FitId, fit: &Fit) {

        // Unindex each matched edge from `by_edge`.
        for &(edge_id, _, _) in &fit.matched_edges {
            remove_from_bucket(&mut self.by_edge, edge_id, fit_id);
        }
    }

    /// Add all fit IDs indexed under `activations` into `out`.
    fn collect_activation_fits(&self, activations: &[ActivationId], out: &mut FxHashSet<FitId>) {

        // Union the inverted-index buckets for every affected activation.
        for &activation_id in activations {
            if let Some(bucket) = self.by_activation.get(&activation_id) {
                out.extend(bucket.iter().copied());
            }
        }
    }

    /// Add all fit IDs indexed under `edges` into `out`.
    fn collect_edge_fits(&self, edges: &[EdgeId], out: &mut FxHashSet<FitId>) {

        // Union the inverted-index buckets for every affected edge.
        for &edge_id in edges {
            if let Some(bucket) = self.by_edge.get(&edge_id) {
                out.extend(bucket.iter().copied());
            }
        }
    }
}
