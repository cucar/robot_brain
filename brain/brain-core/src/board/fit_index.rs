use std::collections::BTreeSet;

use rustc_hash::{FxHashMap, FxHashSet};

use super::fit::Fit;
use super::fit_rank::FitRank;
use crate::types::*;

/// Deduplication key `(interneuron_id, sorted_activation_ids)` for an indexed new-Call fit.
pub(super) type FitKey = (NeuronId, Vec<ActivationId>);

/// Ephemeral candidate pool and secondary index used inside one Phase-3 new-Call election wave.
///
/// Created at the start of `Board::elect_new_calls` and dropped once all winners are placed;
/// stores candidate `Fit`s alongside `FitId` lookups by rank (`by_rank`), deduplication key (`by_key`),
/// activation (`by_activation`), and matched edge (`by_edge`).
#[derive(Clone, Debug, Default)]
pub(super) struct FitIndex {
    next_fit_id: FitId,
    fits: FxHashMap<FitId, Fit>,
    by_rank: BTreeSet<FitRank>,
    rank_by_id: FxHashMap<FitId, FitRank>,
    key_by_id: FxHashMap<FitId, FitKey>,
    by_key: FxHashMap<FitKey, FitId>,
    by_activation: FxHashMap<ActivationId, Vec<FitId>>,
    by_edge: FxHashMap<EdgeId, Vec<FitId>>,
}

impl FitIndex {
    /// Insert every eligible `Fit` in `fits`, deduplicating by key to keep the highest-ranked version.
    pub(super) fn insert_all(&mut self, fits: Vec<Fit>) {
        for fit in fits {
            self.insert(fit);
        }
    }

    /// Insert a single eligible `Fit`, replacing any weaker fit sharing its deduplication key.
    fn insert(&mut self, fit: Fit) {

        // Ignore ineligible fits and check deduplication against any existing same-key fit.
        if !fit.is_eligible() { return; }
        let fit_id = self.next_fit_id;
        let rank = FitRank::from_fit(&fit, fit_id);
        let key = fit.dedup_key();
        let Some(replace_id) = self.dedup_action(&key, &rank) else { return; };
        if let Some(old_id) = replace_id {
            self.remove(old_id);
        }
        self.next_fit_id += 1;

        // Register `fit_id` in all secondary indexes and store `fit`.
        self.index_activations(fit_id, &fit);
        self.index_edges(fit_id, &fit);
        self.by_key.insert(key.clone(), fit_id);
        self.key_by_id.insert(fit_id, key);
        self.by_rank.insert(rank);
        self.rank_by_id.insert(fit_id, rank);
        self.fits.insert(fit_id, fit);
    }

    /// Decide whether a fit with `(key, rank)` should be inserted:
    /// - `None`: an equal or better live fit already holds `key` (skip).
    /// - `Some(None)`: `key` is free (insert directly).
    /// - `Some(Some(old_id))`: incoming `rank` strictly beats `old_id` (remove `old_id`, then insert).
    fn dedup_action(&self, key: &FitKey, rank: &FitRank) -> Option<Option<FitId>> {

        // Allow direct insertion when no live fit currently holds `key`.
        let Some(&existing_id) = self.by_key.get(key) else { return Some(None); };

        // Keep the existing fit unless the incoming fit strictly improves its score key.
        let existing_rank = self.rank_by_id[&existing_id];
        if rank.score_key() <= existing_rank.score_key() { return None; }
        Some(Some(existing_id))
    }

    /// Register `fit_id` in `by_activation` for every covered slot in `fit.slots`.
    fn index_activations(&mut self, fit_id: FitId, fit: &Fit) {

        // Index every slot activation in `fit.slots`.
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

    /// Remove and return the highest-ranked live `Fit`, if any.
    pub(super) fn pop_best(&mut self) -> Option<Fit> {
        let best_id = self.by_rank.last().map(|rank| rank.fit_id.0)?;
        self.remove(best_id)
    }

    /// Remove and return every live `Fit` touching any activation in `activations` or edge in `edges`,
    /// ordered deterministically by `FitId`.
    pub(super) fn remove_affected(&mut self, activations: &[ActivationId], edges: &[EdgeId]) -> Vec<Fit> {

        // Query affected IDs in deterministic order and remove each from the pool.
        let affected_ids = self.affected_fit_ids(activations, edges);
        let mut removed = Vec::with_capacity(affected_ids.len());
        for fit_id in affected_ids {
            if let Some(fit) = self.remove(fit_id) {
                removed.push(fit);
            }
        }
        removed
    }

    /// Return all distinct `FitId`s depending on any activation in `activations` or edge in `edges`,
    /// sorted in deterministic `FitId` order.
    fn affected_fit_ids(&self, activations: &[ActivationId], edges: &[EdgeId]) -> Vec<FitId> {

        // Fast path when no live fits are currently indexed.
        if self.rank_by_id.is_empty() { return Vec::new(); }

        // Gather unique affected fit IDs from both inverted indexes and sort deterministically.
        let mut affected_set: FxHashSet<FitId> = FxHashSet::default();
        self.collect_activation_fits(activations, &mut affected_set);
        self.collect_edge_fits(edges, &mut affected_set);
        let mut affected_ids: Vec<FitId> = affected_set.into_iter().collect();
        affected_ids.sort_unstable();
        affected_ids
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

    /// Remove `fit_id` from storage and all secondary indexes, returning its `Fit`.
    fn remove(&mut self, fit_id: FitId) -> Option<Fit> {

        // Remove the stored `Fit` and drop its rank and deduplication entries.
        let fit = self.fits.remove(&fit_id)?;
        if let Some(rank) = self.rank_by_id.remove(&fit_id) {
            self.by_rank.remove(&rank);
        }
        if let Some(key) = self.key_by_id.remove(&fit_id) {
            self.by_key.remove(&key);
        }

        // Clean up the activation and edge inverted indexes.
        self.unindex_activations(fit_id, &fit);
        self.unindex_edges(fit_id, &fit);
        Some(fit)
    }

    /// Remove `fit_id` from `by_activation` for every covered slot in `fit.slots`.
    fn unindex_activations(&mut self, fit_id: FitId, fit: &Fit) {

        // Unindex every slot activation in `fit.slots`.
        for &(activation_id, _, _) in &fit.slots {
            Self::remove_from_bucket(&mut self.by_activation, activation_id, fit_id);
        }
    }

    /// Remove `fit_id` from `by_edge` for every matched edge of `fit`.
    fn unindex_edges(&mut self, fit_id: FitId, fit: &Fit) {

        // Unindex each matched edge from `by_edge`.
        for &(edge_id, _, _) in &fit.matched_edges {
            Self::remove_from_bucket(&mut self.by_edge, edge_id, fit_id);
        }
    }

    /// Remove `fit_id` from one inverted-index bucket and drop the bucket if it becomes empty.
    fn remove_from_bucket<K: Eq + std::hash::Hash>(map: &mut FxHashMap<K, Vec<FitId>>, key: K, fit_id: FitId) {

        // Retain all other fit IDs in the bucket, then prune the map entry when empty.
        let Some(bucket) = map.get_mut(&key) else { return; };
        bucket.retain(|&id| id != fit_id);
        if bucket.is_empty() {
            map.remove(&key);
        }
    }
}
