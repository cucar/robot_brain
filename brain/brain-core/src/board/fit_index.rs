use std::cmp::Reverse;
use std::collections::BTreeSet;

use rustc_hash::{FxHashMap, FxHashSet};

use super::fit::Fit;
use crate::types::*;

/// Deduplication key `(interneuron_id, sorted_activation_ids)` for an indexed new-Call fit.
pub(super) type FitKey = (NeuronId, Vec<ActivationId>);

/// Total-order priority key for `BTreeSet::last` (highest priority last):
/// `(net_micros, -miss_micros, same_channel, Reverse(interneuron_id), Reverse(sorted_activation_ids), Reverse(fit_id))`.
/// Because `(interneuron_id, sorted_activation_ids)` is unique across live fits, ranking never depends on `fit_id`.
type FitRankKey = (i64, i64, bool, Reverse<NeuronId>, Reverse<Vec<ActivationId>>, Reverse<FitId>);

/// Ephemeral candidate pool and secondary index used inside one Phase-3 new-Call election wave.
///
/// Created at the start of `Board::elect_new_calls` and dropped once all winners are placed;
/// stores candidate `Fit`s alongside `FitId` lookups by rank (`by_rank`), deduplication key (`by_key`),
/// and covered activation (`by_activation`).
#[derive(Clone, Debug, Default)]
pub(super) struct FitIndex {
    next_fit_id: FitId,
    fits: FxHashMap<FitId, Fit>,
    by_rank: BTreeSet<FitRankKey>,
    rank_by_id: FxHashMap<FitId, FitRankKey>,
    by_key: FxHashMap<FitKey, FitId>,
    by_activation: FxHashMap<ActivationId, Vec<FitId>>,
}

impl FitIndex {
    /// Insert a single eligible `Fit`, replacing any weaker fit sharing its deduplication key.
    pub(super) fn insert(&mut self, fit: Fit) {

        // Ignore ineligible fits and check deduplication against any existing same-key fit.
        if !fit.is_eligible() { return; }
        let fit_id = self.next_fit_id;
        let key = fit.dedup_key();
        let rank = Self::rank_key(&fit, &key.1, fit_id);
        let Some(replace_id) = self.dedup_action(&key, &rank) else { return; };
        if let Some(old_id) = replace_id {
            self.remove(old_id);
        }
        self.next_fit_id += 1;

        // Register `fit_id` in all secondary indexes and store `fit`.
        self.index_activations(fit_id, &fit);
        self.by_key.insert(key, fit_id);
        self.by_rank.insert(rank.clone());
        self.rank_by_id.insert(fit_id, rank);
        self.fits.insert(fit_id, fit);
    }

    /// Remove and return the highest-ranked live `Fit`, if any.
    pub(super) fn pop_best(&mut self) -> Option<Fit> {

        // Unwrap `Reverse(fit_id)` from the highest-ranked tuple in `by_rank`.
        let best_id = self.by_rank.last().map(|(_, _, _, _, _, Reverse(fit_id))| *fit_id)?;
        self.remove(best_id)
    }

    /// Remove and return every live `Fit` covering any activation in `covered_activations`,
    /// ordered deterministically by `FitId`.
    pub(super) fn remove_affected(&mut self, covered_activations: &[ActivationId]) -> Vec<Fit> {

        // Query affected IDs in deterministic order and remove each from the pool.
        let affected_ids = self.affected_fit_ids(covered_activations);
        let mut removed = Vec::with_capacity(affected_ids.len());
        for fit_id in affected_ids {
            if let Some(fit) = self.remove(fit_id) {
                removed.push(fit);
            }
        }
        removed
    }

    /// Build the exact total-order priority key for `fit`, its `sorted_activations`, and its `fit_id`.
    fn rank_key(fit: &Fit, sorted_activations: &[ActivationId], fit_id: FitId) -> FitRankKey {

        // Quantize float scores to micro-units (`1e-6`) for an exact, transitive total order.
        let net_micros = (fit.net_savings() * 1_000_000.0).round() as i64;
        let neg_miss_micros = -((fit.misses * 1_000_000.0).round() as i64);

        // TODO: same-channel tie-breaking may be an area of experimentation (e.g., whether cross-channel fits should compete equally).
        let same_channel = fit.same_channel;

        // Pack deterministic tie-breakers with `Reverse` so lower IDs sort last for `BTreeSet::last`.
        (
            net_micros,
            neg_miss_micros,
            same_channel,
            Reverse(fit.interneuron_id),
            Reverse(sorted_activations.to_vec()),
            Reverse(fit_id),
        )
    }

    /// Decide whether a fit with `(key, rank)` should be inserted:
    /// - `None`: an equal or better live fit already holds `key` (skip).
    /// - `Some(None)`: `key` is free (insert directly).
    /// - `Some(Some(old_id))`: incoming `rank` strictly beats `old_id` (remove `old_id`, then insert).
    fn dedup_action(&self, key: &FitKey, rank: &FitRankKey) -> Option<Option<FitId>> {

        // Allow direct insertion when no live fit currently holds `key`.
        let Some(&existing_id) = self.by_key.get(key) else { return Some(None); };

        // Keep the existing fit unless the incoming fit strictly improves its priority score.
        let existing_rank = &self.rank_by_id[&existing_id];
        if Self::score_key(rank) <= Self::score_key(existing_rank) { return None; }
        Some(Some(existing_id))
    }

    /// Return the score tuple for comparing two fits that already share the same `FitKey`.
    fn score_key(rank: &FitRankKey) -> (i64, i64, bool) {
        (rank.0, rank.1, rank.2)
    }

    /// Register `fit_id` in `by_activation` for every covered activation in `fit.covers`.
    fn index_activations(&mut self, fit_id: FitId, fit: &Fit) {

        // Index every covered activation in `fit.covers`.
        for &(activation_id, _, _) in &fit.covers {
            self.by_activation.entry(activation_id).or_default().push(fit_id);
        }
    }

    /// Return all distinct `FitId`s covering any activation in `covered_activations`, sorted by `FitId`.
    fn affected_fit_ids(&self, covered_activations: &[ActivationId]) -> Vec<FitId> {

        // Fast path when no live fits are currently indexed.
        if self.rank_by_id.is_empty() { return Vec::new(); }

        // Gather unique affected fit IDs from `by_activation` and sort deterministically.
        let mut affected_set: FxHashSet<FitId> = FxHashSet::default();
        for &activation_id in covered_activations {
            if let Some(bucket) = self.by_activation.get(&activation_id) {
                affected_set.extend(bucket.iter().copied());
            }
        }
        let mut affected_ids: Vec<FitId> = affected_set.into_iter().collect();
        affected_ids.sort_unstable();
        affected_ids
    }

    /// Remove `fit_id` from storage and all secondary indexes, returning its `Fit`.
    fn remove(&mut self, fit_id: FitId) -> Option<Fit> {

        // Remove the stored `Fit` and drop its rank and deduplication entries.
        let fit = self.fits.remove(&fit_id)?;
        if let Some(rank) = self.rank_by_id.remove(&fit_id) {
            self.by_rank.remove(&rank);

            // Unwrap `(Reverse(interneuron_id), Reverse(sorted_activations))` from `rank` to rebuild `FitKey` by move.
            let (_, _, _, Reverse(interneuron_id), Reverse(sorted_activations), _) = rank;
            self.by_key.remove(&(interneuron_id, sorted_activations));
        }

        // Clean up the activation inverted index.
        self.unindex_activations(fit_id, &fit);
        Some(fit)
    }

    /// Remove `fit_id` from `by_activation` for every covered activation in `fit.covers`.
    fn unindex_activations(&mut self, fit_id: FitId, fit: &Fit) {

        // Unindex every covered activation and prune buckets that become empty.
        for &(activation_id, _, _) in &fit.covers {
            let Some(bucket) = self.by_activation.get_mut(&activation_id) else { continue; };
            bucket.retain(|&id| id != fit_id);
            if bucket.is_empty() {
                self.by_activation.remove(&activation_id);
            }
        }
    }
}
