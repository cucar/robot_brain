/// Thread `Leave` (single-edit-per-interneuron-per-frame selection and parallel commit):
/// - Open thread (`K >= 2`): either end leaves if `inside + beside` worth `<= 0` or support `< 2.0`.
/// - Cycle (`K >= 2`): any relation leaves (lowest worth first), opening cleanly without renumbering.
/// - Sole relation (`K == 1`): leaves if support `< 3.0`, emptying `Function` and retiring the interneuron.
///
/// 100% column-dispatched with zero direct neuron access:
/// - Sole-relation (`K == 1`) drops commit in **1 op** (clear `function` + apply `ClearFor` index updates).
/// - Multi-relation (`K >= 2`) drops commit in **2 ops** (Op 1: drop + match `board_edges`; Op 2: apply
///   grouped `FunctionIndexUpdate`s).

use rustc_hash::{FxHashMap, FxHashSet};

use super::types::{FunctionReview, UpdateEvidence};
use crate::board::Edge;
use crate::dictionary::{Function, Relation};
use crate::storage::{FunctionEditEffects, FunctionIndexUpdate, LeaveCandidate, Neuron, Thalamus};
use crate::types::*;

/// One selected `Leave` edit: drop `drop_index` from `interneuron_id` (`sole_relation` set iff `K == 1`).
pub(super) struct LeaveDropEdit {
    pub(super) interneuron_id: NeuronId,
    pub(super) drop_index: usize,
    pub(super) sole_relation: Option<Relation>,
}

/// Per-neuron task payload for one parallel `Leave` drop op.
struct LeaveDropTask {
    clear_sole: bool,
    drop_index: Option<usize>,
    index_updates: Vec<FunctionIndexUpdate>,
}

/// Per-neuron output from a `K >= 2` `Leave` drop op.
struct LeaveDropOutput {
    interneuron_id: NeuronId,
    old_refs: Vec<NeuronId>,
    surviving_def: Option<Function>,
    function_matches: FunctionMatches,
}

impl Thalamus {
    /// Select at most one worst failing `LeaveDropEdit` per interneuron across `reviews` and claim
    /// those interneuron IDs so later priority edits (`Cut-Split`, `Inline-Merge`, `Join`) skip them.
    pub(super) fn select_leave_edits(
        &mut self,
        reviews: &[FunctionReview],
        evidence: &UpdateEvidence,
        claimed: &mut FxHashSet<NeuronId>,
    ) -> Vec<LeaveDropEdit> {

        // Find failing candidate indices per review in deterministic ascending interneuron order.
        let failing_reviews = Self::collect_failing_leave_reviews(reviews, evidence);
        if failing_reviews.is_empty() { return Vec::new(); }

        // Resolve exact tie-break supports in 1 op only when a multi-failing interneuron has a `fails_worth` check.
        let tie_supports = self.measure_leave_tie_break_supports(reviews, evidence, &failing_reviews);
        Self::build_leave_drop_edits(reviews, &failing_reviews, &tie_supports, claimed)
    }

    /// Collect `(review_index, failing_candidate_indices)` for every review with at least one failing relation.
    fn collect_failing_leave_reviews(
        reviews: &[FunctionReview],
        evidence: &UpdateEvidence,
    ) -> Vec<(usize, Vec<usize>)> {

        // Keep only reviews where at least one `LeaveCandidate` failed worth or lacked support.
        let mut failing = Vec::new();
        for (review_idx, review) in reviews.iter().enumerate() {
            let bad: Vec<usize> = review
                .leave_candidates
                .iter()
                .enumerate()
                .filter(|&(idx, candidate)| candidate.fails_worth || !evidence.leave_has_support[review_idx][idx])
                .map(|(idx, _)| idx)
                .collect();
            if !bad.is_empty() {
                failing.push((review_idx, bad));
            }
        }
        failing
    }

    /// Measure exact owner support in 1 batched op only for multi-failing reviews containing a `fails_worth` check.
    fn measure_leave_tie_break_supports(
        &mut self,
        reviews: &[FunctionReview],
        evidence: &UpdateEvidence,
        failing_reviews: &[(usize, Vec<usize>)],
    ) -> FxHashMap<(usize, usize), f32> {

        // Collect only `fails_worth` checks inside multi-failing reviews; `!fails_worth` already has exact support.
        let (mut support_map, pending_keys) =
            Self::collect_pending_tie_break_keys(reviews, evidence, failing_reviews);
        if pending_keys.is_empty() { return support_map; }

        // Dispatch exact owner-support queries in one parallel op and file results by `(review_idx, cand_idx)`.
        let queries: Vec<(&Relation, Option<NeuronId>, Option<f32>)> = pending_keys
            .iter()
            .map(|&(review_idx, cand_idx)| {
                let candidate = &reviews[review_idx].leave_candidates[cand_idx];
                (&candidate.relation, Some(candidate.interneuron_id), None)
            })
            .collect();
        let measured = self.measure_relations_owner_supports(&queries);
        for (key, support) in pending_keys.into_iter().zip(measured) {
            support_map.insert(key, support);
        }
        support_map
    }

    /// Collect known tie-break supports and `(review_idx, cand_idx)` keys still needing exact owner support.
    fn collect_pending_tie_break_keys(
        reviews: &[FunctionReview],
        evidence: &UpdateEvidence,
        failing_reviews: &[(usize, Vec<usize>)],
    ) -> (FxHashMap<(usize, usize), f32>, Vec<(usize, usize)>) {

        // Inspect only multi-failing reviews (single-failure reviews need no tie-break).
        let mut support_map = FxHashMap::default();
        let mut pending_keys = Vec::new();
        for (review_idx, indices) in failing_reviews {
            if indices.len() <= 1 { continue; }
            Self::partition_tie_break_indices(*review_idx, reviews, evidence, indices, &mut support_map, &mut pending_keys);
        }
        (support_map, pending_keys)
    }

    /// Partition one multi-failing review's failing indices into already-known vs needing exact owner support.
    fn partition_tie_break_indices(
        review_idx: usize,
        reviews: &[FunctionReview],
        evidence: &UpdateEvidence,
        indices: &[usize],
        support_map: &mut FxHashMap<(usize, usize), f32>,
        pending_keys: &mut Vec<(usize, usize)>,
    ) {

        // Checks that failed support (not worth) already have exact support in `evidence.leave_side_support`.
        for &cand_idx in indices {
            if reviews[review_idx].leave_candidates[cand_idx].fails_worth {
                pending_keys.push((review_idx, cand_idx));
            }
            else {
                support_map.insert((review_idx, cand_idx), evidence.leave_side_support[review_idx][cand_idx]);
            }
        }
    }

    /// Build `LeaveDropEdit` for each failing review and mark its interneuron ID as claimed.
    fn build_leave_drop_edits(
        reviews: &[FunctionReview],
        failing_reviews: &[(usize, Vec<usize>)],
        tie_supports: &FxHashMap<(usize, usize), f32>,
        claimed: &mut FxHashSet<NeuronId>,
    ) -> Vec<LeaveDropEdit> {

        // Pick the worst failing relation per interneuron deterministically in ascending review order.
        let mut edits = Vec::with_capacity(failing_reviews.len());
        for (review_idx, indices) in failing_reviews {
            let candidates = &reviews[*review_idx].leave_candidates;
            let first = &candidates[indices[0]];
            let is_sole = first.min_support > 2.5;
            let drop_index = if is_sole || indices.len() == 1 {
                first.relation_no
            }
            else {
                Self::pick_worst_leave_relation(*review_idx, candidates, indices, tie_supports)
            };
            claimed.insert(first.interneuron_id);
            edits.push(LeaveDropEdit {
                interneuron_id: first.interneuron_id,
                drop_index,
                sole_relation: is_sole.then(|| first.relation.clone()),
            });
        }
        edits
    }

    /// Pick the worst `relation_no` among multiple failing checks on the same interneuron.
    fn pick_worst_leave_relation(
        review_idx: usize,
        candidates: &[LeaveCandidate],
        indices: &[usize],
        tie_supports: &FxHashMap<(usize, usize), f32>,
    ) -> usize {

        // Rank by lowest worth, then lowest exact support, then earliest relation index.
        let mut worst: Option<(usize, f32, f32)> = None;
        for &cand_idx in indices {
            let candidate = &candidates[cand_idx];
            let support = tie_supports.get(&(review_idx, cand_idx)).copied().unwrap_or(0.0);
            if Self::is_worse_leave_candidate(worst, candidate.relation_no, candidate.worth, support) {
                worst = Some((candidate.relation_no, candidate.worth, support));
            }
        }
        worst.expect("failing indices non-empty").0
    }

    /// True when `(relation_no, worth, support)` ranks worse than `worst` (lower worth, lower support, earlier index).
    #[inline]
    fn is_worse_leave_candidate(
        worst: Option<(usize, f32, f32)>,
        relation_no: usize,
        worth: f32,
        support: f32,
    ) -> bool {
        let Some((best_index, best_worth, best_support)) = worst else { return true; };
        worth < best_worth - FLOAT_EPS
            || ((worth - best_worth).abs() <= FLOAT_EPS
                && (support < best_support - FLOAT_EPS
                    || ((support - best_support).abs() <= FLOAT_EPS && relation_no < best_index)))
    }

    /// Commit all selected `LeaveDropEdit`s in parallel (`1` op for sole-relation clears + multi-relation drops,
    /// plus `1` op for `FunctionIndexUpdate`s only when at least one `K >= 2` function dropped a relation).
    pub(super) fn commit_leave_edits(
        &mut self,
        edits: Vec<LeaveDropEdit>,
        board_edges: &[&Edge],
        effects: &mut FunctionEditEffects,
    ) {

        // Op 1: clear `K == 1` functions (with their `ClearFor` index updates) and drop `K >= 2` relations.
        if edits.is_empty() { return; }
        let mut matches_by_id: FxHashMap<NeuronId, FunctionMatches> = FxHashMap::default();
        let mutated_ids: Vec<NeuronId> = edits.iter().map(|edit| edit.interneuron_id).collect();
        let tasks = self.build_leave_drop_tasks(edits, effects, &mut matches_by_id);
        let raw_outputs = self.dispatch(tasks, |neuron, task| Self::run_leave_drop_task(neuron, task, board_edges));

        // Process `K >= 2` outputs and apply their grouped `FunctionIndexUpdate`s in Op 2 if non-empty.
        let pending_updates = self.collect_leave_drop_outputs(raw_outputs, effects, &mut matches_by_id);
        if !pending_updates.is_empty() {
            self.apply_function_index_updates(pending_updates);
        }
        effects
            .function_matches
            .extend(mutated_ids.into_iter().filter_map(|id| matches_by_id.remove(&id)));
    }

    /// Build `LeaveDropTask` buckets combining `K == 1` clears, `K == 1` `ClearFor` updates, and `K >= 2` drops.
    fn build_leave_drop_tasks(
        &mut self,
        edits: Vec<LeaveDropEdit>,
        effects: &mut FunctionEditEffects,
        matches_by_id: &mut FxHashMap<NeuronId, FunctionMatches>,
    ) -> Vec<(NeuronId, LeaveDropTask)> {

        // Record mutated/retired IDs in deterministic ascending order and bucket each neuron's Op-1 work.
        let mut tasks: Vec<(NeuronId, LeaveDropTask)> = Vec::new();
        let mut index_of: FxHashMap<NeuronId, usize> = FxHashMap::default();
        for edit in edits {
            effects.mutated.push(edit.interneuron_id);
            if let Some(sole_relation) = edit.sole_relation {
                self.enqueue_sole_leave_clear(
                    edit.interneuron_id,
                    &sole_relation,
                    effects,
                    matches_by_id,
                    &mut tasks,
                    &mut index_of,
                );
                continue;
            }
            if let Some(task) = self.get_or_insert_leave_task(edit.interneuron_id, &mut tasks, &mut index_of) {
                task.drop_index = Some(edit.drop_index);
            }
        }
        tasks
    }

    /// Enqueue clearing a sole-relation (`K == 1`) interneuron together with its known `ClearFor` updates.
    fn enqueue_sole_leave_clear(
        &mut self,
        interneuron_id: NeuronId,
        sole_relation: &Relation,
        effects: &mut FunctionEditEffects,
        matches_by_id: &mut FxHashMap<NeuronId, FunctionMatches>,
        tasks: &mut Vec<(NeuronId, LeaveDropTask)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Mark retired in `Registry` & `effects` and emit `ClearFor` updates onto all referenced neurons in Op 1.
        self.registry.set_has_function(interneuron_id, false);
        effects.retired.push(interneuron_id);
        matches_by_id.insert(
            interneuron_id,
            FunctionMatches { interneuron_id, function: None, matches: Vec::new() },
        );
        if let Some(task) = self.get_or_insert_leave_task(interneuron_id, tasks, index_of) {
            task.clear_sole = true;
        }
        for frame in sole_relation.end_a.iter().chain(sole_relation.end_b.iter()) {
            if let Some(task) = self.get_or_insert_leave_task(frame.neuron_id, tasks, index_of) {
                task.index_updates.push(FunctionIndexUpdate::ClearFor(interneuron_id));
            }
        }
    }

    /// Return a mutable reference to `target_id`'s `LeaveDropTask`, allocating one if missing.
    fn get_or_insert_leave_task<'a>(
        &self,
        target_id: NeuronId,
        tasks: &'a mut Vec<(NeuronId, LeaveDropTask)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) -> Option<&'a mut LeaveDropTask> {

        // Skip missing neurons and look up or push `target_id`'s bucket.
        if !self.registry.contains(target_id) { return None; }
        let pos = if let Some(&existing) = index_of.get(&target_id) {
            existing
        }
        else {
            let new_pos = tasks.len();
            index_of.insert(target_id, new_pos);
            tasks.push((
                target_id,
                LeaveDropTask { clear_sole: false, drop_index: None, index_updates: Vec::new() },
            ));
            new_pos
        };
        Some(&mut tasks[pos].1)
    }

    /// Execute one neuron's `LeaveDropTask` inside its owning column.
    fn run_leave_drop_task(neuron: &mut Neuron, task: LeaveDropTask, board_edges: &[&Edge]) -> Option<LeaveDropOutput> {

        // Apply any piggybacked `ClearFor` index updates first.
        if !task.index_updates.is_empty() {
            neuron.apply_function_index_updates(task.index_updates);
        }
        if task.clear_sole {
            neuron.function = None;
            return None;
        }
        let drop_index = task.drop_index?;
        let (old_refs, surviving_def, function_matches) = neuron.apply_leave_drop(drop_index, board_edges);
        Some(LeaveDropOutput { interneuron_id: neuron.id, old_refs, surviving_def, function_matches })
    }

    /// Process parallel `K >= 2` drop outputs, updating `Registry`, `effects`, `matches_by_id`, and index updates.
    fn collect_leave_drop_outputs(
        &mut self,
        raw_outputs: Vec<Option<LeaveDropOutput>>,
        effects: &mut FunctionEditEffects,
        matches_by_id: &mut FxHashMap<NeuronId, FunctionMatches>,
    ) -> Vec<(NeuronId, Vec<FunctionIndexUpdate>)> {

        // Update retirement status, record refreshed `FunctionMatches`, and group surviving index updates.
        let mut raw_updates = Vec::new();
        for output in raw_outputs.into_iter().flatten() {
            let became_empty = output.surviving_def.is_none();
            self.registry.set_has_function(output.interneuron_id, !became_empty);
            if became_empty {
                effects.retired.push(output.interneuron_id);
            }
            Self::append_function_index_updates(
                output.interneuron_id,
                &output.old_refs,
                output.surviving_def.as_ref(),
                &mut raw_updates,
            );
            matches_by_id.insert(output.interneuron_id, output.function_matches);
        }
        self.group_function_index_updates(raw_updates)
    }
}
