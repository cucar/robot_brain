/// Step 2 (`Remember`) and Step 3 (`Update`) parallel coordinator on `Thalamus`:
/// - `remember_and_review`: 1 parallel op flushing `RecognitionOp`s and collecting one explicit
///   `FunctionReview` (`leave_candidates`, `split_candidate`, `merge_parent`, `join_scan`) per
///   reviewed interneuron.
/// - `gather_evidence`: 1 parallel op querying child co-occurrence counts (`Leave` / `Cut-Split`)
///   and neighbor `function_index` / depth-2 `used_by` (`Join`), aligned 1-to-1 with `reviews`.
/// - `apply_update_reviews`: selects at most one non-overlapping `FunctionEdit` per affected
///   interneuron (`Leave` > `Cut-Split` > `Inline-Merge` > `Join`) and commits all chosen edits,
///   eliminating plan discarding and duplicate pass implementations.

use rustc_hash::{FxHashMap, FxHashSet};

use super::types::{FunctionReview, JoinNeuronScan, PendingSupportQuery, UpdateEvidence};
use crate::board::Edge;
use crate::core::Offset;
use crate::dictionary::Relation;
use crate::storage::{
    FunctionEditEffects, LeaveCandidate, Neuron, RecognitionOp, SplitCandidate, Thalamus, UpdateSupportQuery,
};
use crate::types::*;

/// Per-neuron batched workload executed in order inside Step 2 (`Remember`).
struct RememberTask {
    recognition_ops: Vec<RecognitionOp>,
    review_recognized: Option<bool>,
    read_used_by: bool,
}

/// Per-neuron response produced by Step 2 (`Remember`).
struct RememberOutput {
    created_observations: Vec<(ActivationId, ObservationId)>,
    review: Option<FunctionReview>,
    used_by_parents: Vec<NeuronId>,
}

/// Per-neuron batched read workload executed inside Step 3a (`gather_evidence`).
struct EvidenceQueryBucket<'a> {
    support_queries: Vec<UpdateSupportQuery<'a>>,
    join_index_queries: Vec<(usize, usize, NeuronId, &'a Offset)>,
    read_used_by: bool,
}

/// Per-neuron response produced by Step 3a (`gather_evidence`).
struct EvidenceQueryOutput {
    neuron_id: NeuronId,
    support_results: Vec<(usize, f32, bool, f32)>,
    join_index_results: Vec<(usize, usize, Vec<NeuronId>)>,
    used_by_parents: Option<Vec<NeuronId>>,
}

impl Thalamus {
    /// Step 2 (`Remember`): flush `ops` into touched neurons and collect a `FunctionReview` for
    /// every living interneuron in `known_review_ids` (plus any brand-new parents uncovered from
    /// isolated active neurons in `missing_used_by`), sorted ascending by `interneuron_id`.
    pub(crate) fn remember_and_review(
        &mut self,
        ops: Vec<(NeuronId, RecognitionOp)>,
        known_review_ids: &[NeuronId],
        recognized_interneuron_ids: &FxHashSet<NeuronId>,
        missing_used_by: &FxHashSet<NeuronId>,
    ) -> (Vec<(ActivationId, ObservationId)>, Vec<FunctionReview>) {

        // Op 1: flush staged `RecognitionOp`s, collect local `FunctionReview`s, and read any missing `used_by`.
        let tasks = self.group_remember_tasks(ops, known_review_ids, recognized_interneuron_ids, missing_used_by);
        let outputs = self.dispatch(tasks, |neuron, task| Self::run_remember_task(neuron, task));
        let (created, mut reviews, discovered_parents) = Self::unpack_remember_outputs(outputs, known_review_ids.len());

        // Rare fallback (isolated edge-less activation): review any newly discovered parents and keep sorted order.
        let extra_ids = self.filter_unreviewed_parents(known_review_ids, discovered_parents);
        if extra_ids.is_empty() { return (created, reviews); }
        let extra_reviews = self.review_extra_interneurons(&extra_ids, recognized_interneuron_ids);
        reviews.extend(extra_reviews);
        reviews.sort_unstable_by_key(|review| review.interneuron_id);
        (created, reviews)
    }

    /// Group `known_review_ids`, `ops`, and `missing_used_by` into one `RememberTask` per touched neuron.
    fn group_remember_tasks(
        &self,
        ops: Vec<(NeuronId, RecognitionOp)>,
        known_review_ids: &[NeuronId],
        recognized_interneuron_ids: &FxHashSet<NeuronId>,
        missing_used_by: &FxHashSet<NeuronId>,
    ) -> Vec<(NeuronId, RememberTask)> {

        // Seed buckets with living reviewed interneurons so reviews return in ascending ID order.
        let mut tasks = Vec::with_capacity(known_review_ids.len());
        let mut index_of: FxHashMap<NeuronId, usize> = FxHashMap::default();
        self.seed_review_buckets(known_review_ids, recognized_interneuron_ids, missing_used_by, &mut tasks, &mut index_of);
        self.attach_remember_ops(ops, missing_used_by, &mut tasks, &mut index_of);
        self.attach_missing_used_by_buckets(missing_used_by, &mut tasks, &mut index_of);
        tasks
    }

    /// Seed one `RememberTask` per living interneuron in `known_review_ids`.
    fn seed_review_buckets(
        &self,
        known_review_ids: &[NeuronId],
        recognized_interneuron_ids: &FxHashSet<NeuronId>,
        missing_used_by: &FxHashSet<NeuronId>,
        tasks: &mut Vec<(NeuronId, RememberTask)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Record recognized flag and whether `used_by` is needed for each living reviewed interneuron.
        for &interneuron_id in known_review_ids {
            if !self.registry.is_alive(interneuron_id) { continue; }
            let is_recognized = recognized_interneuron_ids.contains(&interneuron_id);
            let read_used_by = missing_used_by.contains(&interneuron_id);
            index_of.insert(interneuron_id, tasks.len());
            tasks.push((
                interneuron_id,
                RememberTask { recognition_ops: Vec::new(), review_recognized: Some(is_recognized), read_used_by },
            ));
        }
    }

    /// Append ordered `RecognitionOp`s onto their owning neuron buckets in `tasks`.
    fn attach_remember_ops(
        &self,
        ops: Vec<(NeuronId, RecognitionOp)>,
        missing_used_by: &FxHashSet<NeuronId>,
        tasks: &mut Vec<(NeuronId, RememberTask)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Reuse existing review buckets or open a new bucket for touched non-reviewed neurons.
        for (neuron_id, op) in ops {
            if let Some(&pos) = index_of.get(&neuron_id) {
                tasks[pos].1.recognition_ops.push(op);
                continue;
            }
            if !self.registry.contains(neuron_id) { continue; }
            let read_used_by = missing_used_by.contains(&neuron_id);
            index_of.insert(neuron_id, tasks.len());
            tasks.push((
                neuron_id,
                RememberTask { recognition_ops: vec![op], review_recognized: None, read_used_by },
            ));
        }
    }

    /// Ensure any active neuron in `missing_used_by` not already in `tasks` returns its `used_by`.
    fn attach_missing_used_by_buckets(
        &self,
        missing_used_by: &FxHashSet<NeuronId>,
        tasks: &mut Vec<(NeuronId, RememberTask)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Add read-only `used_by` tasks for any missing active neuron with no ops or review bucket.
        for &neuron_id in missing_used_by {
            if index_of.contains_key(&neuron_id) || !self.registry.contains(neuron_id) { continue; }
            index_of.insert(neuron_id, tasks.len());
            tasks.push((
                neuron_id,
                RememberTask { recognition_ops: Vec::new(), review_recognized: None, read_used_by: true },
            ));
        }
    }

    /// Execute one neuron's `RememberTask`: flush `recognition_ops`, read optional `used_by`, and build `FunctionReview`.
    fn run_remember_task(neuron: &mut Neuron, task: RememberTask) -> RememberOutput {

        // Flush staged observations first so the local review sees this frame's updated history.
        let created_observations = if task.recognition_ops.is_empty() {
            Vec::new()
        }
        else {
            neuron.apply_recognition_ops(task.recognition_ops)
        };
        let used_by_parents = if task.read_used_by { neuron.used_by_parent_ids() } else { Vec::new() };
        let review = task
            .review_recognized
            .map(|is_recognized| Self::build_function_review(neuron, is_recognized));
        RememberOutput { created_observations, review, used_by_parents }
    }

    /// Build one interneuron's explicit `FunctionReview` (`Leave`, `Cut-Split`, `Inline-Merge`, `Join`).
    fn build_function_review(neuron: &Neuron, is_recognized: bool) -> FunctionReview {

        // Inspect this interneuron's own `Function` and `History` locally inside its owning column.
        FunctionReview {
            interneuron_id: neuron.id,
            leave_candidates: neuron.collect_leave_candidates(),
            split_candidate: neuron.collect_split_candidate(),
            merge_parent: neuron.sole_inline_merge_parent(),
            join_scan: if is_recognized { Self::scan_join_neuron(neuron) } else { None },
        }
    }

    /// Unpack `Remember` outputs into `(created_observations, reviews, discovered_parents)`.
    fn unpack_remember_outputs(
        outputs: Vec<RememberOutput>,
        review_capacity: usize,
    ) -> (Vec<(ActivationId, ObservationId)>, Vec<FunctionReview>, Vec<NeuronId>) {

        // Flatten created observations and discovered parents while preserving ascending review order.
        let mut created = Vec::new();
        let mut reviews = Vec::with_capacity(review_capacity);
        let mut discovered_parents = Vec::new();
        for output in outputs {
            created.extend(output.created_observations);
            if let Some(review) = output.review {
                reviews.push(review);
            }
            discovered_parents.extend(output.used_by_parents);
        }
        (created, reviews, discovered_parents)
    }

    /// Keep only living discovered parents not already present in `known_review_ids`, sorted ascending.
    fn filter_unreviewed_parents(
        &self,
        known_review_ids: &[NeuronId],
        discovered_parents: Vec<NeuronId>,
    ) -> Vec<NeuronId> {

        // Deduplicate newly discovered parents and drop any already reviewed in Step 2.
        if discovered_parents.is_empty() { return Vec::new(); }
        let mut extra: Vec<NeuronId> = discovered_parents
            .into_iter()
            .filter(|&id| self.registry.is_alive(id) && known_review_ids.binary_search(&id).is_err())
            .collect();
        extra.sort_unstable();
        extra.dedup();
        extra
    }

    /// Build `FunctionReview`s for newly discovered `extra_ids` in one parallel `dispatch` op.
    fn review_extra_interneurons(
        &mut self,
        extra_ids: &[NeuronId],
        recognized_interneuron_ids: &FxHashSet<NeuronId>,
    ) -> Vec<FunctionReview> {

        // Dispatch local reviews across the small set of newly discovered parent interneurons.
        let tasks: Vec<(NeuronId, bool)> = extra_ids
            .iter()
            .copied()
            .map(|id| (id, recognized_interneuron_ids.contains(&id)))
            .collect();
        self.dispatch(tasks, |neuron, is_recognized| Self::build_function_review(neuron, is_recognized))
    }

    /// Step 3 (`Update`): gather cross-neuron evidence in 1 op, decide at most 1 non-overlapping
    /// `FunctionEdit` per affected interneuron (`Leave` > `Cut-Split` > `Inline-Merge` > `Join`),
    /// and commit all chosen edits cleanly without plan discarding.
    pub(crate) fn update_functions_from_reviews(
        &mut self,
        reviews: Vec<FunctionReview>,
        h: usize,
        mut remaining_budget: usize,
        board_edges: &[&Edge],
    ) -> FunctionEditEffects {

        // Skip completely when nothing was reviewed on this frame.
        if reviews.is_empty() { return FunctionEditEffects::default(); }

        // Step 3a: gather child co-occurrence counts and Join neighbor/parent lookups in 1 parallel op.
        let evidence = self.gather_evidence(&reviews);

        // Step 3b: decide at most one non-overlapping edit per interneuron in priority order.
        let mut claimed: FxHashSet<NeuronId> = FxHashSet::default();
        let leave_edits = self.select_leave_edits(&reviews, &evidence, &mut claimed);
        let split_edits = Self::select_cut_split_edits(&reviews, &evidence, &mut claimed);
        let merge_edits = self.select_inline_merge_edits(&reviews, &mut claimed);
        let join_edits = self.select_join_edits(&reviews, &evidence, &mut claimed);

        // Step 3c: commit chosen edits across columns (0 ops on quiet frames).
        let mut effects = FunctionEditEffects::default();
        self.commit_leave_edits(leave_edits, board_edges, &mut effects);
        self.commit_split_edits(split_edits, h, &mut remaining_budget, board_edges, &mut effects);
        self.commit_inline_merge_edits(merge_edits, board_edges, &mut effects);
        self.commit_join_edits(join_edits, board_edges, &mut effects);
        effects
    }

    /// Commit all selected `Cut-Split` edits sequentially across columns.
    fn commit_split_edits(
        &mut self,
        split_edits: Vec<(NeuronId, crate::dictionary::Function, usize)>,
        h: usize,
        remaining_budget: &mut usize,
        board_edges: &[&Edge],
        effects: &mut FunctionEditEffects,
    ) {

        // Apply each non-overlapping split while decrementing the remaining neuron budget.
        for (interneuron_id, old_def, cut_idx) in split_edits {
            self.execute_cut_split(interneuron_id, &old_def, cut_idx, h, remaining_budget, board_edges, effects);
        }
    }

    /// Commit all selected `Inline-Merge` edits and collect their `InlineMergeEvent`s onto `effects`.
    fn commit_inline_merge_edits(
        &mut self,
        merge_edits: Vec<super::types::PreparedInlineMerge>,
        board_edges: &[&Edge],
        effects: &mut FunctionEditEffects,
    ) {

        // Execute each validated non-overlapping splice and record its parent growth and child retirement.
        for prepared in merge_edits {
            let event = self.commit_prepared_inline_merge(prepared, board_edges);
            effects.mutated.push(event.parent_id);
            effects.retired.push(event.child_id);
            effects.extended_interneurons.push(event.parent_id);
            effects.inline_merges.push(event);
        }
    }

    /// Step 3a (`gather_evidence`): query child neurons for `Leave`/`Cut-Split` co-occurrence counts
    /// and neighbor/parent neurons for `Join` uniqueness & depth-2 ancestors in 1 parallel op.
    fn gather_evidence(&mut self, reviews: &[FunctionReview]) -> UpdateEvidence {

        // Allocate evidence buffers aligned 1-to-1 with `reviews` and collect deduplicated support queries.
        let (mut evidence, pending_support) = Self::prepare_evidence_queries(reviews);
        let join_negated_offsets = Self::build_join_negated_offsets(reviews);
        let tasks = self.group_evidence_tasks(&pending_support, reviews, &join_negated_offsets);
        if tasks.is_empty() { return evidence; }

        // Execute all cross-neuron evidence reads together in one parallel op and merge answers.
        let outputs = self.dispatch(tasks, |neuron, bucket| Self::execute_evidence_bucket(neuron, bucket));
        Self::merge_evidence_outputs(outputs, &pending_support, &mut evidence);
        evidence
    }

    /// Allocate `UpdateEvidence` buffers aligned with `reviews` and enqueue deduplicated `PendingSupportQuery` items.
    fn prepare_evidence_queries(reviews: &[FunctionReview]) -> (UpdateEvidence, Vec<PendingSupportQuery>) {

        // Pre-size per-review support slices and deduplicate `K >= 3` thread end queries between Leave and Split.
        let mut evidence = UpdateEvidence {
            leave_has_support: Vec::with_capacity(reviews.len()),
            leave_side_support: Vec::with_capacity(reviews.len()),
            split_uncovered: Vec::with_capacity(reviews.len()),
            split_has_support: Vec::with_capacity(reviews.len()),
            join_depth2_used_by: FxHashMap::default(),
            join_index_hits: FxHashMap::default(),
        };
        let mut pending = Vec::new();
        for (review_idx, review) in reviews.iter().enumerate() {
            let leave_len = review.leave_candidates.len();
            let split_len = review.split_candidate.as_ref().map_or(0, |split| split.relations.len());
            evidence.leave_has_support.push(vec![false; leave_len]);
            evidence.leave_side_support.push(vec![0.0f32; leave_len]);
            evidence.split_uncovered.push(vec![0.0f32; split_len]);
            evidence.split_has_support.push(vec![false; split_len]);
            Self::enqueue_review_support_queries(review_idx, review, &mut pending);
        }
        (evidence, pending)
    }

    /// Enqueue deduplicated child co-occurrence queries for one `FunctionReview`.
    fn enqueue_review_support_queries(
        review_index: usize,
        review: &FunctionReview,
        pending: &mut Vec<PendingSupportQuery>,
    ) {

        // Share end-relation queries when this review has both `split_candidate` and `leave_candidates`.
        if let Some(split) = review.split_candidate.as_ref() {
            Self::enqueue_combined_thread_queries(review_index, split, &review.leave_candidates, pending);
            return;
        }
        Self::enqueue_leave_only_queries(review_index, &review.leave_candidates, pending);
    }

    /// Enqueue one query per relation of a `K >= 3` open thread, sharing end queries between `Cut-Split` and `Leave`.
    fn enqueue_combined_thread_queries(
        review_index: usize,
        split: &SplitCandidate,
        leave_candidates: &[LeaveCandidate],
        pending: &mut Vec<PendingSupportQuery>,
    ) {

        // Attach matching `Leave` checks onto ends (`0` and `k - 1`) and owner checks onto interiors.
        let k = split.relations.len();
        for (relation_no, relation) in split.relations.iter().enumerate() {
            let is_interior = relation_no > 0 && relation_no + 1 < k;
            let leave_index = Self::matching_leave_index(leave_candidates, relation_no);
            let needs_owner = is_interior || leave_index.is_some();
            pending.push(PendingSupportQuery {
                review_index,
                forward: relation.clone(),
                reversed: relation.reversed(),
                owner_id: needs_owner.then_some(split.interneuron_id),
                min_support: 2.0,
                measure_uncovered: true,
                leave_index,
                split_relation_index: Some(relation_no),
            });
        }
    }

    /// Return the local `leave_candidates` index needing support for `relation_no`, skipping failed worth checks.
    fn matching_leave_index(leave_candidates: &[LeaveCandidate], relation_no: usize) -> Option<usize> {
        leave_candidates
            .iter()
            .enumerate()
            .find(|(_, candidate)| candidate.relation_no == relation_no && !candidate.fails_worth)
            .map(|(index, _)| index)
    }

    /// Enqueue `Leave`-only co-occurrence queries for a review without a `Cut-Split` candidate.
    fn enqueue_leave_only_queries(
        review_index: usize,
        leave_candidates: &[LeaveCandidate],
        pending: &mut Vec<PendingSupportQuery>,
    ) {

        // Skip candidates that already failed worth; remaining checks only need threshold support.
        for (leave_index, candidate) in leave_candidates.iter().enumerate() {
            if candidate.fails_worth { continue; }
            pending.push(PendingSupportQuery {
                review_index,
                forward: candidate.relation.clone(),
                reversed: candidate.relation.reversed(),
                owner_id: Some(candidate.interneuron_id),
                min_support: candidate.min_support,
                measure_uncovered: false,
                leave_index: Some(leave_index),
                split_relation_index: None,
            });
        }
    }

    /// Precompute negated offsets for every Join candidate across `reviews` so queries borrow `&Offset`.
    fn build_join_negated_offsets(reviews: &[FunctionReview]) -> Vec<Vec<Offset>> {

        // Negate each Join candidate's offset once per review for reversed `function_index` lookups.
        reviews
            .iter()
            .map(|review| match review.join_scan.as_ref() {
                Some(scan) => scan
                    .scored_candidates
                    .iter()
                    .map(|(candidate, _)| candidate.relation.offset.negated())
                    .collect(),
                None => Vec::new(),
            })
            .collect()
    }

    /// Bucket all `gather_evidence` child support and Join lookup queries by owning target `NeuronId`.
    fn group_evidence_tasks<'a>(
        &self,
        pending_support: &'a [PendingSupportQuery],
        reviews: &'a [FunctionReview],
        join_negated_offsets: &'a [Vec<Offset>],
    ) -> Vec<(NeuronId, EvidenceQueryBucket<'a>)> {

        // Allocate one `EvidenceQueryBucket` per distinct target neuron across support and Join workloads.
        let mut tasks = Vec::new();
        let mut index_of: FxHashMap<NeuronId, usize> = FxHashMap::default();
        self.enqueue_support_evidence_buckets(pending_support, &mut tasks, &mut index_of);
        self.enqueue_join_evidence_buckets(reviews, join_negated_offsets, &mut tasks, &mut index_of);
        tasks
    }

    /// Return a mutable reference to `target_id`'s `EvidenceQueryBucket`, allocating one if missing.
    fn get_or_insert_evidence_bucket<'a, 'b>(
        &self,
        target_id: NeuronId,
        tasks: &'b mut Vec<(NeuronId, EvidenceQueryBucket<'a>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) -> Option<&'b mut EvidenceQueryBucket<'a>> {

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
                EvidenceQueryBucket {
                    support_queries: Vec::new(),
                    join_index_queries: Vec::new(),
                    read_used_by: false,
                },
            ));
            new_pos
        };
        Some(&mut tasks[pos].1)
    }

    /// Enqueue forward (`top_a`) and reversed (`top_b`) `UpdateSupportQuery` items into `tasks`.
    fn enqueue_support_evidence_buckets<'a>(
        &self,
        pending: &'a [PendingSupportQuery],
        tasks: &mut Vec<(NeuronId, EvidenceQueryBucket<'a>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Push both orientations for every pending Leave / Cut-Split co-occurrence query.
        for (query_id, entry) in pending.iter().enumerate() {
            self.push_support_evidence_query(query_id, &entry.forward, entry, tasks, index_of);
            self.push_support_evidence_query(query_id, &entry.reversed, entry, tasks, index_of);
        }
    }

    /// Append one oriented `UpdateSupportQuery` into `relation.top_a`'s bucket.
    fn push_support_evidence_query<'a>(
        &self,
        query_id: usize,
        relation: &'a Relation,
        entry: &PendingSupportQuery,
        tasks: &mut Vec<(NeuronId, EvidenceQueryBucket<'a>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Route to `relation.top_a().neuron_id` when allocated.
        let target_id = relation.top_a().neuron_id;
        let Some(bucket) = self.get_or_insert_evidence_bucket(target_id, tasks, index_of) else { return; };
        bucket.support_queries.push(UpdateSupportQuery {
            query_id,
            relation,
            owner_id: entry.owner_id,
            min_support: entry.min_support,
            measure_uncovered: entry.measure_uncovered,
        });
    }

    /// Enqueue `Join` depth-2 ancestor `used_by` reads and `function_index` lookups across `reviews`.
    fn enqueue_join_evidence_buckets<'a>(
        &self,
        reviews: &'a [FunctionReview],
        join_negated_offsets: &'a [Vec<Offset>],
        tasks: &mut Vec<(NeuronId, EvidenceQueryBucket<'a>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Queue depth-2 parent reads and both-side `function_index` lookups for every Join survivor.
        for (review_idx, review) in reviews.iter().enumerate() {
            let Some(scan) = review.join_scan.as_ref() else { continue; };
            self.enqueue_join_depth2_parents(&scan.direct_used_by, tasks, index_of);
            self.enqueue_join_index_queries(review_idx, scan, &join_negated_offsets[review_idx], tasks, index_of);
        }
    }

    /// Flag each direct parent in `direct_used_by` to return its `used_by` list during `gather_evidence`.
    fn enqueue_join_depth2_parents<'a>(
        &self,
        direct_used_by: &[NeuronId],
        tasks: &mut Vec<(NeuronId, EvidenceQueryBucket<'a>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Request `used_by` expansion on each direct parent neuron.
        for &parent_id in direct_used_by {
            if let Some(bucket) = self.get_or_insert_evidence_bucket(parent_id, tasks, index_of) {
                bucket.read_used_by = true;
            }
        }
    }

    /// Queue forward and reversed `function_index` lookups for every Join candidate in `scan`.
    fn enqueue_join_index_queries<'a>(
        &self,
        review_idx: usize,
        scan: &'a JoinNeuronScan,
        negated_offsets: &'a [Offset],
        tasks: &mut Vec<(NeuronId, EvidenceQueryBucket<'a>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Bucket both `top_a -> (top_b, +offset)` and `top_b -> (top_a, -offset)` uniqueness lookups.
        for (candidate_idx, (candidate, _)) in scan.scored_candidates.iter().enumerate() {
            let a = candidate.relation.top_a().neuron_id;
            let b = candidate.relation.top_b().neuron_id;
            if let Some(bucket) = self.get_or_insert_evidence_bucket(a, tasks, index_of) {
                bucket.join_index_queries.push((review_idx, candidate_idx, b, &candidate.relation.offset));
            }
            if let Some(bucket) = self.get_or_insert_evidence_bucket(b, tasks, index_of) {
                bucket.join_index_queries.push((review_idx, candidate_idx, a, &negated_offsets[candidate_idx]));
            }
        }
    }

    /// Execute one neuron's `EvidenceQueryBucket` inside its owning column.
    fn execute_evidence_bucket(neuron: &Neuron, bucket: EvidenceQueryBucket<'_>) -> EvidenceQueryOutput {

        // Answer child co-occurrence queries, Join `function_index` lookups, and optional depth-2 `used_by`.
        let support_results = if bucket.support_queries.is_empty() {
            Vec::new()
        }
        else {
            neuron.evaluate_update_support_queries(&bucket.support_queries)
        };
        let join_index_results = Self::execute_join_index_queries(neuron, &bucket.join_index_queries);
        let used_by_parents = bucket.read_used_by.then(|| neuron.used_by_parent_ids());
        EvidenceQueryOutput { neuron_id: neuron.id, support_results, join_index_results, used_by_parents }
    }

    /// Evaluate batched `Join` `function_index` queries on `neuron`, keeping only non-empty hits.
    fn execute_join_index_queries(
        neuron: &Neuron,
        queries: &[(usize, usize, NeuronId, &Offset)],
    ) -> Vec<(usize, usize, Vec<NeuronId>)> {

        // Look up each `(neighbor, offset)` in `neuron.function_index` and retain non-empty buckets.
        let mut hits = Vec::new();
        for &(review_idx, candidate_idx, neighbor_id, offset) in queries {
            let list = neuron.lookup_function_index(neighbor_id, offset);
            if !list.is_empty() {
                hits.push((review_idx, candidate_idx, list));
            }
        }
        hits
    }

    /// Merge all `gather_evidence` outputs into `evidence`.
    fn merge_evidence_outputs(
        outputs: Vec<EvidenceQueryOutput>,
        pending_support: &[PendingSupportQuery],
        evidence: &mut UpdateEvidence,
    ) {

        // Unpack child co-occurrence scores, Join index hits, and depth-2 `used_by` lists.
        for output in outputs {
            Self::merge_support_evidence(output.support_results, pending_support, evidence);
            Self::merge_join_index_hits(output.join_index_results, &mut evidence.join_index_hits);
            if let Some(parents) = output.used_by_parents {
                evidence.join_depth2_used_by.insert(output.neuron_id, parents);
            }
        }
    }

    /// Merge per-neuron child co-occurrence measurements into `evidence`'s per-review slices.
    fn merge_support_evidence(
        results: Vec<(usize, f32, bool, f32)>,
        pending: &[PendingSupportQuery],
        evidence: &mut UpdateEvidence,
    ) {

        // Combine `top_a` and `top_b` via logical OR for `has_support` and `max` for numeric supports.
        for (query_id, side_uncovered, side_has_support, side_support) in results {
            let entry = &pending[query_id];
            if let Some(leave_idx) = entry.leave_index {
                evidence.leave_has_support[entry.review_index][leave_idx] |= side_has_support;
                let existing = evidence.leave_side_support[entry.review_index][leave_idx];
                evidence.leave_side_support[entry.review_index][leave_idx] = existing.max(side_support);
            }
            if let Some(split_idx) = entry.split_relation_index {
                let existing = evidence.split_uncovered[entry.review_index][split_idx];
                evidence.split_uncovered[entry.review_index][split_idx] = existing.max(side_uncovered);
                evidence.split_has_support[entry.review_index][split_idx] |= side_has_support;
            }
        }
    }

    /// Merge per-neuron `Join` `function_index` hits into `join_index_hits`.
    fn merge_join_index_hits(
        results: Vec<(usize, usize, Vec<NeuronId>)>,
        join_index_hits: &mut FxHashMap<(usize, usize), Vec<NeuronId>>,
    ) {

        // Append indexed interneuron hits under `(review_idx, candidate_idx)`.
        for (review_idx, candidate_idx, list) in results {
            join_index_hits.entry((review_idx, candidate_idx)).or_default().extend(list);
        }
    }
}
