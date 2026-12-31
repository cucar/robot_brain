/// Fused single-op parallel observer & scanner for `learn_frame` (with a conditional fallback read op):
/// - Learn Op 1 (`run_fused_learn_op1`): visits every touched neuron once inside its owning column to:
///   1. Flush staged `RecognitionOp`s (updating local `history`, `edge_index`, `relation_index`).
///   2. Read `used_by` for any isolated active neuron missed during recognition Hop 1.
///   3. Refresh or collect local `Leave`/`Cut-Split`/`Inline-Merge`/`Join` scans for any candidate
///      that was not pre-scanned in recognition Hop 2 or whose history mutated this frame.
///   4. Evaluate `Leave`/`Cut-Split` support queries for all pre-scanned / `Board`-known candidates.
///   5. Evaluate `Create` Wave-1 support + `function_index` queries on standing board edge groups.
/// - Optional Fallback Op 2 (`evaluate_fallback_read_batch`): runs ONLY when unscanned parents
///   (e.g. from a final wave that skipped Hop 2) or `Join` survivors require support / depth-2 reads.

use rustc_hash::{FxHashMap, FxHashSet};

use super::types::{
    CandidateUpdateScan, CreateGroupReadResult, Group, JoinNeuronScan, PendingUpdateSupport, ReadySupportBuffer,
    UpdateScanPlan,
};
use crate::core::Offset;
use crate::dictionary::Relation;
use crate::storage::{
    CutSplitNeuronCheck, LeaveRelationCheck, Neuron, PreScannedCandidate, RecognitionOp, Thalamus, UpdateSupportQuery,
};
use crate::types::*;

/// Per-neuron batched workload executed in exact order inside fused Learn Op 1.
struct LearnOp1Bucket<'a> {
    recognition_ops: Vec<RecognitionOp>,
    read_used_by: bool,
    scan_info: Option<(usize, bool)>,
    update_queries: Vec<UpdateSupportQuery<'a>>,
    create_queries: Vec<(usize, &'a Relation, bool)>,
}

/// Per-neuron response produced by fused Learn Op 1.
struct LearnOp1Output {
    created_observations: Vec<(ActivationId, ObservationId)>,
    used_by_parents: Vec<NeuronId>,
    scan: Option<CandidateUpdateScan>,
    update_results: Vec<(usize, f32, bool, f32)>,
    create_results: Vec<(usize, f32, Vec<NeuronId>, bool)>,
}

/// Per-neuron batched read workload executed inside the conditional fallback Learn Op 2.
struct FallbackReadBucket<'a> {
    update_queries: Vec<UpdateSupportQuery<'a>>,
    join_index_queries: Vec<(usize, usize, NeuronId, &'a Offset)>,
    read_used_by: bool,
}

/// Per-neuron response produced by the conditional fallback Learn Op 2.
struct FallbackReadOutput {
    neuron_id: NeuronId,
    update_results: Vec<(usize, f32, bool, f32)>,
    join_index_results: Vec<(usize, usize, Vec<NeuronId>)>,
    used_by_parents: Option<Vec<NeuronId>>,
}

impl Thalamus {
    /// Flush `ops` and build the complete `UpdateScanPlan` + `Create` Wave-1 results in **1** parallel
    /// op whenever all candidates were pre-scanned (recognition Hop 2 or `Board`) and `Join` finds no
    /// survivors; runs a conditional fallback read op only for unscanned parents or `Join` depth-2 lookups.
    pub(crate) fn observe_and_scan_learn_plan(
        &mut self,
        ops: Vec<(NeuronId, RecognitionOp)>,
        known_candidates: &[NeuronId],
        recognized_interneuron_ids: &FxHashSet<NeuronId>,
        missing_used_by: &FxHashSet<NeuronId>,
        mut pre_scans: FxHashMap<NeuronId, PreScannedCandidate>,
        wave1_create_groups: &mut Vec<Group>,
    ) -> (Vec<(ActivationId, ObservationId)>, UpdateScanPlan) {

        // Prepare `Create` Wave-1 groups and pre-scanned candidate support queries before Learn Op 1.
        Self::sort_create_groups(wave1_create_groups);
        let mutated_history: FxHashSet<NeuronId> = ops.iter().map(|&(neuron_id, _)| neuron_id).collect();
        let (ready_index_of, mut ready_buffers, ready_pending) = self.build_ready_update_queries(
            known_candidates,
            recognized_interneuron_ids,
            &mutated_history,
            &pre_scans,
        );

        // Fused Learn Op 1: flush ops, refresh/scan candidates, check ready support, and run `Create` Wave 1.
        let mut create_wave1_results = vec![CreateGroupReadResult::default(); wave1_create_groups.len()];
        let (created_observations, mut refreshed_scans, discovered_parents) = self.run_fused_learn_op1(
            ops,
            known_candidates,
            recognized_interneuron_ids,
            missing_used_by,
            &mutated_history,
            &pre_scans,
            &ready_pending,
            wave1_create_groups,
            &mut ready_buffers,
            &mut create_wave1_results,
        );

        // Scan any rare brand-new parents discovered from `missing_used_by` and merge sorted candidates.
        let candidates = self.resolve_extra_candidates(
            known_candidates,
            recognized_interneuron_ids,
            discovered_parents,
            &mut refreshed_scans,
        );

        // Assemble `UpdateScanPlan` in ascending candidate order and run fallback Op 2 only if needed.
        let (mut plan, fallback_pending) = Self::assemble_update_plan(
            candidates,
            &ready_index_of,
            ready_buffers,
            &mut pre_scans,
            &mut refreshed_scans,
            create_wave1_results,
        );
        if !fallback_pending.is_empty() || !plan.join_scans.is_empty() {
            self.evaluate_fallback_read_batch(&fallback_pending, &mut plan);
        }
        (created_observations, plan)
    }

    /// Build `ready_index_of`, empty `ReadySupportBuffer`s, and deduplicated Op-1 `PendingUpdateSupport`
    /// queries for every living `known_candidate` that already has a `PreScannedCandidate`.
    fn build_ready_update_queries(
        &self,
        known_candidates: &[NeuronId],
        recognized_interneuron_ids: &FxHashSet<NeuronId>,
        mutated_history: &FxHashSet<NeuronId>,
        pre_scans: &FxHashMap<NeuronId, PreScannedCandidate>,
    ) -> (FxHashMap<NeuronId, usize>, Vec<ReadySupportBuffer>, Vec<PendingUpdateSupport>) {

        // Enqueue Op-1 support queries for every pre-scanned or `Board`-synthesized candidate.
        let mut ready_index_of: FxHashMap<NeuronId, usize> = FxHashMap::default();
        let mut ready_buffers: Vec<ReadySupportBuffer> = Vec::new();
        let mut ready_pending: Vec<PendingUpdateSupport> = Vec::new();
        for &interneuron_id in known_candidates {
            if !self.registry.is_alive(interneuron_id) { continue; }
            let Some(pre) = pre_scans.get(&interneuron_id) else { continue; };
            let ready_idx = ready_buffers.len();
            ready_index_of.insert(interneuron_id, ready_idx);
            let will_refresh = pre.needs_local_refresh
                || mutated_history.contains(&interneuron_id)
                || recognized_interneuron_ids.contains(&interneuron_id);
            let cut_len = pre.cut_split_check.as_ref().map_or(0, |check| check.relations.len());
            ready_buffers.push(ReadySupportBuffer {
                leave_has_support: vec![false; pre.leave_checks.len()],
                leave_side_support: vec![0.0f32; pre.leave_checks.len()],
                cut_split_uncovered: vec![0.0f32; cut_len],
                cut_split_has_support: vec![false; cut_len],
            });
            Self::enqueue_candidate_support_queries(
                ready_idx,
                &pre.leave_checks,
                0,
                pre.cut_split_check.as_ref(),
                0,
                !will_refresh,
                &mut ready_pending,
            );
        }
        (ready_index_of, ready_buffers, ready_pending)
    }

    /// Execute fused Learn Op 1 in a single parallel `dispatch`, unpacking created observations,
    /// refreshed/unscanned local scans, discovered parents, ready support results, and `Create` Wave-1 results.
    #[allow(clippy::too_many_arguments)]
    fn run_fused_learn_op1(
        &mut self,
        ops: Vec<(NeuronId, RecognitionOp)>,
        known_candidates: &[NeuronId],
        recognized_interneuron_ids: &FxHashSet<NeuronId>,
        missing_used_by: &FxHashSet<NeuronId>,
        mutated_history: &FxHashSet<NeuronId>,
        pre_scans: &FxHashMap<NeuronId, PreScannedCandidate>,
        ready_pending: &[PendingUpdateSupport],
        wave1_create_groups: &[Group],
        ready_buffers: &mut [ReadySupportBuffer],
        create_wave1_results: &mut [CreateGroupReadResult],
    ) -> (Vec<(ActivationId, ObservationId)>, FxHashMap<NeuronId, CandidateUpdateScan>, Vec<NeuronId>) {

        // Precompute reversed `Create` relations and group every Op-1 workload per touched neuron.
        let reversed_create: Vec<Relation> =
            wave1_create_groups.iter().map(|group| group.relation.reversed()).collect();
        let tasks = self.group_learn_op1_tasks(
            ops,
            known_candidates,
            recognized_interneuron_ids,
            missing_used_by,
            mutated_history,
            pre_scans,
            ready_pending,
            wave1_create_groups,
            &reversed_create,
        );
        let outputs = self.dispatch(tasks, |neuron, bucket| Self::execute_learn_op1_bucket(neuron, bucket));
        Self::unpack_learn_op1_outputs(outputs, ready_pending, ready_buffers, create_wave1_results)
    }

    /// Group all five fused Learn Op 1 workloads into one `LearnOp1Bucket` per touched living neuron.
    #[allow(clippy::too_many_arguments)]
    fn group_learn_op1_tasks<'a>(
        &self,
        ops: Vec<(NeuronId, RecognitionOp)>,
        known_candidates: &[NeuronId],
        recognized_interneuron_ids: &FxHashSet<NeuronId>,
        missing_used_by: &FxHashSet<NeuronId>,
        mutated_history: &FxHashSet<NeuronId>,
        pre_scans: &FxHashMap<NeuronId, PreScannedCandidate>,
        ready_pending: &'a [PendingUpdateSupport],
        wave1_create_groups: &'a [Group],
        reversed_create: &'a [Relation],
    ) -> Vec<(NeuronId, LearnOp1Bucket<'a>)> {

        // Attach recognition ops, candidate scan/refresh flags, missing `used_by`, ready support, and `Create` Wave 1.
        let mut tasks: Vec<(NeuronId, LearnOp1Bucket<'a>)> = Vec::new();
        let mut index_of: FxHashMap<NeuronId, usize> = FxHashMap::default();
        self.attach_op1_recognition_ops(ops, &mut tasks, &mut index_of);
        self.attach_op1_candidate_scans(
            known_candidates,
            recognized_interneuron_ids,
            mutated_history,
            pre_scans,
            &mut tasks,
            &mut index_of,
        );
        self.attach_op1_missing_used_by(missing_used_by, &mut tasks, &mut index_of);
        self.attach_op1_ready_support(ready_pending, &mut tasks, &mut index_of);
        self.attach_op1_create_queries(wave1_create_groups, reversed_create, &mut tasks, &mut index_of);
        tasks
    }

    /// Return a mutable reference to `target_id`'s `LearnOp1Bucket`, allocating one if missing.
    fn get_or_insert_op1_bucket<'a, 'b>(
        &self,
        target_id: NeuronId,
        tasks: &'b mut Vec<(NeuronId, LearnOp1Bucket<'a>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) -> Option<&'b mut LearnOp1Bucket<'a>> {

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
                LearnOp1Bucket {
                    recognition_ops: Vec::new(),
                    read_used_by: false,
                    scan_info: None,
                    update_queries: Vec::new(),
                    create_queries: Vec::new(),
                },
            ));
            new_pos
        };
        Some(&mut tasks[pos].1)
    }

    /// Attach ordered `RecognitionOp`s onto their owning neuron buckets in Learn Op 1.
    fn attach_op1_recognition_ops<'a>(
        &self,
        ops: Vec<(NeuronId, RecognitionOp)>,
        tasks: &mut Vec<(NeuronId, LearnOp1Bucket<'a>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Preserve exact per-neuron operation order inside each bucket.
        for (neuron_id, op) in ops {
            if let Some(bucket) = self.get_or_insert_op1_bucket(neuron_id, tasks, index_of) {
                bucket.recognition_ops.push(op);
            }
        }
    }

    /// Flag only unscanned, recognized, or history-mutated `known_candidates` for local scanning in Learn Op 1.
    fn attach_op1_candidate_scans<'a>(
        &self,
        known_candidates: &[NeuronId],
        recognized_interneuron_ids: &FxHashSet<NeuronId>,
        mutated_history: &FxHashSet<NeuronId>,
        pre_scans: &FxHashMap<NeuronId, PreScannedCandidate>,
        tasks: &mut Vec<(NeuronId, LearnOp1Bucket<'a>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Skip clean pre-scanned parents whose history does not change in Learn Op 1 (already final from Hop 2).
        for (offset, &interneuron_id) in known_candidates.iter().enumerate() {
            if !self.registry.is_alive(interneuron_id) { continue; }
            let is_recognized = recognized_interneuron_ids.contains(&interneuron_id);
            let clean_pre_scan = pre_scans
                .get(&interneuron_id)
                .map_or(false, |pre| !pre.needs_local_refresh)
                && !mutated_history.contains(&interneuron_id)
                && !is_recognized;
            if clean_pre_scan { continue; }
            if let Some(bucket) = self.get_or_insert_op1_bucket(interneuron_id, tasks, index_of) {
                bucket.scan_info = Some((offset, is_recognized));
            }
        }
    }

    /// Flag every neuron in `missing_used_by` to return its `used_by` list during Learn Op 1.
    fn attach_op1_missing_used_by<'a>(
        &self,
        missing_used_by: &FxHashSet<NeuronId>,
        tasks: &mut Vec<(NeuronId, LearnOp1Bucket<'a>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Request `used_by` parent lists for active neurons not visited as `top_a` in recognition Hop 1.
        for &neuron_id in missing_used_by {
            if let Some(bucket) = self.get_or_insert_op1_bucket(neuron_id, tasks, index_of) {
                bucket.read_used_by = true;
            }
        }
    }

    /// Attach forward (`top_a`) and reversed (`top_b`) `UpdateSupportQuery` items for `ready_pending`.
    fn attach_op1_ready_support<'a>(
        &self,
        ready_pending: &'a [PendingUpdateSupport],
        tasks: &mut Vec<(NeuronId, LearnOp1Bucket<'a>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Route both orientations of every ready Leave / Cut-Split query into Learn Op 1.
        for (query_id, entry) in ready_pending.iter().enumerate() {
            self.push_op1_update_query(query_id, &entry.forward, entry, tasks, index_of);
            self.push_op1_update_query(query_id, &entry.reversed, entry, tasks, index_of);
        }
    }

    /// Append one oriented `UpdateSupportQuery` into `relation.top_a`'s Learn Op 1 bucket.
    fn push_op1_update_query<'a>(
        &self,
        query_id: usize,
        relation: &'a Relation,
        entry: &PendingUpdateSupport,
        tasks: &mut Vec<(NeuronId, LearnOp1Bucket<'a>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Route to `relation.top_a().neuron_id` when allocated.
        let target_id = relation.top_a().neuron_id;
        let Some(bucket) = self.get_or_insert_op1_bucket(target_id, tasks, index_of) else { return; };
        bucket.update_queries.push(UpdateSupportQuery {
            query_id,
            relation,
            owner_id: entry.owner_id,
            min_support: entry.min_support,
            measure_uncovered: entry.measure_uncovered,
        });
    }

    /// Attach forward (`top_a`) and reversed (`top_b`) `Create` Wave-1 queries into Learn Op 1.
    fn attach_op1_create_queries<'a>(
        &self,
        groups: &'a [Group],
        reversed: &'a [Relation],
        tasks: &mut Vec<(NeuronId, LearnOp1Bucket<'a>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Check `holds_stripped_self_relation` only on the forward side when `top_a == top_b`.
        for (group_index, group) in groups.iter().enumerate() {
            let top_a = group.relation.top_a().neuron_id;
            let top_b = group.relation.top_b().neuron_id;
            if let Some(bucket) = self.get_or_insert_op1_bucket(top_a, tasks, index_of) {
                bucket.create_queries.push((group_index, &group.relation, top_a == top_b));
            }
            if let Some(bucket) = self.get_or_insert_op1_bucket(top_b, tasks, index_of) {
                bucket.create_queries.push((group_index, &reversed[group_index], false));
            }
        }
    }

    /// Execute one neuron's fused Learn Op 1 bucket in strict order:
    /// `apply_recognition_ops` → `used_by` → local candidate scan → `Update` support → `Create` Wave 1.
    fn execute_learn_op1_bucket(neuron: &mut Neuron, bucket: LearnOp1Bucket<'_>) -> LearnOp1Output {

        // Flush this neuron's recognition ops first so all local scans and support queries see this frame's history.
        let created_observations = if bucket.recognition_ops.is_empty() {
            Vec::new()
        }
        else {
            neuron.apply_recognition_ops(bucket.recognition_ops)
        };
        let used_by_parents = if bucket.read_used_by { neuron.used_by_parent_ids() } else { Vec::new() };
        let scan = bucket
            .scan_info
            .map(|(offset, is_recognized)| Self::scan_candidate_neuron(neuron, offset, is_recognized));

        // Evaluate ready `Update` support and `Create` Wave-1 queries immediately on the updated history.
        let update_results = if bucket.update_queries.is_empty() {
            Vec::new()
        }
        else {
            neuron.evaluate_update_support_queries(&bucket.update_queries)
        };
        let create_results = if bucket.create_queries.is_empty() {
            Vec::new()
        }
        else {
            neuron.measure_create_queries(&bucket.create_queries, 3.0)
        };
        LearnOp1Output { created_observations, used_by_parents, scan, update_results, create_results }
    }

    /// Run all four local `update_functions` scans on one candidate neuron inside its owning column.
    fn scan_candidate_neuron(
        neuron: &Neuron,
        candidate_offset: usize,
        is_recognized: bool,
    ) -> CandidateUpdateScan {

        // Evaluate Leave worth, Cut-Split interior misses, Inline-Merge sole parent, and Join survivors.
        let leave_checks = neuron.collect_leave_checks();
        let cut_split_check = neuron.collect_cut_split_check(candidate_offset);
        let inline_merge_parent = neuron.sole_inline_merge_parent();
        let join_scan = if is_recognized { Self::scan_join_neuron(neuron) } else { None };
        CandidateUpdateScan {
            candidate_offset,
            interneuron_id: neuron.id,
            leave_checks,
            cut_split_check,
            inline_merge_parent,
            join_scan,
        }
    }

    /// Unpack Learn Op 1 outputs into created observations, refreshed scans, discovered parents,
    /// `ready_buffers`, and `create_wave1_results`.
    fn unpack_learn_op1_outputs(
        outputs: Vec<LearnOp1Output>,
        ready_pending: &[PendingUpdateSupport],
        ready_buffers: &mut [ReadySupportBuffer],
        create_wave1_results: &mut [CreateGroupReadResult],
    ) -> (Vec<(ActivationId, ObservationId)>, FxHashMap<NeuronId, CandidateUpdateScan>, Vec<NeuronId>) {

        // Collect all outputs and merge side-A / side-B support and Create Wave-1 results.
        let mut created = Vec::new();
        let mut refreshed_scans: FxHashMap<NeuronId, CandidateUpdateScan> = FxHashMap::default();
        let mut discovered_parents = Vec::new();
        for output in outputs {
            created.extend(output.created_observations);
            discovered_parents.extend(output.used_by_parents);
            if let Some(scan) = output.scan {
                refreshed_scans.insert(scan.interneuron_id, scan);
            }
            Self::merge_ready_update_results(output.update_results, ready_pending, ready_buffers);
            Self::merge_create_read_results(output.create_results, create_wave1_results);
        }
        (created, refreshed_scans, discovered_parents)
    }

    /// Merge Op-1 ready `Update` support measurements into per-candidate `ready_buffers`.
    fn merge_ready_update_results(
        results: Vec<(usize, f32, bool, f32)>,
        ready_pending: &[PendingUpdateSupport],
        ready_buffers: &mut [ReadySupportBuffer],
    ) {

        // Combine `top_a` and `top_b` via logical OR for `has_support` and `max` for supports.
        for (query_id, side_uncovered, side_has_support, side_support) in results {
            let entry = &ready_pending[query_id];
            let buffer = &mut ready_buffers[entry.ready_candidate_index];
            if let Some(leave_local) = entry.leave_check_index {
                buffer.leave_has_support[leave_local] |= side_has_support;
                buffer.leave_side_support[leave_local] = buffer.leave_side_support[leave_local].max(side_support);
            }
            if let Some(cut_local) = entry.cut_split_flat_index {
                buffer.cut_split_uncovered[cut_local] = buffer.cut_split_uncovered[cut_local].max(side_uncovered);
                buffer.cut_split_has_support[cut_local] |= side_has_support;
            }
        }
    }

    /// Scan any newly discovered parents from `missing_used_by` and return the final sorted `candidates`.
    fn resolve_extra_candidates(
        &mut self,
        known_candidates: &[NeuronId],
        recognized_interneuron_ids: &FxHashSet<NeuronId>,
        discovered_parents: Vec<NeuronId>,
        refreshed_scans: &mut FxHashMap<NeuronId, CandidateUpdateScan>,
    ) -> Vec<NeuronId> {

        // Fast path: no new parents discovered beyond `known_candidates`.
        let extra = self.filter_unscanned_candidates(known_candidates, discovered_parents);
        if extra.is_empty() { return known_candidates.to_vec(); }

        // Rare fallback (isolated edge-less activation): scan only the newly discovered parents and merge sorted.
        let tasks: Vec<(NeuronId, bool)> =
            extra.iter().copied().map(|id| (id, recognized_interneuron_ids.contains(&id))).collect();
        let extra_scans = self.dispatch(tasks, |neuron, is_recognized| {
            Self::scan_candidate_neuron(neuron, 0, is_recognized)
        });
        for scan in extra_scans {
            refreshed_scans.insert(scan.interneuron_id, scan);
        }
        let mut merged = Vec::with_capacity(known_candidates.len() + extra.len());
        merged.extend_from_slice(known_candidates);
        merged.extend_from_slice(&extra);
        merged.sort_unstable();
        merged.dedup();
        merged
    }

    /// Keep only living discovered parents that were not already in `known_candidates`, sorted ascending.
    fn filter_unscanned_candidates(
        &self,
        known_candidates: &[NeuronId],
        discovered_parents: Vec<NeuronId>,
    ) -> Vec<NeuronId> {

        // Deduplicate discovered parents and drop any already present in `known_candidates`.
        if discovered_parents.is_empty() { return Vec::new(); }
        let mut extra: Vec<NeuronId> = discovered_parents
            .into_iter()
            .filter(|&id| self.registry.is_alive(id) && known_candidates.binary_search(&id).is_err())
            .collect();
        extra.sort_unstable();
        extra.dedup();
        extra
    }

    /// Assemble the complete `UpdateScanPlan` in ascending `candidates` order, reusing Op-1
    /// `ready_buffers` for pre-scanned candidates and queuing fallback queries only for unscanned ones.
    fn assemble_update_plan(
        candidates: Vec<NeuronId>,
        ready_index_of: &FxHashMap<NeuronId, usize>,
        mut ready_buffers: Vec<ReadySupportBuffer>,
        pre_scans: &mut FxHashMap<NeuronId, PreScannedCandidate>,
        refreshed_scans: &mut FxHashMap<NeuronId, CandidateUpdateScan>,
        create_wave1_results: Vec<CreateGroupReadResult>,
    ) -> (UpdateScanPlan, Vec<PendingUpdateSupport>) {

        // Walk `candidates` in exact ascending order so Leave, Cut-Split, Inline-Merge, and Join stay deterministic.
        let mut plan = UpdateScanPlan {
            candidates,
            leave_checks: Vec::new(),
            leave_has_support: Vec::new(),
            leave_side_support: Vec::new(),
            cut_split_checks: Vec::new(),
            cut_split_uncovered: Vec::new(),
            cut_split_has_support: Vec::new(),
            inline_merge_candidates: Vec::new(),
            join_scans: Vec::new(),
            join_depth2_used_by: FxHashMap::default(),
            join_index_hits: FxHashMap::default(),
            create_wave1_results,
        };
        let mut fallback_pending = Vec::new();
        for offset in 0..plan.candidates.len() {
            let interneuron_id = plan.candidates[offset];
            let Some(scan) = Self::take_final_candidate_scan(offset, interneuron_id, refreshed_scans, pre_scans)
            else {
                continue;
            };
            let ready_buf = ready_index_of
                .get(&interneuron_id)
                .map(|&idx| std::mem::replace(&mut ready_buffers[idx], Self::empty_ready_buffer()));
            Self::append_assembled_candidate(scan, ready_buf, &mut plan, &mut fallback_pending);
        }
        (plan, fallback_pending)
    }

    /// Take the final `CandidateUpdateScan` for `interneuron_id` (preferring refreshed Op-1 scans over Hop-2 pre-scans).
    fn take_final_candidate_scan(
        offset: usize,
        interneuron_id: NeuronId,
        refreshed_scans: &mut FxHashMap<NeuronId, CandidateUpdateScan>,
        pre_scans: &mut FxHashMap<NeuronId, PreScannedCandidate>,
    ) -> Option<CandidateUpdateScan> {

        // Prefer the freshly computed Op-1 scan and align `candidate_offset`.
        let mut scan = match refreshed_scans.remove(&interneuron_id) {
            Some(refreshed) => refreshed,
            None => Self::candidate_scan_from_pre_scan(interneuron_id, pre_scans.remove(&interneuron_id)?),
        };
        scan.candidate_offset = offset;
        if let Some(check) = scan.cut_split_check.as_mut() {
            check.candidate_offset = offset;
        }
        Some(scan)
    }

    /// Convert an untouched Hop-2 `PreScannedCandidate` into a `CandidateUpdateScan`.
    fn candidate_scan_from_pre_scan(
        interneuron_id: NeuronId,
        pre: PreScannedCandidate,
    ) -> CandidateUpdateScan {

        // Non-recognized pre-scanned parents carry no `Join` scan and reuse their Hop-2 local checks verbatim.
        CandidateUpdateScan {
            candidate_offset: 0,
            interneuron_id,
            leave_checks: pre.leave_checks,
            cut_split_check: pre.cut_split_check,
            inline_merge_parent: pre.inline_merge_parent,
            join_scan: None,
        }
    }

    /// Return an empty `ReadySupportBuffer` placeholder used when moving a buffer out of `ready_buffers`.
    fn empty_ready_buffer() -> ReadySupportBuffer {

        // Construct an empty buffer with zero allocated slots.
        ReadySupportBuffer {
            leave_has_support: Vec::new(),
            leave_side_support: Vec::new(),
            cut_split_uncovered: Vec::new(),
            cut_split_has_support: Vec::new(),
        }
    }

    /// Append one assembled candidate into `plan`, copying precomputed Op-1 support or queuing fallback queries.
    fn append_assembled_candidate(
        scan: CandidateUpdateScan,
        ready_buf: Option<ReadySupportBuffer>,
        plan: &mut UpdateScanPlan,
        fallback_pending: &mut Vec<PendingUpdateSupport>,
    ) {

        // Record Inline-Merge and Join survivors immediately.
        if let Some(parent_id) = scan.inline_merge_parent {
            plan.inline_merge_candidates
                .push((scan.candidate_offset, scan.interneuron_id, parent_id));
        }
        if let Some(join_scan) = scan.join_scan {
            plan.join_scans.push(join_scan);
        }

        // Fast path: reuse support already computed inside fused Learn Op 1.
        let leave_start = plan.leave_checks.len();
        plan.leave_checks.extend(scan.leave_checks);
        let cut_split_start = plan.cut_split_has_support.len();
        if let Some(buffer) = ready_buf {
            Self::append_ready_support_buffer(buffer, scan.cut_split_check, plan);
            return;
        }

        // Unscanned candidate path: allocate empty support entries and enqueue queries for fallback Op 2.
        let added_leave = plan.leave_checks.len() - leave_start;
        plan.leave_has_support.resize(leave_start + added_leave, false);
        plan.leave_side_support.resize(leave_start + added_leave, 0.0);
        if let Some(cut_split_check) = scan.cut_split_check {
            let cut_len = cut_split_check.relations.len();
            plan.cut_split_uncovered.resize(cut_split_start + cut_len, 0.0);
            plan.cut_split_has_support.resize(cut_split_start + cut_len, false);
            Self::enqueue_candidate_support_queries(
                0,
                &plan.leave_checks[leave_start..],
                leave_start,
                Some(&cut_split_check),
                cut_split_start,
                true,
                fallback_pending,
            );
            plan.cut_split_checks.push(cut_split_check);
            return;
        }
        Self::enqueue_candidate_support_queries(
            0,
            &plan.leave_checks[leave_start..],
            leave_start,
            None,
            cut_split_start,
            true,
            fallback_pending,
        );
    }

    /// Copy one precomputed Op-1 `ReadySupportBuffer` and optional `CutSplitNeuronCheck` into `plan`.
    fn append_ready_support_buffer(
        buffer: ReadySupportBuffer,
        cut_split_check: Option<CutSplitNeuronCheck>,
        plan: &mut UpdateScanPlan,
    ) {

        // Extend `plan`'s parallel support arrays with the Op-1 measurements for this candidate.
        plan.leave_has_support.extend(buffer.leave_has_support);
        plan.leave_side_support.extend(buffer.leave_side_support);
        plan.cut_split_uncovered.extend(buffer.cut_split_uncovered);
        plan.cut_split_has_support.extend(buffer.cut_split_has_support);
        if let Some(check) = cut_split_check {
            plan.cut_split_checks.push(check);
        }
    }

    /// Enqueue deduplicated `Leave` + `Cut-Split` support queries for one candidate into `pending`.
    fn enqueue_candidate_support_queries(
        ready_candidate_index: usize,
        leave_slice: &[LeaveRelationCheck],
        leave_base: usize,
        cut_split_check: Option<&CutSplitNeuronCheck>,
        cut_split_base: usize,
        skip_failed_worth: bool,
        pending: &mut Vec<PendingUpdateSupport>,
    ) {

        // Deduplicate `K >= 3` open-thread end relations between `Cut-Split` and `Leave` when present.
        if let Some(check) = cut_split_check {
            Self::enqueue_combined_thread_queries(
                ready_candidate_index,
                check,
                cut_split_base,
                leave_slice,
                leave_base,
                skip_failed_worth,
                pending,
            );
            return;
        }
        Self::enqueue_leave_only_queries(
            ready_candidate_index,
            leave_slice,
            leave_base,
            skip_failed_worth,
            pending,
        );
    }

    /// Enqueue one query per relation of a `K >= 3` open thread, sharing end queries between
    /// `Cut-Split` (uncovered support) and `Leave` (`>= 2.0` owner support).
    fn enqueue_combined_thread_queries(
        ready_candidate_index: usize,
        cut_split_check: &CutSplitNeuronCheck,
        cut_split_base: usize,
        leave_slice: &[LeaveRelationCheck],
        leave_base: usize,
        skip_failed_worth: bool,
        pending: &mut Vec<PendingUpdateSupport>,
    ) {

        // Attach the matching `Leave` check onto end relations (`0` and `k - 1`) and owner checks onto interiors.
        let k = cut_split_check.relations.len();
        for (relation_no, relation) in cut_split_check.relations.iter().enumerate() {
            let is_interior = relation_no > 0 && relation_no + 1 < k;
            let leave_check_index =
                Self::matching_leave_support_index(leave_slice, leave_base, relation_no, skip_failed_worth);
            let needs_owner = is_interior || leave_check_index.is_some();
            pending.push(PendingUpdateSupport {
                forward: relation.clone(),
                reversed: relation.reversed(),
                owner_id: needs_owner.then_some(cut_split_check.interneuron_id),
                min_support: 2.0,
                measure_uncovered: true,
                ready_candidate_index,
                leave_check_index,
                cut_split_flat_index: Some(cut_split_base + relation_no),
            });
        }
    }

    /// Return the `Leave` check index needing support for `relation_no`, if any.
    fn matching_leave_support_index(
        leave_slice: &[LeaveRelationCheck],
        leave_base: usize,
        relation_no: usize,
        skip_failed_worth: bool,
    ) -> Option<usize> {

        // Match by `relation_no` and optionally skip checks that already failed worth.
        leave_slice
            .iter()
            .enumerate()
            .find(|(_, check)| check.relation_no == relation_no && (!skip_failed_worth || !check.fails_worth))
            .map(|(offset, _)| leave_base + offset)
    }

    /// Enqueue `Leave`-only support queries for a candidate without a `Cut-Split` check.
    fn enqueue_leave_only_queries(
        ready_candidate_index: usize,
        leave_slice: &[LeaveRelationCheck],
        leave_base: usize,
        skip_failed_worth: bool,
        pending: &mut Vec<PendingUpdateSupport>,
    ) {

        // Skip already-failed worth checks when final; remaining checks only need `has_relation_support`.
        for (offset, check) in leave_slice.iter().enumerate() {
            if skip_failed_worth && check.fails_worth { continue; }
            pending.push(PendingUpdateSupport {
                forward: check.relation.clone(),
                reversed: check.relation.reversed(),
                owner_id: Some(check.interneuron_id),
                min_support: check.min_support,
                measure_uncovered: false,
                ready_candidate_index,
                leave_check_index: Some(leave_base + offset),
                cut_split_flat_index: None,
            });
        }
    }

    /// Conditional Fallback Op 2: evaluate support for any unscanned candidates and `Join` depth-2
    /// ancestors + `function_index` lookups in one parallel `dispatch` op.
    fn evaluate_fallback_read_batch(&mut self, pending: &[PendingUpdateSupport], plan: &mut UpdateScanPlan) {

        // Precompute negated `Join` offsets and bucket fallback `Update` + `Join` reads per target neuron.
        let join_negated_offsets = Self::build_join_negated_offsets(&plan.join_scans);
        let tasks = self.group_fallback_read_tasks(pending, &plan.join_scans, &join_negated_offsets);
        if tasks.is_empty() { return; }

        // Execute fallback reads in one parallel `dispatch` op and merge results into `plan`.
        let outputs = self.dispatch(tasks, |neuron, bucket| Self::execute_fallback_read_bucket(neuron, bucket));
        Self::merge_fallback_read_outputs(outputs, pending, plan);
    }

    /// Precompute negated offsets for every candidate in `join_scans` so fallback queries borrow `&Offset`.
    fn build_join_negated_offsets(join_scans: &[JoinNeuronScan]) -> Vec<Vec<Offset>> {

        // Negate each Join candidate's offset once so reversed `function_index` lookups borrow cleanly.
        join_scans
            .iter()
            .map(|scan| {
                scan.scored_candidates
                    .iter()
                    .map(|(candidate, _)| candidate.relation.offset.negated())
                    .collect()
            })
            .collect()
    }

    /// Bucket fallback `Update` and `Join` queries by owning target `NeuronId`.
    fn group_fallback_read_tasks<'a>(
        &self,
        pending: &'a [PendingUpdateSupport],
        join_scans: &'a [JoinNeuronScan],
        join_negated_offsets: &'a [Vec<Offset>],
    ) -> Vec<(NeuronId, FallbackReadBucket<'a>)> {

        // Allocate one `FallbackReadBucket` per distinct target neuron across fallback workloads.
        let mut tasks: Vec<(NeuronId, FallbackReadBucket<'a>)> = Vec::new();
        let mut index_of: FxHashMap<NeuronId, usize> = FxHashMap::default();
        self.enqueue_fallback_update_buckets(pending, &mut tasks, &mut index_of);
        self.enqueue_fallback_join_buckets(join_scans, join_negated_offsets, &mut tasks, &mut index_of);
        tasks
    }

    /// Return a mutable reference to `target_id`'s `FallbackReadBucket`, allocating one if missing.
    fn get_or_insert_fallback_bucket<'a, 'b>(
        &self,
        target_id: NeuronId,
        tasks: &'b mut Vec<(NeuronId, FallbackReadBucket<'a>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) -> Option<&'b mut FallbackReadBucket<'a>> {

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
                FallbackReadBucket { update_queries: Vec::new(), join_index_queries: Vec::new(), read_used_by: false },
            ));
            new_pos
        };
        Some(&mut tasks[pos].1)
    }

    /// Enqueue forward (`top_a`) and reversed (`top_b`) fallback `Update` support queries into `tasks`.
    fn enqueue_fallback_update_buckets<'a>(
        &self,
        pending: &'a [PendingUpdateSupport],
        tasks: &mut Vec<(NeuronId, FallbackReadBucket<'a>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Push both orientations for every unscanned Leave / Cut-Split query.
        for (query_id, entry) in pending.iter().enumerate() {
            self.enqueue_one_fallback_update_query(query_id, &entry.forward, entry, tasks, index_of);
            self.enqueue_one_fallback_update_query(query_id, &entry.reversed, entry, tasks, index_of);
        }
    }

    /// Append one oriented `UpdateSupportQuery` into `relation.top_a`'s fallback bucket.
    fn enqueue_one_fallback_update_query<'a>(
        &self,
        query_id: usize,
        relation: &'a Relation,
        entry: &PendingUpdateSupport,
        tasks: &mut Vec<(NeuronId, FallbackReadBucket<'a>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Route to `relation.top_a().neuron_id` when allocated.
        let target_id = relation.top_a().neuron_id;
        let Some(bucket) = self.get_or_insert_fallback_bucket(target_id, tasks, index_of) else { return; };
        bucket.update_queries.push(UpdateSupportQuery {
            query_id,
            relation,
            owner_id: entry.owner_id,
            min_support: entry.min_support,
            measure_uncovered: entry.measure_uncovered,
        });
    }

    /// Enqueue `Join` depth-2 ancestor `used_by` reads and candidate `function_index` lookups into `tasks`.
    fn enqueue_fallback_join_buckets<'a>(
        &self,
        join_scans: &'a [JoinNeuronScan],
        join_negated_offsets: &'a [Vec<Offset>],
        tasks: &mut Vec<(NeuronId, FallbackReadBucket<'a>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Queue direct-parent `used_by` reads and both-side `function_index` lookups for every Join survivor.
        for (scan_idx, scan) in join_scans.iter().enumerate() {
            self.enqueue_join_depth2_parents(&scan.direct_used_by, tasks, index_of);
            self.enqueue_join_candidate_index_queries(scan_idx, scan, &join_negated_offsets[scan_idx], tasks, index_of);
        }
    }

    /// Flag each direct parent in `direct_used_by` to return its `used_by` list during fallback Op 2.
    fn enqueue_join_depth2_parents<'a>(
        &self,
        direct_used_by: &[NeuronId],
        tasks: &mut Vec<(NeuronId, FallbackReadBucket<'a>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Request `used_by` expansion on each direct parent neuron.
        for &parent_id in direct_used_by {
            if let Some(bucket) = self.get_or_insert_fallback_bucket(parent_id, tasks, index_of) {
                bucket.read_used_by = true;
            }
        }
    }

    /// Queue forward and reversed `function_index` lookups for every candidate in `scan`.
    fn enqueue_join_candidate_index_queries<'a>(
        &self,
        scan_idx: usize,
        scan: &'a JoinNeuronScan,
        negated_offsets: &'a [Offset],
        tasks: &mut Vec<(NeuronId, FallbackReadBucket<'a>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Bucket both `top_a -> (top_b, +offset)` and `top_b -> (top_a, -offset)` uniqueness lookups.
        for (cand_idx, (candidate, _)) in scan.scored_candidates.iter().enumerate() {
            let a = candidate.relation.top_a().neuron_id;
            let b = candidate.relation.top_b().neuron_id;
            if let Some(bucket) = self.get_or_insert_fallback_bucket(a, tasks, index_of) {
                bucket.join_index_queries.push((scan_idx, cand_idx, b, &candidate.relation.offset));
            }
            if let Some(bucket) = self.get_or_insert_fallback_bucket(b, tasks, index_of) {
                bucket.join_index_queries.push((scan_idx, cand_idx, a, &negated_offsets[cand_idx]));
            }
        }
    }

    /// Execute one neuron's fallback read bucket inside its owning column.
    fn execute_fallback_read_bucket(neuron: &Neuron, bucket: FallbackReadBucket<'_>) -> FallbackReadOutput {

        // Answer unscanned Update support, Join index lookups, and optional depth-2 `used_by`.
        let update_results = if bucket.update_queries.is_empty() {
            Vec::new()
        }
        else {
            neuron.evaluate_update_support_queries(&bucket.update_queries)
        };
        let join_index_results = Self::execute_join_index_queries(neuron, &bucket.join_index_queries);
        let used_by_parents = bucket.read_used_by.then(|| neuron.used_by_parent_ids());
        FallbackReadOutput { neuron_id: neuron.id, update_results, join_index_results, used_by_parents }
    }

    /// Evaluate batched `Join` `function_index` queries on `neuron`, keeping only non-empty hits.
    fn execute_join_index_queries(
        neuron: &Neuron,
        queries: &[(usize, usize, NeuronId, &Offset)],
    ) -> Vec<(usize, usize, Vec<NeuronId>)> {

        // Look up each `(neighbor, offset)` in `neuron.function_index` and retain non-empty buckets.
        let mut hits = Vec::new();
        for &(scan_idx, cand_idx, neighbor_id, offset) in queries {
            let list = neuron.lookup_function_index(neighbor_id, offset);
            if !list.is_empty() {
                hits.push((scan_idx, cand_idx, list));
            }
        }
        hits
    }

    /// Merge all fallback Op 2 `FallbackReadOutput`s into `plan`.
    fn merge_fallback_read_outputs(
        outputs: Vec<FallbackReadOutput>,
        pending: &[PendingUpdateSupport],
        plan: &mut UpdateScanPlan,
    ) {

        // Unpack unscanned Update support and Join outputs per neuron into `plan`.
        for output in outputs {
            Self::merge_fallback_update_results(output.update_results, pending, plan);
            Self::merge_join_index_results(output.join_index_results, &mut plan.join_index_hits);
            if let Some(parents) = output.used_by_parents {
                plan.join_depth2_used_by.insert(output.neuron_id, parents);
            }
        }
    }

    /// Merge per-neuron fallback `Update` support measurements into `plan`'s `Leave` and `Cut-Split` arrays.
    fn merge_fallback_update_results(
        results: Vec<(usize, f32, bool, f32)>,
        pending: &[PendingUpdateSupport],
        plan: &mut UpdateScanPlan,
    ) {

        // Combine `top_a` and `top_b` via logical OR for `has_support` and `max` for supports.
        for (query_id, side_uncovered, side_has_support, side_support) in results {
            let entry = &pending[query_id];
            if let Some(leave_index) = entry.leave_check_index {
                plan.leave_has_support[leave_index] |= side_has_support;
                plan.leave_side_support[leave_index] = plan.leave_side_support[leave_index].max(side_support);
            }
            if let Some(cut_split_index) = entry.cut_split_flat_index {
                plan.cut_split_uncovered[cut_split_index] =
                    plan.cut_split_uncovered[cut_split_index].max(side_uncovered);
                plan.cut_split_has_support[cut_split_index] |= side_has_support;
            }
        }
    }

    /// Merge per-neuron `Create` Wave-1 measurements (`max` support, union `index_hits`, OR `stripped_self_dup`).
    pub(crate) fn merge_create_read_results(
        results: Vec<(usize, f32, Vec<NeuronId>, bool)>,
        out: &mut [CreateGroupReadResult],
    ) {

        // Combine side A and side B passing supports, uniqueness index hits, and self-strip flags.
        for (group_index, side_support, index_hits, stripped_dup) in results {
            let entry = &mut out[group_index];
            entry.support = Some(entry.support.map_or(side_support, |existing| existing.max(side_support)));
            entry.index_hits.extend(index_hits);
            entry.stripped_self_dup |= stripped_dup;
        }
    }

    /// Merge per-neuron `Join` `function_index` hits into `join_index_hits`.
    fn merge_join_index_results(
        results: Vec<(usize, usize, Vec<NeuronId>)>,
        join_index_hits: &mut FxHashMap<(usize, usize), Vec<NeuronId>>,
    ) {

        // Append indexed interneuron hits under `(scan_idx, cand_idx)`.
        for (scan_idx, cand_idx, list) in results {
            join_index_hits.entry((scan_idx, cand_idx)).or_default().extend(list);
        }
    }
}
