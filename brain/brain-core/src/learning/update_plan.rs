/// Consolidated 2-hop parallel observer & scanner for `update_functions`:
/// - Hop 1 (`apply_ops_and_collect_scans`): visits every neuron in `ops ∪ candidates` once inside its
///   owning column to apply staged `RecognitionOp`s and immediately compute local `Leave` worth,
///   `Cut-Split` interior misses, `Inline-Merge` sole-parent check, and (for recognized interneurons)
///   `Join` positive-gain candidates while the neuron is hot in cache.
/// - Hop 2 (`evaluate_update_plan_supports`): dispatches all `Leave` and `Cut-Split` support queries
///   across `top_a` and `top_b` in one parallel batch, deduplicating shared end relations on `K >= 3` threads.

use rustc_hash::{FxHashMap, FxHashSet};

use super::types::{CandidateUpdateScan, PendingUpdateSupport, UpdateScanPlan};
use crate::dictionary::Relation;
use crate::storage::{CutSplitNeuronCheck, LeaveRelationCheck, Neuron, RecognitionOp, Thalamus, UpdateSupportQuery};
use crate::types::*;

impl Thalamus {
    /// Flush `ops` and run the consolidated 2-hop parallel scan for `update_functions` across
    /// `candidates` and `recognized_interneuron_ids`, returning `(created_observations, UpdateScanPlan)`.
    pub(crate) fn observe_and_scan_update_plan(
        &mut self,
        ops: Vec<(NeuronId, RecognitionOp)>,
        candidates: &[NeuronId],
        recognized_interneuron_ids: &FxHashSet<NeuronId>,
    ) -> (Vec<(ActivationId, ObservationId)>, UpdateScanPlan) {

        // Hop 1: apply staged `RecognitionOp`s and run all local candidate checks in one parallel dispatch.
        let (created_observations, scans) =
            self.apply_ops_and_collect_scans(ops, candidates, recognized_interneuron_ids);

        // Assemble per-pass buffers and deduplicated Hop 2 support queries from Hop 1 results.
        let (mut plan, pending_queries) = Self::build_update_plan_and_queries(scans);
        if pending_queries.is_empty() { return (created_observations, plan); }

        // Hop 2: answer all `Leave` and `Cut-Split` support queries across `top_a` and `top_b` in one batch.
        self.evaluate_update_plan_supports(&pending_queries, &mut plan);
        (created_observations, plan)
    }

    /// Hop 1: group `ops` and `candidates` by owning neuron and run one combined `&mut Neuron` task
    /// per touched neuron, preserving per-neuron op order and ascending candidate scan order.
    fn apply_ops_and_collect_scans(
        &mut self,
        ops: Vec<(NeuronId, RecognitionOp)>,
        candidates: &[NeuronId],
        recognized_interneuron_ids: &FxHashSet<NeuronId>,
    ) -> (Vec<(ActivationId, ObservationId)>, Vec<CandidateUpdateScan>) {

        // Seed tasks with living candidates in ascending offset order, then attach all recognition ops.
        let tasks = self.group_observe_and_scan_tasks(ops, candidates, recognized_interneuron_ids);
        let outputs = self.dispatch(tasks, |neuron, (neuron_ops, candidate_info)| {
            Self::run_observe_and_scan_for_neuron(neuron, neuron_ops, candidate_info)
        });

        // Unpack created `(ActivationId, ObservationId)` pairs and candidate scans (already in candidate order).
        let mut created = Vec::new();
        let mut scans = Vec::with_capacity(candidates.len());
        for (neuron_created, scan) in outputs {
            created.extend(neuron_created);
            if let Some(scan) = scan {
                scans.push(scan);
            }
        }
        (created, scans)
    }

    /// Group `candidates` (first, preserving ascending offset order) and `ops` (preserving per-neuron
    /// op order) into one task per touched living neuron.
    fn group_observe_and_scan_tasks(
        &self,
        ops: Vec<(NeuronId, RecognitionOp)>,
        candidates: &[NeuronId],
        recognized_interneuron_ids: &FxHashSet<NeuronId>,
    ) -> Vec<(NeuronId, (Vec<RecognitionOp>, Option<(usize, bool)>))> {

        // Seed one slot per living candidate interneuron so returned scans stay in ascending candidate order.
        let mut tasks: Vec<(NeuronId, (Vec<RecognitionOp>, Option<(usize, bool)>))> =
            Vec::with_capacity(candidates.len());
        let mut slots: FxHashMap<NeuronId, usize> = FxHashMap::default();
        self.seed_candidate_scan_slots(candidates, recognized_interneuron_ids, &mut tasks, &mut slots);

        // Append every `RecognitionOp` into its owning neuron's task bucket in exact arrival order.
        for (neuron_id, op) in ops {
            if let Some(&slot) = slots.get(&neuron_id) {
                tasks[slot].1.0.push(op);
                continue;
            }
            if self.neuron(neuron_id).is_none() { continue; }
            slots.insert(neuron_id, tasks.len());
            tasks.push((neuron_id, (vec![op], None)));
        }
        tasks
    }

    /// Populate `tasks` and `slots` with every living candidate interneuron in ascending slice offset order.
    fn seed_candidate_scan_slots(
        &self,
        candidates: &[NeuronId],
        recognized_interneuron_ids: &FxHashSet<NeuronId>,
        tasks: &mut Vec<(NeuronId, (Vec<RecognitionOp>, Option<(usize, bool)>))>,
        slots: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Skip retired or missing candidates while recording each living candidate's offset and recognized flag.
        for (offset, &interneuron_id) in candidates.iter().enumerate() {
            if !self.registry.is_alive(interneuron_id) || self.neuron(interneuron_id).is_none() { continue; }
            let is_recognized = recognized_interneuron_ids.contains(&interneuron_id);
            slots.insert(interneuron_id, tasks.len());
            tasks.push((interneuron_id, (Vec::new(), Some((offset, is_recognized)))));
        }
    }

    /// Apply `neuron_ops` on `neuron` and, when `candidate_info` is `Some`, immediately run all four
    /// local `update_functions` scans on the freshly updated neuron inside its owning column.
    fn run_observe_and_scan_for_neuron(
        neuron: &mut Neuron,
        neuron_ops: Vec<RecognitionOp>,
        candidate_info: Option<(usize, bool)>,
    ) -> (Vec<(ActivationId, ObservationId)>, Option<CandidateUpdateScan>) {

        // Flush this neuron's recognition ops first so local history and indexes reflect the current frame.
        let created = if neuron_ops.is_empty() {
            Vec::new()
        }
        else {
            neuron.apply_recognition_ops(neuron_ops)
        };
        let Some((candidate_offset, is_recognized)) = candidate_info else { return (created, None); };

        // Run all four local candidate scans immediately while `neuron` is hot in cache.
        let leave_checks = neuron.collect_leave_checks();
        let cut_split_check = neuron.collect_cut_split_check(candidate_offset);
        let inline_merge_parent = neuron.sole_inline_merge_parent();
        let join_candidates = if is_recognized {
            Self::score_join_candidates_for_neuron(neuron)
        }
        else {
            Vec::new()
        };
        let scan = CandidateUpdateScan {
            candidate_offset,
            interneuron_id: neuron.id,
            leave_checks,
            cut_split_check,
            inline_merge_parent,
            join_candidates,
        };
        (created, Some(scan))
    }

    /// Unpack Hop 1 `scans` into `UpdateScanPlan` buffers and deduplicated Hop 2 support queries.
    fn build_update_plan_and_queries(
        scans: Vec<CandidateUpdateScan>,
    ) -> (UpdateScanPlan, Vec<PendingUpdateSupport>) {

        // Collect all per-pass vectors in candidate order while deduplicating `K >= 3` end relations.
        let mut plan = UpdateScanPlan {
            leave_checks: Vec::new(),
            leave_has_support: Vec::new(),
            cut_split_checks: Vec::new(),
            cut_split_uncovered: Vec::new(),
            cut_split_has_support: Vec::new(),
            inline_merge_candidates: Vec::new(),
            join_candidates: Vec::new(),
        };
        let mut pending = Vec::new();
        for scan in scans {
            Self::append_candidate_scan(scan, &mut plan, &mut pending);
        }
        plan.leave_has_support = vec![false; plan.leave_checks.len()];
        plan.cut_split_uncovered = vec![0.0f32; plan.cut_split_has_support.len()];
        (plan, pending)
    }

    /// Append one candidate's Hop 1 bundle into `plan` and enqueue its deduplicated Hop 2 support queries.
    fn append_candidate_scan(
        scan: CandidateUpdateScan,
        plan: &mut UpdateScanPlan,
        pending: &mut Vec<PendingUpdateSupport>,
    ) {

        // Record Inline-Merge and Join survivors immediately (neither needs Hop 2 support queries).
        if let Some(parent_id) = scan.inline_merge_parent {
            plan.inline_merge_candidates
                .push((scan.candidate_offset, scan.interneuron_id, parent_id));
        }
        if !scan.join_candidates.is_empty() {
            plan.join_candidates.push((scan.interneuron_id, scan.join_candidates));
        }

        // Enqueue deduplicated Leave + Cut-Split support queries when `cut_split_check` is present.
        let leave_start = plan.leave_checks.len();
        plan.leave_checks.extend(scan.leave_checks);
        let leave_slice = &plan.leave_checks[leave_start..];
        if let Some(cut_split_check) = scan.cut_split_check {
            let cut_split_start = plan.cut_split_has_support.len();
            plan.cut_split_has_support
                .resize(cut_split_start + cut_split_check.relations.len(), false);
            Self::enqueue_combined_thread_queries(
                &cut_split_check,
                cut_split_start,
                leave_slice,
                leave_start,
                pending,
            );
            plan.cut_split_checks.push(cut_split_check);
            return;
        }

        // Non-Cut-Split candidate: enqueue only `Leave` checks that passed worth.
        Self::enqueue_leave_only_queries(leave_slice, leave_start, pending);
    }

    /// Enqueue one Hop 2 query per relation of a `K >= 3` open thread, sharing end queries between
    /// `Cut-Split` (uncovered support) and `Leave` (`>= 2.0` owner support).
    fn enqueue_combined_thread_queries(
        cut_split_check: &CutSplitNeuronCheck,
        cut_split_start: usize,
        leave_slice: &[LeaveRelationCheck],
        leave_start: usize,
        pending: &mut Vec<PendingUpdateSupport>,
    ) {

        // Attach the matching `Leave` check onto end relations (`0` and `k - 1`) and owner checks onto interiors.
        let k = cut_split_check.relations.len();
        for (relation_no, relation) in cut_split_check.relations.iter().enumerate() {
            let is_interior = relation_no > 0 && relation_no + 1 < k;
            let leave_check_index = Self::matching_leave_support_index(leave_slice, leave_start, relation_no);
            let needs_owner = is_interior || leave_check_index.is_some();
            pending.push(PendingUpdateSupport {
                forward: relation.clone(),
                reversed: relation.reversed(),
                owner_id: needs_owner.then_some(cut_split_check.interneuron_id),
                min_support: 2.0,
                measure_uncovered: true,
                leave_check_index,
                cut_split_flat_index: Some(cut_split_start + relation_no),
            });
        }
    }

    /// Return the global `plan.leave_checks` index needing support for `relation_no`, if any.
    fn matching_leave_support_index(
        leave_slice: &[LeaveRelationCheck],
        leave_start: usize,
        relation_no: usize,
    ) -> Option<usize> {

        // Match by `relation_no` and skip checks that already failed worth.
        leave_slice
            .iter()
            .enumerate()
            .find(|(_, check)| check.relation_no == relation_no && !check.fails_worth)
            .map(|(offset, _)| leave_start + offset)
    }

    /// Enqueue `Leave`-only Hop 2 queries for a candidate without a `Cut-Split` check.
    fn enqueue_leave_only_queries(
        leave_slice: &[LeaveRelationCheck],
        leave_start: usize,
        pending: &mut Vec<PendingUpdateSupport>,
    ) {

        // Skip checks that already failed worth; remaining checks only need `has_relation_support`.
        for (offset, check) in leave_slice.iter().enumerate() {
            if check.fails_worth { continue; }
            pending.push(PendingUpdateSupport {
                forward: check.relation.clone(),
                reversed: check.relation.reversed(),
                owner_id: Some(check.interneuron_id),
                min_support: check.min_support,
                measure_uncovered: false,
                leave_check_index: Some(leave_start + offset),
                cut_split_flat_index: None,
            });
        }
    }

    /// Hop 2: dispatch all `pending` support queries across `top_a` and `top_b` in one parallel
    /// batch and merge the results into `plan`.
    fn evaluate_update_plan_supports(&self, pending: &[PendingUpdateSupport], plan: &mut UpdateScanPlan) {

        // Group both `top_a` (forward) and `top_b` (reversed) queries by target neuron and dispatch once.
        let tasks = self.group_update_support_queries(pending);
        let batches = self.dispatch_read(tasks, |neuron, queries| neuron.evaluate_update_support_queries(&queries));
        Self::merge_update_support_results(batches, pending, plan);
    }

    /// Group forward (`top_a`) and reversed (`top_b`) support queries by target neuron for one parallel hop.
    fn group_update_support_queries<'a>(
        &self,
        pending: &'a [PendingUpdateSupport],
    ) -> Vec<(NeuronId, Vec<UpdateSupportQuery<'a>>)> {

        // Bucket both sides per target neuron so each owning column evaluates its neuron once.
        let mut tasks: Vec<(NeuronId, Vec<UpdateSupportQuery<'a>>)> = Vec::new();
        let mut slots: FxHashMap<NeuronId, usize> = FxHashMap::default();
        for (query_id, entry) in pending.iter().enumerate() {
            self.enqueue_update_support_side(&mut tasks, &mut slots, query_id, &entry.forward, entry);
            self.enqueue_update_support_side(&mut tasks, &mut slots, query_id, &entry.reversed, entry);
        }
        tasks
    }

    /// Append one oriented `UpdateSupportQuery` into `relation.top_a`'s bucket when that neuron exists.
    fn enqueue_update_support_side<'a>(
        &self,
        tasks: &mut Vec<(NeuronId, Vec<UpdateSupportQuery<'a>>)>,
        slots: &mut FxHashMap<NeuronId, usize>,
        query_id: usize,
        relation: &'a Relation,
        entry: &PendingUpdateSupport,
    ) {

        // Skip missing neurons (their support is zero) and bucket existing ones by `NeuronId`.
        let target_id = relation.top_a().neuron_id;
        if self.neuron(target_id).is_none() { return; }
        let query = UpdateSupportQuery {
            query_id,
            relation,
            owner_id: entry.owner_id,
            min_support: entry.min_support,
            measure_uncovered: entry.measure_uncovered,
        };
        if let Some(&slot) = slots.get(&target_id) {
            tasks[slot].1.push(query);
            return;
        }
        slots.insert(target_id, tasks.len());
        tasks.push((target_id, vec![query]));
    }

    /// Merge Hop 2 `(query_id, side_uncovered, side_has_support)` results into `plan`'s `Leave` and `Cut-Split` arrays.
    fn merge_update_support_results(
        batches: Vec<Vec<(usize, f32, bool)>>,
        pending: &[PendingUpdateSupport],
        plan: &mut UpdateScanPlan,
    ) {

        // Combine `top_a` and `top_b` via logical OR for `has_support` and `max` for uncovered support.
        for (query_id, side_uncovered, side_has_support) in batches.into_iter().flatten() {
            let entry = &pending[query_id];
            if let Some(leave_index) = entry.leave_check_index {
                plan.leave_has_support[leave_index] |= side_has_support;
            }
            if let Some(cut_split_index) = entry.cut_split_flat_index {
                plan.cut_split_uncovered[cut_split_index] =
                    plan.cut_split_uncovered[cut_split_index].max(side_uncovered);
                plan.cut_split_has_support[cut_split_index] |= side_has_support;
            }
        }
    }
}
