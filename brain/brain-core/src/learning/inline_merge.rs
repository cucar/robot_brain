/// Learning Update Pass 3 — Symmetric `Inline-Merge`:
/// Collapses a redundant open-thread child whose entire `H` history is 100% covered by its sole
/// top-level (`depth == 0`) parent into that parent, splicing definitions, histories, and live `Board` Calls.
///
/// 100% column-dispatched with zero direct neuron access and zero `dispatch_living`:
/// - Op 1 (`fetch_inline_merge_reads`): reads `child_def`, `child_inners`, `parent_def`, and `used_by`
///   for all Hop 1 candidate pairs in one parallel batch and validates them locally in candidate order.
/// - Op 2 (`commit_inline_merge_op`): appends `HistoryMutation::InlineMerge` to `history_ledger`, then
///   runs one targeted `dispatch` across `{parent, child} ∪ higher_parents ∪ index_delta_targets` to
///   install `merged_def` + merge `child_inners` + match `board_edges` on `parent`, clear `child`,
///   rewrite `higher_parents` + match `board_edges`, and apply `parent`/`child` `index_deltas`.

use std::collections::VecDeque;

use rustc_hash::FxHashMap;

use crate::board::Edge;
use crate::dictionary::{Function, Relation};
use crate::storage::{
    BoardMatchRefresh, HistoryMutation, IndexDelta, InlineMergeEvent, Neuron, Thalamus,
};
use crate::types::*;

/// Per-neuron metadata read in Op 1 for validating and planning an `Inline-Merge`.
struct InlineMergeNeuronRead {
    neuron_id: NeuronId,
    function: Option<Function>,
    next_phase_id: PhaseId,
    next_relation_id: RelationId,
    used_by_parents: Vec<NeuronId>,
    child_inners: Vec<Vec<(RelationId, f32)>>,
}

/// Prepared `Inline-Merge` splice parameters ready to dispatch in Op 2.
struct PreparedInlineMerge {
    offset: usize,
    child_id: NeuronId,
    parent_id: NeuronId,
    parent_child_phase: PhaseId,
    child_to_parent_phase: FxHashMap<PhaseId, PhaseId>,
    tip_phase: PhaseId,
    merged_def: Function,
    new_next_phase_id: PhaseId,
    new_next_relation_id: RelationId,
    remapped_child_inners: Vec<Vec<(RelationId, f32)>>,
    higher_parents: Vec<NeuronId>,
    raw_index_deltas: Vec<(NeuronId, IndexDelta)>,
}

/// Per-neuron task payload for Op 2 of `Inline-Merge`.
struct InlineMergeCommitTask {
    install_parent: Option<(Function, PhaseId, RelationId, Vec<Vec<(RelationId, f32)>>)>,
    clear_child: bool,
    is_higher_parent: bool,
    index_deltas: Vec<IndexDelta>,
}

/// Per-neuron output from Op 2 of `Inline-Merge`.
struct InlineMergeCommitOutput {
    neuron_id: NeuronId,
    is_higher_parent_changed: bool,
    old_refs: Vec<NeuronId>,
    surviving_def: Option<Function>,
    board_refresh: Option<BoardMatchRefresh>,
}

impl Thalamus {
    /// Execute the first eligible `Inline-Merge` directly from Hop 1's precomputed
    /// `(candidate_offset, child_id, parent_id)` list (0 ops when empty).
    pub(crate) fn run_inline_merge_step_from_plan(
        &mut self,
        precomputed: &[(usize, NeuronId, NeuronId)],
        board_edges: &[&Edge],
    ) -> Option<(usize, InlineMergeEvent)> {
        if precomputed.is_empty() { return None; }
        self.try_inline_merge_batch(precomputed, board_edges)
    }

    /// Scan `candidates[start_cursor..]` in parallel for the next eligible `Inline-Merge`, applying
    /// `Thalamus` updates and returning `(next_cursor, InlineMergeEvent)` for `Board` sync.
    pub(crate) fn run_inline_merge_step(
        &mut self,
        candidates: &[NeuronId],
        start_cursor: usize,
        board_edges: &[&Edge],
    ) -> Option<(usize, InlineMergeEvent)> {

        // Filter `candidates[start_cursor..]` in parallel for children 100% covered by a sole parent.
        let slice = candidates.get(start_cursor..)?;
        let eligible = self.collect_inline_merge_candidates(slice);
        if eligible.is_empty() { return None; }
        let (local_next, event) = self.try_inline_merge_batch(&eligible, board_edges)?;
        Some((start_cursor + local_next, event))
    }

    /// Dispatch `neuron.sole_inline_merge_parent()` across living `candidates` in parallel.
    fn collect_inline_merge_candidates(&mut self, candidates: &[NeuronId]) -> Vec<(usize, NeuronId, NeuronId)> {

        // Build one task per living candidate preserving its slice offset.
        let tasks: Vec<(NeuronId, usize)> = candidates
            .iter()
            .enumerate()
            .filter(|&(_, &child_id)| self.registry.is_alive(child_id))
            .map(|(offset, &child_id)| (child_id, offset))
            .collect();
        self.dispatch(tasks, |neuron, offset| {
            neuron
                .sole_inline_merge_parent()
                .map(|parent_id| (offset, neuron.id, parent_id))
        })
        .into_iter()
        .flatten()
        .collect()
    }

    /// Fetch candidate child/parent metadata in Op 1, pick the first valid merge locally, and commit in Op 2.
    fn try_inline_merge_batch(
        &mut self,
        candidates: &[(usize, NeuronId, NeuronId)],
        board_edges: &[&Edge],
    ) -> Option<(usize, InlineMergeEvent)> {

        // Op 1: fetch definitions, counters, `used_by`, and child `inner` rows for all candidate pairs at once.
        let reads = self.fetch_inline_merge_reads(candidates);
        let prepared = self.select_first_valid_inline_merge(candidates, &reads)?;
        let next_cursor = prepared.offset + 1;

        // Op 2: record lazy ledger mutation and commit parent/child/higher-parent/index updates in one op.
        let event = self.commit_prepared_inline_merge(prepared, board_edges);
        Some((next_cursor, event))
    }

    /// Op 1: read all unique candidate `child_id` and `parent_id` neurons in one parallel `dispatch` op.
    fn fetch_inline_merge_reads(
        &mut self,
        candidates: &[(usize, NeuronId, NeuronId)],
    ) -> FxHashMap<NeuronId, InlineMergeNeuronRead> {

        // Deduplicate requested IDs, tracking whether each neuron acts as a child (needing `inner` history).
        let tasks = self.build_inline_merge_read_tasks(candidates);
        let outputs = self.dispatch(tasks, |neuron, is_child| Self::read_inline_merge_neuron(neuron, is_child));
        outputs.into_iter().map(|read| (read.neuron_id, read)).collect()
    }

    /// Build deduplicated `(neuron_id, is_child)` read tasks for all living candidate pairs.
    fn build_inline_merge_read_tasks(
        &self,
        candidates: &[(usize, NeuronId, NeuronId)],
    ) -> Vec<(NeuronId, bool)> {

        // Record every living child and parent ID once, flagging child IDs so they export `inner` records.
        let mut tasks: Vec<(NeuronId, bool)> = Vec::new();
        let mut index_of: FxHashMap<NeuronId, usize> = FxHashMap::default();
        for &(_, child_id, parent_id) in candidates {
            self.enqueue_inline_read_target(child_id, true, &mut tasks, &mut index_of);
            self.enqueue_inline_read_target(parent_id, false, &mut tasks, &mut index_of);
        }
        tasks
    }

    /// Insert or upgrade `(neuron_id, is_child)` inside `tasks` if `neuron_id` is alive.
    fn enqueue_inline_read_target(
        &self,
        neuron_id: NeuronId,
        is_child: bool,
        tasks: &mut Vec<(NeuronId, bool)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Skip dead neurons and set `is_child = true` if already queued as a parent.
        if !self.registry.is_alive(neuron_id) { return; }
        if let Some(&pos) = index_of.get(&neuron_id) {
            tasks[pos].1 |= is_child;
            return;
        }
        index_of.insert(neuron_id, tasks.len());
        tasks.push((neuron_id, is_child));
    }

    /// Read one neuron's `Inline-Merge` metadata inside its owning column.
    fn read_inline_merge_neuron(neuron: &Neuron, is_child: bool) -> InlineMergeNeuronRead {

        // Copy `inner` history only for candidate child neurons.
        let child_inners = if is_child {
            neuron.history.iter().map(|row| row.inner.clone()).collect()
        }
        else {
            Vec::new()
        };
        InlineMergeNeuronRead {
            neuron_id: neuron.id,
            function: neuron.function.clone(),
            next_phase_id: neuron.next_phase_id,
            next_relation_id: neuron.next_relation_id,
            used_by_parents: neuron.used_by_parent_ids(),
            child_inners,
        }
    }

    /// Validate candidate pairs in ascending order against fetched `reads` and prepare the first valid merge.
    fn select_first_valid_inline_merge(
        &self,
        candidates: &[(usize, NeuronId, NeuronId)],
        reads: &FxHashMap<NeuronId, InlineMergeNeuronRead>,
    ) -> Option<PreparedInlineMerge> {

        // Return immediately on the first candidate pair whose parent splice is valid.
        for &(offset, child_id, parent_id) in candidates {
            if let Some(prepared) = self.prepare_inline_merge(offset, child_id, parent_id, reads) {
                return Some(prepared);
            }
        }
        None
    }

    /// Validate `(child_id, parent_id)` from `reads` and precompute `merged_def`, remaps, and `index_deltas`.
    fn prepare_inline_merge(
        &self,
        offset: usize,
        child_id: NeuronId,
        parent_id: NeuronId,
        reads: &FxHashMap<NeuronId, InlineMergeNeuronRead>,
    ) -> Option<PreparedInlineMerge> {

        // Verify both neurons are alive with non-empty definitions and a valid splice direction.
        if !self.registry.is_alive(parent_id) { return None; }
        let child_read = reads.get(&child_id)?;
        let parent_read = reads.get(&parent_id)?;
        let child_def = child_read.function.as_ref()?;
        let parent_def = parent_read.function.as_ref()?;
        let (phase_number, reverse_child) = Self::validate_inline_splice(child_id, child_def, parent_def)?;

        // Allocate fresh parent phases/relations from `parent_read`'s counters and build `merged_def`.
        let parent_child_phase = parent_def.phases[phase_number];
        let mut next_phase_id = parent_read.next_phase_id;
        let mut next_relation_id = parent_read.next_relation_id;
        let (new_phases, new_relations, child_to_parent_phase, child_to_parent_relation) =
            Self::allocate_inline_splice_counters(child_def, reverse_child, &mut next_phase_id, &mut next_relation_id);
        let merged_def = Self::splice_inline_def(parent_def, phase_number, &new_phases, &new_relations)?;
        let tip_phase = Self::inline_tip_phase(child_def, &child_to_parent_phase, parent_child_phase);

        // Remap `child`'s `inner` records and precompute `parent` + `child` reverse index deltas.
        let remapped_child_inners = Self::remap_child_inners(&child_read.child_inners, &child_to_parent_relation);
        let old_parent_refs: Vec<NeuronId> = parent_def.referenced_neurons().into_iter().map(|(id, _)| id).collect();
        let child_old_refs: Vec<NeuronId> = child_def.referenced_neurons().into_iter().map(|(id, _)| id).collect();
        let mut raw_index_deltas = Vec::new();
        Self::append_function_index_deltas(parent_id, &old_parent_refs, Some(&merged_def), &mut raw_index_deltas);
        Self::append_function_index_deltas(child_id, &child_old_refs, None, &mut raw_index_deltas);
        Some(PreparedInlineMerge {
            offset,
            child_id,
            parent_id,
            parent_child_phase,
            child_to_parent_phase,
            tip_phase,
            merged_def,
            new_next_phase_id: next_phase_id,
            new_next_relation_id: next_relation_id,
            remapped_child_inners,
            higher_parents: parent_read.used_by_parents.clone(),
            raw_index_deltas,
        })
    }

    /// Verify non-empty definitions, single child occurrence in `parent_def`, and valid open-end splice direction.
    fn validate_inline_splice(
        child_id: NeuronId,
        child_def: &Function,
        parent_def: &Function,
    ) -> Option<(usize, bool)> {

        // Require non-empty definitions and exactly one phase referencing `child_id` in `parent_def`.
        if child_def.is_empty() || parent_def.is_empty() { return None; }
        let child_phases: Vec<usize> = (0..parent_def.bead_count())
            .filter(|&idx| parent_def.bead_neuron(idx) == child_id)
            .collect();
        if child_phases.len() != 1 { return None; }
        let phase_number = child_phases[0];
        let reverse_child = Self::inline_splice_direction(parent_def, child_def, phase_number)?;
        Some((phase_number, reverse_child))
    }

    /// Decide whether `child_def` splices forward (`false`) or reversed (`true`) into `parent_def` at `phase_number`,
    /// returning `None` if `parent_def` touches an interior phase or both ends touch the same open end.
    fn inline_splice_direction(parent_def: &Function, child_def: &Function, phase_number: usize) -> Option<bool> {

        // Read the child phases touched by `parent_def`'s incoming and outgoing relations at `phase_number`.
        let front_phase = *child_def.phases.front()?;
        let back_phase = *child_def.phases.back()?;
        let in_touch = parent_def
            .adjacent_relation_no(phase_number, false)
            .map(|no| parent_def.relations[no].top_b().phase_id);
        let out_touch = parent_def
            .adjacent_relation_no(phase_number, true)
            .map(|no| parent_def.relations[no].top_a().phase_id);

        // Reject touches on interior child phases or hairpin touches on the same open end.
        if [in_touch, out_touch]
            .into_iter()
            .flatten()
            .any(|touch| touch != front_phase && touch != back_phase)
        {
            return None;
        }
        match (in_touch, out_touch) {
            (Some(incoming), Some(outgoing)) if incoming == front_phase && outgoing == back_phase => Some(false),
            (Some(incoming), Some(outgoing)) if incoming == back_phase && outgoing == front_phase => Some(true),
            (Some(incoming), None) => Some(incoming == back_phase),
            (None, Some(outgoing)) => Some(outgoing == front_phase),
            _ => None,
        }
    }

    /// Allocate fresh monotonic `PhaseId`s and `RelationId`s from parent counters for `child_def`'s oriented splice.
    fn allocate_inline_splice_counters(
        child_def: &Function,
        reverse_child: bool,
        next_phase_id: &mut PhaseId,
        next_relation_id: &mut RelationId,
    ) -> (
        Vec<PhaseId>,
        Vec<Relation>,
        FxHashMap<PhaseId, PhaseId>,
        FxHashMap<RelationId, RelationId>,
    ) {

        // Orient `child_def`'s relations and phases along `parent_def`'s travel direction.
        let (oriented_relations, oriented_phases): (Vec<Relation>, Vec<PhaseId>) = if !reverse_child {
            (
                child_def.relations.iter().cloned().collect(),
                child_def.phases.iter().copied().collect(),
            )
        }
        else {
            (
                child_def.relations.iter().rev().map(Relation::reversed).collect(),
                child_def.phases.iter().rev().copied().collect(),
            )
        };
        let (new_phases, child_to_parent_phase) = Self::alloc_inline_phases(&oriented_phases, next_phase_id);
        let (new_relations, child_to_parent_relation) =
            Self::alloc_inline_relations(&oriented_relations, next_relation_id);
        (new_phases, new_relations, child_to_parent_phase, child_to_parent_relation)
    }

    /// Allocate fresh `PhaseId`s from `next_phase_id` for each phase in `oriented_phases`.
    fn alloc_inline_phases(
        oriented_phases: &[PhaseId],
        next_phase_id: &mut PhaseId,
    ) -> (Vec<PhaseId>, FxHashMap<PhaseId, PhaseId>) {

        // Mint one monotonic parent phase per child phase and record the mapping.
        let mut child_to_parent_phase = FxHashMap::default();
        let mut new_phases = Vec::with_capacity(oriented_phases.len());
        for &old_phase in oriented_phases {
            let new_phase = *next_phase_id;
            *next_phase_id += 1;
            child_to_parent_phase.insert(old_phase, new_phase);
            new_phases.push(new_phase);
        }
        (new_phases, child_to_parent_phase)
    }

    /// Allocate fresh `RelationId`s from `next_relation_id` for each relation in `oriented_relations`.
    fn alloc_inline_relations(
        oriented_relations: &[Relation],
        next_relation_id: &mut RelationId,
    ) -> (Vec<Relation>, FxHashMap<RelationId, RelationId>) {

        // Mint one monotonic parent relation ID per child relation and clone with the new ID.
        let mut child_to_parent_relation = FxHashMap::default();
        let mut new_relations = Vec::with_capacity(oriented_relations.len());
        for relation in oriented_relations {
            let new_relation_id = *next_relation_id;
            *next_relation_id += 1;
            child_to_parent_relation.insert(relation.relation_id, new_relation_id);
            let mut cloned = relation.clone();
            cloned.relation_id = new_relation_id;
            new_relations.push(cloned);
        }
        (new_relations, child_to_parent_relation)
    }

    /// Splice `new_relations` and `new_phases` into `parent_def` in place of `phase_number`,
    /// stripping the child Call off the top of the incident parent relation sides.
    fn splice_inline_def(
        parent_def: &Function,
        phase_number: usize,
        new_phases: &[PhaseId],
        new_relations: &[Relation],
    ) -> Option<Function> {

        // Strip `child` off the top of `in_relation.end_b` and `out_relation.end_a` to expose child's open ends.
        let mut next_relations: Vec<Relation> = parent_def.relations.iter().cloned().collect();
        let in_ok = parent_def
            .adjacent_relation_no(phase_number, false)
            .map_or(true, |in_no| next_relations[in_no].end_b.pop_if_lifted());
        let out_ok = parent_def
            .adjacent_relation_no(phase_number, true)
            .map_or(true, |out_no| next_relations[out_no].end_a.pop_if_lifted());
        if !in_ok || !out_ok { return None; }

        // Insert `new_relations` at `phase_number` and replace `phases[phase_number]` with `new_phases`.
        let final_relations = Self::splice_relations(next_relations, phase_number, new_relations);
        let final_phases = Self::splice_phases(&parent_def.phases, phase_number, new_phases);
        Some(Function {
            relations: final_relations,
            phases: final_phases,
            is_cycle: parent_def.is_cycle,
            is_closed_shape: parent_def.is_closed_shape,
        })
    }

    /// Insert `new_relations` into `next_relations` at `phase_number`.
    fn splice_relations(
        next_relations: Vec<Relation>,
        phase_number: usize,
        new_relations: &[Relation],
    ) -> VecDeque<Relation> {

        // Copy parent relations around the inserted child slice at `phase_number`.
        let parent_len = next_relations.len();
        let mut final_relations = VecDeque::with_capacity(parent_len + new_relations.len());
        for (idx, relation) in next_relations.into_iter().enumerate() {
            if idx == phase_number {
                final_relations.extend(new_relations.iter().cloned());
            }
            final_relations.push_back(relation);
        }
        if phase_number == parent_len {
            final_relations.extend(new_relations.iter().cloned());
        }
        final_relations
    }

    /// Replace `parent_phases[phase_number]` with `new_phases`.
    fn splice_phases(
        parent_phases: &VecDeque<PhaseId>,
        phase_number: usize,
        new_phases: &[PhaseId],
    ) -> VecDeque<PhaseId> {

        // Copy parent phases while expanding `phase_number` into the spliced child phases.
        let mut final_phases = VecDeque::with_capacity(parent_phases.len() + new_phases.len() - 1);
        for (idx, &phase_id) in parent_phases.iter().enumerate() {
            if idx == phase_number {
                final_phases.extend(new_phases.iter().copied());
            }
            else {
                final_phases.push_back(phase_id);
            }
        }
        final_phases
    }

    /// Find `child_def`'s latest phase in time and return its mapped parent `PhaseId`.
    fn inline_tip_phase(
        child_def: &Function,
        child_to_parent_phase: &FxHashMap<PhaseId, PhaseId>,
        fallback_phase: PhaseId,
    ) -> PhaseId {

        // Walk temporal offsets across `child_def` to locate the latest phase index.
        let mut tip_idx = 0usize;
        let (mut time_at, mut time_best) = (0i32, 0i32);
        for (idx, relation) in child_def.relations.iter().enumerate() {
            time_at += relation.offset[0];
            if time_at >= time_best {
                time_best = time_at;
                tip_idx = idx + 1;
            }
        }
        child_to_parent_phase
            .get(&child_def.phases[tip_idx])
            .copied()
            .unwrap_or(fallback_phase)
    }

    /// Remap `child_inners` relation IDs onto `parent`'s newly allocated relation IDs.
    fn remap_child_inners(
        child_inners: &[Vec<(RelationId, f32)>],
        child_to_parent_relation: &FxHashMap<RelationId, RelationId>,
    ) -> Vec<Vec<(RelationId, f32)>> {

        // Project every observation's inner hits through `child_to_parent_relation`.
        child_inners
            .iter()
            .map(|inner| {
                inner
                    .iter()
                    .filter_map(|&(relation_id, score)| {
                        child_to_parent_relation
                            .get(&relation_id)
                            .map(|&new_relation_id| (new_relation_id, score))
                    })
                    .collect()
            })
            .collect()
    }

    /// Op 2: append `HistoryMutation::InlineMerge` to `history_ledger`, then dispatch one combined op
    /// updating `parent`, clearing `child`, rewriting `higher_parents`, matching `board_edges`, and
    /// applying `parent`/`child` `index_deltas`.
    fn commit_prepared_inline_merge(
        &mut self,
        prepared: PreparedInlineMerge,
        board_edges: &[&Edge],
    ) -> InlineMergeEvent {

        // Mark `child_id` emptied in `Registry` and append lazy history rewrite (0 `dispatch_living`).
        let child_id = prepared.child_id;
        let parent_id = prepared.parent_id;
        let parent_child_phase = prepared.parent_child_phase;
        let child_to_parent_phase = prepared.child_to_parent_phase;
        let tip_phase = prepared.tip_phase;
        self.registry.set_has_function(child_id, false);
        self.push_history_mutation(HistoryMutation::InlineMerge {
            child_id,
            parent_id,
            parent_child_phase,
            child_to_parent_phase: child_to_parent_phase.clone(),
            tip_phase,
        });

        // Dispatch Op 2 across `{parent, child} ∪ higher_parents ∪ index_delta_targets`.
        let tasks = self.build_inline_commit_tasks(
            parent_id,
            child_id,
            (
                prepared.merged_def,
                prepared.new_next_phase_id,
                prepared.new_next_relation_id,
                prepared.remapped_child_inners,
            ),
            &prepared.higher_parents,
            prepared.raw_index_deltas,
        );
        let outputs = self.dispatch(tasks, |neuron, task| {
            Self::run_inline_commit_task(
                neuron,
                task,
                child_id,
                parent_id,
                parent_child_phase,
                &child_to_parent_phase,
                board_edges,
            )
        });

        // Collect higher-parent mutations, piggybacked board refreshes, and sync grandparent indexes if any mutated.
        let (mutated_higher_parents, board_refreshes, higher_deltas) = Self::unpack_inline_commit_outputs(outputs);
        if !higher_deltas.is_empty() {
            let grouped = self.group_index_deltas(higher_deltas);
            self.apply_index_deltas(grouped);
        }
        InlineMergeEvent {
            child_id,
            parent_id,
            parent_child_phase,
            child_to_parent_phase,
            tip_phase,
            mutated_higher_parents,
            board_refreshes,
        }
    }

    /// Merge `parent` install, `child` clear, `higher_parents` rewrite, and `index_deltas` into one task list.
    fn build_inline_commit_tasks(
        &self,
        parent_id: NeuronId,
        child_id: NeuronId,
        parent_payload: (Function, PhaseId, RelationId, Vec<Vec<(RelationId, f32)>>),
        higher_parents: &[NeuronId],
        raw_deltas: Vec<(NeuronId, IndexDelta)>,
    ) -> Vec<(NeuronId, InlineMergeCommitTask)> {

        // Seed buckets from grouped `index_deltas`, then attach parent, child, and higher-parent flags.
        let (mut tasks, mut index_of) = self.seed_inline_commit_delta_buckets(raw_deltas);
        self.get_or_insert_inline_commit_task(parent_id, &mut tasks, &mut index_of).install_parent =
            Some(parent_payload);
        self.get_or_insert_inline_commit_task(child_id, &mut tasks, &mut index_of).clear_child = true;
        for &higher_parent_id in higher_parents {
            if !self.registry.is_alive(higher_parent_id) { continue; }
            self.get_or_insert_inline_commit_task(higher_parent_id, &mut tasks, &mut index_of).is_higher_parent = true;
        }
        tasks
    }

    /// Seed `InlineMergeCommitTask` buckets from grouped `raw_deltas`.
    fn seed_inline_commit_delta_buckets(
        &self,
        raw_deltas: Vec<(NeuronId, IndexDelta)>,
    ) -> (Vec<(NeuronId, InlineMergeCommitTask)>, FxHashMap<NeuronId, usize>) {

        // Convert grouped deltas into initial per-neuron tasks indexed by `NeuronId`.
        let grouped = self.group_index_deltas(raw_deltas);
        let mut tasks = Vec::with_capacity(grouped.len());
        let mut index_of = FxHashMap::default();
        for (target_id, index_deltas) in grouped {
            index_of.insert(target_id, tasks.len());
            tasks.push((
                target_id,
                InlineMergeCommitTask {
                    install_parent: None,
                    clear_child: false,
                    is_higher_parent: false,
                    index_deltas,
                },
            ));
        }
        (tasks, index_of)
    }

    /// Return a mutable reference to `target_id`'s `InlineMergeCommitTask`, inserting an empty one if missing.
    fn get_or_insert_inline_commit_task<'a>(
        &self,
        target_id: NeuronId,
        tasks: &'a mut Vec<(NeuronId, InlineMergeCommitTask)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) -> &'a mut InlineMergeCommitTask {

        // Reuse existing bucket or open a new bucket for `target_id`.
        let pos = if let Some(&existing) = index_of.get(&target_id) {
            existing
        }
        else {
            let new_pos = tasks.len();
            index_of.insert(target_id, new_pos);
            tasks.push((
                target_id,
                InlineMergeCommitTask {
                    install_parent: None,
                    clear_child: false,
                    is_higher_parent: false,
                    index_deltas: Vec::new(),
                },
            ));
            new_pos
        };
        &mut tasks[pos].1
    }

    /// Execute one neuron's `InlineMergeCommitTask` inside its owning column.
    fn run_inline_commit_task(
        neuron: &mut Neuron,
        task: InlineMergeCommitTask,
        child_id: NeuronId,
        parent_id: NeuronId,
        parent_child_phase: PhaseId,
        child_to_parent_phase: &FxHashMap<PhaseId, PhaseId>,
        board_edges: &[&Edge],
    ) -> Option<InlineMergeCommitOutput> {

        // Apply `index_deltas` first, then execute whichever role (`parent`, `child`, or `higher_parent`) applies.
        if !task.index_deltas.is_empty() {
            neuron.apply_index_deltas(task.index_deltas);
        }
        if task.clear_child {
            neuron.function = None;
            return None;
        }
        if let Some((merged_def, next_phase_id, next_relation_id, child_inners)) = task.install_parent {
            return Some(Self::install_merged_parent_on_neuron(
                neuron,
                merged_def,
                next_phase_id,
                next_relation_id,
                &child_inners,
                board_edges,
            ));
        }
        if !task.is_higher_parent { return None; }
        Self::rewrite_higher_parent_on_neuron(
            neuron,
            child_id,
            parent_id,
            parent_child_phase,
            child_to_parent_phase,
            board_edges,
        )
    }

    /// Install `merged_def`, updated counters, and remapped `child_inners` onto `parent_neuron`, then match `board_edges`.
    fn install_merged_parent_on_neuron(
        parent_neuron: &mut Neuron,
        merged_def: Function,
        next_phase_id: PhaseId,
        next_relation_id: RelationId,
        child_inners: &[Vec<(RelationId, f32)>],
        board_edges: &[&Edge],
    ) -> InlineMergeCommitOutput {

        // Write `merged_def` and counters, merge `child_inners` into matching recent rows, rebuild indexes, and match.
        parent_neuron.function = Some(merged_def);
        parent_neuron.next_phase_id = next_phase_id;
        parent_neuron.next_relation_id = next_relation_id;
        let parent_len = parent_neuron.history.len();
        let child_len = child_inners.len();
        let take = parent_len.min(child_len);
        for offset in 0..take {
            let parent_row = &mut parent_neuron.history[parent_len - 1 - offset];
            parent_row.inner.extend(child_inners[child_len - 1 - offset].iter().copied());
        }
        parent_neuron.rebuild_indexes();
        let (function, matches) = parent_neuron.refresh_edge_matches(board_edges);
        InlineMergeCommitOutput {
            neuron_id: parent_neuron.id,
            is_higher_parent_changed: false,
            old_refs: Vec::new(),
            surviving_def: None,
            board_refresh: Some(BoardMatchRefresh { interneuron_id: parent_neuron.id, function, matches }),
        }
    }

    /// Rewrite `child_id` frames onto `parent_id` inside `higher_parent.function` and match `board_edges` if changed.
    fn rewrite_higher_parent_on_neuron(
        higher_parent: &mut Neuron,
        child_id: NeuronId,
        parent_id: NeuronId,
        parent_child_phase: PhaseId,
        child_to_parent_phase: &FxHashMap<PhaseId, PhaseId>,
        board_edges: &[&Edge],
    ) -> Option<InlineMergeCommitOutput> {

        // Snapshot old references and rewrite both stacks on every relation of `higher_parent`.
        let def = higher_parent.function.as_mut()?;
        let old_refs: Vec<NeuronId> = def.referenced_neurons().into_iter().map(|(id, _)| id).collect();
        let mut changed = false;
        for relation in &mut def.relations {
            changed |= relation
                .end_a
                .rewrite_inline(child_id, parent_id, parent_child_phase, child_to_parent_phase);
            changed |= relation
                .end_b
                .rewrite_inline(child_id, parent_id, parent_child_phase, child_to_parent_phase);
        }
        if !changed { return None; }
        let surviving_def = higher_parent.function.clone();
        let (function, matches) = higher_parent.refresh_edge_matches(board_edges);
        Some(InlineMergeCommitOutput {
            neuron_id: higher_parent.id,
            is_higher_parent_changed: true,
            old_refs,
            surviving_def,
            board_refresh: Some(BoardMatchRefresh { interneuron_id: higher_parent.id, function, matches }),
        })
    }

    /// Unpack Op 2 outputs into `(mutated_higher_parents, board_refreshes, higher_deltas)`.
    fn unpack_inline_commit_outputs(
        outputs: Vec<Option<InlineMergeCommitOutput>>,
    ) -> (Vec<NeuronId>, Vec<BoardMatchRefresh>, Vec<(NeuronId, IndexDelta)>) {

        // Collect board refreshes and emit index deltas for any higher parent whose `Function` changed.
        let mut mutated_higher_parents = Vec::new();
        let mut board_refreshes = Vec::new();
        let mut higher_deltas = Vec::new();
        for output in outputs.into_iter().flatten() {
            if let Some(refresh) = output.board_refresh {
                board_refreshes.push(refresh);
            }
            if !output.is_higher_parent_changed { continue; }
            mutated_higher_parents.push(output.neuron_id);
            Self::append_function_index_deltas(
                output.neuron_id,
                &output.old_refs,
                output.surviving_def.as_ref(),
                &mut higher_deltas,
            );
        }
        (mutated_higher_parents, board_refreshes, higher_deltas)
    }
}
