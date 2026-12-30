/// Learning Update Pass 3 — Symmetric `Inline-Merge`:
/// Collapses a redundant open-thread child whose entire `H` history is 100% covered by its sole
/// top-level (`depth == 0`) parent into that parent, splicing definitions, histories, and live `Board` Calls.

use std::collections::VecDeque;

use rustc_hash::FxHashMap;

use crate::brain::Brain;
use crate::dictionary::{Function, Relation};
use crate::storage::{InlineMergeEvent, Neuron, Thalamus};
use crate::types::*;

impl Brain {
    /// Drive `Inline-Merge` through `Thalamus::run_inline_merge_step`, applying board splices and
    /// immediate recognition only when a child actually merges into its sole parent.
    pub(super) fn run_inline_merge_pass(&mut self, candidates: &[NeuronId]) {

        // Advance through `candidates` in coarse steps; returns immediately after 1 call when no merges fire.
        let mut cursor = 0usize;
        while let Some((next_cursor, event)) = self.thalamus.run_inline_merge_step(candidates, cursor) {
            self.apply_inline_merge_event(event);
            cursor = next_cursor;
        }
    }

    /// Apply one `InlineMergeEvent` to `Board`, refresh affected edge matches, queue the retired child,
    /// and immediately recognize the merged parent.
    fn apply_inline_merge_event(&mut self, event: InlineMergeEvent) {

        // Splice live child Calls into their parent Call on `Board` and refresh any rewritten higher parents.
        let stale_edges = self.board.inline_child_calls(
            event.child_id,
            event.parent_id,
            event.parent_child_phase,
            &event.child_to_parent_phase,
            event.tip_phase,
        );
        for higher_parent_id in event.mutated_higher_parents {
            self.refresh_interneuron_edge_matches(higher_parent_id);
        }

        // Clear retired child matches, refresh parent + rewritten edges, queue decommissioning, and recognize parent.
        self.board.clear_relation_matches(event.child_id);
        self.refresh_interneuron_edge_matches(event.parent_id);
        self.refresh_edge_matches(&stale_edges);
        self.last_stats.retired += 1;
        self.queue_decommission(event.child_id);
        self.recognize_interneuron(event.parent_id);
    }
}

impl Thalamus {
    /// Scan `candidates[start_cursor..]` for the next eligible `Inline-Merge`, applying all `Thalamus`
    /// function/history/index rewrites and returning `(next_cursor, InlineMergeEvent)` for `Board` sync.
    pub(crate) fn run_inline_merge_step(
        &mut self,
        candidates: &[NeuronId],
        start_cursor: usize,
    ) -> Option<(usize, InlineMergeEvent)> {

        // Return immediately on the first candidate that inline-merges so `Brain` updates `Board` and recognizes parent.
        for (offset, &child_id) in candidates.get(start_cursor..)?.iter().enumerate() {
            if let Some(event) = self.try_inline_merge_child(child_id) {
                return Some((start_cursor + offset + 1, event));
            }
        }
        None
    }

    /// Collapse redundant open-thread child `child_id` into its sole top-level parent `parent_id`
    /// inside `Thalamus`, returning `Some(InlineMergeEvent)` for `Board` splicing when merged.
    fn try_inline_merge_child(&mut self, child_id: NeuronId) -> Option<InlineMergeEvent> {

        // Validate sole-parent inline-merge preconditions and resolve the splice phase and direction.
        let (child_def, parent_id, parent_def, phase_number, reverse_child) =
            self.resolve_inline_merge_plan(child_id)?;

        // Allocate fresh parent phases/relations and splice `child_def` into `parent_def`.
        let old_parent_refs = self.definition_references(parent_id);
        let child_old_refs = self.definition_references(child_id);
        let parent_child_phase = parent_def.phases[phase_number];
        let (new_phases, new_relations, child_to_parent_phase, child_to_parent_relation) =
            self.allocate_inline_splice(parent_id, &child_def, reverse_child);
        let merged_def = Self::splice_inline_def(&parent_def, phase_number, &new_phases, &new_relations)?;
        let tip_phase = Self::inline_tip_phase(&child_def, &child_to_parent_phase, parent_child_phase);

        // Install the merged function, propagate history/higher-parent rewrites, and clear `child_id`.
        self.install_inline_merged_parent(child_id, parent_id, merged_def, &child_to_parent_relation);
        let mutated_higher_parents = self.propagate_inline_merge(
            child_id,
            parent_id,
            parent_child_phase,
            &child_to_parent_phase,
            tip_phase,
        );
        self.finalize_inline_merge_indexes(child_id, parent_id, &old_parent_refs, &child_old_refs);
        Some(InlineMergeEvent {
            child_id,
            parent_id,
            parent_child_phase,
            child_to_parent_phase,
            tip_phase,
            mutated_higher_parents,
        })
    }

    /// Verify all inline-merge preconditions for `child_id` and return
    /// `(child_def, parent_id, parent_def, phase_number, reverse_child)` if eligible.
    fn resolve_inline_merge_plan(&self, child_id: NeuronId) -> Option<(Function, NeuronId, Function, usize, bool)> {

        // Require a living sole top-level parent with a non-empty function.
        let (child_def, parent_id) = self.sole_inline_merge_parent(child_id)?;
        if !self.registry.is_alive(parent_id) { return None; }
        let parent_def = self.def_of(parent_id)?.clone();
        if parent_def.is_empty() { return None; }

        // Require `parent_def` to mention `child_id` at exactly one phase and only at its open ends.
        let child_phases: Vec<usize> = (0..parent_def.bead_count())
            .filter(|&idx| parent_def.bead_neuron(idx) == child_id)
            .collect();
        if child_phases.len() != 1 { return None; }
        let phase_number = child_phases[0];
        let reverse_child = Self::inline_splice_direction(&parent_def, &child_def, phase_number)?;
        Some((child_def, parent_id, parent_def, phase_number, reverse_child))
    }

    /// Return `(child_def, parent_id)` when `child_id` is a living open thread whose history is
    /// 100% covered by its sole top-level (`depth == 0`) parent.
    fn sole_inline_merge_parent(&self, child_id: NeuronId) -> Option<(Function, NeuronId)> {

        // Require a living open-thread interneuron with non-empty history.
        if !self.registry.is_alive(child_id) { return None; }
        let child_neuron = self.neuron(child_id)?;
        let child_def = child_neuron.function.as_ref()?;
        if child_def.is_cycle || child_def.is_empty() || child_neuron.history.is_empty() { return None; }

        // Confirm every historical Call is covered by `first_parent` and no other `depth == 0` parent exists.
        let first_parent = child_neuron.history.front()?.covered_by?;
        if !child_neuron.history.iter().all(|row| row.covered_by == Some(first_parent)) { return None; }
        let top_parents: Vec<NeuronId> = child_neuron
            .used_by
            .iter()
            .filter(|&&(_, depth)| depth == 0)
            .map(|&(parent_id, _)| parent_id)
            .collect();
        if top_parents.len() != 1 || top_parents[0] != first_parent { return None; }
        Some((child_def.clone(), first_parent))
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

    /// Allocate fresh monotonic `PhaseId`s and `RelationId`s on `parent_id` for `child_def`'s oriented splice.
    fn allocate_inline_splice(
        &mut self,
        parent_id: NeuronId,
        child_def: &Function,
        reverse_child: bool,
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

        // Allocate mapped phases and relations from `parent_id`'s monotonic counters.
        let parent_neuron = self.neuron_mut(parent_id).unwrap();
        let (new_phases, child_to_parent_phase) = Self::alloc_inline_phases(parent_neuron, &oriented_phases);
        let (new_relations, child_to_parent_relation) =
            Self::alloc_inline_relations(parent_neuron, &oriented_relations);
        (new_phases, new_relations, child_to_parent_phase, child_to_parent_relation)
    }

    /// Allocate fresh `PhaseId`s on `parent_neuron` for each phase in `oriented_phases`.
    fn alloc_inline_phases(
        parent_neuron: &mut Neuron,
        oriented_phases: &[PhaseId],
    ) -> (Vec<PhaseId>, FxHashMap<PhaseId, PhaseId>) {

        // Mint one monotonic parent phase per child phase and record the mapping.
        let mut child_to_parent_phase = FxHashMap::default();
        let mut new_phases = Vec::with_capacity(oriented_phases.len());
        for &old_phase in oriented_phases {
            let new_phase = parent_neuron.alloc_phase_id();
            child_to_parent_phase.insert(old_phase, new_phase);
            new_phases.push(new_phase);
        }
        (new_phases, child_to_parent_phase)
    }

    /// Allocate fresh `RelationId`s on `parent_neuron` for each relation in `oriented_relations`.
    fn alloc_inline_relations(
        parent_neuron: &mut Neuron,
        oriented_relations: &[Relation],
    ) -> (Vec<Relation>, FxHashMap<RelationId, RelationId>) {

        // Mint one monotonic parent relation ID per child relation and clone with the new ID.
        let mut child_to_parent_relation = FxHashMap::default();
        let mut new_relations = Vec::with_capacity(oriented_relations.len());
        for relation in oriented_relations {
            let new_relation_id = parent_neuron.alloc_relation_id();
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

    /// Install `merged_def` onto `parent_id`, carry over `child_id`'s remapped `inner` records 1-to-1,
    /// and rebuild `parent_id`'s history indexes.
    fn install_inline_merged_parent(
        &mut self,
        child_id: NeuronId,
        parent_id: NeuronId,
        merged_def: Function,
        child_to_parent_relation: &FxHashMap<RelationId, RelationId>,
    ) {

        // Remap `child_id`'s historical `inner` records to `parent_id`'s new relation IDs.
        let child_inners: Vec<Vec<(RelationId, f32)>> = self
            .neuron(child_id)
            .unwrap()
            .history
            .iter()
            .map(|row| {
                row.inner
                    .iter()
                    .filter_map(|&(relation_id, score)| {
                        child_to_parent_relation
                            .get(&relation_id)
                            .map(|&new_relation_id| (new_relation_id, score))
                    })
                    .collect()
            })
            .collect();

        // Write `merged_def`, merge `child_inners` into `parent_id`'s matching recent observations, and re-index.
        let parent_neuron = self.neuron_mut(parent_id).unwrap();
        parent_neuron.function = Some(merged_def);
        let parent_len = parent_neuron.history.len();
        let child_len = child_inners.len();
        let take = parent_len.min(child_len);
        for offset in 0..take {
            let parent_row = &mut parent_neuron.history[parent_len - 1 - offset];
            let child_inner = &child_inners[child_len - 1 - offset];
            parent_row.inner.extend(child_inner.iter().copied());
        }
        parent_neuron.rebuild_indexes();
    }

    /// Rewrite living neuron histories and higher `used_by` parent functions after inlining
    /// `child_id` into `parent_id`, returning the IDs of higher parents whose functions changed.
    fn propagate_inline_merge(
        &mut self,
        child_id: NeuronId,
        parent_id: NeuronId,
        parent_child_phase: PhaseId,
        child_to_parent_phase: &FxHashMap<PhaseId, PhaseId>,
        tip_phase: PhaseId,
    ) -> Vec<NeuronId> {

        // Rewrite histories on every living neuron in parallel.
        let higher_parents = self.used_by_parents(parent_id);
        self.dispatch_living(|neuron| {
            neuron.rewrite_inline_merge(child_id, parent_id, parent_child_phase, child_to_parent_phase, tip_phase);
        });

        // Rewrite stacks inside every higher parent's `Function` and collect the IDs that changed.
        let mut mutated_higher_parents = Vec::new();
        for higher_parent_id in higher_parents {
            if self.rewrite_higher_parent_inline(
                higher_parent_id,
                child_id,
                parent_id,
                parent_child_phase,
                child_to_parent_phase,
            ) {
                mutated_higher_parents.push(higher_parent_id);
            }
        }
        mutated_higher_parents
    }

    /// Rewrite `child_id` frames onto `parent_id` inside one higher parent's `Function` and sync its indexes.
    /// Returns `true` if `higher_parent_id`'s function changed.
    fn rewrite_higher_parent_inline(
        &mut self,
        higher_parent_id: NeuronId,
        child_id: NeuronId,
        parent_id: NeuronId,
        parent_child_phase: PhaseId,
        child_to_parent_phase: &FxHashMap<PhaseId, PhaseId>,
    ) -> bool {

        // Snapshot previous references and rewrite both stacks on every relation of `higher_parent_id`.
        let old_refs = self.definition_references(higher_parent_id);
        let Some(higher_parent) = self.neuron_mut(higher_parent_id) else { return false; };
        let Some(def) = &mut higher_parent.function else { return false; };
        let mut changed = false;
        for relation in &mut def.relations {
            changed |= relation
                .end_a
                .rewrite_inline(child_id, parent_id, parent_child_phase, child_to_parent_phase);
            changed |= relation
                .end_b
                .rewrite_inline(child_id, parent_id, parent_child_phase, child_to_parent_phase);
        }

        // Sync reverse indexes only if `higher_parent_id`'s function actually changed.
        if changed {
            self.sync_interneuron_indexes(higher_parent_id, &old_refs);
        }
        changed
    }

    /// Sync `parent_id` indexes and clear `child_id`'s function and reverse indexes inside `Thalamus`.
    fn finalize_inline_merge_indexes(
        &mut self,
        child_id: NeuronId,
        parent_id: NeuronId,
        old_parent_refs: &[NeuronId],
        child_old_refs: &[NeuronId],
    ) {

        // Sync `parent_id` indexes, then clear `child_id`'s function and reverse indexes.
        self.sync_interneuron_indexes(parent_id, old_parent_refs);
        if let Some(child_neuron) = self.neuron_mut(child_id) {
            child_neuron.function = None;
        }
        self.sync_interneuron_indexes(child_id, child_old_refs);
    }
}
