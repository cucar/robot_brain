/// Thread `Cut-Split` (single-edit-per-interneuron-per-frame selection and parallel commit):
/// Splits an open thread of length `>= 3` at its worst failing interior relation (`support < 2.0`
/// or `bare_edges + misses_paid > 2.0`), keeping the stronger half on the existing interneuron and
/// allocating a new interneuron for the split-off half when alive (`support >= 3.0`) and within budget.
///
/// 100% column-dispatched with zero direct neuron access and zero broadcasts:
/// - Dead split half commits in **1–2 ops** (support check + combined install/match/`FunctionIndexUpdate`s).
/// - Alive split half commits in **3 ops** (support check → install kept + project `f2` history →
///   combined higher-parent rewrite/match + `interneuron`/`f2` `FunctionIndexUpdate`s, appending
///   `HistoryRewrite::ReassignPhases` to `history_ledger`).

use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};

use super::types::{FunctionReview, UpdateEvidence};
use crate::board::Edge;
use crate::core::NeuronStack;
use crate::dictionary::{Function, Relation};
use crate::storage::{
    FunctionEditEffects, FunctionIndexUpdate, HistoryRewrite, Neuron, NeuronFacts, Observation, Thalamus,
};
use crate::types::*;

/// Per-neuron task payload for committing a dead-half `Cut-Split` in 1 op.
struct DeadCutCommitTask {
    kept_def: Option<Function>,
    index_updates: Vec<FunctionIndexUpdate>,
}

/// Per-neuron task payload for the combined higher-parent rewrite + `FunctionIndexUpdate`s op on an alive `Cut-Split`.
struct AliveCutPropagateTask {
    is_higher_parent: bool,
    index_updates: Vec<FunctionIndexUpdate>,
}

/// Per-parent output from rewriting higher parents after an alive `Cut-Split`.
struct CutParentRewriteOutput {
    parent_id: NeuronId,
    changed: bool,
    became_empty: bool,
    old_refs: Vec<NeuronId>,
    surviving_def: Option<Function>,
    function_matches: Option<FunctionMatches>,
}

impl Thalamus {
    /// Select all unclaimed `Cut-Split` edits from `reviews` and `evidence`, claiming each chosen
    /// interneuron ID so lower-priority edits (`Inline-Merge`, `Join`) skip them.
    pub(super) fn select_cut_split_edits(
        reviews: &[FunctionReview],
        evidence: &UpdateEvidence,
        claimed: &mut FxHashSet<NeuronId>,
    ) -> Vec<(NeuronId, Function, usize)> {

        // Check every unclaimed `split_candidate` in ascending review order for a failing interior cut.
        let mut edits = Vec::new();
        for (review_idx, review) in reviews.iter().enumerate() {
            if claimed.contains(&review.interneuron_id) { continue; }
            let Some(split) = review.split_candidate.as_ref() else { continue; };
            let Some(cut_idx) = Self::find_worst_cut_in_check(
                &evidence.split_uncovered[review_idx],
                &evidence.split_has_support[review_idx],
                &split.interior_misses,
            ) else {
                continue;
            };
            let old_def = Function {
                relations: split.relations.iter().cloned().collect(),
                phases: split.phases.iter().copied().collect(),
                is_cycle: false,
                is_closed_shape: false,
            };
            claimed.insert(split.interneuron_id);
            edits.push((split.interneuron_id, old_def, cut_idx));
        }
        edits
    }

    /// Pick the worst failing interior relation index `1..(k - 1)` from precomputed Op 1 + Op 2 slices.
    fn find_worst_cut_in_check(
        uncovered_supports: &[f32],
        interior_has_support: &[bool],
        interior_misses: &[f32],
    ) -> Option<usize> {

        // Score every interior relation `1..(k - 1)` and keep the highest failing cut score.
        let k = uncovered_supports.len();
        let mut best_cut: Option<(usize, f32)> = None;
        for relation_no in 1..(k - 1) {
            let is_dead = !interior_has_support[relation_no];
            let bare_edges = Self::sum_other_supports(uncovered_supports, relation_no);
            let failure_cost = bare_edges + interior_misses[relation_no - 1];
            if !is_dead && failure_cost <= 2.0 + 1e-6 { continue; }
            let score = if is_dead { failure_cost + 1000.0 } else { failure_cost };
            if best_cut.map_or(true, |(_, best_score)| score > best_score) {
                best_cut = Some((relation_no, score));
            }
        }
        best_cut.map(|(cut_idx, _)| cut_idx)
    }

    /// Sum precomputed uncovered supports across all relations other than `excluded_idx`.
    fn sum_other_supports(uncovered_supports: &[f32], excluded_idx: usize) -> f32 {

        // Preserve exact left-to-right floating-point summation order across the left and right halves.
        let mut total = 0.0f32;
        for (idx, &support) in uncovered_supports.iter().enumerate() {
            if idx != excluded_idx {
                total += support;
            }
        }
        total
    }

    /// Execute `Cut-Split` on `interneuron_id` at `cut_idx` using only parallel column ops (zero
    /// direct neuron access, zero broadcasts, piggybacked `board_edges` matching).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_cut_split(
        &mut self,
        interneuron_id: NeuronId,
        old_def: &Function,
        cut_idx: usize,
        h: usize,
        remaining_budget: &mut usize,
        board_edges: &[&Edge],
        effects: &mut FunctionEditEffects,
    ) {

        // Op 1: partition around `cut_idx` and determine whether the split-off half is alive (`>= 3.0`).
        let old_refs: Vec<NeuronId> = old_def.referenced_neurons().into_iter().map(|(id, _)| id).collect();
        let (kept_def, split_relations, split_phases, split_alive) =
            self.partition_and_check_cut_halves(interneuron_id, old_def, cut_idx, *remaining_budget > 0);
        effects.mutated.push(interneuron_id);

        // Dead split half or exhausted budget: commit kept half + match + `index_deltas` in 1 op.
        if !split_alive || *remaining_budget == 0 {
            self.commit_dead_cut_split(interneuron_id, kept_def, &old_refs, board_edges, effects);
            return;
        }

        // Alive split half: install kept + carry history, build `f2` locally, append lazy ledger, rewrite parents.
        *remaining_budget -= 1;
        self.commit_alive_cut_split(
            interneuron_id,
            kept_def,
            &old_refs,
            &split_relations,
            &split_phases,
            h,
            board_edges,
            effects,
        );
    }

    /// Partition `old_def` around `cut_idx`, using 1 batched support op on `top_a`/`top_b` to resolve
    /// equal-length tie-breaks and `split_alive >= 3.0`.
    fn partition_and_check_cut_halves(
        &mut self,
        interneuron_id: NeuronId,
        old_def: &Function,
        cut_idx: usize,
        has_budget: bool,
    ) -> (Function, VecDeque<Relation>, VecDeque<PhaseId>, bool) {

        // Slice left and right segments around the removed interior relation.
        let left_relations: VecDeque<Relation> = old_def.relations.iter().take(cut_idx).cloned().collect();
        let left_phases: VecDeque<PhaseId> = old_def.phases.iter().take(cut_idx + 1).copied().collect();
        let right_relations: VecDeque<Relation> = old_def.relations.iter().skip(cut_idx + 1).cloned().collect();
        let right_phases: VecDeque<PhaseId> = old_def.phases.iter().skip(cut_idx + 1).copied().collect();

        // Measure exact supports for both halves when lengths tie, or only split-half `>= 3.0` when asymmetric.
        if left_relations.len() == right_relations.len() {
            return self.resolve_equal_length_cut_halves(
                interneuron_id,
                left_relations,
                left_phases,
                right_relations,
                right_phases,
            );
        }
        let keep_left = left_relations.len() > right_relations.len();
        let (kept_relations, kept_phases, split_relations, split_phases) = if keep_left {
            (left_relations, left_phases, right_relations, right_phases)
        }
        else {
            (right_relations, right_phases, left_relations, left_phases)
        };
        let split_alive = has_budget && self.check_split_half_alive(interneuron_id, &split_relations);
        let kept_def = Function {
            relations: kept_relations,
            phases: kept_phases,
            is_cycle: false,
            is_closed_shape: false,
        };
        (kept_def, split_relations, split_phases, split_alive)
    }

    /// Resolve an equal-length split in 1 support op (choosing the stronger half and checking `>= 3.0`).
    fn resolve_equal_length_cut_halves(
        &mut self,
        interneuron_id: NeuronId,
        left_relations: VecDeque<Relation>,
        left_phases: VecDeque<PhaseId>,
        right_relations: VecDeque<Relation>,
        right_phases: VecDeque<PhaseId>,
    ) -> (Function, VecDeque<Relation>, VecDeque<PhaseId>, bool) {

        // Measure exact owner support for every relation in both halves in one parallel op.
        let left_len = left_relations.len();
        let queries: Vec<(&Relation, Option<NeuronId>, Option<f32>)> = left_relations
            .iter()
            .chain(right_relations.iter())
            .map(|relation| (relation, Some(interneuron_id), None))
            .collect();
        let supports = self.measure_relations_owner_supports(&queries);
        let left_support: f32 = supports[..left_len].iter().sum();
        let right_support: f32 = supports[left_len..].iter().sum();
        let keep_left = left_support >= right_support - FLOAT_EPS;

        // Keep the stronger half (tie-break: left) and check whether every split-off relation reached `3.0`.
        let split_supports = if keep_left { &supports[left_len..] } else { &supports[..left_len] };
        let split_alive = !split_supports.is_empty() && split_supports.iter().all(|&s| s >= 3.0 - FLOAT_EPS);
        let (kept_relations, kept_phases, split_relations, split_phases) = if keep_left {
            (left_relations, left_phases, right_relations, right_phases)
        }
        else {
            (right_relations, right_phases, left_relations, left_phases)
        };
        let kept_def = Function {
            relations: kept_relations,
            phases: kept_phases,
            is_cycle: false,
            is_closed_shape: false,
        };
        (kept_def, split_relations, split_phases, split_alive)
    }

    /// Check in 1 parallel op whether every relation in `split_relations` has owner support `>= 3.0`.
    fn check_split_half_alive(&mut self, interneuron_id: NeuronId, split_relations: &VecDeque<Relation>) -> bool {

        // Early-exiting `>= 3.0` owner support check across all split-off relations in one op.
        if split_relations.is_empty() { return false; }
        let queries: Vec<(&Relation, Option<NeuronId>, Option<f32>)> = split_relations
            .iter()
            .map(|relation| (relation, Some(interneuron_id), Some(3.0)))
            .collect();
        let supports = self.measure_relations_owner_supports(&queries);
        supports.iter().all(|&support| support >= 3.0 - FLOAT_EPS)
    }

    /// Commit a dead-half `Cut-Split` in 1 combined op: install `kept_def` + match `board_edges` on
    /// `interneuron_id` AND apply `FunctionIndexUpdate`s on `old_refs ∪ kept_refs` simultaneously.
    fn commit_dead_cut_split(
        &mut self,
        interneuron_id: NeuronId,
        kept_def: Function,
        old_refs: &[NeuronId],
        board_edges: &[&Edge],
        effects: &mut FunctionEditEffects,
    ) {

        // Build `FunctionIndexUpdate`s upfront and merge `interneuron_id`'s install into the same task list.
        let mut raw_updates = Vec::new();
        Self::append_function_index_updates(interneuron_id, old_refs, Some(&kept_def), &mut raw_updates);
        let tasks = self.build_dead_cut_tasks(interneuron_id, kept_def, raw_updates);
        let outputs = self.dispatch(tasks, |neuron, task| {
            if !task.index_updates.is_empty() {
                neuron.apply_function_index_updates(task.index_updates);
            }
            let new_def = task.kept_def?;
            neuron.function = Some(new_def);
            let (function, matches) = neuron.refresh_edge_matches(board_edges);
            Some(FunctionMatches { interneuron_id: neuron.id, function, matches })
        });
        effects.function_matches.extend(outputs.into_iter().flatten());
    }

    /// Combine `interneuron_id`'s `kept_def` install and grouped `FunctionIndexUpdate`s into one task list.
    fn build_dead_cut_tasks(
        &self,
        interneuron_id: NeuronId,
        kept_def: Function,
        raw_updates: Vec<(NeuronId, FunctionIndexUpdate)>,
    ) -> Vec<(NeuronId, DeadCutCommitTask)> {

        // Group index updates first, then attach `kept_def` onto `interneuron_id`'s bucket.
        let grouped = self.group_function_index_updates(raw_updates);
        let mut tasks: Vec<(NeuronId, DeadCutCommitTask)> = grouped
            .into_iter()
            .map(|(target_id, index_updates)| (target_id, DeadCutCommitTask { kept_def: None, index_updates }))
            .collect();
        if let Some((_, task)) = tasks.iter_mut().find(|(id, _)| *id == interneuron_id) {
            task.kept_def = Some(kept_def);
        }
        else {
            tasks.push((interneuron_id, DeadCutCommitTask { kept_def: Some(kept_def), index_updates: Vec::new() }));
        }
        tasks
    }

    /// Commit an alive-half `Cut-Split`: install `kept_def` + project `f2` history (Op 2), construct
    /// and insert `f2` locally (0 ops), append `HistoryRewrite::ReassignPhases` (0 broadcasts),
    /// and rewrite higher parents + apply `interneuron`/`f2` `FunctionIndexUpdate`s in one op (Op 3).
    #[allow(clippy::too_many_arguments)]
    fn commit_alive_cut_split(
        &mut self,
        interneuron_id: NeuronId,
        kept_def: Function,
        old_refs: &[NeuronId],
        split_relations: &VecDeque<Relation>,
        split_phases: &VecDeque<PhaseId>,
        h: usize,
        board_edges: &[&Edge],
        effects: &mut FunctionEditEffects,
    ) {

        // Prepare fresh monotonic IDs and remap tables for `f2` before dispatching Op 2.
        let (mut f2_neuron, phase_map, relation_map) = Self::prepare_split_off_neuron(split_relations, split_phases, h);
        let tip_phase = *phase_map.values().next().unwrap_or(&0);
        let mut raw_updates = Vec::new();
        Self::append_function_index_updates(interneuron_id, old_refs, Some(&kept_def), &mut raw_updates);

        // Op 2: install `kept_def` on `interneuron_id`, match `board_edges`, and project `f2`'s history.
        let mut op2_results = self.dispatch(vec![(interneuron_id, kept_def)], |neuron, new_def| {
            let parents = neuron.used_by_parent_ids();
            let carried = Self::project_cut_split_history(neuron, tip_phase, &relation_map);
            neuron.function = Some(new_def);
            let (function, matches) = neuron.refresh_edge_matches(board_edges);
            let board_matches = FunctionMatches { interneuron_id: neuron.id, function, matches };
            (parents, carried, board_matches)
        });
        let (parents, carried_rows, kept_matches) = op2_results.pop().expect("cut_split interneuron exists");
        effects.function_matches.push(kept_matches);

        // Finish constructing `f2` locally, match `board_edges`, and insert into its owning `Region` (0 ops).
        let f2 = self.finalize_and_insert_split_neuron(&mut f2_neuron, carried_rows, board_edges, effects);
        Self::append_function_index_updates(f2, &[], f2_neuron.function.as_ref(), &mut raw_updates);

        // Record `HistoryRewrite::ReassignPhases` on the lazy ledger and update parents + indexes.
        self.push_history_rewrite(HistoryRewrite::ReassignPhases {
            from_neuron: interneuron_id,
            to_neuron: f2,
            phase_map: phase_map.clone(),
        });
        self.propagate_alive_cut_split(interneuron_id, f2, &phase_map, parents, raw_updates, board_edges, effects);
    }

    /// Build a fresh `Neuron` holding the split-off `Function` with fresh monotonic phase/relation IDs.
    fn prepare_split_off_neuron(
        split_relations: &VecDeque<Relation>,
        split_phases: &VecDeque<PhaseId>,
        h: usize,
    ) -> (Neuron, FxHashMap<PhaseId, PhaseId>, FxHashMap<RelationId, RelationId>) {

        // Allocate fresh monotonic phases and relations on the new neuron and build both remap tables.
        let mut neuron = Neuron::new(0, h);
        let (new_phases, phase_map) = Self::alloc_cut_split_phases(&mut neuron, split_phases);
        let (new_relations, relation_map) = Self::alloc_cut_split_relations(&mut neuron, split_relations);
        neuron.function = Some(Function {
            relations: new_relations,
            phases: new_phases,
            is_cycle: false,
            is_closed_shape: false,
        });
        (neuron, phase_map, relation_map)
    }

    /// Allocate fresh phase IDs on `neuron` for every phase in `split_phases`.
    fn alloc_cut_split_phases(
        neuron: &mut Neuron,
        split_phases: &VecDeque<PhaseId>,
    ) -> (VecDeque<PhaseId>, FxHashMap<PhaseId, PhaseId>) {

        // Map each original phase ID to a fresh phase ID owned by `neuron`.
        let mut phase_map = FxHashMap::default();
        let mut new_phases = VecDeque::with_capacity(split_phases.len());
        for &old_phase in split_phases {
            let new_phase = neuron.alloc_phase_id();
            phase_map.insert(old_phase, new_phase);
            new_phases.push_back(new_phase);
        }
        (new_phases, phase_map)
    }

    /// Allocate fresh relation IDs on `neuron` for every relation in `split_relations`.
    fn alloc_cut_split_relations(
        neuron: &mut Neuron,
        split_relations: &VecDeque<Relation>,
    ) -> (VecDeque<Relation>, FxHashMap<RelationId, RelationId>) {

        // Clone each split relation under a fresh relation ID owned by `neuron`.
        let mut relation_map = FxHashMap::default();
        let mut new_relations = VecDeque::with_capacity(split_relations.len());
        for old_relation in split_relations {
            let new_relation_id = neuron.alloc_relation_id();
            relation_map.insert(old_relation.relation_id, new_relation_id);
            let mut cloned = old_relation.clone();
            cloned.relation_id = new_relation_id;
            new_relations.push_back(cloned);
        }
        (new_relations, relation_map)
    }

    /// Project mapped split-half `inner` records out of `source.history` inside `source`'s column.
    fn project_cut_split_history(
        source: &Neuron,
        tip_phase: PhaseId,
        relation_map: &FxHashMap<RelationId, RelationId>,
    ) -> Vec<Observation> {

        // Copy each source observation's activation ID and mapped inner scores into a fresh observation.
        source
            .history
            .iter()
            .enumerate()
            .map(|(idx, observation)| {
                let inner: Vec<(RelationId, f32)> = observation
                    .inner
                    .iter()
                    .filter_map(|&(old_id, score)| relation_map.get(&old_id).map(|&new_id| (new_id, score)))
                    .collect();
                Observation {
                    id: (idx + 1) as ObservationId,
                    activation_id: observation.activation_id,
                    phase: tip_phase,
                    covered_by: None,
                    edges: Vec::new(),
                    absorbed: Vec::new(),
                    inner,
                    rewards: Vec::new(),
                }
            })
            .collect()
    }

    /// Populate `f2_neuron`'s carried history, match `board_edges`, and insert it into `Region` (0 ops).
    fn finalize_and_insert_split_neuron(
        &mut self,
        f2_neuron: &mut Neuron,
        carried_rows: Vec<Observation>,
        board_edges: &[&Edge],
        effects: &mut FunctionEditEffects,
    ) -> NeuronId {

        // Populate history and indexes locally, match `board_edges`, and insert the prepared neuron.
        f2_neuron.next_observation_id = (carried_rows.len() + 1) as ObservationId;
        f2_neuron.history = carried_rows.into_iter().collect();
        f2_neuron.rebuild_indexes();
        let (function, matches) = f2_neuron.refresh_edge_matches(board_edges);
        let facts = NeuronFacts {
            kind: NeuronKind::Inter,
            neuron_dimension: None,
            bucket: 0,
            channel: None,
            alive: true,
            has_function: true,
        };
        let f2 = self.insert_prepared_neuron(facts, f2_neuron.clone());
        effects.mutated.push(f2);
        effects.added += 1;
        effects.function_matches.push(FunctionMatches { interneuron_id: f2, function, matches });
        f2
    }

    /// Op 3: combine `interneuron`/`f2` `FunctionIndexUpdate`s with higher-parent `Function` rewrites and
    /// `board_edges` matching in one targeted parallel op, then sync mutated higher-parent indexes if any.
    #[allow(clippy::too_many_arguments)]
    fn propagate_alive_cut_split(
        &mut self,
        old_n: NeuronId,
        new_n: NeuronId,
        phase_map: &FxHashMap<PhaseId, PhaseId>,
        parents: Vec<NeuronId>,
        raw_updates: Vec<(NeuronId, FunctionIndexUpdate)>,
        board_edges: &[&Edge],
        effects: &mut FunctionEditEffects,
    ) {

        // Merge `interneuron`/`f2` index updates and living `parents` into one targeted parallel op.
        let tasks = self.build_alive_cut_propagate_tasks(&parents, raw_updates);
        if tasks.is_empty() { return; }
        let outputs = self.dispatch(tasks, |neuron, task| {
            Self::run_alive_cut_propagate_task(neuron, task, old_n, new_n, phase_map, board_edges)
        });

        // Apply any index updates produced by higher parents whose `Function` changed.
        let parent_updates = self.collect_cut_parent_outputs(outputs, effects);
        if !parent_updates.is_empty() {
            let grouped = self.group_function_index_updates(parent_updates);
            self.apply_function_index_updates(grouped);
        }
    }

    /// Merge grouped `raw_updates` and living `parents` into one per-neuron `AliveCutPropagateTask` list.
    fn build_alive_cut_propagate_tasks(
        &self,
        parents: &[NeuronId],
        raw_updates: Vec<(NeuronId, FunctionIndexUpdate)>,
    ) -> Vec<(NeuronId, AliveCutPropagateTask)> {

        // Seed buckets with grouped `index_updates`, then flag every living higher parent.
        let (mut tasks, mut index_of) = self.seed_alive_cut_index_buckets(raw_updates);
        for &parent_id in parents {
            if !self.registry.is_alive(parent_id) { continue; }
            if let Some(&pos) = index_of.get(&parent_id) {
                tasks[pos].1.is_higher_parent = true;
                continue;
            }
            index_of.insert(parent_id, tasks.len());
            tasks.push((parent_id, AliveCutPropagateTask { is_higher_parent: true, index_updates: Vec::new() }));
        }
        tasks
    }

    /// Seed `AliveCutPropagateTask` buckets from grouped `raw_updates`.
    fn seed_alive_cut_index_buckets(
        &self,
        raw_updates: Vec<(NeuronId, FunctionIndexUpdate)>,
    ) -> (Vec<(NeuronId, AliveCutPropagateTask)>, FxHashMap<NeuronId, usize>) {

        // Convert grouped updates into initial per-neuron tasks indexed by `NeuronId`.
        let grouped = self.group_function_index_updates(raw_updates);
        let mut tasks = Vec::with_capacity(grouped.len());
        let mut index_of = FxHashMap::default();
        for (target_id, index_updates) in grouped {
            index_of.insert(target_id, tasks.len());
            tasks.push((target_id, AliveCutPropagateTask { is_higher_parent: false, index_updates }));
        }
        (tasks, index_of)
    }

    /// Execute one neuron's `AliveCutPropagateTask` inside its owning column.
    fn run_alive_cut_propagate_task(
        neuron: &mut Neuron,
        task: AliveCutPropagateTask,
        old_n: NeuronId,
        new_n: NeuronId,
        phase_map: &FxHashMap<PhaseId, PhaseId>,
        board_edges: &[&Edge],
    ) -> Option<CutParentRewriteOutput> {

        // Apply `index_updates` first, then rewrite `neuron.function` if it is a higher parent.
        if !task.index_updates.is_empty() {
            neuron.apply_function_index_updates(task.index_updates);
        }
        if !task.is_higher_parent { return None; }
        let old_refs: Vec<NeuronId> = neuron
            .function
            .iter()
            .flat_map(|def| def.referenced_neurons().into_iter().map(|(id, _)| id))
            .collect();
        let (changed, became_empty) = Self::apply_cut_split_to_parent(neuron, old_n, new_n, phase_map);
        if !changed { return None; }
        let (function, matches) = neuron.refresh_edge_matches(board_edges);
        Some(CutParentRewriteOutput {
            parent_id: neuron.id,
            changed,
            became_empty,
            old_refs,
            surviving_def: neuron.function.clone(),
            function_matches: Some(FunctionMatches { interneuron_id: neuron.id, function, matches }),
        })
    }

    /// Record mutated/retired higher parents onto `effects` and collect their `FunctionIndexUpdate`s.
    fn collect_cut_parent_outputs(
        &mut self,
        outputs: Vec<Option<CutParentRewriteOutput>>,
        effects: &mut FunctionEditEffects,
    ) -> Vec<(NeuronId, FunctionIndexUpdate)> {

        // Update `Registry`, `effects`, and emit index updates for every parent whose `Function` changed.
        let mut parent_updates = Vec::new();
        for output in outputs.into_iter().flatten() {
            if !output.changed { continue; }
            if output.became_empty {
                self.registry.set_has_function(output.parent_id, false);
                effects.retired.push(output.parent_id);
            }
            effects.mutated.push(output.parent_id);
            if let Some(board_matches) = output.function_matches {
                effects.function_matches.push(board_matches);
            }
            Self::append_function_index_updates(
                output.parent_id,
                &output.old_refs,
                output.surviving_def.as_ref(),
                &mut parent_updates,
            );
        }
        parent_updates
    }

    /// Rewrite `old_n` frames onto `new_n` inside `parent_neuron.function` and repair any broken seam.
    /// Returns `(changed, became_empty)`.
    fn apply_cut_split_to_parent(
        parent_neuron: &mut Neuron,
        old_n: NeuronId,
        new_n: NeuronId,
        phase_map: &FxHashMap<PhaseId, PhaseId>,
    ) -> (bool, bool) {

        // Relabel all mapped frames across `parent_neuron.function` and repair a broken bridge seam if any.
        let next_phase_id = &mut parent_neuron.next_phase_id;
        let Some(function) = parent_neuron.function.as_mut() else { return (false, true); };
        let changed = Self::relabel_function_cut_split(function, old_n, new_n, phase_map);
        if changed && !function.relations.is_empty() {
            Self::repair_broken_cut_seam(function, next_phase_id);
        }
        if function.is_empty() {
            parent_neuron.function = None;
        }
        (changed, parent_neuron.function.is_none())
    }

    /// Relabel mapped `(old_n, phase_id)` frames onto `(new_n, new_phase)` across every relation of `function`.
    fn relabel_function_cut_split(
        function: &mut Function,
        old_n: NeuronId,
        new_n: NeuronId,
        phase_map: &FxHashMap<PhaseId, PhaseId>,
    ) -> bool {

        // Rewrite both stacks of every relation in `function`.
        let mut changed = false;
        for relation in &mut function.relations {
            changed |= Self::relabel_stack_cut_split(&mut relation.end_a, old_n, new_n, phase_map);
            changed |= Self::relabel_stack_cut_split(&mut relation.end_b, old_n, new_n, phase_map);
        }
        changed
    }

    /// Relabel mapped `(old_n, phase_id)` frames onto `(new_n, new_phase)` inside one `NeuronStack`.
    fn relabel_stack_cut_split(
        stack: &mut NeuronStack,
        old_n: NeuronId,
        new_n: NeuronId,
        phase_map: &FxHashMap<PhaseId, PhaseId>,
    ) -> bool {

        // Update every frame matching `old_n` whose `phase_id` moved onto `new_n`.
        let mut changed = false;
        for frame in stack.iter_mut() {
            if frame.neuron_id != old_n { continue; }
            let Some(&new_phase) = phase_map.get(&frame.phase_id) else { continue; };
            frame.neuron_id = new_n;
            frame.phase_id = new_phase;
            changed = true;
        }
        changed
    }

    /// Locate a broken thread seam (`relations[i].top_b != relations[next_i].top_a`) and split/open `function` there.
    fn repair_broken_cut_seam(function: &mut Function, next_phase_id: &mut PhaseId) {

        // Stop immediately when thread continuity still holds across every adjacent relation pair.
        let Some(seam) = Self::find_broken_cut_seam(function) else { return; };
        if function.is_cycle {
            Self::open_cycle_at_broken_seam(function, seam, next_phase_id);
            return;
        }
        Self::keep_longer_open_segment(function, seam);
    }

    /// Return the first relation index `i` where `relations[i].top_b.neuron_id != relations[next_i].top_a.neuron_id`.
    fn find_broken_cut_seam(function: &Function) -> Option<usize> {

        // Scan consecutive relation pairs (wrapping on cycles) for a disconnected top-neuron boundary.
        let k = function.relations.len();
        for i in 0..k {
            let next_i = if function.is_cycle { (i + 1) % k } else { i + 1 };
            if next_i >= k { break; }
            if function.relations[i].top_b().neuron_id != function.relations[next_i].top_a().neuron_id {
                return Some(i);
            }
        }
        None
    }

    /// Open a cycle whose seam at `seam` became disconnected, appending a closing phase if needed.
    fn open_cycle_at_broken_seam(function: &mut Function, seam: usize, next_phase_id: &mut PhaseId) {

        // Rotate `seam + 1` to index 0, clear cycle flags, and append a trailing phase if missing.
        let k = function.relations.len();
        let rot = (seam + 1) % k;
        function.relations.rotate_left(rot);
        function.phases.rotate_left(rot);
        function.is_cycle = false;
        function.is_closed_shape = false;
        if function.phases.len() == function.relations.len() {
            let extra_phase = *next_phase_id;
            *next_phase_id += 1;
            function.phases.push_back(extra_phase);
        }
    }

    /// Split an open thread at broken `seam` (`0..=seam` vs `(seam+1)..k`) and keep the longer segment.
    fn keep_longer_open_segment(function: &mut Function, seam: usize) {

        // Keep the prefix when it is at least as long as the suffix; otherwise pop the prefix off the front.
        let k = function.relations.len();
        let left_len = seam + 1;
        let right_len = k - left_len;
        if left_len >= right_len {
            function.relations.truncate(left_len);
            function.phases.truncate(left_len + 1);
            return;
        }
        for _ in 0..left_len {
            function.relations.pop_front();
            function.phases.pop_front();
        }
    }
}
