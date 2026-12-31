/// Learning Update Pass 2 — Symmetric `Cut-Split`:
/// Splits an open thread of length `>= 3` at its worst failing interior relation (`support < 2.0`
/// or `bare_edges + misses_paid > 2.0`), keeping the stronger half on the existing interneuron and
/// allocating a new interneuron for the split-off half when alive (`support >= 3.0`) and within budget.
///
/// 100% column-dispatched with zero direct neuron access and zero `dispatch_living`:
/// - Dead split half commits in **1–2 ops** (support check + combined install/match/`index_deltas`).
/// - Alive split half commits in **3 ops** (support check → install kept + project `f2` history →
///   combined higher-parent rewrite/match + `interneuron`/`f2` `index_deltas`, appending
///   `HistoryMutation::CutSplit` to `history_ledger`).

use std::collections::VecDeque;

use rustc_hash::FxHashMap;

use super::types::UpdateScanPlan;
use crate::board::Edge;
use crate::core::NeuronStack;
use crate::dictionary::{Function, Relation};
use crate::storage::{
    BoardMatchRefresh, CutSplitNeuronCheck, HistoryMutation, IndexDelta, Neuron, NeuronFacts, Observation, Thalamus,
    UpdatePassEffects, UpdateSupportQuery,
};
use crate::types::*;

/// Per-neuron task payload for committing a dead-half `Cut-Split` in 1 op.
struct DeadCutCommitTask {
    kept_def: Option<Function>,
    index_deltas: Vec<IndexDelta>,
}

/// Per-neuron task payload for the combined higher-parent rewrite + `index_deltas` op on an alive `Cut-Split`.
struct AliveCutPropagateTask {
    is_higher_parent: bool,
    index_deltas: Vec<IndexDelta>,
}

/// Per-parent output from rewriting higher parents after an alive `Cut-Split`.
struct CutParentRewriteOutput {
    parent_id: NeuronId,
    changed: bool,
    became_empty: bool,
    old_refs: Vec<NeuronId>,
    surviving_def: Option<Function>,
    board_refresh: Option<BoardMatchRefresh>,
}

impl Thalamus {
    /// Commit Symmetric `Cut-Split` directly from the consolidated Op 1 + Op 2 `plan` when `Leave`
    /// made no mutations (0 ops when no cut fires; rescans remaining tail after any cut).
    pub(crate) fn commit_cut_split_from_plan(
        &mut self,
        plan: &UpdateScanPlan,
        candidates: &[NeuronId],
        h: usize,
        mut remaining_budget: usize,
        board_edges: &[&Edge],
    ) -> UpdatePassEffects {

        // Pick the first failing cut from precomputed Op 1 + Op 2 slices; return immediately if none.
        let Some((offset, interneuron_id, old_def, cut_idx)) = Self::pick_first_failing_cut_split(
            &plan.cut_split_checks,
            &plan.cut_split_uncovered,
            &plan.cut_split_has_support,
        ) else {
            return UpdatePassEffects::default();
        };

        // Execute the first split, then resume fresh parallel scanning on any remaining candidates.
        let mut effects = UpdatePassEffects::default();
        self.execute_cut_split(interneuron_id, &old_def, cut_idx, h, &mut remaining_budget, board_edges, &mut effects);
        self.run_cut_split_from_cursor(candidates, offset + 1, h, &mut remaining_budget, board_edges, &mut effects);
        effects
    }

    /// Run Symmetric `Cut-Split` freshly across all `candidates` (used when `Leave` mutated state).
    pub(crate) fn run_cut_split_pass(
        &mut self,
        candidates: &[NeuronId],
        h: usize,
        mut remaining_budget: usize,
        board_edges: &[&Edge],
    ) -> UpdatePassEffects {

        // Scan candidates in parallel starting from index 0.
        let mut effects = UpdatePassEffects::default();
        self.run_cut_split_from_cursor(candidates, 0, h, &mut remaining_budget, board_edges, &mut effects);
        effects
    }

    /// Scan `candidates[start_cursor..]` in parallel and apply failing cuts in ascending candidate order.
    fn run_cut_split_from_cursor(
        &mut self,
        candidates: &[NeuronId],
        mut cursor: usize,
        h: usize,
        remaining_budget: &mut usize,
        board_edges: &[&Edge],
        effects: &mut UpdatePassEffects,
    ) {

        // Execute each failing cut and resume fresh scanning on the remaining tail.
        while let Some((offset, interneuron_id, old_def, cut_idx)) = self.find_next_cut_split(&candidates[cursor..]) {
            self.execute_cut_split(interneuron_id, &old_def, cut_idx, h, remaining_budget, board_edges, effects);
            cursor += offset + 1;
        }
    }

    /// Find the first candidate in `candidates` that qualifies for `Cut-Split` via 2 parallel column ops.
    fn find_next_cut_split(&mut self, candidates: &[NeuronId]) -> Option<(usize, NeuronId, Function, usize)> {

        // Op 1: collect local interior miss counts from living open threads of length `>= 3`.
        let checks = self.collect_cut_split_checks(candidates);
        if checks.is_empty() { return None; }

        // Op 2: measure uncovered and interior relation supports across `top_a` and `top_b` in one batch.
        let (uncovered_supports, interior_has_support) = self.measure_cut_split_supports(&checks);

        // Return the first candidate in ascending order with a failing interior relation.
        Self::pick_first_failing_cut_split(&checks, &uncovered_supports, &interior_has_support)
    }

    /// Op 1: dispatch `neuron.collect_cut_split_check(offset)` across living `candidates`.
    fn collect_cut_split_checks(&mut self, candidates: &[NeuronId]) -> Vec<CutSplitNeuronCheck> {

        // Build one task per living candidate preserving its slice offset.
        let tasks: Vec<(NeuronId, usize)> = candidates
            .iter()
            .enumerate()
            .filter(|&(_, &interneuron_id)| self.registry.is_alive(interneuron_id))
            .map(|(offset, &interneuron_id)| (interneuron_id, offset))
            .collect();
        self.dispatch(tasks, |neuron, offset| neuron.collect_cut_split_check(offset))
            .into_iter()
            .flatten()
            .collect()
    }

    /// Op 2: measure uncovered support and interior `>= 2.0` owner support for every relation across
    /// `checks` in one parallel `dispatch` covering both `top_a` and `top_b`.
    fn measure_cut_split_supports(&mut self, checks: &[CutSplitNeuronCheck]) -> (Vec<f32>, Vec<bool>) {

        // Flatten every relation across `checks` along with its reversed copy for `top_b`.
        let flat = Self::flatten_cut_split_relations(checks);
        let total = flat.len();
        let mut uncovered = vec![0.0f32; total];
        let mut has_support = vec![false; total];

        // Group both `top_a` (forward) and `top_b` (reversed) queries per target neuron and dispatch once.
        let tasks = self.group_cut_split_support_queries(&flat);
        let batches = self.dispatch(tasks, |neuron, queries| neuron.evaluate_update_support_queries(&queries));
        Self::merge_cut_split_measurements(batches, &mut uncovered, &mut has_support);
        (uncovered, has_support)
    }

    /// Flatten all relations from `checks` into `(forward_ref, reversed_relation, interior_owner_id)` rows.
    fn flatten_cut_split_relations<'a>(
        checks: &'a [CutSplitNeuronCheck],
    ) -> Vec<(&'a Relation, Relation, Option<NeuronId>)> {

        // Append each check's relations in contiguous order so slices align with `checks`.
        let mut flat = Vec::new();
        for check in checks {
            Self::append_check_relations(check, &mut flat);
        }
        flat
    }

    /// Append all relations of one `CutSplitNeuronCheck` into `flat`, tagging interior relations with `Some(owner)`.
    fn append_check_relations<'a>(
        check: &'a CutSplitNeuronCheck,
        flat: &mut Vec<(&'a Relation, Relation, Option<NeuronId>)>,
    ) {

        // Mark only interior indices `1..(k - 1)` with `Some(interneuron_id)` for `>= 2.0` support checks.
        let k = check.relations.len();
        for (relation_no, relation) in check.relations.iter().enumerate() {
            let interior_owner = (relation_no > 0 && relation_no + 1 < k).then_some(check.interneuron_id);
            flat.push((relation, relation.reversed(), interior_owner));
        }
    }

    /// Group forward (`top_a`) and reversed (`top_b`) `Cut-Split` support queries by target neuron.
    fn group_cut_split_support_queries<'a>(
        &self,
        flat: &'a [(&'a Relation, Relation, Option<NeuronId>)],
    ) -> Vec<(NeuronId, Vec<UpdateSupportQuery<'a>>)> {

        // Bucket both sides per target neuron so each column evaluates its neuron once.
        let mut tasks: Vec<(NeuronId, Vec<UpdateSupportQuery<'a>>)> = Vec::new();
        let mut index_of: FxHashMap<NeuronId, usize> = FxHashMap::default();
        for (flat_index, (forward, reversed, interior_owner)) in flat.iter().enumerate() {
            self.enqueue_cut_split_query(&mut tasks, &mut index_of, flat_index, forward, *interior_owner);
            self.enqueue_cut_split_query(&mut tasks, &mut index_of, flat_index, reversed, *interior_owner);
        }
        tasks
    }

    /// Append one oriented `Cut-Split` support query into `relation.top_a`'s task bucket when allocated.
    fn enqueue_cut_split_query<'a>(
        &self,
        tasks: &mut Vec<(NeuronId, Vec<UpdateSupportQuery<'a>>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
        flat_index: usize,
        relation: &'a Relation,
        interior_owner: Option<NeuronId>,
    ) {

        // Skip missing neurons (their support is implicitly zero) and bucket existing ones by `NeuronId`.
        let target_id = relation.top_a().neuron_id;
        if !self.registry.contains(target_id) { return; }
        let query = UpdateSupportQuery {
            query_id: flat_index,
            relation,
            owner_id: interior_owner,
            min_support: 2.0,
            measure_uncovered: true,
        };
        if let Some(&pos) = index_of.get(&target_id) {
            tasks[pos].1.push(query);
            return;
        }
        index_of.insert(target_id, tasks.len());
        tasks.push((target_id, vec![query]));
    }

    /// Combine `top_a` and `top_b` measurements (`max` uncovered support, `||` interior `>= 2.0` support).
    fn merge_cut_split_measurements(
        batches: Vec<Vec<(usize, f32, bool, f32)>>,
        uncovered: &mut [f32],
        has_support: &mut [bool],
    ) {

        // Keep the larger uncovered support and logical OR of interior support across both sides.
        for (flat_index, side_uncovered, side_has_support, _) in batches.into_iter().flatten() {
            uncovered[flat_index] = uncovered[flat_index].max(side_uncovered);
            has_support[flat_index] |= side_has_support;
        }
    }

    /// Scan `checks` in ascending candidate order and return the first failing `(offset, interneuron_id, old_def, cut_idx)`.
    fn pick_first_failing_cut_split(
        checks: &[CutSplitNeuronCheck],
        uncovered_supports: &[f32],
        interior_has_support: &[bool],
    ) -> Option<(usize, NeuronId, Function, usize)> {

        // Walk each check's contiguous relation slice and return immediately on the first failing thread.
        let mut start = 0usize;
        for check in checks {
            let k = check.relations.len();
            let end = start + k;
            let cut = Self::find_worst_cut_in_check(
                &uncovered_supports[start..end],
                &interior_has_support[start..end],
                &check.interior_misses,
            );
            if let Some(cut_idx) = cut {
                let old_def = Function {
                    relations: check.relations.iter().cloned().collect(),
                    phases: check.phases.iter().copied().collect(),
                    is_cycle: false,
                    is_closed_shape: false,
                };
                return Some((check.candidate_offset, check.interneuron_id, old_def, cut_idx));
            }
            start = end;
        }
        None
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
    /// direct neuron access, zero `dispatch_living`, piggybacked `board_edges` matching).
    #[allow(clippy::too_many_arguments)]
    fn execute_cut_split(
        &mut self,
        interneuron_id: NeuronId,
        old_def: &Function,
        cut_idx: usize,
        h: usize,
        remaining_budget: &mut usize,
        board_edges: &[&Edge],
        effects: &mut UpdatePassEffects,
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
    /// `interneuron_id` AND apply `index_deltas` on `old_refs ∪ kept_refs` simultaneously.
    fn commit_dead_cut_split(
        &mut self,
        interneuron_id: NeuronId,
        kept_def: Function,
        old_refs: &[NeuronId],
        board_edges: &[&Edge],
        effects: &mut UpdatePassEffects,
    ) {

        // Build `index_deltas` upfront and merge `interneuron_id`'s install into the same task list.
        let mut raw_deltas = Vec::new();
        Self::append_function_index_deltas(interneuron_id, old_refs, Some(&kept_def), &mut raw_deltas);
        let tasks = self.build_dead_cut_tasks(interneuron_id, kept_def, raw_deltas);
        let outputs = self.dispatch(tasks, |neuron, task| {
            if !task.index_deltas.is_empty() {
                neuron.apply_index_deltas(task.index_deltas);
            }
            let new_def = task.kept_def?;
            neuron.function = Some(new_def);
            let (function, matches) = neuron.refresh_edge_matches(board_edges);
            Some(BoardMatchRefresh { interneuron_id: neuron.id, function, matches })
        });
        effects.board_refreshes.extend(outputs.into_iter().flatten());
    }

    /// Combine `interneuron_id`'s `kept_def` install and grouped `index_deltas` into one task list.
    fn build_dead_cut_tasks(
        &self,
        interneuron_id: NeuronId,
        kept_def: Function,
        raw_deltas: Vec<(NeuronId, IndexDelta)>,
    ) -> Vec<(NeuronId, DeadCutCommitTask)> {

        // Group index deltas first, then attach `kept_def` onto `interneuron_id`'s bucket.
        let grouped = self.group_index_deltas(raw_deltas);
        let mut tasks: Vec<(NeuronId, DeadCutCommitTask)> = grouped
            .into_iter()
            .map(|(target_id, index_deltas)| (target_id, DeadCutCommitTask { kept_def: None, index_deltas }))
            .collect();
        if let Some((_, task)) = tasks.iter_mut().find(|(id, _)| *id == interneuron_id) {
            task.kept_def = Some(kept_def);
        }
        else {
            tasks.push((interneuron_id, DeadCutCommitTask { kept_def: Some(kept_def), index_deltas: Vec::new() }));
        }
        tasks
    }

    /// Commit an alive-half `Cut-Split`: install `kept_def` + project `f2` history (Op 2), construct
    /// and insert `f2` locally (0 ops), append `HistoryMutation::CutSplit` (0 `dispatch_living`),
    /// and rewrite higher parents + apply `interneuron`/`f2` `index_deltas` in one op (Op 3).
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
        effects: &mut UpdatePassEffects,
    ) {

        // Prepare fresh monotonic IDs and remap tables for `f2` before dispatching Op 2.
        let (mut f2_neuron, phase_map, relation_map) = Self::prepare_split_off_neuron(split_relations, split_phases, h);
        let tip_phase = *phase_map.values().next().unwrap_or(&0);
        let mut raw_deltas = Vec::new();
        Self::append_function_index_deltas(interneuron_id, old_refs, Some(&kept_def), &mut raw_deltas);

        // Op 2: install `kept_def` on `interneuron_id`, match `board_edges`, and project `f2`'s history.
        let mut op2_results = self.dispatch(vec![(interneuron_id, kept_def)], |neuron, new_def| {
            let parents = neuron.used_by_parent_ids();
            let carried = Self::project_cut_split_history(neuron, tip_phase, &relation_map);
            neuron.function = Some(new_def);
            let (function, matches) = neuron.refresh_edge_matches(board_edges);
            let refresh = BoardMatchRefresh { interneuron_id: neuron.id, function, matches };
            (parents, carried, refresh)
        });
        let (parents, carried_rows, kept_refresh) = op2_results.pop().expect("cut_split interneuron exists");
        effects.board_refreshes.push(kept_refresh);

        // Finish constructing `f2` locally, match `board_edges`, and insert into its owning `Region` (0 ops).
        let f2 = self.finalize_and_insert_split_neuron(&mut f2_neuron, carried_rows, board_edges, effects);
        Self::append_function_index_deltas(f2, &[], f2_neuron.function.as_ref(), &mut raw_deltas);

        // Record `HistoryMutation::CutSplit` on the lazy ledger (zero `dispatch_living`) and update parents + indexes.
        self.push_history_mutation(HistoryMutation::CutSplit {
            old_neuron_id: interneuron_id,
            new_neuron_id: f2,
            phase_map: phase_map.clone(),
        });
        self.propagate_alive_cut_split(interneuron_id, f2, &phase_map, parents, raw_deltas, board_edges, effects);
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
        effects: &mut UpdatePassEffects,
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
        effects.board_refreshes.push(BoardMatchRefresh { interneuron_id: f2, function, matches });
        f2
    }

    /// Op 3: combine `interneuron`/`f2` `index_deltas` with higher-parent `Function` rewrites and
    /// `board_edges` matching in one targeted parallel op, then sync mutated higher-parent indexes if any.
    #[allow(clippy::too_many_arguments)]
    fn propagate_alive_cut_split(
        &mut self,
        old_n: NeuronId,
        new_n: NeuronId,
        phase_map: &FxHashMap<PhaseId, PhaseId>,
        parents: Vec<NeuronId>,
        raw_deltas: Vec<(NeuronId, IndexDelta)>,
        board_edges: &[&Edge],
        effects: &mut UpdatePassEffects,
    ) {

        // Merge `interneuron`/`f2` index deltas and living `parents` into one targeted parallel op.
        let tasks = self.build_alive_cut_propagate_tasks(&parents, raw_deltas);
        if tasks.is_empty() { return; }
        let outputs = self.dispatch(tasks, |neuron, task| {
            Self::run_alive_cut_propagate_task(neuron, task, old_n, new_n, phase_map, board_edges)
        });

        // Apply any index deltas produced by higher parents whose `Function` changed.
        let parent_deltas = self.collect_cut_parent_outputs(outputs, effects);
        if !parent_deltas.is_empty() {
            let grouped = self.group_index_deltas(parent_deltas);
            self.apply_index_deltas(grouped);
        }
    }

    /// Merge grouped `raw_deltas` and living `parents` into one per-neuron `AliveCutPropagateTask` list.
    fn build_alive_cut_propagate_tasks(
        &self,
        parents: &[NeuronId],
        raw_deltas: Vec<(NeuronId, IndexDelta)>,
    ) -> Vec<(NeuronId, AliveCutPropagateTask)> {

        // Seed buckets with grouped `index_deltas`, then flag every living higher parent.
        let (mut tasks, mut index_of) = self.seed_alive_cut_delta_buckets(raw_deltas);
        for &parent_id in parents {
            if !self.registry.is_alive(parent_id) { continue; }
            if let Some(&pos) = index_of.get(&parent_id) {
                tasks[pos].1.is_higher_parent = true;
                continue;
            }
            index_of.insert(parent_id, tasks.len());
            tasks.push((parent_id, AliveCutPropagateTask { is_higher_parent: true, index_deltas: Vec::new() }));
        }
        tasks
    }

    /// Seed `AliveCutPropagateTask` buckets from grouped `raw_deltas`.
    fn seed_alive_cut_delta_buckets(
        &self,
        raw_deltas: Vec<(NeuronId, IndexDelta)>,
    ) -> (Vec<(NeuronId, AliveCutPropagateTask)>, FxHashMap<NeuronId, usize>) {

        // Convert grouped deltas into initial per-neuron tasks indexed by `NeuronId`.
        let grouped = self.group_index_deltas(raw_deltas);
        let mut tasks = Vec::with_capacity(grouped.len());
        let mut index_of = FxHashMap::default();
        for (target_id, index_deltas) in grouped {
            index_of.insert(target_id, tasks.len());
            tasks.push((target_id, AliveCutPropagateTask { is_higher_parent: false, index_deltas }));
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

        // Apply `index_deltas` first, then rewrite `neuron.function` if it is a higher parent.
        if !task.index_deltas.is_empty() {
            neuron.apply_index_deltas(task.index_deltas);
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
            board_refresh: Some(BoardMatchRefresh { interneuron_id: neuron.id, function, matches }),
        })
    }

    /// Record mutated/retired higher parents onto `effects` and collect their `index_deltas`.
    fn collect_cut_parent_outputs(
        &mut self,
        outputs: Vec<Option<CutParentRewriteOutput>>,
        effects: &mut UpdatePassEffects,
    ) -> Vec<(NeuronId, IndexDelta)> {

        // Update `Registry`, `effects`, and emit index deltas for every parent whose `Function` changed.
        let mut parent_deltas = Vec::new();
        for output in outputs.into_iter().flatten() {
            if !output.changed { continue; }
            if output.became_empty {
                self.registry.set_has_function(output.parent_id, false);
                effects.retired.push(output.parent_id);
            }
            effects.mutated.push(output.parent_id);
            if let Some(refresh) = output.board_refresh {
                effects.board_refreshes.push(refresh);
            }
            Self::append_function_index_deltas(
                output.parent_id,
                &output.old_refs,
                output.surviving_def.as_ref(),
                &mut parent_deltas,
            );
        }
        parent_deltas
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
