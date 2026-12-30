/// Learning `Update`: `Leave`, `Cut-Split`, `Inline-Merge` and `Join` on what recognition left.

use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};

use super::types::{JoinCandidate, JoinCollectionContext, JoinEligibility};
use crate::brain::Brain;
use crate::core::{EdgeSnapshot, NeuronStack, Offset};
use crate::dictionary::{Function, Relation};
use crate::storage::{InlineMergeEvent, Neuron, Observation, Thalamus, UpdatePassEffects};
use crate::types::*;

impl Brain {
    // ────────────────────────── Learning: Update ─────────────────────────────

    /// Run `Leave`, `Cut-Split`, `Inline-Merge`, and `Join` through coarse `Thalamus` batch passes,
    /// applying only board edge-match refreshes, inline board splices, immediate recognition, and
    /// stats/ledger updates on `Brain`.
    pub(super) fn update_functions(
        &mut self,
        frame_activated_neuron_ids: &FxHashSet<NeuronId>,
        recognized_interneuron_ids: &FxHashSet<NeuronId>,
    ) {

        // 1. Collect candidate interneurons in one batch query (`recognized ∪ used_by(frame_activated)`).
        let candidates = self
            .thalamus
            .collect_update_candidates(frame_activated_neuron_ids, recognized_interneuron_ids);

        // 2. Run Thread `Leave` and Symmetric `Cut-Split` as two coarse `Thalamus` batch passes.
        let leave_effects = self.thalamus.run_leave_pass(&candidates);
        self.apply_update_pass_effects(leave_effects);
        let remaining_budget = self.max_neurons.saturating_sub(self.alive);
        let split_effects = self.thalamus.run_cut_split_pass(&candidates, self.h, remaining_budget);
        self.apply_update_pass_effects(split_effects);

        // 3. Run Symmetric `Inline-Merge` and Thread `Join`, refreshing and recognizing on `Board` only when a mutation fires.
        self.run_inline_merge_pass(&candidates);
        self.run_join_pass(recognized_interneuron_ids);
    }

    /// Apply neuron count, board match refresh, and decommission ledger updates from a `Thalamus` pass.
    fn apply_update_pass_effects(&mut self, effects: UpdatePassEffects) {

        // Account for any new split-off interneurons allocated during the pass.
        self.alive += effects.added;
        self.last_stats.added += effects.added;

        // Refresh standing board edge matches for every mutated or newly allocated interneuron.
        for interneuron_id in effects.mutated {
            self.refresh_interneuron_edge_matches(interneuron_id);
        }

        // Queue every emptied interneuron for decommissioning.
        self.queue_retired_interneurons(&effects.retired);
    }

    /// Record retirements and enqueue each emptied interneuron onto `self.ledger`.
    fn queue_retired_interneurons(&mut self, retired: &[NeuronId]) {

        // Increment retired stats and enqueue each emptied interneuron onto the decommission ledger.
        for &interneuron_id in retired {
            self.last_stats.retired += 1;
            self.queue_decommission(interneuron_id);
        }
    }

    /// Drive `Inline-Merge` through `Thalamus::run_inline_merge_step`, applying board splices and
    /// immediate recognition only when a child actually merges into its sole parent.
    fn run_inline_merge_pass(&mut self, candidates: &[NeuronId]) {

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

    /// Drive Thread `Join` through `Thalamus::run_join_step`, refreshing and immediately recognizing
    /// any interneuron whose function grew on this frame.
    fn run_join_pass(&mut self, recognized_interneuron_ids: &FxHashSet<NeuronId>) {

        // Sort recognized interneurons deterministically and advance through coarse `Thalamus` join steps.
        let mut join_candidates: Vec<NeuronId> = recognized_interneuron_ids.iter().copied().collect();
        join_candidates.sort_unstable();
        let mut cursor = 0usize;
        while let Some((next_cursor, interneuron_id)) = self.thalamus.run_join_step(&join_candidates, cursor) {
            self.refresh_interneuron_edge_matches(interneuron_id);
            self.recognize_interneuron(interneuron_id);
            cursor = next_cursor;
        }
    }

    /// Run recognition (find, fit, apply) for a single interneuron against the edges currently
    /// touching its activations on the board, repeating until no further Call extensions occur.
    ///
    /// Called immediately after `Join` or `Inline-Merge` expands `interneuron_id`'s function so
    /// existing Calls cover the newly joined neighbor (or close into the next lap of a cycle) on
    /// the current frame — preventing `create_functions` from building duplicate functions on that
    /// edge and letting rewards and inference see the updated Call right away.
    fn recognize_interneuron(&mut self, interneuron_id: NeuronId) {

        // Collect all active edges touching `interneuron_id` and apply any newly unlocked fits.
        let edge_ids: Vec<EdgeId> = self.board.get_neuron_edges(interneuron_id).iter().map(|edge| edge.id).collect();
        if edge_ids.is_empty() {
            return;
        }
        self.recognize_edges(
            &edge_ids,
            Some(interneuron_id),
            crate::recognition::ObservationBatch::default(),
        );
    }
}

impl Thalamus {
    // ──────────────────── Thalamus Batch Learning: Update ────────────────────

    /// Collect the sorted candidate set for `Leave` / `Cut-Split` / `Inline-Merge`:
    /// `recognized_interneuron_ids` union `used_by` of every neuron in `frame_activated_neuron_ids`.
    pub(crate) fn collect_update_candidates(
        &self,
        frame_activated_neuron_ids: &FxHashSet<NeuronId>,
        recognized_interneuron_ids: &FxHashSet<NeuronId>,
    ) -> Vec<NeuronId> {

        // Union recognized interneurons with every `used_by` parent of neurons that activated this frame.
        let mut check_set: FxHashSet<NeuronId> = recognized_interneuron_ids.clone();
        for &neuron_id in frame_activated_neuron_ids {
            Self::insert_used_by_parents(self.neuron(neuron_id), &mut check_set);
        }

        // Return candidates in deterministic ascending `NeuronId` order.
        let mut candidates: Vec<NeuronId> = check_set.into_iter().collect();
        candidates.sort_unstable();
        candidates
    }

    /// Insert every parent ID from `neuron.used_by` into `check_set`.
    fn insert_used_by_parents(neuron: Option<&Neuron>, check_set: &mut FxHashSet<NeuronId>) {

        // Add each back-referenced parent ID when the neuron exists.
        let Some(neuron) = neuron else {
            return;
        };
        for &(parent, _) in &neuron.used_by {
            check_set.insert(parent);
        }
    }

    /// Run Thread `Leave` across all `candidates` in one batch, returning mutated and retired neuron IDs.
    pub(crate) fn run_leave_pass(&mut self, candidates: &[NeuronId]) -> UpdatePassEffects {

        // Evaluate and apply `Leave` across every candidate interneuron in order.
        let mut effects = UpdatePassEffects::default();
        for &interneuron_id in candidates {
            self.try_leave_interneuron(interneuron_id, &mut effects);
        }
        effects
    }

    /// Run Symmetric `Cut-Split` across all `candidates` in one batch, returning mutated, added, and retired info.
    pub(crate) fn run_cut_split_pass(
        &mut self,
        candidates: &[NeuronId],
        h: usize,
        mut remaining_budget: usize,
    ) -> UpdatePassEffects {

        // Evaluate and apply interior `Cut-Split` across every candidate interneuron in order.
        let mut effects = UpdatePassEffects::default();
        for &interneuron_id in candidates {
            self.try_cut_split_interneuron(interneuron_id, h, &mut remaining_budget, &mut effects);
        }
        effects
    }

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

    /// Scan `candidates[start_cursor..]` for the next winning Thread `Join`, installing it in `Thalamus`
    /// and returning `(next_cursor, interneuron_id)` so `Brain` can refresh and recognize it on `Board`.
    pub(crate) fn run_join_step(
        &mut self,
        candidates: &[NeuronId],
        start_cursor: usize,
    ) -> Option<(usize, NeuronId)> {

        // Return immediately on the first interneuron that joins so `Brain` refreshes and recognizes it on `Board`.
        for (offset, &interneuron_id) in candidates.get(start_cursor..)?.iter().enumerate() {
            if self.try_join_interneuron(interneuron_id) {
                return Some((start_cursor + offset + 1, interneuron_id));
            }
        }
        None
    }

    /// Walk upward through `Neuron.used_by` from `interneuron_id` to collect all ancestor
    /// interneuron IDs whose definitions directly or transitively reference `interneuron_id`.
    ///
    /// Used by `Join` to prevent circular function definitions via the existing `used_by` index.
    fn collect_ancestor_neurons(&self, interneuron_id: NeuronId) -> FxHashSet<NeuronId> {

        // Fast path: when no living function references `interneuron_id`, it has no ancestors.
        let mut ancestors = FxHashSet::default();
        let Some(start_neuron) = self.neuron(interneuron_id) else {
            return ancestors;
        };
        if start_neuron.used_by.is_empty() {
            return ancestors;
        }

        // Traverse upward through `used_by` back-references to collect every ancestor neuron ID.
        let mut stack: Vec<NeuronId> = vec![interneuron_id];
        while let Some(current_id) = stack.pop() {
            let Some(neuron) = self.neuron(current_id) else {
                continue;
            };
            Self::push_unseen_parents(&neuron.used_by, &mut ancestors, &mut stack);
        }
        ancestors
    }

    /// Record any unseen `used_by` parent IDs into `ancestors` and queue them onto `stack`.
    fn push_unseen_parents(
        used_by: &[(NeuronId, u32)],
        ancestors: &mut FxHashSet<NeuronId>,
        stack: &mut Vec<NeuronId>,
    ) {

        // Insert each newly discovered parent once so shared DAG branches are visited at most once.
        for &(parent_id, _) in used_by {
            if ancestors.insert(parent_id) {
                stack.push(parent_id);
            }
        }
    }

    /// Collect the 1 or 2 relation IDs adjacent to `relation_index` in `definition` without heap allocation.
    fn adjacent_relation_ids(definition: &Function, relation_index: usize, k: usize) -> ([RelationId; 2], usize) {

        // Cycles have two adjacent relations; open-thread ends each have one interior neighbor.
        if definition.is_cycle {
            let prev_id = definition.relations[(relation_index + k - 1) % k].relation_id;
            let next_id = definition.relations[(relation_index + 1) % k].relation_id;
            return ([prev_id, next_id], 2);
        }
        let neighbor_index = if relation_index == 0 { 1 } else { k - 2 };
        ([definition.relations[neighbor_index].relation_id, 0], 1)
    }

    /// Evaluate whether `definition.relations[relation_index]` qualifies to leave (`worth <= 0` or `support < 2`),
    /// returning `Some((worth, support))` when it should be considered for removal.
    fn evaluate_leave_relation(
        &self,
        interneuron_id: NeuronId,
        neuron: &Neuron,
        definition: &Function,
        relation_index: usize,
    ) -> Option<(f32, f32)> {

        // Gather the relation, its endpoint phases, and its adjacent relation IDs without heap allocations.
        let k = definition.relations.len();
        let relation = &definition.relations[relation_index];
        let (phase_a, phase_b) = definition.relation_phases(relation_index);
        let (neighbor_buffer, neighbor_len) = Self::adjacent_relation_ids(definition, relation_index, k);

        // Compute `inside + beside` worth over recorded calls (interneurons with zero calls never fail worth).
        let (with, without) = if neuron.history.is_empty() {
            (0.0, 0.0)
        }
        else {
            neuron.count_inside_beside(relation, phase_a, phase_b, &neighbor_buffer[..neighbor_len])
        };
        let worth = with - without - 1.0;
        let fails_worth = !neuron.history.is_empty() && (with + without > 0.0) && worth <= FLOAT_EPS;

        // Keep the relation if it passed worth and still holds at least `2.0` historical support.
        if !fails_worth && self.has_relation_support(relation, Some(interneuron_id), 2.0) {
            return None;
        }

        // Exact support breaks ties among multiple relations that qualify to leave.
        let support = self.relation_support(relation, Some(interneuron_id));
        Some((worth, support))
    }

    /// Find the single worst relation index eligible to leave a multi-relation (`k >= 2`) `definition`,
    /// ranked by lowest worth, then lowest support, then earliest relation index.
    fn find_worst_leaving_relation(
        &self,
        interneuron_id: NeuronId,
        neuron: &Neuron,
        definition: &Function,
    ) -> Option<usize> {

        // Inspect all `k` relations on a cycle or only `[0, k - 1]` on an open thread without allocating.
        let k = definition.relations.len();
        let step_count = if definition.is_cycle { k } else { 2 };
        let mut worst: Option<(usize, f32, f32)> = None;
        for step in 0..step_count {
            let relation_index = if definition.is_cycle {
                step
            } else if step == 0 {
                0
            } else {
                k - 1
            };
            let Some((worth, support)) = self.evaluate_leave_relation(interneuron_id, neuron, definition, relation_index) else {
                continue;
            };
            let is_worse = match worst {
                None => true,
                Some((best_index, best_worth, best_support)) => {
                    worth < best_worth - FLOAT_EPS
                        || ((worth - best_worth).abs() <= FLOAT_EPS
                            && (support < best_support - FLOAT_EPS
                                || ((support - best_support).abs() <= FLOAT_EPS && relation_index < best_index)))
                }
            };
            if is_worse {
                worst = Some((relation_index, worth, support));
            }
        }
        worst.map(|(drop_index, _, _)| drop_index)
    }

    /// Remove `drop_index` from `definition` using loop-opening or front/back popping.
    fn remove_leaving_relation(definition: &mut Function, drop_index: usize) {

        // Cycles open into linear threads at `drop_index`; open threads pop the matching end.
        if definition.is_cycle {
            definition.open_loop_at(drop_index);
        } else if drop_index == 0 {
            definition.pop_front_relation();
        } else {
            definition.pop_back_relation();
        }
    }

    /// Repeatedly drop failing relations from a cloned `working_def` until it stabilizes or empties.
    fn finish_leave_plan(
        &self,
        interneuron_id: NeuronId,
        neuron: &Neuron,
        mut working_def: Function,
        first_drop_index: usize,
    ) -> Option<Function> {

        // Apply the first drop, then keep pruning while any remaining relation fails Leave.
        Self::remove_leaving_relation(&mut working_def, first_drop_index);
        loop {
            if working_def.is_empty() {
                return None;
            }
            if working_def.relations.len() == 1 {
                let keeps_sole = self.has_relation_support(&working_def.relations[0], Some(interneuron_id), 3.0);
                return keeps_sole.then_some(working_def);
            }
            let Some(drop_index) = self.find_worst_leaving_relation(interneuron_id, neuron, &working_def) else {
                return Some(working_def);
            };
            Self::remove_leaving_relation(&mut working_def, drop_index);
        }
    }

    /// Plan **Prune (`Leave`)** for `interneuron_id` read-only (zero clones when unchanged):
    /// - Returns `None` if `interneuron_id`'s definition is unchanged.
    /// - Returns `Some(Some(new_def))` if one or more relations left with a surviving definition.
    /// - Returns `Some(None)` if its definition emptied and should be queued for decommissioning.
    fn plan_leave_interneuron(&self, interneuron_id: NeuronId) -> Option<Option<Function>> {

        // Require a living interneuron holding a non-empty definition.
        if !self.registry.is_alive(interneuron_id) {
            return None;
        }
        let neuron = self.neuron(interneuron_id)?;
        let definition = neuron.function.as_ref()?;
        if definition.is_empty() {
            return None;
        }

        // Sole relation (`k == 1`): leaves when historical support falls below `3.0`.
        if definition.relations.len() == 1 {
            let keeps_sole = self.has_relation_support(&definition.relations[0], Some(interneuron_id), 3.0);
            return (!keeps_sole).then_some(None);
        }

        // Multi-relation (`k >= 2`): check borrowed `definition` first and clone only if a relation drops.
        let drop_index = self.find_worst_leaving_relation(interneuron_id, neuron, definition)?;
        Some(self.finish_leave_plan(interneuron_id, neuron, definition.clone(), drop_index))
    }

    /// **Prune (`Leave`)** on interneuron `interneuron_id`:
    /// - Open thread (`K >= 2`): either end (`front` / `back`) leaves if `inside + beside` worth `<= 0`
    ///   OR support `< 2`.
    /// - Loop (`K >= 2`): ANY relation leaves (lowest worth first), rotating cleanly without renumbering.
    /// - Sole relation (`K == 1`): leaves if support `< 3` -> empties `Function` -> records retirement.
    fn try_leave_interneuron(&mut self, interneuron_id: NeuronId, effects: &mut UpdatePassEffects) {

        // Check read-only first so unchanged interneurons avoid cloning `old_refs` or `function`.
        let Some(new_def) = self.plan_leave_interneuron(interneuron_id) else {
            return;
        };

        // Snapshot old referenced neurons before replacing `function` so `function_index` and `used_by` stay in sync.
        let old_refs = self.definition_references(interneuron_id);
        let became_empty = new_def.is_none();
        if let Some(neuron) = self.neuron_mut(interneuron_id) {
            neuron.function = new_def;
        }
        self.sync_interneuron_indexes(interneuron_id, &old_refs);
        effects.mutated.push(interneuron_id);
        if became_empty {
            effects.retired.push(interneuron_id);
        }
    }

    /// **Symmetric Cut-Split** on open-thread interior relations of `interneuron_id`.
    fn try_cut_split_interneuron(
        &mut self,
        interneuron_id: NeuronId,
        h: usize,
        remaining_budget: &mut usize,
        effects: &mut UpdatePassEffects,
    ) {

        // Find the worst failing interior relation on a living open thread of length `>= 3`.
        let Some(cut_idx) = self.find_worst_cut_split_index(interneuron_id) else {
            return;
        };
        self.execute_cut_split(interneuron_id, cut_idx, h, remaining_budget, effects);
    }

    /// Return the worst failing interior relation index `1..(k - 1)` for `Cut-Split`, if any.
    fn find_worst_cut_split_index(&self, interneuron_id: NeuronId) -> Option<usize> {

        // Require a living open thread holding at least 3 relations so an interior relation exists.
        if !self.registry.is_alive(interneuron_id) {
            return None;
        }
        let neuron = self.neuron(interneuron_id)?;
        let definition = neuron.function.as_ref()?;
        if definition.is_cycle || definition.relations.len() < 3 {
            return None;
        }

        // Score every interior relation `1..(k - 1)` and pick the highest failing cut score.
        let k = definition.relations.len();
        let mut best_cut: Option<(usize, f32)> = None;
        for relation_no in 1..(k - 1) {
            let Some(score) = self.score_cut_split_relation(interneuron_id, neuron, definition, relation_no) else {
                continue;
            };
            if best_cut.map_or(true, |(_, best_score)| score > best_score) {
                best_cut = Some((relation_no, score));
            }
        }
        best_cut.map(|(cut_idx, _)| cut_idx)
    }

    /// Score one interior relation `relation_no` for `Cut-Split`, returning `Some(score)` if failing.
    fn score_cut_split_relation(
        &self,
        interneuron_id: NeuronId,
        neuron: &Neuron,
        definition: &Function,
        relation_no: usize,
    ) -> Option<f32> {

        // Compute dead-support status plus total failure cost (bare uncovered edges + misses paid when `r_mid` missed).
        let mid_relation = &definition.relations[relation_no];
        let is_dead = !self.has_relation_support(mid_relation, Some(interneuron_id), 2.0);
        let bare_edges = self.sum_other_uncovered_support(definition, relation_no);
        let misses_paid = Self::count_cut_misses_paid(neuron, mid_relation.relation_id);
        let failure_cost = bare_edges + misses_paid;
        if !is_dead && failure_cost <= 2.0 + 1e-6 {
            return None;
        }
        Some(if is_dead { failure_cost + 1000.0 } else { failure_cost })
    }

    /// Sum uncovered support across all relations of `definition` other than `excluded_idx`.
    fn sum_other_uncovered_support(&self, definition: &Function, excluded_idx: usize) -> f32 {

        // Accumulate bare uncovered support across the left and right halves around `excluded_idx`.
        let mut total = 0.0f32;
        for (idx, relation) in definition.relations.iter().enumerate() {
            if idx != excluded_idx {
                total += self.uncovered_relation_support(relation);
            }
        }
        total
    }

    /// Count total misses paid across `neuron.history` on rows where `mid_relation_id` missed (`score == 0.0`).
    fn count_cut_misses_paid(neuron: &Neuron, mid_relation_id: RelationId) -> f32 {

        // Sum all zero-score inner entries on every history row where `mid_relation_id` missed.
        let mut misses_paid = 0.0f32;
        for observation in &neuron.history {
            let mid_missed = observation
                .inner
                .iter()
                .any(|&(relation_id, score)| relation_id == mid_relation_id && score == 0.0);
            if mid_missed {
                misses_paid += Self::count_zero_inner_scores(&observation.inner);
            }
        }
        misses_paid
    }

    /// Count how many `(relation_id, score)` entries in `inner` have `score == 0.0`.
    #[inline]
    fn count_zero_inner_scores(inner: &[(RelationId, f32)]) -> f32 {
        inner.iter().filter(|&&(_, score)| score == 0.0).count() as f32
    }

    /// Execute Cut-Split on `interneuron_id.function` at interior relation `cut_idx`:
    /// - Keeps the longer half on `interneuron_id` (tie-break: higher total support, then left).
    /// - For the split-off half: if alive (`support >= 3.0` for all relations) and budget remains, allocates `f2`,
    ///   carries over real `inner` records, and rewrites higher `used_by` functions & `H` histories.
    fn execute_cut_split(
        &mut self,
        interneuron_id: NeuronId,
        cut_idx: usize,
        h: usize,
        remaining_budget: &mut usize,
        effects: &mut UpdatePassEffects,
    ) {

        // Partition relations and phases around `cut_idx` and keep the longer/stronger half on `interneuron_id`.
        let old_def = self.neuron(interneuron_id).unwrap().function.clone().unwrap();
        let old_refs: Vec<NeuronId> = old_def.referenced_neurons().into_iter().map(|(id, _)| id).collect();
        let (kept_relations, kept_phases, split_relations, split_phases) =
            self.partition_cut_split_halves(interneuron_id, &old_def, cut_idx);
        self.install_kept_cut_half(interneuron_id, kept_relations, kept_phases, &old_refs);
        effects.mutated.push(interneuron_id);

        // Release the split-off half if dead (`support < 3.0`) or if the neuron budget is exhausted.
        let split_alive = !split_relations.is_empty()
            && split_relations
                .iter()
                .all(|relation| self.has_relation_support(relation, Some(interneuron_id), 3.0));
        if !split_alive || *remaining_budget == 0 {
            return;
        }

        // Allocate `f2`, carry over real `inner` records, and rewrite higher parents and living histories.
        *remaining_budget -= 1;
        let f2 = self.allocate_interneuron_slot(h);
        let (phase_map, relation_map) = self.install_split_off_function(f2, &split_relations, &split_phases);
        self.carry_over_cut_split_history(interneuron_id, f2, &phase_map, &relation_map);
        self.register_interneuron_indexes(f2);
        effects.mutated.push(f2);
        effects.added += 1;
        self.propagate_cut_split_rewrites(interneuron_id, f2, &phase_map, effects);
    }

    /// Split `old_def` around `cut_idx` into `(kept_relations, kept_phases, split_relations, split_phases)`.
    fn partition_cut_split_halves(
        &self,
        interneuron_id: NeuronId,
        old_def: &Function,
        cut_idx: usize,
    ) -> (VecDeque<Relation>, VecDeque<PhaseId>, VecDeque<Relation>, VecDeque<PhaseId>) {

        // Slice left and right segments around the removed interior relation.
        let left_relations: VecDeque<Relation> = old_def.relations.iter().take(cut_idx).cloned().collect();
        let left_phases: VecDeque<PhaseId> = old_def.phases.iter().take(cut_idx + 1).copied().collect();
        let right_relations: VecDeque<Relation> = old_def.relations.iter().skip(cut_idx + 1).cloned().collect();
        let right_phases: VecDeque<PhaseId> = old_def.phases.iter().skip(cut_idx + 1).copied().collect();

        // Keep the longer half, breaking length ties by higher total support (then left half).
        let left_support: f32 = left_relations
            .iter()
            .map(|relation| self.relation_support(relation, Some(interneuron_id)))
            .sum();
        let right_support: f32 = right_relations
            .iter()
            .map(|relation| self.relation_support(relation, Some(interneuron_id)))
            .sum();
        let keep_left = left_relations.len() > right_relations.len()
            || (left_relations.len() == right_relations.len() && left_support >= right_support - FLOAT_EPS);
        if keep_left {
            (left_relations, left_phases, right_relations, right_phases)
        }
        else {
            (right_relations, right_phases, left_relations, left_phases)
        }
    }

    /// Replace `interneuron_id.function` with the kept half and synchronize its reverse indexes.
    fn install_kept_cut_half(
        &mut self,
        interneuron_id: NeuronId,
        kept_relations: VecDeque<Relation>,
        kept_phases: VecDeque<PhaseId>,
        old_refs: &[NeuronId],
    ) {

        // Install the surviving half on `interneuron_id` and sync `function_index` / `used_by`.
        let neuron = self.neuron_mut(interneuron_id).unwrap();
        neuron.function = Some(Function {
            relations: kept_relations,
            phases: kept_phases,
            is_cycle: false,
            is_closed_shape: false,
        });
        self.sync_interneuron_indexes(interneuron_id, old_refs);
    }

    /// Allocate fresh monotonic phase/relation IDs on `f2` and install the split-off `Function`.
    fn install_split_off_function(
        &mut self,
        f2: NeuronId,
        split_relations: &VecDeque<Relation>,
        split_phases: &VecDeque<PhaseId>,
    ) -> (FxHashMap<PhaseId, PhaseId>, FxHashMap<RelationId, RelationId>) {

        // Allocate fresh monotonic phases and relations on `f2` and build both remap tables.
        let neuron = self.neuron_mut(f2).unwrap();
        let (new_phases, phase_map) = Self::alloc_cut_split_phases(neuron, split_phases);
        let (new_relations, relation_map) = Self::alloc_cut_split_relations(neuron, split_relations);
        neuron.function = Some(Function {
            relations: new_relations,
            phases: new_phases,
            is_cycle: false,
            is_closed_shape: false,
        });
        (phase_map, relation_map)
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

    /// Carry over real `inner` records from `interneuron_id.history` into `f2.history`.
    fn carry_over_cut_split_history(
        &mut self,
        interneuron_id: NeuronId,
        f2: NeuronId,
        phase_map: &FxHashMap<PhaseId, PhaseId>,
        relation_map: &FxHashMap<RelationId, RelationId>,
    ) {

        // Project `interneuron_id`'s history into `f2` keeping only mapped split-half inner records.
        let tip_phase = *phase_map.values().next().unwrap_or(&0);
        let carried_rows = self.build_carried_cut_observations(interneuron_id, tip_phase, relation_map);
        let neuron = self.neuron_mut(f2).unwrap();
        neuron.next_observation_id = (carried_rows.len() + 1) as ObservationId;
        neuron.history = carried_rows.into_iter().collect();
        neuron.rebuild_indexes();
    }

    /// Build projected `Observation`s carrying mapped `inner` scores from `interneuron_id.history`.
    fn build_carried_cut_observations(
        &self,
        interneuron_id: NeuronId,
        tip_phase: PhaseId,
        relation_map: &FxHashMap<RelationId, RelationId>,
    ) -> Vec<Observation> {

        // Copy each source observation's activation ID and mapped inner scores into a fresh observation.
        let Some(source) = self.neuron(interneuron_id) else {
            return Vec::new();
        };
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

    /// Rewrite living neuron histories and higher `used_by` parent functions after a `Cut-Split`.
    fn propagate_cut_split_rewrites(
        &mut self,
        interneuron_id: NeuronId,
        f2: NeuronId,
        phase_map: &FxHashMap<PhaseId, PhaseId>,
        effects: &mut UpdatePassEffects,
    ) {

        // Rewrite all living histories in parallel, then update every `used_by` parent function.
        let parents = self.used_by_parents(interneuron_id);
        self.dispatch_living(|neuron| {
            neuron.rewrite_cut_split(interneuron_id, f2, phase_map);
        });
        for parent in parents {
            self.rewrite_parent_defs_for_cut_split(parent, interneuron_id, f2, phase_map, effects);
        }
    }

    /// Rewrite higher parent `Function`s after Cut-Split (`[…, old_n@p_i, …] -> […, new_n@new_p, …]`).
    /// Bridge-seam safety check: if a parent thread bridges across BOTH `old_n` and `new_n`, cut the
    /// parent cleanly at that seam keeping the longer surviving segment so the thread invariant holds.
    fn rewrite_parent_defs_for_cut_split(
        &mut self,
        parent: NeuronId,
        old_n: NeuronId,
        new_n: NeuronId,
        phase_map: &FxHashMap<PhaseId, PhaseId>,
        effects: &mut UpdatePassEffects,
    ) {

        // Snapshot previous referenced neurons before mutating `parent.function`.
        let old_refs = self.definition_references(parent);
        let Some(parent_neuron) = self.neuron_mut(parent) else {
            return;
        };
        let (changed, became_empty) = Self::apply_cut_split_to_parent(parent_neuron, old_n, new_n, phase_map);
        if !changed {
            return;
        }

        // Sync reverse indexes and record board refresh + optional retirement on `effects`.
        self.sync_interneuron_indexes(parent, &old_refs);
        effects.mutated.push(parent);
        if became_empty {
            effects.retired.push(parent);
        }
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
        let Some(function) = parent_neuron.function.as_mut() else {
            return (false, true);
        };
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

        // Rewrite both endpoint stacks of every relation in `function`.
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
            if frame.neuron_id != old_n {
                continue;
            }
            let Some(&new_phase) = phase_map.get(&frame.phase_id) else {
                continue;
            };
            frame.neuron_id = new_n;
            frame.phase_id = new_phase;
            changed = true;
        }
        changed
    }

    /// Locate a broken thread seam (`relations[i].top_b != relations[next_i].top_a`) and split/open `function` there.
    fn repair_broken_cut_seam(function: &mut Function, next_phase_id: &mut PhaseId) {

        // Stop immediately when thread continuity still holds across every adjacent relation pair.
        let Some(seam) = Self::find_broken_cut_seam(function) else {
            return;
        };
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
            if next_i >= k {
                break;
            }
            if function.relations[i].top_b().neuron_id != function.relations[next_i].top_a().neuron_id {
                return Some(i);
            }
        }
        None
    }

    /// Open a cycle whose seam at `seam` became disconnected, appending a closing phase bead if needed.
    fn open_cycle_at_broken_seam(function: &mut Function, seam: usize, next_phase_id: &mut PhaseId) {

        // Rotate `seam + 1` to index 0, clear cycle flags, and append a trailing phase bead if missing.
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

    /// **Symmetric Inline-Merge**:
    /// Collapses redundant open-thread child `child_id` into its sole top-level parent `parent_id`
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

        // Require a living sole top-level parent with a non-empty definition.
        let (child_def, parent_id) = self.sole_inline_merge_parent(child_id)?;
        if !self.registry.is_alive(parent_id) {
            return None;
        }
        let parent_def = self.def_of(parent_id)?.clone();
        if parent_def.is_empty() {
            return None;
        }

        // Require `parent_def` to mention `child_id` at exactly one phase and only at its open ends.
        let child_phases: Vec<usize> = (0..parent_def.bead_count())
            .filter(|&idx| parent_def.bead_neuron(idx) == child_id)
            .collect();
        if child_phases.len() != 1 {
            return None;
        }
        let phase_number = child_phases[0];
        let reverse_child = Self::inline_splice_direction(&parent_def, &child_def, phase_number)?;
        Some((child_def, parent_id, parent_def, phase_number, reverse_child))
    }

    /// Return `(child_def, parent_id)` when `child_id` is a living open thread whose history is
    /// 100% covered by its sole top-level (`depth == 0`) parent.
    fn sole_inline_merge_parent(&self, child_id: NeuronId) -> Option<(Function, NeuronId)> {

        // Require a living open-thread interneuron with non-empty history.
        if !self.registry.is_alive(child_id) {
            return None;
        }
        let child_neuron = self.neuron(child_id)?;
        let child_def = child_neuron.function.as_ref()?;
        if child_def.is_cycle || child_def.is_empty() || child_neuron.history.is_empty() {
            return None;
        }

        // Confirm every historical call is covered by `first_parent` and no other `depth == 0` parent exists.
        let first_parent = child_neuron.history.front()?.covered_by?;
        if !child_neuron.history.iter().all(|row| row.covered_by == Some(first_parent)) {
            return None;
        }
        let top_parents: Vec<NeuronId> = child_neuron
            .used_by
            .iter()
            .filter(|&&(_, depth)| depth == 0)
            .map(|&(parent_id, _)| parent_id)
            .collect();
        if top_parents.len() != 1 || top_parents[0] != first_parent {
            return None;
        }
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

        // Reject touches on interior child beads or hairpin touches on the same open end.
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
        if !in_ok || !out_ok {
            return None;
        }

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
    fn splice_relations(next_relations: Vec<Relation>, phase_number: usize, new_relations: &[Relation]) -> VecDeque<Relation> {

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
    fn splice_phases(parent_phases: &VecDeque<PhaseId>, phase_number: usize, new_phases: &[PhaseId]) -> VecDeque<PhaseId> {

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

    /// Find `child_def`'s latest bead in time and return its mapped parent `PhaseId`.
    fn inline_tip_phase(
        child_def: &Function,
        child_to_parent_phase: &FxHashMap<PhaseId, PhaseId>,
        fallback_phase: PhaseId,
    ) -> PhaseId {

        // Walk temporal offsets across `child_def` to locate the latest bead index.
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

    /// Rewrite all living neurons' histories, live board Calls/edges, and higher `used_by` parent definitions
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

        // Snapshot previous references and rewrite both endpoint stacks on every relation of `higher_parent_id`.
        let old_refs = self.definition_references(higher_parent_id);
        let Some(higher_parent) = self.neuron_mut(higher_parent_id) else {
            return false;
        };
        let Some(def) = &mut higher_parent.function else {
            return false;
        };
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

    /// **Thread `Join`** on open threads of recognition's activated interneuron `interneuron_id`.
    /// - Inspects `C.edges` touching `phases.front()` or `phases.back()` (Self-Stripping `C`) AND
    ///   `C.absorbed` connecting `phases.back() <-> phases.front()` passing BOTH Cycle-Closing Guards
    ///   (`offset != 0` AND `K >= 3`).
    /// Record one observation's eligibility for an endpoint relation, incrementing `total` and
    /// tracking `observation_id` in `uncovered` when the observation is not covered by a parent.
    fn record_eligible_observation(
        is_eligible: bool,
        is_uncovered: bool,
        observation_id: ObservationId,
        total: &mut usize,
        uncovered: &mut FxHashSet<ObservationId>,
    ) {

        // Ignore observations that predate this endpoint relation.
        if !is_eligible {
            return;
        }

        // Count this eligible observation and record it if it is uncovered.
        *total += 1;
        if is_uncovered {
            uncovered.insert(observation_id);
        }
    }

    /// Whether `uncovered_count` out of `total_count` eligible observations can mathematically
    /// achieve strictly positive Join gain (`with - without - 1.0 > FLOAT_EPS`).
    #[inline]
    fn can_join_gain_be_positive(uncovered_count: usize, total_count: usize) -> bool {
        (2 * uncovered_count) as f32 - (total_count as f32) - 1.0 > FLOAT_EPS
    }

    /// Precompute front, back, and combined observation eligibility counts and uncovered sets
    /// for scoring `Join` candidates in a single pass over `neuron.history`.
    fn collect_join_eligibility(neuron: &Neuron, definition: &Function) -> JoinEligibility {

        // Identify the front and back endpoint relation IDs and initialize accumulators.
        let front_relation_id = definition.relations.front().unwrap().relation_id;
        let back_relation_id = definition.relations.back().unwrap().relation_id;
        let mut front_total = 0usize;
        let mut back_total = 0usize;
        let mut both_total = 0usize;
        let mut both_uncovered_count = 0usize;
        let mut front_uncovered = FxHashSet::default();
        let mut back_uncovered = FxHashSet::default();

        // Count every observation where the front/back attachment relation existed and track uncovered ones.
        for row in &neuron.history {
            let has_front = row.inner.iter().any(|&(relation_id, _)| relation_id == front_relation_id);
            let has_back = if back_relation_id == front_relation_id {
                has_front
            } else {
                row.inner.iter().any(|&(relation_id, _)| relation_id == back_relation_id)
            };
            let is_uncovered = row.covered_by.is_none();
            Self::record_eligible_observation(has_front, is_uncovered, row.id, &mut front_total, &mut front_uncovered);
            Self::record_eligible_observation(has_back, is_uncovered, row.id, &mut back_total, &mut back_uncovered);
            if has_front && has_back {
                both_total += 1;
                both_uncovered_count += usize::from(is_uncovered);
            }
        }

        // Bundle the precomputed counts and uncovered observation sets.
        JoinEligibility {
            front_total,
            back_total,
            both_total,
            both_uncovered_count,
            front_uncovered,
            back_uncovered,
        }
    }

    /// Score all collected `JoinCandidate`s via `neuron.edge_index` and pick the highest-gain winner
    /// (tie-breaking in favor of candidates that close a cycle).
    fn pick_best_join_candidate(
        &self,
        interneuron_id: NeuronId,
        neuron: &Neuron,
        definition: &Function,
        eligibility: &JoinEligibility,
        candidates: Vec<JoinCandidate>,
    ) -> Option<JoinCandidate> {

        // Score every candidate and keep the first highest-gain winner.
        let mut best: Option<(JoinCandidate, f32)> = None;
        for candidate in candidates {
            let Some(gain) = self.score_join_candidate(interneuron_id, neuron, definition, eligibility, &candidate) else {
                continue;
            };
            let better = match &best {
                None => true,
                Some((best_candidate, best_gain)) => {
                    gain > *best_gain + FLOAT_EPS
                        || ((gain - *best_gain).abs() <= FLOAT_EPS
                            && candidate.closes_cycle
                            && !best_candidate.closes_cycle)
                }
            };
            if better {
                best = Some((candidate, gain));
            }
        }
        best.map(|(winner, _)| winner)
    }

    /// Find the highest-gain `JoinCandidate` for `interneuron_id` (along with a clone of its
    /// current `Function` only when a candidate wins), borrowing `neuron` immutably with zero clones.
    fn find_winning_join_candidate(&self, interneuron_id: NeuronId) -> Option<(JoinCandidate, Function)> {

        // Require a living open-thread interneuron with at least one recorded Call observation.
        let neuron = self.neuron(interneuron_id)?;
        let definition = neuron.function.as_ref()?;
        if definition.is_cycle || definition.is_empty() || neuron.history.is_empty() {
            return None;
        }

        // Compute eligibility first so interneurons that cannot achieve positive gain skip candidate collection.
        let eligibility = Self::collect_join_eligibility(neuron, definition);
        let allow_front = Self::can_join_gain_be_positive(eligibility.front_uncovered.len(), eligibility.front_total);
        let allow_back = Self::can_join_gain_be_positive(eligibility.back_uncovered.len(), eligibility.back_total);
        let allow_absorbed = definition.bead_count() >= 3
            && Self::can_join_gain_be_positive(eligibility.both_uncovered_count, eligibility.both_total);
        if !allow_front && !allow_back && !allow_absorbed {
            return None;
        }

        // Collect all unique structural Join candidates for the ends that can still achieve positive gain.
        let candidates = self.collect_join_candidates(
            interneuron_id,
            definition,
            &neuron.history,
            allow_front,
            allow_back,
            allow_absorbed,
        );
        if candidates.is_empty() {
            return None;
        }

        // Score every candidate and clone `definition` only when a candidate actually wins.
        let winner = self.pick_best_join_candidate(interneuron_id, neuron, definition, &eligibility, candidates)?;
        Some((winner, definition.clone()))
    }

    /// Attempt to extend `interneuron_id` by one relation on either open end (or close a cycle):
    /// returns `true` when a winning `JoinCandidate` was installed onto `interneuron_id.function`.
    fn try_join_interneuron(&mut self, interneuron_id: NeuronId) -> bool {

        // Skip dead interneurons before searching for a Join candidate.
        if !self.registry.is_alive(interneuron_id) {
            return false;
        }

        // Collect and score all Join candidates across this interneuron's history via `edge_index`.
        let Some((winner, old_def)) = self.find_winning_join_candidate(interneuron_id) else {
            return false;
        };

        // Install the winning relation onto `function` and synchronize reverse indexes.
        self.apply_join_winner(interneuron_id, &old_def, winner);
        true
    }

    /// Deduplicate `candidate` in O(1) via `context.seen_keys` and append it if not already in `definition`.
    fn record_join_candidate(context: &mut JoinCollectionContext, candidate: JoinCandidate) {

        // Deduplicate structurally by `(at_back, closes_cycle, relation)` before checking `definition.relations`.
        let key = (candidate.at_back, candidate.closes_cycle, candidate.relation.clone());
        if !context.seen_keys.insert(key) {
            return;
        }

        // Skip relations that the interneuron already holds in either orientation.
        if context
            .definition
            .relations
            .iter()
            .any(|existing| existing.matches_undirected_exact(&candidate.relation))
        {
            return;
        }
        context.candidates.push(candidate);
    }

    /// Propose a cycle-closing `JoinCandidate` when an outside edge connects two adjacent Calls
    /// of the same interneuron (`back -> front` or `front -> back`), stripping `interneuron_id` off both ends.
    fn collect_self_neighbor_join_candidate(
        context: &mut JoinCollectionContext,
        snapshot: &EdgeSnapshot,
        top_a: NeuronState,
        top_b: NeuronState,
        stripped_a: &[NeuronState],
    ) {

        // Require a non-zero offset and a lifted far stack that does not contain `interneuron_id` deeper.
        if snapshot.offset.is_zero() || snapshot.end_b.len() < 2 {
            return;
        }
        let stripped_b = &snapshot.end_b[..snapshot.end_b.len() - 1];
        if stripped_b.iter().any(|frame| frame.neuron_id == context.interneuron_id) {
            return;
        }

        // Propose attaching at the back end when `top_a` is `back_phase` and `top_b` is `front_phase`.
        let is_back_to_front = context.allow_back
            && top_a.phase_id == context.back_phase
            && top_b.phase_id == context.front_phase
            && stripped_a.last().unwrap().neuron_id == context.back_neuron_id
            && stripped_b.last().unwrap().neuron_id == context.front_neuron_id
            && !context.thread_offset_sum.plus(&snapshot.offset).is_zero();
        if is_back_to_front {
            let relation = Relation {
                relation_id: 0,
                offset: snapshot.offset.clone(),
                end_a: NeuronStack::new(stripped_a.to_vec()),
                end_b: NeuronStack::new(stripped_b.to_vec()),
            };
            Self::record_join_candidate(
                context,
                JoinCandidate { relation, at_back: true, closes_cycle: true, is_absorbed: false },
            );
            return;
        }

        // Propose attaching at the front end when `top_a` is `front_phase` and `top_b` is `back_phase`.
        let negated_offset = snapshot.offset.negated();
        let is_front_to_back = context.allow_front
            && top_a.phase_id == context.front_phase
            && top_b.phase_id == context.back_phase
            && stripped_a.last().unwrap().neuron_id == context.front_neuron_id
            && stripped_b.last().unwrap().neuron_id == context.back_neuron_id
            && !context.thread_offset_sum.plus(&negated_offset).is_zero();
        if !is_front_to_back {
            return;
        }
        let relation = Relation {
            relation_id: 0,
            offset: negated_offset,
            end_a: NeuronStack::new(stripped_b.to_vec()),
            end_b: NeuronStack::new(stripped_a.to_vec()),
        };
        Self::record_join_candidate(
            context,
            JoinCandidate { relation, at_back: false, closes_cycle: true, is_absorbed: false },
        );
    }

    /// Propose a back-end `JoinCandidate` (`back -> neighbor`) from an external outside edge.
    fn collect_external_back_join_candidate(
        context: &mut JoinCollectionContext,
        snapshot: &EdgeSnapshot,
        stripped_a: &[NeuronState],
    ) {

        // Require the stripped near stack to match the thread's back bead neuron.
        if stripped_a.last().unwrap().neuron_id != context.back_neuron_id {
            return;
        }

        // Build the back-oriented relation and check whether it closes an advancing cycle.
        let relation = Relation {
            relation_id: 0,
            offset: snapshot.offset.clone(),
            end_a: NeuronStack::new(stripped_a.to_vec()),
            end_b: snapshot.end_b.clone(),
        };
        let closes_cycle = !relation.offset.is_zero()
            && *stripped_a.last().unwrap() == context.back_top_frame
            && *snapshot.end_b.last().unwrap() == context.front_top_frame
            && !context.thread_offset_sum.plus(&relation.offset).is_zero();
        Self::record_join_candidate(
            context,
            JoinCandidate { relation, at_back: true, closes_cycle, is_absorbed: false },
        );
    }

    /// Propose a front-end `JoinCandidate` (`neighbor -> front`) from an external outside edge.
    fn collect_external_front_join_candidate(
        context: &mut JoinCollectionContext,
        snapshot: &EdgeSnapshot,
        stripped_a: &[NeuronState],
    ) {

        // Require the stripped near stack to match the thread's front bead neuron.
        if stripped_a.last().unwrap().neuron_id != context.front_neuron_id {
            return;
        }

        // Orient along the thread (`neighbor -> front`) by negating the offset and swapping the ends.
        let relation = Relation {
            relation_id: 0,
            offset: snapshot.offset.negated(),
            end_a: snapshot.end_b.clone(),
            end_b: NeuronStack::new(stripped_a.to_vec()),
        };
        let closes_cycle = !relation.offset.is_zero()
            && *relation.end_b.last().unwrap() == context.front_top_frame
            && *relation.end_a.last().unwrap() == context.back_top_frame
            && !context.thread_offset_sum.plus(&relation.offset).is_zero();
        Self::record_join_candidate(
            context,
            JoinCandidate { relation, at_back: false, closes_cycle, is_absorbed: false },
        );
    }

    /// Inspect a single outside `EdgeSnapshot` on an uncovered observation and record any valid `JoinCandidate`.
    fn collect_outside_join_candidate_from_edge(context: &mut JoinCollectionContext, snapshot: &EdgeSnapshot) {

        // Require a lifted near stack belonging to `context.interneuron_id` at an eligible endpoint phase.
        let Some(&top_a) = snapshot.end_a.last() else {
            return;
        };
        if top_a.neuron_id != context.interneuron_id || snapshot.end_a.len() < 2 {
            return;
        }
        let matches_back = context.allow_back && top_a.phase_id == context.back_phase;
        let matches_front = context.allow_front && top_a.phase_id == context.front_phase;
        if !matches_back && !matches_front {
            return;
        }

        // Dispatch adjacent Calls of the same interneuron to self-neighbor cycle closing.
        let Some(&top_b) = snapshot.end_b.last() else {
            return;
        };
        let stripped_a = &snapshot.end_a[..snapshot.end_a.len() - 1];
        if top_b.neuron_id == context.interneuron_id {
            Self::collect_self_neighbor_join_candidate(context, snapshot, top_a, top_b, stripped_a);
            return;
        }

        // Reject far endpoints containing `interneuron_id` deeper or referencing it as an ancestor (prevents cycles).
        let mentions_self = snapshot.end_b.iter().any(|frame| frame.neuron_id == context.interneuron_id);
        if mentions_self || context.ancestor_neuron_ids.contains(&top_b.neuron_id) {
            return;
        }

        // Propose back-end and/or front-end Join candidates for this external neighbor edge.
        if matches_back {
            Self::collect_external_back_join_candidate(context, snapshot, stripped_a);
        }
        if matches_front {
            Self::collect_external_front_join_candidate(context, snapshot, stripped_a);
        }
    }

    /// Collect outside `Join` candidates from every edge on one uncovered observation.
    fn collect_outside_join_candidates_for_row(context: &mut JoinCollectionContext, edges: &[EdgeSnapshot]) {

        // Skip outside edge scanning completely when neither open end can achieve positive gain.
        if !context.allow_front && !context.allow_back {
            return;
        }

        // Inspect each outside edge snapshot recorded on this observation.
        for snapshot in edges {
            Self::collect_outside_join_candidate_from_edge(context, snapshot);
        }
    }

    /// Propose an absorbed cycle-closing `JoinCandidate` from a single absorbed internal edge
    /// connecting `back_phase` and `front_phase` of `context.interneuron_id`.
    fn collect_absorbed_join_candidate_from_edge(context: &mut JoinCollectionContext, snapshot: &EdgeSnapshot) {

        // Require a non-zero offset and both ends lifted under `context.interneuron_id`.
        if snapshot.offset.is_zero() || snapshot.end_a.len() < 2 || snapshot.end_b.len() < 2 {
            return;
        }
        let (Some(top_a), Some(top_b)) = (snapshot.end_a.last(), snapshot.end_b.last()) else {
            return;
        };
        if top_a.neuron_id != context.interneuron_id || top_b.neuron_id != context.interneuron_id {
            return;
        }

        // Orient the stripped relation `back -> front` when the two ends match `back_phase` and `front_phase`.
        let stripped_a = &snapshot.end_a[..snapshot.end_a.len() - 1];
        let stripped_b = &snapshot.end_b[..snapshot.end_b.len() - 1];
        let relation = if top_a.phase_id == context.back_phase && top_b.phase_id == context.front_phase {
            Relation {
                relation_id: 0,
                offset: snapshot.offset.clone(),
                end_a: NeuronStack::new(stripped_a.to_vec()),
                end_b: NeuronStack::new(stripped_b.to_vec()),
            }
        }
        else if top_b.phase_id == context.back_phase && top_a.phase_id == context.front_phase {
            Relation {
                relation_id: 0,
                offset: snapshot.offset.negated(),
                end_a: NeuronStack::new(stripped_b.to_vec()),
                end_b: NeuronStack::new(stripped_a.to_vec()),
            }
        }
        else {
            return;
        };

        // Deduplicate and record the absorbed cycle-closing candidate.
        Self::record_join_candidate(
            context,
            JoinCandidate { relation, at_back: true, closes_cycle: true, is_absorbed: true },
        );
    }

    /// Collect absorbed cycle-closing `Join` candidates from one uncovered observation.
    fn collect_absorbed_join_candidates_for_row(context: &mut JoinCollectionContext, absorbed: &[EdgeSnapshot]) {

        // Skip absorbed edges when closing a shape cannot achieve positive gain.
        if !context.allow_absorbed {
            return;
        }

        // Inspect each absorbed edge snapshot recorded on this observation.
        for snapshot in absorbed {
            Self::collect_absorbed_join_candidate_from_edge(context, snapshot);
        }
    }

    /// Collect unique structural `Join` candidates (outside edges & absorbed closing edges)
    /// from `interneuron_id`'s uncovered history rows using `used_by` ancestor lookup and O(1) dedup.
    fn collect_join_candidates(
        &self,
        interneuron_id: NeuronId,
        definition: &Function,
        history: &VecDeque<Observation>,
        allow_front: bool,
        allow_back: bool,
        allow_absorbed: bool,
    ) -> Vec<JoinCandidate> {

        // Precompute endpoint metadata, thread offset sum, and ancestor set from `used_by` once.
        let ancestor_neuron_ids = if allow_front || allow_back {
            self.collect_ancestor_neurons(interneuron_id)
        } else {
            FxHashSet::default()
        };
        let mut context = JoinCollectionContext {
            interneuron_id,
            definition,
            front_phase: *definition.phases.front().unwrap(),
            back_phase: *definition.phases.back().unwrap(),
            front_neuron_id: definition.bead_neuron(0),
            back_neuron_id: definition.bead_neuron(definition.bead_count() - 1),
            front_top_frame: definition.relations.front().unwrap().top_a(),
            back_top_frame: definition.relations.back().unwrap().top_b(),
            thread_offset_sum: definition.relations.iter().fold(Offset::zero(), |acc, r| acc.plus(&r.offset)),
            allow_front,
            allow_back,
            allow_absorbed,
            ancestor_neuron_ids,
            seen_keys: FxHashSet::default(),
            candidates: Vec::new(),
        };

        // Scan only uncovered Call observations in chronological order so candidate tie-breaking is preserved.
        for row in history {
            if row.covered_by.is_some() {
                continue;
            }
            Self::collect_outside_join_candidates_for_row(&mut context, &row.edges);
            Self::collect_absorbed_join_candidates_for_row(&mut context, &row.absorbed);
        }
        context.candidates
    }

    /// Score an absorbed cycle-closing `JoinCandidate` over eligible observations in `neuron.history`.
    fn score_absorbed_join_candidate(
        &self,
        interneuron_id: NeuronId,
        neuron: &Neuron,
        def: &Function,
        candidate: &JoinCandidate,
    ) -> Option<f32> {

        // Skip if another existing function already holds this exact relation (no stealing).
        if self.any_function_holds_exact(&candidate.relation) {
            return None;
        }

        // Gather endpoint phases, relation IDs, and running score accumulators.
        let p_front = *def.phases.front().unwrap();
        let p_back = *def.phases.back().unwrap();
        let front_relation_id = def.relations.front().unwrap().relation_id;
        let back_relation_id = def.relations.back().unwrap().relation_id;
        let mut with = 0.0f32;
        let mut without = 0.0f32;
        let mut seen_edge_ids: FxHashSet<EdgeId> = FxHashSet::default();

        // Score only calls where both thread ends already existed in `def`.
        for row in &neuron.history {
            if !row.inner.iter().any(|&(relation_id, _)| relation_id == front_relation_id)
                || !row.inner.iter().any(|&(relation_id, _)| relation_id == back_relation_id)
            {
                continue;
            }
            if row.covered_by.is_some() {
                without += 1.0;
                continue;
            }

            let best_hit = Self::best_absorbed_join_hit(interneuron_id, p_front, p_back, row, candidate, &seen_edge_ids);
            if let Some((gain, edge_id)) = best_hit {
                seen_edge_ids.insert(edge_id);
                with += gain;
            } else {
                without += 1.0;
            }
        }

        // Compute net Join gain (`with - without - 1`) and reject non-positive candidates.
        let gain = with - without - 1.0;
        if gain <= FLOAT_EPS {
            return None;
        }
        Some(gain)
    }

    /// Score one `JoinCandidate` (`gain = with - without - 1.0 > 0`), using `neuron.edge_index` for
    /// outside candidates and `neuron.history` absorbed edges for closed-shape cycle candidates.
    fn score_join_candidate(
        &self,
        interneuron_id: NeuronId,
        neuron: &Neuron,
        def: &Function,
        eligibility: &JoinEligibility,
        candidate: &JoinCandidate,
    ) -> Option<f32> {

        // Absorbed closed-shape cycle candidates live in `observation.absorbed`, not `edge_index`.
        if candidate.is_absorbed {
            return self.score_absorbed_join_candidate(interneuron_id, neuron, def, candidate);
        }

        // Select the attachment phase and precomputed eligibility for the candidate's end.
        let p_front = *def.phases.front().unwrap();
        let p_back = *def.phases.back().unwrap();
        let (attach_phase, other_phase, eligible_total, eligible_uncovered) = if candidate.at_back {
            (p_back, p_front, eligibility.back_total, &eligibility.back_uncovered)
        } else {
            (p_front, p_back, eligibility.front_total, &eligibility.front_uncovered)
        };

        // Score through `neuron.edge_index` first so O(1) upper-bound pruning rejects weak candidates
        // before running the function-index uniqueness check.
        let gain = neuron.score_outside_join(
            &candidate.relation,
            attach_phase,
            other_phase,
            candidate.at_back,
            candidate.closes_cycle,
            eligible_total,
            eligible_uncovered,
        )?;
        if self.any_function_holds_exact(&candidate.relation) {
            return None;
        }
        Some(gain)
    }

    /// Best matching absorbed edge in `row` for an absorbed cycle-closing `JoinCandidate`.
    fn best_absorbed_join_hit(
        interneuron_id: NeuronId,
        p_front: PhaseId,
        p_back: PhaseId,
        row: &Observation,
        candidate: &JoinCandidate,
        seen_edge_ids: &FxHashSet<EdgeId>,
    ) -> Option<(f32, EdgeId)> {

        // Scan unclaimed absorbed edges connecting `p_back` and `p_front` for the highest score.
        let mut best_hit: Option<(f32, EdgeId)> = None;
        for snap in &row.absorbed {
            if seen_edge_ids.contains(&snap.edge_id) {
                continue;
            }
            let (Some(ta), Some(tb)) = (snap.end_a.last(), snap.end_b.last()) else {
                continue;
            };
            if ta.neuron_id != interneuron_id || tb.neuron_id != interneuron_id || snap.end_a.len() < 2 || snap.end_b.len() < 2 {
                continue;
            }
            let sa = &snap.end_a[..snap.end_a.len() - 1];
            let sb = &snap.end_b[..snap.end_b.len() - 1];
            let err_opt = if ta.phase_id == p_back && tb.phase_id == p_front {
                candidate.relation.match_oriented(sa, sb, &snap.offset)
            }
            else if tb.phase_id == p_back && ta.phase_id == p_front {
                candidate.relation.match_oriented(sb, sa, &snap.offset.negated())
            }
            else {
                None
            };
            let Some(err) = err_opt else {
                continue;
            };
            let gain = 1.0 - err;
            if best_hit.map_or(true, |(best_gain, _)| gain > best_gain) {
                best_hit = Some((gain, snap.edge_id));
            }
        }
        best_hit
    }

    /// Install a winning `JoinCandidate` onto `interneuron_id.function` and sync `function_index`/`used_by`.
    fn apply_join_winner(&mut self, interneuron_id: NeuronId, old_def: &Function, winner: JoinCandidate) {

        // Snapshot previous references and mutate `interneuron_id.function` in place.
        let old_refs: Vec<NeuronId> = old_def.referenced_neurons().into_iter().map(|(id, _)| id).collect();
        self.append_join_relation(interneuron_id, winner);
        self.sync_interneuron_indexes(interneuron_id, &old_refs);
    }

    /// Append or prepend `winner` onto `interneuron_id.function` (or close its cycle).
    fn append_join_relation(&mut self, interneuron_id: NeuronId, winner: JoinCandidate) {

        // Allocate a fresh `RelationId` and attach the relation at the winning end or cycle seam.
        let neuron = self.neuron_mut(interneuron_id).unwrap();
        let mut relation = winner.relation;
        relation.relation_id = neuron.alloc_relation_id();
        if winner.closes_cycle {
            let def = neuron.function.as_mut().unwrap();
            def.relations.push_back(relation);
            def.is_cycle = true;
            def.is_closed_shape = winner.is_absorbed;
            return;
        }
        let new_phase = neuron.alloc_phase_id();
        let def = neuron.function.as_mut().unwrap();
        if winner.at_back {
            def.relations.push_back(relation);
            def.phases.push_back(new_phase);
        }
        else {
            def.relations.push_front(relation);
            def.phases.push_front(new_phase);
        }
    }

    /// Uniqueness check using `function_index` (zero `exact_relations` map!).
    pub(crate) fn any_function_holds_exact(&self, candidate: &Relation) -> bool {

        // Gather all indexed interneurons watching `(top_a, top_b, +offset)` or `(top_b, top_a, -offset)`.
        let neuron_a_id = candidate.top_a().neuron_id;
        let neuron_b_id = candidate.top_b().neuron_id;
        let mut interneurons = Vec::new();
        if let Some(list) = self
            .neuron(neuron_a_id)
            .and_then(|neuron| neuron.function_index.get(&(neuron_b_id, candidate.offset.clone())))
        {
            interneurons.extend(list.iter().copied());
        }
        if let Some(list) = self
            .neuron(neuron_b_id)
            .and_then(|neuron| neuron.function_index.get(&(neuron_a_id, candidate.offset.negated())))
        {
            interneurons.extend(list.iter().copied());
        }

        // Deduplicate indexed interneurons and test whether any living one holds a matching relation.
        interneurons.sort_unstable();
        interneurons.dedup();
        interneurons.into_iter().any(|id| {
            self.registry.is_alive(id)
                && self.neuron(id).map_or(false, |neuron| neuron.holds_matching_relation(candidate))
        })
    }
}
