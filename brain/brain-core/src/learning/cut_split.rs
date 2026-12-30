/// Learning Update Pass 2 — Symmetric `Cut-Split`:
/// Splits an open thread of length `>= 3` at its worst failing interior relation (`support < 2.0`
/// or `bare_edges + misses_paid > 2.0`), keeping the stronger half on the existing interneuron and
/// allocating a new interneuron for the split-off half when alive (`support >= 3.0`) and within budget.
///
/// Parallel 2-hop flow across `Region -> Column`:
/// - Hop 1 (`collect_cut_split_checks`): living open-thread candidates (`K >= 3`) precompute their
///   interior `misses_paid` locally inside their owning columns.
/// - Hop 2 (`measure_cut_split_supports`): `top_a` and `top_b` neurons evaluate uncovered support
///   and interior `>= 2.0` support together in one parallel dispatch.
/// - Commit: executes the first failing cut in candidate order and resumes parallel scanning on
///   remaining candidates (99%+ of frames finish in one 2-hop pass with zero splits).

use std::collections::VecDeque;

use rustc_hash::FxHashMap;

use super::types::UpdateScanPlan;
use crate::core::NeuronStack;
use crate::dictionary::{Function, Relation};
use crate::storage::{CutSplitNeuronCheck, Neuron, Observation, Thalamus, UpdatePassEffects, UpdateSupportQuery};
use crate::types::*;

impl Thalamus {
    /// Commit Symmetric `Cut-Split` directly from the consolidated Hop 1 + Hop 2 `plan` when `Leave`
    /// made no mutations (zero extra hops when no cut fires; rescans remaining candidates after any cut).
    pub(crate) fn commit_cut_split_from_plan(
        &mut self,
        plan: &UpdateScanPlan,
        candidates: &[NeuronId],
        h: usize,
        mut remaining_budget: usize,
    ) -> UpdatePassEffects {

        // Pick the first failing cut from precomputed Hop 1 + Hop 2 slices; return immediately if none.
        let Some((offset, interneuron_id, cut_idx)) = Self::pick_first_failing_cut_split(
            &plan.cut_split_checks,
            &plan.cut_split_uncovered,
            &plan.cut_split_has_support,
        ) else {
            return UpdatePassEffects::default();
        };

        // Execute the first split, then resume fresh parallel scanning on any remaining candidates.
        let mut effects = UpdatePassEffects::default();
        self.execute_cut_split(interneuron_id, cut_idx, h, &mut remaining_budget, &mut effects);
        self.run_cut_split_from_cursor(candidates, offset + 1, h, &mut remaining_budget, &mut effects);
        effects
    }

    /// Run Symmetric `Cut-Split` freshly across all `candidates` (used when `Leave` mutated state).
    pub(crate) fn run_cut_split_pass(
        &mut self,
        candidates: &[NeuronId],
        h: usize,
        mut remaining_budget: usize,
    ) -> UpdatePassEffects {

        // Scan candidates in parallel starting from index 0.
        let mut effects = UpdatePassEffects::default();
        self.run_cut_split_from_cursor(candidates, 0, h, &mut remaining_budget, &mut effects);
        effects
    }

    /// Scan `candidates[start_cursor..]` in parallel and apply failing cuts in ascending candidate order.
    fn run_cut_split_from_cursor(
        &mut self,
        candidates: &[NeuronId],
        mut cursor: usize,
        h: usize,
        remaining_budget: &mut usize,
        effects: &mut UpdatePassEffects,
    ) {

        // Execute each failing cut and resume fresh scanning on the remaining tail.
        while let Some((offset, interneuron_id, cut_idx)) = self.find_next_cut_split(&candidates[cursor..]) {
            self.execute_cut_split(interneuron_id, cut_idx, h, remaining_budget, effects);
            cursor += offset + 1;
        }
    }

    /// Find the first candidate in `candidates` that qualifies for `Cut-Split` via 2 parallel column hops.
    fn find_next_cut_split(&self, candidates: &[NeuronId]) -> Option<(usize, NeuronId, usize)> {

        // Hop 1: collect local interior miss counts from living open threads of length `>= 3`.
        let checks = self.collect_cut_split_checks(candidates);
        if checks.is_empty() { return None; }

        // Hop 2: measure uncovered and interior relation supports across `top_a` and `top_b` in one batch.
        let (uncovered_supports, interior_has_support) = self.measure_cut_split_supports(&checks);

        // Return the first candidate in ascending order with a failing interior relation.
        Self::pick_first_failing_cut_split(&checks, &uncovered_supports, &interior_has_support)
    }

    /// Hop 1: dispatch `neuron.collect_cut_split_check(offset)` across living `candidates`.
    fn collect_cut_split_checks(&self, candidates: &[NeuronId]) -> Vec<CutSplitNeuronCheck> {

        // Build one read-only task per living candidate preserving its slice offset.
        let tasks: Vec<(NeuronId, usize)> = candidates
            .iter()
            .enumerate()
            .filter(|&(_, &interneuron_id)| self.registry.is_alive(interneuron_id) && self.neuron(interneuron_id).is_some())
            .map(|(offset, &interneuron_id)| (interneuron_id, offset))
            .collect();
        self.dispatch_read(tasks, |neuron, offset| neuron.collect_cut_split_check(offset))
            .into_iter()
            .flatten()
            .collect()
    }

    /// Hop 2: measure uncovered support and interior `>= 2.0` owner support for every relation across
    /// `checks` in one parallel `dispatch_read` covering both `top_a` and `top_b`.
    fn measure_cut_split_supports(&self, checks: &[CutSplitNeuronCheck]) -> (Vec<f32>, Vec<bool>) {

        // Flatten every relation across `checks` along with its reversed copy for `top_b`.
        let flat = Self::flatten_cut_split_relations(checks);
        let total = flat.len();
        let mut uncovered = vec![0.0f32; total];
        let mut has_support = vec![false; total];

        // Group both `top_a` (forward) and `top_b` (reversed) queries per target neuron and dispatch once.
        let tasks = self.group_cut_split_support_queries(&flat);
        let batches = self.dispatch_read(tasks, |neuron, queries| neuron.evaluate_update_support_queries(&queries));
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
        let mut slots: FxHashMap<NeuronId, usize> = FxHashMap::default();
        for (flat_index, (forward, reversed, interior_owner)) in flat.iter().enumerate() {
            self.enqueue_cut_split_query(&mut tasks, &mut slots, flat_index, forward, *interior_owner);
            self.enqueue_cut_split_query(&mut tasks, &mut slots, flat_index, reversed, *interior_owner);
        }
        tasks
    }

    /// Append one oriented `Cut-Split` support query into `relation.top_a`'s task bucket when that neuron exists.
    fn enqueue_cut_split_query<'a>(
        &self,
        tasks: &mut Vec<(NeuronId, Vec<UpdateSupportQuery<'a>>)>,
        slots: &mut FxHashMap<NeuronId, usize>,
        flat_index: usize,
        relation: &'a Relation,
        interior_owner: Option<NeuronId>,
    ) {

        // Skip missing neurons (their support is implicitly zero) and bucket existing ones by `NeuronId`.
        let target_id = relation.top_a().neuron_id;
        if self.neuron(target_id).is_none() { return; }
        let query = UpdateSupportQuery {
            query_id: flat_index,
            relation,
            owner_id: interior_owner,
            min_support: 2.0,
            measure_uncovered: true,
        };
        if let Some(&slot) = slots.get(&target_id) {
            tasks[slot].1.push(query);
            return;
        }
        slots.insert(target_id, tasks.len());
        tasks.push((target_id, vec![query]));
    }

    /// Combine `top_a` and `top_b` measurements (`max` uncovered support, `||` interior `>= 2.0` support).
    fn merge_cut_split_measurements(
        batches: Vec<Vec<(usize, f32, bool)>>,
        uncovered: &mut [f32],
        has_support: &mut [bool],
    ) {

        // Keep the larger uncovered support and logical OR of interior support across both sides.
        for (flat_index, side_uncovered, side_has_support) in batches.into_iter().flatten() {
            uncovered[flat_index] = uncovered[flat_index].max(side_uncovered);
            has_support[flat_index] |= side_has_support;
        }
    }

    /// Scan `checks` in ascending candidate order and return the first failing `(offset, interneuron_id, cut_idx)`.
    fn pick_first_failing_cut_split(
        checks: &[CutSplitNeuronCheck],
        uncovered_supports: &[f32],
        interior_has_support: &[bool],
    ) -> Option<(usize, NeuronId, usize)> {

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
                return Some((check.candidate_offset, check.interneuron_id, cut_idx));
            }
            start = end;
        }
        None
    }

    /// Pick the worst failing interior relation index `1..(k - 1)` from precomputed Hop 1 + Hop 2 slices.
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

    /// Execute `Cut-Split` on `interneuron_id.function` at interior relation `cut_idx`:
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
        if !split_alive || *remaining_budget == 0 { return; }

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
        let Some(source) = self.neuron(interneuron_id) else { return Vec::new(); };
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

    /// Rewrite higher parent `Function`s after `Cut-Split` (`[…, old_n@p_i, …] -> […, new_n@new_p, …]`).
    /// Bridge-seam safety check: if a parent thread bridges across both `old_n` and `new_n`, cut the
    /// parent cleanly at that seam keeping the longer surviving segment so thread continuity holds.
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
        let Some(parent_neuron) = self.neuron_mut(parent) else { return; };
        let (changed, became_empty) = Self::apply_cut_split_to_parent(parent_neuron, old_n, new_n, phase_map);
        if !changed { return; }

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
