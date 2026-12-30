/// Learning Update Pass 1 — Thread `Leave`:
/// - Open thread (`K >= 2`): either end (`front` / `back`) leaves if `inside + beside` worth `<= 0`
///   or historical support `< 2.0`.
/// - Cycle (`K >= 2`): any relation leaves (lowest worth first), opening cleanly without renumbering.
/// - Sole relation (`K == 1`): leaves if support `< 3.0`, emptying `Function` and retiring the interneuron.
///
/// Parallel 2-hop flow across `Region -> Column`:
/// - Hop 1 (`collect_leave_checks`): each living candidate interneuron computes local `inside + beside`
///   worth in its own column and emits its candidate `LeaveRelationCheck`s.
/// - Hop 2 (`find_failing_leave_checks`): all `top_a` and `top_b` neurons answer batched support checks
///   together in one parallel dispatch.
/// - Commit (`apply_leave_decisions`): only the rare interneurons with a failing relation mutate
///   `function` and sync `function_index` / `used_by` in deterministic candidate order.

use rustc_hash::FxHashMap;

use crate::dictionary::{Function, Relation};
use crate::storage::{LeaveRelationCheck, Neuron, Thalamus, UpdatePassEffects};
use crate::types::*;

impl Thalamus {
    /// Run Thread `Leave` across all `candidates` via 2-hop parallel column reads followed by
    /// deterministic commits on only the interneurons that drop a relation or retire.
    pub(crate) fn run_leave_pass(&mut self, candidates: &[NeuronId]) -> UpdatePassEffects {

        // Hop 1: collect local worth evaluations and relation checks from living candidate interneurons.
        let checks = self.collect_leave_checks(candidates);
        if checks.is_empty() { return UpdatePassEffects::default(); }

        // Hop 2: check relation support across both `top_a` and `top_b` in one parallel dispatch.
        let failing_groups = self.find_failing_leave_checks(&checks);
        if failing_groups.is_empty() { return UpdatePassEffects::default(); }

        // Commit drops and retirements in candidate order for interneurons with at least one failing relation.
        self.apply_leave_decisions(&checks, &failing_groups)
    }

    /// Hop 1: dispatch `neuron.collect_leave_checks()` across all living candidate interneurons.
    fn collect_leave_checks(&self, candidates: &[NeuronId]) -> Vec<LeaveRelationCheck> {

        // Build one read-only task per living candidate interneuron in deterministic input order.
        let tasks: Vec<(NeuronId, ())> = candidates
            .iter()
            .copied()
            .filter(|&interneuron_id| self.registry.is_alive(interneuron_id) && self.neuron(interneuron_id).is_some())
            .map(|interneuron_id| (interneuron_id, ()))
            .collect();
        self.dispatch_read(tasks, |neuron, ()| neuron.collect_leave_checks())
            .into_iter()
            .flatten()
            .collect()
    }

    /// Hop 2: identify every failing `LeaveRelationCheck` (`fails_worth` or support below threshold on
    /// both `top_a` and `top_b`), grouped per interneuron in deterministic candidate order.
    fn find_failing_leave_checks(&self, checks: &[LeaveRelationCheck]) -> Vec<(NeuronId, Vec<usize>)> {

        // Build reversed relations for checks that passed worth and need support verification.
        let reversed: Vec<(usize, Relation)> = checks
            .iter()
            .enumerate()
            .filter(|(_, check)| !check.fails_worth)
            .map(|(check_index, check)| (check_index, check.relation.reversed()))
            .collect();

        // Dispatch both `top_a` (forward) and `top_b` (reversed) support queries in one parallel hop.
        let mut has_support = vec![false; checks.len()];
        let tasks = self.group_leave_support_queries(checks, &reversed);
        let passed_batches = self.dispatch_read(tasks, |neuron, queries| neuron.check_relations_support(&queries));
        Self::mark_passed_check_indices(passed_batches, &mut has_support);

        // Group checks that failed worth or lacked support on both sides, preserving candidate order.
        Self::group_failing_checks_by_interneuron(checks, &has_support)
    }

    /// Group forward (`top_a`) and reversed (`top_b`) support queries by target neuron for one parallel hop.
    fn group_leave_support_queries<'a>(
        &self,
        checks: &'a [LeaveRelationCheck],
        reversed: &'a [(usize, Relation)],
    ) -> Vec<(NeuronId, Vec<(usize, &'a Relation, Option<NeuronId>, f32)>)> {

        // Bucket both sides per target neuron so each owning column evaluates its neuron once.
        let mut tasks: Vec<(NeuronId, Vec<(usize, &'a Relation, Option<NeuronId>, f32)>)> = Vec::new();
        let mut slots: FxHashMap<NeuronId, usize> = FxHashMap::default();
        for (check_index, reversed_relation) in reversed {
            let check = &checks[*check_index];
            let owner_id = Some(check.interneuron_id);
            self.enqueue_support_query(&mut tasks, &mut slots, *check_index, &check.relation, owner_id, check.min_support);
            self.enqueue_support_query(&mut tasks, &mut slots, *check_index, reversed_relation, owner_id, check.min_support);
        }
        tasks
    }

    /// Append one oriented support query to `relation.top_a`'s task bucket when that neuron exists.
    fn enqueue_support_query<'a>(
        &self,
        tasks: &mut Vec<(NeuronId, Vec<(usize, &'a Relation, Option<NeuronId>, f32)>)>,
        slots: &mut FxHashMap<NeuronId, usize>,
        check_index: usize,
        relation: &'a Relation,
        owner_id: Option<NeuronId>,
        min_support: f32,
    ) {

        // Skip missing neurons (their support is implicitly zero) and bucket existing ones by `NeuronId`.
        let target_id = relation.top_a().neuron_id;
        if self.neuron(target_id).is_none() { return; }
        let query = (check_index, relation, owner_id, min_support);
        if let Some(&slot) = slots.get(&target_id) {
            tasks[slot].1.push(query);
            return;
        }
        slots.insert(target_id, tasks.len());
        tasks.push((target_id, vec![query]));
    }

    /// Record every passing `check_index` returned from Hop 2 in `has_support`.
    fn mark_passed_check_indices(passed_batches: Vec<Vec<usize>>, has_support: &mut [bool]) {

        // Mark a check as supported if either `top_a` or `top_b` met `min_support`.
        for check_index in passed_batches.into_iter().flatten() {
            has_support[check_index] = true;
        }
    }

    /// Group failing check indices by `interneuron_id` preserving candidate order.
    fn group_failing_checks_by_interneuron(
        checks: &[LeaveRelationCheck],
        has_support: &[bool],
    ) -> Vec<(NeuronId, Vec<usize>)> {

        // Because `checks` is contiguous per interneuron in candidate order, group adjacent failing runs.
        let mut groups: Vec<(NeuronId, Vec<usize>)> = Vec::new();
        for (check_index, check) in checks.iter().enumerate() {
            if !check.fails_worth && has_support[check_index] { continue; }
            if let Some((_, indices)) = groups.last_mut().filter(|(last_id, _)| *last_id == check.interneuron_id) {
                indices.push(check_index);
                continue;
            }
            groups.push((check.interneuron_id, vec![check_index]));
        }
        groups
    }

    /// Commit `Leave` drops and retirements in candidate order for every interneuron with failing checks.
    fn apply_leave_decisions(
        &mut self,
        checks: &[LeaveRelationCheck],
        failing_groups: &[(NeuronId, Vec<usize>)],
    ) -> UpdatePassEffects {

        // Apply each failing interneuron's mutation and sync its reverse indexes.
        let mut effects = UpdatePassEffects::default();
        for (interneuron_id, failing_indices) in failing_groups {
            self.apply_leave_interneuron(*interneuron_id, checks, failing_indices, &mut effects);
        }
        effects
    }

    /// Plan the final surviving `Function` (if any) for one failing interneuron, install it, and sync indexes.
    fn apply_leave_interneuron(
        &mut self,
        interneuron_id: NeuronId,
        checks: &[LeaveRelationCheck],
        failing_indices: &[usize],
        effects: &mut UpdatePassEffects,
    ) {

        // Compute the post-leave function definition (`None` when the function empties).
        let new_def = self.build_post_leave_definition(interneuron_id, checks, failing_indices);

        // Snapshot old referenced neurons before mutating `function` so `function_index` and `used_by` stay in sync.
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

    /// Build the post-leave `Option<Function>` for an interneuron with at least one failing check.
    fn build_post_leave_definition(
        &self,
        interneuron_id: NeuronId,
        checks: &[LeaveRelationCheck],
        failing_indices: &[usize],
    ) -> Option<Function> {

        // Sole relation (`k == 1`) retires immediately; multi-relation picks the worst drop and iterates.
        let neuron = self.neuron(interneuron_id)?;
        let definition = neuron.function.as_ref()?;
        if definition.relations.len() <= 1 { return None; }
        let drop_index = self.pick_worst_failing_leave_check(interneuron_id, checks, failing_indices);
        self.finish_leave_plan(interneuron_id, neuron, definition.clone(), drop_index)
    }

    /// Choose the worst relation index among `failing_indices` for one multi-relation interneuron.
    fn pick_worst_failing_leave_check(
        &self,
        interneuron_id: NeuronId,
        checks: &[LeaveRelationCheck],
        failing_indices: &[usize],
    ) -> usize {

        // Fast path: when only one relation failed, skip exact support tie-breaking completely.
        if failing_indices.len() == 1 { return checks[failing_indices[0]].relation_no; }

        // Multiple relations failed on the same interneuron: break ties by worth, exact support, and index.
        let mut worst: Option<(usize, f32, f32)> = None;
        for &check_index in failing_indices {
            let check = &checks[check_index];
            let support = self.relation_support(&check.relation, Some(interneuron_id));
            if Self::is_worse_leave_candidate(worst, check.relation_no, check.worth, support) {
                worst = Some((check.relation_no, check.worth, support));
            }
        }
        worst.expect("failing_indices is non-empty").0
    }

    /// Repeatedly drop failing relations from a cloned `working_def` until it stabilizes or empties.
    fn finish_leave_plan(
        &self,
        interneuron_id: NeuronId,
        neuron: &Neuron,
        mut working_def: Function,
        first_drop_index: usize,
    ) -> Option<Function> {

        // Apply the first drop, then keep pruning while any remaining relation fails `Leave`.
        Self::remove_leaving_relation(&mut working_def, first_drop_index);
        loop {
            if working_def.is_empty() { return None; }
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
            let relation_no = Neuron::leave_relation_index(definition.is_cycle, step, k);
            let Some((worth, support)) = self.evaluate_leave_relation(interneuron_id, neuron, definition, relation_no) else {
                continue;
            };
            if Self::is_worse_leave_candidate(worst, relation_no, worth, support) {
                worst = Some((relation_no, worth, support));
            }
        }
        worst.map(|(drop_index, _, _)| drop_index)
    }

    /// Evaluate whether `definition.relations[relation_no]` qualifies to leave (`worth <= 0` or `support < 2`),
    /// returning `Some((worth, support))` when it should be considered for removal.
    fn evaluate_leave_relation(
        &self,
        interneuron_id: NeuronId,
        neuron: &Neuron,
        definition: &Function,
        relation_no: usize,
    ) -> Option<(f32, f32)> {

        // Compute local `inside + beside` worth on `neuron` and keep if worth and support both pass.
        let relation = &definition.relations[relation_no];
        let (worth, fails_worth) = neuron.evaluate_leave_worth(definition, relation_no);
        if !fails_worth && self.has_relation_support(relation, Some(interneuron_id), 2.0) {
            return None;
        }

        // Exact support breaks ties among multiple relations that qualify to leave.
        let support = self.relation_support(relation, Some(interneuron_id));
        Some((worth, support))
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

    /// Remove `drop_index` from `definition` using cycle-opening or front/back popping.
    fn remove_leaving_relation(definition: &mut Function, drop_index: usize) {

        // Cycles open into linear threads at `drop_index`; open threads pop the matching end.
        if definition.is_cycle {
            definition.open_loop_at(drop_index);
        }
        else if drop_index == 0 {
            definition.pop_front_relation();
        }
        else {
            definition.pop_back_relation();
        }
    }
}
