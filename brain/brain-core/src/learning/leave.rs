/// Learning Update Pass 1 — Thread `Leave`:
/// - Open thread (`K >= 2`): either end (`front` / `back`) leaves if `inside + beside` worth `<= 0`
///   or historical support `< 2.0`.
/// - Cycle (`K >= 2`): any relation leaves (lowest worth first), opening cleanly without renumbering.
/// - Sole relation (`K == 1`): leaves if support `< 3.0`, emptying `Function` and retiring the interneuron.
///
/// Consumes the precomputed Hop 1 + Hop 2 `UpdateScanPlan` from `update_plan.rs` and commits drops
/// and retirements deterministically on only the rare interneurons with a failing relation.

use super::types::UpdateScanPlan;
use crate::dictionary::Function;
use crate::storage::{LeaveRelationCheck, Neuron, Thalamus, UpdatePassEffects};
use crate::types::*;

impl Thalamus {
    /// Commit Thread `Leave` from the consolidated Hop 1 + Hop 2 `plan`, mutating only the rare
    /// interneurons with at least one failing relation in deterministic candidate order.
    pub(crate) fn commit_leave_pass(&mut self, plan: &UpdateScanPlan) -> UpdatePassEffects {

        // Group checks that failed worth or lacked support on both sides in candidate order.
        if plan.leave_checks.is_empty() { return UpdatePassEffects::default(); }
        let failing_groups = Self::group_failing_checks_by_interneuron(&plan.leave_checks, &plan.leave_has_support);
        if failing_groups.is_empty() { return UpdatePassEffects::default(); }

        // Commit drops and retirements in candidate order for interneurons with failing relations.
        self.apply_leave_decisions(&plan.leave_checks, &failing_groups)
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
