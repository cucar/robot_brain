/// Learning Update Pass 1 — Thread `Leave`:
/// - Open thread (`K >= 2`): either end (`front` / `back`) leaves if `inside + beside` worth `<= 0`
///   or historical support `< 2.0`.
/// - Cycle (`K >= 2`): any relation leaves (lowest worth first), opening cleanly without renumbering.
/// - Sole relation (`K == 1`): leaves if support `< 3.0`, emptying `Function` and retiring the interneuron.

use crate::dictionary::Function;
use crate::storage::{Neuron, Thalamus, UpdatePassEffects};
use crate::types::*;

impl Thalamus {
    /// Run Thread `Leave` across all `candidates` in one batch, returning mutated and retired neuron IDs.
    pub(crate) fn run_leave_pass(&mut self, candidates: &[NeuronId]) -> UpdatePassEffects {

        // Evaluate and apply `Leave` across every candidate interneuron in deterministic order.
        let mut effects = UpdatePassEffects::default();
        for &interneuron_id in candidates {
            self.try_leave_interneuron(interneuron_id, &mut effects);
        }
        effects
    }

    /// Evaluate and apply `Leave` on a single interneuron, mutating `function` and syncing indexes only on change.
    fn try_leave_interneuron(&mut self, interneuron_id: NeuronId, effects: &mut UpdatePassEffects) {

        // Plan read-only first so unchanged interneurons avoid cloning `old_refs` or `function`.
        let Some(new_def) = self.plan_leave_interneuron(interneuron_id) else { return; };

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

    /// Plan `Leave` for `interneuron_id` read-only (zero clones when unchanged):
    /// - Returns `None` if `interneuron_id`'s function is unchanged.
    /// - Returns `Some(Some(new_def))` if one or more relations left with a surviving function.
    /// - Returns `Some(None)` if its function emptied and should be queued for decommissioning.
    fn plan_leave_interneuron(&self, interneuron_id: NeuronId) -> Option<Option<Function>> {

        // Require a living interneuron holding a non-empty function.
        if !self.registry.is_alive(interneuron_id) { return None; }
        let neuron = self.neuron(interneuron_id)?;
        let definition = neuron.function.as_ref()?;
        if definition.is_empty() { return None; }

        // Sole relation (`k == 1`): leaves when historical support falls below `3.0`.
        if definition.relations.len() == 1 {
            let keeps_sole = self.has_relation_support(&definition.relations[0], Some(interneuron_id), 3.0);
            return (!keeps_sole).then_some(None);
        }

        // Multi-relation (`k >= 2`): check borrowed `definition` first and clone only if a relation drops.
        let drop_index = self.find_worst_leaving_relation(interneuron_id, neuron, definition)?;
        Some(self.finish_leave_plan(interneuron_id, neuron, definition.clone(), drop_index))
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
            let relation_no = Self::leave_relation_index(definition.is_cycle, step, k);
            let Some((worth, support)) = self.evaluate_leave_relation(interneuron_id, neuron, definition, relation_no) else {
                continue;
            };
            if Self::is_worse_leave_candidate(worst, relation_no, worth, support) {
                worst = Some((relation_no, worth, support));
            }
        }
        worst.map(|(drop_index, _, _)| drop_index)
    }

    /// Map loop iteration `step` to the checked relation index (all `k` on cycles, front/back on threads).
    #[inline]
    fn leave_relation_index(is_cycle: bool, step: usize, k: usize) -> usize {
        if is_cycle { return step; }
        if step == 0 { 0 } else { k - 1 }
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

    /// Evaluate whether `definition.relations[relation_no]` qualifies to leave (`worth <= 0` or `support < 2`),
    /// returning `Some((worth, support))` when it should be considered for removal.
    fn evaluate_leave_relation(
        &self,
        interneuron_id: NeuronId,
        neuron: &Neuron,
        definition: &Function,
        relation_no: usize,
    ) -> Option<(f32, f32)> {

        // Gather the relation, its end phases, and its adjacent relation IDs without heap allocations.
        let k = definition.relations.len();
        let relation = &definition.relations[relation_no];
        let (phase_a, phase_b) = definition.relation_phases(relation_no);
        let (neighbor_buffer, neighbor_len) = Self::adjacent_relation_ids(definition, relation_no, k);

        // Compute `inside + beside` worth over recorded Calls (interneurons with zero Calls never fail worth).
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

    /// Collect the 1 or 2 relation IDs adjacent to `relation_no` in `definition` without heap allocation.
    fn adjacent_relation_ids(definition: &Function, relation_no: usize, k: usize) -> ([RelationId; 2], usize) {

        // Cycles have two adjacent relations; open-thread ends each have one interior neighbor.
        if definition.is_cycle {
            let prev_id = definition.relations[(relation_no + k - 1) % k].relation_id;
            let next_id = definition.relations[(relation_no + 1) % k].relation_id;
            return ([prev_id, next_id], 2);
        }
        let neighbor_index = if relation_no == 0 { 1 } else { k - 2 };
        ([definition.relations[neighbor_index].relation_id, 0], 1)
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
