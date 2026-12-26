/// Decommissioning & parent scrubbing executed inside `Thalamus` in one coarse batch pass.

use rustc_hash::FxHashSet;

use super::thalamus::Thalamus;
use crate::storage::DecommissionOutcome;
use crate::types::*;

impl Thalamus {
    /// Decommission every queued interneuron in `pending` that has no remaining `Function` and no
    /// standing activation in `board_active_neuron_ids`, cascading parent scrubbing and lower-stack cleanup.
    pub fn decommission_neurons(
        &mut self,
        mut pending: Vec<NeuronId>,
        board_active_neuron_ids: &FxHashSet<NeuronId>,
    ) -> DecommissionOutcome {

        // Retire every empty interneuron with no standing board activation and cascade into `used_by` parents.
        let mut outcome = DecommissionOutcome::default();
        let mut newly_dead: FxHashSet<NeuronId> = FxHashSet::default();
        let mut seen_pending: FxHashSet<NeuronId> = pending.iter().copied().collect();
        while let Some(interneuron_id) = pending.pop() {
            if !self.registry.is_alive(interneuron_id) || self.def_of(interneuron_id).is_some() {
                continue;
            }
            if board_active_neuron_ids.contains(&interneuron_id) {
                Self::push_unique(&mut outcome.deferred, interneuron_id);
                continue;
            }
            let parents = self.used_by_parents(interneuron_id);
            self.retire_neuron(interneuron_id);
            newly_dead.insert(interneuron_id);
            outcome.decommissioned += 1;
            self.cascade_decommission_to_parents(
                interneuron_id,
                parents,
                &mut seen_pending,
                &mut pending,
                &mut outcome.cascaded_retired,
            );
        }

        // Batch-forget all newly decommissioned IDs across every living neuron in a single parallel pass.
        if !newly_dead.is_empty() {
            self.dispatch_living(|neuron| {
                neuron.forget_neurons(&newly_dead);
            });
        }
        outcome
    }

    /// Push `neuron_id` onto `list` if it is not already present.
    #[inline]
    fn push_unique(list: &mut Vec<NeuronId>, neuron_id: NeuronId) {
        if !list.contains(&neuron_id) {
            list.push(neuron_id);
        }
    }

    /// Mark `interneuron_id` dead in `Registry` and clear all durable state on its `Neuron`.
    fn retire_neuron(&mut self, interneuron_id: NeuronId) {
        self.registry.mark_dead(interneuron_id);
        if let Some(neuron) = self.neuron_mut(interneuron_id) {
            neuron.clear();
        }
    }

    /// Scrub `dead_id` from every parent in `parents` and queue any parent whose function became empty.
    fn cascade_decommission_to_parents(
        &mut self,
        dead_id: NeuronId,
        parents: Vec<NeuronId>,
        seen_pending: &mut FxHashSet<NeuronId>,
        pending: &mut Vec<NeuronId>,
        cascaded_retired: &mut usize,
    ) {

        // Scrub `dead_id` from each parent function and enqueue any parent that became empty.
        for parent_id in parents {
            if !self.scrub_dead_neuron_from_parent(parent_id, dead_id) {
                continue;
            }
            *cascaded_retired += 1;
            if seen_pending.insert(parent_id) {
                pending.push(parent_id);
            }
        }
    }

    /// Scrub dead neuron `dead` from `parent_id`'s function (both top-level and lower-stack frames)
    /// and sync its `function_index`/`used_by` indexes. Returns `true` if `parent_id`'s function became empty.
    fn scrub_dead_neuron_from_parent(&mut self, parent_id: NeuronId, dead: NeuronId) -> bool {

        // Snapshot `parent_id`'s previous referenced neuron IDs before modifying its function.
        if !self.registry.is_alive(parent_id) {
            return false;
        }
        let old_refs = self.definition_references(parent_id);

        // Scrub `dead` from `parent_id`'s function and update its reverse indexes.
        let Some(parent) = self.neuron_mut(parent_id) else {
            return false;
        };
        parent.function = parent.function.take().and_then(|function| function.scrub_dead_neuron(dead));
        let became_empty = parent.function.is_none();
        self.sync_interneuron_indexes(parent_id, &old_refs);
        became_empty
    }
}
