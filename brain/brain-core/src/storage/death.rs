/// Decommissioning & parent scrubbing executed inside `Thalamus` in wave-batched parallel ops
/// with zero direct neuron access and zero `dispatch_living` broadcasts (appends `HistoryMutation::Forget`).

use rustc_hash::FxHashSet;

use super::thalamus::Thalamus;
use crate::dictionary::Function;
use crate::storage::{DecommissionOutcome, HistoryMutation, IndexDelta};
use crate::types::*;

impl Thalamus {
    /// Decommission every queued interneuron in `pending` that has no remaining `Function` and no
    /// standing activation in `board_active_neuron_ids`, scrubbing `used_by` parents in parallel waves
    /// and appending `HistoryMutation::Forget` to `self.history_ledger` for lazy history cleanup.
    pub fn decommission_neurons(
        &mut self,
        pending: Vec<NeuronId>,
        board_active_neuron_ids: &FxHashSet<NeuronId>,
    ) -> DecommissionOutcome {

        // Partition `pending` using only `Registry` and `board_active_neuron_ids` (0 ops).
        let mut outcome = DecommissionOutcome::default();
        let mut seen_pending: FxHashSet<NeuronId> = FxHashSet::default();
        let mut ready = self.partition_pending_decommissions(pending, board_active_neuron_ids, &mut seen_pending, &mut outcome.deferred);
        let mut newly_dead: FxHashSet<NeuronId> = FxHashSet::default();
        let mut newly_dead_list: Vec<NeuronId> = Vec::new();
        let mut raw_index_deltas: Vec<(NeuronId, IndexDelta)> = Vec::new();

        // Run targeted retire + parent-scrub waves until no further parents cascade to empty.
        while !ready.is_empty() {
            let parents = self.retire_decommission_wave(&ready, &mut newly_dead, &mut newly_dead_list, &mut outcome);
            if parents.is_empty() { break; }
            ready = self.scrub_decommission_parents(
                parents,
                &newly_dead,
                board_active_neuron_ids,
                &mut seen_pending,
                &mut raw_index_deltas,
                &mut outcome,
            );
        }

        // Return grouped index deltas for the fused end-of-frame op and append `Forget` to the lazy ledger.
        outcome.index_deltas = self.group_index_deltas(raw_index_deltas);
        if !newly_dead.is_empty() {
            self.push_history_mutation(HistoryMutation::Forget { dead_ids: newly_dead, dead_list: newly_dead_list });
        }
        outcome
    }

    /// Split `pending` into `ready` (can retire immediately) and `deferred` (still standing on `Board`).
    fn partition_pending_decommissions(
        &self,
        pending: Vec<NeuronId>,
        board_active_neuron_ids: &FxHashSet<NeuronId>,
        seen_pending: &mut FxHashSet<NeuronId>,
        deferred: &mut Vec<NeuronId>,
    ) -> Vec<NeuronId> {

        // Filter out already-dead or non-empty interneurons and defer those still active on `Board`.
        let mut ready = Vec::new();
        for interneuron_id in pending {
            if !seen_pending.insert(interneuron_id) { continue; }
            if !self.registry.is_alive(interneuron_id) || self.registry.has_function(interneuron_id) { continue; }
            if board_active_neuron_ids.contains(&interneuron_id) {
                deferred.push(interneuron_id);
                continue;
            }
            ready.push(interneuron_id);
        }
        ready
    }

    /// Op 1 of a decommission wave: retire every neuron in `ready` in parallel, mark them dead in
    /// `Registry`, and return the deduplicated sorted list of living `used_by` parents to scrub.
    fn retire_decommission_wave(
        &mut self,
        ready: &[NeuronId],
        newly_dead: &mut FxHashSet<NeuronId>,
        newly_dead_list: &mut Vec<NeuronId>,
        outcome: &mut DecommissionOutcome,
    ) -> Vec<NeuronId> {

        // Clear all ready neurons in parallel and collect their `used_by` parents.
        let tasks: Vec<(NeuronId, ())> = ready.iter().copied().map(|id| (id, ())).collect();
        let parent_lists = self.dispatch(tasks, |neuron, _| neuron.retire());
        for &interneuron_id in ready {
            self.registry.mark_dead(interneuron_id);
            newly_dead.insert(interneuron_id);
            newly_dead_list.push(interneuron_id);
            outcome.decommissioned += 1;
        }
        self.collect_living_parent_ids(parent_lists)
    }

    /// Deduplicate and sort all living parent IDs returned by retired neurons in a wave.
    fn collect_living_parent_ids(&self, parent_lists: Vec<Vec<NeuronId>>) -> Vec<NeuronId> {

        // Keep only currently living parent IDs in deterministic ascending order.
        let mut parents: Vec<NeuronId> = parent_lists
            .into_iter()
            .flatten()
            .filter(|&parent_id| self.registry.is_alive(parent_id))
            .collect();
        parents.sort_unstable();
        parents.dedup();
        parents
    }

    /// Op 2 of a decommission wave: scrub `newly_dead` from every `parent` in parallel, collect index
    /// deltas, and return any newly emptied parents ready to retire in the next wave.
    fn scrub_decommission_parents(
        &mut self,
        parents: Vec<NeuronId>,
        newly_dead: &FxHashSet<NeuronId>,
        board_active_neuron_ids: &FxHashSet<NeuronId>,
        seen_pending: &mut FxHashSet<NeuronId>,
        raw_index_deltas: &mut Vec<(NeuronId, IndexDelta)>,
        outcome: &mut DecommissionOutcome,
    ) -> Vec<NeuronId> {

        // Dispatch parallel scrubbing across all unique living parents in this wave.
        let tasks: Vec<(NeuronId, ())> = parents.into_iter().map(|id| (id, ())).collect();
        let results = self.dispatch(tasks, |neuron, _| {
            let (changed, became_empty, old_refs, surviving) = neuron.scrub_dead_neurons(newly_dead);
            (neuron.id, changed, became_empty, old_refs, surviving)
        });
        self.collect_scrubbed_parent_effects(
            results,
            board_active_neuron_ids,
            seen_pending,
            raw_index_deltas,
            outcome,
        )
    }

    /// Record index deltas and cascaded retirements from parallel parent-scrub results.
    fn collect_scrubbed_parent_effects(
        &mut self,
        results: Vec<(NeuronId, bool, bool, Vec<NeuronId>, Option<Function>)>,
        board_active_neuron_ids: &FxHashSet<NeuronId>,
        seen_pending: &mut FxHashSet<NeuronId>,
        raw_index_deltas: &mut Vec<(NeuronId, IndexDelta)>,
        outcome: &mut DecommissionOutcome,
    ) -> Vec<NeuronId> {

        // Emit index deltas for every changed parent and route emptied parents to the next wave or `deferred`.
        let mut next_ready = Vec::new();
        for (parent_id, changed, became_empty, old_refs, surviving) in results {
            if !changed { continue; }
            Self::append_function_index_deltas(parent_id, &old_refs, surviving.as_ref(), raw_index_deltas);
            if !became_empty { continue; }
            self.registry.set_has_function(parent_id, false);
            outcome.cascaded_retired += 1;
            if !seen_pending.insert(parent_id) { continue; }
            if board_active_neuron_ids.contains(&parent_id) {
                outcome.deferred.push(parent_id);
            }
            else {
                next_ready.push(parent_id);
            }
        }
        next_ready
    }
}
