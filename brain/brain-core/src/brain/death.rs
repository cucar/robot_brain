/// Decommissioning coordinator on `Brain`: hands pending retired interneurons and active board
/// neuron IDs to `Thalamus::decommission_neurons` in one coarse batch pass.

use rustc_hash::FxHashSet;

use crate::brain::Brain;
use crate::storage::IndexDelta;
use crate::types::*;

impl Brain {
    /// Queue an interneuron whose function has emptied for decommissioning.
    pub(crate) fn queue_decommission(&mut self, interneuron_id: NeuronId) {
        if !self.ledger.contains(&interneuron_id) {
            self.ledger.push(interneuron_id);
        }
    }

    /// Collect the set of `NeuronId`s that currently have at least one standing activation on the board.
    fn collect_board_neuron_ids(&self) -> FxHashSet<NeuronId> {
        self.board.activations.values().map(|activation| activation.neuron_id).collect()
    }

    /// Decommission every interneuron on `self.ledger` that has no remaining `Function` and no
    /// standing activation on the board via one coarse `Thalamus` batch call, returning grouped
    /// `IndexDelta`s for surviving scrubbed parents to apply inside the fused end-of-frame op.
    pub(crate) fn decommission_neurons(&mut self) -> Vec<(NeuronId, Vec<IndexDelta>)> {

        // Skip immediately when no interneurons are waiting for decommissioning.
        if self.ledger.is_empty() { return Vec::new(); }

        // Hand the pending ledger and standing board neuron IDs to `Thalamus` in one batch call.
        let active_neuron_ids = self.collect_board_neuron_ids();
        let pending = std::mem::take(&mut self.ledger);
        let outcome = self.thalamus.decommission_neurons(pending, &active_neuron_ids);

        // Apply deferred ledger entries and living/retired counters, returning parent index deltas for end-of-frame.
        self.ledger = outcome.deferred;
        self.alive = self.alive.saturating_sub(outcome.decommissioned);
        self.last_stats.retired += outcome.cascaded_retired;
        outcome.index_deltas
    }
}
