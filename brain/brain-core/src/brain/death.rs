/// Decommissioning & Scrubbing:
///
/// An interneuron is queued for decommissioning when its last `Function` leaves (`Leave` or
/// `Inline-Merge`). Once its last activation leaves the board window, `decommission_neurons()`
/// retires every queued interneuron that has no remaining `Function` and no activation standing
/// on the board:
/// 1. Marks the neuron dead in `Registry` and clears its state.
/// 2. Scrubs it from every parent in `used_by`:
///    - Top-level references: removes dead relations via end-pop / loop-open / Cut-Split
///      (keeping the longest surviving contiguous segment if >= 1 relation, or cascading
///      decommissioning onto the parent if empty).
///    - Lower-stack references (`[W, HBar, SubShape] -> [W, SubShape]`): strips the dead
///      `NeuronId` frame from surviving relations so no ghost ID can linger.
/// 3. Batch-forgets all decommissioned IDs across living neurons (`function_index`, `used_by`,
///    `history.rewards`, `history.edges`, `history.absorbed`, `covered_by`, `edge_index`).

use rustc_hash::FxHashSet;

use crate::brain::Brain;
use crate::types::*;

impl Brain {
    /// Queue an interneuron whose definitions have emptied for decommissioning.
    pub(crate) fn queue_decommission(&mut self, interneuron_id: NeuronId) {
        if !self.ledger.contains(&interneuron_id) {
            self.ledger.push(interneuron_id);
        }
    }

    /// Collect the set of `NeuronId`s that currently have at least one standing activation on the board.
    fn collect_board_neuron_ids(&self) -> FxHashSet<NeuronId> {
        self.board.activations.values().map(|activation| activation.neuron_id).collect()
    }

    /// Scrub dead neuron `dead` from `parent_id`'s definition (both top-level and lower-stack frames)
    /// and sync its `function_index`/`used_by` indexes. Returns `true` if `parent_id`'s definition became empty.
    fn scrub_dead_neuron_from_parent(&mut self, parent_id: NeuronId, dead: NeuronId) -> bool {

        // Snapshot `parent_id`'s previous referenced neuron IDs before modifying its definition.
        if !self.thalamus.registry.is_alive(parent_id) {
            return false;
        }
        let old_refs = self.thalamus.definition_references(parent_id);

        // Scrub `dead` from `parent_id`'s definition and update its reverse indexes.
        let Some(parent) = self.thalamus.neuron_mut(parent_id) else {
            return false;
        };
        parent.function = parent.function.take().and_then(|def| def.scrub_dead_neuron(dead));
        let became_empty = parent.function.is_none();
        self.thalamus.sync_interneuron_indexes(parent_id, &old_refs);
        became_empty
    }

    /// Scrub `dead_id` from every parent in `parents` and queue any parent whose definition became empty.
    fn cascade_decommission_to_parents(
        &mut self,
        dead_id: NeuronId,
        parents: Vec<NeuronId>,
        seen_pending: &mut FxHashSet<NeuronId>,
        pending: &mut Vec<NeuronId>,
    ) {

        // Scrub `dead_id` from each parent definition and enqueue any parent that became empty.
        for parent_id in parents {
            if !self.scrub_dead_neuron_from_parent(parent_id, dead_id) {
                continue;
            }
            self.last_stats.retired += 1;
            if seen_pending.insert(parent_id) {
                pending.push(parent_id);
            }
        }
    }

    /// Decommission every interneuron on `self.ledger` that has no remaining `Function` and no
    /// standing activation on the board, cascading parent scrubbing and lower-stack cleanup.
    pub(crate) fn decommission_neurons(&mut self) {

        // Skip immediately when no interneurons are waiting for decommissioning.
        if self.ledger.is_empty() {
            return;
        }

        // Snapshot standing board neuron IDs once so waiting checks are O(1) per ledger entry.
        let active_neuron_ids = self.collect_board_neuron_ids();
        let mut pending: Vec<NeuronId> = std::mem::take(&mut self.ledger);
        let mut newly_dead: FxHashSet<NeuronId> = FxHashSet::default();
        let mut seen_pending: FxHashSet<NeuronId> = pending.iter().copied().collect();

        // Retire every empty interneuron with no standing activation and cascade into `used_by` parents.
        while let Some(interneuron_id) = pending.pop() {
            if !self.thalamus.registry.is_alive(interneuron_id) || self.thalamus.def_of(interneuron_id).is_some() {
                continue;
            }
            if active_neuron_ids.contains(&interneuron_id) {
                self.queue_decommission(interneuron_id);
                continue;
            }
            let parents = self.thalamus.used_by_parents(interneuron_id);
            self.thalamus.registry.mark_dead(interneuron_id);
            self.alive = self.alive.saturating_sub(1);
            if let Some(neuron) = self.thalamus.neuron_mut(interneuron_id) {
                neuron.clear();
            }
            newly_dead.insert(interneuron_id);
            self.cascade_decommission_to_parents(interneuron_id, parents, &mut seen_pending, &mut pending);
        }

        // Batch-forget all newly decommissioned IDs across every living neuron in a single parallel pass.
        if !newly_dead.is_empty() {
            self.thalamus.dispatch_living(|neuron| {
                neuron.forget_neurons(&newly_dead);
            });
        }
    }
}
