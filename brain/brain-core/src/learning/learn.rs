/// Learning coordinators: `learn_frame`, `update_functions`, `create_functions`, and small helpers
/// shared across the four update passes (`leave`, `cut_split`, `inline_merge`, `join`) and `create`.

use rustc_hash::FxHashSet;

use crate::brain::Brain;
use crate::dictionary::Relation;
use crate::recognition::{FrameActivity, ObservationBatch};
use crate::storage::{Neuron, Thalamus, UpdatePassEffects};
use crate::types::*;

impl Brain {
    /// Learn from what recognition left on the board: update touched functions and create new ones.
    pub(crate) fn learn_frame(&mut self, activity: &FrameActivity) {

        // Update touched functions (Leave, Cut-Split, Inline-Merge, Join).
        self.update_functions(&activity.all_neuron_ids, &activity.recognized_interneuron_ids);

        // Create new functions in waves from remaining strong standing edges.
        self.last_stats.levels += self.create_functions();
    }

    /// Update existing functions in four ordered passes through `Thalamus`:
    /// 1. `Leave`: drop weak end/cycle relations or retire sole relations with low support.
    /// 2. `Cut-Split`: split open threads at failing interior relations.
    /// 3. `Inline-Merge`: splice 100%-covered child threads into their sole top-level parent.
    /// 4. `Join`: extend recognized open threads by one relation or close them into cycles.
    pub(super) fn update_functions(
        &mut self,
        frame_activated_neuron_ids: &FxHashSet<NeuronId>,
        recognized_interneuron_ids: &FxHashSet<NeuronId>,
    ) {

        // Collect candidate interneurons (`recognized ∪ used_by(frame_activated)`).
        let candidates = self
            .thalamus
            .collect_update_candidates(frame_activated_neuron_ids, recognized_interneuron_ids);

        // Pass 1 (`Leave`): prune weak relations and retire emptied functions.
        let leave_effects = self.thalamus.run_leave_pass(&candidates);
        self.apply_update_pass_effects(leave_effects);

        // Pass 2 (`Cut-Split`): split open threads at failing interior relations within neuron budget.
        let remaining_budget = self.max_neurons.saturating_sub(self.alive);
        let split_effects = self.thalamus.run_cut_split_pass(&candidates, self.h, remaining_budget);
        self.apply_update_pass_effects(split_effects);

        // Pass 3 (`Inline-Merge`): collapse 100%-covered child threads into their sole parent and splice `Board`.
        self.run_inline_merge_pass(&candidates);

        // Pass 4 (`Join`): extend recognized open threads and immediately recognize any grown function.
        self.run_join_pass(recognized_interneuron_ids);
    }

    /// Create new single-relation interneurons in waves from remaining strong uncovered edges.
    ///
    /// Each wave creates peer functions one at a time on edges from earlier waves (blocking new
    /// Calls created in the same wave from being wrapped until the next wave), then repeats for
    /// higher-level functions whose newly lifted edges now reach uncovered support `>= 3`.
    pub(super) fn create_functions(&mut self) -> usize {

        // Run creation waves until a wave adds no new functions or `MAX_WAVES` is reached.
        let mut waves_run = 0usize;
        for _wave in 0..MAX_WAVES {
            if !self.run_create_wave() { break; }
            waves_run += 1;
        }
        waves_run
    }

    /// Apply neuron count, board match refresh, and decommission ledger updates from a `Thalamus` pass.
    pub(super) fn apply_update_pass_effects(&mut self, effects: UpdatePassEffects) {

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

    /// Run recognition (find, fit, apply) for a single interneuron against the edges currently
    /// touching its activations on the board, repeating until no further Call extensions occur.
    ///
    /// Called immediately after `Join` or `Inline-Merge` expands `interneuron_id`'s function so
    /// existing Calls cover the newly joined neighbor (or close into the next lap of a cycle) on
    /// the current frame — preventing `create_functions` from building duplicate functions on that
    /// edge and letting rewards and inference see the updated Call right away.
    pub(super) fn recognize_interneuron(&mut self, interneuron_id: NeuronId) {

        // Collect all active edges touching `interneuron_id` and apply any newly unlocked fits.
        let edge_ids: Vec<EdgeId> = self.board.get_neuron_edges(interneuron_id).iter().map(|edge| edge.id).collect();
        if edge_ids.is_empty() { return; }
        self.recognize_edges(&edge_ids, Some(interneuron_id), ObservationBatch::default());
    }
}

impl Thalamus {
    /// Collect the sorted candidate set for `Leave`, `Cut-Split`, and `Inline-Merge`:
    /// `recognized_interneuron_ids` union `used_by` of `frame_activated_neuron_ids`.
    pub(crate) fn collect_update_candidates(
        &self,
        frame_activated_neuron_ids: &FxHashSet<NeuronId>,
        recognized_interneuron_ids: &FxHashSet<NeuronId>,
    ) -> Vec<NeuronId> {

        // Union recognized interneurons with parents referencing neurons active this frame.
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
        let Some(neuron) = neuron else { return; };
        for &(parent, _) in &neuron.used_by {
            check_set.insert(parent);
        }
    }

    /// Uniqueness check using `function_index` (true iff any living function holds a matching relation).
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
