/// Learning coordinator on `Brain`: `learn_frame`, `update_functions`, `create_functions`, and
/// `Brain`-side helpers driving the `Thalamus` learning passes (`leave`, `cut_split`, `inline_merge`,
/// `join`, and `create`).

use rustc_hash::{FxHashMap, FxHashSet};

use super::types::Group;
use crate::board::Edge;
use crate::brain::Brain;
use crate::dictionary::Relation;
use crate::recognition::{FrameActivity, ObservationBatch};
use crate::storage::{InlineMergeEvent, UpdatePassEffects};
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
    fn update_functions(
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
        if edge_ids.is_empty() { return; }
        self.recognize_edges(&edge_ids, Some(interneuron_id), ObservationBatch::default());
    }

    /// Create new single-relation interneurons in waves from remaining strong uncovered edges.
    ///
    /// Each wave creates peer functions one at a time on edges from earlier waves (blocking new
    /// Calls created in the same wave from being wrapped until the next wave), then repeats for
    /// higher-level functions whose newly lifted edges now reach uncovered support `>= 3`.
    fn create_functions(&mut self) -> usize {

        // Run creation waves until a wave adds no new functions or `MAX_WAVES` is reached.
        let mut waves_run = 0usize;
        for _wave in 0..MAX_WAVES {
            if !self.run_create_wave() { break; }
            waves_run += 1;
        }
        waves_run
    }

    /// Run a single creation wave: collect qualifying standing edge groups once via `Thalamus`, then
    /// repeatedly ask `Thalamus` for the strongest survivor, create the 1-relation interneuron, cover
    /// it on `Board`, and prune newly covered edges. Returns `true` if at least one function was added.
    fn run_create_wave(&mut self) -> bool {

        // Bail out immediately if the neuron budget is already full.
        if self.alive >= self.max_neurons { return false; }

        // Collect qualifying standing edge groups in one batch bound check and track Calls created in this wave.
        let mut groups = self.collect_wave_candidate_groups();
        let mut created_in_wave: FxHashSet<ActivationId> = FxHashSet::default();

        // Repeatedly pick and instantiate the strongest surviving peer until none remain.
        while !groups.is_empty() && self.alive < self.max_neurons {

            // Ask `Thalamus` for the single strongest surviving group and prune permanently disqualified peers.
            let Some(relation_template) = self.thalamus.pick_create_winner(&mut groups) else { break; };

            // Create the new 1-relation interneuron inside `Thalamus` and immediately cover its board edges.
            let new_interneuron_id = self.thalamus.create_single_relation_function(relation_template.clone(), self.h);
            self.alive += 1;
            let elected = self.recognize_new_interneuron(new_interneuron_id, &relation_template);
            debug_assert!(!elected.is_empty(), "newly created interneuron must cover its standing edge");

            // Record the new function, mark its Calls so they aren't wrapped until the next wave, and refresh survivors.
            self.last_stats.added += 1;
            created_in_wave.extend(elected);
            self.remove_covered_edges(&mut groups, &created_in_wave);
        }
        !created_in_wave.is_empty()
    }

    /// Collect all uncovered standing board edges and batch-filter their `edge_index` upper bounds
    /// (`>= 3`) through `Thalamus`, grouping qualifying edges by exact structural `Relation`.
    fn collect_wave_candidate_groups(&self) -> Vec<Group> {

        // Gather all uncovered standing board edges and batch-check their O(1) upper bounds without cloning offsets.
        let candidates = self.collect_uncovered_standing_edges();
        if candidates.is_empty() { return Vec::new(); }
        let qualifies = self.thalamus.filter_create_edge_bounds(&candidates);

        // Group only edges that passed the `>= 3` upper bound into structural `Relation` groups.
        let mut groups: FxHashMap<Relation, (Vec<EdgeId>, bool)> = FxHashMap::default();
        for (index, edge) in candidates.into_iter().enumerate() {
            if !qualifies[index] { continue; }
            let relation = Self::build_relation_from_edge(edge);
            let same_channel = self.has_same_channel(edge.top_a().neuron_id, edge.top_b().neuron_id);
            groups
                .entry(relation)
                .and_modify(|(edge_ids, _)| edge_ids.push(edge.id))
                .or_insert_with(|| (vec![edge.id], same_channel));
        }

        // Convert the deduplicated map into `Group` records without cloning `Relation`.
        groups
            .into_iter()
            .map(|(relation, (edge_ids, same_channel))| Group { relation, edge_ids, same_channel })
            .collect()
    }

    /// Collect every standing board edge whose top activations are both alive and uncovered.
    fn collect_uncovered_standing_edges(&self) -> Vec<&Edge> {

        // Scan active board edges once and keep only uncovered pairs.
        let mut edges = Vec::new();
        for edge in self.board.edges.values() {
            let top_a = edge.top_a();
            let top_b = edge.top_b();
            let (Some(activation_a), Some(activation_b)) = (
                self.board.activation(top_a.activation_id),
                self.board.activation(top_b.activation_id),
            ) else {
                continue;
            };
            if activation_a.covered_by.is_some() || activation_b.covered_by.is_some() { continue; }
            edges.push(edge);
        }
        edges
    }

    /// Whether both top neurons of an edge belong to the same declared channel.
    fn has_same_channel(&self, neuron_a_id: NeuronId, neuron_b_id: NeuronId) -> bool {

        // Compare the declared channels of both top neurons from `Registry`.
        match (
            self.thalamus.registry.get(neuron_a_id).and_then(|facts| facts.channel),
            self.thalamus.registry.get(neuron_b_id).and_then(|facts| facts.channel),
        ) {
            (Some(channel_a), Some(channel_b)) => channel_a == channel_b,
            _ => false,
        }
    }

    /// Build a zero-ID structural `Relation` directly from an active board `Edge` without cloning.
    fn build_relation_from_edge(edge: &Edge) -> Relation {

        // Convert each activation stack into its corresponding `NeuronStack`.
        Relation {
            relation_id: 0,
            offset: edge.offset.clone(),
            end_a: edge.a_stack.to_neuron_stack(),
            end_b: edge.b_stack.to_neuron_stack(),
        }
    }

    /// Immediately fit and cover a newly created interneuron across its matching active board edges.
    fn recognize_new_interneuron(&mut self, interneuron_id: NeuronId, relation: &Relation) -> Vec<ActivationId> {

        // Match and apply the new interneuron over all matching active edges on the board.
        let matching_edge_ids = self.matching_board_edge_ids(relation);
        self.recognize_edges(&matching_edge_ids, Some(interneuron_id), ObservationBatch::default()).0
    }

    /// Collect active board edge IDs whose top neurons and offset match `relation` in either orientation.
    fn matching_board_edge_ids(&self, relation: &Relation) -> Vec<EdgeId> {

        // Precompute the hard top-neuron and offset match criteria in both orientations.
        let neuron_a_id = relation.top_a().neuron_id;
        let neuron_b_id = relation.top_b().neuron_id;
        let negated_offset = relation.offset.negated();
        let mut edge_ids = Vec::new();

        // Keep only standing edges that can pass `match_oriented` in forward or reversed orientation.
        for edge in self.board.edges.values() {
            let top_a_id = edge.top_a().neuron_id;
            let top_b_id = edge.top_b().neuron_id;
            let matches_forward =
                top_a_id == neuron_a_id && top_b_id == neuron_b_id && edge.offset == relation.offset;
            let matches_reverse =
                top_a_id == neuron_b_id && top_b_id == neuron_a_id && edge.offset == negated_offset;
            if matches_forward || matches_reverse {
                edge_ids.push(edge.id);
            }
        }
        edge_ids
    }

    /// Prune covered or newly created edges from surviving wave groups and drop any empty groups.
    fn remove_covered_edges(&self, groups: &mut Vec<Group>, created_in_wave: &FxHashSet<ActivationId>) {

        // Retain only still-uncovered standing edges on each group, dropping groups with no edges left.
        groups.retain_mut(|group| {
            group
                .edge_ids
                .retain(|&edge_id| self.is_edge_uncovered(edge_id, created_in_wave));
            !group.edge_ids.is_empty()
        });
    }

    /// Whether `edge_id` is still a live uncovered standing edge untouched by `created_in_wave`.
    fn is_edge_uncovered(&self, edge_id: EdgeId, created_in_wave: &FxHashSet<ActivationId>) -> bool {

        // Require the edge and both top activations to still exist on the board.
        let Some(edge) = self.board.edges.get(&edge_id) else { return false; };
        let top_a = edge.top_a();
        let top_b = edge.top_b();
        let (Some(activation_a), Some(activation_b)) = (
            self.board.activation(top_a.activation_id),
            self.board.activation(top_b.activation_id),
        ) else {
            return false;
        };

        // Confirm neither top activation was created in this wave or covered by a new Call.
        !created_in_wave.contains(&activation_a.id)
            && !created_in_wave.contains(&activation_b.id)
            && activation_a.covered_by.is_none()
            && activation_b.covered_by.is_none()
    }
}
