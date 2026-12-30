/// Learning coordinator on `Brain`: `learn_frame`, `update_functions`, `create_functions`, and
/// `Brain`-side helpers driving the consolidated `Thalamus` learning passes.

use rustc_hash::{FxHashMap, FxHashSet};

use super::types::{Group, JoinCandidate};
use crate::board::Edge;
use crate::brain::Brain;
use crate::dictionary::Relation;
use crate::recognition::ObservationBatch;
use crate::storage::{InlineMergeEvent, UpdatePassEffects};
use crate::types::*;

impl Brain {
    /// Learn from what recognition left on the board: flush staged observations alongside the
    /// candidate scan, update touched functions, and create new ones.
    pub(crate) fn learn_frame(&mut self, observations: ObservationBatch) {

        // Flush staged recognition observations and update touched functions (Leave, Cut-Split, Inline-Merge, Join).
        self.update_functions(observations);

        // Create new functions in waves from remaining strong standing edges.
        self.last_stats.levels += self.create_functions();
    }

    /// Flush `observations` and update existing functions via one consolidated 2-hop parallel scan
    /// followed by four ordered commit passes (`Leave`, `Cut-Split`, `Inline-Merge`, `Join`), falling
    /// back to fresh scans on downstream passes only when an earlier pass actually mutates state.
    fn update_functions(&mut self, observations: ObservationBatch) {

        // Skip update completely when recognition staged no observations for this frame.
        if observations.is_empty() { return; }

        // Collect touched neurons and `used_by` candidates before consuming `observations` into `RecognitionOp`s.
        let activity = observations.collect_activity(&self.thalamus.registry);
        let candidates = self
            .thalamus
            .collect_update_candidates(&activity.all_neuron_ids, &activity.recognized_interneuron_ids);
        let ops = observations.into_recognition_ops();

        // Hop 1 (merged Observe + candidate scan) + Hop 2 (combined support), then attach new `ObservationId`s to `Board`.
        let (created_observations, plan) =
            self.thalamus
                .observe_and_scan_update_plan(ops, &candidates, &activity.recognized_interneuron_ids);
        self.attach_created_observations(created_observations);

        // Pass 1 (`Leave`): commit weak relation drops and retire emptied functions from the scan plan.
        let leave_effects = self.thalamus.commit_leave_pass(&plan);
        let leave_mutated = !leave_effects.mutated.is_empty();
        self.apply_update_pass_effects(leave_effects);

        // Pass 2 (`Cut-Split`): reuse the scan plan when `Leave` made no mutations; rescan freshly otherwise.
        let remaining_budget = self.max_neurons.saturating_sub(self.alive);
        let split_effects = if leave_mutated {
            self.thalamus.run_cut_split_pass(&candidates, self.h, remaining_budget)
        }
        else {
            self.thalamus.commit_cut_split_from_plan(&plan, &candidates, self.h, remaining_budget)
        };
        let split_mutated = !split_effects.mutated.is_empty();
        self.apply_update_pass_effects(split_effects);

        // Pass 3 (`Inline-Merge`): reuse the scan plan when Passes 1–2 made no mutations; rescan otherwise.
        let merge_mutated = if leave_mutated || split_mutated {
            self.run_inline_merge_pass(&candidates, 0)
        }
        else {
            self.run_inline_merge_from_plan(&plan.inline_merge_candidates, &candidates)
        };

        // Pass 4 (`Join`): reuse the scan plan when Passes 1–3 made no mutations; rescan otherwise.
        if leave_mutated || split_mutated || merge_mutated {
            self.run_join_pass(&activity.recognized_interneuron_ids);
        }
        else {
            self.run_join_from_plan(plan.join_candidates, &activity.recognized_interneuron_ids);
        }
    }

    /// Attach newly assigned `ObservationId`s returned from `Thalamus` onto their live `Board` activations.
    fn attach_created_observations(&mut self, created_observations: Vec<(ActivationId, ObservationId)>) {

        // Store each newly opened observation ID on its matching board activation.
        for (activation_id, observation_id) in created_observations {
            if let Some(activation) = self.board.activation_mut(activation_id) {
                activation.observation_id = Some(observation_id);
            }
        }
    }

    /// Flush a standalone `ObservationBatch` produced by mid-learning re-recognition (`Inline-Merge`,
    /// `Join`, or `Create`) directly through `Thalamus` and attach new `ObservationId`s onto `Board`.
    fn flush_learning_observations(&mut self, observations: ObservationBatch) {

        // Skip flushing when mid-learning recognition staged no observation writes.
        if observations.is_empty() { return; }
        let created = self.thalamus.apply_recognition_batch(observations.into_recognition_ops());
        self.attach_created_observations(created);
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

    /// Drive `Inline-Merge` starting from Hop 1's precomputed candidates, returning `true` if any merge fired.
    fn run_inline_merge_from_plan(
        &mut self,
        precomputed: &[(usize, NeuronId, NeuronId)],
        candidates: &[NeuronId],
    ) -> bool {

        // Fast path: skip immediately when Hop 1 found no 100%-covered child threads.
        let Some((next_cursor, event)) = self.thalamus.run_inline_merge_step_from_plan(precomputed) else {
            return false;
        };
        self.apply_inline_merge_event(event);
        self.run_inline_merge_pass(candidates, next_cursor);
        true
    }

    /// Drive `Inline-Merge` freshly from `start_cursor`, returning `true` if at least one merge fired.
    fn run_inline_merge_pass(&mut self, candidates: &[NeuronId], mut cursor: usize) -> bool {

        // Advance through `candidates` in coarse steps; returns immediately when no merges fire.
        let mut mutated = false;
        while let Some((next_cursor, event)) = self.thalamus.run_inline_merge_step(candidates, cursor) {
            self.apply_inline_merge_event(event);
            cursor = next_cursor;
            mutated = true;
        }
        mutated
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

    /// Drive Thread `Join` starting from Hop 1's precomputed positive-gain survivors (zero extra hops
    /// when no Join fires; resumes fresh parallel scanning on remaining recognized interneurons after a Join).
    fn run_join_from_plan(
        &mut self,
        precomputed: Vec<(NeuronId, Vec<(JoinCandidate, f32)>)>,
        recognized_interneuron_ids: &FxHashSet<NeuronId>,
    ) {

        // Fast path: skip sorting and scanning when Hop 1 found no positive-gain Join candidates.
        if precomputed.is_empty() { return; }
        let mut join_candidates: Vec<NeuronId> = recognized_interneuron_ids.iter().copied().collect();
        join_candidates.sort_unstable();
        let Some((next_cursor, interneuron_id)) = self.thalamus.run_join_step_from_plan(precomputed, &join_candidates)
        else {
            return;
        };
        self.refresh_interneuron_edge_matches(interneuron_id);
        self.recognize_interneuron(interneuron_id);
        self.run_join_from_cursor(&join_candidates, next_cursor);
    }

    /// Drive Thread `Join` freshly across all `recognized_interneuron_ids` (used when Passes 1–3 mutated).
    fn run_join_pass(&mut self, recognized_interneuron_ids: &FxHashSet<NeuronId>) {

        // Sort recognized interneurons deterministically and scan from cursor 0.
        let mut join_candidates: Vec<NeuronId> = recognized_interneuron_ids.iter().copied().collect();
        join_candidates.sort_unstable();
        self.run_join_from_cursor(&join_candidates, 0);
    }

    /// Advance fresh Thread `Join` steps from `cursor`, refreshing and recognizing every grown function.
    fn run_join_from_cursor(&mut self, join_candidates: &[NeuronId], mut cursor: usize) {

        // Step through `Thalamus::run_join_step` until no further recognized interneuron joins.
        while let Some((next_cursor, interneuron_id)) = self.thalamus.run_join_step(join_candidates, cursor) {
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

        // Collect all active edges touching `interneuron_id`, apply any newly unlocked fits, and flush observations.
        let edge_ids: Vec<EdgeId> = self.board.get_neuron_edges(interneuron_id).iter().map(|edge| edge.id).collect();
        if edge_ids.is_empty() { return; }
        let (_, observations) = self.recognize_edges(&edge_ids, Some(interneuron_id), ObservationBatch::default());
        self.flush_learning_observations(observations);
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

    /// Run a single creation wave: group uncovered standing board edges directly on `Board`, then
    /// repeatedly ask `Thalamus` for the strongest survivor in one parallel support hop, create the
    /// 1-relation interneuron, cover it on `Board`, and prune newly covered edges.
    fn run_create_wave(&mut self) -> bool {

        // Bail out immediately if the neuron budget is already full.
        if self.alive >= self.max_neurons { return false; }

        // Group uncovered standing board edges directly without a separate upper-bound round-trip.
        let mut groups = self.collect_wave_candidate_groups();
        let mut created_in_wave: FxHashSet<ActivationId> = FxHashSet::default();

        // Repeatedly pick and instantiate the strongest surviving peer until none remain.
        while !groups.is_empty() && self.alive < self.max_neurons {

            // Ask `Thalamus` for the single strongest surviving group in one parallel hop.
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

    /// Collect all uncovered standing board edges and group them directly by exact structural `Relation`.
    fn collect_wave_candidate_groups(&self) -> Vec<Group> {

        // Group all uncovered standing edges on `Board`; `pick_create_winner` filters bounds and scores in 1 hop.
        let mut groups: FxHashMap<Relation, (Vec<EdgeId>, bool)> = FxHashMap::default();
        for edge in self.board.edges.values() {
            if !self.is_standing_edge_uncovered(edge) { continue; }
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

    /// Whether both top activations of `edge` exist on `Board` and are currently uncovered.
    fn is_standing_edge_uncovered(&self, edge: &Edge) -> bool {

        // Require both top activations to be alive on `Board` with `covered_by == None`.
        let (Some(activation_a), Some(activation_b)) = (
            self.board.activation(edge.top_a().activation_id),
            self.board.activation(edge.top_b().activation_id),
        ) else {
            return false;
        };
        activation_a.covered_by.is_none() && activation_b.covered_by.is_none()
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

        // Match and apply the new interneuron over all matching active edges on the board, then flush observations.
        let matching_edge_ids = self.matching_board_edge_ids(relation);
        let (elected, observations) =
            self.recognize_edges(&matching_edge_ids, Some(interneuron_id), ObservationBatch::default());
        self.flush_learning_observations(observations);
        elected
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
