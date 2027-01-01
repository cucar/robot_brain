/// Learning coordinator on `Brain`:
/// - Step 2 (`remember_frame`): flushes `RecognitionOutput.observations` and collects `Vec<FunctionReview>`.
/// - Step 3 (`update_functions`): gathers cross-neuron evidence, applies at most one non-overlapping
///   `FunctionEdit` per affected interneuron, and syncs `Board`.
/// - Step 4 (`create_functions`): mints new 1-relation interneurons in clean standalone waves from
///   remaining uncovered strong `Board` edges (1 batched flush op per wave for all disjoint winners).

use rustc_hash::{FxHashMap, FxHashSet};

use super::types::{CandidatePattern, FunctionReview};
use crate::board::Edge;
use crate::brain::Brain;
use crate::dictionary::Relation;
use crate::recognition::{ObservationBatch, RecognitionOutput};
use crate::storage::{FunctionEditEffects, FunctionIndexUpdate, InlineMergeEvent};
use crate::types::*;

impl Brain {
    /// Step 2 (Remember): flush staged `RecognitionOutput.observations` into neurons, derive the
    /// reviewed interneuron set from `observations` + `used_by`, attach new `ObservationId`s onto
    /// `Board`, and return `Vec<FunctionReview>` for Step 3 (`Update`).
    pub(crate) fn remember_frame(&mut self, recognition: RecognitionOutput) -> Vec<FunctionReview> {

        // Skip remembering completely when recognition staged no observations for this frame.
        if recognition.observations.is_empty() { return Vec::new(); }

        // Derive the reviewed interneuron set (`recognized ∪ used_by(active)`) directly from `RecognitionOutput`.
        let activity = recognition.observations.collect_activity(&self.thalamus.registry);
        let (known_review_ids, missing_used_by) = Self::collect_functions_to_review(
            &activity.all_neuron_ids,
            &activity.recognized_interneuron_ids,
            &recognition.used_by,
        );
        let ops = recognition.observations.into_recognition_ops();

        // Execute Remember in 1 parallel op and store newly created `ObservationId`s back on `Board`.
        let (created_observations, reviews) = self.thalamus.remember_and_review(
            ops,
            &known_review_ids,
            &activity.recognized_interneuron_ids,
            &missing_used_by,
        );
        self.attach_created_observations(created_observations);
        reviews
    }

    /// Build sorted reviewed interneuron IDs from piggybacked Hop-1 `used_by` and collect any active
    /// neurons whose `used_by` was not visited during recognition (recovered inside Remember Op 1).
    fn collect_functions_to_review(
        all_neuron_ids: &FxHashSet<NeuronId>,
        recognized_interneuron_ids: &FxHashSet<NeuronId>,
        recognition_used_by: &FxHashMap<NeuronId, Vec<NeuronId>>,
    ) -> (Vec<NeuronId>, FxHashSet<NeuronId>) {

        // Union recognized interneurons with piggybacked `used_by` parents and record any unvisited active IDs.
        let mut review_set: FxHashSet<NeuronId> = recognized_interneuron_ids.clone();
        let mut missing_used_by: FxHashSet<NeuronId> = FxHashSet::default();
        for &neuron_id in all_neuron_ids {
            if let Some(parents) = recognition_used_by.get(&neuron_id) {
                review_set.extend(parents.iter().copied());
            }
            else {
                missing_used_by.insert(neuron_id);
            }
        }
        let mut review_ids: Vec<NeuronId> = review_set.into_iter().collect();
        review_ids.sort_unstable();
        (review_ids, missing_used_by)
    }

    /// Step 3 (Update): gather cross-neuron evidence for `reviews`, apply at most one non-overlapping
    /// `FunctionEdit` per affected interneuron (`Leave` > `Cut-Split` > `Inline-Merge` > `Join`),
    /// and sync `Board` with the resulting `FunctionMatches`, splices, retirements, and extensions.
    pub(crate) fn update_functions(&mut self, reviews: Vec<FunctionReview>) {

        // Skip immediately when Remember produced no interneuron reviews.
        if reviews.is_empty() { return; }

        // Gather evidence and commit all chosen edits across columns in `Thalamus`.
        let remaining_budget = self.max_neurons.saturating_sub(self.alive);
        let effects = self
            .thalamus
            .update_functions_from_reviews(reviews, self.h, remaining_budget, &self.board);

        // Sync `Board`, living counters, retired queue, inline splices, and grown-Call extensions.
        self.apply_function_edit_effects(effects);
    }

    /// Apply `FunctionEditEffects` returned by Step 3 (`Update`) onto `Brain` and `Board`.
    fn apply_function_edit_effects(&mut self, effects: FunctionEditEffects) {

        // Account for split-off allocations, apply refreshed `FunctionMatches`, and queue emptied interneurons.
        self.alive += effects.added;
        self.last_stats.added += effects.added;
        self.apply_function_matches(effects.function_matches);
        self.queue_retired_interneurons(&effects.retired);

        // Apply any `Inline-Merge` board splices and extend live Calls of grown (`Inline-Merge` / `Join`) functions.
        self.apply_inline_merge_events(effects.inline_merges);
        self.extend_grown_interneurons(effects.extended_interneurons);
    }

    /// Apply every `InlineMergeEvent` onto `Board`, splicing live Calls and rewriting affected edges.
    fn apply_inline_merge_events(&mut self, events: Vec<InlineMergeEvent>) {

        // Splice live Calls/edges for each completed merge and refresh rewritten edge matches.
        for event in events {
            let affected_edges = self.board.inline_child_calls(
                event.child_id,
                event.parent_id,
                event.parent_child_phase,
                &event.child_to_parent_phase,
                event.tip_phase,
            );
            self.apply_function_matches(event.function_matches);
            self.refresh_edge_matches(&affected_edges);
        }
    }

    /// Extend live Calls on `Board` for every interneuron whose `Function` grew during Step 3 (`Update`).
    fn extend_grown_interneurons(&mut self, interneuron_ids: Vec<NeuronId>) {

        // Collect all edges touching live Calls of each grown interneuron and run `extend_and_flush_interneuron`.
        for interneuron_id in interneuron_ids {
            let edge_ids: Vec<EdgeId> = self.board.get_neuron_edges(interneuron_id).iter().map(|edge| edge.id).collect();
            if !edge_ids.is_empty() {
                self.extend_and_flush_interneuron(interneuron_id, &edge_ids);
            }
        }
    }

    /// Step 4 (Create): mint new 1-relation interneurons in standalone waves from remaining uncovered
    /// strong edges on `Board` (1 batched flush op per wave for all disjoint winners, 0 Recognition hops).
    pub(crate) fn create_functions(&mut self) {

        // Run creation waves starting from all board edges on wave 1, then only edges lifted by the previous wave.
        let mut waves_run = 0usize;
        let mut frontier: Option<Vec<ActivationId>> = None;
        for _wave in 0..MAX_WAVES {
            let created = self.run_create_wave(frontier.as_deref());
            if created.is_empty() { break; }
            waves_run += 1;
            frontier = Some(created);
        }
        self.last_stats.levels += waves_run;
    }

    /// Run a single creation wave: collect uncovered standing patterns once (Wave 1 intersects
    /// `Board` against `Neuron.create_candidate_keys`; Wave 2+ inspects only `frontier` edges),
    /// then batch disjoint winners per sub-round.
    fn run_create_wave(&mut self, frontier: Option<&[ActivationId]>) -> Vec<ActivationId> {

        // Collect only mathematically qualifying standing patterns for this wave's scope.
        if self.alive >= self.max_neurons { return Vec::new(); }
        let mut patterns = self.collect_candidate_patterns(frontier);
        if patterns.is_empty() { return Vec::new(); }
        let mut created_in_wave: FxHashSet<ActivationId> = FxHashSet::default();

        // Batch all disjoint winners each sub-round; only rare overlapping survivors repeat inside the wave.
        while !patterns.is_empty() && self.alive < self.max_neurons {
            let evidence = self.thalamus.measure_create_patterns(&patterns);
            let remaining_budget = self.max_neurons.saturating_sub(self.alive);
            let winners = self
                .thalamus
                .select_disjoint_create_winners(&mut patterns, &evidence, remaining_budget);
            if winners.is_empty() { break; }
            self.instantiate_and_flush_create_wave(winners, &mut patterns, &mut created_in_wave);
        }
        created_in_wave.into_iter().collect()
    }

    /// Instantiate all disjoint `winners` locally on `Board` (0 ops), prune covered edges from surviving
    /// `patterns`, and flush the entire sub-round's `FunctionIndexUpdate`s + `ObservationBatch` in 1 op.
    fn instantiate_and_flush_create_wave(
        &mut self,
        winners: Vec<Relation>,
        patterns: &mut Vec<CandidatePattern>,
        created_in_wave: &mut FxHashSet<ActivationId>,
    ) {

        // Accumulate all index updates and Call observations across every disjoint winner in this batch.
        let mut wave_observations = ObservationBatch::default();
        let mut wave_index_updates: Vec<(NeuronId, FunctionIndexUpdate)> = Vec::new();
        for relation_template in winners {
            self.instantiate_one_create_winner(
                relation_template,
                created_in_wave,
                &mut wave_observations,
                &mut wave_index_updates,
            );
        }
        self.remove_covered_edges(patterns, created_in_wave);

        // Flush the entire batch's `FunctionIndexUpdate`s and `ObservationBatch` in 1 single parallel op.
        let created_obs = self
            .thalamus
            .flush_create_wave(wave_index_updates, wave_observations.into_recognition_ops());
        self.attach_created_observations(created_obs);
    }

    /// Construct, match, insert, and elect one disjoint `Create` winner locally on `Board` (0 ops),
    /// clearing stale old matches on its lifted edges (no existing function can name a brand-new neuron).
    fn instantiate_one_create_winner(
        &mut self,
        relation_template: Relation,
        created_in_wave: &mut FxHashSet<ActivationId>,
        wave_observations: &mut ObservationBatch,
        wave_index_updates: &mut Vec<(NeuronId, FunctionIndexUpdate)>,
    ) {

        // Match candidate board edges locally on the brand-new neuron before inserting into `Region` (0 ops).
        let matching_edge_ids = self.matching_board_edge_ids(&relation_template);
        let (new_id, board_matches, raw_updates) = {
            let matching_edges: Vec<&Edge> =
                matching_edge_ids.iter().filter_map(|&edge_id| self.board.edge(edge_id)).collect();
            self.thalamus
                .create_and_match_single_relation_function(relation_template, self.h, &matching_edges)
        };
        self.alive += 1;
        self.last_stats.added += 1;
        wave_index_updates.extend(raw_updates);
        self.apply_function_matches(vec![board_matches]);

        // Elect Calls locally on `Board` into `wave_observations` and clear stale matches on lifted edges (0 ops).
        let (elected, lifted_edge_ids) = self.elect_new_interneuron_into_batch(new_id, wave_observations);
        debug_assert!(!elected.is_empty(), "newly created interneuron must cover its standing edge");
        created_in_wave.extend(elected);
        if !lifted_edge_ids.is_empty() {
            self.board.set_edges_matches(&lifted_edge_ids, Vec::new());
        }
    }

    /// Collect uncovered standing board edges (Wave 1 intersects `Board` against `Neuron.create_candidate_keys`;
    /// Wave 2+ inspects only edges touching `frontier` activations newly elected in the previous wave)
    /// grouped by exact structural `Relation`.
    fn collect_candidate_patterns(&mut self, frontier: Option<&[ActivationId]>) -> Vec<CandidatePattern> {

        // Gather only candidate edge IDs that can mathematically reach `support >= 3.0`, then group by `Relation`.
        let mut grouped: FxHashMap<Relation, (Vec<EdgeId>, bool)> = FxHashMap::default();
        if let Some(activation_ids) = frontier {
            let frontier_edges = self.board.get_activations_edges(activation_ids);
            self.group_uncovered_edges(frontier_edges.into_iter(), &mut grouped);
        }
        else {
            let candidate_edge_ids = self.thalamus.find_board_create_candidate_edges(&self.board);
            let candidate_edges = self.board.get_edges_by_ids(&candidate_edge_ids);
            self.group_uncovered_edges(candidate_edges.into_iter(), &mut grouped);
        }
        grouped
            .into_iter()
            .map(|(relation, (edge_ids, same_channel))| CandidatePattern { relation, edge_ids, same_channel })
            .collect()
    }

    /// Group uncovered edges from `edges` into `grouped` by exact structural `(a_stack, b_stack, offset)`.
    fn group_uncovered_edges<'a>(
        &self,
        edges: impl Iterator<Item = &'a Edge>,
        grouped: &mut FxHashMap<Relation, (Vec<EdgeId>, bool)>,
    ) {

        // Build structural `Relation` keys for uncovered standing edges and record their edge IDs and channel match.
        for edge in edges {
            if !self.is_edge_uncovered(edge) { continue; }
            let relation = Self::build_relation_from_edge(edge);
            let same_channel = self.has_same_channel(edge.top_a().neuron_id, edge.top_b().neuron_id);
            grouped
                .entry(relation)
                .and_modify(|(edge_ids, _)| edge_ids.push(edge.id))
                .or_insert_with(|| (vec![edge.id], same_channel));
        }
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

    /// Build a zero-ID structural `Relation` directly from an active board `Edge`.
    fn build_relation_from_edge(edge: &Edge) -> Relation {

        // Convert each activation stack into its corresponding `NeuronStack`.
        Relation {
            relation_id: 0,
            offset: edge.offset.clone(),
            end_a: edge.a_stack.to_neuron_stack(),
            end_b: edge.b_stack.to_neuron_stack(),
        }
    }

    /// Collect active board edge IDs whose top neurons and offset match `relation` in either orientation.
    fn matching_board_edge_ids(&self, relation: &Relation) -> Vec<EdgeId> {

        // Precompute the hard top-neuron and offset match criteria in both orientations.
        let neuron_a_id = relation.top_a().neuron_id;
        let neuron_b_id = relation.top_b().neuron_id;
        let negated_offset = relation.offset.negated();
        let mut edge_ids = Vec::new();

        // Inspect only the shorter `top_neuron_edges` bucket and keep edges matching in either orientation.
        for &edge_id in self.board.candidate_edge_ids_for_pair(neuron_a_id, neuron_b_id) {
            let Some(edge) = self.board.edge(edge_id) else { continue; };
            let top_a_id = edge.top_a().neuron_id;
            let top_b_id = edge.top_b().neuron_id;
            let matches_forward =
                top_a_id == neuron_a_id && top_b_id == neuron_b_id && edge.offset == relation.offset;
            let matches_reverse =
                top_a_id == neuron_b_id && top_b_id == neuron_a_id && edge.offset == negated_offset;
            if matches_forward || matches_reverse {
                edge_ids.push(edge_id);
            }
        }
        edge_ids.sort_unstable();
        edge_ids
    }

    /// Prune covered or newly created edges from surviving wave patterns and drop any empty patterns.
    fn remove_covered_edges(&self, patterns: &mut Vec<CandidatePattern>, created_in_wave: &FxHashSet<ActivationId>) {

        // Retain only still-uncovered standing edges on each pattern, dropping patterns with no edges left.
        patterns.retain_mut(|pattern| {
            pattern
                .edge_ids
                .retain(|&edge_id| self.is_wave_edge_uncovered(edge_id, created_in_wave));
            !pattern.edge_ids.is_empty()
        });
    }

    /// Whether `edge_id` is still a live uncovered standing edge untouched by `created_in_wave`.
    fn is_wave_edge_uncovered(&self, edge_id: EdgeId, created_in_wave: &FxHashSet<ActivationId>) -> bool {
        let Some(edge) = self.board.edges.get(&edge_id) else { return false; };
        !created_in_wave.contains(&edge.top_a().activation_id)
            && !created_in_wave.contains(&edge.top_b().activation_id)
            && self.is_edge_uncovered(edge)
    }

    /// Whether both top activations of `edge` exist on `Board` and are currently uncovered.
    fn is_edge_uncovered(&self, edge: &Edge) -> bool {

        // Require both top activations to be alive on `Board` with `covered_by == None`.
        let (Some(activation_a), Some(activation_b)) = (
            self.board.activation(edge.top_a().activation_id),
            self.board.activation(edge.top_b().activation_id),
        ) else {
            return false;
        };
        activation_a.covered_by.is_none() && activation_b.covered_by.is_none()
    }

    /// Apply `FunctionMatches` updates returned by `Thalamus` write ops directly onto `Board` (0 ops).
    pub(crate) fn apply_function_matches(&mut self, batches: Vec<FunctionMatches>) {

        // Clear stale matches, update live Call `Function`s, and store fresh matches on `Board`.
        for batch in batches {
            self.board.clear_relation_matches(batch.interneuron_id);
            self.board.set_call_functions(batch.interneuron_id, batch.function.clone());
            if batch.function.is_some() {
                self.board.store_function_matches(batch);
            }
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

    /// Record retirements and enqueue each emptied interneuron onto `self.ledger`.
    fn queue_retired_interneurons(&mut self, retired: &[NeuronId]) {

        // Increment retired stats and enqueue each emptied interneuron onto the decommission ledger.
        for &interneuron_id in retired {
            self.last_stats.retired += 1;
            self.queue_decommission(interneuron_id);
        }
    }
}
