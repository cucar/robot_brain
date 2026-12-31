/// Learning coordinator on `Brain`: `learn_frame`, `update_functions`, `create_functions`, and
/// `Brain`-side helpers driving the consolidated `Thalamus` learning passes.

use rustc_hash::{FxHashMap, FxHashSet};

use super::types::{CreateGroupReadResult, Group, JoinNeuronScan, UpdateScanPlan};
use crate::board::Edge;
use crate::brain::Brain;
use crate::dictionary::{Function, Relation};
use crate::recognition::RecognitionResult;
use crate::storage::{
    BoardMatchRefresh, CutSplitNeuronCheck, InlineMergeEvent, LeaveRelationCheck, Neuron, PreScannedCandidate,
    UpdatePassEffects,
};
use crate::types::*;

impl Brain {
    /// Learn from what recognition left on the board: flush staged observations alongside fused
    /// support/Create queries, update touched functions, and create new ones.
    pub(crate) fn learn_frame(&mut self, recognition: RecognitionResult) {

        // Flush staged recognition observations, run `Update`, and reuse Wave-1 `Create` reads when clean.
        let prefetched_create = self.update_functions(recognition);

        // Create new functions in waves from remaining strong standing edges.
        self.last_stats.levels += self.create_functions(prefetched_create);
    }

    /// Flush `recognition.observations` and update existing functions via fused Learn Op 1 (using
    /// recognition Hop-2 `pre_scans` and `Board`-known functions, with a fallback op only for unscanned
    /// parents or `Join` depth-2 lookups), returning `Some((groups, results))` when `Update` made no mutations.
    fn update_functions(
        &mut self,
        mut recognition: RecognitionResult,
    ) -> Option<(Vec<Group>, Vec<CreateGroupReadResult>)> {

        // Skip update completely when recognition staged no observations for this frame.
        if recognition.observations.is_empty() { return None; }

        // Build known candidates from Hop-1 `used_by` and supplement missing `pre_scans` from live `Board` Calls.
        let activity = recognition.observations.collect_activity(&self.thalamus.registry);
        let (known_candidates, missing_used_by) = Self::collect_known_update_candidates(
            &activity.all_neuron_ids,
            &activity.recognized_interneuron_ids,
            &recognition.used_by,
        );
        self.supplement_pre_scans_from_board(&known_candidates, &mut recognition.pre_scans);
        let ops = recognition.observations.into_recognition_ops();
        let mut wave1_create_groups =
            if self.alive < self.max_neurons { self.collect_wave_candidate_groups() } else { Vec::new() };

        // Fused Learn Op 1 (plus fallback read op only if unscanned parents or Join survivors exist).
        let (created_observations, plan) = self.thalamus.observe_and_scan_learn_plan(
            ops,
            &known_candidates,
            &activity.recognized_interneuron_ids,
            &missing_used_by,
            recognition.pre_scans,
            &mut wave1_create_groups,
        );
        self.attach_created_observations(created_observations);
        let candidates = &plan.candidates;

        // Pass 1 (`Leave`): commit weak relation drops and retire emptied functions from the scan plan.
        let board_edges: Vec<&Edge> = self.board.edges.values().collect();
        let leave_effects = self.thalamus.commit_leave_pass(&plan, &board_edges);
        let leave_mutated = !leave_effects.mutated.is_empty();
        self.apply_update_pass_effects(leave_effects);

        // Pass 2 (`Cut-Split`): reuse the scan plan when `Leave` made no mutations; rescan freshly otherwise.
        let split_effects = self.run_cut_split_stage(leave_mutated, &plan, candidates);
        let split_mutated = !split_effects.mutated.is_empty();
        self.apply_update_pass_effects(split_effects);

        // Pass 3 (`Inline-Merge`): reuse the scan plan when Passes 1–2 made no mutations; rescan otherwise.
        let merge_mutated = if leave_mutated || split_mutated {
            self.run_inline_merge_pass(candidates, 0)
        }
        else {
            self.run_inline_merge_from_plan(&plan.inline_merge_candidates, candidates)
        };

        // Pass 4 (`Join`): reuse the scan plan when Passes 1–3 made no mutations; rescan otherwise.
        let join_mutated = if leave_mutated || split_mutated || merge_mutated {
            self.run_join_pass(&activity.recognized_interneuron_ids)
        }
        else {
            self.run_join_from_plan(
                plan.join_scans,
                &plan.join_depth2_used_by,
                &plan.join_index_hits,
                &activity.recognized_interneuron_ids,
            )
        };

        // Hand pre-fetched Wave-1 `Create` groups & results forward only when `Update` made zero mutations.
        let any_mutated = leave_mutated || split_mutated || merge_mutated || join_mutated;
        (!any_mutated).then_some((wave1_create_groups, plan.create_wave1_results))
    }

    /// Build known update candidates from piggybacked `recognition_used_by` and collect any active
    /// neurons whose `used_by` was not yet seen during recognition (handled inside Op 1).
    fn collect_known_update_candidates(
        all_neuron_ids: &FxHashSet<NeuronId>,
        recognized_interneuron_ids: &FxHashSet<NeuronId>,
        recognition_used_by: &FxHashMap<NeuronId, Vec<NeuronId>>,
    ) -> (Vec<NeuronId>, FxHashSet<NeuronId>) {

        // Union recognized interneurons with piggybacked `used_by` parents and record any unvisited active IDs.
        let mut check_set: FxHashSet<NeuronId> = recognized_interneuron_ids.clone();
        let mut missing_used_by: FxHashSet<NeuronId> = FxHashSet::default();
        for &neuron_id in all_neuron_ids {
            if let Some(parents) = recognition_used_by.get(&neuron_id) {
                check_set.extend(parents.iter().copied());
            }
            else {
                missing_used_by.insert(neuron_id);
            }
        }
        let mut known_candidates: Vec<NeuronId> = check_set.into_iter().collect();
        known_candidates.sort_unstable();
        (known_candidates, missing_used_by)
    }

    /// Fill `pre_scans` for any candidate in `known_candidates` whose `Arc<Function>` is already
    /// standing on `self.board` (0 ops; flagged `needs_local_refresh = true` so Learn Op 1 refreshes history fields).
    fn supplement_pre_scans_from_board(
        &self,
        known_candidates: &[NeuronId],
        pre_scans: &mut FxHashMap<NeuronId, PreScannedCandidate>,
    ) {

        // Synthesize structural relation lists from live board Calls so their support checks run in Learn Op 1.
        for activation in self.board.activations.values() {
            if activation.kind != NeuronKind::Inter || pre_scans.contains_key(&activation.neuron_id) { continue; }
            if known_candidates.binary_search(&activation.neuron_id).is_err() { continue; }
            let Some(definition) = activation.function.as_ref() else { continue; };
            pre_scans.insert(activation.neuron_id, Self::structural_pre_scan(activation.neuron_id, definition));
        }
    }

    /// Synthesize a structural `PreScannedCandidate` from a `Board`-known `Function` (0 neuron access).
    fn structural_pre_scan(interneuron_id: NeuronId, definition: &Function) -> PreScannedCandidate {

        // Build Leave and Cut-Split relation skeletons; Learn Op 1 refreshes worth, interior misses, and inline merge.
        let k = definition.relations.len();
        let leave_checks = Self::structural_leave_checks(interneuron_id, definition, k);
        let cut_split_check = (!definition.is_cycle && k >= 3).then(|| CutSplitNeuronCheck {
            candidate_offset: 0,
            interneuron_id,
            relations: definition.relations.iter().cloned().collect(),
            phases: definition.phases.iter().copied().collect(),
            interior_misses: Vec::new(),
        });
        PreScannedCandidate { leave_checks, cut_split_check, inline_merge_parent: None, needs_local_refresh: true }
    }

    /// Build structural `LeaveRelationCheck` skeletons for `definition` without inspecting neuron history.
    fn structural_leave_checks(
        interneuron_id: NeuronId,
        definition: &Function,
        k: usize,
    ) -> Vec<LeaveRelationCheck> {

        // Match `Neuron::collect_leave_checks` relation order (`0` for sole, all `k` for cycles, ends for threads).
        if k == 0 { return Vec::new(); }
        let min_support = if k == 1 { 3.0 } else { 2.0 };
        let step_count = if k == 1 { 1 } else if definition.is_cycle { k } else { 2 };
        (0..step_count)
            .map(|step| {
                let relation_no = if k == 1 { 0 } else { Neuron::leave_relation_index(definition.is_cycle, step, k) };
                LeaveRelationCheck {
                    interneuron_id,
                    relation_no,
                    relation: definition.relations[relation_no].clone(),
                    worth: 0.0,
                    fails_worth: false,
                    min_support,
                }
            })
            .collect()
    }

    /// Execute Pass 2 (`Cut-Split`), reusing `plan` when `Leave` made no mutations and passing live `Board` edges.
    fn run_cut_split_stage(
        &mut self,
        leave_mutated: bool,
        plan: &UpdateScanPlan,
        candidates: &[NeuronId],
    ) -> UpdatePassEffects {

        // Borrow current board edges immutably while mutating `self.thalamus`.
        let remaining_budget = self.max_neurons.saturating_sub(self.alive);
        let board_edges: Vec<&Edge> = self.board.edges.values().collect();
        if leave_mutated {
            self.thalamus.run_cut_split_pass(candidates, self.h, remaining_budget, &board_edges)
        }
        else {
            self.thalamus
                .commit_cut_split_from_plan(plan, candidates, self.h, remaining_budget, &board_edges)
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

    /// Apply neuron count, piggybacked board match refreshes, and decommission ledger updates from a `Thalamus` pass.
    fn apply_update_pass_effects(&mut self, effects: UpdatePassEffects) {

        // Account for any new split-off interneurons, apply piggybacked board refreshes, and queue retirements.
        self.alive += effects.added;
        self.last_stats.added += effects.added;
        self.apply_board_match_refreshes(effects.board_refreshes);
        self.queue_retired_interneurons(&effects.retired);
    }

    /// Apply precomputed `BoardMatchRefresh` payloads returned by a `Thalamus` write op directly onto `Board`.
    pub(crate) fn apply_board_match_refreshes(&mut self, refreshes: Vec<BoardMatchRefresh>) {

        // Clear stale matches, update live Call `Function`s, and store fresh matches on `Board` (0 ops).
        for refresh in refreshes {
            self.board.clear_relation_matches(refresh.interneuron_id);
            self.board.set_call_functions(refresh.interneuron_id, refresh.function.clone());
            if let Some(function) = refresh.function {
                self.board.store_function_matches(FunctionMatches {
                    interneuron_id: refresh.interneuron_id,
                    function,
                    matches: refresh.matches,
                });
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

    /// Drive `Inline-Merge` starting from Hop 1's precomputed candidates, returning `true` if any merge fired.
    fn run_inline_merge_from_plan(
        &mut self,
        precomputed: &[(usize, NeuronId, NeuronId)],
        candidates: &[NeuronId],
    ) -> bool {

        // Fast path: skip immediately when Hop 1 found no 100%-covered child threads.
        let step = {
            let board_edges: Vec<&Edge> = self.board.edges.values().collect();
            self.thalamus.run_inline_merge_step_from_plan(precomputed, &board_edges)
        };
        let Some((next_cursor, event)) = step else { return false; };
        self.apply_inline_merge_event(event);
        self.run_inline_merge_pass(candidates, next_cursor);
        true
    }

    /// Drive `Inline-Merge` freshly from `start_cursor`, returning `true` if at least one merge fired.
    fn run_inline_merge_pass(&mut self, candidates: &[NeuronId], mut cursor: usize) -> bool {

        // Advance through `candidates` in coarse steps; returns immediately when no merges fire.
        let mut mutated = false;
        while let Some((next_cursor, event)) = self.run_next_inline_merge_step(candidates, cursor) {
            self.apply_inline_merge_event(event);
            cursor = next_cursor;
            mutated = true;
        }
        mutated
    }

    /// Borrow board edges and invoke one fresh `Inline-Merge` step from `cursor`.
    fn run_next_inline_merge_step(
        &mut self,
        candidates: &[NeuronId],
        cursor: usize,
    ) -> Option<(usize, InlineMergeEvent)> {
        let board_edges: Vec<&Edge> = self.board.edges.values().collect();
        self.thalamus.run_inline_merge_step(candidates, cursor, &board_edges)
    }

    /// Apply one `InlineMergeEvent` to `Board`, apply piggybacked refreshes, queue the retired child,
    /// and immediately extend the merged parent's Calls on `Board`.
    fn apply_inline_merge_event(&mut self, event: InlineMergeEvent) {

        // Splice live child Calls into their parent Call on `Board` and apply piggybacked refreshes (0 ops).
        let stale_edges = self.board.inline_child_calls(
            event.child_id,
            event.parent_id,
            event.parent_child_phase,
            &event.child_to_parent_phase,
            event.tip_phase,
        );
        self.board.clear_relation_matches(event.child_id);
        self.apply_board_match_refreshes(event.board_refreshes);

        // Refresh rewritten edges, queue decommissioning, and extend parent Calls locally.
        self.refresh_edge_matches(&stale_edges);
        self.last_stats.retired += 1;
        self.queue_decommission(event.child_id);
        self.recognize_interneuron(event.parent_id);
    }

    /// Drive Thread `Join` starting from Op 1 + Op 2's precomputed positive-gain survivors, returning `true`
    /// if at least one Join fired.
    fn run_join_from_plan(
        &mut self,
        join_scans: Vec<JoinNeuronScan>,
        depth2_used_by: &FxHashMap<NeuronId, Vec<NeuronId>>,
        index_hits: &FxHashMap<(usize, usize), Vec<NeuronId>>,
        recognized_interneuron_ids: &FxHashSet<NeuronId>,
    ) -> bool {

        // Fast path: skip sorting and scanning when Op 1 found no positive-gain Join candidates.
        if join_scans.is_empty() { return false; }
        let mut join_candidates: Vec<NeuronId> = recognized_interneuron_ids.iter().copied().collect();
        join_candidates.sort_unstable();
        let step = {
            let board_edges: Vec<&Edge> = self.board.edges.values().collect();
            self.thalamus
                .run_join_step_from_plan(join_scans, depth2_used_by, index_hits, &join_candidates, &board_edges)
        };
        let Some((next_cursor, interneuron_id, refresh)) = step else { return false; };
        self.apply_board_match_refreshes(vec![refresh]);
        self.recognize_interneuron(interneuron_id);
        self.run_join_from_cursor(&join_candidates, next_cursor);
        true
    }

    /// Drive Thread `Join` freshly across all `recognized_interneuron_ids`, returning `true` if any Join fired.
    fn run_join_pass(&mut self, recognized_interneuron_ids: &FxHashSet<NeuronId>) -> bool {

        // Sort recognized interneurons deterministically and scan from cursor 0.
        let mut join_candidates: Vec<NeuronId> = recognized_interneuron_ids.iter().copied().collect();
        join_candidates.sort_unstable();
        self.run_join_from_cursor(&join_candidates, 0)
    }

    /// Advance fresh Thread `Join` steps from `cursor`, applying piggybacked refreshes and extending grown Calls.
    fn run_join_from_cursor(&mut self, join_candidates: &[NeuronId], mut cursor: usize) -> bool {

        // Step through `Thalamus::run_join_step` until no further recognized interneuron joins.
        let mut mutated = false;
        while let Some((next_cursor, interneuron_id, refresh)) = self.run_next_join_step(join_candidates, cursor) {
            self.apply_board_match_refreshes(vec![refresh]);
            self.recognize_interneuron(interneuron_id);
            cursor = next_cursor;
            mutated = true;
        }
        mutated
    }

    /// Borrow board edges and invoke one fresh `Join` step from `cursor`.
    fn run_next_join_step(
        &mut self,
        join_candidates: &[NeuronId],
        cursor: usize,
    ) -> Option<(usize, NeuronId, BoardMatchRefresh)> {
        let board_edges: Vec<&Edge> = self.board.edges.values().collect();
        self.thalamus.run_join_step(join_candidates, cursor, &board_edges)
    }

    /// Extend existing Calls of a mutated interneuron locally on `Board` and flush observations + lifted
    /// matches in 2 fused ops.
    fn recognize_interneuron(&mut self, interneuron_id: NeuronId) {

        // Collect all active edges touching `interneuron_id`, extend its Calls locally, and flush in 2 ops.
        let edge_ids: Vec<EdgeId> = self.board.get_neuron_edges(interneuron_id).iter().map(|edge| edge.id).collect();
        if edge_ids.is_empty() { return; }
        self.extend_and_flush_interneuron(interneuron_id, &edge_ids);
    }

    /// Create new single-relation interneurons in waves from remaining strong uncovered edges.
    fn create_functions(&mut self, mut prefetched: Option<(Vec<Group>, Vec<CreateGroupReadResult>)>) -> usize {

        // Run creation waves until a wave adds no new functions or `MAX_WAVES` is reached.
        let mut waves_run = 0usize;
        for _wave in 0..MAX_WAVES {
            let wave_prefetched = prefetched.take();
            if !self.run_create_wave(wave_prefetched) { break; }
            waves_run += 1;
        }
        waves_run
    }

    /// Run a single creation wave: reuse pre-fetched Wave-1 results when clean (0 ops when quiet),
    /// create each winning 1-relation neuron locally (0 ops), and fuse its index/observation/lifted-edge
    /// ops with scoring the remaining wave groups into 2 ops per winner.
    fn run_create_wave(&mut self, prefetched: Option<(Vec<Group>, Vec<CreateGroupReadResult>)>) -> bool {

        // Bail out immediately if the neuron budget is already full.
        if self.alive >= self.max_neurons { return false; }

        // Reuse pre-fetched Wave-1 results when clean, or collect & score wave groups in 1 op.
        let (mut groups, mut results) = match prefetched {
            Some((wave_groups, wave_results)) => {
                if !wave_results.iter().any(|entry| entry.support.is_some()) { return false; }
                (wave_groups, wave_results)
            }
            None => {
                let mut wave_groups = self.collect_wave_candidate_groups();
                let wave_results = self.thalamus.measure_create_wave_groups(&mut wave_groups);
                (wave_groups, wave_results)
            }
        };
        let mut created_in_wave: FxHashSet<ActivationId> = FxHashSet::default();

        // Repeatedly pick the strongest survivor, build/elect locally (0 ops), and fuse post-election + next read (2 ops).
        while !groups.is_empty() && self.alive < self.max_neurons {
            let Some(relation_template) = self.thalamus.pick_create_winner_from_results(&mut groups, &results) else {
                break;
            };
            results = self.instantiate_and_fuse_create_winner(relation_template, &mut groups, &mut created_in_wave);
        }
        !created_in_wave.is_empty()
    }

    /// Instantiate one winning 1-relation interneuron locally (0 ops), elect its Calls on `Board` (0 ops),
    /// prune covered wave edges, and run fused Op 1 (`deltas + ops + get_edge_functions`) + Op 2
    /// (`match_edge_relations + next Create read`) in 2 ops total.
    fn instantiate_and_fuse_create_winner(
        &mut self,
        relation_template: Relation,
        groups: &mut Vec<Group>,
        created_in_wave: &mut FxHashSet<ActivationId>,
    ) -> Vec<CreateGroupReadResult> {

        // Match `matching_edge_ids` locally on the brand-new neuron before inserting into `Region` (0 ops).
        let matching_edge_ids = self.matching_board_edge_ids(&relation_template);
        let (new_id, refresh, raw_deltas) = {
            let matching_edges: Vec<&Edge> =
                matching_edge_ids.iter().filter_map(|&edge_id| self.board.edge(edge_id)).collect();
            self.thalamus
                .create_and_match_single_relation_function(relation_template, self.h, &matching_edges)
        };
        self.alive += 1;
        self.last_stats.added += 1;
        self.apply_board_match_refreshes(vec![refresh]);

        // Elect Calls locally on `Board` (0 ops) and prune newly covered edges from surviving `groups`.
        let (elected, observations, lifted_edge_ids) = self.elect_new_interneuron_local(new_id);
        debug_assert!(!elected.is_empty(), "newly created interneuron must cover its standing edge");
        created_in_wave.extend(elected);
        self.remove_covered_edges(groups, created_in_wave);

        // Op 1 (`index_deltas + recognition_ops + get_edge_functions`) + Op 2 (`match_edge_relations + next Create`).
        let ops = observations.into_recognition_ops();
        let next_groups_slice = if self.alive < self.max_neurons { groups.as_mut_slice() } else { &mut [] };
        let (created_obs, lifted_matches, next_results) =
            self.run_fused_create_post_ops(raw_deltas, ops, &lifted_edge_ids, next_groups_slice);
        self.attach_created_observations(created_obs);
        if !lifted_edge_ids.is_empty() {
            self.board.set_edges_matches(&lifted_edge_ids, lifted_matches);
        }
        next_results
    }

    /// Execute the 2 fused post-creation ops borrowing `lifted_edges` immutably from `self.board`.
    fn run_fused_create_post_ops(
        &mut self,
        raw_deltas: Vec<(NeuronId, crate::storage::IndexDelta)>,
        ops: Vec<(NeuronId, crate::storage::RecognitionOp)>,
        lifted_edge_ids: &[EdgeId],
        next_groups: &mut [Group],
    ) -> (Vec<(ActivationId, ObservationId)>, Vec<FunctionMatches>, Vec<CreateGroupReadResult>) {

        // Borrow live lifted edges immutably across Op 1 and Op 2 through `self.thalamus`.
        let lifted_edges: Vec<&Edge> = lifted_edge_ids.iter().filter_map(|&id| self.board.edge(id)).collect();
        let (created_obs, edge_functions) =
            self.thalamus
                .apply_deltas_ops_and_get_edge_functions(raw_deltas, ops, &lifted_edges);
        let (lifted_matches, next_results) =
            self.thalamus
                .match_lifted_and_measure_create(&lifted_edges, edge_functions, next_groups);
        (created_obs, lifted_matches, next_results)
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
