/// Recognition Phase 3 (`Board` new-Call election & placement):
/// Store incoming Phase-2 `FunctionMatches` on `Board`, find candidate new-Call `Fit`s directly
/// from each function's matches into an ephemeral `FitIndex` (fast-pathing 1-relation open threads
/// and walking via `MatchLookup` for multi-relation/cycle functions), and greedily elect and place
/// non-overlapping Calls on `Board`.

use std::sync::Arc;

use rustc_hash::FxHashMap;

use super::board::Board;
use super::fit::Fit;
use super::fit_index::FitIndex;
use super::fit_walk::{FitWalk, VisitedAnchors};
use super::match_lookup::MatchLookup;
use crate::board::{Activation, ActivationState, AppliedFit};
use crate::core::{ActivationDimensions, EdgeSnapshot};
use crate::dictionary::Function;
use crate::types::*;

impl Board {
    // ─────────────────────── Phase 3 Entry & Greedy Cover ────────────────────

    /// Phase 3 of recognition: store incoming per-function `incoming_matches` for `edge_ids`,
    /// find candidate new-Call fits into an ephemeral `FitIndex`, and greedily elect and place
    /// all non-overlapping winners.
    pub fn elect_new_calls(&mut self, edge_ids: &[EdgeId], incoming_matches: Vec<FunctionMatches>) -> Vec<AppliedFit> {

        // Skip immediately when Phase 2 had no frontier edges to match.
        if edge_ids.is_empty() { return Vec::new(); }

        // Store `incoming_matches` on `Board`, receiving where each function's newly added matches begin.
        let new_match_starts = self.set_edges_matches(edge_ids, incoming_matches);

        // Find eligible new-Call fits seeded from each updated function's newly added matches and elect greedily.
        let mut fit_index = FitIndex::default();
        self.find_new_call_fits(&new_match_starts, &mut fit_index);
        self.run_greedy_election(&mut fit_index)
    }

    /// Elect new Calls for one `interneuron_id` directly from its already-stored `FunctionMatches`
    /// on `Board` (zero `Thalamus` re-matching; used right after learning refreshes or loads matches).
    pub fn elect_stored_calls(&mut self, interneuron_id: NeuronId) -> Vec<AppliedFit> {

        // Seed `FitIndex` directly from `Board`'s stored matches for `interneuron_id` and elect greedily.
        let Some(function_matches) = self.function_matches(interneuron_id) else { return Vec::new(); };
        let mut fit_index = FitIndex::default();
        self.find_function_fits(function_matches, &function_matches.matches, &mut fit_index);
        self.run_greedy_election(&mut fit_index)
    }

    /// Find initial candidate new-Call fits for every `(interneuron_id, new_matches_start)` updated in this wave.
    fn find_new_call_fits(&self, new_match_starts: &[(NeuronId, usize)], fit_index: &mut FitIndex) {

        // Seed each updated function directly from its newly added slice `&function_matches.matches[new_matches_start..]`.
        for &(interneuron_id, new_matches_start) in new_match_starts {
            let Some(function_matches) = self.function_matches(interneuron_id) else { continue; };
            self.find_function_fits(function_matches, &function_matches.matches[new_matches_start..], fit_index);
        }
    }

    /// Greedily pop the highest-priority `Fit` from `fit_index`, place its new Call on `Board`, and
    /// prune/re-find any overlapping fits until `fit_index` is empty.
    fn run_greedy_election(&mut self, fit_index: &mut FitIndex) -> Vec<AppliedFit> {

        // Pop the highest-priority fit, place its new Call, and prune/re-find overlapping fits.
        let mut applied = Vec::new();
        while let Some(fit) = fit_index.pop_best() {

            // Verify in debug builds that every matched edge is active and every target activation is uncovered.
            #[cfg(debug_assertions)]
            self.debug_assert_fit_valid(&fit);

            // Place the winning new Call on the board and record its receipt for Phase 4 observation syncing.
            let covered_ids: Vec<ActivationId> = fit.covers.iter().map(|&(id, _, _)| id).collect();
            applied.push(self.apply_new_fit(fit));

            // Remove remaining fits sharing a covered activation and re-find any surviving partial fits.
            let invalidated = fit_index.remove_affected(&covered_ids);
            self.refind_invalidated_fits(&invalidated, fit_index);
        }
        applied
    }

    /// Debug-only invariant check verifying that the ephemeral `FitIndex` never yields a stale `Fit`.
    #[cfg(debug_assertions)]
    fn debug_assert_fit_valid(&self, fit: &Fit) {

        // Every matched edge must remain active and every target activation uncovered.
        let edges_ok = fit.matched_edges.iter().all(|&(edge_id, _, _)| self.edges.contains_key(&edge_id));
        let covers_ok = fit
            .covers
            .iter()
            .all(|&(activation_id, _, _)| self.activations.get(&activation_id).map_or(false, |a| a.covered_by.is_none()));
        debug_assert!(
            edges_ok && covers_ok,
            "Board FitIndex yielded stale fit for interneuron {} (edges_ok={}, covers_ok={})",
            fit.interneuron_id,
            edges_ok,
            covers_ok
        );
    }

    /// Apply a winning brand-new Call `Fit` on the board and return its `AppliedFit` receipt.
    fn apply_new_fit(&mut self, fit: Fit) -> AppliedFit {

        // Snapshot target children before `cover_new_call` marks them covered.
        let covered_children = self.snapshot_covered_children(&fit.covers);
        let matched_edge_ids: Vec<EdgeId> = fit.matched_edges.iter().map(|&(edge_id, _, _)| edge_id).collect();

        // Create the new Call, remove matched edges, absorb internal edges, and lift outside edges.
        let (call_id, absorbed, lifted_peers) =
            self.cover_new_call(fit.interneuron_id, fit.function, fit.covers, &matched_edge_ids);

        // Package the board changes into an `AppliedFit` receipt for Phase 4 observation syncing.
        AppliedFit {
            interneuron_id: fit.interneuron_id,
            call_id,
            covered_children,
            matched_edges: fit.matched_edges,
            absorbed,
            lifted_peers,
        }
    }

    /// Create a brand-new Call covering `covered_activations` and `matched_edge_ids`, absorbing all remaining
    /// internal active edges between covered activations into `absorbed`, and lifting all outside active
    /// edges onto the new Call **in place**.
    ///
    /// Returns `(call_activation_id, absorbed_snapshots, lifted_peers)`.
    fn cover_new_call(
        &mut self,
        neuron_id: NeuronId,
        function: Arc<Function>,
        covered_activations: Vec<(ActivationId, PhaseId, i32 /* lap */)>,
        matched_edge_ids: &[EdgeId],
    ) -> (ActivationId, Vec<EdgeSnapshot>, Vec<(EdgeId, ActivationId)>) {

        // Compute aggregate Call metadata, tip position/phase/lap, height, and allocate the Call activation.
        let (activation_dimensions, tip_idx, strong, max_child_height) =
            self.compute_new_call_metadata(&covered_activations);
        let (tip_cid, tip_phase, tip_lap) = covered_activations[tip_idx];
        let tip_pos = self.activations[&tip_cid].pos.clone();
        let height = max_child_height + 1;
        assert!(
            (height as usize) <= MAX_CALL_DEPTH,
            "call depth {} exceeded MAX_CALL_DEPTH ({})",
            height,
            MAX_CALL_DEPTH
        );
        let call_id = self.next_activation_id;
        self.next_activation_id += 1;

        // Remove matched edges, mark covered children, and collect touching edges before moving `covered_activations`.
        self.remove_edges(matched_edge_ids);
        let state_by_activation_id = self.mark_new_call_children(call_id, neuron_id, &covered_activations);
        let touching = self.collect_touching_edges(&covered_activations);

        // Insert the Call activation (owning `function` and `covered_activations` moved from its `Fit`) under its tip frame.
        let tip_frame = tip_pos[0] as FrameNumber;
        let call_activation = Activation {
            id: call_id,
            neuron_id,
            kind: NeuronKind::Inter,
            function: Some(function),
            channel: None,
            activation_dimensions,
            pos: tip_pos,
            strong,
            height,
            phase_id: tip_phase,
            lap: tip_lap,
            step: tip_idx as u32,
            covers: covered_activations,
            past_tips: Vec::new(),
            covered_by: None,
            covered_frame: None,
            observation_id: None,
        };
        self.activations.insert(call_id, call_activation);
        self.push_call_to_frame(call_id, tip_frame);

        // Absorb internal edges between covered children and lift outside edges onto the new Call.
        let mut absorbed = Vec::new();
        let mut lifted_peers = Vec::new();
        for edge_id in touching {
            self.lift_or_absorb_new_call_edge(
                edge_id,
                call_id,
                &state_by_activation_id,
                &mut absorbed,
                &mut lifted_peers,
            );
        }
        (call_id, absorbed, lifted_peers)
    }

    /// Compute dimensions, tip index, strength, and max child height across `covered_activations`.
    fn compute_new_call_metadata(
        &self,
        covered_activations: &[(ActivationId, PhaseId, i32)],
    ) -> (ActivationDimensions, usize, bool, u32) {

        // Scan each covered child once to fold dimensions, strength, height, and latest-time tip.
        let mut activation_dimensions = ActivationDimensions::time();
        let mut strong = false;
        let mut max_child_height = 0u32;
        let mut tip_idx = covered_activations.len().saturating_sub(1);
        let mut tip_t = i32::MIN;
        for (idx, &(cid, _, _)) in covered_activations.iter().enumerate() {
            let child = &self.activations[&cid];
            activation_dimensions = activation_dimensions.union(&child.activation_dimensions);
            if child.pos[0] >= tip_t {
                tip_t = child.pos[0];
                tip_idx = idx;
            }
            strong |= child.strong;
            max_child_height = max_child_height.max(child.height);
        }
        (activation_dimensions, tip_idx, strong, max_child_height)
    }

    /// Mark all children in `covered_activations` as covered by `call_id` and return their parent `ActivationState` map.
    fn mark_new_call_children(
        &mut self,
        call_id: ActivationId,
        neuron_id: NeuronId,
        covered_activations: &[(ActivationId, PhaseId, i32)],
    ) -> FxHashMap<ActivationId, ActivationState> {

        // Record 1-to-1 `covered_by` metadata on each child activation.
        let frame_no = self.frame_no();
        let mut state_by_activation_id: FxHashMap<ActivationId, ActivationState> = FxHashMap::default();
        for (step_idx, &(cid, phase_id, lap)) in covered_activations.iter().enumerate() {
            let state = ActivationState { activation_id: call_id, neuron_id, phase_id, lap, step: step_idx as u32 };
            state_by_activation_id.insert(cid, state);
            if let Some(child) = self.activations.get_mut(&cid) {
                child.covered_by = Some(state);
                child.covered_frame = Some(frame_no);
            }
        }
        state_by_activation_id
    }

    /// Lift or absorb a single active edge touching newly covered children of `call_id`.
    fn lift_or_absorb_new_call_edge(
        &mut self,
        edge_id: EdgeId,
        call_id: ActivationId,
        state_by_activation_id: &FxHashMap<ActivationId, ActivationState>,
        absorbed: &mut Vec<EdgeSnapshot>,
        lifted_peers: &mut Vec<(EdgeId, ActivationId)>,
    ) {

        // Resolve which side(s) were covered and clear stale relation matches before lifting or absorbing.
        let Some((a_state, b_state)) = self.prepare_covered_edge_lift(edge_id, state_by_activation_id) else { return; };
        let Some(edge) = self.edges.get_mut(&edge_id) else { return; };
        let old_top_a = (edge.top_a().neuron_id, edge.top_a().phase_id);
        let old_top_b = (edge.top_b().neuron_id, edge.top_b().phase_id);
        let offset = edge.offset.clone();
        match (a_state, b_state) {
            (Some(sa), Some(sb)) => {
                edge.a_stack.push(sa);
                edge.b_stack.push(sb);
                absorbed.push(edge.snapshot());
                if let Some(removed) = self.edges.remove(&edge_id) {
                    self.unindex_edge_stacks(&removed);
                    self.unindex_top_endpoint_pair(edge_id, old_top_a, old_top_b, &offset);
                }
            }
            (Some(sa), None) => {
                edge.a_stack.push(sa);
                self.activation_edges.entry(call_id).or_default().push(edge_id);
                lifted_peers.extend(edge.b_stack.iter().map(|state| (edge_id, state.activation_id)));
                let new_top_a = (sa.neuron_id, sa.phase_id);
                self.retarget_edge_top_neurons(edge_id, old_top_a, old_top_b, new_top_a, old_top_b, &offset);
            }
            (None, Some(sb)) => {
                edge.b_stack.push(sb);
                self.activation_edges.entry(call_id).or_default().push(edge_id);
                lifted_peers.extend(edge.a_stack.iter().map(|state| (edge_id, state.activation_id)));
                let new_top_b = (sb.neuron_id, sb.phase_id);
                self.retarget_edge_top_neurons(edge_id, old_top_a, old_top_b, old_top_a, new_top_b, &offset);
            }
            (None, None) => {}
        }
    }

    /// Re-find invalidated new-Call fits from surviving edges still present in `Board.function_matches`,
    /// inserting any surviving partial fits directly back into `fit_index`.
    fn refind_invalidated_fits(&self, invalidated: &[Fit], fit_index: &mut FitIndex) {

        // Skip empty invalidation lists; 1-edge fits can never leave a surviving partial fit once touched.
        if invalidated.is_empty() { return; }
        let mut by_function: FxHashMap<NeuronId, Vec<EdgeId>> = FxHashMap::default();
        for fit in invalidated {
            if fit.matched_edges.len() <= 1 { continue; }
            by_function
                .entry(fit.interneuron_id)
                .or_default()
                .extend(fit.matched_edges.iter().map(|&(edge_id, _, _)| edge_id));
        }
        if by_function.is_empty() { return; }
        let seeds = Self::normalize_seed_groups(by_function);
        self.find_fits_for_surviving_edges(&seeds, fit_index);
    }

    /// Sort `by_function` deterministically by `interneuron_id` and sort/deduplicate each seed `EdgeId` list.
    fn normalize_seed_groups(by_function: FxHashMap<NeuronId, Vec<EdgeId>>) -> Vec<(NeuronId, Vec<EdgeId>)> {

        // Canonicalize both function order and per-function seed order for deterministic fit discovery.
        let mut seeds: Vec<(NeuronId, Vec<EdgeId>)> = by_function.into_iter().collect();
        seeds.sort_unstable_by_key(|&(interneuron_id, _)| interneuron_id);
        for (_, edge_ids) in &mut seeds {
            edge_ids.sort_unstable();
            edge_ids.dedup();
        }
        seeds
    }

    /// Re-find surviving partial fits for each `(interneuron_id, surviving_edge_ids)` group.
    fn find_fits_for_surviving_edges(&self, seeds: &[(NeuronId, Vec<EdgeId>)], fit_index: &mut FitIndex) {

        // Extract only `function_matches.matches` entries belonging to `surviving_edge_ids` and find their fits.
        for (interneuron_id, surviving_edge_ids) in seeds {
            let Some(function_matches) = self.function_matches(*interneuron_id) else { continue; };
            let seed_matches: Vec<RelationMatch> = function_matches
                .matches
                .iter()
                .copied()
                .filter(|m| surviving_edge_ids.binary_search(&m.edge_id).is_ok())
                .collect();
            self.find_function_fits(function_matches, &seed_matches, fit_index);
        }
    }

    // ─────────────────────── Function-Grouped Fit Discovery ──────────────────

    /// Find all eligible fits for `function_matches` seeded from `seed_matches`: fast-path 1-relation open threads,
    /// or walk over a `MatchLookup` backed by `function_matches.matches`.
    fn find_function_fits(
        &self,
        function_matches: &FunctionMatches,
        seed_matches: &[RelationMatch],
        fit_index: &mut FitIndex,
    ) {

        // Skip in O(1) when the function is missing, empty, has no seeds, or cannot reach strict majority.
        let Some(function) = function_matches.function.as_ref() else { return; };
        let k = function.relations.len();
        if k == 0 || seed_matches.is_empty() || function_matches.matches.len() <= k / 2 { return; }

        // A 1-relation open thread cannot walk beyond its anchor edge: build 1-edge fits directly.
        if k == 1 && !function.is_cycle {
            self.find_single_relation_fits(function_matches, seed_matches, fit_index);
            return;
        }

        // Otherwise build a flat or indexed lookup over `function_matches.matches` and trace each seed occurrence once.
        self.find_multi_relation_fits(function_matches, seed_matches, fit_index);
    }

    /// Build 1-edge fits directly for a 1-relation open thread across `seed_matches` (no walking).
    fn find_single_relation_fits(
        &self,
        function_matches: &FunctionMatches,
        seed_matches: &[RelationMatch],
        fit_index: &mut FitIndex,
    ) {

        // Emit one 2-cover, 1-edge `Fit` for each seed match without scanning older matches.
        let Some(function) = function_matches.function.as_ref() else { return; };
        let (phase_a, phase_b) = function.relation_phases(0);
        for relation_match in seed_matches {
            let covers = vec![(relation_match.from_id, phase_a, 0), (relation_match.to_id, phase_b, 0)];
            let matched_edges = vec![(relation_match.edge_id, relation_match.relation_id, relation_match.error)];
            if let Some(fit) = self.build_fit(
                function_matches.interneuron_id,
                Arc::clone(function),
                covers,
                matched_edges,
            ) {
                fit_index.insert(fit);
            }
        }
    }

    /// Walk connected occurrences of `function_matches.function` starting from `seed_matches` over `MatchLookup`,
    /// skipping any `(edge_id, relation_no, from_id)` already traversed by an earlier walk.
    fn find_multi_relation_fits(
        &self,
        function_matches: &FunctionMatches,
        seed_matches: &[RelationMatch],
        fit_index: &mut FitIndex,
    ) {

        // Build a fast lookup over all active matches for this function (flat slice if small, indexed if large).
        let lookup = MatchLookup::new(&function_matches.matches);

        // Track traversed `(edge_id, relation_no, from_id)` matches so each connected occurrence is walked only once.
        let mut visited_anchors = VisitedAnchors::default();
        for seed_match in seed_matches {

            // Skip any seed already covered by an earlier walk in this pass.
            let anchor_key = (seed_match.edge_id, seed_match.relation_no, seed_match.from_id);
            if !visited_anchors.insert(anchor_key) { continue; }

            // Walk outward from `seed_match` in both directions and index the resulting Fit if eligible.
            if let Some(fit) = self.fit_function_from_match(function_matches, seed_match, &lookup, &mut visited_anchors) {
                fit_index.insert(fit);
            }
        }
    }

    /// Build one candidate `Fit` for any function type (open thread, closed shape, or advancing cycle)
    /// by seeding a `FitWalk` on `anchor` and extending it forward and backward over `lookup`.
    fn fit_function_from_match(
        &self,
        function_matches: &FunctionMatches,
        anchor: &RelationMatch,
        lookup: &MatchLookup<'_>,
        visited_anchors: &mut VisitedAnchors,
    ) -> Option<Fit> {

        // Seed the walk with `anchor`'s two activations and matched edge, then extend outward in both directions.
        let function = function_matches.function.as_ref()?;
        let mut walk = FitWalk::from_anchor(function, lookup, anchor, visited_anchors);
        walk.extend_forward();
        walk.extend_backward();

        // Bail out before sorting or allocating if the walk cannot meet strict majority (`> k / 2` edges).
        if !walk.has_strict_majority() { return None; }

        // Normalize laps to start at 0, order covers and matched edges canonically, and score the fit.
        let (covers, matched_edges) = walk.into_covers_and_edges();
        self.build_fit(function_matches.interneuron_id, Arc::clone(function), covers, matched_edges)
    }

    // ─────────────────────── Shared Fit Scoring Helpers ──────────────────────

    /// Score `matched_edges` against `function.relations.len()`, build a `Fit`, and return it if eligible.
    fn build_fit(
        &self,
        interneuron_id: NeuronId,
        function: Arc<Function>,
        covers: Vec<(ActivationId, PhaseId, i32)>,
        matched_edges: Vec<(EdgeId, RelationId, f32)>,
    ) -> Option<Fit> {

        // Credit `1 - error` and charge `error` on hits; charge `1.0` per unmatched relation below one full lap.
        let mut matches = 0.0f32;
        let mut sum_error = 0.0f32;
        for &(_, _, error) in &matched_edges {
            matches += 1.0 - error;
            sum_error += error;
        }
        let unmatched = function.relations.len().saturating_sub(matched_edges.len()) as f32;
        let fit = Fit {
            interneuron_id,
            function,
            same_channel: self.check_same_channel(&covers),
            covers,
            matched_edges,
            matches,
            misses: sum_error + unmatched,
        };
        if fit.is_eligible() { Some(fit) } else { None }
    }

    /// Check if all covered activations come from the same single base channel.
    fn check_same_channel(&self, covers: &[(ActivationId, PhaseId, i32)]) -> bool {

        // Compare each activation's base channel against the first activation's channel (`None` fails immediately).
        let mut channel: Option<ChannelId> = None;
        for &(activation_id, _, _) in covers {
            let Some(activation_channel) = self.activations.get(&activation_id).and_then(|a| a.channel) else {
                return false;
            };
            if channel.is_some_and(|first| first != activation_channel) { return false; }
            channel = Some(activation_channel);
        }
        channel.is_some()
    }
}
