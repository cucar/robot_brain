/// Recognition Phase 3 (`Board` new-Call election & placement):
/// Store incoming Phase-2 `edge_matches`, assemble candidate new-Call `Fit`s directly into an
/// ephemeral `FitIndex` via one unified bidirectional walker, and greedily elect and place
/// non-overlapping Calls on `Board`.

use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHashSet};

use super::board::Board;
use super::edge::Edge;
use super::fit::Fit;
use super::fit_index::FitIndex;
use crate::board::{Activation, ActivationState, AppliedFit};
use crate::core::{ActivationDimensions, EdgeSnapshot};
use crate::dictionary::Function;
use crate::types::*;

/// Map of `(phase_number, lap)` -> `(ActivationId, PhaseId)` placed during one fit walk.
type PlacedPhases = FxHashMap<(usize, i32), (ActivationId, PhaseId)>;

/// Map of `(relation_idx, relation_lap)` -> `(EdgeId, RelationId, error)` matched during one fit walk.
type MatchedRelations = FxHashMap<(usize, i32), (EdgeId, RelationId, f32)>;

impl Board {
    // ─────────────────────── Phase 3 Entry & Greedy Cover ────────────────────

    /// Phase 3 of recognition: store incoming full-stack `edge_matches`, assemble candidate new-Call
    /// fits into an ephemeral `FitIndex`, and greedily elect and place all non-overlapping winners.
    pub fn elect_new_calls(
        &mut self,
        edge_matches: Vec<(EdgeId, Vec<RelationMatch>)>,
        only_interneuron_id: Option<NeuronId>,
    ) -> Vec<AppliedFit> {

        // Skip immediately when Phase 2 produced no matched frontier edges.
        if edge_matches.is_empty() { return Vec::new(); }

        // Store incoming edge matches on the board and assemble eligible new-Call fits into `fit_index`.
        let updated_ids = self.apply_incoming_edge_matches(edge_matches, only_interneuron_id);
        let mut fit_index = FitIndex::default();
        self.assemble_fits_for_edges(&updated_ids, only_interneuron_id, &mut fit_index);

        // Pop the highest-priority fit, place its new Call, and prune/reassemble overlapping fits.
        let mut applied = Vec::new();
        while let Some(fit) = fit_index.pop_best() {

            // Verify in debug builds that every matched edge is active and every target activation is uncovered.
            #[cfg(debug_assertions)]
            self.debug_assert_fit_valid(&fit);

            // Place the winning new Call on the board and record its receipt for Phase 4 observation syncing.
            let covered_ids: Vec<ActivationId> = fit.covers.iter().map(|&(id, _, _)| id).collect();
            applied.push(self.apply_new_fit(fit));

            // Remove remaining fits sharing a covered activation and re-assemble any surviving partial fits.
            let invalidated = fit_index.remove_affected(&covered_ids);
            self.reassemble_invalidated_fits(&invalidated, &mut fit_index);
        }
        applied
    }

    /// Attach incoming `edge_matches` onto their edges and return the updated `EdgeId`s.
    fn apply_incoming_edge_matches(
        &mut self,
        edge_matches: Vec<(EdgeId, Vec<RelationMatch>)>,
        only_interneuron_id: Option<NeuronId>,
    ) -> Vec<EdgeId> {

        // Merge matches for `only_interneuron_id` on edges that already carry other functions' matches; replace otherwise.
        let mut updated_ids = Vec::with_capacity(edge_matches.len());
        for (edge_id, matches) in edge_matches {
            let has_existing = self.edges.get(&edge_id).map_or(false, |edge| !edge.relation_matches.is_empty());
            if let Some(interneuron_id) = only_interneuron_id.filter(|_| has_existing) {
                self.replace_interneuron_edge_matches(edge_id, interneuron_id, matches);
            }
            else {
                self.set_edge_matches(edge_id, matches);
            }
            updated_ids.push(edge_id);
        }
        updated_ids
    }

    /// Assemble all eligible new-Call `Fit`s reachable from stored `relation_matches` on `edge_ids`
    /// and insert them directly into `fit_index`.
    fn assemble_fits_for_edges(
        &self,
        edge_ids: &[EdgeId],
        only_interneuron_id: Option<NeuronId>,
        fit_index: &mut FitIndex,
    ) {

        // Track checked `(interneuron_id, relation_idx, edge_id, forward)` anchors to avoid redundant walks.
        let mut checked_anchors: FxHashSet<(NeuronId, u16, EdgeId, bool)> = FxHashSet::default();
        for &edge_id in edge_ids {
            let Some(edge) = self.edges.get(&edge_id) else { continue; };
            self.assemble_fits_on_edge(edge, only_interneuron_id, &mut checked_anchors, fit_index);
        }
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
            self.cover_new_call(fit.interneuron_id, fit.function, &fit.covers, &matched_edge_ids);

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
        covered_activations: &[(ActivationId, PhaseId, i32 /* lap */)],
        matched_edge_ids: &[EdgeId],
    ) -> (ActivationId, Vec<EdgeSnapshot>, Vec<(EdgeId, ActivationId)>) {

        // Compute aggregate Call metadata, tip position/phase/lap, height, and allocate the Call activation.
        let (activation_dimensions, tip_idx, strong, max_child_height) =
            self.compute_new_call_metadata(covered_activations);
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

        // Insert the Call activation (owning `function` moved from its `Fit`) and file it under its tip frame.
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
            covers: covered_activations.to_vec(),
            past_tips: Vec::new(),
            covered_by: None,
            covered_frame: None,
            observation_id: None,
        };
        self.activations.insert(call_id, call_activation);
        self.push_call_to_frame(call_id, tip_frame);

        // Remove matched edges, mark covered children, and absorb or lift remaining neighbor edges.
        self.remove_edges(matched_edge_ids);
        let state_by_activation_id = self.mark_new_call_children(call_id, neuron_id, covered_activations);
        let touching = self.collect_touching_edges(covered_activations);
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
        match (a_state, b_state) {
            (Some(sa), Some(sb)) => {
                edge.a_stack.push(sa);
                edge.b_stack.push(sb);
                absorbed.push(edge.snapshot());
                if let Some(removed) = self.edges.remove(&edge_id) {
                    self.unindex_edge_stacks(&removed);
                }
            }
            (Some(sa), None) => {
                edge.a_stack.push(sa);
                self.activation_edges.entry(call_id).or_default().push(edge_id);
                lifted_peers.extend(edge.b_stack.iter().map(|state| (edge_id, state.activation_id)));
            }
            (None, Some(sb)) => {
                edge.b_stack.push(sb);
                self.activation_edges.entry(call_id).or_default().push(edge_id);
                lifted_peers.extend(edge.a_stack.iter().map(|state| (edge_id, state.activation_id)));
            }
            (None, None) => {}
        }
    }

    /// Re-assemble invalidated new-Call fits purely from untouched `relation_matches` on `self.edges`,
    /// inserting any surviving partial fits directly back into `fit_index`.
    fn reassemble_invalidated_fits(&self, invalidated: &[Fit], fit_index: &mut FitIndex) {

        // Re-check untouched surviving edges for every invalidated new-Call fit.
        let mut checked_anchors: FxHashSet<(NeuronId, u16, EdgeId, bool)> = FxHashSet::default();
        for fit in invalidated {
            self.reassemble_surviving_new_fit(fit, &mut checked_anchors, fit_index);
        }
    }

    /// Re-assemble new-Call fits ONLY for `fit.interneuron_id` on the untouched surviving edges of `fit`.
    fn reassemble_surviving_new_fit(
        &self,
        fit: &Fit,
        checked_anchors: &mut FxHashSet<(NeuronId, u16, EdgeId, bool)>,
        fit_index: &mut FitIndex,
    ) {

        // Visit each matched edge whose original top activations remain unchanged and uncovered on the board.
        for &(edge_id, _, _) in &fit.matched_edges {
            let Some(edge) = self.edges.get(&edge_id) else { continue; };
            let top_a = edge.top_a().activation_id;
            let top_b = edge.top_b().activation_id;
            let tops_unchanged = fit.covers.iter().any(|&(id, _, _)| id == top_a)
                && fit.covers.iter().any(|&(id, _, _)| id == top_b);
            let tops_uncovered = self.activations.get(&top_a).map_or(false, |a| a.covered_by.is_none())
                && self.activations.get(&top_b).map_or(false, |b| b.covered_by.is_none());
            if !tops_unchanged || !tops_uncovered { continue; }
            self.assemble_fits_on_edge(edge, Some(fit.interneuron_id), checked_anchors, fit_index);
        }
    }

    // ─────────────────────── Unified Bidirectional Fit Assembly ──────────────

    /// Assemble new-Call fits anchored on `edge`'s stored full-stack `relation_matches`.
    fn assemble_fits_on_edge(
        &self,
        edge: &Edge,
        only_interneuron_id: Option<NeuronId>,
        checked_anchors: &mut FxHashSet<(NeuronId, u16, EdgeId, bool)>,
        fit_index: &mut FitIndex,
    ) {

        // Walk each precomputed full-stack `RelationMatch` on `edge`.
        for relation_match in &edge.relation_matches {
            if only_interneuron_id.is_some_and(|only| only != relation_match.interneuron_id) { continue; }
            self.try_anchor_new_call(edge, relation_match, checked_anchors, fit_index);
        }
    }

    /// Try anchoring a brand-new Call fit on `(edge, relation_match)` after checking the O(1) matched-edge count.
    fn try_anchor_new_call(
        &self,
        edge: &Edge,
        relation_match: &RelationMatch,
        checked_anchors: &mut FxHashSet<(NeuronId, u16, EdgeId, bool)>,
        fit_index: &mut FitIndex,
    ) {

        // Skip in O(1) when the function is empty or fewer than `floor(k/2) + 1` edges match it.
        let function = &relation_match.function;
        if function.is_empty() { return; }
        if self.matched_edge_count(relation_match.interneuron_id) <= (function.relations.len() as u32) / 2 { return; }
        let anchor_key = (
            relation_match.interneuron_id,
            relation_match.relation_idx,
            edge.id,
            relation_match.forward,
        );
        if !checked_anchors.insert(anchor_key) { return; }
        if let Some(fit) = self.fit_new_call_from_match(edge, relation_match) {
            fit_index.insert(fit);
        }
    }

    /// Assemble one candidate `Fit` for any function type (open thread, closed shape, or advancing cycle)
    /// by seeding `(edge, anchor)` and walking outward in both directions via `Function::step_phase_position`.
    fn fit_new_call_from_match(&self, edge: &Edge, anchor: &RelationMatch) -> Option<Fit> {

        // Orient the anchor edge's two top activations and seed their `(phase_number, lap)` entries.
        let function = &anchor.function;
        let k = function.relations.len();
        let anchor_relation_idx = anchor.relation_idx as usize;
        let top_a = edge.top_a().activation_id;
        let top_b = edge.top_b().activation_id;
        let (anchor_a, anchor_b) = if anchor.forward { (top_a, top_b) } else { (top_b, top_a) };
        let (p0, p1) = function.relation_beads(anchor_relation_idx);
        let (phase_a, phase_b) = function.relation_phases(anchor_relation_idx);
        let lap_a = 0i32;
        let lap_b = if function.is_advancing_cycle() && anchor_relation_idx + 1 == k { 1 } else { 0 };
        let mut placed: PlacedPhases = FxHashMap::default();
        placed.insert((p0, lap_a), (anchor_a, phase_a));
        placed.insert((p1, lap_b), (anchor_b, phase_b));
        let mut used: FxHashSet<ActivationId> = FxHashSet::default();
        used.insert(anchor_a);
        used.insert(anchor_b);
        let mut matched: MatchedRelations = FxHashMap::default();
        matched.insert((anchor_relation_idx, lap_a), (edge.id, anchor.relation_id, anchor.error));

        // Walk forward from `(anchor_b, p1, lap_b)` and backward from `(anchor_a, p0, lap_a)`.
        self.walk_fit_direction(
            anchor.interneuron_id,
            function,
            (anchor_b, p1, lap_b),
            true,
            &mut placed,
            &mut used,
            &mut matched,
        );
        self.walk_fit_direction(
            anchor.interneuron_id,
            function,
            (anchor_a, p0, lap_a),
            false,
            &mut placed,
            &mut used,
            &mut matched,
        );

        // Normalize laps to start at 0, order covers and matched edges canonically, and score strict majority.
        let covers = Self::finalize_walk_covers(placed);
        let matched_edges = Self::finalize_walk_edges(matched);
        self.build_fit(anchor.interneuron_id, Arc::clone(&anchor.function), covers, matched_edges)
    }

    /// Walk along `function` in `going_forward` direction from `(start_id, start_phase_number, start_lap)`,
    /// placing uncovered neighbors and closing onto any already-placed `(phase_number, lap)`.
    #[allow(clippy::too_many_arguments)]
    fn walk_fit_direction(
        &self,
        interneuron_id: NeuronId,
        function: &Function,
        start: (ActivationId, usize, i32),
        going_forward: bool,
        placed: &mut PlacedPhases,
        used: &mut FxHashSet<ActivationId>,
        matched: &mut MatchedRelations,
    ) {

        // Step up to `MAX_LAPS * k` relations using `step_phase_position` (threads/shapes stop naturally in `<= k - 1`).
        let max_steps = MAX_LAPS as usize * function.relations.len();
        let (mut cur_id, mut cur_phase_number, mut cur_lap) = start;
        for _ in 0..max_steps {

            // Advance one relation in `going_forward` direction; stop past open-thread ends or already-matched relations.
            let Some((relation_idx, next_phase_number, next_phase, next_lap)) =
                function.step_phase_position(cur_phase_number, cur_lap, going_forward)
            else {
                break;
            };
            let relation_lap = if going_forward { cur_lap } else { next_lap };
            if matched.contains_key(&(relation_idx, relation_lap)) { break; }

            // If `(next_phase_number, next_lap)` is already placed (closed shape closing), check the direct edge and stop.
            if let Some(&(other_id, _)) = placed.get(&(next_phase_number, next_lap)) {
                self.try_close_placed_edge(
                    cur_id,
                    other_id,
                    going_forward,
                    interneuron_id,
                    relation_idx,
                    relation_lap,
                    matched,
                );
                break;
            }

            // Otherwise pick the best matching uncovered neighbor edge, place it, and continue stepping.
            let Some((edge_id, next_id, relation_id, _, error)) = self.find_best_matching_edge(
                cur_id,
                interneuron_id,
                relation_idx as u16,
                going_forward,
                function,
                used,
            ) else {
                break;
            };
            placed.insert((next_phase_number, next_lap), (next_id, next_phase));
            used.insert(next_id);
            matched.insert((relation_idx, relation_lap), (edge_id, relation_id, error));
            cur_id = next_id;
            cur_phase_number = next_phase_number;
            cur_lap = next_lap;
        }
    }

    /// Record the closing edge between `cur_id` and already-placed `other_id` if a matching edge exists on the board.
    #[allow(clippy::too_many_arguments)]
    fn try_close_placed_edge(
        &self,
        cur_id: ActivationId,
        other_id: ActivationId,
        going_forward: bool,
        interneuron_id: NeuronId,
        relation_idx: usize,
        relation_lap: i32,
        matched: &mut MatchedRelations,
    ) {

        // Orient `(u, v)` along the relation direction and record the best direct edge match if present.
        let (u, v) = if going_forward { (cur_id, other_id) } else { (other_id, cur_id) };
        if let Some(hit) = self.find_best_edge_between(u, v, interneuron_id, relation_idx as u16) {
            matched.insert((relation_idx, relation_lap), hit);
        }
    }

    /// Sort placed `(phase_number, lap)` entries canonically by `(lap, phase_number)` and normalize `min_lap` to `0`.
    fn finalize_walk_covers(placed: PlacedPhases) -> Vec<(ActivationId, PhaseId, i32)> {

        // Sort by `(lap, phase_number)` so threads/shapes follow `0..k` and advancing cycles follow streak order.
        let mut entries: Vec<((i32, usize), ActivationId, PhaseId)> = placed
            .into_iter()
            .map(|((phase_number, lap), (activation_id, phase_id))| ((lap, phase_number), activation_id, phase_id))
            .collect();
        entries.sort_unstable_by_key(|&(order, _, _)| order);
        let min_lap = entries.first().map_or(0, |&((lap, _), _, _)| lap);
        entries
            .into_iter()
            .map(|((lap, _), activation_id, phase_id)| (activation_id, phase_id, lap - min_lap))
            .collect()
    }

    /// Sort matched relations canonically by `(relation_lap, relation_idx)` and return `(EdgeId, RelationId, error)`s.
    fn finalize_walk_edges(matched: MatchedRelations) -> Vec<(EdgeId, RelationId, f32)> {

        // Order matched edges deterministically along lap then relation order.
        let mut entries: Vec<((i32, usize), (EdgeId, RelationId, f32))> = matched
            .into_iter()
            .map(|((relation_idx, relation_lap), hit)| ((relation_lap, relation_idx), hit))
            .collect();
        entries.sort_unstable_by_key(|&(order, _)| order);
        entries.into_iter().map(|(_, hit)| hit).collect()
    }

    // ─────────────────────── Shared Fit Scoring & Edge Helpers ───────────────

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

    /// Find the lowest-error active edge leaving `from_activation_id` matching
    /// `(interneuron_id, relation_idx, going_forward)` to an uncovered activation not in `exclude`.
    fn find_best_matching_edge(
        &self,
        from_activation_id: ActivationId,
        interneuron_id: NeuronId,
        relation_idx: u16,
        going_forward: bool,
        function: &Function,
        exclude: &FxHashSet<ActivationId>,
    ) -> Option<(EdgeId, ActivationId, RelationId, PhaseId, f32)> {

        // Scan edges touching `from_activation_id` using their stored full-stack `relation_matches`.
        let edge_ids = self.activation_edges.get(&from_activation_id)?;
        let mut best: Option<(EdgeId, ActivationId, RelationId, PhaseId, f32)> = None;
        for &edge_id in edge_ids {
            let Some(edge) = self.edges.get(&edge_id) else { continue; };
            let Some((other_activation_id, relation_id, next_phase, error)) =
                edge.match_step(from_activation_id, interneuron_id, relation_idx, going_forward, function)
            else {
                continue;
            };
            let is_blocked = exclude.contains(&other_activation_id)
                || self.activations.get(&other_activation_id).map_or(true, |a| a.covered_by.is_some());
            if is_blocked { continue; }
            if Self::is_better_edge(error, edge_id, best.map(|(id, _, _, _, err)| (id, err))) {
                best = Some((edge_id, other_activation_id, relation_id, next_phase, error));
            }
        }
        best
    }

    /// Find the lowest-error active edge directly connecting already-placed phases `u_activation_id`
    /// and `v_activation_id` for `(interneuron_id, relation_idx)`.
    fn find_best_edge_between(
        &self,
        u_activation_id: ActivationId,
        v_activation_id: ActivationId,
        interneuron_id: NeuronId,
        relation_idx: u16,
    ) -> Option<(EdgeId, RelationId, f32)> {

        // Scan active edges on `u_activation_id` for the lowest-error stored match ending on `v_activation_id`.
        let edge_ids = self.activation_edges.get(&u_activation_id)?;
        let mut best: Option<(EdgeId, RelationId, f32)> = None;
        for &edge_id in edge_ids {
            let Some(edge) = self.edges.get(&edge_id) else { continue; };
            let Some((relation_id, error)) =
                edge.match_between(u_activation_id, v_activation_id, interneuron_id, relation_idx)
            else {
                continue;
            };
            if Self::is_better_edge(error, edge_id, best.map(|(id, _, err)| (id, err))) {
                best = Some((edge_id, relation_id, error));
            }
        }
        best
    }

    /// Whether `(error, edge_id)` beats the current `best` `(best_id, best_error)` (lower error, then lower `EdgeId`).
    #[inline]
    fn is_better_edge(error: f32, edge_id: EdgeId, best: Option<(EdgeId, f32)>) -> bool {
        match best {
            None => true,
            Some((best_id, best_err)) => error < best_err - 1e-6 || ((error - best_err).abs() <= 1e-6 && edge_id < best_id),
        }
    }
}
