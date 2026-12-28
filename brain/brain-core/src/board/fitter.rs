/// Pure-`Board` fit assembly:
/// 1. Local Call extension using each Call's `Activation.function` (zero `Thalamus` calls).
/// 2. New-Call fit assembly from stored full-stack `Edge.relation_matches` (each carrying its `Arc<Function>`).

use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHashSet};

use super::activation::Activation;
use super::board::Board;
use super::call_extension::CallExtension;
use super::edge::Edge;
use super::fit::Fit;
use crate::board::ActivationState;
use crate::core::Offset;
use crate::dictionary::Function;
use crate::types::*;

/// Deduplication key for candidate new-Call fits assembled during one batch.
type BestFitsMap = FxHashMap<(NeuronId, Vec<ActivationId>), Fit>;

impl Board {
    // ─────────────────────── Local Call Extension ────────────────────────────

    /// Find every eligible 1-neighbor `CallExtension` for `call_id` on its external edges in
    /// `self.activation_edges[&call_id]` (no walking, zero `Thalamus` calls).
    pub(super) fn find_call_extensions(&self, call_id: ActivationId) -> Vec<CallExtension> {

        // `call_id` must be a live interneuron Call; `function == None` only occurs on retired Calls aging off the board.
        let call = self.activations.get(&call_id).expect("find_call_extensions called with missing Call");
        assert_eq!(call.kind, NeuronKind::Inter, "find_call_extensions called on non-Call activation");
        let Some(function) = call.function.as_ref() else { return Vec::new(); };
        assert!(!function.is_empty(), "Call activation carries empty Function");

        // Gather `call_id`'s external edges and (for non-advancing functions) its already-covered phases.
        let Some(edge_ids) = self.activation_edges.get(&call_id) else { return Vec::new(); };
        if edge_ids.is_empty() { return Vec::new(); }
        let covered_phases = if function.is_advancing_cycle() {
            FxHashSet::default()
        }
        else {
            self.collect_covered_phases(call)
        };

        // Test every external edge of `call_id` and build `CallExtension` proposals directly.
        let mut extensions = Vec::new();
        for &edge_id in edge_ids {
            let edge = self.edges.get(&edge_id).expect("activation_edges references missing edge");
            self.test_boundary_edge(edge, call_id, call, function, &covered_phases, &mut extensions);
        }

        // Filter to eligible extensions and sort deterministically by `(neighbor_id, target_phase)` and `edge_id`.
        Self::finalize_call_extensions(&mut extensions);
        extensions
    }

    /// Gather all `PhaseId`s currently covered by `call`.
    fn collect_covered_phases(&self, call: &Activation) -> FxHashSet<PhaseId> {

        // Read each live covered child's `covered_by.phase_id` and include `call.phase_id`.
        let mut covered_phases: FxHashSet<PhaseId> = FxHashSet::default();
        for &child_id in &call.covers {
            if let Some(parent_state) = self.activations.get(&child_id).and_then(|a| a.covered_by) {
                covered_phases.insert(parent_state.phase_id);
            }
        }
        covered_phases.insert(call.phase_id);
        covered_phases
    }

    /// Test one external edge of `call_id` against the forward (and backward for non-advancing functions)
    /// boundary relations of `function`, recording matching edges directly onto `extensions`.
    fn test_boundary_edge(
        &self,
        edge: &Edge,
        call_id: ActivationId,
        call: &Activation,
        function: &Function,
        covered_phases: &FxHashSet<PhaseId>,
        extensions: &mut Vec<CallExtension>,
    ) {

        // Slice `edge` at `call_id`'s stack layer and verify the neighbor endpoint is uncovered and distinct.
        let Some((call_state, call_stack, neighbor_stack, offset, neighbor_id)) = edge.slice_for_call(call_id) else {
            return;
        };
        let is_blocked = neighbor_id == call_id
            || edge.top_a().activation_id == edge.top_b().activation_id
            || call.covers.contains(&neighbor_id)
            || self.activations.get(&neighbor_id).map_or(true, |a| a.covered_by.is_some());
        if is_blocked { return; }
        let Some(bead_idx) = function.find_phase_idx(call_state.phase_id) else { return; };
        let is_advancing = function.is_advancing_cycle();
        if is_advancing && (call_state.phase_id != call.phase_id || call_state.step != call.step) { return; }

        // Test the forward relation leaving `bead_idx` (`call -> neighbor`), then backward for non-advancing functions.
        Self::try_boundary_direction(
            edge.id,
            call_id,
            call,
            function,
            bead_idx,
            true,
            call_stack,
            neighbor_stack,
            &offset,
            neighbor_id,
            covered_phases,
            extensions,
        );
        if !is_advancing {
            Self::try_boundary_direction(
                edge.id,
                call_id,
                call,
                function,
                bead_idx,
                false,
                call_stack,
                neighbor_stack,
                &offset,
                neighbor_id,
                covered_phases,
                extensions,
            );
        }
    }

    /// Test one direction (`going_forward`) of `function` from `bead_idx` across `(call_stack, neighbor_stack, offset)`.
    #[allow(clippy::too_many_arguments)]
    fn try_boundary_direction(
        edge_id: EdgeId,
        call_id: ActivationId,
        call: &Activation,
        function: &Function,
        bead_idx: usize,
        going_forward: bool,
        call_stack: &[ActivationState],
        neighbor_stack: &[ActivationState],
        call_to_neighbor_offset: &Offset,
        neighbor_id: ActivationId,
        covered_phases: &FxHashSet<PhaseId>,
        extensions: &mut Vec<CallExtension>,
    ) {

        // Look up the adjacent relation and reject already-covered target phases on non-advancing functions.
        let Some(relation_idx) = function.adjacent_relation_idx(bead_idx, going_forward) else { return; };
        let (phase_a, phase_b) = function.relation_phases(relation_idx);
        let target_phase = if going_forward { phase_b } else { phase_a };
        if !function.is_advancing_cycle() && covered_phases.contains(&target_phase) { return; }

        // Score the relation directly against `(call_stack, neighbor_stack, call_to_neighbor_offset)`.
        let relation = &function.relations[relation_idx];
        let error = if going_forward {
            relation.match_oriented(call_stack, neighbor_stack, call_to_neighbor_offset)
        }
        else {
            relation.match_oriented(neighbor_stack, call_stack, &call_to_neighbor_offset.negated())
        };
        let Some(error) = error else { return; };
        Self::record_call_extension(
            call_id,
            call,
            function,
            neighbor_id,
            target_phase,
            edge_id,
            relation.relation_id,
            error,
            extensions,
        );
    }

    /// Record one matching boundary edge directly onto the `CallExtension` for `(neighbor_id, target_phase)`,
    /// creating it on first match or updating/appending its `matched_edges` in place.
    #[allow(clippy::too_many_arguments)]
    fn record_call_extension(
        call_id: ActivationId,
        call: &Activation,
        function: &Function,
        neighbor_id: ActivationId,
        target_phase: PhaseId,
        edge_id: EdgeId,
        relation_id: RelationId,
        error: f32,
        extensions: &mut Vec<CallExtension>,
    ) {

        // Merge into an existing `CallExtension` for `(neighbor_id, target_phase)` if one was already created.
        if let Some(extension) =
            extensions.iter_mut().find(|ext| ext.neighbor_id == neighbor_id && ext.target_phase == target_phase)
        {
            extension.add_or_replace_edge(edge_id, relation_id, error);
            return;
        }

        // Otherwise create a new 1-neighbor `CallExtension` proposal with this initial boundary edge.
        let lap = if function.is_advancing_cycle() {
            (call.stretch_count as usize / function.relations.len()) as u32
        }
        else {
            0
        };
        extensions.push(CallExtension {
            call_id,
            neighbor_id,
            target_phase,
            lap,
            matched_edges: vec![(edge_id, relation_id, error)],
        });
    }

    /// Filter `extensions` to eligible proposals and sort both `extensions` and each `matched_edges` deterministically.
    fn finalize_call_extensions(extensions: &mut Vec<CallExtension>) {

        // Keep only eligible extensions ordered by `(neighbor_id, target_phase)` with `edge_id`-sorted matched edges.
        extensions.retain(CallExtension::is_eligible);
        extensions.sort_by_key(|extension| (extension.neighbor_id, extension.target_phase));
        for extension in extensions.iter_mut() {
            extension.matched_edges.sort_by_key(|&(edge_id, _, _)| edge_id);
        }
    }

    // ─────────────────────── New-Call Fit Assembly ───────────────────────────

    /// Assemble all deduplicated eligible new-Call `Fit`s reachable from stored `relation_matches` on `edge_ids`.
    pub(super) fn assemble_fits_for_edges(
        &self,
        edge_ids: &[EdgeId],
        only_interneuron_id: Option<NeuronId>,
    ) -> Vec<Fit> {

        // Deduplicate new-Call fits by `(interneuron_id, sorted_activations)` and avoid redundant anchors.
        let mut best_by_key: BestFitsMap = FxHashMap::default();
        let mut checked_anchors: FxHashSet<(NeuronId, u16, EdgeId, bool)> = FxHashSet::default();
        for &edge_id in edge_ids {
            let Some(edge) = self.edges.get(&edge_id) else {
                continue;
            };
            self.assemble_fits_on_edge(edge, only_interneuron_id, &mut checked_anchors, &mut best_by_key);
        }
        best_by_key.into_values().collect()
    }

    /// Re-assemble invalidated new-Call fits purely from untouched `relation_matches` on `self.edges`.
    pub(super) fn reassemble_invalidated_fits(
        &self,
        invalidated: &[Fit],
        only_interneuron_id: Option<NeuronId>,
    ) -> Vec<Fit> {

        // Re-check untouched surviving edges for every invalidated new-Call fit.
        let mut best_by_key: BestFitsMap = FxHashMap::default();
        let mut checked_anchors: FxHashSet<(NeuronId, u16, EdgeId, bool)> = FxHashSet::default();
        for fit in invalidated {
            if only_interneuron_id.is_some_and(|only| only != fit.interneuron_id) {
                continue;
            }
            self.reassemble_surviving_new_fit(fit, &mut checked_anchors, &mut best_by_key);
        }
        best_by_key.into_values().collect()
    }

    /// Re-assemble new-Call fits ONLY for `fit.interneuron_id` on the untouched surviving edges of `fit`.
    fn reassemble_surviving_new_fit(
        &self,
        fit: &Fit,
        checked_anchors: &mut FxHashSet<(NeuronId, u16, EdgeId, bool)>,
        best_by_key: &mut BestFitsMap,
    ) {

        // Visit each matched edge whose original top endpoints remain unchanged and uncovered on the board.
        for &(edge_id, _, _) in &fit.matched_edges {
            let Some(edge) = self.edges.get(&edge_id) else {
                continue;
            };
            let top_a = edge.top_a().activation_id;
            let top_b = edge.top_b().activation_id;
            let tops_unchanged = fit.slots.iter().any(|&(id, _, _)| id == top_a)
                && fit.slots.iter().any(|&(id, _, _)| id == top_b);
            let tops_uncovered = self.activations.get(&top_a).map_or(false, |a| a.covered_by.is_none())
                && self.activations.get(&top_b).map_or(false, |b| b.covered_by.is_none());
            if !tops_unchanged || !tops_uncovered {
                continue;
            }
            self.assemble_fits_on_edge(edge, Some(fit.interneuron_id), checked_anchors, best_by_key);
        }
    }

    /// Assemble new-Call fits anchored on `edge`'s stored full-stack `relation_matches`.
    fn assemble_fits_on_edge(
        &self,
        edge: &Edge,
        only_interneuron_id: Option<NeuronId>,
        checked_anchors: &mut FxHashSet<(NeuronId, u16, EdgeId, bool)>,
        best_by_key: &mut BestFitsMap,
    ) {

        // Walk each precomputed full-stack `RelationMatch` on `edge`.
        for relation_match in &edge.relation_matches {
            if only_interneuron_id.is_some_and(|only| only != relation_match.interneuron_id) {
                continue;
            }
            self.try_anchor_new_call(edge, relation_match, checked_anchors, best_by_key);
        }
    }

    /// Try anchoring a brand-new Call fit on `(edge, relation_match)` after applying the O(1) edge-count gate.
    fn try_anchor_new_call(
        &self,
        edge: &Edge,
        relation_match: &RelationMatch,
        checked_anchors: &mut FxHashSet<(NeuronId, u16, EdgeId, bool)>,
        best_by_key: &mut BestFitsMap,
    ) {

        // Skip in O(1) when the function is empty or fewer than `floor(k/2) + 1` edges match it.
        let function = &relation_match.function;
        if function.is_empty() {
            return;
        }
        if self.matched_edge_count(relation_match.interneuron_id) <= (function.relations.len() as u32) / 2 {
            return;
        }
        let anchor_key = (
            relation_match.interneuron_id,
            relation_match.relation_idx,
            edge.id,
            relation_match.forward,
        );
        if !checked_anchors.insert(anchor_key) {
            return;
        }
        if let Some(fit) = self.fit_new_call_from_match(edge, relation_match) {
            Self::record_best_fit(best_by_key, fit);
        }
    }

    /// Keep the highest-savings (then fewest-misses) new-Call fit per `(interneuron_id, sorted_activations)`.
    fn record_best_fit(best_by_key: &mut BestFitsMap, fit: Fit) {

        // Build the deduplication key and replace only if `fit` strictly improves net savings or misses.
        let key = fit.dedup_key();
        let replace = match best_by_key.get(&key) {
            None => true,
            Some(old) => {
                fit.net_savings() > old.net_savings() + 1e-6
                    || ((fit.net_savings() - old.net_savings()).abs() <= 1e-6 && fit.misses < old.misses)
            }
        };
        if replace {
            best_by_key.insert(key, fit);
        }
    }

    /// Dispatch a full-stack anchor `RelationMatch` to the advancing-cycle fitter or motif/closed-shape fitter.
    fn fit_new_call_from_match(&self, edge: &Edge, anchor: &RelationMatch) -> Option<Fit> {

        // Orient the anchor edge endpoints according to `anchor.forward` and dispatch by function type.
        let top_a = edge.top_a().activation_id;
        let top_b = edge.top_b().activation_id;
        let (anchor_a, anchor_b) = if anchor.forward { (top_a, top_b) } else { (top_b, top_a) };
        if anchor.function.is_advancing_cycle() {
            return self.fit_advancing_cycle(anchor, anchor_a);
        }
        self.fit_motif_or_shape(edge.id, anchor, anchor_a, anchor_b)
    }

    /// Fit an open thread or closed spatial shape anchored on `(anchor_edge_id, anchor)`.
    fn fit_motif_or_shape(
        &self,
        anchor_edge_id: EdgeId,
        anchor: &RelationMatch,
        anchor_a: ActivationId,
        anchor_b: ActivationId,
    ) -> Option<Fit> {

        // Seed `placed`, `used`, and `matched_by_relation` with the anchor edge's two endpoints.
        let function = &anchor.function;
        let k = function.relations.len();
        let anchor_relation_idx = anchor.relation_idx as usize;
        let (b0, b1) = function.relation_beads(anchor_relation_idx);
        let (phase_a, phase_b) = function.relation_phases(anchor_relation_idx);
        let mut placed: Vec<Option<(ActivationId, PhaseId)>> = vec![None; function.bead_count()];
        let mut used: FxHashSet<ActivationId> = FxHashSet::default();
        placed[b0] = Some((anchor_a, phase_a));
        placed[b1] = Some((anchor_b, phase_b));
        used.insert(anchor_a);
        used.insert(anchor_b);
        let mut matched_by_relation: Vec<Option<(EdgeId, RelationId, f32)>> = vec![None; k];
        matched_by_relation[anchor_relation_idx] = Some((anchor_edge_id, anchor.relation_id, anchor.error));

        // Walk outward in both directions from the anchor, then check any remaining loop-closing edges.
        self.walk_motif_forward(anchor.interneuron_id, function, b1, &mut placed, &mut used, &mut matched_by_relation);
        self.walk_motif_backward(anchor.interneuron_id, function, b0, &mut placed, &mut used, &mut matched_by_relation);
        if function.is_closed_shape() {
            self.close_placed_loop_edges(anchor.interneuron_id, k, &placed, &mut matched_by_relation);
        }

        // Convert placed beads and matched relations into a scored `Fit`.
        let slots = Self::collect_placed_slots(&placed);
        let (matched_edges, matches, misses) = Self::score_motif_matches(k, matched_by_relation);
        let fit = Fit {
            interneuron_id: anchor.interneuron_id,
            function: Arc::clone(&anchor.function),
            same_channel: self.check_same_channel(&slots),
            slots,
            matched_edges,
            matches,
            misses,
        };
        if fit.is_eligible() { Some(fit) } else { None }
    }

    /// Collect ordered `(activation_id, phase_id, 0)` slots for every placed bead in a motif or closed shape.
    fn collect_placed_slots(placed: &[Option<(ActivationId, PhaseId)>]) -> Vec<(ActivationId, PhaseId, u32)> {

        // Emit one slot per placed bead in thread order with `lap = 0`.
        let mut slots = Vec::with_capacity(placed.len());
        for &entry in placed {
            if let Some((activation_id, phase_id)) = entry {
                slots.push((activation_id, phase_id, 0));
            }
        }
        slots
    }

    /// Tally matched edges and `(matches, misses)` scores for a `k`-relation motif or closed shape.
    fn score_motif_matches(
        k: usize,
        matched_by_relation: Vec<Option<(EdgeId, RelationId, f32)>>,
    ) -> (Vec<(EdgeId, RelationId, f32)>, f32, f32) {

        // Credit `1 - error` and charge `error` on hits; charge `1.0` for every unmatched relation.
        let mut matched_edges = Vec::new();
        let mut matches = 0.0f32;
        let mut sum_error = 0.0f32;
        for matched in matched_by_relation {
            if let Some((edge_id, relation_id, error)) = matched {
                matched_edges.push((edge_id, relation_id, error));
                matches += 1.0 - error;
                sum_error += error;
            }
        }
        let unmatched = k.saturating_sub(matched_edges.len()) as f32;
        (matched_edges, matches, sum_error + unmatched)
    }

    /// Walk forward along `function` starting at `start_bead`, placing uncovered neighbors.
    fn walk_motif_forward(
        &self,
        interneuron_id: NeuronId,
        function: &Function,
        start_bead: usize,
        placed: &mut [Option<(ActivationId, PhaseId)>],
        used: &mut FxHashSet<ActivationId>,
        matched_by_relation: &mut [Option<(EdgeId, RelationId, f32)>],
    ) {

        // Step forward up to `k - 1` relations, stopping at the first gap or already-placed bead.
        let k = function.relations.len();
        let mut cur = start_bead;
        for _ in 1..k {
            let Some((relation_idx, next)) = function.next_step_indices(cur, true) else {
                break;
            };
            let Some((cur_id, _)) = placed[cur] else {
                break;
            };
            if let Some((target_id, _)) = placed[next] {
                matched_by_relation[relation_idx] = matched_by_relation[relation_idx]
                    .or_else(|| self.find_best_edge_between(cur_id, target_id, interneuron_id, relation_idx as u16));
                break;
            }
            let Some((edge_id, next_id, relation_id, next_phase, error)) =
                self.find_best_matching_edge(cur_id, interneuron_id, relation_idx as u16, true, function, used)
            else {
                break;
            };
            placed[next] = Some((next_id, next_phase));
            used.insert(next_id);
            matched_by_relation[relation_idx] = Some((edge_id, relation_id, error));
            cur = next;
        }
    }

    /// Walk backward along `function` starting at `start_bead`, placing uncovered neighbors.
    fn walk_motif_backward(
        &self,
        interneuron_id: NeuronId,
        function: &Function,
        start_bead: usize,
        placed: &mut [Option<(ActivationId, PhaseId)>],
        used: &mut FxHashSet<ActivationId>,
        matched_by_relation: &mut [Option<(EdgeId, RelationId, f32)>],
    ) {

        // Step backward up to `k - 1` relations, stopping at an already-matched relation, gap, or placed bead.
        let k = function.relations.len();
        let mut cur = start_bead;
        for _ in 1..k {
            let Some((relation_idx, prev)) = function.next_step_indices(cur, false) else {
                break;
            };
            if matched_by_relation[relation_idx].is_some() {
                break;
            }
            let Some((cur_id, _)) = placed[cur] else {
                break;
            };
            if let Some((prev_id, _)) = placed[prev] {
                matched_by_relation[relation_idx] =
                    self.find_best_edge_between(prev_id, cur_id, interneuron_id, relation_idx as u16);
                break;
            }
            let Some((edge_id, prev_id, relation_id, prev_phase, error)) =
                self.find_best_matching_edge(cur_id, interneuron_id, relation_idx as u16, false, function, used)
            else {
                break;
            };
            placed[prev] = Some((prev_id, prev_phase));
            used.insert(prev_id);
            matched_by_relation[relation_idx] = Some((edge_id, relation_id, error));
            cur = prev;
        }
    }

    /// Check any remaining unmatched closed-shape relation whose both endpoints were placed.
    fn close_placed_loop_edges(
        &self,
        interneuron_id: NeuronId,
        k: usize,
        placed: &[Option<(ActivationId, PhaseId)>],
        matched_by_relation: &mut [Option<(EdgeId, RelationId, f32)>],
    ) {

        // Fill in closing edges between adjacent placed beads around the loop.
        for idx in 0..k {
            if matched_by_relation[idx].is_some() {
                continue;
            }
            if let (Some((u, _)), Some((v, _))) = (placed[idx], placed[(idx + 1) % k]) {
                matched_by_relation[idx] = self.find_best_edge_between(u, v, interneuron_id, idx as u16);
            }
        }
    }

    /// Fit an advancing cycle by rewinding to the streak start, walking forward cyclically, and scoring strict majority.
    fn fit_advancing_cycle(&self, anchor: &RelationMatch, anchor_a: ActivationId) -> Option<Fit> {

        // Rewind to the earliest uncovered bead of the streak, then walk forward cyclically.
        let function = &anchor.function;
        let k = function.relations.len();
        let (start_id, start_bead, start_phase) = self.rewind_advancing_cycle(anchor, anchor_a);
        let (slots, matched_edges) =
            self.walk_advancing_cycle(anchor.interneuron_id, function, start_id, start_bead, start_phase);

        // Sum hit/error scores and charge `1.0` per unmatched relation if fewer than one full lap matched.
        let mut matches = 0.0f32;
        let mut sum_error = 0.0f32;
        for &(_, _, error) in &matched_edges {
            matches += 1.0 - error;
            sum_error += error;
        }
        let unmatched = k.saturating_sub(matched_edges.len()) as f32;
        let fit = Fit {
            interneuron_id: anchor.interneuron_id,
            function: Arc::clone(&anchor.function),
            same_channel: self.check_same_channel(&slots),
            slots,
            matched_edges,
            matches,
            misses: sum_error + unmatched,
        };
        if fit.is_eligible() { Some(fit) } else { None }
    }

    /// Rewind backward from `(anchor_a, anchor.relation_idx)` to the earliest uncovered activation of an advancing cycle.
    fn rewind_advancing_cycle(
        &self,
        anchor: &RelationMatch,
        anchor_a: ActivationId,
    ) -> (ActivationId, usize, PhaseId) {

        // Step backward along matching uncovered edges so `lap = 0` always begins at the start of the streak.
        let function = &anchor.function;
        let k = function.relations.len();
        let mut start_id = anchor_a;
        let mut start_bead = anchor.relation_idx as usize;
        let mut start_phase = function.relation_phases(start_bead).0;
        let mut seen: FxHashSet<ActivationId> = FxHashSet::default();
        seen.insert(start_id);
        for _ in 0..(MAX_LAPS as usize * k) {
            let prev_bead = (start_bead + k - 1) % k;
            let Some((_, prev_id, _, prev_phase, _)) = self.find_best_matching_edge(
                start_id,
                anchor.interneuron_id,
                prev_bead as u16,
                false,
                function,
                &seen,
            ) else {
                break;
            };
            start_id = prev_id;
            start_bead = prev_bead;
            start_phase = prev_phase;
            seen.insert(start_id);
        }
        (start_id, start_bead, start_phase)
    }

    /// Walk forward cyclically from `(start_activation_id, start_bead, start_phase)` collecting slots and matched edges.
    fn walk_advancing_cycle(
        &self,
        interneuron_id: NeuronId,
        function: &Function,
        start_activation_id: ActivationId,
        start_bead: usize,
        start_phase: PhaseId,
    ) -> (Vec<(ActivationId, PhaseId, u32)>, Vec<(EdgeId, RelationId, f32)>) {

        // Step forward assigning `lap = (step_count / k) as u32` until no matching uncovered edge remains.
        let k = function.relations.len();
        let mut used: FxHashSet<ActivationId> = FxHashSet::default();
        used.insert(start_activation_id);
        let mut slots = vec![(start_activation_id, start_phase, 0)];
        let mut matched_edges = Vec::new();
        let mut cur_id = start_activation_id;
        let mut cur_bead = start_bead;
        let mut step_count = 0usize;
        for _ in 0..(MAX_LAPS as usize * k) {
            let Some((edge_id, next_id, relation_id, next_phase, error)) = self.find_best_matching_edge(
                cur_id,
                interneuron_id,
                cur_bead as u16,
                true,
                function,
                &used,
            ) else {
                break;
            };
            used.insert(next_id);
            matched_edges.push((edge_id, relation_id, error));
            step_count += 1;
            cur_bead = (cur_bead + 1) % k;
            slots.push((next_id, next_phase, (step_count / k) as u32));
            cur_id = next_id;
        }
        (slots, matched_edges)
    }

    // ─────────────────────── Shared Board Matching Helpers ───────────────────

    /// Check if all activations in `slots` come from the same single base channel.
    fn check_same_channel(&self, slots: &[(ActivationId, PhaseId, u32)]) -> bool {

        // Compare each slot's base channel against the first slot's channel (`None` fails immediately).
        let mut channel: Option<ChannelId> = None;
        for &(activation_id, _, _) in slots {
            let Some(slot_channel) = self.activations.get(&activation_id).and_then(|a| a.channel) else {
                return false;
            };
            if channel.is_some_and(|first| first != slot_channel) {
                return false;
            }
            channel = Some(slot_channel);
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
            let Some(edge) = self.edges.get(&edge_id) else {
                continue;
            };
            let Some((other_activation_id, relation_id, next_phase, error)) =
                edge.match_step(from_activation_id, interneuron_id, relation_idx, going_forward, function)
            else {
                continue;
            };
            let is_blocked = exclude.contains(&other_activation_id)
                || self.activations.get(&other_activation_id).map_or(true, |a| a.covered_by.is_some());
            if is_blocked {
                continue;
            }
            if Self::is_better_edge(error, edge_id, best.map(|(id, _, _, _, err)| (id, err))) {
                best = Some((edge_id, other_activation_id, relation_id, next_phase, error));
            }
        }
        best
    }

    /// Find the lowest-error active edge directly connecting already-placed beads `u_activation_id`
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
            let Some(edge) = self.edges.get(&edge_id) else {
                continue;
            };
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
