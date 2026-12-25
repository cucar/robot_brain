/// Pure-`Board` fit assembly from stored per-edge `RelationMatch`es (zero `Thalamus` dependency).

use rustc_hash::{FxHashMap, FxHashSet};

use super::activation::Activation;
use super::board::Board;
use super::edge::Edge;
use super::fit::Fit;
use crate::types::*;

/// Deduplication key for candidate fits assembled during one batch.
type BestFitsMap = FxHashMap<(NeuronId, Option<ActivationId>, Vec<ActivationId>), Fit>;

/// Best first extension step discovered touching an existing Call on the board:
/// `(edge_id, relation_match, other_activation_id, target_bead_idx, target_phase)`.
type ExtensionStart = (EdgeId, RelationMatch, ActivationId, usize, PhaseId);

/// Keep the highest-savings (then fewest-misses) fit per `(interneuron_id, extend_call, sorted_activations)`.
fn record_best_fit(best_by_key: &mut BestFitsMap, fit: Fit) {

    // Build the deduplication key and replace only if `fit` strictly improves net savings or misses.
    let mut activations: Vec<ActivationId> = fit.slots.iter().map(|&(a, _, _)| a).collect();
    activations.sort_unstable();
    let key = (fit.interneuron_id, fit.extend_call, activations);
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

/// Whether `(error, edge_id)` beats the current `best` `(best_id, best_error)` (lower error, then lower `EdgeId`).
#[inline]
fn is_better_edge(error: f32, edge_id: EdgeId, best: Option<(EdgeId, f32)>) -> bool {
    match best {
        None => true,
        Some((best_id, best_err)) => error < best_err - 1e-6 || ((error - best_err).abs() <= 1e-6 && edge_id < best_id),
    }
}

/// Bead indices `(a_idx, b_idx)` connected by relation `relation_idx` in a `k`-relation function.
#[inline]
fn relation_beads(relation_idx: usize, k: usize, is_cycle: bool) -> (usize, usize) {
    if is_cycle {
        (relation_idx, (relation_idx + 1) % k)
    } else {
        (relation_idx, relation_idx + 1)
    }
}

/// Next `(relation_idx, next_bead_idx)` when stepping from `cur_bead` in `going_forward` direction.
fn next_step_indices(k: usize, is_cycle: bool, cur_bead: usize, going_forward: bool) -> Option<(usize, usize)> {

    // Forward steps use `relations[cur_bead] -> next_bead`; backward steps use `relations[prev] -> prev`.
    if going_forward && !is_cycle && cur_bead >= k {
        return None;
    }
    if going_forward {
        let next_bead = if is_cycle { (cur_bead + 1) % k } else { cur_bead + 1 };
        return Some((cur_bead, next_bead));
    }
    if cur_bead > 0 {
        return Some((cur_bead - 1, cur_bead - 1));
    }
    if is_cycle {
        return Some((k - 1, k - 1));
    }
    None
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

/// Match `edge` along `(interneuron_id, target_relation_idx, going_forward)` starting from `from_activation_id`.
/// Returns `(other_activation_id, relation_id, next_phase, error)` for the lowest-error matching entry.
fn match_edge_step(
    edge: &Edge,
    from_activation_id: ActivationId,
    interneuron_id: NeuronId,
    target_relation_idx: u16,
    going_forward: bool,
) -> Option<(ActivationId, RelationId, PhaseId, f32)> {

    // Determine which stored endpoint of `edge` holds `from_activation_id`.
    let top_a = edge.top_a().activation_id;
    let top_b = edge.top_b().activation_id;
    let on_a = top_a == from_activation_id;
    if !on_a && top_b != from_activation_id {
        return None;
    }
    let other_activation_id = if on_a { top_b } else { top_a };

    // Scan `edge.relation_matches` for the lowest-error full-stack match in the requested direction.
    let mut best: Option<(RelationId, PhaseId, f32)> = None;
    for relation_match in &edge.relation_matches {
        let is_target = relation_match.extend_call.is_none()
            && relation_match.interneuron_id == interneuron_id
            && relation_match.relation_idx == target_relation_idx
            && ((relation_match.forward == going_forward) == on_a);
        if !is_target {
            continue;
        }
        let next_phase = if going_forward { relation_match.phase_b } else { relation_match.phase_a };
        if best.map_or(true, |(_, _, best_err)| relation_match.error < best_err - 1e-6) {
            best = Some((relation_match.relation_id, next_phase, relation_match.error));
        }
    }
    best.map(|(relation_id, next_phase, error)| (other_activation_id, relation_id, next_phase, error))
}

/// Match `edge` directly between already-placed `u_activation_id` and `v_activation_id` for
/// `(interneuron_id, target_relation_idx)`.
fn match_edge_between(
    edge: &Edge,
    u_activation_id: ActivationId,
    v_activation_id: ActivationId,
    interneuron_id: NeuronId,
    target_relation_idx: u16,
) -> Option<(RelationId, f32)> {

    // Require `edge`'s top endpoints to connect `u_activation_id` and `v_activation_id` in either order.
    let top_a = edge.top_a().activation_id;
    let top_b = edge.top_b().activation_id;
    let forward_order = top_a == u_activation_id && top_b == v_activation_id;
    let reverse_order = top_b == u_activation_id && top_a == v_activation_id;
    if !forward_order && !reverse_order {
        return None;
    }

    // Find the lowest-error matching full-stack `RelationMatch` oriented `u -> v`.
    let mut best: Option<(RelationId, f32)> = None;
    for relation_match in &edge.relation_matches {
        let is_target = relation_match.extend_call.is_none()
            && relation_match.interneuron_id == interneuron_id
            && relation_match.relation_idx == target_relation_idx
            && (relation_match.forward == forward_order);
        if !is_target {
            continue;
        }
        if best.map_or(true, |(_, best_err)| relation_match.error < best_err - 1e-6) {
            best = Some((relation_match.relation_id, relation_match.error));
        }
    }
    best
}

/// Match `edge` as a closing edge from `from_activation_id` back onto `call_id` at an already-covered phase.
fn match_closing_edge(
    edge: &Edge,
    from_activation_id: ActivationId,
    call_id: ActivationId,
    target_relation_idx: u16,
    going_forward: bool,
    covered_phases: &FxHashSet<PhaseId>,
) -> Option<(RelationId, f32)> {

    // Scan Call-layer matches on `edge` oriented back onto `call_id` (`forward == !going_forward`).
    let top_a = edge.top_a().activation_id;
    let top_b = edge.top_b().activation_id;
    let mut best: Option<(RelationId, f32)> = None;
    for relation_match in &edge.relation_matches {
        let Some((match_call_id, call_phase, _, call_on_a)) = relation_match.extend_call else {
            continue;
        };
        let other_id = if call_on_a { top_b } else { top_a };
        let is_target = match_call_id == call_id
            && other_id == from_activation_id
            && relation_match.relation_idx == target_relation_idx
            && relation_match.forward == !going_forward
            && covered_phases.contains(&call_phase);
        if !is_target {
            continue;
        }
        if best.map_or(true, |(_, best_err)| relation_match.error < best_err - 1e-6) {
            best = Some((relation_match.relation_id, relation_match.error));
        }
    }
    best
}

impl Board {
    // ─────────────────────── Top-Level Board Fit Assembly ────────────────────

    /// Assemble all deduplicated eligible `Fit`s (both live-Call extensions and brand-new Calls)
    /// reachable from stored `relation_matches` on `edge_ids`.
    pub(super) fn assemble_fits_for_edges(
        &self,
        edge_ids: &[EdgeId],
        only_interneuron_id: Option<NeuronId>,
    ) -> Vec<Fit> {

        // Deduplicate fits by `(interneuron_id, extend_call, sorted_activations)` and avoid redundant checks.
        let mut best_by_key: BestFitsMap = FxHashMap::default();
        let mut checked_calls: FxHashSet<ActivationId> = FxHashSet::default();
        let mut checked_anchors: FxHashSet<(NeuronId, u16, EdgeId, bool)> = FxHashSet::default();

        // Inspect stored `relation_matches` on every active edge in `edge_ids`.
        for &edge_id in edge_ids {
            let Some(edge) = self.edges.get(&edge_id) else {
                continue;
            };
            self.assemble_fits_on_edge(
                edge,
                only_interneuron_id,
                true,
                &mut checked_calls,
                &mut checked_anchors,
                &mut best_by_key,
            );
        }
        best_by_key.into_values().collect()
    }

    /// Re-assemble fits for invalidated candidates purely from the untouched `relation_matches`
    /// already stored on `self.edges`.
    pub(super) fn reassemble_invalidated_fits(
        &self,
        invalidated: &[Fit],
        only_interneuron_id: Option<NeuronId>,
    ) -> Vec<Fit> {

        // Deduplicate Call extension re-checks and anchor walks across all invalidated fits.
        let mut best_by_key: BestFitsMap = FxHashMap::default();
        let mut checked_calls: FxHashSet<ActivationId> = FxHashSet::default();
        let mut checked_anchors: FxHashSet<(NeuronId, u16, EdgeId, bool)> = FxHashSet::default();

        // Re-check every invalidated extension Call or new-Call fit on any untouched surviving edges.
        for fit in invalidated {
            if let Some(call_id) = fit.extend_call {
                self.try_reassemble_call_extension(call_id, only_interneuron_id, &mut checked_calls, &mut best_by_key);
                continue;
            }
            self.reassemble_surviving_new_fit(fit, &mut checked_calls, &mut checked_anchors, &mut best_by_key);
        }
        best_by_key.into_values().collect()
    }

    /// Re-check live-Call extension for `call_id` once if alive and permitted by `only_interneuron_id`.
    fn try_reassemble_call_extension(
        &self,
        call_id: ActivationId,
        only_interneuron_id: Option<NeuronId>,
        checked_calls: &mut FxHashSet<ActivationId>,
        best_by_key: &mut BestFitsMap,
    ) {

        // Skip duplicate checks, missing Calls, or Calls excluded by `only_interneuron_id`.
        if !checked_calls.insert(call_id) {
            return;
        }
        let Some(call) = self.activations.get(&call_id) else {
            return;
        };
        if only_interneuron_id.is_some_and(|only| only != call.neuron_id) {
            return;
        }
        if let Some(fit) = self.extend_call_fit(call_id) {
            record_best_fit(best_by_key, fit);
        }
    }

    /// Re-assemble new-Call fits ONLY for `fit.interneuron_id` on the untouched surviving edges of `fit`.
    fn reassemble_surviving_new_fit(
        &self,
        fit: &Fit,
        checked_calls: &mut FxHashSet<ActivationId>,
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
            self.assemble_fits_on_edge(
                edge,
                Some(fit.interneuron_id),
                false,
                checked_calls,
                checked_anchors,
                best_by_key,
            );
        }
    }

    /// Assemble fits anchored on `edge`'s stored `relation_matches`, optionally skipping Call extensions.
    fn assemble_fits_on_edge(
        &self,
        edge: &Edge,
        only_interneuron_id: Option<NeuronId>,
        allow_extensions: bool,
        checked_calls: &mut FxHashSet<ActivationId>,
        checked_anchors: &mut FxHashSet<(NeuronId, u16, EdgeId, bool)>,
        best_by_key: &mut BestFitsMap,
    ) {

        // Walk each precomputed `RelationMatch` on `edge`, dispatching Call-layer matches and full-stack matches.
        for &relation_match in &edge.relation_matches {
            if only_interneuron_id.is_some_and(|only| only != relation_match.interneuron_id) {
                continue;
            }
            if relation_match.extend_call.is_some() && !allow_extensions {
                continue;
            }
            if let Some((call_id, _, _, _)) = relation_match.extend_call {
                self.try_reassemble_call_extension(call_id, only_interneuron_id, checked_calls, best_by_key);
                continue;
            }
            self.try_anchor_new_call(edge, relation_match, checked_anchors, best_by_key);
        }
    }

    /// Try anchoring a brand-new Call fit on `(edge, relation_match)` after applying the O(1) edge-count gate.
    fn try_anchor_new_call(
        &self,
        edge: &Edge,
        relation_match: RelationMatch,
        checked_anchors: &mut FxHashSet<(NeuronId, u16, EdgeId, bool)>,
        best_by_key: &mut BestFitsMap,
    ) {

        // Skip in O(1) when fewer than `floor(k/2) + 1` active edges match `interneuron_id` anywhere on the board.
        if self.matched_edge_count(relation_match.interneuron_id) <= (relation_match.relation_count as u32) / 2 {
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
            record_best_fit(best_by_key, fit);
        }
    }

    // ─────────────────────── Shared Board Matching Helpers ───────────────────

    /// Check if all activations in `slots` come from the same single base channel.
    fn check_same_channel(&self, slots: &[(ActivationId, PhaseId, u32)]) -> bool {

        // Confirm every slot has a declared channel and all channels match.
        let mut channel: Option<ChannelId> = None;
        for &(activation_id, _, _) in slots {
            let Some(activation_channel) = self.activations.get(&activation_id).and_then(|a| a.channel) else {
                return false;
            };
            if channel.is_some_and(|prev| prev != activation_channel) {
                return false;
            }
            channel = Some(activation_channel);
        }
        channel.is_some()
    }

    /// Find the lowest-error active edge touching uncovered `from_activation_id` with a stored full-stack
    /// match for `(interneuron_id, relation_idx, going_forward)` onto an uncovered activation not in `exclude`.
    fn find_best_matching_edge(
        &self,
        from_activation_id: ActivationId,
        interneuron_id: NeuronId,
        relation_idx: u16,
        going_forward: bool,
        exclude: &FxHashSet<ActivationId>,
    ) -> Option<(EdgeId, ActivationId, RelationId, PhaseId, f32)> {

        // Scan edges touching `from_activation_id` using their stored `relation_matches`.
        let edge_ids = self.activation_edges.get(&from_activation_id)?;
        let mut best: Option<(EdgeId, ActivationId, RelationId, PhaseId, f32)> = None;
        for &edge_id in edge_ids {
            let Some(edge) = self.edges.get(&edge_id) else {
                continue;
            };
            let Some((other_activation_id, relation_id, next_phase, error)) =
                match_edge_step(edge, from_activation_id, interneuron_id, relation_idx, going_forward)
            else {
                continue;
            };
            let is_blocked = exclude.contains(&other_activation_id)
                || self.activations.get(&other_activation_id).map_or(true, |a| a.covered_by.is_some());
            if is_blocked {
                continue;
            }
            if is_better_edge(error, edge_id, best.map(|(id, _, _, _, err)| (id, err))) {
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
                match_edge_between(edge, u_activation_id, v_activation_id, interneuron_id, relation_idx)
            else {
                continue;
            };
            if is_better_edge(error, edge_id, best.map(|(id, _, err)| (id, err))) {
                best = Some((edge_id, relation_id, error));
            }
        }
        best
    }

    /// Find the lowest-error unused active closing edge connecting uncovered `from_activation_id`
    /// back to `call_id` at an already-covered phase.
    fn find_closing_edge_to_call(
        &self,
        from_activation_id: ActivationId,
        call_id: ActivationId,
        relation_idx: u16,
        going_forward: bool,
        covered_phases: &FxHashSet<PhaseId>,
        already_used: &[(EdgeId, RelationId, f32)],
    ) -> Option<(EdgeId, RelationId, f32)> {

        // Scan active edges incident on `from_activation_id` for a stored Call-layer match back onto `call_id`.
        let edge_ids = self.activation_edges.get(&from_activation_id)?;
        let mut best: Option<(EdgeId, RelationId, f32)> = None;
        for &edge_id in edge_ids {
            if already_used.iter().any(|&(used_id, _, _)| used_id == edge_id) {
                continue;
            }
            let Some(edge) = self.edges.get(&edge_id) else {
                continue;
            };
            let Some((relation_id, error)) =
                match_closing_edge(edge, from_activation_id, call_id, relation_idx, going_forward, covered_phases)
            else {
                continue;
            };
            if is_better_edge(error, edge_id, best.map(|(id, _, err)| (id, err))) {
                best = Some((edge_id, relation_id, error));
            }
        }
        best
    }

    // ─────────────────────── Unified Call Fit Extension ──────────────────────

    /// Attempt to extend Call `call_id` in place across the stack (uncovered or under covering ancestors)
    /// for open threads, closed spatial shapes, and advancing cycles alike.
    pub(super) fn extend_call_fit(&self, call_id: ActivationId) -> Option<Fit> {

        // Verify `call_id` is an interneuron Call and locate the lowest-error first extension step on its apex.
        let call = self.activations.get(&call_id)?;
        if call.kind != NeuronKind::Inter {
            return None;
        }
        let (start, covered_phases_opt) = self.find_best_extension_start(call_id, call)?;
        let mut covered_phases = covered_phases_opt.unwrap_or_default();
        let (new_slots, matched_edges) = self.walk_extension_chain(call_id, call, &mut covered_phases, start);
        self.build_extension_fit(call.neuron_id, call_id, new_slots, matched_edges)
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

    /// Test all stored Call-layer matches on `edge` for `call_id` and update `best` when one improves it.
    fn test_extension_edge(
        &self,
        edge: &Edge,
        call_id: ActivationId,
        call: &Activation,
        apex: ActivationId,
        covered_phases_cache: &mut Option<FxHashSet<PhaseId>>,
        best: &mut Option<ExtensionStart>,
    ) {

        // Inspect stored Call-layer matches on `edge` belonging to `call_id`.
        let top_a = edge.top_a().activation_id;
        let top_b = edge.top_b().activation_id;
        for &relation_match in &edge.relation_matches {
            let Some((match_call_id, call_phase, call_step, call_on_a)) = relation_match.extend_call else {
                continue;
            };
            if match_call_id != call_id {
                continue;
            }
            let other_id = if call_on_a { top_b } else { top_a };
            let is_blocked = other_id == call_id
                || other_id == apex
                || call.covers.contains(&other_id)
                || self.activations.get(&other_id).map_or(true, |a| a.covered_by.is_some());
            if is_blocked {
                continue;
            }
            let is_advancing = relation_match.is_cycle && !relation_match.is_closed_shape;
            if is_advancing && (!relation_match.forward || call_phase != call.phase_id || call_step != call.step) {
                continue;
            }
            let target_phase = if relation_match.forward { relation_match.phase_b } else { relation_match.phase_a };
            let phase_covered = !is_advancing
                && covered_phases_cache
                    .get_or_insert_with(|| self.collect_covered_phases(call))
                    .contains(&target_phase);
            if phase_covered {
                continue;
            }
            let (b0, b1) = relation_beads(
                relation_match.relation_idx as usize,
                relation_match.relation_count as usize,
                relation_match.is_cycle,
            );
            let target_bead = if relation_match.forward { b1 } else { b0 };
            if is_better_edge(relation_match.error, edge.id, best.map(|(id, rm, _, _, _)| (id, rm.error))) {
                *best = Some((edge.id, relation_match, other_id, target_bead, target_phase));
            }
        }
    }

    /// Scan all active edges indexed on `call_id`'s apex Call for the lowest-error first extension step.
    fn find_best_extension_start(
        &self,
        call_id: ActivationId,
        call: &Activation,
    ) -> Option<(ExtensionStart, Option<FxHashSet<PhaseId>>)> {

        // Edges touching a covered Call live under its topmost covering Call on the apex.
        let apex = self.find_apex(call_id);
        let edge_ids = self.activation_edges.get(&apex)?;
        let mut covered_phases_cache: Option<FxHashSet<PhaseId>> = None;
        let mut best: Option<ExtensionStart> = None;
        for &edge_id in edge_ids {
            let Some(edge) = self.edges.get(&edge_id) else {
                continue;
            };
            self.test_extension_edge(edge, call_id, call, apex, &mut covered_phases_cache, &mut best);
        }
        best.map(|start| (start, covered_phases_cache))
    }

    /// Append the closing edge back onto `call_id` if one exists when an extension reaches a covered bead.
    fn try_append_closing_edge(
        &self,
        from_activation_id: ActivationId,
        call_id: ActivationId,
        relation_idx: u16,
        going_forward: bool,
        covered_phases: &FxHashSet<PhaseId>,
        matched_edges: &mut Vec<(EdgeId, RelationId, f32)>,
    ) {

        // Look up the lowest-error unused closing edge onto `call_id` and append it if found.
        if let Some((close_edge_id, relation_id, close_error)) = self.find_closing_edge_to_call(
            from_activation_id,
            call_id,
            relation_idx,
            going_forward,
            covered_phases,
            matched_edges,
        ) {
            matched_edges.push((close_edge_id, relation_id, close_error));
        }
    }

    /// Walk greedily from the first matched extension edge along any further consecutive uncovered edges
    /// (plus a closing edge back onto `call_id` when a non-advancing closed shape reaches an already-covered bead).
    fn walk_extension_chain(
        &self,
        call_id: ActivationId,
        call: &Activation,
        covered_phases: &mut FxHashSet<PhaseId>,
        start: ExtensionStart,
    ) -> (Vec<(ActivationId, PhaseId, u32)>, Vec<(EdgeId, RelationId, f32)>) {

        // Seed the chain with the first matched extension edge and step index `call.stretch_count`.
        let (first_edge_id, first_match, mut cur_activation_id, mut cur_bead, first_phase) = start;
        let k = first_match.relation_count as usize;
        let is_cycle = first_match.is_cycle;
        let is_advancing = is_cycle && !first_match.is_closed_shape;
        let going_forward = first_match.forward;
        let mut step_idx = call.stretch_count as usize;
        let first_lap = if is_advancing { (step_idx / k) as u32 } else { 0 };
        let mut used: FxHashSet<ActivationId> = call.covers.iter().copied().collect();
        used.insert(call_id);
        used.insert(cur_activation_id);
        if !is_advancing {
            covered_phases.insert(first_phase);
        }
        let mut new_slots = vec![(cur_activation_id, first_phase, first_lap)];
        let mut matched_edges = vec![(first_edge_id, first_match.relation_id, first_match.error)];

        // Continue walking in `going_forward` direction along uncovered edges matching subsequent relations.
        let max_steps = if is_advancing { MAX_LAPS as usize * k } else { k };
        for _ in 0..max_steps {
            let Some((relation_idx, next_bead)) = next_step_indices(k, is_cycle, cur_bead, going_forward) else {
                break;
            };
            let next_edge = self.find_best_matching_edge(
                cur_activation_id,
                first_match.interneuron_id,
                relation_idx as u16,
                going_forward,
                &used,
            );
            let can_step = next_edge.as_ref().is_some_and(|&(_, _, _, next_phase, _)| {
                is_advancing || !covered_phases.contains(&next_phase)
            });
            if !can_step && !is_advancing {
                self.try_append_closing_edge(
                    cur_activation_id,
                    call_id,
                    relation_idx as u16,
                    going_forward,
                    covered_phases,
                    &mut matched_edges,
                );
                break;
            }
            if !can_step {
                break;
            }
            let (edge_id, next_activation_id, relation_id, next_phase, error) = next_edge.unwrap();
            used.insert(next_activation_id);
            matched_edges.push((edge_id, relation_id, error));
            step_idx += 1;
            let lap = if is_advancing { (step_idx / k) as u32 } else { 0 };
            if !is_advancing {
                covered_phases.insert(next_phase);
            }
            new_slots.push((next_activation_id, next_phase, lap));
            cur_activation_id = next_activation_id;
            cur_bead = next_bead;
        }
        (new_slots, matched_edges)
    }

    /// Score matched extension edges and construct an eligible `Fit` for `call_id`.
    fn build_extension_fit(
        &self,
        interneuron_id: NeuronId,
        call_id: ActivationId,
        slots: Vec<(ActivationId, PhaseId, u32)>,
        matched_edges: Vec<(EdgeId, RelationId, f32)>,
    ) -> Option<Fit> {

        // Sum hit (`1 - error`) and partial-miss (`error`) scores across all matched edges.
        let mut matches = 0.0f32;
        let mut misses = 0.0f32;
        for &(_, _, error) in &matched_edges {
            matches += 1.0 - error;
            misses += error;
        }
        let fit = Fit {
            interneuron_id,
            extend_call: Some(call_id),
            same_channel: self.check_same_channel(&slots),
            slots,
            matched_edges,
            matches,
            misses,
        };
        if fit.is_eligible() { Some(fit) } else { None }
    }

    // ─────────────────────── Unified New Call Fitting ────────────────────────

    /// Dispatch a full-stack anchor `RelationMatch` to the advancing-cycle fitter or unified motif/closed-shape fitter.
    fn fit_new_call_from_match(&self, edge: &Edge, anchor: RelationMatch) -> Option<Fit> {

        // Orient the anchor edge endpoints according to `anchor.forward` and dispatch by function type.
        let top_a = edge.top_a().activation_id;
        let top_b = edge.top_b().activation_id;
        let (anchor_a, anchor_b) = if anchor.forward { (top_a, top_b) } else { (top_b, top_a) };
        if anchor.is_cycle && !anchor.is_closed_shape {
            return self.fit_advancing_cycle(anchor, anchor_a);
        }
        self.fit_motif_or_shape(edge.id, anchor, anchor_a, anchor_b)
    }

    /// Fit an open thread or closed spatial shape anchored on `(anchor_edge_id, anchor)`.
    fn fit_motif_or_shape(
        &self,
        anchor_edge_id: EdgeId,
        anchor: RelationMatch,
        anchor_a: ActivationId,
        anchor_b: ActivationId,
    ) -> Option<Fit> {

        // Seed `placed`, `used`, and `matched_by_relation` with the anchor edge's two endpoints.
        let k = anchor.relation_count as usize;
        let bead_count = if anchor.is_cycle { k } else { k + 1 };
        let anchor_relation_idx = anchor.relation_idx as usize;
        let (b0, b1) = relation_beads(anchor_relation_idx, k, anchor.is_cycle);
        let mut placed: Vec<Option<(ActivationId, PhaseId)>> = vec![None; bead_count];
        let mut used: FxHashSet<ActivationId> = FxHashSet::default();
        placed[b0] = Some((anchor_a, anchor.phase_a));
        placed[b1] = Some((anchor_b, anchor.phase_b));
        used.insert(anchor_a);
        used.insert(anchor_b);
        let mut matched_by_relation: Vec<Option<(EdgeId, RelationId, f32)>> = vec![None; k];
        matched_by_relation[anchor_relation_idx] = Some((anchor_edge_id, anchor.relation_id, anchor.error));

        // Walk outward in both directions from the anchor, then check any remaining loop-closing edges.
        self.walk_motif_forward(anchor, b1, &mut placed, &mut used, &mut matched_by_relation);
        self.walk_motif_backward(anchor, b0, &mut placed, &mut used, &mut matched_by_relation);
        if anchor.is_cycle && anchor.is_closed_shape {
            self.close_placed_loop_edges(anchor, &placed, &mut matched_by_relation);
        }

        // Convert placed beads and matched relations into a scored `Fit`.
        let slots = collect_placed_slots(&placed);
        let (matched_edges, matches, misses) = score_motif_matches(k, matched_by_relation);
        let fit = Fit {
            interneuron_id: anchor.interneuron_id,
            extend_call: None,
            same_channel: self.check_same_channel(&slots),
            slots,
            matched_edges,
            matches,
            misses,
        };
        if fit.is_eligible() { Some(fit) } else { None }
    }

    /// Walk forward along `anchor`'s function starting at `start_bead`, placing uncovered neighbors
    /// (and closing onto an already-placed bead when fitting a closed shape).
    fn walk_motif_forward(
        &self,
        anchor: RelationMatch,
        start_bead: usize,
        placed: &mut [Option<(ActivationId, PhaseId)>],
        used: &mut FxHashSet<ActivationId>,
        matched_by_relation: &mut [Option<(EdgeId, RelationId, f32)>],
    ) {

        // Step forward up to `k - 1` relations, stopping at the first gap or already-placed bead.
        let k = anchor.relation_count as usize;
        let mut cur = start_bead;
        for _ in 1..k {
            let Some((relation_idx, next)) = next_step_indices(k, anchor.is_cycle, cur, true) else {
                break;
            };
            let Some((cur_id, _)) = placed[cur] else {
                break;
            };
            if let Some((target_id, _)) = placed[next] {
                matched_by_relation[relation_idx] = matched_by_relation[relation_idx]
                    .or_else(|| self.find_best_edge_between(cur_id, target_id, anchor.interneuron_id, relation_idx as u16));
                break;
            }
            let Some((edge_id, next_id, relation_id, next_phase, error)) =
                self.find_best_matching_edge(cur_id, anchor.interneuron_id, relation_idx as u16, true, used)
            else {
                break;
            };
            placed[next] = Some((next_id, next_phase));
            used.insert(next_id);
            matched_by_relation[relation_idx] = Some((edge_id, relation_id, error));
            cur = next;
        }
    }

    /// Walk backward along `anchor`'s function starting at `start_bead`, placing uncovered neighbors
    /// (and closing onto an already-placed bead when fitting a closed shape).
    fn walk_motif_backward(
        &self,
        anchor: RelationMatch,
        start_bead: usize,
        placed: &mut [Option<(ActivationId, PhaseId)>],
        used: &mut FxHashSet<ActivationId>,
        matched_by_relation: &mut [Option<(EdgeId, RelationId, f32)>],
    ) {

        // Step backward up to `k - 1` relations, stopping at an already-matched relation, gap, or placed bead.
        let k = anchor.relation_count as usize;
        let mut cur = start_bead;
        for _ in 1..k {
            let Some((relation_idx, prev)) = next_step_indices(k, anchor.is_cycle, cur, false) else {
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
                    self.find_best_edge_between(prev_id, cur_id, anchor.interneuron_id, relation_idx as u16);
                break;
            }
            let Some((edge_id, prev_id, relation_id, prev_phase, error)) =
                self.find_best_matching_edge(cur_id, anchor.interneuron_id, relation_idx as u16, false, used)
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
        anchor: RelationMatch,
        placed: &[Option<(ActivationId, PhaseId)>],
        matched_by_relation: &mut [Option<(EdgeId, RelationId, f32)>],
    ) {

        // Fill in closing edges between adjacent placed beads around the loop.
        let k = anchor.relation_count as usize;
        for idx in 0..k {
            if matched_by_relation[idx].is_some() {
                continue;
            }
            if let (Some((u, _)), Some((v, _))) = (placed[idx], placed[(idx + 1) % k]) {
                matched_by_relation[idx] = self.find_best_edge_between(u, v, anchor.interneuron_id, idx as u16);
            }
        }
    }

    /// Rewind backward from `(anchor_a, anchor.relation_idx)` to the earliest uncovered activation of an advancing cycle.
    fn rewind_advancing_cycle(
        &self,
        anchor: RelationMatch,
        anchor_a: ActivationId,
    ) -> (ActivationId, usize, PhaseId) {

        // Step backward along matching uncovered edges so `lap = 0` always begins at the start of the streak.
        let k = anchor.relation_count as usize;
        let mut start_id = anchor_a;
        let mut start_bead = anchor.relation_idx as usize;
        let mut start_phase = anchor.phase_a;
        let mut seen: FxHashSet<ActivationId> = FxHashSet::default();
        seen.insert(start_id);
        for _ in 0..(MAX_LAPS as usize * k) {
            let prev_bead = (start_bead + k - 1) % k;
            let Some((_, prev_id, _, prev_phase, _)) =
                self.find_best_matching_edge(start_id, anchor.interneuron_id, prev_bead as u16, false, &seen)
            else {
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
        anchor: RelationMatch,
        start_activation_id: ActivationId,
        start_bead: usize,
        start_phase: PhaseId,
    ) -> (Vec<(ActivationId, PhaseId, u32)>, Vec<(EdgeId, RelationId, f32)>) {

        // Step forward assigning `lap = (step_count / k) as u32` until no matching uncovered edge remains.
        let k = anchor.relation_count as usize;
        let mut used: FxHashSet<ActivationId> = FxHashSet::default();
        used.insert(start_activation_id);
        let mut slots = vec![(start_activation_id, start_phase, 0)];
        let mut matched_edges = Vec::new();
        let mut cur_id = start_activation_id;
        let mut cur_bead = start_bead;
        let mut step_count = 0usize;
        for _ in 0..(MAX_LAPS as usize * k) {
            let Some((edge_id, next_id, relation_id, next_phase, error)) =
                self.find_best_matching_edge(cur_id, anchor.interneuron_id, cur_bead as u16, true, &used)
            else {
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

    /// Fit an advancing cycle by rewinding to the streak start, walking forward cyclically, and scoring strict majority.
    fn fit_advancing_cycle(&self, anchor: RelationMatch, anchor_a: ActivationId) -> Option<Fit> {

        // Rewind to the earliest uncovered bead of the streak, then walk forward cyclically.
        let k = anchor.relation_count as usize;
        let (start_id, start_bead, start_phase) = self.rewind_advancing_cycle(anchor, anchor_a);
        let (slots, matched_edges) = self.walk_advancing_cycle(anchor, start_id, start_bead, start_phase);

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
            extend_call: None,
            same_channel: self.check_same_channel(&slots),
            slots,
            matched_edges,
            matches,
            misses: sum_error + unmatched,
        };
        if fit.is_eligible() { Some(fit) } else { None }
    }
}
