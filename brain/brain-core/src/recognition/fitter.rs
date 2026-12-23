/// Finding, Unified Stack-Layer Matching, and Origin-Free Thread/Loop Fitting.

use rustc_hash::{FxHashMap, FxHashSet};

use super::candidate_fit::CandidateFit;
use crate::board::{Activation, ActivationState, Edge};
use crate::brain::Brain;
use crate::core::{EdgeSnapshot, Offset};
use crate::dictionary::{match_oriented, FuncDef, Relation};
use crate::types::*;

/// Deduplication key for candidate fits produced during one `find_and_fit` pass.
type BestFitsMap = FxHashMap<(NeuronId, Option<ActivationId>, Vec<ActivationId>), CandidateFit>;

/// Best first extension step discovered touching an existing Call on the board:
/// `(edge_id, relation_id, error, other_activation_id, target_bead_idx, going_forward)`.
type ExtensionStart = (EdgeId, RelationId, f32, ActivationId, usize, bool);

/// Keep the highest-savings (then fewest-misses) candidate fit per `(interneuron_id, extend_call, sorted_activations)`.
fn record_best_fit(best_by_key: &mut BestFitsMap, fit: CandidateFit) {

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

/// Locate Call `call_id` inside `stack` at index `>= 1` (above a base activation),
/// optionally requiring a specific `(phase_id, step)` tip or a specific `phase_id`.
fn find_call_frame_in_stack(
    stack: &[ActivationState],
    call_id: ActivationId,
    required_tip: Option<(PhaseId, u32)>,
    required_phase: Option<PhaseId>,
) -> Option<(usize, PhaseId)> {

    // Search the stack for `call_id`'s frame matching any tip/phase constraint above base level 0.
    let idx = stack.iter().position(|frame| {
        frame.activation_id == call_id
            && required_tip.map_or(true, |(phase, step)| frame.phase_id == phase && frame.step == step)
            && required_phase.map_or(true, |phase| frame.phase_id == phase)
    })?;
    if idx < 1 {
        return None;
    }
    Some((idx, stack[idx].phase_id))
}

/// Evaluate `edge` at Call `call_id`'s layer in either stack (whether on top or covered under ancestors),
/// returning `(call_phase, call_input_stack, other_activation_id, other_stack, call_to_other_offset)`.
fn slice_edge_at_call_layer(
    edge: &Edge,
    call_id: ActivationId,
    required_tip: Option<(PhaseId, u32)>,
    required_phase: Option<PhaseId>,
) -> Option<(PhaseId, Vec<NeuronState>, ActivationId, Vec<NeuronState>, Offset)> {

    // Check `a_stack` first: `call_id`'s child stack is `end_a[..idx]`, opposite end is full `end_b`.
    let snap = edge.snapshot();
    if let Some((idx, call_phase)) = find_call_frame_in_stack(&edge.a_stack, call_id, required_tip, required_phase) {
        return Some((
            call_phase,
            snap.end_a[..idx].to_vec(),
            edge.top_b().activation_id,
            snap.end_b,
            snap.offset,
        ));
    }

    // Otherwise check `b_stack`: `call_id`'s child stack is `end_b[..idx]`, oriented `b -> a` (`-offset`).
    let (idx, call_phase) = find_call_frame_in_stack(&edge.b_stack, call_id, required_tip, required_phase)?;
    Some((
        call_phase,
        snap.end_b[..idx].to_vec(),
        edge.top_a().activation_id,
        snap.end_a,
        snap.offset.negated(),
    ))
}

/// Match `edge` (full uncovered stacks) starting from `from_activation_id` along `relation` in `forward` or reverse.
/// Returns `(other_activation_id, error)` on match (`error < 0.5`).
fn match_edge_for_step(
    edge: &Edge,
    from_activation_id: ActivationId,
    relation: &Relation,
    forward: bool,
) -> Option<(ActivationId, f32)> {

    // Orient `edge` so `from_activation_id` stands on `end_a` (when `forward`) or `end_b` (when backward).
    let snap = edge.snapshot();
    let top_a = edge.top_a().activation_id;
    let top_b = edge.top_b().activation_id;
    if top_a == from_activation_id {
        let error = if forward {
            match_oriented(relation, &snap.end_a, &snap.end_b, &snap.offset)?
        } else {
            match_oriented(relation, &snap.end_b, &snap.end_a, &snap.offset.negated())?
        };
        return Some((top_b, error));
    }
    if top_b != from_activation_id {
        return None;
    }
    let error = if forward {
        match_oriented(relation, &snap.end_b, &snap.end_a, &snap.offset.negated())?
    } else {
        match_oriented(relation, &snap.end_a, &snap.end_b, &snap.offset)?
    };
    Some((top_a, error))
}

/// Match `edge` (full uncovered stacks) directly between `u_activation_id` and `v_activation_id` for `relation`.
fn match_edge_between_pair(
    edge: &Edge,
    u_activation_id: ActivationId,
    v_activation_id: ActivationId,
    relation: &Relation,
) -> Option<f32> {

    // Check forward (`u == top_a, v == top_b`) or reversed (`u == top_b, v == top_a`) orientation.
    let snap = edge.snapshot();
    let top_a = edge.top_a().activation_id;
    let top_b = edge.top_b().activation_id;
    if top_a == u_activation_id && top_b == v_activation_id {
        return match_oriented(relation, &snap.end_a, &snap.end_b, &snap.offset);
    }
    if top_b == u_activation_id && top_a == v_activation_id {
        return match_oriented(relation, &snap.end_b, &snap.end_a, &snap.offset.negated());
    }
    None
}

/// Next `(relation_idx, next_bead_idx)` when stepping from `cur_bead` in `going_forward` direction.
fn next_step_indices(def: &FuncDef, cur_bead: usize, going_forward: bool) -> Option<(usize, usize)> {

    // Forward steps use `relations[cur_bead] -> next_bead`; backward steps use `relations[prev] -> prev`.
    let k = def.relations.len();
    if going_forward && !def.is_cycle && cur_bead >= k {
        return None;
    }
    if going_forward {
        let next_bead = if def.is_cycle { (cur_bead + 1) % k } else { cur_bead + 1 };
        return Some((cur_bead, next_bead));
    }
    if cur_bead > 0 {
        return Some((cur_bead - 1, cur_bead - 1));
    }
    if def.is_cycle {
        return Some((k - 1, k - 1));
    }
    None
}

/// Collect ordered `(activation_id, phase_id, 0)` slots for every placed bead in a motif or closed shape.
fn collect_placed_slots(def: &FuncDef, placed: &[Option<ActivationId>]) -> Vec<(ActivationId, PhaseId, u32)> {

    // Emit one slot per placed bead in thread order with `lap = 0`.
    let mut slots = Vec::with_capacity(placed.len());
    for (bead_idx, &activation_opt) in placed.iter().enumerate() {
        if let Some(activation_id) = activation_opt {
            slots.push((activation_id, def.phases[bead_idx], 0));
        }
    }
    slots
}

/// Tally matched edges, missed relation IDs, and `(matches, misses)` scores for a motif or closed shape.
fn score_motif_relations(
    def: &FuncDef,
    matched_by_relation: Vec<Option<(EdgeId, f32)>>,
) -> (Vec<(EdgeId, RelationId, f32)>, Vec<RelationId>, f32, f32) {

    // Credit `1 - error` and charge `error` on hits; charge `1.0` on unmatched relations.
    let mut matched_edges = Vec::new();
    let mut missed_relation_ids = Vec::new();
    let mut matches = 0.0f32;
    let mut misses = 0.0f32;
    for (idx, matched) in matched_by_relation.into_iter().enumerate() {
        let relation_id = def.relations[idx].relation_id;
        match matched {
            Some((edge_id, error)) => {
                matched_edges.push((edge_id, relation_id, error));
                matches += 1.0 - error;
                misses += error;
            }
            None => {
                missed_relation_ids.push(relation_id);
                misses += 1.0;
            }
        }
    }
    (matched_edges, missed_relation_ids, matches, misses)
}

/// Collect `RelationId`s from `def` that were not hit during a partial first lap of an advancing cycle.
fn collect_missed_cycle_relations(def: &FuncDef, matched_edges: &[(EdgeId, RelationId, f32)]) -> Vec<RelationId> {

    // Any relation not present in `matched_edges` counts as missed when fewer than `k` edges matched.
    let hit_ids: FxHashSet<RelationId> = matched_edges.iter().map(|&(_, relation_id, _)| relation_id).collect();
    let mut missed = Vec::new();
    for relation in &def.relations {
        if !hit_ids.contains(&relation.relation_id) {
            missed.push(relation.relation_id);
        }
    }
    missed
}

impl Brain {
    // ─────────────────────── Top-Level Recognition Finding ───────────────────

    /// Recognition Finding & Fitting:
    /// Given active `edges` to probe (or restricted to one newly created/updated `only_interneuron_id`),
    /// find all eligible deduplicated `CandidateFit`s on the board.
    pub(crate) fn find_and_fit(
        &self,
        edges: &[&Edge],
        only_interneuron_id: Option<NeuronId>,
    ) -> Vec<CandidateFit> {

        // Deduplicate fits by `(interneuron_id, extend_call, sorted_activations)` and avoid redundant checks.
        let mut best_by_key: BestFitsMap = FxHashMap::default();
        let mut checked_calls: FxHashSet<ActivationId> = FxHashSet::default();
        let mut checked_anchors: FxHashSet<(NeuronId, usize, EdgeId)> = FxHashSet::default();

        // Probe every active edge for both Call extensions across its stacks and brand-new Call anchors.
        for &edge in edges {
            self.extend_calls(edge, only_interneuron_id, &mut checked_calls, &mut best_by_key);
            let function_ids = self.collect_edge_functions(edge, only_interneuron_id);
            self.fit_functions_on_edge(edge, &function_ids, &mut checked_anchors, &mut best_by_key);
        }
        best_by_key.into_values().collect()
    }

    /// Notify every interneuron Call sitting anywhere in `edge`'s stacks (top or covered beneath)
    /// to test in-place Call extension at its own stack layer.
    fn extend_calls(
        &self,
        edge: &Edge,
        only_interneuron_id: Option<NeuronId>,
        checked_calls: &mut FxHashSet<ActivationId>,
        best_by_key: &mut BestFitsMap,
    ) {

        // Walk every activation state on both ends of `edge` to find Calls that can extend.
        for activation_state in edge.a_stack.iter().chain(edge.b_stack.iter()) {

            // Every activation referenced by an active edge stack must exist on the board.
            let activation = self.board.activation(activation_state.activation_id).unwrap_or_else(|| {
                panic!(
                    "edge {} references missing activation {} on board",
                    edge.id, activation_state.activation_id
                )
            });

            // Skip Calls already checked on an earlier edge in this pass.
            if !checked_calls.insert(activation_state.activation_id) {
                continue;
            }

            // Skip base activations
            if activation.kind != NeuronKind::Inter {
                continue;
            }

            // Skip interneurons excluded by `only_interneuron_id`.
            if only_interneuron_id.is_some() && only_interneuron_id != Some(activation.neuron_id) {
                continue;
            }

            // Try extending this Call from its stack layer and keep the best fit per activation set.
            if let Some(fit) = self.extend_call_fit(activation_state.activation_id) {
                record_best_fit(best_by_key, fit);
            }
        }
    }

    /// Collect sorted, deduplicated function interneurons indexed for `edge` from either end
    /// (`+offset` from `top_a`, `-offset` from `top_b`), or `[only]` when filtered.
    fn collect_edge_functions(&self, edge: &Edge, only_interneuron_id: Option<NeuronId>) -> Vec<NeuronId> {

        // Short-circuit when fitting a single specific interneuron (e.g. after `Create`, `Join`, or lazy trimming).
        if let Some(only_id) = only_interneuron_id {
            return vec![only_id];
        }

        // Gather indexed functions from both top endpoints in opposite directions.
        let top_a = edge.top_a();
        let top_b = edge.top_b();
        let mut function_ids: Vec<NeuronId> = Vec::new();
        if let Some(list) = self
            .thalamus
            .neuron(top_a.neuron_id)
            .and_then(|n| n.function_index.get(&(top_b.neuron_id, edge.offset.clone())))
        {
            function_ids.extend(list.iter().copied());
        }
        if let Some(list) = self
            .thalamus
            .neuron(top_b.neuron_id)
            .and_then(|n| n.function_index.get(&(top_a.neuron_id, edge.offset.negated())))
        {
            function_ids.extend(list.iter().copied());
        }
        function_ids.sort_unstable();
        function_ids.dedup();
        function_ids
    }

    /// Fit every living indexed interneuron in `function_ids` anchored on `edge`.
    fn fit_functions_on_edge(
        &self,
        edge: &Edge,
        function_ids: &[NeuronId],
        checked_anchors: &mut FxHashSet<(NeuronId, usize, EdgeId)>,
        best_by_key: &mut BestFitsMap,
    ) {

        // Snapshot the edge once for all indexed functions on this edge.
        if function_ids.is_empty() {
            return;
        }
        let snap = edge.snapshot();
        for &interneuron_id in function_ids {
            if !self.thalamus.registry.is_alive(interneuron_id) {
                continue;
            }
            let Some(def) = self.thalamus.def_of(interneuron_id) else {
                continue;
            };
            if def.is_empty() {
                continue;
            }
            self.fit_interneuron_on_edge(edge, &snap, interneuron_id, def, checked_anchors, best_by_key);
        }
    }

    /// Try anchoring every relation of `interneuron_id`'s `def` onto `edge`.
    fn fit_interneuron_on_edge(
        &self,
        edge: &Edge,
        snap: &EdgeSnapshot,
        interneuron_id: NeuronId,
        def: &FuncDef,
        checked_anchors: &mut FxHashSet<(NeuronId, usize, EdgeId)>,
        best_by_key: &mut BestFitsMap,
    ) {

        // Visit each `(interneuron_id, relation_idx, edge_id)` anchor at most once per pass.
        for (relation_idx, relation) in def.relations.iter().enumerate() {
            if !checked_anchors.insert((interneuron_id, relation_idx, edge.id)) {
                continue;
            }
            self.fit_relation_on_edge(edge, snap, interneuron_id, def, relation_idx, relation, best_by_key);
        }
    }

    /// Match `relation` against `edge` in both forward (`a -> b`, `+offset`) and reversed (`b -> a`, `-offset`)
    /// orientations, then walk outward along the thread or loop for each matching orientation.
    fn fit_relation_on_edge(
        &self,
        edge: &Edge,
        snap: &EdgeSnapshot,
        interneuron_id: NeuronId,
        def: &FuncDef,
        relation_idx: usize,
        relation: &Relation,
        best_by_key: &mut BestFitsMap,
    ) {

        // Test the forward orientation (`top_a -> top_b`, `+offset`).
        let top_a_id = edge.top_a().activation_id;
        let top_b_id = edge.top_b().activation_id;
        let forward_fit = match_oriented(relation, &snap.end_a, &snap.end_b, &snap.offset).and_then(|error| {
            self.fit_new_call(interneuron_id, def, relation_idx, edge.id, top_a_id, top_b_id, error)
        });
        if let Some(fit) = forward_fit {
            record_best_fit(best_by_key, fit);
        }

        // Test the reversed orientation (`top_b -> top_a`, `-offset`).
        let reverse_fit = match_oriented(relation, &snap.end_b, &snap.end_a, &snap.offset.negated()).and_then(|error| {
            self.fit_new_call(interneuron_id, def, relation_idx, edge.id, top_b_id, top_a_id, error)
        });
        if let Some(fit) = reverse_fit {
            record_best_fit(best_by_key, fit);
        }
    }

    // ─────────────────────── Shared Board Matching Helpers ───────────────────

    /// Check if all activations in `slots` come from the same single base channel.
    fn check_same_channel(&self, slots: &[(ActivationId, PhaseId, u32)]) -> bool {

        // Confirm every slot has a declared channel and all channels match.
        let mut channel: Option<ChannelId> = None;
        for &(activation_id, _, _) in slots {
            let Some(neuron_channel) = self
                .board
                .activation(activation_id)
                .and_then(|a| self.thalamus.registry.get(a.neuron_id))
                .and_then(|facts| facts.channel)
            else {
                return false;
            };
            if channel.is_some_and(|prev| prev != neuron_channel) {
                return false;
            }
            channel = Some(neuron_channel);
        }
        channel.is_some()
    }

    /// Find the lowest-error active edge touching uncovered `from_activation_id` matching `relation`
    /// in `forward` (`end_a -> end_b`) or reverse (`end_b -> end_a`), avoiding activations in `exclude`.
    fn find_best_matching_edge(
        &self,
        from_activation_id: ActivationId,
        relation: &Relation,
        forward: bool,
        exclude: &FxHashSet<ActivationId>,
    ) -> Option<(EdgeId, ActivationId, f32)> {

        // Scan edges touching `from_activation_id` for the best match onto a distinct uncovered neighbor.
        let edge_ids = self.board.edges_by_activation.get(&from_activation_id)?;
        let mut best: Option<(EdgeId, ActivationId, f32)> = None;
        for &edge_id in edge_ids {
            let Some(edge) = self.board.edges.get(&edge_id) else {
                continue;
            };
            let Some((other_activation_id, error)) = match_edge_for_step(edge, from_activation_id, relation, forward) else {
                continue;
            };
            let is_blocked = exclude.contains(&other_activation_id)
                || self.board.activation(other_activation_id).map_or(true, |a| a.covered_by.is_some());
            if is_blocked {
                continue;
            }
            if is_better_edge(error, edge_id, best.map(|(id, _, err)| (id, err))) {
                best = Some((edge_id, other_activation_id, error));
            }
        }
        best
    }

    /// Find the lowest-error active edge directly connecting already-placed beads `u_activation_id` and `v_activation_id`.
    fn find_best_edge_between(
        &self,
        u_activation_id: ActivationId,
        v_activation_id: ActivationId,
        relation: &Relation,
    ) -> Option<(EdgeId, f32)> {

        // Scan active edges on `u_activation_id` for the lowest-error match ending on `v_activation_id`.
        let edge_ids = self.board.edges_by_activation.get(&u_activation_id)?;
        let mut best: Option<(EdgeId, f32)> = None;
        for &edge_id in edge_ids {
            let Some(edge) = self.board.edges.get(&edge_id) else {
                continue;
            };
            let Some(error) = match_edge_between_pair(edge, u_activation_id, v_activation_id, relation) else {
                continue;
            };
            if is_better_edge(error, edge_id, best) {
                best = Some((edge_id, error));
            }
        }
        best
    }

    /// Find the lowest-error unused active edge connecting uncovered `from_activation_id` back to `call_id`
    /// at `target_phase`, evaluating `call_id` at its own stack layer (uncovered or under cover).
    fn find_closing_edge_to_call(
        &self,
        from_activation_id: ActivationId,
        call_id: ActivationId,
        target_phase: PhaseId,
        relation: &Relation,
        forward: bool,
        already_used: &[(EdgeId, RelationId, f32)],
    ) -> Option<(EdgeId, f32)> {

        // Scan active edges incident on `from_activation_id` for a closing match onto `call_id@target_phase`.
        let edge_ids = self.board.edges_by_activation.get(&from_activation_id)?;
        let mut best: Option<(EdgeId, f32)> = None;
        for &edge_id in edge_ids {
            if already_used.iter().any(|&(used_id, _, _)| used_id == edge_id) {
                continue;
            }
            let Some(edge) = self.board.edges.get(&edge_id) else {
                continue;
            };
            let Some((_, call_stack, other_id, from_stack, call_to_from_off)) =
                slice_edge_at_call_layer(edge, call_id, None, Some(target_phase))
            else {
                continue;
            };
            if other_id != from_activation_id {
                continue;
            }
            let error_opt = if forward {
                match_oriented(relation, &from_stack, &call_stack, &call_to_from_off.negated())
            } else {
                match_oriented(relation, &call_stack, &from_stack, &call_to_from_off)
            };
            let Some(error) = error_opt else {
                continue;
            };
            if is_better_edge(error, edge_id, best) {
                best = Some((edge_id, error));
            }
        }
        best
    }

    // ─────────────────────── Unified Call Fit Extension ──────────────────────

    /// Attempt to extend Call `call_id` in place across the stack (uncovered or under covering ancestors)
    /// for open threads, closed spatial shapes, and advancing cycles alike.
    pub(super) fn extend_call_fit(&self, call_id: ActivationId) -> Option<CandidateFit> {

        // Verify `call_id` is an interneuron Call with a non-empty function definition.
        let call = self.board.activation(call_id)?;
        if call.kind != NeuronKind::Inter {
            return None;
        }
        let def = self.thalamus.def_of(call.neuron_id)?;
        if def.is_empty() {
            return None;
        }

        // Collect already-covered phases (for non-advancing calls), find the best first step, and walk outward.
        let mut covered_phases = if def.is_advancing_cycle() {
            FxHashSet::default()
        } else {
            self.collect_covered_phases(call)
        };
        let start = self.find_best_extension_start(call_id, call, def, &covered_phases)?;
        let (new_slots, matched_edges) =
            self.walk_extension_chain(call_id, call, def, &mut covered_phases, start);
        self.build_extension_fit(call.neuron_id, call_id, new_slots, matched_edges)
    }

    /// Gather all `PhaseId`s currently covered by `call`.
    fn collect_covered_phases(&self, call: &Activation) -> FxHashSet<PhaseId> {

        // Read each live covered child's `covered_by.phase_id` and include `call.phase_id`.
        let mut covered_phases: FxHashSet<PhaseId> = FxHashSet::default();
        for &child_id in &call.covers {
            if let Some(parent_state) = self.board.activation(child_id).and_then(|a| a.covered_by) {
                covered_phases.insert(parent_state.phase_id);
            }
        }
        covered_phases.insert(call.phase_id);
        covered_phases
    }

    /// Test whether `edge` offers a better first extension step for `call_id` at `call_id`'s stack layer
    /// (forward from tip for advancing cycles; forward or backward from any open boundary bead for motifs/shapes).
    fn test_extension_edge(
        &self,
        edge: &Edge,
        call_id: ActivationId,
        call: &Activation,
        def: &FuncDef,
        apex: ActivationId,
        covered_phases: &FxHashSet<PhaseId>,
        best: &mut Option<ExtensionStart>,
    ) {

        // Slice `edge` at `call_id`'s stack layer and verify the far end is a distinct uncovered activation.
        let is_advancing = def.is_advancing_cycle();
        let required_tip = if is_advancing { Some((call.phase_id, call.step)) } else { None };
        let Some((call_phase, call_stack, other_id, other_stack, call_to_other_off)) =
            slice_edge_at_call_layer(edge, call_id, required_tip, None)
        else {
            return;
        };
        let is_blocked = other_id == call_id
            || other_id == apex
            || call.covers.contains(&other_id)
            || self.board.activation(other_id).map_or(true, |a| a.covered_by.is_some());
        if is_blocked {
            return;
        }
        let Some(bead_idx) = def.find_phase_idx(call_phase) else {
            return;
        };

        // Test the forward transition from `bead_idx` (allowed for advancing cycles and uncovered next beads).
        let fwd_candidate = next_step_indices(def, bead_idx, true)
            .filter(|&(_, next_bead)| is_advancing || !covered_phases.contains(&def.phases[next_bead]))
            .and_then(|(relation_idx, next_bead)| {
                let relation = &def.relations[relation_idx];
                let error = match_oriented(relation, &call_stack, &other_stack, &call_to_other_off)?;
                Some((edge.id, relation.relation_id, error, other_id, next_bead, true))
            })
            .filter(|candidate| is_better_edge(candidate.2, candidate.0, best.map(|b| (b.0, b.2))));
        if let Some(candidate) = fwd_candidate {
            *best = Some(candidate);
        }

        // Test the backward transition from `bead_idx` (non-advancing open threads and closed shapes only).
        if is_advancing {
            return;
        }
        let bwd_candidate = next_step_indices(def, bead_idx, false)
            .filter(|&(_, prev_bead)| !covered_phases.contains(&def.phases[prev_bead]))
            .and_then(|(relation_idx, prev_bead)| {
                let relation = &def.relations[relation_idx];
                let error = match_oriented(relation, &other_stack, &call_stack, &call_to_other_off.negated())?;
                Some((edge.id, relation.relation_id, error, other_id, prev_bead, false))
            })
            .filter(|candidate| is_better_edge(candidate.2, candidate.0, best.map(|b| (b.0, b.2))));
        if let Some(candidate) = bwd_candidate {
            *best = Some(candidate);
        }
    }

    /// Scan all active edges indexed on `call_id`'s apex Call for the lowest-error first extension step.
    fn find_best_extension_start(
        &self,
        call_id: ActivationId,
        call: &Activation,
        def: &FuncDef,
        covered_phases: &FxHashSet<PhaseId>,
    ) -> Option<ExtensionStart> {

        // Edges touching a covered Call live under its topmost covering Call on the apex.
        let apex = self.board.find_apex(call_id);
        let edge_ids = self.board.edges_by_activation.get(&apex)?;
        let mut best: Option<ExtensionStart> = None;
        for &edge_id in edge_ids {
            let Some(edge) = self.board.edges.get(&edge_id) else {
                continue;
            };
            self.test_extension_edge(edge, call_id, call, def, apex, covered_phases, &mut best);
        }
        best
    }

    /// Append the closing edge back onto `call_id@target_phase` if one exists when an extension reaches a covered bead.
    fn try_append_closing_edge(
        &self,
        from_activation_id: ActivationId,
        call_id: ActivationId,
        target_phase: PhaseId,
        relation: &Relation,
        going_forward: bool,
        matched_edges: &mut Vec<(EdgeId, RelationId, f32)>,
    ) {

        // Look up the lowest-error unused closing edge at `call_id`'s stack layer and append it if found.
        if let Some((close_edge_id, close_error)) = self.find_closing_edge_to_call(
            from_activation_id,
            call_id,
            target_phase,
            relation,
            going_forward,
            matched_edges,
        ) {
            matched_edges.push((close_edge_id, relation.relation_id, close_error));
        }
    }

    /// Walk greedily from the first matched extension edge along any further consecutive uncovered edges
    /// (plus a closing edge back onto `call_id` when a non-advancing closed shape reaches an already-covered bead).
    fn walk_extension_chain(
        &self,
        call_id: ActivationId,
        call: &Activation,
        def: &FuncDef,
        covered_phases: &mut FxHashSet<PhaseId>,
        start: ExtensionStart,
    ) -> (Vec<(ActivationId, PhaseId, u32)>, Vec<(EdgeId, RelationId, f32)>) {

        // Seed the chain with the first matched extension edge and step index `call.stretch_count`.
        let k = def.relations.len();
        let is_advancing = def.is_advancing_cycle();
        let (first_edge_id, first_relation_id, first_error, mut cur_activation_id, mut cur_bead, going_forward) = start;
        let mut step_idx = call.stretch_count as usize;
        let first_lap = if is_advancing { (step_idx / k) as u32 } else { 0 };
        let mut used: FxHashSet<ActivationId> = call.covers.iter().copied().collect();
        used.insert(call_id);
        used.insert(cur_activation_id);
        if !is_advancing {
            covered_phases.insert(def.phases[cur_bead]);
        }
        let mut new_slots = vec![(cur_activation_id, def.phases[cur_bead], first_lap)];
        let mut matched_edges = vec![(first_edge_id, first_relation_id, first_error)];

        // Continue walking in `going_forward` direction along uncovered matching edges.
        let max_steps = if is_advancing { MAX_LAPS as usize * k } else { k };
        for _ in 0..max_steps {
            let Some((relation_idx, next_bead)) = next_step_indices(def, cur_bead, going_forward) else {
                break;
            };
            let relation = &def.relations[relation_idx];
            if !is_advancing && covered_phases.contains(&def.phases[next_bead]) {
                self.try_append_closing_edge(
                    cur_activation_id,
                    call_id,
                    def.phases[next_bead],
                    relation,
                    going_forward,
                    &mut matched_edges,
                );
                break;
            }
            let Some((edge_id, next_activation_id, error)) =
                self.find_best_matching_edge(cur_activation_id, relation, going_forward, &used)
            else {
                break;
            };
            used.insert(next_activation_id);
            matched_edges.push((edge_id, relation.relation_id, error));
            step_idx += 1;
            let lap = if is_advancing { (step_idx / k) as u32 } else { 0 };
            if !is_advancing {
                covered_phases.insert(def.phases[next_bead]);
            }
            new_slots.push((next_activation_id, def.phases[next_bead], lap));
            cur_activation_id = next_activation_id;
            cur_bead = next_bead;
        }
        (new_slots, matched_edges)
    }

    /// Score matched extension edges and construct an eligible `CandidateFit` for `call_id`.
    fn build_extension_fit(
        &self,
        interneuron_id: NeuronId,
        call_id: ActivationId,
        slots: Vec<(ActivationId, PhaseId, u32)>,
        matched_edges: Vec<(EdgeId, RelationId, f32)>,
    ) -> Option<CandidateFit> {

        // Sum hit (`1 - error`) and partial-miss (`error`) scores across all matched edges.
        let mut matches = 0.0f32;
        let mut misses = 0.0f32;
        for &(_, _, error) in &matched_edges {
            matches += 1.0 - error;
            misses += error;
        }
        let fit = CandidateFit {
            interneuron_id,
            extend_call: Some(call_id),
            same_channel: self.check_same_channel(&slots),
            slots,
            matched_edges,
            missed_relation_ids: Vec::new(),
            matches,
            misses,
        };
        if fit.is_eligible() { Some(fit) } else { None }
    }

    // ─────────────────────── Unified New Call Fitting ────────────────────────

    /// Dispatch an anchored edge match to the advancing-cycle fitter or unified motif/closed-shape fitter.
    fn fit_new_call(
        &self,
        interneuron_id: NeuronId,
        def: &FuncDef,
        anchor_relation_idx: usize,
        anchor_edge_id: EdgeId,
        anchor_a: ActivationId,
        anchor_b: ActivationId,
        anchor_error: f32,
    ) -> Option<CandidateFit> {

        // Select the advancing-cycle walk or the unified motif/closed-shape walk.
        if def.is_advancing_cycle() {
            return self.fit_advancing_cycle(interneuron_id, def, anchor_relation_idx, anchor_a);
        }
        self.fit_motif_or_shape(
            interneuron_id,
            def,
            anchor_relation_idx,
            anchor_edge_id,
            anchor_a,
            anchor_b,
            anchor_error,
        )
    }

    /// Fit an open thread or closed spatial shape anchored on `relations[anchor_relation_idx]`.
    fn fit_motif_or_shape(
        &self,
        interneuron_id: NeuronId,
        def: &FuncDef,
        anchor_relation_idx: usize,
        anchor_edge_id: EdgeId,
        anchor_a: ActivationId,
        anchor_b: ActivationId,
        anchor_error: f32,
    ) -> Option<CandidateFit> {

        // Seed `placed`, `used`, and `matched_by_relation` with the anchor edge's two endpoints.
        let k = def.relations.len();
        let (b0, b1) = def.relation_beads(anchor_relation_idx);
        let mut placed: Vec<Option<ActivationId>> = vec![None; def.bead_count()];
        let mut used: FxHashSet<ActivationId> = FxHashSet::default();
        placed[b0] = Some(anchor_a);
        placed[b1] = Some(anchor_b);
        used.insert(anchor_a);
        used.insert(anchor_b);
        let mut matched_by_relation: Vec<Option<(EdgeId, f32)>> = vec![None; k];
        matched_by_relation[anchor_relation_idx] = Some((anchor_edge_id, anchor_error));

        // Walk outward in both directions from the anchor, then check any remaining loop-closing edges.
        self.walk_motif_forward(def, b1, &mut placed, &mut used, &mut matched_by_relation);
        self.walk_motif_backward(def, b0, &mut placed, &mut used, &mut matched_by_relation);
        if def.is_closed_shape() {
            self.close_placed_loop_edges(def, &placed, &mut matched_by_relation);
        }

        // Convert placed beads and matched relations into a scored `CandidateFit`.
        let slots = collect_placed_slots(def, &placed);
        let (matched_edges, missed_relation_ids, matches, misses) = score_motif_relations(def, matched_by_relation);
        let fit = CandidateFit {
            interneuron_id,
            extend_call: None,
            same_channel: self.check_same_channel(&slots),
            slots,
            matched_edges,
            missed_relation_ids,
            matches,
            misses,
        };
        if fit.is_eligible() { Some(fit) } else { None }
    }

    /// Walk forward along `def.relations` starting at bead `start_bead`, placing uncovered neighbors
    /// (and closing onto an already-placed bead when fitting a closed shape).
    fn walk_motif_forward(
        &self,
        def: &FuncDef,
        start_bead: usize,
        placed: &mut [Option<ActivationId>],
        used: &mut FxHashSet<ActivationId>,
        matched_by_relation: &mut [Option<(EdgeId, f32)>],
    ) {

        // Step forward up to `k - 1` relations, stopping at the first gap or already-placed bead.
        let mut cur = start_bead;
        for _ in 1..def.relations.len() {
            let Some((relation_idx, next)) = next_step_indices(def, cur, true) else {
                break;
            };
            let Some(cur_id) = placed[cur] else {
                break;
            };
            if let Some(target_id) = placed[next] {
                matched_by_relation[relation_idx] = matched_by_relation[relation_idx]
                    .or_else(|| self.find_best_edge_between(cur_id, target_id, &def.relations[relation_idx]));
                break;
            }
            let Some((edge_id, next_id, error)) =
                self.find_best_matching_edge(cur_id, &def.relations[relation_idx], true, used)
            else {
                break;
            };
            placed[next] = Some(next_id);
            used.insert(next_id);
            matched_by_relation[relation_idx] = Some((edge_id, error));
            cur = next;
        }
    }

    /// Walk backward along `def.relations` starting at bead `start_bead`, placing uncovered neighbors
    /// (and closing onto an already-placed bead when fitting a closed shape).
    fn walk_motif_backward(
        &self,
        def: &FuncDef,
        start_bead: usize,
        placed: &mut [Option<ActivationId>],
        used: &mut FxHashSet<ActivationId>,
        matched_by_relation: &mut [Option<(EdgeId, f32)>],
    ) {

        // Step backward up to `k - 1` relations, stopping at an already-matched relation, gap, or placed bead.
        let mut cur = start_bead;
        for _ in 1..def.relations.len() {
            let Some((relation_idx, prev)) = next_step_indices(def, cur, false) else {
                break;
            };
            if matched_by_relation[relation_idx].is_some() {
                break;
            }
            let Some(cur_id) = placed[cur] else {
                break;
            };
            if let Some(prev_id) = placed[prev] {
                matched_by_relation[relation_idx] =
                    self.find_best_edge_between(prev_id, cur_id, &def.relations[relation_idx]);
                break;
            }
            let Some((edge_id, prev_id, error)) =
                self.find_best_matching_edge(cur_id, &def.relations[relation_idx], false, used)
            else {
                break;
            };
            placed[prev] = Some(prev_id);
            used.insert(prev_id);
            matched_by_relation[relation_idx] = Some((edge_id, error));
            cur = prev;
        }
    }

    /// Check any remaining unmatched closed-shape relation whose both endpoints were placed.
    fn close_placed_loop_edges(
        &self,
        def: &FuncDef,
        placed: &[Option<ActivationId>],
        matched_by_relation: &mut [Option<(EdgeId, f32)>],
    ) {

        // Fill in closing edges between adjacent placed beads around the loop.
        let k = def.relations.len();
        for idx in 0..k {
            if matched_by_relation[idx].is_some() {
                continue;
            }
            if let (Some(u), Some(v)) = (placed[idx], placed[(idx + 1) % k]) {
                matched_by_relation[idx] = self.find_best_edge_between(u, v, &def.relations[idx]);
            }
        }
    }

    /// Rewind backward from `(anchor_a, anchor_relation_idx)` to the earliest uncovered activation of an advancing cycle.
    fn rewind_advancing_cycle(
        &self,
        def: &FuncDef,
        anchor_relation_idx: usize,
        anchor_a: ActivationId,
    ) -> (ActivationId, usize) {

        // Step backward along matching uncovered edges so `lap = 0` always begins at the start of the streak.
        let k = def.relations.len();
        let mut start_id = anchor_a;
        let mut start_bead = anchor_relation_idx;
        let mut seen: FxHashSet<ActivationId> = FxHashSet::default();
        seen.insert(start_id);
        for _ in 0..(MAX_LAPS as usize * k) {
            let prev_bead = (start_bead + k - 1) % k;
            let Some((_, prev_id, _)) =
                self.find_best_matching_edge(start_id, &def.relations[prev_bead], false, &seen)
            else {
                break;
            };
            start_id = prev_id;
            start_bead = prev_bead;
            seen.insert(start_id);
        }
        (start_id, start_bead)
    }

    /// Walk forward cyclically from `(start_activation_id, start_bead)` collecting slots and matched edges.
    fn walk_advancing_cycle(
        &self,
        def: &FuncDef,
        start_activation_id: ActivationId,
        start_bead: usize,
    ) -> (Vec<(ActivationId, PhaseId, u32)>, Vec<(EdgeId, RelationId, f32)>) {

        // Step forward assigning `lap = (step_count / k) as u32` until no matching uncovered edge remains.
        let k = def.relations.len();
        let mut used: FxHashSet<ActivationId> = FxHashSet::default();
        used.insert(start_activation_id);
        let mut slots = vec![(start_activation_id, def.phases[start_bead], 0)];
        let mut matched_edges = Vec::new();
        let mut cur_id = start_activation_id;
        let mut cur_bead = start_bead;
        let mut step_count = 0usize;
        for _ in 0..(MAX_LAPS as usize * k) {
            let relation = &def.relations[cur_bead];
            let Some((edge_id, next_id, error)) = self.find_best_matching_edge(cur_id, relation, true, &used) else {
                break;
            };
            used.insert(next_id);
            matched_edges.push((edge_id, relation.relation_id, error));
            step_count += 1;
            cur_bead = (cur_bead + 1) % k;
            slots.push((next_id, def.phases[cur_bead], (step_count / k) as u32));
            cur_id = next_id;
        }
        (slots, matched_edges)
    }

    /// Fit an advancing cycle by rewinding to the streak start, walking forward cyclically, and scoring strict majority.
    fn fit_advancing_cycle(
        &self,
        interneuron_id: NeuronId,
        def: &FuncDef,
        anchor_relation_idx: usize,
        anchor_a: ActivationId,
    ) -> Option<CandidateFit> {

        // Rewind to the earliest uncovered bead of the streak, then walk forward cyclically.
        let (start_id, start_bead) = self.rewind_advancing_cycle(def, anchor_relation_idx, anchor_a);
        let (slots, matched_edges) = self.walk_advancing_cycle(def, start_id, start_bead);

        // Sum hit/error scores and charge `1.0` per unmatched relation if fewer than one full lap matched.
        let mut matches = 0.0f32;
        let mut sum_error = 0.0f32;
        for &(_, _, error) in &matched_edges {
            matches += 1.0 - error;
            sum_error += error;
        }
        let unmatched = def.relations.len().saturating_sub(matched_edges.len());
        let missed_relation_ids = if unmatched > 0 {
            collect_missed_cycle_relations(def, &matched_edges)
        } else {
            Vec::new()
        };
        let fit = CandidateFit {
            interneuron_id,
            extend_call: None,
            same_channel: self.check_same_channel(&slots),
            slots,
            matched_edges,
            missed_relation_ids,
            matches,
            misses: sum_error + unmatched as f32,
        };
        if fit.is_eligible() { Some(fit) } else { None }
    }
}
