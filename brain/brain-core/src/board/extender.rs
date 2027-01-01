/// Recognition Phase 1 (`Board` Call extension):
/// Find, rank, prune, and apply 1-neighbor `CallExtension`s locally using each Call's `Activation.function`
/// (zero `Thalamus` calls), removing consumed or lifted edges from `wave_edge_ids`.

use std::cmp::Reverse;

use rustc_hash::{FxHashMap, FxHashSet};

use super::activation::Activation;
use super::activation_stack::ActivationStack;
use super::board::Board;
use super::call_extension::CallExtension;
use super::edge::Edge;
use super::types::ExtendedEdges;
use crate::board::{ActivationState, AppliedCallExtension};
use crate::core::{ActivationDimensions, Position};
use crate::dictionary::Function;
use crate::types::*;

impl Board {
    /// Phase 1 of recognition: extend Calls touching `wave_edge_ids` locally using each Call's `function`
    /// (zero `Thalamus` calls), sorting competing 1-neighbor proposals, applying winners in place, and
    /// removing consumed or lifted edges from `wave_edge_ids` so only untouched edges enter Phase 2.
    pub fn extend_wave_calls(&mut self, edge_ids: &mut Vec<EdgeId>) -> Vec<AppliedCallExtension> {

        // Collect all 1-neighbor `CallExtension` proposals on `edge_ids` and apply non-conflicting winners.
        let extensions = self.get_call_extensions(edge_ids);
        self.apply_call_extensions(extensions, edge_ids)
    }

    /// Extend only existing Calls belonging to `interneuron_id` across `edge_ids`, removing any
    /// consumed or lifted edges from `edge_ids` (used right after learning mutates `interneuron_id`).
    pub fn extend_interneuron_calls(
        &mut self,
        interneuron_id: NeuronId,
        edge_ids: &mut Vec<EdgeId>,
    ) -> Vec<AppliedCallExtension> {

        // Collect `CallExtension` proposals on `edge_ids`, keep only `interneuron_id`, and apply winners.
        let mut extensions = self.get_call_extensions(edge_ids);
        extensions.retain(|extension| {
            self.activations
                .get(&extension.call_id)
                .is_some_and(|call| call.neuron_id == interneuron_id)
        });
        self.apply_call_extensions(extensions, edge_ids)
    }

    /// Greedily pop and apply sorted `extensions` in priority order, removing consumed or lifted edges
    /// from `edge_ids` so only untouched edges remain.
    fn apply_call_extensions(
        &mut self,
        mut extensions: Vec<CallExtension>,
        edge_ids: &mut Vec<EdgeId>,
    ) -> Vec<AppliedCallExtension> {

        // Pop the highest-priority extension, prune conflicting proposals, and apply it in place.
        let mut applied = Vec::new();
        while let Some(extension) = extensions.pop() {

            // Drop remaining proposals targeting the same neighbor or `(call, phase, lap)` before mutating the board.
            Self::prune_invalidated_extensions(&mut extensions, &extension);

            // Apply the winning extension directly onto `extension.call_id` and record its board receipt.
            applied.push(self.apply_call_extension(extension));
        }

        // Remove edges consumed or lifted during Phase 1 so `edge_ids` holds only untouched edges.
        if !applied.is_empty() {
            self.remove_touched_wave_edges(edge_ids, &applied);
        }
        applied
    }

    /// Collect all 1-neighbor `CallExtension` proposals directly from `edge_ids` and sort them
    /// worst-to-best so `Vec::pop` always returns the highest-priority extension.
    fn get_call_extensions(&self, edge_ids: &[EdgeId]) -> Vec<CallExtension> {

        // Inspect only edges on the current wave frontier (old untouched edges cannot open new extensions).
        let mut extensions = Vec::new();
        for &edge_id in edge_ids {
            let Some(edge) = self.edges.get(&edge_id) else { continue; };
            self.collect_edge_extensions(edge, &mut extensions);
        }

        // Sort once worst-to-best (`Vec::retain` preserves this order when pruning invalidated entries).
        extensions.sort_by_cached_key(|extension| self.extension_sort_key(extension));
        extensions
    }

    /// Collect 1-neighbor `CallExtension` proposals for every Call sitting at layer `>= 1` on `edge`.
    fn collect_edge_extensions(&self, edge: &Edge, extensions: &mut Vec<CallExtension>) {
        self.collect_stack_edge_extensions(edge, &edge.a_stack, extensions);
        self.collect_stack_edge_extensions(edge, &edge.b_stack, extensions);
    }

    /// Check every covering Call frame (`layer >= 1`) in `stack` for a 1-neighbor extension across `edge`.
    fn collect_stack_edge_extensions(&self, edge: &Edge, stack: &ActivationStack, extensions: &mut Vec<CallExtension>) {

        // Evaluate each live covering Call on `stack` against `edge` and merge any match into `extensions`.
        for call_id in stack.get_call_ids() {
            let call = self.activations.get(&call_id).expect("edge stack references missing Call");
            assert_eq!(call.kind, NeuronKind::Inter, "edge stack layer >= 1 references non-Call activation");
            let Some(function) = call.function.as_ref() else { continue; };
            assert!(!function.is_empty(), "Call activation carries empty Function");
            if let Some(extension) = self.find_edge_extension(edge, call_id, call, function) {
                Self::merge_call_extension(extensions, extension);
            }
        }
    }

    /// Check one external edge of `call_id` against the relations adjacent to `call_state.phase_id`
    /// in `function`, returning a single-edge `CallExtension` if it fits an uncovered `(phase, lap)`.
    fn find_edge_extension(
        &self,
        edge: &Edge,
        call_id: ActivationId,
        call: &Activation,
        function: &Function,
    ) -> Option<CallExtension> {

        // Slice `edge` at `call_id`'s stack layer and verify board edge/stack invariants.
        let (call_state, call_stack, neighbor_stack, offset, neighbor_id) =
            edge.slice_for_call(call_id).expect("activation_edges references edge without call_id at layer >= 1");
        assert_ne!(neighbor_id, call_id, "active edge has call_id on both ends");
        assert_ne!(
            edge.top_a().activation_id,
            edge.top_b().activation_id,
            "active edge shares the same apex on both ends"
        );
        assert!(!call.covers_activation(neighbor_id), "active edge top is already covered by call");
        let neighbor = self.activations.get(&neighbor_id).expect("active edge top missing from board activations");
        assert!(neighbor.covered_by.is_none(), "active edge top is already covered");

        // Match the edge's offset and stacks against the relations of `call_state.phase_id` in `function`.
        let (relation_id, target_phase, target_lap, error) =
            function.match_phase_relation(call_state.phase_id, call_state.lap, call_stack, neighbor_stack, &offset)?;

        // Skip if `(target_phase, target_lap)` was already filled — either by an earlier live activation
        // (another uncovered neighbor sits at the same offset) or by a pruned earlier lap of an advancing cycle.
        if call.covers_phase(target_phase, target_lap) { return None; }

        // Build the single-edge `CallExtension` proposal for this open `(target_phase, target_lap)`.
        Some(CallExtension {
            call_id,
            neighbor_id,
            target_phase,
            lap: target_lap,
            matched_edges: vec![(edge.id, relation_id, error)],
        })
    }

    /// Merge one single-edge `CallExtension` into `extensions`, combining `matched_edges` on matching
    /// `(call_id, neighbor_id, target_phase, lap)` or appending it if new.
    fn merge_call_extension(extensions: &mut Vec<CallExtension>, incoming: CallExtension) {

        // Merge into an existing `CallExtension` for `(call_id, neighbor_id, target_phase, lap)` if already present.
        if let Some(existing) = extensions.iter_mut().find(|ext| {
            ext.call_id == incoming.call_id
                && ext.neighbor_id == incoming.neighbor_id
                && ext.target_phase == incoming.target_phase
                && ext.lap == incoming.lap
        }) {
            let (edge_id, relation_id, error) = incoming.matched_edges[0];
            existing.add_or_replace_edge(edge_id, relation_id, error);
            return;
        }

        // Otherwise append this as a new 1-neighbor `CallExtension` proposal.
        extensions.push(incoming);
    }

    /// Deterministic worst-to-best priority tuple for sorting `CallExtension` proposals.
    fn extension_sort_key(
        &self,
        extension: &CallExtension,
    ) -> (i64, i64, bool, Reverse<NeuronId>, Reverse<ActivationId>, Reverse<ActivationId>, Reverse<PhaseId>, Reverse<i32>) {

        // Quantize float scores to micro-units (`1e-6`) and pair with deterministic tie-breakers.
        let net_micros = (extension.net_savings() * 1_000_000.0).round() as i64;
        let neg_miss_micros = -((extension.misses() * 1_000_000.0).round() as i64);

        // TODO: same-channel tie-breaking may be an area of experimentation (e.g., whether cross-channel fits should compete equally).
        let same_channel = self.activations.get(&extension.neighbor_id).and_then(|a| a.channel).is_some();
        let interneuron_id = self.activations[&extension.call_id].neuron_id;
        (
            net_micros,
            neg_miss_micros,
            same_channel,
            Reverse(interneuron_id),
            Reverse(extension.neighbor_id),
            Reverse(extension.call_id),
            Reverse(extension.target_phase),
            Reverse(extension.lap),
        )
    }

    /// Drop remaining extension proposals invalidated by `chosen`:
    /// any proposal targeting `chosen.neighbor_id`, and any proposal on `chosen.call_id`
    /// targeting the same chosen (target_phase, lap)
    fn prune_invalidated_extensions(extensions: &mut Vec<CallExtension>, chosen: &CallExtension) {

        // Retain only proposals whose neighbor is still uncovered and whose Call `(phase, lap)` was not just claimed.
        extensions.retain(|extension| {

            // The neighbor `chosen.neighbor_id` is about to be covered, so no other proposal may claim it.
            if extension.neighbor_id == chosen.neighbor_id { return false; }

            // On the winning Call, drop competing proposals for the now-filled `(target_phase, lap)`.
            if extension.call_id == chosen.call_id
                && extension.target_phase == chosen.target_phase
                && extension.lap == chosen.lap
            {
                return false;
            }
            true
        });
    }

    /// Apply a winning `CallExtension` proposal on the board and return its `AppliedCallExtension`.
    fn apply_call_extension(&mut self, extension: CallExtension) -> AppliedCallExtension {

        // Read the Call's interneuron and snapshot the target neighbor before `extend_call` marks it covered.
        let interneuron_id = self.activations[&extension.call_id].neuron_id;
        let new_slots = [(extension.neighbor_id, extension.target_phase, extension.lap)];
        let covered_children = self.snapshot_covered_children(&new_slots);

        // Remove the matched boundary edges, cover the neighbor, update Call/ancestor metadata, and lift/absorb its remaining edges.
        let matched_edge_ids: Vec<EdgeId> = extension.matched_edges.iter().map(|&(edge_id, _, _)| edge_id).collect();
        let extended = self.extend_call(extension.call_id, &new_slots, &matched_edge_ids);

        // Package the board changes into an `AppliedCallExtension` receipt for Phase 4 observation syncing.
        AppliedCallExtension {
            interneuron_id,
            call_id: extension.call_id,
            apex: extended.apex,
            covered_children,
            matched_edges: extension.matched_edges,
            absorbed: extended.absorbed,
            covering: extended.covering,
            ancestor_absorbed: extended.ancestor_absorbed,
            lifted_peers: extended.lifted_peers,
        }
    }

    /// Extend an existing Call `call_id` in place with newly covered activations & matched edges
    /// (uncovered or under its covering Calls), returning the resulting `ExtendedEdges`.
    fn extend_call(
        &mut self,
        call_id: ActivationId,
        new_slots: &[(ActivationId, PhaseId, i32 /* lap */)],
        matched_edge_ids: &[EdgeId],
    ) -> ExtendedEdges {

        // Read existing Call metadata and its covering ancestor chain up to the apex.
        let call = &self.activations[&call_id];
        let (call_neuron_id, base_step) = (call.neuron_id, call.covers.len() as u32);
        let ancestors = self.list_covering_states(call_id);
        let apex = ancestors.last().map_or(call_id, |s| s.activation_id);
        let mut chain: Vec<ActivationId> = vec![call_id];
        chain.extend(ancestors.iter().map(|s| s.activation_id));

        // Remove the matched boundary edges from the active board before mutating child coverage.
        self.remove_edges(matched_edge_ids);

        // Mark each newly absorbed child as covered by `call_id` and compute updated metadata, height, and tip.
        let (slot_by_activation_id, extra_dimensions, any_strong, max_height, tip_new) =
            self.mark_extended_children(call_id, call_neuron_id, base_step, new_slots);

        // Update `call_id`'s covers, dimensions, tip, and frame filing in place.
        self.apply_extension_to_call(
            call_id,
            new_slots,
            &extra_dimensions,
            any_strong,
            max_height,
            tip_new,
        );

        // Propagate updated dimensions, strength, and height upward to any covering ancestor Calls.
        self.update_covering_ancestors(&ancestors, &extra_dimensions, any_strong, max_height);

        // Gather all remaining active edges touching the newly covered children.
        let touching = self.collect_touching_edges(new_slots);

        // Lift each remaining touching edge through `chain` or absorb it if both ends now share a Call in `chain`.
        let mut extended = ExtendedEdges { apex, covering: chain[1..].to_vec(), ..Default::default() };
        for edge_id in touching {
            self.lift_or_absorb_extended_edge(
                edge_id,
                call_id,
                &ancestors,
                &chain,
                &slot_by_activation_id,
                &mut extended,
            );
        }
        extended
    }

    /// Mark newly extended children as covered by `call_id` and compute updated Call metadata, height, and tip.
    fn mark_extended_children(
        &mut self,
        call_id: ActivationId,
        call_neuron_id: NeuronId,
        base_step: u32,
        new_slots: &[(ActivationId, PhaseId, i32)],
    ) -> (
        FxHashMap<ActivationId, ActivationState>,
        ActivationDimensions,
        bool,
        u32,
        Option<(Position, PhaseId, i32, u32)>,
    ) {

        // Seed accumulated Call metadata from the existing Call activation.
        let frame_no = self.frame_no();
        let call = &self.activations[&call_id];
        let mut extra_dimensions = call.activation_dimensions.clone();
        let mut any_strong = call.strong;
        let mut max_height = call.height;
        let mut slot_by_activation_id: FxHashMap<ActivationId, ActivationState> = FxHashMap::default();
        let mut tip_new: Option<(Position, PhaseId, i32, u32)> = None;

        // Mark each new child covered and fold its dimensions, strength, height, and latest-time tip.
        for (offset_idx, &(child_id, phase_id, lap)) in new_slots.iter().enumerate() {
            let step = base_step + offset_idx as u32;
            let state = ActivationState { activation_id: call_id, neuron_id: call_neuron_id, phase_id, lap, step };
            slot_by_activation_id.insert(child_id, state);
            let Some(child) = self.activations.get_mut(&child_id) else { continue; };
            child.covered_by = Some(state);
            child.covered_frame = Some(frame_no);
            if tip_new.as_ref().map_or(true, |(pos, _, _, _)| child.pos[0] >= pos[0]) {
                tip_new = Some((child.pos.clone(), phase_id, lap, step));
            }
            extra_dimensions = extra_dimensions.union(&child.activation_dimensions);
            any_strong |= child.strong;
            max_height = max_height.max(child.height + 1);
        }
        (slot_by_activation_id, extra_dimensions, any_strong, max_height, tip_new)
    }

    /// Apply extended children's metadata, tip (never regressing backward in time), and covers onto `call_id`,
    /// re-filing `call_id` under its new tip frame whenever the frame number advances.
    #[allow(clippy::too_many_arguments)]
    fn apply_extension_to_call(
        &mut self,
        call_id: ActivationId,
        new_slots: &[(ActivationId, PhaseId, i32)],
        extra_dimensions: &ActivationDimensions,
        any_strong: bool,
        max_height: u32,
        tip_new: Option<(Position, PhaseId, i32, u32)>,
    ) {

        // Append newly covered children and update dimensions, strength, and height.
        let Some(call) = self.activations.get_mut(&call_id) else { return; };
        let old_frame = call.pos[0] as FrameNumber;
        call.covers.extend_from_slice(new_slots);
        call.activation_dimensions = extra_dimensions.clone();
        call.strong = any_strong;
        assert!(
            (max_height as usize) <= MAX_CALL_DEPTH,
            "call depth {} exceeded MAX_CALL_DEPTH ({})",
            max_height,
            MAX_CALL_DEPTH
        );
        call.height = max_height;

        // Advance the Call's tip only when `tip_new` does not regress in time (or backward in lap on the same frame).
        let Some((tip_pos, tip_phase, tip_lap, tip_step)) = tip_new else { return; };
        if tip_pos[0] < call.pos[0] || (tip_pos[0] == call.pos[0] && tip_lap < call.lap) { return; }
        if tip_pos[0] > call.pos[0] {
            call.past_tips.push((old_frame, call.phase_id, call.pos.clone()));
        }
        let new_frame = tip_pos[0] as FrameNumber;
        call.pos = tip_pos;
        call.phase_id = tip_phase;
        call.lap = tip_lap;
        call.step = tip_step;

        // Re-file `call_id` into `self.frames[new_frame].calls` whenever its tip moved to a different frame.
        if new_frame != old_frame {
            self.file_under_frame(call_id, new_frame);
        }
    }

    /// List Call `activation_id` in the frame record of `frame` and in no other.
    fn file_under_frame(&mut self, activation_id: ActivationId, frame: FrameNumber) {

        // Remove `activation_id` from any prior frame record, then append it to `frame` (or the latest frame).
        for fr in self.frames.iter_mut() {
            fr.calls.retain(|&id| id != activation_id);
        }
        self.push_call_to_frame(activation_id, frame);
    }

    /// Propagate updated dimensions, strength, and height to covering ancestor Calls
    /// while preserving each ancestor's anchor `pos`.
    fn update_covering_ancestors(
        &mut self,
        ancestors: &[ActivationState],
        extra_dimensions: &ActivationDimensions,
        any_strong: bool,
        child_height: u32,
    ) {

        // Propagate dimensions, strength, and height upward from nearest covering Call to the apex.
        let mut below_height = child_height;
        for state in ancestors {
            let Some(ancestor) = self.activations.get_mut(&state.activation_id) else { continue; };
            ancestor.activation_dimensions = ancestor.activation_dimensions.union(extra_dimensions);
            ancestor.strong |= any_strong;
            ancestor.height = ancestor.height.max(below_height + 1);
            assert!(
                (ancestor.height as usize) <= MAX_CALL_DEPTH,
                "call depth {} exceeded MAX_CALL_DEPTH ({})",
                ancestor.height,
                MAX_CALL_DEPTH
            );
            below_height = ancestor.height;
        }
    }

    /// Lift one edge touching newly covered children through `chain` (`[call_id, ancestors...]`),
    /// absorbing it at the lowest Call standing on both ends or indexing it under every Call in `chain`.
    fn lift_or_absorb_extended_edge(
        &mut self,
        edge_id: EdgeId,
        call_id: ActivationId,
        ancestors: &[ActivationState],
        chain: &[ActivationId],
        slot_by_activation_id: &FxHashMap<ActivationId, ActivationState>,
        extended: &mut ExtendedEdges,
    ) {

        // Resolve which endpoint(s) were covered, clear stale matches, and push `chain` onto those stack(s).
        let Some((a_new, b_new)) = self.prepare_covered_edge_lift(edge_id, slot_by_activation_id) else { return; };
        let Some(edge) = self.edges.get_mut(&edge_id) else { return; };
        let old_top_a = (edge.top_a().neuron_id, edge.top_a().phase_id);
        let old_top_b = (edge.top_b().neuron_id, edge.top_b().phase_id);
        let offset = edge.offset.clone();
        if let Some(sa) = a_new {
            edge.a_stack.push(sa);
            edge.a_stack.extend_from_slice(ancestors);
        }
        if let Some(sb) = b_new {
            edge.b_stack.push(sb);
            edge.b_stack.extend_from_slice(ancestors);
        }
        let new_top_a = (edge.top_a().neuron_id, edge.top_a().phase_id);
        let new_top_b = (edge.top_b().neuron_id, edge.top_b().phase_id);

        // Absorb the edge if both ends now pass through any Call in `chain`.
        let depth_a = chain.iter().position(|id| edge.a_stack.contains_activation(*id));
        let depth_b = chain.iter().position(|id| edge.b_stack.contains_activation(*id));
        if let (Some(da), Some(db)) = (depth_a, depth_b) {
            self.unindex_top_endpoint_pair(edge_id, old_top_a, old_top_b, &offset);
            self.absorb_extended_edge(edge_id, call_id, chain[da.max(db)], extended);
            return;
        }

        // Otherwise notify both stacks, retarget top-endpoint indexes, and index `edge_id` under `chain`.
        let other_stack = if a_new.is_some() { &edge.b_stack } else { &edge.a_stack };
        extended.lifted_peers.extend(other_stack.iter().map(|frame| (edge_id, frame.activation_id)));
        extended.lifted_peers.extend(chain.iter().map(|&cid| (edge_id, cid)));
        self.retarget_edge_top_neurons(edge_id, old_top_a, old_top_b, new_top_a, new_top_b, &offset);
        self.index_edge_for_activations(edge_id, chain);
    }

    /// Absorb an extended edge into `absorber` (either `call_id` or a covering ancestor) and remove it from `self.edges`.
    fn absorb_extended_edge(
        &mut self,
        edge_id: EdgeId,
        call_id: ActivationId,
        absorber: ActivationId,
        extended: &mut ExtendedEdges,
    ) {

        // Truncate both stack snapshots to `absorber`'s level and unindex the absorbed edge from all stack activations.
        let Some(edge) = self.edges.remove(&edge_id) else { return; };
        self.unindex_edge_stacks(&edge);
        let mut snap = edge.snapshot();
        let cut_a = edge.a_stack.position_of_activation(absorber).map_or(snap.end_a.len(), |i| i + 1);
        let cut_b = edge.b_stack.position_of_activation(absorber).map_or(snap.end_b.len(), |i| i + 1);
        snap.end_a.truncate(cut_a);
        snap.end_b.truncate(cut_b);

        // Route the absorbed snapshot to the extended Call or the absorbing ancestor.
        if absorber == call_id {
            extended.absorbed.push(snap);
        }
        else {
            extended.ancestor_absorbed.push((absorber, snap));
        }
    }

    /// Index `edge_id` under every `ActivationId` in `activation_ids`.
    fn index_edge_for_activations(&mut self, edge_id: EdgeId, activation_ids: &[ActivationId]) {
        for &activation_id in activation_ids {
            self.activation_edges.entry(activation_id).or_default().push(edge_id);
        }
    }

    /// Remove from `wave_edge_ids` every edge consumed or lifted during `applied` Phase-1 extensions.
    fn remove_touched_wave_edges(&self, wave_edge_ids: &mut Vec<EdgeId>, applied: &[AppliedCallExtension]) {

        // Collect lifted edges so they wait for the next wave alongside edges removed from `self.edges`.
        let mut lifted: FxHashSet<EdgeId> = FxHashSet::default();
        for extension in applied {
            lifted.extend(extension.lifted_peers.iter().map(|&(edge_id, _)| edge_id));
        }
        wave_edge_ids.retain(|edge_id| !lifted.contains(edge_id) && self.edges.contains_key(edge_id));
    }
}
