/// Recognition coordinator: matches new/lifted edges via `Thalamus` and applies winning fits on `Board`.

use rustc_hash::FxHashSet;

use super::frame_activity::FrameActivity;
use crate::board::{ActivationState, AppliedFit, Edge};
use crate::brain::Brain;
use crate::core::Offset;
use crate::dictionary::Function;
use crate::types::*;

impl Brain {
    /// Recognition: recognize known functions on the board to a fixed point without mutating definitions.
    /// Matches all active edges touching `base_activations` via `Thalamus` and loops `Board::apply_best_fit`
    /// across all hierarchy levels until no eligible fits remain.
    pub(crate) fn recognize_frame(
        &mut self,
        base_activations: Vec<ActivationId>,
        mut activity: FrameActivity,
    ) -> FrameActivity {

        // Nothing to recognize when the frame admitted no base activations.
        if base_activations.is_empty() {
            self.last_stats.levels = 0;
            return activity;
        }

        // Gather all active edges touching the frame's new base activations and run wave recognition.
        let initial_edge_ids: Vec<EdgeId> = self.board.get_edges(&base_activations).iter().map(|edge| edge.id).collect();
        let elected = self.recognize_edges(&initial_edge_ids, None, Some(&mut activity));

        // Record the deepest recognized Call height (`base = 0`, so `levels = max_height + 1`) for frame stats.
        let max_height = elected
            .iter()
            .filter_map(|&activation_id| self.board.activation(activation_id))
            .map(|activation| activation.height as usize)
            .max()
            .unwrap_or(0);
        self.last_stats.levels = max_height + 1;
        activity
    }

    /// Match `initial_edge_ids` against `Thalamus` and run synchronous recognition waves on `Board`
    /// until a wave elects no further fits.
    ///
    /// When `only_interneuron_id` is `Some(id)` (used after learning `Create` / `Update`), only
    /// that single interneuron's fits are assembled; subsequent waves still match lifted edges across
    /// all living functions so `Edge.relation_matches` stays complete across frames.
    pub(crate) fn recognize_edges(
        &mut self,
        initial_edge_ids: &[EdgeId],
        only_interneuron_id: Option<NeuronId>,
        mut activity: Option<&mut FrameActivity>,
    ) -> Vec<ActivationId> {

        // Track every apex elected across waves and every peer Call whose outside edges were lifted.
        let mut elected = Vec::new();
        let mut touched_peers = Vec::new();
        let mut wave_edge_ids = initial_edge_ids.to_vec();
        let mut match_filter = only_interneuron_id;

        // Advance one synchronous wave at a time until a wave elects no further fits.
        while !wave_edge_ids.is_empty() {

            // Match the current wave's frontier once and drain all non-overlapping winning fits on `Board`.
            let wave_elected = self.recognize_wave(
                &wave_edge_ids,
                match_filter,
                only_interneuron_id,
                activity.as_deref_mut(),
                &mut touched_peers,
            );
            if wave_elected.is_empty() {
                break;
            }

            // Collect all surviving edges touching Calls created or extended in this wave for the next wave.
            elected.extend(&wave_elected);
            wave_edge_ids = self.board.get_edges(&wave_elected).iter().map(|edge| edge.id).collect();

            // Subsequent waves match lifted edges against all living functions so stored matches stay complete.
            match_filter = None;
        }

        // Only peer interneurons that remain uncovered once recognition finishes enter learning activity.
        if let Some(activity_log) = activity {
            self.record_uncovered_peer_activity(&touched_peers, activity_log);
        }
        elected
    }

    /// Run one synchronous recognition wave: match `wave_edge_ids` once via `Thalamus`, then drain
    /// all non-overlapping winning fits on `Board` before matching any lifted edges.
    fn recognize_wave(
        &mut self,
        wave_edge_ids: &[EdgeId],
        match_filter: Option<NeuronId>,
        only_interneuron_id: Option<NeuronId>,
        mut activity: Option<&mut FrameActivity>,
        touched_peers: &mut Vec<ActivationId>,
    ) -> Vec<ActivationId> {

        // Match this wave's frontier once via `Thalamus` before applying any fits on `Board`.
        let mut wave_elected = Vec::new();
        let mut edge_matches = self.match_edges(wave_edge_ids, match_filter);

        // Repeatedly pop and apply the highest-ranked surviving fit until this wave is exhausted.
        while let Some(applied) = self.board.apply_best_fit(
            edge_matches,
            only_interneuron_id,
            self.frame_no,
            self.same_channel_tiebreak,
        ) {

            // Sync `Thalamus` observations and frame activity for the applied Call, then record its apex.
            self.observe_applied_fit(&applied, activity.as_deref_mut(), touched_peers);
            wave_elected.push(applied.apex);

            // Remaining pops in this wave consume already-indexed fits; lifted edges wait for the next wave.
            edge_matches = Vec::new();
        }
        wave_elected
    }

    /// Match every active edge in `edge_ids` against `Thalamus` (either all indexed functions or `only_interneuron_id`).
    pub(crate) fn match_edges(
        &self,
        edge_ids: &[EdgeId],
        only_interneuron_id: Option<NeuronId>,
    ) -> Vec<(EdgeId, Vec<RelationMatch>)> {

        // Produce one `(edge_id, relation_matches)` entry per live edge in `edge_ids`.
        let mut result = Vec::with_capacity(edge_ids.len());
        for &edge_id in edge_ids {

            // Skip edges that were already covered or absorbed before this batch ran.
            let Some(edge) = self.board.edge(edge_id) else {
                continue;
            };

            // Match both full endpoint stacks and any internal Call layers on `edge`.
            result.push((edge_id, self.match_edge(edge, only_interneuron_id)));
        }
        result
    }

    /// Match one active `edge`'s full stacks and internal Call layers against `Thalamus` without allocating.
    fn match_edge(&self, edge: &Edge, only_interneuron_id: Option<NeuronId>) -> Vec<RelationMatch> {

        // Match full endpoint stacks directly via `ActivationState`'s `StackFrame` view.
        let mut matches = self
            .thalamus
            .match_edge_stacks(&edge.a_stack, &edge.b_stack, &edge.offset, only_interneuron_id);

        // Match any Call sitting along `a_stack` (`idx >= 1`) as a live-Call extension candidate.
        if edge.a_stack.len() > 1 {
            self.match_stack_calls(
                &edge.a_stack,
                &edge.b_stack,
                &edge.offset,
                true,
                only_interneuron_id,
                &mut matches,
            );
        }

        // Mirror the Call-layer check along `b_stack` (negating the offset) when `b_stack` carries at least one Call.
        if edge.b_stack.len() > 1 {
            let negated_offset = edge.offset.negated();
            self.match_stack_calls(
                &edge.b_stack,
                &edge.a_stack,
                &negated_offset,
                false,
                only_interneuron_id,
                &mut matches,
            );
        }
        matches
    }

    /// Match every Call standing at index `>= 1` in `stack` at its sliced layer against `other_stack`.
    fn match_stack_calls(
        &self,
        stack: &[ActivationState],
        other_stack: &[ActivationState],
        call_to_other_offset: &Offset,
        call_on_a: bool,
        only_interneuron_id: Option<NeuronId>,
        out: &mut Vec<RelationMatch>,
    ) {

        // Index 0 is always a base leaf; every entry at `idx >= 1` is an interneuron Call covering `stack[..idx]`.
        for (idx, state) in stack.iter().enumerate().skip(1) {

            // When refreshing or recognizing a single interneuron, skip Calls belonging to other interneurons.
            if only_interneuron_id.is_some_and(|only| only != state.neuron_id) {
                continue;
            }

            // Test whether the Call at `idx` can extend across this edge from its sliced inner stack to `other_stack`.
            self.thalamus.match_call_layer(
                state.neuron_id,
                state.activation_id,
                state.phase_id,
                state.step,
                call_on_a,
                &stack[..idx],
                other_stack,
                call_to_other_offset,
                out,
            );
        }
    }

    /// Refresh stored `relation_matches` on `Board` for a single `interneuron_id` after learning mutated its `Function`.
    pub(crate) fn refresh_interneuron_edge_matches(&mut self, interneuron_id: NeuronId) {

        // Remove stale matches for `interneuron_id` from every active edge on `Board`.
        self.board.clear_relation_matches(interneuron_id);

        // Collect updated matches only for standing edges that can reference `interneuron_id` or its definition.
        let updated = self.collect_interneuron_edge_matches(interneuron_id);
        for (edge_id, matches) in updated {
            self.board.replace_interneuron_edge_matches(edge_id, interneuron_id, matches);
        }
    }

    /// Filter standing board edges against `interneuron_id`'s live `Function` endpoints and Calls,
    /// returning only non-empty `(edge_id, matches)` pairs.
    fn collect_interneuron_edge_matches(&self, interneuron_id: NeuronId) -> Vec<(EdgeId, Vec<RelationMatch>)> {

        // Stop early if `interneuron_id` was retired, has an empty definition, or the board has no active edges.
        if !self.thalamus.registry.is_alive(interneuron_id) || self.board.edges.is_empty() {
            return Vec::new();
        }
        let Some(def) = self.thalamus.def_of(interneuron_id) else {
            return Vec::new();
        };
        if def.is_empty() {
            return Vec::new();
        }

        // Match only edges whose top endpoints match a relation of `def` or whose stacks hold a Call of `interneuron_id`.
        let mut updated = Vec::new();
        for edge in self.board.edges.values() {
            if !Self::edge_may_match_interneuron(edge, interneuron_id, def) {
                continue;
            }
            let matches = self.match_edge(edge, Some(interneuron_id));
            if !matches.is_empty() {
                updated.push((edge.id, matches));
            }
        }
        updated
    }

    /// Fast O(k) pre-filter: whether `edge` carries a live Call of `interneuron_id` or its top endpoint
    /// neurons match any relation in `def` in either orientation.
    #[inline]
    fn edge_may_match_interneuron(edge: &Edge, interneuron_id: NeuronId, def: &Function) -> bool {
        edge.a_stack.contains_call(interneuron_id)
            || edge.b_stack.contains_call(interneuron_id)
            || Self::edge_matches_def_endpoints(edge, def)
    }

    /// Whether `edge`'s top endpoint neuron pair matches any relation of `def` in forward or reversed order.
    #[inline]
    fn edge_matches_def_endpoints(edge: &Edge, def: &Function) -> bool {

        // Compare top endpoint neuron IDs in both orientations against every relation in `def`.
        let top_a_id = edge.top_a().neuron_id;
        let top_b_id = edge.top_b().neuron_id;
        def.relations.iter().any(|relation| {
            let rel_a = relation.top_a().neuron_id;
            let rel_b = relation.top_b().neuron_id;
            (top_a_id == rel_a && top_b_id == rel_b) || (top_a_id == rel_b && top_b_id == rel_a)
        })
    }

    /// Re-match all functions for `edge_ids` whose stacks were rewritten (e.g. after `Inline-Merge` or `load_context`).
    pub(crate) fn refresh_edge_matches(&mut self, edge_ids: &[EdgeId]) {

        // Match each edge against all living functions and replace its stored `relation_matches`.
        if edge_ids.is_empty() {
            return;
        }
        let updated = self.match_edges(edge_ids, None);
        for (edge_id, matches) in updated {
            self.board.set_edge_matches(edge_id, matches);
        }
    }

    /// Recompute stored `relation_matches` across all standing edges on `Board` (used after `backup::load_context`).
    pub(crate) fn refresh_all_edge_matches(&mut self) {
        let all_edge_ids: Vec<EdgeId> = self.board.edges.keys().copied().collect();
        self.refresh_edge_matches(&all_edge_ids);
    }

    /// Build `Observation.inner` for a brand-new Call (`(relation_id, 1.0 - error)` for hits plus `(missed_id, 0.0)`).
    fn build_new_call_inner(
        &self,
        interneuron_id: NeuronId,
        matched_edges: &[(EdgeId, RelationId, f32)],
    ) -> Vec<(RelationId, f32)> {

        // Start with hit scores `(relation_id, 1.0 - error)` for every relation matched by this Call.
        let mut inner: Vec<(RelationId, f32)> = matched_edges
            .iter()
            .map(|&(_, relation_id, error)| (relation_id, 1.0 - error))
            .collect();

        // Advancing cycles that completed at least one full lap have no missed relations to append.
        let Some(def) = self.thalamus.def_of(interneuron_id) else {
            return inner;
        };
        if def.is_advancing_cycle() && matched_edges.len() >= def.relations.len() {
            return inner;
        }

        // Append a `0.0` miss entry for every relation in `def` that was not hit by `matched_edges`.
        let hit_ids: FxHashSet<RelationId> = matched_edges.iter().map(|&(_, relation_id, _)| relation_id).collect();
        for relation in &def.relations {
            if !hit_ids.contains(&relation.relation_id) {
                inner.push((relation.relation_id, 0.0));
            }
        }
        inner
    }

    /// Record `FrameActivity` and synchronize `Thalamus` observations for an `AppliedFit` placed by `Board`.
    fn observe_applied_fit(
        &mut self,
        applied: &AppliedFit,
        mut activity: Option<&mut FrameActivity>,
        touched_peers: &mut Vec<ActivationId>,
    ) {

        // Record the recognized interneuron and any covered child interneurons into `FrameActivity`.
        if let Some(ref mut activity_log) = activity {
            activity_log.record_interneuron(applied.interneuron_id);
            self.record_covered_interneurons(&applied.covered_children, activity_log);
        }

        // Skip observation updates during inference-only runs.
        if !self.learning {
            return;
        }

        // Synchronize `Thalamus` observations for either an in-place extension or a brand-new Call.
        if let Some(call_id) = applied.extended_call {
            self.observe_call_extension(call_id, applied, &mut activity, touched_peers);
            return;
        }
        self.observe_new_call(applied, touched_peers);
    }

    /// Synchronize `Thalamus` observations after `Board` extended an existing live Call `call_id` in place.
    fn observe_call_extension(
        &mut self,
        call_id: ActivationId,
        applied: &AppliedFit,
        activity: &mut Option<&mut FrameActivity>,
        touched_peers: &mut Vec<ActivationId>,
    ) {

        // Mark newly covered children as covered and attach lifted outside edges onto peer observations.
        self.sync_covered_children(&applied.covered_children, applied.interneuron_id);
        self.sync_lifted_peers(&applied.lifted_peers, touched_peers);

        // Score the newly matched inner edges and list every edge ID removed from the outside frontier.
        let inner: Vec<(RelationId, f32)> = applied
            .matched_edges
            .iter()
            .map(|&(_, relation_id, error)| (relation_id, 1.0 - error))
            .collect();
        let mut consumed_edge_ids: Vec<EdgeId> = applied.matched_edges.iter().map(|&(edge_id, _, _)| edge_id).collect();
        consumed_edge_ids.extend(applied.absorbed.iter().map(|snap| snap.edge_id));
        consumed_edge_ids.extend(applied.ancestor_absorbed.iter().map(|(_, snap)| snap.edge_id));

        // Update the extended Call's own live observation with the new inner hits, absorbed edges, and drops.
        let obs_id = self.board.activation(call_id).and_then(|a| a.observation_id);
        if let (Some(obs_id), Some(neuron)) = (obs_id, self.thalamus.neuron_mut(applied.interneuron_id)) {
            neuron.record_live_extension(obs_id, &inner, &applied.absorbed, &consumed_edge_ids);
        }

        // Propagate consumed and ancestor-absorbed edges up through every covering ancestor Call.
        self.record_ancestor_extensions(applied, &consumed_edge_ids, activity);
    }

    /// Record a brand-new Call's observation and update covered children and lifted peers in `Thalamus`.
    fn observe_new_call(
        &mut self,
        applied: &AppliedFit,
        touched_peers: &mut Vec<ActivationId>,
    ) {

        // Snapshot the new Call's outside edges and inner relation scores, then open its observation in `Thalamus`.
        let call_id = applied.apex;
        let phase_id = self.board.activation(call_id).map_or(0, |a| a.phase_id);
        let edges = self.board.get_activation_edges(call_id);
        let inner = self.build_new_call_inner(applied.interneuron_id, &applied.matched_edges);
        let obs_id = self.thalamus.neuron_mut(applied.interneuron_id).map(|neuron| {
            neuron.observe(None, call_id, phase_id, edges, applied.absorbed.clone(), inner)
        });

        // Attach the new `ObservationId` back onto the Call activation on `Board`.
        if let Some(call) = self.board.activation_mut(call_id) {
            call.observation_id = obs_id;
        }

        // Mark covered children as covered and attach lifted edges onto neighboring peer observations.
        self.sync_covered_children(&applied.covered_children, applied.interneuron_id);
        self.sync_lifted_peers(&applied.lifted_peers, touched_peers);
    }

    /// Record any covered child interneurons in `covered_children` so `update_functions` evaluates them
    /// (for `Inline-Merge` / `Leave` / `Cut-Split`) on the frame their `covered_by` changed.
    fn record_covered_interneurons(
        &self,
        covered_children: &[(ActivationId, NeuronId, NeuronKind, Option<ObservationId>)],
        activity_log: &mut FrameActivity,
    ) {

        // Notify learning whenever an existing Call activation is covered by a parent Call.
        for &(_, neuron_id, kind, _) in covered_children {
            if kind == NeuronKind::Inter {
                activity_log.record_interneuron(neuron_id);
            }
        }
    }

    /// Record any touched peer interneurons that remained uncovered at the end of recognition.
    fn record_uncovered_peer_activity(
        &self,
        touched_peers: &[ActivationId],
        activity_log: &mut FrameActivity,
    ) {

        // Check every peer Call whose outside edges changed during recognition.
        for &peer_activation_id in touched_peers {

            // Skip activations that no longer exist on the board.
            let Some(activation) = self.board.activation(peer_activation_id) else {
                continue;
            };

            // Only record peers still on the apex (covered peers were handled when covered).
            if activation.covered_by.is_none() {
                activity_log.record_interneuron(activation.neuron_id);
            }
        }
    }

    /// Mark `covered_by = Some(covering_interneuron_id)` on each covered child's live observation.
    fn sync_covered_children(
        &mut self,
        covered_children: &[(ActivationId, NeuronId, NeuronKind, Option<ObservationId>)],
        covering_interneuron_id: NeuronId,
    ) {

        // Update each covered child's live observation so its outside edges move to the covered partition.
        for &(_, child_neuron_id, _, child_obs_id) in covered_children {

            // Skip children that have no recorded observation (e.g. non-learning activations).
            let Some(obs_id) = child_obs_id else {
                continue;
            };

            // Record the covering interneuron on the child neuron's observation.
            if let Some(neuron) = self.thalamus.neuron_mut(child_neuron_id) {
                neuron.set_covered_by(obs_id, covering_interneuron_id);
            }
        }
    }

    /// Update each peer activation's live observation with its lifted edge and collect touched peer
    /// activation IDs so `recognize_edges` can record still-uncovered peers into `FrameActivity`.
    fn sync_lifted_peers(
        &mut self,
        lifted_peers: &[(EdgeId, ActivationId)],
        touched_peers: &mut Vec<ActivationId>,
    ) {

        // Merge each lifted edge snapshot into its peer activation's live observation.
        for &(edge_id, peer_activation_id) in lifted_peers {

            // Build the edge snapshot oriented outward from `peer_activation_id`'s own stack layer.
            let Some(snap) = self.board.edge(edge_id).and_then(|edge| edge.snapshot_from(peer_activation_id)) else {
                continue;
            };

            // Look up the peer activation's neuron, kind, phase, and live `ObservationId`.
            let Some((peer_neuron_id, peer_kind, peer_phase, peer_obs_id)) = self
                .board
                .activation(peer_activation_id)
                .and_then(|a| Some((a.neuron_id, a.kind, a.phase_id, a.observation_id?)))
            else {
                continue;
            };

            // Attach the lifted outside edge to the peer's existing observation in `Thalamus`.
            if let Some(neuron) = self.thalamus.neuron_mut(peer_neuron_id) {
                neuron.observe(Some(peer_obs_id), peer_activation_id, peer_phase, vec![snap], Vec::new(), Vec::new());
            }

            // Track touched interneuron peers so still-uncovered ones enter `FrameActivity` after recognition.
            if peer_kind == NeuronKind::Inter {
                touched_peers.push(peer_activation_id);
            }
        }
    }

    /// Update every covering ancestor Call's live observation after a covered Call extended.
    fn record_ancestor_extensions(
        &mut self,
        applied: &AppliedFit,
        consumed_edge_ids: &[EdgeId],
        activity: &mut Option<&mut FrameActivity>,
    ) {

        // Update each covering ancestor above the extended Call in bottom-up order.
        for &ancestor in &applied.covering {

            // Look up the ancestor's interneuron and live `ObservationId`.
            let Some((ancestor_neuron_id, ancestor_obs_id)) = self
                .board
                .activation(ancestor)
                .and_then(|a| Some((a.neuron_id, a.observation_id?)))
            else {
                continue;
            };

            // Gather any edges absorbed directly inside this specific ancestor Call.
            let absorbed: Vec<_> = applied
                .ancestor_absorbed
                .iter()
                .filter(|(by, _)| *by == ancestor)
                .map(|(_, snap)| snap.clone())
                .collect();

            // Record the absorbed edges and drop consumed outside edges on the ancestor's observation.
            if let Some(neuron) = self.thalamus.neuron_mut(ancestor_neuron_id) {
                neuron.record_live_extension(ancestor_obs_id, &[], &absorbed, consumed_edge_ids);
            }

            // Mark the ancestor interneuron active so learning re-evaluates it on this frame.
            if let Some(activity_log) = activity.as_deref_mut() {
                activity_log.record_interneuron(ancestor_neuron_id);
            }
        }
    }
}
