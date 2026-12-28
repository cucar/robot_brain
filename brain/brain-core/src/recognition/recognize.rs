/// Recognition coordinator: batches edge matching and wave observation syncs through `Thalamus`
/// while running greedy fit election locally on `Board`.

use rustc_hash::FxHashSet;

use super::frame_activity::FrameActivity;
use crate::board::AppliedFit;
use crate::brain::Brain;
use crate::storage::RecognitionOp;
use crate::types::*;

impl Brain {
    /// Recognition: recognize known functions on the board to a fixed point without mutating functions.
    /// Matches all active edges touching `base_activations` via `Thalamus` and loops synchronous waves
    /// until no eligible fits remain.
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
        let initial_edge_ids = self.board.get_activations_edge_ids(&base_activations);
        let elected = self.recognize_edges(&initial_edge_ids, None, Some(&mut activity));

        // Record the deepest recognized Call height (`base = 0`, so `levels = max_height + 1`) for frame stats.
        self.last_stats.levels = self.board.max_height(&elected) + 1;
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
        let mut activation_ids = Vec::new();
        let mut touched_peers = Vec::new();
        let mut wave_edge_ids = initial_edge_ids.to_vec();
        let mut match_filter = only_interneuron_id;

        // Advance one synchronous wave at a time until a wave elects no further fits.
        while !wave_edge_ids.is_empty() {

            // Match the current wave's frontier in one batch, drain winning fits on `Board`, then sync observations.
            let wave_activation_ids = self.recognize_wave(
                &wave_edge_ids,
                match_filter,
                only_interneuron_id,
                activity.as_deref_mut(),
                &mut touched_peers,
            );
            if wave_activation_ids.is_empty() {
                break;
            }

            // Collect all surviving edges touching Calls created or extended in this wave for the next wave.
            activation_ids.extend(&wave_activation_ids);
            wave_edge_ids = self.board.get_activations_edge_ids(&wave_activation_ids);

            // Subsequent waves match lifted edges against all living functions so stored matches stay complete.
            match_filter = None;
        }

        // Only peer interneurons that remain uncovered once recognition finishes enter learning activity.
        if let Some(activity_log) = activity {
            self.record_uncovered_peer_activity(&touched_peers, activity_log);
        }
        activation_ids
    }

    /// Run one synchronous recognition wave in four clear phases:
    /// 1. Phase 1 (local `Board`): extend Calls touching `wave_edge_ids` using each Call's `function`.
    /// 2. Phase 2 (`Thalamus` batch): match untouched frontier edges in `wave_edge_ids` for brand-new Calls.
    /// 3. Phase 3 (local `Board`): assemble and greedily elect winning brand-new Calls.
    /// 4. Phase 4 (`Thalamus` batch): snapshot new Call outside edges and flush wave observations in one batch.
    fn recognize_wave(
        &mut self,
        wave_edge_ids: &[EdgeId],
        match_filter: Option<NeuronId>,
        only_interneuron_id: Option<NeuronId>,
        mut activity: Option<&mut FrameActivity>,
        touched_peers: &mut Vec<ActivationId>,
    ) -> Vec<ActivationId> {

        // Phase 1: extend existing Calls locally on `Board` before matching remaining edges for new Calls.
        let mut wave_activation_ids = Vec::new();
        let mut wave_ops: Vec<(NeuronId, RecognitionOp)> = Vec::new();
        let mut new_call_indices: Vec<(usize, ActivationId)> = Vec::new();
        let lifted_in_phase1 = self.extend_wave_calls(
            wave_edge_ids,
            only_interneuron_id,
            activity.as_deref_mut(),
            touched_peers,
            &mut wave_activation_ids,
            &mut wave_ops,
        );

        // Phase 2 & 3: match surviving untouched frontier edges in `Thalamus`, then elect brand-new Calls.
        let remaining_edge_ids: Vec<EdgeId> = wave_edge_ids
            .iter()
            .copied()
            .filter(|edge_id| !lifted_in_phase1.contains(edge_id) && self.board.edge(*edge_id).is_some())
            .collect();
        if !remaining_edge_ids.is_empty() {
            let edge_matches = self.match_board_edges(&remaining_edge_ids, match_filter);
            self.elect_wave_new_calls(
                edge_matches,
                only_interneuron_id,
                activity.as_deref_mut(),
                touched_peers,
                &mut wave_activation_ids,
                &mut wave_ops,
                &mut new_call_indices,
            );
        }

        // Phase 4: snapshot final post-wave outside edges for newly created Calls and flush the wave batch.
        if self.learning && !wave_ops.is_empty() {
            self.populate_new_call_edges(&mut wave_ops, &new_call_indices);
            self.flush_recognition_batch(wave_ops);
        }
        wave_activation_ids
    }

    /// Phase 1 helper: extend existing Calls touching `wave_edge_ids` locally on `Board`, returning
    /// the set of `EdgeId`s lifted onto those Calls (which wait for the next wave).
    fn extend_wave_calls(
        &mut self,
        wave_edge_ids: &[EdgeId],
        only_interneuron_id: Option<NeuronId>,
        mut activity: Option<&mut FrameActivity>,
        touched_peers: &mut Vec<ActivationId>,
        wave_activation_ids: &mut Vec<ActivationId>,
        wave_ops: &mut Vec<(NeuronId, RecognitionOp)>,
    ) -> FxHashSet<EdgeId> {

        // Apply all winning local Call extensions and stage their activity and observation updates.
        let extensions = self.board.extend_calls(wave_edge_ids, only_interneuron_id);
        let mut lifted_edge_ids: FxHashSet<EdgeId> = FxHashSet::default();
        let mut unused_new_indices = Vec::new();
        for applied in extensions {
            lifted_edge_ids.extend(applied.lifted_peers.iter().map(|&(edge_id, _)| edge_id));
            let apex = applied.apex;
            self.stage_applied_fit(
                applied,
                activity.as_deref_mut(),
                touched_peers,
                wave_ops,
                &mut unused_new_indices,
            );
            wave_activation_ids.push(apex);
        }
        lifted_edge_ids
    }

    /// Phase 3 helper: drain all non-overlapping winning brand-new Calls on `Board` and stage their ops.
    #[allow(clippy::too_many_arguments)]
    fn elect_wave_new_calls(
        &mut self,
        mut edge_matches: Vec<(EdgeId, Vec<RelationMatch>)>,
        only_interneuron_id: Option<NeuronId>,
        mut activity: Option<&mut FrameActivity>,
        touched_peers: &mut Vec<ActivationId>,
        wave_activation_ids: &mut Vec<ActivationId>,
        wave_ops: &mut Vec<(NeuronId, RecognitionOp)>,
        new_call_indices: &mut Vec<(usize, ActivationId)>,
    ) {

        // Pop winning new-Call fits until `FitIndex` is empty; lifted edges wait for the next wave.
        while let Some(applied) = self.board.apply_best_fit(edge_matches, only_interneuron_id) {
            let apex = applied.apex;
            self.stage_applied_fit(
                applied,
                activity.as_deref_mut(),
                touched_peers,
                wave_ops,
                new_call_indices,
            );
            wave_activation_ids.push(apex);
            edge_matches = Vec::new();
        }
    }

    /// Stream `&Edge` references for `edge_ids` directly into one batch call on `Thalamus`,
    /// returning `RelationMatch`es that each carry a shared `Arc<Function>`.
    fn match_board_edges(
        &self,
        edge_ids: &[EdgeId],
        only_interneuron_id: Option<NeuronId>,
    ) -> Vec<(EdgeId, Vec<RelationMatch>)> {
        let edges = edge_ids.iter().filter_map(|&edge_id| self.board.edge(edge_id));
        self.thalamus.match_edges(edges, only_interneuron_id)
    }

    /// Refresh `Activation.function` and stored `Edge.relation_matches` on `Board` for `interneuron_id`
    /// after learning mutated or emptied it.
    pub(crate) fn refresh_interneuron_edge_matches(&mut self, interneuron_id: NeuronId) {

        // Clear stale matches for `interneuron_id`, then fetch its updated `Function` and edge matches in one batch.
        self.board.clear_relation_matches(interneuron_id);
        let (function, updated) = self.thalamus.match_interneuron_edges(interneuron_id, self.board.edges.values());
        self.board.set_call_functions(interneuron_id, function);
        for (edge_id, matches) in updated {
            self.board.replace_interneuron_edge_matches(edge_id, interneuron_id, matches);
        }
    }

    /// Re-match all functions for `edge_ids` whose stacks were rewritten (e.g. after `Inline-Merge` or `load_context`).
    pub(crate) fn refresh_edge_matches(&mut self, edge_ids: &[EdgeId]) {

        // Match each rewritten edge in one batch call to `Thalamus` and replace stored matches.
        if edge_ids.is_empty() {
            return;
        }
        let updated = self.match_board_edges(edge_ids, None);
        for (edge_id, matches) in updated {
            self.board.set_edge_matches(edge_id, matches);
        }
    }

    /// Record `FrameActivity` and stage `RecognitionOp`s for one `AppliedFit` placed by `Board`.
    fn stage_applied_fit(
        &self,
        applied: AppliedFit,
        mut activity: Option<&mut FrameActivity>,
        touched_peers: &mut Vec<ActivationId>,
        wave_ops: &mut Vec<(NeuronId, RecognitionOp)>,
        new_call_indices: &mut Vec<(usize, ActivationId)>,
    ) {

        // Record the recognized interneuron and any covered child interneurons into `FrameActivity`.
        if let Some(ref mut activity_log) = activity {
            activity_log.record_interneuron(applied.interneuron_id);
            self.record_covered_interneurons(&applied.covered_children, activity_log);
        }

        // Skip staging observation updates during inference-only runs.
        if !self.learning {
            return;
        }

        // Stage observation ops for either an in-place extension or a brand-new Call.
        if let Some(call_id) = applied.extended_call {
            self.stage_call_extension(call_id, applied, &mut activity, touched_peers, wave_ops);
            return;
        }
        self.stage_new_call(applied, touched_peers, wave_ops, new_call_indices);
    }

    /// Stage `RecognitionOp`s for an in-place extension of existing live Call `call_id`.
    fn stage_call_extension(
        &self,
        call_id: ActivationId,
        applied: AppliedFit,
        activity: &mut Option<&mut FrameActivity>,
        touched_peers: &mut Vec<ActivationId>,
        wave_ops: &mut Vec<(NeuronId, RecognitionOp)>,
    ) {

        // Stage covered child marks and lifted peer edge updates first (matching sequential order).
        self.stage_covered_children(&applied.covered_children, applied.interneuron_id, wave_ops);
        self.stage_lifted_peers(&applied.lifted_peers, touched_peers, wave_ops);

        // Build inner hits and the list of edge IDs removed from the outside frontier.
        let inner: Vec<(RelationId, f32)> = applied
            .matched_edges
            .iter()
            .map(|&(_, relation_id, error)| (relation_id, 1.0 - error))
            .collect();
        let mut consumed_edge_ids: Vec<EdgeId> = applied.matched_edges.iter().map(|&(edge_id, _, _)| edge_id).collect();
        consumed_edge_ids.extend(applied.absorbed.iter().map(|snap| snap.edge_id));
        consumed_edge_ids.extend(applied.ancestor_absorbed.iter().map(|(_, snap)| snap.edge_id));

        // Stage the extended Call's own live extension op, cloning `consumed_edge_ids` only if ancestors exist.
        let has_ancestors = !applied.covering.is_empty();
        let ancestor_consumed = if has_ancestors { consumed_edge_ids.clone() } else { Vec::new() };
        if let Some(observation_id) = self.board.activation(call_id).and_then(|activation| activation.observation_id) {
            wave_ops.push((
                applied.interneuron_id,
                RecognitionOp::ExtendCall {
                    observation_id,
                    inner,
                    absorbed: applied.absorbed,
                    consumed_edge_ids,
                },
            ));
        }

        // Propagate consumed and ancestor-absorbed edges up through every covering ancestor Call.
        if has_ancestors {
            self.stage_ancestor_extensions(
                &applied.covering,
                &applied.ancestor_absorbed,
                &ancestor_consumed,
                activity,
                wave_ops,
            );
        }
    }

    /// Stage `RecognitionOp`s for a brand-new Call placed on `Board`.
    fn stage_new_call(
        &self,
        applied: AppliedFit,
        touched_peers: &mut Vec<ActivationId>,
        wave_ops: &mut Vec<(NeuronId, RecognitionOp)>,
        new_call_indices: &mut Vec<(usize, ActivationId)>,
    ) {

        // Reserve the `NewCall` slot in election order (its outside edges are snapshotted once the wave finishes).
        let call_id = applied.apex;
        let phase_id = self.board.activation(call_id).map_or(0, |activation| activation.phase_id);
        let matched_hits: Vec<(RelationId, f32)> = applied
            .matched_edges
            .iter()
            .map(|&(_, relation_id, error)| (relation_id, 1.0 - error))
            .collect();
        let op_index = wave_ops.len();
        wave_ops.push((
            applied.interneuron_id,
            RecognitionOp::NewCall {
                activation_id: call_id,
                phase_id,
                edges: Vec::new(),
                absorbed: applied.absorbed,
                matched_hits,
            },
        ));
        new_call_indices.push((op_index, call_id));

        // Stage covered child marks and lifted peer edge updates for this new Call.
        self.stage_covered_children(&applied.covered_children, applied.interneuron_id, wave_ops);
        self.stage_lifted_peers(&applied.lifted_peers, touched_peers, wave_ops);
    }

    /// Fill each newly created Call's `edges` with its final post-wave outside edge snapshots.
    fn populate_new_call_edges(
        &self,
        wave_ops: &mut [(NeuronId, RecognitionOp)],
        new_call_indices: &[(usize, ActivationId)],
    ) {

        // Read post-wave outside edge snapshots so any same-wave peer lifts are already reflected.
        for &(op_index, call_id) in new_call_indices {
            if let RecognitionOp::NewCall { edges, .. } = &mut wave_ops[op_index].1 {
                *edges = self.board.get_activation_edges(call_id);
            }
        }
    }

    /// Send the wave's staged `RecognitionOp`s to `Thalamus` in one batch and attach returned `ObservationId`s.
    fn flush_recognition_batch(&mut self, wave_ops: Vec<(NeuronId, RecognitionOp)>) {

        // Dispatch all observation mutations in one batch and record newly assigned Call `ObservationId`s on `Board`.
        for (call_id, observation_id) in self.thalamus.apply_recognition_batch(wave_ops) {
            if let Some(call) = self.board.activation_mut(call_id) {
                call.observation_id = Some(observation_id);
            }
        }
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

    /// Stage `MarkCovered` ops for every covered child that owns a live observation.
    fn stage_covered_children(
        &self,
        covered_children: &[(ActivationId, NeuronId, NeuronKind, Option<ObservationId>)],
        covering_interneuron_id: NeuronId,
        wave_ops: &mut Vec<(NeuronId, RecognitionOp)>,
    ) {

        // Queue `covered_by = Some(covering_interneuron_id)` for each covered child with an observation.
        for &(_, child_neuron_id, _, child_obs_id) in covered_children {
            let Some(observation_id) = child_obs_id else {
                continue;
            };
            wave_ops.push((
                child_neuron_id,
                RecognitionOp::MarkCovered { observation_id, covering_interneuron_id },
            ));
        }
    }

    /// Stage `UpdatePeerEdge` ops for pre-existing peer observations and track touched interneuron peers.
    fn stage_lifted_peers(
        &self,
        lifted_peers: &[(EdgeId, ActivationId)],
        touched_peers: &mut Vec<ActivationId>,
        wave_ops: &mut Vec<(NeuronId, RecognitionOp)>,
    ) {

        // Snapshot each lifted edge for peers that already own a live observation from an earlier wave.
        for &(edge_id, peer_activation_id) in lifted_peers {
            let Some(activation) = self.board.activation(peer_activation_id) else {
                continue;
            };
            if activation.kind == NeuronKind::Inter {
                touched_peers.push(peer_activation_id);
            }

            // Same-wave new Calls pick up the lifted edge in `populate_new_call_edges`; pre-existing peers stage an op.
            let Some(observation_id) = activation.observation_id else {
                continue;
            };
            let Some(edge) = self.board.edge(edge_id).and_then(|edge| edge.snapshot_from(peer_activation_id)) else {
                continue;
            };
            wave_ops.push((
                activation.neuron_id,
                RecognitionOp::UpdatePeerEdge {
                    observation_id,
                    activation_id: peer_activation_id,
                    phase_id: activation.phase_id,
                    edge,
                },
            ));
        }
    }

    /// Stage `ExtendCall` ops for every covering ancestor Call after a covered Call extended.
    fn stage_ancestor_extensions(
        &self,
        covering: &[ActivationId],
        ancestor_absorbed: &[(ActivationId, crate::core::EdgeSnapshot)],
        consumed_edge_ids: &[EdgeId],
        activity: &mut Option<&mut FrameActivity>,
        wave_ops: &mut Vec<(NeuronId, RecognitionOp)>,
    ) {

        // Stage absorbed edges and consumed-edge drops for each covering ancestor in bottom-up order.
        for &ancestor in covering {
            let Some((ancestor_neuron_id, observation_id)) = self
                .board
                .activation(ancestor)
                .and_then(|activation| Some((activation.neuron_id, activation.observation_id?)))
            else {
                continue;
            };
            let absorbed: Vec<_> = ancestor_absorbed
                .iter()
                .filter(|(by, _)| *by == ancestor)
                .map(|(_, snap)| snap.clone())
                .collect();
            wave_ops.push((
                ancestor_neuron_id,
                RecognitionOp::ExtendCall {
                    observation_id,
                    inner: Vec::new(),
                    absorbed,
                    consumed_edge_ids: consumed_edge_ids.to_vec(),
                },
            ));
            if let Some(activity_log) = activity.as_deref_mut() {
                activity_log.record_interneuron(ancestor_neuron_id);
            }
        }
    }
}
