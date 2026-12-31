/// Recognition coordinator: batches edge matching through `Thalamus`, runs greedy Call election
/// locally on `Board`, and stages coalesced observations for `learn_frame` to flush.

use rustc_hash::FxHashMap;

use super::observation_batch::ObservationBatch;
use super::types::RecognitionResult;
use crate::board::{AppliedCallExtension, AppliedFit, Edge};
use crate::brain::Brain;
use crate::storage::PreScannedCandidate;
use crate::types::*;

impl Brain {
    /// Recognition: open the frame on `Board`, admit inputs and weak predictions, and recognize known
    /// functions to a fixed point without mutating them, returning staged observations, piggybacked
    /// `used_by` parent lists (Hop 1), and piggybacked local scans (Hop 2) for `learn_frame`.
    pub(crate) fn recognize_frame(&mut self, inputs: &[Input], rewards: Vec<Reward>) -> RecognitionResult {

        // Advance the board's time origin, admit inputs and weak predictions, and seed base observations.
        let (base_activations, observations) = self.start_frame(inputs, rewards);

        // Nothing to recognize when the frame admitted no base activations.
        if base_activations.is_empty() {
            self.last_stats.levels = 0;
            return RecognitionResult::default();
        }

        // Gather all active edges touching the frame's new base activations and run wave recognition.
        let initial_edge_ids = self.board.get_activations_edge_ids(&base_activations);
        let mut used_by = FxHashMap::default();
        let mut pre_scans = FxHashMap::default();
        let (elected, observations) =
            self.recognize_edges(&initial_edge_ids, observations, Some((&mut used_by, &mut pre_scans)));

        // Record the deepest recognized Call height (`base = 0`, so `levels = max_height + 1`) for frame stats.
        self.last_stats.levels = self.board.max_height(&elected) + 1;
        RecognitionResult { observations, used_by, pre_scans }
    }

    /// Match `initial_edge_ids` against `Thalamus` and run synchronous recognition waves on `Board`
    /// until no further fits are elected, returning `(elected_activations, observations)` for the caller to flush.
    pub(crate) fn recognize_edges(
        &mut self,
        initial_edge_ids: &[EdgeId],
        mut observations: ObservationBatch,
        mut piggyback: Option<(&mut FxHashMap<NeuronId, Vec<NeuronId>>, &mut FxHashMap<NeuronId, PreScannedCandidate>)>,
    ) -> (Vec<ActivationId>, ObservationBatch) {

        // Track every apex elected across waves and run synchronous waves until no further fits emerge.
        let mut activation_ids = Vec::new();
        let mut wave_edge_ids = initial_edge_ids.to_vec();
        while !wave_edge_ids.is_empty() {

            // Run one recognition wave, folding observation writes into `observations`, and stop when idle.
            let wave_piggyback = piggyback.as_mut().map(|(u, p)| (&mut **u, &mut **p));
            let wave_activation_ids = self.recognize_wave(&mut wave_edge_ids, &mut observations, wave_piggyback);
            if wave_activation_ids.is_empty() { break; }

            // Collect all surviving edges touching Calls created or extended in this wave for the next wave.
            activation_ids.extend(&wave_activation_ids);
            wave_edge_ids = self.board.get_activations_edge_ids(&wave_activation_ids);
        }
        (activation_ids, observations)
    }

    /// Run pure-`Board` extension waves for `interneuron_id`, then fuse `apply_recognition_ops` +
    /// lifted-edge `get_edge_functions` into Op 1 and `match_edge_relations` into Op 2 (2 ops total).
    pub(crate) fn extend_and_flush_interneuron(&mut self, interneuron_id: NeuronId, edge_ids: &[EdgeId]) {

        // Run local `Board` extension waves for `interneuron_id` until no further extensions emerge.
        let mut observations = ObservationBatch::default();
        let mut activation_ids = Vec::new();
        let mut wave_edge_ids = edge_ids.to_vec();
        while !wave_edge_ids.is_empty() {

            // Extend existing Calls of `interneuron_id`, record observations, and advance to newly lifted edges.
            let extensions = self.board.extend_interneuron_calls(interneuron_id, &mut wave_edge_ids);
            let wave_activation_ids = self.record_wave_observations(extensions, Vec::new(), &mut observations);
            if wave_activation_ids.is_empty() { break; }
            activation_ids.extend(&wave_activation_ids);
            wave_edge_ids = self.board.get_activations_edge_ids(&wave_activation_ids);
        }

        // Fuse observation flushing + Hop-1 lifted-edge lookup into 1 op, then run Hop-2 matching in 1 op.
        let lifted_edge_ids = if activation_ids.is_empty() {
            Vec::new()
        }
        else {
            self.board.get_activations_edge_ids(&activation_ids)
        };
        if observations.is_empty() && lifted_edge_ids.is_empty() { return; }
        let ops = observations.into_recognition_ops();
        let (created, lifted_matches) = self.flush_ops_and_refresh_lifted(Vec::new(), ops, &lifted_edge_ids);
        self.attach_observation_ids(created);
        if !lifted_edge_ids.is_empty() {
            self.board.set_edges_matches(&lifted_edge_ids, lifted_matches);
        }
    }

    /// Elect Calls for a brand-new 1-relation `interneuron_id` locally on `Board` (0 ops), returning
    /// `(elected_activations, observations, lifted_edge_ids)` so `Create` can fuse ops with the next winner.
    pub(crate) fn elect_new_interneuron_local(
        &mut self,
        interneuron_id: NeuronId,
    ) -> (Vec<ActivationId>, ObservationBatch, Vec<EdgeId>) {

        // Elect from already-stored matches on `Board`, record wave observations, and gather lifted edges.
        let new_calls = self.board.elect_stored_calls(interneuron_id);
        let mut observations = ObservationBatch::default();
        let activation_ids = self.record_wave_observations(Vec::new(), new_calls, &mut observations);
        let lifted_edge_ids = if activation_ids.is_empty() {
            Vec::new()
        }
        else {
            self.board.get_activations_edge_ids(&activation_ids)
        };
        (activation_ids, observations, lifted_edge_ids)
    }

    /// Execute fused Op 1 (`index_deltas + recognition_ops + get_edge_functions`) and Op 2 (`match_edge_relations`).
    fn flush_ops_and_refresh_lifted(
        &mut self,
        raw_index_deltas: Vec<(NeuronId, crate::storage::IndexDelta)>,
        ops: Vec<(NeuronId, crate::storage::RecognitionOp)>,
        lifted_edge_ids: &[EdgeId],
    ) -> (Vec<(ActivationId, ObservationId)>, Vec<FunctionMatches>) {

        // Borrow live lifted edges immutably while running Op 1 and Op 2 through `self.thalamus`.
        let lifted_edges: Vec<&Edge> = lifted_edge_ids.iter().filter_map(|&id| self.board.edge(id)).collect();
        let (created, edge_functions) =
            self.thalamus
                .apply_deltas_ops_and_get_edge_functions(raw_index_deltas, ops, &lifted_edges);
        let lifted_matches = self.thalamus.match_edge_relations(&lifted_edges, edge_functions);
        (created, lifted_matches)
    }

    /// Attach newly opened `ObservationId`s onto their live `Board` activations.
    fn attach_observation_ids(&mut self, created: Vec<(ActivationId, ObservationId)>) {
        for (activation_id, observation_id) in created {
            if let Some(activation) = self.board.activation_mut(activation_id) {
                activation.observation_id = Some(observation_id);
            }
        }
    }

    /// Run one synchronous recognition wave in four phases:
    /// 1. Phase 1 (`Board`): extend Calls touching `wave_edge_ids` locally, removing consumed/lifted edges.
    /// 2. Phase 2 (`Thalamus` batch): match remaining edges in `wave_edge_ids` for brand-new Calls.
    /// 3. Phase 3 (`Board`): assemble and greedily elect winning brand-new Calls.
    /// 4. Phase 4 (local batch): fold wave observation updates into `observations`.
    fn recognize_wave(
        &mut self,
        wave_edge_ids: &mut Vec<EdgeId>,
        observations: &mut ObservationBatch,
        piggyback: Option<(&mut FxHashMap<NeuronId, Vec<NeuronId>>, &mut FxHashMap<NeuronId, PreScannedCandidate>)>,
    ) -> Vec<ActivationId> {

        // Phase 1 (Board): extend existing Calls touching `wave_edge_ids` locally, removing consumed/lifted edges.
        let extensions = self.board.extend_wave_calls(wave_edge_ids);

        // Phase 2 (Thalamus): match remaining edges in `wave_edge_ids` for brand-new Calls.
        let function_matches = self.match_wave_edges(wave_edge_ids, piggyback);

        // Phase 3 (Board): store `function_matches`, assemble candidates, and elect brand-new Calls.
        let new_calls = self.board.elect_new_calls(wave_edge_ids, function_matches);

        // Phase 4 (batch): fold all observation updates for this wave into `observations`.
        self.record_wave_observations(extensions, new_calls, observations)
    }

    /// Stream `&Edge` references for `edge_ids` directly into one batch call on `Thalamus`,
    /// returning full-stack matches grouped per matched interneuron.
    fn match_wave_edges(
        &mut self,
        edge_ids: &[EdgeId],
        piggyback: Option<(&mut FxHashMap<NeuronId, Vec<NeuronId>>, &mut FxHashMap<NeuronId, PreScannedCandidate>)>,
    ) -> Vec<FunctionMatches> {

        // Call extensions could have removed all available edges on this wave.
        if edge_ids.is_empty() { return Vec::new(); }

        // Gather live edges and dispatch one batch match through `Thalamus`.
        let edges: Vec<&Edge> = edge_ids.iter().filter_map(|&edge_id| self.board.edge(edge_id)).collect();
        match piggyback {
            Some((used_by_out, pre_scans_out)) => {
                self.thalamus.match_edges_for_recognition(&edges, used_by_out, pre_scans_out)
            }
            None => self.thalamus.match_edges(&edges),
        }
    }

    /// Phase 4 helper: fold all extended and newly placed Call updates into `observations`,
    /// returning all touched apex `ActivationId`s for the next wave.
    fn record_wave_observations(
        &self,
        extensions: Vec<AppliedCallExtension>,
        new_calls: Vec<AppliedFit>,
        observations: &mut ObservationBatch,
    ) -> Vec<ActivationId> {

        // Record Phase-1 extensions first, then Phase-3 cover/lift effects on earlier waves, then Phase-3 new Calls.
        let mut wave_activation_ids = Vec::with_capacity(extensions.len() + new_calls.len());
        self.record_extension_wave(extensions, &mut wave_activation_ids, observations);
        self.record_new_call_effects(&new_calls, &mut wave_activation_ids, observations);
        self.record_new_call_observations(new_calls, observations);
        wave_activation_ids
    }

    /// Collect touched apex IDs and stage observation updates for all Phase-1 `AppliedCallExtension`s.
    fn record_extension_wave(
        &self,
        extensions: Vec<AppliedCallExtension>,
        wave_activation_ids: &mut Vec<ActivationId>,
        observations: &mut ObservationBatch,
    ) {

        // Track every extended apex for the next wave and fold its observation updates when learning.
        for applied in extensions {
            wave_activation_ids.push(applied.apex);
            if self.learning {
                self.record_call_extension(applied, observations);
            }
        }
    }

    /// Fold observation updates for one applied in-place Call extension into `observations`.
    fn record_call_extension(&self, applied: AppliedCallExtension, observations: &mut ObservationBatch) {

        // Apply covered child marks and lifted peer edge updates onto prior-frame and earlier-wave observations.
        self.record_covered_children(&applied.covered_children, applied.interneuron_id, observations);
        self.record_lifted_peers(&applied.lifted_peers, observations);

        // Build inner hits and the list of edge IDs removed from the outside frontier.
        let inner: Vec<(RelationId, f32)> = applied
            .matched_edges
            .iter()
            .map(|&(_, relation_id, error)| (relation_id, 1.0 - error))
            .collect();
        let mut consumed_edge_ids: Vec<EdgeId> = applied.matched_edges.iter().map(|&(edge_id, _, _)| edge_id).collect();
        consumed_edge_ids.extend(applied.absorbed.iter().map(|snap| snap.edge_id));
        consumed_edge_ids.extend(applied.ancestor_absorbed.iter().map(|(_, snap)| snap.edge_id));

        // Fold the extended Call's own live extension into `observations`, cloning `consumed_edge_ids` only if ancestors exist.
        let has_ancestors = !applied.covering.is_empty();
        let ancestor_consumed = if has_ancestors { consumed_edge_ids.clone() } else { Vec::new() };
        let observation_id = self.board.activation(applied.call_id).and_then(|activation| activation.observation_id);
        observations.record_extension(
            applied.call_id,
            applied.interneuron_id,
            observation_id,
            inner,
            applied.absorbed,
            consumed_edge_ids,
        );

        // Propagate consumed and ancestor-absorbed edges up through every covering ancestor Call.
        if has_ancestors {
            self.record_ancestor_extensions(
                &applied.covering,
                &applied.ancestor_absorbed,
                &ancestor_consumed,
                observations,
            );
        }
    }

    /// Fold `ExtendCall` updates for every covering ancestor Call after a covered Call extended.
    fn record_ancestor_extensions(
        &self,
        covering: &[ActivationId],
        ancestor_absorbed: &[(ActivationId, crate::core::EdgeSnapshot)],
        consumed_edge_ids: &[EdgeId],
        observations: &mut ObservationBatch,
    ) {

        // Propagate absorbed edges and consumed-edge drops into each covering ancestor in bottom-up order.
        for &ancestor in covering {
            let Some(activation) = self.board.activation(ancestor) else { continue; };
            if activation.observation_id.is_none() && !observations.has_new_observation(ancestor) {
                continue;
            }
            let absorbed: Vec<_> = ancestor_absorbed
                .iter()
                .filter(|(by, _)| *by == ancestor)
                .map(|(_, snap)| snap.clone())
                .collect();
            observations.record_extension(
                ancestor,
                activation.neuron_id,
                activation.observation_id,
                Vec::new(),
                absorbed,
                consumed_edge_ids.to_vec(),
            );
        }
    }

    /// Record covered children and lifted peers for all Phase-3 `AppliedFit`s before inserting
    /// this wave's new Calls into `observations` (so same-wave new Calls skip redundant peer-edge lifts).
    fn record_new_call_effects(
        &self,
        new_calls: &[AppliedFit],
        wave_activation_ids: &mut Vec<ActivationId>,
        observations: &mut ObservationBatch,
    ) {

        // Track every newly elected Call for the next wave and apply cover/lift updates when learning.
        for applied in new_calls {
            wave_activation_ids.push(applied.call_id);
            if !self.learning { continue; }
            self.record_covered_children(&applied.covered_children, applied.interneuron_id, observations);
            self.record_lifted_peers(&applied.lifted_peers, observations);
        }
    }

    /// Snapshot each newly elected Phase-3 Call's post-wave outside edges and add it to `observations`.
    fn record_new_call_observations(&self, new_calls: Vec<AppliedFit>, observations: &mut ObservationBatch) {

        // Skip collecting new Call observations when learning is disabled.
        if !self.learning { return; }

        // Capture each new Call's post-wave outside edges before the next wave modifies the board.
        for applied in new_calls {
            let call_id = applied.call_id;
            let phase_id = self.board.activation(call_id).map_or(0, |activation| activation.phase_id);
            let edges = self.board.get_activation_edges(call_id);
            let matched_hits: Vec<(RelationId, f32)> = applied
                .matched_edges
                .iter()
                .map(|&(_, relation_id, error)| (relation_id, 1.0 - error))
                .collect();
            observations.push_new_call(applied.interneuron_id, call_id, phase_id, edges, applied.absorbed, matched_hits);
        }
    }

    /// Mark every covered child in `observations` as covered by `covering_interneuron_id`.
    fn record_covered_children(
        &self,
        covered_children: &[(ActivationId, NeuronId, Option<ObservationId>)],
        covering_interneuron_id: NeuronId,
        observations: &mut ObservationBatch,
    ) {

        // Update same-frame staged observations in place and queue `MarkCovered` for prior-frame ones.
        for &(child_activation_id, child_neuron_id, child_obs_id) in covered_children {
            observations.mark_covered(child_activation_id, child_neuron_id, child_obs_id, covering_interneuron_id);
        }
    }

    /// Stage lifted peer edge updates for prior-frame or earlier-wave observations.
    fn record_lifted_peers(&self, lifted_peers: &[(EdgeId, ActivationId)], observations: &mut ObservationBatch) {

        // Snapshot each lifted edge for peers that belong to a prior frame or an earlier wave of this pass.
        for &(edge_id, peer_activation_id) in lifted_peers {
            let Some(activation) = self.board.activation(peer_activation_id) else { continue; };

            // Same-wave new Calls pick up lifted edges in `record_new_call_observations`; skip them here.
            if activation.observation_id.is_none() && !observations.has_new_observation(peer_activation_id) {
                continue;
            }
            let Some(edge) = self.board.edge(edge_id).and_then(|edge| edge.snapshot_from(peer_activation_id)) else {
                continue;
            };
            observations.upsert_peer_edge(
                peer_activation_id,
                activation.neuron_id,
                activation.observation_id,
                edge,
                activation.kind == NeuronKind::Inter && activation.covered_by.is_none(),
            );
        }
    }

    /// Re-match all functions for `edge_ids` whose stacks were rewritten (e.g. after `Inline-Merge` or `load_context`).
    pub(crate) fn refresh_edge_matches(&mut self, edge_ids: &[EdgeId]) {

        // Match each rewritten edge in one batch call to `Thalamus` and replace their stored matches.
        if edge_ids.is_empty() { return; }
        let updated = self.match_wave_edges(edge_ids, None);
        self.board.set_edges_matches(edge_ids, updated);
    }
}
