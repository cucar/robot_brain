/// Greedy Cover Election — unified across Space, Associations, and Time.

use std::collections::BinaryHeap;

use rustc_hash::FxHashSet;

use super::candidate_fit::CandidateFit;
use super::frame_activity::FrameActivity;
use super::ranked_fit::RankedFit;
use crate::board::LiveExtension;
use crate::brain::Brain;
use crate::types::*;

/// Deduplication key for a candidate fit in the election priority queue.
type FitKey = (NeuronId, Option<ActivationId>, Vec<ActivationId>);

/// Build the deduplication key `(interneuron_id, extend_call, sorted_activation_ids)` for `fit`.
fn fit_dedup_key(fit: &CandidateFit) -> FitKey {
    let mut activations: Vec<ActivationId> = fit.slots.iter().map(|&(a, _, _)| a).collect();
    activations.sort_unstable();
    (fit.interneuron_id, fit.extend_call, activations)
}

impl Brain {
    /// Greedy Cover Election over `fits` with **lazy trimming**:
    /// When an earlier winner covers part of a queued candidate's activations (e.g., `VBar` taking
    /// the corners of a hollow square), the invalidated candidate trims itself onto its remaining
    /// uncovered edges (`HBar` of 3 middle pixels) and re-enters the priority queue at its smaller
    /// score — achieving exact sequential greedy cover without re-running Finding over the board.
    ///
    /// Each winning Call is placed on the board (and its observation recorded when learning);
    /// returns the apex `ActivationId`s of all newly created or extended Calls for the next wave.
    pub(crate) fn elect_fits(
        &mut self,
        fits: Vec<CandidateFit>,
        mut activity: Option<&mut FrameActivity>,
    ) -> Vec<ActivationId> {

        // Seed the max-heap with every eligible candidate fit, tracking seen dedup keys.
        let mut seen_keys: FxHashSet<FitKey> = FxHashSet::default();
        let mut heap = self.seed_election_heap(fits, &mut seen_keys);

        // Greedily pop the highest-ranked fit: commit if still valid, otherwise lazy-trim and re-queue.
        let mut elected = Vec::new();
        let mut touched_peers = Vec::new();
        while let Some(RankedFit { fit, .. }) = heap.pop() {
            if !self.fit_is_still_valid(&fit) {
                self.requeue_trimmed_fit(&fit, &mut seen_keys, &mut heap);
                continue;
            }
            elected.push(self.commit_elected_fit(fit, activity.as_deref_mut(), &mut touched_peers));
        }

        // Only peer interneurons that remain uncovered once the whole round finishes enter learning activity.
        if let Some(activity_log) = activity {
            self.record_uncovered_peer_activity(&touched_peers, activity_log);
        }
        elected
    }

    /// Seed the election priority queue with every eligible fit and record their dedup keys.
    fn seed_election_heap(
        &self,
        fits: Vec<CandidateFit>,
        seen_keys: &mut FxHashSet<FitKey>,
    ) -> BinaryHeap<RankedFit> {

        // Push each eligible fit ranked by net savings, misses, and deterministic tie-breakers.
        let mut heap: BinaryHeap<RankedFit> = BinaryHeap::with_capacity(fits.len());
        for fit in fits {
            if !fit.is_eligible() {
                continue;
            }
            seen_keys.insert(fit_dedup_key(&fit));
            heap.push(RankedFit::new(fit, self.same_channel_tiebreak));
        }
        heap
    }

    /// Record any touched peer interneurons that remained uncovered at the end of the round.
    fn record_uncovered_peer_activity(
        &self,
        touched_peers: &[ActivationId],
        activity_log: &mut FrameActivity,
    ) {

        // Filter out peers that were covered later in the same election round.
        for &peer_activation_id in touched_peers {
            let Some(activation) = self.board.activation(peer_activation_id) else {
                continue;
            };
            if activation.covered_by.is_none() {
                activity_log.record_interneuron(activation.neuron_id);
            }
        }
    }

    /// Whether Call `call_id` is still on the board and may extend in place (uncovered or under cover).
    fn can_extend_call(&self, call_id: ActivationId) -> bool {
        self.board.activation(call_id).is_some()
    }

    /// True iff every matched edge and target slot of `fit` is still active and uncovered,
    /// and the Call it extends may still extend.
    fn fit_is_still_valid(&self, fit: &CandidateFit) -> bool {

        // Verify all matched edges remain active, all target slots remain uncovered, and any base Call can extend.
        let edges_ok = fit
            .matched_edges
            .iter()
            .all(|&(edge_id, _, _)| self.board.edges.contains_key(&edge_id));
        let slots_ok = fit
            .slots
            .iter()
            .all(|&(activation_id, _, _)| self.board.activation(activation_id).map_or(false, |a| a.covered_by.is_none()));
        let extension_ok = fit.extend_call.map_or(true, |call_id| self.can_extend_call(call_id));
        edges_ok && slots_ok && extension_ok
    }

    /// Lazy-trim an invalidated candidate onto its surviving uncovered edges and re-queue any eligible result.
    fn requeue_trimmed_fit(
        &self,
        fit: &CandidateFit,
        seen_keys: &mut FxHashSet<FitKey>,
        heap: &mut BinaryHeap<RankedFit>,
    ) {

        // Route live-Call extensions and brand-new Call fits to their respective trimming paths.
        if let Some(call_id) = fit.extend_call {
            self.requeue_trimmed_extension(call_id, seen_keys, heap);
            return;
        }
        self.requeue_trimmed_new_fit(fit, seen_keys, heap);
    }

    /// Re-fit an invalidated live-Call extension from `call_id` if the Call may still extend.
    fn requeue_trimmed_extension(
        &self,
        call_id: ActivationId,
        seen_keys: &mut FxHashSet<FitKey>,
        heap: &mut BinaryHeap<RankedFit>,
    ) {

        // Skip Calls that can no longer extend, then re-queue any new eligible extension fit.
        if !self.can_extend_call(call_id) {
            return;
        }
        let Some(trimmed) = self.extend_call_fit(call_id) else {
            return;
        };
        if seen_keys.insert(fit_dedup_key(&trimmed)) {
            heap.push(RankedFit::new(trimmed, self.same_channel_tiebreak));
        }
    }

    /// Re-fit an invalidated new-Call candidate on its surviving active uncovered edges.
    fn requeue_trimmed_new_fit(
        &self,
        fit: &CandidateFit,
        seen_keys: &mut FxHashSet<FitKey>,
        heap: &mut BinaryHeap<RankedFit>,
    ) {

        // Collect matched edges whose endpoints are still active and uncovered on the board.
        let surviving: Vec<EdgeId> = fit
            .matched_edges
            .iter()
            .map(|&(edge_id, _, _)| edge_id)
            .filter(|edge_id| {
                self.board.edges.get(edge_id).map_or(false, |edge| {
                    self.board.activation(edge.top_a().activation_id).map_or(false, |a| a.covered_by.is_none())
                        && self.board.activation(edge.top_b().activation_id).map_or(false, |b| b.covered_by.is_none())
                })
            })
            .collect();
        if surviving.is_empty() {
            return;
        }

        // Re-fit only this interneuron on its surviving edges and push any new eligible trimmed fits.
        for trimmed in self.find_and_fit(&surviving, Some(fit.interneuron_id)) {
            let is_new_eligible =
                trimmed.extend_call.is_none() && trimmed.is_eligible() && seen_keys.insert(fit_dedup_key(&trimmed));
            if is_new_eligible {
                heap.push(RankedFit::new(trimmed, self.same_channel_tiebreak));
            }
        }
    }

    /// Mark `covered_by = Some(covering_interneuron_id)` on each covered child's live observation.
    fn sync_covered_children(
        &mut self,
        covered_children: &[(NeuronId, ObservationId)],
        covering_interneuron_id: NeuronId,
    ) {

        // Update each covered child's live observation so its outside edges move to the covered partition.
        for &(child_neuron_id, child_obs_id) in covered_children {
            if let Some(neuron) = self.thalamus.neuron_mut(child_neuron_id) {
                neuron.set_covered_by(child_obs_id, covering_interneuron_id);
            }
        }
    }

    /// Update each peer activation's live observation with its lifted edge and collect touched peer
    /// activation IDs so `elect_fits` can record still-uncovered peer interneurons into `FrameActivity`
    /// once the whole election round has finished covering.
    fn sync_lifted_peers(
        &mut self,
        lifted_peers: &[(EdgeId, ActivationId)],
        touched_peers: &mut Vec<ActivationId>,
    ) {

        // Merge each lifted edge snapshot into its peer activation's live observation.
        for &(edge_id, peer_activation_id) in lifted_peers {
            let Some(snap) = self.board.edge(edge_id).and_then(|edge| edge.snapshot_from(peer_activation_id)) else {
                continue;
            };
            let Some((peer_neuron_id, peer_kind, peer_phase, peer_obs_id)) = self
                .board
                .activation(peer_activation_id)
                .and_then(|a| Some((a.neuron_id, a.kind, a.phase_id, a.observation_id?)))
            else {
                continue;
            };
            if let Some(neuron) = self.thalamus.neuron_mut(peer_neuron_id) {
                neuron.observe(Some(peer_obs_id), peer_activation_id, peer_phase, vec![snap], Vec::new(), Vec::new());
            }
            if peer_kind == NeuronKind::Inter {
                touched_peers.push(peer_activation_id);
            }
        }
    }

    /// Update every covering ancestor Call's live observation after a covered advancing cycle extended.
    fn record_ancestor_extensions(
        &mut self,
        extension: &LiveExtension,
        consumed_edge_ids: &[EdgeId],
        activity: &mut Option<&mut FrameActivity>,
    ) {

        // Drop consumed edges from each covering ancestor and attach any edges absorbed inside it.
        for &ancestor in &extension.covering {
            let Some((ancestor_neuron_id, ancestor_obs_id)) = self
                .board
                .activation(ancestor)
                .and_then(|a| Some((a.neuron_id, a.observation_id?)))
            else {
                continue;
            };
            let absorbed: Vec<_> = extension
                .ancestor_absorbed
                .iter()
                .filter(|(by, _)| *by == ancestor)
                .map(|(_, snap)| snap.clone())
                .collect();
            if let Some(neuron) = self.thalamus.neuron_mut(ancestor_neuron_id) {
                neuron.record_live_extension(ancestor_obs_id, &[], &absorbed, consumed_edge_ids);
            }
            if let Some(activity_log) = activity.as_deref_mut() {
                activity_log.record_interneuron(ancestor_neuron_id);
            }
        }
    }

    /// Extend an existing live Call `call_id` on the board and synchronize observations when learning.
    fn commit_call_extension(
        &mut self,
        call_id: ActivationId,
        fit: CandidateFit,
        covered_children: &[(NeuronId, ObservationId)],
        activity: &mut Option<&mut FrameActivity>,
        touched_peers: &mut Vec<ActivationId>,
    ) -> ActivationId {

        // Extend the Call in place on the board and exit early when learning is disabled.
        let edge_ids: Vec<EdgeId> = fit.matched_edges.iter().map(|&(edge_id, _, _)| edge_id).collect();
        let inner = fit.build_inner();
        let interneuron_id = fit.interneuron_id;
        let extension = self.board.extend_live_call(call_id, self.frame_no, &fit.slots, &edge_ids);
        if !self.learning {
            return extension.apex;
        }

        // Sync newly covered children and lifted peer observations before dropping consumed edges.
        self.sync_covered_children(covered_children, interneuron_id);
        self.sync_lifted_peers(&extension.lifted_peers, touched_peers);

        // Record new inner hits, absorbed edges, and dropped consumed edges on the Call and its covering ancestors.
        let mut consumed_edge_ids = edge_ids;
        consumed_edge_ids.extend(extension.absorbed.iter().map(|snap| snap.edge_id));
        consumed_edge_ids.extend(extension.ancestor_absorbed.iter().map(|(_, snap)| snap.edge_id));
        let obs_id = self.board.activation(call_id).and_then(|a| a.observation_id);
        if let (Some(obs_id), Some(neuron)) = (obs_id, self.thalamus.neuron_mut(interneuron_id)) {
            neuron.record_live_extension(obs_id, &inner, &extension.absorbed, &consumed_edge_ids);
        }
        self.record_ancestor_extensions(&extension, &consumed_edge_ids, activity);
        extension.apex
    }

    /// Cover a brand-new Call on the board and, when learning, record its observation and sync peers.
    fn commit_new_call(
        &mut self,
        fit: CandidateFit,
        covered_children: &[(NeuronId, ObservationId)],
        touched_peers: &mut Vec<ActivationId>,
    ) -> ActivationId {

        // Place the new Call on the board and exit early when learning is disabled.
        let edge_ids: Vec<EdgeId> = fit.matched_edges.iter().map(|&(edge_id, _, _)| edge_id).collect();
        let inner = fit.build_inner();
        let interneuron_id = fit.interneuron_id;
        let (call_id, absorbed, lifted_peers) =
            self.board.cover_new_call(interneuron_id, self.frame_no, &fit.slots, &edge_ids);
        if !self.learning {
            return call_id;
        }

        // Record the Call's own observation, then mark covered children and update lifted peer observations.
        let phase_id = self.board.activation(call_id).map_or(0, |a| a.phase_id);
        let edges = self.board.get_activation_edges(call_id);
        let obs_id = self
            .thalamus
            .neuron_mut(interneuron_id)
            .map(|neuron| neuron.observe(None, call_id, phase_id, edges, absorbed, inner));
        if let Some(call) = self.board.activation_mut(call_id) {
            call.observation_id = obs_id;
        }
        self.sync_covered_children(covered_children, interneuron_id);
        self.sync_lifted_peers(&lifted_peers, touched_peers);
        call_id
    }

    /// Apply one winning fit onto the board (creating or extending a Call), and when learning,
    /// let its neuron observe it and sync covered children and lifted peer observations.
    /// Returns its apex `ActivationId`.
    fn commit_elected_fit(
        &mut self,
        fit: CandidateFit,
        mut activity: Option<&mut FrameActivity>,
        touched_peers: &mut Vec<ActivationId>,
    ) -> ActivationId {

        // Collect child `(neuron_id, observation_id)` pairs before covering so `covered_by` updates on their live observations.
        let covered_children: Vec<(NeuronId, ObservationId)> = fit
            .slots
            .iter()
            .filter_map(|&(activation_id, _, _)| {
                let activation = self.board.activation(activation_id)?;
                Some((activation.neuron_id, activation.observation_id?))
            })
            .collect();
        if let Some(ref mut activity_log) = activity {
            activity_log.record_interneuron(fit.interneuron_id);
        }

        // Delegate to either in-place live-Call extension or brand-new Call creation.
        if let Some(call_id) = fit.extend_call {
            return self.commit_call_extension(call_id, fit, &covered_children, &mut activity, touched_peers);
        }
        self.commit_new_call(fit, &covered_children, touched_peers)
    }
}
