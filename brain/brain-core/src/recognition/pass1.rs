/// Pass 1: recognize the frame to a fixed point (activate -> Find & Fit -> Elect -> apply Calls), then hand over to Pass 2.

use rustc_hash::{FxHashMap, FxHashSet};

use super::elector::elect_fits;
use super::fitter::find_and_fit;
use super::frame_activity::FrameActivity;
use super::types::{ElectedCall, PendingCallData};
use crate::brain::Brain;
use crate::storage::ActivateItem;
use crate::types::*;

impl Brain {
    /// Entry point for compressing the current frame (Pass 1 + Pass 2).
    pub(crate) fn recognize_frame(&mut self, prior_notifies: Vec<(EdgeId, ActivationId)>) {
        let mut pending: FxHashMap<ActivationId, PendingCallData> = FxHashMap::default();
        let mut activity = FrameActivity::default();

        let mut extra_probe_edges = self.notify_prior_base_edges(prior_notifies, &mut activity);

        // A function that changed in the previous frame's Pass 2a is tested again on the edges already
        // standing at its live Calls, so a newly joined relation covers from this frame on (R50).
        let mutated = std::mem::take(&mut self.mutated_defs);
        extra_probe_edges.extend(self.list_edges_at_live_calls(&mutated));

        // Pass 1: Recognize to fixed point (zero definition mutations)
        let mut waves = self.run_pass1_waves(&extra_probe_edges, &mut pending, &mut activity);

        // Pass 2: Learn strictly on what remains (never re-enters Pass 1)
        if self.learning {
            self.update_pass_2a(&activity.all_neurons, &activity.pass1_inters);
            waves += self.create_pass_2b(&mut pending);
        }

        // Ensure any remaining unactivated Calls (if any) are activated
        if !self.thalamus.board.unactivated.is_empty() {
            self.activate_unactivated_batch(&mut pending);
        }

        self.last_stats.levels = waves;
    }

    /// Active edges incident on the live Calls of `inters`, wherever those Calls sit in an edge's stack.
    fn list_edges_at_live_calls(&self, inters: &[NeuronId]) -> Vec<EdgeId> {

        if inters.is_empty() {
            return Vec::new();
        }
        let board = &self.thalamus.board;
        let mut edges: Vec<EdgeId> = Vec::new();
        for call in board.activations.values().filter(|a| inters.contains(&a.neuron_id)) {

            // The edges of a covered Call stand on the Call that covers it at the apex.
            let apex = board.find_apex(call.id);
            let Some(eids) = board.edges_by_activation.get(&apex) else {
                continue;
            };
            for &eid in eids {
                let touches = board.edge(eid).map_or(false, |e| {
                    e.a_stack.iter().chain(e.b_stack.iter()).any(|f| f.activation_id == call.id)
                });
                if touches {
                    edges.push(eid);
                }
            }
        }
        edges.sort_unstable();
        edges.dedup();
        edges
    }

    /// Append newly arrived base edges onto already-activated prior-frame activations' live observations (D18).
    fn notify_prior_base_edges(
        &mut self,
        prior_notifies: Vec<(EdgeId, ActivationId)>,
        activity: &mut FrameActivity,
    ) -> Vec<EdgeId> {
        let mut extra_probe_edges = Vec::with_capacity(prior_notifies.len());
        for (eid, prior_act) in prior_notifies {
            extra_probe_edges.push(eid);
            let Some(act) = self.thalamus.board.act(prior_act) else {
                continue;
            };
            let (nid, kind, seq_opt) = (act.neuron_id, act.kind, act.row_seq);
            activity.record(nid, kind);
            if self.learning {
                if let (Some(seq), Some(snap)) = (
                    seq_opt,
                    self.thalamus.board.edge(eid).and_then(|e| e.snapshot_from(prior_act)),
                ) {
                    if let Some(n) = self.thalamus.neuron_mut(nid) {
                        n.append_live_edge(seq, snap);
                    }
                }
            }
        }
        extra_probe_edges
    }

    /// Pass 1 fixed-point wave loop: activate -> Find & Fit -> Elect -> apply Calls.
    fn run_pass1_waves(
        &mut self,
        extra_probe_edges: &[EdgeId],
        pending: &mut FxHashMap<ActivationId, PendingCallData>,
        activity: &mut FrameActivity,
    ) -> usize {
        let fno = self.frame_no;
        let mut waves = 0usize;
        let mut extended_acts: Vec<ActivationId> = Vec::new();

        for wave in 0..MAX_WAVES {
            // Stop once no new activations or in-place Call extensions remain to probe.
            let has_standing_probes = wave == 0 && !extra_probe_edges.is_empty();
            if self.thalamus.board.unactivated.is_empty() && extended_acts.is_empty() && !has_standing_probes {
                break;
            }
            waves = wave + 1;

            // Batch-activate all queued activations for this wave and record them for Pass 2a.
            let newly_act = self.activate_unactivated_batch(pending);
            for &aid in &newly_act {
                if let Some(a) = self.thalamus.board.act(aid) {
                    activity.record(a.neuron_id, a.kind);
                }
            }

            // Gather active edges touching this wave's newly activated or extended Calls.
            let probe_edges = self.collect_probe_edges(wave, extra_probe_edges, &newly_act, &extended_acts);
            extended_acts.clear();
            if probe_edges.is_empty() {
                break;
            }

            // Find and fit all eligible functions anchored on those active edges.
            let fits = find_and_fit(&self.thalamus, &probe_edges, None);
            if fits.is_empty() {
                break;
            }

            // Greedily elect non-overlapping Calls (and live-Call extensions) on the board.
            let elected = elect_fits(&mut self.thalamus, fits, fno, self.same_channel_tiebreak);
            if elected.is_empty() {
                break;
            }

            // Queue any in-place extended Calls so the next wave probes their newly lifted edges,
            // which stand on the Call covering them at the apex.
            for e in &elected {
                if e.is_extension {
                    activity.record_inter(e.neuron);
                    extended_acts.push(e.apex);
                }
            }

            // Sync covered children, lifted peer edges, and pending Call metadata into histories.
            for nid in self.apply_elected_calls(elected, pending) {
                activity.record_inter(nid);
            }
        }

        waves
    }

    /// Collect deduplicated active edges touching newly activated or in-place extended Calls
    /// (plus newly spawned prior-frame edges on wave 0).
    fn collect_probe_edges(
        &self,
        wave: usize,
        extra_probe_edges: &[EdgeId],
        newly_act: &[ActivationId],
        extended_acts: &[ActivationId],
    ) -> Vec<EdgeId> {
        let mut probe_set: FxHashSet<EdgeId> = FxHashSet::default();
        if wave == 0 {
            probe_set.extend(extra_probe_edges.iter().copied());
        }
        for &aid in newly_act.iter().chain(extended_acts.iter()) {
            if let Some(eids) = self.thalamus.board.edges_by_activation.get(&aid) {
                probe_set.extend(eids.iter().copied());
            }
        }
        probe_set.into_iter().collect()
    }

    /// Batch-activate all activations currently queued in `board.unactivated` (R1, R20).
    pub(super) fn activate_unactivated_batch(
        &mut self,
        pending: &mut FxHashMap<ActivationId, PendingCallData>,
    ) -> Vec<ActivationId> {
        let batch = std::mem::take(&mut self.thalamus.board.unactivated);
        if batch.is_empty() {
            return Vec::new();
        }
        // Group ActivateItems by NeuronId
        let mut by_neuron: FxHashMap<NeuronId, Vec<ActivateItem>> = FxHashMap::default();
        let mut order: Vec<NeuronId> = Vec::new();
        for &aid in &batch {
            let Some(act) = self.thalamus.board.act(aid) else {
                continue;
            };
            let nid = act.neuron_id;
            let phase = act.phase_id;
            let mut edges = Vec::new();
            if let Some(eids) = self.thalamus.board.edges_by_activation.get(&aid) {
                for &eid in eids {
                    if let Some(snap) = self.thalamus.board.edge(eid).and_then(|e| e.snapshot_from(aid)) {
                        edges.push(snap);
                    }
                }
            }
            let pdata = pending.remove(&aid).unwrap_or_default();
            if !by_neuron.contains_key(&nid) {
                order.push(nid);
            }
            by_neuron.entry(nid).or_default().push(ActivateItem {
                act: aid,
                phase,
                edges,
                absorbed: pdata.absorbed,
                inner: pdata.inner,
            });
        }
        let tasks: Vec<(NeuronId, Vec<ActivateItem>)> = order
            .into_iter()
            .map(|nid| (nid, by_neuron.remove(&nid).unwrap()))
            .collect();
        let results = self.thalamus.activate_batch(tasks, self.learning);
        for res in results {
            for (aid, seq) in res {
                if let Some(act) = self.thalamus.board.act_mut(aid) {
                    act.row_seq = Some(seq);
                }
            }
        }
        for &aid in &batch {
            if let Some(act) = self.thalamus.board.act_mut(aid) {
                act.activated = true;
            }
        }
        batch
    }

    /// Apply elected Calls: update `covered_by` on covered children's live observations, synchronize
    /// lifted edges on already-activated peers' live observations, record live extensions in place, and
    /// stash `(inner, absorbed)` for brand-new Calls awaiting batch activation.
    /// Returns any peer interneurons whose live rows received lifted-edge updates.
    pub(super) fn apply_elected_calls(
        &mut self,
        elected: Vec<ElectedCall>,
        pending: &mut FxHashMap<ActivationId, PendingCallData>,
    ) -> Vec<NeuronId> {
        let mut touched_peer_inters = Vec::new();
        for e in elected {
            if self.learning {
                for (child_n, child_seq) in e.covered_children {
                    if let Some(n) = self.thalamus.neuron_mut(child_n) {
                        n.set_covered_by(child_seq, e.neuron);
                    }
                }
                for (eid, peer_act) in e.lifted_peers {
                    let Some(snap) = self
                        .thalamus
                        .board
                        .edge(eid)
                        .and_then(|edge| edge.snapshot_from(peer_act))
                    else {
                        continue;
                    };
                    let Some((pn, pkind, pseq)) = self
                        .thalamus
                        .board
                        .act(peer_act)
                        .and_then(|a| Some((a.neuron_id, a.kind, a.row_seq?)))
                    else {
                        continue;
                    };
                    if let Some(n) = self.thalamus.neuron_mut(pn) {
                        n.append_live_edge(pseq, snap);
                    }
                    if pkind == NeuronKind::Inter {
                        touched_peer_inters.push(pn);
                    }
                }
            }
            if e.is_extension {
                if self.learning {
                    let row_seq = self.thalamus.board.act(e.call_id).and_then(|a| a.row_seq);
                    if let Some(seq) = row_seq {
                        if let Some(n) = self.thalamus.neuron_mut(e.neuron) {
                            n.record_live_extension(seq, &e.inner, &e.absorbed, &e.consumed_edges);
                        }
                    }

                    // Each Call covering the extended one drops the consumed edges from its live
                    // observation and takes the edges that are now inside it.
                    for &ancestor in &e.covering {
                        let Some((an, aseq)) =
                            self.thalamus.board.act(ancestor).and_then(|a| Some((a.neuron_id, a.row_seq?)))
                        else {
                            continue;
                        };
                        let absorbed: Vec<_> = e
                            .ancestor_absorbed
                            .iter()
                            .filter(|(by, _)| *by == ancestor)
                            .map(|(_, snap)| snap.clone())
                            .collect();
                        if let Some(n) = self.thalamus.neuron_mut(an) {
                            n.record_live_extension(aseq, &[], &absorbed, &e.consumed_edges);
                        }
                        touched_peer_inters.push(an);
                    }
                }
            } else {
                pending.insert(e.call_id, PendingCallData { inner: e.inner, absorbed: e.absorbed });
            }
        }
        touched_peer_inters
    }
}
