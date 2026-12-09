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
    pub(crate) fn recognize_frame(&mut self) {
        let mut pending: FxHashMap<ActivationId, PendingCallData> = FxHashMap::default();
        let mut activity = FrameActivity::default();

        let extra_probe_edges = self.spawn_and_notify_base_edges(&mut activity);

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

    /// Spawn canonical base edges for the current frame and append newly arrived edges
    /// onto already-activated prior-frame activations' live `HistoryRow`s (Edge Case 2).
    fn spawn_and_notify_base_edges(&mut self, activity: &mut FrameActivity) -> Vec<EdgeId> {
        let prior_notifies = self.thalamus.board.spawn_base_edges(self.frame_no, &self.policy);
        let mut extra_probe_edges = Vec::with_capacity(prior_notifies.len());
        for (eid, prior_act) in prior_notifies {
            extra_probe_edges.push(eid);
            let Some(act) = self.thalamus.board.act(prior_act) else {
                continue;
            };
            let (nid, kind, seq_opt) = (act.neuron, act.kind, act.row_seq);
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
            if self.thalamus.board.unactivated.is_empty() && extended_acts.is_empty() {
                break;
            }
            waves = wave + 1;

            // Batch-activate all queued activations for this wave and record them for Pass 2a.
            let newly_act = self.activate_unactivated_batch(pending);
            for &aid in &newly_act {
                if let Some(a) = self.thalamus.board.act(aid) {
                    activity.record(a.neuron, a.kind);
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

            // Queue any in-place extended Calls so the next wave probes their newly lifted edges.
            for e in &elected {
                if e.is_extension {
                    activity.record_inter(e.neuron);
                    extended_acts.push(e.call_id);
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
            if let Some(eids) = self.thalamus.board.edges_by_act.get(&aid) {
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
            let nid = act.neuron;
            let phase = act.phase_id;
            let mut edges = Vec::new();
            if let Some(eids) = self.thalamus.board.edges_by_act.get(&aid) {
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

    /// Apply elected Calls: update `covered_by` on covered children's live rows, synchronize
    /// lifted edges on already-activated peers' live rows, record live extensions in place, and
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
                        .and_then(|a| Some((a.neuron, a.kind, a.row_seq?)))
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
            // Update `max_reach_t` and `span_s` from the call's reach
            if let Some(call) = self.thalamus.board.act(e.call_id) {
                let rt = call.reach_t;
                let entry = self.reach_of.entry(e.neuron).or_insert(1);
                if rt > *entry {
                    *entry = rt;
                }
                if rt > self.span_s {
                    self.span_s = rt;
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
                }
            } else {
                pending.insert(e.call_id, PendingCallData { inner: e.inner, absorbed: e.absorbed });
            }
        }
        touched_peer_inters
    }
}
