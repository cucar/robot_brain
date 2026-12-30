/// Coalesced observation batch that collects frame admission and all recognition waves into
/// a single `Thalamus::apply_recognition_batch` flush once recognition reaches its fixed point.

use rustc_hash::FxHashMap;

use super::frame_activity::FrameActivity;
use super::types::{NewObservation, ObservationExtension};
use crate::core::EdgeSnapshot;
use crate::storage::{RecognitionOp, Registry};
use crate::types::*;

/// Coalesced observation writes collected across `start_frame` and all waves of `recognize_edges`.
#[derive(Default)]
pub(crate) struct ObservationBatch {
    /// Brand-new base and Call observations born during this recognition pass, in creation order.
    new_observations: Vec<NewObservation>,
    /// Lookup from `ActivationId` to its index in `new_observations`.
    new_index: FxHashMap<ActivationId, usize>,
    /// Coalesced `ExtendCall` updates for prior-frame Call observations.
    extensions: Vec<ObservationExtension>,
    /// Lookup from `(neuron_id, prior_observation_id)` to its index in `extensions`.
    extension_index: FxHashMap<(NeuronId, ObservationId), usize>,
    /// `MarkCovered` updates for prior-frame observations: `(neuron_id, observation_id, covering_interneuron_id)`.
    mark_covered: Vec<(NeuronId, ObservationId, NeuronId)>,
    /// Lookup from `(neuron_id, prior_observation_id)` to its index in `mark_covered`.
    mark_covered_index: FxHashMap<(NeuronId, ObservationId), usize>,
    /// Coalesced `UpdatePeerEdge` updates for prior-frame observations (`None` once consumed by an extension).
    /// The trailing `bool` marks whether this peer enters `FrameActivity` (uncovered `start_frame` neighbors
    /// and lifted interneuron peers, excluding covered lower-stack peers and lifted base peers).
    peer_edges: Vec<Option<(NeuronId, ObservationId, EdgeSnapshot, bool)>>,
    /// Lookup from `(neuron_id, prior_observation_id, edge_id)` to its index in `peer_edges`.
    peer_edge_index: FxHashMap<(NeuronId, ObservationId, EdgeId), usize>,
}

impl ObservationBatch {
    /// True when no observations or prior-frame updates are waiting to be flushed.
    pub(crate) fn is_empty(&self) -> bool {
        self.new_observations.is_empty()
            && self.extensions.is_empty()
            && self.mark_covered.is_empty()
            && self.peer_edge_index.is_empty()
    }

    /// True when `activation_id` is already staged as a new observation in this batch.
    pub(crate) fn has_new_observation(&self, activation_id: ActivationId) -> bool {
        self.new_index.contains_key(&activation_id)
    }

    /// Add a brand-new base activation observation admitted during `start_frame`.
    pub(crate) fn push_new_base(
        &mut self,
        neuron_id: NeuronId,
        activation_id: ActivationId,
        phase_id: PhaseId,
        edges: Vec<EdgeSnapshot>,
    ) {

        // Append the base observation in exact admission order and index it by `activation_id`.
        let index = self.new_observations.len();
        self.new_observations.push(NewObservation {
            neuron_id,
            activation_id,
            phase_id,
            covered_by: None,
            edges,
            absorbed: Vec::new(),
            matched_hits: Vec::new(),
            extended_hits: Vec::new(),
            is_call: false,
        });
        self.new_index.insert(activation_id, index);
    }

    /// Add a brand-new Call observation elected during a recognition wave.
    pub(crate) fn push_new_call(
        &mut self,
        neuron_id: NeuronId,
        activation_id: ActivationId,
        phase_id: PhaseId,
        edges: Vec<EdgeSnapshot>,
        absorbed: Vec<EdgeSnapshot>,
        matched_hits: Vec<(RelationId, f32)>,
    ) {

        // Append the Call observation in exact election order and index it by `activation_id`.
        let index = self.new_observations.len();
        self.new_observations.push(NewObservation {
            neuron_id,
            activation_id,
            phase_id,
            covered_by: None,
            edges,
            absorbed,
            matched_hits,
            extended_hits: Vec::new(),
            is_call: true,
        });
        self.new_index.insert(activation_id, index);
    }

    /// Record that `activation_id` was covered by `covering_interneuron_id`, updating a staged
    /// same-frame observation in place or queuing `MarkCovered` for a prior-frame observation.
    pub(crate) fn mark_covered(
        &mut self,
        activation_id: ActivationId,
        neuron_id: NeuronId,
        observation_id: Option<ObservationId>,
        covering_interneuron_id: NeuronId,
    ) {

        // Update same-frame bases and earlier-wave Calls directly so they flush under their final `covered_by`.
        if let Some(&index) = self.new_index.get(&activation_id) {
            self.new_observations[index].covered_by = Some(covering_interneuron_id);
            return;
        }

        // Queue or overwrite a prior-frame `MarkCovered` op when the activation already owns an observation.
        let Some(observation_id) = observation_id else { return; };
        let key = (neuron_id, observation_id);
        if let Some(&index) = self.mark_covered_index.get(&key) {
            self.mark_covered[index].2 = covering_interneuron_id;
            return;
        }

        // Append a fresh prior-frame `MarkCovered` entry and index it by `(neuron_id, observation_id)`.
        let index = self.mark_covered.len();
        self.mark_covered.push((neuron_id, observation_id, covering_interneuron_id));
        self.mark_covered_index.insert(key, index);
    }

    /// Record a live Call extension (or covering-ancestor propagation), folding it into a staged
    /// same-frame Call in place or coalescing it into one prior-frame `ExtendCall` op.
    pub(crate) fn record_extension(
        &mut self,
        activation_id: ActivationId,
        neuron_id: NeuronId,
        observation_id: Option<ObservationId>,
        inner: Vec<(RelationId, f32)>,
        absorbed: Vec<EdgeSnapshot>,
        consumed_edge_ids: Vec<EdgeId>,
    ) {

        // Fold extensions of Calls born earlier in this same recognition pass directly into their entry.
        if let Some(&index) = self.new_index.get(&activation_id) {
            self.extend_new_observation(index, inner, absorbed, &consumed_edge_ids);
            return;
        }

        // Drop any staged peer-edge updates on this prior-frame observation that were just consumed.
        let Some(observation_id) = observation_id else { return; };
        self.drop_consumed_prior_peer_edges(neuron_id, observation_id, &consumed_edge_ids);

        // Merge into an existing prior-frame extension when this observation already extended earlier in the pass.
        let key = (neuron_id, observation_id);
        if let Some(&index) = self.extension_index.get(&key) {
            let extension = &mut self.extensions[index];
            extension.inner.extend(inner);
            extension.absorbed.extend(absorbed);
            extension.consumed_edge_ids.extend(consumed_edge_ids);
            return;
        }

        // Append a fresh prior-frame extension entry and index it by `(neuron_id, observation_id)`.
        let index = self.extensions.len();
        self.extensions.push(ObservationExtension {
            neuron_id,
            observation_id,
            inner,
            absorbed,
            consumed_edge_ids,
        });
        self.extension_index.insert(key, index);
    }

    /// Fold an in-place extension into a staged same-frame Call observation.
    fn extend_new_observation(
        &mut self,
        index: usize,
        inner: Vec<(RelationId, f32)>,
        absorbed: Vec<EdgeSnapshot>,
        consumed_edge_ids: &[EdgeId],
    ) {

        // Remove consumed outside edges and append the newly matched hits and absorbed edges.
        let observation = &mut self.new_observations[index];
        if !consumed_edge_ids.is_empty() {
            observation.edges.retain(|edge| !consumed_edge_ids.contains(&edge.edge_id));
        }
        observation.extended_hits.extend(inner);
        observation.absorbed.extend(absorbed);
    }

    /// Clear any staged prior-frame peer-edge updates on `(neuron_id, observation_id)` consumed by an extension.
    fn drop_consumed_prior_peer_edges(
        &mut self,
        neuron_id: NeuronId,
        observation_id: ObservationId,
        consumed_edge_ids: &[EdgeId],
    ) {

        // Clear each consumed `(neuron_id, observation_id, edge_id)` entry so flush does not re-insert a dropped edge.
        for &edge_id in consumed_edge_ids {
            if let Some(index) = self.peer_edge_index.remove(&(neuron_id, observation_id, edge_id)) {
                self.peer_edges[index] = None;
            }
        }
    }

    /// Upsert a lifted outside edge snapshot on either a staged same-frame observation or a prior-frame one.
    pub(crate) fn upsert_peer_edge(
        &mut self,
        activation_id: ActivationId,
        neuron_id: NeuronId,
        observation_id: Option<ObservationId>,
        edge: EdgeSnapshot,
        record_activity: bool,
    ) {

        // Update same-frame bases and earlier-wave Calls directly in their staged edge list.
        if let Some(&index) = self.new_index.get(&activation_id) {
            Self::upsert_edge_snapshot(&mut self.new_observations[index].edges, edge);
            return;
        }

        // Coalesce lifted edge updates for prior-frame observations to at most one op per `(neuron_id, observation_id, edge_id)`.
        let Some(observation_id) = observation_id else { return; };
        self.upsert_prior_peer_edge(neuron_id, observation_id, edge, record_activity);
    }

    /// Coalesce a newly arrived or lifted outside edge snapshot onto a prior-frame observation,
    /// preserving `record_activity` if any update on `(neuron_id, observation_id, edge.edge_id)` requested it.
    pub(crate) fn upsert_prior_peer_edge(
        &mut self,
        neuron_id: NeuronId,
        observation_id: ObservationId,
        edge: EdgeSnapshot,
        record_activity: bool,
    ) {

        // Overwrite an existing staged update for `(neuron_id, observation_id, edge.edge_id)` in place to preserve order.
        let key = (neuron_id, observation_id, edge.edge_id);
        if let Some(&index) = self.peer_edge_index.get(&key) {
            let keep_activity = self.peer_edges[index].as_ref().map_or(false, |entry| entry.3);
            self.peer_edges[index] = Some((neuron_id, observation_id, edge, keep_activity || record_activity));
            return;
        }

        // Append a fresh staged peer-edge update for this prior-frame observation.
        let index = self.peer_edges.len();
        self.peer_edges.push(Some((neuron_id, observation_id, edge, record_activity)));
        self.peer_edge_index.insert(key, index);
    }

    /// Replace an existing snapshot with the same `edge_id` in place, or push `edge` if absent.
    fn upsert_edge_snapshot(edges: &mut Vec<EdgeSnapshot>, edge: EdgeSnapshot) {

        // Mirror `Neuron::merge_edge` in-place replacement semantics for staged same-frame observations.
        if let Some(existing) = edges.iter_mut().find(|existing| existing.edge_id == edge.edge_id) {
            *existing = edge;
            return;
        }
        edges.push(edge);
    }

    /// Build `FrameActivity` from every neuron whose observation is created or updated in this batch.
    pub(crate) fn collect_activity(&self, registry: &Registry) -> FrameActivity {

        // Gather all touched base neurons and interneurons across all four observation tables.
        let mut activity = FrameActivity::default();
        self.collect_new_observation_activity(registry, &mut activity);
        self.collect_extension_activity(&mut activity);
        self.collect_mark_covered_activity(registry, &mut activity);
        self.collect_peer_edge_activity(registry, &mut activity);
        activity
    }

    /// Record every newly admitted base neuron and newly elected interneuron into `activity`.
    fn collect_new_observation_activity(&self, registry: &Registry, activity: &mut FrameActivity) {

        // Record each newly opened observation using its neuron kind from the registry.
        for observation in &self.new_observations {
            activity.record(observation.neuron_id, registry[observation.neuron_id].kind);
        }
    }

    /// Record every prior-frame interneuron extended or propagated into during recognition.
    fn collect_extension_activity(&self, activity: &mut FrameActivity) {

        // Every extended Call or covering ancestor is an interneuron.
        for extension in &self.extensions {
            activity.record_interneuron(extension.neuron_id);
        }
    }

    /// Record every prior-frame child interneuron whose `covered_by` changed during recognition.
    fn collect_mark_covered_activity(&self, registry: &Registry, activity: &mut FrameActivity) {

        // Notify learning whenever an existing Call activation is covered by a parent Call.
        for &(neuron_id, _, _) in &self.mark_covered {
            if registry[neuron_id].kind == NeuronKind::Inter {
                activity.record_interneuron(neuron_id);
            }
        }
    }

    /// Record every eligible prior-frame neighbor or lifted peer neuron that received an edge update.
    fn collect_peer_edge_activity(&self, registry: &Registry, activity: &mut FrameActivity) {

        // Record only uncovered `start_frame` neighbors and wave-lifted interneuron peers.
        for &(neuron_id, _, _, record_activity) in self.peer_edges.iter().flatten() {
            if record_activity {
                activity.record(neuron_id, registry[neuron_id].kind);
            }
        }
    }

    /// Convert all staged updates into one deterministic `RecognitionOp` batch for `Thalamus`:
    /// 1. Prior-frame `ExtendCall` (drops consumed edges before `MarkCovered` moves surviving edges)
    /// 2. Prior-frame `MarkCovered` (moves surviving edges into `Some(parent)` before new edges arrive)
    /// 3. Prior-frame `UpdatePeerEdge` (inserts/updates surviving edges directly under final `covered_by`)
    /// 4. Same-frame `OpenObservation` (opens all new bases and Calls in creation order under final state)
    pub(crate) fn into_recognition_ops(self) -> Vec<(NeuronId, RecognitionOp)> {

        // Pre-size the final batch and append all four phases in strict dependency order.
        let capacity =
            self.extensions.len() + self.mark_covered.len() + self.peer_edge_index.len() + self.new_observations.len();
        let mut ops = Vec::with_capacity(capacity);
        Self::append_extension_ops(self.extensions, &mut ops);
        Self::append_mark_covered_ops(self.mark_covered, &mut ops);
        Self::append_peer_edge_ops(self.peer_edges, &mut ops);
        Self::append_new_observation_ops(self.new_observations, &mut ops);
        ops
    }

    /// Emit all coalesced prior-frame `ExtendCall` ops into `ops`.
    fn append_extension_ops(extensions: Vec<ObservationExtension>, ops: &mut Vec<(NeuronId, RecognitionOp)>) {

        // Push each prior-frame Call's merged extension update.
        for extension in extensions {
            ops.push((
                extension.neuron_id,
                RecognitionOp::ExtendCall {
                    observation_id: extension.observation_id,
                    inner: extension.inner,
                    absorbed: extension.absorbed,
                    consumed_edge_ids: extension.consumed_edge_ids,
                },
            ));
        }
    }

    /// Emit all prior-frame `MarkCovered` ops into `ops`.
    fn append_mark_covered_ops(
        mark_covered: Vec<(NeuronId, ObservationId, NeuronId)>,
        ops: &mut Vec<(NeuronId, RecognitionOp)>,
    ) {

        // Push each prior-frame observation's final covering interneuron.
        for (neuron_id, observation_id, covering_interneuron_id) in mark_covered {
            ops.push((
                neuron_id,
                RecognitionOp::MarkCovered { observation_id, covering_interneuron_id },
            ));
        }
    }

    /// Emit all surviving coalesced prior-frame `UpdatePeerEdge` ops into `ops`.
    fn append_peer_edge_ops(
        peer_edges: Vec<Option<(NeuronId, ObservationId, EdgeSnapshot, bool)>>,
        ops: &mut Vec<(NeuronId, RecognitionOp)>,
    ) {

        // Emit only peer edges not cleared by a prior-frame extension in first-seen order.
        for (neuron_id, observation_id, edge, _) in peer_edges.into_iter().flatten() {
            ops.push((neuron_id, RecognitionOp::UpdatePeerEdge { observation_id, edge }));
        }
    }

    /// Emit all same-frame `OpenObservation` ops into `ops` in exact creation order.
    fn append_new_observation_ops(
        new_observations: Vec<NewObservation>,
        ops: &mut Vec<(NeuronId, RecognitionOp)>,
    ) {

        // Open each new base or Call observation directly under its final post-recognition state.
        for observation in new_observations {
            ops.push((
                observation.neuron_id,
                RecognitionOp::OpenObservation {
                    activation_id: observation.activation_id,
                    phase_id: observation.phase_id,
                    covered_by: observation.covered_by,
                    edges: observation.edges,
                    absorbed: observation.absorbed,
                    matched_hits: observation.matched_hits,
                    extended_hits: observation.extended_hits,
                    is_call: observation.is_call,
                },
            ));
        }
    }
}
