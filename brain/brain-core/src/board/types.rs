/// Plain data carried by the board.

use crate::core::EdgeSnapshot;
use crate::types::*;

/// Result of applying a winning `CallExtension` in place onto `Board` via `Board::extend_calls`.
#[derive(Clone, Debug)]
pub struct AppliedCallExtension {
    /// Interneuron of the extended Call.
    pub interneuron_id: NeuronId,
    /// Existing live Call that was extended in place.
    pub call_id: ActivationId,
    /// Apex Call standing on top of `call_id` (`call_id` itself when uncovered).
    pub apex: ActivationId,
    /// Covered child `(activation_id, neuron_id, kind, observation_id)` captured before covering.
    pub covered_children: Vec<(ActivationId, NeuronId, NeuronKind, Option<ObservationId>)>,
    /// Matched boundary edges `(edge_id, relation_id, error)` removed from the board.
    pub matched_edges: Vec<(EdgeId, RelationId, f32)>,
    /// Absorbed internal edge snapshots for the extended Call.
    pub absorbed: Vec<EdgeSnapshot>,
    /// Covering ancestors of `call_id`, nearest first.
    pub covering: Vec<ActivationId>,
    /// Edges absorbed inside covering ancestors of `call_id`.
    pub ancestor_absorbed: Vec<(ActivationId, EdgeSnapshot)>,
    /// Lifted peer `(edge_id, peer_activation_id)` pairs whose live observations must take the lifted edge.
    pub lifted_peers: Vec<(EdgeId, ActivationId)>,
}

/// Result of placing a winning brand-new Call `Fit` onto `Board` via `Board::elect_new_calls`.
#[derive(Clone, Debug)]
pub struct AppliedFit {
    /// Interneuron of the newly placed Call.
    pub interneuron_id: NeuronId,
    /// Activation ID of the newly created Call (which is its own apex).
    pub call_id: ActivationId,
    /// Covered child `(activation_id, neuron_id, kind, observation_id)` captured before covering.
    pub covered_children: Vec<(ActivationId, NeuronId, NeuronKind, Option<ObservationId>)>,
    /// Matched edges `(edge_id, relation_id, error)` removed from the board.
    pub matched_edges: Vec<(EdgeId, RelationId, f32)>,
    /// Absorbed internal edge snapshots for the new Call.
    pub absorbed: Vec<EdgeSnapshot>,
    /// Lifted peer `(edge_id, peer_activation_id)` pairs whose live observations must take the lifted edge.
    pub lifted_peers: Vec<(EdgeId, ActivationId)>,
}

/// What extending a Call in place did to the edges around it.
#[derive(Clone, Debug, Default)]
pub(super) struct ExtendedEdges {
    /// The Call standing on the apex over the extended Call (the extended Call itself when uncovered).
    pub apex: ActivationId,
    /// The Calls covering the extended Call, nearest first.
    pub covering: Vec<ActivationId>,
    /// Edges now inside the extended Call, each stack cut at that Call.
    pub absorbed: Vec<EdgeSnapshot>,
    /// Edges now inside a Call covering the extended Call, each with the Call that absorbed it.
    pub ancestor_absorbed: Vec<(ActivationId, EdgeSnapshot)>,
    /// Already-activated `(edge_id, activation_id)` pairs whose live observations must take the lifted edge.
    pub lifted_peers: Vec<(EdgeId, ActivationId)>,
}

/// One frame retained on the board for listing and reward attribution.
#[derive(Clone, Debug)]
pub struct Frame {
    pub no: FrameNumber,
    /// Strong (world-reported) event activations admitted on this frame.
    pub events: Vec<ActivationId>,
    /// Strong (world-reported) action activations that ran on this frame.
    pub actions: Vec<ActivationId>,
    /// Weak (inferred/predicted) event activations admitted from the previous frame.
    pub inferred_events: Vec<ActivationId>,
    /// Weak (inferred/predicted) action activations admitted from the previous frame.
    pub inferred_actions: Vec<ActivationId>,
    /// Interneuron Calls filed under this frame (whose tip stands here, or carried forward).
    pub calls: Vec<ActivationId>,
    pub rewards: Vec<Reward>,
}
