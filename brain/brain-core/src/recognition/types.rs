/// Plain data passed between recognition steps (and shared with learning's `Create` waves).

use crate::core::EdgeSnapshot;
use crate::types::*;

/// Result of one elected Call in a round (for batch activation or live extension).
#[derive(Clone, Debug)]
pub struct ElectedCall {
    pub call_id: ActivationId,
    pub neuron: NeuronId,
    pub is_extension: bool,
    /// The Call standing on the apex over `call_id`: the Call itself unless it extended under cover.
    pub apex: ActivationId,
    /// For extensions under cover: the Calls covering `call_id`, nearest first.
    pub covering: Vec<ActivationId>,
    /// For extensions under cover: edges now inside a covering Call, each with the Call that absorbed it.
    pub ancestor_absorbed: Vec<(ActivationId, EdgeSnapshot)>,
    pub inner: Vec<(RelId, f32)>,
    pub absorbed: Vec<EdgeSnapshot>,
    /// For live extensions: `EdgeId`s matched or absorbed by this extension, which must be removed
    /// from the extended Call's already-written `Observation.edges` so consumed edges don't linger
    /// as phantom outside neighbors.
    pub consumed_edges: Vec<EdgeId>,
    /// Covered child `(child_neuron, child_row_seq)` pairs whose `covered_by` should be updated.
    pub covered_children: Vec<(NeuronId, RowSeq)>,
    /// Already-activated peer `(edge_id, peer_act_id)` pairs whose live `Observation.edges` must be updated after lift.
    pub lifted_peers: Vec<(EdgeId, ActivationId)>,
}

/// Stashed Call metadata waiting for its round's batch activation.
#[derive(Default)]
pub(crate) struct PendingCallData {
    pub(crate) inner: Vec<(RelId, f32)>,
    pub(crate) absorbed: Vec<EdgeSnapshot>,
}
