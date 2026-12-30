/// Plain data structs held by `ObservationBatch` until recognition finishes and flushes to `Thalamus`.

use crate::core::EdgeSnapshot;
use crate::types::*;

/// One brand-new base or Call observation staged in `ObservationBatch` until recognition finishes.
#[derive(Clone, Debug)]
pub(crate) struct NewObservation {
    pub(crate) neuron_id: NeuronId,
    pub(crate) activation_id: ActivationId,
    pub(crate) phase_id: PhaseId,
    pub(crate) covered_by: Option<NeuronId>,
    pub(crate) edges: Vec<EdgeSnapshot>,
    pub(crate) absorbed: Vec<EdgeSnapshot>,
    pub(crate) matched_hits: Vec<(RelationId, f32)>,
    pub(crate) extended_hits: Vec<(RelationId, f32)>,
    pub(crate) is_call: bool,
}

/// Coalesced live extension updates for one prior-frame Call observation across recognition waves.
#[derive(Clone, Debug)]
pub(crate) struct ObservationExtension {
    pub(crate) neuron_id: NeuronId,
    pub(crate) observation_id: ObservationId,
    pub(crate) inner: Vec<(RelationId, f32)>,
    pub(crate) absorbed: Vec<EdgeSnapshot>,
    pub(crate) consumed_edge_ids: Vec<EdgeId>,
}
