/// Plain data structs held by `ObservationBatch` and returned by `recognize_frame`.

use rustc_hash::FxHashMap;

use super::observation_batch::ObservationBatch;
use crate::core::EdgeSnapshot;
use crate::storage::PreScannedCandidate;
use crate::types::*;

/// Everything `recognize_frame` returns to `learn_frame`:
/// - `observations`: coalesced `ObservationBatch` to flush in Learn Op 1
/// - `used_by`: parent lists piggybacked from recognition Hop 1 (`get_edge_functions`)
/// - `pre_scans`: `Leave`/`Cut-Split`/`Inline-Merge` local scans piggybacked from recognition Hop 2
#[derive(Default)]
pub(crate) struct RecognitionResult {
    pub(crate) observations: ObservationBatch,
    pub(crate) used_by: FxHashMap<NeuronId, Vec<NeuronId>>,
    pub(crate) pre_scans: FxHashMap<NeuronId, PreScannedCandidate>,
}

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
