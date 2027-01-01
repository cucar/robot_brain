/// Plain data produced by, or passed between, the `Brain`'s per-frame stages.

use crate::core::{ActivationDimensions, Position};
use crate::dictionary::Function;
use crate::types::*;

/// One resolved prediction / action output for the frame ahead.
#[derive(Clone, Debug)]
pub struct Output {
    pub neuron_dimension: NeuronDimensionId,
    pub bucket: u32,
    pub pos: Position,
    pub kind: NeuronKind,
    /// Expected reward of an action in reward units; `0.0` for an event and for an untried action.
    pub estimate: f64,
    pub share: f64,
    pub voters: usize,
}

/// Summary counters for the most recently processed frame.
#[derive(Clone, Debug, Default)]
pub struct FrameStats {
    pub frame: FrameNumber,
    pub base_activations: usize,
    pub apex_activations: usize,
    pub levels: usize,
    pub added: usize,
    pub retired: usize,
    pub neurons: usize,
    pub patterns: usize,
    pub connections: usize,
    pub voters: usize,
    pub voters_above_base: usize,
    pub elapsed_ms: f64,
}

/// One living function entry exported for inspection & N-API serialization.
#[derive(Clone, Debug)]
pub struct DictionaryEntry {
    pub interneuron_id: NeuronId,
    pub function: Function,
    pub description: String,
}

/// Snapshot of one strong apex activation standing at a frame.
#[derive(Clone)]
pub(crate) struct ApexEntry {
    pub(crate) activation_id: ActivationId,
    pub(crate) neuron_id: NeuronId,
    pub(crate) phase: PhaseId,
    pub(crate) kind: NeuronKind,
    pub(crate) activation_dimensions: ActivationDimensions,
    pub(crate) pos: Position,
}

/// What one voter proposes for one base symbol at one position of the frame ahead:
/// how often its observations were followed by that symbol there, and with what rewards.
/// A `bucket` of `None` proposes silence in an action neuron dimension: how often nothing ran there.
#[derive(Clone)]
pub(crate) struct Proposal {
    pub(crate) neuron_dimension: NeuronDimensionId,
    pub(crate) pos: Position,
    pub(crate) bucket: Option<u32>,
    pub(crate) count: f64,
    pub(crate) total: f64,
    pub(crate) abs_total: f64,
}

/// Running resolution state of one candidate bucket: accumulated voter share,
/// the weighted sums of its normalized and raw mean rewards, and the sum of the weights.
#[derive(Default)]
pub(crate) struct BucketCandidate {
    pub(crate) share: f64,
    pub(crate) norm_weighted: f64,
    pub(crate) raw_weighted: f64,
    pub(crate) weight_sum: f64,
}
