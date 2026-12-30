/// Plain data held by, or handed to, a neuron.

use rustc_hash::FxHashMap;

use crate::core::{EdgeSnapshot, Offset};
use crate::dictionary::Relation;
use crate::storage::OutcomeTarget;
use crate::types::*;

/// One apex outcome recorded on an `Observation` within the board window.
#[derive(Clone, Debug, PartialEq)]
pub struct RewardOutcome {
    /// Phase of the recording neuron at the stance point (`0` for base).
    pub holder_phase: PhaseId,
    pub target: OutcomeTarget,
    /// Signed offset from the stance position to the target (`1 <= offset_t <= T`).
    pub offset: Offset,
    /// Frame the target stood in, so a later reward share finds the occurrence it pays.
    pub frame: FrameNumber,
    /// Total reward share accumulated for this occurrence (`0.0` for events and for silence).
    pub reward: f64,
}

/// One observation of a neuron's `H`-bounded history ring: strictly 1 per activation/Call.
#[derive(Clone, Debug)]
pub struct Observation {
    pub id: ObservationId,
    pub activation_id: ActivationId,
    pub phase: PhaseId,
    /// Parent interneuron that covered this activation (`None` if standalone).
    pub covered_by: Option<NeuronId>,
    /// Outside active edges touching this activation (oriented outward: `end_a.top.neuron == self.id`).
    pub edges: Vec<EdgeSnapshot>,
    /// Calls only: active edges whose both ends were covered by this Call (removed from board).
    pub absorbed: Vec<EdgeSnapshot>,
    /// Calls only: inside relations of this neuron keyed by permanent local `RelationId` -> hit score (`1-err` / `0.0`).
    /// Multi-lap Calls append additional hit entries for the same `RelationId` as laps accumulate.
    pub inner: Vec<(RelationId, f32)>,
    /// Apex outcomes observed on the frames after this activation, gated by the `future` policy.
    pub rewards: Vec<RewardOutcome>,
}

/// One update to the reward outcomes of a live observation.
#[derive(Clone, Debug)]
pub enum OutcomeWrite {
    /// A new occurrence, carrying the reward share of the frame the target stood in.
    Record { observation_id: ObservationId, outcome: RewardOutcome },
    /// An earlier-frame reward share, added into what the stance already recorded for `frame`.
    /// `target` of `None` pays every outcome recorded there that names a neuron.
    Share {
        observation_id: ObservationId,
        holder_phase: PhaseId,
        offset_t: i32,
        frame: FrameNumber,
        target: Option<NeuronId>,
        reward: f64,
    },
}

/// Fixed neuron metadata (`alive` flips to `false` on decommissioning).
#[derive(Clone, Debug)]
pub struct NeuronFacts {
    pub kind: NeuronKind,
    pub neuron_dimension: Option<NeuronDimensionId>,
    pub bucket: u32,
    pub channel: Option<ChannelId>,
    pub alive: bool,
}

/// One per-neuron observation update produced by frame admission and recognition on `Board`.
#[derive(Clone, Debug)]
pub enum RecognitionOp {
    /// Open a new base or Call observation on its owning neuron directly under its final `covered_by`.
    /// When `is_call` is true, missing inner relations are filled locally before applying `extended_hits`.
    OpenObservation {
        activation_id: ActivationId,
        phase_id: PhaseId,
        covered_by: Option<NeuronId>,
        edges: Vec<EdgeSnapshot>,
        absorbed: Vec<EdgeSnapshot>,
        matched_hits: Vec<(RelationId, f32)>,
        extended_hits: Vec<(RelationId, f32)>,
        is_call: bool,
    },
    /// Append inner hits, absorbed edges, and consumed-edge drops onto an existing Call observation.
    ExtendCall {
        observation_id: ObservationId,
        inner: Vec<(RelationId, f32)>,
        absorbed: Vec<EdgeSnapshot>,
        consumed_edge_ids: Vec<EdgeId>,
    },
    /// Mark a covered child's existing observation as covered by `covering_interneuron_id`.
    MarkCovered {
        observation_id: ObservationId,
        covering_interneuron_id: NeuronId,
    },
    /// Attach or update a lifted or newly arrived outside edge snapshot on an existing peer observation.
    UpdatePeerEdge {
        observation_id: ObservationId,
        edge: EdgeSnapshot,
    },
}

/// One relation evaluated locally on its owning interneuron during Pass 1 (`Leave`) Hop 1.
#[derive(Clone, Debug)]
pub struct LeaveRelationCheck {
    pub interneuron_id: NeuronId,
    pub relation_no: usize,
    pub relation: Relation,
    pub worth: f32,
    pub fails_worth: bool,
    pub min_support: f32,
}

/// One open-thread interneuron (`K >= 3`) collected locally during Pass 2 (`Cut-Split`) Hop 1.
#[derive(Clone, Debug)]
pub struct CutSplitNeuronCheck {
    pub candidate_offset: usize,
    pub interneuron_id: NeuronId,
    pub relations: Vec<Relation>,
    /// Precomputed `misses_paid` for each interior relation `1..(K - 1)`.
    pub interior_misses: Vec<f32>,
}

/// One oriented support query routed to `relation.top_a` during consolidated `update_functions` Hop 2.
#[derive(Clone, Copy, Debug)]
pub struct UpdateSupportQuery<'a> {
    pub query_id: usize,
    pub relation: &'a Relation,
    /// Owner interneuron for `>= min_support` check (`None` when only uncovered support is needed).
    pub owner_id: Option<NeuronId>,
    /// Minimum support threshold for `has_relation_support` (`2.0` or `3.0`; ignored when `owner_id` is `None`).
    pub min_support: f32,
    /// Whether to also measure exact uncovered (`covered_by == None`) support (for `Cut-Split`).
    pub measure_uncovered: bool,
}

/// Summary of function mutations, new allocations, and retirements from a `Thalamus` learning pass.
#[derive(Clone, Debug, Default)]
pub struct UpdatePassEffects {
    pub mutated: Vec<NeuronId>,
    pub retired: Vec<NeuronId>,
    pub added: usize,
}

/// Board-facing splice metadata emitted when `Thalamus` completes one `Inline-Merge`.
#[derive(Clone, Debug)]
pub struct InlineMergeEvent {
    pub child_id: NeuronId,
    pub parent_id: NeuronId,
    pub parent_child_phase: PhaseId,
    pub child_to_parent_phase: FxHashMap<PhaseId, PhaseId>,
    pub tip_phase: PhaseId,
    pub mutated_higher_parents: Vec<NeuronId>,
}

/// Summary of one `Thalamus::decommission_neurons` batch pass.
#[derive(Clone, Debug, Default)]
pub struct DecommissionOutcome {
    pub deferred: Vec<NeuronId>,
    pub decommissioned: usize,
    pub cascaded_retired: usize,
}
