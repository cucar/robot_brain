/// Plain data held by, or handed to, a neuron.

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use crate::core::{EdgeSnapshot, Offset};
use crate::types::*;

/// What a recorded outcome names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum OutcomeTarget {
    /// An apex activation: its neuron and its phase.
    Neuron(NeuronId, PhaseId),
    /// An action dimension in which nothing ran, recorded only under `ActionPolicy::Nothing`.
    Silent(NeuronDimensionId),
}

impl OutcomeTarget {
    /// The neuron the outcome names, where it names one.
    #[inline]
    pub fn read_neuron(&self) -> Option<NeuronId> {
        match self {
            OutcomeTarget::Neuron(neuron, _) => Some(*neuron),
            OutcomeTarget::Silent(_) => None,
        }
    }
}

/// One apex outcome recorded on an `Observation` within the board window.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Observation {
    #[serde(alias = "seq")]
    pub id: ObservationId,
    #[serde(alias = "act")]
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
    #[serde(default)]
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

/// What a neuron's `H` observations hold for one target at one `(holder_phase, offset)`.
#[derive(Clone, Debug)]
pub struct OutcomeTally {
    pub holder_phase: PhaseId,
    pub target: OutcomeTarget,
    pub offset: Offset,
    /// Number of recorded occurrences.
    pub count: u32,
    /// Sum of the occurrences' rewards.
    pub total: f64,
    /// Sum of the occurrences' reward magnitudes.
    pub abs_total: f64,
}

impl OutcomeTally {
    /// Mean reward across the recorded occurrences.
    #[inline]
    pub fn mean(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.total / self.count as f64
        }
    }
}

/// Fixed neuron metadata (`alive` flips to `false` on decommissioning).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NeuronFacts {
    pub kind: NeuronKind,
    pub neuron_dimension: Option<NeuronDimensionId>,
    pub bucket: u32,
    pub channel: Option<ChannelId>,
    pub alive: bool,
}

/// One per-neuron observation update produced by a recognition wave on `Board`.
#[derive(Clone, Debug)]
pub enum RecognitionOp {
    /// Open a new Call's observation on its owning interneuron (missing inner relations filled locally).
    NewCall {
        activation_id: ActivationId,
        phase_id: PhaseId,
        edges: Vec<EdgeSnapshot>,
        absorbed: Vec<EdgeSnapshot>,
        matched_hits: Vec<(RelationId, f32)>,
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
    /// Attach or update a lifted outside edge snapshot on an existing peer observation.
    UpdatePeerEdge {
        observation_id: ObservationId,
        activation_id: ActivationId,
        phase_id: PhaseId,
        edge: EdgeSnapshot,
    },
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
