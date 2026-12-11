/// Plain data held by, or handed to, a neuron.

use serde::{Deserialize, Serialize};

use crate::core::{Axes, EdgeSnapshot, Offset};
use crate::types::*;

/// What a recorded outcome names (D25).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum OutcomeTarget {
    /// An apex activation: its neuron and its phase.
    Neuron(NeuronId, PhaseId),
    /// An action dimension in which nothing ran, recorded only under `ActionPolicy::Nothing`.
    Silent(DimensionId),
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

/// One apex outcome recorded on an `Observation` within the board window (D25).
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

/// One observation of a neuron's `H`-bounded history ring (D18): strictly 1 per activation/Call.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Observation {
    pub seq: RowSeq,
    pub act: ActivationId,
    pub phase: PhaseId,
    /// Parent interneuron that covered this activation (`None` if standalone).
    pub covered_by: Option<NeuronId>,
    /// Outside active edges touching this activation (oriented outward: `end_a.top.neuron == self.id`).
    pub edges: Vec<EdgeSnapshot>,
    /// Calls only: active edges whose both ends were covered by this Call (removed from board).
    pub absorbed: Vec<EdgeSnapshot>,
    /// Calls only: inside relations of this neuron keyed by permanent local `RelId` -> hit score (`1-err` / `0.0`).
    /// Multi-lap Calls append additional hit entries for the same `RelId` as laps accumulate.
    pub inner: Vec<(RelId, f32)>,
    /// Apex outcomes observed on the frames after this activation, gated by the `future` policy (D25, R31).
    #[serde(default)]
    pub rewards: Vec<RewardOutcome>,
}

/// One update to the reward outcomes of a live observation (§7.1).
#[derive(Clone, Debug)]
pub enum OutcomeWrite {
    /// A new occurrence, carrying the reward share of the frame the target stood in (R31).
    Record { seq: RowSeq, outcome: RewardOutcome },
    /// An earlier-frame reward share, added into what the stance already recorded for `frame` (R33).
    /// `target` of `None` pays every outcome recorded there that names a neuron.
    Share {
        seq: RowSeq,
        holder_phase: PhaseId,
        offset_t: i32,
        frame: FrameNumber,
        target: Option<NeuronId>,
        reward: f64,
    },
}

/// What a neuron's `H` observations hold for one target at one `(holder_phase, offset)` (D25).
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

/// Payload for admitting one newly activated node into its neuron's history (R20).
#[derive(Clone, Debug)]
pub struct ActivateItem {
    pub act: ActivationId,
    pub phase: PhaseId,
    pub edges: Vec<EdgeSnapshot>,
    pub absorbed: Vec<EdgeSnapshot>,
    pub inner: Vec<(RelId, f32)>,
}

/// Fixed neuron metadata (`alive` flips to `false` on `R38` decommissioning).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NeuronFacts {
    pub kind: NeuronKind,
    pub dim: Option<DimensionId>,
    pub bucket: u32,
    pub channel: Option<ChannelId>,
    pub axes: Axes,
    pub alive: bool,
}
