/// Plain data carried by the board.

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use crate::core::{Offset, Position};
use crate::types::*;

/// One standing inference held on an open activation (R45).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Inference {
    pub target_neuron: NeuronId,
    pub target_phase: PhaseId,
    pub offset: Offset,
    pub strength: f64,
    pub estimate: f64,
    pub struck: bool,
}

/// Slot metadata saved on a child activation when covered by a Call,
/// so newly arriving temporal edges in later frames can build the child's full lifted stack.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct CoveredSlot {
    pub phase_id: PhaseId,
    pub lap: u32,
    pub step: u32,
    pub proportion: Option<f32>,
}

/// Per-frame record retained on the board for retention pruning and reward attribution.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FrameRec {
    pub no: FrameNumber,
    pub acts: Vec<ActId>,
    pub base_acts: Vec<ActId>,
    pub rewards: Vec<Reward>,
    pub actions_ran: Vec<(ChannelId, ActId)>,
}

/// Spatial bucket for O(1) radius-1 base neighbor lookup per `(FrameNumber, Axes)`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct AxesBucket {
    /// If `axes.space().is_empty()`, all acts sit under `Position::zero()`;
    /// otherwise keyed by `pos.spatial_only()`.
    pub(crate) by_spatial: FxHashMap<Position, Vec<ActId>>,
}
