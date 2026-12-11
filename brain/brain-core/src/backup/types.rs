/// JSON-safe DTOs (maps converted to Vec pairs so non-string keys serialize cleanly).

use serde::{Deserialize, Serialize};

use super::neuron_dump::NeuronDump;
use crate::board::{Activation, Edge, FrameRec};
use crate::core::{Policy, Position};
use crate::storage::NeuronFacts;
use crate::types::*;

#[derive(Serialize, Deserialize)]
pub(super) struct BrainDump {
    pub(super) h: usize,
    pub(super) policy: Policy,
    pub(super) same_channel_tiebreak: bool,
    pub(super) frame_no: FrameNumber,
    pub(super) alive: usize,
    pub(super) base_count: u32,
    /// Temporal board window `T`; a backup written before the window was declared loads with the default.
    #[serde(default)]
    pub(super) t: i32,
    pub(super) act_dims: Vec<ActivationDim>,
    pub(super) dims: Vec<NeuronDim>,
    pub(super) channels: Vec<Channel>,
    pub(super) facts: Vec<NeuronFacts>,
    pub(super) neurons: Vec<NeuronDump>,
    pub(super) ledger: Vec<NeuronId>,
}

#[derive(Serialize, Deserialize)]
pub(super) struct ContextDump {
    pub(super) next_act_id: ActivationId,
    pub(super) next_edge_id: EdgeId,
    pub(super) activations: Vec<Activation>,
    pub(super) frames: Vec<FrameRec>,
    pub(super) edges: Vec<Edge>,
    pub(super) pending_weak: Vec<(NeuronId, Position)>,
    /// Cumulative origin of the sliding board window the saved positions stand against.
    #[serde(default)]
    pub(super) origin: Position,
}
