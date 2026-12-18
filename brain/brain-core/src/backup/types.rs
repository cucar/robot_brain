/// JSON-safe DTOs (maps converted to Vec pairs so non-string keys serialize cleanly).

use serde::{Deserialize, Serialize};

use super::neuron_dump::NeuronDump;
use crate::board::{Activation, Edge, Frame};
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
    pub(super) activation_dimensions: Vec<ActivationDimension>,
    pub(super) neuron_dimensions: Vec<NeuronDimension>,
    pub(super) channels: Vec<Channel>,
    pub(super) facts: Vec<NeuronFacts>,
    pub(super) neurons: Vec<NeuronDump>,
    pub(super) ledger: Vec<NeuronId>,
}

#[derive(Serialize, Deserialize)]
pub(super) struct ContextDump {
    pub(super) next_activation_id: ActivationId,
    pub(super) next_edge_id: EdgeId,
    pub(super) activations: Vec<Activation>,
    pub(super) frames: Vec<Frame>,
    pub(super) edges: Vec<Edge>,
    pub(super) pending_weak: Vec<(NeuronId, Position)>,
    /// Cumulative origin of the sliding board window the saved positions stand against.
    #[serde(default)]
    pub(super) origin: Position,
}
