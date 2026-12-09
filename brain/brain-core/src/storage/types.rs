/// Plain data held by, or handed to, a neuron.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::core::{Axes, EdgeSnapshot, Offset};
use crate::types::*;

/// One row of a neuron's `H`-bounded history ring (D18): strictly 1 row per activation/Call.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HistoryRow {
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
}

/// One connection update handed to a neuron during `connect` (§7.1, R31, R33, R37).
#[derive(Clone, Debug)]
pub struct ConnectionWrite {
    pub holder_phase: PhaseId,
    pub target_neuron: NeuronId,
    pub target_phase: PhaseId,
    pub offset: Offset,
    pub share: f64,
    pub exposure: bool,
    /// For R37 exploration walk when estimate turns negative: base actions per action dim in declared order.
    pub walk: Arc<Vec<Vec<NeuronId>>>,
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
