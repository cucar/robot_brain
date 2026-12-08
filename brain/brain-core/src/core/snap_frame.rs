use serde::{Deserialize, Serialize};

use crate::types::{NeuronId, PhaseId, RelStackFrame};

/// Untyped concrete observation frame stored in `HistoryRow` snapshots (D18, D34).
/// Copies `neuron` out of the board `EdgeStackFrame` so history outlives the board.
/// `stretch` is NEVER stored here.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SnapFrame {
    pub neuron: NeuronId,
    pub phase_id: PhaseId,
    pub lap: u32,
    pub step: u32,
    pub proportion: Option<f32>,
}

impl SnapFrame {
    #[inline]
    pub fn to_rel_frame(&self) -> RelStackFrame {
        RelStackFrame { neuron: self.neuron, phase_id: self.phase_id, lap: self.lap }
    }
}
