use serde::{Deserialize, Serialize};

use crate::core::SnapFrame;
use crate::types::*;

/// One frame in an active board `Edge`'s lifted stack (bottom = base activation -> top = active frontier).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct EdgeStackFrame {
    pub act: ActId,
    pub neuron: NeuronId,
    pub phase_id: PhaseId,
    pub lap: u32,
    pub step: u32,
    pub proportion: Option<f32>,
}

impl EdgeStackFrame {
    #[inline]
    pub fn to_snap(&self) -> SnapFrame {
        SnapFrame {
            neuron: self.neuron,
            phase_id: self.phase_id,
            lap: self.lap,
            step: self.step,
            proportion: self.proportion,
        }
    }
}
