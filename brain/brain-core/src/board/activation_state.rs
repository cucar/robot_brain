use serde::{Deserialize, Serialize};

use crate::types::*;

/// One level in an active board `Edge`'s lifted stack (bottom = base activation -> top = active frontier).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ActivationState {
    pub activation_id: ActivationId,
    pub neuron_id: NeuronId,
    pub phase_id: PhaseId,
    pub lap: u32,
    pub step: u32,
}

impl ActivationState {
    /// Convert this activation stack frame into its abstract `NeuronState`.
    #[inline]
    pub fn to_neuron_state(&self) -> NeuronState {
        NeuronState {
            neuron_id: self.neuron_id,
            phase_id: self.phase_id,
            lap: self.lap,
        }
    }
}

impl StackFrame for ActivationState {
    /// Read this activation frame's `(neuron_id, phase_id, lap)` without allocating.
    #[inline]
    fn neuron_state(&self) -> NeuronState {
        self.to_neuron_state()
    }
}
