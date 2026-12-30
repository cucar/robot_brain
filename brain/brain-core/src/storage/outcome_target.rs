/// What a recorded reward outcome names (either an apex activation or an action-dimension silence).

use crate::types::{NeuronDimensionId, NeuronId, PhaseId};

/// What a recorded outcome names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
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
