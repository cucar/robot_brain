/// What a recorded consequence names (either an apex activation or an action-dimension silence).

use crate::types::{NeuronDimensionId, NeuronId, PhaseId};

/// What a recorded consequence names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ConsequenceTarget {
    /// An apex activation: its neuron and its phase.
    Neuron(NeuronId, PhaseId),
    /// An action dimension in which nothing ran, recorded only under `ActionPolicy::Nothing`.
    Silent(NeuronDimensionId),
}

impl ConsequenceTarget {
    /// The neuron the consequence names, where it names one.
    #[inline]
    pub fn read_neuron(&self) -> Option<NeuronId> {
        match self {
            ConsequenceTarget::Neuron(neuron, _) => Some(*neuron),
            ConsequenceTarget::Silent(_) => None,
        }
    }
}
