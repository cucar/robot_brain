use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::core::Offset;
use crate::dictionary::Function;
use crate::storage::{Neuron, Observation};
use crate::types::*;

/// JSON-safe copy of one `Neuron` (maps converted to Vec pairs so non-string keys serialize cleanly).
#[derive(Serialize, Deserialize)]
pub(super) struct NeuronDump {
    id: NeuronId,
    h: usize,
    alive: bool,
    #[serde(default)]
    def: Option<Function>,
    next_phase_id: PhaseId,
    #[serde(alias = "next_rel_id")]
    next_relation_id: RelationId,
    #[serde(alias = "listeners")]
    function_index: Vec<((NeuronId, Offset), Vec<NeuronId>)>,
    used_by: Vec<(NeuronId, u32)>,
    history: Vec<Observation>,
    #[serde(alias = "next_row_seq")]
    next_observation_id: ObservationId,
}

impl NeuronDump {
    /// Snapshot a live `Neuron` into a JSON-serializable `NeuronDump`.
    pub(super) fn from_neuron_id(neuron: &Neuron) -> Self {

        // Copy durable neuron fields and flatten `function_index` into key-value pairs for JSON serialization.
        NeuronDump {
            id: neuron.id,
            h: neuron.h,
            alive: neuron.alive,
            def: neuron.function.clone(),
            next_phase_id: neuron.next_phase_id,
            next_relation_id: neuron.next_relation_id,
            function_index: neuron.function_index.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
            used_by: neuron.used_by.clone(),
            history: neuron.history.iter().cloned().collect(),
            next_observation_id: neuron.next_observation_id,
        }
    }

    /// Reconstruct a `Neuron` from this `NeuronDump` (indexes rebuilt separately on load).
    pub(super) fn into_neuron(self) -> Neuron {

        // Restore durable fields and rebuild the `function_index` map from serialized pairs.
        let mut neuron = Neuron::new(self.id, self.h);
        neuron.alive = self.alive;
        neuron.function = self.def;
        neuron.next_phase_id = self.next_phase_id;
        neuron.next_relation_id = self.next_relation_id;
        neuron.function_index = self.function_index.into_iter().collect();
        neuron.used_by = self.used_by;
        neuron.history = VecDeque::from(self.history);
        neuron.next_observation_id = self.next_observation_id;
        neuron
    }
}
