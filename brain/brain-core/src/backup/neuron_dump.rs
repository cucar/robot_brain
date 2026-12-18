use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::core::Offset;
use crate::dictionary::FuncDef;
use crate::storage::{Neuron, Observation};
use crate::types::*;

/// JSON-safe copy of one `Neuron` (maps converted to Vec pairs so non-string keys serialize cleanly).
#[derive(Serialize, Deserialize)]
pub(super) struct NeuronDump {
    id: NeuronId,
    h: usize,
    alive: bool,
    #[serde(default)]
    def: Option<FuncDef>,
    next_phase_id: PhaseId,
    #[serde(alias = "next_rel_id")]
    next_relation_id: RelationId,
    listeners: Vec<((NeuronId, Offset), Vec<NeuronId>)>,
    used_by: Vec<(NeuronId, u32)>,
    history: Vec<Observation>,
    #[serde(alias = "next_row_seq")]
    next_observation_id: ObservationId,
}

impl NeuronDump {
    pub(super) fn from_neuron_id(n: &Neuron) -> Self {
        NeuronDump {
            id: n.id,
            h: n.h,
            alive: n.alive,
            def: n.def.clone(),
            next_phase_id: n.next_phase_id,
            next_relation_id: n.next_relation_id,
            listeners: n.listeners.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
            used_by: n.used_by.clone(),
            history: n.history.iter().cloned().collect(),
            next_observation_id: n.next_observation_id,
        }
    }

    pub(super) fn into_neuron(self) -> Neuron {
        let mut n = Neuron::new(self.id, self.h);
        n.alive = self.alive;
        n.def = self.def;
        n.next_phase_id = self.next_phase_id;
        n.next_relation_id = self.next_relation_id;
        n.listeners = self.listeners.into_iter().collect();
        n.used_by = self.used_by;
        n.history = VecDeque::from(self.history);
        n.next_observation_id = self.next_observation_id;
        n.rebuild_indexes();
        n
    }
}
