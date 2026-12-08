use std::ops::Index;

use serde::{Deserialize, Serialize};

use crate::storage::NeuronFacts;
use crate::types::NeuronId;

/// The registry of fixed `NeuronFacts`, indexed by `NeuronId`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Registry {
    pub facts: Vec<NeuronFacts>,
}

impl Registry {
    pub fn len(&self) -> usize {
        self.facts.len()
    }
    pub fn is_empty(&self) -> bool {
        self.facts.is_empty()
    }
    pub fn get(&self, id: NeuronId) -> Option<&NeuronFacts> {
        self.facts.get(id as usize)
    }
    pub fn is_alive(&self, id: NeuronId) -> bool {
        self.get(id).map_or(false, |f| f.alive)
    }
    pub fn mark_dead(&mut self, id: NeuronId) {
        if let Some(f) = self.facts.get_mut(id as usize) {
            f.alive = false;
        }
    }
    pub fn iter(&self) -> impl Iterator<Item = (NeuronId, &NeuronFacts)> + '_ {
        self.facts.iter().enumerate().map(|(i, f)| (i as NeuronId, f))
    }
}

impl Index<NeuronId> for Registry {
    type Output = NeuronFacts;
    fn index(&self, id: NeuronId) -> &NeuronFacts {
        self.get(id).expect("no such neuron")
    }
}
