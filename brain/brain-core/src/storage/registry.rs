use std::ops::Index;

use crate::storage::NeuronFacts;
use crate::types::{NeuronId, NeuronKind};

/// The registry of fixed `NeuronFacts` plus live function-count metadata, indexed by `NeuronId`.
#[derive(Clone, Debug, Default)]
pub struct Registry {
    pub facts: Vec<NeuronFacts>,
    function_count: usize,
}

impl Registry {
    /// Total number of allocated neurons in the registry (living and dead).
    pub fn len(&self) -> usize {
        self.facts.len()
    }

    /// Whether no neurons have been registered yet.
    pub fn is_empty(&self) -> bool {
        self.facts.is_empty()
    }

    /// Whether `id` names an allocated neuron in this registry.
    #[inline]
    pub fn contains(&self, id: NeuronId) -> bool {
        (id as usize) < self.facts.len()
    }

    /// Borrow `NeuronFacts` for `id`, if allocated.
    pub fn get(&self, id: NeuronId) -> Option<&NeuronFacts> {
        self.facts.get(id as usize)
    }

    /// Whether `id` is allocated and alive.
    pub fn is_alive(&self, id: NeuronId) -> bool {
        self.get(id).map_or(false, |facts| facts.alive)
    }

    /// Whether `id` is a living neuron holding a non-empty `Function`.
    pub fn has_function(&self, id: NeuronId) -> bool {
        self.get(id).map_or(false, |facts| facts.alive && facts.has_function)
    }

    /// Append a new neuron's `facts` and return its allocated `NeuronId`.
    pub fn push(&mut self, facts: NeuronFacts) -> NeuronId {

        // Update the cached living-function count and append `facts` at the next `NeuronId`.
        if facts.alive && facts.has_function {
            self.function_count += 1;
        }
        let id = self.facts.len() as NeuronId;
        self.facts.push(facts);
        id
    }

    /// Update whether living neuron `id` holds a non-empty `Function`, keeping `function_count` exact.
    pub fn set_has_function(&mut self, id: NeuronId, has_function: bool) {

        // Ignore missing, dead, or unchanged entries; otherwise flip the flag and adjust `function_count`.
        let Some(facts) = self.facts.get_mut(id as usize) else { return; };
        if !facts.alive || facts.has_function == has_function { return; }
        facts.has_function = has_function;
        if has_function {
            self.function_count += 1;
        }
        else {
            self.function_count = self.function_count.saturating_sub(1);
        }
    }

    /// Mark `id` dead and clear its `has_function` flag, keeping `function_count` exact.
    pub fn mark_dead(&mut self, id: NeuronId) {

        // Decrement `function_count` if `id` was alive with a function, then clear both flags.
        let Some(facts) = self.facts.get_mut(id as usize) else { return; };
        if facts.alive && facts.has_function {
            self.function_count = self.function_count.saturating_sub(1);
        }
        facts.alive = false;
        facts.has_function = false;
    }

    /// Replace `facts` wholesale (used during backup restore) and recompute `function_count`.
    pub fn replace_facts(&mut self, facts: Vec<NeuronFacts>) {
        self.function_count = facts.iter().filter(|f| f.alive && f.has_function).count();
        self.facts = facts;
    }

    /// O(1) count of living interneurons currently holding a `Function`.
    #[inline]
    pub fn count_functions(&self) -> usize {
        self.function_count
    }

    /// Living interneuron IDs holding a `Function` in ascending `NeuronId` order.
    pub fn living_interneurons(&self) -> Vec<NeuronId> {
        self.iter()
            .filter(|(_, facts)| facts.alive && facts.kind == NeuronKind::Inter && facts.has_function)
            .map(|(id, _)| id)
            .collect()
    }

    /// Iterate `(NeuronId, &NeuronFacts)` across all registered neurons.
    pub fn iter(&self) -> impl Iterator<Item = (NeuronId, &NeuronFacts)> + '_ {
        self.facts.iter().enumerate().map(|(i, f)| (i as NeuronId, f))
    }
}

impl Index<NeuronId> for Registry {
    type Output = NeuronFacts;

    /// Index `NeuronFacts` by `NeuronId`.
    fn index(&self, id: NeuronId) -> &NeuronFacts {
        self.get(id).expect("no such neuron")
    }
}
