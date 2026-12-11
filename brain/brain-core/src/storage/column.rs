/// Column — owns a partition of the neurons and runs per-neuron batch work on them.
///
/// Columns never share mutable state, so a `Region` fans out over its columns in parallel with Rayon.

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::storage::Neuron;
use crate::types::NeuronId;

#[derive(Default)]
pub struct Column {
    neurons: FxHashMap<NeuronId, Neuron>,
}

impl Column {
    pub fn insert_neuron(&mut self, neuron: Neuron) {
        self.neurons.insert(neuron.id, neuron);
    }

    #[inline]
    pub fn get(&self, id: NeuronId) -> Option<&Neuron> {
        self.neurons.get(&id)
    }

    #[inline]
    pub fn get_mut(&mut self, id: NeuronId) -> Option<&mut Neuron> {
        self.neurons.get_mut(&id)
    }

    pub fn run<T, R>(
        &mut self,
        tasks: Vec<(usize, NeuronId, T)>,
        op: &(impl Fn(&mut Neuron, T) -> R + Sync),
    ) -> Vec<(usize, R)> {
        tasks
            .into_iter()
            .map(|(at, id, task)| {
                let neuron = self
                    .neurons
                    .get_mut(&id)
                    .unwrap_or_else(|| panic!("Column.run: neuron {} not found", id));
                (at, op(neuron, task))
            })
            .collect()
    }

    /// Run `op` on every living neuron, side by side; the results come in the neurons' order.
    pub fn run_living<R: Send>(&mut self, op: &(impl Fn(&mut Neuron) -> R + Sync)) -> Vec<R> {
        self.neurons.par_iter_mut().filter(|(_, n)| n.alive).map(|(_, n)| op(n)).collect()
    }
}
