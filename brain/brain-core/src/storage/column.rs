/// Column — owns a partition of the neurons and runs per-neuron batch work on them.
///
/// Columns never share mutable state, so a `Region` fans out over its columns in parallel with Rayon.

use rustc_hash::FxHashMap;

use crate::storage::Neuron;
use crate::types::NeuronId;

#[derive(Default)]
pub struct Column {
    neurons: FxHashMap<NeuronId, Neuron>,
}

impl Column {
    /// Insert a newly allocated `neuron` into this column.
    pub fn insert_neuron(&mut self, neuron: Neuron) {
        self.neurons.insert(neuron.id, neuron);
    }

    /// Borrow a neuron by `id` if it belongs to this column.
    #[inline]
    pub fn get(&self, id: NeuronId) -> Option<&Neuron> {
        self.neurons.get(&id)
    }

    /// Mutably borrow a neuron by `id` if it belongs to this column.
    #[inline]
    pub fn get_mut(&mut self, id: NeuronId) -> Option<&mut Neuron> {
        self.neurons.get_mut(&id)
    }

    /// Execute a batch of `(index, neuron_id, task)` items sequentially on neurons in this column.
    pub fn run<T, R>(
        &mut self,
        tasks: Vec<(usize, NeuronId, T)>,
        op: &(impl Fn(&mut Neuron, T) -> R + Sync),
    ) -> Vec<(usize, R)> {

        // Apply `op` to each targeted neuron and preserve the caller's original index.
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
}
