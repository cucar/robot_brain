/// Column — owns a partition of the neurons and runs per-neuron batch work on them.
///
/// Columns never share mutable state, so a `Region` fans out over its columns in parallel with Rayon.

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::storage::Neuron;
use crate::types::NeuronId;

/// Minimum neuron count in a column before `run_living` fans out across Rayon worker threads.
const PARALLEL_LIVING_THRESHOLD: usize = 64;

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

    /// Execute a batch of `(slot, neuron_id, task)` items sequentially on neurons in this column.
    pub fn run<T, R>(
        &mut self,
        tasks: Vec<(usize, NeuronId, T)>,
        op: &(impl Fn(&mut Neuron, T) -> R + Sync),
    ) -> Vec<(usize, R)> {

        // Apply `op` to each targeted neuron and preserve the caller's slot index.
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

    /// Execute a read-only batch of `(slot, neuron_id, task)` items sequentially on neurons in this column.
    pub fn run_read<T, R>(
        &self,
        tasks: Vec<(usize, NeuronId, T)>,
        op: &(impl Fn(&Neuron, T) -> R + Sync),
    ) -> Vec<(usize, R)> {

        // Apply read-only `op` to each targeted neuron and preserve the caller's slot index.
        tasks
            .into_iter()
            .map(|(at, id, task)| {
                let neuron = self
                    .neurons
                    .get(&id)
                    .unwrap_or_else(|| panic!("Column.run_read: neuron {} not found", id));
                (at, op(neuron, task))
            })
            .collect()
    }

    /// Sum maintained reward outcome counts across all living neurons in this column sequentially.
    pub fn count_outcomes(&self) -> usize {
        self.neurons
            .values()
            .filter(|neuron| neuron.alive)
            .map(Neuron::count_outcomes)
            .sum()
    }

    /// Execute `op` on every living neuron in this column, fanning out with Rayon when large.
    pub fn run_living<R: Send>(&mut self, op: &(impl Fn(&mut Neuron) -> R + Sync)) -> Vec<R> {

        // Keep small columns sequential so thread dispatch overhead never outweighs the work.
        if self.neurons.len() < PARALLEL_LIVING_THRESHOLD {
            return self.neurons.values_mut().filter(|neuron| neuron.alive).map(op).collect();
        }

        // Fan out over living neurons in parallel across Rayon workers.
        self.neurons
            .par_iter_mut()
            .filter(|(_, neuron)| neuron.alive)
            .map(|(_, neuron)| op(neuron))
            .collect()
    }
}
