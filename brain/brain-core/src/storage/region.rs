/// Region — owns columns and fans batch work out in parallel with Rayon.

use rayon::prelude::*;

use super::column::Column;
use crate::storage::Neuron;
use crate::types::NeuronId;

pub struct Region {
    columns: Vec<Column>,
    /// Number of regions in the owning `Thalamus`, used as the stride so `id % regions`
    /// and `(id / regions) % columns` distribute neurons evenly across every column even when
    /// `regions` and `columns` share a common factor.
    region_stride: usize,
}

impl Region {
    /// Create a fresh `Region` partitioned across `columns` with the given `region_stride`.
    pub fn new(columns: usize, region_stride: usize) -> Self {
        Region {
            columns: (0..columns.max(1)).map(|_| Column::default()).collect(),
            region_stride: region_stride.max(1),
        }
    }

    /// Number of columns owned by this region.
    #[inline]
    pub fn column_count(&self) -> usize {
        self.columns.len()
    }

    /// Route `neuron_id` to its owning column index inside this region.
    #[inline]
    pub fn route_neuron(&self, neuron_id: NeuronId) -> usize {
        ((neuron_id as usize) / self.region_stride) % self.columns.len()
    }

    /// Insert a newly allocated `neuron` into its owning column.
    pub fn insert_neuron(&mut self, neuron: Neuron) {
        let column_idx = self.route_neuron(neuron.id);
        self.columns[column_idx].insert_neuron(neuron);
    }

    /// Borrow a neuron by `id` from its owning column.
    #[inline]
    pub fn get(&self, id: NeuronId) -> Option<&Neuron> {
        let column_idx = self.route_neuron(id);
        self.columns[column_idx].get(id)
    }

    /// Mutably borrow a neuron by `id` from its owning column.
    #[inline]
    pub fn get_mut(&mut self, id: NeuronId) -> Option<&mut Neuron> {
        let column_idx = self.route_neuron(id);
        self.columns[column_idx].get_mut(id)
    }

    /// Execute a mutable batch of `(index, neuron_id, task)` items across columns in parallel.
    pub fn run<T: Send, R: Send>(
        &mut self,
        tasks: Vec<(usize, NeuronId, T)>,
        op: &(impl Fn(&mut Neuron, T) -> R + Sync),
    ) -> Vec<(usize, R)> {

        // Short-circuit directly when this region owns a single column.
        if self.columns.len() == 1 { return self.columns[0].run(tasks, op); }

        // Partition tasks by owning column and execute non-empty columns in parallel.
        let mut per_column: Vec<Vec<(usize, NeuronId, T)>> =
            (0..self.columns.len()).map(|_| Vec::new()).collect();
        for task in tasks {
            let column_idx = self.route_neuron(task.1);
            per_column[column_idx].push(task);
        }
        let nested: Vec<Vec<(usize, R)>> = self
            .columns
            .par_iter_mut()
            .zip(per_column.into_par_iter())
            .map(|(col, col_tasks)| if col_tasks.is_empty() { Vec::new() } else { col.run(col_tasks, op) })
            .collect();
        nested.into_iter().flatten().collect()
    }
}
