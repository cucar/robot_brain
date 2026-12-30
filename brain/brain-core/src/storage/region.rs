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
    pub fn new(columns: usize, region_stride: usize) -> Self {
        Region {
            columns: (0..columns.max(1)).map(|_| Column::default()).collect(),
            region_stride: region_stride.max(1),
        }
    }

    #[inline]
    pub fn column_count(&self) -> usize {
        self.columns.len()
    }

    #[inline]
    pub fn route_neuron(&self, neuron_id: NeuronId) -> usize {
        ((neuron_id as usize) / self.region_stride) % self.columns.len()
    }

    pub fn insert_neuron(&mut self, neuron: Neuron) {
        let c = self.route_neuron(neuron.id);
        self.columns[c].insert_neuron(neuron);
    }

    #[inline]
    pub fn get(&self, id: NeuronId) -> Option<&Neuron> {
        let c = self.route_neuron(id);
        self.columns[c].get(id)
    }

    #[inline]
    pub fn get_mut(&mut self, id: NeuronId) -> Option<&mut Neuron> {
        let c = self.route_neuron(id);
        self.columns[c].get_mut(id)
    }

    pub fn run<T: Send, R: Send>(
        &mut self,
        tasks: Vec<(usize, NeuronId, T)>,
        op: &(impl Fn(&mut Neuron, T) -> R + Sync),
    ) -> Vec<(usize, R)> {
        if self.columns.len() == 1 {
            return self.columns[0].run(tasks, op);
        }
        let mut per_column: Vec<Vec<(usize, NeuronId, T)>> =
            (0..self.columns.len()).map(|_| Vec::new()).collect();
        for task in tasks {
            let c = self.route_neuron(task.1);
            per_column[c].push(task);
        }
        let nested: Vec<Vec<(usize, R)>> = self
            .columns
            .par_iter_mut()
            .zip(per_column.into_par_iter())
            .map(|(col, tasks)| if tasks.is_empty() { Vec::new() } else { col.run(tasks, op) })
            .collect();
        nested.into_iter().flatten().collect()
    }

    /// Execute a read-only batch of `(slot, neuron_id, task)` items across columns in parallel.
    pub fn run_read<T: Send, R: Send>(
        &self,
        tasks: Vec<(usize, NeuronId, T)>,
        op: &(impl Fn(&Neuron, T) -> R + Sync),
    ) -> Vec<(usize, R)> {

        // Short-circuit directly when this region owns a single column.
        if self.columns.len() == 1 { return self.columns[0].run_read(tasks, op); }

        // Partition tasks by owning column and run non-empty columns in parallel.
        let mut per_column: Vec<Vec<(usize, NeuronId, T)>> =
            (0..self.columns.len()).map(|_| Vec::new()).collect();
        for task in tasks {
            let column_idx = self.route_neuron(task.1);
            per_column[column_idx].push(task);
        }
        let nested: Vec<Vec<(usize, R)>> = self
            .columns
            .par_iter()
            .zip(per_column.into_par_iter())
            .map(|(col, col_tasks)| if col_tasks.is_empty() { Vec::new() } else { col.run_read(col_tasks, op) })
            .collect();
        nested.into_iter().flatten().collect()
    }

    /// Sum maintained reward outcome counts across all columns in this region sequentially.
    pub fn count_outcomes(&self) -> usize {
        self.columns.iter().map(Column::count_outcomes).sum()
    }

    pub fn run_living<R: Send>(&mut self, op: &(impl Fn(&mut Neuron) -> R + Sync)) -> Vec<R> {
        if self.columns.len() == 1 {
            return self.columns[0].run_living(op);
        }
        let nested: Vec<Vec<R>> = self.columns.par_iter_mut().map(|col| col.run_living(op)).collect();
        nested.into_iter().flatten().collect()
    }
}
