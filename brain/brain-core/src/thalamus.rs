/// Thalamus — relay between `Brain` and its partitioned `Neuron`s (`Region[R] -> Column[C] -> Neuron`).
///
/// Owns:
/// - `Region[R]` tree (all `Neuron`s, each interneuron owning its `FuncDef`s, `listeners`, `used_by`,
///   `history`, `hist_index`, `inner_index`, and `connections`)
/// - `Registry`: fixed `NeuronFacts` (`kind`, `dim`, `bucket`, `channel`, `axes`, `alive`)
/// - `Board`: ephemeral active activations and first-class `Edge`s spanning `S` frames.

use std::ops::Index;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::board::Board;
use crate::dictionary::FuncDef;
use crate::neuron::{ActivateItem, Conn, ConnectionWrite, Neuron};
use crate::region::Region;
use crate::types::*;

/// Fixed neuron metadata (`alive` flips to `false` on `R38` decommissioning).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NeuronFacts {
    pub kind: Kind,
    pub dim: Option<DimensionId>,
    pub bucket: u32,
    pub channel: Option<ChannelId>,
    pub axes: Axes,
    pub alive: bool,
}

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

pub struct Thalamus {
    regions: Vec<Region>,
    pub registry: Registry,
    pub board: Board,
}

impl Thalamus {
    pub fn new(regions: usize, columns: usize) -> Self {
        Thalamus {
            regions: (0..regions.max(1)).map(|_| Region::new(columns)).collect(),
            registry: Registry::default(),
            board: Board::new(),
        }
    }

    #[inline]
    pub fn route_neuron(&self, neuron_id: NeuronId) -> usize {
        (neuron_id as usize) % self.regions.len()
    }

    /// Allocate a brand-new neuron immediately in its owning column and register its facts.
    pub fn allot_neuron(&mut self, facts: NeuronFacts, h: usize) -> NeuronId {
        let id = self.registry.facts.len() as NeuronId;
        self.registry.facts.push(facts);
        let r = self.route_neuron(id);
        self.regions[r].insert_neuron(Neuron::new(id, h));
        id
    }

    /// Direct read access to a neuron through Thalamus.
    #[inline]
    pub fn neuron(&self, id: NeuronId) -> Option<&Neuron> {
        let r = self.route_neuron(id);
        self.regions[r].get(id)
    }

    /// Direct mutable access to a neuron through Thalamus.
    #[inline]
    pub fn neuron_mut(&mut self, id: NeuronId) -> Option<&mut Neuron> {
        let r = self.route_neuron(id);
        self.regions[r].get_mut(id)
    }

    /// Register all `listeners` and `used_by` entries for interneuron `inter_id`'s current `defs`.
    pub fn register_interneuron_indexes(&mut self, inter_id: NeuronId) {
        let (listener_edges, used_refs) = {
            let Some(n) = self.neuron(inter_id) else {
                return;
            };
            let mut l_edges: Vec<(NeuronId, NeuronId, Offset)> = Vec::new();
            let mut u_map = rustc_hash::FxHashMap::<NeuronId, u32>::default();
            for def in &n.defs {
                for r in &def.rels {
                    let a = r.top_a().neuron;
                    let b = r.top_b().neuron;
                    l_edges.push((a, b, r.offset.clone()));
                    l_edges.push((b, a, r.offset.negated()));
                }
                for (ref_n, depth) in def.referenced_neurons() {
                    u_map
                        .entry(ref_n)
                        .and_modify(|d| {
                            if depth < *d {
                                *d = depth;
                            }
                        })
                        .or_insert(depth);
                }
            }
            (l_edges, u_map.into_iter().collect::<Vec<_>>())
        };
        for (src, dst, off) in listener_edges {
            if let Some(n) = self.neuron_mut(src) {
                n.add_listener(dst, off, inter_id);
            }
        }
        for (ref_n, depth) in used_refs {
            if let Some(n) = self.neuron_mut(ref_n) {
                n.add_used_by(inter_id, depth);
            }
        }
    }

    /// Remove all `listeners` and `used_by` entries pointing to `inter_id` across all living neurons.
    /// Typically followed by `register_interneuron_indexes(inter_id)` when `inter_id.defs` mutated.
    pub fn unregister_interneuron_indexes(&mut self, inter_id: NeuronId) {
        self.dispatch_living(|n| {
            n.remove_listener_inter(inter_id);
            n.remove_used_by(inter_id);
        });
    }

    /// Synchronize `listeners` and `used_by` after mutating `inter_id.defs`.
    pub fn sync_interneuron_indexes(&mut self, inter_id: NeuronId, old_refs: &[NeuronId]) {
        for &old_n in old_refs {
            if let Some(n) = self.neuron_mut(old_n) {
                n.remove_listener_inter(inter_id);
                n.remove_used_by(inter_id);
            }
        }
        self.register_interneuron_indexes(inter_id);
    }

    /// List all living interneurons (in ascending `NeuronId` order) that hold at least 1 `FuncDef`.
    pub fn living_interneurons(&self) -> Vec<NeuronId> {
        self.registry
            .iter()
            .filter(|(id, f)| {
                f.alive && f.kind == Kind::Inter && self.neuron(*id).map_or(false, |n| !n.defs.is_empty())
            })
            .map(|(id, _)| id)
            .collect()
    }

    /// Count total `FuncDef`s across all living interneurons.
    pub fn count_functions(&self) -> usize {
        self.registry
            .iter()
            .filter(|(_, f)| f.alive && f.kind == Kind::Inter)
            .map(|(id, _)| self.neuron(id).map_or(0, |n| n.defs.len()))
            .sum()
    }

    /// Clone a neuron's `FuncDef`s for read-only inspection.
    pub fn defs_of(&self, id: NeuronId) -> &[FuncDef] {
        self.neuron(id).map_or(&[], |n| n.defs.as_slice())
    }

    // ── Parallel Rayon batch dispatch ───────────────────────────────────────

    pub fn dispatch<T: Send, R: Send>(
        &mut self,
        tasks: Vec<(NeuronId, T)>,
        op: impl Fn(&mut Neuron, T) -> R + Sync,
    ) -> Vec<R> {
        let count = tasks.len();
        if count == 0 {
            return Vec::new();
        }
        let mut per_region: Vec<Vec<(usize, NeuronId, T)>> =
            (0..self.regions.len()).map(|_| Vec::new()).collect();
        for (at, (id, task)) in tasks.into_iter().enumerate() {
            let r = self.route_neuron(id);
            per_region[r].push((at, id, task));
        }
        let nested: Vec<Vec<(usize, R)>> = self
            .regions
            .par_iter_mut()
            .zip(per_region.into_par_iter())
            .map(|(region, tasks)| if tasks.is_empty() { Vec::new() } else { region.run(tasks, &op) })
            .collect();
        let mut slots: Vec<Option<R>> = (0..count).map(|_| None).collect();
        for (at, r) in nested.into_iter().flatten() {
            slots[at] = Some(r);
        }
        slots.into_iter().map(|r| r.expect("every task returns")).collect()
    }

    pub fn dispatch_living<R: Send>(&mut self, op: impl Fn(&mut Neuron) -> R + Sync) -> Vec<R> {
        let nested: Vec<Vec<R>> = self.regions.par_iter_mut().map(|r| r.run_living(&op)).collect();
        nested.into_iter().flatten().collect()
    }

    // ── Batch operations ────────────────────────────────────────────────────

    pub fn activate_batch(
        &mut self,
        tasks: Vec<(NeuronId, Vec<ActivateItem>)>,
        learning: bool,
    ) -> Vec<Vec<(ActId, RowSeq)>> {
        self.dispatch(tasks, |n, items| n.activate_batch(items, learning))
    }

    pub fn connect_neurons(&mut self, tasks: Vec<(NeuronId, Vec<ConnectionWrite>)>) {
        self.dispatch(tasks, |n, writes| n.write_connections(&writes));
    }

    pub fn read_connections(
        &mut self,
        reads: Vec<(NeuronId, PhaseId)>,
    ) -> Vec<Vec<(NeuronId, PhaseId, Offset, f64, f64)>> {
        self.dispatch(reads, |n, phase| n.read_connections(phase))
    }

    pub fn inspect_neurons(
        &mut self,
        ids: Vec<NeuronId>,
    ) -> Vec<(usize, Vec<((PhaseId, NeuronId, PhaseId, Offset), Conn)>)> {
        self.dispatch(ids.into_iter().map(|id| (id, ())).collect(), |n, _| n.inspect())
    }

    pub fn count_connections(&mut self) -> usize {
        self.dispatch_living(|n| n.connections.len()).into_iter().sum()
    }

    pub fn export_all_neurons(&self) -> Vec<Neuron> {
        (0..self.registry.len() as NeuronId)
            .filter_map(|id| self.neuron(id).cloned())
            .collect()
    }

    pub fn import_all_neurons(&mut self, facts: Vec<NeuronFacts>, neurons: Vec<Neuron>) {
        self.registry.facts = facts;
        for n in neurons {
            let r = self.route_neuron(n.id);
            self.regions[r].insert_neuron(n);
        }
    }
}
