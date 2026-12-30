/// Thalamus — relay between `Brain` and its partitioned `Neuron`s (`Region[R] -> Column[C] -> Neuron`).
///
/// Owns:
/// - `Region[R]` tree (all `Neuron`s, each interneuron owning its `Function`s, `function_index`, `used_by`,
///   `history` of observations (neighborhoods and rewards), `edge_index`, and `relation_index`)
/// - `Registry`: fixed `NeuronFacts` (`kind`, `neuron_dimension`, `bucket`, `channel`, `alive`).

use std::sync::Arc;

use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use super::region::Region;
use crate::core::Offset;
use crate::dictionary::{Function, Relation};
use crate::storage::{
    Neuron, NeuronFacts, OutcomeTally, OutcomeWrite, RecognitionOp, Registry,
};
use crate::types::*;

pub struct Thalamus {
    regions: Vec<Region>,
    pub registry: Registry,
    base_neuron_count: NeuronId,
}

impl Thalamus {
    /// Create a fresh `Thalamus` partitioned across `regions` × `columns` with an empty registry.
    pub fn new(regions: usize, columns: usize) -> Self {

        // Clamp region count to at least 1 so routing modulo never divides by zero.
        let region_count = regions.max(1);
        Thalamus {
            regions: (0..region_count).map(|_| Region::new(columns, region_count)).collect(),
            registry: Registry::default(),
            base_neuron_count: 0,
        }
    }

    #[inline]
    pub fn route_neuron(&self, neuron_id: NeuronId) -> usize {
        (neuron_id as usize) % self.regions.len()
    }

    /// Allocate a brand-new neuron immediately in its owning column and register its facts.
    pub fn allocate_neuron(&mut self, facts: NeuronFacts, h: usize) -> NeuronId {

        // Track the fixed base-neuron range (`0..base_neuron_count`) as base channels are declared.
        let id = self.registry.facts.len() as NeuronId;
        if facts.kind != NeuronKind::Inter {
            self.base_neuron_count = self.base_neuron_count.max(id + 1);
        }
        self.registry.facts.push(facts);

        // Insert the fresh neuron into its routed region and column.
        let r = self.route_neuron(id);
        let mut neuron = Neuron::new(id, h);
        neuron.set_base_neuron_count(self.base_neuron_count);
        self.regions[r].insert_neuron(neuron);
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

    /// Collect bidirectional `(src, dst, offset)` entries for `def`'s relations to register in `function_index`.
    fn collect_function_index_edges(def: &Function) -> Vec<(NeuronId, NeuronId, Offset)> {

        // Emit both forward and reversed relation endpoints for each relation in `def`.
        let mut edges = Vec::with_capacity(def.relations.len() * 2);
        for relation in &def.relations {
            let a = relation.top_a().neuron_id;
            let b = relation.top_b().neuron_id;
            edges.push((a, b, relation.offset.clone()));
            edges.push((b, a, relation.offset.negated()));
        }
        edges
    }

    /// Collect the minimum stack depth for each neuron referenced anywhere in `def`.
    fn collect_used_by_refs(def: &Function) -> Vec<(NeuronId, u32)> {

        // Deduplicate referenced neurons, keeping each neuron's shallowest stack depth.
        let mut map = rustc_hash::FxHashMap::<NeuronId, u32>::default();
        for (neuron_id, depth) in def.referenced_neurons() {
            map.entry(neuron_id)
                .and_modify(|existing| *existing = (*existing).min(depth))
                .or_insert(depth);
        }
        map.into_iter().collect()
    }

    /// Register `interneuron_id` in each endpoint neuron's `function_index`.
    fn apply_function_index_edges(&mut self, interneuron_id: NeuronId, edges: Vec<(NeuronId, NeuronId, Offset)>) {

        // Add each `(dst, offset) -> interneuron_id` entry onto its `src` neuron.
        for (src, dst, offset) in edges {
            if let Some(neuron) = self.neuron_mut(src) {
                neuron.add_function_index(dst, offset, interneuron_id);
            }
        }
    }

    /// Register `interneuron_id` in each referenced neuron's `used_by` list.
    fn apply_used_by_refs(&mut self, interneuron_id: NeuronId, used_refs: Vec<(NeuronId, u32)>) {

        // Record `(interneuron_id, depth)` on every neuron referenced by `interneuron_id`'s definition.
        for (neuron_id, depth) in used_refs {
            if let Some(neuron) = self.neuron_mut(neuron_id) {
                neuron.add_used_by(interneuron_id, depth);
            }
        }
    }

    /// Register all `function_index` and `used_by` entries for interneuron `interneuron_id`'s current `def`.
    pub fn register_interneuron_indexes(&mut self, interneuron_id: NeuronId) {

        // Snapshot relation endpoints and referenced neurons before mutating target neurons.
        let Some(def) = self.neuron(interneuron_id).and_then(|n| n.function.as_ref()) else {
            return;
        };
        let function_edges = Self::collect_function_index_edges(def);
        let used_refs = Self::collect_used_by_refs(def);

        // Apply both reverse index updates across participating neurons.
        self.apply_function_index_edges(interneuron_id, function_edges);
        self.apply_used_by_refs(interneuron_id, used_refs);
    }

    /// Remove all `function_index` and `used_by` entries pointing to `interneuron_id` across all living neurons.
    /// Typically followed by `register_interneuron_indexes(interneuron_id)` when `interneuron_id.function` mutated.
    pub fn unregister_interneuron_indexes(&mut self, interneuron_id: NeuronId) {
        self.dispatch_living(|n| {
            n.remove_function_index(interneuron_id);
            n.remove_used_by(interneuron_id);
        });
    }

    /// Synchronize `function_index` and `used_by` after mutating `interneuron_id.function`.
    pub fn sync_interneuron_indexes(&mut self, interneuron_id: NeuronId, old_refs: &[NeuronId]) {

        // Strip stale entries from previously referenced neurons, then register current ones.
        for &old_neuron_id in old_refs {
            if let Some(neuron) = self.neuron_mut(old_neuron_id) {
                neuron.remove_function_index(interneuron_id);
                neuron.remove_used_by(interneuron_id);
            }
        }
        self.register_interneuron_indexes(interneuron_id);
    }

    /// List all living interneurons (in ascending `NeuronId` order) that hold a `Function`.
    pub fn living_interneurons(&self) -> Vec<NeuronId> {

        // Filter the registry for living interneurons whose `Neuron.function` is present.
        self.registry
            .iter()
            .filter(|(id, f)| {
                f.alive && f.kind == NeuronKind::Inter && self.neuron(*id).map_or(false, |n| n.function.is_some())
            })
            .map(|(id, _)| id)
            .collect()
    }

    /// Count the `Function`s across all living interneurons.
    pub fn count_functions(&self) -> usize {
        self.registry
            .iter()
            .filter(|(_, f)| f.alive && f.kind == NeuronKind::Inter)
            .filter(|(id, _)| self.neuron(*id).map_or(false, |n| n.function.is_some()))
            .count()
    }

    /// Borrow an interneuron's `Function` for read-only inspection.
    pub fn def_of(&self, id: NeuronId) -> Option<&Function> {
        self.neuron(id).and_then(|n| n.function.as_ref())
    }

    /// Fetch shared `Arc<Function>` handles for all living interneurons in `interneuron_ids` in one batch.
    pub fn get_functions(&self, interneuron_ids: &[NeuronId]) -> FxHashMap<NeuronId, Arc<Function>> {

        // Wrap each living interneuron's non-empty `Function` once per requested ID.
        let mut out = FxHashMap::default();
        for &interneuron_id in interneuron_ids {
            let Some(function) = self
                .registry
                .is_alive(interneuron_id)
                .then(|| self.neuron(interneuron_id).and_then(|neuron| neuron.function.as_ref()))
                .flatten()
            else {
                continue;
            };
            if !function.is_empty() {
                out.insert(interneuron_id, Arc::new(function.clone()));
            }
        }
        out
    }

    /// Return the parent `NeuronId`s recorded in `neuron_id`'s `used_by` index.
    pub fn used_by_parents(&self, neuron_id: NeuronId) -> Vec<NeuronId> {
        self.neuron(neuron_id)
            .map(|neuron| neuron.used_by.iter().map(|&(parent_id, _)| parent_id).collect())
            .unwrap_or_default()
    }

    /// Return all `NeuronId`s currently referenced anywhere in `interneuron_id`'s `Function`.
    pub fn definition_references(&self, interneuron_id: NeuronId) -> Vec<NeuronId> {

        // Flatten all neuron references from the interneuron's definition if present.
        self.neuron(interneuron_id)
            .map(|neuron| {
                neuron
                    .function
                    .iter()
                    .flat_map(|def| def.referenced_neurons().into_iter().map(|(id, _)| id))
                    .collect()
            })
            .unwrap_or_default()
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
        if self.regions.len() == 1 {
            if self.regions[0].column_count() == 1 {
                return tasks
                    .into_iter()
                    .map(|(id, task)| {
                        let neuron = self.regions[0]
                            .get_mut(id)
                            .unwrap_or_else(|| panic!("Thalamus.dispatch: neuron {} not found", id));
                        op(neuron, task)
                    })
                    .collect();
            }
            let indexed: Vec<(usize, NeuronId, T)> = tasks
                .into_iter()
                .enumerate()
                .map(|(at, (id, task))| (at, id, task))
                .collect();
            let results = self.regions[0].run(indexed, &op);
            let mut slots: Vec<Option<R>> = (0..count).map(|_| None).collect();
            for (at, r) in results {
                slots[at] = Some(r);
            }
            return slots.into_iter().map(|r| r.expect("every task returns")).collect();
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

    /// Route read-only `(neuron_id, task)` items to their owning `Region -> Column` in parallel,
    /// preserving the caller's input order in the returned `Vec<R>`.
    pub fn dispatch_read<T: Send, R: Send>(
        &self,
        tasks: Vec<(NeuronId, T)>,
        op: impl Fn(&Neuron, T) -> R + Sync,
    ) -> Vec<R> {

        // Short-circuit empty batches and the single-region, single-column fast path.
        let count = tasks.len();
        if count == 0 { return Vec::new(); }
        if self.regions.len() == 1 && self.regions[0].column_count() == 1 {
            return self.dispatch_read_local(tasks, &op);
        }

        // Single-region multi-column path: fan out directly over the single region's columns.
        if self.regions.len() == 1 {
            let indexed: Vec<(usize, NeuronId, T)> =
                tasks.into_iter().enumerate().map(|(at, (id, task))| (at, id, task)).collect();
            return Self::collect_indexed_results(count, self.regions[0].run_read(indexed, &op));
        }

        // Multi-region path: partition by owning region and run regions and columns in parallel.
        let per_region = self.partition_tasks_by_region(tasks);
        let nested: Vec<Vec<(usize, R)>> = self
            .regions
            .par_iter()
            .zip(per_region.into_par_iter())
            .map(|(region, region_tasks)| {
                if region_tasks.is_empty() { Vec::new() } else { region.run_read(region_tasks, &op) }
            })
            .collect();
        Self::collect_indexed_results(count, nested.into_iter().flatten())
    }

    /// Execute a read-only batch directly on the single local region and column.
    fn dispatch_read_local<T, R>(
        &self,
        tasks: Vec<(NeuronId, T)>,
        op: &(impl Fn(&Neuron, T) -> R + Sync),
    ) -> Vec<R> {

        // Run each read-only task sequentially against its neuron in region 0.
        tasks
            .into_iter()
            .map(|(id, task)| {
                let neuron = self.regions[0]
                    .get(id)
                    .unwrap_or_else(|| panic!("Thalamus.dispatch_read: neuron {} not found", id));
                op(neuron, task)
            })
            .collect()
    }

    /// Partition `(neuron_id, task)` items into per-region buckets preserving each item's input slot.
    fn partition_tasks_by_region<T>(&self, tasks: Vec<(NeuronId, T)>) -> Vec<Vec<(usize, NeuronId, T)>> {

        // Route each indexed task to its owning region bucket.
        let mut per_region: Vec<Vec<(usize, NeuronId, T)>> =
            (0..self.regions.len()).map(|_| Vec::new()).collect();
        for (at, (id, task)) in tasks.into_iter().enumerate() {
            let region_idx = self.route_neuron(id);
            per_region[region_idx].push((at, id, task));
        }
        per_region
    }

    /// Scatter indexed `(slot, result)` items back into a `Vec<R>` ordered by `slot`.
    fn collect_indexed_results<R>(count: usize, results: impl IntoIterator<Item = (usize, R)>) -> Vec<R> {

        // Place each result in its original slot and unwrap in order.
        let mut slots: Vec<Option<R>> = (0..count).map(|_| None).collect();
        for (at, result) in results {
            slots[at] = Some(result);
        }
        slots.into_iter().map(|slot| slot.expect("every task returns")).collect()
    }

    pub fn dispatch_living<R: Send>(&mut self, op: impl Fn(&mut Neuron) -> R + Sync) -> Vec<R> {
        if self.regions.len() == 1 {
            return self.regions[0].run_living(&op);
        }
        let nested: Vec<Vec<R>> = self.regions.par_iter_mut().map(|r| r.run_living(&op)).collect();
        nested.into_iter().flatten().collect()
    }

    // ── Relation support queries ────────────────────────────────────────────

    /// Historical support of `relation`: the larger support across its two endpoint neurons' `H`
    /// observation histories (each neuron's bounded window can only miss occasions, never invent them).
    /// Counts uncovered observations (`covered_by == None`) plus observations covered by `owner_id`.
    pub fn relation_support(&self, relation: &Relation, owner_id: Option<NeuronId>) -> f32 {
        // Measure support from endpoint A in the forward orientation.
        let neuron_a_id = relation.top_a().neuron_id;
        let support_a = self
            .neuron(neuron_a_id)
            .map_or(0.0, |neuron| neuron.relation_support(relation, owner_id));

        // Measure support from endpoint B in the reversed orientation and keep the larger count.
        let neuron_b_id = relation.top_b().neuron_id;
        let reversed_relation = relation.reversed();
        let support_b = self
            .neuron(neuron_b_id)
            .map_or(0.0, |neuron| neuron.relation_support(&reversed_relation, owner_id));

        support_a.max(support_b)
    }

    /// True iff either endpoint neuron holds at least `min_support` historical support for `relation`.
    /// Stops scanning early once `min_support` is reached and skips endpoint B when endpoint A already qualifies.
    pub fn has_relation_support(&self, relation: &Relation, owner_id: Option<NeuronId>, min_support: f32) -> bool {
        // Check endpoint A first so we can return immediately without touching endpoint B.
        let neuron_a_id = relation.top_a().neuron_id;

        if self
            .neuron(neuron_a_id)
            .map_or(false, |neuron| neuron.has_relation_support(relation, owner_id, min_support))
        {
            return true;
        }

        // Endpoint A was below `min_support`; check endpoint B in the reversed orientation.
        let neuron_b_id = relation.top_b().neuron_id;
        let reversed_relation = relation.reversed();

        self.neuron(neuron_b_id).map_or(false, |neuron| {
            neuron.has_relation_support(&reversed_relation, owner_id, min_support)
        })
    }

    /// Historical support of `relation` across uncovered (`covered_by == None`) observations only.
    pub fn uncovered_relation_support(&self, relation: &Relation) -> f32 {
        self.relation_support(relation, None)
    }

    /// O(1) upper bound on uncovered (`covered_by == None`) support for an edge's top endpoints
    /// `(neuron_a_id, phase_a, neuron_b_id, phase_b, offset)` without constructing a `Relation`.
    pub fn uncovered_edge_support_upper_bound(
        &self,
        neuron_a_id: NeuronId,
        phase_a: PhaseId,
        neuron_b_id: NeuronId,
        phase_b: PhaseId,
        offset: &Offset,
    ) -> usize {

        // Check endpoint A's uncovered `edge_index` upper bound in the forward orientation.
        let bound_a = self
            .neuron(neuron_a_id)
            .map_or(0, |neuron| neuron.uncovered_support_upper_bound(phase_a, neuron_b_id, offset));

        // Check endpoint B's uncovered `edge_index` upper bound in the reversed orientation.
        let negated_offset = offset.negated();
        let bound_b = self.neuron(neuron_b_id).map_or(0, |neuron| {
            neuron.uncovered_support_upper_bound(phase_b, neuron_a_id, &negated_offset)
        });
        bound_a.max(bound_b)
    }

    /// O(1) upper bound on uncovered (`covered_by == None`) support for `relation` across both endpoints.
    pub fn uncovered_support_upper_bound(&self, relation: &Relation) -> usize {

        // Delegate to the top-endpoint upper bound using both top frames and `relation.offset`.
        let top_a = relation.top_a();
        let top_b = relation.top_b();
        self.uncovered_edge_support_upper_bound(
            top_a.neuron_id,
            top_a.phase_id,
            top_b.neuron_id,
            top_b.phase_id,
            &relation.offset,
        )
    }

    /// Historical uncovered support of `relation` if either endpoint reaches at least `min_support`,
    /// using O(1) upper bounds to skip `relation.reversed()` and history scans whenever possible.
    pub fn uncovered_relation_support_at_least(&self, relation: &Relation, min_support: f32) -> Option<f32> {

        // Score endpoint A first, pruning immediately when its uncovered partition cannot reach `min_support`.
        let top_a = relation.top_a();
        let top_b = relation.top_b();
        let support_a = self
            .neuron(top_a.neuron_id)
            .and_then(|neuron| neuron.uncovered_relation_support_at_least(relation, min_support));

        // Check endpoint B's O(1) upper bound before cloning `relation.reversed()`.
        let negated_offset = relation.offset.negated();
        let bound_b = self.neuron(top_b.neuron_id).map_or(0, |neuron| {
            neuron.uncovered_support_upper_bound(top_b.phase_id, top_a.neuron_id, &negated_offset)
        }) as f32;
        let b_can_improve = match support_a {
            Some(found_a) => bound_b > found_a,
            None => bound_b >= min_support - FLOAT_EPS,
        };
        if !b_can_improve {
            return support_a;
        }

        // Endpoint B can potentially qualify or beat `support_a`; score it in the reversed orientation.
        let needed_for_b = support_a.unwrap_or(min_support);
        let reversed_relation = relation.reversed();
        let support_b = self
            .neuron(top_b.neuron_id)
            .and_then(|neuron| neuron.uncovered_relation_support_at_least(&reversed_relation, needed_for_b));
        match (support_a, support_b) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    // ── Batch operations ────────────────────────────────────────────────────

    /// Apply a frame's coalesced `(neuron_id, RecognitionOp)` updates in one parallelizable batch,
    /// preserving exact per-neuron operation order and returning `(ActivationId, ObservationId)` for new observations.
    pub fn apply_recognition_batch(
        &mut self,
        ops: Vec<(NeuronId, RecognitionOp)>,
    ) -> Vec<(ActivationId, ObservationId)> {

        // Skip immediately when the wave produced no observation updates.
        if ops.is_empty() {
            return Vec::new();
        }

        // Single-region / single-column fast path: execute in order directly without grouping map allocations.
        if self.regions.len() == 1 && self.regions[0].column_count() == 1 {
            return self.apply_recognition_batch_sequential(ops);
        }

        // Multi-worker path: group by owning `NeuronId` preserving order, then dispatch across workers.
        let grouped = Self::group_recognition_ops(ops);
        self.dispatch(grouped, |neuron, neuron_ops| neuron.apply_recognition_ops(neuron_ops))
            .into_iter()
            .flatten()
            .collect()
    }

    /// Execute a recognition batch directly on the single local column with zero grouping allocations.
    fn apply_recognition_batch_sequential(
        &mut self,
        ops: Vec<(NeuronId, RecognitionOp)>,
    ) -> Vec<(ActivationId, ObservationId)> {

        // Apply each operation in exact election order on the single region's column.
        let mut created = Vec::new();
        for (neuron_id, op) in ops {
            let Some(neuron) = self.regions[0].get_mut(neuron_id) else {
                continue;
            };
            if let Some(pair) = neuron.apply_recognition_op(op) {
                created.push(pair);
            }
        }
        created
    }

    /// Group `(neuron_id, RecognitionOp)` pairs by `NeuronId` while preserving exact per-neuron order.
    fn group_recognition_ops(ops: Vec<(NeuronId, RecognitionOp)>) -> Vec<(NeuronId, Vec<RecognitionOp>)> {

        // Bucket operations by first-seen `NeuronId` for parallel worker dispatch.
        let mut grouped: Vec<(NeuronId, Vec<RecognitionOp>)> = Vec::new();
        let mut slots: rustc_hash::FxHashMap<NeuronId, usize> = rustc_hash::FxHashMap::default();
        for (neuron_id, op) in ops {
            if let Some(&slot) = slots.get(&neuron_id) {
                grouped[slot].1.push(op);
            }
            else {
                slots.insert(neuron_id, grouped.len());
                grouped.push((neuron_id, vec![op]));
            }
        }
        grouped
    }

    /// Hand each neuron the outcome updates of its live observations.
    pub fn record_outcomes(&mut self, tasks: Vec<(NeuronId, Vec<OutcomeWrite>)>) {
        let base_neuron_count = self.base_neuron_count;
        self.dispatch(tasks, |n, writes| n.record_outcomes(writes, base_neuron_count));
    }

    /// Read, per `(neuron, holder_phase, offset_t)`, what that neuron's `H` observations hold.
    pub fn tally_outcomes(&mut self, reads: Vec<(NeuronId, (PhaseId, i32))>) -> Vec<Vec<OutcomeTally>> {
        self.dispatch(reads, |n, (phase, offset_t)| n.tally_outcomes(phase, offset_t))
    }

    pub fn inspect_neurons(&mut self, ids: Vec<NeuronId>) -> Vec<(usize, Vec<OutcomeTally>)> {
        self.dispatch(ids.into_iter().map(|id| (id, ())).collect(), |n, _| n.inspect())
    }

    /// Reward outcomes held across every living neuron's observations (sequential O(living neurons) sum).
    pub fn count_outcomes(&self) -> usize {
        self.regions.iter().map(Region::count_outcomes).sum()
    }

    pub fn export_all_neurons(&self) -> Vec<Neuron> {
        (0..self.registry.len() as NeuronId)
            .filter_map(|id| self.neuron(id).cloned())
            .collect()
    }

    /// Restore all neurons and registry facts from a backup, rebuilding every neuron's indexes.
    pub fn import_all_neurons(&mut self, facts: Vec<NeuronFacts>, neurons: Vec<Neuron>) {

        // Derive the fixed base-neuron range from restored facts before rebuilding neuron indexes.
        self.base_neuron_count = facts
            .iter()
            .enumerate()
            .filter(|(_, fact)| fact.kind != NeuronKind::Inter)
            .map(|(index, _)| index as NeuronId + 1)
            .max()
            .unwrap_or(0);
        self.registry.facts = facts;

        // Rebuild each restored neuron's indexes with `base_neuron_count` and route it to its region.
        for mut neuron in neurons {
            neuron.set_base_neuron_count(self.base_neuron_count);
            neuron.rebuild_indexes();
            let region_index = self.route_neuron(neuron.id);
            self.regions[region_index].insert_neuron(neuron);
        }
    }

    // ── Learning candidate & uniqueness queries ─────────────────────────────

    /// Collect the sorted candidate set for `Leave`, `Cut-Split`, and `Inline-Merge`:
    /// `recognized_interneuron_ids` union `used_by` of `frame_activated_neuron_ids`.
    pub(crate) fn collect_update_candidates(
        &self,
        frame_activated_neuron_ids: &FxHashSet<NeuronId>,
        recognized_interneuron_ids: &FxHashSet<NeuronId>,
    ) -> Vec<NeuronId> {

        // Union recognized interneurons with parents referencing neurons active this frame.
        let mut check_set: FxHashSet<NeuronId> = recognized_interneuron_ids.clone();
        for &neuron_id in frame_activated_neuron_ids {
            Self::insert_used_by_parents(self.neuron(neuron_id), &mut check_set);
        }

        // Return candidates in deterministic ascending `NeuronId` order.
        let mut candidates: Vec<NeuronId> = check_set.into_iter().collect();
        candidates.sort_unstable();
        candidates
    }

    /// Insert every parent ID from `neuron.used_by` into `check_set`.
    fn insert_used_by_parents(neuron: Option<&Neuron>, check_set: &mut FxHashSet<NeuronId>) {

        // Add each back-referenced parent ID when the neuron exists.
        let Some(neuron) = neuron else { return; };
        for &(parent, _) in &neuron.used_by {
            check_set.insert(parent);
        }
    }

    /// Uniqueness check using `function_index` (true iff any living function holds a matching relation).
    pub(crate) fn any_function_holds_exact(&self, candidate: &Relation) -> bool {

        // Gather all indexed interneurons watching `(top_a, top_b, +offset)` or `(top_b, top_a, -offset)`.
        let neuron_a_id = candidate.top_a().neuron_id;
        let neuron_b_id = candidate.top_b().neuron_id;
        let mut interneurons = Vec::new();
        if let Some(list) = self
            .neuron(neuron_a_id)
            .and_then(|neuron| neuron.function_index.get(&(neuron_b_id, candidate.offset.clone())))
        {
            interneurons.extend(list.iter().copied());
        }
        if let Some(list) = self
            .neuron(neuron_b_id)
            .and_then(|neuron| neuron.function_index.get(&(neuron_a_id, candidate.offset.negated())))
        {
            interneurons.extend(list.iter().copied());
        }

        // Deduplicate indexed interneurons and test whether any living one holds a matching relation.
        interneurons.sort_unstable();
        interneurons.dedup();
        interneurons.into_iter().any(|id| {
            self.registry.is_alive(id)
                && self.neuron(id).map_or(false, |neuron| neuron.holds_matching_relation(candidate))
        })
    }
}
