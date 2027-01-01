/// Thalamus — relay between `Brain` and its partitioned `Neuron`s (`Region[R] -> Column[C] -> Neuron`).
///
/// Owns:
/// - `Region[R]` tree (all `Neuron`s, each interneuron owning its `Function`s, `function_index`, `used_by`,
///   `history` of observations (neighborhoods and consequences), `edge_index`, and `relation_index`)
/// - `Registry`: fixed `NeuronFacts` (`kind`, `neuron_dimension`, `bucket`, `channel`, `alive`, `has_function`).

use std::sync::atomic::{AtomicIsize, Ordering};
use std::sync::Arc;

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use super::region::Region;
use crate::core::Offset;
use crate::dictionary::{Function, Relation};
use crate::storage::{
    ConsequenceSummary, ConsequenceWrite, FunctionIndexUpdate, HistoryRewrite, InferQuery, Neuron, NeuronFacts,
    Registry,
};
use crate::types::*;

/// Per-neuron payload executed in exact order inside the single fused end-of-frame op:
/// `sync(pre_decommission)` -> `record_consequences` -> `sync(post_decommission)` ->
/// `apply_function_index_updates` -> `summarize_consequences`.
struct EndOfFrameTask {
    consequence_writes: Vec<ConsequenceWrite>,
    index_updates: Vec<FunctionIndexUpdate>,
    infer_queries: Vec<(usize, InferQuery)>,
}

pub struct Thalamus {
    regions: Vec<Region>,
    pub registry: Registry,
    base_neuron_count: NeuronId,
    /// Append-only lazy history-rewrite ledger (`DropDeadNeurons`, `ReassignPhases`, `SpliceChildIntoParent`).
    history_ledger: Vec<HistoryRewrite>,
    /// Maintained count of recorded consequences across all living neurons (updated automatically by `dispatch`).
    total_consequences: usize,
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
            history_ledger: Vec::new(),
            total_consequences: 0,
        }
    }

    /// True when this `Thalamus` runs in single-region, single-column mode (allowed for diagnostics).
    #[inline]
    pub fn is_single_worker(&self) -> bool {
        self.regions.len() == 1 && self.regions[0].column_count() == 1
    }

    /// Current version of the lazy `history_ledger`.
    #[inline]
    pub fn history_ledger_version(&self) -> usize {
        self.history_ledger.len()
    }

    /// Append one lazy `HistoryRewrite` entry to `self.history_ledger`.
    pub fn push_history_rewrite(&mut self, rewrite: HistoryRewrite) {
        self.history_ledger.push(rewrite);
    }

    /// Route `neuron_id` to its owning region index.
    #[inline]
    pub fn route_neuron(&self, neuron_id: NeuronId) -> usize {
        (neuron_id as usize) % self.regions.len()
    }

    /// Allocate a brand-new neuron immediately in its owning column and register its facts.
    pub fn allocate_neuron(&mut self, facts: NeuronFacts, h: usize) -> NeuronId {

        // Track the fixed base-neuron range (`0..base_neuron_count`) as base channels are declared.
        let is_base = facts.kind != NeuronKind::Inter;
        let id = self.registry.push(facts);
        if is_base {
            self.base_neuron_count = self.base_neuron_count.max(id + 1);
        }

        // Insert the fresh neuron into its routed region and column already synced to the current ledger version.
        let mut neuron = Neuron::new(id, h);
        neuron.set_base_neuron_count(self.base_neuron_count);
        neuron.set_synced_version(self.history_ledger.len());
        let region_idx = self.route_neuron(id);
        self.regions[region_idx].insert_neuron(neuron);
        id
    }

    /// Insert a pre-populated newly allocated interneuron directly into its owning region and column
    /// (used by `Create` and `Cut-Split` so new neurons require zero extra dispatch ops).
    pub fn insert_prepared_neuron(&mut self, facts: NeuronFacts, mut neuron: Neuron) -> NeuronId {

        // Register facts and initialize base-neuron count and ledger cursor before insertion.
        let id = self.registry.push(facts);
        neuron.id = id;
        neuron.set_base_neuron_count(self.base_neuron_count);
        neuron.set_synced_version(self.history_ledger.len());
        self.total_consequences += neuron.outcome_count;
        let region_idx = self.route_neuron(id);
        self.regions[region_idx].insert_neuron(neuron);
        id
    }

    /// Direct read access to a neuron (diagnostics only — restricted to single-region, single-column mode).
    #[inline]
    pub fn neuron(&self, id: NeuronId) -> Option<&Neuron> {
        assert!(self.is_single_worker(), "Thalamus::neuron is restricted to single-region, single-column diagnostics");
        self.regions[0].get(id)
    }

    /// Direct mutable access to a neuron (diagnostics only — restricted to single-region, single-column mode).
    #[inline]
    pub fn neuron_mut(&mut self, id: NeuronId) -> Option<&mut Neuron> {
        assert!(
            self.is_single_worker(),
            "Thalamus::neuron_mut is restricted to single-region, single-column diagnostics"
        );
        self.regions[0].get_mut(id)
    }

    /// Borrow an interneuron's `Function` for read-only diagnostic inspection (single-worker mode only).
    pub fn def_of(&self, id: NeuronId) -> Option<&Function> {
        self.neuron(id).and_then(|neuron| neuron.function.as_ref())
    }

    /// List all living interneurons (in ascending `NeuronId` order) that hold a `Function`.
    pub fn living_interneurons(&self) -> Vec<NeuronId> {
        self.registry.living_interneurons()
    }

    /// Count the `Function`s across all living interneurons in O(1) via `Registry`.
    pub fn count_functions(&self) -> usize {
        self.registry.count_functions()
    }

    /// Recorded consequences held across every living neuron's observations in O(1).
    pub fn count_outcomes(&self) -> usize {
        self.total_consequences
    }

    /// Fetch shared `Arc<Function>` handles for all living interneurons in `interneuron_ids` in one parallel op.
    pub fn get_functions(&mut self, interneuron_ids: &[NeuronId]) -> FxHashMap<NeuronId, Arc<Function>> {

        // Read every requested living interneuron's non-empty `Function` through column dispatch.
        let tasks: Vec<(NeuronId, ())> = interneuron_ids
            .iter()
            .copied()
            .filter(|&id| self.registry.is_alive(id))
            .map(|id| (id, ()))
            .collect();
        let results = self.dispatch(tasks, |neuron, _| {
            neuron
                .function
                .as_ref()
                .filter(|function| !function.is_empty())
                .map(|function| (neuron.id, Arc::new(function.clone())))
        });
        results.into_iter().flatten().collect()
    }

    /// Rebuild derived `function_index` and `used_by` entries for every living interneuron via parallel dispatch.
    pub fn rebuild_all_interneuron_indexes(&mut self) {

        // Read all living interneurons' functions in one op, emit updates, and apply them in one op.
        let tasks: Vec<(NeuronId, ())> = self.living_interneurons().into_iter().map(|id| (id, ())).collect();
        let definitions = self.dispatch(tasks, |neuron, _| (neuron.id, neuron.function.clone()));
        let mut raw_updates = Vec::new();
        for (interneuron_id, definition) in definitions {
            if let Some(function) = definition.as_ref() {
                Self::append_function_index_updates(interneuron_id, &[], Some(function), &mut raw_updates);
            }
        }
        let grouped = self.group_function_index_updates(raw_updates);
        self.apply_function_index_updates(grouped);
    }

    /// Append `ClearFor`, `AddFunctionIndex`, and `AddUsedBy` updates for `interneuron_id`
    /// transitioning from `old_refs` to `new_def` into `out`.
    pub fn append_function_index_updates(
        interneuron_id: NeuronId,
        old_refs: &[NeuronId],
        new_def: Option<&Function>,
        out: &mut Vec<(NeuronId, FunctionIndexUpdate)>,
    ) {

        // Strip stale entries from every previously referenced neuron first.
        for &old_neuron_id in old_refs {
            out.push((old_neuron_id, FunctionIndexUpdate::ClearFor(interneuron_id)));
        }
        let Some(definition) = new_def else { return; };

        // Emit fresh `function_index` and `used_by` registrations for the surviving definition.
        Self::append_function_edge_updates(interneuron_id, definition, out);
        Self::append_used_by_updates(interneuron_id, definition, out);
    }

    /// Append bidirectional `AddFunctionIndex` updates for every relation in `definition`.
    fn append_function_edge_updates(
        interneuron_id: NeuronId,
        definition: &Function,
        out: &mut Vec<(NeuronId, FunctionIndexUpdate)>,
    ) {

        // Register both forward and reversed orientations on each relation's top neurons.
        for relation in &definition.relations {
            let a = relation.top_a().neuron_id;
            let b = relation.top_b().neuron_id;
            out.push((
                a,
                FunctionIndexUpdate::AddFunctionIndex {
                    neighbor_id: b,
                    offset: relation.offset.clone(),
                    interneuron_id,
                },
            ));
            out.push((
                b,
                FunctionIndexUpdate::AddFunctionIndex {
                    neighbor_id: a,
                    offset: relation.offset.negated(),
                    interneuron_id,
                },
            ));
        }
    }

    /// Append deduplicated shallowest-depth `AddUsedBy` updates for every neuron referenced by `definition`.
    fn append_used_by_updates(
        interneuron_id: NeuronId,
        definition: &Function,
        out: &mut Vec<(NeuronId, FunctionIndexUpdate)>,
    ) {

        // Group minimum stack depths across all referenced neurons and emit one update per neuron.
        for (neuron_id, depth) in Self::collect_used_by_refs(definition) {
            out.push((neuron_id, FunctionIndexUpdate::AddUsedBy { interneuron_id, depth }));
        }
    }

    /// Collect the minimum stack depth for each neuron referenced anywhere in `definition`.
    fn collect_used_by_refs(definition: &Function) -> Vec<(NeuronId, u32)> {

        // Deduplicate referenced neurons, keeping each neuron's shallowest stack depth.
        let mut map = FxHashMap::<NeuronId, u32>::default();
        for (neuron_id, depth) in definition.referenced_neurons() {
            map.entry(neuron_id)
                .and_modify(|existing| *existing = (*existing).min(depth))
                .or_insert(depth);
        }
        map.into_iter().collect()
    }

    /// Group flat `(target_neuron_id, FunctionIndexUpdate)` pairs into per-neuron ordered buckets for one op.
    pub fn group_function_index_updates(
        &self,
        raw: Vec<(NeuronId, FunctionIndexUpdate)>,
    ) -> Vec<(NeuronId, Vec<FunctionIndexUpdate>)> {

        // Bucket updates by owning living neuron preserving arrival order (`ClearFor` before `Add*`).
        let mut grouped: Vec<(NeuronId, Vec<FunctionIndexUpdate>)> = Vec::new();
        let mut index_of: FxHashMap<NeuronId, usize> = FxHashMap::default();
        for (target_id, update) in raw {
            if !self.registry.is_alive(target_id) { continue; }
            if let Some(&pos) = index_of.get(&target_id) {
                grouped[pos].1.push(update);
                continue;
            }
            index_of.insert(target_id, grouped.len());
            grouped.push((target_id, vec![update]));
        }
        grouped
    }

    /// Apply grouped `(target_neuron_id, Vec<FunctionIndexUpdate>)` updates across columns in one parallel op.
    pub fn apply_function_index_updates(&mut self, updates: Vec<(NeuronId, Vec<FunctionIndexUpdate>)>) {
        if updates.is_empty() { return; }
        self.dispatch(updates, |neuron, neuron_updates| neuron.apply_function_index_updates(neuron_updates));
    }

    /// Measure historical relation support across `top_a` and `top_b` for a batch of
    /// `(relation, owner_id, stop_at)` queries in one parallel `dispatch` op, returning `max(side_a, side_b)`.
    pub(crate) fn measure_relations_owner_supports(
        &mut self,
        queries: &[(&Relation, Option<NeuronId>, Option<f32>)],
    ) -> Vec<f32> {

        // Short-circuit empty batches and precompute reversed relations for `top_b`.
        if queries.is_empty() { return Vec::new(); }
        let reversed: Vec<Relation> = queries.iter().map(|(relation, _, _)| relation.reversed()).collect();
        let tasks = self.group_owner_support_tasks(queries, &reversed);
        let batches = self.dispatch(tasks, |neuron, neuron_queries| neuron.measure_owner_supports(&neuron_queries));

        // Combine `top_a` and `top_b` via `max` for every query.
        let mut supports = vec![0.0f32; queries.len()];
        for (query_id, side_support) in batches.into_iter().flatten() {
            supports[query_id] = supports[query_id].max(side_support);
        }
        supports
    }

    /// Bucket forward and reversed owner-support queries by target `NeuronId`.
    fn group_owner_support_tasks<'a>(
        &self,
        queries: &'a [(&'a Relation, Option<NeuronId>, Option<f32>)],
        reversed: &'a [Relation],
    ) -> Vec<(NeuronId, Vec<(usize, &'a Relation, Option<NeuronId>, Option<f32>)>)> {

        // Route both ends of each query to its owning column neuron when allocated.
        let mut tasks: Vec<(NeuronId, Vec<(usize, &'a Relation, Option<NeuronId>, Option<f32>)>)> = Vec::new();
        let mut index_of: FxHashMap<NeuronId, usize> = FxHashMap::default();
        for (query_id, &(relation, owner_id, stop_at)) in queries.iter().enumerate() {
            self.push_owner_support_query(
                relation.top_a().neuron_id,
                (query_id, relation, owner_id, stop_at),
                &mut tasks,
                &mut index_of,
            );
            self.push_owner_support_query(
                relation.top_b().neuron_id,
                (query_id, &reversed[query_id], owner_id, stop_at),
                &mut tasks,
                &mut index_of,
            );
        }
        tasks
    }

    /// Append one oriented owner-support query into `target_id`'s task bucket.
    fn push_owner_support_query<'a>(
        &self,
        target_id: NeuronId,
        query: (usize, &'a Relation, Option<NeuronId>, Option<f32>),
        tasks: &mut Vec<(NeuronId, Vec<(usize, &'a Relation, Option<NeuronId>, Option<f32>)>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Skip missing neurons and bucket existing ones by `target_id`.
        if !self.registry.contains(target_id) { return; }
        if let Some(&pos) = index_of.get(&target_id) {
            tasks[pos].1.push(query);
            return;
        }
        index_of.insert(target_id, tasks.len());
        tasks.push((target_id, vec![query]));
    }

    /// Verify uniqueness (`holds_matching_relation`) in one parallel `dispatch` op for every
    /// `(relation, candidate_interneuron_ids)` check that has at least one living indexed candidate.
    pub(crate) fn verify_uniqueness_candidates(&mut self, checks: &[(&Relation, &[NeuronId])]) -> Vec<bool> {

        // Bucket `(check_index, relation)` by living candidate interneuron ID and dispatch once.
        let tasks = self.group_uniqueness_tasks(checks);
        let mut matched = vec![false; checks.len()];
        if tasks.is_empty() { return matched; }
        let hits = self.dispatch(tasks, |neuron, queries| neuron.check_matching_relations(&queries));
        for check_index in hits.into_iter().flatten() {
            matched[check_index] = true;
        }
        matched
    }

    /// Bucket `(check_index, relation)` uniqueness queries by living candidate interneuron ID.
    fn group_uniqueness_tasks<'a>(
        &self,
        checks: &'a [(&'a Relation, &'a [NeuronId])],
    ) -> Vec<(NeuronId, Vec<(usize, &'a Relation)>)> {

        // Route each check to every living candidate interneuron in its `function_index` hit list.
        let mut tasks: Vec<(NeuronId, Vec<(usize, &'a Relation)>)> = Vec::new();
        let mut index_of: FxHashMap<NeuronId, usize> = FxHashMap::default();
        for (check_index, &(relation, candidate_ids)) in checks.iter().enumerate() {
            self.enqueue_uniqueness_targets(check_index, relation, candidate_ids, &mut tasks, &mut index_of);
        }
        tasks
    }

    /// Append `(check_index, relation)` onto every living interneuron bucket in `candidate_ids`.
    fn enqueue_uniqueness_targets<'a>(
        &self,
        check_index: usize,
        relation: &'a Relation,
        candidate_ids: &[NeuronId],
        tasks: &mut Vec<(NeuronId, Vec<(usize, &'a Relation)>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Deduplicate per target neuron when a check lists the same interneuron on both sides.
        for &interneuron_id in candidate_ids {
            if !self.registry.is_alive(interneuron_id) { continue; }
            Self::push_unique_uniqueness_query(interneuron_id, check_index, relation, tasks, index_of);
        }
    }

    /// Append `(check_index, relation)` into `interneuron_id`'s bucket if not already last.
    fn push_unique_uniqueness_query<'a>(
        interneuron_id: NeuronId,
        check_index: usize,
        relation: &'a Relation,
        tasks: &mut Vec<(NeuronId, Vec<(usize, &'a Relation)>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Reuse existing bucket (skipping adjacent duplicates) or open a new bucket for `interneuron_id`.
        let Some(&pos) = index_of.get(&interneuron_id) else {
            index_of.insert(interneuron_id, tasks.len());
            tasks.push((interneuron_id, vec![(check_index, relation)]));
            return;
        };
        if tasks[pos].1.last().map_or(true, |&(last_idx, _)| last_idx != check_index) {
            tasks[pos].1.push((check_index, relation));
        }
    }

    // ── Fused end-of-frame op (Credit + Decommission rewrites/updates + Infer) ──

    /// Execute Credit (`pre_decommission_version`), lazy `DropDeadNeurons` catch-up (`post_decommission_version`),
    /// Decommission `FunctionIndexUpdate`s, and Infer `summarize_consequences` in one parallel op.
    pub fn execute_end_of_frame_op(
        &mut self,
        consequence_tasks: Vec<(NeuronId, Vec<ConsequenceWrite>)>,
        pre_decommission_version: usize,
        decommission_updates: Vec<(NeuronId, Vec<FunctionIndexUpdate>)>,
        infer_reads: Vec<InferQuery>,
    ) -> Vec<Vec<ConsequenceSummary>> {

        // Bucket consequence writes, decommission index updates, and inference queries per living neuron.
        let infer_count = infer_reads.len();
        let tasks = self.group_end_of_frame_tasks(consequence_tasks, decommission_updates, infer_reads);
        if tasks.is_empty() { return vec![Vec::new(); infer_count]; }

        // Run all four end-of-frame actions per neuron in exact order while tracking consequence-count deltas.
        let ledger = &self.history_ledger;
        let post_decommission_version = ledger.len();
        let base_neuron_count = self.base_neuron_count;
        let count_delta = AtomicIsize::new(0);
        let batches = Self::run_regions_dispatch(&mut self.regions, tasks.len(), tasks, &|neuron, task| {
            Self::run_end_of_frame_neuron_task(
                neuron,
                task,
                ledger,
                pre_decommission_version,
                post_decommission_version,
                base_neuron_count,
                &count_delta,
            )
        });
        self.adjust_total_consequences(count_delta.into_inner());
        Self::scatter_infer_summaries(infer_count, batches)
    }

    /// Bucket consequence writes, decommission index updates, and inference reads per living `NeuronId`.
    fn group_end_of_frame_tasks(
        &self,
        consequence_tasks: Vec<(NeuronId, Vec<ConsequenceWrite>)>,
        decommission_updates: Vec<(NeuronId, Vec<FunctionIndexUpdate>)>,
        infer_reads: Vec<InferQuery>,
    ) -> Vec<(NeuronId, EndOfFrameTask)> {

        // Seed buckets from consequence tasks, then attach decommission index updates and inference queries.
        let mut tasks: Vec<(NeuronId, EndOfFrameTask)> = Vec::new();
        let mut index_of: FxHashMap<NeuronId, usize> = FxHashMap::default();
        self.attach_end_of_frame_consequences(consequence_tasks, &mut tasks, &mut index_of);
        self.attach_end_of_frame_index_updates(decommission_updates, &mut tasks, &mut index_of);
        self.attach_end_of_frame_infers(infer_reads, &mut tasks, &mut index_of);
        tasks
    }

    /// Attach consequence writes onto living neuron buckets for `execute_end_of_frame_op`.
    fn attach_end_of_frame_consequences(
        &self,
        consequence_tasks: Vec<(NeuronId, Vec<ConsequenceWrite>)>,
        tasks: &mut Vec<(NeuronId, EndOfFrameTask)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Skip neurons retired by this frame's decommissioning and store writes on living holders.
        for (neuron_id, writes) in consequence_tasks {
            if writes.is_empty() || !self.registry.is_alive(neuron_id) { continue; }
            let bucket = Self::end_of_frame_bucket(neuron_id, tasks, index_of);
            bucket.consequence_writes.extend(writes);
        }
    }

    /// Attach decommission parent index updates onto living neuron buckets for `execute_end_of_frame_op`.
    fn attach_end_of_frame_index_updates(
        &self,
        decommission_updates: Vec<(NeuronId, Vec<FunctionIndexUpdate>)>,
        tasks: &mut Vec<(NeuronId, EndOfFrameTask)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Append every surviving parent index update onto its target neuron's bucket.
        for (neuron_id, updates) in decommission_updates {
            if updates.is_empty() || !self.registry.is_alive(neuron_id) { continue; }
            let bucket = Self::end_of_frame_bucket(neuron_id, tasks, index_of);
            bucket.index_updates.extend(updates);
        }
    }

    /// Attach inference consequence queries onto living neuron buckets for `execute_end_of_frame_op`.
    fn attach_end_of_frame_infers(
        &self,
        infer_reads: Vec<InferQuery>,
        tasks: &mut Vec<(NeuronId, EndOfFrameTask)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Record each `(query_index, InferQuery)` onto its owning neuron's bucket.
        for (query_index, query) in infer_reads.into_iter().enumerate() {
            if !self.registry.is_alive(query.neuron_id) { continue; }
            let bucket = Self::end_of_frame_bucket(query.neuron_id, tasks, index_of);
            bucket.infer_queries.push((query_index, query));
        }
    }

    /// Return a mutable reference to `neuron_id`'s `EndOfFrameTask`, creating one if absent.
    fn end_of_frame_bucket<'a>(
        neuron_id: NeuronId,
        tasks: &'a mut Vec<(NeuronId, EndOfFrameTask)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) -> &'a mut EndOfFrameTask {

        // Reuse the existing bucket or append a fresh empty `EndOfFrameTask`.
        let pos = match index_of.get(&neuron_id).copied() {
            Some(existing) => existing,
            None => {
                let next = tasks.len();
                index_of.insert(neuron_id, next);
                tasks.push((
                    neuron_id,
                    EndOfFrameTask {
                        consequence_writes: Vec::new(),
                        index_updates: Vec::new(),
                        infer_queries: Vec::new(),
                    },
                ));
                next
            }
        };
        &mut tasks[pos].1
    }

    /// Execute one neuron's fused end-of-frame work: sync to `pre_decommission_version`, apply
    /// consequence writes, sync to `post_decommission_version`, apply decommission index updates,
    /// and read inference consequence summaries.
    fn run_end_of_frame_neuron_task(
        neuron: &mut Neuron,
        task: EndOfFrameTask,
        ledger: &[HistoryRewrite],
        pre_decommission_version: usize,
        post_decommission_version: usize,
        base_neuron_count: NeuronId,
        count_delta: &AtomicIsize,
    ) -> Vec<(usize, Vec<ConsequenceSummary>)> {

        // Apply consequence writes before this frame's `DropDeadNeurons`, then replay rewrites and index updates.
        let before = neuron.outcome_count;
        neuron.sync_history_ledger(ledger, pre_decommission_version);
        if !task.consequence_writes.is_empty() {
            neuron.record_consequences(task.consequence_writes, base_neuron_count);
        }
        neuron.sync_history_ledger(ledger, post_decommission_version);
        if !task.index_updates.is_empty() {
            neuron.apply_function_index_updates(task.index_updates);
        }

        // Read neighbor-weighted inference consequence summaries on the scrubbed history.
        let summaries = task
            .infer_queries
            .into_iter()
            .map(|(query_index, query)| {
                let summary = neuron.summarize_consequences_weighted(
                    query.phase_id,
                    query.offset_t,
                    query.covered_by,
                    &query.neighbors,
                );
                (query_index, summary)
            })
            .collect();
        let delta = neuron.outcome_count as isize - before as isize;
        if delta != 0 {
            count_delta.fetch_add(delta, Ordering::Relaxed);
        }
        summaries
    }

    /// Scatter per-neuron `(query_index, summaries)` batches back into `infer_reads` input order.
    fn scatter_infer_summaries(
        infer_count: usize,
        batches: Vec<Vec<(usize, Vec<ConsequenceSummary>)>>,
    ) -> Vec<Vec<ConsequenceSummary>> {

        // Place each query's consequence summaries into its original reader index.
        let mut out = vec![Vec::new(); infer_count];
        for (query_index, summaries) in batches.into_iter().flatten() {
            out[query_index] = summaries;
        }
        out
    }

    // ── Parallel Rayon batch dispatch ───────────────────────────────────────

    /// Route `(neuron_id, task)` items to their owning `Region -> Column` in parallel, lazily syncing
    /// each visited neuron against `self.history_ledger` and tracking any consequence-count delta automatically.
    pub fn dispatch<T: Send, R: Send>(
        &mut self,
        tasks: Vec<(NeuronId, T)>,
        op: impl Fn(&mut Neuron, T) -> R + Sync,
    ) -> Vec<R> {
        let target_version = self.history_ledger.len();
        self.dispatch_until_version(tasks, target_version, op)
    }

    /// Route `(neuron_id, task)` items to their owning `Region -> Column` in parallel, lazily syncing
    /// each visited neuron up to `target_version` before executing `op` and tracking count deltas.
    pub fn dispatch_until_version<T: Send, R: Send>(
        &mut self,
        tasks: Vec<(NeuronId, T)>,
        target_version: usize,
        op: impl Fn(&mut Neuron, T) -> R + Sync,
    ) -> Vec<R> {

        // Short-circuit empty batches immediately.
        let count = tasks.len();
        if count == 0 { return Vec::new(); }

        // Wrap `op` with automatic lazy history-ledger catch-up and relaxed count delta tracking.
        let ledger = &self.history_ledger;
        let count_delta = AtomicIsize::new(0);
        let wrapped = |neuron: &mut Neuron, task: T| {
            Self::run_synced_neuron_op(neuron, task, ledger, target_version, &count_delta, &op)
        };

        // Run sequentially on 1x1, fan out across columns on 1xC, or fan out across regions and columns on RxC.
        let results = Self::run_regions_dispatch(&mut self.regions, count, tasks, &wrapped);
        self.adjust_total_consequences(count_delta.into_inner());
        results
    }

    /// Sync `neuron` to `target_version`, execute `op`, and accumulate its consequence-count delta.
    fn run_synced_neuron_op<T, R>(
        neuron: &mut Neuron,
        task: T,
        ledger: &[HistoryRewrite],
        target_version: usize,
        count_delta: &AtomicIsize,
        op: &(impl Fn(&mut Neuron, T) -> R + Sync),
    ) -> R {

        // Replay pending ledger entries, invoke `op`, and track net consequence count changes atomically.
        let before = neuron.outcome_count;
        neuron.sync_history_ledger(ledger, target_version);
        let result = op(neuron, task);
        let delta = neuron.outcome_count as isize - before as isize;
        if delta != 0 {
            count_delta.fetch_add(delta, Ordering::Relaxed);
        }
        result
    }

    /// Execute a mutable batch across `regions`, returning results in original input order.
    fn run_regions_dispatch<T: Send, R: Send>(
        regions: &mut [Region],
        count: usize,
        tasks: Vec<(NeuronId, T)>,
        op: &(impl Fn(&mut Neuron, T) -> R + Sync),
    ) -> Vec<R> {

        // Single-region, single-column fast path: run directly without indexing overhead.
        if regions.len() == 1 && regions[0].column_count() == 1 {
            return Self::run_single_region_local(&mut regions[0], tasks, op);
        }

        // Single-region, multi-column path: fan out directly over columns.
        if regions.len() == 1 {
            let indexed: Vec<(usize, NeuronId, T)> =
                tasks.into_iter().enumerate().map(|(at, (id, task))| (at, id, task)).collect();
            return Self::collect_indexed_results(count, regions[0].run(indexed, op));
        }

        // Multi-region path: partition by owning region and run regions and columns in parallel.
        let region_count = regions.len();
        let per_region = Self::partition_tasks_for_regions(region_count, tasks);
        let nested: Vec<Vec<(usize, R)>> = regions
            .par_iter_mut()
            .zip(per_region.into_par_iter())
            .map(|(region, region_tasks)| {
                if region_tasks.is_empty() { Vec::new() } else { region.run(region_tasks, op) }
            })
            .collect();
        Self::collect_indexed_results(count, nested.into_iter().flatten())
    }

    /// Execute a mutable batch sequentially on a single-column region.
    fn run_single_region_local<T, R>(
        region: &mut Region,
        tasks: Vec<(NeuronId, T)>,
        op: &(impl Fn(&mut Neuron, T) -> R + Sync),
    ) -> Vec<R> {

        // Apply `op` to each targeted neuron in input order.
        tasks
            .into_iter()
            .map(|(id, task)| {
                let neuron = region
                    .get_mut(id)
                    .unwrap_or_else(|| panic!("Thalamus.dispatch: neuron {} not found", id));
                op(neuron, task)
            })
            .collect()
    }

    /// Partition `(neuron_id, task)` items into `region_count` region buckets preserving each item's index.
    fn partition_tasks_for_regions<T>(region_count: usize, tasks: Vec<(NeuronId, T)>) -> Vec<Vec<(usize, NeuronId, T)>> {

        // Route each indexed task to `(id % region_count)`.
        let mut per_region: Vec<Vec<(usize, NeuronId, T)>> = (0..region_count).map(|_| Vec::new()).collect();
        for (at, (id, task)) in tasks.into_iter().enumerate() {
            per_region[(id as usize) % region_count].push((at, id, task));
        }
        per_region
    }

    /// Scatter indexed `(index, result)` items back into a `Vec<R>` ordered by `index`.
    fn collect_indexed_results<R>(count: usize, results: impl IntoIterator<Item = (usize, R)>) -> Vec<R> {

        // Place each result in its original index and unwrap in order.
        let mut ordered: Vec<Option<R>> = (0..count).map(|_| None).collect();
        for (at, result) in results {
            ordered[at] = Some(result);
        }
        ordered.into_iter().map(|entry| entry.expect("every task returns")).collect()
    }

    /// Apply a signed consequence-count delta onto `self.total_consequences`.
    #[inline]
    fn adjust_total_consequences(&mut self, delta: isize) {

        // Add positive deltas and saturating-subtract negative deltas.
        if delta >= 0 {
            self.total_consequences += delta as usize;
        }
        else {
            self.total_consequences = self.total_consequences.saturating_sub((-delta) as usize);
        }
    }

    // ── Diagnostics & Backup ────────────────────────────────────────────────

    /// Inspect observation counts, optional `Function`, and consequence summaries for `ids` via parallel dispatch.
    pub fn inspect_neurons(&mut self, ids: Vec<NeuronId>) -> Vec<(usize, Option<Function>, Vec<ConsequenceSummary>)> {

        // Read each neuron's inspection snapshot and current `Function` inside its owning column.
        let tasks = ids.into_iter().map(|id| (id, ())).collect();
        self.dispatch(tasks, |neuron, _| {
            let (rows, summaries) = neuron.inspect();
            (rows, neuron.function.clone(), summaries)
        })
    }

    /// Count living interneurons holding a `Function` whose `history` is still empty via parallel dispatch.
    pub fn count_functions_never_called(&mut self) -> usize {

        // Query every living interneuron's history length across columns and count empty ones.
        let tasks: Vec<(NeuronId, ())> = self.living_interneurons().into_iter().map(|id| (id, ())).collect();
        self.dispatch(tasks, |neuron, _| neuron.history.is_empty())
            .into_iter()
            .filter(|&empty| empty)
            .count()
    }

    /// Find the first interneuron indexed on `from_neuron_id` for `(to_neuron_id, offset)` via parallel dispatch.
    pub fn find_holder(&mut self, from_neuron_id: NeuronId, to_neuron_id: NeuronId, offset: &Offset) -> Option<NeuronId> {

        // Skip missing neurons and look up `(to_neuron_id, offset)` inside `from_neuron_id`'s owning column.
        if !self.registry.contains(from_neuron_id) { return None; }
        let mut results = self.dispatch(vec![(from_neuron_id, ())], |neuron, _| {
            neuron
                .function_index
                .get(&(to_neuron_id, offset.clone()))
                .and_then(|list| list.first().copied())
        });
        results.pop().flatten()
    }

    /// Replay all pending `history_ledger` rewrites onto every living neuron (used before backups).
    pub fn flush_history_ledger(&mut self) {

        // Skip when no lazy history rewrites are queued, otherwise sync every living neuron in one op.
        if self.history_ledger.is_empty() { return; }
        let tasks: Vec<(NeuronId, ())> = self
            .registry
            .iter()
            .filter(|(_, facts)| facts.alive)
            .map(|(neuron_id, _)| (neuron_id, ()))
            .collect();
        self.dispatch(tasks, |_, _| {});
    }

    /// Export a clean snapshot of every allocated neuron for backup, replaying any pending lazy
    /// history-ledger entries on each cloned neuron across all regions and columns.
    pub fn export_all_neurons(&self) -> Vec<Neuron> {

        // Clone each neuron directly from its routed region and replay pending ledger rewrites on the copy.
        let target_version = self.history_ledger.len();
        (0..self.registry.len() as NeuronId)
            .filter_map(|id| {
                let region_index = self.route_neuron(id);
                let mut cloned = self.regions[region_index].get(id)?.clone();
                cloned.sync_history_ledger(&self.history_ledger, target_version);
                Some(cloned)
            })
            .collect()
    }

    /// Restore all neurons and registry facts from a backup, rebuilding every neuron's indexes.
    pub fn import_all_neurons(&mut self, mut facts: Vec<NeuronFacts>, neurons: Vec<Neuron>) {

        // Derive the fixed base-neuron range from restored facts and reset lazy history state.
        self.base_neuron_count = facts
            .iter()
            .enumerate()
            .filter(|(_, fact)| fact.kind != NeuronKind::Inter)
            .map(|(index, _)| index as NeuronId + 1)
            .max()
            .unwrap_or(0);
        self.history_ledger.clear();
        self.total_consequences = 0;

        // Rebuild each restored neuron's indexes, sync `has_function` & `total_consequences`, and route to its region.
        for mut neuron in neurons {
            if let Some(fact) = facts.get_mut(neuron.id as usize) {
                fact.has_function = neuron.alive && neuron.function.is_some();
            }
            neuron.set_base_neuron_count(self.base_neuron_count);
            neuron.set_synced_version(0);
            neuron.rebuild_indexes();
            if neuron.alive {
                self.total_consequences += neuron.outcome_count;
            }
            let region_index = self.route_neuron(neuron.id);
            self.regions[region_index].insert_neuron(neuron);
        }
        self.registry.replace_facts(facts);
    }
}
