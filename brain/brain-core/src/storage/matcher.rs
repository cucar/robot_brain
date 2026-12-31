/// Parallel 2-hop edge-to-relation matching on `Thalamus` routed through `Region -> Column -> Neuron`.
///
/// Hop 1 (`get_edge_functions`): query each edge's `top_a` neuron in parallel for potential matching
/// functions from its local `function_index` (and piggyback raw `used_by` parent lists during recognition).
/// Hop 2 (`match_edge_relations`): query each potential interneuron in parallel to match those edges
/// against its own `Function` relations, returning `FunctionMatches` ordered by `interneuron_id`.

use rustc_hash::FxHashMap;

use super::thalamus::Thalamus;
use crate::board::Edge;
use crate::core::Offset;
use crate::storage::{FunctionIndexUpdate, Neuron, RecognitionOp};
use crate::types::*;

/// Per-neuron payload for the fused `index_updates` + `RecognitionOp`s + `get_edge_functions` op.
struct FusedPostWaveTask<'a> {
    index_updates: Vec<FunctionIndexUpdate>,
    recognition_ops: Vec<RecognitionOp>,
    edge_queries: Vec<(usize, NeuronId, &'a Offset)>,
}

impl Thalamus {
    /// Match every edge in `edges` against `Thalamus` in two parallel neuron-local hops,
    /// returning full-stack matches already grouped per matched interneuron (sorted by `interneuron_id`).
    pub fn match_edges(&mut self, edges: &[&Edge]) -> Vec<FunctionMatches> {
        self.match_edges_inner(edges, None)
    }

    /// Match every edge in `edges` in two parallel hops while piggybacking raw `used_by` parent IDs
    /// from every `top_a` neuron visited during Hop 1 into `used_by_out` (0 extra ops).
    pub fn match_edges_collecting_used_by(
        &mut self,
        edges: &[&Edge],
        used_by_out: &mut FxHashMap<NeuronId, Vec<NeuronId>>,
    ) -> Vec<FunctionMatches> {
        self.match_edges_inner(edges, Some(used_by_out))
    }

    /// Shared 2-hop edge-matching driver that optionally collects `used_by` parent IDs during Hop 1.
    fn match_edges_inner(
        &mut self,
        edges: &[&Edge],
        used_by_out: Option<&mut FxHashMap<NeuronId, Vec<NeuronId>>>,
    ) -> Vec<FunctionMatches> {

        // Short-circuit empty edge batches.
        if edges.is_empty() { return Vec::new(); }

        // Hop 1: find potential functions for each edge (and optionally collect `used_by` parents).
        let edge_functions = self.get_edge_functions(edges, used_by_out);

        // Hop 2: match each edge against the relations in those interneurons' `Function` definitions.
        self.match_edge_relations(edges, edge_functions)
    }

    /// Fused Op 1 for post-update extension (`Join`, `Inline-Merge`): executes `raw_index_updates`,
    /// `recognition_ops`, and Hop-1 `get_edge_functions` on `lifted_edges` in one parallel `dispatch` op.
    pub(crate) fn apply_index_updates_ops_and_get_edge_functions(
        &mut self,
        raw_index_updates: Vec<(NeuronId, FunctionIndexUpdate)>,
        recognition_ops: Vec<(NeuronId, RecognitionOp)>,
        lifted_edges: &[&Edge],
    ) -> (Vec<(ActivationId, ObservationId)>, Vec<(usize, Vec<NeuronId>)>) {

        // Bucket all three workloads per target neuron and execute in one parallel op.
        let tasks = self.group_fused_post_wave_tasks(raw_index_updates, recognition_ops, lifted_edges);
        if tasks.is_empty() { return (Vec::new(), Vec::new()); }
        let outputs = self.dispatch(tasks, |neuron, task| Self::run_fused_post_wave_task(neuron, task));
        Self::unpack_fused_post_wave_outputs(outputs)
    }

    /// Bucket `raw_index_updates`, `recognition_ops`, and `lifted_edges` Hop-1 queries by owning neuron.
    fn group_fused_post_wave_tasks<'a>(
        &self,
        raw_index_updates: Vec<(NeuronId, FunctionIndexUpdate)>,
        recognition_ops: Vec<(NeuronId, RecognitionOp)>,
        lifted_edges: &'a [&'a Edge],
    ) -> Vec<(NeuronId, FusedPostWaveTask<'a>)> {

        // Seed buckets with grouped `index_updates`, then attach `recognition_ops` and `lifted_edges` queries.
        let (mut tasks, mut index_of) = self.seed_fused_index_buckets(raw_index_updates);
        self.attach_fused_recognition_ops(recognition_ops, &mut tasks, &mut index_of);
        self.attach_fused_edge_queries(lifted_edges, &mut tasks, &mut index_of);
        tasks
    }

    /// Seed `FusedPostWaveTask` buckets from grouped `raw_index_updates`.
    fn seed_fused_index_buckets<'a>(
        &self,
        raw_index_updates: Vec<(NeuronId, FunctionIndexUpdate)>,
    ) -> (Vec<(NeuronId, FusedPostWaveTask<'a>)>, FxHashMap<NeuronId, usize>) {

        // Convert grouped updates into initial per-neuron tasks indexed by `NeuronId`.
        let grouped = self.group_function_index_updates(raw_index_updates);
        let mut tasks = Vec::with_capacity(grouped.len());
        let mut index_of = FxHashMap::default();
        for (target_id, index_updates) in grouped {
            index_of.insert(target_id, tasks.len());
            tasks.push((
                target_id,
                FusedPostWaveTask { index_updates, recognition_ops: Vec::new(), edge_queries: Vec::new() },
            ));
        }
        (tasks, index_of)
    }

    /// Attach ordered `recognition_ops` onto their owning neuron buckets in `tasks`.
    fn attach_fused_recognition_ops<'a>(
        &self,
        recognition_ops: Vec<(NeuronId, RecognitionOp)>,
        tasks: &mut Vec<(NeuronId, FusedPostWaveTask<'a>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Preserve exact per-neuron operation order inside each bucket.
        for (neuron_id, op) in recognition_ops {
            if let Some(bucket) = self.get_or_insert_fused_task(neuron_id, tasks, index_of) {
                bucket.recognition_ops.push(op);
            }
        }
    }

    /// Attach Hop-1 `(edge_idx, top_b, &offset)` queries for `lifted_edges` onto their `top_a` buckets.
    fn attach_fused_edge_queries<'a>(
        &self,
        lifted_edges: &'a [&'a Edge],
        tasks: &mut Vec<(NeuronId, FusedPostWaveTask<'a>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Route each live lifted edge to its `top_a` neuron.
        for (edge_idx, edge) in lifted_edges.iter().enumerate() {
            let (Some(top_a), Some(top_b)) = (edge.a_stack.last(), edge.b_stack.last()) else { continue; };
            if let Some(bucket) = self.get_or_insert_fused_task(top_a.neuron_id, tasks, index_of) {
                bucket.edge_queries.push((edge_idx, top_b.neuron_id, &edge.offset));
            }
        }
    }

    /// Return a mutable reference to `target_id`'s `FusedPostWaveTask`, allocating one if missing.
    fn get_or_insert_fused_task<'a, 'b>(
        &self,
        target_id: NeuronId,
        tasks: &'b mut Vec<(NeuronId, FusedPostWaveTask<'a>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) -> Option<&'b mut FusedPostWaveTask<'a>> {

        // Skip missing neurons and look up or push `target_id`'s bucket.
        if !self.registry.contains(target_id) { return None; }
        let pos = if let Some(&existing) = index_of.get(&target_id) {
            existing
        }
        else {
            let new_pos = tasks.len();
            index_of.insert(target_id, new_pos);
            tasks.push((
                target_id,
                FusedPostWaveTask {
                    index_updates: Vec::new(),
                    recognition_ops: Vec::new(),
                    edge_queries: Vec::new(),
                },
            ));
            new_pos
        };
        Some(&mut tasks[pos].1)
    }

    /// Execute one neuron's fused post-wave task in exact order: `index_updates` → `recognition_ops` → `get_edge_functions`.
    fn run_fused_post_wave_task(
        neuron: &mut Neuron,
        task: FusedPostWaveTask<'_>,
    ) -> (Vec<(ActivationId, ObservationId)>, Vec<(usize, Vec<NeuronId>)>) {

        // Update lookup indexes first so `get_edge_functions` sees freshly registered functions immediately.
        if !task.index_updates.is_empty() {
            neuron.apply_function_index_updates(task.index_updates);
        }
        let created = if task.recognition_ops.is_empty() {
            Vec::new()
        }
        else {
            neuron.apply_recognition_ops(task.recognition_ops)
        };
        let edge_hits = if task.edge_queries.is_empty() {
            Vec::new()
        }
        else {
            neuron.get_edge_functions(&task.edge_queries)
        };
        (created, edge_hits)
    }

    /// Flatten per-neuron fused post-wave outputs into `(created_observations, edge_functions)`.
    fn unpack_fused_post_wave_outputs(
        outputs: Vec<(Vec<(ActivationId, ObservationId)>, Vec<(usize, Vec<NeuronId>)>)>,
    ) -> (Vec<(ActivationId, ObservationId)>, Vec<(usize, Vec<NeuronId>)>) {

        // Collect all newly created observation IDs and Hop-1 edge-function hits.
        let mut created = Vec::new();
        let mut edge_functions = Vec::new();
        for (neuron_created, hits) in outputs {
            created.extend(neuron_created);
            edge_functions.extend(hits);
        }
        (created, edge_functions)
    }

    /// Hop 1: get potential matching functions for each edge from each `top_a` neuron's `function_index`,
    /// optionally piggybacking each visited neuron's `used_by` parent IDs into `used_by_out`.
    fn get_edge_functions(
        &mut self,
        edges: &[&Edge],
        used_by_out: Option<&mut FxHashMap<NeuronId, Vec<NeuronId>>>,
    ) -> Vec<(usize, Vec<NeuronId>)> {

        // Build per-`top_a` queries and execute them in parallel inside each `top_a` neuron's owning column.
        let queries = Self::get_edges_queries(edges);
        let collect_used_by = used_by_out.is_some();
        let results = self.dispatch(queries, |neuron, neuron_queries| {
            let hits = neuron.get_edge_functions(&neuron_queries);
            let parents = if collect_used_by { Some((neuron.id, neuron.used_by_parent_ids())) } else { None };
            (hits, parents)
        });

        // Record piggybacked `used_by` parent lists and flatten all `(edge_idx, interneuron_ids)` hits.
        Self::unpack_edge_function_results(results, used_by_out)
    }

    /// Unpack Hop 1 responses, storing any piggybacked `used_by` lists into `used_by_out` and flattening hits.
    fn unpack_edge_function_results(
        results: Vec<(Vec<(usize, Vec<NeuronId>)>, Option<(NeuronId, Vec<NeuronId>)>)>,
        mut used_by_out: Option<&mut FxHashMap<NeuronId, Vec<NeuronId>>>,
    ) -> Vec<(usize, Vec<NeuronId>)> {

        // Collect all edge-function hits while filing each visited neuron's `used_by` parents.
        let mut flattened = Vec::new();
        for (hits, maybe_parents) in results {
            flattened.extend(hits);
            if let (Some(map), Some((neuron_id, parents))) = (used_by_out.as_deref_mut(), maybe_parents) {
                map.entry(neuron_id).or_insert(parents);
            }
        }
        flattened
    }

    /// Group each edge into a `(edge_idx, top_b_neuron_id, &edge.offset)` query bucketed under
    /// its `top_a` apex neuron so Hop 1 can query each `top_a` neuron once in parallel.
    fn get_edges_queries<'a>(edges: &'a [&'a Edge]) -> Vec<(NeuronId, Vec<(usize, NeuronId, &'a Offset)>)> {

        // Hold one `(top_a_neuron_id, queries)` entry per distinct `top_a` neuron, indexed by `bucket_index`.
        let mut grouped: Vec<(NeuronId, Vec<(usize, NeuronId, &'a Offset)>)> = Vec::new();
        let mut bucket_index: FxHashMap<NeuronId, usize> = FxHashMap::default();

        // Walk every edge and file its `(edge_idx, top_b, offset)` query under its `top_a` neuron.
        for (edge_idx, edge) in edges.iter().enumerate() {

            // Read the apex (top) activation on both ends of the edge; skip edges with empty stacks.
            let (Some(top_a), Some(top_b)) = (edge.a_stack.last(), edge.b_stack.last()) else { continue; };
            let query = (edge_idx, top_b.neuron_id, &edge.offset);

            // Append `query` to `top_a`'s existing bucket, or start a new bucket for `top_a`.
            if let Some(&idx) = bucket_index.get(&top_a.neuron_id) {
                grouped[idx].1.push(query);
            }
            else {
                bucket_index.insert(top_a.neuron_id, grouped.len());
                grouped.push((top_a.neuron_id, vec![query]));
            }
        }
        grouped
    }

    /// Hop 2: match each edge against the relations of its potential interneurons' `Function` definitions,
    /// returning non-empty `FunctionMatches` ordered deterministically by `interneuron_id`.
    pub(crate) fn match_edge_relations(
        &mut self,
        edges: &[&Edge],
        edge_functions: Vec<(usize, Vec<NeuronId>)>,
    ) -> Vec<FunctionMatches> {

        // Build per-interneuron edge queries sorted deterministically by `interneuron_id`.
        let queries = self.get_interneuron_queries(edge_functions);
        if queries.is_empty() { return Vec::new(); }

        // Execute the queries in parallel inside each interneuron's owning column and keep non-empty hits.
        let results = self.dispatch(queries, |neuron, edge_indices| {
            neuron.match_edge_relations(edges, &edge_indices)
        });
        results.into_iter().flatten().collect()
    }

    /// Invert `(edge_idx, interneuron_ids)` hits into `(interneuron_id, edge_indices)` queries for Hop 2,
    /// keeping only living interneurons and sorting by `interneuron_id` for thread-independent determinism.
    pub(crate) fn get_interneuron_queries(
        &self,
        edge_functions: Vec<(usize, Vec<NeuronId>)>,
    ) -> Vec<(NeuronId, Vec<usize>)> {

        // Bucket edge indices under each living interneuron that might match them.
        let mut by_interneuron: FxHashMap<NeuronId, Vec<usize>> = FxHashMap::default();
        let pairs = edge_functions
            .into_iter()
            .flat_map(|(edge_idx, ids)| ids.into_iter().map(move |id| (id, edge_idx)));
        for (interneuron_id, edge_idx) in pairs {
            if self.registry.is_alive(interneuron_id) {
                by_interneuron.entry(interneuron_id).or_default().push(edge_idx);
            }
        }

        // Sort queries by `interneuron_id` so Hop-2 output order never depends on thread scheduling.
        let mut queries: Vec<(NeuronId, Vec<usize>)> = by_interneuron.into_iter().collect();
        queries.sort_unstable_by_key(|&(interneuron_id, _)| interneuron_id);
        queries
    }
}
