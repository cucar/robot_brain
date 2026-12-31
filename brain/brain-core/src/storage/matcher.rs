/// Parallel 2-hop edge-to-relation matching on `Thalamus` routed through `Region -> Column -> Neuron`.
///
/// Hop 1 (`get_edge_functions`): query each edge's `top_a` neuron in parallel for potential matching
/// functions from its local `function_index` (and piggyback `used_by` parent IDs during recognition).
/// Hop 2 (`match_edge_relations`): query each potential interneuron in parallel to match those edges
/// against its own `Function` relations (and piggyback `Leave`/`Cut-Split`/`Inline-Merge` local scans
/// on newly discovered `used_by` parents during recognition).

use rustc_hash::{FxHashMap, FxHashSet};

use super::thalamus::Thalamus;
use crate::board::Edge;
use crate::core::Offset;
use crate::storage::{IndexDelta, Neuron, PreScannedCandidate, RecognitionOp};
use crate::types::*;

/// Per-neuron payload for the fused `index_deltas` + `RecognitionOp`s + `get_edge_functions` op.
struct FusedPostWaveTask<'a> {
    index_deltas: Vec<IndexDelta>,
    recognition_ops: Vec<RecognitionOp>,
    edge_queries: Vec<(usize, NeuronId, &'a Offset)>,
}

/// Per-interneuron payload executed inside recognition Hop 2 (`match_edge_relations` + pre-scan).
struct RecognitionHop2Task {
    edge_indices: Vec<usize>,
    collect_pre_scan: bool,
}

impl Thalamus {
    /// Match every edge in `edges` against `Thalamus` in two parallel neuron-local hops,
    /// returning full-stack matches already grouped per matched interneuron (sorted by `interneuron_id`).
    pub fn match_edges(&mut self, edges: &[&Edge]) -> Vec<FunctionMatches> {

        // Short-circuit empty edge batches, then run Hop 1 followed by Hop 2.
        if edges.is_empty() { return Vec::new(); }
        let edge_functions = self.get_edge_functions(edges);
        self.match_edge_relations(edges, edge_functions)
    }

    /// Match every edge in `edges` for `recognize_frame` in two parallel hops:
    /// - Hop 1 piggybacks `used_by` parent IDs from visited `top_a` neurons into `used_by_out`.
    /// - Hop 2 (when Hop 1 finds edge matches) piggybacks `Leave`/`Cut-Split`/`Inline-Merge` local
    ///   scans on newly discovered `used_by` parents into `pre_scans_out` at 0 extra ops.
    pub fn match_edges_for_recognition(
        &mut self,
        edges: &[&Edge],
        used_by_out: &mut FxHashMap<NeuronId, Vec<NeuronId>>,
        pre_scans_out: &mut FxHashMap<NeuronId, PreScannedCandidate>,
    ) -> Vec<FunctionMatches> {

        // Short-circuit empty edge batches.
        if edges.is_empty() { return Vec::new(); }

        // Hop 1: find potential functions for each edge while piggybacking `used_by` parent IDs.
        let (edge_functions, new_parents) = self.get_edge_functions_for_recognition(edges, used_by_out, pre_scans_out);
        if edge_functions.is_empty() { return Vec::new(); }

        // Hop 2: match candidate relations while piggybacking local scans on `new_parents`.
        self.match_edge_relations_and_pre_scan(edges, edge_functions, new_parents, pre_scans_out)
    }

    /// Fused Op 1 for post-learning re-recognition (`Create`, `Join`, `Inline-Merge`): executes
    /// `raw_index_deltas`, `recognition_ops`, and Hop-1 `get_edge_functions` on `lifted_edges` in
    /// one single parallel `dispatch` op.
    pub(crate) fn apply_deltas_ops_and_get_edge_functions(
        &mut self,
        raw_index_deltas: Vec<(NeuronId, IndexDelta)>,
        recognition_ops: Vec<(NeuronId, RecognitionOp)>,
        lifted_edges: &[&Edge],
    ) -> (Vec<(ActivationId, ObservationId)>, Vec<(usize, Vec<NeuronId>)>) {

        // Bucket all three workloads per target neuron and execute in one parallel op.
        let tasks = self.group_fused_post_wave_tasks(raw_index_deltas, recognition_ops, lifted_edges);
        if tasks.is_empty() { return (Vec::new(), Vec::new()); }
        let outputs = self.dispatch(tasks, |neuron, task| Self::run_fused_post_wave_task(neuron, task));
        Self::unpack_fused_post_wave_outputs(outputs)
    }

    /// Bucket `raw_index_deltas`, `recognition_ops`, and `lifted_edges` Hop-1 queries by owning neuron.
    fn group_fused_post_wave_tasks<'a>(
        &self,
        raw_index_deltas: Vec<(NeuronId, IndexDelta)>,
        recognition_ops: Vec<(NeuronId, RecognitionOp)>,
        lifted_edges: &'a [&'a Edge],
    ) -> Vec<(NeuronId, FusedPostWaveTask<'a>)> {

        // Seed buckets with grouped `index_deltas`, then attach `recognition_ops` and `lifted_edges` queries.
        let (mut tasks, mut index_of) = self.seed_fused_delta_buckets(raw_index_deltas);
        self.attach_fused_recognition_ops(recognition_ops, &mut tasks, &mut index_of);
        self.attach_fused_edge_queries(lifted_edges, &mut tasks, &mut index_of);
        tasks
    }

    /// Seed `FusedPostWaveTask` buckets from grouped `raw_index_deltas`.
    fn seed_fused_delta_buckets<'a>(
        &self,
        raw_index_deltas: Vec<(NeuronId, IndexDelta)>,
    ) -> (Vec<(NeuronId, FusedPostWaveTask<'a>)>, FxHashMap<NeuronId, usize>) {

        // Convert grouped deltas into initial per-neuron tasks indexed by `NeuronId`.
        let grouped = self.group_index_deltas(raw_index_deltas);
        let mut tasks = Vec::with_capacity(grouped.len());
        let mut index_of = FxHashMap::default();
        for (target_id, index_deltas) in grouped {
            index_of.insert(target_id, tasks.len());
            tasks.push((
                target_id,
                FusedPostWaveTask { index_deltas, recognition_ops: Vec::new(), edge_queries: Vec::new() },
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
                    index_deltas: Vec::new(),
                    recognition_ops: Vec::new(),
                    edge_queries: Vec::new(),
                },
            ));
            new_pos
        };
        Some(&mut tasks[pos].1)
    }

    /// Execute one neuron's fused post-wave task in exact order: `index_deltas` → `recognition_ops` → `get_edge_functions`.
    fn run_fused_post_wave_task(
        neuron: &mut Neuron,
        task: FusedPostWaveTask<'_>,
    ) -> (Vec<(ActivationId, ObservationId)>, Vec<(usize, Vec<NeuronId>)>) {

        // Update reverse indexes first so `get_edge_functions` sees freshly registered functions immediately.
        if !task.index_deltas.is_empty() {
            neuron.apply_index_deltas(task.index_deltas);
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

    /// Hop 1 (plain): get potential matching functions for each edge from each `top_a` neuron.
    fn get_edge_functions(&mut self, edges: &[&Edge]) -> Vec<(usize, Vec<NeuronId>)> {

        // Build per-`top_a` queries, dispatch in parallel, and flatten `(edge_idx, interneuron_ids)` hits.
        let queries = Self::get_edges_queries(edges);
        self.dispatch(queries, |neuron, neuron_queries| neuron.get_edge_functions(&neuron_queries))
            .into_iter()
            .flatten()
            .collect()
    }

    /// Hop 1 (recognition): query each `top_a` neuron for matching functions and its `used_by` list,
    /// returning `(edge_functions, newly_discovered_unscanned_parents)`.
    fn get_edge_functions_for_recognition(
        &mut self,
        edges: &[&Edge],
        used_by_out: &mut FxHashMap<NeuronId, Vec<NeuronId>>,
        pre_scans_out: &FxHashMap<NeuronId, PreScannedCandidate>,
    ) -> (Vec<(usize, Vec<NeuronId>)>, Vec<NeuronId>) {

        // Dispatch Hop 1 across every `top_a` neuron, piggybacking `used_by_parent_ids()`.
        let queries = Self::get_edges_queries(edges);
        let results = self.dispatch(queries, |neuron, neuron_queries| {
            (neuron.get_edge_functions(&neuron_queries), neuron.id, neuron.used_by_parent_ids())
        });
        self.unpack_recognition_hop1_results(results, used_by_out, pre_scans_out)
    }

    /// Unpack Hop-1 recognition responses, filing `used_by` lists and collecting newly discovered
    /// living parent IDs that have not been pre-scanned yet.
    fn unpack_recognition_hop1_results(
        &self,
        results: Vec<(Vec<(usize, Vec<NeuronId>)>, NeuronId, Vec<NeuronId>)>,
        used_by_out: &mut FxHashMap<NeuronId, Vec<NeuronId>>,
        pre_scans_out: &FxHashMap<NeuronId, PreScannedCandidate>,
    ) -> (Vec<(usize, Vec<NeuronId>)>, Vec<NeuronId>) {

        // Flatten edge hits, store `used_by` per visited neuron, and deduplicate unscanned parents.
        let mut flattened = Vec::new();
        let mut seen_new: FxHashSet<NeuronId> = FxHashSet::default();
        let mut new_parents = Vec::new();
        for (hits, neuron_id, parents) in results {
            flattened.extend(hits);
            self.collect_unscanned_parents(&parents, pre_scans_out, &mut seen_new, &mut new_parents);
            used_by_out.entry(neuron_id).or_insert(parents);
        }
        (flattened, new_parents)
    }

    /// Append living parent IDs from `parents` not already in `pre_scans_out` or `seen_new`.
    fn collect_unscanned_parents(
        &self,
        parents: &[NeuronId],
        pre_scans_out: &FxHashMap<NeuronId, PreScannedCandidate>,
        seen_new: &mut FxHashSet<NeuronId>,
        new_parents: &mut Vec<NeuronId>,
    ) {

        // Queue each living unscanned parent once for piggybacked Hop-2 local scanning.
        for &parent_id in parents {
            if !self.registry.is_alive(parent_id) || pre_scans_out.contains_key(&parent_id) { continue; }
            if seen_new.insert(parent_id) {
                new_parents.push(parent_id);
            }
        }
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

    /// Hop 2 (recognition): match each edge against potential interneurons' `Function` definitions
    /// while piggybacking `Leave`/`Cut-Split`/`Inline-Merge` local scans for `new_parents` in 1 op.
    fn match_edge_relations_and_pre_scan(
        &mut self,
        edges: &[&Edge],
        edge_functions: Vec<(usize, Vec<NeuronId>)>,
        new_parents: Vec<NeuronId>,
        pre_scans_out: &mut FxHashMap<NeuronId, PreScannedCandidate>,
    ) -> Vec<FunctionMatches> {

        // Merge edge-matching queries and `new_parents` pre-scan flags into sorted per-interneuron tasks.
        let tasks = self.build_recognition_hop2_tasks(edge_functions, new_parents);
        if tasks.is_empty() { return Vec::new(); }

        // Dispatch Hop 2 in parallel, storing pre-scans and returning matches in deterministic ID order.
        let outputs = self.dispatch(tasks, |neuron, task| {
            let matches = if task.edge_indices.is_empty() {
                None
            }
            else {
                neuron.match_edge_relations(edges, &task.edge_indices)
            };
            let pre_scan = task.collect_pre_scan.then(|| (neuron.id, neuron.pre_scan_candidate()));
            (matches, pre_scan)
        });
        Self::unpack_recognition_hop2_outputs(outputs, pre_scans_out)
    }

    /// Merge Hop-2 edge-matching buckets with `new_parents` pre-scan requests, sorted by `interneuron_id`.
    fn build_recognition_hop2_tasks(
        &self,
        edge_functions: Vec<(usize, Vec<NeuronId>)>,
        new_parents: Vec<NeuronId>,
    ) -> Vec<(NeuronId, RecognitionHop2Task)> {

        // Start from living edge-matching queries, then fold in `new_parents` pre-scan requests.
        let mut by_interneuron: FxHashMap<NeuronId, RecognitionHop2Task> = self
            .get_interneuron_queries(edge_functions)
            .into_iter()
            .map(|(id, edge_indices)| (id, RecognitionHop2Task { edge_indices, collect_pre_scan: false }))
            .collect();
        for parent_id in new_parents {
            by_interneuron
                .entry(parent_id)
                .and_modify(|task| task.collect_pre_scan = true)
                .or_insert(RecognitionHop2Task { edge_indices: Vec::new(), collect_pre_scan: true });
        }

        // Sort by `interneuron_id` so returned `FunctionMatches` order never depends on thread scheduling.
        let mut tasks: Vec<(NeuronId, RecognitionHop2Task)> = by_interneuron.into_iter().collect();
        tasks.sort_unstable_by_key(|&(interneuron_id, _)| interneuron_id);
        tasks
    }

    /// Store piggybacked Hop-2 `PreScannedCandidate`s into `pre_scans_out` and collect `FunctionMatches`.
    fn unpack_recognition_hop2_outputs(
        outputs: Vec<(Option<FunctionMatches>, Option<(NeuronId, PreScannedCandidate)>)>,
        pre_scans_out: &mut FxHashMap<NeuronId, PreScannedCandidate>,
    ) -> Vec<FunctionMatches> {

        // Preserve sorted `FunctionMatches` order while filing each pre-scanned candidate.
        let mut matches = Vec::new();
        for (maybe_match, maybe_scan) in outputs {
            if let Some(function_matches) = maybe_match {
                matches.push(function_matches);
            }
            if let Some((interneuron_id, scan)) = maybe_scan {
                pre_scans_out.insert(interneuron_id, scan);
            }
        }
        matches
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
