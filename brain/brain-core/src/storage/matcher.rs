/// Parallel 2-hop edge-to-relation matching on `Thalamus` routed through `Region -> Column -> Neuron`.
///
/// Hop 1 (`get_edge_functions`): query each edge's `top_a` neuron in parallel for potential matching
/// functions from its local `function_index`.
/// Hop 2 (`match_edge_relations`): query each potential interneuron in parallel to match those edges
/// against its own `Function` relations, then collect the matched relations back into edge order.

use std::sync::Arc;

use rustc_hash::FxHashMap;

use super::thalamus::Thalamus;
use crate::board::Edge;
use crate::core::Offset;
use crate::dictionary::Function;
use crate::types::*;

impl Thalamus {
    /// Match every edge in `edges` against `Thalamus` in two parallel neuron-local hops,
    /// returning `RelationMatch`es in the exact input order of `edges`.
    pub fn match_edges(
        &self,
        edges: &[&Edge],
        only_interneuron_id: Option<NeuronId>,
    ) -> Vec<(EdgeId, Vec<RelationMatch>)> {

        // Short-circuit empty edge batches.
        if edges.is_empty() { return Vec::new(); }

        // Hop 1: find potential functions for each edge (or target `only_id` directly when filtered).
        let edge_functions = match only_interneuron_id {
            Some(only_id) => self.build_single_interneuron_tasks(only_id, edges.len()),
            None => self.get_edge_functions(edges),
        };

        // Hop 2: match each edge against the relations in those interneurons' `Function` definitions.
        self.match_edge_relations(edges, edge_functions)
    }

    /// Build per-edge potential-function entries targeting `only_id` across every edge in `0..edge_count`.
    /// TODO(review): temporary path for `only_interneuron_id`; will go away after Phase 3/4.
    fn build_single_interneuron_tasks(&self, only_id: NeuronId, edge_count: usize) -> Vec<(usize, Vec<NeuronId>)> {
        if !self.registry.is_alive(only_id) { return Vec::new(); }
        (0..edge_count).map(|edge_idx| (edge_idx, vec![only_id])).collect()
    }

    /// Hop 1: get potential matching functions for each edge from each `top_a` neuron's `function_index`.
    fn get_edge_functions(&self, edges: &[&Edge]) -> Vec<(usize, Vec<NeuronId>)> {

        // Build per-`top_a` queries from `edges`.
        let queries = Self::get_edges_queries(edges);

        // Execute the queries in parallel inside each `top_a` neuron's owning column.
        let results = self.dispatch_read(queries, |neuron, neuron_queries| {
            neuron.get_edge_functions(&neuron_queries)
        });

        // Flatten all per-neuron responses into `(edge_idx, interneuron_ids)` entries.
        results.into_iter().flatten().collect()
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
    /// returning `(EdgeId, Vec<RelationMatch>)` in the exact input order of `edges`.
    fn match_edge_relations(
        &self,
        edges: &[&Edge],
        edge_functions: Vec<(usize, Vec<NeuronId>)>,
    ) -> Vec<(EdgeId, Vec<RelationMatch>)> {

        // Build per-interneuron edge queries sorted deterministically by `interneuron_id`.
        let queries = self.get_interneuron_queries(edge_functions);

        // Execute the queries in parallel inside each interneuron's owning column.
        let results = self.dispatch_read(queries, |neuron, edge_indices| {
            neuron.match_edge_relations(edges, &edge_indices)
        });

        // Organize matched relations back into input edge order.
        Self::collect_edge_relations(edges, results)
    }

    /// Invert `(edge_idx, interneuron_ids)` hits into `(interneuron_id, edge_indices)` queries for Hop 2,
    /// keeping only living interneurons and sorting by `interneuron_id` for thread-independent determinism.
    fn get_interneuron_queries(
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

    /// Collect per-interneuron `(edge_idx, RelationMatch)` results back into `edges`'s exact input order.
    fn collect_edge_relations(
        edges: &[&Edge],
        per_interneuron: Vec<Vec<(usize, RelationMatch)>>,
    ) -> Vec<(EdgeId, Vec<RelationMatch>)> {

        // Pre-allocate one output bucket per input edge and append matches in Hop-2 query order.
        let mut out: Vec<(EdgeId, Vec<RelationMatch>)> =
            edges.iter().map(|edge| (edge.id, Vec::new())).collect();
        for (edge_idx, relation_match) in per_interneuron.into_iter().flatten() {
            out[edge_idx].1.push(relation_match);
        }
        out
    }

    /// Filter active `edges` against `interneuron_id`'s current `Function` inside its owning column,
    /// returning `(current_function, non_empty_edge_matches)` for learning refresh after function mutation.
    pub fn match_interneuron_edges(
        &self,
        interneuron_id: NeuronId,
        edges: &[&Edge],
    ) -> (Option<Arc<Function>>, Vec<(EdgeId, Vec<RelationMatch>)>) {

        // Skip retired interneurons before dispatching to the owning column.
        if !self.registry.is_alive(interneuron_id) { return (None, Vec::new()); }
        let mut results = self.dispatch_read(vec![(interneuron_id, ())], |neuron, _| {
            neuron.refresh_edge_matches(edges)
        });
        results.pop().unwrap_or((None, Vec::new()))
    }
}
