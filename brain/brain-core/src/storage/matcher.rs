/// Stateless batch full-stack edge-to-relation matching on `Thalamus` (zero `Board` ownership dependency).

use std::sync::Arc;

use rustc_hash::FxHashMap;

use super::thalamus::Thalamus;
use crate::board::Edge;
use crate::core::Offset;
use crate::dictionary::Function;
use crate::types::*;

impl Thalamus {
    /// Match full endpoint stacks of every edge in `edges` against `Thalamus` (either all indexed functions
    /// or `only_interneuron_id`), embedding a shared `Arc<Function>` directly in every `RelationMatch`.
    pub fn match_edges<'a>(
        &self,
        edges: impl IntoIterator<Item = &'a Edge>,
        only_interneuron_id: Option<NeuronId>,
    ) -> Vec<(EdgeId, Vec<RelationMatch>)> {

        // Match full endpoint stacks per edge, sharing one `Arc<Function>` per matched interneuron within this batch.
        let iter = edges.into_iter();
        let mut edge_matches = Vec::with_capacity(iter.size_hint().0);
        let mut batch_functions: FxHashMap<NeuronId, Arc<Function>> = FxHashMap::default();
        for edge in iter {
            let matches = self.match_edge_stacks(
                &edge.a_stack,
                &edge.b_stack,
                &edge.offset,
                only_interneuron_id,
                &mut batch_functions,
            );
            edge_matches.push((edge.id, matches));
        }
        edge_matches
    }

    /// Filter standing `edges` against `interneuron_id`'s current `Function` top endpoints, returning
    /// `(current_function, non_empty_edge_matches)` in one coarse batch call.
    pub fn match_interneuron_edges<'a>(
        &self,
        interneuron_id: NeuronId,
        edges: impl IntoIterator<Item = &'a Edge>,
    ) -> (Option<Arc<Function>>, Vec<(EdgeId, Vec<RelationMatch>)>) {

        // Return empty immediately if `interneuron_id` was retired or holds no non-empty function.
        if !self.registry.is_alive(interneuron_id) {
            return (None, Vec::new());
        }
        let Some(function) = self.neuron(interneuron_id).and_then(|neuron| neuron.function.as_ref()) else {
            return (None, Vec::new());
        };
        if function.is_empty() {
            return (None, Vec::new());
        }

        // Pre-filter standing edges by top-endpoint match, sharing one `Arc<Function>` across all returned matches.
        let shared = Arc::new(function.clone());
        let mut batch_functions: FxHashMap<NeuronId, Arc<Function>> = FxHashMap::default();
        batch_functions.insert(interneuron_id, Arc::clone(&shared));
        let mut updated = Vec::new();
        for edge in edges {
            if !Self::edge_matches_function_endpoints(edge, &shared) {
                continue;
            }
            let matches = self.match_edge_stacks(
                &edge.a_stack,
                &edge.b_stack,
                &edge.offset,
                Some(interneuron_id),
                &mut batch_functions,
            );
            if !matches.is_empty() {
                updated.push((edge.id, matches));
            }
        }
        (Some(shared), updated)
    }

    /// Whether `edge`'s top endpoint neuron pair matches any relation of `function` in either orientation.
    #[inline]
    fn edge_matches_function_endpoints(edge: &Edge, function: &Function) -> bool {

        // Compare top endpoint neuron IDs in both orientations against every relation in `function`.
        let top_a_id = edge.top_a().neuron_id;
        let top_b_id = edge.top_b().neuron_id;
        function.relations.iter().any(|relation| {
            let relation_a = relation.top_a().neuron_id;
            let relation_b = relation.top_b().neuron_id;
            (top_a_id == relation_a && top_b_id == relation_b) || (top_a_id == relation_b && top_b_id == relation_a)
        })
    }

    /// Match full endpoint stacks `(end_a, end_b, offset)` against all indexed functions
    /// (or only `only_interneuron_id`), returning all matching full-stack `RelationMatch`es.
    ///
    /// Because `register_interneuron_indexes` indexes every relation bidirectionally on both
    /// endpoints, querying `top_a`'s `function_index` at `(top_b, offset)` finds every function
    /// that can match in either orientation without allocating or deduplicating a candidate list.
    fn match_edge_stacks<F: StackFrame>(
        &self,
        end_a: &[F],
        end_b: &[F],
        offset: &Offset,
        only_interneuron_id: Option<NeuronId>,
        batch_functions: &mut FxHashMap<NeuronId, Arc<Function>>,
    ) -> Vec<RelationMatch> {

        // Require non-empty stacks before checking `only_interneuron_id` or `function_index`.
        let (Some(raw_top_a), Some(raw_top_b)) = (end_a.last(), end_b.last()) else {
            return Vec::new();
        };
        let mut matches = Vec::new();

        // Short-circuit directly when matching a single newly created or updated interneuron.
        if let Some(only_id) = only_interneuron_id {
            let negated_offset = offset.negated();
            self.match_interneuron_stacks(only_id, end_a, end_b, offset, &negated_offset, batch_functions, &mut matches);
            return matches;
        }

        // Look up all deduplicated functions watching `(top_a, top_b, offset)` in either orientation.
        let top_a = raw_top_a.neuron_state();
        let top_b = raw_top_b.neuron_state();
        let Some(function_ids) = self
            .neuron(top_a.neuron_id)
            .and_then(|neuron| neuron.function_index.get(&(top_b.neuron_id, offset.clone())))
        else {
            return matches;
        };

        // Match each indexed interneuron's relations against both orientations of `(end_a, end_b)`.
        let negated_offset = offset.negated();
        for &interneuron_id in function_ids {
            self.match_interneuron_stacks(
                interneuron_id,
                end_a,
                end_b,
                offset,
                &negated_offset,
                batch_functions,
                &mut matches,
            );
        }
        matches
    }

    /// Append all full-stack forward and reversed relation matches of `interneuron_id` against
    /// `(end_a, end_b, offset)` into `out`.
    #[allow(clippy::too_many_arguments)]
    fn match_interneuron_stacks<F: StackFrame>(
        &self,
        interneuron_id: NeuronId,
        end_a: &[F],
        end_b: &[F],
        offset: &Offset,
        negated_offset: &Offset,
        batch_functions: &mut FxHashMap<NeuronId, Arc<Function>>,
        out: &mut Vec<RelationMatch>,
    ) {

        // Require a living interneuron holding a non-empty `Function`.
        if !self.registry.is_alive(interneuron_id) {
            return;
        }
        let Some(function) = self.neuron(interneuron_id).and_then(|neuron| neuron.function.as_ref()) else {
            return;
        };
        if function.is_empty() {
            return;
        }

        // Test every relation of `function` in both forward (`a -> b`) and reversed (`b -> a`) orientations.
        let mut shared_function: Option<Arc<Function>> = None;
        for (relation_idx, relation) in function.relations.iter().enumerate() {
            if let Some(error) = relation.match_oriented(end_a, end_b, offset) {
                let shared = Self::resolve_batch_function(interneuron_id, function, batch_functions, &mut shared_function);
                out.push(Function::build_relation_match(shared, interneuron_id, relation_idx, true, error));
            }
            if let Some(error) = relation.match_oriented(end_b, end_a, negated_offset) {
                let shared = Self::resolve_batch_function(interneuron_id, function, batch_functions, &mut shared_function);
                out.push(Function::build_relation_match(shared, interneuron_id, relation_idx, false, error));
            }
        }
    }

    /// Lazily resolve one shared `Arc<Function>` for `interneuron_id` within the current batch only when a match occurs.
    fn resolve_batch_function(
        interneuron_id: NeuronId,
        function: &Function,
        batch_functions: &mut FxHashMap<NeuronId, Arc<Function>>,
        local_slot: &mut Option<Arc<Function>>,
    ) -> Arc<Function> {

        // Reuse the local slot or batch map so `function.clone()` runs at most once per matched interneuron per batch.
        if let Some(existing) = local_slot.as_ref() {
            return Arc::clone(existing);
        }
        let shared = Arc::clone(
            batch_functions
                .entry(interneuron_id)
                .or_insert_with(|| Arc::new(function.clone())),
        );
        *local_slot = Some(Arc::clone(&shared));
        shared
    }
}
