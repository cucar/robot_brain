/// Stateless batch edge-to-relation matching on `Thalamus` (zero `Board` ownership dependency).

use super::thalamus::Thalamus;
use crate::board::{ActivationState, Edge};
use crate::core::Offset;
use crate::dictionary::Function;
use crate::types::*;

impl Thalamus {
    /// Match every active edge in `edges` against `Thalamus` (either all indexed functions or `only_interneuron_id`),
    /// returning one `(edge_id, relation_matches)` pair per input edge in one coarse batch call.
    pub fn match_edges<'a>(
        &self,
        edges: impl IntoIterator<Item = &'a Edge>,
        only_interneuron_id: Option<NeuronId>,
    ) -> Vec<(EdgeId, Vec<RelationMatch>)> {

        // Match full endpoint stacks and all internal Call layers for each edge in the batch.
        let iter = edges.into_iter();
        let mut result = Vec::with_capacity(iter.size_hint().0);
        for edge in iter {
            result.push((edge.id, self.match_edge(edge, only_interneuron_id)));
        }
        result
    }

    /// Filter standing `edges` against `interneuron_id`'s live `Function` endpoints and Calls,
    /// returning only non-empty `(edge_id, relation_matches)` pairs in one coarse batch call.
    pub fn match_interneuron_edges<'a>(
        &self,
        interneuron_id: NeuronId,
        edges: impl IntoIterator<Item = &'a Edge>,
    ) -> Vec<(EdgeId, Vec<RelationMatch>)> {

        // Stop early if `interneuron_id` was retired or holds no non-empty function.
        if !self.registry.is_alive(interneuron_id) {
            return Vec::new();
        }
        let Some(function) = self.neuron(interneuron_id).and_then(|neuron| neuron.function.as_ref()) else {
            return Vec::new();
        };
        if function.is_empty() {
            return Vec::new();
        }

        // Pre-filter standing edges by Call presence or top-endpoint match before full matching.
        let mut updated = Vec::new();
        for edge in edges {
            if !Self::edge_may_match_interneuron(edge, interneuron_id, function) {
                continue;
            }
            let matches = self.match_edge(edge, Some(interneuron_id));
            if !matches.is_empty() {
                updated.push((edge.id, matches));
            }
        }
        updated
    }

    /// Fast O(d + k) pre-filter: whether `edge` carries a live Call of `interneuron_id` or its top
    /// endpoint neurons match any relation in `function` in either orientation.
    #[inline]
    fn edge_may_match_interneuron(edge: &Edge, interneuron_id: NeuronId, function: &Function) -> bool {
        edge.a_stack.contains_call(interneuron_id)
            || edge.b_stack.contains_call(interneuron_id)
            || Self::edge_matches_function_endpoints(edge, function)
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

    /// Match one active `edge`'s full stacks and internal Call layers without allocating stacks.
    fn match_edge(&self, edge: &Edge, only_interneuron_id: Option<NeuronId>) -> Vec<RelationMatch> {

        // Match full endpoint stacks directly via `ActivationState`'s `StackFrame` view.
        let mut matches = self.match_edge_stacks(&edge.a_stack, &edge.b_stack, &edge.offset, only_interneuron_id);

        // Match any Call sitting along `a_stack` (`idx >= 1`) as a live-Call extension candidate.
        if edge.a_stack.len() > 1 {
            self.match_stack_calls(
                &edge.a_stack,
                &edge.b_stack,
                &edge.offset,
                true,
                only_interneuron_id,
                &mut matches,
            );
        }

        // Mirror the Call-layer check along `b_stack` (negating the offset) when `b_stack` carries a Call.
        if edge.b_stack.len() > 1 {
            let negated_offset = edge.offset.negated();
            self.match_stack_calls(
                &edge.b_stack,
                &edge.a_stack,
                &negated_offset,
                false,
                only_interneuron_id,
                &mut matches,
            );
        }
        matches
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
    ) -> Vec<RelationMatch> {

        // Require non-empty stacks before checking `only_interneuron_id` or `function_index`.
        let (Some(raw_top_a), Some(raw_top_b)) = (end_a.last(), end_b.last()) else {
            return Vec::new();
        };
        let mut matches = Vec::new();

        // Short-circuit directly when matching a single newly created or updated interneuron.
        if let Some(only_id) = only_interneuron_id {
            let negated_offset = offset.negated();
            self.match_interneuron_stacks(only_id, end_a, end_b, offset, &negated_offset, &mut matches);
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
            self.match_interneuron_stacks(interneuron_id, end_a, end_b, offset, &negated_offset, &mut matches);
        }
        matches
    }

    /// Append all full-stack forward and reversed relation matches of `interneuron_id` against
    /// `(end_a, end_b, offset)` into `out`.
    fn match_interneuron_stacks<F: StackFrame>(
        &self,
        interneuron_id: NeuronId,
        end_a: &[F],
        end_b: &[F],
        offset: &Offset,
        negated_offset: &Offset,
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
        for (relation_idx, relation) in function.relations.iter().enumerate() {
            if let Some(error) = relation.match_oriented(end_a, end_b, offset) {
                out.push(function.build_relation_match(interneuron_id, relation_idx, true, error, None));
            }
            if let Some(error) = relation.match_oriented(end_b, end_a, negated_offset) {
                out.push(function.build_relation_match(interneuron_id, relation_idx, false, error, None));
            }
        }
    }

    /// Match every Call standing at index `>= 1` in `stack` at its sliced layer against `other_stack`.
    fn match_stack_calls(
        &self,
        stack: &[ActivationState],
        other_stack: &[ActivationState],
        call_to_other_offset: &Offset,
        call_on_a: bool,
        only_interneuron_id: Option<NeuronId>,
        out: &mut Vec<RelationMatch>,
    ) {

        // Index 0 is always a base leaf; every entry at `idx >= 1` is an interneuron Call covering `stack[..idx]`.
        for (idx, state) in stack.iter().enumerate().skip(1) {

            // When refreshing or recognizing a single interneuron, skip Calls belonging to other interneurons.
            if only_interneuron_id.is_some_and(|only| only != state.neuron_id) {
                continue;
            }

            // Test whether the Call at `idx` can extend across this edge from its sliced inner stack to `other_stack`.
            self.match_call_layer(
                state.neuron_id,
                state.activation_id,
                state.phase_id,
                state.step,
                call_on_a,
                &stack[..idx],
                other_stack,
                call_to_other_offset,
                out,
            );
        }
    }

    /// Match one Call's sliced stack layer `(call_stack, other_stack, call_to_other_offset)` against
    /// the relations of `interneuron_id` adjacent to `call_phase`, appending matches into `out`.
    #[allow(clippy::too_many_arguments)]
    fn match_call_layer<F: StackFrame>(
        &self,
        interneuron_id: NeuronId,
        call_id: ActivationId,
        call_phase: PhaseId,
        call_step: u32,
        call_on_a: bool,
        call_stack: &[F],
        other_stack: &[F],
        call_to_other_offset: &Offset,
        out: &mut Vec<RelationMatch>,
    ) {

        // Locate `call_phase` inside `interneuron_id`'s live `Function`.
        let Some(function) = self.neuron(interneuron_id).and_then(|neuron| neuron.function.as_ref()) else {
            return;
        };
        if function.is_empty() {
            return;
        }
        let Some(bead_idx) = function.find_phase_idx(call_phase) else {
            return;
        };
        let extend_call = Some((call_id, call_phase, call_step, call_on_a));

        // Test the forward relation leaving `bead_idx` (`call -> other`, `+offset`).
        let forward_match = function.adjacent_relation_idx(bead_idx, true).and_then(|relation_idx| {
            let error = function.relations[relation_idx].match_oriented(call_stack, other_stack, call_to_other_offset)?;
            Some(function.build_relation_match(interneuron_id, relation_idx, true, error, extend_call))
        });
        if let Some(relation_match) = forward_match {
            out.push(relation_match);
        }

        // Test the backward relation entering `bead_idx` (`other -> call`, `-offset`) for non-advancing functions.
        if function.is_advancing_cycle() {
            return;
        }
        let backward_match = function.adjacent_relation_idx(bead_idx, false).and_then(|relation_idx| {
            let error = function.relations[relation_idx].match_oriented(
                other_stack,
                call_stack,
                &call_to_other_offset.negated(),
            )?;
            Some(function.build_relation_match(interneuron_id, relation_idx, false, error, extend_call))
        });
        if let Some(relation_match) = backward_match {
            out.push(relation_match);
        }
    }
}
