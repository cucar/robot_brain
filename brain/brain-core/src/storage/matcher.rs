/// Stateless edge-to-relation matching on `Thalamus` (zero `Board` dependency).

use super::thalamus::Thalamus;
use crate::core::Offset;
use crate::types::*;

impl Thalamus {
    /// Match full endpoint stacks `(end_a, end_b, offset)` against all indexed functions
    /// (or only `only_interneuron_id`), returning all matching full-stack `RelationMatch`es.
    ///
    /// Because `register_interneuron_indexes` indexes every relation bidirectionally on both
    /// endpoints, querying `top_a`'s `function_index` at `(top_b, offset)` finds every function
    /// that can match in either orientation without allocating or deduplicating a candidate list.
    pub fn match_edge_stacks<F: StackFrame>(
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
        let Some(def) = self.def_of(interneuron_id) else {
            return;
        };
        if def.is_empty() {
            return;
        }

        // Test every relation of `def` in both forward (`a -> b`) and reversed (`b -> a`) orientations.
        for (relation_idx, relation) in def.relations.iter().enumerate() {
            if let Some(error) = relation.match_oriented(end_a, end_b, offset) {
                out.push(def.build_relation_match(interneuron_id, relation_idx, true, error, None));
            }
            if let Some(error) = relation.match_oriented(end_b, end_a, negated_offset) {
                out.push(def.build_relation_match(interneuron_id, relation_idx, false, error, None));
            }
        }
    }

    /// Match one Call's sliced stack layer `(call_stack, other_stack, call_to_other_offset)` against
    /// the relations of `interneuron_id` adjacent to `call_phase`, appending matches into `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn match_call_layer<F: StackFrame>(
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
        let Some(def) = self.def_of(interneuron_id) else {
            return;
        };
        if def.is_empty() {
            return;
        }
        let Some(bead_idx) = def.find_phase_idx(call_phase) else {
            return;
        };
        let extend_call = Some((call_id, call_phase, call_step, call_on_a));

        // Test the forward relation leaving `bead_idx` (`call -> other`, `+offset`).
        let forward_match = def.adjacent_relation_idx(bead_idx, true).and_then(|relation_idx| {
            let error = def.relations[relation_idx].match_oriented(call_stack, other_stack, call_to_other_offset)?;
            Some(def.build_relation_match(interneuron_id, relation_idx, true, error, extend_call))
        });
        if let Some(relation_match) = forward_match {
            out.push(relation_match);
        }

        // Test the backward relation entering `bead_idx` (`other -> call`, `-offset`) for non-advancing functions.
        if def.is_advancing_cycle() {
            return;
        }
        let backward_match = def.adjacent_relation_idx(bead_idx, false).and_then(|relation_idx| {
            let error = def.relations[relation_idx].match_oriented(
                other_stack,
                call_stack,
                &call_to_other_offset.negated(),
            )?;
            Some(def.build_relation_match(interneuron_id, relation_idx, false, error, extend_call))
        });
        if let Some(relation_match) = backward_match {
            out.push(relation_match);
        }
    }
}
