/// Stateless edge-to-relation matching on `Thalamus` (zero `Board` dependency).

use super::thalamus::Thalamus;
use crate::core::Offset;
use crate::dictionary::{match_oriented, FuncDef};
use crate::types::*;

/// Build one `RelationMatch` from `def`'s relation at `relation_idx`.
fn build_relation_match(
    interneuron_id: NeuronId,
    def: &FuncDef,
    relation_idx: usize,
    forward: bool,
    error: f32,
    extend_call: Option<(ActivationId, PhaseId, u32, bool)>,
) -> RelationMatch {

    // Extract relation ID, endpoint phases, and function topology flags into a `Copy` match record.
    let (phase_a, phase_b) = def.relation_phases(relation_idx);
    RelationMatch {
        interneuron_id,
        relation_id: def.relations[relation_idx].relation_id,
        relation_idx: relation_idx as u16,
        relation_count: def.relations.len() as u16,
        phase_a,
        phase_b,
        is_cycle: def.is_cycle,
        is_closed_shape: def.is_closed_shape,
        forward,
        error,
        extend_call,
    }
}

/// Next relation index adjacent to `bead_idx` in `going_forward` direction, if one exists.
fn adjacent_relation_idx(def: &FuncDef, bead_idx: usize, going_forward: bool) -> Option<usize> {

    // Forward leaves `bead_idx` via `relations[bead_idx]`; backward enters `bead_idx` via `relations[prev]`.
    let k = def.relations.len();
    if going_forward && !def.is_cycle && bead_idx >= k {
        return None;
    }
    if going_forward {
        return Some(bead_idx);
    }
    if bead_idx > 0 {
        return Some(bead_idx - 1);
    }
    if def.is_cycle {
        return Some(k - 1);
    }
    None
}

impl Thalamus {
    /// Collect sorted, deduplicated function interneurons indexed for `(top_a, top_b, offset)` in
    /// either orientation, or `[only_id]` when restricted to a single interneuron.
    fn collect_indexed_functions(
        &self,
        top_a_id: NeuronId,
        top_b_id: NeuronId,
        offset: &Offset,
        negated_offset: &Offset,
        only_interneuron_id: Option<NeuronId>,
    ) -> Vec<NeuronId> {

        // Short-circuit when matching only a single newly created or updated interneuron.
        if let Some(only_id) = only_interneuron_id {
            return vec![only_id];
        }

        // Gather indexed functions from both top endpoint neurons in opposite directions.
        let mut function_ids = Vec::new();
        if let Some(list) = self
            .neuron(top_a_id)
            .and_then(|neuron| neuron.function_index.get(&(top_b_id, offset.clone())))
        {
            function_ids.extend(list.iter().copied());
        }
        if let Some(list) = self
            .neuron(top_b_id)
            .and_then(|neuron| neuron.function_index.get(&(top_a_id, negated_offset.clone())))
        {
            function_ids.extend(list.iter().copied());
        }
        function_ids.sort_unstable();
        function_ids.dedup();
        function_ids
    }

    /// Append all full-stack forward and reversed relation matches of `interneuron_id` against
    /// `(end_a, end_b, offset)` into `out`.
    fn match_interneuron_stacks(
        &self,
        interneuron_id: NeuronId,
        end_a: &[NeuronState],
        end_b: &[NeuronState],
        offset: &Offset,
        negated_offset: &Offset,
        out: &mut Vec<RelationMatch>,
    ) {

        // Require a living interneuron holding a non-empty `FuncDef`.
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
            if let Some(error) = match_oriented(relation, end_a, end_b, offset) {
                out.push(build_relation_match(interneuron_id, def, relation_idx, true, error, None));
            }
            if let Some(error) = match_oriented(relation, end_b, end_a, negated_offset) {
                out.push(build_relation_match(interneuron_id, def, relation_idx, false, error, None));
            }
        }
    }

    /// Match full endpoint stacks `(end_a, end_b, offset)` against all indexed functions
    /// (or only `only_interneuron_id`), returning all matching full-stack `RelationMatch`es.
    pub fn match_edge_stacks(
        &self,
        end_a: &[NeuronState],
        end_b: &[NeuronState],
        offset: &Offset,
        only_interneuron_id: Option<NeuronId>,
    ) -> Vec<RelationMatch> {

        // Require non-empty stacks and gather candidate interneurons from `function_index`.
        let (Some(top_a), Some(top_b)) = (end_a.last(), end_b.last()) else {
            return Vec::new();
        };
        let negated_offset = offset.negated();
        let function_ids = self.collect_indexed_functions(
            top_a.neuron_id,
            top_b.neuron_id,
            offset,
            &negated_offset,
            only_interneuron_id,
        );

        // Match each candidate interneuron's relations against both orientations of `(end_a, end_b)`.
        let mut matches = Vec::new();
        for interneuron_id in function_ids {
            self.match_interneuron_stacks(interneuron_id, end_a, end_b, offset, &negated_offset, &mut matches);
        }
        matches
    }

    /// Match one Call's sliced stack layer `(call_stack, other_stack, call_to_other_offset)` against
    /// the relations of `interneuron_id` adjacent to `call_phase`, appending matches into `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn match_call_layer(
        &self,
        interneuron_id: NeuronId,
        call_id: ActivationId,
        call_phase: PhaseId,
        call_step: u32,
        call_on_a: bool,
        call_stack: &[NeuronState],
        other_stack: &[NeuronState],
        call_to_other_offset: &Offset,
        out: &mut Vec<RelationMatch>,
    ) {

        // Locate `call_phase` inside `interneuron_id`'s live `FuncDef`.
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
        let forward_match = adjacent_relation_idx(def, bead_idx, true).and_then(|relation_idx| {
            let error = match_oriented(&def.relations[relation_idx], call_stack, other_stack, call_to_other_offset)?;
            Some(build_relation_match(interneuron_id, def, relation_idx, true, error, extend_call))
        });
        if let Some(relation_match) = forward_match {
            out.push(relation_match);
        }

        // Test the backward relation entering `bead_idx` (`other -> call`, `-offset`) for non-advancing functions.
        if def.is_advancing_cycle() {
            return;
        }
        let backward_match = adjacent_relation_idx(def, bead_idx, false).and_then(|relation_idx| {
            let error = match_oriented(
                &def.relations[relation_idx],
                other_stack,
                call_stack,
                &call_to_other_offset.negated(),
            )?;
            Some(build_relation_match(interneuron_id, def, relation_idx, false, error, extend_call))
        });
        if let Some(relation_match) = backward_match {
            out.push(relation_match);
        }
    }
}
