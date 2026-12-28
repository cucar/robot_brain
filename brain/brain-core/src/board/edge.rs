use crate::board::{ActivationStack, ActivationState};
use crate::core::{EdgeSnapshot, Offset};
use crate::dictionary::Function;
use crate::types::*;

/// First-class active `Edge` on the `Board`.
///
/// Born once per adjacent base pair `{base_a, base_b}` with fixed direction-only `offset ∈ {-1, 0, +1}^d`.
/// Lifted in place as Calls cover its ends; leaves the board immediately when covered or absorbed.
#[derive(Clone, Debug)]
pub struct Edge {
    pub id: EdgeId,
    pub a_base_activation_id: ActivationId,
    pub b_base_activation_id: ActivationId,
    pub offset: Offset,
    pub a_stack: ActivationStack,
    pub b_stack: ActivationStack,
    /// Full-stack relations currently matched by this edge.
    pub relation_matches: Vec<RelationMatch>,
}

impl Edge {
    /// Topmost `ActivationState` frame on `a_stack`.
    #[inline]
    pub fn top_a(&self) -> &ActivationState {
        self.a_stack.top()
    }

    /// Topmost `ActivationState` frame on `b_stack`.
    #[inline]
    pub fn top_b(&self) -> &ActivationState {
        self.b_stack.top()
    }

    /// Snapshot oriented as stored (`end_a -> end_b`, `+offset`).
    pub fn snapshot(&self) -> EdgeSnapshot {

        // Project both live activation stacks into abstract `NeuronStack`s.
        EdgeSnapshot {
            edge_id: self.id,
            offset: self.offset.clone(),
            end_a: self.a_stack.to_neuron_stack(),
            end_b: self.b_stack.to_neuron_stack(),
        }
    }

    /// Snapshot oriented outward from `activation_id`, slicing its end at its own stack level so
    /// covered activations see the edge without covering parents above them.
    /// Returns `None` if neither stack contains `activation_id`.
    pub fn snapshot_from(&self, activation_id: ActivationId) -> Option<EdgeSnapshot> {

        // Orient forward when `activation_id` sits on `a_stack`.
        if let Some(index) = self.a_stack.position_of_activation(activation_id) {
            return Some(EdgeSnapshot {
                edge_id: self.id,
                offset: self.offset.clone(),
                end_a: self.a_stack.to_neuron_stack_up_to(index),
                end_b: self.b_stack.to_neuron_stack(),
            });
        }

        // Orient reversed when `activation_id` sits on `b_stack`.
        let index = self.b_stack.position_of_activation(activation_id)?;
        Some(EdgeSnapshot {
            edge_id: self.id,
            offset: self.offset.negated(),
            end_a: self.b_stack.to_neuron_stack_up_to(index),
            end_b: self.a_stack.to_neuron_stack(),
        })
    }

    /// Extract `(call_state, call_stack, neighbor_stack, call_to_neighbor_offset, neighbor_id)` if `call_id`
    /// sits at lifted layer `idx >= 1` in `a_stack` or `b_stack`.
    pub fn slice_for_call(
        &self,
        call_id: ActivationId,
    ) -> Option<(ActivationState, &[ActivationState], &[ActivationState], Offset, ActivationId)> {

        // Check `a_stack` (`idx >= 1`) first for `call_id`.
        if let Some(idx) = self.a_stack.position_of_activation(call_id).filter(|&i| i >= 1) {
            return Some((
                self.a_stack[idx],
                &self.a_stack[..idx],
                self.b_stack.as_slice(),
                self.offset.clone(),
                self.top_b().activation_id,
            ));
        }

        // Mirror onto `b_stack` (`idx >= 1`) with negated offset.
        let idx = self.b_stack.position_of_activation(call_id).filter(|&i| i >= 1)?;
        Some((
            self.b_stack[idx],
            &self.b_stack[..idx],
            self.a_stack.as_slice(),
            self.offset.negated(),
            self.top_a().activation_id,
        ))
    }

    /// Match this edge along `(interneuron_id, target_relation_idx, going_forward)` using stored full-stack matches.
    pub fn match_step(
        &self,
        from_activation_id: ActivationId,
        interneuron_id: NeuronId,
        target_relation_idx: u16,
        going_forward: bool,
        function: &Function,
    ) -> Option<(ActivationId, RelationId, PhaseId, f32)> {

        // Determine which stored endpoint of this edge holds `from_activation_id`.
        let top_a = self.top_a().activation_id;
        let top_b = self.top_b().activation_id;
        let on_a = top_a == from_activation_id;
        if !on_a && top_b != from_activation_id {
            return None;
        }
        let other_activation_id = if on_a { top_b } else { top_a };

        // Scan `relation_matches` for the lowest-error full-stack match in the requested direction.
        let (phase_a, phase_b) = function.relation_phases(target_relation_idx as usize);
        let next_phase = if going_forward { phase_b } else { phase_a };
        let mut best: Option<(RelationId, f32)> = None;
        for relation_match in &self.relation_matches {
            let is_target = relation_match.interneuron_id == interneuron_id
                && relation_match.relation_idx == target_relation_idx
                && ((relation_match.forward == going_forward) == on_a);
            if !is_target {
                continue;
            }
            if best.map_or(true, |(_, best_err)| relation_match.error < best_err - 1e-6) {
                best = Some((relation_match.relation_id, relation_match.error));
            }
        }
        best.map(|(relation_id, error)| (other_activation_id, relation_id, next_phase, error))
    }

    /// Match this edge directly between already-placed `u_activation_id` and `v_activation_id` for
    /// `(interneuron_id, target_relation_idx)` using stored full-stack matches.
    pub fn match_between(
        &self,
        u_activation_id: ActivationId,
        v_activation_id: ActivationId,
        interneuron_id: NeuronId,
        target_relation_idx: u16,
    ) -> Option<(RelationId, f32)> {

        // Require top endpoints to connect `u_activation_id` and `v_activation_id` in either order.
        let top_a = self.top_a().activation_id;
        let top_b = self.top_b().activation_id;
        let forward_order = top_a == u_activation_id && top_b == v_activation_id;
        let reverse_order = top_b == u_activation_id && top_a == v_activation_id;
        if !forward_order && !reverse_order {
            return None;
        }

        // Find the lowest-error matching full-stack `RelationMatch` oriented `u -> v`.
        let mut best: Option<(RelationId, f32)> = None;
        for relation_match in &self.relation_matches {
            let is_target = relation_match.interneuron_id == interneuron_id
                && relation_match.relation_idx == target_relation_idx
                && (relation_match.forward == forward_order);
            if !is_target {
                continue;
            }
            if best.map_or(true, |(_, best_err)| relation_match.error < best_err - 1e-6) {
                best = Some((relation_match.relation_id, relation_match.error));
            }
        }
        best
    }
}
