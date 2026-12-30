use crate::board::{ActivationStack, ActivationState};
use crate::core::{EdgeSnapshot, Offset};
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
}
