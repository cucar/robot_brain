use serde::{Deserialize, Serialize};

use crate::board::ActivationState;
use crate::core::{EdgeSnapshot, Offset};
use crate::types::*;

/// First-class active `Edge` on the `Board`.
///
/// Born once per adjacent base pair `{base_a, base_b}` with fixed direction-only `offset ∈ {-1, 0, +1}^d`.
/// Lifted in place as Calls cover its ends; leaves the board immediately when covered or absorbed.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Edge {
    pub id: EdgeId,
    pub a_base_activation_id: ActivationId,
    pub b_base_activation_id: ActivationId,
    pub offset: Offset,
    pub a_stack: Vec<ActivationState>,
    pub b_stack: Vec<ActivationState>,
    /// Live relations currently matched by this edge (full-stack and Call-layer matches).
    #[serde(skip)]
    pub relation_matches: Vec<RelationMatch>,
}

impl Edge {
    #[inline]
    pub fn top_a(&self) -> &ActivationState {
        self.a_stack.last().expect("Edge.end_a non-empty")
    }

    #[inline]
    pub fn top_b(&self) -> &ActivationState {
        self.b_stack.last().expect("Edge.end_b non-empty")
    }

    /// Snapshot oriented as stored (`end_a -> end_b`, `+offset`).
    pub fn snapshot(&self) -> EdgeSnapshot {
        EdgeSnapshot {
            edge_id: self.id,
            offset: self.offset.clone(),
            end_a: self.a_stack.iter().map(ActivationState::to_neuron_state).collect(),
            end_b: self.b_stack.iter().map(ActivationState::to_neuron_state).collect(),
        }
    }

    /// Snapshot oriented outward from `activation_id`, slicing its end at its own stack level so
    /// covered activations see the edge without covering parents above them.
    /// Returns `None` if neither stack contains `activation_id`.
    pub fn snapshot_from(&self, activation_id: ActivationId) -> Option<EdgeSnapshot> {
        if let Some(i) = self.a_stack.iter().position(|f| f.activation_id == activation_id) {
            Some(EdgeSnapshot {
                edge_id: self.id,
                offset: self.offset.clone(),
                end_a: self.a_stack[..=i].iter().map(ActivationState::to_neuron_state).collect(),
                end_b: self.b_stack.iter().map(ActivationState::to_neuron_state).collect(),
            })
        } else if let Some(i) = self.b_stack.iter().position(|f| f.activation_id == activation_id) {
            Some(EdgeSnapshot {
                edge_id: self.id,
                offset: self.offset.negated(),
                end_a: self.b_stack[..=i].iter().map(ActivationState::to_neuron_state).collect(),
                end_b: self.a_stack.iter().map(ActivationState::to_neuron_state).collect(),
            })
        } else {
            None
        }
    }
}
