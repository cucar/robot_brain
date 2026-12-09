use serde::{Deserialize, Serialize};

use crate::board::ActivationState;
use crate::core::{EdgeSnapshot, Offset};
use crate::types::*;

/// First-class active `Edge` on the `Board` (D34, D55).
///
/// Born once per adjacent base pair `{base_a, base_b}` with fixed direction-only `offset ∈ {-1, 0, +1}^d`.
/// Lifted in place as Calls cover its ends; leaves the board immediately when covered or absorbed.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Edge {
    pub id: EdgeId,
    pub base_a: ActivationId,
    pub base_b: ActivationId,
    pub offset: Offset,
    pub end_a: Vec<ActivationState>,
    pub end_b: Vec<ActivationState>,
}

impl Edge {
    #[inline]
    pub fn top_a(&self) -> &ActivationState {
        self.end_a.last().expect("Edge.end_a non-empty")
    }

    #[inline]
    pub fn top_b(&self) -> &ActivationState {
        self.end_b.last().expect("Edge.end_b non-empty")
    }

    /// Snapshot oriented as stored (`end_a -> end_b`, `+offset`).
    pub fn snapshot(&self) -> EdgeSnapshot {
        EdgeSnapshot {
            edge_id: self.id,
            offset: self.offset.clone(),
            end_a: self.end_a.iter().map(ActivationState::to_neuron_state).collect(),
            end_b: self.end_b.iter().map(ActivationState::to_neuron_state).collect(),
        }
    }

    /// Snapshot oriented outward from `act` (`end_a.top.act == act`).
    /// Returns `None` if neither top end is `act`.
    pub fn snapshot_from(&self, act: ActivationId) -> Option<EdgeSnapshot> {
        if self.top_a().activation_id == act {
            Some(self.snapshot())
        } else if self.top_b().activation_id == act {
            Some(self.snapshot().reversed())
        } else {
            None
        }
    }
}
