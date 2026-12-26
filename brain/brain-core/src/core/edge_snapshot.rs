use serde::{Deserialize, Serialize};

use crate::core::{NeuronStack, Offset};
use crate::types::{EdgeId, NeuronId, NeuronState, PhaseId};

/// Concrete snapshot of an `Edge` saved in a neuron's `HistoryRow` (`edges` or `absorbed`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EdgeSnapshot {
    pub edge_id: EdgeId,
    pub offset: Offset,
    pub end_a: NeuronStack,
    pub end_b: NeuronStack,
}

impl EdgeSnapshot {
    /// Return the reverse reading (`end_b -> end_a`, `-offset`).
    pub fn reversed(&self) -> EdgeSnapshot {

        // Swap both endpoint stacks and negate the offset while keeping `edge_id`.
        EdgeSnapshot {
            edge_id: self.edge_id,
            offset: self.offset.negated(),
            end_a: self.end_b.clone(),
            end_b: self.end_a.clone(),
        }
    }

    /// Topmost `NeuronState` frame on `end_a`, if non-empty.
    #[inline]
    pub fn top_a(&self) -> Option<&NeuronState> {
        self.end_a.top()
    }

    /// Topmost `NeuronState` frame on `end_b`, if non-empty.
    #[inline]
    pub fn top_b(&self) -> Option<&NeuronState> {
        self.end_b.top()
    }

    /// True iff both ends are bare base stacks with zero lower Call frames.
    #[inline]
    pub fn is_base_exact(&self) -> bool {
        self.end_a.is_bare_base() && self.end_b.is_bare_base()
    }

    /// Build the `(covered_by, top_a.phase_id, top_b.neuron_id, offset)` edge index key for this snapshot.
    #[inline]
    pub fn index_key(&self, covered_by: Option<NeuronId>) -> Option<(Option<NeuronId>, PhaseId, NeuronId, Offset)> {
        let top_a = self.top_a()?;
        let top_b = self.top_b()?;
        Some((covered_by, top_a.phase_id, top_b.neuron_id, self.offset.clone()))
    }
}
