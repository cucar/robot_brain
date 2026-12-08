use serde::{Deserialize, Serialize};

use crate::core::{Offset, SnapFrame};
use crate::types::EdgeId;

/// Concrete snapshot of an `Edge` saved in a neuron's `HistoryRow` (`edges` or `absorbed`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EdgeSnapshot {
    pub edge_id: EdgeId,
    pub offset: Offset,
    pub end_a: Vec<SnapFrame>,
    pub end_b: Vec<SnapFrame>,
}

impl EdgeSnapshot {
    /// Return the reverse reading (`end_b -> end_a`, `-offset`).
    pub fn reversed(&self) -> EdgeSnapshot {
        EdgeSnapshot {
            edge_id: self.edge_id,
            offset: self.offset.negated(),
            end_a: self.end_b.clone(),
            end_b: self.end_a.clone(),
        }
    }

    #[inline]
    pub fn top_a(&self) -> Option<&SnapFrame> {
        self.end_a.last()
    }

    #[inline]
    pub fn top_b(&self) -> Option<&SnapFrame> {
        self.end_b.last()
    }
}
