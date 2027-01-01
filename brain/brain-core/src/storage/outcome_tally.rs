/// Aggregated consequence summary held by a neuron's `H` observations for one `(holder_phase, target, offset)`.

use crate::core::Offset;
use crate::storage::ConsequenceTarget;
use crate::types::PhaseId;

/// What a neuron's `H` observations hold for one target at one `(holder_phase, offset)`.
#[derive(Clone, Debug)]
pub struct ConsequenceSummary {
    pub holder_phase: PhaseId,
    pub target: ConsequenceTarget,
    pub offset: Offset,
    /// Weighted occurrence count (`1.0` per observation when unconditioned).
    pub count: f64,
    /// Weighted sum of the occurrences' rewards.
    pub total: f64,
    /// Weighted sum of the occurrences' reward magnitudes.
    pub abs_total: f64,
}

impl ConsequenceSummary {
    /// Weighted mean reward across the recorded occurrences.
    #[inline]
    pub fn mean(&self) -> f64 {
        if self.count <= 0.0 { 0.0 } else { self.total / self.count }
    }
}
