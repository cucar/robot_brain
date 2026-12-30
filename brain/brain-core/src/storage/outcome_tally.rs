/// Aggregated reward tally held by a neuron's `H` observations for one `(holder_phase, target, offset)`.

use crate::core::Offset;
use crate::storage::OutcomeTarget;
use crate::types::PhaseId;

/// What a neuron's `H` observations hold for one target at one `(holder_phase, offset)`.
#[derive(Clone, Debug)]
pub struct OutcomeTally {
    pub holder_phase: PhaseId,
    pub target: OutcomeTarget,
    pub offset: Offset,
    /// Number of recorded occurrences.
    pub count: u32,
    /// Sum of the occurrences' rewards.
    pub total: f64,
    /// Sum of the occurrences' reward magnitudes.
    pub abs_total: f64,
}

impl OutcomeTally {
    /// Mean reward across the recorded occurrences.
    #[inline]
    pub fn mean(&self) -> f64 {
        if self.count == 0 { 0.0 } else { self.total / self.count as f64 }
    }
}
