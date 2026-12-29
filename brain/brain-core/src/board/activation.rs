use std::sync::Arc;

use crate::board::ActivationState;
use crate::core::{ActivationDimensions, Position};
use crate::dictionary::Function;
use crate::types::*;

/// One activation on the board: either a base symbol or an interneuron Call.
#[derive(Clone, Debug)]
pub struct Activation {
    pub id: ActivationId,
    pub neuron_id: NeuronId,
    pub kind: NeuronKind,
    /// Function definition for interneuron Calls (`None` for base activations).
    pub function: Option<Arc<Function>>,
    /// Declared base channel (`None` for interneuron Calls), used for same-channel tie-breaking.
    /// TODO(review): base-only copy of `NeuronFacts.channel`; check if removable when reviewing Phase 2/3 tie-breaking.
    pub channel: Option<ChannelId>,
    /// Declared board axes for this activation (`time` plus any spatial axes).
    /// TODO(review): derivable from covered leaves / channel; check if removable when reviewing Stage 4/5.
    pub activation_dimensions: ActivationDimensions,
    /// Anchor position where the current `phase_id` matched: the stance of reward outcomes.
    pub pos: Position,
    /// True if observed directly (base) or covering at least one strong activation (Call).
    /// TODO(review): aggregated from covered children; check if removable when reviewing Stage 4/6.
    pub strong: bool,
    /// Hierarchy height (`0` for base, `1 + max(child.height)` for Calls).
    /// TODO(review): derivable from the cover tree; check if removable when reviewing Stage 5/6.
    pub height: u32,
    /// Current tip `phase_id` (`0` for base; monotonic `PhaseId` for Calls).
    pub phase_id: PhaseId,
    /// Current tip `lap` (`0` for base, open threads, and closed shapes; signed integer laps for advancing cycles).
    pub lap: i32,
    /// Current tip `step` (`0..stretch - 1`).
    /// TODO(review): only read in `absorb_child_call` (Inline-Merge); aim to remove during Stage 2c review.
    pub step: u32,
    /// Ordered `(activation_id, phase_id, lap)` entries covered by this Call (empty for base).
    /// Retained across child pruning so already-filled `(phase_id, lap)` phases never reopen.
    pub covers: Vec<(ActivationId, PhaseId, i32)>,
    /// Prior `(frame, phase_id, pos)` tips held by an in-place extended temporal Call on recent frames,
    /// so reward outcomes record exact `(prev_phase -> next_phase)` transitions at each stance.
    /// TODO(review): check whether derivable from `covers` during Stage 4 (`process_rewards`) review.
    pub past_tips: Vec<(FrameNumber, PhaseId, Position)>,
    /// Covering parent Call's `ActivationState` (`None` iff uncovered / on apex).
    pub covered_by: Option<ActivationState>,
    /// Frame in which this activation was covered (`None` until covered).
    /// TODO(review): only used by `process_rewards` (`covered_frame < frame_no`); re-evaluate during Stage 4 review.
    pub covered_frame: Option<FrameNumber>,
    /// `ObservationId` of this activation's `Observation` on its neuron (`None` when `learning == false`).
    pub observation_id: Option<ObservationId>,
}

impl Activation {
    /// Total steps covered by this activation (`covers.len().max(1)`).
    /// Owned ONLY by the Call activation on the board — never stored on edges or history.
    #[inline]
    pub fn stretch(&self) -> u32 {
        self.covers.len().max(1) as u32
    }

    /// True iff this activation is uncovered (stands on the apex of the board).
    #[inline]
    pub fn on_apex(&self) -> bool {
        self.covered_by.is_none()
    }

    /// True iff `activation_id` is already covered by this Call.
    #[inline]
    pub fn covers_activation(&self, activation_id: ActivationId) -> bool {
        self.covers.iter().any(|&(child_id, _, _)| child_id == activation_id)
    }

    /// True iff `(phase_id, lap)` of this Call's function is already covered.
    #[inline]
    pub fn covers_phase(&self, phase_id: PhaseId, lap: i32) -> bool {
        self.covers.iter().any(|&(_, covered_phase, covered_lap)| covered_phase == phase_id && covered_lap == lap)
    }
}
