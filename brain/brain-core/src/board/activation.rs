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
    pub channel: Option<ChannelId>,
    pub activation_dimensions: ActivationDimensions,
    /// Anchor position where the current `phase_id` matched: the stance of reward outcomes.
    pub pos: Position,
    /// Bounds across every covered position: the activation lives while they meet the board window.
    pub lo: Position,
    pub hi: Position,
    pub opened_at: FrameNumber,
    pub strong: bool,
    /// Hierarchy height (`0` for base, `1 + max(child.height)` for Calls).
    pub height: u32,
    /// Current tip `phase_id` (`0` for base; monotonic `PhaseId` for Calls).
    pub phase_id: PhaseId,
    /// Current tip `lap` (`0` for base, open threads, and closed shapes; signed integer laps for advancing cycles).
    pub lap: i32,
    /// Current tip `step` (`0..stretch - 1`).
    pub step: u32,
    /// Total covered steps across this Call's lifetime (`>= 1`; survives pruning of older covered children).
    pub stretch_count: u32,
    /// Ordered `(activation_id, phase_id, lap)` entries covered by this Call (empty for base).
    /// Retained across child pruning so already-filled `(phase_id, lap)` phases never reopen.
    pub covers: Vec<(ActivationId, PhaseId, i32)>,
    /// Prior `(frame, phase_id, pos)` tips held by an in-place extended temporal Call on recent frames,
    /// so reward outcomes record exact `(prev_phase -> next_phase)` transitions at each stance.
    pub past_tips: Vec<(FrameNumber, PhaseId, Position)>,
    /// Covering parent Call's `ActivationState` (`None` iff uncovered / on apex).
    pub covered_by: Option<ActivationState>,
    /// Age (in frames) at which this activation was covered (`None` until covered).
    pub covered_at: Option<u32>,
    /// Frame in which this activation was covered (`None` until covered).
    pub covered_frame: Option<FrameNumber>,
    /// `ObservationId` of this activation's `Observation` on its neuron (`None` when `learning == false`).
    pub observation_id: Option<ObservationId>,
}

impl Activation {
    /// Total steps covered by this activation (`stretch_count.max(1)`).
    /// Owned ONLY by the Call activation on the board — never stored on edges or history.
    #[inline]
    pub fn stretch(&self) -> u32 {
        self.stretch_count.max(1)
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
