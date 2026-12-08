use serde::{Deserialize, Serialize};

use crate::board::{CoveredSlot, Inference};
use crate::core::{Axes, Position};
use crate::types::*;

/// One activation on the board: either a base symbol or an interneuron Call (D8, D37).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Activation {
    pub id: ActId,
    pub neuron: NeuronId,
    pub kind: Kind,
    pub axes: Axes,
    /// Latest covered frame's spacetime position (matches `phase_id`, used for board retention D9 & connections D25).
    pub pos: Position,
    /// Bounding box across all covered children (used for spatial reach in connections D25).
    pub lo: Position,
    pub hi: Position,
    pub opened_at: FrameNumber,
    pub reach_t: i32,
    pub strong: bool,
    /// Hierarchy height (`0` for base, `1 + max(child.height)` for Calls).
    pub height: u32,
    /// Current tip `phase_id` (`0` for base; monotonic `PhaseId` for Calls, disambiguating `R43` defs).
    pub phase_id: PhaseId,
    /// Which `FuncDef` index on `neuron.defs` fired this Call (`0` for base).
    pub def_idx: usize,
    /// Current tip `lap` (`0` for base, open threads, and closed shapes; `0, 1, 2, ...` for advancing cycles).
    pub lap: u32,
    /// Current tip `step` (`0..stretch - 1`).
    pub step: u32,
    /// Total covered steps across this Call's lifetime (`>= 1`; survives pruning of older covered children).
    pub stretch_count: u32,
    /// Ordered child `ActId`s covered by this Call (empty for base).
    pub covers: Vec<ActId>,
    /// Prior `(frame, phase_id, pos)` tips held by an in-place extended temporal Call on recent frames,
    /// so `connect_board` writes exact `(prev_phase -> next_phase)` transitions and reward attribution.
    pub past_tips: Vec<(FrameNumber, PhaseId, Position)>,
    /// Covering parent Call `ActId` (`None` iff uncovered / on apex).
    pub covered_by: Option<ActId>,
    /// Covering parent Call's interneuron `NeuronId`.
    pub covered_by_neuron: Option<NeuronId>,
    /// Age (in frames) at which this activation was covered (`None` until covered).
    pub covered_at: Option<u32>,
    /// Slot of this activation inside its covering parent Call (for building lifted stacks on future frames).
    pub covered_slot: Option<CoveredSlot>,
    /// `RowSeq` of this activation's `HistoryRow` on its neuron (`None` until activated).
    pub row_seq: Option<RowSeq>,
    pub activated: bool,
    pub inferences: Vec<Inference>,
}

impl Activation {
    /// Total steps covered by this activation (`stretch_count.max(1)`).
    /// Owned ONLY by the Call activation on the board — never stored on edges or history.
    #[inline]
    pub fn stretch(&self) -> u32 {
        self.stretch_count.max(1)
    }

    #[inline]
    pub fn on_apex(&self) -> bool {
        self.covered_by.is_none()
    }

    /// Whether another activation at `other_pos` on spatial axis `d >= 1` falls within this activation's reach.
    #[inline]
    pub fn sees_spatial(&self, d: usize, other_coord: i32) -> bool {
        other_coord >= self.lo[d] - 1 && other_coord <= self.hi[d] + 1
    }
}
