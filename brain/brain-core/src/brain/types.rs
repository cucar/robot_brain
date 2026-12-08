/// Plain data produced by, or passed between, the `Brain`'s per-frame stages.

use crate::core::{Axes, Position};
use crate::dictionary::FuncDef;
use crate::types::*;

/// One resolved prediction / action output for the frame ahead (§8.4, R47).
#[derive(Clone, Debug)]
pub struct Winner {
    pub dim: DimensionId,
    pub bucket: u32,
    pub pos: Position,
    pub kind: Kind,
    pub estimate: f64,
    pub share: f64,
    pub voters: usize,
}

/// Summary counters for the most recently processed frame.
#[derive(Clone, Debug, Default)]
pub struct FrameStats {
    pub frame: FrameNumber,
    pub base_acts: usize,
    pub apex_acts: usize,
    pub levels: usize,
    pub added: usize,
    pub retired: usize,
    pub neurons: usize,
    pub patterns: usize,
    pub connections: usize,
    pub voters: usize,
    pub voters_above_base: usize,
    pub elapsed_ms: f64,
}

/// One living function entry exported for inspection & N-API serialization.
#[derive(Clone, Debug)]
pub struct DictionaryEntry {
    pub inter: NeuronId,
    pub def_idx: usize,
    pub def: FuncDef,
    pub description: String,
}

/// Snapshot of one strong apex activation standing at a frame.
#[derive(Clone)]
pub(crate) struct ApexEntry {
    pub(crate) neuron: NeuronId,
    pub(crate) phase: PhaseId,
    pub(crate) kind: Kind,
    pub(crate) axes: Axes,
    pub(crate) pos: Position,
}

/// Running share and share-weighted estimate of one bucket during resolution (R47).
pub(crate) struct Cand {
    pub(crate) share: f64,
    pub(crate) weighted: f64,
}
