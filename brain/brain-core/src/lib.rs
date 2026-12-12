/// Core UCAR computation engine (docs/algorithm.md — Static baseline).
///
/// Architecture:
/// - `types`: plain shared ids, constants, enums and data-only structs
/// - `core`: value classes (`Position`, `Offset`, `ActivationDimensions`, `Policy`, `EdgeSnapshot`)
/// - `board`: first-class `Activation` & `Edge` board with 1-to-1 covering, in-place lifting, internal absorption
/// - `dictionary`: origin-free `FuncDef` threads/loops, `FuncRelation` stacks, LCS stack error matching
/// - `storage`: durable `Neuron`s, the `Registry`, and parallel `Thalamus -> Region[R] -> Column[C] -> Neuron` routing
/// - `recognition`: Pass 1 fixed-point recognition (Find, Fit, Elect) & Pass 2 (`Leave`, `Cut-Split`, `Inline-Merge`, `Join`, `Create`)
/// - `brain`: top-level `Brain` orchestrator (frames, outcome recording, reap, select)
/// - `backup`: lossless JSON save / load of the brain and of the board context
pub mod board;
pub mod brain;
pub mod core;
pub mod dictionary;
pub mod storage;
pub mod types;

mod backup;
mod recognition;

#[cfg(test)]
mod tests;

pub use crate::board::{Activation, ActivationState, Board, Edge, Frame, LiveExtension};
pub use crate::brain::{Brain, DictionaryEntry, FrameStats, Output};
pub use crate::core::{ActivationDimensions, EdgeSnapshot, Offset, Policy, Position};
pub use crate::dictionary::{match_oriented, match_snap_either, FuncDef, FuncRelation};
pub use crate::storage::{
    ActivateItem, Neuron, NeuronFacts, Observation, OutcomeTally, OutcomeTarget, OutcomeWrite, Registry, RewardOutcome,
    Thalamus,
};
pub use crate::types::*;
