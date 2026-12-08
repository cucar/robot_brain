/// Core UCAR computation engine (docs/algorithm.md — Static baseline).
///
/// Architecture:
/// - `types`: plain shared ids, constants, enums and data-only structs
/// - `core`: value classes (`Position`, `Offset`, `Axes`, `Policy`, `SnapFrame`, `EdgeSnapshot`)
/// - `board`: first-class `Activation` & `Edge` board with 1-to-1 covering, in-place lifting, internal absorption
/// - `dictionary`: origin-free `FuncDef` threads/loops, `FuncRelation` stacks, LCS stack error matching
/// - `storage`: durable `Neuron`s, the `Registry`, and parallel `Thalamus -> Region[R] -> Column[C] -> Neuron` routing
/// - `recognition`: Pass 1 fixed-point recognition (Find, Fit, Elect) & Pass 2 (`Leave`, `Cut-Split`, `Inline-Merge`, `Join`, `Create`)
/// - `brain`: top-level `Brain` orchestrator (frames, connect, infer, reap, select)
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

pub use crate::board::{Activation, Board, CoveredSlot, Edge, EdgeStackFrame, FrameRec, Inference};
pub use crate::brain::{Brain, DictionaryEntry, FrameStats, Winner};
pub use crate::core::{Axes, EdgeSnapshot, Offset, Policy, Position, SnapFrame};
pub use crate::dictionary::{match_oriented, match_snap_either, FuncDef, FuncRelation};
pub use crate::storage::{ActivateItem, Conn, ConnectionWrite, HistoryRow, Neuron, NeuronFacts, Registry, Thalamus};
pub use crate::types::*;
