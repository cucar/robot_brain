/// Function definitions (Origin-Free Thread Model), Static `Relation`s,
/// hard gate + symmetric union stack error, and per-edge match threshold (`error < 0.5`).
///
/// Note: Functions are owned directly by their interneurons (`Neuron.def`).
/// This module holds the pure types and matching/description logic.
mod func_def;
mod relation;

pub use func_def::FuncDef;
pub use relation::{match_oriented, match_snap_either, Relation};
