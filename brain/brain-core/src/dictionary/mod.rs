/// Function definitions (Origin-Free Thread Model, D15), Static `FuncRelation`s,
/// hard gate + symmetric union stack error (D34), and per-edge `D54` threshold (`error < 0.5`).
///
/// Note: Functions are owned directly by their interneurons (`Neuron.defs`, D53/D56).
/// This module holds the pure types and matching/description logic.
mod func_def;
mod func_relation;

pub use func_def::FuncDef;
pub use func_relation::{match_oriented, match_snap_either, FuncRelation};
