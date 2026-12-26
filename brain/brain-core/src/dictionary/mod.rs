/// Function definitions (Origin-Free Thread Model), Static `Relation`s,
/// hard gate + symmetric union stack error, and per-edge match threshold (`error < 0.5`).
///
/// Note: Functions are owned directly by their interneurons (`Neuron.function`).
/// This module holds the pure types and matching/description logic.
mod function;
mod relation;

pub use function::Function;
pub use relation::Relation;
