/// Durable neuron storage: `Thalamus -> Region[R] -> Column[C] -> Neuron`, plus the `Registry` of fixed neuron facts.
mod column;
mod conn;
mod neuron;
mod region;
mod registry;
mod thalamus;
mod types;

pub use conn::Conn;
pub use neuron::{rewrite_rel_stack_inline, rewrite_snap_stack_inline, Neuron};
pub use registry::Registry;
pub use thalamus::Thalamus;
pub use types::{ActivateItem, ConnectionWrite, HistoryRow, NeuronFacts};
