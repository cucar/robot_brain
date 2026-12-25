/// Durable neuron storage: `Thalamus -> Region[R] -> Column[C] -> Neuron`, plus the `Registry` of fixed neuron facts.
mod column;
mod edge_index_data;
mod matcher;
mod neuron;
mod outcome_index_data;
mod region;
mod registry;
mod relation_index_data;
mod thalamus;
mod types;

pub use edge_index_data::{EdgeIndexData, EdgeIndexKey};
pub use neuron::{rewrite_stack_inline, Neuron};
pub use outcome_index_data::{OutcomeIndexData, OutcomeIndexKey};
pub use registry::Registry;
pub use relation_index_data::RelationIndexData;
pub use thalamus::Thalamus;
pub use types::{NeuronFacts, Observation, OutcomeTally, OutcomeTarget, OutcomeWrite, RewardOutcome};
