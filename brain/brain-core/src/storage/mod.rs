/// Durable neuron storage: `Thalamus -> Region[R] -> Column[C] -> Neuron`, plus the `Registry` of fixed neuron facts.
mod column;
mod death;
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
pub use neuron::Neuron;
pub use outcome_index_data::{OutcomeIndexData, OutcomeIndexKey};
pub use registry::Registry;
pub use relation_index_data::RelationIndexData;
pub use thalamus::Thalamus;
pub use types::{
    DecommissionOutcome, InlineMergeEvent, NeuronFacts, Observation, OutcomeTally, OutcomeTarget, OutcomeWrite,
    RecognitionOp, RewardOutcome, UpdatePassEffects,
};
