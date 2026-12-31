/// Durable neuron storage: `Thalamus -> Region[R] -> Column[C] -> Neuron`, plus the `Registry` of fixed neuron facts.
mod column;
mod death;
mod edge_index_data;
mod matcher;
mod neuron;
mod outcome_index_data;
mod outcome_tally;
mod outcome_target;
mod region;
mod registry;
mod relation_index_data;
mod thalamus;
mod types;

pub use edge_index_data::{EdgeIndexData, EdgeIndexKey};
pub use neuron::Neuron;
pub use outcome_index_data::{OutcomeIndexData, OutcomeIndexKey};
pub use outcome_tally::OutcomeTally;
pub use outcome_target::OutcomeTarget;
pub use registry::Registry;
pub use relation_index_data::RelationIndexData;
pub use thalamus::Thalamus;
pub use types::{
    BoardMatchRefresh, CutSplitNeuronCheck, DecommissionOutcome, HistoryMutation, IndexDelta, InlineMergeEvent,
    LeaveRelationCheck, NeuronFacts, Observation, OutcomeWrite, PreScannedCandidate, RecognitionOp, RewardOutcome,
    UpdatePassEffects, UpdateSupportQuery,
};
