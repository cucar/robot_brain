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
pub use neuron::{CreateCandidateKey, Neuron};
pub use outcome_index_data::{ConsequenceIndexData, ConsequenceIndexKey};
pub use outcome_tally::ConsequenceSummary;
pub use outcome_target::ConsequenceTarget;
pub use registry::Registry;
pub use relation_index_data::RelationIndexData;
pub use thalamus::Thalamus;
pub use types::{
    Consequence, ConsequenceWrite, DecommissionOutcome, FunctionEditEffects, FunctionIndexUpdate, HistoryRewrite,
    InferQuery, InlineMergeEvent, LeaveCandidate, NeuronFacts, Observation, RecognitionOp, SplitCandidate,
    UpdateSupportQuery,
};
