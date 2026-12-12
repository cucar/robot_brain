/// Durable neuron storage: `Thalamus -> Region[R] -> Column[C] -> Neuron`, plus the `Registry` of fixed neuron facts.
mod column;
mod neuron;
mod region;
mod registry;
mod thalamus;
mod types;

pub use neuron::{rewrite_stack_inline, Neuron};
pub use registry::Registry;
pub use thalamus::Thalamus;
pub use types::{ActivateItem, NeuronFacts, Observation, OutcomeTally, OutcomeTarget, OutcomeWrite, RewardOutcome};
