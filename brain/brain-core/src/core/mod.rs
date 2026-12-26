/// Value classes of the UCAR machine (docs/algorithm.md).
///
/// Clean, leak-free representations:
/// - `Position` / `Offset`: inline up to 4 dims (t, x, y, z) with Vec spill for >4 dims — zero `Box::leak`.
/// - `ActivationDimensions`: owned sorted spatial activation dimension list — zero `Box::leak`.
/// - `NeuronStack`: bottom-to-top `NeuronState` stack with alignment scoring and inline rewriting.
/// - `EdgeSnapshot`: frozen board-independent snapshot of an `Edge` (`NeuronStack` ends).
mod activation_dimensions;
mod edge_snapshot;
mod neuron_stack;
mod offset;
mod policy;
mod position;

pub use activation_dimensions::ActivationDimensions;
pub use edge_snapshot::EdgeSnapshot;
pub use neuron_stack::NeuronStack;
pub use offset::Offset;
pub use policy::Policy;
pub use position::Position;
