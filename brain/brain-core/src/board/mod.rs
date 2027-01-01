/// First-class `Board`, `Activation`, and `Edge`.
///
/// Key invariants:
/// - Each adjacent base activation pair `{base_a, base_b}` spawns strictly ONE `Edge` with fixed
///   direction-only base touch-point `offset ∈ {-1, 0, +1}^d`.
/// - No lifecycle enum on `Edge`: on the board = active; covered or absorbed = leaves the board.
/// - Time = Space 1-call coverage: covering 1 relation immediately covers an activation (at most 1 Call).
/// - Lifting happens strictly IN PLACE (pushing the covering Call frame onto that end's stack).
/// - Internal Edge Absorption: any active `Edge` whose both ends are covered by the same Call is
///   immediately removed from the board (never a self-edge) and returned as an `EdgeSnapshot` for
///   `Observation.absorbed`.
/// - `stretch = covers.len().max(1)` lives ONLY on the Call `Activation`, never on edges or history.
mod activation;
mod activation_stack;
mod activation_state;
mod board;
mod call_extension;
mod edge;
mod extender;
mod fit;
mod fit_index;
mod fit_walk;
mod fitter;
mod match_lookup;
mod position_index;
mod types;

pub use activation::Activation;
pub use activation_stack::ActivationStack;
pub use activation_state::ActivationState;
pub use board::{Board, OrientedEdgeKey};
pub use edge::Edge;
pub(crate) use position_index::PositionIndex;
pub use types::{AppliedCallExtension, AppliedFit, Frame};
