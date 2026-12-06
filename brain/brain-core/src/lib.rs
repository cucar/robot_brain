/// Core UCAR computation engine (docs/algorithm.md — Static baseline).
///
/// Architecture:
/// - `brain`: top-level `Brain` orchestrator (frames, Pass 1 & 2, connect, infer, reap, select)
/// - `thalamus`: neuron registry, board ownership, parallel `Region[R] -> Column[C] -> Neuron` routing
/// - `board`: first-class `Activation` & `Edge` board with 1-to-1 covering, in-place lifting, internal absorption
/// - `dictionary`: origin-free `FuncDef` threads/loops, `FuncRelation` stacks, LCS stack error matching
/// - `neuron`: durable per-neuron `FuncDef`s, `listeners`, `used_by`, `H`-bounded `HistoryRow`s, connections
/// - `election`: O(1) `listeners` + Self-Stripping Finding, Origin-Free Fitting (`D54`), Greedy Cover Election
/// - `recognize`: Pass 1 fixed-point recognition & Pass 2 (`Leave`, `Cut-Split`, `Inline-Merge`, `Join`, `Create`)
pub mod board;
pub mod brain;
pub mod dictionary;
pub mod neuron;
pub mod thalamus;
pub mod types;

mod backup;
mod column;
mod connect;
mod death;
mod election;
mod expansion;
mod recognize;
mod region;
mod selection;

#[cfg(test)]
mod tests;
