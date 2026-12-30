/// Learning: updating existing functions and creating new ones.
///
/// Runs strictly on what recognition left standing (zero `cover_by_join`, zero leaf-stealing):
/// - **Update (`learn::update_functions`):**
///   1. `leave`: Thread `Leave` (`inside + beside` worth or low historical support).
///   2. `cut_split`: Symmetric compression-cost `Cut-Split` on failing interior relations.
///   3. `inline_merge`: Symmetric `Inline-Merge` collapsing 100%-covered child threads into sole parent.
///   4. `join`: Thread `Join` extending open ends or closing cycles via `Neuron.edge_index`.
/// - **Create (`learn::create_functions`, `create`):** one-at-a-time allocation + immediate recognition in waves.
///
/// Files:
/// - `learn`: top-level `learn_frame`, `update_functions`, and `create_functions` coordinators
/// - `leave`: Pass 1 (`Leave`)
/// - `cut_split`: Pass 2 (`Cut-Split`)
/// - `inline_merge`: Pass 3 (`Inline-Merge`)
/// - `join`: Pass 4 (`Join`)
/// - `create`: `Create` waves and single-relation interneuron allocation
/// - `types`: internal candidate structs (`JoinCandidate`, `JoinEligibility`, `Group`)
mod create;
mod cut_split;
mod inline_merge;
mod join;
mod learn;
mod leave;
mod types;
mod update_plan;
