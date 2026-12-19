/// Learning: updating existing functions and creating new ones.
///
/// Runs strictly on what recognition left standing (zero `cover_by_join`, zero leaf-stealing,
/// never re-enters recognition):
/// - **Update (`update`):** on recognition's activated interneurons UNION `used_by` of activated neurons:
///   1. Thread `Leave` (`inside + beside` worth, either end of open thread or any relation of a loop).
///   2. Symmetric compression-cost `Cut-Split` (dead interior `< 2` OR `bare edges + misses > 2`).
///   3. Symmetric compression-cost `Inline-Merge` (`0` standalone calls under sole top-level parent).
///   4. Thread `Join` (both open ends via Self-Stripping + absorbed cycle-closing passing both guards).
/// - **Create (`create`):** one-at-a-time allocation + immediate Fit & Elect, followed by batch
///   activation of the wave's new Calls, repeating only for new higher functions (e.g., 4 rows -> block).
///
/// Files:
/// - `learn`: top-level `learn_frame` entry point
/// - `update`: `Leave`, `Cut-Split`, `Inline-Merge`, and `Join`
/// - `create`: `Create` waves and interneuron slot allocation
/// - `types`: internal candidate structs (`JoinCandidate`, `JoinEligibility`, `Group`)
mod create;
mod learn;
mod types;
mod update;
