/// Unified Recognition (Pass 1) & Learning (Pass 2) — docs/algorithm.md §6.
///
/// Zero artificial level buckets, zero Space-before-Time split, zero `cover_by_join`, zero leaf-stealing:
/// - **Pass 1 (Recognize to fixed point):** batch activate -> Find (`listeners` + Self-Stripping) ->
///   Origin-Free Fit (strict D54) -> Greedy Elect (1-to-1 covering, in-place lifting, internal absorption).
///   Zero `FuncDef` mutations during Pass 1.
/// - **Pass 2 (Learn strictly on what remains; never re-enters Pass 1):**
///   - **Step 2a (`Update`):** on Pass 1's activated interneurons UNION `used_by` of activated neurons:
///     1. Thread `Leave` (`inside + beside` worth, either end of open thread or any relation of a loop, R18).
///     2. Symmetric `D13` `Cut-Split` (dead interior `< 2` OR `bare edges + misses > 2`, R54).
///     3. Symmetric `D13` `Inline-Merge` (`0` standalone calls under sole top-level parent, R54).
///     4. Thread `Join` (both open ends via Self-Stripping + absorbed cycle-closing passing both guards, R50).
///   - **Step 2b (`Create` waves):** one-at-a-time allocation + immediate Fit & Elect, followed by batch
///     activation of the wave's new Calls, repeating only for new higher functions (e.g., 4 rows -> block).
///
/// Files:
/// - `pass1`: the Pass 1 wave loop and batch activation
/// - `fitter`: Finding (R53), Origin-Free Thread/Loop Fitting (D31, D54), Self-Stripping live-Call extension (D34)
/// - `elector`: Greedy Cover Election (D28, R24) — unified across Space, Associations, and Time
/// - `update`: Pass 2 Step 2a
/// - `create`: Pass 2 Step 2b
mod candidate_fit;
mod create;
mod elector;
mod fitter;
mod frame_activity;
mod pass1;
mod ranked_fit;
mod types;
mod update;
