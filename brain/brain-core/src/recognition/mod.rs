/// Unified Recognition — docs/algorithm.md §6.
///
/// Zero artificial level buckets and zero Space-before-Time split:
/// - **Recognize to fixed point:** batch activate -> Find (`listeners` + Self-Stripping) ->
///   Origin-Free Fit (strict D54) -> Greedy Elect (1-to-1 covering, in-place lifting, internal absorption).
///   Zero `FuncDef` mutations during recognition.
///
/// Files:
/// - `recognize`: the recognition wave loop, batch activation, and elected-Call application
/// - `fitter`: Finding (R53), Origin-Free Thread/Loop Fitting (D31, D54), Self-Stripping live-Call extension (D34)
/// - `elector`: Greedy Cover Election (D28, R24) — unified across Space, Associations, and Time
/// - `candidate_fit` / `ranked_fit`: scored candidate fits and election priority-queue wrapper
/// - `frame_activity`: neurons touched during recognition, passed to learning
/// - `types`: internal call-election data (`ElectedCall`, `PendingCallData`)
mod candidate_fit;
mod elector;
mod fitter;
mod frame_activity;
mod ranked_fit;
mod recognize;
mod types;

pub(crate) use elector::elect_fits;
pub(crate) use fitter::find_and_fit;
pub(crate) use frame_activity::FrameActivity;
pub(crate) use types::PendingCallData;
