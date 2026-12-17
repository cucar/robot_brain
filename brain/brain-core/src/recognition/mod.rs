/// Unified Recognition: finding, fitting, and electing known functions to a fixed point.
///
/// Zero artificial level buckets and zero Space-before-Time split:
/// - **Recognize to fixed point:** batch activate -> Find (`listeners` + Self-Stripping) ->
///   Origin-Free Fit (strict `matches > misses`) -> Greedy Elect (1-to-1 covering, in-place lifting, internal absorption).
///   Zero `FuncDef` mutations during recognition.
///
/// Files:
/// - `recognize`: the recognition wave loop, batch activation, and elected-Call application
/// - `fitter`: Finding, Origin-Free Thread/Loop Fitting, and Self-Stripping live-Call extension
/// - `elector`: Greedy Cover Election — unified across Space, Associations, and Time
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
