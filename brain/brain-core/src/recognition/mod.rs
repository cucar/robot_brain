/// Unified Recognition: coordinating `Thalamus`'s stateless edge matching with `Board`'s live fit assembly.
///
/// Zero artificial level buckets and zero Space-before-Time split:
/// - `Thalamus` owns the dictionary (`Function` + `function_index`) and statelessly matches one edge's stacks to `RelationMatch`es.
/// - `Board` owns primary state (`activations`, `edges` with `relation_matches`, `fits`), assembles and trims
///   fits directly from stored edge matches, and applies the winning fit in `Board::apply_best_fit`.
/// - `Brain` coordinates the two: matching new/lifted edges via `Thalamus` and feeding them into `Board::apply_best_fit`.
///
/// Files:
/// - `recognize`: coordinator loop (`recognize_frame`, `recognize_edges`, `match_edges`, `observe_applied_fit`)
/// - `frame_activity`: neurons touched during frame admission and recognition, passed to learning
mod frame_activity;
mod recognize;

pub(crate) use frame_activity::FrameActivity;
