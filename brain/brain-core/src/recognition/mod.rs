/// Unified Recognition: coordinating `Thalamus`'s stateless edge matching with `Board`'s local Call election.
///
/// Zero artificial level buckets and zero Space-before-Time split:
/// - `Thalamus` owns the dictionary (`Function` + `function_index`) and statelessly matches edges to `RelationMatch`es.
/// - `Board` owns primary state (`activations` and `edges` with `relation_matches`), extends live Calls locally in
///   `Board::extend_calls`, and elects new Calls using an ephemeral `FitIndex` in `Board::elect_new_calls`.
/// - `Brain` coordinates the two: extending Calls locally, batch-matching untouched frontier edges via `Thalamus`,
///   and feeding matches into `Board::elect_new_calls`.
///
/// Files:
/// - `recognize`: coordinator loop (`recognize_frame`, `recognize_edges`, `match_edges`, `observe_applied_fit`)
/// - `frame_activity`: neurons touched during frame admission and recognition, passed to learning
mod frame_activity;
mod recognize;

pub(crate) use frame_activity::FrameActivity;
