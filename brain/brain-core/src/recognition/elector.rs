/// Greedy Cover Election — unified across Space, Associations, and Time.

use std::collections::BinaryHeap;

use rustc_hash::FxHashSet;

use super::candidate_fit::CandidateFit;
use super::fitter::{find_and_fit, fit_extend_live_call};
use super::frame_activity::FrameActivity;
use super::ranked_fit::RankedFit;
use crate::board::Board;
use crate::storage::Thalamus;
use crate::types::*;

/// Deduplication key for a candidate fit in the election priority queue.
type FitKey = (NeuronId, Option<ActivationId>, Vec<ActivationId>);

fn fit_dedup_key(fit: &CandidateFit) -> FitKey {
    let mut activations: Vec<ActivationId> = fit.slots.iter().map(|&(a, _, _)| a).collect();
    activations.sort_unstable();
    (fit.interneuron_id, fit.extend_call, activations)
}

/// Whether live Call `call_id` may still extend in place: uncovered, or an advancing cycle under its cover.
fn can_extend_call(thalamus: &Thalamus, board: &Board, call_id: ActivationId) -> bool {
    let Some(call) = board.activation(call_id) else {
        return false;
    };
    call.covered_by.is_none() || thalamus.def_of(call.neuron_id).map_or(false, |def| def.is_advancing_cycle())
}

/// True iff every matched edge and target slot of `fit` is still active and uncovered,
/// and the Call it extends may still extend.
fn fit_is_still_valid(thalamus: &Thalamus, board: &Board, fit: &CandidateFit) -> bool {
    let edges_ok = fit
        .matched_edges
        .iter()
        .all(|&(edge_id, _, _)| board.edges.contains_key(&edge_id));
    let slots_ok = fit
        .slots
        .iter()
        .all(|&(activation_id, _, _)| board.activation(activation_id).map_or(false, |a| a.covered_by.is_none()));
    let ext_ok = fit.extend_call.map_or(true, |cid| can_extend_call(thalamus, board, cid));
    edges_ok && slots_ok && ext_ok
}

/// Lazy-trim an invalidated candidate onto its surviving uncovered edges and re-queue any eligible result.
fn requeue_trimmed_fit(
    thalamus: &Thalamus,
    board: &Board,
    fit: &CandidateFit,
    same_channel_tiebreak: bool,
    seen_keys: &mut FxHashSet<FitKey>,
    heap: &mut BinaryHeap<RankedFit>,
) {
    // For a live-Call extension, re-fit from the Call itself if it may still extend.
    if let Some(cid) = fit.extend_call {
        if can_extend_call(thalamus, board, cid) {
            if let Some(trimmed) = fit_extend_live_call(thalamus, board, cid) {
                if seen_keys.insert(fit_dedup_key(&trimmed)) {
                    heap.push(RankedFit::new(trimmed, same_channel_tiebreak));
                }
            }
        }
        return;
    }

    // For a new Call fit, collect any matched edges whose endpoints are still active and uncovered.
    let surviving: Vec<EdgeId> = fit
        .matched_edges
        .iter()
        .map(|&(edge_id, _, _)| edge_id)
        .filter(|edge_id| {
            board.edges.get(edge_id).map_or(false, |e| {
                board.activation(e.top_a().activation_id).map_or(false, |a| a.covered_by.is_none())
                    && board.activation(e.top_b().activation_id).map_or(false, |b| b.covered_by.is_none())
            })
        })
        .collect();

    // Re-fit only this function on its surviving edges and push any new eligible trimmed fits.
    if !surviving.is_empty() {
        for trimmed in find_and_fit(thalamus, board, &surviving, Some(fit.interneuron_id)) {
            if trimmed.extend_call.is_none()
                && trimmed.is_eligible()
                && seen_keys.insert(fit_dedup_key(&trimmed))
            {
                heap.push(RankedFit::new(trimmed, same_channel_tiebreak));
            }
        }
    }
}

/// Mark `covered_by = Some(covering_interneuron_id)` on each covered child's live observation.
fn sync_covered_children(
    thalamus: &mut Thalamus,
    covered_children: &[(NeuronId, ObservationId)],
    covering_interneuron_id: NeuronId,
) {
    for &(child_n, child_obs_id) in covered_children {
        if let Some(n) = thalamus.neuron_mut(child_n) {
            n.set_covered_by(child_obs_id, covering_interneuron_id);
        }
    }
}

/// Update each peer activation's live observation with its lifted edge and collect touched peer
/// activation IDs so `elect_fits` can record still-uncovered peer interneurons into `FrameActivity`
/// once the whole election round has finished covering.
fn sync_lifted_peers(
    thalamus: &mut Thalamus,
    board: &Board,
    lifted_peers: &[(EdgeId, ActivationId)],
    touched_peers: &mut Vec<ActivationId>,
) {
    for &(edge_id, peer_activation_id) in lifted_peers {
        let Some(snap) = board.edge(edge_id).and_then(|edge| edge.snapshot_from(peer_activation_id)) else {
            continue;
        };
        let Some((pn, pkind, pphase, pobs_id)) = board
            .activation(peer_activation_id)
            .and_then(|a| Some((a.neuron_id, a.kind, a.phase_id, a.observation_id?)))
        else {
            continue;
        };
        if let Some(n) = thalamus.neuron_mut(pn) {
            n.observe(Some(pobs_id), peer_activation_id, pphase, vec![snap], Vec::new(), Vec::new());
        }
        if pkind == NeuronKind::Inter {
            touched_peers.push(peer_activation_id);
        }
    }
}

/// Apply one winning fit onto the board (creating or extending a Call), and when learning,
/// let its neuron observe it and sync covered children and lifted peer observations.
/// Returns its apex `ActivationId`.
fn commit_elected_fit(
    thalamus: &mut Thalamus,
    board: &mut Board,
    fit: CandidateFit,
    frame_no: FrameNumber,
    learning: bool,
    mut activity: Option<&mut FrameActivity>,
    touched_peers: &mut Vec<ActivationId>,
) -> ActivationId {
    // Collect child `(neuron, observation_id)` pairs before covering so `covered_by` updates on their live observations.
    let covered_children: Vec<(NeuronId, ObservationId)> = fit
        .slots
        .iter()
        .filter_map(|&(activation_id, _, _)| {
            let a = board.activation(activation_id)?;
            Some((a.neuron_id, a.observation_id?))
        })
        .collect();

    let edge_ids: Vec<EdgeId> = fit.matched_edges.iter().map(|&(e, _, _)| e).collect();
    let inner = fit.build_inner();
    let interneuron_id = fit.interneuron_id;

    if let Some(ref mut activity_log) = activity {
        activity_log.record_interneuron(interneuron_id);
    }

    // Extend an existing live Call in place, recording all consumed (matched + absorbed) edges.
    if let Some(call_id) = fit.extend_call {
        let extension = board.extend_live_call(call_id, frame_no, &fit.slots, &edge_ids);
        if learning {
            sync_covered_children(thalamus, &covered_children, interneuron_id);
            sync_lifted_peers(thalamus, board, &extension.lifted_peers, touched_peers);

            let mut consumed_edge_ids = edge_ids;
            consumed_edge_ids.extend(extension.absorbed.iter().map(|s| s.edge_id));
            consumed_edge_ids.extend(extension.ancestor_absorbed.iter().map(|(_, s)| s.edge_id));

            if let Some(obs_id) = board.activation(call_id).and_then(|a| a.observation_id) {
                if let Some(n) = thalamus.neuron_mut(interneuron_id) {
                    n.record_live_extension(obs_id, &inner, &extension.absorbed, &consumed_edge_ids);
                }
            }

            // Each Call covering the extended one drops the consumed edges from its live
            // observation and takes the edges that are now inside it.
            for &ancestor in &extension.covering {
                let Some((an, aobs_id)) = board.activation(ancestor).and_then(|a| Some((a.neuron_id, a.observation_id?)))
                else {
                    continue;
                };
                let absorbed: Vec<_> = extension
                    .ancestor_absorbed
                    .iter()
                    .filter(|(by, _)| *by == ancestor)
                    .map(|(_, snap)| snap.clone())
                    .collect();
                if let Some(n) = thalamus.neuron_mut(an) {
                    n.record_live_extension(aobs_id, &[], &absorbed, &consumed_edge_ids);
                }
                if let Some(ref mut activity_log) = activity {
                    activity_log.record_interneuron(an);
                }
            }
        }
        return extension.apex;
    }

    // Otherwise cover a brand-new Call on the board and, when learning, let its neuron observe it.
    let (call_id, absorbed, lifted_peers) = board.cover_new_call(interneuron_id, frame_no, &fit.slots, &edge_ids);
    if learning {
        let phase_id = board.activation(call_id).map_or(0, |a| a.phase_id);
        let edges = board.get_activation_edges(call_id);
        let obs_id = thalamus
            .neuron_mut(interneuron_id)
            .map(|n| n.observe(None, call_id, phase_id, edges, absorbed, inner));
        if let Some(call) = board.activation_mut(call_id) {
            call.observation_id = obs_id;
        }
        sync_covered_children(thalamus, &covered_children, interneuron_id);
        sync_lifted_peers(thalamus, board, &lifted_peers, touched_peers);
    }

    call_id
}

/// Greedy Cover Election over `fits` with **lazy trimming**:
/// When an earlier winner covers part of a queued candidate's activations (e.g., `VBar` taking
/// the corners of a hollow square), the invalidated candidate trims itself onto its remaining
/// uncovered edges (`HBar` of 3 middle pixels) and re-enters the priority queue at its smaller
/// score — achieving exact sequential greedy cover without re-running Finding over the board.
///
/// Each winning Call is placed on the board (and its observation recorded when learning);
/// returns the apex `ActivationId`s of all newly created or extended Calls for the next wave.
pub fn elect_fits(
    thalamus: &mut Thalamus,
    board: &mut Board,
    fits: Vec<CandidateFit>,
    frame_no: FrameNumber,
    learning: bool,
    same_channel_tiebreak: bool,
    mut activity: Option<&mut FrameActivity>,
) -> Vec<ActivationId> {
    // Seed the max-heap with every eligible candidate fit, deduplicated by `(interneuron_id, def, extend, activations)`.
    let mut heap: BinaryHeap<RankedFit> = BinaryHeap::with_capacity(fits.len());
    let mut seen_keys: FxHashSet<FitKey> = FxHashSet::default();
    for fit in fits {
        if fit.is_eligible() {
            seen_keys.insert(fit_dedup_key(&fit));
            heap.push(RankedFit::new(fit, same_channel_tiebreak));
        }
    }

    // Greedily pop the highest-ranked fit: commit if still valid, otherwise lazy-trim and re-queue.
    let mut elected = Vec::new();
    let mut touched_peers = Vec::new();
    while let Some(RankedFit { fit, .. }) = heap.pop() {
        if !fit_is_still_valid(thalamus, board, &fit) {
            requeue_trimmed_fit(thalamus, board, &fit, same_channel_tiebreak, &mut seen_keys, &mut heap);
            continue;
        }
        elected.push(commit_elected_fit(
            thalamus,
            board,
            fit,
            frame_no,
            learning,
            activity.as_deref_mut(),
            &mut touched_peers,
        ));
    }

    // Only peer interneurons that remain uncovered once the whole round finishes enter learning activity.
    if let Some(activity_log) = activity {
        for peer_activation_id in touched_peers {
            if let Some(a) = board.activation(peer_activation_id) {
                if a.covered_by.is_none() {
                    activity_log.record_interneuron(a.neuron_id);
                }
            }
        }
    }

    elected
}
