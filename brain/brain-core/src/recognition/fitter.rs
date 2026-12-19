/// Finding, Origin-Free Thread/Loop Fitting, and Self-Stripping live-Call extension.

use rustc_hash::{FxHashMap, FxHashSet};

use super::candidate_fit::CandidateFit;
use crate::board::Board;
use crate::dictionary::{match_oriented, FuncDef};
use crate::storage::Thalamus;
use crate::types::*;

/// Check if all activations in `slots` come from the same single channel.
fn check_same_channel(thalamus: &Thalamus, board: &Board, slots: &[(ActivationId, PhaseId, u32)]) -> bool {
    let mut ch: Option<Option<ChannelId>> = None;
    for &(activation_id, _, _) in slots {
        let Some(activation) = board.activation(activation_id) else {
            return false;
        };
        let n_ch = thalamus.registry.get(activation.neuron_id).and_then(|f| f.channel);
        if n_ch.is_none() {
            return false;
        }
        match ch {
            None => ch = Some(n_ch),
            Some(prev) if prev != n_ch => return false,
            _ => {}
        }
    }
    ch.is_some()
}

/// Find the best active edge touching `from_activation_id` that matches `relation` in the requested direction
/// (`forward == true`: `from_activation_id` at `end_a`, returns `end_b.top.activation_id`;
///  `forward == false`: `from_activation_id` at `end_b`, returns `end_a.top.activation_id`),
/// avoiding any activation in `exclude`.
fn find_best_matching_edge(
    board: &Board,
    from_activation_id: ActivationId,
    relation: &crate::dictionary::Relation,
    forward: bool,
    exclude: &FxHashSet<ActivationId>,
) -> Option<(EdgeId, ActivationId, f32)> {
    let edge_ids = board.edges_by_activation.get(&from_activation_id)?;
    let mut best: Option<(EdgeId, ActivationId, f32)> = None;
    for &edge_id in edge_ids {
        let Some(edge) = board.edges.get(&edge_id) else {
            continue;
        };
        let snap = edge.snapshot();
        let ta = edge.top_a().activation_id;
        let tb = edge.top_b().activation_id;
        let (other_activation_id, err_opt) = if forward {
            if ta == from_activation_id {
                (tb, match_oriented(relation, &snap.end_a, &snap.end_b, &snap.offset))
            } else if tb == from_activation_id {
                (ta, match_oriented(relation, &snap.end_b, &snap.end_a, &snap.offset.negated()))
            } else {
                continue;
            }
        } else if tb == from_activation_id {
            (ta, match_oriented(relation, &snap.end_a, &snap.end_b, &snap.offset))
        } else if ta == from_activation_id {
            (tb, match_oriented(relation, &snap.end_b, &snap.end_a, &snap.offset.negated()))
        } else {
            continue;
        };
        let Some(err) = err_opt else {
            continue;
        };
        if exclude.contains(&other_activation_id) {
            continue;
        }
        // Other end must be uncovered
        if board.activation(other_activation_id).map_or(true, |a| a.covered_by.is_some()) {
            continue;
        }
        let better = match best {
            None => true,
            Some((beid, _, berr)) => err < berr - 1e-6 || ((err - berr).abs() <= 1e-6 && edge_id < beid),
        };
        if better {
            best = Some((edge_id, other_activation_id, err));
        }
    }
    best
}

/// Fit an open thread (`!def.is_cycle`) anchored on `relations[anchor_relation_idx]` matching `anchor_edge`.
fn fit_open_thread(
    thalamus: &Thalamus,
    board: &Board,
    interneuron_id: NeuronId,
    def: &FuncDef,
    anchor_relation_idx: usize,
    anchor_edge_id: EdgeId,
    anchor_a: ActivationId,
    anchor_b: ActivationId,
    anchor_err: f32,
) -> Option<CandidateFit> {
    let k = def.relations.len();
    let mut placed: Vec<Option<ActivationId>> = vec![None; k + 1];
    let mut used: FxHashSet<ActivationId> = FxHashSet::default();
    placed[anchor_relation_idx] = Some(anchor_a);
    placed[anchor_relation_idx + 1] = Some(anchor_b);
    used.insert(anchor_a);
    used.insert(anchor_b);

    let mut matched_by_relation: Vec<Option<(EdgeId, f32)>> = vec![None; k];
    matched_by_relation[anchor_relation_idx] = Some((anchor_edge_id, anchor_err));

    // Walk backward from `anchor_relation_idx - 1` down to `0`
    for i in (0..anchor_relation_idx).rev() {
        let Some(cur_b) = placed[i + 1] else {
            break;
        };
        let Some((edge_id, next_a, err)) = find_best_matching_edge(board, cur_b, &def.relations[i], false, &used) else {
            break;
        };
        placed[i] = Some(next_a);
        used.insert(next_a);
        matched_by_relation[i] = Some((edge_id, err));
    }

    // Walk forward from `anchor_relation_idx + 1` up to `k - 1`
    for i in (anchor_relation_idx + 1)..k {
        let Some(cur_a) = placed[i] else {
            break;
        };
        let Some((edge_id, next_b, err)) = find_best_matching_edge(board, cur_a, &def.relations[i], true, &used) else {
            break;
        };
        placed[i + 1] = Some(next_b);
        used.insert(next_b);
        matched_by_relation[i] = Some((edge_id, err));
    }

    let mut slots = Vec::new();
    for (bead_idx, aid_opt) in placed.into_iter().enumerate() {
        if let Some(activation_id) = aid_opt {
            slots.push((activation_id, def.phases[bead_idx], 0));
        }
    }
    let mut matched_edges = Vec::new();
    let mut missed_relation_ids = Vec::new();
    let mut matches = 0.0f32;
    let mut misses = 0.0f32;
    for (i, m) in matched_by_relation.into_iter().enumerate() {
        let relation_id = def.relations[i].relation_id;
        match m {
            Some((edge_id, err)) => {
                matched_edges.push((edge_id, relation_id, err));
                matches += 1.0 - err;
                misses += err;
            }
            None => {
                missed_relation_ids.push(relation_id);
                misses += 1.0;
            }
        }
    }
    let fit = CandidateFit {
        interneuron_id,
        extend_call: None,
        same_channel: check_same_channel(thalamus, board, &slots),
        slots,
        matched_edges,
        missed_relation_ids,
        matches,
        misses,
    };
    if fit.is_eligible() { Some(fit) } else { None }
}

/// Fit a closed spatial shape (`def.is_closed_shape()`, `lap == 0`) anchored on `relations[anchor_relation_idx]`.
fn fit_closed_shape(
    thalamus: &Thalamus,
    board: &Board,
    interneuron_id: NeuronId,
    def: &FuncDef,
    anchor_relation_idx: usize,
    anchor_edge_id: EdgeId,
    anchor_a: ActivationId,
    anchor_b: ActivationId,
    anchor_err: f32,
) -> Option<CandidateFit> {
    let k = def.relations.len();
    let mut placed: Vec<Option<ActivationId>> = vec![None; k];
    let mut used: FxHashSet<ActivationId> = FxHashSet::default();
    let b0 = anchor_relation_idx;
    let b1 = (anchor_relation_idx + 1) % k;
    placed[b0] = Some(anchor_a);
    placed[b1] = Some(anchor_b);
    used.insert(anchor_a);
    used.insert(anchor_b);

    let mut matched_by_relation: Vec<Option<(EdgeId, f32)>> = vec![None; k];
    matched_by_relation[anchor_relation_idx] = Some((anchor_edge_id, anchor_err));

    // Helper: check if an active edge exists directly between two already-placed beads `u` and `v` for `relations[r_idx]`
    let match_between = |u_activation_id: ActivationId, v_activation_id: ActivationId, r_idx: usize| -> Option<(EdgeId, f32)> {
        let relation = &def.relations[r_idx];
        let edge_ids = board.edges_by_activation.get(&u_activation_id)?;
        let mut best: Option<(EdgeId, f32)> = None;
        for &edge_id in edge_ids {
            let Some(edge) = board.edges.get(&edge_id) else {
                continue;
            };
            let ta = edge.top_a().activation_id;
            let tb = edge.top_b().activation_id;
            let snap = edge.snapshot();
            let err_opt = if ta == u_activation_id && tb == v_activation_id {
                match_oriented(relation, &snap.end_a, &snap.end_b, &snap.offset)
            } else if tb == u_activation_id && ta == v_activation_id {
                match_oriented(relation, &snap.end_b, &snap.end_a, &snap.offset.negated())
            } else {
                continue;
            };
            if let Some(err) = err_opt {
                if best.map_or(true, |(beid, berr)| err < berr - 1e-6 || ((err - berr).abs() <= 1e-6 && edge_id < beid)) {
                    best = Some((edge_id, err));
                }
            }
        }
        best
    };

    // Walk forward round the loop from `b1`
    let mut cur = b1;
    for _ in 1..k {
        let next = (cur + 1) % k;
        let Some(cur_activation_id) = placed[cur] else {
            break;
        };
        if let Some(target_activation_id) = placed[next] {
            if matched_by_relation[cur].is_none() {
                if let Some((edge_id, err)) = match_between(cur_activation_id, target_activation_id, cur) {
                    matched_by_relation[cur] = Some((edge_id, err));
                }
            }
            break;
        }
        let Some((edge_id, next_activation_id, err)) = find_best_matching_edge(board, cur_activation_id, &def.relations[cur], true, &used) else {
            break;
        };
        placed[next] = Some(next_activation_id);
        used.insert(next_activation_id);
        matched_by_relation[cur] = Some((edge_id, err));
        cur = next;
    }

    // Walk backward from `b0` in case a missing edge stopped the forward walk early (e.g., 3-sided Hollow Square!)
    let mut cur_back = b0;
    for _ in 1..k {
        let prev = (cur_back + k - 1) % k;
        if matched_by_relation[prev].is_some() {
            break;
        }
        let Some(cur_activation_id) = placed[cur_back] else {
            break;
        };
        if let Some(prev_activation_id) = placed[prev] {
            if let Some((edge_id, err)) = match_between(prev_activation_id, cur_activation_id, prev) {
                matched_by_relation[prev] = Some((edge_id, err));
            }
            break;
        }
        let Some((edge_id, prev_activation_id, err)) = find_best_matching_edge(board, cur_activation_id, &def.relations[prev], false, &used) else {
            break;
        };
        placed[prev] = Some(prev_activation_id);
        used.insert(prev_activation_id);
        matched_by_relation[prev] = Some((edge_id, err));
        cur_back = prev;
    }

    // Final check for any remaining unmatched relation whose BOTH beads got placed (closing the loop)
    for i in 0..k {
        if matched_by_relation[i].is_none() {
            if let (Some(u), Some(v)) = (placed[i], placed[(i + 1) % k]) {
                if let Some((edge_id, err)) = match_between(u, v, i) {
                    matched_by_relation[i] = Some((edge_id, err));
                }
            }
        }
    }

    let mut slots = Vec::new();
    for (bead_idx, aid_opt) in placed.into_iter().enumerate() {
        if let Some(activation_id) = aid_opt {
            slots.push((activation_id, def.phases[bead_idx], 0));
        }
    }
    let mut matched_edges = Vec::new();
    let mut missed_relation_ids = Vec::new();
    let mut matches = 0.0f32;
    let mut misses = 0.0f32;
    for (i, m) in matched_by_relation.into_iter().enumerate() {
        let relation_id = def.relations[i].relation_id;
        match m {
            Some((edge_id, err)) => {
                matched_edges.push((edge_id, relation_id, err));
                matches += 1.0 - err;
                misses += err;
            }
            None => {
                missed_relation_ids.push(relation_id);
                misses += 1.0;
            }
        }
    }
    let fit = CandidateFit {
        interneuron_id,
        extend_call: None,
        same_channel: check_same_channel(thalamus, board, &slots),
        slots,
        matched_edges,
        missed_relation_ids,
        matches,
        misses,
    };
    if fit.is_eligible() { Some(fit) } else { None }
}

/// Fit an advancing cycle (`def.is_advancing_cycle()`, e.g. `W — W` or `x → y → x`):
/// 1. Rewind backward to the earliest activation of the streak so `lap = 0` always starts at the start.
/// 2. Walk forward cyclically accumulating `lap = (step / K) as u32`.
/// 3. Enforce strict majority fit (`matches > misses`, NO half-lap cycle exception!).
fn fit_advancing_cycle(
    thalamus: &Thalamus,
    board: &Board,
    interneuron_id: NeuronId,
    def: &FuncDef,
    anchor_relation_idx: usize,
    anchor_a: ActivationId,
) -> Option<CandidateFit> {
    let k = def.relations.len();
    // 1. Rewind backward to the start of the streak
    let mut start_activation_id = anchor_a;
    let mut start_bead = anchor_relation_idx;
    let mut back_seen: FxHashSet<ActivationId> = FxHashSet::default();
    back_seen.insert(start_activation_id);
    for _ in 0..(MAX_LAPS as usize * k) {
        let prev_bead = (start_bead + k - 1) % k;
        let Some((_, prev_activation_id, _)) = find_best_matching_edge(board, start_activation_id, &def.relations[prev_bead], false, &back_seen) else {
            break;
        };
        start_activation_id = prev_activation_id;
        start_bead = prev_bead;
        back_seen.insert(start_activation_id);
    }

    // 2. Walk forward from `(start_activation_id, start_bead)`
    let mut used: FxHashSet<ActivationId> = FxHashSet::default();
    used.insert(start_activation_id);
    let mut slots: Vec<(ActivationId, PhaseId, u32)> = vec![(start_activation_id, def.phases[start_bead], 0)];
    let mut matched_edges: Vec<(EdgeId, RelationId, f32)> = Vec::new();
    let mut cur_activation_id = start_activation_id;
    let mut cur_bead = start_bead;
    let mut step_count: usize = 0;

    for _ in 0..(MAX_LAPS as usize * k) {
        let relation = &def.relations[cur_bead];
        let Some((edge_id, next_activation_id, err)) = find_best_matching_edge(board, cur_activation_id, relation, true, &used) else {
            break;
        };
        used.insert(next_activation_id);
        matched_edges.push((edge_id, relation.relation_id, err));
        step_count += 1;
        cur_bead = (cur_bead + 1) % k;
        let lap = (step_count / k) as u32;
        slots.push((next_activation_id, def.phases[cur_bead], lap));
        cur_activation_id = next_activation_id;
    }

    let mut matches = 0.0f32;
    let mut sum_err = 0.0f32;
    for &(_, _, err) in &matched_edges {
        matches += 1.0 - err;
        sum_err += err;
    }
    let unmatched = k.saturating_sub(matched_edges.len());
    let misses = sum_err + unmatched as f32;
    let mut missed_relation_ids = Vec::new();
    if unmatched > 0 {
        let hit_relation_ids: FxHashSet<RelationId> = matched_edges.iter().map(|&(_, r, _)| r).collect();
        for r in &def.relations {
            if !hit_relation_ids.contains(&r.relation_id) {
                missed_relation_ids.push(r.relation_id);
            }
        }
    }

    let fit = CandidateFit {
        interneuron_id,
        extend_call: None,
        same_channel: check_same_channel(thalamus, board, &slots),
        slots,
        matched_edges,
        missed_relation_ids,
        matches,
        misses,
    };
    if fit.is_eligible() { Some(fit) } else { None }
}

/// Self-Stripping Rule (recognition): attempt to extend an existing live Call `call_id` in place
/// along active edges touching its current tip (`call.phase_id`, `call.step`).
/// An advancing cycle also extends under the Calls covering it.
pub(super) fn fit_extend_live_call(thalamus: &Thalamus, board: &Board, call_id: ActivationId) -> Option<CandidateFit> {
    let call = board.activation(call_id)?;
    if call.kind != NeuronKind::Inter {
        return None;
    }
    let interneuron_id = call.neuron_id;
    let def = thalamus.def_of(interneuron_id)?;
    let k = def.relations.len();
    if k == 0 {
        return None;
    }

    // For open threads & closed spatial shapes, allow extending from ANY boundary bead of `call`
    // in EITHER direction (forward or backward) to swallow missing pieces arriving on later waves!
    // Only an uncovered one extends.
    if !def.is_advancing_cycle() {
        if call.covered_by.is_some() {
            return None;
        }
        return fit_extend_non_advancing_call(thalamus, board, call_id, interneuron_id, def);
    }

    let cur_bead = def.find_phase_idx(call.phase_id)?;

    // Determine next relation from `cur_bead`
    if !def.is_cycle && cur_bead >= k {
        // Already reached the end of an open thread
        return None;
    }
    let first_relation = &def.relations[cur_bead];

    // The edges of a covered Call stand on the Call that covers it at the apex.
    let apex = board.find_apex(call_id);
    let edge_ids = board.edges_by_activation.get(&apex)?;

    // Find best active edge touching `call_id` at its tip (`step == call.step`) whose stack, stripped of
    // the Call and of every Call covering it, matches `first_relation`
    let is_at_tip = |f: &crate::board::ActivationState| {
        f.activation_id == call_id && f.phase_id == call.phase_id && f.step == call.step
    };
    let mut best_first: Option<(EdgeId, ActivationId, f32)> = None;
    for &edge_id in edge_ids {
        let Some(edge) = board.edges.get(&edge_id) else {
            continue;
        };
        let snap = edge.snapshot();
        let ta = edge.top_a();
        let tb = edge.top_b();
        let at_a = edge.a_stack.iter().position(is_at_tip).filter(|&i| i >= 1);
        let at_b = edge.b_stack.iter().position(is_at_tip).filter(|&i| i >= 1);
        let (other_activation_id, err_opt) = if let Some(i) = at_a {
            let stripped_a = &snap.end_a[..i];
            (tb.activation_id, match_oriented(first_relation, stripped_a, &snap.end_b, &snap.offset))
        } else if let Some(i) = at_b {
            let stripped_b = &snap.end_b[..i];
            (ta.activation_id, match_oriented(first_relation, stripped_b, &snap.end_a, &snap.offset.negated()))
        } else {
            continue;
        };
        let Some(err) = err_opt else {
            continue;
        };
        if other_activation_id == call_id || other_activation_id == apex || call.covers.contains(&other_activation_id) {
            continue;
        }
        if board.activation(other_activation_id).map_or(true, |a| a.covered_by.is_some()) {
            continue;
        }
        let better = match best_first {
            None => true,
            Some((beid, _, berr)) => err < berr - 1e-6 || ((err - berr).abs() <= 1e-6 && edge_id < beid),
        };
        if better {
            best_first = Some((edge_id, other_activation_id, err));
        }
    }

    let (first_eid, mut cur_activation_id, first_err) = best_first?;
    let base_step = call.stretch_count as usize; // index of first new step (survives pruning of older children)
    let is_adv = def.is_advancing_cycle();

    let mut used: FxHashSet<ActivationId> = call.covers.iter().copied().collect();
    used.insert(call_id);
    used.insert(cur_activation_id);

    let mut next_bead = if def.is_cycle { (cur_bead + 1) % k } else { cur_bead + 1 };
    let first_lap = if is_adv { (base_step / k) as u32 } else { 0 };
    let mut new_slots = vec![(cur_activation_id, def.phases[next_bead], first_lap)];
    let mut matched_edges = vec![(first_eid, first_relation.relation_id, first_err)];
    let mut step_idx = base_step;

    // Continue greedily forward along any additional uncovered edges (e.g., Frame 10 of x-y: y4->x5->y5!)
    for _ in 0..(MAX_LAPS as usize * k) {
        if !def.is_cycle && next_bead >= k {
            break;
        }
        let relation = &def.relations[next_bead];
        let Some((edge_id, next_activation_id, err)) = find_best_matching_edge(board, cur_activation_id, relation, true, &used) else {
            break;
        };
        used.insert(next_activation_id);
        matched_edges.push((edge_id, relation.relation_id, err));
        step_idx += 1;
        next_bead = if def.is_cycle { (next_bead + 1) % k } else { next_bead + 1 };
        let lap = if is_adv { (step_idx / k) as u32 } else { 0 };
        new_slots.push((next_activation_id, def.phases[next_bead], lap));
        cur_activation_id = next_activation_id;
    }

    let mut matches = 0.0f32;
    let mut misses = 0.0f32;
    for &(_, _, err) in &matched_edges {
        matches += 1.0 - err;
        misses += err;
    }

    let fit = CandidateFit {
        interneuron_id,
        extend_call: Some(call_id),
        same_channel: check_same_channel(thalamus, board, &new_slots),
        slots: new_slots,
        matched_edges,
        missed_relation_ids: Vec::new(),
        matches,
        misses,
    };
    if fit.is_eligible() { Some(fit) } else { None }
}

/// Self-Stripping extension for an open thread or closed spatial shape: checks ANY boundary bead
/// of `call_id` in EITHER direction (forward or backward) for missing relations whose activations
/// arrived on a later wave or later frame, plus any closing edge back onto `call_id`.
fn fit_extend_non_advancing_call(
    thalamus: &Thalamus,
    board: &Board,
    call_id: ActivationId,
    interneuron_id: NeuronId,
    def: &FuncDef,
) -> Option<CandidateFit> {
    let call = board.activation(call_id)?;
    let k = def.relations.len();
    let edge_ids = board.edges_by_activation.get(&call_id)?;

    let mut covered_phases: FxHashSet<PhaseId> = FxHashSet::default();
    for &cid in &call.covers {
        if let Some(parent_state) = board.activation(cid).and_then(|a| a.covered_by) {
            covered_phases.insert(parent_state.phase_id);
        }
    }
    covered_phases.insert(call.phase_id);

    // Search all edges touching `call_id` for the best match to a missing forward or backward relation
    // Tuple: (edge_id, relation_id, err, other_activation_id, target_bead, going_forward)
    let mut best_first: Option<(EdgeId, RelationId, f32, ActivationId, usize, bool)> = None;
    for &edge_id in edge_ids {
        let Some(edge) = board.edges.get(&edge_id) else {
            continue;
        };
        let snap = edge.snapshot();
        let ta = edge.top_a();
        let tb = edge.top_b();
        let (call_phase, stripped_call, other_activation_id, other_stack, call_to_other_off) =
            if ta.activation_id == call_id && snap.end_a.len() >= 2 {
                (ta.phase_id, &snap.end_a[..snap.end_a.len() - 1], tb.activation_id, &snap.end_b[..], snap.offset.clone())
            } else if tb.activation_id == call_id && snap.end_b.len() >= 2 {
                (
                    tb.phase_id,
                    &snap.end_b[..snap.end_b.len() - 1],
                    ta.activation_id,
                    &snap.end_a[..],
                    snap.offset.negated(),
                )
            } else {
                continue;
            };
        if other_activation_id == call_id || call.covers.contains(&other_activation_id) {
            continue;
        }
        if board.activation(other_activation_id).map_or(true, |a| a.covered_by.is_some()) {
            continue;
        }
        let Some(bead_idx) = def.find_phase_idx(call_phase) else {
            continue;
        };

        // Forward candidate: `def.relations[bead_idx]` (`bead_idx -> next_bead`)
        if bead_idx < k {
            let next_bead = if def.is_cycle { (bead_idx + 1) % k } else { bead_idx + 1 };
            if !covered_phases.contains(&def.phases[next_bead]) {
                let relation = &def.relations[bead_idx];
                if let Some(err) = match_oriented(relation, stripped_call, other_stack, &call_to_other_off) {
                    let pick = match best_first {
                        None => true,
                        Some((beid, _, berr, _, _, _)) => {
                            err < berr - 1e-6 || ((err - berr).abs() <= 1e-6 && edge_id < beid)
                        }
                    };
                    if pick {
                        best_first = Some((edge_id, relation.relation_id, err, other_activation_id, next_bead, true));
                    }
                }
            }
        }
        // Backward candidate: `def.relations[prev_idx]` (`prev_idx -> bead_idx`)
        let prev_idx_opt = if bead_idx > 0 {
            Some(bead_idx - 1)
        } else if def.is_cycle {
            Some(k - 1)
        } else {
            None
        };
        if let Some(prev_idx) = prev_idx_opt {
            if !covered_phases.contains(&def.phases[prev_idx]) {
                let relation = &def.relations[prev_idx];
                if let Some(err) = match_oriented(relation, other_stack, stripped_call, &call_to_other_off.negated()) {
                    let pick = match best_first {
                        None => true,
                        Some((beid, _, berr, _, _, _)) => {
                            err < berr - 1e-6 || ((err - berr).abs() <= 1e-6 && edge_id < beid)
                        }
                    };
                    if pick {
                        best_first = Some((edge_id, relation.relation_id, err, other_activation_id, prev_idx, false));
                    }
                }
            }
        }
    }

    let (first_eid, first_relation_id, first_err, mut cur_activation_id, mut cur_bead, going_forward) = best_first?;
    let mut used: FxHashSet<ActivationId> = call.covers.iter().copied().collect();
    used.insert(call_id);
    used.insert(cur_activation_id);
    covered_phases.insert(def.phases[cur_bead]);

    let mut new_slots = vec![(cur_activation_id, def.phases[cur_bead], 0)];
    let mut matched_edges = vec![(first_eid, first_relation_id, first_err)];

    // Continue greedily in `going_forward` direction along any additional missing beads
    for _ in 0..k {
        if going_forward {
            if cur_bead >= k {
                break;
            }
            let next_bead = if def.is_cycle { (cur_bead + 1) % k } else { cur_bead + 1 };
            let relation = &def.relations[cur_bead];
            if covered_phases.contains(&def.phases[next_bead]) {
                // Check if an edge closes back onto `call_id` at `def.phases[next_bead]`!
                if let Some((ceid, cerr)) =
                    find_closing_edge_to_call(board, cur_activation_id, call_id, def.phases[next_bead], relation, true, &matched_edges)
                {
                    matched_edges.push((ceid, relation.relation_id, cerr));
                }
                break;
            }
            let Some((edge_id, next_activation_id, err)) = find_best_matching_edge(board, cur_activation_id, relation, true, &used) else {
                break;
            };
            used.insert(next_activation_id);
            covered_phases.insert(def.phases[next_bead]);
            matched_edges.push((edge_id, relation.relation_id, err));
            new_slots.push((next_activation_id, def.phases[next_bead], 0));
            cur_activation_id = next_activation_id;
            cur_bead = next_bead;
        } else {
            let prev_idx_opt = if cur_bead > 0 {
                Some(cur_bead - 1)
            } else if def.is_cycle {
                Some(k - 1)
            } else {
                None
            };
            let Some(prev_idx) = prev_idx_opt else {
                break;
            };
            let relation = &def.relations[prev_idx];
            if covered_phases.contains(&def.phases[prev_idx]) {
                if let Some((ceid, cerr)) =
                    find_closing_edge_to_call(board, cur_activation_id, call_id, def.phases[prev_idx], relation, false, &matched_edges)
                {
                    matched_edges.push((ceid, relation.relation_id, cerr));
                }
                break;
            }
            let Some((edge_id, prev_activation_id, err)) = find_best_matching_edge(board, cur_activation_id, relation, false, &used) else {
                break;
            };
            used.insert(prev_activation_id);
            covered_phases.insert(def.phases[prev_idx]);
            matched_edges.push((edge_id, relation.relation_id, err));
            new_slots.push((prev_activation_id, def.phases[prev_idx], 0));
            cur_activation_id = prev_activation_id;
            cur_bead = prev_idx;
        }
    }

    let mut matches = 0.0f32;
    let mut misses = 0.0f32;
    for &(_, _, err) in &matched_edges {
        matches += 1.0 - err;
        misses += err;
    }
    let fit = CandidateFit {
        interneuron_id,
        extend_call: Some(call_id),
        same_channel: check_same_channel(thalamus, board, &new_slots),
        slots: new_slots,
        matched_edges,
        missed_relation_ids: Vec::new(),
        matches,
        misses,
    };
    if fit.is_eligible() { Some(fit) } else { None }
}

/// Score a single edge connecting `from_activation_id` back to `call_id` at `target_phase`
/// by stripping `call_id` off the call's stack end.
fn match_closing_edge_to_call(
    edge: &crate::board::Edge,
    from_activation_id: ActivationId,
    call_id: ActivationId,
    target_phase: PhaseId,
    relation: &crate::dictionary::Relation,
    forward: bool,
) -> Option<f32> {

    // Match `from -> call` when `top_a` is `from_activation_id` and `top_b` is `call_id@target_phase`.
    let snap = edge.snapshot();
    let top_a = edge.top_a();
    let top_b = edge.top_b();
    let is_forward_ends = top_a.activation_id == from_activation_id
        && top_b.activation_id == call_id
        && top_b.phase_id == target_phase
        && snap.end_b.len() >= 2;
    if is_forward_ends {
        let stripped_b = &snap.end_b[..snap.end_b.len() - 1];
        return if forward {
            match_oriented(relation, &snap.end_a, stripped_b, &snap.offset)
        } else {
            match_oriented(relation, stripped_b, &snap.end_a, &snap.offset.negated())
        };
    }

    // Match `call -> from` when `top_b` is `from_activation_id` and `top_a` is `call_id@target_phase`.
    let is_reverse_ends = top_b.activation_id == from_activation_id
        && top_a.activation_id == call_id
        && top_a.phase_id == target_phase
        && snap.end_a.len() >= 2;
    if !is_reverse_ends {
        return None;
    }
    let stripped_a = &snap.end_a[..snap.end_a.len() - 1];
    if forward {
        match_oriented(relation, &snap.end_b, stripped_a, &snap.offset.negated())
    } else {
        match_oriented(relation, stripped_a, &snap.end_b, &snap.offset)
    }
}

/// Find an active edge connecting uncovered `from_activation_id` back to `call_id` at `target_phase`
/// (stripping `call_id` off the call's end) to complete a closed shape's closing relation.
fn find_closing_edge_to_call(
    board: &Board,
    from_activation_id: ActivationId,
    call_id: ActivationId,
    target_phase: PhaseId,
    relation: &crate::dictionary::Relation,
    forward: bool,
    already_used: &[(EdgeId, RelationId, f32)],
) -> Option<(EdgeId, f32)> {

    // Scan active edges incident on `from_activation_id` and keep the lowest-error unused closing edge.
    let edge_ids = board.edges_by_activation.get(&from_activation_id)?;
    let mut best: Option<(EdgeId, f32)> = None;
    for &edge_id in edge_ids {
        if already_used.iter().any(|&(used_id, _, _)| used_id == edge_id) {
            continue;
        }
        let Some(edge) = board.edges.get(&edge_id) else {
            continue;
        };
        let Some(err) = match_closing_edge_to_call(edge, from_activation_id, call_id, target_phase, relation, forward) else {
            continue;
        };
        let is_better = best
            .map_or(true, |(best_id, best_err)| err < best_err - 1e-6 || ((err - best_err).abs() <= 1e-6 && edge_id < best_id));
        if is_better {
            best = Some((edge_id, err));
        }
    }
    best
}

/// Recognition Finding & Fitting:
/// Given active `EdgeId`s to probe (or restricted to one newly created `only_interneuron_id`),
/// find all eligible deduplicated `CandidateFit`s on the board.
pub fn find_and_fit(
    thalamus: &Thalamus,
    board: &Board,
    edge_ids: &[EdgeId],
    only_interneuron_id: Option<NeuronId>,
) -> Vec<CandidateFit> {
    // Deduplication key: `(interneuron_id, extend_call, sorted_activation_ids)`
    let mut best_by_key: FxHashMap<(NeuronId, Option<ActivationId>, Vec<ActivationId>), CandidateFit> = FxHashMap::default();
    let mut record = |fit: CandidateFit| {
        let mut activations: Vec<ActivationId> = fit.slots.iter().map(|&(a, _, _)| a).collect();
        activations.sort_unstable();
        let key = (fit.interneuron_id, fit.extend_call, activations);
        let replace = match best_by_key.get(&key) {
            None => true,
            Some(old) => {
                fit.net_savings() > old.net_savings() + 1e-6
                    || ((fit.net_savings() - old.net_savings()).abs() <= 1e-6 && fit.misses < old.misses)
            }
        };
        if replace {
            best_by_key.insert(key, fit);
        }
    };

    let mut checked_live_calls: FxHashSet<ActivationId> = FxHashSet::default();
    // Avoid fitting the exact same `(interneuron_id, relation_idx, edge_id)` multiple times
    let mut checked_anchors: FxHashSet<(NeuronId, usize, EdgeId)> = FxHashSet::default();

    for &edge_id in edge_ids {
        let Some(edge) = board.edges.get(&edge_id) else {
            continue;
        };
        let ta = edge.top_a();
        let tb = edge.top_b();
        let snap = edge.snapshot();

        // 1. Self-Stripping live-Call notifications: the Call on top of each end, and every
        //    covered Call beneath it, which extends under its cover when it is an advancing cycle.
        for frame in edge.a_stack.iter().chain(edge.b_stack.iter()) {
            let Some(activation) = board.activation(frame.activation_id) else {
                continue;
            };
            if activation.kind != NeuronKind::Inter || !only_interneuron_id.map_or(true, |o| o == activation.neuron_id) {
                continue;
            }
            if !checked_live_calls.insert(frame.activation_id) {
                continue;
            }
            if let Some(fit) = fit_extend_live_call(thalamus, board, frame.activation_id) {
                record(fit);
            }
        }

        // 2. Outgoing `listeners` lookup from BOTH ends (`+offset` from `a`, `-offset` from `b`)
        let mut candidate_interneuron_ids: Vec<NeuronId> = Vec::new();
        if let Some(only) = only_interneuron_id {
            candidate_interneuron_ids.push(only);
        } else {
            if let Some(na) = thalamus.neuron(ta.neuron_id) {
                if let Some(list) = na.listeners.get(&(tb.neuron_id, edge.offset.clone())) {
                    candidate_interneuron_ids.extend(list.iter().copied());
                }
            }
            if let Some(nb) = thalamus.neuron(tb.neuron_id) {
                if let Some(list) = nb.listeners.get(&(ta.neuron_id, edge.offset.negated())) {
                    candidate_interneuron_ids.extend(list.iter().copied());
                }
            }
            candidate_interneuron_ids.sort_unstable();
            candidate_interneuron_ids.dedup();
        }

        for interneuron_id in candidate_interneuron_ids {
            if !thalamus.registry.is_alive(interneuron_id) {
                continue;
            }
            let Some(def) = thalamus.def_of(interneuron_id) else {
                continue;
            };
            if def.is_empty() {
                continue;
            }
            for (r_idx, relation) in def.relations.iter().enumerate() {
                if !checked_anchors.insert((interneuron_id, r_idx, edge_id)) {
                    continue;
                }
                // Try matching forward (`ta -> tb`, `+offset`) and reversed (`tb -> ta`, `-offset`)
                let mut attempts = Vec::with_capacity(2);
                if let Some(err) = match_oriented(relation, &snap.end_a, &snap.end_b, &snap.offset) {
                    attempts.push((ta.activation_id, tb.activation_id, err));
                }
                if let Some(err) = match_oriented(relation, &snap.end_b, &snap.end_a, &snap.offset.negated()) {
                    attempts.push((tb.activation_id, ta.activation_id, err));
                }
                for (a_activation_id, b_activation_id, err) in attempts {
                    let fit_opt = if !def.is_cycle {
                        fit_open_thread(thalamus, board, interneuron_id, def, r_idx, edge_id, a_activation_id, b_activation_id, err)
                    } else if def.is_closed_shape() {
                        fit_closed_shape(thalamus, board, interneuron_id, def, r_idx, edge_id, a_activation_id, b_activation_id, err)
                    } else {
                        fit_advancing_cycle(thalamus, board, interneuron_id, def, r_idx, a_activation_id)
                    };
                    if let Some(fit) = fit_opt {
                        record(fit);
                    }
                }
            }
        }
    }

    best_by_key.into_values().collect()
}
