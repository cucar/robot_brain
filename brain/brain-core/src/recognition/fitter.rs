/// Finding (R53), Origin-Free Thread/Loop Fitting (D31, D54), and Self-Stripping live-Call extension (D34).

use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use super::candidate_fit::CandidateFit;
use crate::board::Board;
use crate::dictionary::{match_oriented, FuncDef};
use crate::storage::Thalamus;
use crate::types::*;

/// Check if all activations in `slots` come from the same single channel (for optional R50 toggle).
fn check_same_channel(thalamus: &Thalamus, slots: &[(ActivationId, PhaseId, u32)]) -> bool {
    let mut ch: Option<Option<ChannelId>> = None;
    for &(aid, _, _) in slots {
        let Some(act) = thalamus.board.act(aid) else {
            return false;
        };
        let n_ch = thalamus.registry.get(act.neuron).and_then(|f| f.channel);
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

/// Find the best active edge touching `from_act` that matches `rel` in the requested direction
/// (`forward == true`: `from_act` at `end_a`, returns `end_b.top.act`;
///  `forward == false`: `from_act` at `end_b`, returns `end_a.top.act`),
/// avoiding any activation in `exclude`.
fn find_best_matching_edge(
    board: &Board,
    from_act: ActivationId,
    rel: &crate::dictionary::FuncRelation,
    forward: bool,
    exclude: &FxHashSet<ActivationId>,
) -> Option<(EdgeId, ActivationId, f32)> {
    let eids = board.edges_by_act.get(&from_act)?;
    let mut best: Option<(EdgeId, ActivationId, f32)> = None;
    for &eid in eids {
        let Some(edge) = board.edges.get(&eid) else {
            continue;
        };
        let snap = edge.snapshot();
        let ta = edge.top_a().activation_id;
        let tb = edge.top_b().activation_id;
        let (other_act, err_opt) = if forward {
            if ta == from_act {
                (tb, match_oriented(rel, &snap.end_a, &snap.end_b, &snap.offset))
            } else if tb == from_act {
                (ta, match_oriented(rel, &snap.end_b, &snap.end_a, &snap.offset.negated()))
            } else {
                continue;
            }
        } else if tb == from_act {
            (ta, match_oriented(rel, &snap.end_a, &snap.end_b, &snap.offset))
        } else if ta == from_act {
            (tb, match_oriented(rel, &snap.end_b, &snap.end_a, &snap.offset.negated()))
        } else {
            continue;
        };
        let Some(err) = err_opt else {
            continue;
        };
        if exclude.contains(&other_act) {
            continue;
        }
        // Other end must be uncovered
        if board.act(other_act).map_or(true, |a| a.covered_by.is_some()) {
            continue;
        }
        let better = match best {
            None => true,
            Some((beid, _, berr)) => err < berr - 1e-6 || ((err - berr).abs() <= 1e-6 && eid < beid),
        };
        if better {
            best = Some((eid, other_act, err));
        }
    }
    best
}

/// Fit an open thread (`!def.is_cycle`) anchored on `rels[anchor_rel_idx]` matching `anchor_edge`.
fn fit_open_thread(
    thalamus: &Thalamus,
    inter: NeuronId,
    def: &FuncDef,
    anchor_rel_idx: usize,
    anchor_eid: EdgeId,
    anchor_a: ActivationId,
    anchor_b: ActivationId,
    anchor_err: f32,
) -> Option<CandidateFit> {
    let board = &thalamus.board;
    let k = def.rels.len();
    let mut placed: Vec<Option<ActivationId>> = vec![None; k + 1];
    let mut used: FxHashSet<ActivationId> = FxHashSet::default();
    placed[anchor_rel_idx] = Some(anchor_a);
    placed[anchor_rel_idx + 1] = Some(anchor_b);
    used.insert(anchor_a);
    used.insert(anchor_b);

    let mut matched_by_rel: Vec<Option<(EdgeId, f32)>> = vec![None; k];
    matched_by_rel[anchor_rel_idx] = Some((anchor_eid, anchor_err));

    // Walk backward from `anchor_rel_idx - 1` down to `0`
    for i in (0..anchor_rel_idx).rev() {
        let Some(cur_b) = placed[i + 1] else {
            break;
        };
        let Some((eid, next_a, err)) = find_best_matching_edge(board, cur_b, &def.rels[i], false, &used) else {
            break;
        };
        placed[i] = Some(next_a);
        used.insert(next_a);
        matched_by_rel[i] = Some((eid, err));
    }

    // Walk forward from `anchor_rel_idx + 1` up to `k - 1`
    for i in (anchor_rel_idx + 1)..k {
        let Some(cur_a) = placed[i] else {
            break;
        };
        let Some((eid, next_b, err)) = find_best_matching_edge(board, cur_a, &def.rels[i], true, &used) else {
            break;
        };
        placed[i + 1] = Some(next_b);
        used.insert(next_b);
        matched_by_rel[i] = Some((eid, err));
    }

    let mut slots = Vec::new();
    for (bead_idx, aid_opt) in placed.into_iter().enumerate() {
        if let Some(aid) = aid_opt {
            slots.push((aid, def.phases[bead_idx], 0));
        }
    }
    let mut matched_edges = Vec::new();
    let mut missed_rels = Vec::new();
    let mut matches = 0.0f32;
    let mut misses = 0.0f32;
    for (i, m) in matched_by_rel.into_iter().enumerate() {
        let rid = def.rels[i].rel_id;
        match m {
            Some((eid, err)) => {
                matched_edges.push((eid, rid, err));
                matches += 1.0 - err;
                misses += err;
            }
            None => {
                missed_rels.push(rid);
                misses += 1.0;
            }
        }
    }
    let fit = CandidateFit {
        inter,
        extend_call: None,
        same_channel: check_same_channel(thalamus, &slots),
        slots,
        matched_edges,
        missed_rels,
        matches,
        misses,
    };
    if fit.is_eligible() { Some(fit) } else { None }
}

/// Fit a closed spatial shape (`def.is_closed_shape()`, `lap == 0`) anchored on `rels[anchor_rel_idx]`.
fn fit_closed_shape(
    thalamus: &Thalamus,
    inter: NeuronId,
    def: &FuncDef,
    anchor_rel_idx: usize,
    anchor_eid: EdgeId,
    anchor_a: ActivationId,
    anchor_b: ActivationId,
    anchor_err: f32,
) -> Option<CandidateFit> {
    let board = &thalamus.board;
    let k = def.rels.len();
    let mut placed: Vec<Option<ActivationId>> = vec![None; k];
    let mut used: FxHashSet<ActivationId> = FxHashSet::default();
    let b0 = anchor_rel_idx;
    let b1 = (anchor_rel_idx + 1) % k;
    placed[b0] = Some(anchor_a);
    placed[b1] = Some(anchor_b);
    used.insert(anchor_a);
    used.insert(anchor_b);

    let mut matched_by_rel: Vec<Option<(EdgeId, f32)>> = vec![None; k];
    matched_by_rel[anchor_rel_idx] = Some((anchor_eid, anchor_err));

    // Helper: check if an active edge exists directly between two already-placed beads `u` and `v` for `rels[r_idx]`
    let match_between = |u_act: ActivationId, v_act: ActivationId, r_idx: usize| -> Option<(EdgeId, f32)> {
        let rel = &def.rels[r_idx];
        let eids = board.edges_by_act.get(&u_act)?;
        let mut best: Option<(EdgeId, f32)> = None;
        for &eid in eids {
            let Some(edge) = board.edges.get(&eid) else {
                continue;
            };
            let ta = edge.top_a().activation_id;
            let tb = edge.top_b().activation_id;
            let snap = edge.snapshot();
            let err_opt = if ta == u_act && tb == v_act {
                match_oriented(rel, &snap.end_a, &snap.end_b, &snap.offset)
            } else if tb == u_act && ta == v_act {
                match_oriented(rel, &snap.end_b, &snap.end_a, &snap.offset.negated())
            } else {
                continue;
            };
            if let Some(err) = err_opt {
                if best.map_or(true, |(beid, berr)| err < berr - 1e-6 || ((err - berr).abs() <= 1e-6 && eid < beid)) {
                    best = Some((eid, err));
                }
            }
        }
        best
    };

    // Walk forward round the loop from `b1`
    let mut cur = b1;
    for _ in 1..k {
        let next = (cur + 1) % k;
        let Some(cur_act) = placed[cur] else {
            break;
        };
        if let Some(target_act) = placed[next] {
            if matched_by_rel[cur].is_none() {
                if let Some((eid, err)) = match_between(cur_act, target_act, cur) {
                    matched_by_rel[cur] = Some((eid, err));
                }
            }
            break;
        }
        let Some((eid, next_act, err)) = find_best_matching_edge(board, cur_act, &def.rels[cur], true, &used) else {
            break;
        };
        placed[next] = Some(next_act);
        used.insert(next_act);
        matched_by_rel[cur] = Some((eid, err));
        cur = next;
    }

    // Walk backward from `b0` in case a missing edge stopped the forward walk early (e.g., 3-sided Hollow Square!)
    let mut cur_back = b0;
    for _ in 1..k {
        let prev = (cur_back + k - 1) % k;
        if matched_by_rel[prev].is_some() {
            break;
        }
        let Some(cur_act) = placed[cur_back] else {
            break;
        };
        if let Some(prev_act) = placed[prev] {
            if let Some((eid, err)) = match_between(prev_act, cur_act, prev) {
                matched_by_rel[prev] = Some((eid, err));
            }
            break;
        }
        let Some((eid, prev_act, err)) = find_best_matching_edge(board, cur_act, &def.rels[prev], false, &used) else {
            break;
        };
        placed[prev] = Some(prev_act);
        used.insert(prev_act);
        matched_by_rel[prev] = Some((eid, err));
        cur_back = prev;
    }

    // Final check for any remaining unmatched relation whose BOTH beads got placed (closing the loop)
    for i in 0..k {
        if matched_by_rel[i].is_none() {
            if let (Some(u), Some(v)) = (placed[i], placed[(i + 1) % k]) {
                if let Some((eid, err)) = match_between(u, v, i) {
                    matched_by_rel[i] = Some((eid, err));
                }
            }
        }
    }

    let mut slots = Vec::new();
    for (bead_idx, aid_opt) in placed.into_iter().enumerate() {
        if let Some(aid) = aid_opt {
            slots.push((aid, def.phases[bead_idx], 0));
        }
    }
    let mut matched_edges = Vec::new();
    let mut missed_rels = Vec::new();
    let mut matches = 0.0f32;
    let mut misses = 0.0f32;
    for (i, m) in matched_by_rel.into_iter().enumerate() {
        let rid = def.rels[i].rel_id;
        match m {
            Some((eid, err)) => {
                matched_edges.push((eid, rid, err));
                matches += 1.0 - err;
                misses += err;
            }
            None => {
                missed_rels.push(rid);
                misses += 1.0;
            }
        }
    }
    let fit = CandidateFit {
        inter,
        extend_call: None,
        same_channel: check_same_channel(thalamus, &slots),
        slots,
        matched_edges,
        missed_rels,
        matches,
        misses,
    };
    if fit.is_eligible() { Some(fit) } else { None }
}

/// Fit an advancing cycle (`def.is_advancing_cycle()`, e.g. `W — W` or `x → y → x`):
/// 1. Rewind backward to the earliest activation of the streak so `lap = 0` always starts at the start.
/// 2. Walk forward cyclically accumulating `lap = (step / K) as u32`.
/// 3. Enforce strict `D54` (`matches > misses`, NO half-lap cycle exception!).
fn fit_advancing_cycle(
    thalamus: &Thalamus,
    inter: NeuronId,
    def: &FuncDef,
    anchor_rel_idx: usize,
    anchor_a: ActivationId,
) -> Option<CandidateFit> {
    let board = &thalamus.board;
    let k = def.rels.len();
    // 1. Rewind backward to the start of the streak
    let mut start_act = anchor_a;
    let mut start_bead = anchor_rel_idx;
    let mut back_seen: FxHashSet<ActivationId> = FxHashSet::default();
    back_seen.insert(start_act);
    for _ in 0..(MAX_LAPS as usize * k) {
        let prev_bead = (start_bead + k - 1) % k;
        let Some((_, prev_act, _)) = find_best_matching_edge(board, start_act, &def.rels[prev_bead], false, &back_seen) else {
            break;
        };
        start_act = prev_act;
        start_bead = prev_bead;
        back_seen.insert(start_act);
    }

    // 2. Walk forward from `(start_act, start_bead)`
    let mut used: FxHashSet<ActivationId> = FxHashSet::default();
    used.insert(start_act);
    let mut slots: Vec<(ActivationId, PhaseId, u32)> = vec![(start_act, def.phases[start_bead], 0)];
    let mut matched_edges: Vec<(EdgeId, RelId, f32)> = Vec::new();
    let mut cur_act = start_act;
    let mut cur_bead = start_bead;
    let mut step_count: usize = 0;

    for _ in 0..(MAX_LAPS as usize * k) {
        let rel = &def.rels[cur_bead];
        let Some((eid, next_act, err)) = find_best_matching_edge(board, cur_act, rel, true, &used) else {
            break;
        };
        used.insert(next_act);
        matched_edges.push((eid, rel.rel_id, err));
        step_count += 1;
        cur_bead = (cur_bead + 1) % k;
        let lap = (step_count / k) as u32;
        slots.push((next_act, def.phases[cur_bead], lap));
        cur_act = next_act;
    }

    let mut matches = 0.0f32;
    let mut sum_err = 0.0f32;
    for &(_, _, err) in &matched_edges {
        matches += 1.0 - err;
        sum_err += err;
    }
    let unmatched = k.saturating_sub(matched_edges.len());
    let misses = sum_err + unmatched as f32;
    let mut missed_rels = Vec::new();
    if unmatched > 0 {
        let hit_rids: FxHashSet<RelId> = matched_edges.iter().map(|&(_, r, _)| r).collect();
        for r in &def.rels {
            if !hit_rids.contains(&r.rel_id) {
                missed_rels.push(r.rel_id);
            }
        }
    }

    let fit = CandidateFit {
        inter,
        extend_call: None,
        same_channel: check_same_channel(thalamus, &slots),
        slots,
        matched_edges,
        missed_rels,
        matches,
        misses,
    };
    if fit.is_eligible() { Some(fit) } else { None }
}

/// Self-Stripping Rule (D34, Pass 1): attempt to extend an existing live Call `call_id` in place
/// along active edges touching its current tip (`call.phase_id`, `call.step`).
/// An advancing cycle also extends under the Calls covering it.
pub(super) fn fit_extend_live_call(thalamus: &Thalamus, call_id: ActivationId) -> Option<CandidateFit> {
    let board = &thalamus.board;
    let call = board.act(call_id)?;
    if call.kind != NeuronKind::Inter {
        return None;
    }
    let inter = call.neuron;
    let def = thalamus.def_of(inter)?;
    let k = def.rels.len();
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
        return fit_extend_non_advancing_call(thalamus, call_id, inter, def);
    }

    let cur_bead = def.find_phase_idx(call.phase_id)?;

    // Determine next relation from `cur_bead`
    if !def.is_cycle && cur_bead >= k {
        // Already reached the end of an open thread
        return None;
    }
    let first_rel = &def.rels[cur_bead];

    // The edges of a covered Call stand on the Call that covers it at the apex.
    let apex = board.find_apex(call_id);
    let eids = board.edges_by_act.get(&apex)?;

    // Find best active edge touching `call_id` at its tip (`step == call.step`) whose stack, stripped of
    // the Call and of every Call covering it, matches `first_rel`
    let is_at_tip = |f: &crate::board::ActivationState| {
        f.activation_id == call_id && f.phase_id == call.phase_id && f.step == call.step
    };
    let mut best_first: Option<(EdgeId, ActivationId, f32)> = None;
    for &eid in eids {
        let Some(edge) = board.edges.get(&eid) else {
            continue;
        };
        let snap = edge.snapshot();
        let ta = edge.top_a();
        let tb = edge.top_b();
        let at_a = edge.end_a.iter().position(is_at_tip).filter(|&i| i >= 1);
        let at_b = edge.end_b.iter().position(is_at_tip).filter(|&i| i >= 1);
        let (other_act, err_opt) = if let Some(i) = at_a {
            let stripped_a = &snap.end_a[..i];
            (tb.activation_id, match_oriented(first_rel, stripped_a, &snap.end_b, &snap.offset))
        } else if let Some(i) = at_b {
            let stripped_b = &snap.end_b[..i];
            (ta.activation_id, match_oriented(first_rel, stripped_b, &snap.end_a, &snap.offset.negated()))
        } else {
            continue;
        };
        let Some(err) = err_opt else {
            continue;
        };
        if other_act == call_id || other_act == apex || call.covers.contains(&other_act) {
            continue;
        }
        if board.act(other_act).map_or(true, |a| a.covered_by.is_some()) {
            continue;
        }
        let better = match best_first {
            None => true,
            Some((beid, _, berr)) => err < berr - 1e-6 || ((err - berr).abs() <= 1e-6 && eid < beid),
        };
        if better {
            best_first = Some((eid, other_act, err));
        }
    }

    let (first_eid, mut cur_act, first_err) = best_first?;
    let base_step = call.stretch_count as usize; // index of first new step (survives pruning of older children)
    let is_adv = def.is_advancing_cycle();

    let mut used: FxHashSet<ActivationId> = call.covers.iter().copied().collect();
    used.insert(call_id);
    used.insert(cur_act);

    let mut next_bead = if def.is_cycle { (cur_bead + 1) % k } else { cur_bead + 1 };
    let first_lap = if is_adv { (base_step / k) as u32 } else { 0 };
    let mut new_slots = vec![(cur_act, def.phases[next_bead], first_lap)];
    let mut matched_edges = vec![(first_eid, first_rel.rel_id, first_err)];
    let mut step_idx = base_step;

    // Continue greedily forward along any additional uncovered edges (e.g., Frame 10 of x-y: y4->x5->y5!)
    for _ in 0..(MAX_LAPS as usize * k) {
        if !def.is_cycle && next_bead >= k {
            break;
        }
        let rel = &def.rels[next_bead];
        let Some((eid, next_act, err)) = find_best_matching_edge(board, cur_act, rel, true, &used) else {
            break;
        };
        used.insert(next_act);
        matched_edges.push((eid, rel.rel_id, err));
        step_idx += 1;
        next_bead = if def.is_cycle { (next_bead + 1) % k } else { next_bead + 1 };
        let lap = if is_adv { (step_idx / k) as u32 } else { 0 };
        new_slots.push((next_act, def.phases[next_bead], lap));
        cur_act = next_act;
    }

    let mut matches = 0.0f32;
    let mut misses = 0.0f32;
    for &(_, _, err) in &matched_edges {
        matches += 1.0 - err;
        misses += err;
    }

    let fit = CandidateFit {
        inter,
        extend_call: Some(call_id),
        same_channel: check_same_channel(thalamus, &new_slots),
        slots: new_slots,
        matched_edges,
        missed_rels: Vec::new(),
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
    call_id: ActivationId,
    inter: NeuronId,
    def: &FuncDef,
) -> Option<CandidateFit> {
    let board = &thalamus.board;
    let call = board.act(call_id)?;
    let k = def.rels.len();
    let eids = board.edges_by_act.get(&call_id)?;

    let mut covered_phases: FxHashSet<PhaseId> = FxHashSet::default();
    for &cid in &call.covers {
        if let Some(parent_state) = board.act(cid).and_then(|a| a.covered_by) {
            covered_phases.insert(parent_state.phase_id);
        }
    }
    covered_phases.insert(call.phase_id);

    // Search all edges touching `call_id` for the best match to a missing forward or backward relation
    // Tuple: (eid, rel_id, err, other_act, target_bead, going_forward)
    let mut best_first: Option<(EdgeId, RelId, f32, ActivationId, usize, bool)> = None;
    for &eid in eids {
        let Some(edge) = board.edges.get(&eid) else {
            continue;
        };
        let snap = edge.snapshot();
        let ta = edge.top_a();
        let tb = edge.top_b();
        let (call_phase, stripped_call, other_act, other_stack, call_to_other_off) =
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
        if other_act == call_id || call.covers.contains(&other_act) {
            continue;
        }
        if board.act(other_act).map_or(true, |a| a.covered_by.is_some()) {
            continue;
        }
        let Some(bead_idx) = def.find_phase_idx(call_phase) else {
            continue;
        };

        // Forward candidate: `def.rels[bead_idx]` (`bead_idx -> next_bead`)
        if bead_idx < k {
            let next_bead = if def.is_cycle { (bead_idx + 1) % k } else { bead_idx + 1 };
            if !covered_phases.contains(&def.phases[next_bead]) {
                let rel = &def.rels[bead_idx];
                if let Some(err) = match_oriented(rel, stripped_call, other_stack, &call_to_other_off) {
                    let pick = match best_first {
                        None => true,
                        Some((beid, _, berr, _, _, _)) => {
                            err < berr - 1e-6 || ((err - berr).abs() <= 1e-6 && eid < beid)
                        }
                    };
                    if pick {
                        best_first = Some((eid, rel.rel_id, err, other_act, next_bead, true));
                    }
                }
            }
        }
        // Backward candidate: `def.rels[prev_idx]` (`prev_idx -> bead_idx`)
        let prev_idx_opt = if bead_idx > 0 {
            Some(bead_idx - 1)
        } else if def.is_cycle {
            Some(k - 1)
        } else {
            None
        };
        if let Some(prev_idx) = prev_idx_opt {
            if !covered_phases.contains(&def.phases[prev_idx]) {
                let rel = &def.rels[prev_idx];
                if let Some(err) = match_oriented(rel, other_stack, stripped_call, &call_to_other_off.negated()) {
                    let pick = match best_first {
                        None => true,
                        Some((beid, _, berr, _, _, _)) => {
                            err < berr - 1e-6 || ((err - berr).abs() <= 1e-6 && eid < beid)
                        }
                    };
                    if pick {
                        best_first = Some((eid, rel.rel_id, err, other_act, prev_idx, false));
                    }
                }
            }
        }
    }

    let (first_eid, first_rid, first_err, mut cur_act, mut cur_bead, going_forward) = best_first?;
    let mut used: FxHashSet<ActivationId> = call.covers.iter().copied().collect();
    used.insert(call_id);
    used.insert(cur_act);
    covered_phases.insert(def.phases[cur_bead]);

    let mut new_slots = vec![(cur_act, def.phases[cur_bead], 0)];
    let mut matched_edges = vec![(first_eid, first_rid, first_err)];

    // Continue greedily in `going_forward` direction along any additional missing beads
    for _ in 0..k {
        if going_forward {
            if cur_bead >= k {
                break;
            }
            let next_bead = if def.is_cycle { (cur_bead + 1) % k } else { cur_bead + 1 };
            let rel = &def.rels[cur_bead];
            if covered_phases.contains(&def.phases[next_bead]) {
                // Check if an edge closes back onto `call_id` at `def.phases[next_bead]`!
                if let Some((ceid, cerr)) =
                    find_closing_edge_to_call(board, cur_act, call_id, def.phases[next_bead], rel, true, &matched_edges)
                {
                    matched_edges.push((ceid, rel.rel_id, cerr));
                }
                break;
            }
            let Some((eid, next_act, err)) = find_best_matching_edge(board, cur_act, rel, true, &used) else {
                break;
            };
            used.insert(next_act);
            covered_phases.insert(def.phases[next_bead]);
            matched_edges.push((eid, rel.rel_id, err));
            new_slots.push((next_act, def.phases[next_bead], 0));
            cur_act = next_act;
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
            let rel = &def.rels[prev_idx];
            if covered_phases.contains(&def.phases[prev_idx]) {
                if let Some((ceid, cerr)) =
                    find_closing_edge_to_call(board, cur_act, call_id, def.phases[prev_idx], rel, false, &matched_edges)
                {
                    matched_edges.push((ceid, rel.rel_id, cerr));
                }
                break;
            }
            let Some((eid, prev_act, err)) = find_best_matching_edge(board, cur_act, rel, false, &used) else {
                break;
            };
            used.insert(prev_act);
            covered_phases.insert(def.phases[prev_idx]);
            matched_edges.push((eid, rel.rel_id, err));
            new_slots.push((prev_act, def.phases[prev_idx], 0));
            cur_act = prev_act;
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
        inter,
        extend_call: Some(call_id),
        same_channel: check_same_channel(thalamus, &new_slots),
        slots: new_slots,
        matched_edges,
        missed_rels: Vec::new(),
        matches,
        misses,
    };
    if fit.is_eligible() { Some(fit) } else { None }
}

/// Find an active edge connecting uncovered `from_act` back to `call_id` at `target_phase`
/// (stripping `call_id` off the call's end) to complete a closed shape's closing relation.
fn find_closing_edge_to_call(
    board: &Board,
    from_act: ActivationId,
    call_id: ActivationId,
    target_phase: PhaseId,
    rel: &crate::dictionary::FuncRelation,
    forward: bool,
    already_used: &[(EdgeId, RelId, f32)],
) -> Option<(EdgeId, f32)> {
    let eids = board.edges_by_act.get(&from_act)?;
    let mut best: Option<(EdgeId, f32)> = None;
    for &eid in eids {
        if already_used.iter().any(|&(u, _, _)| u == eid) {
            continue;
        }
        let Some(edge) = board.edges.get(&eid) else {
            continue;
        };
        let snap = edge.snapshot();
        let ta = edge.top_a();
        let tb = edge.top_b();
        let err_opt = if ta.activation_id == from_act
            && tb.activation_id == call_id
            && tb.phase_id == target_phase
            && snap.end_b.len() >= 2
        {
            let sb = &snap.end_b[..snap.end_b.len() - 1];
            if forward {
                match_oriented(rel, &snap.end_a, sb, &snap.offset)
            } else {
                match_oriented(rel, sb, &snap.end_a, &snap.offset.negated())
            }
        } else if tb.activation_id == from_act
            && ta.activation_id == call_id
            && ta.phase_id == target_phase
            && snap.end_a.len() >= 2
        {
            let sa = &snap.end_a[..snap.end_a.len() - 1];
            if forward {
                match_oriented(rel, &snap.end_b, sa, &snap.offset.negated())
            } else {
                match_oriented(rel, sa, &snap.end_b, &snap.offset)
            }
        } else {
            continue;
        };
        if let Some(err) = err_opt {
            if best.map_or(true, |(be, berr)| err < berr - 1e-6 || ((err - berr).abs() <= 1e-6 && eid < be)) {
                best = Some((eid, err));
            }
        }
    }
    best
}

/// Pass 1 Finding & Fitting (`R53`, `D31`, `D54`):
/// Given active `EdgeId`s to probe (or restricted to one newly created `only_inter`),
/// find all eligible deduplicated `CandidateFit`s on the board.
pub fn find_and_fit(
    thalamus: &Thalamus,
    edge_ids: &[EdgeId],
    only_inter: Option<NeuronId>,
) -> Vec<CandidateFit> {
    let board = &thalamus.board;
    // Deduplication key: `(inter, extend_call, sorted_act_ids)`
    let mut best_by_key: FxHashMap<(NeuronId, Option<ActivationId>, Vec<ActivationId>), CandidateFit> = FxHashMap::default();
    let mut record = |fit: CandidateFit| {
        let mut acts: Vec<ActivationId> = fit.slots.iter().map(|&(a, _, _)| a).collect();
        acts.sort_unstable();
        let key = (fit.inter, fit.extend_call, acts);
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

    // 1. Self-Stripping live-Call notifications (D34): the Call on top of each end, and every covered Call beneath
    //    it, which extends under its cover when it is an advancing cycle; each Call is fit at the first edge it is met.
    let mut checked_live_calls: FxHashSet<ActivationId> = FxHashSet::default();
    let live_calls: Vec<Vec<ActivationId>> = edge_ids
        .iter()
        .map(|eid| {
            let Some(edge) = board.edges.get(eid) else {
                return Vec::new();
            };
            edge.end_a
                .iter()
                .chain(edge.end_b.iter())
                .filter(|frame| {
                    board.act(frame.activation_id).map_or(false, |act| {
                        act.kind == NeuronKind::Inter && only_inter.map_or(true, |o| o == act.neuron)
                    })
                })
                .map(|frame| frame.activation_id)
                .filter(|&aid| checked_live_calls.insert(aid))
                .collect()
        })
        .collect();
    // An edge listed twice is anchored only the first time: its anchors are all checked then.
    let mut checked_edges: FxHashSet<EdgeId> = FxHashSet::default();
    let first_time: Vec<bool> = edge_ids.iter().map(|&eid| checked_edges.insert(eid)).collect();

    // 2. Every fit is read side by side, each edge's in the order one pass over the edges reads them.
    let read = |at: usize| {
        let live: Vec<CandidateFit> =
            live_calls[at].iter().filter_map(|&aid| fit_extend_live_call(thalamus, aid)).collect();
        let anchored = if first_time[at] { fit_anchored(thalamus, edge_ids[at], only_inter) } else { Vec::new() };
        (live, anchored)
    };
    let fits: Vec<(Vec<CandidateFit>, Vec<CandidateFit>)> = if edge_ids.len() >= 16 {
        (0..edge_ids.len()).into_par_iter().map(read).collect()
    } else {
        (0..edge_ids.len()).map(read).collect()
    };
    for (live, anchored) in fits {
        for fit in live.into_iter().chain(anchored) {
            record(fit);
        }
    }

    best_by_key.into_values().collect()
}

/// The fits anchored on one standing edge: every function listening at either end, at each of its relations the
/// edge matches, forward and reversed, in that order.
fn fit_anchored(thalamus: &Thalamus, eid: EdgeId, only_inter: Option<NeuronId>) -> Vec<CandidateFit> {
    let mut found = Vec::new();
    let Some(edge) = thalamus.board.edges.get(&eid) else {
        return found;
    };
    let ta = edge.top_a();
    let tb = edge.top_b();
    let snap = edge.snapshot();

    // 2. Outgoing `listeners` lookup from BOTH ends (`+offset` from `a`, `-offset` from `b`, R53)
    let mut candidate_inters: Vec<NeuronId> = Vec::new();
    if let Some(only) = only_inter {
        candidate_inters.push(only);
    } else {
        if let Some(na) = thalamus.neuron(ta.neuron_id) {
            if let Some(list) = na.listeners.get(&(tb.neuron_id, edge.offset.clone())) {
                candidate_inters.extend(list.iter().copied());
            }
        }
        if let Some(nb) = thalamus.neuron(tb.neuron_id) {
            if let Some(list) = nb.listeners.get(&(ta.neuron_id, edge.offset.negated())) {
                candidate_inters.extend(list.iter().copied());
            }
        }
        candidate_inters.sort_unstable();
        candidate_inters.dedup();
    }

    for inter in candidate_inters {
        if !thalamus.registry.is_alive(inter) {
            continue;
        }
        let Some(def) = thalamus.def_of(inter) else {
            continue;
        };
        if def.is_empty() {
            continue;
        }
        for (r_idx, rel) in def.rels.iter().enumerate() {
            // Try matching forward (`ta -> tb`, `+offset`) and reversed (`tb -> ta`, `-offset`)
            let mut attempts = Vec::with_capacity(2);
            if let Some(err) = match_oriented(rel, &snap.end_a, &snap.end_b, &snap.offset) {
                attempts.push((ta.activation_id, tb.activation_id, err));
            }
            if let Some(err) = match_oriented(rel, &snap.end_b, &snap.end_a, &snap.offset.negated()) {
                attempts.push((tb.activation_id, ta.activation_id, err));
            }
            for (a_act, b_act, err) in attempts {
                let fit_opt = if !def.is_cycle {
                    fit_open_thread(thalamus, inter, def, r_idx, eid, a_act, b_act, err)
                } else if def.is_closed_shape() {
                    fit_closed_shape(thalamus, inter, def, r_idx, eid, a_act, b_act, err)
                } else {
                    fit_advancing_cycle(thalamus, inter, def, r_idx, a_act)
                };
                if let Some(fit) = fit_opt {
                    found.push(fit);
                }
            }
        }
    }
    found
}
