/// Finding (R53), Origin-Free Thread/Loop Fitting (D31, D54), Self-Stripping live-Call extension (D34),
/// and Greedy Cover Election (D28, R24) — unified across Space, Associations, and Time.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use rustc_hash::{FxHashMap, FxHashSet};

use crate::board::Board;
use crate::dictionary::{match_oriented, FuncDef};
use crate::thalamus::Thalamus;
use crate::types::*;

/// One candidate fit scored on the active board.
#[derive(Clone, Debug)]
pub struct CandidateFit {
    pub inter: NeuronId,
    pub def_idx: usize,
    pub is_temporal: bool,
    /// `Some(call_id)` when extending an existing live Call in place via Self-Stripping (D34).
    pub extend_call: Option<ActId>,
    /// Ordered child `(ActId, PhaseId, lap)` slots to cover (or append to `extend_call`).
    pub slots: Vec<(ActId, PhaseId, u32)>,
    /// Matched active board edges `(EdgeId, RelId, error)` (every `error < 0.5`).
    pub matched_edges: Vec<(EdgeId, RelId, f32)>,
    /// Unmatched `RelId`s in `FuncDef.rels` (recorded as `(rel_id, 0.0)` in `HistoryRow.inner`).
    pub missed_rels: Vec<RelId>,
    /// Total hit score `Σ(1 - error)`.
    pub matches: f32,
    /// Total miss score `Σ(error) + unmatched_count`.
    pub misses: f32,
    /// Whether all covered activations belong to a single channel (optional R50 A/B toggle).
    pub same_channel: bool,
}

impl CandidateFit {
    #[inline]
    pub fn net_savings(&self) -> f32 {
        self.matches - self.misses
    }

    /// Strict `D54`: `matches > misses` (`net_savings > 0`).
    #[inline]
    pub fn is_eligible(&self) -> bool {
        self.matches > self.misses + 1e-6 && !self.matched_edges.is_empty()
    }

    pub fn min_act_id(&self) -> ActId {
        self.slots.iter().map(|&(a, _, _)| a).min().unwrap_or(ActId::MAX)
    }

    /// Build `HistoryRow.inner` vector for this fit (`(rel_id, 1.0 - err)` for hits, `(rel_id, 0.0)` for misses).
    pub fn build_inner(&self) -> Vec<(RelId, f32)> {
        let mut inner = Vec::with_capacity(self.matched_edges.len() + self.missed_rels.len());
        for &(_, rid, err) in &self.matched_edges {
            inner.push((rid, 1.0 - err));
        }
        for &rid in &self.missed_rels {
            inner.push((rid, 0.0));
        }
        inner
    }
}

/// Result of one elected Call in a round (for batch activation or live extension).
#[derive(Clone, Debug)]
pub struct ElectedCall {
    pub call_id: ActId,
    pub neuron: NeuronId,
    pub is_extension: bool,
    pub inner: Vec<(RelId, f32)>,
    pub absorbed: Vec<EdgeSnapshot>,
    /// For live extensions: `EdgeId`s matched or absorbed by this extension, which must be removed
    /// from the extended Call's already-written `HistoryRow.edges` so consumed edges don't linger
    /// as phantom outside neighbors.
    pub consumed_edges: Vec<EdgeId>,
    /// Covered child `(child_neuron, child_row_seq)` pairs whose `covered_by` should be updated.
    pub covered_children: Vec<(NeuronId, RowSeq)>,
    /// Already-activated peer `(edge_id, peer_act_id)` pairs whose live `HistoryRow.edges` must be updated after lift.
    pub lifted_peers: Vec<(EdgeId, ActId)>,
}

/// Check if all activations in `slots` come from the same single channel (for optional R50 toggle).
fn check_same_channel(thalamus: &Thalamus, slots: &[(ActId, PhaseId, u32)]) -> bool {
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
    from_act: ActId,
    rel: &crate::dictionary::FuncRelation,
    forward: bool,
    exclude: &FxHashSet<ActId>,
) -> Option<(EdgeId, ActId, f32)> {
    let eids = board.edges_by_act.get(&from_act)?;
    let mut best: Option<(EdgeId, ActId, f32)> = None;
    for &eid in eids {
        let Some(edge) = board.edges.get(&eid) else {
            continue;
        };
        let snap = edge.snapshot();
        let ta = edge.top_a().act;
        let tb = edge.top_b().act;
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
    def_idx: usize,
    def: &FuncDef,
    anchor_rel_idx: usize,
    anchor_eid: EdgeId,
    anchor_a: ActId,
    anchor_b: ActId,
    anchor_err: f32,
) -> Option<CandidateFit> {
    let board = &thalamus.board;
    let k = def.rels.len();
    let mut placed: Vec<Option<ActId>> = vec![None; k + 1];
    let mut used: FxHashSet<ActId> = FxHashSet::default();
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
        def_idx,
        is_temporal: def.is_temporal(),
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
    def_idx: usize,
    def: &FuncDef,
    anchor_rel_idx: usize,
    anchor_eid: EdgeId,
    anchor_a: ActId,
    anchor_b: ActId,
    anchor_err: f32,
) -> Option<CandidateFit> {
    let board = &thalamus.board;
    let k = def.rels.len();
    let mut placed: Vec<Option<ActId>> = vec![None; k];
    let mut used: FxHashSet<ActId> = FxHashSet::default();
    let b0 = anchor_rel_idx;
    let b1 = (anchor_rel_idx + 1) % k;
    placed[b0] = Some(anchor_a);
    placed[b1] = Some(anchor_b);
    used.insert(anchor_a);
    used.insert(anchor_b);

    let mut matched_by_rel: Vec<Option<(EdgeId, f32)>> = vec![None; k];
    matched_by_rel[anchor_rel_idx] = Some((anchor_eid, anchor_err));

    // Helper: check if an active edge exists directly between two already-placed beads `u` and `v` for `rels[r_idx]`
    let match_between = |u_act: ActId, v_act: ActId, r_idx: usize| -> Option<(EdgeId, f32)> {
        let rel = &def.rels[r_idx];
        let eids = board.edges_by_act.get(&u_act)?;
        let mut best: Option<(EdgeId, f32)> = None;
        for &eid in eids {
            let Some(edge) = board.edges.get(&eid) else {
                continue;
            };
            let ta = edge.top_a().act;
            let tb = edge.top_b().act;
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
        def_idx,
        is_temporal: def.is_temporal(),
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
    def_idx: usize,
    def: &FuncDef,
    anchor_rel_idx: usize,
    anchor_a: ActId,
) -> Option<CandidateFit> {
    let board = &thalamus.board;
    let k = def.rels.len();
    // 1. Rewind backward to the start of the streak
    let mut start_act = anchor_a;
    let mut start_bead = anchor_rel_idx;
    let mut back_seen: FxHashSet<ActId> = FxHashSet::default();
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
    let mut used: FxHashSet<ActId> = FxHashSet::default();
    used.insert(start_act);
    let mut slots: Vec<(ActId, PhaseId, u32)> = vec![(start_act, def.phases[start_bead], 0)];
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
        def_idx,
        is_temporal: def.is_temporal(),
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

/// Self-Stripping Rule (D34, Pass 1): attempt to extend an existing live uncovered Call `call_id`
/// in place along active edges touching its current tip (`call.phase_id`, `call.step`).
fn fit_extend_live_call(thalamus: &Thalamus, call_id: ActId) -> Option<CandidateFit> {
    let board = &thalamus.board;
    let call = board.act(call_id)?;
    if call.kind != Kind::Inter || call.covered_by.is_some() {
        return None;
    }
    let inter = call.neuron;
    let def_idx = call.def_idx;
    let neuron = thalamus.neuron(inter)?;
    let def = neuron.defs.get(def_idx)?;
    let k = def.rels.len();
    if k == 0 {
        return None;
    }

    // For open threads & closed spatial shapes, allow extending from ANY boundary bead of `call`
    // in EITHER direction (forward or backward) to swallow missing pieces arriving on later waves!
    if !def.is_advancing_cycle() {
        return fit_extend_non_advancing_call(thalamus, call_id, inter, def_idx, def);
    }

    let cur_bead = def.find_phase_idx(call.phase_id)?;

    // Determine next relation from `cur_bead`
    if !def.is_cycle && cur_bead >= k {
        // Already reached the end of an open thread
        return None;
    }
    let first_rel = &def.rels[cur_bead];
    let eids = board.edges_by_act.get(&call_id)?;

    // Find best active edge touching `call_id` at its tip (`top.step == call.step`) whose stripped stack matches `first_rel`
    let mut best_first: Option<(EdgeId, ActId, f32)> = None;
    for &eid in eids {
        let Some(edge) = board.edges.get(&eid) else {
            continue;
        };
        let snap = edge.snapshot();
        let ta = edge.top_a();
        let tb = edge.top_b();
        let (other_act, err_opt) = if ta.act == call_id
            && ta.phase_id == call.phase_id
            && ta.step == call.step
            && snap.end_a.len() >= 2
        {
            let stripped_a = &snap.end_a[..snap.end_a.len() - 1];
            (tb.act, match_oriented(first_rel, stripped_a, &snap.end_b, &snap.offset))
        } else if tb.act == call_id
            && tb.phase_id == call.phase_id
            && tb.step == call.step
            && snap.end_b.len() >= 2
        {
            let stripped_b = &snap.end_b[..snap.end_b.len() - 1];
            (ta.act, match_oriented(first_rel, stripped_b, &snap.end_a, &snap.offset.negated()))
        } else {
            continue;
        };
        let Some(err) = err_opt else {
            continue;
        };
        if other_act == call_id || call.covers.contains(&other_act) {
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
    let base_step = call.covers.len(); // index of first new step
    let is_adv = def.is_advancing_cycle();

    let mut used: FxHashSet<ActId> = call.covers.iter().copied().collect();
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
        def_idx,
        is_temporal: def.is_temporal(),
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
    call_id: ActId,
    inter: NeuronId,
    def_idx: usize,
    def: &FuncDef,
) -> Option<CandidateFit> {
    let board = &thalamus.board;
    let call = board.act(call_id)?;
    let k = def.rels.len();
    let eids = board.edges_by_act.get(&call_id)?;

    let mut covered_phases: FxHashSet<PhaseId> = FxHashSet::default();
    for &cid in &call.covers {
        if let Some(slot) = board.act(cid).and_then(|a| a.covered_slot) {
            covered_phases.insert(slot.phase_id);
        }
    }
    covered_phases.insert(call.phase_id);

    // Search all edges touching `call_id` for the best match to a missing forward or backward relation
    // Tuple: (eid, rel_id, err, other_act, target_bead, going_forward)
    let mut best_first: Option<(EdgeId, RelId, f32, ActId, usize, bool)> = None;
    for &eid in eids {
        let Some(edge) = board.edges.get(&eid) else {
            continue;
        };
        let snap = edge.snapshot();
        let ta = edge.top_a();
        let tb = edge.top_b();
        let (call_phase, stripped_call, other_act, other_stack, call_to_other_off) =
            if ta.act == call_id && snap.end_a.len() >= 2 {
                (ta.phase_id, &snap.end_a[..snap.end_a.len() - 1], tb.act, &snap.end_b[..], snap.offset.clone())
            } else if tb.act == call_id && snap.end_b.len() >= 2 {
                (
                    tb.phase_id,
                    &snap.end_b[..snap.end_b.len() - 1],
                    ta.act,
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
    let mut used: FxHashSet<ActId> = call.covers.iter().copied().collect();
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
        def_idx,
        is_temporal: def.is_temporal(),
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
    from_act: ActId,
    call_id: ActId,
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
        let err_opt = if ta.act == from_act
            && tb.act == call_id
            && tb.phase_id == target_phase
            && snap.end_b.len() >= 2
        {
            let sb = &snap.end_b[..snap.end_b.len() - 1];
            if forward {
                match_oriented(rel, &snap.end_a, sb, &snap.offset)
            } else {
                match_oriented(rel, sb, &snap.end_a, &snap.offset.negated())
            }
        } else if tb.act == from_act
            && ta.act == call_id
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
    // Deduplication key: `(inter, def_idx, extend_call, sorted_act_ids)`
    let mut best_by_key: FxHashMap<(NeuronId, usize, Option<ActId>, Vec<ActId>), CandidateFit> =
        FxHashMap::default();
    let mut record = |fit: CandidateFit| {
        let mut acts: Vec<ActId> = fit.slots.iter().map(|&(a, _, _)| a).collect();
        acts.sort_unstable();
        let key = (fit.inter, fit.def_idx, fit.extend_call, acts);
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

    let mut checked_live_calls: FxHashSet<ActId> = FxHashSet::default();
    // Avoid fitting the exact same `(inter, def_idx, rel_idx, edge_id)` multiple times
    let mut checked_anchors: FxHashSet<(NeuronId, usize, usize, EdgeId)> = FxHashSet::default();

    for &eid in edge_ids {
        let Some(edge) = board.edges.get(&eid) else {
            continue;
        };
        let ta = edge.top_a();
        let tb = edge.top_b();
        let snap = edge.snapshot();

        // 1. Self-Stripping live-Call notifications (D34)
        for end_top in [ta, tb] {
            if let Some(act) = board.act(end_top.act) {
                if act.kind == Kind::Inter && act.covered_by.is_none() {
                    if only_inter.map_or(true, |o| o == act.neuron)
                        && checked_live_calls.insert(end_top.act)
                    {
                        if let Some(fit) = fit_extend_live_call(thalamus, end_top.act) {
                            record(fit);
                        }
                    }
                }
            }
        }

        // 2. Outgoing `listeners` lookup from BOTH ends (`+offset` from `a`, `-offset` from `b`, R53)
        let mut candidate_inters: Vec<NeuronId> = Vec::new();
        if let Some(only) = only_inter {
            candidate_inters.push(only);
        } else {
            if let Some(na) = thalamus.neuron(ta.neuron) {
                if let Some(list) = na.listeners.get(&(tb.neuron, edge.offset.clone())) {
                    candidate_inters.extend(list.iter().copied());
                }
            }
            if let Some(nb) = thalamus.neuron(tb.neuron) {
                if let Some(list) = nb.listeners.get(&(ta.neuron, edge.offset.negated())) {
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
            let Some(n) = thalamus.neuron(inter) else {
                continue;
            };
            for (def_idx, def) in n.defs.iter().enumerate() {
                if def.is_empty() {
                    continue;
                }
                for (r_idx, rel) in def.rels.iter().enumerate() {
                    if !checked_anchors.insert((inter, def_idx, r_idx, eid)) {
                        continue;
                    }
                    // Try matching forward (`ta -> tb`, `+offset`) and reversed (`tb -> ta`, `-offset`)
                    let mut attempts = Vec::with_capacity(2);
                    if let Some(err) = match_oriented(rel, &snap.end_a, &snap.end_b, &snap.offset) {
                        attempts.push((ta.act, tb.act, err));
                    }
                    if let Some(err) = match_oriented(rel, &snap.end_b, &snap.end_a, &snap.offset.negated()) {
                        attempts.push((tb.act, ta.act, err));
                    }
                    for (a_act, b_act, err) in attempts {
                        let fit_opt = if !def.is_cycle {
                            fit_open_thread(thalamus, inter, def_idx, def, r_idx, eid, a_act, b_act, err)
                        } else if def.is_closed_shape() {
                            fit_closed_shape(thalamus, inter, def_idx, def, r_idx, eid, a_act, b_act, err)
                        } else {
                            fit_advancing_cycle(thalamus, inter, def_idx, def, r_idx, a_act)
                        };
                        if let Some(fit) = fit_opt {
                            record(fit);
                        }
                    }
                }
            }
        }
    }

    best_by_key.into_values().collect()
}

/// Priority-queue wrapper for exact lazy Greedy Cover Election (`D28`, `R24`).
struct RankedFit {
    fit: CandidateFit,
    same_channel_tiebreak: bool,
    min_act: ActId,
}

impl RankedFit {
    fn new(fit: CandidateFit, same_channel_tiebreak: bool) -> Self {
        let min_act = fit.min_act_id();
        RankedFit { fit, same_channel_tiebreak, min_act }
    }
}

impl PartialEq for RankedFit {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for RankedFit {}
impl PartialOrd for RankedFit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for RankedFit {
    fn cmp(&self, other: &Self) -> Ordering {
        // BinaryHeap pops the GREATEST element first:
        // 1. Higher net savings (`matches - misses`) wins
        let net_diff = self.fit.net_savings() - other.fit.net_savings();
        if net_diff.abs() > 1e-6 {
            return if net_diff > 0.0 { Ordering::Greater } else { Ordering::Less };
        }
        // 2. Fewer misses/errors wins
        let miss_diff = self.fit.misses - other.fit.misses;
        if miss_diff.abs() > 1e-6 {
            return if miss_diff < 0.0 { Ordering::Greater } else { Ordering::Less };
        }
        // 3. Optional `same_channel_tiebreak` (R50 A/B toggle)
        if self.same_channel_tiebreak && self.fit.same_channel != other.fit.same_channel {
            return self.fit.same_channel.cmp(&other.fit.same_channel);
        }
        // 4. Deterministic: lower `NeuronId`, `def_idx`, `min_act_id` wins (so reversed in max-heap)
        other
            .fit
            .inter
            .cmp(&self.fit.inter)
            .then_with(|| other.fit.def_idx.cmp(&self.fit.def_idx))
            .then_with(|| other.min_act.cmp(&self.min_act))
    }
}

/// Deduplication key for a candidate fit in the election priority queue.
type FitKey = (NeuronId, usize, Option<ActId>, Vec<ActId>);

fn fit_dedup_key(fit: &CandidateFit) -> FitKey {
    let mut acts: Vec<ActId> = fit.slots.iter().map(|&(a, _, _)| a).collect();
    acts.sort_unstable();
    (fit.inter, fit.def_idx, fit.extend_call, acts)
}

/// True iff every matched edge, target slot, and extended Call of `fit` is still active and uncovered.
fn fit_is_still_valid(board: &Board, fit: &CandidateFit) -> bool {
    let edges_ok = fit
        .matched_edges
        .iter()
        .all(|&(eid, _, _)| board.edges.contains_key(&eid));
    let slots_ok = fit
        .slots
        .iter()
        .all(|&(aid, _, _)| board.act(aid).map_or(false, |a| a.covered_by.is_none()));
    let ext_ok = fit
        .extend_call
        .map_or(true, |cid| board.act(cid).map_or(false, |a| a.covered_by.is_none()));
    edges_ok && slots_ok && ext_ok
}

/// Lazy-trim an invalidated candidate onto its surviving uncovered edges and re-queue any eligible result.
fn requeue_trimmed_fit(
    thalamus: &Thalamus,
    fit: &CandidateFit,
    same_channel_tiebreak: bool,
    seen_keys: &mut FxHashSet<FitKey>,
    heap: &mut BinaryHeap<RankedFit>,
) {
    // For a live-Call extension, re-fit from the Call itself if it is still uncovered.
    if let Some(cid) = fit.extend_call {
        let still_uncovered = thalamus.board.act(cid).map_or(false, |a| a.covered_by.is_none());
        if still_uncovered {
            if let Some(trimmed) = fit_extend_live_call(thalamus, cid) {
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
        .map(|&(eid, _, _)| eid)
        .filter(|eid| {
            thalamus.board.edges.get(eid).map_or(false, |e| {
                thalamus.board.act(e.top_a().act).map_or(false, |a| a.covered_by.is_none())
                    && thalamus.board.act(e.top_b().act).map_or(false, |b| b.covered_by.is_none())
            })
        })
        .collect();

    // Re-fit only this function on its surviving edges and push any new eligible trimmed fits.
    if !surviving.is_empty() {
        for trimmed in find_and_fit(thalamus, &surviving, Some(fit.inter)) {
            if trimmed.def_idx == fit.def_idx
                && trimmed.extend_call.is_none()
                && trimmed.is_eligible()
                && seen_keys.insert(fit_dedup_key(&trimmed))
            {
                heap.push(RankedFit::new(trimmed, same_channel_tiebreak));
            }
        }
    }
}

/// Apply one winning fit onto the board (creating or extending a Call) and return its `ElectedCall`.
fn commit_elected_fit(thalamus: &mut Thalamus, fit: CandidateFit, frame_no: FrameNumber) -> ElectedCall {
    // Collect child `(neuron, row_seq)` pairs before covering so `covered_by` updates on their live HistoryRows.
    let covered_children: Vec<(NeuronId, RowSeq)> = fit
        .slots
        .iter()
        .filter_map(|&(aid, _, _)| {
            let a = thalamus.board.act(aid)?;
            Some((a.neuron, a.row_seq?))
        })
        .collect();

    let edge_ids: Vec<EdgeId> = fit.matched_edges.iter().map(|&(e, _, _)| e).collect();
    let inner = fit.build_inner();

    // Extend an existing live Call in place, recording all consumed (matched + absorbed) edges.
    if let Some(call_id) = fit.extend_call {
        let (absorbed, lifted_peers) = thalamus
            .board
            .extend_live_call(call_id, frame_no, &fit.slots, &edge_ids);
        let mut consumed_edges = edge_ids;
        consumed_edges.extend(absorbed.iter().map(|s| s.edge_id));
        return ElectedCall {
            call_id,
            neuron: fit.inter,
            is_extension: true,
            inner,
            absorbed,
            consumed_edges,
            covered_children,
            lifted_peers,
        };
    }

    // Otherwise cover a brand-new Call on the board.
    let (call_id, absorbed, lifted_peers) = thalamus.board.cover_new_call(
        fit.inter,
        fit.def_idx,
        frame_no,
        fit.is_temporal,
        &fit.slots,
        &edge_ids,
    );
    ElectedCall {
        call_id,
        neuron: fit.inter,
        is_extension: false,
        inner,
        absorbed,
        consumed_edges: Vec::new(),
        covered_children,
        lifted_peers,
    }
}

/// Greedy Cover Election (D28, R24) over `fits` with **lazy trimming**:
/// When an earlier winner covers part of a queued candidate's activations (e.g., `VBar` taking
/// the corners of a hollow square), the invalidated candidate trims itself onto its remaining
/// uncovered edges (`HBar` of 3 middle pixels) and re-enters the priority queue at its smaller
/// score — achieving exact sequential greedy cover without re-running Finding over the board.
pub fn elect_fits(
    thalamus: &mut Thalamus,
    fits: Vec<CandidateFit>,
    frame_no: FrameNumber,
    same_channel_tiebreak: bool,
) -> Vec<ElectedCall> {
    // Seed the max-heap with every eligible candidate fit, deduplicated by `(inter, def, extend, acts)`.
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
    while let Some(RankedFit { fit, .. }) = heap.pop() {
        if !fit_is_still_valid(&thalamus.board, &fit) {
            requeue_trimmed_fit(thalamus, &fit, same_channel_tiebreak, &mut seen_keys, &mut heap);
            continue;
        }
        elected.push(commit_elected_fit(thalamus, fit, frame_no));
    }

    elected
}
