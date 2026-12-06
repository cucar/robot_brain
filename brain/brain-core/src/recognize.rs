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

use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};

use crate::brain::Brain;
use crate::dictionary::{match_oriented, FuncDef, FuncRelation};
use crate::election::{elect_fits, find_and_fit, ElectedCall};
use crate::neuron::{rewrite_rel_stack_inline, ActivateItem, HistoryRow};
use crate::thalamus::NeuronFacts;
use crate::types::*;

/// Stashed Call metadata waiting for its round's batch activation.
#[derive(Default)]
struct PendingCallData {
    inner: Vec<(RelId, f32)>,
    absorbed: Vec<EdgeSnapshot>,
}

/// Neurons touched during Pass 1, used to scope Pass 2a's Update checks.
#[derive(Default)]
struct FrameActivity {
    all_neurons: FxHashSet<NeuronId>,
    pass1_inters: FxHashSet<NeuronId>,
}

impl FrameActivity {
    fn record(&mut self, neuron: NeuronId, kind: Kind) {
        self.all_neurons.insert(neuron);
        if kind == Kind::Inter {
            self.pass1_inters.insert(neuron);
        }
    }

    fn record_inter(&mut self, neuron: NeuronId) {
        self.all_neurons.insert(neuron);
        self.pass1_inters.insert(neuron);
    }
}

/// Candidate relation proposed by Pass 2a Thread `Join` (`R50`).
#[derive(Clone)]
struct JoinCand {
    /// Oriented along the thread: `back -> new` (or `back -> front`), or `new -> front`.
    rel: FuncRelation,
    at_back: bool,
    closes_cycle: bool,
    is_absorbed: bool,
}

impl Brain {
    /// Entry point for compressing the current frame (Pass 1 + Pass 2).
    pub(crate) fn recognize_frame(&mut self) {
        let mut pending: FxHashMap<ActId, PendingCallData> = FxHashMap::default();
        let mut activity = FrameActivity::default();

        let extra_probe_edges = self.spawn_and_notify_base_edges(&mut activity);

        // Pass 1: Recognize to fixed point (zero definition mutations)
        let mut waves = self.run_pass1_waves(&extra_probe_edges, &mut pending, &mut activity);

        // Pass 2: Learn strictly on what remains (never re-enters Pass 1)
        if self.learning {
            self.update_pass_2a(&activity.all_neurons, &activity.pass1_inters);
            waves += self.create_pass_2b(&mut pending);
        }

        // Ensure any remaining unactivated Calls (if any) are activated
        if !self.thalamus.board.unactivated.is_empty() {
            self.activate_unactivated_batch(&mut pending);
        }

        self.last_stats.levels = waves;
    }

    /// Spawn canonical base edges for the current frame and append newly arrived edges
    /// onto already-activated prior-frame activations' live `HistoryRow`s (Edge Case 2).
    fn spawn_and_notify_base_edges(&mut self, activity: &mut FrameActivity) -> Vec<EdgeId> {
        let prior_notifies = self.thalamus.board.spawn_base_edges(self.frame_no, &self.policy);
        let mut extra_probe_edges = Vec::with_capacity(prior_notifies.len());
        for (eid, prior_act) in prior_notifies {
            extra_probe_edges.push(eid);
            let Some(act) = self.thalamus.board.act(prior_act) else {
                continue;
            };
            let (nid, kind, seq_opt) = (act.neuron, act.kind, act.row_seq);
            activity.record(nid, kind);
            if self.learning {
                if let (Some(seq), Some(snap)) = (
                    seq_opt,
                    self.thalamus.board.edge(eid).and_then(|e| e.snapshot_from(prior_act)),
                ) {
                    if let Some(n) = self.thalamus.neuron_mut(nid) {
                        n.append_live_edge(seq, snap);
                    }
                }
            }
        }
        extra_probe_edges
    }

    /// Pass 1 fixed-point wave loop: activate -> Find & Fit -> Elect -> apply Calls.
    fn run_pass1_waves(
        &mut self,
        extra_probe_edges: &[EdgeId],
        pending: &mut FxHashMap<ActId, PendingCallData>,
        activity: &mut FrameActivity,
    ) -> usize {
        let fno = self.frame_no;
        let mut waves = 0usize;
        let mut extended_acts: Vec<ActId> = Vec::new();

        for wave in 0..MAX_WAVES {
            // Stop once no new activations or in-place Call extensions remain to probe.
            if self.thalamus.board.unactivated.is_empty() && extended_acts.is_empty() {
                break;
            }
            waves = wave + 1;

            // Batch-activate all queued activations for this wave and record them for Pass 2a.
            let newly_act = self.activate_unactivated_batch(pending);
            for &aid in &newly_act {
                if let Some(a) = self.thalamus.board.act(aid) {
                    activity.record(a.neuron, a.kind);
                }
            }

            // Gather active edges touching this wave's newly activated or extended Calls.
            let probe_edges = self.collect_probe_edges(wave, extra_probe_edges, &newly_act, &extended_acts);
            extended_acts.clear();
            if probe_edges.is_empty() {
                break;
            }

            // Find and fit all eligible functions anchored on those active edges.
            let fits = find_and_fit(&self.thalamus, &probe_edges, None);
            if fits.is_empty() {
                break;
            }

            // Greedily elect non-overlapping Calls (and live-Call extensions) on the board.
            let elected = elect_fits(&mut self.thalamus, fits, fno, self.same_channel_tiebreak);
            if elected.is_empty() {
                break;
            }

            // Queue any in-place extended Calls so the next wave probes their newly lifted edges.
            for e in &elected {
                if e.is_extension {
                    activity.record_inter(e.neuron);
                    extended_acts.push(e.call_id);
                }
            }

            // Sync covered children, lifted peer edges, and pending Call metadata into histories.
            for nid in self.apply_elected_calls(elected, pending) {
                activity.record_inter(nid);
            }
        }

        waves
    }

    /// Collect deduplicated active edges touching newly activated or in-place extended Calls
    /// (plus newly spawned prior-frame edges on wave 0).
    fn collect_probe_edges(
        &self,
        wave: usize,
        extra_probe_edges: &[EdgeId],
        newly_act: &[ActId],
        extended_acts: &[ActId],
    ) -> Vec<EdgeId> {
        let mut probe_set: FxHashSet<EdgeId> = FxHashSet::default();
        if wave == 0 {
            probe_set.extend(extra_probe_edges.iter().copied());
        }
        for &aid in newly_act.iter().chain(extended_acts.iter()) {
            if let Some(eids) = self.thalamus.board.edges_by_act.get(&aid) {
                probe_set.extend(eids.iter().copied());
            }
        }
        probe_set.into_iter().collect()
    }

    /// Batch-activate all activations currently queued in `board.unactivated` (R1, R20).
    fn activate_unactivated_batch(
        &mut self,
        pending: &mut FxHashMap<ActId, PendingCallData>,
    ) -> Vec<ActId> {
        let batch = std::mem::take(&mut self.thalamus.board.unactivated);
        if batch.is_empty() {
            return Vec::new();
        }
        // Group ActivateItems by NeuronId
        let mut by_neuron: FxHashMap<NeuronId, Vec<ActivateItem>> = FxHashMap::default();
        let mut order: Vec<NeuronId> = Vec::new();
        for &aid in &batch {
            let Some(act) = self.thalamus.board.act(aid) else {
                continue;
            };
            let nid = act.neuron;
            let phase = act.phase_id;
            let mut edges = Vec::new();
            if let Some(eids) = self.thalamus.board.edges_by_act.get(&aid) {
                for &eid in eids {
                    if let Some(snap) = self.thalamus.board.edge(eid).and_then(|e| e.snapshot_from(aid)) {
                        edges.push(snap);
                    }
                }
            }
            let pdata = pending.remove(&aid).unwrap_or_default();
            if !by_neuron.contains_key(&nid) {
                order.push(nid);
            }
            by_neuron.entry(nid).or_default().push(ActivateItem {
                act: aid,
                phase,
                edges,
                absorbed: pdata.absorbed,
                inner: pdata.inner,
            });
        }
        let tasks: Vec<(NeuronId, Vec<ActivateItem>)> = order
            .into_iter()
            .map(|nid| (nid, by_neuron.remove(&nid).unwrap()))
            .collect();
        let results = self.thalamus.activate_batch(tasks, self.learning);
        for res in results {
            for (aid, seq) in res {
                if let Some(act) = self.thalamus.board.act_mut(aid) {
                    act.row_seq = Some(seq);
                }
            }
        }
        for &aid in &batch {
            if let Some(act) = self.thalamus.board.act_mut(aid) {
                act.activated = true;
            }
        }
        batch
    }

    /// Apply elected Calls: update `covered_by` on covered children's live rows, synchronize
    /// lifted edges on already-activated peers' live rows, record live extensions in place, and
    /// stash `(inner, absorbed)` for brand-new Calls awaiting batch activation.
    /// Returns any peer interneurons whose live rows received lifted-edge updates.
    fn apply_elected_calls(
        &mut self,
        elected: Vec<ElectedCall>,
        pending: &mut FxHashMap<ActId, PendingCallData>,
    ) -> Vec<NeuronId> {
        let mut touched_peer_inters = Vec::new();
        for e in elected {
            if self.learning {
                for (child_n, child_seq) in e.covered_children {
                    if let Some(n) = self.thalamus.neuron_mut(child_n) {
                        n.set_covered_by(child_seq, e.neuron);
                    }
                }
                for (eid, peer_act) in e.lifted_peers {
                    let Some(snap) = self
                        .thalamus
                        .board
                        .edge(eid)
                        .and_then(|edge| edge.snapshot_from(peer_act))
                    else {
                        continue;
                    };
                    let Some((pn, pkind, pseq)) = self
                        .thalamus
                        .board
                        .act(peer_act)
                        .and_then(|a| Some((a.neuron, a.kind, a.row_seq?)))
                    else {
                        continue;
                    };
                    if let Some(n) = self.thalamus.neuron_mut(pn) {
                        n.append_live_edge(pseq, snap);
                    }
                    if pkind == Kind::Inter {
                        touched_peer_inters.push(pn);
                    }
                }
            }
            // Update `max_reach_t` and `span_s` from the call's reach
            if let Some(call) = self.thalamus.board.act(e.call_id) {
                let rt = call.reach_t;
                let entry = self.reach_of.entry(e.neuron).or_insert(1);
                if rt > *entry {
                    *entry = rt;
                }
                if rt > self.span_s {
                    self.span_s = rt;
                }
            }
            if e.is_extension {
                if self.learning {
                    let row_seq = self.thalamus.board.act(e.call_id).and_then(|a| a.row_seq);
                    if let Some(seq) = row_seq {
                        if let Some(n) = self.thalamus.neuron_mut(e.neuron) {
                            n.record_live_extension(seq, &e.inner, &e.absorbed, &e.consumed_edges);
                        }
                    }
                }
            } else {
                pending.insert(e.call_id, PendingCallData { inner: e.inner, absorbed: e.absorbed });
            }
        }
        touched_peer_inters
    }

    // ────────────────────────── Raw strength helpers ─────────────────────────

    /// Raw strength of `rel` (max of its two top endpoints' `H` histories, respecting `covered_by`).
    pub(crate) fn relation_raw_strength(&self, rel: &FuncRelation, for_func: Option<NeuronId>) -> f32 {
        let a = rel.top_a().neuron;
        let b = rel.top_b().neuron;
        let sa = self
            .thalamus
            .neuron(a)
            .map_or(0.0, |n| n.raw_strength_for(rel, for_func));
        let rev = rel.reversed();
        let sb = self
            .thalamus
            .neuron(b)
            .map_or(0.0, |n| n.raw_strength_for(&rev, for_func));
        sa.max(sb)
    }

    /// True iff neuron `start` reaches `target` down through `defs` (prevents circular definitions).
    fn reaches_down_def(&self, start: NeuronId, target: NeuronId) -> bool {
        if start == target {
            return true;
        }
        let mut seen = FxHashSet::default();
        let mut stack = vec![start];
        seen.insert(start);
        while let Some(cur) = stack.pop() {
            let Some(n) = self.thalamus.neuron(cur) else {
                continue;
            };
            for def in &n.defs {
                for (child, _) in def.referenced_neurons() {
                    if child == target {
                        return true;
                    }
                    if seen.insert(child) {
                        stack.push(child);
                    }
                }
            }
        }
        false
    }

    // ────────────────────────── Pass 2 Step 2a: Update ───────────────────────

    fn update_pass_2a(
        &mut self,
        frame_activated_neurons: &FxHashSet<NeuronId>,
        pass1_activated_inters: &FxHashSet<NeuronId>,
    ) {
        // Candidate set for Leave & Cut-Split: Pass 1 activated interneurons UNION `used_by` of all
        // neurons that activated this frame (catches non-firing zombie functions!).
        let mut check_set: FxHashSet<NeuronId> = pass1_activated_inters.clone();
        for &nid in frame_activated_neurons {
            if let Some(n) = self.thalamus.neuron(nid) {
                for &(parent, _) in &n.used_by {
                    check_set.insert(parent);
                }
            }
        }
        let mut candidates: Vec<NeuronId> = check_set.into_iter().collect();
        candidates.sort_unstable();

        // 1. Thread Leave (R18)
        for &inter in &candidates {
            self.try_leave_interneuron(inter);
        }

        // 2. Symmetric D13 Cut-Split (R54)
        for &inter in &candidates {
            self.try_cut_split_interneuron(inter);
        }

        // 3. Symmetric D13 Inline-Merge (R54)
        for &inter in &candidates {
            self.try_inline_merge_child(inter);
        }

        // 4. Thread Join (R50 — only Pass 1 activated interneurons with open threads; no cover_by_join!)
        // Track current-board activations claimed by an earlier Join in this frame so two open threads
        // don't simultaneously grab the same sole activation and collide 1-to-1 on the next frame.
        let mut join_cands: Vec<NeuronId> = pass1_activated_inters.iter().copied().collect();
        join_cands.sort_unstable();
        let mut claimed_by_join: FxHashSet<ActId> = FxHashSet::default();
        for inter in join_cands {
            self.try_join_interneuron(inter, &mut claimed_by_join);
        }
    }

    /// **R18 — Prune (`Leave`)** on interneuron `inter`:
    /// - Open thread (`K >= 2`): either end (`front` / `back`) leaves if `inside + beside` worth `<= 0`
    ///   OR raw strength `< 2`.
    /// - Loop (`K >= 2`): ANY relation leaves (lowest worth first), rotating cleanly without renumbering.
    /// - Sole relation (`K == 1`): leaves if raw strength `< 3` -> empties `FuncDef` -> queues R38.
    fn try_leave_interneuron(&mut self, inter: NeuronId) {
        if !self.thalamus.registry.is_alive(inter) {
            return;
        }
        let def_count = self.thalamus.defs_of(inter).len();
        if def_count == 0 {
            return;
        }
        let old_refs: Vec<NeuronId> = self
            .thalamus
            .neuron(inter)
            .map(|n| {
                n.defs
                    .iter()
                    .flat_map(|d| d.referenced_neurons().into_iter().map(|(id, _)| id))
                    .collect()
            })
            .unwrap_or_default();

        let mut any_changed = false;
        for def_idx in 0..def_count {
            loop {
                let (k, is_cycle, eligible_indices) = {
                    let Some(n) = self.thalamus.neuron(inter) else {
                        break;
                    };
                    let def = &n.defs[def_idx];
                    if def.is_empty() {
                        break;
                    }
                    let k = def.rels.len();
                    let eligible = if k == 1 {
                        vec![0]
                    } else if def.is_cycle {
                        (0..k).collect()
                    } else {
                        vec![0, k - 1]
                    };
                    (k, def.is_cycle, eligible)
                };

                if k == 1 {
                    let rel = self.thalamus.neuron(inter).unwrap().defs[def_idx].rels[0].clone();
                    let raw_str = self.relation_raw_strength(&rel, Some(inter));
                    if raw_str < 3.0 - 1e-6 {
                        let n = self.thalamus.neuron_mut(inter).unwrap();
                        if is_cycle {
                            n.defs[def_idx].open_loop_at(0);
                        } else {
                            n.defs[def_idx].pop_back_rel();
                        }
                        any_changed = true;
                    }
                    break;
                }

                // Multi-relation (`k >= 2`): evaluate all eligible relations
                let has_calls = self
                    .thalamus
                    .neuron(inter)
                    .map_or(false, |n| !n.history.is_empty());
                let mut worst: Option<(usize, f32, f32)> = None; // (r_idx, worth, raw_str)
                for r_idx in eligible_indices {
                    let (rel, pa, pb, neighbor_rids) = {
                        let def = &self.thalamus.neuron(inter).unwrap().defs[def_idx];
                        let (pa, pb) = def.rel_phases(r_idx);
                        let mut nbs = Vec::with_capacity(2);
                        if def.is_cycle {
                            nbs.push(def.rels[(r_idx + k - 1) % k].rel_id);
                            nbs.push(def.rels[(r_idx + 1) % k].rel_id);
                        } else if r_idx == 0 {
                            nbs.push(def.rels[1].rel_id);
                        } else {
                            nbs.push(def.rels[k - 2].rel_id);
                        }
                        (def.rels[r_idx].clone(), pa, pb, nbs)
                    };
                    let raw_str = self.relation_raw_strength(&rel, Some(inter));
                    let (with, without) = self
                        .thalamus
                        .neuron(inter)
                        .unwrap()
                        .count_inside_beside(&rel, pa, pb, &neighbor_rids);
                    let worth = with - without - 1.0;
                    let fails = raw_str < 2.0 - 1e-6 || (has_calls && (with + without > 0.0) && worth <= 1e-6);
                    if !fails {
                        continue;
                    }
                    let pick = match worst {
                        None => true,
                        Some((bi, bw, bs)) => {
                            worth < bw - 1e-6
                                || ((worth - bw).abs() <= 1e-6
                                    && (raw_str < bs - 1e-6
                                        || ((raw_str - bs).abs() <= 1e-6 && r_idx < bi)))
                        }
                    };
                    if pick {
                        worst = Some((r_idx, worth, raw_str));
                    }
                }

                let Some((drop_idx, _, _)) = worst else {
                    break;
                };
                let n = self.thalamus.neuron_mut(inter).unwrap();
                let def = &mut n.defs[def_idx];
                if def.is_cycle {
                    def.open_loop_at(drop_idx);
                } else if drop_idx == 0 {
                    def.pop_front_rel();
                } else {
                    def.pop_back_rel();
                }
                any_changed = true;
            }
        }

        if any_changed {
            let became_empty = {
                let n = self.thalamus.neuron_mut(inter).unwrap();
                n.defs.retain(|d| !d.is_empty());
                n.defs.is_empty()
            };
            self.thalamus.sync_interneuron_indexes(inter, &old_refs);
            if became_empty {
                self.last_stats.retired += 1;
                self.queue_decommission(inter);
            }
        }
    }

    /// **R54 — Symmetric `D13` Cut-Split** on open-thread interior relations of `inter`.
    fn try_cut_split_interneuron(&mut self, inter: NeuronId) {
        if !self.thalamus.registry.is_alive(inter) {
            return;
        }
        let def_count = self.thalamus.defs_of(inter).len();
        for def_idx in 0..def_count {
            let def_snap = {
                let Some(n) = self.thalamus.neuron(inter) else {
                    return;
                };
                let Some(d) = n.defs.get(def_idx) else {
                    continue;
                };
                if d.is_cycle || d.rels.len() < 3 {
                    continue;
                }
                d.clone()
            };
            let k = def_snap.rels.len();
            // Find the worst failing interior relation `r_idx` in `1..(k - 1)`
            let mut best_cut: Option<(usize, f32)> = None; // (r_idx, failure_cost)
            for r_idx in 1..(k - 1) {
                let r_mid = &def_snap.rels[r_idx];
                let raw_str = self.relation_raw_strength(r_mid, Some(inter));
                let is_dead = raw_str < 2.0 - 1e-6;

                // D13 failure cost = bare uncovered edges of left & right + misses paid by `inter` when `r_mid` missed
                let mut bare_edges = 0.0f32;
                for i in 0..k {
                    if i == r_idx {
                        continue;
                    }
                    let r = &def_snap.rels[i];
                    let a = r.top_a().neuron;
                    let b = r.top_b().neuron;
                    let sa = self.thalamus.neuron(a).map_or(0.0, |n| n.uncovered_strength(r));
                    let rev = r.reversed();
                    let sb = self.thalamus.neuron(b).map_or(0.0, |n| n.uncovered_strength(&rev));
                    bare_edges += sa.max(sb);
                }
                let mut misses_paid = 0.0f32;
                if let Some(n) = self.thalamus.neuron(inter) {
                    for row in &n.history {
                        let mid_missed = row
                            .inner
                            .iter()
                            .any(|&(rid, s)| rid == r_mid.rel_id && s == 0.0);
                        if mid_missed {
                            for &(_, s) in &row.inner {
                                if s == 0.0 {
                                    misses_paid += 1.0;
                                }
                            }
                        }
                    }
                }
                let failure_cost = bare_edges + misses_paid;
                if is_dead || failure_cost > 2.0 + 1e-6 {
                    let score = if is_dead { failure_cost + 1000.0 } else { failure_cost };
                    if best_cut.map_or(true, |(_, bs)| score > bs) {
                        best_cut = Some((r_idx, score));
                    }
                }
            }

            if let Some((cut_idx, _)) = best_cut {
                self.execute_cut_split(inter, def_idx, cut_idx);
            }
        }
    }

    /// Execute Cut-Split on `inter.defs[def_idx]` at interior relation `cut_idx`:
    /// - Keeps the longer half on `inter` (tie-break: higher total raw strength, then left).
    /// - For the split-off half: if alive (`min_rel_raw_strength >= 3.0`), allocates `F2`, carries over
    ///   real `inner` records, and rewrites `[..., inter@p_i, ...] -> [..., F2@p_i, ...]` in higher
    ///   `used_by` defs & `H` rows (splitting any parent thread bridging both halves at the seam!).
    fn execute_cut_split(&mut self, inter: NeuronId, def_idx: usize, cut_idx: usize) {
        let old_def = self.thalamus.neuron(inter).unwrap().defs[def_idx].clone();
        let old_refs: Vec<NeuronId> = old_def.referenced_neurons().into_iter().map(|(id, _)| id).collect();

        let left_rels: VecDeque<FuncRelation> = old_def.rels.iter().take(cut_idx).cloned().collect();
        let left_phases: VecDeque<PhaseId> = old_def.phases.iter().take(cut_idx + 1).copied().collect();
        let right_rels: VecDeque<FuncRelation> = old_def.rels.iter().skip(cut_idx + 1).cloned().collect();
        let right_phases: VecDeque<PhaseId> = old_def.phases.iter().skip(cut_idx + 1).copied().collect();

        let left_str: f32 = left_rels.iter().map(|r| self.relation_raw_strength(r, Some(inter))).sum();
        let right_str: f32 = right_rels.iter().map(|r| self.relation_raw_strength(r, Some(inter))).sum();

        let keep_left = left_rels.len() > right_rels.len()
            || (left_rels.len() == right_rels.len() && left_str >= right_str - 1e-6);

        let (kept_rels, kept_phases, split_rels, split_phases) = if keep_left {
            (left_rels, left_phases, right_rels, right_phases)
        } else {
            (right_rels, right_phases, left_rels, left_phases)
        };

        // Update `inter` to keep the longer/stronger half
        {
            let n = self.thalamus.neuron_mut(inter).unwrap();
            n.defs[def_idx] = FuncDef {
                rels: kept_rels,
                phases: kept_phases,
                is_cycle: false,
                is_closed_shape: false,
            };
        }
        self.thalamus.sync_interneuron_indexes(inter, &old_refs);

        // Check if the split-off half is alive (`raw_strength >= 3` for every relation in it)
        let split_alive = !split_rels.is_empty()
            && split_rels
                .iter()
                .all(|r| self.relation_raw_strength(r, None).max(self.relation_raw_strength(r, Some(inter))) >= 3.0 - 1e-6);
        if !split_alive || self.alive >= self.max_neurons {
            // Dead or no capacity: simply release (already removed from `inter`'s defs & listeners!)
            return;
        }

        // Allocate F2 for the live split-off half!
        let mut axes = Axes::time();
        for r in &split_rels {
            for nid in [r.top_a().neuron, r.top_b().neuron] {
                if let Some(f) = self.thalamus.registry.get(nid) {
                    axes = axes.union(&f.axes);
                }
            }
        }
        let f2 = self.allocate_interneuron_slot(axes);

        // Map old phase_ids & rel_ids -> F2's fresh monotonic IDs
        let mut phase_map: FxHashMap<PhaseId, PhaseId> = FxHashMap::default();
        let mut rel_map: FxHashMap<RelId, RelId> = FxHashMap::default();
        let mut new_phases = VecDeque::with_capacity(split_phases.len());
        let mut new_rels = VecDeque::with_capacity(split_rels.len());
        {
            let n2 = self.thalamus.neuron_mut(f2).unwrap();
            for old_p in &split_phases {
                let np = n2.alloc_phase_id();
                phase_map.insert(*old_p, np);
                new_phases.push_back(np);
            }
            for old_r in &split_rels {
                let nr_id = n2.alloc_rel_id();
                rel_map.insert(old_r.rel_id, nr_id);
                let mut nr = old_r.clone();
                nr.rel_id = nr_id;
                new_rels.push_back(nr);
            }
            n2.defs.push(FuncDef {
                rels: new_rels,
                phases: new_phases,
                is_cycle: false,
                is_closed_shape: false,
            });
        }

        // Carry over real `inner` records from `inter.history` into `f2.history`
        let carried_rows: Vec<HistoryRow> = self
            .thalamus
            .neuron(inter)
            .map(|n1| {
                n1.history
                    .iter()
                    .enumerate()
                    .map(|(idx, r)| {
                        let inner: Vec<(RelId, f32)> = r
                            .inner
                            .iter()
                            .filter_map(|&(old_rid, score)| rel_map.get(&old_rid).map(|&nr| (nr, score)))
                            .collect();
                        let tip_p = *phase_map.values().next().unwrap_or(&0);
                        HistoryRow {
                            seq: (idx + 1) as RowSeq,
                            act: r.act,
                            phase: tip_p,
                            covered_by: None,
                            edges: Vec::new(),
                            absorbed: Vec::new(),
                            inner,
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();
        {
            let n2 = self.thalamus.neuron_mut(f2).unwrap();
            n2.next_row_seq = (carried_rows.len() + 1) as RowSeq;
            n2.history = carried_rows.into_iter().collect();
            n2.rebuild_indexes();
        }
        self.thalamus.register_interneuron_indexes(f2);
        self.last_stats.added += 1;

        // Mirror stack-rewrite helper across higher `used_by` definitions & `H` history rows!
        let parents: Vec<NeuronId> = self
            .thalamus
            .neuron(inter)
            .map(|n| n.used_by.iter().map(|&(p, _)| p).collect())
            .unwrap_or_default();
        self.thalamus.dispatch_living(|n| {
            n.rewrite_cut_split(inter, f2, &phase_map);
        });
        for parent in parents {
            self.rewrite_parent_defs_for_cut_split(parent, inter, f2, &phase_map);
        }
    }

    /// Rewrite higher parent `FuncDef`s after Cut-Split (`[…, inter@p_i, …] -> […, f2@new_p, …]`).
    /// Bridge-seam safety check: if a parent thread bridges across BOTH `inter` and `f2` (consecutive
    /// relations now having `rels[i].top_b().neuron != rels[i+1].top_a().neuron`), cut the parent
    /// cleanly at that seam keeping the longer surviving segment so the thread invariant never breaks!
    fn rewrite_parent_defs_for_cut_split(
        &mut self,
        parent: NeuronId,
        old_n: NeuronId,
        new_n: NeuronId,
        phase_map: &FxHashMap<PhaseId, PhaseId>,
    ) {
        let Some(old_refs) = self.thalamus.neuron(parent).map(|n| {
            n.defs
                .iter()
                .flat_map(|d| d.referenced_neurons().into_iter().map(|(id, _)| id))
                .collect::<Vec<_>>()
        }) else {
            return;
        };
        let mut changed = false;
        let became_empty = {
            let Some(pn) = self.thalamus.neuron_mut(parent) else {
                return;
            };
            let next_pid = &mut pn.next_phase_id;
            for def in &mut pn.defs {
                for r in &mut def.rels {
                    for stack in [&mut r.end_a, &mut r.end_b] {
                        for frame in stack.iter_mut() {
                            if frame.neuron == old_n {
                                if let Some(&np) = phase_map.get(&frame.phase_id) {
                                    frame.neuron = new_n;
                                    frame.phase_id = np;
                                    changed = true;
                                }
                            }
                        }
                    }
                }
                // Check continuous-thread invariant: `rels[i].top_b().neuron == rels[i+1].top_a().neuron`
                if changed && !def.rels.is_empty() {
                    let k = def.rels.len();
                    let mut broken_seam: Option<usize> = None;
                    for i in 0..k {
                        let next_i = if def.is_cycle { (i + 1) % k } else { i + 1 };
                        if next_i >= k {
                            break;
                        }
                        if def.rels[i].top_b().neuron != def.rels[next_i].top_a().neuron {
                            broken_seam = Some(i);
                            break;
                        }
                    }
                    if let Some(seam) = broken_seam {
                        if def.is_cycle {
                            // Opening at `seam` still leaves `seam` disconnected; keep longest connected run
                            let rot = (seam + 1) % k;
                            def.rels.rotate_left(rot);
                            def.phases.rotate_left(rot);
                            def.is_cycle = false;
                            def.is_closed_shape = false;
                            // Add a closing phase bead if needed
                            if def.phases.len() == def.rels.len() {
                                let extra_p = *next_pid;
                                *next_pid += 1;
                                def.phases.push_back(extra_p);
                            }
                        } else {
                            // Split open thread at seam `0..=seam` vs `(seam+1)..k` and keep longer segment
                            let left_len = seam + 1;
                            let right_len = k - left_len;
                            if left_len >= right_len {
                                def.rels.truncate(left_len);
                                def.phases.truncate(left_len + 1);
                            } else {
                                for _ in 0..left_len {
                                    def.rels.pop_front();
                                    def.phases.pop_front();
                                }
                            }
                        }
                    }
                }
            }
            pn.defs.retain(|d| !d.is_empty());
            pn.defs.is_empty()
        };
        if changed {
            self.thalamus.sync_interneuron_indexes(parent, &old_refs);
            if became_empty {
                self.last_stats.retired += 1;
                self.queue_decommission(parent);
            }
        }
    }

    /// **R54 — Symmetric `D13` Inline-Merge**:
    /// Collapses redundant open-thread child `child` into its sole top-level parent `parent` when:
    /// 1. `child` has 1 open-thread `FuncDef` (`!is_cycle`) and `>= 1` call in `H`,
    /// 2. 100% of `child`'s `H` calls have `covered_by == Some(parent)` (`0` standalone calls),
    /// 3. `parent` is `child`'s ONLY top-level parent (`depth == 0`) in `child.used_by`,
    /// 4. `parent` has 1 `FuncDef`, references `child` as a single bead, and only touches `child`'s open ends
    ///    (`child.phases.front()` or `child.phases.back()`), preserving the unbranched thread invariant!
    fn try_inline_merge_child(&mut self, child: NeuronId) {
        if !self.thalamus.registry.is_alive(child) {
            return;
        }
        let (child_def, parent_id) = {
            let Some(cn) = self.thalamus.neuron(child) else {
                return;
            };
            if cn.defs.len() != 1 || cn.defs[0].is_cycle || cn.defs[0].is_empty() || cn.history.is_empty() {
                return;
            }
            let Some(first_parent) = cn.history.front().and_then(|r| r.covered_by) else {
                return;
            };
            if !cn.history.iter().all(|r| r.covered_by == Some(first_parent)) {
                return;
            }
            // Sole top-level (`depth == 0`) parent check
            let top_parents: Vec<NeuronId> = cn
                .used_by
                .iter()
                .filter(|&&(_, depth)| depth == 0)
                .map(|&(p, _)| p)
                .collect();
            if top_parents.len() != 1 || top_parents[0] != first_parent {
                return;
            }
            (cn.defs[0].clone(), first_parent)
        };
        if !self.thalamus.registry.is_alive(parent_id) {
            return;
        }
        let parent_def = {
            let Some(pn) = self.thalamus.neuron(parent_id) else {
                return;
            };
            if pn.defs.len() != 1 || pn.defs[0].is_empty() {
                return;
            }
            pn.defs[0].clone()
        };

        // Locate the single bead in `parent_def` whose top neuron is `child`
        let child_beads: Vec<usize> = (0..parent_def.bead_count())
            .filter(|&i| parent_def.bead_neuron(i) == child)
            .collect();
        if child_beads.len() != 1 {
            return;
        }
        let bead_idx = child_beads[0];
        let parent_child_phase = parent_def.phases[bead_idx];

        let c_front_p = *child_def.phases.front().unwrap();
        let c_back_p = *child_def.phases.back().unwrap();

        // Check incoming relation (entering `bead_idx`) and outgoing relation (leaving `bead_idx`) in `parent_def`
        let pk = parent_def.rels.len();
        let in_rel_idx = if bead_idx > 0 {
            Some(bead_idx - 1)
        } else if parent_def.is_cycle {
            Some(pk - 1)
        } else {
            None
        };
        let out_rel_idx = if bead_idx < pk { Some(bead_idx) } else { None };

        let in_touch = in_rel_idx.map(|i| parent_def.rels[i].top_b().phase_id);
        let out_touch = out_rel_idx.map(|i| parent_def.rels[i].top_a().phase_id);

        // Must touch ONLY `child`'s open ends (`c_front_p` or `c_back_p`) and not enter+exit the same end if both present
        for t in [in_touch, out_touch].into_iter().flatten() {
            if t != c_front_p && t != c_back_p {
                return;
            }
        }
        // Determine whether `child.rels` splices forward (`front -> back`) or reversed (`back -> front`)
        let reverse_child = match (in_touch, out_touch) {
            (Some(it), Some(ot)) => {
                if it == c_front_p && ot == c_back_p {
                    false
                } else if it == c_back_p && ot == c_front_p {
                    true
                } else {
                    return; // enters and exits same end -> would create a branch/hairpin
                }
            }
            (Some(it), None) => it == c_back_p,
            (None, Some(ot)) => ot == c_front_p,
            (None, None) => return,
        };

        // Build oriented spliced relations and phases of `child`
        let (spliced_rels_orig, spliced_phases_orig): (Vec<FuncRelation>, Vec<PhaseId>) = if !reverse_child {
            (child_def.rels.iter().cloned().collect(), child_def.phases.iter().copied().collect())
        } else {
            (
                child_def.rels.iter().rev().map(FuncRelation::reversed).collect(),
                child_def.phases.iter().rev().copied().collect(),
            )
        };

        // Allocate fresh monotonic PhaseIds & RelIds on `parent` for `child`'s beads & relations
        let old_parent_refs: Vec<NeuronId> = parent_def.referenced_neurons().into_iter().map(|(id, _)| id).collect();
        let mut child_to_parent_phase: FxHashMap<PhaseId, PhaseId> = FxHashMap::default();
        let mut child_to_parent_rel: FxHashMap<RelId, RelId> = FxHashMap::default();
        let mut new_spliced_phases = Vec::with_capacity(spliced_phases_orig.len());
        let mut new_spliced_rels = Vec::with_capacity(spliced_rels_orig.len());
        {
            let pn = self.thalamus.neuron_mut(parent_id).unwrap();
            for old_p in &spliced_phases_orig {
                let np = pn.alloc_phase_id();
                child_to_parent_phase.insert(*old_p, np);
                new_spliced_phases.push(np);
            }
            for r in &spliced_rels_orig {
                let nr_id = pn.alloc_rel_id();
                child_to_parent_rel.insert(r.rel_id, nr_id);
                let mut nr = r.clone();
                nr.rel_id = nr_id;
                new_spliced_rels.push(nr);
            }
        }

        // Splice into `parent_def`: strip `child` off the top of `in_rel.end_b` and `out_rel.end_a`!
        let mut next_rels: Vec<FuncRelation> = parent_def.rels.iter().cloned().collect();
        if let Some(ii) = in_rel_idx {
            if next_rels[ii].end_b.len() < 2 {
                return;
            }
            next_rels[ii].end_b.pop(); // strips `child` off top -> exposes child's entry bead!
        }
        if let Some(oi) = out_rel_idx {
            if next_rels[oi].end_a.len() < 2 {
                return;
            }
            next_rels[oi].end_a.pop(); // strips `child` off top -> exposes child's exit bead!
        }

        // Insert `new_spliced_rels` at `bead_idx` (between `in_rel` and `out_rel`) and replace `phases[bead_idx]`
        let mut final_rels = VecDeque::with_capacity(next_rels.len() + new_spliced_rels.len());
        for (i, r) in next_rels.into_iter().enumerate() {
            if i == bead_idx {
                final_rels.extend(new_spliced_rels.iter().cloned());
            }
            final_rels.push_back(r);
        }
        if bead_idx == pk {
            final_rels.extend(new_spliced_rels.iter().cloned());
        }

        let mut final_phases = VecDeque::with_capacity(parent_def.phases.len() + new_spliced_phases.len() - 1);
        for (i, p) in parent_def.phases.iter().copied().enumerate() {
            if i == bead_idx {
                final_phases.extend(new_spliced_phases.iter().copied());
            } else {
                final_phases.push_back(p);
            }
        }

        // Carry over `child`'s real `inner` records onto `parent`'s matching recent calls (1-to-1)
        let child_inners: Vec<Vec<(RelId, f32)>> = self
            .thalamus
            .neuron(child)
            .unwrap()
            .history
            .iter()
            .map(|r| {
                r.inner
                    .iter()
                    .filter_map(|&(rid, s)| child_to_parent_rel.get(&rid).map(|&nr| (nr, s)))
                    .collect()
            })
            .collect();
        {
            let pn = self.thalamus.neuron_mut(parent_id).unwrap();
            pn.defs[0] = FuncDef {
                rels: final_rels,
                phases: final_phases,
                is_cycle: parent_def.is_cycle,
                is_closed_shape: parent_def.is_closed_shape,
            };
            let p_len = pn.history.len();
            let c_len = child_inners.len();
            let take = p_len.min(c_len);
            for k in 0..take {
                let p_row = &mut pn.history[p_len - 1 - k];
                let c_inner = &child_inners[c_len - 1 - k];
                p_row.inner.extend(c_inner.iter().copied());
            }
            pn.rebuild_indexes();
        }

        // Rewrite higher `used_by` defs & all `H` history rows: `[..., child@p_i, parent@p_child, ...] -> [..., parent@mapped_p_i, ...]`
        let higher_parents: Vec<NeuronId> = self
            .thalamus
            .neuron(parent_id)
            .map(|n| n.used_by.iter().map(|&(p, _)| p).collect())
            .unwrap_or_default();
        self.thalamus.dispatch_living(|n| {
            n.rewrite_inline_merge(child, parent_id, parent_child_phase, &child_to_parent_phase);
        });
        for hp in higher_parents {
            let hp_old_refs: Vec<NeuronId> = self
                .thalamus
                .neuron(hp)
                .map(|n| {
                    n.defs
                        .iter()
                        .flat_map(|d| d.referenced_neurons().into_iter().map(|(id, _)| id))
                        .collect()
                })
                .unwrap_or_default();
            let mut hp_changed = false;
            if let Some(hpn) = self.thalamus.neuron_mut(hp) {
                for d in &mut hpn.defs {
                    for r in &mut d.rels {
                        hp_changed |= rewrite_rel_stack_inline(
                            &mut r.end_a,
                            child,
                            parent_id,
                            parent_child_phase,
                            &child_to_parent_phase,
                        );
                        hp_changed |= rewrite_rel_stack_inline(
                            &mut r.end_b,
                            child,
                            parent_id,
                            parent_child_phase,
                            &child_to_parent_phase,
                        );
                    }
                }
            }
            if hp_changed {
                self.thalamus.sync_interneuron_indexes(hp, &hp_old_refs);
            }
        }

        // Sync `parent`'s indexes and decommission `child`
        self.thalamus.sync_interneuron_indexes(parent_id, &old_parent_refs);
        let child_old_refs: Vec<NeuronId> = child_def.referenced_neurons().into_iter().map(|(id, _)| id).collect();
        if let Some(cn) = self.thalamus.neuron_mut(child) {
            cn.defs.clear();
        }
        self.thalamus.sync_interneuron_indexes(child, &child_old_refs);
        self.last_stats.retired += 1;
        self.queue_decommission(child);
    }

    /// **R50 — Thread `Join`** on open threads of Pass 1's activated interneuron `inter`.
    /// - Inspects `C.edges` touching `phases.front()` or `phases.back()` (Self-Stripping `C`) AND
    ///   `C.absorbed` connecting `phases.back() <-> phases.front()` passing BOTH Pass-2 Cycle-Closing Guards
    ///   (`offset != 0` AND `K >= 3`).
    /// - No retroactive `cover_by_join`!
    fn try_join_interneuron(&mut self, inter: NeuronId, claimed_by_join: &mut FxHashSet<ActId>) {
        if !self.thalamus.registry.is_alive(inter) {
            return;
        }
        let def_count = self.thalamus.defs_of(inter).len();
        for def_idx in 0..def_count {
            let def = {
                let Some(n) = self.thalamus.neuron(inter) else {
                    return;
                };
                let Some(d) = n.defs.get(def_idx) else {
                    continue;
                };
                if d.is_cycle || d.is_empty() || n.history.is_empty() {
                    continue;
                }
                d.clone()
            };
            let history_clone: Vec<HistoryRow> = self
                .thalamus
                .neuron(inter)
                .map(|n| n.history.iter().cloned().collect())
                .unwrap_or_default();

            let raw_cands = self.collect_join_candidates(inter, &def, &history_clone);
            if raw_cands.is_empty() {
                continue;
            }

            let mut best: Option<(JoinCand, f32, Vec<ActId>)> = None;
            for cand in raw_cands {
                let Some((gain, targets)) =
                    self.score_join_candidate(inter, &def, &history_clone, &cand, claimed_by_join)
                else {
                    continue;
                };
                let better = match &best {
                    None => true,
                    Some((bc, bg, _)) => {
                        gain > *bg + 1e-6
                            || ((gain - *bg).abs() <= 1e-6 && cand.closes_cycle && !bc.closes_cycle)
                    }
                };
                if better {
                    best = Some((cand, gain, targets));
                }
            }

            if let Some((winner, _, winner_targets)) = best {
                if !winner.is_absorbed {
                    claimed_by_join.extend(winner_targets);
                }
                self.apply_join_winner(inter, def_idx, &def, winner);
            }
        }
    }

    /// Collect unique structural `Join` candidates (outside edges & absorbed closing edges)
    /// from `inter`'s uncovered history rows.
    fn collect_join_candidates(
        &self,
        inter: NeuronId,
        def: &FuncDef,
        history: &[HistoryRow],
    ) -> Vec<JoinCand> {
        let p_front = *def.phases.front().unwrap();
        let p_back = *def.phases.back().unwrap();
        let front_neuron = def.bead_neuron(0);
        let back_neuron = def.bead_neuron(def.bead_count() - 1);
        let front_top_frame = def.rels.front().unwrap().top_a();
        let back_top_frame = def.rels.back().unwrap().top_b();
        let thread_offset_sum: Offset = def.rels.iter().fold(Pos::zero(), |acc, r| acc.plus(&r.offset));

        let mut raw_cands: Vec<JoinCand> = Vec::new();
        let mut push_unique = |cand: JoinCand| {
            if raw_cands.iter().any(|c| {
                c.at_back == cand.at_back
                    && c.closes_cycle == cand.closes_cycle
                    && c.rel.structural_eq(&cand.rel)
            }) {
                return;
            }
            raw_cands.push(cand);
        };

        for row in history {
            // Only uncovered Calls (standing on the apex, `D24`/`R50`) may propose Join candidates.
            if row.covered_by.is_some() {
                continue;
            }
            // 1. Outside edges touching `p_back` or `p_front` (Self-Stripping `inter` off `end_a`,
            //    and off `end_b` as well when an adjacent Call of `inter` stands at the opposite end!)
            for snap in &row.edges {
                let Some(ta) = snap.end_a.last() else {
                    continue;
                };
                if ta.neuron != inter || snap.end_a.len() < 2 {
                    continue;
                }
                let Some(tb) = snap.end_b.last() else {
                    continue;
                };
                let stripped_a: Vec<RelStackFrame> =
                    snap.end_a[..snap.end_a.len() - 1].iter().map(SnapFrame::to_rel_frame).collect();

                // Case 1a: Adjacent Call of the SAME interneuron (`C1@p_back — C2@p_front`):
                // Self-Strip `inter` off BOTH ends to propose closing an advancing cycle!
                if tb.neuron == inter {
                    if snap.offset.is_zero()
                        || snap.end_b.len() < 2
                        || snap.end_b[..snap.end_b.len() - 1].iter().any(|f| f.neuron == inter)
                    {
                        continue;
                    }
                    let stripped_b: Vec<RelStackFrame> =
                        snap.end_b[..snap.end_b.len() - 1].iter().map(SnapFrame::to_rel_frame).collect();
                    if ta.phase_id == p_back
                        && tb.phase_id == p_front
                        && stripped_a.last().unwrap().neuron == back_neuron
                        && stripped_b.last().unwrap().neuron == front_neuron
                        && !thread_offset_sum.plus(&snap.offset).is_zero()
                    {
                        let rel = FuncRelation {
                            rel_id: 0,
                            offset: snap.offset.clone(),
                            end_a: stripped_a,
                            end_b: stripped_b,
                        };
                        if !def.rels.iter().any(|r| r.matches_undirected_exact(&rel)) {
                            push_unique(JoinCand { rel, at_back: true, closes_cycle: true, is_absorbed: false });
                        }
                    } else if ta.phase_id == p_front
                        && tb.phase_id == p_back
                        && stripped_a.last().unwrap().neuron == front_neuron
                        && stripped_b.last().unwrap().neuron == back_neuron
                        && !thread_offset_sum.plus(&snap.offset.negated()).is_zero()
                    {
                        let rel = FuncRelation {
                            rel_id: 0,
                            offset: snap.offset.negated(),
                            end_a: stripped_b,
                            end_b: stripped_a,
                        };
                        if !def.rels.iter().any(|r| r.matches_undirected_exact(&rel)) {
                            push_unique(JoinCand { rel, at_back: false, closes_cycle: true, is_absorbed: false });
                        }
                    }
                    continue;
                }

                // Never join an edge whose far end contains `inter` deeper or depends on `inter` (prevents cycles in defs)
                if snap.end_b.iter().any(|f| f.neuron == inter) || self.reaches_down_def(tb.neuron, inter) {
                    continue;
                }
                let end_b_frames: Vec<RelStackFrame> =
                    snap.end_b.iter().map(SnapFrame::to_rel_frame).collect();

                if ta.phase_id == p_back && stripped_a.last().unwrap().neuron == back_neuron {
                    let rel = FuncRelation {
                        rel_id: 0,
                        offset: snap.offset.clone(),
                        end_a: stripped_a.clone(),
                        end_b: end_b_frames.clone(),
                    };
                    // An outside edge can only close a genuine advancing cycle; closed shapes close via `row.absorbed`.
                    let closes = !rel.offset.is_zero()
                        && *stripped_a.last().unwrap() == back_top_frame
                        && *end_b_frames.last().unwrap() == front_top_frame
                        && !thread_offset_sum.plus(&rel.offset).is_zero();
                    if !def.rels.iter().any(|r| r.matches_undirected_exact(&rel)) {
                        push_unique(JoinCand { rel, at_back: true, closes_cycle: closes, is_absorbed: false });
                    }
                }
                if ta.phase_id == p_front && stripped_a.last().unwrap().neuron == front_neuron {
                    // Oriented along thread: `new_node -> front`, so negate offset and swap ends!
                    let rel = FuncRelation {
                        rel_id: 0,
                        offset: snap.offset.negated(),
                        end_a: end_b_frames,
                        end_b: stripped_a,
                    };
                    let closes = !rel.offset.is_zero()
                        && *rel.end_b.last().unwrap() == front_top_frame
                        && *rel.end_a.last().unwrap() == back_top_frame
                        && !thread_offset_sum.plus(&rel.offset).is_zero();
                    if !def.rels.iter().any(|r| r.matches_undirected_exact(&rel)) {
                        push_unique(JoinCand { rel, at_back: false, closes_cycle: closes, is_absorbed: false });
                    }
                }
            }

            // 2. Absorbed internal edges connecting `p_back` <-> `p_front` (BOTH Pass-2 Cycle-Closing Guards!)
            if def.bead_count() >= 3 {
                for snap in &row.absorbed {
                    if snap.offset.is_zero() {
                        continue;
                    }
                    let (Some(ta), Some(tb)) = (snap.end_a.last(), snap.end_b.last()) else {
                        continue;
                    };
                    if ta.neuron != inter || tb.neuron != inter || snap.end_a.len() < 2 || snap.end_b.len() < 2 {
                        continue;
                    }
                    let sa: Vec<RelStackFrame> =
                        snap.end_a[..snap.end_a.len() - 1].iter().map(SnapFrame::to_rel_frame).collect();
                    let sb: Vec<RelStackFrame> =
                        snap.end_b[..snap.end_b.len() - 1].iter().map(SnapFrame::to_rel_frame).collect();

                    let rel_opt = if ta.phase_id == p_back && tb.phase_id == p_front {
                        Some(FuncRelation { rel_id: 0, offset: snap.offset.clone(), end_a: sa, end_b: sb })
                    } else if tb.phase_id == p_back && ta.phase_id == p_front {
                        Some(FuncRelation { rel_id: 0, offset: snap.offset.negated(), end_a: sb, end_b: sa })
                    } else {
                        None
                    };
                    if let Some(rel) = rel_opt {
                        if !def.rels.iter().any(|r| r.matches_undirected_exact(&rel)) {
                            push_unique(JoinCand { rel, at_back: true, closes_cycle: true, is_absorbed: true });
                        }
                    }
                }
            }
        }
        raw_cands
    }

    /// Score one `JoinCand` over eligible rows of `history` (`gain = with - without - 1.0 > 0`),
    /// respecting `claimed_by_join` for current-board targets.
    fn score_join_candidate(
        &self,
        inter: NeuronId,
        def: &FuncDef,
        history: &[HistoryRow],
        cand: &JoinCand,
        claimed_by_join: &FxHashSet<ActId>,
    ) -> Option<(f32, Vec<ActId>)> {
        // Skip if another existing function already holds this exact relation (no stealing!)
        if self.any_listener_holds_exact(&cand.rel) {
            return None;
        }
        let p_front = *def.phases.front().unwrap();
        let p_back = *def.phases.back().unwrap();
        let front_rid = def.rels.front().unwrap().rel_id;
        let back_rid = def.rels.back().unwrap().rel_id;
        let req_rid = if cand.at_back { back_rid } else { front_rid };

        let mut with = 0.0f32;
        let mut without = 0.0f32;
        let mut seen_eids: FxHashSet<EdgeId> = FxHashSet::default();
        let mut cand_board_targets: Vec<ActId> = Vec::new();
        let mut any_current_board_hit = false;

        for row in history {
            // Only score calls where the attachment end actually existed in `def` (exact Join/Leave duality!)
            if cand.is_absorbed {
                if !row.inner.iter().any(|&(rid, _)| rid == front_rid)
                    || !row.inner.iter().any(|&(rid, _)| rid == back_rid)
                {
                    continue;
                }
            } else if !row.inner.iter().any(|&(rid, _)| rid == req_rid) {
                continue;
            }
            // A Call already covered by a parent cannot credit a Join candidate.
            if row.covered_by.is_some() {
                without += 1.0;
                continue;
            }

            let best_hit = if cand.is_absorbed {
                Self::best_absorbed_join_hit(inter, p_front, p_back, row, cand, &seen_eids)
            } else {
                self.best_outside_join_hit(
                    inter,
                    p_front,
                    p_back,
                    row,
                    cand,
                    &seen_eids,
                    claimed_by_join,
                    &mut any_current_board_hit,
                )
            };

            if let Some((g, eid, board_target)) = best_hit {
                seen_eids.insert(eid);
                with += g;
                if let Some(oa) = board_target {
                    cand_board_targets.push(oa);
                }
            } else {
                without += 1.0;
            }
        }

        // If every current-board instance of this candidate was already claimed by an earlier Join
        // in this frame, skip it so two functions do not grab the same activation simultaneously.
        if !cand.is_absorbed && any_current_board_hit && cand_board_targets.is_empty() {
            return None;
        }
        let gain = with - without - 1.0;
        if gain <= 1e-6 {
            return None;
        }
        Some((gain, cand_board_targets))
    }

    /// Best matching absorbed edge in `row` for an absorbed cycle-closing `JoinCand`.
    fn best_absorbed_join_hit(
        inter: NeuronId,
        p_front: PhaseId,
        p_back: PhaseId,
        row: &HistoryRow,
        cand: &JoinCand,
        seen_eids: &FxHashSet<EdgeId>,
    ) -> Option<(f32, EdgeId, Option<ActId>)> {
        let mut best_hit: Option<(f32, EdgeId, Option<ActId>)> = None;
        for snap in &row.absorbed {
            if seen_eids.contains(&snap.edge_id) {
                continue;
            }
            let (Some(ta), Some(tb)) = (snap.end_a.last(), snap.end_b.last()) else {
                continue;
            };
            if ta.neuron != inter || tb.neuron != inter || snap.end_a.len() < 2 || snap.end_b.len() < 2 {
                continue;
            }
            let sa = &snap.end_a[..snap.end_a.len() - 1];
            let sb = &snap.end_b[..snap.end_b.len() - 1];
            let err_opt = if ta.phase_id == p_back && tb.phase_id == p_front {
                match_oriented(&cand.rel, sa, sb, &snap.offset)
            } else if tb.phase_id == p_back && ta.phase_id == p_front {
                match_oriented(&cand.rel, sb, sa, &snap.offset.negated())
            } else {
                None
            };
            if let Some(err) = err_opt {
                let g = 1.0 - err;
                if best_hit.map_or(true, |(bg, _, _)| g > bg) {
                    best_hit = Some((g, snap.edge_id, None));
                }
            }
        }
        best_hit
    }

    /// Best matching outside edge in `row` for a non-absorbed `JoinCand`, checking `claimed_by_join`
    /// for any edge still live on the current board.
    #[allow(clippy::too_many_arguments)]
    fn best_outside_join_hit(
        &self,
        inter: NeuronId,
        p_front: PhaseId,
        p_back: PhaseId,
        row: &HistoryRow,
        cand: &JoinCand,
        seen_eids: &FxHashSet<EdgeId>,
        claimed_by_join: &FxHashSet<ActId>,
        any_current_board_hit: &mut bool,
    ) -> Option<(f32, EdgeId, Option<ActId>)> {
        let (attach_p, other_p) = if cand.at_back { (p_back, p_front) } else { (p_front, p_back) };
        let mut best_hit: Option<(f32, EdgeId, Option<ActId>)> = None;
        for snap in &row.edges {
            if seen_eids.contains(&snap.edge_id) {
                continue;
            }
            let Some(ta) = snap.end_a.last() else {
                continue;
            };
            if ta.neuron != inter || ta.phase_id != attach_p || snap.end_a.len() < 2 {
                continue;
            }
            let sa = &snap.end_a[..snap.end_a.len() - 1];
            let tb = snap.end_b.last();
            let b_is_self = tb.map_or(false, |f| f.neuron == inter && snap.end_b.len() >= 2);
            if b_is_self && (!cand.closes_cycle || tb.unwrap().phase_id != other_p) {
                continue;
            }
            let sb = if b_is_self {
                &snap.end_b[..snap.end_b.len() - 1]
            } else {
                &snap.end_b[..]
            };
            let err_opt = if cand.at_back {
                match_oriented(&cand.rel, sa, sb, &snap.offset)
            } else {
                match_oriented(&cand.rel, sb, sa, &snap.offset.negated())
            };
            if let Some(err) = err_opt {
                let mut board_target: Option<ActId> = None;
                if let Some(board_edge) = self.thalamus.board.edge(snap.edge_id) {
                    let other_act = if board_edge.top_a().act == row.act {
                        Some(board_edge.top_b().act)
                    } else if board_edge.top_b().act == row.act {
                        Some(board_edge.top_a().act)
                    } else {
                        None
                    };
                    if let Some(oa) = other_act {
                        *any_current_board_hit = true;
                        if claimed_by_join.contains(&oa) {
                            continue;
                        }
                        board_target = Some(oa);
                    }
                }
                let g = 1.0 - err;
                if best_hit.map_or(true, |(bg, _, _)| g > bg) {
                    best_hit = Some((g, snap.edge_id, board_target));
                }
            }
        }
        best_hit
    }

    /// Install a winning `JoinCand` onto `inter.defs[def_idx]` and sync `listeners`/`used_by`.
    fn apply_join_winner(&mut self, inter: NeuronId, def_idx: usize, old_def: &FuncDef, winner: JoinCand) {
        let old_refs: Vec<NeuronId> = old_def.referenced_neurons().into_iter().map(|(id, _)| id).collect();
        {
            let n = self.thalamus.neuron_mut(inter).unwrap();
            let new_rid = n.alloc_rel_id();
            let mut rel = winner.rel;
            rel.rel_id = new_rid;
            if winner.closes_cycle {
                n.defs[def_idx].rels.push_back(rel);
                n.defs[def_idx].is_cycle = true;
                n.defs[def_idx].is_closed_shape = winner.is_absorbed;
            } else if winner.at_back {
                let new_p = n.alloc_phase_id();
                n.defs[def_idx].rels.push_back(rel);
                n.defs[def_idx].phases.push_back(new_p);
            } else {
                let new_p = n.alloc_phase_id();
                n.defs[def_idx].rels.push_front(rel);
                n.defs[def_idx].phases.push_front(new_p);
            }
        }
        self.thalamus.sync_interneuron_indexes(inter, &old_refs);
    }

    /// D36 uniqueness check using `listeners` (zero `exact_rels` map!).
    pub(crate) fn any_listener_holds_exact(&self, cand: &FuncRelation) -> bool {
        let a = cand.top_a().neuron;
        let b = cand.top_b().neuron;
        let mut inters = Vec::new();
        if let Some(na) = self.thalamus.neuron(a) {
            if let Some(list) = na.listeners.get(&(b, cand.offset.clone())) {
                inters.extend(list.iter().copied());
            }
        }
        if let Some(nb) = self.thalamus.neuron(b) {
            if let Some(list) = nb.listeners.get(&(a, cand.offset.negated())) {
                inters.extend(list.iter().copied());
            }
        }
        inters.sort_unstable();
        inters.dedup();
        inters.into_iter().any(|id| {
            self.thalamus.registry.is_alive(id)
                && self.thalamus.neuron(id).map_or(false, |n| n.holds_matching_rel(cand))
        })
    }

    // ────────────────────────── Pass 2 Step 2b: Create Waves ─────────────────

    /// Create new interneurons ONE AT A TIME and immediately Fit & Elect each one,
    /// activating each wave's newly created Calls together in batch, and repeating only for
    /// new higher functions whose standing edges now reach strength `>= 3`.
    fn create_pass_2b(&mut self, pending: &mut FxHashMap<ActId, PendingCallData>) -> usize {
        let fno = self.frame_no;
        let mut waves_run = 0usize;

        for _wave in 0..MAX_WAVES {
            let mut created_in_wave = false;
            loop {
                if self.alive >= self.max_neurons {
                    break;
                }
                // Group standing active edges between already-activated uncovered nodes by exact structural relation
                struct Group {
                    rel: FuncRelation,
                    standing_count: usize,
                    oldest_eid: EdgeId,
                    same_channel: bool,
                }
                let mut groups: FxHashMap<(Offset, Vec<RelStackFrame>, Vec<RelStackFrame>), Group> =
                    FxHashMap::default();

                for edge in self.thalamus.board.edges.values() {
                    let ta = edge.top_a();
                    let tb = edge.top_b();
                    let (Some(act_a), Some(act_b)) =
                        (self.thalamus.board.act(ta.act), self.thalamus.board.act(tb.act))
                    else {
                        continue;
                    };
                    if !act_a.activated || !act_b.activated {
                        continue;
                    }
                    if act_a.covered_by.is_some() || act_b.covered_by.is_some() {
                        continue;
                    }
                    let snap = edge.snapshot();
                    let rel = FuncRelation::from_snap(0, &snap);
                    // Skip if any existing listener already holds this exact relation (D36)
                    if self.any_listener_holds_exact(&rel) {
                        continue;
                    }
                    let key = (rel.offset.clone(), rel.end_a.clone(), rel.end_b.clone());
                    let same_ch = match (
                        self.thalamus.registry.get(ta.neuron).and_then(|f| f.channel),
                        self.thalamus.registry.get(tb.neuron).and_then(|f| f.channel),
                    ) {
                        (Some(ca), Some(cb)) => ca == cb,
                        _ => false,
                    };
                    groups
                        .entry(key)
                        .and_modify(|g| {
                            g.standing_count += 1;
                            if edge.id < g.oldest_eid {
                                g.oldest_eid = edge.id;
                            }
                        })
                        .or_insert(Group {
                            rel,
                            standing_count: 1,
                            oldest_eid: edge.id,
                            same_channel: same_ch,
                        });
                }

                // Pick single best candidate with raw uncovered strength >= 3
                let mut best: Option<(FuncRelation, usize, f32, bool, EdgeId)> = None;
                for g in groups.into_values() {
                    let raw_str = self.relation_raw_strength(&g.rel, None);
                    if raw_str < 3.0 - 1e-6 {
                        continue;
                    }
                    let pick = match &best {
                        None => true,
                        Some((_, bc, bs, bsc, bo)) => {
                            if g.standing_count != *bc {
                                g.standing_count > *bc
                            } else if self.same_channel_tiebreak && g.same_channel != *bsc {
                                g.same_channel
                            } else if (raw_str - *bs).abs() > 1e-6 {
                                raw_str > *bs
                            } else {
                                g.oldest_eid < *bo
                            }
                        }
                    };
                    if pick {
                        best = Some((g.rel, g.standing_count, raw_str, g.same_channel, g.oldest_eid));
                    }
                }

                let Some((rel_template, _, _, _, _)) = best else {
                    break;
                };

                // Allocate 1 new interneuron immediately (R16)
                let mut axes = Axes::time();
                for nid in [rel_template.top_a().neuron, rel_template.top_b().neuron] {
                    if let Some(f) = self.thalamus.registry.get(nid) {
                        axes = axes.union(&f.axes);
                    }
                }
                let new_inter = self.allocate_interneuron_slot(axes);
                let is_self_cycle = rel_template.top_a().neuron == rel_template.top_b().neuron
                    && !rel_template.offset.is_zero();
                {
                    let n = self.thalamus.neuron_mut(new_inter).unwrap();
                    let rid = n.alloc_rel_id();
                    let p0 = n.alloc_phase_id();
                    let p1 = if is_self_cycle { None } else { Some(n.alloc_phase_id()) };
                    let mut rel = rel_template;
                    rel.rel_id = rid;
                    n.defs.push(FuncDef::new_single(rel, p0, p1));
                }
                self.thalamus.register_interneuron_indexes(new_inter);

                // Immediately Fit & Elect `new_inter` on the remaining active board!
                let all_eids: Vec<EdgeId> = self.thalamus.board.edges.keys().copied().collect();
                let fits = find_and_fit(&self.thalamus, &all_eids, Some(new_inter));
                let elected = elect_fits(&mut self.thalamus, fits, fno, self.same_channel_tiebreak);
                if elected.is_empty() {
                    // Safety net: never leave an unused interneuron!
                    let refs: Vec<NeuronId> = self
                        .thalamus
                        .neuron(new_inter)
                        .map(|n| {
                            n.defs
                                .iter()
                                .flat_map(|d| d.referenced_neurons().into_iter().map(|(id, _)| id))
                                .collect()
                        })
                        .unwrap_or_default();
                    if let Some(n) = self.thalamus.neuron_mut(new_inter) {
                        n.defs.clear();
                    }
                    self.thalamus.sync_interneuron_indexes(new_inter, &refs);
                    self.queue_decommission(new_inter);
                    break;
                }
                self.last_stats.added += 1;
                created_in_wave = true;
                self.apply_elected_calls(elected, pending);
            }

            if !created_in_wave || self.thalamus.board.unactivated.is_empty() {
                break;
            }
            // Wave Activate: activate all newly created Calls of this wave together in batch
            waves_run += 1;
            self.activate_unactivated_batch(pending);
        }

        waves_run
    }

    /// Helper to allocate one interneuron slot in `Thalamus` and bump `self.alive`.
    pub(crate) fn allocate_interneuron_slot(&mut self, axes: Axes) -> NeuronId {
        let facts = NeuronFacts {
            kind: Kind::Inter,
            dim: None,
            bucket: 0,
            channel: None,
            axes,
            alive: true,
        };
        let id = self.thalamus.allot_neuron(facts, self.h);
        self.alive += 1;
        self.reach_of.insert(id, 1);
        id
    }
}
