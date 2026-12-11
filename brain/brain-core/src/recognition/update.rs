/// Pass 2 Step 2a (`Update`): `Leave`, `Cut-Split`, `Inline-Merge` and `Join` on what Pass 1 left.

use std::collections::VecDeque;
use std::hash::BuildHasher;

use rayon::prelude::*;
use rustc_hash::{FxBuildHasher, FxHashMap, FxHashSet};

use super::types::JoinCand;
use crate::brain::Brain;
use crate::core::{Axes, EdgeSnapshot, Offset};
use crate::dictionary::{match_oriented, FuncDef, FuncRelation};
use crate::storage::{rewrite_stack_inline, Observation};
use crate::types::*;

impl Brain {
    // ────────────────────────── Raw strength helpers ─────────────────────────

    /// Raw strength of `rel` (max of its two top endpoints' `H` histories, respecting `covered_by`).
    pub(crate) fn relation_raw_strength(&self, rel: &FuncRelation, for_func: Option<NeuronId>) -> f32 {
        let a = rel.top_a().neuron_id;
        let b = rel.top_b().neuron_id;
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

    /// True iff neuron `start` reaches `target` down through function definitions (prevents circular definitions).
    /// Every neuron whose function the search reads goes into `reads`.
    fn reaches_down_def(&self, start: NeuronId, target: NeuronId, reads: &mut FxHashSet<NeuronId>) -> bool {
        if start == target {
            return true;
        }
        let mut seen = FxHashSet::default();
        let mut stack = vec![start];
        seen.insert(start);
        while let Some(cur) = stack.pop() {
            reads.insert(cur);
            let Some(n) = self.thalamus.neuron(cur) else {
                continue;
            };
            if let Some(def) = &n.def {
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

    pub(super) fn update_pass_2a(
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
        let plans: Vec<Option<FuncDef>> = if candidates.len() >= 32 {
            candidates.par_iter().map(|&inter| self.plan_leave(inter)).collect()
        } else {
            candidates.iter().map(|&inter| self.plan_leave(inter)).collect()
        };
        for (&inter, plan) in candidates.iter().zip(plans) {
            if let Some(left) = plan {
                self.apply_leave(inter, left);
            }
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
        let mut claimed_by_join: FxHashSet<ActivationId> = FxHashSet::default();
        let preps: Vec<Option<JoinPrep>> = if join_cands.len() >= 8 {
            join_cands.par_iter().map(|&inter| self.prepare_join(inter)).collect()
        } else {
            join_cands.iter().map(|&inter| self.prepare_join(inter)).collect()
        };
        let mut joined: FxHashSet<NeuronId> = FxHashSet::default();
        // The neurons whose listeners a Join of this frame may have changed: every neuron a joined function refers to.
        let mut touched: FxHashSet<NeuronId> = FxHashSet::default();
        for (inter, prep) in join_cands.into_iter().zip(preps) {
            if self.try_join_interneuron(inter, prep, &mut claimed_by_join, &joined, &touched) {
                joined.insert(inter);
                if let Some(def) = self.thalamus.def_of(inter) {
                    touched.extend(def.referenced_neurons().into_iter().map(|(id, _)| id));
                }
            }
        }
    }

    /// **R18 — Prune (`Leave`)** on interneuron `inter`:
    /// - Open thread (`K >= 2`): either end (`front` / `back`) leaves if `inside + beside` worth `<= 0`
    ///   OR raw strength `< 2`.
    /// - Loop (`K >= 2`): ANY relation leaves (lowest worth first), rotating cleanly without renumbering.
    /// - Sole relation (`K == 1`): leaves if raw strength `< 3` -> empties `FuncDef` -> queues R38.
    /// The function `inter` is left with once its relations have left, where any leaves.
    /// It reads only `inter`'s own function and the histories, which no Leave changes, so the plans of a frame's
    /// interneurons can be made side by side.
    fn plan_leave(&self, inter: NeuronId) -> Option<FuncDef> {
        if !self.thalamus.registry.is_alive(inter) {
            return None;
        }
        let n = self.thalamus.neuron(inter)?;
        let mut def = n.def.clone()?;
        let has_calls = !n.history.is_empty();

        let mut any_changed = false;
        loop {
            if def.is_empty() {
                break;
            }
            let k = def.rels.len();
            let is_cycle = def.is_cycle;
            let eligible_indices = if k == 1 {
                vec![0]
            } else if def.is_cycle {
                (0..k).collect()
            } else {
                vec![0, k - 1]
            };

            if k == 1 {
                let rel = def.rels[0].clone();
                let raw_str = self.relation_raw_strength(&rel, Some(inter));
                if raw_str < 3.0 - 1e-6 {
                    if is_cycle {
                        def.open_loop_at(0);
                    } else {
                        def.pop_back_rel();
                    }
                    any_changed = true;
                }
                break;
            }

            // Multi-relation (`k >= 2`): evaluate all eligible relations
            let mut worst: Option<(usize, f32, f32)> = None; // (r_idx, worth, raw_str)
            for r_idx in eligible_indices {
                let (pa, pb) = def.rel_phases(r_idx);
                let mut neighbor_rids = Vec::with_capacity(2);
                if def.is_cycle {
                    neighbor_rids.push(def.rels[(r_idx + k - 1) % k].rel_id);
                    neighbor_rids.push(def.rels[(r_idx + 1) % k].rel_id);
                } else if r_idx == 0 {
                    neighbor_rids.push(def.rels[1].rel_id);
                } else {
                    neighbor_rids.push(def.rels[k - 2].rel_id);
                }
                let rel = &def.rels[r_idx];
                let raw_str = self.relation_raw_strength(rel, Some(inter));
                let (with, without) = n.count_inside_beside(rel, pa, pb, &neighbor_rids);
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
            if def.is_cycle {
                def.open_loop_at(drop_idx);
            } else if drop_idx == 0 {
                def.pop_front_rel();
            } else {
                def.pop_back_rel();
            }
            any_changed = true;
        }
        any_changed.then_some(def)
    }

    /// Give `inter` the function its Leave plan left it with, and retire it where nothing is left.
    fn apply_leave(&mut self, inter: NeuronId, left: FuncDef) {
        let old_refs: Vec<NeuronId> = self
            .thalamus
            .neuron(inter)
            .map(|n| {
                n.def
                    .iter()
                    .flat_map(|d| d.referenced_neurons().into_iter().map(|(id, _)| id))
                    .collect()
            })
            .unwrap_or_default();
        let became_empty = {
            let n = self.thalamus.neuron_mut(inter).unwrap();
            n.def = (!left.is_empty()).then_some(left);
            n.def.is_none()
        };
        self.thalamus.sync_interneuron_indexes(inter, &old_refs);
        self.mark_def_mutated(inter);
        if became_empty {
            self.last_stats.retired += 1;
            self.queue_decommission(inter);
        }
    }

    /// **R54 — Symmetric `D13` Cut-Split** on open-thread interior relations of `inter`.
    fn try_cut_split_interneuron(&mut self, inter: NeuronId) {
        if !self.thalamus.registry.is_alive(inter) {
            return;
        }
        let def_snap = {
            let Some(d) = self.thalamus.def_of(inter) else {
                return;
            };
            if d.is_cycle || d.rels.len() < 3 {
                return;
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
                let a = r.top_a().neuron_id;
                let b = r.top_b().neuron_id;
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
            self.execute_cut_split(inter, cut_idx);
        }
    }

    /// Execute Cut-Split on `inter.def` at interior relation `cut_idx`:
    /// - Keeps the longer half on `inter` (tie-break: higher total raw strength, then left).
    /// - For the split-off half: if alive (`min_rel_raw_strength >= 3.0`), allocates `F2`, carries over
    ///   real `inner` records, and rewrites `[..., inter@p_i, ...] -> [..., F2@p_i, ...]` in higher
    ///   `used_by` defs & `H` rows (splitting any parent thread bridging both halves at the seam!).
    fn execute_cut_split(&mut self, inter: NeuronId, cut_idx: usize) {
        let old_def = self.thalamus.neuron(inter).unwrap().def.clone().unwrap();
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
            n.def = Some(FuncDef {
                rels: kept_rels,
                phases: kept_phases,
                is_cycle: false,
                is_closed_shape: false,
            });
        }
        self.thalamus.sync_interneuron_indexes(inter, &old_refs);
        self.mark_def_mutated(inter);

        // Check if the split-off half is alive (`raw_strength >= 3` for every relation in it)
        let split_alive = !split_rels.is_empty()
            && split_rels
                .iter()
                .all(|r| self.relation_raw_strength(r, None).max(self.relation_raw_strength(r, Some(inter))) >= 3.0 - 1e-6);
        if !split_alive || self.alive >= self.max_neurons {
            // Dead or no capacity: simply release (already removed from `inter`'s def & listeners!)
            return;
        }

        // Allocate F2 for the live split-off half!
        let mut axes = Axes::time();
        for r in &split_rels {
            for nid in [r.top_a().neuron_id, r.top_b().neuron_id] {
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
            n2.def = Some(FuncDef {
                rels: new_rels,
                phases: new_phases,
                is_cycle: false,
                is_closed_shape: false,
            });
        }

        // Carry over real `inner` records from `inter.history` into `f2.history`
        let carried_rows: Vec<Observation> = self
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
                        Observation {
                            seq: (idx + 1) as RowSeq,
                            act: r.act,
                            phase: tip_p,
                            covered_by: None,
                            edges: Vec::new(),
                            absorbed: Vec::new(),
                            inner,
                            rewards: Vec::new(),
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
            n.def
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
            if let Some(def) = &mut pn.def {
                for r in &mut def.rels {
                    for stack in [&mut r.end_a, &mut r.end_b] {
                        for frame in stack.iter_mut() {
                            if frame.neuron_id == old_n {
                                if let Some(&np) = phase_map.get(&frame.phase_id) {
                                    frame.neuron_id = new_n;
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
                        if def.rels[i].top_b().neuron_id != def.rels[next_i].top_a().neuron_id {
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
            if pn.def.as_ref().map_or(false, |d| d.is_empty()) {
                pn.def = None;
            }
            pn.def.is_none()
        };
        if changed {
            self.thalamus.sync_interneuron_indexes(parent, &old_refs);
            self.mark_def_mutated(parent);
            if became_empty {
                self.last_stats.retired += 1;
                self.queue_decommission(parent);
            }
        }
    }

    /// **R54 — Symmetric `D13` Inline-Merge**:
    /// Collapses redundant open-thread child `child` into its sole top-level parent `parent` when:
    /// 1. `child`'s `FuncDef` is an open thread (`!is_cycle`) and `child` has `>= 1` call in `H`,
    /// 2. 100% of `child`'s `H` calls have `covered_by == Some(parent)` (`0` standalone calls),
    /// 3. `parent` is `child`'s ONLY top-level parent (`depth == 0`) in `child.used_by`,
    /// 4. `parent`'s `FuncDef` references `child` as a single bead, and only touches `child`'s open ends
    ///    (`child.phases.front()` or `child.phases.back()`), preserving the unbranched thread invariant!
    fn try_inline_merge_child(&mut self, child: NeuronId) {
        if !self.thalamus.registry.is_alive(child) {
            return;
        }
        let (child_def, parent_id) = {
            let Some(cn) = self.thalamus.neuron(child) else {
                return;
            };
            let Some(cd) = cn.def.as_ref() else {
                return;
            };
            if cd.is_cycle || cd.is_empty() || cn.history.is_empty() {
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
            (cd.clone(), first_parent)
        };
        if !self.thalamus.registry.is_alive(parent_id) {
            return;
        }
        let parent_def = {
            let Some(pn) = self.thalamus.neuron(parent_id) else {
                return;
            };
            let Some(pd) = pn.def.as_ref() else {
                return;
            };
            if pd.is_empty() {
                return;
            }
            pd.clone()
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

        // The child's latest bead in time: where a parent that stood on the child bead stands after the splice.
        let mut tip_idx = 0usize;
        let (mut time_at, mut time_best) = (0i32, 0i32);
        for (i, r) in child_def.rels.iter().enumerate() {
            time_at += r.offset[0];
            if time_at >= time_best {
                time_best = time_at;
                tip_idx = i + 1;
            }
        }
        let tip_phase = child_to_parent_phase
            .get(&child_def.phases[tip_idx])
            .copied()
            .unwrap_or(parent_child_phase);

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
            pn.def = Some(FuncDef {
                rels: final_rels,
                phases: final_phases,
                is_cycle: parent_def.is_cycle,
                is_closed_shape: parent_def.is_closed_shape,
            });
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
            n.rewrite_inline_merge(child, parent_id, parent_child_phase, &child_to_parent_phase, tip_phase);
        });

        // Live Calls and active edge stacks take the same rename at once, so the parent keeps matching
        // and extending on the very next frame.
        self.thalamus.board.inline_child_calls(
            child,
            parent_id,
            parent_child_phase,
            &child_to_parent_phase,
            tip_phase,
        );
        self.mark_def_mutated(parent_id);
        for hp in higher_parents {
            let hp_old_refs: Vec<NeuronId> = self
                .thalamus
                .neuron(hp)
                .map(|n| {
                    n.def
                        .iter()
                        .flat_map(|d| d.referenced_neurons().into_iter().map(|(id, _)| id))
                        .collect()
                })
                .unwrap_or_default();
            let mut hp_changed = false;
            if let Some(hpn) = self.thalamus.neuron_mut(hp) {
                if let Some(d) = &mut hpn.def {
                    for r in &mut d.rels {
                        hp_changed |= rewrite_stack_inline(
                            &mut r.end_a,
                            child,
                            parent_id,
                            parent_child_phase,
                            &child_to_parent_phase,
                        );
                        hp_changed |= rewrite_stack_inline(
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
                self.mark_def_mutated(hp);
            }
        }

        // Sync `parent`'s indexes and decommission `child`
        self.thalamus.sync_interneuron_indexes(parent_id, &old_parent_refs);
        let child_old_refs: Vec<NeuronId> = child_def.referenced_neurons().into_iter().map(|(id, _)| id).collect();
        if let Some(cn) = self.thalamus.neuron_mut(child) {
            cn.def = None;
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
    /// Everything a Join of `inter` needs that can be read before the frame's earlier Joins are applied: its open
    /// thread, its candidates with the neurons whose functions the search for them read, its outside edges, and each
    /// candidate's score with nothing claimed, with the board targets the score looked at.
    /// `None` where `inter` has no Join to try.
    fn prepare_join(&self, inter: NeuronId) -> Option<JoinPrep> {
        if !self.thalamus.registry.is_alive(inter) {
            return None;
        }
        let n = self.thalamus.neuron(inter)?;
        let def = n.def.as_ref()?;
        if def.is_cycle || def.is_empty() || n.history.is_empty() {
            return None;
        }
        let def = def.clone();
        let mut reads = FxHashSet::default();
        let cands = self.collect_join_candidates(inter, &def, &n.history, &mut reads);
        let outside = index_outside_edges(inter, &def, &n.history);
        let nothing = FxHashSet::default();
        let scores = cands
            .iter()
            .map(|cand| {
                let mut looked = Vec::new();
                let scored = self.scan_join_candidate(inter, &def, &n.history, &outside, cand, &nothing, &mut looked);
                (scored, looked)
            })
            .collect();
        let held = cands.iter().map(|cand| self.any_listener_holds_exact(&cand.rel)).collect();
        Some(JoinPrep { def, cands, reads, outside, scores, held })
    }

    /// Join `inter` from its preparation, in the frame's order: a preparation that read a function an earlier Join
    /// changed is made again, and a score that looked at a target an earlier Join claimed is read again.
    /// Returns whether `inter` joined.
    fn try_join_interneuron(
        &mut self,
        inter: NeuronId,
        prep: Option<JoinPrep>,
        claimed_by_join: &mut FxHashSet<ActivationId>,
        joined: &FxHashSet<NeuronId>,
        touched: &FxHashSet<NeuronId>,
    ) -> bool {
        let Some(JoinPrep { def, mut cands, reads, outside, mut scores, mut held }) = prep else {
            return false;
        };
        let Some(history) = self.thalamus.neuron(inter).map(|n| &n.history) else {
            return false;
        };
        if reads.iter().any(|r| joined.contains(r)) {
            cands = self.collect_join_candidates(inter, &def, history, &mut FxHashSet::default());
            scores = Vec::new();
            held = Vec::new();
        }
        if cands.is_empty() {
            return false;
        }

        let claimed: &FxHashSet<ActivationId> = claimed_by_join;
        let mut best: Option<(JoinCand, f32, Vec<ActivationId>)> = None;
        let mut known = scores.into_iter();
        let mut known_held = held.into_iter();
        for cand in cands {
            let earlier = known.next();
            // A Join only adds a relation to the function joined, so whether a function holds the candidate's
            // relation changes only where the candidate's top neurons are ones a joined function refers to.
            let was_held = known_held.next().filter(|_| {
                !touched.contains(&cand.rel.top_a().neuron_id) && !touched.contains(&cand.rel.top_b().neuron_id)
            });

            // Skip if another existing function already holds this exact relation (no stealing!)
            let scored = if was_held.unwrap_or_else(|| self.any_listener_holds_exact(&cand.rel)) {
                None
            } else if let Some((scored, _)) = earlier.filter(|(_, looked)| !looked.iter().any(|a| claimed.contains(a))) {
                scored
            } else {
                self.scan_join_candidate(inter, &def, history, &outside, &cand, claimed, &mut Vec::new())
            };
            let Some((gain, targets)) = scored else {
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

        let Some((winner, _, winner_targets)) = best else {
            return false;
        };
        if !winner.is_absorbed {
            claimed_by_join.extend(winner_targets);
        }
        self.apply_join_winner(inter, &def, winner);
        true
    }

    /// Collect unique structural `Join` candidates (outside edges & absorbed closing edges)
    /// from `inter`'s uncovered history rows.
    fn collect_join_candidates(
        &self,
        inter: NeuronId,
        def: &FuncDef,
        history: &VecDeque<Observation>,
        reads: &mut FxHashSet<NeuronId>,
    ) -> Vec<JoinCand> {
        let p_front = *def.phases.front().unwrap();
        let p_back = *def.phases.back().unwrap();
        let front_neuron = def.bead_neuron(0);
        let back_neuron = def.bead_neuron(def.bead_count() - 1);
        let front_top_frame = def.rels.front().unwrap().top_a();
        let back_top_frame = def.rels.back().unwrap().top_b();
        let thread_offset_sum: Offset = def.rels.iter().fold(Offset::zero(), |acc, r| acc.plus(&r.offset));

        // Candidates in the order first found; every candidate's `rel_id` is 0, so whole-relation equality is
        // structural equality.
        // A candidate is first looked for among those found, by the hash of its end, whether it closes a cycle, and its
        // relation's parts; only a new one is made, and kept where the thread holds no relation like it.
        let mut raw_cands: Vec<JoinCand> = Vec::new();
        let mut found: FxHashMap<u64, Vec<usize>> = FxHashMap::default();
        let mut offer = |at_back: bool,
                         closes_cycle: bool,
                         is_absorbed: bool,
                         offset: Offset,
                         end_a: &[NeuronState],
                         end_b: &[NeuronState]| {
            let hash = FxBuildHasher.hash_one((at_back, closes_cycle, &offset, end_a, end_b));
            let same = |c: &JoinCand| {
                c.at_back == at_back
                    && c.closes_cycle == closes_cycle
                    && c.rel.offset == offset
                    && c.rel.end_a == end_a
                    && c.rel.end_b == end_b
            };
            if found.get(&hash).map_or(false, |at| at.iter().any(|&i| same(&raw_cands[i]))) {
                return;
            }
            let rel = FuncRelation { rel_id: 0, offset, end_a: end_a.to_vec(), end_b: end_b.to_vec() };
            if def.rels.iter().any(|r| r.matches_undirected_exact(&rel)) {
                return;
            }
            found.entry(hash).or_default().push(raw_cands.len());
            raw_cands.push(JoinCand { rel, at_back, closes_cycle, is_absorbed });
        };

        // Whether a neuron reaches `inter` down through function definitions, asked once per neuron.
        let mut reaches_inter: FxHashMap<NeuronId, bool> = FxHashMap::default();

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
                if ta.neuron_id != inter || snap.end_a.len() < 2 {
                    continue;
                }
                let Some(tb) = snap.end_b.last() else {
                    continue;
                };
                let stripped_a: &[NeuronState] = &snap.end_a[..snap.end_a.len() - 1];

                // Case 1a: Adjacent Call of the SAME interneuron (`C1@p_back — C2@p_front`):
                // Self-Strip `inter` off BOTH ends to propose closing an advancing cycle!
                if tb.neuron_id == inter {
                    if snap.offset.is_zero()
                        || snap.end_b.len() < 2
                        || snap.end_b[..snap.end_b.len() - 1].iter().any(|f| f.neuron_id == inter)
                    {
                        continue;
                    }
                    let stripped_b: &[NeuronState] = &snap.end_b[..snap.end_b.len() - 1];
                    if ta.phase_id == p_back
                        && tb.phase_id == p_front
                        && stripped_a.last().unwrap().neuron_id == back_neuron
                        && stripped_b.last().unwrap().neuron_id == front_neuron
                        && !thread_offset_sum.plus(&snap.offset).is_zero()
                    {
                        offer(true, true, false, snap.offset.clone(), stripped_a, stripped_b);
                    } else if ta.phase_id == p_front
                        && tb.phase_id == p_back
                        && stripped_a.last().unwrap().neuron_id == front_neuron
                        && stripped_b.last().unwrap().neuron_id == back_neuron
                        && !thread_offset_sum.plus(&snap.offset.negated()).is_zero()
                    {
                        offer(false, true, false, snap.offset.negated(), stripped_b, stripped_a);
                    }
                    continue;
                }

                // Never join an edge whose far end contains `inter` deeper or depends on `inter` (prevents cycles in defs)
                if snap.end_b.iter().any(|f| f.neuron_id == inter)
                    || *reaches_inter.entry(tb.neuron_id).or_insert_with(|| self.reaches_down_def(tb.neuron_id, inter, reads))
                {
                    continue;
                }
                let end_b_frames: &[NeuronState] = &snap.end_b;

                if ta.phase_id == p_back && stripped_a.last().unwrap().neuron_id == back_neuron {
                    // An outside edge can only close a genuine advancing cycle; closed shapes close via `row.absorbed`.
                    let closes = !snap.offset.is_zero()
                        && *stripped_a.last().unwrap() == back_top_frame
                        && *end_b_frames.last().unwrap() == front_top_frame
                        && !thread_offset_sum.plus(&snap.offset).is_zero();
                    offer(true, closes, false, snap.offset.clone(), stripped_a, end_b_frames);
                }
                if ta.phase_id == p_front && stripped_a.last().unwrap().neuron_id == front_neuron {
                    // Oriented along thread: `new_node -> front`, so negate offset and swap ends!
                    let offset = snap.offset.negated();
                    let closes = !offset.is_zero()
                        && *stripped_a.last().unwrap() == front_top_frame
                        && *end_b_frames.last().unwrap() == back_top_frame
                        && !thread_offset_sum.plus(&offset).is_zero();
                    offer(false, closes, false, offset, end_b_frames, stripped_a);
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
                    if ta.neuron_id != inter || tb.neuron_id != inter || snap.end_a.len() < 2 || snap.end_b.len() < 2 {
                        continue;
                    }
                    let sa: &[NeuronState] = &snap.end_a[..snap.end_a.len() - 1];
                    let sb: &[NeuronState] = &snap.end_b[..snap.end_b.len() - 1];
                    if ta.phase_id == p_back && tb.phase_id == p_front {
                        offer(true, true, true, snap.offset.clone(), sa, sb);
                    } else if tb.phase_id == p_back && ta.phase_id == p_front {
                        offer(true, true, true, snap.offset.negated(), sb, sa);
                    }
                }
            }
        }
        raw_cands
    }

    /// Score one `JoinCand` over eligible rows of `history` (`gain = with - without - 1.0 > 0`),
    /// respecting `claimed_by_join` for current-board targets.
    #[allow(clippy::too_many_arguments)]
    fn scan_join_candidate(
        &self,
        inter: NeuronId,
        def: &FuncDef,
        history: &VecDeque<Observation>,
        outside: &OutsideEdges,
        cand: &JoinCand,
        claimed_by_join: &FxHashSet<ActivationId>,
        looked: &mut Vec<ActivationId>,
    ) -> Option<(f32, Vec<ActivationId>)> {
        let p_front = *def.phases.front().unwrap();
        let p_back = *def.phases.back().unwrap();
        let front_rid = def.rels.front().unwrap().rel_id;
        let back_rid = def.rels.back().unwrap().rel_id;
        let req_rid = if cand.at_back { back_rid } else { front_rid };

        let mut with = 0.0f32;
        let mut without = 0.0f32;
        let mut seen_eids: FxHashSet<EdgeId> = FxHashSet::default();
        let mut cand_board_targets: Vec<ActivationId> = Vec::new();
        let mut any_current_board_hit = false;

        // The outside edges that can match this candidate, by observation, in the order they stand there.
        let key = (cand.at_back, cand.rel.offset.clone(), cand.rel.top_a(), cand.rel.top_b());
        let matchable: &[(usize, usize)] = outside.get(&key).map_or(&[], |v| v.as_slice());
        let mut next = 0usize;

        for (at, row) in history.iter().enumerate() {
            let first = next;
            while next < matchable.len() && matchable[next].0 == at {
                next += 1;
            }
            let in_row = &matchable[first..next];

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
                    in_row.iter().map(|&(_, s)| &row.edges[s]),
                    cand,
                    &seen_eids,
                    claimed_by_join,
                    &mut any_current_board_hit,
                    looked,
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
        row: &Observation,
        cand: &JoinCand,
        seen_eids: &FxHashSet<EdgeId>,
    ) -> Option<(f32, EdgeId, Option<ActivationId>)> {
        let mut best_hit: Option<(f32, EdgeId, Option<ActivationId>)> = None;
        for snap in &row.absorbed {
            if seen_eids.contains(&snap.edge_id) {
                continue;
            }
            let (Some(ta), Some(tb)) = (snap.end_a.last(), snap.end_b.last()) else {
                continue;
            };
            if ta.neuron_id != inter || tb.neuron_id != inter || snap.end_a.len() < 2 || snap.end_b.len() < 2 {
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
    fn best_outside_join_hit<'a>(
        &self,
        inter: NeuronId,
        p_front: PhaseId,
        p_back: PhaseId,
        row: &Observation,
        snaps: impl Iterator<Item = &'a EdgeSnapshot>,
        cand: &JoinCand,
        seen_eids: &FxHashSet<EdgeId>,
        claimed_by_join: &FxHashSet<ActivationId>,
        any_current_board_hit: &mut bool,
        looked: &mut Vec<ActivationId>,
    ) -> Option<(f32, EdgeId, Option<ActivationId>)> {
        let (attach_p, other_p) = if cand.at_back { (p_back, p_front) } else { (p_front, p_back) };
        let mut best_hit: Option<(f32, EdgeId, Option<ActivationId>)> = None;
        for snap in snaps {
            if seen_eids.contains(&snap.edge_id) {
                continue;
            }
            let Some(ta) = snap.end_a.last() else {
                continue;
            };
            if ta.neuron_id != inter || ta.phase_id != attach_p || snap.end_a.len() < 2 {
                continue;
            }
            let sa = &snap.end_a[..snap.end_a.len() - 1];
            let tb = snap.end_b.last();
            let b_is_self = tb.map_or(false, |f| f.neuron_id == inter && snap.end_b.len() >= 2);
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
                let mut board_target: Option<ActivationId> = None;
                if let Some(board_edge) = self.thalamus.board.edge(snap.edge_id) {
                    let other_act = if board_edge.top_a().activation_id == row.act {
                        Some(board_edge.top_b().activation_id)
                    } else if board_edge.top_b().activation_id == row.act {
                        Some(board_edge.top_a().activation_id)
                    } else {
                        None
                    };
                    if let Some(oa) = other_act {
                        *any_current_board_hit = true;
                        looked.push(oa);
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

    /// Install a winning `JoinCand` onto `inter.def` and sync `listeners`/`used_by`.
    fn apply_join_winner(&mut self, inter: NeuronId, old_def: &FuncDef, winner: JoinCand) {
        let old_refs: Vec<NeuronId> = old_def.referenced_neurons().into_iter().map(|(id, _)| id).collect();
        {
            let n = self.thalamus.neuron_mut(inter).unwrap();
            let new_rid = n.alloc_rel_id();
            let mut rel = winner.rel;
            rel.rel_id = new_rid;
            if winner.closes_cycle {
                let def = n.def.as_mut().unwrap();
                def.rels.push_back(rel);
                def.is_cycle = true;
                def.is_closed_shape = winner.is_absorbed;
            } else if winner.at_back {
                let new_p = n.alloc_phase_id();
                let def = n.def.as_mut().unwrap();
                def.rels.push_back(rel);
                def.phases.push_back(new_p);
            } else {
                let new_p = n.alloc_phase_id();
                let def = n.def.as_mut().unwrap();
                def.rels.push_front(rel);
                def.phases.push_front(new_p);
            }
        }
        self.thalamus.sync_interneuron_indexes(inter, &old_refs);
        self.mark_def_mutated(inter);
    }

    /// Remember that `inter`'s function changed in this frame's Pass 2a,
    /// so the next frame's Pass 1 tests it again on the edges standing at its live Calls (R50).
    pub(crate) fn mark_def_mutated(&mut self, inter: NeuronId) {
        if !self.mutated_defs.contains(&inter) {
            self.mutated_defs.push(inter);
        }
    }

    /// D36 uniqueness check using `listeners` (zero `exact_rels` map!).
    pub(crate) fn any_listener_holds_exact(&self, cand: &FuncRelation) -> bool {
        let a = cand.top_a().neuron_id;
        let b = cand.top_b().neuron_id;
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
}

/// The outside edges of an interneuron's observations that a Join candidate can match, keyed by what a match must
/// agree on: the end attached to (back or front), the offset oriented along the thread, and the two top states.
/// Each entry lists `(observation index, edge index)` in history order, then edge order.
type OutsideEdges = FxHashMap<(bool, Offset, NeuronState, NeuronState), Vec<(usize, usize)>>;

/// Index the outside edges of the uncovered observations in `history` as `best_outside_join_hit` reads them: an edge
/// whose near end is `inter`
/// over at least one more state, with `inter` stripped off the near end, and off the far end where `inter` stands
/// there over at least one more state.
fn index_outside_edges(inter: NeuronId, def: &FuncDef, history: &VecDeque<Observation>) -> OutsideEdges {
    let p_front = *def.phases.front().unwrap();
    let p_back = *def.phases.back().unwrap();
    let mut index = OutsideEdges::default();
    for (at, row) in history.iter().enumerate() {
        // A covered Call credits no candidate, so its edges are never read.
        if row.covered_by.is_some() {
            continue;
        }
        for (s, snap) in row.edges.iter().enumerate() {
            let Some(ta) = snap.end_a.last() else {
                continue;
            };
            if ta.neuron_id != inter || snap.end_a.len() < 2 {
                continue;
            }
            let near = snap.end_a[snap.end_a.len() - 2];
            let b_is_self = snap.end_b.last().map_or(false, |f| f.neuron_id == inter && snap.end_b.len() >= 2);
            let far = if b_is_self { snap.end_b.get(snap.end_b.len().wrapping_sub(2)) } else { snap.end_b.last() };
            let Some(&far) = far else {
                continue;
            };
            if ta.phase_id == p_back {
                index.entry((true, snap.offset.clone(), near, far)).or_default().push((at, s));
            }
            if ta.phase_id == p_front {
                index.entry((false, snap.offset.negated(), far, near)).or_default().push((at, s));
            }
        }
    }
    index
}

/// A Join prepared before the frame's earlier Joins are applied (see `Brain::prepare_join`).
struct JoinPrep {
    def: FuncDef,
    cands: Vec<JoinCand>,
    /// The neurons whose functions the candidate search read.
    reads: FxHashSet<NeuronId>,
    outside: OutsideEdges,
    /// Each candidate's score with nothing claimed, and the board targets the score looked at.
    scores: Vec<(Option<(f32, Vec<ActivationId>)>, Vec<ActivationId>)>,
    /// Whether an existing function held each candidate's relation before the frame's Joins.
    held: Vec<bool>,
}
