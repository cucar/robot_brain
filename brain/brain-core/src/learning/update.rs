/// Learning `Update`: `Leave`, `Cut-Split`, `Inline-Merge` and `Join` on what recognition left.

use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};

use super::types::{JoinCandidate, JoinCollectionContext, JoinEligibility};
use crate::brain::Brain;
use crate::core::{EdgeSnapshot, Offset};
use crate::dictionary::{match_oriented, FuncDef, Relation};
use crate::recognition::{elect_fits, find_and_fit};
use crate::storage::{rewrite_stack_inline, Neuron, Observation};
use crate::types::*;

impl Brain {

    /// Walk upward through `Neuron.used_by` from `interneuron_id` to collect all ancestor
    /// interneuron IDs whose definitions directly or transitively reference `interneuron_id`.
    ///
    /// Used by `Join` to prevent circular function definitions via the existing `used_by` index.
    fn collect_ancestor_neurons(&self, interneuron_id: NeuronId) -> FxHashSet<NeuronId> {

        // Fast path: when no living function references `interneuron_id`, it has no ancestors.
        let mut ancestors = FxHashSet::default();
        let Some(start_neuron) = self.thalamus.neuron(interneuron_id) else {
            return ancestors;
        };
        if start_neuron.used_by.is_empty() {
            return ancestors;
        }

        // Traverse upward through `used_by` back-references to collect every ancestor neuron ID.
        let mut stack: Vec<NeuronId> = vec![interneuron_id];
        while let Some(current_id) = stack.pop() {
            let Some(neuron) = self.thalamus.neuron(current_id) else {
                continue;
            };
            Self::push_unseen_parents(&neuron.used_by, &mut ancestors, &mut stack);
        }
        ancestors
    }

    /// Record any unseen `used_by` parent IDs into `ancestors` and queue them onto `stack`.
    fn push_unseen_parents(
        used_by: &[(NeuronId, u32)],
        ancestors: &mut FxHashSet<NeuronId>,
        stack: &mut Vec<NeuronId>,
    ) {

        // Insert each newly discovered parent once so shared DAG branches are visited at most once.
        for &(parent_id, _) in used_by {
            if ancestors.insert(parent_id) {
                stack.push(parent_id);
            }
        }
    }

    // ────────────────────────── Learning: Update ─────────────────────────────

    pub(super) fn update_functions(
        &mut self,
        frame_activated_neuron_ids: &FxHashSet<NeuronId>,
        recognized_interneuron_ids: &FxHashSet<NeuronId>,
    ) {
        // Candidate set for Leave & Cut-Split: recognition's activated interneurons UNION `used_by` of all
        // neurons that activated this frame (catches non-firing zombie functions!).
        let mut check_set: FxHashSet<NeuronId> = recognized_interneuron_ids.clone();
        for &neuron_id in frame_activated_neuron_ids {
            if let Some(n) = self.thalamus.neuron(neuron_id) {
                for &(parent, _) in &n.used_by {
                    check_set.insert(parent);
                }
            }
        }
        let mut candidates: Vec<NeuronId> = check_set.into_iter().collect();
        candidates.sort_unstable();

        // 1. Thread Leave
        for &interneuron_id in &candidates {
            self.try_leave_interneuron(interneuron_id);
        }

        // 2. Symmetric Cut-Split
        for &interneuron_id in &candidates {
            self.try_cut_split_interneuron(interneuron_id);
        }

        // 3. Symmetric Inline-Merge
        for &interneuron_id in &candidates {
            self.try_inline_merge_child(interneuron_id);
        }

        // 4. Thread Join (only recognition-activated interneurons with open threads; covers immediately)
        let mut join_cands: Vec<NeuronId> = recognized_interneuron_ids.iter().copied().collect();
        join_cands.sort_unstable();
        for interneuron_id in join_cands {
            self.try_join_interneuron(interneuron_id);
        }
    }

    /// Collect the 1 or 2 relation IDs adjacent to `relation_index` in `definition` without heap allocation.
    fn adjacent_relation_ids(definition: &FuncDef, relation_index: usize, k: usize) -> ([RelationId; 2], usize) {

        // Cycles have two adjacent relations; open-thread ends each have one interior neighbor.
        if definition.is_cycle {
            let prev_id = definition.relations[(relation_index + k - 1) % k].relation_id;
            let next_id = definition.relations[(relation_index + 1) % k].relation_id;
            return ([prev_id, next_id], 2);
        }
        let neighbor_index = if relation_index == 0 { 1 } else { k - 2 };
        ([definition.relations[neighbor_index].relation_id, 0], 1)
    }

    /// Evaluate whether `definition.relations[relation_index]` qualifies to leave (`worth <= 0` or `support < 2`),
    /// returning `Some((worth, support))` when it should be considered for removal.
    fn evaluate_leave_relation(
        &self,
        interneuron_id: NeuronId,
        neuron: &Neuron,
        definition: &FuncDef,
        relation_index: usize,
    ) -> Option<(f32, f32)> {

        // Gather the relation, its endpoint phases, and its adjacent relation IDs without heap allocations.
        let k = definition.relations.len();
        let relation = &definition.relations[relation_index];
        let (phase_a, phase_b) = definition.relation_phases(relation_index);
        let (neighbor_buffer, neighbor_len) = Self::adjacent_relation_ids(definition, relation_index, k);

        // Compute `inside + beside` worth over recorded calls (interneurons with zero calls never fail worth).
        let (with, without) = if neuron.history.is_empty() {
            (0.0, 0.0)
        } else {
            neuron.count_inside_beside(relation, phase_a, phase_b, &neighbor_buffer[..neighbor_len])
        };
        let worth = with - without - 1.0;
        let fails_worth = !neuron.history.is_empty() && (with + without > 0.0) && worth <= FLOAT_EPS;

        // Keep the relation if it passed worth and still holds at least `2.0` historical support.
        if !fails_worth && self.thalamus.has_relation_support(relation, Some(interneuron_id), 2.0) {
            return None;
        }

        // Exact support breaks ties among multiple relations that qualify to leave.
        let support = self.thalamus.relation_support(relation, Some(interneuron_id));
        Some((worth, support))
    }

    /// Find the single worst relation index eligible to leave a multi-relation (`k >= 2`) `definition`,
    /// ranked by lowest worth, then lowest support, then earliest relation index.
    fn find_worst_leaving_relation(
        &self,
        interneuron_id: NeuronId,
        neuron: &Neuron,
        definition: &FuncDef,
    ) -> Option<usize> {

        // Inspect all `k` relations on a cycle or only `[0, k - 1]` on an open thread without allocating.
        let k = definition.relations.len();
        let step_count = if definition.is_cycle { k } else { 2 };
        let mut worst: Option<(usize, f32, f32)> = None;
        for step in 0..step_count {
            let relation_index = if definition.is_cycle {
                step
            } else if step == 0 {
                0
            } else {
                k - 1
            };
            let Some((worth, support)) = self.evaluate_leave_relation(interneuron_id, neuron, definition, relation_index) else {
                continue;
            };
            let is_worse = match worst {
                None => true,
                Some((best_index, best_worth, best_support)) => {
                    worth < best_worth - FLOAT_EPS
                        || ((worth - best_worth).abs() <= FLOAT_EPS
                            && (support < best_support - FLOAT_EPS
                                || ((support - best_support).abs() <= FLOAT_EPS && relation_index < best_index)))
                }
            };
            if is_worse {
                worst = Some((relation_index, worth, support));
            }
        }
        worst.map(|(drop_index, _, _)| drop_index)
    }

    /// Remove `drop_index` from `definition` using loop-opening or front/back popping.
    fn remove_leaving_relation(definition: &mut FuncDef, drop_index: usize) {

        // Cycles open into linear threads at `drop_index`; open threads pop the matching end.
        if definition.is_cycle {
            definition.open_loop_at(drop_index);
        } else if drop_index == 0 {
            definition.pop_front_relation();
        } else {
            definition.pop_back_relation();
        }
    }

    /// Repeatedly drop failing relations from a cloned `working_def` until it stabilizes or empties.
    fn finish_leave_plan(
        &self,
        interneuron_id: NeuronId,
        neuron: &Neuron,
        mut working_def: FuncDef,
        first_drop_index: usize,
    ) -> Option<FuncDef> {

        // Apply the first drop, then keep pruning while any remaining relation fails Leave.
        Self::remove_leaving_relation(&mut working_def, first_drop_index);
        loop {
            if working_def.is_empty() {
                return None;
            }
            if working_def.relations.len() == 1 {
                let keeps_sole = self
                    .thalamus
                    .has_relation_support(&working_def.relations[0], Some(interneuron_id), 3.0);
                return keeps_sole.then_some(working_def);
            }
            let Some(drop_index) = self.find_worst_leaving_relation(interneuron_id, neuron, &working_def) else {
                return Some(working_def);
            };
            Self::remove_leaving_relation(&mut working_def, drop_index);
        }
    }

    /// Plan **Prune (`Leave`)** for `interneuron_id` read-only (zero clones when unchanged):
    /// - Returns `None` if `interneuron_id`'s definition is unchanged.
    /// - Returns `Some(Some(new_def))` if one or more relations left with a surviving definition.
    /// - Returns `Some(None)` if its definition emptied and should be queued for decommissioning.
    fn plan_leave_interneuron(&self, interneuron_id: NeuronId) -> Option<Option<FuncDef>> {

        // Require a living interneuron holding a non-empty definition.
        if !self.thalamus.registry.is_alive(interneuron_id) {
            return None;
        }
        let neuron = self.thalamus.neuron(interneuron_id)?;
        let definition = neuron.def.as_ref()?;
        if definition.is_empty() {
            return None;
        }

        // Sole relation (`k == 1`): leaves when historical support falls below `3.0`.
        if definition.relations.len() == 1 {
            let keeps_sole = self
                .thalamus
                .has_relation_support(&definition.relations[0], Some(interneuron_id), 3.0);
            return (!keeps_sole).then_some(None);
        }

        // Multi-relation (`k >= 2`): check borrowed `definition` first and clone only if a relation drops.
        let drop_index = self.find_worst_leaving_relation(interneuron_id, neuron, definition)?;
        Some(self.finish_leave_plan(interneuron_id, neuron, definition.clone(), drop_index))
    }

    /// **Prune (`Leave`)** on interneuron `interneuron_id`:
    /// - Open thread (`K >= 2`): either end (`front` / `back`) leaves if `inside + beside` worth `<= 0`
    ///   OR support `< 2`.
    /// - Loop (`K >= 2`): ANY relation leaves (lowest worth first), rotating cleanly without renumbering.
    /// - Sole relation (`K == 1`): leaves if support `< 3` -> empties `FuncDef` -> queues decommissioning.
    fn try_leave_interneuron(&mut self, interneuron_id: NeuronId) {

        // Check read-only first so unchanged interneurons avoid cloning `old_refs` or `def`.
        let Some(new_def) = self.plan_leave_interneuron(interneuron_id) else {
            return;
        };

        // Snapshot old referenced neurons before replacing `def` so `listeners` and `used_by` stay in sync.
        let old_refs = self.thalamus.definition_references(interneuron_id);
        let became_empty = new_def.is_none();
        if let Some(neuron) = self.thalamus.neuron_mut(interneuron_id) {
            neuron.def = new_def;
        }
        self.thalamus.sync_interneuron_indexes(interneuron_id, &old_refs);
        if became_empty {
            self.last_stats.retired += 1;
            self.queue_decommission(interneuron_id);
        }
    }

    /// **Symmetric Cut-Split** on open-thread interior relations of `interneuron_id`.
    fn try_cut_split_interneuron(&mut self, interneuron_id: NeuronId) {
        if !self.thalamus.registry.is_alive(interneuron_id) {
            return;
        }
        let def_snap = {
            let Some(d) = self.thalamus.def_of(interneuron_id) else {
                return;
            };
            if d.is_cycle || d.relations.len() < 3 {
                return;
            }
            d.clone()
        };
        let k = def_snap.relations.len();
        // Find the worst failing interior relation `r_idx` in `1..(k - 1)`
        let mut best_cut: Option<(usize, f32)> = None; // (r_idx, failure_cost)
        for r_idx in 1..(k - 1) {
            let r_mid = &def_snap.relations[r_idx];
            let is_dead = !self.thalamus.has_relation_support(r_mid, Some(interneuron_id), 2.0);

            // Compression failure cost = bare uncovered edges of left & right + misses paid by `interneuron_id` when `r_mid` missed
            let mut bare_edges = 0.0f32;
            for i in 0..k {
                if i == r_idx {
                    continue;
                }
                bare_edges += self.thalamus.uncovered_relation_support(&def_snap.relations[i]);
            }
            let mut misses_paid = 0.0f32;
            if let Some(n) = self.thalamus.neuron(interneuron_id) {
                for row in &n.history {
                    let mid_missed = row
                        .inner
                        .iter()
                        .any(|&(relation_id, s)| relation_id == r_mid.relation_id && s == 0.0);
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
            self.execute_cut_split(interneuron_id, cut_idx);
        }
    }

    /// Execute Cut-Split on `interneuron_id.def` at interior relation `cut_idx`:
    /// - Keeps the longer half on `interneuron_id` (tie-break: higher total raw strength, then left).
    /// - For the split-off half: if alive (`min_relation_raw_strength >= 3.0`), allocates `F2`, carries over
    ///   real `inner` records, and rewrites `[..., interneuron_id@p_i, ...] -> [..., F2@p_i, ...]` in higher
    ///   `used_by` defs & `H` rows (splitting any parent thread bridging both halves at the seam!).
    fn execute_cut_split(&mut self, interneuron_id: NeuronId, cut_idx: usize) {
        let old_def = self.thalamus.neuron(interneuron_id).unwrap().def.clone().unwrap();
        let old_refs: Vec<NeuronId> = old_def.referenced_neurons().into_iter().map(|(id, _)| id).collect();

        // Split the surviving relations and phases around the removed interior cut index.
        let left_relations: VecDeque<Relation> = old_def.relations.iter().take(cut_idx).cloned().collect();
        let left_phases: VecDeque<PhaseId> = old_def.phases.iter().take(cut_idx + 1).copied().collect();
        let right_relations: VecDeque<Relation> = old_def.relations.iter().skip(cut_idx + 1).cloned().collect();
        let right_phases: VecDeque<PhaseId> = old_def.phases.iter().skip(cut_idx + 1).copied().collect();

        let left_support: f32 = left_relations
            .iter()
            .map(|r| self.thalamus.relation_support(r, Some(interneuron_id)))
            .sum();
        let right_support: f32 = right_relations
            .iter()
            .map(|r| self.thalamus.relation_support(r, Some(interneuron_id)))
            .sum();

        let keep_left = left_relations.len() > right_relations.len()
            || (left_relations.len() == right_relations.len() && left_support >= right_support - FLOAT_EPS);

        let (kept_relations, kept_phases, split_relations, split_phases) = if keep_left {
            (left_relations, left_phases, right_relations, right_phases)
        } else {
            (right_relations, right_phases, left_relations, left_phases)
        };

        // Update `interneuron_id` to keep the longer/stronger half
        {
            let n = self.thalamus.neuron_mut(interneuron_id).unwrap();
            n.def = Some(FuncDef {
                relations: kept_relations,
                phases: kept_phases,
                is_cycle: false,
                is_closed_shape: false,
            });
        }
        self.thalamus.sync_interneuron_indexes(interneuron_id, &old_refs);

        // Check if the split-off half is alive (`relation_support >= 3` for every relation in it).
        // `Some(interneuron_id)` already includes `covered_by == None` plus observations covered by `interneuron_id`.
        let split_alive = !split_relations.is_empty()
            && split_relations
                .iter()
                .all(|relation| self.thalamus.has_relation_support(relation, Some(interneuron_id), 3.0));
        if !split_alive || self.alive >= self.max_neurons {
            // Dead or no capacity: simply release (already removed from `interneuron_id`'s def & listeners!)
            return;
        }

        // Allocate F2 for the live split-off half!
        let f2 = self.allocate_interneuron_slot();

        // Map old phase_ids & relation_ids -> F2's fresh monotonic IDs
        let mut phase_map: FxHashMap<PhaseId, PhaseId> = FxHashMap::default();
        let mut relation_map: FxHashMap<RelationId, RelationId> = FxHashMap::default();
        let mut new_phases = VecDeque::with_capacity(split_phases.len());
        let mut new_relations = VecDeque::with_capacity(split_relations.len());
        {
            let n2 = self.thalamus.neuron_mut(f2).unwrap();
            for old_p in &split_phases {
                let np = n2.alloc_phase_id();
                phase_map.insert(*old_p, np);
                new_phases.push_back(np);
            }
            for old_r in &split_relations {
                let nr_id = n2.alloc_relation_id();
                relation_map.insert(old_r.relation_id, nr_id);
                let mut nr = old_r.clone();
                nr.relation_id = nr_id;
                new_relations.push_back(nr);
            }
            n2.def = Some(FuncDef {
                relations: new_relations,
                phases: new_phases,
                is_cycle: false,
                is_closed_shape: false,
            });
        }

        // Carry over real `inner` records from `interneuron_id.history` into `f2.history`
        let carried_rows: Vec<Observation> = self
            .thalamus
            .neuron(interneuron_id)
            .map(|n1| {
                n1.history
                    .iter()
                    .enumerate()
                    .map(|(idx, r)| {
                        let inner: Vec<(RelationId, f32)> = r
                            .inner
                            .iter()
                            .filter_map(|&(old_relation_id, score)| relation_map.get(&old_relation_id).map(|&nr| (nr, score)))
                            .collect();
                        let tip_p = *phase_map.values().next().unwrap_or(&0);
                        Observation {
                            id: (idx + 1) as ObservationId,
                            activation_id: r.activation_id,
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
            n2.next_observation_id = (carried_rows.len() + 1) as ObservationId;
            n2.history = carried_rows.into_iter().collect();
            n2.rebuild_indexes();
        }
        self.thalamus.register_interneuron_indexes(f2);
        self.last_stats.added += 1;

        // Mirror stack-rewrite helper across higher `used_by` definitions & `H` history rows!
        let parents: Vec<NeuronId> = self
            .thalamus
            .neuron(interneuron_id)
            .map(|n| n.used_by.iter().map(|&(p, _)| p).collect())
            .unwrap_or_default();
        self.thalamus.dispatch_living(|n| {
            n.rewrite_cut_split(interneuron_id, f2, &phase_map);
        });
        for parent in parents {
            self.rewrite_parent_defs_for_cut_split(parent, interneuron_id, f2, &phase_map);
        }
    }

    /// Rewrite higher parent `FuncDef`s after Cut-Split (`[…, interneuron_id@p_i, …] -> […, f2@new_p, …]`).
    /// Bridge-seam safety check: if a parent thread bridges across BOTH `interneuron_id` and `f2` (consecutive
    /// relations now having `relations[i].top_b().neuron != relations[i+1].top_a().neuron`), cut the parent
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
                for r in &mut def.relations {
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
                // Check continuous-thread invariant: `relations[i].top_b().neuron == relations[i+1].top_a().neuron`
                if changed && !def.relations.is_empty() {
                    let k = def.relations.len();
                    let mut broken_seam: Option<usize> = None;
                    for i in 0..k {
                        let next_i = if def.is_cycle { (i + 1) % k } else { i + 1 };
                        if next_i >= k {
                            break;
                        }
                        if def.relations[i].top_b().neuron_id != def.relations[next_i].top_a().neuron_id {
                            broken_seam = Some(i);
                            break;
                        }
                    }
                    if let Some(seam) = broken_seam {
                        if def.is_cycle {
                            // Opening at `seam` still leaves `seam` disconnected; keep longest connected run
                            let rot = (seam + 1) % k;
                            def.relations.rotate_left(rot);
                            def.phases.rotate_left(rot);
                            def.is_cycle = false;
                            def.is_closed_shape = false;
                            // Add a closing phase bead if needed
                            if def.phases.len() == def.relations.len() {
                                let extra_p = *next_pid;
                                *next_pid += 1;
                                def.phases.push_back(extra_p);
                            }
                        } else {
                            // Split open thread at seam `0..=seam` vs `(seam+1)..k` and keep longer segment
                            let left_len = seam + 1;
                            let right_len = k - left_len;
                            if left_len >= right_len {
                                def.relations.truncate(left_len);
                                def.phases.truncate(left_len + 1);
                            } else {
                                for _ in 0..left_len {
                                    def.relations.pop_front();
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
            if became_empty {
                self.last_stats.retired += 1;
                self.queue_decommission(parent);
            }
        }
    }

    /// **Symmetric Inline-Merge**:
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
        let pk = parent_def.relations.len();
        let in_relation_idx = if bead_idx > 0 {
            Some(bead_idx - 1)
        } else if parent_def.is_cycle {
            Some(pk - 1)
        } else {
            None
        };
        let out_relation_idx = if bead_idx < pk { Some(bead_idx) } else { None };

        let in_touch = in_relation_idx.map(|i| parent_def.relations[i].top_b().phase_id);
        let out_touch = out_relation_idx.map(|i| parent_def.relations[i].top_a().phase_id);

        // Must touch ONLY `child`'s open ends (`c_front_p` or `c_back_p`) and not enter+exit the same end if both present
        for t in [in_touch, out_touch].into_iter().flatten() {
            if t != c_front_p && t != c_back_p {
                return;
            }
        }
        // Determine whether `child.relations` splices forward (`front -> back`) or reversed (`back -> front`)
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
        let (spliced_relations_orig, spliced_phases_orig): (Vec<Relation>, Vec<PhaseId>) = if !reverse_child {
            (child_def.relations.iter().cloned().collect(), child_def.phases.iter().copied().collect())
        } else {
            (
                child_def.relations.iter().rev().map(Relation::reversed).collect(),
                child_def.phases.iter().rev().copied().collect(),
            )
        };

        // Allocate fresh monotonic PhaseIds & RelationIds on `parent` for `child`'s beads & relations
        let old_parent_refs: Vec<NeuronId> = parent_def.referenced_neurons().into_iter().map(|(id, _)| id).collect();
        let mut child_to_parent_phase: FxHashMap<PhaseId, PhaseId> = FxHashMap::default();
        let mut child_to_parent_relation: FxHashMap<RelationId, RelationId> = FxHashMap::default();
        let mut new_spliced_phases = Vec::with_capacity(spliced_phases_orig.len());
        let mut new_spliced_relations = Vec::with_capacity(spliced_relations_orig.len());
        {
            let pn = self.thalamus.neuron_mut(parent_id).unwrap();
            for old_p in &spliced_phases_orig {
                let np = pn.alloc_phase_id();
                child_to_parent_phase.insert(*old_p, np);
                new_spliced_phases.push(np);
            }
            for r in &spliced_relations_orig {
                let nr_id = pn.alloc_relation_id();
                child_to_parent_relation.insert(r.relation_id, nr_id);
                let mut nr = r.clone();
                nr.relation_id = nr_id;
                new_spliced_relations.push(nr);
            }
        }

        // Splice into `parent_def`: strip `child` off the top of `in_relation.end_b` and `out_relation.end_a`!
        let mut next_relations: Vec<Relation> = parent_def.relations.iter().cloned().collect();
        if let Some(ii) = in_relation_idx {
            if next_relations[ii].end_b.len() < 2 {
                return;
            }
            next_relations[ii].end_b.pop(); // strips `child` off top -> exposes child's entry bead!
        }
        if let Some(oi) = out_relation_idx {
            if next_relations[oi].end_a.len() < 2 {
                return;
            }
            next_relations[oi].end_a.pop(); // strips `child` off top -> exposes child's exit bead!
        }

        // Insert `new_spliced_relations` at `bead_idx` (between `in_relation` and `out_relation`) and replace `phases[bead_idx]`
        let mut final_relations = VecDeque::with_capacity(next_relations.len() + new_spliced_relations.len());
        for (i, r) in next_relations.into_iter().enumerate() {
            if i == bead_idx {
                final_relations.extend(new_spliced_relations.iter().cloned());
            }
            final_relations.push_back(r);
        }
        if bead_idx == pk {
            final_relations.extend(new_spliced_relations.iter().cloned());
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
        for (i, r) in child_def.relations.iter().enumerate() {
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
        let child_inners: Vec<Vec<(RelationId, f32)>> = self
            .thalamus
            .neuron(child)
            .unwrap()
            .history
            .iter()
            .map(|r| {
                r.inner
                    .iter()
                    .filter_map(|&(relation_id, s)| child_to_parent_relation.get(&relation_id).map(|&nr| (nr, s)))
                    .collect()
            })
            .collect();
        {
            let pn = self.thalamus.neuron_mut(parent_id).unwrap();
            pn.def = Some(FuncDef {
                relations: final_relations,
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
        self.board.inline_child_calls(
            child,
            parent_id,
            parent_child_phase,
            &child_to_parent_phase,
            tip_phase,
        );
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
                    for r in &mut d.relations {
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
            }
        }

        // Sync `parent`'s indexes, decommission `child`, and cover any standing edges at `parent`'s live Calls.
        self.thalamus.sync_interneuron_indexes(parent_id, &old_parent_refs);
        let child_old_refs: Vec<NeuronId> = child_def.referenced_neurons().into_iter().map(|(id, _)| id).collect();
        if let Some(cn) = self.thalamus.neuron_mut(child) {
            cn.def = None;
        }
        self.thalamus.sync_interneuron_indexes(child, &child_old_refs);
        self.last_stats.retired += 1;
        self.queue_decommission(child);

        // Immediately recognize `parent_id` on the board so any renamed child Calls can extend onto standing edges now.
        self.recognize_interneuron(parent_id);
    }

    /// **Thread `Join`** on open threads of recognition's activated interneuron `interneuron_id`.
    /// - Inspects `C.edges` touching `phases.front()` or `phases.back()` (Self-Stripping `C`) AND
    ///   `C.absorbed` connecting `phases.back() <-> phases.front()` passing BOTH Cycle-Closing Guards
    ///   (`offset != 0` AND `K >= 3`).
    /// Record one observation's eligibility for an endpoint relation, incrementing `total` and
    /// tracking `observation_id` in `uncovered` when the observation is not covered by a parent.
    fn record_eligible_observation(
        is_eligible: bool,
        is_uncovered: bool,
        observation_id: ObservationId,
        total: &mut usize,
        uncovered: &mut FxHashSet<ObservationId>,
    ) {

        // Ignore observations that predate this endpoint relation.
        if !is_eligible {
            return;
        }

        // Count this eligible observation and record it if it is uncovered.
        *total += 1;
        if is_uncovered {
            uncovered.insert(observation_id);
        }
    }

    /// Whether `uncovered_count` out of `total_count` eligible observations can mathematically
    /// achieve strictly positive Join gain (`with - without - 1.0 > FLOAT_EPS`).
    #[inline]
    fn can_join_gain_be_positive(uncovered_count: usize, total_count: usize) -> bool {
        (2 * uncovered_count) as f32 - (total_count as f32) - 1.0 > FLOAT_EPS
    }

    /// Precompute front, back, and combined observation eligibility counts and uncovered sets
    /// for scoring `Join` candidates in a single pass over `neuron.history`.
    fn collect_join_eligibility(neuron: &Neuron, definition: &FuncDef) -> JoinEligibility {

        // Identify the front and back endpoint relation IDs and initialize accumulators.
        let front_relation_id = definition.relations.front().unwrap().relation_id;
        let back_relation_id = definition.relations.back().unwrap().relation_id;
        let mut front_total = 0usize;
        let mut back_total = 0usize;
        let mut both_total = 0usize;
        let mut both_uncovered_count = 0usize;
        let mut front_uncovered = FxHashSet::default();
        let mut back_uncovered = FxHashSet::default();

        // Count every observation where the front/back attachment relation existed and track uncovered ones.
        for row in &neuron.history {
            let has_front = row.inner.iter().any(|&(relation_id, _)| relation_id == front_relation_id);
            let has_back = if back_relation_id == front_relation_id {
                has_front
            } else {
                row.inner.iter().any(|&(relation_id, _)| relation_id == back_relation_id)
            };
            let is_uncovered = row.covered_by.is_none();
            Self::record_eligible_observation(has_front, is_uncovered, row.id, &mut front_total, &mut front_uncovered);
            Self::record_eligible_observation(has_back, is_uncovered, row.id, &mut back_total, &mut back_uncovered);
            if has_front && has_back {
                both_total += 1;
                both_uncovered_count += usize::from(is_uncovered);
            }
        }

        // Bundle the precomputed counts and uncovered observation sets.
        JoinEligibility {
            front_total,
            back_total,
            both_total,
            both_uncovered_count,
            front_uncovered,
            back_uncovered,
        }
    }

    /// Score all collected `JoinCandidate`s via `neuron.edge_index` and pick the highest-gain winner
    /// (tie-breaking in favor of candidates that close a cycle).
    fn pick_best_join_candidate(
        &self,
        interneuron_id: NeuronId,
        neuron: &Neuron,
        definition: &FuncDef,
        eligibility: &JoinEligibility,
        candidates: Vec<JoinCandidate>,
    ) -> Option<JoinCandidate> {

        // Score every candidate and keep the first highest-gain winner.
        let mut best: Option<(JoinCandidate, f32)> = None;
        for candidate in candidates {
            let Some(gain) = self.score_join_candidate(interneuron_id, neuron, definition, eligibility, &candidate) else {
                continue;
            };
            let better = match &best {
                None => true,
                Some((best_candidate, best_gain)) => {
                    gain > *best_gain + FLOAT_EPS
                        || ((gain - *best_gain).abs() <= FLOAT_EPS
                            && candidate.closes_cycle
                            && !best_candidate.closes_cycle)
                }
            };
            if better {
                best = Some((candidate, gain));
            }
        }
        best.map(|(winner, _)| winner)
    }

    /// Find the highest-gain `JoinCandidate` for `interneuron_id` (along with a clone of its
    /// current `FuncDef` only when a candidate wins), borrowing `neuron` immutably with zero clones.
    fn find_winning_join_candidate(&self, interneuron_id: NeuronId) -> Option<(JoinCandidate, FuncDef)> {

        // Require a living open-thread interneuron with at least one recorded Call observation.
        let neuron = self.thalamus.neuron(interneuron_id)?;
        let definition = neuron.def.as_ref()?;
        if definition.is_cycle || definition.is_empty() || neuron.history.is_empty() {
            return None;
        }

        // Compute eligibility first so interneurons that cannot achieve positive gain skip candidate collection.
        let eligibility = Self::collect_join_eligibility(neuron, definition);
        let allow_front = Self::can_join_gain_be_positive(eligibility.front_uncovered.len(), eligibility.front_total);
        let allow_back = Self::can_join_gain_be_positive(eligibility.back_uncovered.len(), eligibility.back_total);
        let allow_absorbed = definition.bead_count() >= 3
            && Self::can_join_gain_be_positive(eligibility.both_uncovered_count, eligibility.both_total);
        if !allow_front && !allow_back && !allow_absorbed {
            return None;
        }

        // Collect all unique structural Join candidates for the ends that can still achieve positive gain.
        let candidates = self.collect_join_candidates(
            interneuron_id,
            definition,
            &neuron.history,
            allow_front,
            allow_back,
            allow_absorbed,
        );
        if candidates.is_empty() {
            return None;
        }

        // Score every candidate and clone `definition` only when a candidate actually wins.
        let winner = self.pick_best_join_candidate(interneuron_id, neuron, definition, &eligibility, candidates)?;
        Some((winner, definition.clone()))
    }

    /// Attempt to extend `interneuron_id` by one relation on either open end (or close a cycle):
    /// - Finds the winning `JoinCandidate` without cloning `history`.
    /// - Installs the winner and immediately covers matching standing edges on the board.
    fn try_join_interneuron(&mut self, interneuron_id: NeuronId) {

        // Skip dead interneurons before searching for a Join candidate.
        if !self.thalamus.registry.is_alive(interneuron_id) {
            return;
        }

        // Collect and score all Join candidates across this interneuron's history via `edge_index`.
        let Some((winner, old_def)) = self.find_winning_join_candidate(interneuron_id) else {
            return;
        };

        // Install the winning relation onto `def` and cover matching standing edges on the board.
        self.apply_join_winner(interneuron_id, &old_def, winner);
    }

    /// Deduplicate `candidate` in O(1) via `context.seen_keys` and append it if not already in `definition`.
    fn record_join_candidate(context: &mut JoinCollectionContext, candidate: JoinCandidate) {

        // Deduplicate structurally by `(at_back, closes_cycle, relation)` before checking `definition.relations`.
        let key = (candidate.at_back, candidate.closes_cycle, candidate.relation.clone());
        if !context.seen_keys.insert(key) {
            return;
        }

        // Skip relations that the interneuron already holds in either orientation.
        if context
            .definition
            .relations
            .iter()
            .any(|existing| existing.matches_undirected_exact(&candidate.relation))
        {
            return;
        }
        context.candidates.push(candidate);
    }

    /// Propose a cycle-closing `JoinCandidate` when an outside edge connects two adjacent Calls
    /// of the same interneuron (`back -> front` or `front -> back`), stripping `interneuron_id` off both ends.
    fn collect_self_neighbor_join_candidate(
        context: &mut JoinCollectionContext,
        snapshot: &EdgeSnapshot,
        top_a: NeuronState,
        top_b: NeuronState,
        stripped_a: &[NeuronState],
    ) {

        // Require a non-zero offset and a lifted far stack that does not contain `interneuron_id` deeper.
        if snapshot.offset.is_zero() || snapshot.end_b.len() < 2 {
            return;
        }
        let stripped_b = &snapshot.end_b[..snapshot.end_b.len() - 1];
        if stripped_b.iter().any(|frame| frame.neuron_id == context.interneuron_id) {
            return;
        }

        // Propose attaching at the back end when `top_a` is `back_phase` and `top_b` is `front_phase`.
        let is_back_to_front = context.allow_back
            && top_a.phase_id == context.back_phase
            && top_b.phase_id == context.front_phase
            && stripped_a.last().unwrap().neuron_id == context.back_neuron_id
            && stripped_b.last().unwrap().neuron_id == context.front_neuron_id
            && !context.thread_offset_sum.plus(&snapshot.offset).is_zero();
        if is_back_to_front {
            let relation = Relation {
                relation_id: 0,
                offset: snapshot.offset.clone(),
                end_a: stripped_a.to_vec(),
                end_b: stripped_b.to_vec(),
            };
            Self::record_join_candidate(
                context,
                JoinCandidate { relation, at_back: true, closes_cycle: true, is_absorbed: false },
            );
            return;
        }

        // Propose attaching at the front end when `top_a` is `front_phase` and `top_b` is `back_phase`.
        let negated_offset = snapshot.offset.negated();
        let is_front_to_back = context.allow_front
            && top_a.phase_id == context.front_phase
            && top_b.phase_id == context.back_phase
            && stripped_a.last().unwrap().neuron_id == context.front_neuron_id
            && stripped_b.last().unwrap().neuron_id == context.back_neuron_id
            && !context.thread_offset_sum.plus(&negated_offset).is_zero();
        if !is_front_to_back {
            return;
        }
        let relation = Relation {
            relation_id: 0,
            offset: negated_offset,
            end_a: stripped_b.to_vec(),
            end_b: stripped_a.to_vec(),
        };
        Self::record_join_candidate(
            context,
            JoinCandidate { relation, at_back: false, closes_cycle: true, is_absorbed: false },
        );
    }

    /// Propose a back-end `JoinCandidate` (`back -> neighbor`) from an external outside edge.
    fn collect_external_back_join_candidate(
        context: &mut JoinCollectionContext,
        snapshot: &EdgeSnapshot,
        stripped_a: &[NeuronState],
    ) {

        // Require the stripped near stack to match the thread's back bead neuron.
        if stripped_a.last().unwrap().neuron_id != context.back_neuron_id {
            return;
        }

        // Build the back-oriented relation and check whether it closes an advancing cycle.
        let relation = Relation {
            relation_id: 0,
            offset: snapshot.offset.clone(),
            end_a: stripped_a.to_vec(),
            end_b: snapshot.end_b.clone(),
        };
        let closes_cycle = !relation.offset.is_zero()
            && *stripped_a.last().unwrap() == context.back_top_frame
            && *snapshot.end_b.last().unwrap() == context.front_top_frame
            && !context.thread_offset_sum.plus(&relation.offset).is_zero();
        Self::record_join_candidate(
            context,
            JoinCandidate { relation, at_back: true, closes_cycle, is_absorbed: false },
        );
    }

    /// Propose a front-end `JoinCandidate` (`neighbor -> front`) from an external outside edge.
    fn collect_external_front_join_candidate(
        context: &mut JoinCollectionContext,
        snapshot: &EdgeSnapshot,
        stripped_a: &[NeuronState],
    ) {

        // Require the stripped near stack to match the thread's front bead neuron.
        if stripped_a.last().unwrap().neuron_id != context.front_neuron_id {
            return;
        }

        // Orient along the thread (`neighbor -> front`) by negating the offset and swapping the ends.
        let relation = Relation {
            relation_id: 0,
            offset: snapshot.offset.negated(),
            end_a: snapshot.end_b.clone(),
            end_b: stripped_a.to_vec(),
        };
        let closes_cycle = !relation.offset.is_zero()
            && *relation.end_b.last().unwrap() == context.front_top_frame
            && *relation.end_a.last().unwrap() == context.back_top_frame
            && !context.thread_offset_sum.plus(&relation.offset).is_zero();
        Self::record_join_candidate(
            context,
            JoinCandidate { relation, at_back: false, closes_cycle, is_absorbed: false },
        );
    }

    /// Inspect a single outside `EdgeSnapshot` on an uncovered observation and record any valid `JoinCandidate`.
    fn collect_outside_join_candidate_from_edge(context: &mut JoinCollectionContext, snapshot: &EdgeSnapshot) {

        // Require a lifted near stack belonging to `context.interneuron_id` at an eligible endpoint phase.
        let Some(&top_a) = snapshot.end_a.last() else {
            return;
        };
        if top_a.neuron_id != context.interneuron_id || snapshot.end_a.len() < 2 {
            return;
        }
        let matches_back = context.allow_back && top_a.phase_id == context.back_phase;
        let matches_front = context.allow_front && top_a.phase_id == context.front_phase;
        if !matches_back && !matches_front {
            return;
        }

        // Dispatch adjacent Calls of the same interneuron to self-neighbor cycle closing.
        let Some(&top_b) = snapshot.end_b.last() else {
            return;
        };
        let stripped_a = &snapshot.end_a[..snapshot.end_a.len() - 1];
        if top_b.neuron_id == context.interneuron_id {
            Self::collect_self_neighbor_join_candidate(context, snapshot, top_a, top_b, stripped_a);
            return;
        }

        // Reject far endpoints containing `interneuron_id` deeper or referencing it as an ancestor (prevents cycles).
        let mentions_self = snapshot.end_b.iter().any(|frame| frame.neuron_id == context.interneuron_id);
        if mentions_self || context.ancestor_neuron_ids.contains(&top_b.neuron_id) {
            return;
        }

        // Propose back-end and/or front-end Join candidates for this external neighbor edge.
        if matches_back {
            Self::collect_external_back_join_candidate(context, snapshot, stripped_a);
        }
        if matches_front {
            Self::collect_external_front_join_candidate(context, snapshot, stripped_a);
        }
    }

    /// Collect outside `Join` candidates from every edge on one uncovered observation.
    fn collect_outside_join_candidates_for_row(context: &mut JoinCollectionContext, edges: &[EdgeSnapshot]) {

        // Skip outside edge scanning completely when neither open end can achieve positive gain.
        if !context.allow_front && !context.allow_back {
            return;
        }

        // Inspect each outside edge snapshot recorded on this observation.
        for snapshot in edges {
            Self::collect_outside_join_candidate_from_edge(context, snapshot);
        }
    }

    /// Propose an absorbed cycle-closing `JoinCandidate` from a single absorbed internal edge
    /// connecting `back_phase` and `front_phase` of `context.interneuron_id`.
    fn collect_absorbed_join_candidate_from_edge(context: &mut JoinCollectionContext, snapshot: &EdgeSnapshot) {

        // Require a non-zero offset and both ends lifted under `context.interneuron_id`.
        if snapshot.offset.is_zero() || snapshot.end_a.len() < 2 || snapshot.end_b.len() < 2 {
            return;
        }
        let (Some(top_a), Some(top_b)) = (snapshot.end_a.last(), snapshot.end_b.last()) else {
            return;
        };
        if top_a.neuron_id != context.interneuron_id || top_b.neuron_id != context.interneuron_id {
            return;
        }

        // Orient the stripped relation `back -> front` when the two ends match `back_phase` and `front_phase`.
        let stripped_a = &snapshot.end_a[..snapshot.end_a.len() - 1];
        let stripped_b = &snapshot.end_b[..snapshot.end_b.len() - 1];
        let relation = if top_a.phase_id == context.back_phase && top_b.phase_id == context.front_phase {
            Relation {
                relation_id: 0,
                offset: snapshot.offset.clone(),
                end_a: stripped_a.to_vec(),
                end_b: stripped_b.to_vec(),
            }
        } else if top_b.phase_id == context.back_phase && top_a.phase_id == context.front_phase {
            Relation {
                relation_id: 0,
                offset: snapshot.offset.negated(),
                end_a: stripped_b.to_vec(),
                end_b: stripped_a.to_vec(),
            }
        } else {
            return;
        };

        // Deduplicate and record the absorbed cycle-closing candidate.
        Self::record_join_candidate(
            context,
            JoinCandidate { relation, at_back: true, closes_cycle: true, is_absorbed: true },
        );
    }

    /// Collect absorbed cycle-closing `Join` candidates from one uncovered observation.
    fn collect_absorbed_join_candidates_for_row(context: &mut JoinCollectionContext, absorbed: &[EdgeSnapshot]) {

        // Skip absorbed edges when closing a shape cannot achieve positive gain.
        if !context.allow_absorbed {
            return;
        }

        // Inspect each absorbed edge snapshot recorded on this observation.
        for snapshot in absorbed {
            Self::collect_absorbed_join_candidate_from_edge(context, snapshot);
        }
    }

    /// Collect unique structural `Join` candidates (outside edges & absorbed closing edges)
    /// from `interneuron_id`'s uncovered history rows using `used_by` ancestor lookup and O(1) dedup.
    fn collect_join_candidates(
        &self,
        interneuron_id: NeuronId,
        definition: &FuncDef,
        history: &VecDeque<Observation>,
        allow_front: bool,
        allow_back: bool,
        allow_absorbed: bool,
    ) -> Vec<JoinCandidate> {

        // Precompute endpoint metadata, thread offset sum, and ancestor set from `used_by` once.
        let ancestor_neuron_ids = if allow_front || allow_back {
            self.collect_ancestor_neurons(interneuron_id)
        } else {
            FxHashSet::default()
        };
        let mut context = JoinCollectionContext {
            interneuron_id,
            definition,
            front_phase: *definition.phases.front().unwrap(),
            back_phase: *definition.phases.back().unwrap(),
            front_neuron_id: definition.bead_neuron(0),
            back_neuron_id: definition.bead_neuron(definition.bead_count() - 1),
            front_top_frame: definition.relations.front().unwrap().top_a(),
            back_top_frame: definition.relations.back().unwrap().top_b(),
            thread_offset_sum: definition.relations.iter().fold(Offset::zero(), |acc, r| acc.plus(&r.offset)),
            allow_front,
            allow_back,
            allow_absorbed,
            ancestor_neuron_ids,
            seen_keys: FxHashSet::default(),
            candidates: Vec::new(),
        };

        // Scan only uncovered Call observations in chronological order so candidate tie-breaking is preserved.
        for row in history {
            if row.covered_by.is_some() {
                continue;
            }
            Self::collect_outside_join_candidates_for_row(&mut context, &row.edges);
            Self::collect_absorbed_join_candidates_for_row(&mut context, &row.absorbed);
        }
        context.candidates
    }

    /// Score an absorbed cycle-closing `JoinCandidate` over eligible observations in `neuron.history`.
    fn score_absorbed_join_candidate(
        &self,
        interneuron_id: NeuronId,
        neuron: &Neuron,
        def: &FuncDef,
        candidate: &JoinCandidate,
    ) -> Option<f32> {

        // Skip if another existing function already holds this exact relation (no stealing).
        if self.any_listener_holds_exact(&candidate.relation) {
            return None;
        }

        // Gather endpoint phases, relation IDs, and running score accumulators.
        let p_front = *def.phases.front().unwrap();
        let p_back = *def.phases.back().unwrap();
        let front_relation_id = def.relations.front().unwrap().relation_id;
        let back_relation_id = def.relations.back().unwrap().relation_id;
        let mut with = 0.0f32;
        let mut without = 0.0f32;
        let mut seen_edge_ids: FxHashSet<EdgeId> = FxHashSet::default();

        // Score only calls where both thread ends already existed in `def`.
        for row in &neuron.history {
            if !row.inner.iter().any(|&(relation_id, _)| relation_id == front_relation_id)
                || !row.inner.iter().any(|&(relation_id, _)| relation_id == back_relation_id)
            {
                continue;
            }
            if row.covered_by.is_some() {
                without += 1.0;
                continue;
            }

            let best_hit = Self::best_absorbed_join_hit(interneuron_id, p_front, p_back, row, candidate, &seen_edge_ids);
            if let Some((gain, edge_id)) = best_hit {
                seen_edge_ids.insert(edge_id);
                with += gain;
            } else {
                without += 1.0;
            }
        }

        // Compute net Join gain (`with - without - 1`) and reject non-positive candidates.
        let gain = with - without - 1.0;
        if gain <= FLOAT_EPS {
            return None;
        }
        Some(gain)
    }

    /// Score one `JoinCandidate` (`gain = with - without - 1.0 > 0`), using `neuron.edge_index` for
    /// outside candidates and `neuron.history` absorbed edges for closed-shape cycle candidates.
    fn score_join_candidate(
        &self,
        interneuron_id: NeuronId,
        neuron: &Neuron,
        def: &FuncDef,
        eligibility: &JoinEligibility,
        candidate: &JoinCandidate,
    ) -> Option<f32> {

        // Absorbed closed-shape cycle candidates live in `observation.absorbed`, not `edge_index`.
        if candidate.is_absorbed {
            return self.score_absorbed_join_candidate(interneuron_id, neuron, def, candidate);
        }

        // Select the attachment phase and precomputed eligibility for the candidate's end.
        let p_front = *def.phases.front().unwrap();
        let p_back = *def.phases.back().unwrap();
        let (attach_phase, other_phase, eligible_total, eligible_uncovered) = if candidate.at_back {
            (p_back, p_front, eligibility.back_total, &eligibility.back_uncovered)
        } else {
            (p_front, p_back, eligibility.front_total, &eligibility.front_uncovered)
        };

        // Score through `neuron.edge_index` first so O(1) upper-bound pruning rejects weak candidates
        // before running the listener uniqueness check.
        let gain = neuron.score_outside_join(
            &candidate.relation,
            attach_phase,
            other_phase,
            candidate.at_back,
            candidate.closes_cycle,
            eligible_total,
            eligible_uncovered,
        )?;
        if self.any_listener_holds_exact(&candidate.relation) {
            return None;
        }
        Some(gain)
    }

    /// Best matching absorbed edge in `row` for an absorbed cycle-closing `JoinCandidate`.
    fn best_absorbed_join_hit(
        interneuron_id: NeuronId,
        p_front: PhaseId,
        p_back: PhaseId,
        row: &Observation,
        candidate: &JoinCandidate,
        seen_edge_ids: &FxHashSet<EdgeId>,
    ) -> Option<(f32, EdgeId)> {

        // Scan unclaimed absorbed edges connecting `p_back` and `p_front` for the highest score.
        let mut best_hit: Option<(f32, EdgeId)> = None;
        for snap in &row.absorbed {
            if seen_edge_ids.contains(&snap.edge_id) {
                continue;
            }
            let (Some(ta), Some(tb)) = (snap.end_a.last(), snap.end_b.last()) else {
                continue;
            };
            if ta.neuron_id != interneuron_id || tb.neuron_id != interneuron_id || snap.end_a.len() < 2 || snap.end_b.len() < 2 {
                continue;
            }
            let sa = &snap.end_a[..snap.end_a.len() - 1];
            let sb = &snap.end_b[..snap.end_b.len() - 1];
            let err_opt = if ta.phase_id == p_back && tb.phase_id == p_front {
                match_oriented(&candidate.relation, sa, sb, &snap.offset)
            } else if tb.phase_id == p_back && ta.phase_id == p_front {
                match_oriented(&candidate.relation, sb, sa, &snap.offset.negated())
            } else {
                None
            };
            let Some(err) = err_opt else {
                continue;
            };
            let gain = 1.0 - err;
            if best_hit.map_or(true, |(best_gain, _)| gain > best_gain) {
                best_hit = Some((gain, snap.edge_id));
            }
        }
        best_hit
    }

    /// Install a winning `JoinCandidate` onto `interneuron_id.def`, sync `listeners`/`used_by`,
    /// and immediately cover any matching standing edges at `interneuron_id`'s live Calls on the board.
    fn apply_join_winner(&mut self, interneuron_id: NeuronId, old_def: &FuncDef, winner: JoinCandidate) {
        let old_refs: Vec<NeuronId> = old_def.referenced_neurons().into_iter().map(|(id, _)| id).collect();
        {
            let n = self.thalamus.neuron_mut(interneuron_id).unwrap();
            let new_relation_id = n.alloc_relation_id();
            let mut relation = winner.relation;
            relation.relation_id = new_relation_id;
            if winner.closes_cycle {
                let def = n.def.as_mut().unwrap();
                def.relations.push_back(relation);
                def.is_cycle = true;
                def.is_closed_shape = winner.is_absorbed;
            } else if winner.at_back {
                let new_p = n.alloc_phase_id();
                let def = n.def.as_mut().unwrap();
                def.relations.push_back(relation);
                def.phases.push_back(new_p);
            } else {
                let new_p = n.alloc_phase_id();
                let def = n.def.as_mut().unwrap();
                def.relations.push_front(relation);
                def.phases.push_front(new_p);
            }
        }
        self.thalamus.sync_interneuron_indexes(interneuron_id, &old_refs);

        // Immediately recognize `interneuron_id` on the board so existing Calls cover the newly joined edge on this frame.
        self.recognize_interneuron(interneuron_id);
    }

    /// Run recognition (find, fit, elect) for a single interneuron against the edges currently
    /// touching its activations on the board, repeating until no further Call extensions occur.
    ///
    /// Called immediately after `Join` or `Inline-Merge` expands `interneuron_id`'s function definition so
    /// existing Calls cover the newly joined neighbor (or close into the next lap of a cycle) on
    /// the current frame — preventing `create_functions` from building duplicate functions on that
    /// edge and letting rewards and inference see the updated Call right away.
    fn recognize_interneuron(&mut self, interneuron_id: NeuronId) {
        for _ in 0..MAX_WAVES {

            // Gather all active edges touching current activations of `interneuron_id` on the board.
            let probe_edge_ids = self.board.get_neuron_edge_ids(interneuron_id);
            if probe_edge_ids.is_empty() {
                break;
            }

            // Fit only `interneuron_id`'s updated function against those edges.
            let fits = find_and_fit(&self.thalamus, &self.board, &probe_edge_ids, Some(interneuron_id));
            if fits.is_empty() {
                break;
            }

            // Elect any winning Calls or Call extensions onto the board and stop once nothing changes.
            let elected = elect_fits(
                &mut self.thalamus,
                &mut self.board,
                fits,
                self.frame_no,
                self.learning,
                self.same_channel_tiebreak,
                None,
            );
            if elected.is_empty() {
                break;
            }
        }
    }

    /// Uniqueness check using `listeners` (zero `exact_relations` map!).
    pub(crate) fn any_listener_holds_exact(&self, candidate: &Relation) -> bool {

        // Gather all listener interneurons watching `(top_a, top_b, +offset)` or `(top_b, top_a, -offset)`.
        let neuron_a_id = candidate.top_a().neuron_id;
        let neuron_b_id = candidate.top_b().neuron_id;
        let mut interneurons = Vec::new();
        if let Some(list) = self
            .thalamus
            .neuron(neuron_a_id)
            .and_then(|neuron| neuron.listeners.get(&(neuron_b_id, candidate.offset.clone())))
        {
            interneurons.extend(list.iter().copied());
        }
        if let Some(list) = self
            .thalamus
            .neuron(neuron_b_id)
            .and_then(|neuron| neuron.listeners.get(&(neuron_a_id, candidate.offset.negated())))
        {
            interneurons.extend(list.iter().copied());
        }

        // Deduplicate listeners and test whether any living interneuron holds a matching relation.
        interneurons.sort_unstable();
        interneurons.dedup();
        interneurons.into_iter().any(|id| {
            self.thalamus.registry.is_alive(id)
                && self.thalamus.neuron(id).map_or(false, |neuron| neuron.holds_matching_relation(candidate))
        })
    }
}
