/// Learning Update Pass 1 — Thread `Leave`:
/// - Open thread (`K >= 2`): either end (`front` / `back`) leaves if `inside + beside` worth `<= 0`
///   or historical support `< 2.0`.
/// - Cycle (`K >= 2`): any relation leaves (lowest worth first), opening cleanly without renumbering.
/// - Sole relation (`K == 1`): leaves if support `< 3.0`, emptying `Function` and retiring the interneuron.
///
/// 100% column-dispatched with zero direct neuron access:
/// - Sole-relation (`K == 1`) drops commit in **1 op** (clear `function` + apply `index_deltas`).
/// - Multi-relation (`K >= 2`) drops commit in **2 ops** (Op 1: drop + match `board_edges` + collect
///   next-round checks; Op 2: apply `index_deltas` + evaluate next-round support together), looping
///   only on rare cascading multi-drops within the same frame.

use rustc_hash::FxHashMap;

use super::types::UpdateScanPlan;
use crate::board::Edge;
use crate::dictionary::{Function, Relation};
use crate::storage::{
    BoardMatchRefresh, IndexDelta, LeaveRelationCheck, Neuron, Thalamus, UpdatePassEffects, UpdateSupportQuery,
};
use crate::types::*;

/// Per-neuron task payload for one parallel `Leave` drop-and-cleanup op.
struct LeaveDropTask {
    clear_sole: bool,
    drop_index: Option<usize>,
    index_deltas: Vec<IndexDelta>,
}

/// Per-neuron output from a `Leave` drop-and-cleanup op.
struct LeaveDropOutput {
    interneuron_id: NeuronId,
    old_refs: Vec<NeuronId>,
    surviving_def: Option<Function>,
    next_checks: Vec<LeaveRelationCheck>,
    board_refresh: Option<BoardMatchRefresh>,
}

/// Per-neuron payload for the combined `index_deltas` + next-round support verification op.
struct LeaveVerifyTask<'a> {
    index_deltas: Vec<IndexDelta>,
    support_queries: Vec<UpdateSupportQuery<'a>>,
}

impl Thalamus {
    /// Commit Thread `Leave` from the consolidated Op 1 + Op 2 `plan`, mutating all failing
    /// interneurons in parallel with zero direct neuron access and piggybacking `board_edges` matching.
    pub(crate) fn commit_leave_pass(&mut self, plan: &UpdateScanPlan, board_edges: &[&Edge]) -> UpdatePassEffects {

        // Group checks that failed worth or lacked support on both sides in candidate order.
        if plan.leave_checks.is_empty() { return UpdatePassEffects::default(); }
        let failing_groups = Self::group_failing_checks_by_interneuron(&plan.leave_checks, &plan.leave_has_support);
        if failing_groups.is_empty() { return UpdatePassEffects::default(); }

        // Resolve exact tie-break supports only for rare multi-failing groups with a `fails_worth` check.
        let tie_supports = self.measure_leave_tie_break_supports(&plan.leave_checks, &plan.leave_side_support, &failing_groups);
        let first_drops = Self::select_failing_drops(&plan.leave_checks, &failing_groups, &tie_supports);

        // Execute Round 1 (`K == 1` retires in 1 op; `K >= 2` drops, verifies stability, and syncs indexes in 2 ops).
        let mut effects = UpdatePassEffects::default();
        self.execute_leave_rounds(first_drops, &plan.leave_checks, board_edges, &mut effects);
        effects
    }

    /// Group failing check indices by `interneuron_id` preserving ascending candidate order.
    fn group_failing_checks_by_interneuron(
        checks: &[LeaveRelationCheck],
        has_support: &[bool],
    ) -> Vec<(NeuronId, Vec<usize>)> {

        // Because `checks` is contiguous per interneuron in candidate order, group adjacent failing runs.
        let mut groups: Vec<(NeuronId, Vec<usize>)> = Vec::new();
        for (check_index, check) in checks.iter().enumerate() {
            if !check.fails_worth && has_support[check_index] { continue; }
            if let Some((_, indices)) = groups.last_mut().filter(|(last_id, _)| *last_id == check.interneuron_id) {
                indices.push(check_index);
                continue;
            }
            groups.push((check.interneuron_id, vec![check_index]));
        }
        groups
    }

    /// Measure exact owner support in 1 batched op only for multi-failing groups containing a `fails_worth` check.
    fn measure_leave_tie_break_supports(
        &mut self,
        checks: &[LeaveRelationCheck],
        side_supports: &[f32],
        failing_groups: &[(NeuronId, Vec<usize>)],
    ) -> FxHashMap<usize, f32> {

        // Collect only `fails_worth` checks inside multi-failing groups; `!fails_worth` already has exact support.
        let (mut support_map, pending_indices) =
            Self::collect_pending_tie_break_checks(checks, side_supports, failing_groups);
        if pending_indices.is_empty() { return support_map; }

        // Dispatch exact owner-support queries in one parallel op and file results by check index.
        let queries: Vec<(&Relation, Option<NeuronId>, Option<f32>)> = pending_indices
            .iter()
            .map(|&idx| (&checks[idx].relation, Some(checks[idx].interneuron_id), None))
            .collect();
        let measured = self.measure_relations_owner_supports(&queries);
        for (idx, support) in pending_indices.into_iter().zip(measured) {
            support_map.insert(idx, support);
        }
        support_map
    }

    /// Collect known tie-break supports and check indices that still require exact owner-support measurement.
    fn collect_pending_tie_break_checks(
        checks: &[LeaveRelationCheck],
        side_supports: &[f32],
        failing_groups: &[(NeuronId, Vec<usize>)],
    ) -> (FxHashMap<usize, f32>, Vec<usize>) {

        // Inspect only multi-failing interneurons (single-failure groups need no tie-break).
        let mut support_map = FxHashMap::default();
        let mut pending_indices = Vec::new();
        for (_, indices) in failing_groups {
            if indices.len() <= 1 { continue; }
            Self::partition_tie_break_checks(checks, side_supports, indices, &mut support_map, &mut pending_indices);
        }
        (support_map, pending_indices)
    }

    /// Partition one multi-failing interneuron's check indices into already-known vs needing exact support.
    fn partition_tie_break_checks(
        checks: &[LeaveRelationCheck],
        side_supports: &[f32],
        indices: &[usize],
        support_map: &mut FxHashMap<usize, f32>,
        pending_indices: &mut Vec<usize>,
    ) {

        // Checks that failed support (not worth) already have exact support in `side_supports`.
        for &idx in indices {
            if checks[idx].fails_worth {
                pending_indices.push(idx);
            }
            else {
                support_map.insert(idx, side_supports[idx]);
            }
        }
    }

    /// Choose `(interneuron_id, drop_index, is_sole_relation, first_check_index)` for every failing group.
    fn select_failing_drops(
        checks: &[LeaveRelationCheck],
        failing_groups: &[(NeuronId, Vec<usize>)],
        tie_supports: &FxHashMap<usize, f32>,
    ) -> Vec<(NeuronId, usize, bool, usize)> {

        // Pick the worst failing relation per interneuron deterministically in candidate order.
        let mut drops = Vec::with_capacity(failing_groups.len());
        for (interneuron_id, indices) in failing_groups {
            let first_idx = indices[0];
            let is_sole = checks[first_idx].min_support > 2.5;
            let drop_index = if is_sole || indices.len() == 1 {
                checks[first_idx].relation_no
            }
            else {
                Self::pick_worst_check_index(checks, indices, tie_supports)
            };
            drops.push((*interneuron_id, drop_index, is_sole, first_idx));
        }
        drops
    }

    /// Pick the worst `relation_no` among multiple failing checks on the same interneuron.
    fn pick_worst_check_index(
        checks: &[LeaveRelationCheck],
        indices: &[usize],
        tie_supports: &FxHashMap<usize, f32>,
    ) -> usize {

        // Rank by lowest worth, then lowest exact support, then earliest relation index.
        let mut worst: Option<(usize, f32, f32)> = None;
        for &idx in indices {
            let check = &checks[idx];
            let support = tie_supports.get(&idx).copied().unwrap_or(0.0);
            if Self::is_worse_leave_candidate(worst, check.relation_no, check.worth, support) {
                worst = Some((check.relation_no, check.worth, support));
            }
        }
        worst.expect("failing indices non-empty").0
    }

    /// True when `(relation_no, worth, support)` ranks worse than `worst` (lower worth, lower support, earlier index).
    #[inline]
    fn is_worse_leave_candidate(
        worst: Option<(usize, f32, f32)>,
        relation_no: usize,
        worth: f32,
        support: f32,
    ) -> bool {
        let Some((best_index, best_worth, best_support)) = worst else { return true; };
        worth < best_worth - FLOAT_EPS
            || ((worth - best_worth).abs() <= FLOAT_EPS
                && (support < best_support - FLOAT_EPS
                    || ((support - best_support).abs() <= FLOAT_EPS && relation_no < best_index)))
    }

    /// Execute parallel `Leave` rounds: Round 1 clears `K == 1` neurons (+ their `index_deltas` in the same op)
    /// and drops `K >= 2` neurons, then combines `index_deltas` + next-round support checks until all stabilize.
    fn execute_leave_rounds(
        &mut self,
        first_drops: Vec<(NeuronId, usize, bool, usize)>,
        initial_checks: &[LeaveRelationCheck],
        board_edges: &[&Edge],
        effects: &mut UpdatePassEffects,
    ) {

        // Record mutated/retired IDs for Round 1 in exact candidate order and run Op 1.
        let mut refresh_by_id: FxHashMap<NeuronId, BoardMatchRefresh> = FxHashMap::default();
        let (mut outputs, mut pending_deltas) =
            self.run_first_leave_drop_op(&first_drops, initial_checks, board_edges, effects, &mut refresh_by_id);

        // Repeat combined `(index_deltas + next-round support)` -> `(cascading drop)` until no further drops fire.
        loop {
            let next_checks = Self::collect_round_next_checks(&outputs);
            if next_checks.is_empty() && pending_deltas.is_empty() { break; }

            // Op 2: apply pending `index_deltas` AND evaluate next-round support checks in one parallel op.
            let (has_support, side_supports) = self.apply_deltas_and_check_leave_supports(pending_deltas, &next_checks);
            let failing_groups = Self::group_failing_checks_by_interneuron(&next_checks, &has_support);
            if failing_groups.is_empty() { break; }

            // Rare cascading multi-drop: pick next drops and run another parallel drop op.
            let tie_supports = self.measure_leave_tie_break_supports(&next_checks, &side_supports, &failing_groups);
            let next_drops = Self::select_failing_drops(&next_checks, &failing_groups, &tie_supports);
            let (next_outputs, next_deltas) = self.run_followup_leave_drop_op(
                &next_drops,
                &next_checks,
                board_edges,
                effects,
                &mut refresh_by_id,
            );
            outputs = next_outputs;
            pending_deltas = next_deltas;
        }

        // Emit deduplicated final `BoardMatchRefresh` payloads in deterministic mutated order.
        effects.board_refreshes = effects
            .mutated
            .iter()
            .filter_map(|id| refresh_by_id.remove(id))
            .collect();
    }

    /// Round 1 Op 1: clear `K == 1` neurons (applying their known `RemoveAll` deltas in the same op)
    /// and apply first drops on `K >= 2` neurons, returning `K >= 2` outputs and their pending index deltas.
    fn run_first_leave_drop_op(
        &mut self,
        first_drops: &[(NeuronId, usize, bool, usize)],
        initial_checks: &[LeaveRelationCheck],
        board_edges: &[&Edge],
        effects: &mut UpdatePassEffects,
        refresh_by_id: &mut FxHashMap<NeuronId, BoardMatchRefresh>,
    ) -> (Vec<LeaveDropOutput>, Vec<(NeuronId, Vec<IndexDelta>)>) {

        // Build one combined task per touched neuron (`K == 1` retires + `K == 1` old_refs + `K >= 2` drops).
        let tasks = self.build_first_leave_tasks(first_drops, initial_checks, effects, refresh_by_id);
        let raw_outputs = self.dispatch(tasks, |neuron, task| Self::run_leave_drop_task(neuron, task, board_edges));
        self.process_leave_drop_outputs(raw_outputs, effects, refresh_by_id)
    }

    /// Build Round 1 `LeaveDropTask` buckets combining `K == 1` clears, `K == 1` `RemoveAll` deltas, and `K >= 2` drops.
    fn build_first_leave_tasks(
        &mut self,
        first_drops: &[(NeuronId, usize, bool, usize)],
        initial_checks: &[LeaveRelationCheck],
        effects: &mut UpdatePassEffects,
        refresh_by_id: &mut FxHashMap<NeuronId, BoardMatchRefresh>,
    ) -> Vec<(NeuronId, LeaveDropTask)> {

        // Record mutated/retired IDs in candidate order and file each neuron's Round 1 work.
        let mut tasks: Vec<(NeuronId, LeaveDropTask)> = Vec::new();
        let mut index_of: FxHashMap<NeuronId, usize> = FxHashMap::default();
        for &(interneuron_id, drop_index, is_sole, check_idx) in first_drops {
            effects.mutated.push(interneuron_id);
            if is_sole {
                self.enqueue_sole_leave_clear(interneuron_id, &initial_checks[check_idx].relation, effects, refresh_by_id, &mut tasks, &mut index_of);
                continue;
            }
            if let Some(task) = self.get_or_insert_leave_task(interneuron_id, &mut tasks, &mut index_of) {
                task.drop_index = Some(drop_index);
            }
        }
        tasks
    }

    /// Enqueue clearing a sole-relation (`K == 1`) interneuron together with its known `RemoveAll` index deltas.
    fn enqueue_sole_leave_clear(
        &mut self,
        interneuron_id: NeuronId,
        sole_relation: &Relation,
        effects: &mut UpdatePassEffects,
        refresh_by_id: &mut FxHashMap<NeuronId, BoardMatchRefresh>,
        tasks: &mut Vec<(NeuronId, LeaveDropTask)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Mark retired in `Registry` & `effects` and emit `RemoveAll` deltas onto all referenced neurons in Op 1.
        self.registry.set_has_function(interneuron_id, false);
        effects.retired.push(interneuron_id);
        refresh_by_id.insert(
            interneuron_id,
            BoardMatchRefresh { interneuron_id, function: None, matches: Vec::new() },
        );
        if let Some(task) = self.get_or_insert_leave_task(interneuron_id, tasks, index_of) {
            task.clear_sole = true;
        }
        for frame in sole_relation.end_a.iter().chain(sole_relation.end_b.iter()) {
            if let Some(task) = self.get_or_insert_leave_task(frame.neuron_id, tasks, index_of) {
                task.index_deltas.push(IndexDelta::RemoveAll(interneuron_id));
            }
        }
    }

    /// Return a mutable reference to `target_id`'s `LeaveDropTask`, allocating one if missing.
    fn get_or_insert_leave_task<'a>(
        &self,
        target_id: NeuronId,
        tasks: &'a mut Vec<(NeuronId, LeaveDropTask)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) -> Option<&'a mut LeaveDropTask> {

        // Skip missing neurons and look up or push `target_id`'s bucket.
        if !self.registry.contains(target_id) { return None; }
        let pos = if let Some(&existing) = index_of.get(&target_id) {
            existing
        }
        else {
            let new_pos = tasks.len();
            index_of.insert(target_id, new_pos);
            tasks.push((
                target_id,
                LeaveDropTask { clear_sole: false, drop_index: None, index_deltas: Vec::new() },
            ));
            new_pos
        };
        Some(&mut tasks[pos].1)
    }

    /// Execute a follow-up cascading drop op on the rare interneurons still failing after an earlier drop.
    fn run_followup_leave_drop_op(
        &mut self,
        next_drops: &[(NeuronId, usize, bool, usize)],
        round_checks: &[LeaveRelationCheck],
        board_edges: &[&Edge],
        effects: &mut UpdatePassEffects,
        refresh_by_id: &mut FxHashMap<NeuronId, BoardMatchRefresh>,
    ) -> (Vec<LeaveDropOutput>, Vec<(NeuronId, Vec<IndexDelta>)>) {

        // Build tasks for only the still-shrinking interneurons (clearing newly emptied `K == 1`s directly).
        let mut tasks: Vec<(NeuronId, LeaveDropTask)> = Vec::new();
        let mut index_of: FxHashMap<NeuronId, usize> = FxHashMap::default();
        for &(interneuron_id, drop_index, is_sole, check_idx) in next_drops {
            if is_sole {
                self.enqueue_sole_leave_clear(interneuron_id, &round_checks[check_idx].relation, effects, refresh_by_id, &mut tasks, &mut index_of);
                continue;
            }
            if let Some(task) = self.get_or_insert_leave_task(interneuron_id, &mut tasks, &mut index_of) {
                task.drop_index = Some(drop_index);
            }
        }
        let raw_outputs = self.dispatch(tasks, |neuron, task| Self::run_leave_drop_task(neuron, task, board_edges));
        self.process_leave_drop_outputs(raw_outputs, effects, refresh_by_id)
    }

    /// Execute one neuron's `LeaveDropTask` inside its owning column.
    fn run_leave_drop_task(neuron: &mut Neuron, task: LeaveDropTask, board_edges: &[&Edge]) -> Option<LeaveDropOutput> {

        // Apply any piggybacked `RemoveAll` index deltas first.
        if !task.index_deltas.is_empty() {
            neuron.apply_index_deltas(task.index_deltas);
        }
        if task.clear_sole {
            neuron.function = None;
            return None;
        }
        let drop_index = task.drop_index?;
        let (old_refs, surviving_def, next_checks, arc_function, matches) =
            neuron.apply_leave_drop(drop_index, board_edges);
        Some(LeaveDropOutput {
            interneuron_id: neuron.id,
            old_refs,
            surviving_def,
            next_checks,
            board_refresh: Some(BoardMatchRefresh {
                interneuron_id: neuron.id,
                function: arc_function,
                matches,
            }),
        })
    }

    /// Process parallel `K >= 2` drop outputs, updating `Registry`, `effects`, `refresh_by_id`, and `index_deltas`.
    fn process_leave_drop_outputs(
        &mut self,
        raw_outputs: Vec<Option<LeaveDropOutput>>,
        effects: &mut UpdatePassEffects,
        refresh_by_id: &mut FxHashMap<NeuronId, BoardMatchRefresh>,
    ) -> (Vec<LeaveDropOutput>, Vec<(NeuronId, Vec<IndexDelta>)>) {

        // Collect surviving outputs, update retirement status, and build grouped index deltas for Op 2.
        let mut outputs = Vec::new();
        let mut raw_deltas = Vec::new();
        for output in raw_outputs.into_iter().flatten() {
            let became_empty = output.surviving_def.is_none();
            self.registry.set_has_function(output.interneuron_id, !became_empty);
            if became_empty {
                effects.retired.push(output.interneuron_id);
            }
            Self::append_function_index_deltas(
                output.interneuron_id,
                &output.old_refs,
                output.surviving_def.as_ref(),
                &mut raw_deltas,
            );
            if let Some(refresh) = output.board_refresh.clone() {
                refresh_by_id.insert(output.interneuron_id, refresh);
            }
            outputs.push(output);
        }
        let grouped_deltas = self.group_index_deltas(raw_deltas);
        (outputs, grouped_deltas)
    }

    /// Flatten all next-round `LeaveRelationCheck`s from surviving `K >= 2` drop outputs.
    fn collect_round_next_checks(outputs: &[LeaveDropOutput]) -> Vec<LeaveRelationCheck> {
        outputs.iter().flat_map(|output| output.next_checks.iter().cloned()).collect()
    }

    /// Combined Op 2: apply `pending_deltas` AND evaluate support for `next_checks` in one parallel `dispatch` op.
    fn apply_deltas_and_check_leave_supports(
        &mut self,
        pending_deltas: Vec<(NeuronId, Vec<IndexDelta>)>,
        next_checks: &[LeaveRelationCheck],
    ) -> (Vec<bool>, Vec<f32>) {

        // Build reversed relations for checks needing support and merge both workloads by target neuron.
        let reversed: Vec<Relation> = next_checks.iter().map(|check| check.relation.reversed()).collect();
        let tasks = self.group_leave_verify_tasks(pending_deltas, next_checks, &reversed);
        let mut has_support = vec![false; next_checks.len()];
        let mut side_supports = vec![0.0f32; next_checks.len()];
        if tasks.is_empty() { return (has_support, side_supports); }

        // Dispatch index delta writes and support reads together in one parallel op.
        let batches = self.dispatch(tasks, |neuron, task| {
            if !task.index_deltas.is_empty() {
                neuron.apply_index_deltas(task.index_deltas);
            }
            if task.support_queries.is_empty() {
                Vec::new()
            }
            else {
                neuron.evaluate_update_support_queries(&task.support_queries)
            }
        });
        for (check_idx, _, side_ok, side_val) in batches.into_iter().flatten() {
            has_support[check_idx] |= side_ok;
            side_supports[check_idx] = side_supports[check_idx].max(side_val);
        }
        (has_support, side_supports)
    }

    /// Merge `pending_deltas` and `next_checks` support queries into per-neuron `LeaveVerifyTask` buckets.
    fn group_leave_verify_tasks<'a>(
        &self,
        pending_deltas: Vec<(NeuronId, Vec<IndexDelta>)>,
        next_checks: &'a [LeaveRelationCheck],
        reversed: &'a [Relation],
    ) -> Vec<(NeuronId, LeaveVerifyTask<'a>)> {

        // Seed buckets with `pending_deltas`, then attach forward and reversed support queries.
        let (mut tasks, mut index_of) = Self::seed_leave_verify_buckets(pending_deltas);
        for (check_idx, check) in next_checks.iter().enumerate() {
            if check.fails_worth { continue; }
            self.push_leave_verify_query(check_idx, &check.relation, check, &mut tasks, &mut index_of);
            self.push_leave_verify_query(check_idx, &reversed[check_idx], check, &mut tasks, &mut index_of);
        }
        tasks
    }

    /// Seed `LeaveVerifyTask` buckets from pre-grouped `pending_deltas`.
    fn seed_leave_verify_buckets<'a>(
        pending_deltas: Vec<(NeuronId, Vec<IndexDelta>)>,
    ) -> (Vec<(NeuronId, LeaveVerifyTask<'a>)>, FxHashMap<NeuronId, usize>) {

        // Allocate one bucket per target neuron carrying its pending index deltas.
        let mut tasks = Vec::with_capacity(pending_deltas.len());
        let mut index_of = FxHashMap::default();
        for (target_id, deltas) in pending_deltas {
            index_of.insert(target_id, tasks.len());
            tasks.push((target_id, LeaveVerifyTask { index_deltas: deltas, support_queries: Vec::new() }));
        }
        (tasks, index_of)
    }

    /// Append one oriented `UpdateSupportQuery` into `relation.top_a`'s `LeaveVerifyTask` bucket.
    fn push_leave_verify_query<'a>(
        &self,
        check_idx: usize,
        relation: &'a Relation,
        check: &LeaveRelationCheck,
        tasks: &mut Vec<(NeuronId, LeaveVerifyTask<'a>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Skip missing neurons and append onto `target_id`'s bucket.
        let target_id = relation.top_a().neuron_id;
        if !self.registry.contains(target_id) { return; }
        let query = UpdateSupportQuery {
            query_id: check_idx,
            relation,
            owner_id: Some(check.interneuron_id),
            min_support: check.min_support,
            measure_uncovered: false,
        };
        if let Some(&pos) = index_of.get(&target_id) {
            tasks[pos].1.support_queries.push(query);
            return;
        }
        index_of.insert(target_id, tasks.len());
        tasks.push((target_id, LeaveVerifyTask { index_deltas: Vec::new(), support_queries: vec![query] }));
    }
}
