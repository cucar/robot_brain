/// Learning `Create` waves (`Thalamus` side): scores all candidate groups in one parallel column
/// hop (`O(1)` upper-bound bailout + exact uncovered support `>= 3.0`), disqualifies every failing
/// group in one shot, picks the strongest survivor, and allocates new single-relation interneurons.

use std::cmp::Ordering;

use rustc_hash::FxHashMap;

use super::types::Group;
use crate::dictionary::{Function, Relation};
use crate::storage::{NeuronFacts, Thalamus};
use crate::types::*;

impl Thalamus {
    /// Pick the single best surviving group whose uncovered historical support is `>= 3.0` in one
    /// parallel support hop across `top_a` and `top_b`, pruning all permanently disqualified groups
    /// (and the chosen winner) from `groups` for the rest of the wave.
    ///
    /// Ranked by: (1) highest `standing_count` on the current board, (2) same-channel preference,
    /// (3) highest uncovered `relation_support` across `H` observations, and
    /// (4) deterministic older-neuron tie-break.
    pub(crate) fn pick_create_winner(&self, groups: &mut Vec<Group>) -> Option<Relation> {

        // Sort descending by `(standing_count, same_channel, older_relation)` and score all groups in 1 hop.
        groups.sort_by(Self::compare_group_priority);
        let supports = self.measure_create_groups_supports(groups);

        // Select the strongest valid group in the highest qualifying tier while disqualifying `< 3.0` groups.
        let (winner_index, mut disqualified) = self.select_create_winner(groups, &supports);
        let winner = winner_index.map(|index| {
            disqualified[index] = true;
            groups[index].relation.clone()
        });
        Self::retain_surviving_groups(groups, &disqualified);
        winner
    }

    /// Compare two standing edge groups in descending creation priority order:
    /// (1) highest `standing_count`, (2) same-channel preference, and (3) older relation first.
    fn compare_group_priority(a: &Group, b: &Group) -> Ordering {

        // Sort higher standing count and same-channel groups first, breaking ties by older relation.
        b.edge_ids
            .len()
            .cmp(&a.edge_ids.len())
            .then_with(|| b.same_channel.cmp(&a.same_channel))
            .then_with(|| Self::compare_relation_age(&a.relation, &b.relation))
    }

    /// Deterministic allocation-order comparator: older neurons (lower `NeuronId`s) sort first,
    /// then earlier phases/laps, then full structural order.
    fn compare_relation_age(a: &Relation, b: &Relation) -> Ordering {

        // Compare by sorted top neuron pair first, then top frames and full stacks/offset.
        let (top_a, top_b) = (a.top_a(), a.top_b());
        let (other_a, other_b) = (b.top_a(), b.top_b());
        let pair_a = (top_a.neuron_id.min(top_b.neuron_id), top_a.neuron_id.max(top_b.neuron_id));
        let pair_b = (other_a.neuron_id.min(other_b.neuron_id), other_a.neuron_id.max(other_b.neuron_id));
        (pair_a, top_a, top_b, &a.end_a, &a.end_b, &a.offset)
            .cmp(&(pair_b, other_a, other_b, &b.end_a, &b.end_b, &b.offset))
    }

    /// Dispatch uncovered `>= 3.0` support queries for every group in `groups` across `top_a` and `top_b`
    /// in one parallel `dispatch_read`, returning `max(support_a, support_b)` per group.
    fn measure_create_groups_supports(&self, groups: &[Group]) -> Vec<Option<f32>> {

        // Build reversed relations once for `top_b` and dispatch both sides in one parallel hop.
        let reversed: Vec<Relation> = groups.iter().map(|group| group.relation.reversed()).collect();
        let tasks = self.group_create_support_queries(groups, &reversed);
        let batches = self.dispatch_read(tasks, |neuron, queries| neuron.measure_uncovered_relations(&queries, 3.0));

        // Combine side A and side B passing supports via `max`.
        let mut supports: Vec<Option<f32>> = vec![None; groups.len()];
        for (group_index, side_support) in batches.into_iter().flatten() {
            let merged = supports[group_index].map_or(side_support, |existing| existing.max(side_support));
            supports[group_index] = Some(merged);
        }
        supports
    }

    /// Group forward (`top_a`) and reversed (`top_b`) uncovered-support queries for `groups` by target neuron.
    fn group_create_support_queries<'a>(
        &self,
        groups: &'a [Group],
        reversed: &'a [Relation],
    ) -> Vec<(NeuronId, Vec<(usize, &'a Relation)>)> {

        // Bucket both sides per target neuron so each owning column evaluates its neuron once.
        let mut tasks: Vec<(NeuronId, Vec<(usize, &'a Relation)>)> = Vec::new();
        let mut slots: FxHashMap<NeuronId, usize> = FxHashMap::default();
        for (group_index, group) in groups.iter().enumerate() {
            self.enqueue_create_support_query(&mut tasks, &mut slots, group_index, &group.relation);
            self.enqueue_create_support_query(&mut tasks, &mut slots, group_index, &reversed[group_index]);
        }
        tasks
    }

    /// Append one uncovered-support query into `relation.top_a`'s task bucket when that neuron exists.
    fn enqueue_create_support_query<'a>(
        &self,
        tasks: &mut Vec<(NeuronId, Vec<(usize, &'a Relation)>)>,
        slots: &mut FxHashMap<NeuronId, usize>,
        group_index: usize,
        relation: &'a Relation,
    ) {

        // Skip missing neurons (their support is zero) and bucket existing ones by `NeuronId`.
        let target_id = relation.top_a().neuron_id;
        if self.neuron(target_id).is_none() { return; }
        let query = (group_index, relation);
        if let Some(&slot) = slots.get(&target_id) {
            tasks[slot].1.push(query);
            return;
        }
        slots.insert(target_id, tasks.len());
        tasks.push((target_id, vec![query]));
    }

    /// Scan sorted `groups` and precomputed `supports` to pick the highest-priority valid winner
    /// while marking all permanently disqualified groups (`support < 3.0` or already in a function).
    fn select_create_winner(&self, groups: &[Group], supports: &[Option<f32>]) -> (Option<usize>, Vec<bool>) {

        // Disqualify every `< 3.0` group across all tiers and pick the strongest unique group in the top qualifying tier.
        let mut disqualified = vec![false; groups.len()];
        let mut best: Option<(usize, usize, f32, bool)> = None;
        for (index, group) in groups.iter().enumerate() {
            let Some(support) = supports[index] else {
                disqualified[index] = true;
                continue;
            };
            if Self::is_beaten_by_best(&best, group, support) { continue; }
            if self.any_function_holds_exact(&group.relation) || self.holds_stripped_self_relation(&group.relation) {
                disqualified[index] = true;
                continue;
            }
            best = Some((index, group.edge_ids.len(), support, group.same_channel));
        }
        (best.map(|(winner_index, _, _, _)| winner_index), disqualified)
    }

    /// True when `best` already sits in a strictly higher priority tier or has equal/higher support.
    #[inline]
    fn is_beaten_by_best(best: &Option<(usize, usize, f32, bool)>, group: &Group, support: f32) -> bool {

        // A lower `(standing_count, same_channel)` tier or non-improving support cannot beat `best`.
        let Some(&(_, best_count, best_support, best_same)) = best.as_ref() else { return false; };
        let lower_tier = group.edge_ids.len() < best_count || (best_same && !group.same_channel);
        lower_tier || support <= best_support + FLOAT_EPS
    }

    /// Whether `relation` joins two Calls of one advancing cycle that already holds `relation` stripped of those Calls.
    fn holds_stripped_self_relation(&self, relation: &Relation) -> bool {

        // Require both top ends to be lifted Calls of the same advancing-cycle interneuron.
        let interneuron_id = relation.top_a().neuron_id;
        if interneuron_id != relation.top_b().neuron_id || relation.end_a.len() < 2 || relation.end_b.len() < 2 {
            return false;
        }
        let is_cycle = self.def_of(interneuron_id).map_or(false, |function| function.is_advancing_cycle());
        if !is_cycle { return false; }

        // Strip the outer cycle Call frame from both ends and check whether the cycle already holds it.
        let mut stripped = relation.clone();
        stripped.end_a.pop();
        stripped.end_b.pop();
        self.neuron(interneuron_id)
            .map_or(false, |neuron| neuron.holds_matching_relation(&stripped))
    }

    /// Drop every group whose index is flagged in `disqualified` while keeping survivor order.
    fn retain_surviving_groups(groups: &mut Vec<Group>, disqualified: &[bool]) {

        // Retain surviving groups in place using a single pass index counter.
        let mut index = 0usize;
        groups.retain(|_| {
            let keep = !disqualified[index];
            index += 1;
            keep
        });
    }

    /// Allocate a brand-new interneuron holding a single-relation `Function` for `relation`
    /// and register its `function_index` and `used_by` indexes inside `Thalamus`.
    pub(crate) fn create_single_relation_function(&mut self, mut relation: Relation, h: usize) -> NeuronId {

        // Allocate the neuron and detect whether a non-zero offset between identical stacks forms a 1-phase self-cycle.
        let new_interneuron_id = self.allocate_interneuron_slot(h);
        let is_self_cycle = relation.end_a == relation.end_b && !relation.offset.is_zero();

        // Install the single-relation function on the new neuron and register its reverse indexes.
        if let Some(neuron) = self.neuron_mut(new_interneuron_id) {
            relation.relation_id = neuron.alloc_relation_id();
            let p0 = neuron.alloc_phase_id();
            let p1 = if is_self_cycle { None } else { Some(neuron.alloc_phase_id()) };
            neuron.function = Some(Function::new_single(relation, p0, p1));
        }
        self.register_interneuron_indexes(new_interneuron_id);
        new_interneuron_id
    }

    /// Allocate one living interneuron in `Thalamus`.
    pub(crate) fn allocate_interneuron_slot(&mut self, h: usize) -> NeuronId {

        // Register a fresh living interneuron with empty dimension/channel metadata and history depth `h`.
        let facts = NeuronFacts {
            kind: NeuronKind::Inter,
            neuron_dimension: None,
            bucket: 0,
            channel: None,
            alive: true,
        };
        self.allocate_neuron(facts, h)
    }
}
