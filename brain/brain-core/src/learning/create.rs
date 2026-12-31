/// Learning `Create` waves (`Thalamus` side):
/// - Zero direct neuron access: scores groups via `Neuron::measure_create_queries` (piggybacking
///   `function_index` hits and `holds_stripped_self_relation`), verifies uniqueness in 1 batched op
///   only when `function_index` returned hits, constructs & matches new interneurons locally (0 ops),
///   and fuses post-election `match_edge_relations` with the next wave-step's `Create` support read.

use std::cmp::Ordering;

use rustc_hash::FxHashMap;

use super::types::{CreateGroupReadResult, Group};
use crate::board::Edge;
use crate::dictionary::{Function, Relation};
use crate::storage::{BoardMatchRefresh, IndexDelta, Neuron, NeuronFacts, Thalamus};
use crate::types::*;

/// Per-neuron payload for the fused Op 2 (`match_edge_relations` + next `measure_create_queries`).
struct MatchAndCreateTask<'a> {
    edge_indices: Vec<usize>,
    create_queries: Vec<(usize, &'a Relation, bool)>,
}

impl Thalamus {
    /// Sort `groups` in descending creation priority order before Op 2 or standalone scoring.
    pub(crate) fn sort_create_groups(groups: &mut [Group]) {
        groups.sort_by(Self::compare_group_priority);
    }

    /// Measure uncovered `>= 3.0` supports + `function_index` hits + `holds_stripped_self_relation`
    /// for every group in `groups` in one parallel `dispatch` op (after sorting by priority).
    pub(crate) fn measure_create_wave_groups(&mut self, groups: &mut [Group]) -> Vec<CreateGroupReadResult> {

        // Sort descending by creation priority and score all groups in 1 op.
        Self::sort_create_groups(groups);
        if groups.is_empty() { return Vec::new(); }
        let reversed: Vec<Relation> = groups.iter().map(|group| group.relation.reversed()).collect();
        let tasks = self.group_create_read_tasks(groups, &reversed);
        let batches = self.dispatch(tasks, |neuron, queries| neuron.measure_create_queries(&queries, 3.0));
        let mut results = vec![CreateGroupReadResult::default(); groups.len()];
        Self::merge_create_read_results(batches.into_iter().flatten().collect(), &mut results);
        results
    }

    /// Select the strongest unique group from `groups` + precomputed `results` (running 1 batched
    /// uniqueness op ONLY when passing groups have `function_index` hits), pruning permanently
    /// disqualified groups and the chosen winner from `groups` in place.
    pub(crate) fn pick_create_winner_from_results(
        &mut self,
        groups: &mut Vec<Group>,
        results: &[CreateGroupReadResult],
    ) -> Option<Relation> {

        // Verify `holds_matching_relation` in 1 op only for passing non-stripped groups with `index_hits`.
        let duplicates = self.verify_create_duplicates(groups, results);
        let (winner_index, mut disqualified) = Self::select_create_winner(groups, results, &duplicates);
        let winner = winner_index.map(|index| {
            disqualified[index] = true;
            groups[index].relation.clone()
        });
        Self::retain_surviving_groups(groups, &disqualified);
        winner
    }

    /// Construct a brand-new 1-relation interneuron locally, match `matching_edges` on it (0 ops),
    /// insert it into its owning `Region`, and return `(new_id, board_refresh, raw_index_deltas)`.
    pub(crate) fn create_and_match_single_relation_function(
        &mut self,
        mut relation: Relation,
        h: usize,
        matching_edges: &[&Edge],
    ) -> (NeuronId, BoardMatchRefresh, Vec<(NeuronId, IndexDelta)>) {

        // Build the new neuron and its 1-relation `Function` locally, then match `matching_edges` (0 ops).
        let is_self_cycle = relation.end_a == relation.end_b && !relation.offset.is_zero();
        let mut neuron = Neuron::new(0, h);
        relation.relation_id = neuron.alloc_relation_id();
        let p0 = neuron.alloc_phase_id();
        let p1 = if is_self_cycle { None } else { Some(neuron.alloc_phase_id()) };
        let definition = Function::new_single(relation, p0, p1);
        neuron.function = Some(definition.clone());
        let (arc_function, matches) = neuron.refresh_edge_matches(matching_edges);

        // Insert the pre-populated neuron into `Region` and prepare its reverse `index_deltas`.
        let facts = NeuronFacts {
            kind: NeuronKind::Inter,
            neuron_dimension: None,
            bucket: 0,
            channel: None,
            alive: true,
            has_function: true,
        };
        let new_id = self.insert_prepared_neuron(facts, neuron);
        let mut raw_deltas = Vec::new();
        Self::append_function_index_deltas(new_id, &[], Some(&definition), &mut raw_deltas);
        let refresh = BoardMatchRefresh { interneuron_id: new_id, function: arc_function, matches };
        (new_id, refresh, raw_deltas)
    }

    /// Fused Op 2 for `Create`: match `lifted_edges` against Hop-1 `edge_functions` AND score the
    /// remaining `next_groups` for the next winner in the wave in **one** parallel `dispatch` op.
    pub(crate) fn match_lifted_and_measure_create(
        &mut self,
        lifted_edges: &[&Edge],
        edge_functions: Vec<(usize, Vec<NeuronId>)>,
        next_groups: &mut [Group],
    ) -> (Vec<FunctionMatches>, Vec<CreateGroupReadResult>) {

        // Sort surviving wave groups by priority and build reversed relations for `top_b`.
        Self::sort_create_groups(next_groups);
        let reversed: Vec<Relation> = next_groups.iter().map(|group| group.relation.reversed()).collect();
        let interneuron_queries = self.get_interneuron_queries(edge_functions);
        let tasks = self.group_match_and_create_tasks(interneuron_queries, next_groups, &reversed);
        let mut create_results = vec![CreateGroupReadResult::default(); next_groups.len()];
        if tasks.is_empty() { return (Vec::new(), create_results); }

        // Execute lifted-edge relation matching and next-winner `Create` queries in one parallel op.
        let outputs = self.dispatch(tasks, |neuron, task| {
            let matched = if task.edge_indices.is_empty() {
                None
            }
            else {
                neuron.match_edge_relations(lifted_edges, &task.edge_indices)
            };
            let create_hits = if task.create_queries.is_empty() {
                Vec::new()
            }
            else {
                neuron.measure_create_queries(&task.create_queries, 3.0)
            };
            (matched, create_hits)
        });

        // Preserve deterministic `interneuron_id` order on `FunctionMatches` and merge `Create` results.
        let mut lifted_matches = Vec::new();
        for (matched, create_hits) in outputs {
            if let Some(function_matches) = matched {
                lifted_matches.push(function_matches);
            }
            Self::merge_create_read_results(create_hits, &mut create_results);
        }
        lifted_matches.sort_unstable_by_key(|fm| fm.interneuron_id);
        (lifted_matches, create_results)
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

    /// Group forward (`top_a`) and reversed (`top_b`) `Create` read queries by target neuron.
    fn group_create_read_tasks<'a>(
        &self,
        groups: &'a [Group],
        reversed: &'a [Relation],
    ) -> Vec<(NeuronId, Vec<(usize, &'a Relation, bool)>)> {

        // Check `holds_stripped_self_relation` only on the forward side when `top_a == top_b`.
        let mut tasks: Vec<(NeuronId, Vec<(usize, &'a Relation, bool)>)> = Vec::new();
        let mut index_of: FxHashMap<NeuronId, usize> = FxHashMap::default();
        for (group_index, group) in groups.iter().enumerate() {
            let top_a = group.relation.top_a().neuron_id;
            let top_b = group.relation.top_b().neuron_id;
            self.enqueue_create_read_query(top_a, (group_index, &group.relation, top_a == top_b), &mut tasks, &mut index_of);
            self.enqueue_create_read_query(top_b, (group_index, &reversed[group_index], false), &mut tasks, &mut index_of);
        }
        tasks
    }

    /// Append one oriented `Create` query into `target_id`'s task bucket when allocated.
    fn enqueue_create_read_query<'a>(
        &self,
        target_id: NeuronId,
        query: (usize, &'a Relation, bool),
        tasks: &mut Vec<(NeuronId, Vec<(usize, &'a Relation, bool)>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Skip missing neurons and bucket existing ones by `target_id`.
        if !self.registry.contains(target_id) { return; }
        if let Some(&pos) = index_of.get(&target_id) {
            tasks[pos].1.push(query);
            return;
        }
        index_of.insert(target_id, tasks.len());
        tasks.push((target_id, vec![query]));
    }

    /// Merge `interneuron_queries` (for lifted edges) and `next_groups` `Create` queries into one task list.
    fn group_match_and_create_tasks<'a>(
        &self,
        interneuron_queries: Vec<(NeuronId, Vec<usize>)>,
        next_groups: &'a [Group],
        reversed: &'a [Relation],
    ) -> Vec<(NeuronId, MatchAndCreateTask<'a>)> {

        // Seed buckets with lifted-edge `interneuron_queries`, then attach `next_groups` queries.
        let (mut tasks, mut index_of) = Self::seed_match_and_create_buckets(interneuron_queries);
        for (group_index, group) in next_groups.iter().enumerate() {
            let top_a = group.relation.top_a().neuron_id;
            let top_b = group.relation.top_b().neuron_id;
            self.push_match_and_create_query(top_a, (group_index, &group.relation, top_a == top_b), &mut tasks, &mut index_of);
            self.push_match_and_create_query(top_b, (group_index, &reversed[group_index], false), &mut tasks, &mut index_of);
        }
        tasks
    }

    /// Seed `MatchAndCreateTask` buckets from lifted-edge `interneuron_queries`.
    fn seed_match_and_create_buckets<'a>(
        interneuron_queries: Vec<(NeuronId, Vec<usize>)>,
    ) -> (Vec<(NeuronId, MatchAndCreateTask<'a>)>, FxHashMap<NeuronId, usize>) {

        // Create one bucket per matched interneuron indexed by `NeuronId`.
        let mut tasks = Vec::with_capacity(interneuron_queries.len());
        let mut index_of = FxHashMap::default();
        for (interneuron_id, edge_indices) in interneuron_queries {
            index_of.insert(interneuron_id, tasks.len());
            tasks.push((interneuron_id, MatchAndCreateTask { edge_indices, create_queries: Vec::new() }));
        }
        (tasks, index_of)
    }

    /// Append one `Create` query onto `target_id`'s `MatchAndCreateTask` bucket.
    fn push_match_and_create_query<'a>(
        &self,
        target_id: NeuronId,
        query: (usize, &'a Relation, bool),
        tasks: &mut Vec<(NeuronId, MatchAndCreateTask<'a>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Skip missing neurons and append onto `target_id`'s bucket.
        if !self.registry.contains(target_id) { return; }
        if let Some(&pos) = index_of.get(&target_id) {
            tasks[pos].1.create_queries.push(query);
            return;
        }
        index_of.insert(target_id, tasks.len());
        tasks.push((target_id, MatchAndCreateTask { edge_indices: Vec::new(), create_queries: vec![query] }));
    }

    /// Verify `holds_matching_relation` in 1 batched op only for passing groups with `function_index` hits.
    fn verify_create_duplicates(&mut self, groups: &[Group], results: &[CreateGroupReadResult]) -> Vec<bool> {

        // Collect only passing, non-stripped groups whose `function_index` returned at least one hit.
        let (group_indices, checks) = Self::collect_create_duplicate_checks(groups, results);
        let mut duplicates = vec![false; groups.len()];
        if checks.is_empty() { return duplicates; }
        let matched = self.verify_uniqueness_candidates(&checks);
        for (group_index, is_dup) in group_indices.into_iter().zip(matched) {
            duplicates[group_index] = is_dup;
        }
        duplicates
    }

    /// Collect `(group_indices, uniqueness_checks)` for passing `Create` groups with `function_index` hits.
    fn collect_create_duplicate_checks<'a>(
        groups: &'a [Group],
        results: &'a [CreateGroupReadResult],
    ) -> (Vec<usize>, Vec<(&'a Relation, &'a [NeuronId])>) {

        // Keep only non-stripped groups that passed support and returned at least one candidate hit.
        let mut group_indices = Vec::new();
        let mut checks: Vec<(&Relation, &[NeuronId])> = Vec::new();
        for (index, result) in results.iter().enumerate() {
            if result.support.is_none() || result.stripped_self_dup || result.index_hits.is_empty() { continue; }
            group_indices.push(index);
            checks.push((&groups[index].relation, result.index_hits.as_slice()));
        }
        (group_indices, checks)
    }

    /// Scan sorted `groups` and precomputed `results` to pick the highest-priority valid winner
    /// while marking all permanently disqualified groups (`support < 3.0`, stripped self-dup, or duplicate).
    fn select_create_winner(
        groups: &[Group],
        results: &[CreateGroupReadResult],
        duplicates: &[bool],
    ) -> (Option<usize>, Vec<bool>) {

        // Disqualify every `< 3.0`, stripped-self, or duplicate group and pick the strongest unique winner.
        let mut disqualified = vec![false; groups.len()];
        let mut best: Option<(usize, usize, f32, bool)> = None;
        for (index, group) in groups.iter().enumerate() {
            let Some(support) = results[index].support else {
                disqualified[index] = true;
                continue;
            };
            if Self::is_beaten_by_best(&best, group, support) { continue; }
            if results[index].stripped_self_dup || duplicates[index] {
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
}
