/// Step 4 (`Create`) — wave-batched parallel creation of new 1-relation interneurons:
/// - Op 1 (`measure_create_patterns`): scores all standing `CandidatePattern`s (`uncovered_support >= 3.0`,
///   `function_index` hits, and stripped self-duplicate flags) in 1 parallel op.
/// - Op 2 (`select_disjoint_create_winners`): verifies uniqueness in 1 op ONLY when passing patterns
///   had `function_index` hits, then picks all highest-priority disjoint winners whose `{top_a, top_b}`
///   do not overlap (deferring overlapping patterns cleanly to the next wave for exact post-cover counts).
/// - Local instantiation (`0` ops): constructs, matches, inserts, and elects every disjoint winner on `Board`,
///   clearing stale matches on lifted edges locally (no existing function can name a brand-new `NeuronId`).
/// - Wave flush (`flush_create_wave` — **1 op for ALL winners in the wave**): applies every new neuron's
///   `FunctionIndexUpdate`s and the entire wave's coalesced `ObservationBatch` together in one parallel op.

use std::cmp::Ordering;

use rustc_hash::{FxHashMap, FxHashSet};

use super::types::{CandidatePattern, CreatePatternEvidence};
use crate::board::{Board, Edge};
use crate::dictionary::{Function, Relation};
use crate::storage::{FunctionIndexUpdate, Neuron, NeuronFacts, RecognitionOp, Thalamus};
use crate::types::*;

/// Per-neuron batched workload executed inside the single wave-end `flush_create_wave` op.
struct CreateWaveFlushTask {
    index_updates: Vec<FunctionIndexUpdate>,
    recognition_ops: Vec<RecognitionOp>,
}

impl Thalamus {
    /// Pre-filter Wave 1 `Create` candidates in 1 parallel op across active apex board neurons,
    /// intersecting `Neuron.create_candidate_keys` (`upper_bound >= 3`) against `board` without
    /// scanning unrelated board edges.
    pub(crate) fn find_board_create_candidate_edges(&mut self, board: &Board) -> Vec<EdgeId> {

        // Dispatch across every living neuron currently appearing as a top endpoint on `board`.
        let tasks: Vec<(NeuronId, ())> = board
            .top_neuron_edges
            .keys()
            .copied()
            .filter(|&neuron_id| self.registry.contains(neuron_id))
            .map(|neuron_id| (neuron_id, ()))
            .collect();
        if tasks.is_empty() { return Vec::new(); }
        let batches = self.dispatch(tasks, |neuron, _| neuron.collect_board_create_edge_ids(board));
        let mut edge_ids: Vec<EdgeId> = batches.into_iter().flatten().collect();
        edge_ids.sort_unstable();
        edge_ids.dedup();
        edge_ids
    }

    /// Op 1 of a `Create` wave: measure uncovered `>= 3.0` co-occurrence counts, `function_index` hits,
    /// and stripped self-duplicates across `top_a` and `top_b` for all `patterns` in 1 parallel op.
    pub(crate) fn measure_create_patterns(&mut self, patterns: &[CandidatePattern]) -> Vec<CreatePatternEvidence> {

        // Dispatch all pattern queries in 1 parallel op (only surviving patterns are sorted afterward).
        if patterns.is_empty() { return Vec::new(); }
        let reversed: Vec<Relation> = patterns.iter().map(|pattern| pattern.relation.reversed()).collect();
        let tasks = self.group_create_query_tasks(patterns, &reversed);
        let batches = self.dispatch(tasks, |neuron, queries| neuron.measure_create_queries(&queries, 3.0));
        let mut evidence = vec![CreatePatternEvidence::default(); patterns.len()];
        Self::merge_create_evidence(batches.into_iter().flatten().collect(), &mut evidence);
        evidence
    }

    /// Select all disjoint winning `Relation` templates for this sub-round in exact priority order,
    /// running 1 uniqueness verification op ONLY when passing patterns have `function_index` hits,
    /// and pruning permanently disqualified patterns and chosen winners from `patterns` in place.
    pub(crate) fn select_disjoint_create_winners(
        &mut self,
        patterns: &mut Vec<CandidatePattern>,
        evidence: &[CreatePatternEvidence],
        remaining_budget: usize,
    ) -> Vec<Relation> {

        // Verify uniqueness in 1 batched op only for passing non-stripped patterns with `index_hits`.
        if remaining_budget == 0 || patterns.is_empty() { return Vec::new(); }
        let duplicates = self.verify_create_duplicates(patterns, evidence);

        // Partition patterns into permanently disqualified vs ranked valid survivors.
        let (mut survivors, mut disqualified) =
            Self::collect_valid_create_survivors(patterns, evidence, &duplicates);
        survivors.sort_by(|&(idx_a, sup_a), &(idx_b, sup_b)| {
            Self::compare_survivor_priority(&patterns[idx_a], sup_a, &patterns[idx_b], sup_b)
        });

        // Pick disjoint winners, mark them consumed, and retain only deferred overlapping survivors.
        let winners = Self::pick_disjoint_survivors(patterns, &survivors, remaining_budget, &mut disqualified);
        Self::retain_surviving_patterns(patterns, &disqualified);
        winners
    }

    /// Construct a brand-new 1-relation interneuron locally, match `matching_edges` on it (0 ops),
    /// insert it into its owning `Region`, and return `(new_id, function_matches, raw_index_updates)`.
    pub(crate) fn create_and_match_single_relation_function(
        &mut self,
        mut relation: Relation,
        h: usize,
        matching_edges: &[&Edge],
    ) -> (NeuronId, FunctionMatches, Vec<(NeuronId, FunctionIndexUpdate)>) {

        // Build the new neuron and its 1-relation `Function` locally, then match `matching_edges` (0 ops).
        let is_self_cycle = relation.end_a == relation.end_b && !relation.offset.is_zero();
        let mut neuron = Neuron::new(0, h);
        relation.relation_id = neuron.alloc_relation_id();
        let p0 = neuron.alloc_phase_id();
        let p1 = if is_self_cycle { None } else { Some(neuron.alloc_phase_id()) };
        let definition = Function::new_single(relation, p0, p1);
        neuron.function = Some(definition.clone());
        let (arc_function, matches) = neuron.refresh_edge_matches(matching_edges);

        // Insert the pre-populated neuron into `Region` and collect its `FunctionIndexUpdate`s for the wave flush.
        let facts = NeuronFacts {
            kind: NeuronKind::Inter,
            neuron_dimension: None,
            bucket: 0,
            channel: None,
            alive: true,
            has_function: true,
        };
        let new_id = self.insert_prepared_neuron(facts, neuron);
        let mut raw_updates = Vec::new();
        Self::append_function_index_updates(new_id, &[], Some(&definition), &mut raw_updates);
        let board_matches = FunctionMatches { interneuron_id: new_id, function: arc_function, matches };
        (new_id, board_matches, raw_updates)
    }

    /// Flush ALL newly created neurons' `FunctionIndexUpdate`s and the entire wave's coalesced
    /// `RecognitionOp`s together in **1 single parallel op**, returning newly created `ObservationId`s.
    pub(crate) fn flush_create_wave(
        &mut self,
        raw_index_updates: Vec<(NeuronId, FunctionIndexUpdate)>,
        recognition_ops: Vec<(NeuronId, RecognitionOp)>,
    ) -> Vec<(ActivationId, ObservationId)> {

        // Bucket index updates and recognition ops per touched neuron and execute in 1 parallel op.
        let tasks = self.group_create_wave_flush_tasks(raw_index_updates, recognition_ops);
        if tasks.is_empty() { return Vec::new(); }
        self.dispatch(tasks, |neuron, task| {
            if !task.index_updates.is_empty() {
                neuron.apply_function_index_updates(task.index_updates);
            }
            if task.recognition_ops.is_empty() {
                Vec::new()
            }
            else {
                neuron.apply_recognition_ops(task.recognition_ops)
            }
        })
        .into_iter()
        .flatten()
        .collect()
    }

    /// Bucket `raw_index_updates` and `recognition_ops` into one `CreateWaveFlushTask` per neuron.
    fn group_create_wave_flush_tasks(
        &self,
        raw_index_updates: Vec<(NeuronId, FunctionIndexUpdate)>,
        recognition_ops: Vec<(NeuronId, RecognitionOp)>,
    ) -> Vec<(NeuronId, CreateWaveFlushTask)> {

        // Seed buckets from grouped `FunctionIndexUpdate`s, then attach ordered `RecognitionOp`s.
        let grouped = self.group_function_index_updates(raw_index_updates);
        let mut tasks = Vec::with_capacity(grouped.len());
        let mut index_of: FxHashMap<NeuronId, usize> = FxHashMap::default();
        for (target_id, index_updates) in grouped {
            index_of.insert(target_id, tasks.len());
            tasks.push((target_id, CreateWaveFlushTask { index_updates, recognition_ops: Vec::new() }));
        }
        self.attach_create_flush_ops(recognition_ops, &mut tasks, &mut index_of);
        tasks
    }

    /// Attach ordered `recognition_ops` onto their owning neuron buckets in `tasks`.
    fn attach_create_flush_ops(
        &self,
        recognition_ops: Vec<(NeuronId, RecognitionOp)>,
        tasks: &mut Vec<(NeuronId, CreateWaveFlushTask)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Preserve exact per-neuron operation order inside each bucket.
        for (neuron_id, op) in recognition_ops {
            if let Some(&pos) = index_of.get(&neuron_id) {
                tasks[pos].1.recognition_ops.push(op);
                continue;
            }
            if !self.registry.contains(neuron_id) { continue; }
            index_of.insert(neuron_id, tasks.len());
            tasks.push((
                neuron_id,
                CreateWaveFlushTask { index_updates: Vec::new(), recognition_ops: vec![op] },
            ));
        }
    }

    /// Group forward (`top_a`) and reversed (`top_b`) `Create` queries by target `NeuronId`.
    fn group_create_query_tasks<'a>(
        &self,
        patterns: &'a [CandidatePattern],
        reversed: &'a [Relation],
    ) -> Vec<(NeuronId, Vec<(usize, &'a Relation, bool)>)> {

        // Route both ends of each pattern to its owning column neuron when allocated.
        let mut tasks: Vec<(NeuronId, Vec<(usize, &'a Relation, bool)>)> = Vec::new();
        let mut index_of: FxHashMap<NeuronId, usize> = FxHashMap::default();
        for (pattern_index, pattern) in patterns.iter().enumerate() {
            let top_a = pattern.relation.top_a().neuron_id;
            let top_b = pattern.relation.top_b().neuron_id;
            self.push_create_query(top_a, (pattern_index, &pattern.relation, top_a == top_b), &mut tasks, &mut index_of);
            self.push_create_query(top_b, (pattern_index, &reversed[pattern_index], false), &mut tasks, &mut index_of);
        }
        tasks
    }

    /// Append one `Create` query onto `target_id`'s task bucket.
    fn push_create_query<'a>(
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

    /// Merge per-neuron `Create` measurements (`max` support, union `index_hits`, OR `stripped_self_dup`).
    fn merge_create_evidence(
        results: Vec<(usize, f32, Vec<NeuronId>, bool)>,
        out: &mut [CreatePatternEvidence],
    ) {

        // Combine side A and side B passing supports, uniqueness index hits, and self-strip flags.
        for (pattern_index, side_support, index_hits, stripped_dup) in results {
            let entry = &mut out[pattern_index];
            entry.support = Some(entry.support.map_or(side_support, |existing| existing.max(side_support)));
            entry.index_hits.extend(index_hits);
            entry.stripped_self_dup |= stripped_dup;
        }
    }

    /// Verify `holds_matching_relation` in 1 batched op only for passing patterns with `function_index` hits.
    fn verify_create_duplicates(
        &mut self,
        patterns: &[CandidatePattern],
        evidence: &[CreatePatternEvidence],
    ) -> Vec<bool> {

        // Collect only passing, non-stripped patterns whose `function_index` returned at least one hit.
        let (pattern_indices, checks) = Self::collect_create_duplicate_checks(patterns, evidence);
        let mut duplicates = vec![false; patterns.len()];
        if checks.is_empty() { return duplicates; }
        let matched = self.verify_uniqueness_candidates(&checks);
        for (pattern_index, is_dup) in pattern_indices.into_iter().zip(matched) {
            duplicates[pattern_index] = is_dup;
        }
        duplicates
    }

    /// Collect `(pattern_indices, uniqueness_checks)` for passing `Create` patterns with `function_index` hits.
    fn collect_create_duplicate_checks<'a>(
        patterns: &'a [CandidatePattern],
        evidence: &'a [CreatePatternEvidence],
    ) -> (Vec<usize>, Vec<(&'a Relation, &'a [NeuronId])>) {

        // Keep only non-stripped patterns that passed support and returned at least one candidate hit.
        let mut pattern_indices = Vec::new();
        let mut checks: Vec<(&Relation, &[NeuronId])> = Vec::new();
        for (index, result) in evidence.iter().enumerate() {
            if result.support.is_none() || result.stripped_self_dup || result.index_hits.is_empty() { continue; }
            pattern_indices.push(index);
            checks.push((&patterns[index].relation, result.index_hits.as_slice()));
        }
        (pattern_indices, checks)
    }

    /// Collect `(pattern_index, support)` for valid survivors and flag permanently disqualified patterns.
    fn collect_valid_create_survivors(
        patterns: &[CandidatePattern],
        evidence: &[CreatePatternEvidence],
        duplicates: &[bool],
    ) -> (Vec<(usize, f32)>, Vec<bool>) {

        // Disqualify any pattern failing `< 3.0`, stripped-self, or uniqueness checks.
        let mut survivors = Vec::new();
        let mut disqualified = vec![false; patterns.len()];
        for index in 0..patterns.len() {
            let Some(support) = evidence[index].support else {
                disqualified[index] = true;
                continue;
            };
            if evidence[index].stripped_self_dup || duplicates[index] {
                disqualified[index] = true;
                continue;
            }
            survivors.push((index, support));
        }
        (survivors, disqualified)
    }

    /// Greedily pick non-overlapping winners from sorted `survivors`, marking chosen indices consumed
    /// and deferring any pattern sharing `top_a` or `top_b` with an earlier winner to the next sub-round.
    fn pick_disjoint_survivors(
        patterns: &[CandidatePattern],
        survivors: &[(usize, f32)],
        remaining_budget: usize,
        disqualified: &mut [bool],
    ) -> Vec<Relation> {

        // Track `{top_a, top_b}` of chosen winners so concurrent elections never alter each other's support.
        let mut touched_neurons: FxHashSet<NeuronId> = FxHashSet::default();
        let mut winners = Vec::new();
        for &(index, _) in survivors {
            if winners.len() >= remaining_budget { break; }
            let relation = &patterns[index].relation;
            let top_a = relation.top_a().neuron_id;
            let top_b = relation.top_b().neuron_id;
            if touched_neurons.contains(&top_a) || touched_neurons.contains(&top_b) { continue; }
            touched_neurons.insert(top_a);
            touched_neurons.insert(top_b);
            disqualified[index] = true;
            winners.push(relation.clone());
        }
        winners
    }

    /// Drop every pattern flagged in `disqualified` while preserving survivor order.
    fn retain_surviving_patterns(patterns: &mut Vec<CandidatePattern>, disqualified: &[bool]) {

        // Retain surviving deferred patterns in place using a single pass index counter.
        let mut index = 0usize;
        patterns.retain(|_| {
            let keep = !disqualified[index];
            index += 1;
            keep
        });
    }

    /// Compare two valid survivors in descending priority: `(standing_count, same_channel, support, age)`.
    fn compare_survivor_priority(
        a: &CandidatePattern,
        support_a: f32,
        b: &CandidatePattern,
        support_b: f32,
    ) -> Ordering {

        // Prefer higher standing count, then same channel, then higher support (outside `FLOAT_EPS`), then older relation.
        let tier = b
            .edge_ids
            .len()
            .cmp(&a.edge_ids.len())
            .then_with(|| b.same_channel.cmp(&a.same_channel));
        if tier != Ordering::Equal { return tier; }
        if (support_b - support_a).abs() > FLOAT_EPS {
            return support_b.partial_cmp(&support_a).unwrap_or(Ordering::Equal);
        }
        Self::compare_relation_age(&a.relation, &b.relation)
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
}
