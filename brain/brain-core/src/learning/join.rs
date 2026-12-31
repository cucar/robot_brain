/// Learning Update Pass 4 — Thread `Join`:
/// Extends recognized open-thread functions by one outside relation at either open end (via
/// `Neuron.edge_index` O(1)-pruned partitions) or closes them into cycles via self-neighbor or
/// absorbed closing edges passing cycle-closing guards.
///
/// Parallel 1-hop flow across `Region -> Column`:
/// - Hop 1 (`score_join_candidates_batch`): each living recognized open-thread interneuron evaluates
///   eligibility, collects outside/absorbed candidates, and scores all candidates locally inside its
///   own column, returning only positive-gain candidates.
/// - Filter & Commit: checks `used_by` ancestors and `function_index` uniqueness only for the rare
///   interneurons with positive-gain survivors, installs the first winning Join in candidate order,
///   and returns so `Brain` can refresh and recognize it on `Board`.

use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};

use super::types::{JoinCandidate, JoinCollectionContext, JoinEligibility, JoinNeuronScan};
use crate::board::Edge;
use crate::core::{EdgeSnapshot, NeuronStack, Offset};
use crate::dictionary::{Function, Relation};
use crate::storage::{BoardMatchRefresh, IndexDelta, Neuron, Observation, Thalamus};
use crate::types::*;

/// Per-neuron task payload for committing a `Join` winner + its `index_deltas` in 1 op.
struct JoinCommitTask {
    winner: Option<JoinCandidate>,
    index_deltas: Vec<IndexDelta>,
}

/// Per-neuron task payload for fallback `Join` depth-2 ancestor + `function_index` lookup.
struct JoinLookupTask<'a> {
    read_used_by: bool,
    index_queries: Vec<(usize, usize, NeuronId, &'a Offset)>,
}

impl Thalamus {
    /// Install the first winning Thread `Join` directly from Op 1 + Op 2's precomputed `join_scans`,
    /// `depth2_used_by`, and `index_hits` (1 op when no uniqueness collision; zero direct neuron access).
    pub(crate) fn run_join_step_from_plan(
        &mut self,
        join_scans: Vec<JoinNeuronScan>,
        depth2_used_by: &FxHashMap<NeuronId, Vec<NeuronId>>,
        index_hits: &FxHashMap<(usize, usize), Vec<NeuronId>>,
        join_candidates: &[NeuronId],
        board_edges: &[&Edge],
    ) -> Option<(usize, NeuronId, BoardMatchRefresh)> {

        // Select and commit the first valid winner across `join_scans`, then return next cursor and refresh.
        if join_scans.is_empty() { return None; }
        let (interneuron_id, refresh) =
            self.select_and_commit_join_winner(&join_scans, depth2_used_by, index_hits, board_edges)?;
        let next_cursor = join_candidates.binary_search(&interneuron_id).map_or(join_candidates.len(), |pos| pos + 1);
        Some((next_cursor, interneuron_id, refresh))
    }

    /// Scan `candidates[start_cursor..]` in parallel for the next winning Thread `Join`, installing
    /// it in `Thalamus` and returning `(next_cursor, interneuron_id, board_refresh)`.
    pub(crate) fn run_join_step(
        &mut self,
        candidates: &[NeuronId],
        start_cursor: usize,
        board_edges: &[&Edge],
    ) -> Option<(usize, NeuronId, BoardMatchRefresh)> {

        // Op 1: collect and score positive-gain Join survivors locally inside each owning column.
        let slice = candidates.get(start_cursor..)?;
        let scored = self.score_join_candidates_batch(slice);
        if scored.is_empty() { return None; }

        // Op 2: fetch depth-2 `used_by` and `function_index` hits for survivors, then select and commit.
        let offsets: Vec<usize> = scored.iter().map(|&(offset, _)| offset).collect();
        let scans: Vec<JoinNeuronScan> = scored.into_iter().map(|(_, scan)| scan).collect();
        let (depth2_used_by, index_hits) = self.fetch_join_lookup_data(&scans);
        let (interneuron_id, refresh) =
            self.select_and_commit_join_winner(&scans, &depth2_used_by, &index_hits, board_edges)?;
        let pos = scans.iter().position(|scan| scan.interneuron_id == interneuron_id)?;
        Some((start_cursor + offsets[pos] + 1, interneuron_id, refresh))
    }

    /// Op 1: dispatch local Join eligibility, candidate collection, and scoring across living `candidates`.
    fn score_join_candidates_batch(&mut self, candidates: &[NeuronId]) -> Vec<(usize, JoinNeuronScan)> {

        // Build one task per living candidate preserving its slice offset.
        let tasks: Vec<(NeuronId, usize)> = candidates
            .iter()
            .enumerate()
            .filter(|&(_, &interneuron_id)| self.registry.is_alive(interneuron_id))
            .map(|(offset, &interneuron_id)| (interneuron_id, offset))
            .collect();
        self.dispatch(tasks, |neuron, offset| Self::scan_join_neuron(neuron).map(|scan| (offset, scan)))
            .into_iter()
            .flatten()
            .collect()
    }

    /// Collect and locally score all positive-gain `JoinCandidate`s for one open-thread `neuron`
    /// inside its own column, piggybacking its `old_def` and depth-1 `direct_used_by` parents.
    pub(super) fn scan_join_neuron(neuron: &Neuron) -> Option<JoinNeuronScan> {

        // Run local candidate collection and scoring; clone `old_def` and `used_by` only when survivors exist.
        let scored_candidates = Self::score_join_candidates_for_neuron(neuron);
        if scored_candidates.is_empty() { return None; }
        let old_def = neuron.function.as_ref()?.clone();
        let direct_used_by = neuron.used_by_parent_ids();
        Some(JoinNeuronScan { interneuron_id: neuron.id, old_def, direct_used_by, scored_candidates })
    }

    /// Collect and locally score all positive-gain `JoinCandidate`s for one open-thread `neuron`
    /// inside its own column (zero cross-neuron reads).
    pub(super) fn score_join_candidates_for_neuron(neuron: &Neuron) -> Vec<(JoinCandidate, f32)> {

        // Require an open-thread interneuron with at least one recorded Call observation.
        let Some(definition) = neuron.function.as_ref() else { return Vec::new(); };
        if definition.is_cycle || definition.is_empty() || neuron.history.is_empty() { return Vec::new(); }

        // Compute eligibility first so interneurons that cannot achieve positive gain skip candidate collection.
        let eligibility = Self::collect_join_eligibility(neuron, definition);
        let allow_front = Self::can_join_gain_be_positive(eligibility.front_uncovered.len(), eligibility.front_total);
        let allow_back = Self::can_join_gain_be_positive(eligibility.back_uncovered.len(), eligibility.back_total);
        let allow_absorbed = definition.bead_count() >= 3
            && Self::can_join_gain_be_positive(eligibility.both_uncovered_count, eligibility.both_total);
        if !allow_front && !allow_back && !allow_absorbed { return Vec::new(); }

        // Collect all unique structural Join candidates and keep only those with strictly positive local gain.
        let candidates = Self::collect_join_candidates(
            neuron,
            definition,
            &eligibility,
            allow_front,
            allow_back,
            allow_absorbed,
        );
        Self::filter_positive_join_candidates(neuron, definition, &eligibility, candidates)
    }

    /// Score collected `JoinCandidate`s locally on `neuron`, keeping only positive-gain survivors in order.
    fn filter_positive_join_candidates(
        neuron: &Neuron,
        definition: &Function,
        eligibility: &JoinEligibility,
        candidates: Vec<JoinCandidate>,
    ) -> Vec<(JoinCandidate, f32)> {

        // Score every structural candidate locally via `edge_index` or `observation.absorbed`.
        let mut positive = Vec::new();
        for candidate in candidates {
            let Some(gain) = Self::score_join_candidate_local(neuron, definition, eligibility, &candidate) else {
                continue;
            };
            positive.push((candidate, gain));
        }
        positive
    }

    /// Precompute front, back, and combined observation eligibility counts and uncovered sets
    /// for scoring `Join` candidates in a single pass over `neuron.history`.
    fn collect_join_eligibility(neuron: &Neuron, definition: &Function) -> JoinEligibility {

        // Identify the front and back end relation IDs and initialize accumulators.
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
            }
            else {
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

    /// Record one observation's eligibility for an end relation, incrementing `total` and tracking
    /// `observation_id` in `uncovered` when the observation is not covered by a parent.
    fn record_eligible_observation(
        is_eligible: bool,
        is_uncovered: bool,
        observation_id: ObservationId,
        total: &mut usize,
        uncovered: &mut FxHashSet<ObservationId>,
    ) {

        // Ignore observations that predate this end relation.
        if !is_eligible { return; }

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

    /// Collect unique structural `Join` candidates locally from `neuron`:
    /// - Outside candidates directly from O(1)-pruned uncovered `neuron.edge_index` partitions (sorted
    ///   back into chronological `(observation_id, edge_pos)` order for exact tie-breaking).
    /// - Absorbed cycle-closing candidates from uncovered rows in `neuron.history`.
    fn collect_join_candidates(
        neuron: &Neuron,
        definition: &Function,
        eligibility: &JoinEligibility,
        allow_front: bool,
        allow_back: bool,
        allow_absorbed: bool,
    ) -> Vec<JoinCandidate> {

        // Precompute end metadata and thread offset sum once.
        let mut context = JoinCollectionContext {
            interneuron_id: neuron.id,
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
            seen_keys: FxHashSet::default(),
            candidates: Vec::new(),
        };

        // Collect outside refs from O(1)-pruned `edge_index` partitions, then emit candidates chronologically.
        let edge_refs = if allow_front || allow_back {
            Self::collect_promising_outside_edges(neuron, &context, eligibility)
        }
        else {
            Vec::new()
        };
        if allow_absorbed {
            Self::collect_interleaved_join_candidates(neuron, &edge_refs, &mut context);
        }
        else {
            Self::collect_outside_candidates_from_refs(neuron, &edge_refs, &mut context);
        }
        context.candidates
    }

    /// Gather `(observation_id, edge_pos)` references from uncovered `neuron.edge_index` partitions
    /// whose O(1) entry count can mathematically achieve positive Join gain, sorted chronologically.
    fn collect_promising_outside_edges(
        neuron: &Neuron,
        context: &JoinCollectionContext,
        eligibility: &JoinEligibility,
    ) -> Vec<(ObservationId, usize)> {

        // Prune partitions in O(1) before opening any observation or building any `Relation`.
        let mut edge_refs: Vec<(ObservationId, usize)> = Vec::new();
        for ((covered_by, phase_a, top_b_neuron_id, offset), index_data) in &neuron.edge_index {
            if covered_by.is_some() { continue; }
            let direct_entries = index_data.entries().len();
            let back_ok = Self::partition_can_win_end(
                neuron,
                context.interneuron_id,
                context.allow_back && *phase_a == context.back_phase,
                context.back_phase,
                context.front_neuron_id,
                *top_b_neuron_id,
                offset,
                direct_entries,
                eligibility.back_uncovered.len(),
                eligibility.back_total,
            );
            let front_ok = Self::partition_can_win_end(
                neuron,
                context.interneuron_id,
                context.allow_front && *phase_a == context.front_phase,
                context.front_phase,
                context.back_neuron_id,
                *top_b_neuron_id,
                offset,
                direct_entries,
                eligibility.front_uncovered.len(),
                eligibility.front_total,
            );
            if !back_ok && !front_ok { continue; }
            Self::append_partition_edge_positions(neuron, index_data.entries(), &mut edge_refs);
        }

        // Sort chronologically by `(observation_id, edge_pos)` so candidate tie-breaking matches history order.
        edge_refs.sort_unstable();
        edge_refs.dedup();
        edge_refs
    }

    /// True when an uncovered `edge_index` partition (plus its cycle-closing partner partition, if any)
    /// has enough entries to mathematically reach positive Join gain on one thread end.
    #[allow(clippy::too_many_arguments)]
    fn partition_can_win_end(
        neuron: &Neuron,
        interneuron_id: NeuronId,
        enabled: bool,
        attach_phase: PhaseId,
        other_end_neuron_id: NeuronId,
        top_b_neuron_id: NeuronId,
        offset: &Offset,
        direct_entries: usize,
        eligible_uncovered_len: usize,
        eligible_total: usize,
    ) -> bool {

        // Skip ends whose own eligibility already ruled out positive gain or whose phase does not match.
        if !enabled { return false; }

        // Account for the partner partition when direct and self-neighbor entries can merge on cycle closing.
        let partner_neuron = if top_b_neuron_id == interneuron_id && other_end_neuron_id != interneuron_id {
            Some(other_end_neuron_id)
        }
        else if top_b_neuron_id == other_end_neuron_id && other_end_neuron_id != interneuron_id {
            Some(interneuron_id)
        }
        else {
            None
        };
        let partner_entries = partner_neuron.map_or(0, |partner_id| {
            neuron
                .edge_index
                .get(&(None, attach_phase, partner_id, offset.clone()))
                .map_or(0, |data| data.entries().len())
        });
        let max_hits = (direct_entries + partner_entries).min(eligible_uncovered_len);
        Self::can_join_gain_be_positive(max_hits, eligible_total)
    }

    /// Resolve each `(observation_id, edge_id)` in a surviving partition into `(observation_id, edge_pos)`.
    fn append_partition_edge_positions(
        neuron: &Neuron,
        entries: &VecDeque<(ObservationId, EdgeId, bool)>,
        out: &mut Vec<(ObservationId, usize)>,
    ) {

        // Locate each surviving indexed edge inside its observation's edge list.
        for &(observation_id, edge_id, _) in entries {
            let Some(observation) = neuron.find_observation(observation_id) else { continue; };
            let Some(edge_pos) = observation.edges.iter().position(|edge| edge.edge_id == edge_id) else {
                continue;
            };
            out.push((observation_id, edge_pos));
        }
    }

    /// Materialize unique outside `JoinCandidate`s from chronologically sorted `(observation_id, edge_pos)` refs.
    fn collect_outside_candidates_from_refs(
        neuron: &Neuron,
        edge_refs: &[(ObservationId, usize)],
        context: &mut JoinCollectionContext,
    ) {

        // Inspect each surviving edge snapshot in chronological order.
        for &(observation_id, edge_pos) in edge_refs {
            let Some(observation) = neuron.find_observation(observation_id) else { continue; };
            Self::collect_outside_join_candidate_from_edge(context, &observation.edges[edge_pos]);
        }
    }

    /// Inspect a single outside `EdgeSnapshot` on an uncovered observation and record any valid `JoinCandidate`.
    fn collect_outside_join_candidate_from_edge(context: &mut JoinCollectionContext, snapshot: &EdgeSnapshot) {

        // Require a lifted near stack belonging to `context.interneuron_id` at an eligible end phase.
        let Some(&top_a) = snapshot.end_a.last() else { return; };
        if top_a.neuron_id != context.interneuron_id || snapshot.end_a.len() < 2 { return; }
        let matches_back = context.allow_back && top_a.phase_id == context.back_phase;
        let matches_front = context.allow_front && top_a.phase_id == context.front_phase;
        if !matches_back && !matches_front { return; }

        // Dispatch adjacent Calls of the same interneuron to self-neighbor cycle closing.
        let Some(&top_b) = snapshot.end_b.last() else { return; };
        let stripped_a = &snapshot.end_a[..snapshot.end_a.len() - 1];
        if top_b.neuron_id == context.interneuron_id {
            Self::collect_self_neighbor_join_candidate(context, snapshot, top_a, top_b, stripped_a);
            return;
        }

        // Reject far stacks containing `interneuron_id` deeper (ancestor checks run after Hop 1).
        if snapshot.end_b.iter().any(|frame| frame.neuron_id == context.interneuron_id) { return; }

        // Propose back-end and/or front-end Join candidates for this external neighbor edge.
        if matches_back {
            Self::collect_external_join_candidate(context, snapshot, stripped_a, top_b.neuron_id, true);
        }
        if matches_front {
            Self::collect_external_join_candidate(context, snapshot, stripped_a, top_b.neuron_id, false);
        }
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
        if snapshot.offset.is_zero() || snapshot.end_b.len() < 2 { return; }
        let stripped_b = &snapshot.end_b[..snapshot.end_b.len() - 1];
        if stripped_b.iter().any(|frame| frame.neuron_id == context.interneuron_id) { return; }

        // Determine orientation (`back -> front` or reversed `front -> back`) and build the closing relation.
        let near_neuron = stripped_a.last().unwrap().neuron_id;
        let far_neuron = stripped_b.last().unwrap().neuron_id;
        let is_back_to_front = context.allow_back
            && top_a.phase_id == context.back_phase
            && top_b.phase_id == context.front_phase
            && near_neuron == context.back_neuron_id
            && far_neuron == context.front_neuron_id;
        let is_front_to_back = !is_back_to_front
            && context.allow_front
            && top_a.phase_id == context.front_phase
            && top_b.phase_id == context.back_phase
            && near_neuron == context.front_neuron_id
            && far_neuron == context.back_neuron_id;
        if !is_back_to_front && !is_front_to_back { return; }

        // Reject zero-net-offset cycles and record the oriented closing relation.
        let (offset, end_a, end_b) = if is_back_to_front {
            (snapshot.offset.clone(), stripped_a, stripped_b)
        }
        else {
            (snapshot.offset.negated(), stripped_b, stripped_a)
        };
        if context.thread_offset_sum.plus(&offset).is_zero() { return; }
        let relation = Relation {
            relation_id: 0,
            offset,
            end_a: NeuronStack::from_slice(end_a),
            end_b: NeuronStack::from_slice(end_b),
        };
        Self::record_join_candidate(
            context,
            JoinCandidate {
                relation,
                at_back: is_back_to_front,
                closes_cycle: true,
                is_absorbed: false,
                external_neighbor_id: None,
            },
        );
    }

    /// Propose a back-end (`back -> neighbor`) or front-end (`neighbor -> front`) `JoinCandidate`
    /// from an external outside edge.
    fn collect_external_join_candidate(
        context: &mut JoinCollectionContext,
        snapshot: &EdgeSnapshot,
        stripped_a: &[NeuronState],
        far_neuron_id: NeuronId,
        at_back: bool,
    ) {

        // Require the stripped near stack to match the thread end's top neuron.
        let expected_neuron_id = if at_back { context.back_neuron_id } else { context.front_neuron_id };
        if stripped_a.last().unwrap().neuron_id != expected_neuron_id { return; }

        // Orient the relation along the thread (`back -> neighbor` or `neighbor -> front`).
        let relation = if at_back {
            Relation {
                relation_id: 0,
                offset: snapshot.offset.clone(),
                end_a: NeuronStack::from_slice(stripped_a),
                end_b: snapshot.end_b.clone(),
            }
        }
        else {
            Relation {
                relation_id: 0,
                offset: snapshot.offset.negated(),
                end_a: snapshot.end_b.clone(),
                end_b: NeuronStack::from_slice(stripped_a),
            }
        };

        // Check whether attaching this external relation closes a non-zero-offset advancing cycle.
        let closes_cycle = !relation.offset.is_zero()
            && *relation.end_a.last().unwrap() == context.back_top_frame
            && *relation.end_b.last().unwrap() == context.front_top_frame
            && !context.thread_offset_sum.plus(&relation.offset).is_zero();
        Self::record_join_candidate(
            context,
            JoinCandidate {
                relation,
                at_back,
                closes_cycle,
                is_absorbed: false,
                external_neighbor_id: Some(far_neuron_id),
            },
        );
    }

    /// Interleave surviving outside `edge_refs` and uncovered `row.absorbed` edges in chronological
    /// `observation_id` order (outside edges before absorbed edges within each row) for exact tie-breaking.
    fn collect_interleaved_join_candidates(
        neuron: &Neuron,
        edge_refs: &[(ObservationId, usize)],
        context: &mut JoinCollectionContext,
    ) {

        // Advance `outside_cursor` alongside `neuron.history` (both strictly ascending in `observation_id`).
        let mut outside_cursor = 0usize;
        for row in &neuron.history {
            if row.covered_by.is_some() { continue; }
            outside_cursor = Self::emit_outside_refs_for_row(row, edge_refs, outside_cursor, context);
            Self::collect_absorbed_join_candidates_for_row(context, &row.absorbed);
        }
    }

    /// Emit all outside `edge_refs` belonging to `row` starting from `cursor`, returning the next cursor.
    fn emit_outside_refs_for_row(
        row: &Observation,
        edge_refs: &[(ObservationId, usize)],
        mut cursor: usize,
        context: &mut JoinCollectionContext,
    ) -> usize {

        // Skip any refs predating `row.id` and emit every ref matching `row.id` in original `edges` order.
        while cursor < edge_refs.len() && edge_refs[cursor].0 <= row.id {
            let (observation_id, edge_pos) = edge_refs[cursor];
            if observation_id == row.id {
                Self::collect_outside_join_candidate_from_edge(context, &row.edges[edge_pos]);
            }
            cursor += 1;
        }
        cursor
    }

    /// Collect absorbed cycle-closing `Join` candidates from one uncovered observation.
    fn collect_absorbed_join_candidates_for_row(context: &mut JoinCollectionContext, absorbed: &[EdgeSnapshot]) {

        // Inspect each absorbed edge snapshot recorded on this observation.
        for snapshot in absorbed {
            Self::collect_absorbed_join_candidate_from_edge(context, snapshot);
        }
    }

    /// Propose an absorbed cycle-closing `JoinCandidate` from a single absorbed internal edge
    /// connecting `back_phase` and `front_phase` of `context.interneuron_id`.
    fn collect_absorbed_join_candidate_from_edge(context: &mut JoinCollectionContext, snapshot: &EdgeSnapshot) {

        // Require a non-zero offset and both ends lifted under `context.interneuron_id`.
        if snapshot.offset.is_zero() || snapshot.end_a.len() < 2 || snapshot.end_b.len() < 2 { return; }
        let (Some(top_a), Some(top_b)) = (snapshot.end_a.last(), snapshot.end_b.last()) else { return; };
        if top_a.neuron_id != context.interneuron_id || top_b.neuron_id != context.interneuron_id { return; }

        // Orient the stripped relation `back -> front` when the two ends match `back_phase` and `front_phase`.
        let stripped_a = &snapshot.end_a[..snapshot.end_a.len() - 1];
        let stripped_b = &snapshot.end_b[..snapshot.end_b.len() - 1];
        let relation = if top_a.phase_id == context.back_phase && top_b.phase_id == context.front_phase {
            Relation {
                relation_id: 0,
                offset: snapshot.offset.clone(),
                end_a: NeuronStack::from_slice(stripped_a),
                end_b: NeuronStack::from_slice(stripped_b),
            }
        }
        else if top_b.phase_id == context.back_phase && top_a.phase_id == context.front_phase {
            Relation {
                relation_id: 0,
                offset: snapshot.offset.negated(),
                end_a: NeuronStack::from_slice(stripped_b),
                end_b: NeuronStack::from_slice(stripped_a),
            }
        }
        else {
            return;
        };

        // Deduplicate and record the absorbed cycle-closing candidate.
        Self::record_join_candidate(
            context,
            JoinCandidate {
                relation,
                at_back: true,
                closes_cycle: true,
                is_absorbed: true,
                external_neighbor_id: None,
            },
        );
    }

    /// Deduplicate `candidate` in O(1) via `context.seen_keys` and append it if not already in `definition`.
    fn record_join_candidate(context: &mut JoinCollectionContext, candidate: JoinCandidate) {

        // Deduplicate structurally by `(at_back, closes_cycle, is_absorbed, relation)` before checking `definition.relations`.
        let key = (candidate.at_back, candidate.closes_cycle, candidate.is_absorbed, candidate.relation.clone());
        if !context.seen_keys.insert(key) { return; }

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

    /// Score one `JoinCandidate` locally (`gain = with - without - 1.0 > 0`) on `neuron`, using
    /// `neuron.edge_index` for outside candidates and `neuron.history` absorbed edges for closed-shape cycles.
    fn score_join_candidate_local(
        neuron: &Neuron,
        def: &Function,
        eligibility: &JoinEligibility,
        candidate: &JoinCandidate,
    ) -> Option<f32> {

        // Absorbed closed-shape cycle candidates live in `observation.absorbed`, not `edge_index`.
        if candidate.is_absorbed {
            return Self::score_absorbed_join_local(neuron, def, candidate);
        }

        // Select the attachment phase and precomputed eligibility for the candidate's end.
        let p_front = *def.phases.front().unwrap();
        let p_back = *def.phases.back().unwrap();
        let (attach_phase, other_phase, eligible_total, eligible_uncovered) = if candidate.at_back {
            (p_back, p_front, eligibility.back_total, &eligibility.back_uncovered)
        }
        else {
            (p_front, p_back, eligibility.front_total, &eligibility.front_uncovered)
        };

        // Score through `neuron.edge_index` locally inside the owning column.
        neuron.score_outside_join(
            &candidate.relation,
            attach_phase,
            other_phase,
            candidate.at_back,
            candidate.closes_cycle,
            eligible_total,
            eligible_uncovered,
        )
    }

    /// Score an absorbed cycle-closing `JoinCandidate` locally over eligible observations in `neuron.history`.
    fn score_absorbed_join_local(
        neuron: &Neuron,
        def: &Function,
        candidate: &JoinCandidate,
    ) -> Option<f32> {

        // Gather end phases, relation IDs, and running score accumulators.
        let p_front = *def.phases.front().unwrap();
        let p_back = *def.phases.back().unwrap();
        let front_relation_id = def.relations.front().unwrap().relation_id;
        let back_relation_id = def.relations.back().unwrap().relation_id;
        let mut with = 0.0f32;
        let mut without = 0.0f32;
        let mut seen_edge_ids: FxHashSet<EdgeId> = FxHashSet::default();

        // Score only Calls where both thread ends already existed in `def`.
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
            let best_hit = Self::best_absorbed_join_hit(neuron.id, p_front, p_back, row, candidate, &seen_edge_ids);
            if let Some((gain, edge_id)) = best_hit {
                seen_edge_ids.insert(edge_id);
                with += gain;
            }
            else {
                without += 1.0;
            }
        }

        // Compute net Join gain (`with - without - 1`) and reject non-positive candidates.
        let gain = with - without - 1.0;
        if gain <= FLOAT_EPS { return None; }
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
            if seen_edge_ids.contains(&snap.edge_id) { continue; }
            let (Some(ta), Some(tb)) = (snap.end_a.last(), snap.end_b.last()) else { continue; };
            if ta.neuron_id != interneuron_id || tb.neuron_id != interneuron_id || snap.end_a.len() < 2 || snap.end_b.len() < 2 {
                continue;
            }
            let sa = &snap.end_a[..snap.end_a.len() - 1];
            let sb = &snap.end_b[..snap.end_b.len() - 1];
            let err_opt = if ta.phase_id == p_back && tb.phase_id == p_front {
                candidate.relation.match_oriented(sa, sb, &snap.offset)
            }
            else if tb.phase_id == p_back && ta.phase_id == p_front {
                candidate.relation.match_oriented(sb, sa, &snap.offset.negated())
            }
            else {
                None
            };
            let Some(err) = err_opt else { continue; };
            let gain = 1.0 - err;
            if best_hit.map_or(true, |(best_gain, _)| gain > best_gain) {
                best_hit = Some((gain, snap.edge_id));
            }
        }
        best_hit
    }

    /// Fetch depth-2 `used_by` and `function_index` hits for fallback `Join` scans in 1 parallel op.
    fn fetch_join_lookup_data(
        &mut self,
        scans: &[JoinNeuronScan],
    ) -> (FxHashMap<NeuronId, Vec<NeuronId>>, FxHashMap<(usize, usize), Vec<NeuronId>>) {

        // Precompute negated offsets so reversed `function_index` lookups borrow cleanly.
        let negated: Vec<Vec<Offset>> = scans
            .iter()
            .map(|scan| scan.scored_candidates.iter().map(|(c, _)| c.relation.offset.negated()).collect())
            .collect();
        let tasks = self.group_join_lookup_tasks(scans, &negated);
        let outputs = self.dispatch(tasks, |neuron, task| {
            let parents = task.read_used_by.then(|| neuron.used_by_parent_ids());
            let hits = Self::run_join_neuron_index_queries(neuron, &task.index_queries);
            (neuron.id, parents, hits)
        });
        Self::unpack_join_lookup_outputs(outputs)
    }

    /// Bucket depth-2 `used_by` and candidate `function_index` lookups by target neuron ID.
    fn group_join_lookup_tasks<'a>(
        &self,
        scans: &'a [JoinNeuronScan],
        negated: &'a [Vec<Offset>],
    ) -> Vec<(NeuronId, JoinLookupTask<'a>)> {

        // Queue direct parents and both ends of every candidate relation onto their target neuron buckets.
        let mut tasks = Vec::new();
        let mut index_of = FxHashMap::default();
        for (scan_idx, scan) in scans.iter().enumerate() {
            self.enqueue_join_lookup_parents(&scan.direct_used_by, &mut tasks, &mut index_of);
            self.enqueue_join_lookup_queries(scan_idx, scan, &negated[scan_idx], &mut tasks, &mut index_of);
        }
        tasks
    }

    /// Flag direct parents in `direct_used_by` to read their `used_by` parent lists.
    fn enqueue_join_lookup_parents<'a>(
        &self,
        direct_used_by: &[NeuronId],
        tasks: &mut Vec<(NeuronId, JoinLookupTask<'a>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Request `used_by` on each direct parent neuron.
        for &parent_id in direct_used_by {
            if let Some(bucket) = self.get_or_insert_join_lookup_task(parent_id, tasks, index_of) {
                bucket.read_used_by = true;
            }
        }
    }

    /// Enqueue forward and reversed `function_index` lookups for all candidates of `scan`.
    fn enqueue_join_lookup_queries<'a>(
        &self,
        scan_idx: usize,
        scan: &'a JoinNeuronScan,
        negated_offsets: &'a [Offset],
        tasks: &mut Vec<(NeuronId, JoinLookupTask<'a>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) {

        // Queue both orientations for every candidate relation.
        for (cand_idx, (candidate, _)) in scan.scored_candidates.iter().enumerate() {
            let a = candidate.relation.top_a().neuron_id;
            let b = candidate.relation.top_b().neuron_id;
            if let Some(bucket) = self.get_or_insert_join_lookup_task(a, tasks, index_of) {
                bucket.index_queries.push((scan_idx, cand_idx, b, &candidate.relation.offset));
            }
            if let Some(bucket) = self.get_or_insert_join_lookup_task(b, tasks, index_of) {
                bucket.index_queries.push((scan_idx, cand_idx, a, &negated_offsets[cand_idx]));
            }
        }
    }

    /// Return a mutable reference to `target_id`'s `JoinLookupTask`, inserting one if missing.
    fn get_or_insert_join_lookup_task<'a, 'b>(
        &self,
        target_id: NeuronId,
        tasks: &'b mut Vec<(NeuronId, JoinLookupTask<'a>)>,
        index_of: &mut FxHashMap<NeuronId, usize>,
    ) -> Option<&'b mut JoinLookupTask<'a>> {

        // Skip missing neurons and look up or push `target_id`'s bucket.
        if !self.registry.contains(target_id) { return None; }
        let pos = if let Some(&existing) = index_of.get(&target_id) {
            existing
        }
        else {
            let new_pos = tasks.len();
            index_of.insert(target_id, new_pos);
            tasks.push((target_id, JoinLookupTask { read_used_by: false, index_queries: Vec::new() }));
            new_pos
        };
        Some(&mut tasks[pos].1)
    }

    /// Evaluate batched `function_index` lookups on `neuron`, keeping non-empty hits.
    fn run_join_neuron_index_queries(
        neuron: &Neuron,
        queries: &[(usize, usize, NeuronId, &Offset)],
    ) -> Vec<(usize, usize, Vec<NeuronId>)> {

        // Look up each `(neighbor, offset)` in `neuron.function_index`.
        let mut hits = Vec::new();
        for &(scan_idx, cand_idx, neighbor_id, offset) in queries {
            let list = neuron.lookup_function_index(neighbor_id, offset);
            if !list.is_empty() {
                hits.push((scan_idx, cand_idx, list));
            }
        }
        hits
    }

    /// Unpack fallback `Join` lookup outputs into `(depth2_used_by, index_hits)`.
    fn unpack_join_lookup_outputs(
        outputs: Vec<(NeuronId, Option<Vec<NeuronId>>, Vec<(usize, usize, Vec<NeuronId>)>)>,
    ) -> (FxHashMap<NeuronId, Vec<NeuronId>>, FxHashMap<(usize, usize), Vec<NeuronId>>) {

        // File `used_by` lists and merge `function_index` hits across both orientations.
        let mut depth2_used_by = FxHashMap::default();
        let mut index_hits: FxHashMap<(usize, usize), Vec<NeuronId>> = FxHashMap::default();
        for (neuron_id, parents, hits) in outputs {
            if let Some(list) = parents {
                depth2_used_by.insert(neuron_id, list);
            }
            Self::append_join_index_hits(hits, &mut index_hits);
        }
        (depth2_used_by, index_hits)
    }

    /// Append one neuron's `(scan_idx, cand_idx, hits)` entries into `index_hits`.
    fn append_join_index_hits(
        hits: Vec<(usize, usize, Vec<NeuronId>)>,
        index_hits: &mut FxHashMap<(usize, usize), Vec<NeuronId>>,
    ) {

        // Merge indexed interneuron IDs under `(scan_idx, cand_idx)`.
        for (scan_idx, cand_idx, list) in hits {
            index_hits.entry((scan_idx, cand_idx)).or_default().extend(list);
        }
    }

    /// Pick the first winning interneuron across `scans` using parallel ancestor expansion and batched
    /// uniqueness verification, then commit its winning relation + `index_deltas` + `board_edges` in 1 op.
    fn select_and_commit_join_winner(
        &mut self,
        scans: &[JoinNeuronScan],
        depth2_used_by: &FxHashMap<NeuronId, Vec<NeuronId>>,
        index_hits: &FxHashMap<(usize, usize), Vec<NeuronId>>,
        board_edges: &[&Edge],
    ) -> Option<(NeuronId, BoardMatchRefresh)> {

        // Expand ancestors past depth 2 only when needed (0 ops on ~99% of Joins).
        let ancestors_by_scan = self.build_join_ancestor_sets(scans, depth2_used_by);

        // Verify uniqueness in 1 batched op only for surviving non-ancestor candidates with `function_index` hits.
        let duplicates = self.verify_join_duplicates(scans, &ancestors_by_scan, index_hits);

        // Pick the first scan with a valid winning candidate and commit it in 1 combined op.
        for (scan_idx, scan) in scans.iter().enumerate() {
            let Some(winner) = Self::pick_best_valid_join(scan_idx, scan, &ancestors_by_scan[scan_idx], &duplicates) else {
                continue;
            };
            let refresh = self.commit_join_winner(scan.interneuron_id, &scan.old_def, winner, board_edges);
            return Some((scan.interneuron_id, refresh));
        }
        None
    }

    /// Build full transitive `used_by` ancestor sets for every scan needing external-neighbor checks,
    /// using batched BFS `dispatch` only when ancestor depth exceeds 2.
    fn build_join_ancestor_sets(
        &mut self,
        scans: &[JoinNeuronScan],
        depth2_used_by: &FxHashMap<NeuronId, Vec<NeuronId>>,
    ) -> Vec<FxHashSet<NeuronId>> {

        // Seed depth-1 and depth-2 ancestors from Op 1 and Op 2, then expand any deeper frontier via BFS.
        let mut expanded_map = depth2_used_by.clone();
        let mut frontier = Self::collect_initial_join_ancestor_frontier(scans, &expanded_map);
        while !frontier.is_empty() {
            let tasks: Vec<(NeuronId, ())> = frontier
                .iter()
                .copied()
                .filter(|&id| self.registry.is_alive(id))
                .map(|id| (id, ()))
                .collect();
            let batches = self.dispatch(tasks, |neuron, _| (neuron.id, neuron.used_by_parent_ids()));
            frontier = Self::advance_ancestor_bfs(batches, &mut expanded_map);
        }
        scans
            .iter()
            .map(|scan| Self::materialize_scan_ancestors(scan, &expanded_map))
            .collect()
    }

    /// Collect depth-2 parent IDs that are not yet present in `expanded_map` for scans with external candidates.
    fn collect_initial_join_ancestor_frontier(
        scans: &[JoinNeuronScan],
        expanded_map: &FxHashMap<NeuronId, Vec<NeuronId>>,
    ) -> Vec<NeuronId> {

        // Only scans that have an external candidate and non-empty `direct_used_by` need deeper expansion.
        let mut frontier = Vec::new();
        for scan in scans {
            if !scan.scored_candidates.iter().any(|(c, _)| c.external_neighbor_id.is_some()) { continue; }
            Self::push_unexpanded_depth2(&scan.direct_used_by, expanded_map, &mut frontier);
        }
        frontier.sort_unstable();
        frontier.dedup();
        frontier
    }

    /// Collect any parent in `expanded_map[p]` (for `p ∈ direct_used_by`) not yet expanded in `expanded_map`.
    fn push_unexpanded_depth2(
        direct_used_by: &[NeuronId],
        expanded_map: &FxHashMap<NeuronId, Vec<NeuronId>>,
        frontier: &mut Vec<NeuronId>,
    ) {

        // Push every depth-2 parent that has not yet been queried for its own `used_by`.
        for &parent_id in direct_used_by {
            let Some(grandparents) = expanded_map.get(&parent_id) else { continue; };
            frontier.extend(grandparents.iter().copied().filter(|gp| !expanded_map.contains_key(gp)));
        }
    }

    /// Record one BFS wave of `(neuron_id, parents)` into `expanded_map` and return the next unexpanded frontier.
    fn advance_ancestor_bfs(
        batches: Vec<(NeuronId, Vec<NeuronId>)>,
        expanded_map: &mut FxHashMap<NeuronId, Vec<NeuronId>>,
    ) -> Vec<NeuronId> {

        // Insert fetched parent lists first, then collect any newly discovered unexpanded IDs.
        let mut next = Vec::new();
        for (neuron_id, parents) in batches {
            next.extend(parents.iter().copied());
            expanded_map.insert(neuron_id, parents);
        }
        next.retain(|id| !expanded_map.contains_key(id));
        next.sort_unstable();
        next.dedup();
        next
    }

    /// Walk `expanded_map` from `scan.direct_used_by` to build `scan`'s complete transitive ancestor set.
    fn materialize_scan_ancestors(
        scan: &JoinNeuronScan,
        expanded_map: &FxHashMap<NeuronId, Vec<NeuronId>>,
    ) -> FxHashSet<NeuronId> {

        // Skip building an ancestor set when no external candidate exists.
        if !scan.scored_candidates.iter().any(|(c, _)| c.external_neighbor_id.is_some()) {
            return FxHashSet::default();
        }
        let mut ancestors: FxHashSet<NeuronId> = scan.direct_used_by.iter().copied().collect();
        let mut stack: Vec<NeuronId> = scan.direct_used_by.clone();
        while let Some(current_id) = stack.pop() {
            let Some(parents) = expanded_map.get(&current_id) else { continue; };
            Self::push_unseen_ancestor_ids(parents, &mut ancestors, &mut stack);
        }
        ancestors
    }

    /// Push unseen parent IDs onto `ancestors` and `stack`.
    fn push_unseen_ancestor_ids(
        parents: &[NeuronId],
        ancestors: &mut FxHashSet<NeuronId>,
        stack: &mut Vec<NeuronId>,
    ) {

        // Deduplicate shared DAG paths via `ancestors.insert`.
        for &parent_id in parents {
            if ancestors.insert(parent_id) {
                stack.push(parent_id);
            }
        }
    }

    /// Verify `holds_matching_relation` in 1 batched op for all non-ancestor Join candidates with `function_index` hits.
    fn verify_join_duplicates(
        &mut self,
        scans: &[JoinNeuronScan],
        ancestors_by_scan: &[FxHashSet<NeuronId>],
        index_hits: &FxHashMap<(usize, usize), Vec<NeuronId>>,
    ) -> FxHashSet<(usize, usize)> {

        // Gather only non-ancestor candidates whose `function_index` returned at least one hit.
        let (keys, checks) = Self::collect_join_uniqueness_checks(scans, ancestors_by_scan, index_hits);
        if checks.is_empty() { return FxHashSet::default(); }
        let matched = self.verify_uniqueness_candidates(&checks);
        keys.into_iter()
            .zip(matched)
            .filter_map(|(key, is_dup)| is_dup.then_some(key))
            .collect()
    }

    /// Collect `(scan_idx, cand_idx)` keys and `(&Relation, &[NeuronId])` slices for uniqueness verification.
    fn collect_join_uniqueness_checks<'a>(
        scans: &'a [JoinNeuronScan],
        ancestors_by_scan: &[FxHashSet<NeuronId>],
        index_hits: &'a FxHashMap<(usize, usize), Vec<NeuronId>>,
    ) -> (Vec<(usize, usize)>, Vec<(&'a Relation, &'a [NeuronId])>) {

        // Walk every scan's candidates and keep only non-ancestor candidates with non-empty `index_hits`.
        let mut keys = Vec::new();
        let mut checks = Vec::new();
        for (scan_idx, scan) in scans.iter().enumerate() {
            Self::append_scan_uniqueness_checks(
                scan_idx,
                scan,
                &ancestors_by_scan[scan_idx],
                index_hits,
                &mut keys,
                &mut checks,
            );
        }
        (keys, checks)
    }

    /// Append uniqueness checks for one scan's non-ancestor candidates with non-empty `index_hits`.
    fn append_scan_uniqueness_checks<'a>(
        scan_idx: usize,
        scan: &'a JoinNeuronScan,
        ancestors: &FxHashSet<NeuronId>,
        index_hits: &'a FxHashMap<(usize, usize), Vec<NeuronId>>,
        keys: &mut Vec<(usize, usize)>,
        checks: &mut Vec<(&'a Relation, &'a [NeuronId])>,
    ) {

        // Skip ancestor-blocked candidates and candidates whose `function_index` had zero hits.
        for (cand_idx, (candidate, _)) in scan.scored_candidates.iter().enumerate() {
            if candidate.external_neighbor_id.is_some_and(|n| ancestors.contains(&n)) { continue; }
            let Some(hits) = index_hits.get(&(scan_idx, cand_idx)) else { continue; };
            if hits.is_empty() { continue; }
            keys.push((scan_idx, cand_idx));
            checks.push((&candidate.relation, hits.as_slice()));
        }
    }

    /// Pick the highest-gain valid winner for `scan` in original chronological tie-break order.
    fn pick_best_valid_join(
        scan_idx: usize,
        scan: &JoinNeuronScan,
        ancestors: &FxHashSet<NeuronId>,
        duplicates: &FxHashSet<(usize, usize)>,
    ) -> Option<JoinCandidate> {

        // Scan candidates in chronological order applying ancestor and duplicate filters.
        let mut best: Option<(&JoinCandidate, f32)> = None;
        for (cand_idx, (candidate, gain)) in scan.scored_candidates.iter().enumerate() {
            if !Self::join_candidate_beats_best(&best, candidate, *gain) { continue; }
            if candidate.external_neighbor_id.is_some_and(|neighbor| ancestors.contains(&neighbor)) { continue; }
            if duplicates.contains(&(scan_idx, cand_idx)) { continue; }
            best = Some((candidate, *gain));
        }
        best.map(|(winner, _)| winner.clone())
    }

    /// True when `(candidate, gain)` strictly improves on `best` (higher gain, or tied gain closing a cycle).
    #[inline]
    fn join_candidate_beats_best(best: &Option<(&JoinCandidate, f32)>, candidate: &JoinCandidate, gain: f32) -> bool {

        // Any candidate beats `None`; otherwise require strictly higher gain or a cycle-closing tie-break.
        match best {
            None => true,
            Some((best_candidate, best_gain)) => {
                gain > *best_gain + FLOAT_EPS
                    || ((gain - *best_gain).abs() <= FLOAT_EPS
                        && candidate.closes_cycle
                        && !best_candidate.closes_cycle)
            }
        }
    }

    /// Commit `winner` onto `interneuron_id`, match `board_edges`, and apply `index_deltas` in 1 combined op.
    fn commit_join_winner(
        &mut self,
        interneuron_id: NeuronId,
        old_def: &Function,
        winner: JoinCandidate,
        board_edges: &[&Edge],
    ) -> BoardMatchRefresh {

        // Precompute `old_refs` and post-join `preview_def` so `index_deltas` run in the same op as install.
        let old_refs: Vec<NeuronId> = old_def.referenced_neurons().into_iter().map(|(id, _)| id).collect();
        let preview_def = Self::preview_joined_function(old_def, &winner);
        let mut raw_deltas = Vec::new();
        Self::append_function_index_deltas(interneuron_id, &old_refs, Some(&preview_def), &mut raw_deltas);
        let tasks = self.build_join_commit_tasks(interneuron_id, winner, raw_deltas);

        // Execute install + `board_edges` matching + `index_deltas` in one parallel `dispatch` op.
        let outputs = self.dispatch(tasks, |neuron, task| Self::run_join_commit_task(neuron, task, board_edges));
        outputs
            .into_iter()
            .flatten()
            .next()
            .expect("join commit winner returns board refresh")
    }

    /// Build a structural preview of `old_def` with `winner.relation` attached (for exact `index_deltas`).
    fn preview_joined_function(old_def: &Function, winner: &JoinCandidate) -> Function {

        // Clone `old_def` and attach `winner.relation` so `append_function_index_deltas` sees exact refs/edges.
        let mut preview = old_def.clone();
        if winner.closes_cycle || winner.at_back {
            preview.relations.push_back(winner.relation.clone());
        }
        else {
            preview.relations.push_front(winner.relation.clone());
        }
        preview
    }

    /// Combine `winner` install on `interneuron_id` and grouped `index_deltas` into one task list.
    fn build_join_commit_tasks(
        &self,
        interneuron_id: NeuronId,
        winner: JoinCandidate,
        raw_deltas: Vec<(NeuronId, IndexDelta)>,
    ) -> Vec<(NeuronId, JoinCommitTask)> {

        // Group index deltas first, then attach `winner` onto `interneuron_id`'s bucket.
        let grouped = self.group_index_deltas(raw_deltas);
        let mut tasks: Vec<(NeuronId, JoinCommitTask)> = grouped
            .into_iter()
            .map(|(target_id, index_deltas)| (target_id, JoinCommitTask { winner: None, index_deltas }))
            .collect();
        if let Some((_, task)) = tasks.iter_mut().find(|(id, _)| *id == interneuron_id) {
            task.winner = Some(winner);
        }
        else {
            tasks.push((interneuron_id, JoinCommitTask { winner: Some(winner), index_deltas: Vec::new() }));
        }
        tasks
    }

    /// Execute one neuron's `JoinCommitTask` inside its owning column.
    fn run_join_commit_task(
        neuron: &mut Neuron,
        task: JoinCommitTask,
        board_edges: &[&Edge],
    ) -> Option<BoardMatchRefresh> {

        // Apply `index_deltas` first, then install `winner` and match `board_edges` on the winning interneuron.
        if !task.index_deltas.is_empty() {
            neuron.apply_index_deltas(task.index_deltas);
        }
        let winner = task.winner?;
        Self::install_join_winner_on_neuron(neuron, winner);
        let (function, matches) = neuron.refresh_edge_matches(board_edges);
        Some(BoardMatchRefresh { interneuron_id: neuron.id, function, matches })
    }

    /// Append or prepend `winner` onto `neuron.function` (or close its cycle) allocating fresh local IDs.
    fn install_join_winner_on_neuron(neuron: &mut Neuron, winner: JoinCandidate) {

        // Allocate a fresh `RelationId` and attach the relation at the winning end or cycle seam.
        let mut relation = winner.relation;
        relation.relation_id = neuron.alloc_relation_id();
        if winner.closes_cycle {
            let def = neuron.function.as_mut().unwrap();
            def.relations.push_back(relation);
            def.is_cycle = true;
            def.is_closed_shape = winner.is_absorbed;
            return;
        }
        let new_phase = neuron.alloc_phase_id();
        let def = neuron.function.as_mut().unwrap();
        if winner.at_back {
            def.relations.push_back(relation);
            def.phases.push_back(new_phase);
        }
        else {
            def.relations.push_front(relation);
            def.phases.push_front(new_phase);
        }
    }
}
