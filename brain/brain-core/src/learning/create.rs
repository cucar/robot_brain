/// Learning `Create` waves and interneuron slot allocation.

use std::cmp::Ordering;

use rustc_hash::{FxHashMap, FxHashSet};

use super::types::Group;
use crate::board::{ActivationState, Edge};
use crate::brain::Brain;
use crate::dictionary::{FuncDef, FuncRelation};
use crate::recognition::{elect_fits, find_and_fit};
use crate::storage::NeuronFacts;
use crate::types::*;

impl Brain {
    // ────────────────────────── Learning: Create Waves ───────────────────────

    /// Create new single-relation interneurons in waves from remaining strong uncovered edges.
    ///
    /// Each wave creates peer functions one at a time on edges from earlier waves (blocking new
    /// Calls created in the same wave from being wrapped until the next wave), then repeats for
    /// higher-level functions whose newly lifted edges now reach uncovered support `>= 3`.
    pub(super) fn create_functions(&mut self) -> usize {

        // Run creation waves until a wave adds no new functions or `MAX_WAVES` is reached.
        let mut waves_run = 0usize;
        for _wave in 0..MAX_WAVES {
            if !self.run_create_wave() {
                break;
            }
            waves_run += 1;
        }
        waves_run
    }

    /// Run a single creation wave: repeatedly pick the best uncovered standing relation with
    /// uncovered support `>= 3`, allocate a 1-relation interneuron for it, and immediately cover it
    /// on the board before picking the next peer. Returns `true` if at least one function was added.
    fn run_create_wave(&mut self) -> bool {

        // Track Calls elected in this wave so they are not wrapped until the next wave.
        let mut created_in_wave: FxHashSet<ActivationId> = FxHashSet::default();
        loop {
            if self.alive >= self.max_neurons {
                break;
            }

            // Group standing uncovered board edges (excluding Calls created in this wave) by structure.
            let groups = self.collect_standing_edge_groups(&created_in_wave);

            // Pick the single strongest candidate whose historical uncovered support is at least 3.
            let Some(relation_template) = self.pick_strongest_group(groups) else {
                break;
            };

            // Allocate a new 1-relation interneuron and immediately cover its matching board edges.
            let new_interneuron_id = self.create_single_relation_interneuron(relation_template.clone());
            let elected = self.recognize_new_interneuron(new_interneuron_id, &relation_template);
            debug_assert!(!elected.is_empty(), "newly created interneuron must cover its standing edge");

            // Record the new function and mark its Calls so they aren't wrapped until the next wave.
            self.last_stats.added += 1;
            created_in_wave.extend(elected);
        }
        !created_in_wave.is_empty()
    }

    /// Whether both top endpoints of an edge belong to the same declared channel.
    fn has_same_channel(&self, neuron_a_id: NeuronId, neuron_b_id: NeuronId) -> bool {

        // Compare the declared channels of both top neurons from `Registry`.
        match (
            self.thalamus.registry.get(neuron_a_id).and_then(|facts| facts.channel),
            self.thalamus.registry.get(neuron_b_id).and_then(|facts| facts.channel),
        ) {
            (Some(channel_a), Some(channel_b)) => channel_a == channel_b,
            _ => false,
        }
    }

    /// Build a zero-ID structural `FuncRelation` directly from an active board `Edge` without cloning.
    fn build_relation_from_edge(edge: &Edge) -> FuncRelation {

        // Convert each activation stack into its corresponding `NeuronState` stack.
        FuncRelation {
            relation_id: 0,
            offset: edge.offset.clone(),
            end_a: edge.a_stack.iter().map(ActivationState::to_neuron_state).collect(),
            end_b: edge.b_stack.iter().map(ActivationState::to_neuron_state).collect(),
        }
    }

    /// Group all uncovered standing board edges (whose endpoints are not in `excluded_activation_ids`)
    /// by exact structural `FuncRelation` (`relation_id == 0`), deferring listener uniqueness checks
    /// until `pick_strongest_group` filters by O(1) `edge_index` upper bounds.
    fn collect_standing_edge_groups(&self, excluded_activation_ids: &FxHashSet<ActivationId>) -> Vec<Group> {

        // Tally `(standing_count, same_channel)` keyed directly by exact structural `FuncRelation`.
        let mut groups: FxHashMap<FuncRelation, (usize, bool)> = FxHashMap::default();
        for edge in self.board.edges.values() {
            let top_a = edge.top_a();
            let top_b = edge.top_b();
            let (Some(activation_a), Some(activation_b)) = (
                self.board.activation(top_a.activation_id),
                self.board.activation(top_b.activation_id),
            ) else {
                continue;
            };
            if excluded_activation_ids.contains(&activation_a.id)
                || excluded_activation_ids.contains(&activation_b.id)
                || activation_a.covered_by.is_some()
                || activation_b.covered_by.is_some()
            {
                continue;
            }
            let relation = Self::build_relation_from_edge(edge);
            groups
                .entry(relation)
                .and_modify(|(count, _)| *count += 1)
                .or_insert_with(|| (1, self.has_same_channel(top_a.neuron_id, top_b.neuron_id)));
        }

        // Convert the deduplicated map into `Group` records without cloning `FuncRelation`.
        groups
            .into_iter()
            .map(|(relation, (standing_count, same_channel))| Group {
                relation,
                standing_count,
                same_channel,
            })
            .collect()
    }

    /// Deterministic allocation-order comparator: older neurons (lower `NeuronId`s) sort first,
    /// then earlier phases/laps, then full structural order.
    fn compare_relation_age(a: &FuncRelation, b: &FuncRelation) -> Ordering {

        // Compare by sorted top neuron pair first, then top frames and full stacks/offset.
        let (top_a, top_b) = (a.top_a(), a.top_b());
        let (other_a, other_b) = (b.top_a(), b.top_b());
        let pair_a = (top_a.neuron_id.min(top_b.neuron_id), top_a.neuron_id.max(top_b.neuron_id));
        let pair_b = (other_a.neuron_id.min(other_b.neuron_id), other_a.neuron_id.max(other_b.neuron_id));
        (pair_a, top_a, top_b, &a.end_a, &a.end_b, &a.offset)
            .cmp(&(pair_b, other_a, other_b, &b.end_a, &b.end_b, &b.offset))
    }

    /// Compare two standing edge groups in descending creation priority order:
    /// (1) highest `standing_count`, (2) same-channel preference when enabled, and (3) older relation first.
    fn compare_group_priority(&self, a: &Group, b: &Group) -> Ordering {

        // Sort higher standing count and same-channel groups first, breaking ties by older relation.
        let same_a = self.same_channel_tiebreak && a.same_channel;
        let same_b = self.same_channel_tiebreak && b.same_channel;
        b.standing_count
            .cmp(&a.standing_count)
            .then_with(|| same_b.cmp(&same_a))
            .then_with(|| Self::compare_relation_age(&a.relation, &b.relation))
    }

    /// Whether `group` sits in a strictly lower `(standing_count, same_channel)` tier than the current winner.
    fn is_lower_priority_tier(&self, group: &Group, best_count: usize, best_same_channel: bool) -> bool {
        group.standing_count < best_count
            || (self.same_channel_tiebreak && best_same_channel && !group.same_channel)
    }

    /// Pick the single best candidate group whose uncovered historical support is `>= 3`.
    ///
    /// Ranked by: (1) highest `standing_count` on the current board, (2) same-channel preference
    /// when enabled, (3) highest uncovered `relation_support` across `H` observations, and
    /// (4) deterministic older-neuron tie-break.
    fn pick_strongest_group(&self, mut groups: Vec<Group>) -> Option<FuncRelation> {

        // Sort descending by `(standing_count, same_channel, older_relation)` so we stop once a lower tier is reached.
        groups.sort_by(|a, b| self.compare_group_priority(a, b));
        let mut best: Option<(FuncRelation, usize, f32, bool)> = None;

        // Evaluate groups in priority order, pruning via O(1) `edge_index` upper bounds before listener/history checks.
        for group in groups {
            let lower_tier = best
                .as_ref()
                .is_some_and(|(_, best_count, _, best_same)| self.is_lower_priority_tier(&group, *best_count, *best_same));
            if lower_tier {
                break;
            }
            let upper_bound = self.thalamus.uncovered_support_upper_bound(&group.relation) as f32;
            let bound_qualifies = match &best {
                Some((_, _, best_support, _)) => upper_bound > *best_support + FLOAT_EPS,
                None => upper_bound >= 3.0 - FLOAT_EPS,
            };
            if !bound_qualifies {
                continue;
            }
            if self.any_listener_holds_exact(&group.relation) || self.holds_stripped_self_relation(&group.relation) {
                continue;
            }
            let min_support = best
                .as_ref()
                .map_or(3.0, |(_, _, best_support, _)| *best_support + 2.0 * FLOAT_EPS);
            let Some(support) = self.thalamus.uncovered_relation_support_at_least(&group.relation, min_support) else {
                continue;
            };
            let is_better = best
                .as_ref()
                .map_or(true, |(_, _, best_support, _)| support > *best_support + FLOAT_EPS);
            if is_better {
                best = Some((group.relation, group.standing_count, support, group.same_channel));
            }
        }
        best.map(|(relation, _, _, _)| relation)
    }

    /// Allocate a brand-new interneuron holding a single-relation `FuncDef` for `relation`
    /// and register its `listeners` and `used_by` indexes in `Thalamus`.
    fn create_single_relation_interneuron(&mut self, mut relation: FuncRelation) -> NeuronId {

        // Allocate the slot and detect whether a non-zero offset between identical stacks forms a 1-bead self-cycle.
        let new_interneuron_id = self.allocate_interneuron_slot();
        let is_self_cycle = relation.end_a == relation.end_b && !relation.offset.is_zero();

        // Install the single-relation definition on the new neuron and register its indexes in `Thalamus`.
        if let Some(neuron) = self.thalamus.neuron_mut(new_interneuron_id) {
            relation.relation_id = neuron.alloc_relation_id();
            let p0 = neuron.alloc_phase_id();
            let p1 = if is_self_cycle { None } else { Some(neuron.alloc_phase_id()) };
            neuron.def = Some(FuncDef::new_single(relation, p0, p1));
        }
        self.thalamus.register_interneuron_indexes(new_interneuron_id);
        new_interneuron_id
    }

    /// Collect IDs of active board edges whose top neurons and offset match `relation` in either orientation.
    fn matching_board_edge_ids(&self, relation: &FuncRelation) -> Vec<EdgeId> {

        // Precompute the hard top-neuron and offset gate in both orientations.
        let neuron_a_id = relation.top_a().neuron_id;
        let neuron_b_id = relation.top_b().neuron_id;
        let negated_offset = relation.offset.negated();
        let mut edge_ids = Vec::new();

        // Keep only standing edges that can pass `match_oriented` in forward or reversed orientation.
        for edge in self.board.edges.values() {
            let top_a_id = edge.top_a().neuron_id;
            let top_b_id = edge.top_b().neuron_id;
            let matches_forward =
                top_a_id == neuron_a_id && top_b_id == neuron_b_id && edge.offset == relation.offset;
            let matches_reverse =
                top_a_id == neuron_b_id && top_b_id == neuron_a_id && edge.offset == negated_offset;
            if matches_forward || matches_reverse {
                edge_ids.push(edge.id);
            }
        }
        edge_ids
    }

    /// Immediately fit and elect a newly created interneuron across its matching active board edges.
    fn recognize_new_interneuron(&mut self, interneuron_id: NeuronId, relation: &FuncRelation) -> Vec<ActivationId> {

        // Narrow probing to board edges matching the new interneuron's top-neuron and offset gate.
        let matching_edge_ids = self.matching_board_edge_ids(relation);
        let fits = find_and_fit(&self.thalamus, &self.board, &matching_edge_ids, Some(interneuron_id));
        elect_fits(
            &mut self.thalamus,
            &mut self.board,
            fits,
            self.frame_no,
            self.learning,
            self.same_channel_tiebreak,
            None,
        )
    }

    /// Helper to allocate one interneuron slot in `Thalamus` and bump `self.alive`.
    pub(crate) fn allocate_interneuron_slot(&mut self) -> NeuronId {
        let facts = NeuronFacts {
            kind: NeuronKind::Inter,
            neuron_dimension: None,
            bucket: 0,
            channel: None,
            alive: true,
        };
        let id = self.thalamus.allocate_neuron(facts, self.h);
        self.alive += 1;
        id
    }

    /// Whether `relation` joins two Calls of one advancing cycle that already holds `relation` stripped of those Calls.
    fn holds_stripped_self_relation(&self, relation: &FuncRelation) -> bool {

        // Require both top ends to be lifted Calls of the same advancing-cycle interneuron.
        let interneuron_id = relation.top_a().neuron_id;
        if interneuron_id != relation.top_b().neuron_id || relation.end_a.len() < 2 || relation.end_b.len() < 2 {
            return false;
        }
        let is_cycle = self.thalamus.def_of(interneuron_id).map_or(false, |def| def.is_advancing_cycle());
        if !is_cycle {
            return false;
        }

        // Strip the outer cycle Call frame from both ends and check whether the cycle already holds it.
        let mut stripped = relation.clone();
        stripped.end_a.pop();
        stripped.end_b.pop();
        self.thalamus.neuron(interneuron_id).map_or(false, |neuron| neuron.holds_matching_relation(&stripped))
    }
}
