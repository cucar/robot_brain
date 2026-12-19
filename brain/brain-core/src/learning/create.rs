/// Learning `Create` waves and interneuron slot allocation.

use std::cmp::Ordering;

use rustc_hash::{FxHashMap, FxHashSet};

use super::types::{Group, WaveGroupOutcome};
use crate::board::{ActivationState, Edge};
use crate::brain::Brain;
use crate::dictionary::{FuncDef, Relation};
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

    /// Run a single creation wave: collect qualifying standing edge groups once, then repeatedly
    /// pick the strongest survivor, allocate a 1-relation interneuron, cover it on the board, and
    /// refresh only the remaining survivors. Returns `true` if at least one function was added.
    fn run_create_wave(&mut self) -> bool {

        // Bail out immediately if the neuron budget is already full.
        if self.alive >= self.max_neurons {
            return false;
        }

        // Collect qualifying standing edge groups once and track Calls created during this wave.
        let mut groups = self.collect_wave_candidate_groups();
        let mut created_in_wave: FxHashSet<ActivationId> = FxHashSet::default();

        // Repeatedly pick and instantiate the strongest surviving peer until none remain.
        while !groups.is_empty() && self.alive < self.max_neurons {

            // Pick the single strongest surviving group and prune permanently disqualified peers.
            let Some(relation_template) = self.pick_and_prune_wave_winner(&mut groups) else {
                break;
            };

            // Allocate a new 1-relation interneuron and immediately cover its matching board edges.
            let new_interneuron_id = self.create_single_relation_interneuron(relation_template.clone());
            let elected = self.recognize_new_interneuron(new_interneuron_id, &relation_template);
            debug_assert!(!elected.is_empty(), "newly created interneuron must cover its standing edge");

            // Record the new function, mark its Calls so they aren't wrapped until the next wave, and refresh survivors.
            self.last_stats.added += 1;
            created_in_wave.extend(elected);
            self.remove_covered_edges(&mut groups, &created_in_wave);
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

    /// Build a zero-ID structural `Relation` directly from an active board `Edge` without cloning.
    fn build_relation_from_edge(edge: &Edge) -> Relation {

        // Convert each activation stack into its corresponding `NeuronState` stack.
        Relation {
            relation_id: 0,
            offset: edge.offset.clone(),
            end_a: edge.a_stack.iter().map(ActivationState::to_neuron_state).collect(),
            end_b: edge.b_stack.iter().map(ActivationState::to_neuron_state).collect(),
        }
    }

    /// Group all uncovered standing board edges whose O(1) `edge_index` upper bound is at least `3`
    /// by exact structural `Relation`, skipping `Relation` allocation for edges that cannot qualify.
    fn collect_wave_candidate_groups(&self) -> Vec<Group> {

        // Tally live `(edge_ids, same_channel)` keyed by structural `Relation` for qualifying edges.
        let mut groups: FxHashMap<Relation, (Vec<EdgeId>, bool)> = FxHashMap::default();
        for edge in self.board.edges.values() {

            // Require both top activations to exist and remain uncovered.
            let top_a = edge.top_a();
            let top_b = edge.top_b();
            let (Some(activation_a), Some(activation_b)) = (
                self.board.activation(top_a.activation_id),
                self.board.activation(top_b.activation_id),
            ) else {
                continue;
            };
            if activation_a.covered_by.is_some() || activation_b.covered_by.is_some() {
                continue;
            }

            // Skip edges whose O(1) `edge_index` upper bound is below `3` before allocating `Relation`.
            let upper_bound = self.thalamus.uncovered_edge_support_upper_bound(
                top_a.neuron_id,
                top_a.phase_id,
                top_b.neuron_id,
                top_b.phase_id,
                &edge.offset,
            );
            if upper_bound < 3 {
                continue;
            }

            // Build the structural `Relation` and record `edge.id` under its standing group.
            let relation = Self::build_relation_from_edge(edge);
            groups
                .entry(relation)
                .and_modify(|(edge_ids, _)| edge_ids.push(edge.id))
                .or_insert_with(|| (vec![edge.id], self.has_same_channel(top_a.neuron_id, top_b.neuron_id)));
        }

        // Convert the deduplicated map into `Group` records without cloning `Relation`.
        groups
            .into_iter()
            .map(|(relation, (edge_ids, same_channel))| Group {
                relation,
                edge_ids,
                same_channel,
            })
            .collect()
    }

    /// Whether `edge_id` is still a live uncovered standing edge untouched by `created_in_wave`.
    fn is_edge_uncovered(&self, edge_id: EdgeId, created_in_wave: &FxHashSet<ActivationId>) -> bool {

        // Require the edge and both top activations to still exist on the board.
        let Some(edge) = self.board.edges.get(&edge_id) else {
            return false;
        };
        let top_a = edge.top_a();
        let top_b = edge.top_b();
        let (Some(activation_a), Some(activation_b)) = (
            self.board.activation(top_a.activation_id),
            self.board.activation(top_b.activation_id),
        ) else {
            return false;
        };

        // Confirm neither top activation was created in this wave or covered by a new Call.
        !created_in_wave.contains(&activation_a.id)
            && !created_in_wave.contains(&activation_b.id)
            && activation_a.covered_by.is_none()
            && activation_b.covered_by.is_none()
    }

    /// Prune covered or newly created edges from surviving wave groups and drop any empty groups.
    fn remove_covered_edges(&self, groups: &mut Vec<Group>, created_in_wave: &FxHashSet<ActivationId>) {

        // Retain only still-uncovered standing edges on each group, dropping groups with no edges left.
        groups.retain_mut(|group| {
            group
                .edge_ids
                .retain(|&edge_id| self.is_edge_uncovered(edge_id, created_in_wave));
            !group.edge_ids.is_empty()
        });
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

    /// Compare two standing edge groups in descending creation priority order:
    /// (1) highest `standing_count`, (2) same-channel preference when enabled, and (3) older relation first.
    fn compare_group_priority(&self, a: &Group, b: &Group) -> Ordering {

        // Sort higher standing count and same-channel groups first, breaking ties by older relation.
        let same_a = self.same_channel_tiebreak && a.same_channel;
        let same_b = self.same_channel_tiebreak && b.same_channel;
        b.edge_ids
            .len()
            .cmp(&a.edge_ids.len())
            .then_with(|| same_b.cmp(&same_a))
            .then_with(|| Self::compare_relation_age(&a.relation, &b.relation))
    }

    /// Whether `group` sits in a strictly lower `(standing_count, same_channel)` tier than the current winner.
    fn is_lower_priority_tier(&self, group: &Group, best_count: usize, best_same_channel: bool) -> bool {
        group.edge_ids.len() < best_count
            || (self.same_channel_tiebreak && best_same_channel && !group.same_channel)
    }

    /// Evaluate one candidate `group` against `best_support`, classifying it as permanently
    /// disqualified for the rest of the wave, skipped for this iteration, or a new winner.
    fn evaluate_wave_group(&self, group: &Group, best_support: Option<f32>) -> WaveGroupOutcome {

        // Permanently disqualify groups whose uncovered `edge_index` upper bound fell below `3`.
        let upper_bound = self.thalamus.uncovered_support_upper_bound(&group.relation);
        if upper_bound < 3 {
            return WaveGroupOutcome::Disqualified;
        }

        // Skip (without disqualifying) when this group's upper bound cannot beat the current winner.
        if best_support.is_some_and(|best| (upper_bound as f32) <= best + FLOAT_EPS) {
            return WaveGroupOutcome::Skip;
        }

        // Permanently disqualify groups already held by a listener or stripped advancing cycle.
        if self.any_listener_holds_exact(&group.relation) || self.holds_stripped_self_relation(&group.relation) {
            return WaveGroupOutcome::Disqualified;
        }

        // Evaluate exact uncovered support with early exit; disqualify if it fails the `3.0` minimum.
        let min_support = best_support.map_or(3.0, |best| best + 2.0 * FLOAT_EPS);
        let Some(support) = self.thalamus.uncovered_relation_support_at_least(&group.relation, min_support) else {
            return if best_support.is_none() {
                WaveGroupOutcome::Disqualified
            } else {
                WaveGroupOutcome::Skip
            };
        };

        // Accept this group as the new winner only if its support strictly exceeds `best_support`.
        if best_support.is_some_and(|best| support <= best + FLOAT_EPS) {
            return WaveGroupOutcome::Skip;
        }
        WaveGroupOutcome::Support(support)
    }

    /// Pick the single best surviving group whose uncovered historical support is `>= 3`, pruning
    /// permanently disqualified groups (and the chosen winner) from `groups` for the rest of the wave.
    ///
    /// Ranked by: (1) highest `standing_count` on the current board, (2) same-channel preference
    /// when enabled, (3) highest uncovered `relation_support` across `H` observations, and
    /// (4) deterministic older-neuron tie-break.
    fn pick_and_prune_wave_winner(&self, groups: &mut Vec<Group>) -> Option<Relation> {

        // Sort descending by `(standing_count, same_channel, older_relation)` so we stop at lower tiers.
        groups.sort_by(|a, b| self.compare_group_priority(a, b));
        let mut disqualified = vec![false; groups.len()];
        let mut best: Option<(usize, usize, f32, bool)> = None;

        // Evaluate groups in priority order, recording permanently disqualified indices.
        for (index, group) in groups.iter().enumerate() {

            // Stop scanning once we enter a strictly lower `(standing_count, same_channel)` tier than `best`.
            let lower_tier = best
                .as_ref()
                .is_some_and(|&(_, best_count, _, best_same)| self.is_lower_priority_tier(group, best_count, best_same));
            if lower_tier {
                break;
            }

            // Evaluate this group against the current winner and record disqualifications or improvements.
            let best_support = best.map(|(_, _, support, _)| support);
            match self.evaluate_wave_group(group, best_support) {
                WaveGroupOutcome::Disqualified => disqualified[index] = true,
                WaveGroupOutcome::Skip => {}
                WaveGroupOutcome::Support(support) => {
                    best = Some((index, group.edge_ids.len(), support, group.same_channel));
                }
            }
        }

        // Extract the winning relation and prune all permanently disqualified groups (including the winner).
        let (winner_index, _, _, _) = best?;
        let winner = groups[winner_index].relation.clone();
        disqualified[winner_index] = true;
        Self::retain_surviving_groups(groups, &disqualified);
        Some(winner)
    }

    /// Allocate a brand-new interneuron holding a single-relation `FuncDef` for `relation`
    /// and register its `listeners` and `used_by` indexes in `Thalamus`.
    fn create_single_relation_interneuron(&mut self, mut relation: Relation) -> NeuronId {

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
    fn matching_board_edge_ids(&self, relation: &Relation) -> Vec<EdgeId> {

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
    fn recognize_new_interneuron(&mut self, interneuron_id: NeuronId, relation: &Relation) -> Vec<ActivationId> {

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
    fn holds_stripped_self_relation(&self, relation: &Relation) -> bool {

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
