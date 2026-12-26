/// Learning `Create` waves: `Brain` collects board standing-edge groups and runs immediate
/// recognition, while `Thalamus` batch-filters bounds, picks the strongest survivor, and allocates
/// the new single-relation interneuron.

use std::cmp::Ordering;

use rustc_hash::{FxHashMap, FxHashSet};

use super::types::{Group, WaveGroupOutcome};
use crate::board::Edge;
use crate::brain::Brain;
use crate::dictionary::{Function, Relation};
use crate::storage::{NeuronFacts, Thalamus};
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

    /// Run a single creation wave: collect qualifying standing edge groups once via `Thalamus`, then
    /// repeatedly ask `Thalamus` for the strongest survivor, create the 1-relation interneuron, cover
    /// it on `Board`, and prune newly covered edges. Returns `true` if at least one function was added.
    fn run_create_wave(&mut self) -> bool {

        // Bail out immediately if the neuron budget is already full.
        if self.alive >= self.max_neurons {
            return false;
        }

        // Collect qualifying standing edge groups in one batch bound check and track Calls created in this wave.
        let mut groups = self.collect_wave_candidate_groups();
        let mut created_in_wave: FxHashSet<ActivationId> = FxHashSet::default();

        // Repeatedly pick and instantiate the strongest surviving peer until none remain.
        while !groups.is_empty() && self.alive < self.max_neurons {

            // Ask `Thalamus` for the single strongest surviving group and prune permanently disqualified peers.
            let Some(relation_template) = self.thalamus.pick_create_winner(&mut groups, self.same_channel_tiebreak) else {
                break;
            };

            // Create the new 1-relation interneuron inside `Thalamus` and immediately cover its board edges.
            let new_interneuron_id = self.thalamus.create_single_relation_function(relation_template.clone(), self.h);
            self.alive += 1;
            let elected = self.recognize_new_interneuron(new_interneuron_id, &relation_template);
            debug_assert!(!elected.is_empty(), "newly created interneuron must cover its standing edge");

            // Record the new function, mark its Calls so they aren't wrapped until the next wave, and refresh survivors.
            self.last_stats.added += 1;
            created_in_wave.extend(elected);
            self.remove_covered_edges(&mut groups, &created_in_wave);
        }
        !created_in_wave.is_empty()
    }

    /// Collect all uncovered standing board edges and batch-filter their `edge_index` upper bounds
    /// (`>= 3`) through `Thalamus`, grouping qualifying edges by exact structural `Relation`.
    fn collect_wave_candidate_groups(&self) -> Vec<Group> {

        // Gather all uncovered standing board edges and batch-check their O(1) upper bounds without cloning offsets.
        let candidates = self.collect_uncovered_standing_edges();
        if candidates.is_empty() {
            return Vec::new();
        }
        let qualifies = self.thalamus.filter_create_edge_bounds(&candidates);

        // Group only edges that passed the `>= 3` upper bound into structural `Relation` groups.
        let mut groups: FxHashMap<Relation, (Vec<EdgeId>, bool)> = FxHashMap::default();
        for (index, edge) in candidates.into_iter().enumerate() {
            if !qualifies[index] {
                continue;
            }
            let relation = Self::build_relation_from_edge(edge);
            let same_channel = self.has_same_channel(edge.top_a().neuron_id, edge.top_b().neuron_id);
            groups
                .entry(relation)
                .and_modify(|(edge_ids, _)| edge_ids.push(edge.id))
                .or_insert_with(|| (vec![edge.id], same_channel));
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

    /// Collect every standing board edge whose top endpoints are both alive and uncovered.
    fn collect_uncovered_standing_edges(&self) -> Vec<&Edge> {

        // Scan active board edges once and keep only uncovered pairs.
        let mut edges = Vec::new();
        for edge in self.board.edges.values() {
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
            edges.push(edge);
        }
        edges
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

        // Convert each activation stack into its corresponding `NeuronStack`.
        Relation {
            relation_id: 0,
            offset: edge.offset.clone(),
            end_a: edge.a_stack.to_neuron_stack(),
            end_b: edge.b_stack.to_neuron_stack(),
        }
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

    /// Immediately fit and cover a newly created interneuron across its matching active board edges.
    fn recognize_new_interneuron(&mut self, interneuron_id: NeuronId, relation: &Relation) -> Vec<ActivationId> {

        // Match and apply the new interneuron over all matching active edges on the board.
        let matching_edge_ids = self.matching_board_edge_ids(relation);
        self.recognize_edges(&matching_edge_ids, Some(interneuron_id), None)
    }

    /// Collect active board edge IDs whose top neurons and offset match `relation` in either orientation.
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
}

impl Thalamus {
    // ──────────────────── Thalamus Batch Support for Create ──────────────────

    /// Batch-check which standing edges have an O(1) uncovered `edge_index` upper bound `>= 3`
    /// without cloning offsets.
    pub(crate) fn filter_create_edge_bounds(&self, edges: &[&Edge]) -> Vec<bool> {

        // Evaluate every standing edge's O(1) endpoint upper bound in one coarse call.
        edges
            .iter()
            .map(|edge| {
                let top_a = edge.top_a();
                let top_b = edge.top_b();
                self.uncovered_edge_support_upper_bound(
                    top_a.neuron_id,
                    top_a.phase_id,
                    top_b.neuron_id,
                    top_b.phase_id,
                    &edge.offset,
                ) >= 3
            })
            .collect()
    }

    /// Pick the single best surviving group whose uncovered historical support is `>= 3`, pruning
    /// permanently disqualified groups (and the chosen winner) from `groups` for the rest of the wave.
    ///
    /// Ranked by: (1) highest `standing_count` on the current board, (2) same-channel preference
    /// when enabled, (3) highest uncovered `relation_support` across `H` observations, and
    /// (4) deterministic older-neuron tie-break.
    pub(crate) fn pick_create_winner(
        &self,
        groups: &mut Vec<Group>,
        same_channel_tiebreak: bool,
    ) -> Option<Relation> {

        // Sort descending by `(standing_count, same_channel, older_relation)` so we stop at lower tiers.
        groups.sort_by(|a, b| Self::compare_group_priority(a, b, same_channel_tiebreak));
        let mut disqualified = vec![false; groups.len()];
        let mut best: Option<(usize, usize, f32, bool)> = None;

        // Evaluate groups in priority order, recording permanently disqualified indices.
        for (index, group) in groups.iter().enumerate() {

            // Stop scanning once we enter a strictly lower `(standing_count, same_channel)` tier than `best`.
            let lower_tier = best.as_ref().is_some_and(|&(_, best_count, _, best_same)| {
                Self::is_lower_priority_tier(group, best_count, best_same, same_channel_tiebreak)
            });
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

    /// Compare two standing edge groups in descending creation priority order:
    /// (1) highest `standing_count`, (2) same-channel preference when enabled, and (3) older relation first.
    fn compare_group_priority(a: &Group, b: &Group, same_channel_tiebreak: bool) -> Ordering {

        // Sort higher standing count and same-channel groups first, breaking ties by older relation.
        let same_a = same_channel_tiebreak && a.same_channel;
        let same_b = same_channel_tiebreak && b.same_channel;
        b.edge_ids
            .len()
            .cmp(&a.edge_ids.len())
            .then_with(|| same_b.cmp(&same_a))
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

    /// Whether `group` sits in a strictly lower `(standing_count, same_channel)` tier than the current winner.
    fn is_lower_priority_tier(
        group: &Group,
        best_count: usize,
        best_same_channel: bool,
        same_channel_tiebreak: bool,
    ) -> bool {
        group.edge_ids.len() < best_count
            || (same_channel_tiebreak && best_same_channel && !group.same_channel)
    }

    /// Evaluate one candidate `group` against `best_support`, classifying it as permanently
    /// disqualified for the rest of the wave, skipped for this iteration, or a new winner.
    fn evaluate_wave_group(&self, group: &Group, best_support: Option<f32>) -> WaveGroupOutcome {

        // Permanently disqualify groups whose uncovered `edge_index` upper bound fell below `3`.
        let upper_bound = self.uncovered_support_upper_bound(&group.relation);
        if upper_bound < 3 {
            return WaveGroupOutcome::Disqualified;
        }

        // Skip (without disqualifying) when this group's upper bound cannot beat the current winner.
        if best_support.is_some_and(|best| (upper_bound as f32) <= best + FLOAT_EPS) {
            return WaveGroupOutcome::Skip;
        }

        // Permanently disqualify groups already held by an indexed function or stripped advancing cycle.
        if self.any_function_holds_exact(&group.relation) || self.holds_stripped_self_relation(&group.relation) {
            return WaveGroupOutcome::Disqualified;
        }

        // Evaluate exact uncovered support with early exit; disqualify if it fails the `3.0` minimum.
        let min_support = best_support.map_or(3.0, |best| best + 2.0 * FLOAT_EPS);
        let Some(support) = self.uncovered_relation_support_at_least(&group.relation, min_support) else {
            return if best_support.is_none() {
                WaveGroupOutcome::Disqualified
            }
            else {
                WaveGroupOutcome::Skip
            };
        };

        // Accept this group as the new winner only if its support strictly exceeds `best_support`.
        if best_support.is_some_and(|best| support <= best + FLOAT_EPS) {
            return WaveGroupOutcome::Skip;
        }
        WaveGroupOutcome::Support(support)
    }

    /// Whether `relation` joins two Calls of one advancing cycle that already holds `relation` stripped of those Calls.
    fn holds_stripped_self_relation(&self, relation: &Relation) -> bool {

        // Require both top ends to be lifted Calls of the same advancing-cycle interneuron.
        let interneuron_id = relation.top_a().neuron_id;
        if interneuron_id != relation.top_b().neuron_id || relation.end_a.len() < 2 || relation.end_b.len() < 2 {
            return false;
        }
        let is_cycle = self.def_of(interneuron_id).map_or(false, |function| function.is_advancing_cycle());
        if !is_cycle {
            return false;
        }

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

        // Allocate the slot and detect whether a non-zero offset between identical stacks forms a 1-bead self-cycle.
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

    /// Allocate one living interneuron slot in `Thalamus`.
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
