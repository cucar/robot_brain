/// Learning `Create` waves (`Thalamus` side): batch-filters standing-edge upper bounds, picks the
/// strongest surviving group, and allocates new single-relation interneurons.

use std::cmp::Ordering;

use super::types::{Group, WaveGroupOutcome};
use crate::board::Edge;
use crate::dictionary::{Function, Relation};
use crate::storage::{NeuronFacts, Thalamus};
use crate::types::*;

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
    /// Ranked by: (1) highest `standing_count` on the current board, (2) same-channel preference,
    /// (3) highest uncovered `relation_support` across `H` observations, and
    /// (4) deterministic older-neuron tie-break.
    pub(crate) fn pick_create_winner(&self, groups: &mut Vec<Group>) -> Option<Relation> {

        // Sort descending by `(standing_count, same_channel, older_relation)` so we stop at lower tiers.
        groups.sort_by(Self::compare_group_priority);
        let mut disqualified = vec![false; groups.len()];
        let mut best: Option<(usize, usize, f32, bool)> = None;

        // Evaluate groups in priority order, recording permanently disqualified indices.
        for (index, group) in groups.iter().enumerate() {

            // Stop scanning once we enter a strictly lower `(standing_count, same_channel)` tier than `best`.
            let lower_tier = best.as_ref().is_some_and(|&(_, best_count, _, best_same)| {
                Self::is_lower_priority_tier(group, best_count, best_same)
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
    /// (1) highest `standing_count`, (2) same-channel preference, and (3) older relation first.
    fn compare_group_priority(a: &Group, b: &Group) -> Ordering {

        // TODO: same-channel tie-breaking may be an area of experimentation (e.g., whether cross-channel groups should compete equally).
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

    /// Whether `group` sits in a strictly lower `(standing_count, same_channel)` tier than the current winner.
    fn is_lower_priority_tier(group: &Group, best_count: usize, best_same_channel: bool) -> bool {
        group.edge_ids.len() < best_count || (best_same_channel && !group.same_channel)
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
