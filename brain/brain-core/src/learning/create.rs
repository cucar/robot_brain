/// Learning `Create` waves and interneuron slot allocation.

use rustc_hash::{FxHashMap, FxHashSet};

use super::types::Group;
use crate::brain::Brain;
use crate::core::Offset;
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
    /// higher-level functions whose newly lifted edges now reach raw strength `>= 3`.
    pub(super) fn create_functions(&mut self) -> usize {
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
    /// raw strength `>= 3`, allocate a 1-relation interneuron for it, and immediately cover it
    /// on the board before picking the next peer. Returns `true` if at least one function was added.
    fn run_create_wave(&mut self) -> bool {
        let mut created_in_wave: FxHashSet<ActivationId> = FxHashSet::default();

        loop {

            // Stop creating once the neuron budget is full.
            if self.alive >= self.max_neurons {
                break;
            }

            // Group standing uncovered board edges (excluding Calls created in this wave) by structure.
            let groups = self.collect_standing_edge_groups(&created_in_wave);

            // Pick the single strongest candidate whose historical uncovered strength is at least 3.
            let Some(relation_template) = self.pick_strongest_group(groups) else {
                break;
            };

            // Allocate a new 1-relation interneuron and register its listeners and back-references.
            let new_interneuron_id = self.create_single_relation_interneuron(relation_template);

            // Immediately fit and elect the new interneuron on the remaining active board.
            let elected = self.recognize_new_interneuron(new_interneuron_id);
            debug_assert!(!elected.is_empty(), "newly created interneuron must cover its standing edge");

            // Record the new function and mark its Calls so they aren't wrapped until the next wave.
            self.last_stats.added += 1;
            created_in_wave.extend(elected);
        }

        !created_in_wave.is_empty()
    }

    /// Group all uncovered standing board edges (whose endpoints are not in `excluded_activation_ids`)
    /// by exact structural relation `(offset, end_a, end_b)`, skipping relations already held by
    /// an existing function or belonging to a self-stripped advancing cycle continuation.
    fn collect_standing_edge_groups(&self, excluded_activation_ids: &FxHashSet<ActivationId>) -> Vec<Group> {
        let mut groups: FxHashMap<(Offset, Vec<NeuronState>, Vec<NeuronState>), Group> = FxHashMap::default();

        for edge in self.board.edges.values() {
            let ta = edge.top_a();
            let tb = edge.top_b();
            let (Some(activation_a), Some(activation_b)) =
                (self.board.activation(ta.activation_id), self.board.activation(tb.activation_id))
            else {
                continue;
            };

            // Keep hierarchy waves separated: do not wrap Calls created earlier in this same wave.
            if excluded_activation_ids.contains(&activation_a.id)
                || excluded_activation_ids.contains(&activation_b.id)
            {
                continue;
            }

            // Only uncovered (apex) activations can seed a brand-new function.
            if activation_a.covered_by.is_some() || activation_b.covered_by.is_some() {
                continue;
            }

            let snap = edge.snapshot();
            let relation = FuncRelation::from_snap(0, &snap);

            // Enforce uniqueness: skip if any living function already holds this exact relation.
            if self.any_listener_holds_exact(&relation) {
                continue;
            }

            // Skip a lifted edge between two Calls of one advancing cycle that holds its stripped form;
            // recognition extends the cycle directly rather than wrapping it in a higher function.
            if self.holds_stripped_self_relation(&relation) {
                continue;
            }

            // Track whether both top endpoints belong to the same channel (optional tie-breaker).
            let same_channel = match (
                self.thalamus.registry.get(ta.neuron_id).and_then(|f| f.channel),
                self.thalamus.registry.get(tb.neuron_id).and_then(|f| f.channel),
            ) {
                (Some(ca), Some(cb)) => ca == cb,
                _ => false,
            };

            let key = (relation.offset.clone(), relation.end_a.clone(), relation.end_b.clone());
            groups
                .entry(key)
                .and_modify(|g| {
                    g.standing_count += 1;
                })
                .or_insert(Group {
                    relation,
                    standing_count: 1,
                    same_channel,
                });
        }

        groups.into_values().collect()
    }

    /// Pick the single best candidate group whose uncovered historical strength is `>= 3`.
    ///
    /// Ranked by: (1) highest `standing_count` on the current board, (2) same-channel preference
    /// when enabled, (3) highest uncovered `raw_strength` across `H` observations, and
    /// (4) deterministic older-neuron tie-break.
    fn pick_strongest_group(&self, groups: Vec<Group>) -> Option<FuncRelation> {
        let mut best: Option<(FuncRelation, usize, f32, bool)> = None;

        for group in groups {

            // Check historical uncovered evidence across the endpoint neurons' `H`-observation rings.
            let raw_strength = self.relation_raw_strength(&group.relation, None);
            if raw_strength < 3.0 - 1e-6 {
                continue;
            }

            let is_better = match &best {
                None => true,
                Some((best_relation, best_count, best_strength, best_same_channel)) => {
                    if group.standing_count != *best_count {
                        group.standing_count > *best_count
                    } else if self.same_channel_tiebreak && group.same_channel != *best_same_channel {
                        group.same_channel
                    } else if (raw_strength - *best_strength).abs() > 1e-6 {
                        raw_strength > *best_strength
                    } else {
                        Self::older_relation(&group.relation, best_relation)
                    }
                }
            };
            if is_better {
                best = Some((group.relation, group.standing_count, raw_strength, group.same_channel));
            }
        }

        best.map(|(relation, _, _, _)| relation)
    }

    /// Allocate a brand-new interneuron holding a single-relation `FuncDef` for `relation_template`
    /// and register its `listeners` and `used_by` indexes in `Thalamus`.
    fn create_single_relation_interneuron(&mut self, mut relation: FuncRelation) -> NeuronId {
        let new_interneuron_id = self.allocate_interneuron_slot();

        // A non-zero offset joining identical stacks forms a 1-bead advancing self-cycle (e.g., `W -> W`).
        let is_self_cycle = relation.end_a == relation.end_b && !relation.offset.is_zero();
        {
            let neuron = self.thalamus.neuron_mut(new_interneuron_id).unwrap();
            relation.relation_id = neuron.alloc_relation_id();
            let p0 = neuron.alloc_phase_id();
            let p1 = if is_self_cycle { None } else { Some(neuron.alloc_phase_id()) };
            neuron.def = Some(FuncDef::new_single(relation, p0, p1));
        }
        self.thalamus.register_interneuron_indexes(new_interneuron_id);
        new_interneuron_id
    }

    /// Immediately fit and elect a newly created interneuron across all active board edges.
    fn recognize_new_interneuron(&mut self, interneuron_id: NeuronId) -> Vec<ActivationId> {
        let all_edge_ids: Vec<EdgeId> = self.board.edges.keys().copied().collect();
        let fits = find_and_fit(&self.thalamus, &self.board, &all_edge_ids, Some(interneuron_id));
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

    /// Allocation-order tie-break: older neurons (lower `NeuronId`s) win, then earlier phases/laps, then full structural order.
    fn older_relation(a: &FuncRelation, b: &FuncRelation) -> bool {
        let (ta, tb) = (a.top_a(), a.top_b());
        let (ua, ub) = (b.top_a(), b.top_b());
        let a_pair = (ta.neuron_id.min(tb.neuron_id), ta.neuron_id.max(tb.neuron_id));
        let b_pair = (ua.neuron_id.min(ub.neuron_id), ua.neuron_id.max(ub.neuron_id));
        (a_pair, ta, tb, &a.end_a, &a.end_b, &a.offset)
            < (b_pair, ua, ub, &b.end_a, &b.end_b, &b.offset)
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

        let interneuron_id = relation.top_a().neuron_id;
        if interneuron_id != relation.top_b().neuron_id || relation.end_a.len() < 2 || relation.end_b.len() < 2 {
            return false;
        }
        let is_cycle = self.thalamus.def_of(interneuron_id).map_or(false, |def| def.is_advancing_cycle());
        if !is_cycle {
            return false;
        }
        let mut stripped = relation.clone();
        stripped.end_a.pop();
        stripped.end_b.pop();
        self.thalamus.neuron(interneuron_id).map_or(false, |n| n.holds_matching_relation(&stripped))
    }
}
