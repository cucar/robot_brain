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

    /// Create new interneurons ONE AT A TIME and immediately Fit and Elect each one,
    /// keeping peer creations within the current wave before repeating for higher functions whose
    /// standing edges now reach strength `>= 3`.
    pub(super) fn create_functions(&mut self) -> usize {
        let fno = self.frame_no;
        let mut waves_run = 0usize;

        for _wave in 0..MAX_WAVES {
            let mut created_in_wave: FxHashSet<ActivationId> = FxHashSet::default();
            loop {
                if self.alive >= self.max_neurons {
                    break;
                }
                // Group standing active edges between uncovered nodes from earlier waves by exact structural relation
                let mut groups: FxHashMap<(Offset, Vec<NeuronState>, Vec<NeuronState>), Group> =
                    FxHashMap::default();

                for edge in self.board.edges.values() {
                    let ta = edge.top_a();
                    let tb = edge.top_b();
                    let (Some(activation_a), Some(activation_b)) =
                        (self.board.activation(ta.activation_id), self.board.activation(tb.activation_id))
                    else {
                        continue;
                    };
                    if created_in_wave.contains(&activation_a.id) || created_in_wave.contains(&activation_b.id) {
                        continue;
                    }
                    if activation_a.covered_by.is_some() || activation_b.covered_by.is_some() {
                        continue;
                    }
                    let snap = edge.snapshot();
                    let rel = FuncRelation::from_snap(0, &snap);
                    // Skip if any existing listener already holds this exact relation (uniqueness)
                    if self.any_listener_holds_exact(&rel) {
                        continue;
                    }

                    // A lifted edge between two Calls of one advancing cycle that holds its stripped form
                    // is that cycle's own continuation (Self-Stripping): recognition covers it, nothing wraps it.
                    if self.holds_stripped_self_relation(&rel) {
                        continue;
                    }
                    let key = (rel.offset.clone(), rel.end_a.clone(), rel.end_b.clone());
                    let same_ch = match (
                        self.thalamus.registry.get(ta.neuron_id).and_then(|f| f.channel),
                        self.thalamus.registry.get(tb.neuron_id).and_then(|f| f.channel),
                    ) {
                        (Some(ca), Some(cb)) => ca == cb,
                        _ => false,
                    };
                    groups
                        .entry(key)
                        .and_modify(|g| {
                            g.standing_count += 1;
                        })
                        .or_insert(Group {
                            rel,
                            standing_count: 1,
                            same_channel: same_ch,
                        });
                }

                // Pick single best candidate with raw uncovered strength >= 3
                let mut best: Option<(FuncRelation, usize, f32, bool)> = None;
                for g in groups.into_values() {
                    let raw_str = self.relation_raw_strength(&g.rel, None);
                    if raw_str < 3.0 - 1e-6 {
                        continue;
                    }
                    let pick = match &best {
                        None => true,
                        Some((brel, bc, bs, bsc)) => {
                            if g.standing_count != *bc {
                                g.standing_count > *bc
                            } else if self.same_channel_tiebreak && g.same_channel != *bsc {
                                g.same_channel
                            } else if (raw_str - *bs).abs() > 1e-6 {
                                raw_str > *bs
                            } else {
                                Self::older_relation(&g.rel, brel)
                            }
                        }
                    };
                    if pick {
                        best = Some((g.rel, g.standing_count, raw_str, g.same_channel));
                    }
                }

                let Some((rel_template, _, _, _)) = best else {
                    break;
                };

                // Allocate 1 new interneuron immediately
                let new_interneuron_id = self.allocate_interneuron_slot();
                let is_self_cycle = rel_template.end_a == rel_template.end_b && !rel_template.offset.is_zero();
                {
                    let n = self.thalamus.neuron_mut(new_interneuron_id).unwrap();
                    let rid = n.alloc_rel_id();
                    let p0 = n.alloc_phase_id();
                    let p1 = if is_self_cycle { None } else { Some(n.alloc_phase_id()) };
                    let mut rel = rel_template;
                    rel.rel_id = rid;
                    n.def = Some(FuncDef::new_single(rel, p0, p1));
                }
                self.thalamus.register_interneuron_indexes(new_interneuron_id);

                // Immediately Fit and Elect `new_interneuron_id` on the remaining active board!
                let all_edge_ids: Vec<EdgeId> = self.board.edges.keys().copied().collect();
                let fits = find_and_fit(&self.thalamus, &self.board, &all_edge_ids, Some(new_interneuron_id));
                let elected = elect_fits(
                    &mut self.thalamus,
                    &mut self.board,
                    fits,
                    fno,
                    self.learning,
                    self.same_channel_tiebreak,
                    None,
                );
                if elected.is_empty() {
                    // Safety net: never leave an unused interneuron!
                    let refs: Vec<NeuronId> = self
                        .thalamus
                        .neuron(new_interneuron_id)
                        .map(|n| {
                            n.def
                                .iter()
                                .flat_map(|d| d.referenced_neurons().into_iter().map(|(id, _)| id))
                                .collect()
                        })
                        .unwrap_or_default();
                    if let Some(n) = self.thalamus.neuron_mut(new_interneuron_id) {
                        n.def = None;
                    }
                    self.thalamus.sync_interneuron_indexes(new_interneuron_id, &refs);
                    self.queue_decommission(new_interneuron_id);
                    break;
                }
                self.last_stats.added += 1;
                created_in_wave.extend(elected);
            }

            if created_in_wave.is_empty() {
                break;
            }
            waves_run += 1;
        }

        waves_run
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

    /// Whether `rel` joins two Calls of one advancing cycle that already holds `rel` stripped of those Calls.
    fn holds_stripped_self_relation(&self, rel: &FuncRelation) -> bool {

        let interneuron_id = rel.top_a().neuron_id;
        if interneuron_id != rel.top_b().neuron_id || rel.end_a.len() < 2 || rel.end_b.len() < 2 {
            return false;
        }
        let is_cycle = self.thalamus.def_of(interneuron_id).map_or(false, |def| def.is_advancing_cycle());
        if !is_cycle {
            return false;
        }
        let mut stripped = rel.clone();
        stripped.end_a.pop();
        stripped.end_b.pop();
        self.thalamus.neuron(interneuron_id).map_or(false, |n| n.holds_matching_rel(&stripped))
    }
}
