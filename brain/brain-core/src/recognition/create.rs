/// Pass 2 Step 2b (`Create` waves) and interneuron slot allocation.

use rustc_hash::FxHashMap;

use super::elector::elect_fits;
use super::fitter::find_and_fit;
use super::types::{Group, PendingCallData};
use crate::brain::Brain;
use crate::core::{Axes, Offset};
use crate::dictionary::{FuncDef, FuncRelation};
use crate::storage::NeuronFacts;
use crate::types::*;

impl Brain {
    // ────────────────────────── Pass 2 Step 2b: Create Waves ─────────────────

    /// Create new interneurons ONE AT A TIME and immediately Fit & Elect each one,
    /// activating each wave's newly created Calls together in batch, and repeating only for
    /// new higher functions whose standing edges now reach strength `>= 3`.
    pub(super) fn create_pass_2b(&mut self, pending: &mut FxHashMap<ActivationId, PendingCallData>) -> usize {
        let fno = self.frame_no;
        let mut waves_run = 0usize;

        for _wave in 0..MAX_WAVES {
            let mut created_in_wave = false;
            loop {
                if self.alive >= self.max_neurons {
                    break;
                }
                // Group standing active edges between already-activated uncovered nodes by exact structural relation
                let mut groups: FxHashMap<(Offset, Vec<NeuronState>, Vec<NeuronState>), Group> =
                    FxHashMap::default();

                for edge in self.thalamus.board.edges.values() {
                    let ta = edge.top_a();
                    let tb = edge.top_b();
                    let (Some(act_a), Some(act_b)) =
                        (self.thalamus.board.act(ta.activation_id), self.thalamus.board.act(tb.activation_id))
                    else {
                        continue;
                    };
                    if !act_a.activated || !act_b.activated {
                        continue;
                    }
                    if act_a.covered_by.is_some() || act_b.covered_by.is_some() {
                        continue;
                    }
                    let snap = edge.snapshot();
                    let rel = FuncRelation::from_snap(0, &snap);
                    // Skip if any existing listener already holds this exact relation (D36)
                    if self.any_listener_holds_exact(&rel) {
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
                            if edge.id < g.oldest_eid {
                                g.oldest_eid = edge.id;
                            }
                        })
                        .or_insert(Group {
                            rel,
                            standing_count: 1,
                            oldest_eid: edge.id,
                            same_channel: same_ch,
                        });
                }

                // Pick single best candidate with raw uncovered strength >= 3
                let mut best: Option<(FuncRelation, usize, f32, bool, EdgeId)> = None;
                for g in groups.into_values() {
                    let raw_str = self.relation_raw_strength(&g.rel, None);
                    if raw_str < 3.0 - 1e-6 {
                        continue;
                    }
                    let pick = match &best {
                        None => true,
                        Some((_, bc, bs, bsc, bo)) => {
                            if g.standing_count != *bc {
                                g.standing_count > *bc
                            } else if self.same_channel_tiebreak && g.same_channel != *bsc {
                                g.same_channel
                            } else if (raw_str - *bs).abs() > 1e-6 {
                                raw_str > *bs
                            } else {
                                g.oldest_eid < *bo
                            }
                        }
                    };
                    if pick {
                        best = Some((g.rel, g.standing_count, raw_str, g.same_channel, g.oldest_eid));
                    }
                }

                let Some((rel_template, _, _, _, _)) = best else {
                    break;
                };

                // Allocate 1 new interneuron immediately (R16)
                let mut axes = Axes::time();
                for nid in [rel_template.top_a().neuron_id, rel_template.top_b().neuron_id] {
                    if let Some(f) = self.thalamus.registry.get(nid) {
                        axes = axes.union(&f.axes);
                    }
                }
                let new_inter = self.allocate_interneuron_slot(axes);
                let is_self_cycle = rel_template.top_a().neuron_id == rel_template.top_b().neuron_id
                    && !rel_template.offset.is_zero();
                {
                    let n = self.thalamus.neuron_mut(new_inter).unwrap();
                    let rid = n.alloc_rel_id();
                    let p0 = n.alloc_phase_id();
                    let p1 = if is_self_cycle { None } else { Some(n.alloc_phase_id()) };
                    let mut rel = rel_template;
                    rel.rel_id = rid;
                    n.def = Some(FuncDef::new_single(rel, p0, p1));
                }
                self.thalamus.register_interneuron_indexes(new_inter);

                // Immediately Fit & Elect `new_inter` on the remaining active board!
                let all_eids: Vec<EdgeId> = self.thalamus.board.edges.keys().copied().collect();
                let fits = find_and_fit(&self.thalamus, &all_eids, Some(new_inter));
                let elected = elect_fits(&mut self.thalamus, fits, fno, self.same_channel_tiebreak);
                if elected.is_empty() {
                    // Safety net: never leave an unused interneuron!
                    let refs: Vec<NeuronId> = self
                        .thalamus
                        .neuron(new_inter)
                        .map(|n| {
                            n.def
                                .iter()
                                .flat_map(|d| d.referenced_neurons().into_iter().map(|(id, _)| id))
                                .collect()
                        })
                        .unwrap_or_default();
                    if let Some(n) = self.thalamus.neuron_mut(new_inter) {
                        n.def = None;
                    }
                    self.thalamus.sync_interneuron_indexes(new_inter, &refs);
                    self.queue_decommission(new_inter);
                    break;
                }
                self.last_stats.added += 1;
                created_in_wave = true;
                self.apply_elected_calls(elected, pending);
            }

            if !created_in_wave || self.thalamus.board.unactivated.is_empty() {
                break;
            }
            // Wave Activate: activate all newly created Calls of this wave together in batch
            waves_run += 1;
            self.activate_unactivated_batch(pending);
        }

        waves_run
    }

    /// Helper to allocate one interneuron slot in `Thalamus` and bump `self.alive`.
    pub(crate) fn allocate_interneuron_slot(&mut self, axes: Axes) -> NeuronId {
        let facts = NeuronFacts {
            kind: NeuronKind::Inter,
            dim: None,
            bucket: 0,
            channel: None,
            axes,
            alive: true,
        };
        let id = self.thalamus.allot_neuron(facts, self.h);
        self.alive += 1;
        self.reach_of.insert(id, 1);
        id
    }
}
