/// Decommissioning & Scrubbing:
///
/// An interneuron is queued for decommissioning when its last `FuncDef` leaves (`Leave` or
/// `Inline-Merge`). Once its last activation leaves the board window, `decommission_neurons()`
/// retires every queued interneuron that has no remaining `FuncDef` and no activation standing
/// on the board:
/// 1. Marks the neuron dead in `Registry` and clears its state.
/// 2. Scrubs it from every parent in `used_by`:
///    - Top-level references: removes dead relations via end-pop / loop-open / Cut-Split
///      (keeping the longest surviving contiguous segment if >= 1 relation, or cascading
///      decommissioning onto the parent if empty).
///    - Lower-stack references (`[W, HBar, SubShape] -> [W, SubShape]`): strips the dead
///      `NeuronId` frame from surviving relations so no ghost ID can linger.
/// 3. Batch-forgets all decommissioned IDs across living neurons (`listeners`, `used_by`,
///    `history.rewards`, `history.edges`, `history.absorbed`, `covered_by`, `hist_index`).

use std::collections::VecDeque;

use rustc_hash::FxHashSet;

use crate::brain::Brain;
use crate::dictionary::FuncDef;
use crate::types::*;

/// Extract all maximal contiguous surviving relation segments from `def` after removing every
/// relation whose top-level `end_a` or `end_b` names `dead`.
fn scrub_top_neuron_from_def(def: &FuncDef, dead: NeuronId) -> Vec<FuncDef> {
    let k = def.relations.len();
    if k == 0 {
        return Vec::new();
    }
    let alive_relation: Vec<bool> = def
        .relations
        .iter()
        .map(|r| r.top_a().neuron_id != dead && r.top_b().neuron_id != dead)
        .collect();
    if alive_relation.iter().all(|&ok| ok) {
        return vec![def.clone()];
    }
    if alive_relation.iter().all(|&ok| !ok) {
        return Vec::new();
    }

    let mut segments: Vec<FuncDef> = Vec::new();
    if def.is_cycle {
        // Find a removed relation to start cleanly after it, unwrapping the cycle into linear runs.
        let first_dead = alive_relation.iter().position(|&ok| !ok).unwrap();
        let mut run_relations = VecDeque::new();
        let mut run_phases = VecDeque::new();
        for step in 1..=k {
            let idx = (first_dead + step) % k;
            if alive_relation[idx] {
                if run_phases.is_empty() {
                    run_phases.push_back(def.phases[idx]);
                }
                run_relations.push_back(def.relations[idx].clone());
                run_phases.push_back(def.phases[(idx + 1) % k]);
            } else if !run_relations.is_empty() {
                segments.push(FuncDef {
                    relations: std::mem::take(&mut run_relations),
                    phases: std::mem::take(&mut run_phases),
                    is_cycle: false,
                    is_closed_shape: false,
                });
            }
        }
        if !run_relations.is_empty() {
            segments.push(FuncDef {
                relations: run_relations,
                phases: run_phases,
                is_cycle: false,
                is_closed_shape: false,
            });
        }
    } else {
        let mut run_relations = VecDeque::new();
        let mut run_phases = VecDeque::new();
        for idx in 0..k {
            if alive_relation[idx] {
                if run_phases.is_empty() {
                    run_phases.push_back(def.phases[idx]);
                }
                run_relations.push_back(def.relations[idx].clone());
                run_phases.push_back(def.phases[idx + 1]);
            } else if !run_relations.is_empty() {
                segments.push(FuncDef {
                    relations: std::mem::take(&mut run_relations),
                    phases: std::mem::take(&mut run_phases),
                    is_cycle: false,
                    is_closed_shape: false,
                });
            }
        }
        if !run_relations.is_empty() {
            segments.push(FuncDef {
                relations: run_relations,
                phases: run_phases,
                is_cycle: false,
                is_closed_shape: false,
            });
        }
    }
    segments
}

/// Strip `dead` from any non-top (lower) stack positions inside `def`'s surviving relations.
fn strip_lower_stack_neuron(def: &mut FuncDef, dead: NeuronId) {
    for relation in &mut def.relations {
        if relation.end_a.len() > 1 {
            let top_idx = relation.end_a.len() - 1;
            let mut idx = 0;
            relation.end_a.retain(|f| {
                let keep = idx == top_idx || f.neuron_id != dead;
                idx += 1;
                keep
            });
        }
        if relation.end_b.len() > 1 {
            let top_idx = relation.end_b.len() - 1;
            let mut idx = 0;
            relation.end_b.retain(|f| {
                let keep = idx == top_idx || f.neuron_id != dead;
                idx += 1;
                keep
            });
        }
    }
}

impl Brain {
    /// Queue an interneuron whose definitions have emptied for decommissioning.
    pub(crate) fn queue_decommission(&mut self, interneuron_id: NeuronId) {
        if !self.ledger.contains(&interneuron_id) {
            self.ledger.push(interneuron_id);
        }
    }

    /// Whether any activation of `neuron_id` currently stands on the board.
    fn board_has_neuron(&self, neuron_id: NeuronId) -> bool {
        self.board.activations.values().any(|a| a.neuron_id == neuron_id)
    }

    /// Scrub dead neuron `dead` from `parent_id`'s definition (both top-level and lower-stack frames)
    /// and sync its listener/`used_by` indexes. Returns `true` if `parent_id`'s definition became empty.
    fn scrub_dead_neuron_from_parent(&mut self, parent_id: NeuronId, dead: NeuronId) -> bool {
        if !self.thalamus.registry.is_alive(parent_id) {
            return false;
        }
        let old_refs: Vec<NeuronId> = self
            .thalamus
            .neuron(parent_id)
            .map(|n| {
                n.def
                    .iter()
                    .flat_map(|d| d.referenced_neurons().into_iter().map(|(id, _)| id))
                    .collect()
            })
            .unwrap_or_default();

        let became_empty = {
            let Some(p) = self.thalamus.neuron_mut(parent_id) else {
                return false;
            };
            p.def = p.def.take().and_then(|def| {
                let mut segs = scrub_top_neuron_from_def(&def, dead);
                if segs.is_empty() {
                    return None;
                }
                // If a top-level cut split `def` into multiple segments, retain the longest
                // surviving segment on `parent_id` (preserving its `phase_id`s & `RelationId`s).
                segs.sort_by(|a, b| b.relations.len().cmp(&a.relations.len()));
                let mut best = segs.remove(0);
                strip_lower_stack_neuron(&mut best, dead);
                (!best.is_empty()).then_some(best)
            });
            p.def.is_none()
        };

        self.thalamus.sync_interneuron_indexes(parent_id, &old_refs);
        became_empty
    }

    /// Decommission every interneuron on `self.ledger` that has no remaining `FuncDef` and no
    /// standing activation on the board, cascading parent scrubbing and lower-stack cleanup.
    pub(crate) fn decommission_neurons(&mut self) {
        if self.ledger.is_empty() {
            return;
        }
        let mut keep: Vec<NeuronId> = Vec::new();
        let mut pending: Vec<NeuronId> = std::mem::take(&mut self.ledger);
        let mut newly_dead: Vec<NeuronId> = Vec::new();
        let mut seen_pending: FxHashSet<NeuronId> = pending.iter().copied().collect();

        while let Some(c) = pending.pop() {
            if !self.thalamus.registry.is_alive(c) || self.thalamus.def_of(c).is_some() {
                continue;
            }
            // Wait until every standing activation of `c` leaves the board before decommissioning it.
            if self.board_has_neuron(c) {
                if !keep.contains(&c) {
                    keep.push(c);
                }
                continue;
            }

            // Collect `used_by` parents before clearing `c`.
            let parents: Vec<NeuronId> = self
                .thalamus
                .neuron(c)
                .map(|n| n.used_by.iter().map(|&(p, _)| p).collect())
                .unwrap_or_default();

            self.thalamus.registry.mark_dead(c);
            self.alive = self.alive.saturating_sub(1);
            if let Some(n) = self.thalamus.neuron_mut(c) {
                n.clear();
            }
            newly_dead.push(c);

            // Scrub `c` from every parent in `used_by` and cascade if any parent becomes empty.
            for parent_id in parents {
                if self.scrub_dead_neuron_from_parent(parent_id, c) {
                    self.last_stats.retired += 1;
                    if seen_pending.insert(parent_id) {
                        pending.push(parent_id);
                    }
                }
            }
        }

        // Remove references to newly decommissioned neurons from all living neurons' histories.
        if !newly_dead.is_empty() {
            self.thalamus.dispatch_living(|n| {
                for &d in &newly_dead {
                    n.forget_neuron(d);
                }
            });
        }

        self.ledger = keep;
    }
}
