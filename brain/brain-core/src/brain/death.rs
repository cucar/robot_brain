/// Decommissioning & Scrubbing (R38):
///
/// An interneuron is queued for decommissioning when its last `FuncDef` leaves (`R18` or
/// `Inline-Merge` `R54`). After the frame's `connect` and `infer` calls (§7), `reap()` retires
/// every queued interneuron that has no remaining `FuncDef` and no activation standing on the
/// board (`D9`):
/// 1. Marks the neuron dead in `Registry`, clears its state, removes `reach_of`.
/// 2. Scrubs it from every parent in `used_by`:
///    - Top-level references: removes dead relations via end-pop / loop-open / Cut-Split
///      (keeping the longest surviving contiguous segment if >= 1 relation, or cascading
///      decommissioning onto the parent if empty).
///    - Lower-stack references (`[W, HBar, SubShape] -> [W, SubShape]`): strips the dead
///      `NeuronId` frame from surviving relations so no ghost ID can linger.
/// 3. Batch-forgets all decommissioned IDs across living neurons (`listeners`, `used_by`,
///    `connections`, `history.edges`, `history.absorbed`, `covered_by`, `hist_index`).
/// 4. Drops any standing board `Inference` targeting a decommissioned neuron.

use std::collections::VecDeque;

use rustc_hash::FxHashSet;

use crate::brain::Brain;
use crate::dictionary::FuncDef;
use crate::types::*;

/// Extract all maximal contiguous surviving relation segments from `def` after removing every
/// relation whose top-level `end_a` or `end_b` names `dead`.
fn scrub_top_neuron_from_def(def: &FuncDef, dead: NeuronId) -> Vec<FuncDef> {
    let k = def.rels.len();
    if k == 0 {
        return Vec::new();
    }
    let alive_rel: Vec<bool> = def
        .rels
        .iter()
        .map(|r| r.top_a().neuron != dead && r.top_b().neuron != dead)
        .collect();
    if alive_rel.iter().all(|&ok| ok) {
        return vec![def.clone()];
    }
    if alive_rel.iter().all(|&ok| !ok) {
        return Vec::new();
    }

    let mut segments: Vec<FuncDef> = Vec::new();
    if def.is_cycle {
        // Find a removed relation to start cleanly after it, unwrapping the cycle into linear runs.
        let first_dead = alive_rel.iter().position(|&ok| !ok).unwrap();
        let mut run_rels = VecDeque::new();
        let mut run_phases = VecDeque::new();
        for step in 1..=k {
            let idx = (first_dead + step) % k;
            if alive_rel[idx] {
                if run_phases.is_empty() {
                    run_phases.push_back(def.phases[idx]);
                }
                run_rels.push_back(def.rels[idx].clone());
                run_phases.push_back(def.phases[(idx + 1) % k]);
            } else if !run_rels.is_empty() {
                segments.push(FuncDef {
                    rels: std::mem::take(&mut run_rels),
                    phases: std::mem::take(&mut run_phases),
                    is_cycle: false,
                    is_closed_shape: false,
                });
            }
        }
        if !run_rels.is_empty() {
            segments.push(FuncDef {
                rels: run_rels,
                phases: run_phases,
                is_cycle: false,
                is_closed_shape: false,
            });
        }
    } else {
        let mut run_rels = VecDeque::new();
        let mut run_phases = VecDeque::new();
        for idx in 0..k {
            if alive_rel[idx] {
                if run_phases.is_empty() {
                    run_phases.push_back(def.phases[idx]);
                }
                run_rels.push_back(def.rels[idx].clone());
                run_phases.push_back(def.phases[idx + 1]);
            } else if !run_rels.is_empty() {
                segments.push(FuncDef {
                    rels: std::mem::take(&mut run_rels),
                    phases: std::mem::take(&mut run_phases),
                    is_cycle: false,
                    is_closed_shape: false,
                });
            }
        }
        if !run_rels.is_empty() {
            segments.push(FuncDef {
                rels: run_rels,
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
    for rel in &mut def.rels {
        if rel.end_a.len() > 1 {
            let top_idx = rel.end_a.len() - 1;
            let mut idx = 0;
            rel.end_a.retain(|f| {
                let keep = idx == top_idx || f.neuron != dead;
                idx += 1;
                keep
            });
        }
        if rel.end_b.len() > 1 {
            let top_idx = rel.end_b.len() - 1;
            let mut idx = 0;
            rel.end_b.retain(|f| {
                let keep = idx == top_idx || f.neuron != dead;
                idx += 1;
                keep
            });
        }
    }
}

impl Brain {
    /// Queue an interneuron whose definitions have emptied for `R38` decommissioning.
    pub(crate) fn queue_decommission(&mut self, inter: NeuronId) {
        if !self.ledger.contains(&inter) {
            self.ledger.push(inter);
        }
    }

    /// Whether any activation of `neuron` currently stands on the board.
    fn board_has_neuron(&self, neuron: NeuronId) -> bool {
        self.thalamus.board.activations.values().any(|a| a.neuron == neuron)
    }

    /// Decommission every interneuron on `self.ledger` that has no remaining `FuncDef` and no
    /// standing activation on the board (`R38`), cascading parent scrubbing & lower-stack cleanup.
    pub(crate) fn reap(&mut self) {
        if self.ledger.is_empty() {
            return;
        }
        let mut keep: Vec<NeuronId> = Vec::new();
        let mut pending: Vec<NeuronId> = std::mem::take(&mut self.ledger);
        let mut newly_dead: Vec<NeuronId> = Vec::new();
        let mut seen_pending: FxHashSet<NeuronId> = pending.iter().copied().collect();

        while let Some(c) = pending.pop() {
            if !self.thalamus.registry.is_alive(c) {
                continue;
            }
            if !self.thalamus.defs_of(c).is_empty() {
                continue;
            }
            if self.board_has_neuron(c) {
                if !keep.contains(&c) {
                    keep.push(c);
                }
                continue;
            }

            // Collect `used_by` parents before clearing `c`
            let parents: Vec<NeuronId> = self
                .thalamus
                .neuron(c)
                .map(|n| n.used_by.iter().map(|&(p, _)| p).collect())
                .unwrap_or_default();

            self.thalamus.registry.mark_dead(c);
            self.alive = self.alive.saturating_sub(1);
            self.reach_of.remove(&c);
            if let Some(n) = self.thalamus.neuron_mut(c) {
                n.clear();
            }
            newly_dead.push(c);

            // Scrub `c` from every parent in `used_by` (both top-level and lower-stack)
            for parent_id in parents {
                if !self.thalamus.registry.is_alive(parent_id) {
                    continue;
                }
                let old_refs: Vec<NeuronId> = self
                    .thalamus
                    .neuron(parent_id)
                    .map(|n| {
                        n.defs
                            .iter()
                            .flat_map(|d| d.referenced_neurons().into_iter().map(|(id, _)| id))
                            .collect()
                    })
                    .unwrap_or_default();

                let became_empty = {
                    let Some(p) = self.thalamus.neuron_mut(parent_id) else {
                        continue;
                    };
                    let mut new_defs: Vec<FuncDef> = Vec::with_capacity(p.defs.len());
                    for def in &p.defs {
                        let mut segs = scrub_top_neuron_from_def(def, c);
                        if segs.is_empty() {
                            continue;
                        }
                        // If a top-level cut split `def` into multiple segments, retain the longest
                        // surviving segment on `parent_id` (preserving its `phase_id`s & `RelId`s).
                        segs.sort_by(|a, b| b.rels.len().cmp(&a.rels.len()));
                        let mut best = segs.remove(0);
                        strip_lower_stack_neuron(&mut best, c);
                        if !best.is_empty() {
                            new_defs.push(best);
                        }
                    }
                    p.defs = new_defs;
                    p.defs.is_empty()
                };

                self.thalamus.sync_interneuron_indexes(parent_id, &old_refs);
                if became_empty {
                    self.last_stats.retired += 1;
                    if seen_pending.insert(parent_id) {
                        pending.push(parent_id);
                    }
                }
            }
        }

        if !newly_dead.is_empty() {
            let dead_set: FxHashSet<NeuronId> = newly_dead.iter().copied().collect();
            self.thalamus.dispatch_living(|n| {
                for &d in &newly_dead {
                    n.forget_neuron(d);
                }
            });
            for act in self.thalamus.board.activations.values_mut() {
                if !act.inferences.is_empty() {
                    act.inferences.retain(|inf| !dead_set.contains(&inf.target_neuron));
                }
            }
            self.span_s = self.measure_board_span();
        }

        self.ledger = keep;
    }
}
