/// Origin-Free Expansion, under construction:
/// selection votes on base targets only, so nothing calls into this module yet.
///
/// Expands an inferred `(neuron_id, phase_id)` standing at `at: Position` down to base `(NeuronId, Position)`
/// symbols. Because every `Neuron` owns a monotonic `next_phase_id` across all of its `Function`s,
/// `phase_id` uniquely identifies both the owning `Function` and the exact anchor bead inside it.
///
/// - Open thread: walks backward from `anchor_idx` subtracting `relation.offset` and forward adding `relation.offset`.
/// - Closed spatial shape (`lap_offset == 0`): walks around the loop from `anchor_idx`.
/// - Advancing cycle (`lap_offset != 0`): walks backward one full lap from `anchor_idx` at `at`
///   (and for 1-bead cycles, includes `at - relations[0].offset` so plan matching verifies the prior bead).
/// - Cycle guard stops descent if an interneuron is already on the current expansion path.

use crate::brain::Brain;
use crate::core::Position;
use crate::dictionary::Function;
use crate::types::*;

/// Read the `(neuron, phase_id)` of phase `phase_number` in `def`.
#[allow(dead_code)]
#[inline]
fn bead_symbol(def: &Function, phase_number: usize) -> (NeuronId, PhaseId) {

    // Read `top_a` for interior/leading phases, or `top_b` of the last relation for the trailing phase.
    if phase_number < def.relations.len() {
        let top = def.relations[phase_number].top_a();
        (top.neuron_id, top.phase_id)
    }
    else {
        let top = def.relations[phase_number - 1].top_b();
        (top.neuron_id, top.phase_id)
    }
}

#[allow(dead_code)]
impl Brain {
    /// Find interneuron `neuron_id`'s `Function` and the anchor bead index of `phase_id`.
    /// Falls back to bead 0 if `phase_id` was removed by Leave/Cut-Split.
    fn find_def_and_anchor(&self, neuron_id: NeuronId, phase_id: PhaseId) -> Option<(&Function, usize)> {
        let n = self.thalamus.neuron(neuron_id)?;
        let def = n.function.as_ref()?;
        let idx = def.phases.iter().position(|&p| p == phase_id).unwrap_or(0);
        Some((def, idx))
    }

    /// Expand `(neuron_id, phase_id)` standing at `at` one level down into `(child_neuron_id, child_phase, child_pos)`.
    /// Returns `None` for base neurons or interneurons with no living `Function`.
    pub(crate) fn expand_once(
        &self,
        neuron_id: NeuronId,
        phase_id: PhaseId,
        at: &Position,
    ) -> Option<Vec<(NeuronId, PhaseId, Position)>> {
        if self.thalamus.registry.get(neuron_id)?.kind != NeuronKind::Inter {
            return None;
        }
        let (def, anchor_idx) = self.find_def_and_anchor(neuron_id, phase_id)?;
        let m = def.phases.len();
        if m == 0 || def.relations.is_empty() {
            return None;
        }

        let mut out: Vec<(NeuronId, PhaseId, Position)> = Vec::with_capacity(m + 1);
        if !def.is_cycle {
            // Open thread: anchor_idx sits at `at`; walk backward and forward.
            let mut positions: Vec<Position> = vec![Position::zero(); m];
            positions[anchor_idx] = at.clone();
            for i in (0..anchor_idx).rev() {
                positions[i] = positions[i + 1].plus_offset(&def.relations[i].offset.negated());
            }
            for i in anchor_idx..(m - 1) {
                positions[i + 1] = positions[i].plus_offset(&def.relations[i].offset);
            }
            for i in 0..m {
                let (cn, cp) = bead_symbol(def, i);
                out.push((cn, cp, positions[i].clone()));
            }
        } else if def.is_closed_shape() {
            // Closed spatial shape (`lap_offset == 0`): walk forward around the polygon once.
            let mut cur_idx = anchor_idx;
            let mut cur_pos = at.clone();
            for _ in 0..m {
                let (cn, cp) = bead_symbol(def, cur_idx);
                out.push((cn, cp, cur_pos.clone()));
                cur_pos = cur_pos.plus_offset(&def.relations[cur_idx].offset);
                cur_idx = (cur_idx + 1) % m;
            }
        } else {
            // Advancing cycle (`lap_offset != 0`, e.g. `x -> y -> x` or `W -> W`):
            // `anchor_idx` stands at `at`; walk backward around the cycle so plan matching
            // checks the preceding step(s) that lead into `at`.
            let (an, ap) = bead_symbol(def, anchor_idx);
            out.push((an, ap, at.clone()));
            if m == 1 {
                // 1-bead advancing loop (e.g., `W -> W`): include the immediately preceding bead.
                let prev_pos = at.plus_offset(&def.relations[0].offset.negated());
                out.push((an, ap, prev_pos));
            } else {
                let mut cur_idx = anchor_idx;
                let mut cur_pos = at.clone();
                for _ in 0..(m - 1) {
                    let prev_idx = (cur_idx + m - 1) % m;
                    cur_pos = cur_pos.plus_offset(&def.relations[prev_idx].offset.negated());
                    let (pn, pp) = bead_symbol(def, prev_idx);
                    out.push((pn, pp, cur_pos.clone()));
                    cur_idx = prev_idx;
                }
            }
        }
        Some(out)
    }

    /// Expand `(neuron_id, phase_id)` standing at `at` recursively down to base symbols `(NeuronId, Position)`,
    /// pruning any subtree before frame `from`.
    pub fn expand_from(
        &self,
        neuron_id: NeuronId,
        phase_id: PhaseId,
        at: Position,
        from: FrameNumber,
    ) -> Vec<(NeuronId, Position)> {
        let mut out: Vec<(NeuronId, Position)> = Vec::new();
        if (at[0] as FrameNumber) < from {
            return out;
        }
        let Some(facts) = self.thalamus.registry.get(neuron_id) else {
            return out;
        };
        if !facts.alive {
            return out;
        }
        if facts.kind != NeuronKind::Inter {
            out.push((neuron_id, at));
            return out;
        }
        let mut path: Vec<NeuronId> = Vec::new();
        self.expand_recursive(neuron_id, phase_id, &at, from, &mut path, &mut out);
        out
    }

    fn expand_recursive(
        &self,
        neuron_id: NeuronId,
        phase_id: PhaseId,
        at: &Position,
        from: FrameNumber,
        path: &mut Vec<NeuronId>,
        out: &mut Vec<(NeuronId, Position)>,
    ) {
        if path.contains(&neuron_id) || path.len() >= MAX_CALL_DEPTH {
            return;
        }
        let Some(children) = self.expand_once(neuron_id, phase_id, at) else {
            return;
        };
        path.push(neuron_id);
        for (cn, cp, cpos) in children {
            if (cpos[0] as FrameNumber) < from {
                continue;
            }
            let Some(facts) = self.thalamus.registry.get(cn) else {
                continue;
            };
            if !facts.alive {
                continue;
            }
            if facts.kind != NeuronKind::Inter {
                out.push((cn, cpos));
            } else {
                self.expand_recursive(cn, cp, &cpos, from, path, out);
            }
        }
        path.pop();
    }
}
