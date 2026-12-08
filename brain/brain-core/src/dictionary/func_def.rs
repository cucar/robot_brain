use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::core::Offset;
use crate::dictionary::FuncRelation;
use crate::types::*;

/// Origin-free continuous (unbranched) thread or pure loop owned by an interneuron (D15, D56).
///
/// Invariants:
/// - `rels.len() >= 1` for every live `FuncDef` (empty `rels` triggers `R38` decommissioning).
/// - If `!is_cycle`: `phases.len() == rels.len() + 1`, and `rels[i]` connects `phases[i] -> phases[i + 1]`.
/// - If `is_cycle`: `phases.len() == rels.len()`, and `rels[i]` connects `phases[i] -> phases[(i + 1) % K]`.
/// - Chain continuity: `rels[i].top_b().neuron == rels[(i + 1) % K].top_a().neuron` for every consecutive pair.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FuncDef {
    pub rels: VecDeque<FuncRelation>,
    pub phases: VecDeque<PhaseId>,
    pub is_cycle: bool,
    /// True iff `is_cycle` closed back onto the SAME Call via `row.absorbed` (a closed spatial shape,
    /// as opposed to an advancing cycle closing onto a distinct activation). Stored explicitly rather
    /// than inferred from `lap_offset().is_zero()`, because hierarchical closed shapes over multi-pixel
    /// Calls carry only `{-1, 0, +1}^d` touch-point offsets whose sum omits internal Call spans.
    #[serde(default)]
    pub is_closed_shape: bool,
}

impl FuncDef {
    /// Create a brand-new 1-relation function.
    /// If `rel.end_a == rel.end_b` (same neuron/stack on both ends) and `!rel.offset.is_zero()`,
    /// it is a 1-bead advancing cycle from birth (e.g., `W —(+1,0)— W`).
    pub fn new_single(rel: FuncRelation, p0: PhaseId, p1: Option<PhaseId>) -> FuncDef {
        let is_self_cycle = p1.is_none();
        let mut rels = VecDeque::with_capacity(2);
        rels.push_back(rel);
        let mut phases = VecDeque::with_capacity(2);
        phases.push_back(p0);
        if let Some(p1) = p1 {
            phases.push_back(p1);
        }
        FuncDef { rels, phases, is_cycle: is_self_cycle, is_closed_shape: false }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rels.is_empty()
    }

    /// Number of beads in this thread/loop.
    #[inline]
    pub fn bead_count(&self) -> usize {
        self.phases.len()
    }

    /// Top neuron of bead index `i` (`0..phases.len()`).
    pub fn bead_neuron(&self, bead_idx: usize) -> NeuronId {
        if bead_idx < self.rels.len() {
            self.rels[bead_idx].top_a().neuron
        } else {
            self.rels.back().expect("non-empty FuncDef").top_b().neuron
        }
    }

    /// Index of `phase_id` in `self.phases`, if present.
    pub fn find_phase_idx(&self, phase_id: PhaseId) -> Option<usize> {
        self.phases.iter().position(|&p| p == phase_id)
    }

    /// Bead indices `(a_idx, b_idx)` connected by `rels[rel_idx]`.
    pub fn rel_beads(&self, rel_idx: usize) -> (usize, usize) {
        let k = self.rels.len();
        if self.is_cycle {
            (rel_idx, (rel_idx + 1) % k)
        } else {
            (rel_idx, rel_idx + 1)
        }
    }

    /// Phase IDs `(phase_a, phase_b)` connected by `rels[rel_idx]`.
    pub fn rel_phases(&self, rel_idx: usize) -> (PhaseId, PhaseId) {
        let (a, b) = self.rel_beads(rel_idx);
        (self.phases[a], self.phases[b])
    }

    /// Composed offset round one full lap of a cycle (zero for closed shapes, nonzero for advancing cycles).
    pub fn lap_offset(&self) -> Offset {
        let mut acc = Offset::zero();
        for r in &self.rels {
            acc = acc.plus(&r.offset);
        }
        acc
    }

    /// True iff this is an advancing cycle (`is_cycle` and not a closed spatial shape).
    pub fn is_advancing_cycle(&self) -> bool {
        self.is_cycle && !self.is_closed_shape
    }

    /// True iff this is a closed spatial shape (`is_cycle` closed via `row.absorbed`).
    pub fn is_closed_shape(&self) -> bool {
        self.is_cycle && self.is_closed_shape
    }

    /// True iff any relation in this definition has a nonzero time offset.
    pub fn is_temporal(&self) -> bool {
        self.rels.iter().any(|r| r.offset[0] != 0)
    }

    /// Open a loop by removing `rels[cut_idx]`, rotating `rels` and `phases` so the cut sits at the ends.
    /// Preserves every remaining `PhaseId` and `RelId` with zero renumbering!
    pub fn open_loop_at(&mut self, cut_idx: usize) -> FuncRelation {
        assert!(self.is_cycle && cut_idx < self.rels.len());
        let k = self.rels.len();
        if k == 1 {
            self.is_cycle = false;
            self.is_closed_shape = false;
            self.phases.clear();
            return self.rels.pop_back().unwrap();
        }
        let rot = (cut_idx + 1) % k;
        self.rels.rotate_left(rot);
        self.phases.rotate_left(rot);
        self.is_cycle = false;
        self.is_closed_shape = false;
        self.rels.pop_back().unwrap()
    }

    /// Remove the front relation of an open thread (if `rels.len() == 1`, empties the whole def).
    pub fn pop_front_rel(&mut self) -> FuncRelation {
        assert!(!self.is_cycle && !self.rels.is_empty());
        let removed = self.rels.pop_front().unwrap();
        self.phases.pop_front();
        if self.rels.is_empty() {
            self.phases.clear();
        }
        removed
    }

    /// Remove the back relation of an open thread (if `rels.len() == 1`, empties the whole def).
    pub fn pop_back_rel(&mut self) -> FuncRelation {
        assert!(!self.is_cycle && !self.rels.is_empty());
        let removed = self.rels.pop_back().unwrap();
        self.phases.pop_back();
        if self.rels.is_empty() {
            self.phases.clear();
        }
        removed
    }

    /// All distinct `(neuron, min_stack_depth)` entries referenced by this `FuncDef` (for `used_by`).
    pub fn referenced_neurons(&self) -> Vec<(NeuronId, u32)> {
        let mut map = rustc_hash::FxHashMap::<NeuronId, u32>::default();
        for r in &self.rels {
            for stack in [&r.end_a, &r.end_b] {
                let n = stack.len();
                for (i, frame) in stack.iter().enumerate() {
                    let depth = (n - 1 - i) as u32;
                    map.entry(frame.neuron)
                        .and_modify(|d| {
                            if depth < *d {
                                *d = depth;
                            }
                        })
                        .or_insert(depth);
                }
            }
        }
        map.into_iter().collect()
    }

    /// Human-readable description of this function (for reports & benchmarks).
    pub fn describe(&self, inter_id: NeuronId, dims: usize) -> String {
        let mut parts = Vec::with_capacity(self.rels.len());
        for (i, r) in self.rels.iter().enumerate() {
            let (pa, pb) = self.rel_phases(i);
            let a = r.top_a();
            let b = r.top_b();
            let off: Vec<String> = (0..dims.max(r.offset.len()))
                .map(|d| format!("{:+}", r.offset[d]))
                .collect();
            parts.push(format!(
                "#{}@p{}(l{})→#{}@p{}(l{})[{}]",
                a.neuron,
                pa,
                a.lap,
                b.neuron,
                pb,
                b.lap,
                off.join(",")
            ));
        }
        let kind = if self.is_cycle { "cycle" } else { "thread" };
        format!("#{}({}): {}", inter_id, kind, parts.join(" ; "))
    }
}
