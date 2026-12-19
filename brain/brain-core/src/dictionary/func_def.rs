use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::core::Offset;
use crate::dictionary::Relation;
use crate::types::*;

/// Origin-free continuous (unbranched) thread or pure loop owned by an interneuron.
///
/// Invariants:
/// - `relations.len() >= 1` for every live `FuncDef` (empty `relations` triggers decommissioning).
/// - If `!is_cycle`: `phases.len() == relations.len() + 1`, and `relations[i]` connects `phases[i] -> phases[i + 1]`.
/// - If `is_cycle`: `phases.len() == relations.len()`, and `relations[i]` connects `phases[i] -> phases[(i + 1) % K]`.
/// - Chain continuity: `relations[i].top_b().neuron == relations[(i + 1) % K].top_a().neuron` for every consecutive pair.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FuncDef {
    #[serde(alias = "rels")]
    pub relations: VecDeque<Relation>,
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
    /// If `relation.end_a == relation.end_b` (same neuron/stack on both ends) and `!relation.offset.is_zero()`,
    /// it is a 1-bead advancing cycle from birth (e.g., `W —(+1,0)— W`).
    pub fn new_single(relation: Relation, p0: PhaseId, p1: Option<PhaseId>) -> FuncDef {

        // Initialize the single relation and its 1 (self-cycle) or 2 (open thread) endpoint phases.
        let is_self_cycle = p1.is_none();
        let mut relations = VecDeque::with_capacity(2);
        relations.push_back(relation);
        let mut phases = VecDeque::with_capacity(2);
        phases.push_back(p0);
        if let Some(p1) = p1 {
            phases.push_back(p1);
        }
        FuncDef { relations, phases, is_cycle: is_self_cycle, is_closed_shape: false }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.relations.is_empty()
    }

    /// Number of beads in this thread/loop.
    #[inline]
    pub fn bead_count(&self) -> usize {
        self.phases.len()
    }

    /// Top neuron of bead index `i` (`0..phases.len()`).
    pub fn bead_neuron(&self, bead_idx: usize) -> NeuronId {
        if bead_idx < self.relations.len() {
            self.relations[bead_idx].top_a().neuron_id
        } else {
            self.relations.back().expect("non-empty FuncDef").top_b().neuron_id
        }
    }

    /// Index of `phase_id` in `self.phases`, if present.
    pub fn find_phase_idx(&self, phase_id: PhaseId) -> Option<usize> {
        self.phases.iter().position(|&p| p == phase_id)
    }

    /// Bead indices `(a_idx, b_idx)` connected by `relations[relation_idx]`.
    pub fn relation_beads(&self, relation_idx: usize) -> (usize, usize) {
        let k = self.relations.len();
        if self.is_cycle {
            (relation_idx, (relation_idx + 1) % k)
        } else {
            (relation_idx, relation_idx + 1)
        }
    }

    /// Phase IDs `(phase_a, phase_b)` connected by `relations[relation_idx]`.
    pub fn relation_phases(&self, relation_idx: usize) -> (PhaseId, PhaseId) {
        let (a, b) = self.relation_beads(relation_idx);
        (self.phases[a], self.phases[b])
    }

    /// Composed offset round one full lap of a cycle (zero for closed shapes, nonzero for advancing cycles).
    pub fn lap_offset(&self) -> Offset {
        let mut acc = Offset::zero();
        for r in &self.relations {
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

    /// Open a loop by removing `relations[cut_idx]`, rotating `relations` and `phases` so the cut sits at the ends.
    /// Preserves every remaining `PhaseId` and `RelationId` with zero renumbering!
    pub fn open_loop_at(&mut self, cut_idx: usize) -> Relation {

        // Handle a 1-relation cycle by clearing phases and popping its sole relation.
        assert!(self.is_cycle && cut_idx < self.relations.len());
        let k = self.relations.len();
        if k == 1 {
            self.is_cycle = false;
            self.is_closed_shape = false;
            self.phases.clear();
            return self.relations.pop_back().unwrap();
        }

        // Rotate `cut_idx` to the back so opening the loop preserves every remaining phase and relation ID.
        let rot = (cut_idx + 1) % k;
        self.relations.rotate_left(rot);
        self.phases.rotate_left(rot);
        self.is_cycle = false;
        self.is_closed_shape = false;
        self.relations.pop_back().unwrap()
    }

    /// Remove the front relation of an open thread (if `relations.len() == 1`, empties the whole def).
    pub fn pop_front_relation(&mut self) -> Relation {

        // Pop the leading relation and its front phase, clearing the remaining phase if empty.
        assert!(!self.is_cycle && !self.relations.is_empty());
        let removed = self.relations.pop_front().unwrap();
        self.phases.pop_front();
        if self.relations.is_empty() {
            self.phases.clear();
        }
        removed
    }

    /// Remove the back relation of an open thread (if `relations.len() == 1`, empties the whole def).
    pub fn pop_back_relation(&mut self) -> Relation {

        // Pop the trailing relation and its back phase, clearing the remaining phase if empty.
        assert!(!self.is_cycle && !self.relations.is_empty());
        let removed = self.relations.pop_back().unwrap();
        self.phases.pop_back();
        if self.relations.is_empty() {
            self.phases.clear();
        }
        removed
    }

    /// All distinct `(neuron, min_stack_depth)` entries referenced by this `FuncDef` (for `used_by`).
    pub fn referenced_neurons(&self) -> Vec<(NeuronId, u32)> {
        let mut map = rustc_hash::FxHashMap::<NeuronId, u32>::default();
        for r in &self.relations {
            for stack in [&r.end_a, &r.end_b] {
                let n = stack.len();
                for (i, frame) in stack.iter().enumerate() {
                    let depth = (n - 1 - i) as u32;
                    map.entry(frame.neuron_id)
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
    pub fn describe(&self, interneuron_id: NeuronId, activation_dim_count: usize) -> String {
        let mut parts = Vec::with_capacity(self.relations.len());
        for (i, r) in self.relations.iter().enumerate() {
            let (pa, pb) = self.relation_phases(i);
            let a = r.top_a();
            let b = r.top_b();
            let off: Vec<String> = (0..activation_dim_count.max(r.offset.len()))
                .map(|d| format!("{:+}", r.offset[d]))
                .collect();
            parts.push(format!(
                "#{}@p{}(l{})→#{}@p{}(l{})[{}]",
                a.neuron_id,
                pa,
                a.lap,
                b.neuron_id,
                pb,
                b.lap,
                off.join(",")
            ));
        }
        let kind = if self.is_cycle { "cycle" } else { "thread" };
        format!("#{}({}): {}", interneuron_id, kind, parts.join(" ; "))
    }
}
