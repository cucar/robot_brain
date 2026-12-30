use std::collections::VecDeque;
use std::sync::Arc;

use rustc_hash::FxHashMap;

use crate::core::{NeuronStack, Offset};
use crate::dictionary::Relation;
use crate::types::*;

/// Origin-free continuous (unbranched) thread or pure loop owned by an interneuron.
///
/// Invariants:
/// - `relations.len() >= 1` for every live `Function` (empty `relations` triggers decommissioning).
/// - If `!is_cycle`: `phases.len() == relations.len() + 1`, and `relations[i]` connects `phases[i] -> phases[i + 1]`.
/// - If `is_cycle`: `phases.len() == relations.len()`, and `relations[i]` connects `phases[i] -> phases[(i + 1) % K]`.
/// - Chain continuity: `relations[i].top_b().neuron == relations[(i + 1) % K].top_a().neuron` for every consecutive pair.
#[derive(Clone, Debug)]
pub struct Function {
    pub relations: VecDeque<Relation>,
    pub phases: VecDeque<PhaseId>,
    pub is_cycle: bool,
    /// True iff `is_cycle` closed back onto the SAME Call via `row.absorbed` (a closed spatial shape,
    /// as opposed to an advancing cycle closing onto a distinct activation). Stored explicitly rather
    /// than inferred from `lap_offset().is_zero()`, because hierarchical closed shapes over multi-pixel
    /// Calls carry only `{-1, 0, +1}^d` touch-point offsets whose sum omits internal Call spans.
    pub is_closed_shape: bool,
}

impl Function {
    /// Create a brand-new 1-relation function.
    /// If `relation.end_a == relation.end_b` (same neuron/stack on both ends) and `!relation.offset.is_zero()`,
    /// it is a 1-bead advancing cycle from birth (e.g., `W —(+1,0)— W`).
    pub fn new_single(relation: Relation, p0: PhaseId, p1: Option<PhaseId>) -> Function {

        // Initialize the single relation and its 1 (self-cycle) or 2 (open thread) endpoint phases.
        let is_self_cycle = p1.is_none();
        let mut relations = VecDeque::with_capacity(2);
        relations.push_back(relation);
        let mut phases = VecDeque::with_capacity(2);
        phases.push_back(p0);
        if let Some(p1) = p1 {
            phases.push_back(p1);
        }
        Function { relations, phases, is_cycle: is_self_cycle, is_closed_shape: false }
    }

    /// True iff this function holds no relations.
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

        // Read `top_a` for interior/leading beads, or `top_b` of the last relation for the trailing bead.
        if bead_idx < self.relations.len() {
            self.relations[bead_idx].top_a().neuron_id
        }
        else {
            self.relations.back().expect("non-empty Function").top_b().neuron_id
        }
    }

    /// Bead indices `(a_idx, b_idx)` connected by `relations[relation_idx]`.
    pub fn relation_beads(&self, relation_idx: usize) -> (usize, usize) {

        // Wrap `b_idx` back to 0 on the closing relation of a cycle.
        let k = self.relations.len();
        if self.is_cycle {
            (relation_idx, (relation_idx + 1) % k)
        }
        else {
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

    /// Remove the front relation of an open thread (if `relations.len() == 1`, empties the whole function).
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

    /// Remove the back relation of an open thread (if `relations.len() == 1`, empties the whole function).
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

    /// All distinct `(neuron, min_stack_depth)` entries referenced by this `Function` (for `used_by`).
    pub fn referenced_neurons(&self) -> Vec<(NeuronId, u32)> {

        // Record the shallowest depth of every neuron appearing in either endpoint stack of every relation.
        let mut depths = FxHashMap::<NeuronId, u32>::default();
        for relation in &self.relations {
            Self::record_stack_depths(&relation.end_a, &mut depths);
            Self::record_stack_depths(&relation.end_b, &mut depths);
        }
        depths.into_iter().collect()
    }

    /// Record the shallowest stack depth (`0` = top) of every neuron in `stack` into `depths`.
    fn record_stack_depths(stack: &NeuronStack, depths: &mut FxHashMap<NeuronId, u32>) {

        // Walk frames bottom-to-top and keep each neuron's minimum distance from the top.
        let len = stack.len();
        for (idx, frame) in stack.iter().enumerate() {
            let depth = (len - 1 - idx) as u32;
            depths
                .entry(frame.neuron_id)
                .and_modify(|existing| *existing = (*existing).min(depth))
                .or_insert(depth);
        }
    }

    /// Human-readable description of this function (for reports & benchmarks).
    pub fn describe(&self, interneuron_id: NeuronId, activation_dim_count: usize) -> String {

        // Format each relation in thread order with its endpoint phases, laps, and offset vector.
        let mut parts = Vec::with_capacity(self.relations.len());
        for (idx, relation) in self.relations.iter().enumerate() {
            parts.push(self.describe_relation(idx, relation, activation_dim_count));
        }

        // Prefix with interneuron ID and cycle/thread tag.
        let kind = if self.is_cycle { "cycle" } else { "thread" };
        format!("#{}({}): {}", interneuron_id, kind, parts.join(" ; "))
    }

    /// Format a single relation at `relation_idx` for `describe`.
    fn describe_relation(&self, relation_idx: usize, relation: &Relation, activation_dim_count: usize) -> String {

        // Format endpoint top frames and all offset coordinates up to `activation_dim_count`.
        let (phase_a, phase_b) = self.relation_phases(relation_idx);
        let top_a = relation.top_a();
        let top_b = relation.top_b();
        let offset_parts: Vec<String> = (0..activation_dim_count.max(relation.offset.len()))
            .map(|dim| format!("{:+}", relation.offset[dim]))
            .collect();
        format!(
            "#{}@p{}(l{})→#{}@p{}(l{})[{}]",
            top_a.neuron_id,
            phase_a,
            top_a.lap,
            top_b.neuron_id,
            phase_b,
            top_b.lap,
            offset_parts.join(",")
        )
    }

    /// Build one full-stack `RelationMatch` from this function's relation at `relation_idx`.
    pub fn build_relation_match(
        function: Arc<Function>,
        interneuron_id: NeuronId,
        relation_idx: usize,
        forward: bool,
        error: f32,
    ) -> RelationMatch {

        // Pack the matched relation identity, shared function handle, orientation, and error.
        let relation_id = function.relations[relation_idx].relation_id;
        RelationMatch {
            interneuron_id,
            function,
            relation_id,
            relation_idx: relation_idx as u16,
            forward,
            error,
        }
    }

    /// Match an edge leaving `(phase_id, current_lap)` across `(phase_stack, neighbor_stack, offset)`
    /// against the relations adjacent to `phase_id` in this `Function`.
    ///
    /// Returns `Some((relation_id, target_phase, target_lap, error))` for the matching adjacent relation.
    pub fn match_phase_relation<F: StackFrame>(
        &self,
        phase_id: PhaseId,
        current_lap: i32,
        phase_stack: &[F],
        neighbor_stack: &[F],
        offset: &Offset,
    ) -> Option<(RelationId, PhaseId, i32, f32)> {

        // Resolve `phase_id` once to its current 0-based phase number inside `self.phases`.
        let phase_number = self.find_phase_number(phase_id)?;

        // Check the outgoing relation (`phase -> next`), then fall back to the incoming relation (`prev -> phase`).
        if let Some(hit) = self.match_adjacent_relation(phase_number, current_lap, true, phase_stack, neighbor_stack, offset) {
            return Some(hit);
        }
        self.match_adjacent_relation(phase_number, current_lap, false, phase_stack, neighbor_stack, offset)
    }

    /// Match one adjacent relation of `phase_number` (`going_forward`: outgoing vs. incoming) against
    /// `(phase_stack, neighbor_stack, offset)`.
    #[allow(clippy::too_many_arguments)]
    fn match_adjacent_relation<F: StackFrame>(
        &self,
        phase_number: usize,
        current_lap: i32,
        going_forward: bool,
        phase_stack: &[F],
        neighbor_stack: &[F],
        offset: &Offset,
    ) -> Option<(RelationId, PhaseId, i32, f32)> {

        // Look up the adjacent relation and target `(phase_id, lap)` in `going_forward` direction.
        let (relation, target_phase, target_lap) = self.step_phase(phase_number, current_lap, going_forward)?;

        // Score exact offset and stack match directly (outgoing) or reversed with negated offset (incoming).
        let error = if going_forward {
            relation.match_oriented(phase_stack, neighbor_stack, offset)
        }
        else {
            relation.match_oriented(neighbor_stack, phase_stack, &offset.negated())
        }?;
        Some((relation.relation_id, target_phase, target_lap, error))
    }

    /// Current 0-based phase number of `phase_id` inside `self.phases`, if present.
    fn find_phase_number(&self, phase_id: PhaseId) -> Option<usize> {
        self.phases.iter().position(|&p| p == phase_id)
    }

    /// Adjacent `(relation, target_phase, target_lap)` when stepping from `(phase_number, current_lap)`
    /// in `going_forward` direction.
    fn step_phase(&self, phase_number: usize, current_lap: i32, going_forward: bool) -> Option<(&Relation, PhaseId, i32)> {
        let (relation_idx, _, target_phase, target_lap) =
            self.step_phase_position(phase_number, current_lap, going_forward)?;
        Some((&self.relations[relation_idx], target_phase, target_lap))
    }

    /// Step one relation from `(phase_number, current_lap)` in `going_forward` direction, returning
    /// `(relation_idx, next_phase_number, target_phase, target_lap)`.
    ///
    /// Open threads and closed spatial shapes stay at `lap = 0`; advancing cycles increment or decrement `lap`
    /// when crossing the closing relation (`relations.len() - 1`).
    pub fn step_phase_position(
        &self,
        phase_number: usize,
        current_lap: i32,
        going_forward: bool,
    ) -> Option<(usize, usize, PhaseId, i32)> {

        // Look up the adjacent relation (`None` past open-thread ends) and its target phase number and `PhaseId`.
        let relation_idx = self.adjacent_relation_idx(phase_number, going_forward)?;
        let (a_idx, b_idx) = self.relation_beads(relation_idx);
        let next_phase_number = if going_forward { b_idx } else { a_idx };
        let target_phase = self.phases[next_phase_number];

        // Non-advancing functions (open threads and closed spatial shapes) always stay at lap 0.
        if !self.is_advancing_cycle() {
            return Some((relation_idx, next_phase_number, target_phase, 0));
        }

        // Advancing cycles advance or retreat `lap` when crossing the closing seam (`relations.len() - 1`).
        let is_seam = relation_idx + 1 == self.relations.len();
        let target_lap = if !is_seam {
            current_lap
        }
        else if going_forward {
            current_lap + 1
        }
        else {
            current_lap - 1
        };
        Some((relation_idx, next_phase_number, target_phase, target_lap))
    }

    /// Next relation index adjacent to `bead_idx` in `going_forward` direction, if one exists.
    pub fn adjacent_relation_idx(&self, bead_idx: usize, going_forward: bool) -> Option<usize> {

        // Forward leaves `bead_idx` via `relations[bead_idx]`; backward enters `bead_idx` via `relations[prev]`.
        let k = self.relations.len();
        if going_forward && !self.is_cycle && bead_idx >= k {
            return None;
        }
        if going_forward {
            return Some(bead_idx);
        }
        if bead_idx > 0 {
            return Some(bead_idx - 1);
        }
        if self.is_cycle {
            return Some(k - 1);
        }
        None
    }

    /// Return the longest surviving contiguous segment after removing relations whose top endpoints
    /// name `dead` and stripping `dead` from any lower stack frames, or `None` if nothing survives.
    pub fn scrub_dead_neuron(&self, dead: NeuronId) -> Option<Function> {

        // Extract all maximal contiguous surviving segments, dropping any relation topped by `dead`.
        let mut segments = self.surviving_segments_without(dead);
        if segments.is_empty() {
            return None;
        }

        // Keep the longest surviving segment and strip `dead` from its remaining lower stacks.
        segments.sort_by(|a, b| b.relations.len().cmp(&a.relations.len()));
        let mut best = segments.remove(0);
        best.strip_lower_neuron(dead);
        (!best.is_empty()).then_some(best)
    }

    /// Extract all maximal contiguous surviving relation segments after removing every relation
    /// whose top-level `end_a` or `end_b` names `dead`.
    fn surviving_segments_without(&self, dead: NeuronId) -> Vec<Function> {

        // Handle empty, unaffected, and completely dead functions before scanning runs.
        let k = self.relations.len();
        if k == 0 {
            return Vec::new();
        }
        let alive_relation: Vec<bool> = self
            .relations
            .iter()
            .map(|relation| relation.top_a().neuron_id != dead && relation.top_b().neuron_id != dead)
            .collect();
        if alive_relation.iter().all(|&alive| alive) {
            return vec![self.clone()];
        }
        if alive_relation.iter().all(|&alive| !alive) {
            return Vec::new();
        }

        // Unwrap cycles right after the first dead relation so one linear scan collects every maximal run.
        let start_offset = if self.is_cycle {
            alive_relation.iter().position(|&alive| !alive).unwrap() + 1
        }
        else {
            0
        };
        let mut segments = Vec::new();
        let mut run_relations = VecDeque::new();
        let mut run_phases = VecDeque::new();
        for step in 0..k {
            let idx = (start_offset + step) % k;
            if alive_relation[idx] {
                self.push_relation_to_run(idx, &mut run_relations, &mut run_phases);
            }
            else {
                Self::flush_segment(&mut run_relations, &mut run_phases, &mut segments);
            }
        }
        Self::flush_segment(&mut run_relations, &mut run_phases, &mut segments);
        segments
    }

    /// Append relation `idx` and its endpoint phases to an active contiguous run.
    fn push_relation_to_run(
        &self,
        idx: usize,
        run_relations: &mut VecDeque<Relation>,
        run_phases: &mut VecDeque<PhaseId>,
    ) {

        // Seed the starting bead phase once per run, then push the relation and its far bead phase.
        let (phase_a, phase_b) = self.relation_phases(idx);
        if run_phases.is_empty() {
            run_phases.push_back(phase_a);
        }
        run_relations.push_back(self.relations[idx].clone());
        run_phases.push_back(phase_b);
    }

    /// Flush a non-empty contiguous `(run_relations, run_phases)` run into `segments` as an open thread.
    fn flush_segment(
        run_relations: &mut VecDeque<Relation>,
        run_phases: &mut VecDeque<PhaseId>,
        segments: &mut Vec<Function>,
    ) {

        // Ignore empty runs between adjacent dead relations.
        if run_relations.is_empty() {
            return;
        }
        segments.push(Function {
            relations: std::mem::take(run_relations),
            phases: std::mem::take(run_phases),
            is_cycle: false,
            is_closed_shape: false,
        });
    }

    /// Strip `dead` from any non-top (lower) stack positions inside all surviving relations of `self`.
    fn strip_lower_neuron(&mut self, dead: NeuronId) {

        // Strip `dead` from the lower frames of both endpoint stacks in every surviving relation.
        for relation in &mut self.relations {
            relation.end_a.strip_lower_neuron(dead);
            relation.end_b.strip_lower_neuron(dead);
        }
    }
}
