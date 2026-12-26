use std::ops::Deref;

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use crate::types::*;

/// Maximum board lower-stack length handled by the zero-allocation stack alignment buffers.
const STACK_ALIGNMENT_INLINE_LIMIT: usize = 32;

/// Bottom (base) -> top stack of abstract `NeuronState`s stored on a `Relation` or `EdgeSnapshot`.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct NeuronStack(Vec<NeuronState>);

impl NeuronStack {
    /// Wrap a bottom-to-top vector of `NeuronState` frames into a `NeuronStack`.
    #[inline]
    pub fn new(frames: Vec<NeuronState>) -> Self {
        Self(frames)
    }

    /// Build a single-frame `NeuronStack` containing only `frame`.
    #[inline]
    pub fn single(frame: NeuronState) -> Self {
        Self(vec![frame])
    }

    /// Borrow the underlying bottom-to-top slice of `NeuronState` frames.
    #[inline]
    pub fn as_slice(&self) -> &[NeuronState] {
        &self.0
    }

    /// Topmost `NeuronState` frame of this stack, if non-empty.
    #[inline]
    pub fn top(&self) -> Option<&NeuronState> {
        self.0.last()
    }

    /// True iff this stack consists of one bare base frame (`phase_id == 0`, `lap == 0`).
    #[inline]
    pub fn is_bare_base(&self) -> bool {
        self.0.len() == 1 && self.0[0].phase_id == 0 && self.0[0].lap == 0
    }

    /// Borrow all lower frames below the topmost frame (empty when length <= 1).
    #[inline]
    pub fn lower_slice(&self) -> &[NeuronState] {
        &self.0[..self.0.len().saturating_sub(1)]
    }

    /// Whether `self` and `board_stack` have identical length and matching `NeuronState`s at every index.
    #[inline]
    pub fn matches_slice<F: StackFrame>(&self, board_stack: &[F]) -> bool {
        Self::slices_equal(&self.0, board_stack)
    }

    /// Align `self`'s lower frames (below top) against `board_stack`'s lower frames in order by `neuron_id`,
    /// returning `(unit_errors_sum, total_union_units)`.
    pub fn score_lower_alignment<F: StackFrame>(&self, board_stack: &[F]) -> (f32, usize) {
        let relation_lower = self.lower_slice();
        let board_lower = &board_stack[..board_stack.len().saturating_sub(1)];
        Self::score_slice_alignment(relation_lower, board_lower)
    }

    /// Align `relation_stack` against `board_stack` in order by matching `neuron_id` (bottom -> top),
    /// returning `(unit_errors_sum, total_union_units)`.
    fn score_slice_alignment<F: StackFrame>(relation_stack: &[NeuronState], board_stack: &[F]) -> (f32, usize) {

        // Handle empty, identical, and single-frame stacks without running full stack alignment.
        let m = relation_stack.len();
        let n = board_stack.len();
        if m == 0 || n == 0 {
            let count = m.max(n);
            return (count as f32, count);
        }
        if Self::slices_equal(relation_stack, board_stack) {
            return (0.0, m);
        }
        if m == 1 && n == 1 {
            let same_neuron = relation_stack[0].neuron_id == board_stack[0].neuron_state().neuron_id;
            return if same_neuron { (1.0, 1) } else { (2.0, 2) };
        }

        // Use stack-allocated rolling rows for all normal Call depths to avoid per-call heap allocations.
        if n <= STACK_ALIGNMENT_INLINE_LIMIT {
            let mut prev = [(0.0f32, 0usize); STACK_ALIGNMENT_INLINE_LIMIT + 1];
            let mut curr = [(0.0f32, 0usize); STACK_ALIGNMENT_INLINE_LIMIT + 1];
            return Self::align_slices(relation_stack, board_stack, &mut prev, &mut curr);
        }

        // Fallback to heap buffers only for unusually deep stacks exceeding `STACK_ALIGNMENT_INLINE_LIMIT`.
        let mut prev = vec![(0.0f32, 0usize); n + 1];
        let mut curr = vec![(0.0f32, 0usize); n + 1];
        Self::align_slices(relation_stack, board_stack, &mut prev, &mut curr)
    }

    /// Whether two stack slices have identical length and equal `NeuronState`s at every index.
    #[inline]
    fn slices_equal<F: StackFrame>(relation_stack: &[NeuronState], board_stack: &[F]) -> bool {
        relation_stack.len() == board_stack.len()
            && relation_stack
                .iter()
                .zip(board_stack)
                .all(|(&relation_frame, board_frame)| relation_frame == board_frame.neuron_state())
    }

    /// Run rolling-row stack alignment inside caller-provided `prev` and `curr` buffers.
    fn align_slices<'a, F: StackFrame>(
        relation_stack: &[NeuronState],
        board_stack: &[F],
        mut prev: &'a mut [(f32, usize)],
        mut curr: &'a mut [(f32, usize)],
    ) -> (f32, usize) {

        // Initialize row 0 (`i = 0`) for matching an empty prefix of `relation_stack`.
        let cols = board_stack.len() + 1;
        Self::init_alignment_row(&mut prev[..cols]);

        // Advance one row per frame in `relation_stack` and swap the rolling row slices.
        for (row_idx, &relation_frame) in relation_stack.iter().enumerate() {
            let missing_cost = row_idx + 1;
            curr[0] = (missing_cost as f32, missing_cost);
            Self::advance_alignment_row(relation_frame, board_stack, &prev[..cols], &mut curr[..cols]);
            std::mem::swap(&mut prev, &mut curr);
        }
        prev[board_stack.len()]
    }

    /// Initialize the base alignment row (`i = 0`) where `j` extra board frames incur `(j, j)` cost.
    fn init_alignment_row(row: &mut [(f32, usize)]) {

        // Fill column `j` with `j` extra-frame errors and `j` union units.
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = (j as f32, j);
        }
    }

    /// Compute one row of stack alignment for `relation_frame` against `board_stack`.
    fn advance_alignment_row<F: StackFrame>(
        relation_frame: NeuronState,
        board_stack: &[F],
        prev: &[(f32, usize)],
        curr: &mut [(f32, usize)],
    ) {

        // Evaluate missing, extra, and same-neuron match transitions for each board frame.
        for (idx, raw_board_frame) in board_stack.iter().enumerate() {
            let board_frame = raw_board_frame.neuron_state();
            let j = idx + 1;
            let from_missing = (prev[j].0 + 1.0, prev[j].1 + 1);
            let from_extra = (curr[j - 1].0 + 1.0, curr[j - 1].1 + 1);
            let mut best = Self::pick_better_alignment(from_extra, from_missing);
            if relation_frame.neuron_id == board_frame.neuron_id {
                let frame_error = if relation_frame == board_frame { 0.0 } else { 1.0 };
                let from_match = (prev[idx].0 + frame_error, prev[idx].1 + 1);
                best = Self::pick_better_alignment(from_match, best);
            }
            curr[j] = best;
        }
    }

    /// Keep the better `(unit_errors, union_units)` alignment score (minimizing errors first, then union units).
    #[inline]
    fn pick_better_alignment(candidate: (f32, usize), current: (f32, usize)) -> (f32, usize) {

        // Prefer strictly fewer errors, breaking ties by fewer total union units.
        if candidate.0 < current.0 || (candidate.0 == current.0 && candidate.1 < current.1) {
            candidate
        }
        else {
            current
        }
    }

    /// Append every distinct depth from top (`0` = top) where `neuron_id` appears in `self`.
    pub fn collect_depths_of(&self, neuron_id: NeuronId, depths: &mut Vec<u32>) {

        // Scan frames from bottom to top and record each unique distance from the top frame.
        let stack_len = self.0.len();
        for (idx, frame) in self.0.iter().enumerate() {
            if frame.neuron_id != neuron_id {
                continue;
            }
            let depth = (stack_len - 1 - idx) as u32;
            if !depths.contains(&depth) {
                depths.push(depth);
            }
        }
    }

    /// Truncate this stack to at most `len` bottom frames.
    #[inline]
    pub fn truncate(&mut self, len: usize) {
        self.0.truncate(len);
    }

    /// Pop and return the topmost frame from this stack, if non-empty.
    #[inline]
    pub fn pop(&mut self) -> Option<NeuronState> {
        self.0.pop()
    }

    /// Pop the topmost covering Call frame when the stack has length >= 2, returning `true` if popped.
    #[inline]
    pub fn pop_if_lifted(&mut self) -> bool {
        if self.0.len() < 2 {
            return false;
        }
        self.0.pop();
        true
    }

    /// Keep only frames satisfying `predicate`, preserving bottom-to-top order.
    #[inline]
    pub fn retain<F: FnMut(&NeuronState) -> bool>(&mut self, predicate: F) {
        self.0.retain(predicate);
    }

    /// Mutable iterator over the frames of this stack.
    #[inline]
    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, NeuronState> {
        self.0.iter_mut()
    }

    /// Drop any non-top (lower) frame matching `dead`, keeping the topmost frame intact.
    pub fn strip_lower_neuron(&mut self, dead: NeuronId) {

        // Leave single-frame stacks unchanged since only lower frames can be stripped.
        if self.0.len() <= 1 {
            return;
        }

        // Retain the top frame unconditionally and every lower frame belonging to another neuron.
        let top_idx = self.0.len() - 1;
        let mut idx = 0;
        self.0.retain(|frame| {
            let keep = idx == top_idx || frame.neuron_id != dead;
            idx += 1;
            keep
        });
    }

    /// Relabel `child` frames onto `parent` after an Inline-Merge:
    /// stacked `[..., child@phase_i, parent@parent_child_phase, ...]` collapses to `[..., parent@mapped_phase, ...]`,
    /// and a standalone `child@phase_i` frame becomes `parent@mapped_phase` in place.
    pub fn rewrite_inline(
        &mut self,
        child: NeuronId,
        parent: NeuronId,
        parent_child_phase: PhaseId,
        child_to_parent_phase: &FxHashMap<PhaseId, PhaseId>,
    ) -> bool {

        // Walk frames bottom-to-top, rewriting or collapsing each mapped `child` frame onto `parent`.
        let mut changed = false;
        let mut idx = 0;
        while idx < self.0.len() {
            let Some(mapped_phase) = self.mapped_inline_phase(idx, child, child_to_parent_phase) else {
                idx += 1;
                continue;
            };
            let stacked_under_parent = self
                .0
                .get(idx + 1)
                .map_or(false, |upper| upper.neuron_id == parent && upper.phase_id == parent_child_phase);
            if stacked_under_parent {
                self.0[idx + 1].phase_id = mapped_phase;
                self.0.remove(idx);
            }
            else {
                self.0[idx].neuron_id = parent;
                self.0[idx].phase_id = mapped_phase;
                idx += 1;
            }
            changed = true;
        }
        changed
    }

    /// Look up the rewritten parent phase if frame `idx` belongs to `child` and has a phase mapping.
    #[inline]
    fn mapped_inline_phase(
        &self,
        idx: usize,
        child: NeuronId,
        child_to_parent_phase: &FxHashMap<PhaseId, PhaseId>,
    ) -> Option<PhaseId> {
        (self.0[idx].neuron_id == child)
            .then(|| child_to_parent_phase.get(&self.0[idx].phase_id).copied())
            .flatten()
    }
}

impl Deref for NeuronStack {
    type Target = [NeuronState];

    /// Dereference `NeuronStack` as a read-only slice of `NeuronState` frames.
    #[inline]
    fn deref(&self) -> &[NeuronState] {
        &self.0
    }
}

impl From<Vec<NeuronState>> for NeuronStack {
    /// Convert a `Vec<NeuronState>` into a `NeuronStack`.
    #[inline]
    fn from(frames: Vec<NeuronState>) -> Self {
        Self(frames)
    }
}

impl<'a> IntoIterator for &'a NeuronStack {
    type Item = &'a NeuronState;
    type IntoIter = std::slice::Iter<'a, NeuronState>;

    /// Iterate over shared references to the frames of this `NeuronStack`.
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}
