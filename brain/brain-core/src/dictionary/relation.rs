use serde::{Deserialize, Serialize};

use crate::core::{EdgeSnapshot, Offset};
use crate::types::*;

/// A directed relation link along a function's continuous thread (`end_a -> end_b`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Relation {
    /// Local monotonic ID allocated from owning `Neuron.next_relation_id`.
    #[serde(alias = "rel_id")]
    pub relation_id: RelationId,
    /// Fixed direction-only base touch-point offset in `{-1, 0, +1}^d`, oriented `end_a -> end_b`.
    pub offset: Offset,
    /// Bottom (base) -> top `NeuronState`s at the near bead.
    pub end_a: Vec<NeuronState>,
    /// Bottom (base) -> top `NeuronState`s at the far bead.
    pub end_b: Vec<NeuronState>,
}

impl Relation {
    /// Topmost `NeuronState` frame on `end_a`.
    #[inline]
    pub fn top_a(&self) -> NeuronState {
        *self.end_a.last().expect("Relation.end_a must be non-empty")
    }

    /// Topmost `NeuronState` frame on `end_b`.
    #[inline]
    pub fn top_b(&self) -> NeuronState {
        *self.end_b.last().expect("Relation.end_b must be non-empty")
    }

    /// Structural key (ignoring `relation_id`), used for exact equality / uniqueness checks.
    pub fn structural_eq(&self, other: &Relation) -> bool {
        self.offset == other.offset && self.end_a == other.end_a && self.end_b == other.end_b
    }

    /// Structural equality against either forward or reversed orientation of `other`.
    pub fn matches_undirected_exact(&self, other: &Relation) -> bool {
        self.structural_eq(other)
            || (self.offset == other.offset.negated() && self.end_a == other.end_b && self.end_b == other.end_a)
    }

    /// Build a `Relation` from an oriented concrete `EdgeSnapshot`.
    pub fn from_snap(relation_id: RelationId, snap: &EdgeSnapshot) -> Relation {

        // Copy the snapshot's offset and endpoint stacks under `relation_id`.
        Relation {
            relation_id,
            offset: snap.offset.clone(),
            end_a: snap.end_a.clone(),
            end_b: snap.end_b.clone(),
        }
    }

    /// Return a reversed copy (`end_b -> end_a`, `-offset`) keeping the same `relation_id`.
    pub fn reversed(&self) -> Relation {

        // Swap both endpoint stacks and negate the offset while keeping `relation_id`.
        Relation {
            relation_id: self.relation_id,
            offset: self.offset.negated(),
            end_a: self.end_b.clone(),
            end_b: self.end_a.clone(),
        }
    }

    /// Append every distinct depth from top (`0` = top) where `neuron_id` appears in `stack`.
    fn collect_stack_depths(stack: &[NeuronState], neuron_id: NeuronId, depths: &mut Vec<u32>) {

        // Scan `stack` from bottom to top and record each unique distance from the top frame.
        let stack_len = stack.len();
        for (idx, frame) in stack.iter().enumerate() {
            if frame.neuron_id != neuron_id {
                continue;
            }
            let depth = (stack_len - 1 - idx) as u32;
            if !depths.contains(&depth) {
                depths.push(depth);
            }
        }
    }

    /// Distinct stack depths from top (`0` = top) where `self` mentions `neuron_id` in `end_a` or `end_b`.
    pub fn stack_depths_of(&self, neuron_id: NeuronId) -> Vec<u32> {

        // Gather matching frame depths across both endpoint stacks.
        let mut depths = Vec::new();
        Self::collect_stack_depths(&self.end_a, neuron_id, &mut depths);
        Self::collect_stack_depths(&self.end_b, neuron_id, &mut depths);
        depths
    }
}

/// Maximum observed lower-stack length handled by the zero-allocation stack DP buffers.
const STACK_DP_INLINE_LIMIT: usize = 32;

/// Keep the better `(unit_errors, union_units)` DP cell (minimizing errors first, then union units).
#[inline]
fn pick_better_dp_cell(candidate: (f32, usize), current: (f32, usize)) -> (f32, usize) {
    if candidate.0 < current.0 || (candidate.0 == current.0 && candidate.1 < current.1) {
        candidate
    } else {
        current
    }
}

/// Initialize the base DP row (`i = 0`) where `j` extra observation frames incur `(j, j)` cost.
fn init_stack_dp_row(row: &mut [(f32, usize)]) {

    // Fill column `j` with `j` extra-frame errors and `j` union units.
    for (j, cell) in row.iter_mut().enumerate() {
        *cell = (j as f32, j);
    }
}

/// Compute one row of the stack alignment DP for `relation_frame` against `obs_stack`.
fn advance_stack_dp_row(
    relation_frame: NeuronState,
    obs_stack: &[NeuronState],
    prev: &[(f32, usize)],
    curr: &mut [(f32, usize)],
) {

    // Evaluate missing, extra, and same-neuron match transitions for each observation frame.
    for (idx, &obs_frame) in obs_stack.iter().enumerate() {
        let j = idx + 1;
        let from_missing = (prev[j].0 + 1.0, prev[j].1 + 1);
        let from_extra = (curr[j - 1].0 + 1.0, curr[j - 1].1 + 1);
        let mut best = pick_better_dp_cell(from_extra, from_missing);
        if relation_frame.neuron_id == obs_frame.neuron_id {
            let frame_error = if relation_frame == obs_frame { 0.0 } else { 1.0 };
            let from_match = (prev[idx].0 + frame_error, prev[idx].1 + 1);
            best = pick_better_dp_cell(from_match, best);
        }
        curr[j] = best;
    }
}

/// Run the rolling-row stack alignment DP inside caller-provided `prev` and `curr` buffers.
fn run_stack_dp<'a>(
    relation_stack: &[NeuronState],
    obs_stack: &[NeuronState],
    mut prev: &'a mut [(f32, usize)],
    mut curr: &'a mut [(f32, usize)],
) -> (f32, usize) {

    // Initialize row 0 (`i = 0`) for matching an empty prefix of `relation_stack`.
    let cols = obs_stack.len() + 1;
    init_stack_dp_row(&mut prev[..cols]);

    // Advance one row per frame in `relation_stack` and swap the rolling row slices.
    for (row_idx, &relation_frame) in relation_stack.iter().enumerate() {
        let missing_cost = row_idx + 1;
        curr[0] = (missing_cost as f32, missing_cost);
        advance_stack_dp_row(relation_frame, obs_stack, &prev[..cols], &mut curr[..cols]);
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[obs_stack.len()]
}

/// Align one end's `relation_stack` against `obs_stack` in order by matching `neuron_id` (bottom -> top),
/// returning `(unit_errors_sum, total_union_units)`.
///
/// Uses exact LCS DP (stacks are tiny: typically 1–6 frames!) so matched levels maximize matches
/// in order, with each matched level scoring `0.0` (exact `(phase_id, lap)`) or `1.0` (mismatch),
/// each missing level scoring `1.0`, and each extra level scoring `1.0`.
fn score_end_stack(relation_stack: &[NeuronState], obs_stack: &[NeuronState]) -> (f32, usize) {

    // Handle empty, identical, and single-frame stacks without running the general DP.
    let m = relation_stack.len();
    let n = obs_stack.len();
    if m == 0 || n == 0 {
        let count = m.max(n);
        return (count as f32, count);
    }
    if relation_stack == obs_stack {
        return (0.0, m);
    }
    if m == 1 && n == 1 {
        let same_neuron = relation_stack[0].neuron_id == obs_stack[0].neuron_id;
        return if same_neuron { (1.0, 1) } else { (2.0, 2) };
    }

    // Use stack-allocated rolling rows for all normal Call depths to avoid per-call heap allocations.
    if n <= STACK_DP_INLINE_LIMIT {
        let mut prev = [(0.0f32, 0usize); STACK_DP_INLINE_LIMIT + 1];
        let mut curr = [(0.0f32, 0usize); STACK_DP_INLINE_LIMIT + 1];
        return run_stack_dp(relation_stack, obs_stack, &mut prev, &mut curr);
    }

    // Fallback to heap buffers only for unusually deep stacks exceeding `STACK_DP_INLINE_LIMIT`.
    let mut prev = vec![(0.0f32, 0usize); n + 1];
    let mut curr = vec![(0.0f32, 0usize); n + 1];
    run_stack_dp(relation_stack, obs_stack, &mut prev, &mut curr)
}

/// Match `relation` against an oriented concrete observation `(obs_a, obs_b, obs_off)`.
///
/// Hard precondition (Static baseline):
/// 1. `obs_off == relation.offset`
/// 2. Top `(neuron, phase_id, lap)` matches on both ends
/// 3. Symmetric union stack error across both ends combined `< 0.5` (`1 - error > error`, strict majority match).
///
/// Returns `Some(error)` in `[0.0, 0.5)` on match, else `None`.
pub fn match_oriented(
    relation: &Relation,
    obs_a: &[NeuronState],
    obs_b: &[NeuronState],
    obs_off: &Offset,
) -> Option<f32> {

    // Require exact offset match and exact top `(neuron_id, phase_id, lap)` match on both ends.
    if obs_off != &relation.offset {
        return None;
    }
    let ra_top = relation.end_a.last()?;
    let rb_top = relation.end_b.last()?;
    let oa_top = obs_a.last()?;
    let ob_top = obs_b.last()?;
    if oa_top != ra_top || ob_top != rb_top {
        return None;
    }

    // Fast path when both full stacks match identically (error = 0.0).
    if relation.end_a == obs_a && relation.end_b == obs_b {
        return Some(0.0);
    }

    // Score lower stacks via symmetric union error and accept strict majority match (`error < 0.5`).
    let (err_a, units_a) = score_end_stack(&relation.end_a[..relation.end_a.len() - 1], &obs_a[..obs_a.len() - 1]);
    let (err_b, units_b) = score_end_stack(&relation.end_b[..relation.end_b.len() - 1], &obs_b[..obs_b.len() - 1]);
    let total_units = (units_a + 1) + (units_b + 1);
    let total_err = err_a + err_b;
    let error = total_err / (total_units as f32);
    if error < 0.5 {
        Some(error)
    } else {
        None
    }
}

/// Match `relation` against an `EdgeSnapshot` in either orientation (forward or reversed).
/// Returns `Some((error, is_forward))` picking the lower error if both match.
pub fn match_snap_either(relation: &Relation, snap: &EdgeSnapshot) -> Option<(f32, bool)> {

    // Score forward and reversed orientations and return the lower-error match.
    let fwd = match_oriented(relation, &snap.end_a, &snap.end_b, &snap.offset);
    let rev = match_oriented(relation, &snap.end_b, &snap.end_a, &snap.offset.negated());
    match (fwd, rev) {
        (Some(ef), Some(er)) => {
            if ef <= er {
                Some((ef, true))
            } else {
                Some((er, false))
            }
        }
        (Some(ef), None) => Some((ef, true)),
        (None, Some(er)) => Some((er, false)),
        (None, None) => None,
    }
}
