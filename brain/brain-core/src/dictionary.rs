/// Function definitions (Origin-Free Thread Model, D15), Static `FuncRelation`s,
/// hard gate + symmetric union stack error (D34), and per-edge `D54` threshold (`error < 0.5`).
///
/// Note: Functions are owned directly by their interneurons (`Neuron.defs`, D53/D56).
/// This module holds the pure types and matching/description logic.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::types::*;

/// A directed relation link along a function's continuous thread (`end_a -> end_b`, D34).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FuncRelation {
    /// Local monotonic ID allocated from owning `Neuron.next_rel_id`.
    pub rel_id: RelId,
    /// Fixed direction-only base touch-point offset in `{-1, 0, +1}^d`, oriented `end_a -> end_b`.
    pub offset: Offset,
    /// Bottom (base) -> top `RelStackFrame`s at the near bead.
    pub end_a: Vec<RelStackFrame>,
    /// Bottom (base) -> top `RelStackFrame`s at the far bead.
    pub end_b: Vec<RelStackFrame>,
}

impl FuncRelation {
    #[inline]
    pub fn top_a(&self) -> RelStackFrame {
        *self.end_a.last().expect("FuncRelation.end_a must be non-empty")
    }

    #[inline]
    pub fn top_b(&self) -> RelStackFrame {
        *self.end_b.last().expect("FuncRelation.end_b must be non-empty")
    }

    /// Structural key (ignoring `rel_id`), used for exact equality / uniqueness checks.
    pub fn structural_eq(&self, other: &FuncRelation) -> bool {
        self.offset == other.offset && self.end_a == other.end_a && self.end_b == other.end_b
    }

    /// Structural equality against either forward or reversed orientation of `other`.
    pub fn matches_undirected_exact(&self, other: &FuncRelation) -> bool {
        self.structural_eq(other)
            || (self.offset == other.offset.negated() && self.end_a == other.end_b && self.end_b == other.end_a)
    }

    /// Build a `FuncRelation` from an oriented concrete `EdgeSnapshot`.
    pub fn from_snap(rel_id: RelId, snap: &EdgeSnapshot) -> FuncRelation {
        FuncRelation {
            rel_id,
            offset: snap.offset.clone(),
            end_a: snap.end_a.iter().map(SnapFrame::to_rel_frame).collect(),
            end_b: snap.end_b.iter().map(SnapFrame::to_rel_frame).collect(),
        }
    }

    /// Return a reversed copy (`end_b -> end_a`, `-offset`) keeping the same `rel_id`.
    pub fn reversed(&self) -> FuncRelation {
        FuncRelation {
            rel_id: self.rel_id,
            offset: self.offset.negated(),
            end_a: self.end_b.clone(),
            end_b: self.end_a.clone(),
        }
    }

    /// Whether `self` mentions `neuron` anywhere in `end_a` or `end_b` (returning the lowest stack depth from top: `0` = top).
    pub fn stack_depths_of(&self, neuron: NeuronId) -> Vec<u32> {
        let mut depths = Vec::new();
        for stack in [&self.end_a, &self.end_b] {
            let n = stack.len();
            for (idx, frame) in stack.iter().enumerate() {
                if frame.neuron == neuron {
                    let depth = (n - 1 - idx) as u32;
                    if !depths.contains(&depth) {
                        depths.push(depth);
                    }
                }
            }
        }
        depths
    }
}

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

/// Align one end's `rel_stack` against `obs_stack` in order by matching `neuron` (bottom -> top),
/// returning `(unit_errors_sum, total_union_units)`.
///
/// Uses exact LCS DP (stacks are tiny: typically 1–6 frames!) so matched levels maximize matches
/// in order, with each matched level scoring `0.0` (exact `(phase_id, lap)`) or `1.0` (mismatch),
/// each missing level scoring `1.0`, and each extra level scoring `1.0`.
fn score_end_stack(rel_stack: &[RelStackFrame], obs_stack: &[SnapFrame]) -> (f32, usize) {
    let m = rel_stack.len();
    let n = obs_stack.len();
    if m == 0 && n == 0 {
        return (0.0, 0);
    }
    // DP maximizing `(matched_count, exact_matches)` — equivalently minimizing `(union_units, unit_errors)`
    // wait: for fixed `m` and `n`, `union_units = m + n - matched_count`, and
    // `unit_errors = (m - matched_count) + (n - matched_count) + mismatched_among_matched
    //             = m + n - 2 * matched_count + mismatched_among_matched`.
    // Because we want minimum `error = unit_errors / union_units`, minimizing `(unit_errors, union_units)`
    // is exact for these small stacks!
    let mut best_err = vec![vec![f32::INFINITY; n + 1]; m + 1];
    let mut best_units = vec![vec![usize::MAX; n + 1]; m + 1];
    best_err[0][0] = 0.0;
    best_units[0][0] = 0;
    for i in 0..=m {
        for j in 0..=n {
            let cur_e = best_err[i][j];
            let cur_u = best_units[i][j];
            if !cur_e.is_finite() {
                continue;
            }
            // Option 1: match rel_stack[i] with obs_stack[j] if same neuron
            if i < m && j < n && rel_stack[i].neuron == obs_stack[j].neuron {
                let frame_err = if rel_stack[i].phase_id == obs_stack[j].phase_id
                    && rel_stack[i].lap == obs_stack[j].lap
                {
                    0.0
                } else {
                    1.0
                };
                let ne = cur_e + frame_err;
                let nu = cur_u + 1;
                if ne < best_err[i + 1][j + 1]
                    || (ne == best_err[i + 1][j + 1] && nu < best_units[i + 1][j + 1])
                {
                    best_err[i + 1][j + 1] = ne;
                    best_units[i + 1][j + 1] = nu;
                }
            }
            // Option 2: missing level (in rel_stack, absent from obs_stack)
            if i < m {
                let ne = cur_e + 1.0;
                let nu = cur_u + 1;
                if ne < best_err[i + 1][j]
                    || (ne == best_err[i + 1][j] && nu < best_units[i + 1][j])
                {
                    best_err[i + 1][j] = ne;
                    best_units[i + 1][j] = nu;
                }
            }
            // Option 3: extra level (in obs_stack, absent from rel_stack)
            if j < n {
                let ne = cur_e + 1.0;
                let nu = cur_u + 1;
                if ne < best_err[i][j + 1]
                    || (ne == best_err[i][j + 1] && nu < best_units[i][j + 1])
                {
                    best_err[i][j + 1] = ne;
                    best_units[i][j + 1] = nu;
                }
            }
        }
    }
    (best_err[m][n], best_units[m][n])
}

/// Match `rel` against an oriented concrete observation `(obs_a, obs_b, obs_off)` (D34).
///
/// Hard precondition (Static baseline):
/// 1. `obs_off == rel.offset`
/// 2. Top `(neuron, phase_id, lap)` matches on both ends
/// 3. Symmetric union stack error across both ends combined `< 0.5` (`1 - error > error`, D54).
///
/// Returns `Some(error)` in `[0.0, 0.5)` on match, else `None`.
pub fn match_oriented(
    rel: &FuncRelation,
    obs_a: &[SnapFrame],
    obs_b: &[SnapFrame],
    obs_off: &Offset,
) -> Option<f32> {
    if obs_off != &rel.offset {
        return None;
    }
    let ra_top = rel.end_a.last()?;
    let rb_top = rel.end_b.last()?;
    let oa_top = obs_a.last()?;
    let ob_top = obs_b.last()?;
    // Top hard gate (Static exact)
    if oa_top.neuron != ra_top.neuron
        || oa_top.phase_id != ra_top.phase_id
        || oa_top.lap != ra_top.lap
    {
        return None;
    }
    if ob_top.neuron != rb_top.neuron
        || ob_top.phase_id != rb_top.phase_id
        || ob_top.lap != rb_top.lap
    {
        return None;
    }
    // Fast path: exact full-stack equality (common case)
    if rel.end_a.len() == obs_a.len()
        && rel.end_b.len() == obs_b.len()
        && rel
            .end_a
            .iter()
            .zip(obs_a.iter())
            .all(|(r, o)| r.neuron == o.neuron && r.phase_id == o.phase_id && r.lap == o.lap)
        && rel
            .end_b
            .iter()
            .zip(obs_b.iter())
            .all(|(r, o)| r.neuron == o.neuron && r.phase_id == o.phase_id && r.lap == o.lap)
    {
        return Some(0.0);
    }
    // Symmetric union stack error across both ends combined
    // Top frames are guaranteed matched with 0 error; score lower frames + top frames together
    let (err_a, units_a) = score_end_stack(&rel.end_a[..rel.end_a.len() - 1], &obs_a[..obs_a.len() - 1]);
    let (err_b, units_b) = score_end_stack(&rel.end_b[..rel.end_b.len() - 1], &obs_b[..obs_b.len() - 1]);
    let total_units = (units_a + 1) + (units_b + 1);
    let total_err = err_a + err_b;
    let error = total_err / (total_units as f32);
    if error < 0.5 {
        Some(error)
    } else {
        None
    }
}

/// Match `rel` against an `EdgeSnapshot` in either orientation (forward or reversed).
/// Returns `Some((error, is_forward))` picking the lower error if both match.
pub fn match_snap_either(rel: &FuncRelation, snap: &EdgeSnapshot) -> Option<(f32, bool)> {
    let fwd = match_oriented(rel, &snap.end_a, &snap.end_b, &snap.offset);
    let rev = match_oriented(rel, &snap.end_b, &snap.end_a, &snap.offset.negated());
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
