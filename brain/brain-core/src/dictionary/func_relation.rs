use serde::{Deserialize, Serialize};

use crate::core::{EdgeSnapshot, Offset};
use crate::types::*;

/// A directed relation link along a function's continuous thread (`end_a -> end_b`, D34).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FuncRelation {
    /// Local monotonic ID allocated from owning `Neuron.next_rel_id`.
    pub rel_id: RelId,
    /// Fixed direction-only base touch-point offset in `{-1, 0, +1}^d`, oriented `end_a -> end_b`.
    pub offset: Offset,
    /// Bottom (base) -> top `NeuronState`s at the near bead.
    pub end_a: Vec<NeuronState>,
    /// Bottom (base) -> top `NeuronState`s at the far bead.
    pub end_b: Vec<NeuronState>,
}

impl FuncRelation {
    #[inline]
    pub fn top_a(&self) -> NeuronState {
        *self.end_a.last().expect("FuncRelation.end_a must be non-empty")
    }

    #[inline]
    pub fn top_b(&self) -> NeuronState {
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
            end_a: snap.end_a.clone(),
            end_b: snap.end_b.clone(),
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
                if frame.neuron_id == neuron {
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

/// Align one end's `rel_stack` against `obs_stack` in order by matching `neuron_id` (bottom -> top),
/// returning `(unit_errors_sum, total_union_units)`.
///
/// Uses exact LCS DP (stacks are tiny: typically 1–6 frames!) so matched levels maximize matches
/// in order, with each matched level scoring `0.0` (exact `(phase_id, lap)`) or `1.0` (mismatch),
/// each missing level scoring `1.0`, and each extra level scoring `1.0`.
fn score_end_stack(rel_stack: &[NeuronState], obs_stack: &[NeuronState]) -> (f32, usize) {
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
    // The two tables, row-major with `n + 1` columns: on the stack for small stacks, on the heap past that.
    const SMALL: usize = 81;
    let width = n + 1;
    let cells = (m + 1) * width;
    let mut small_err = [f32::INFINITY; SMALL];
    let mut small_units = [usize::MAX; SMALL];
    let mut large_err: Vec<f32> = Vec::new();
    let mut large_units: Vec<usize> = Vec::new();
    let (best_err, best_units): (&mut [f32], &mut [usize]) = if cells <= SMALL {
        (&mut small_err[..cells], &mut small_units[..cells])
    } else {
        large_err.resize(cells, f32::INFINITY);
        large_units.resize(cells, usize::MAX);
        (&mut large_err[..], &mut large_units[..])
    };
    let at = |i: usize, j: usize| i * width + j;
    best_err[0] = 0.0;
    best_units[0] = 0;
    for i in 0..=m {
        for j in 0..=n {
            let cur_e = best_err[at(i, j)];
            let cur_u = best_units[at(i, j)];
            if !cur_e.is_finite() {
                continue;
            }
            // Option 1: match rel_stack[i] with obs_stack[j] if same neuron
            if i < m && j < n && rel_stack[i].neuron_id == obs_stack[j].neuron_id {
                let frame_err = if rel_stack[i] == obs_stack[j] {
                    0.0
                } else {
                    1.0
                };
                let ne = cur_e + frame_err;
                let nu = cur_u + 1;
                let to = at(i + 1, j + 1);
                if ne < best_err[to] || (ne == best_err[to] && nu < best_units[to]) {
                    best_err[to] = ne;
                    best_units[to] = nu;
                }
            }
            // Option 2: missing level (in rel_stack, absent from obs_stack)
            if i < m {
                let ne = cur_e + 1.0;
                let nu = cur_u + 1;
                let to = at(i + 1, j);
                if ne < best_err[to] || (ne == best_err[to] && nu < best_units[to]) {
                    best_err[to] = ne;
                    best_units[to] = nu;
                }
            }
            // Option 3: extra level (in obs_stack, absent from rel_stack)
            if j < n {
                let ne = cur_e + 1.0;
                let nu = cur_u + 1;
                let to = at(i, j + 1);
                if ne < best_err[to] || (ne == best_err[to] && nu < best_units[to]) {
                    best_err[to] = ne;
                    best_units[to] = nu;
                }
            }
        }
    }
    (best_err[at(m, n)], best_units[at(m, n)])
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
    obs_a: &[NeuronState],
    obs_b: &[NeuronState],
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
    if oa_top != ra_top || ob_top != rb_top {
        return None;
    }
    // Fast path: exact full-stack equality (common case)
    if rel.end_a == obs_a && rel.end_b == obs_b {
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
