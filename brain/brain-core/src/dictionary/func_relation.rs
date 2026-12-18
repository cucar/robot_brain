use serde::{Deserialize, Serialize};

use crate::core::{EdgeSnapshot, Offset};
use crate::types::*;

/// A directed relation link along a function's continuous thread (`end_a -> end_b`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FuncRelation {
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

impl FuncRelation {
    #[inline]
    pub fn top_a(&self) -> NeuronState {
        *self.end_a.last().expect("FuncRelation.end_a must be non-empty")
    }

    #[inline]
    pub fn top_b(&self) -> NeuronState {
        *self.end_b.last().expect("FuncRelation.end_b must be non-empty")
    }

    /// Structural key (ignoring `relation_id`), used for exact equality / uniqueness checks.
    pub fn structural_eq(&self, other: &FuncRelation) -> bool {
        self.offset == other.offset && self.end_a == other.end_a && self.end_b == other.end_b
    }

    /// Structural equality against either forward or reversed orientation of `other`.
    pub fn matches_undirected_exact(&self, other: &FuncRelation) -> bool {
        self.structural_eq(other)
            || (self.offset == other.offset.negated() && self.end_a == other.end_b && self.end_b == other.end_a)
    }

    /// Build a `FuncRelation` from an oriented concrete `EdgeSnapshot`.
    pub fn from_snap(relation_id: RelationId, snap: &EdgeSnapshot) -> FuncRelation {
        FuncRelation {
            relation_id,
            offset: snap.offset.clone(),
            end_a: snap.end_a.clone(),
            end_b: snap.end_b.clone(),
        }
    }

    /// Return a reversed copy (`end_b -> end_a`, `-offset`) keeping the same `relation_id`.
    pub fn reversed(&self) -> FuncRelation {
        FuncRelation {
            relation_id: self.relation_id,
            offset: self.offset.negated(),
            end_a: self.end_b.clone(),
            end_b: self.end_a.clone(),
        }
    }

    /// Whether `self` mentions `neuron_id` anywhere in `end_a` or `end_b` (returning the lowest stack depth from top: `0` = top).
    pub fn stack_depths_of(&self, neuron_id: NeuronId) -> Vec<u32> {
        let mut depths = Vec::new();
        for stack in [&self.end_a, &self.end_b] {
            let n = stack.len();
            for (idx, frame) in stack.iter().enumerate() {
                if frame.neuron_id == neuron_id {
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

/// Align one end's `relation_stack` against `obs_stack` in order by matching `neuron_id` (bottom -> top),
/// returning `(unit_errors_sum, total_union_units)`.
///
/// Uses exact LCS DP (stacks are tiny: typically 1–6 frames!) so matched levels maximize matches
/// in order, with each matched level scoring `0.0` (exact `(phase_id, lap)`) or `1.0` (mismatch),
/// each missing level scoring `1.0`, and each extra level scoring `1.0`.
fn score_end_stack(relation_stack: &[NeuronState], obs_stack: &[NeuronState]) -> (f32, usize) {
    let m = relation_stack.len();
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
            // Option 1: match relation_stack[i] with obs_stack[j] if same neuron
            if i < m && j < n && relation_stack[i].neuron_id == obs_stack[j].neuron_id {
                let frame_err = if relation_stack[i] == obs_stack[j] {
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
            // Option 2: missing level (in relation_stack, absent from obs_stack)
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
            // Option 3: extra level (in obs_stack, absent from relation_stack)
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

/// Match `relation` against an oriented concrete observation `(obs_a, obs_b, obs_off)`.
///
/// Hard precondition (Static baseline):
/// 1. `obs_off == relation.offset`
/// 2. Top `(neuron, phase_id, lap)` matches on both ends
/// 3. Symmetric union stack error across both ends combined `< 0.5` (`1 - error > error`, strict majority match).
///
/// Returns `Some(error)` in `[0.0, 0.5)` on match, else `None`.
pub fn match_oriented(
    relation: &FuncRelation,
    obs_a: &[NeuronState],
    obs_b: &[NeuronState],
    obs_off: &Offset,
) -> Option<f32> {
    if obs_off != &relation.offset {
        return None;
    }
    let ra_top = relation.end_a.last()?;
    let rb_top = relation.end_b.last()?;
    let oa_top = obs_a.last()?;
    let ob_top = obs_b.last()?;
    // Top hard gate (Static exact)
    if oa_top != ra_top || ob_top != rb_top {
        return None;
    }
    // Fast path: exact full-stack equality (common case)
    if relation.end_a == obs_a && relation.end_b == obs_b {
        return Some(0.0);
    }
    // Symmetric union stack error across both ends combined
    // Top frames are guaranteed matched with 0 error; score lower frames + top frames together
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
pub fn match_snap_either(relation: &FuncRelation, snap: &EdgeSnapshot) -> Option<(f32, bool)> {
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
