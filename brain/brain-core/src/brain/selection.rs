/// Selection (§8, R45–R49):
///
/// 1. Match (`R49`): strike any standing inference targeting an interneuron whose already-happened
///    child nodes fail `credit > charge`.
/// 2. Electorate (`R46`, `R48`): under strict 1-to-1 coverage (`D24`), an activation's covering
///    ancestors form a single linear `covered_by` chain. A covered activation is silenced in every
///    dimension where any covering ancestor has an inference for `ahead`, and heard otherwise.
/// 3. Resolution (`R47`): share-weighted vote accumulation per `(DimensionId, Position)`.

use rustc_hash::FxHashMap;

use super::types::Cand;
use crate::brain::{Brain, Output};
use crate::core::{Axes, Position};
use crate::types::*;

impl Brain {
    /// Expand every non-struck inference on activation `aid` into base `(NeuronId, Position, strength, estimate)`
    /// predictions landing at `ahead = fno + 1` (R46).
    fn infer_ahead(
        &self,
        aid: ActivationId,
        ahead: FrameNumber,
        memo: &mut FxHashMap<(NeuronId, PhaseId, Position), Vec<(NeuronId, Position)>>,
    ) -> Vec<(NeuronId, Position, f64, f64)> {
        let Some(a) = self.thalamus.board.act(aid) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for inf in &a.inferences {
            if inf.struck || !self.thalamus.registry.is_alive(inf.target_neuron) {
                continue;
            }
            let at = a.pos.plus_offset(&inf.offset);
            if (at[0] as FrameNumber) < ahead {
                continue;
            }
            let expanded = memo
                .entry((inf.target_neuron, inf.target_phase, at.clone()))
                .or_insert_with(|| self.expand_from(inf.target_neuron, inf.target_phase, at, ahead))
                .clone();
            for (n, p) in expanded {
                if (p[0] as FrameNumber) != ahead {
                    continue;
                }
                let nn = &self.thalamus.registry[n];
                let pp = Position::make(p.len(), |d| if nn.axes.has(d) { p[d] } else { 0 });
                out.push((n, pp, inf.strength, inf.estimate));
            }
        }
        out
    }

    /// Run matching, electorate inhibition, and resolution for `ahead = frame_no + 1` (§8).
    pub(crate) fn select(&mut self) -> Vec<Output> {
        let fno = self.frame_no;
        let ahead = fno + 1;
        self.match_board();

        // Collect all open activations whose inferences could still reach `ahead`
        let mut cands: Vec<ActivationId> = self
            .thalamus
            .board
            .activations
            .values()
            .filter(|a| !a.inferences.is_empty() && (a.pos[0] as FrameNumber) + a.reach_t as FrameNumber >= ahead)
            .map(|a| a.id)
            .collect();
        cands.sort_unstable();

        let mut memo: FxHashMap<(NeuronId, PhaseId, Position), Vec<(NeuronId, Position)>> = FxHashMap::default();
        let mut dims_of: FxHashMap<ActivationId, Vec<DimensionId>> = FxHashMap::default();
        let mut voters: Vec<(ActivationId, Vec<(NeuronId, Position, f64, f64)>)> = Vec::new();

        for aid in cands {
            let preds = self.infer_ahead(aid, ahead, &mut memo);
            if preds.is_empty() {
                continue;
            }
            // Walk up the 1-to-1 `covered_by` ancestor chain (R48)
            let mut silenced: Vec<DimensionId> = Vec::new();
            let mut cur = self.thalamus.board.act(aid).and_then(|a| a.covered_by).map(|p| p.activation_id);
            let mut depth = 0usize;
            while let Some(parent_id) = cur {
                depth += 1;
                if depth > MAX_CALL_DEPTH {
                    break;
                }
                if !dims_of.contains_key(&parent_id) {
                    let mut v: Vec<DimensionId> = self
                        .infer_ahead(parent_id, ahead, &mut memo)
                        .iter()
                        .filter_map(|(n, _, _, _)| self.thalamus.registry[*n].dim)
                        .collect();
                    v.sort_unstable();
                    v.dedup();
                    dims_of.insert(parent_id, v);
                }
                for &d in &dims_of[&parent_id] {
                    if !silenced.contains(&d) {
                        silenced.push(d);
                    }
                }
                cur = self.thalamus.board.act(parent_id).and_then(|a| a.covered_by).map(|p| p.activation_id);
            }

            let kept: Vec<(NeuronId, Position, f64, f64)> = preds
                .into_iter()
                .filter(|(n, _, _, _)| {
                    self.thalamus.registry[*n]
                        .dim
                        .map_or(true, |d| !silenced.contains(&d))
                })
                .collect();
            if !kept.is_empty() {
                voters.push((aid, kept));
            }
        }

        self.last_stats.voters = voters.len();
        self.last_stats.voters_above_base = voters
            .iter()
            .filter(|(aid, _)| self.thalamus.board.act(*aid).map_or(false, |a| a.height > 0))
            .count();

        // Resolution (R47): share-weighted estimate for actions, share sum for events
        let mut table: FxHashMap<(DimensionId, Position), FxHashMap<u32, Cand>> = FxHashMap::default();
        let mut voters_at: FxHashMap<(DimensionId, Position), usize> = FxHashMap::default();

        for (_, named) in &voters {
            let mut totals: FxHashMap<(DimensionId, Position), f64> = FxHashMap::default();
            for (n, p, s, _) in named {
                let Some(d) = self.thalamus.registry[*n].dim else {
                    continue;
                };
                *totals.entry((d, p.clone())).or_default() += s;
            }
            for k in totals.keys() {
                *voters_at.entry(k.clone()).or_default() += 1;
            }
            for (n, p, s, e) in named {
                let nn = &self.thalamus.registry[*n];
                let Some(d) = nn.dim else {
                    continue;
                };
                let total = totals[&(d, p.clone())];
                if total <= 0.0 {
                    continue;
                }
                let share = s / total;
                let c = table
                    .entry((d, p.clone()))
                    .or_default()
                    .entry(nn.bucket)
                    .or_insert(Cand { share: 0.0, weighted: 0.0 });
                c.share += share;
                c.weighted += share * e;
            }
        }

        let mut winners = Vec::new();
        let mut keys: Vec<(DimensionId, Position)> = table.keys().cloned().collect();
        keys.sort();
        for key in keys {
            let cands_map = &table[&key];
            let dim = &self.dims[key.0 as usize];
            let mut best: Option<(u32, f64, f64)> = None;
            for (&bucket, c) in cands_map {
                let est = if c.share > 0.0 { c.weighted / c.share } else { 0.0 };
                let better = match best {
                    None => true,
                    Some((bb, be, bs)) => match dim.kind {
                        NeuronKind::Action => {
                            (est - be).abs() > 1e-12 && est > be
                                || ((est - be).abs() <= 1e-12
                                    && (c.share > bs + 1e-12 || ((c.share - bs).abs() <= 1e-12 && bucket < bb)))
                        }
                        _ => c.share > bs + 1e-12 || ((c.share - bs).abs() <= 1e-12 && bucket < bb),
                    },
                };
                if better {
                    best = Some((bucket, est, c.share));
                }
            }
            let Some((bucket, estimate, share)) = best else {
                continue;
            };
            if dim.kind == NeuronKind::Action && estimate < 0.0 && self.policy.action == ActionPolicy::Nothing {
                continue;
            }
            let pos = key.1.with(0, ahead as i32);
            winners.push(Output {
                dim: key.0,
                bucket,
                pos,
                kind: dim.kind,
                estimate,
                share,
                voters: voters_at[&key],
            });
        }
        winners
    }

    // ───────────────────────────── Match (R49) ─────────────────────────────

    /// Strike standing inferences targeting an interneuron whose already-happened children do not
    /// pay (`credit <= charge`, R49).
    fn match_board(&mut self) {
        let fno = self.frame_no;
        // Build fast lookup by frame of `(neuron, phase_id, axes, pos)` that actually stood
        let mut stood_by_frame: FxHashMap<FrameNumber, Vec<(NeuronId, PhaseId, Axes, Position)>> =
            FxHashMap::default();
        for a in self.thalamus.board.activations.values() {
            stood_by_frame
                .entry(a.pos[0] as FrameNumber)
                .or_default()
                .push((a.neuron, a.phase_id, a.axes.clone(), a.pos.clone()));
            for (pt_f, pt_phase, pt_pos) in &a.past_tips {
                stood_by_frame
                    .entry(*pt_f)
                    .or_default()
                    .push((a.neuron, *pt_phase, a.axes.clone(), pt_pos.clone()));
            }
        }

        let has_stood = |neuron: NeuronId, phase: PhaseId, q: &Position| -> bool {
            let Some(list) = stood_by_frame.get(&(q[0] as FrameNumber)) else {
                return false;
            };
            let is_inter = self.thalamus.registry.get(neuron).map_or(false, |f| f.kind == NeuronKind::Inter);
            list.iter().any(|(n, p, axes, pos)| {
                if *n != neuron {
                    return false;
                }
                if is_inter && *p != phase {
                    return false;
                }
                let dlen = pos.len().max(q.len());
                (0..dlen).all(|d| !axes.has(d) || pos[d] == q[d])
            })
        };

        let mut strikes: Vec<(ActivationId, usize)> = Vec::new();
        let mut memo: FxHashMap<(NeuronId, PhaseId, Position), bool> = FxHashMap::default();

        for (&aid, a) in &self.thalamus.board.activations {
            for (k, inf) in a.inferences.iter().enumerate() {
                if inf.struck {
                    continue;
                }
                let is_inter = self
                    .thalamus
                    .registry
                    .get(inf.target_neuron)
                    .map_or(false, |t| t.alive && t.kind == NeuronKind::Inter);
                if !is_inter {
                    continue;
                }
                let at = a.pos.plus_offset(&inf.offset);
                let ok = *memo
                    .entry((inf.target_neuron, inf.target_phase, at.clone()))
                    .or_insert_with(|| {
                        let Some(nodes) = self.expand_once(inf.target_neuron, inf.target_phase, &at) else {
                            return true;
                        };
                        let (mut credit, mut charge, mut judged) = (0usize, 0usize, 0usize);
                        for (cn, cp, cpos) in nodes {
                            if (cpos[0] as FrameNumber) > fno {
                                continue;
                            }
                            judged += 1;
                            if has_stood(cn, cp, &cpos) {
                                credit += 1;
                            } else {
                                charge += 1;
                            }
                        }
                        judged == 0 || credit > charge
                    });
                if !ok {
                    strikes.push((aid, k));
                }
            }
        }

        for (aid, k) in strikes {
            if let Some(a) = self.thalamus.board.act_mut(aid) {
                a.inferences[k].struck = true;
            }
        }
    }
}
