/// Selection (§8, R35, R37, R46–R48, D51):
///
/// 1. Electorate (`R46`, `R48`): every alive activation at `0 <= age < T` reads its neuron's `H`
///    observations live at `(phase_id, offset_t = age + 1)` and proposes the base symbols they name.
///    Under strict 1-to-1 coverage (`D24`), an activation's covering ancestors form a single linear `covered_by` chain.
///    A covered activation is silenced in every dimension where any covering ancestor has recorded outcomes for `f + 1`.
/// 2. Resolution (`R47`): per `(NeuronDimensionId, Position)`, an action neuron dimension resolves by the weighted mean of
///    per-voter `mean |r|`-normalized estimates, each weighted `sqrt(count) * (1 + height) * recency`, with
///    vote-time exploration (`R37`) and the action policy (`D51`) when every candidate is negative.
///    An event neuron dimension resolves by voter share times recency.
///    Under `ActionPolicy::Nothing` an action neuron dimension outputs nothing where silence holds a larger share than any action.
///    A voter's recency is `1 / (gap + 1)`, where `gap` counts the frames from the last frame it covers to the current one.

use std::collections::BTreeSet;

use rustc_hash::FxHashMap;

use super::types::{Cand, Proposal};
use crate::brain::{Brain, Output};
use crate::core::Position;
use crate::storage::{OutcomeTally, OutcomeTarget};
use crate::types::*;

impl Brain {
    /// Turn what one activation's neuron recorded at its `(phase_id, offset_t = age + 1)` into the
    /// base symbols it proposes for `ahead` (R46), one entry per symbol and position.
    fn list_proposals(&self, aid: ActivationId, tallies: &[OutcomeTally], ahead: FrameNumber) -> Vec<Proposal> {

        let Some(a) = self.thalamus.board.act(aid) else {
            return Vec::new();
        };
        let dim_count = self.activation_dimensions.len();
        let mut merged: FxHashMap<(NeuronDimensionId, Position, Option<u32>), (u32, f64, f64)> = FxHashMap::default();
        for tally in tallies {

            // Silence in an action neuron dimension is proposed for the frame ahead, at zero in space.
            let named = match tally.target {
                OutcomeTarget::Neuron(neuron, _) => neuron,
                OutcomeTarget::Silent(neuron_dim) => {
                    let silent_act_dims = self.neuron_dimension_activation_dimensions(neuron_dim);
                    let pos = Position::make(dim_count, |d| if d == 0 { Some(ahead as i32) } else { silent_act_dims.has(d).then_some(0) });
                    merged.entry((neuron_dim, pos, None)).or_insert((0, 0.0, 0.0)).0 += tally.count;
                    continue;
                }
            };
            let Some(target) = self.thalamus.registry.get(named) else {
                continue;
            };
            if !target.alive {
                continue;
            }

            // Only a base target proposes: it stands where the offset puts it.
            // An outcome naming a function waits for higher-level expansion and proposes nothing.
            let Some(neuron_dim) = target.neuron_dimension else {
                continue;
            };
            if target.kind == NeuronKind::Inter {
                continue;
            }
            let target_act_dims = self.neuron_dimension_activation_dimensions(neuron_dim);
            let pos = Position::make(dim_count, |d| {
                if d == 0 {
                    Some(ahead as i32)
                } else if target_act_dims.has(d) {
                    Some(a.pos[d] + tally.offset[d])
                } else {
                    None
                }
            });
            let slot = merged.entry((neuron_dim, pos, Some(target.bucket))).or_insert((0, 0.0, 0.0));
            slot.0 += tally.count;
            slot.1 += tally.total;
            slot.2 += tally.abs_total;
        }
        let mut proposals: Vec<Proposal> = merged
            .into_iter()
            .map(|((neuron_dimension, pos, bucket), (count, total, abs_total))| Proposal {
                neuron_dimension,
                pos,
                bucket,
                count,
                total,
                abs_total,
            })
            .collect();
        proposals.sort_by(|x, y| (x.neuron_dimension, &x.pos, x.bucket).cmp(&(y.neuron_dimension, &y.pos, y.bucket)));
        proposals
    }

    /// Run electorate inhibition and resolution for `ahead = frame_no + 1` (§8).
    pub(crate) fn select(&mut self) -> Vec<Output> {

        let fno = self.frame_no;
        let ahead = fno + 1;
        let window = self.time_size() as FrameNumber;

        // The electorate: alive activations inside the temporal window; a weak one votes in its own frame only.
        let mut cands: Vec<ActivationId> = self
            .thalamus
            .board
            .activations
            .values()
            .filter(|a| {
                let age = fno - a.pos[0] as FrameNumber;
                age >= 0 && age < window && (a.strong || age == 0)
            })
            .map(|a| a.id)
            .collect();
        cands.sort_unstable();

        // Every covering Call over a candidate is read as well, to learn where it speaks (R48).
        let mut readers: Vec<ActivationId> = cands.clone();
        let mut chain_of: FxHashMap<ActivationId, Vec<ActivationId>> = FxHashMap::default();
        for &aid in &cands {
            let chain: Vec<ActivationId> =
                self.thalamus.board.list_covering_states(aid).iter().map(|s| s.activation_id).collect();
            readers.extend(chain.iter().copied());
            chain_of.insert(aid, chain);
        }
        readers.sort_unstable();
        readers.dedup();

        // Each reads its own neuron's observations live, at its phase and the offset that reaches `ahead`.
        let reads: Vec<(NeuronId, (PhaseId, i32))> = readers
            .iter()
            .filter_map(|aid| self.thalamus.board.act(*aid))
            .map(|a| (a.neuron_id, (a.phase_id, (ahead - a.pos[0] as FrameNumber) as i32)))
            .collect();
        let tallies = self.thalamus.tally_outcomes(reads);
        let mut proposals_of: FxHashMap<ActivationId, Vec<Proposal>> = FxHashMap::default();
        for (aid, found) in readers.iter().zip(tallies) {
            if !found.is_empty() {
                proposals_of.insert(*aid, self.list_proposals(*aid, &found, ahead));
            }
        }

        // A covered activation is silent in each dimension a covering Call over it speaks in (R48).
        let mut voters: Vec<(ActivationId, Vec<Proposal>)> = Vec::new();
        for aid in cands {
            let Some(proposals) = proposals_of.get(&aid) else {
                continue;
            };
            let mut silenced: Vec<NeuronDimensionId> = Vec::new();
            for ancestor in &chain_of[&aid] {
                for p in proposals_of.get(ancestor).map_or(&[][..], |v| v.as_slice()) {
                    if !silenced.contains(&p.neuron_dimension) {
                        silenced.push(p.neuron_dimension);
                    }
                }
            }
            let kept: Vec<Proposal> = proposals
                .iter()
                .filter(|p| !silenced.contains(&p.neuron_dimension))
                .cloned()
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

        // Resolution (R47): a voter weighs each action by its evidence, its height and its recency;
        // events split one vote by count, scaled by recency.
        let mut table: FxHashMap<(NeuronDimensionId, Position), FxHashMap<u32, Cand>> = FxHashMap::default();
        let mut voters_at: FxHashMap<(NeuronDimensionId, Position), usize> = FxHashMap::default();
        let mut untried_at: FxHashMap<(NeuronDimensionId, Position), BTreeSet<u32>> = FxHashMap::default();
        let mut silent_share: FxHashMap<(NeuronDimensionId, Position), f64> = FxHashMap::default();
        for (aid, named) in &voters {
            let Some(voter) = self.thalamus.board.act(*aid) else {
                continue;
            };
            let height = voter.height;

            // A voter covering the current frame counts in full, one that last covered `gap` frames back `1 / (gap + 1)`.
            let gap = (fno - voter.hi[0] as FrameNumber).max(0) as f64;
            let recency = 1.0 / (gap + 1.0);

            // The voter's own totals per neuron dimension and position: every observation, those naming a symbol,
            // and the summed reward magnitude.
            let mut scale: FxHashMap<(NeuronDimensionId, Position), (u32, u32, f64)> = FxHashMap::default();
            for p in named {
                let slot = scale.entry((p.neuron_dimension, p.pos.clone())).or_insert((0, 0, 0.0));
                slot.0 += p.count;
                if p.bucket.is_some() {
                    slot.1 += p.count;
                    slot.2 += p.abs_total;
                }
            }
            for (key, &(_, symbols, _)) in &scale {
                *voters_at.entry(key.clone()).or_default() += 1;

                // An action this voter never observed here is still untried for it (R37).
                // A voter that observed only silence here tried nothing and leaves nothing untried.
                let neuron_dim = &self.neuron_dimensions[key.0 as usize];
                if neuron_dim.kind != NeuronKind::Action || symbols == 0 {
                    continue;
                }
                let untried = untried_at.entry(key.clone()).or_default();
                for bucket in 0..neuron_dim.resolution {
                    if !named
                        .iter()
                        .any(|p| p.neuron_dimension == key.0 && p.pos == key.1 && p.bucket == Some(bucket))
                    {
                        untried.insert(bucket);
                    }
                }
            }
            for p in named {
                let key = (p.neuron_dimension, p.pos.clone());
                let (count, symbols, abs_total) = scale[&key];
                if count == 0 || p.count == 0 {
                    continue;
                }

                // Silence takes its part of the voter's one vote and stands for no bucket.
                let Some(bucket) = p.bucket else {
                    *silent_share.entry(key).or_default() += p.count as f64 / count as f64 * recency;
                    continue;
                };

                // The action's mean reward over the voter's mean reward magnitude, weighted by evidence, height and recency.
                let mean = p.total / p.count as f64;
                let mean_abs = abs_total / symbols as f64;
                let weight = (p.count as f64).sqrt() * (1 + height) as f64 * recency;
                let cand = table.entry(key).or_default().entry(bucket).or_default();
                cand.share += p.count as f64 / count as f64 * recency;
                cand.norm_weighted += weight * if mean_abs > 0.0 { mean / mean_abs } else { 0.0 };
                cand.raw_weighted += weight * mean;
                cand.weight_sum += weight;
            }
        }

        let origin = self.thalamus.board.origin.clone();
        let mut winners = Vec::new();
        let mut keys: Vec<(NeuronDimensionId, Position)> = table.keys().cloned().collect();
        keys.sort();
        for key in keys {
            let neuron_dim = &self.neuron_dimensions[key.0 as usize];
            let is_action = neuron_dim.kind == NeuronKind::Action;

            // The best candidate: by combined normalized estimate for actions, by accumulated share for events.
            let mut best: Option<(u32, f64, f64, f64)> = None;
            for (&bucket, c) in &table[&key] {
                let weighed = is_action && c.weight_sum > 0.0;
                let est = if weighed { c.norm_weighted / c.weight_sum } else { 0.0 };
                let raw = if weighed { c.raw_weighted / c.weight_sum } else { 0.0 };
                let better = match best {
                    None => true,
                    Some((bb, be, bs, _)) => {
                        let by_share = c.share > bs + 1e-12 || ((c.share - bs).abs() <= 1e-12 && bucket < bb);
                        if is_action {
                            est > be + 1e-12 || ((est - be).abs() <= 1e-12 && by_share)
                        } else {
                            by_share
                        }
                    }
                };
                if better {
                    best = Some((bucket, est, c.share, raw));
                }
            }
            let Some((mut bucket, norm_est, mut share, mut estimate)) = best else {
                continue;
            };

            // Under `ActionPolicy::Nothing`, where silence holds a larger share than any action, nothing is output.
            if is_action && self.policy.action == ActionPolicy::Nothing {
                let silent = silent_share.get(&key).copied().unwrap_or(0.0);
                let most = table[&key].values().map(|c| c.share).fold(0.0, f64::max);
                if silent > most + 1e-12 {
                    continue;
                }
            }

            // Every observed action negative: try the first action some voter has not observed here (R37),
            // and with none left the action policy decides (D51).
            if is_action && norm_est < 0.0 {
                if let Some(&first) = untried_at.get(&key).and_then(|u| u.iter().next()) {
                    bucket = first;
                    estimate = 0.0;
                    share = table[&key].get(&first).map_or(0.0, |c| c.share);
                } else if self.policy.action == ActionPolicy::Nothing {
                    continue;
                }
            }

            // The winner is output in window coordinates, an action with its expected reward in reward units.
            let dim_count = self.activation_dimensions.len();
            let activation_dimensions = &self.channels[neuron_dim.channel as usize].activation_dimensions;
            let pos = Position::make(dim_count, |d| {
                if d == 0 {
                    Some(ahead as i32)
                } else if activation_dimensions.has(d) {
                    Some(key.1[d] - origin[d])
                } else {
                    None
                }
            });
            winners.push(Output {
                neuron_dimension: key.0,
                bucket,
                pos,
                kind: neuron_dim.kind,
                estimate,
                share,
                voters: voters_at[&key],
            });
        }
        winners
    }
}
