/// Selection (electorate voting, ancestor inhibition, and resolution):
///
/// 1. Electorate: every alive activation at `0 <= age < T` reads its neuron's `H`
///    observations live at `(phase_id, offset_t = age + 1)` and proposes the base symbols they name.
///    Under strict 1-to-1 coverage, an activation's covering ancestors form a single linear `covered_by` chain.
///    A covered activation is silenced in every dimension where any covering ancestor has recorded outcomes for `f + 1`.
/// 2. Resolution: per `(NeuronDimensionId, Position)`, an action neuron dimension resolves by the weighted mean of
///    per-voter `mean |r|`-normalized estimates, each weighted `sqrt(count) * (1 + height) * recency`, with
///    vote-time exploration and the action policy when every candidate is negative.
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

/// Aggregated voter ballots for the next frame, keyed by `(neuron_dimension, board_position)`.
#[derive(Default)]
struct BallotBox {
    table: FxHashMap<(NeuronDimensionId, Position), FxHashMap<u32, Cand>>,
    voters_at: FxHashMap<(NeuronDimensionId, Position), usize>,
    untried_at: FxHashMap<(NeuronDimensionId, Position), BTreeSet<u32>>,
    silent_share: FxHashMap<(NeuronDimensionId, Position), f64>,
}

impl Brain {
    /// Turn what one activation's neuron recorded at its `(phase_id, offset_t = age + 1)` into the
    /// base symbols it proposes for `ahead`, one entry per symbol and position.
    fn list_proposals(&self, activation_id: ActivationId, tallies: &[OutcomeTally], ahead: FrameNumber) -> Vec<Proposal> {

        let Some(a) = self.board.activation(activation_id) else {
            return Vec::new();
        };
        let dim_count = self.activation_dimensions.len();
        let mut merged: FxHashMap<(NeuronDimensionId, Position, Option<u32>), (u32, f64, f64)> = FxHashMap::default();
        for tally in tallies {

            // Silence in an action neuron dimension is proposed for the frame ahead, at zero in space.
            let named = match tally.target {
                OutcomeTarget::Neuron(neuron, _) => neuron,
                OutcomeTarget::Silent(neuron_dim) => {
                    let silent_activation_dimensions = self.neuron_dimension_activation_dimensions(neuron_dim);
                    let pos = Position::make(dim_count, |d| if d == 0 { Some(ahead as i32) } else { silent_activation_dimensions.has(d).then_some(0) });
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
            let target_activation_dimensions = self.neuron_dimension_activation_dimensions(neuron_dim);
            let pos = Position::make(dim_count, |d| {
                if d == 0 {
                    Some(ahead as i32)
                } else if target_activation_dimensions.has(d) {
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

    /// Infer events and actions for `frame_no + 1` via electorate voting, ancestor inhibition, and
    /// resolution, and stash the inferred outputs as pending weak predictions for the next frame.
    pub(crate) fn infer(&mut self) -> Vec<Output> {
        let ahead = self.frame_no + 1;
        let voters = self.gather_voters(ahead);
        let ballots = self.tally_ballots(&voters);
        let inference = self.resolve_inference(ballots, ahead);
        self.stash_pending_weak(&inference, ahead);
        inference
    }

    /// Collect all eligible voting activations in the temporal window, read their (and their covering
    /// ancestors') recorded outcomes for `ahead`, and silence covered activations where an ancestor speaks.
    fn gather_voters(&mut self, ahead: FrameNumber) -> Vec<(ActivationId, Vec<Proposal>)> {
        let window = self.time_size() as FrameNumber;

        // Eligible electorate: alive activations inside the temporal window; weak ones vote on their own frame only.
        let mut cands: Vec<ActivationId> = self
            .board
            .activations
            .values()
            .filter(|a| {
                let age = self.frame_no - a.pos[0] as FrameNumber;
                age >= 0 && age < window && (a.strong || age == 0)
            })
            .map(|a| a.id)
            .collect();
        cands.sort_unstable();

        // Include every covering Call above each candidate so we know which dimensions it silences.
        let mut readers: Vec<ActivationId> = cands.clone();
        let mut chain_of: FxHashMap<ActivationId, Vec<ActivationId>> = FxHashMap::default();
        for &activation_id in &cands {
            let chain: Vec<ActivationId> =
                self.board.list_covering_states(activation_id).iter().map(|s| s.activation_id).collect();
            readers.extend(chain.iter().copied());
            chain_of.insert(activation_id, chain);
        }
        readers.sort_unstable();
        readers.dedup();

        // Batch-read each reader's recorded outcomes at its phase and the temporal offset reaching `ahead`.
        let reads: Vec<(NeuronId, (PhaseId, i32))> = readers
            .iter()
            .filter_map(|activation_id| self.board.activation(*activation_id))
            .map(|a| (a.neuron_id, (a.phase_id, (ahead - a.pos[0] as FrameNumber) as i32)))
            .collect();
        let tallies = self.thalamus.tally_outcomes(reads);
        let mut proposals_of: FxHashMap<ActivationId, Vec<Proposal>> = FxHashMap::default();
        for (activation_id, found) in readers.iter().zip(tallies) {
            if !found.is_empty() {
                proposals_of.insert(*activation_id, self.list_proposals(*activation_id, &found, ahead));
            }
        }

        // Silence a covered activation in every neuron dimension where any covering ancestor proposes.
        let mut voters: Vec<(ActivationId, Vec<Proposal>)> = Vec::new();
        for activation_id in cands {
            let Some(proposals) = proposals_of.get(&activation_id) else {
                continue;
            };
            let mut silenced: Vec<NeuronDimensionId> = Vec::new();
            for ancestor in &chain_of[&activation_id] {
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
                voters.push((activation_id, kept));
            }
        }

        self.last_stats.voters = voters.len();
        self.last_stats.voters_above_base = voters
            .iter()
            .filter(|(activation_id, _)| self.board.activation(*activation_id).map_or(false, |a| a.height > 0))
            .count();
        voters
    }

    /// Accumulate each voter's height-, evidence-, and recency-weighted ballots, untried action buckets,
    /// and silent vote shares per `(neuron_dimension, board_position)`.
    fn tally_ballots(&self, voters: &[(ActivationId, Vec<Proposal>)]) -> BallotBox {
        let mut ballots = BallotBox::default();
        for (activation_id, named) in voters {
            let Some(voter) = self.board.activation(*activation_id) else {
                continue;
            };
            let height = voter.height;

            // A voter covering the current frame counts in full; one that last covered `gap` frames back weighs `1 / (gap + 1)`.
            let latest_frame = self.board.latest_covered_frame(*activation_id);
            let gap = (self.frame_no - latest_frame).max(0) as f64;
            let recency = 1.0 / (gap + 1.0);

            // Compute this voter's own totals per `(neuron_dimension, position)` for share and reward normalization.
            let mut scale: FxHashMap<(NeuronDimensionId, Position), (u32, u32, f64)> = FxHashMap::default();
            for p in named {
                let slot = scale.entry((p.neuron_dimension, p.pos.clone())).or_insert((0, 0, 0.0));
                slot.0 += p.count;
                if p.bucket.is_some() {
                    slot.1 += p.count;
                    slot.2 += p.abs_total;
                }
            }

            // Record voter counts and any action buckets this voter has never observed here.
            for (key, &(_, symbols, _)) in &scale {
                *ballots.voters_at.entry(key.clone()).or_default() += 1;

                let neuron_dim = &self.neuron_dimensions[key.0 as usize];
                if neuron_dim.kind != NeuronKind::Action || symbols == 0 {
                    continue;
                }
                let untried = ballots.untried_at.entry(key.clone()).or_default();
                for bucket in 0..neuron_dim.resolution {
                    if !named
                        .iter()
                        .any(|p| p.neuron_dimension == key.0 && p.pos == key.1 && p.bucket == Some(bucket))
                    {
                        untried.insert(bucket);
                    }
                }
            }

            // Cast this voter's weighted votes into the ballot box.
            for p in named {
                let key = (p.neuron_dimension, p.pos.clone());
                let (count, symbols, abs_total) = scale[&key];
                if count == 0 || p.count == 0 {
                    continue;
                }

                // Silence takes its share of the voter's one vote and stands for no bucket.
                let Some(bucket) = p.bucket else {
                    *ballots.silent_share.entry(key).or_default() += p.count as f64 / count as f64 * recency;
                    continue;
                };

                // Action estimate normalized by the voter's mean reward magnitude, weighted by evidence, height, and recency.
                let mean = p.total / p.count as f64;
                let mean_abs = abs_total / symbols as f64;
                let weight = (p.count as f64).sqrt() * (1 + height) as f64 * recency;
                let cand = ballots.table.entry(key).or_default().entry(bucket).or_default();
                cand.share += p.count as f64 / count as f64 * recency;
                cand.norm_weighted += weight * if mean_abs > 0.0 { mean / mean_abs } else { 0.0 };
                cand.raw_weighted += weight * mean;
                cand.weight_sum += weight;
            }
        }
        ballots
    }

    /// Resolve the winning bucket per `(neuron_dimension, position)`, applying silence and untried-action
    /// exploration policies, and translate output positions back into window coordinates.
    fn resolve_inference(&self, ballots: BallotBox, ahead: FrameNumber) -> Vec<Output> {
        let mut inference = Vec::new();
        let mut keys: Vec<(NeuronDimensionId, Position)> = ballots.table.keys().cloned().collect();
        keys.sort();

        for key in keys {
            let neuron_dim = &self.neuron_dimensions[key.0 as usize];
            let is_action = neuron_dim.kind == NeuronKind::Action;

            // Pick the best candidate: normalized estimate for actions, accumulated share for events.
            let mut best: Option<(u32, f64, f64, f64)> = None;
            for (&bucket, c) in &ballots.table[&key] {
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

            // Under `ActionPolicy::Nothing`, suppress output when silence outweighs every action.
            if is_action && self.policy.action == ActionPolicy::Nothing {
                let silent = ballots.silent_share.get(&key).copied().unwrap_or(0.0);
                let most = ballots.table[&key].values().map(|c| c.share).fold(0.0, f64::max);
                if silent > most + 1e-12 {
                    continue;
                }
            }

            // If every observed action is negative, explore the first untried action or defer to the action policy.
            if is_action && norm_est < 0.0 {
                if let Some(&first) = ballots.untried_at.get(&key).and_then(|u| u.iter().next()) {
                    bucket = first;
                    estimate = 0.0;
                    share = ballots.table[&key].get(&first).map_or(0.0, |c| c.share);
                } else if self.policy.action == ActionPolicy::Nothing {
                    continue;
                }
            }

            // Output in window coordinates, with expected reward in reward units.
            let activation_dimensions = &self.channels[neuron_dim.channel as usize].activation_dimensions;
            let pos = self.board.to_window_pos(&key.1, ahead, activation_dimensions);
            inference.push(Output {
                neuron_dimension: key.0,
                bucket,
                pos,
                kind: neuron_dim.kind,
                estimate,
                share,
                voters: ballots.voters_at[&key],
            });
        }
        inference
    }

    /// Stash this frame's inferred outputs in board coordinates so the next frame can admit any
    /// unconfirmed predictions as weak base activations.
    fn stash_pending_weak(&mut self, inference: &[Output], ahead: FrameNumber) {
        self.pending_weak = inference
            .iter()
            .map(|o| {
                let neuron_id = self.find_base_neuron(o.neuron_dimension, o.bucket);
                let activation_dimensions = self.neuron_dimension_activation_dimensions(o.neuron_dimension);
                let held = self.board.to_board_pos(&o.pos, ahead, activation_dimensions);
                (neuron_id, held)
            })
            .collect();
    }
}
