/// Recording outcomes (§7.1, R31, R32, R33).
///
/// Outcomes are keyed by `(holder_phase, target, offset)` — independent of `lap`
/// (`D25`) — and live on the holder's own `Observation`, so they leave with it when `H` evicts it.
/// Past->future edges between adjacent base pairs already append live into `Observation.edges`
/// during `recognize_frame()`, so this stage handles only apex outcomes and reward shares.

use rustc_hash::FxHashMap;

use super::types::ApexEntry;
use crate::brain::Brain;
use crate::core::{ActivationDimensions, Offset, Position};
use crate::storage::{OutcomeTarget, OutcomeWrite, RewardOutcome};
use crate::types::*;

impl Brain {
    /// Share of this frame's rewards an outcome naming `target` takes (R33):
    /// every reward naming no channels, plus rewards naming the target's channel if it is a base action.
    fn share_reward(&self, rewards: &[Reward], target: NeuronId) -> f64 {

        let mut total = 0.0;
        let t = &self.thalamus.registry[target];
        for rw in rewards {
            if rw.channels.is_empty() {
                total += rw.reward;
            } else if t.kind == NeuronKind::Action && t.channel.map_or(false, |ch| rw.channels.contains(&ch)) {
                total += rw.reward;
            }
        }
        total
    }

    /// Exact signed offset from a holder standing at `holder_pos` to a target at `target_pos`, `age` frames on (D25).
    fn make_outcome_offset(
        holder_act_dims: &ActivationDimensions,
        holder_pos: &Position,
        target_act_dims: &ActivationDimensions,
        target_pos: &Position,
        age: u32,
    ) -> Offset {

        let dim_count = holder_act_dims.count().max(target_act_dims.count());
        Offset::make(dim_count, |d| {
            if d == 0 {
                Some(age as i32)
            } else if holder_act_dims.has(d) && target_act_dims.has(d) {
                match (target_pos.get(d), holder_pos.get(d)) {
                    (Some(t), Some(h)) => Some(t - h),
                    _ => None,
                }
            } else {
                None
            }
        })
    }

    /// §7.1: every strong alive activation (and each recent stance of an in-place extended live Call)
    /// at age `1..=T` records the strong apex activations of this frame with their reward shares,
    /// and takes the shares this frame's rewards pay to earlier frames (R31, R33).
    /// Under `ActionPolicy::Nothing` it also records each action dimension in which nothing ran.
    pub(crate) fn record_outcomes(&mut self) {

        if !self.learning {
            return;
        }
        let fno = self.frame_no;
        let window = self.time_size() as i64;

        // What stands strong on the apex of this frame.
        let apex: Vec<ApexEntry> = self
            .thalamus
            .board
            .activations
            .values()
            .filter(|b| b.strong && b.on_apex() && (b.pos[0] as FrameNumber) == fno)
            .map(|b| ApexEntry {
                neuron: b.neuron_id,
                phase: b.phase_id,
                kind: b.kind,
                activation_dimensions: b.activation_dimensions.clone(),
                pos: b.pos.clone(),
            })
            .collect();
        let rewards: Vec<Reward> = self
            .thalamus
            .board
            .frames
            .back()
            .filter(|f| f.no == fno)
            .map(|f| f.rewards.clone())
            .unwrap_or_default();

        // Under `ActionPolicy::Nothing`, the action neuron dimensions in which no action ran this frame.
        let mut silent_dims: Vec<NeuronDimensionId> = Vec::new();
        if self.policy.action == ActionPolicy::Nothing {
            let mut ran: Vec<NeuronDimensionId> = self
                .thalamus
                .board
                .activations
                .values()
                .filter(|b| b.strong && b.kind == NeuronKind::Action && (b.pos[0] as FrameNumber) == fno)
                .filter_map(|b| self.thalamus.registry[b.neuron_id].neuron_dimension)
                .collect();
            ran.sort_unstable();
            silent_dims = self.neuron_dimensions.iter().filter(|d| d.kind == NeuronKind::Action).map(|d| d.id).collect();
            silent_dims.retain(|dim| ran.binary_search(dim).is_err());
        }
        if apex.is_empty() && rewards.is_empty() && silent_dims.is_empty() {
            return;
        }

        // The strong base actions a scoped reward pays on each earlier frame it spans.
        let mut ran_at: FxHashMap<FrameNumber, Vec<(ChannelId, NeuronId)>> = FxHashMap::default();
        for fr in &self.thalamus.board.frames {
            let ran: Vec<(ChannelId, NeuronId)> = fr
                .actions
                .iter()
                .filter_map(|&aid| {
                    let a = self.thalamus.board.act(aid)?;
                    let ch = self.thalamus.registry[a.neuron_id].channel?;
                    Some((ch, a.neuron_id))
                })
                .collect();
            if !ran.is_empty() {
                ran_at.insert(fr.no, ran);
            }
        }

        let mut by_holder: FxHashMap<NeuronId, Vec<OutcomeWrite>> = FxHashMap::default();
        let mut order: Vec<NeuronId> = Vec::new();
        for a in self.thalamus.board.activations.values() {

            // Weak activations record nothing, and an activation covered on an earlier frame writes no more.
            let Some(seq) = a.row_seq else {
                continue;
            };
            if !a.strong || a.covered_frame.map_or(false, |covered| covered < fno) {
                continue;
            }

            // Its stances: where it stands now, and where an in-place extended Call stood before.
            let mut stances: Vec<(FrameNumber, PhaseId, &Position)> = Vec::new();
            stances.push((a.pos[0] as FrameNumber, a.phase_id, &a.pos));
            for (tip_frame, tip_phase, tip_pos) in &a.past_tips {
                stances.push((*tip_frame, *tip_phase, tip_pos));
            }

            let mut writes: Vec<OutcomeWrite> = Vec::new();
            for (stance_frame, stance_phase, stance_pos) in stances {
                let age = fno - stance_frame;
                if age < 1 || age > window {
                    continue;
                }
                let age = age as u32;

                // Every apex activation the policy admits is one new occurrence, with this frame's share.
                for b in &apex {
                    if !self.policy.future[a.kind as usize][b.kind as usize] {
                        continue;
                    }
                    writes.push(OutcomeWrite::Record {
                        seq,
                        outcome: RewardOutcome {
                            holder_phase: stance_phase,
                            target: OutcomeTarget::Neuron(b.neuron, b.phase),
                            offset: Self::make_outcome_offset(
                                &a.activation_dimensions,
                                stance_pos,
                                &b.activation_dimensions,
                                &b.pos,
                                age,
                            ),
                            frame: fno,
                            reward: self.share_reward(&rewards, b.neuron),
                        },
                    });
                }

                // Each silent action dimension is one occurrence of silence, where the holder may relate to actions.
                if self.policy.future[a.kind as usize][NeuronKind::Action as usize] {
                    for &dim in &silent_dims {
                        writes.push(OutcomeWrite::Record {
                            seq,
                            outcome: RewardOutcome {
                                holder_phase: stance_phase,
                                target: OutcomeTarget::Silent(dim),
                                offset: Offset::make(1, |_| Some(age as i32)),
                                frame: fno,
                                reward: 0.0,
                            },
                        });
                    }
                }

                // A reward spanning `S` frames pays distance `d` its share into what the stance recorded `d` frames ago.
                for rw in &rewards {
                    let span = if rw.frames == 0 { window as u32 } else { rw.frames };
                    for d in 1..span.min(age) {
                        let reward = rw.reward * (span - d) as f64 / span as f64;
                        let frame = fno - d as FrameNumber;
                        let offset_t = (age - d) as i32;
                        if rw.channels.is_empty() {
                            writes.push(OutcomeWrite::Share {
                                seq,
                                holder_phase: stance_phase,
                                offset_t,
                                frame,
                                target: None,
                                reward,
                            });
                            continue;
                        }
                        let Some(ran) = ran_at.get(&frame) else {
                            continue;
                        };
                        for &(channel, action) in ran {
                            if rw.channels.contains(&channel) {
                                writes.push(OutcomeWrite::Share {
                                    seq,
                                    holder_phase: stance_phase,
                                    offset_t,
                                    frame,
                                    target: Some(action),
                                    reward,
                                });
                            }
                        }
                    }
                }
            }
            if writes.is_empty() {
                continue;
            }
            if !by_holder.contains_key(&a.neuron_id) {
                order.push(a.neuron_id);
            }
            by_holder.entry(a.neuron_id).or_default().extend(writes);
        }

        // Each neuron takes the writes of its own observations.
        order.sort_unstable();
        let tasks: Vec<(NeuronId, Vec<OutcomeWrite>)> =
            order.into_iter().map(|nid| (nid, by_holder.remove(&nid).unwrap_or_default())).collect();
        self.thalamus.record_outcomes(tasks);
    }
}
