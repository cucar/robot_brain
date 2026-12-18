/// Recording outcomes and distributing reward shares onto live observations.
///
/// Outcomes are keyed by `(holder_phase, target, offset)` — independent of `lap`
/// — and live on the holder's own `Observation`, so they leave with it when `H` evicts it.
/// Past->future edges between adjacent base pairs already append live into `Observation.edges`
/// during `recognize_frame()`, so this stage handles only apex outcomes and reward shares.

use rustc_hash::FxHashMap;

use super::types::ApexEntry;
use crate::board::Activation;
use crate::brain::Brain;
use crate::core::{ActivationDimensions, Offset, Position};
use crate::storage::{OutcomeTarget, OutcomeWrite, RewardOutcome};
use crate::types::*;

impl Brain {
    /// Share of this frame's rewards an outcome naming `target` takes:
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

    /// Exact signed offset from a holder standing at `holder_pos` to a target at `target_pos`, `age` frames on.
    fn make_outcome_offset(
        holder_activation_dimensions: &ActivationDimensions,
        holder_pos: &Position,
        target_activation_dimensions: &ActivationDimensions,
        target_pos: &Position,
        age: u32,
    ) -> Offset {

        let dim_count = holder_activation_dimensions.count().max(target_activation_dimensions.count());
        Offset::make(dim_count, |d| {
            if d == 0 {
                Some(age as i32)
            } else if holder_activation_dimensions.has(d) && target_activation_dimensions.has(d) {
                match (target_pos.get(d), holder_pos.get(d)) {
                    (Some(t), Some(h)) => Some(t - h),
                    _ => None,
                }
            } else {
                None
            }
        })
    }

    /// Collect all strong activations standing on the apex of the current frame.
    fn collect_frame_apex(&self) -> Vec<ApexEntry> {
        self.board
            .apex_activations(self.frame_no)
            .filter(|b| b.strong)
            .map(|b| ApexEntry {
                neuron_id: b.neuron_id,
                phase: b.phase_id,
                kind: b.kind,
                activation_dimensions: b.activation_dimensions.clone(),
                pos: b.pos.clone(),
            })
            .collect()
    }

    /// Under `ActionPolicy::Nothing`, return the action dimensions in which no strong action ran this frame.
    fn collect_silent_action_dims(&self) -> Vec<NeuronDimensionId> {
        if self.policy.action != ActionPolicy::Nothing {
            return Vec::new();
        }
        let mut ran: Vec<NeuronDimensionId> = self
            .board
            .activations
            .values()
            .filter(|b| b.strong && b.kind == NeuronKind::Action && (b.pos[0] as FrameNumber) == self.frame_no)
            .filter_map(|b| self.thalamus.registry[b.neuron_id].neuron_dimension)
            .collect();
        ran.sort_unstable();
        let mut silent: Vec<NeuronDimensionId> = self
            .neuron_dimensions
            .iter()
            .filter(|d| d.kind == NeuronKind::Action)
            .map(|d| d.id)
            .collect();
        silent.retain(|dim| ran.binary_search(dim).is_err());
        silent
    }

    /// Index strong base actions by frame number so multi-frame scoped rewards can attribute shares to earlier frames.
    fn collect_actions_by_frame(&self) -> FxHashMap<FrameNumber, Vec<(ChannelId, NeuronId)>> {
        let mut ran_at: FxHashMap<FrameNumber, Vec<(ChannelId, NeuronId)>> = FxHashMap::default();
        for fr in &self.board.frames {
            let ran: Vec<(ChannelId, NeuronId)> = fr
                .actions
                .iter()
                .filter_map(|&activation_id| {
                    let a = self.board.activation(activation_id)?;
                    let ch = self.thalamus.registry[a.neuron_id].channel?;
                    Some((ch, a.neuron_id))
                })
                .collect();
            if !ran.is_empty() {
                ran_at.insert(fr.no, ran);
            }
        }
        ran_at
    }

    /// Build all outcome and reward-share writes for one eligible activation across its current and past stances.
    fn collect_outcome_writes(
        &self,
        a: &Activation,
        observation_id: ObservationId,
        window: i64,
        apex: &[ApexEntry],
        rewards: &[Reward],
        silent_dims: &[NeuronDimensionId],
        ran_at: &FxHashMap<FrameNumber, Vec<(ChannelId, NeuronId)>>,
    ) -> Vec<OutcomeWrite> {
        // Stances: where the activation stands now, plus where an in-place extended Call stood before.
        let mut stances: Vec<(FrameNumber, PhaseId, &Position)> = Vec::with_capacity(1 + a.past_tips.len());
        stances.push((a.pos[0] as FrameNumber, a.phase_id, &a.pos));
        for (tip_frame, tip_phase, tip_pos) in &a.past_tips {
            stances.push((*tip_frame, *tip_phase, tip_pos));
        }

        let mut writes: Vec<OutcomeWrite> = Vec::new();
        for (stance_frame, stance_phase, stance_pos) in stances {
            let age = self.frame_no - stance_frame;
            if age < 1 || age > window {
                continue;
            }
            let age = age as u32;

            // Record every strong apex activation admitted by the future policy, with this frame's reward share.
            for b in apex {
                if !self.policy.future[a.kind as usize][b.kind as usize] {
                    continue;
                }
                writes.push(OutcomeWrite::Record {
                    observation_id,
                    outcome: RewardOutcome {
                        holder_phase: stance_phase,
                        target: OutcomeTarget::Neuron(b.neuron_id, b.phase),
                        offset: Self::make_outcome_offset(
                            &a.activation_dimensions,
                            stance_pos,
                            &b.activation_dimensions,
                            &b.pos,
                            age,
                        ),
                        frame: self.frame_no,
                        reward: self.share_reward(rewards, b.neuron_id),
                    },
                });
            }

            // Record silence for each action dimension where nothing ran, if the holder relates to actions.
            if self.policy.future[a.kind as usize][NeuronKind::Action as usize] {
                for &dim in silent_dims {
                    writes.push(OutcomeWrite::Record {
                        observation_id,
                        outcome: RewardOutcome {
                            holder_phase: stance_phase,
                            target: OutcomeTarget::Silent(dim),
                            offset: Offset::make(1, |_| Some(age as i32)),
                            frame: self.frame_no,
                            reward: 0.0,
                        },
                    });
                }
            }

            // Distribute multi-frame rewards across earlier frames within their span.
            for rw in rewards {
                let span = if rw.frames == 0 { window as u32 } else { rw.frames };
                for d in 1..span.min(age) {
                    let reward = rw.reward * (span - d) as f64 / span as f64;
                    let frame = self.frame_no - d as FrameNumber;
                    let offset_t = (age - d) as i32;
                    if rw.channels.is_empty() {
                        writes.push(OutcomeWrite::Share {
                            observation_id,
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
                                observation_id,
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
        writes
    }

    /// Record this frame's strong apex outcomes, silent action dimensions, and current + multi-frame reward
    /// shares onto every eligible live activation's observation.
    pub(crate) fn process_rewards(&mut self) {
        let window = self.time_size() as i64;
        let apex = self.collect_frame_apex();
        let rewards: Vec<Reward> = self
            .board
            .frames
            .back()
            .filter(|f| f.no == self.frame_no)
            .map(|f| f.rewards.clone())
            .unwrap_or_default();
        let silent_dims = self.collect_silent_action_dims();

        if apex.is_empty() && rewards.is_empty() && silent_dims.is_empty() {
            return;
        }

        let ran_at = self.collect_actions_by_frame();

        // Gather writes per holder neuron across all strong activations not covered before this frame.
        let mut by_holder: FxHashMap<NeuronId, Vec<OutcomeWrite>> = FxHashMap::default();
        let mut order: Vec<NeuronId> = Vec::new();
        for a in self.board.activations.values() {
            let Some(observation_id) = a.observation_id else {
                continue;
            };
            if !a.strong || a.covered_frame.map_or(false, |covered| covered < self.frame_no) {
                continue;
            }
            let writes = self.collect_outcome_writes(a, observation_id, window, &apex, &rewards, &silent_dims, &ran_at);
            if writes.is_empty() {
                continue;
            }
            if !by_holder.contains_key(&a.neuron_id) {
                order.push(a.neuron_id);
            }
            by_holder.entry(a.neuron_id).or_default().extend(writes);
        }

        // Dispatch batched outcome writes to each holder neuron in deterministic order.
        order.sort_unstable();
        let tasks: Vec<(NeuronId, Vec<OutcomeWrite>)> =
            order.into_iter().map(|neuron_id| (neuron_id, by_holder.remove(&neuron_id).unwrap_or_default())).collect();
        self.thalamus.record_outcomes(tasks);
    }
}
