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
use crate::storage::{Consequence, ConsequenceTarget, ConsequenceWrite};
use crate::types::*;

impl Brain {
    /// Step 5 (Credit): collect this frame's strong apex consequences, silent action dimensions, and
    /// current + multi-frame reward shares per holder neuron (pure `Board` + `Registry` read, 0 ops).
    pub(crate) fn collect_consequence_tasks(&self) -> Vec<(NeuronId, Vec<ConsequenceWrite>)> {

        // Snapshot this frame's strong apex activations, rewards, and silent action dimensions.
        let window = self.time_size() as i64;
        let apex = self.collect_frame_apex();
        let rewards = self.current_frame_rewards();
        let silent_dims = self.collect_silent_action_dims();
        if apex.is_empty() && rewards.is_empty() && silent_dims.is_empty() { return Vec::new(); }

        // Gather writes per eligible holder neuron in deterministic ascending `NeuronId` order.
        let ran_at = self.collect_actions_by_frame();
        self.gather_holder_reward_writes(window, &apex, &rewards, &silent_dims, &ran_at)
    }

    /// Return this frame's reported rewards if the board holds a frame record for `self.frame_no`.
    fn current_frame_rewards(&self) -> Vec<Reward> {

        // Read the most recent frame's rewards when its frame number matches `self.frame_no`.
        self.board
            .frames
            .back()
            .filter(|frame| frame.no == self.frame_no)
            .map(|frame| frame.rewards.clone())
            .unwrap_or_default()
    }

    /// Collect all strong activations standing on the apex of the current frame.
    fn collect_frame_apex(&self) -> Vec<ApexEntry> {

        // Project every strong apex activation on `self.frame_no` into an `ApexEntry`.
        self.board
            .apex_activations(self.frame_no)
            .filter(|activation| activation.strong)
            .map(|activation| ApexEntry {
                neuron_id: activation.neuron_id,
                phase: activation.phase_id,
                kind: activation.kind,
                activation_dimensions: activation.activation_dimensions.clone(),
                pos: activation.pos.clone(),
            })
            .collect()
    }

    /// Under `ActionPolicy::Nothing`, return the action dimensions in which no strong action ran this frame.
    fn collect_silent_action_dims(&self) -> Vec<NeuronDimensionId> {

        // Skip silence tracking unless `ActionPolicy::Nothing` is active.
        if self.policy.action != ActionPolicy::Nothing { return Vec::new(); }
        let mut ran: Vec<NeuronDimensionId> = self
            .board
            .activations
            .values()
            .filter(|a| a.strong && a.kind == NeuronKind::Action && (a.pos[0] as FrameNumber) == self.frame_no)
            .filter_map(|a| self.thalamus.registry[a.neuron_id].neuron_dimension)
            .collect();
        ran.sort_unstable();

        // Keep every action dimension absent from `ran`.
        let mut silent: Vec<NeuronDimensionId> = self
            .neuron_dimensions
            .iter()
            .filter(|dim| dim.kind == NeuronKind::Action)
            .map(|dim| dim.id)
            .collect();
        silent.retain(|dim| ran.binary_search(dim).is_err());
        silent
    }

    /// Index strong base actions by frame number so multi-frame scoped rewards can attribute shares to earlier frames.
    fn collect_actions_by_frame(&self) -> FxHashMap<FrameNumber, Vec<(ChannelId, NeuronId)>> {

        // Record `(channel, neuron_id)` for each frame that contains at least one strong base action.
        let mut ran_at: FxHashMap<FrameNumber, Vec<(ChannelId, NeuronId)>> = FxHashMap::default();
        for frame in &self.board.frames {
            let ran: Vec<(ChannelId, NeuronId)> = frame
                .actions
                .iter()
                .filter_map(|&activation_id| {
                    let activation = self.board.activation(activation_id)?;
                    let channel = self.thalamus.registry[activation.neuron_id].channel?;
                    Some((channel, activation.neuron_id))
                })
                .collect();
            if !ran.is_empty() {
                ran_at.insert(frame.no, ran);
            }
        }
        ran_at
    }

    /// Gather batched `ConsequenceWrite`s per holder neuron across all strong activations not covered before this frame.
    fn gather_holder_reward_writes(
        &self,
        window: i64,
        apex: &[ApexEntry],
        rewards: &[Reward],
        silent_dims: &[NeuronDimensionId],
        ran_at: &FxHashMap<FrameNumber, Vec<(ChannelId, NeuronId)>>,
    ) -> Vec<(NeuronId, Vec<ConsequenceWrite>)> {

        // Bucket consequence writes by holder `NeuronId` across eligible live activations.
        let mut by_holder: FxHashMap<NeuronId, Vec<ConsequenceWrite>> = FxHashMap::default();
        let mut order: Vec<NeuronId> = Vec::new();
        for activation in self.board.activations.values() {
            let Some(observation_id) = activation.observation_id else { continue; };
            if !activation.strong || activation.covered_frame.map_or(false, |covered| covered < self.frame_no) {
                continue;
            }
            let writes = self.collect_outcome_writes(activation, observation_id, window, apex, rewards, silent_dims, ran_at);
            if writes.is_empty() { continue; }
            if !by_holder.contains_key(&activation.neuron_id) {
                order.push(activation.neuron_id);
            }
            by_holder.entry(activation.neuron_id).or_default().extend(writes);
        }

        // Return tasks sorted in deterministic ascending `NeuronId` order.
        order.sort_unstable();
        order
            .into_iter()
            .map(|neuron_id| (neuron_id, by_holder.remove(&neuron_id).unwrap_or_default()))
            .collect()
    }

    /// Build all consequence and reward-share writes for one eligible activation across its current and past stances.
    fn collect_outcome_writes(
        &self,
        activation: &Activation,
        observation_id: ObservationId,
        window: i64,
        apex: &[ApexEntry],
        rewards: &[Reward],
        silent_dims: &[NeuronDimensionId],
        ran_at: &FxHashMap<FrameNumber, Vec<(ChannelId, NeuronId)>>,
    ) -> Vec<ConsequenceWrite> {

        // Build the activation's current stance plus every prior tip stance from in-place extensions.
        let mut stances: Vec<(FrameNumber, PhaseId, &Position)> = Vec::with_capacity(1 + activation.past_tips.len());
        stances.push((activation.pos[0] as FrameNumber, activation.phase_id, &activation.pos));
        stances.extend(
            activation
                .past_tips
                .iter()
                .map(|(tip_frame, tip_phase, tip_pos)| (*tip_frame, *tip_phase, tip_pos)),
        );

        // Emit apex, silence, and multi-frame reward writes for every stance within `[1, window]`.
        let mut writes = Vec::new();
        for (stance_frame, stance_phase, stance_pos) in stances {
            let age = self.frame_no - stance_frame;
            if age < 1 || age > window { continue; }
            self.append_stance_outcomes(
                activation,
                observation_id,
                stance_phase,
                stance_pos,
                age as u32,
                window,
                apex,
                rewards,
                silent_dims,
                ran_at,
                &mut writes,
            );
        }
        writes
    }

    /// Append apex outcomes, silent action dimension outcomes, and multi-frame reward shares for one stance.
    #[allow(clippy::too_many_arguments)]
    fn append_stance_outcomes(
        &self,
        activation: &Activation,
        observation_id: ObservationId,
        stance_phase: PhaseId,
        stance_pos: &Position,
        age: u32,
        window: i64,
        apex: &[ApexEntry],
        rewards: &[Reward],
        silent_dims: &[NeuronDimensionId],
        ran_at: &FxHashMap<FrameNumber, Vec<(ChannelId, NeuronId)>>,
        writes: &mut Vec<ConsequenceWrite>,
    ) {

        // Record strong apex targets, silent action dimensions, and multi-frame reward shares in order.
        self.append_apex_outcomes(activation, observation_id, stance_phase, stance_pos, age, apex, rewards, writes);
        self.append_silent_outcomes(activation, observation_id, stance_phase, age, silent_dims, writes);
        self.append_multiframe_reward_shares(observation_id, stance_phase, age, window, rewards, ran_at, writes);
    }

    /// Append every strong apex activation admitted by `self.policy.future` onto `writes`.
    #[allow(clippy::too_many_arguments)]
    fn append_apex_outcomes(
        &self,
        activation: &Activation,
        observation_id: ObservationId,
        stance_phase: PhaseId,
        stance_pos: &Position,
        age: u32,
        apex: &[ApexEntry],
        rewards: &[Reward],
        writes: &mut Vec<ConsequenceWrite>,
    ) {

        // Record each policy-admitted apex target together with its share of this frame's rewards.
        for target in apex {
            if !self.policy.future[activation.kind as usize][target.kind as usize] { continue; }
            writes.push(ConsequenceWrite::Record {
                observation_id,
                consequence: Consequence {
                    holder_phase: stance_phase,
                    target: ConsequenceTarget::Neuron(target.neuron_id, target.phase),
                    offset: Self::make_outcome_offset(
                        &activation.activation_dimensions,
                        stance_pos,
                        &target.activation_dimensions,
                        &target.pos,
                        age,
                    ),
                    frame: self.frame_no,
                    reward: self.share_reward(rewards, target.neuron_id),
                },
            });
        }
    }

    /// Exact signed offset from a holder standing at `holder_pos` to a target at `target_pos`, `age` frames on.
    fn make_outcome_offset(
        holder_activation_dimensions: &ActivationDimensions,
        holder_pos: &Position,
        target_activation_dimensions: &ActivationDimensions,
        target_pos: &Position,
        age: u32,
    ) -> Offset {

        // Use `age` on the time axis and exact signed deltas across every shared spatial axis.
        let dim_count = holder_activation_dimensions.count().max(target_activation_dimensions.count());
        Offset::make(dim_count, |axis| {
            if axis == 0 {
                Some(age as i32)
            }
            else if holder_activation_dimensions.has(axis) && target_activation_dimensions.has(axis) {
                match (target_pos.get(axis), holder_pos.get(axis)) {
                    (Some(target_coord), Some(holder_coord)) => Some(target_coord - holder_coord),
                    _ => None,
                }
            }
            else {
                None
            }
        })
    }

    /// Share of this frame's rewards an outcome naming `target` takes:
    /// every reward naming no channels, plus rewards naming the target's channel if it is a base action.
    fn share_reward(&self, rewards: &[Reward], target: NeuronId) -> f64 {

        // Sum unscoped rewards plus channel-scoped rewards matching a base action target's channel.
        let mut total = 0.0;
        let facts = &self.thalamus.registry[target];
        for reward in rewards {
            if reward.channels.is_empty() {
                total += reward.reward;
            }
            else if facts.kind == NeuronKind::Action
                && facts.channel.map_or(false, |channel| reward.channels.contains(&channel))
            {
                total += reward.reward;
            }
        }
        total
    }

    /// Record silence for each action dimension where nothing ran, when the holder relates to actions.
    fn append_silent_outcomes(
        &self,
        activation: &Activation,
        observation_id: ObservationId,
        stance_phase: PhaseId,
        age: u32,
        silent_dims: &[NeuronDimensionId],
        writes: &mut Vec<ConsequenceWrite>,
    ) {

        // Skip unless this holder's kind admits action consequences.
        if !self.policy.future[activation.kind as usize][NeuronKind::Action as usize] { return; }
        for &dim in silent_dims {
            writes.push(ConsequenceWrite::Record {
                observation_id,
                consequence: Consequence {
                    holder_phase: stance_phase,
                    target: ConsequenceTarget::Silent(dim),
                    offset: Offset::make(1, |_| Some(age as i32)),
                    frame: self.frame_no,
                    reward: 0.0,
                },
            });
        }
    }

    /// Distribute multi-frame rewards across earlier frames within each reward's span.
    fn append_multiframe_reward_shares(
        &self,
        observation_id: ObservationId,
        stance_phase: PhaseId,
        age: u32,
        window: i64,
        rewards: &[Reward],
        ran_at: &FxHashMap<FrameNumber, Vec<(ChannelId, NeuronId)>>,
        writes: &mut Vec<ConsequenceWrite>,
    ) {

        // Walk each reported reward and distribute linearly decaying shares over `1..span.min(age)`.
        for reward in rewards {
            let span = if reward.frames == 0 { window as u32 } else { reward.frames };
            self.append_reward_span_shares(observation_id, stance_phase, age, span, reward, ran_at, writes);
        }
    }

    /// Emit linearly decaying reward shares for one `reward` across `1..span.min(age)`.
    #[allow(clippy::too_many_arguments)]
    fn append_reward_span_shares(
        &self,
        observation_id: ObservationId,
        stance_phase: PhaseId,
        age: u32,
        span: u32,
        reward: &Reward,
        ran_at: &FxHashMap<FrameNumber, Vec<(ChannelId, NeuronId)>>,
        writes: &mut Vec<ConsequenceWrite>,
    ) {

        // Emit either an unscoped share or channel-scoped action shares at each prior frame offset.
        for delay in 1..span.min(age) {
            let share = reward.reward * (span - delay) as f64 / span as f64;
            let frame = self.frame_no - delay as FrameNumber;
            let offset_t = (age - delay) as i32;
            if reward.channels.is_empty() {
                writes.push(ConsequenceWrite::Share {
                    observation_id,
                    holder_phase: stance_phase,
                    offset_t,
                    frame,
                    target: None,
                    reward: share,
                });
                continue;
            }
            let Some(ran) = ran_at.get(&frame) else { continue; };
            Self::append_scoped_action_shares(
                observation_id,
                stance_phase,
                offset_t,
                frame,
                share,
                &reward.channels,
                ran,
                writes,
            );
        }
    }

    /// Emit channel-scoped reward shares for every action in `ran` belonging to `channels`.
    #[allow(clippy::too_many_arguments)]
    fn append_scoped_action_shares(
        observation_id: ObservationId,
        stance_phase: PhaseId,
        offset_t: i32,
        frame: FrameNumber,
        share: f64,
        channels: &[ChannelId],
        ran: &[(ChannelId, NeuronId)],
        writes: &mut Vec<ConsequenceWrite>,
    ) {

        // Attribute `share` to each action executed on a matching channel during `frame`.
        for &(channel, action) in ran {
            if !channels.contains(&channel) { continue; }
            writes.push(ConsequenceWrite::Share {
                observation_id,
                holder_phase: stance_phase,
                offset_t,
                frame,
                target: Some(action),
                reward: share,
            });
        }
    }
}
