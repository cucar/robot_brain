/// Recording outcomes and distributing reward shares onto live observations.
///
/// Outcomes are keyed by `(holder_phase, target, offset)` — independent of `lap`
/// — and live on the holder's own `Observation`, so they leave with it when `H` evicts it.
/// Past->future edges between adjacent base pairs already append live into `Observation.edges`
/// during `recognize_frame()`, so this stage handles only apex outcomes and reward shares.
/// When a holder and a target share spatial activation dimensions, consequences obey the same
/// radius-1 spatial adjacency rule as board edges, measured over each activation's leaf footprint.

use rustc_hash::FxHashMap;

use super::types::ApexEntry;
use crate::board::Activation;
use crate::brain::Brain;
use crate::core::{ActivationDimensions, Offset, Position};
use crate::storage::{Consequence, ConsequenceTarget, ConsequenceWrite};
use crate::types::*;

/// Per-axis spatial `[min, max]` footprint of a board activation across its live covered leaves
/// (indexed by activation dimension; `None` on axis 0 and on unshared axes).
type SpatialBounds = Vec<Option<(i32, i32)>>;

/// Spatial index over this frame's strong apex activations for radius-filtered consequence lookup.
struct ApexIndex {
    entries: Vec<ApexEntry>,
    bounds: Vec<SpatialBounds>,
    /// Point apex entries on spatial axis 1 (`min == max`), keyed by axis-1 coordinate.
    point_axis1: FxHashMap<i32, Vec<usize>>,
    /// Deterministic order of all indices stored in `point_axis1` (for holders lacking axis 1).
    point_axis1_all: Vec<usize>,
    /// Apex entries that lack spatial axis 1 or span multiple coordinates on axis 1.
    other: Vec<usize>,
}

impl Brain {
    /// Step 5 (Credit): collect this frame's strong apex consequences, silent action dimensions, and
    /// current + multi-frame reward shares per holder neuron (pure `Board` + `Registry` read, 0 ops).
    pub(crate) fn collect_consequence_tasks(&self) -> Vec<(NeuronId, Vec<ConsequenceWrite>)> {

        // Snapshot this frame's strong apex activations, rewards, and silent action dimensions.
        let window = self.time_size() as i64;
        let entries = self.collect_frame_apex();
        let rewards = self.current_frame_rewards();
        let silent_dims = self.collect_silent_action_dims();
        if entries.is_empty() && rewards.is_empty() && silent_dims.is_empty() { return Vec::new(); }

        // Build per-activation spatial footprints and apex spatial index when spatial axes exist.
        let bounds_of = self.compute_activation_bounds();
        let apex = self.build_apex_index(entries, &bounds_of);

        // Gather writes per eligible holder neuron in deterministic ascending `NeuronId` order.
        let ran_at = self.collect_actions_by_frame();
        self.gather_holder_reward_writes(window, &apex, &bounds_of, &rewards, &silent_dims, &ran_at)
    }

    /// Collect all strong activations standing on the apex of the current frame.
    fn collect_frame_apex(&self) -> Vec<ApexEntry> {

        // Project every strong apex activation on `self.frame_no` into an `ApexEntry`.
        self.board
            .apex_activations(self.frame_no)
            .filter(|activation| activation.strong)
            .map(|activation| ApexEntry {
                activation_id: activation.id,
                neuron_id: activation.neuron_id,
                phase: activation.phase_id,
                kind: activation.kind,
                activation_dimensions: activation.activation_dimensions.clone(),
                pos: activation.pos.clone(),
            })
            .collect()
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

    /// Compute the spatial `[min, max]` footprint of every live board activation bottom-up by height.
    fn compute_activation_bounds(&self) -> FxHashMap<ActivationId, SpatialBounds> {

        // Skip spatial footprint computation when the brain has only the time axis.
        let dim_count = self.activation_dimensions.len();
        if dim_count <= 1 { return FxHashMap::default(); }

        // Sort board activations by ascending height so every live child is computed before its parent Call.
        let mut order: Vec<(u32, ActivationId)> = self
            .board
            .activations
            .values()
            .map(|activation| (activation.height, activation.id))
            .collect();
        order.sort_unstable();

        // Fold each activation's own stance, past tips, and live children into its spatial bounds.
        let mut bounds_of: FxHashMap<ActivationId, SpatialBounds> = FxHashMap::default();
        for (_, activation_id) in order {
            let Some(activation) = self.board.activation(activation_id) else { continue; };
            let bounds = Self::build_single_activation_bounds(activation, dim_count, &bounds_of);
            bounds_of.insert(activation_id, bounds);
        }
        bounds_of
    }

    /// Build the spatial `[min, max]` footprint of one activation from its position, past tips, and covered children.
    fn build_single_activation_bounds(
        activation: &Activation,
        dim_count: usize,
        bounds_of: &FxHashMap<ActivationId, SpatialBounds>,
    ) -> SpatialBounds {

        // Seed bounds from the activation's own position, then fold in past tips and live covered children.
        let mut bounds: SpatialBounds = vec![None; dim_count];
        Self::fold_position_into_bounds(&mut bounds, &activation.activation_dimensions, &activation.pos);
        Self::fold_past_tips_into_bounds(&mut bounds, &activation.activation_dimensions, &activation.past_tips);
        Self::fold_children_into_bounds(&mut bounds, &activation.covers, bounds_of);
        bounds
    }

    /// Expand `bounds` across every spatial axis of `activation_dimensions` with coordinates from `pos`.
    fn fold_position_into_bounds(
        bounds: &mut SpatialBounds,
        activation_dimensions: &ActivationDimensions,
        pos: &Position,
    ) {

        // Merge each concrete spatial coordinate of `pos` into `bounds[axis]`.
        for &axis in activation_dimensions.space() {
            let Some(coord) = pos.get(axis) else { continue; };
            if axis >= bounds.len() { continue; }
            Self::merge_axis_interval(&mut bounds[axis], coord, coord);
        }
    }

    /// Expand `bounds` with every prior tip position stored in `past_tips`.
    fn fold_past_tips_into_bounds(
        bounds: &mut SpatialBounds,
        activation_dimensions: &ActivationDimensions,
        past_tips: &[(FrameNumber, PhaseId, Position)],
    ) {

        // Fold each recorded prior tip position into `bounds`.
        for (_, _, tip_pos) in past_tips {
            Self::fold_position_into_bounds(bounds, activation_dimensions, tip_pos);
        }
    }

    /// Expand `bounds` with the already-computed spatial footprints of every live covered child.
    fn fold_children_into_bounds(
        bounds: &mut SpatialBounds,
        covers: &[(ActivationId, PhaseId, i32)],
        bounds_of: &FxHashMap<ActivationId, SpatialBounds>,
    ) {

        // Union each live child's footprint into `bounds`.
        for &(child_id, _, _) in covers {
            let Some(child_bounds) = bounds_of.get(&child_id) else { continue; };
            Self::merge_bounds(bounds, child_bounds);
        }
    }

    /// Union `other` per-axis intervals into `bounds`.
    fn merge_bounds(bounds: &mut SpatialBounds, other: &SpatialBounds) {

        // Combine intervals across every spatial axis `1..`.
        let limit = bounds.len().min(other.len());
        for axis in 1..limit {
            let Some((min_coord, max_coord)) = other[axis] else { continue; };
            Self::merge_axis_interval(&mut bounds[axis], min_coord, max_coord);
        }
    }

    /// Merge `[min_coord, max_coord]` into an optional per-axis interval.
    fn merge_axis_interval(slot: &mut Option<(i32, i32)>, min_coord: i32, max_coord: i32) {
        *slot = match *slot {
            Some((cur_min, cur_max)) => Some((cur_min.min(min_coord), cur_max.max(max_coord))),
            None => Some((min_coord, max_coord)),
        };
    }

    /// Index this frame's strong apex activations by spatial axis 1 for fast radius-filtered lookup.
    fn build_apex_index(
        &self,
        entries: Vec<ApexEntry>,
        bounds_of: &FxHashMap<ActivationId, SpatialBounds>,
    ) -> ApexIndex {

        // Fast path: when there are no spatial dimensions, leave spatial buckets empty.
        let dim_count = self.activation_dimensions.len();
        if dim_count <= 1 {
            return ApexIndex {
                entries,
                bounds: Vec::new(),
                point_axis1: FxHashMap::default(),
                point_axis1_all: Vec::new(),
                other: Vec::new(),
            };
        }

        // Partition apex entries into point targets on spatial axis 1 vs general/unshared targets.
        let mut bounds = Vec::with_capacity(entries.len());
        let mut point_axis1: FxHashMap<i32, Vec<usize>> = FxHashMap::default();
        let mut point_axis1_all = Vec::new();
        let mut other = Vec::new();
        for (idx, entry) in entries.iter().enumerate() {
            let entry_bounds = Self::resolve_entry_bounds(entry, dim_count, bounds_of);
            Self::classify_apex_entry(idx, &entry_bounds, &mut point_axis1, &mut point_axis1_all, &mut other);
            bounds.push(entry_bounds);
        }
        ApexIndex { entries, bounds, point_axis1, point_axis1_all, other }
    }

    /// Return the precomputed spatial bounds for `entry`, falling back to its own position if absent.
    fn resolve_entry_bounds(
        entry: &ApexEntry,
        dim_count: usize,
        bounds_of: &FxHashMap<ActivationId, SpatialBounds>,
    ) -> SpatialBounds {
        if let Some(existing) = bounds_of.get(&entry.activation_id) { return existing.clone(); }
        let mut fallback = vec![None; dim_count];
        Self::fold_position_into_bounds(&mut fallback, &entry.activation_dimensions, &entry.pos);
        fallback
    }

    /// File apex index `idx` into `point_axis1` when it occupies one coordinate on axis 1, else `other`.
    fn classify_apex_entry(
        idx: usize,
        entry_bounds: &SpatialBounds,
        point_axis1: &mut FxHashMap<i32, Vec<usize>>,
        point_axis1_all: &mut Vec<usize>,
        other: &mut Vec<usize>,
    ) {

        // Place point entries on spatial axis 1 into the coordinate map for O(span) neighbor lookup.
        let Some((min_coord, max_coord)) = entry_bounds.get(1).copied().flatten() else {
            other.push(idx);
            return;
        };
        if min_coord != max_coord {
            other.push(idx);
            return;
        }
        point_axis1.entry(min_coord).or_default().push(idx);
        point_axis1_all.push(idx);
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
        apex: &ApexIndex,
        bounds_of: &FxHashMap<ActivationId, SpatialBounds>,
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
            let writes = self.collect_outcome_writes(
                activation,
                observation_id,
                window,
                apex,
                bounds_of,
                rewards,
                silent_dims,
                ran_at,
            );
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
    #[allow(clippy::too_many_arguments)]
    fn collect_outcome_writes(
        &self,
        activation: &Activation,
        observation_id: ObservationId,
        window: i64,
        apex: &ApexIndex,
        bounds_of: &FxHashMap<ActivationId, SpatialBounds>,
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
        let holder_bounds = bounds_of.get(&activation.id);
        let mut writes = Vec::new();
        for (stance_frame, stance_phase, stance_pos) in stances {
            let age = self.frame_no - stance_frame;
            if age < 1 || age > window { continue; }
            self.append_stance_outcomes(
                activation,
                observation_id,
                stance_phase,
                stance_pos,
                holder_bounds,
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
        holder_bounds: Option<&SpatialBounds>,
        age: u32,
        window: i64,
        apex: &ApexIndex,
        rewards: &[Reward],
        silent_dims: &[NeuronDimensionId],
        ran_at: &FxHashMap<FrameNumber, Vec<(ChannelId, NeuronId)>>,
        writes: &mut Vec<ConsequenceWrite>,
    ) {

        // Record strong apex targets, silent action dimensions, and multi-frame reward shares in order.
        self.append_apex_outcomes(
            activation,
            observation_id,
            stance_phase,
            stance_pos,
            holder_bounds,
            age,
            apex,
            rewards,
            writes,
        );
        self.append_silent_outcomes(activation, observation_id, stance_phase, age, silent_dims, writes);
        self.append_multiframe_reward_shares(observation_id, stance_phase, age, window, rewards, ran_at, writes);
    }

    /// Append every strong apex activation admitted by `self.policy.future` and shared spatial radius onto `writes`.
    #[allow(clippy::too_many_arguments)]
    fn append_apex_outcomes(
        &self,
        activation: &Activation,
        observation_id: ObservationId,
        stance_phase: PhaseId,
        stance_pos: &Position,
        holder_bounds: Option<&SpatialBounds>,
        age: u32,
        apex: &ApexIndex,
        rewards: &[Reward],
        writes: &mut Vec<ConsequenceWrite>,
    ) {

        // Fast path when the brain has only the time axis: scan all apex entries directly.
        if self.activation_dimensions.len() <= 1 {
            self.append_all_apex_outcomes(activation, observation_id, stance_phase, stance_pos, age, &apex.entries, rewards, writes);
            return;
        }

        // Spatial path: test unindexed/multi-span apex targets, then probe axis-1 point targets within radius.
        let Some(bounds) = holder_bounds else { return; };
        self.append_indexed_apex_targets(
            &apex.other,
            activation,
            observation_id,
            stance_phase,
            stance_pos,
            bounds,
            age,
            apex,
            rewards,
            writes,
        );
        let Some((min_coord, max_coord)) = bounds.get(1).copied().flatten() else {
            self.append_indexed_apex_targets(
                &apex.point_axis1_all,
                activation,
                observation_id,
                stance_phase,
                stance_pos,
                bounds,
                age,
                apex,
                rewards,
                writes,
            );
            return;
        };
        let radius = self.activation_dimensions[1].radius;
        self.append_axis1_neighbor_targets(
            min_coord - radius,
            max_coord + radius,
            activation,
            observation_id,
            stance_phase,
            stance_pos,
            bounds,
            age,
            apex,
            rewards,
            writes,
        );
    }

    /// Append every policy-admitted apex target in `entries` when no spatial axes exist.
    #[allow(clippy::too_many_arguments)]
    fn append_all_apex_outcomes(
        &self,
        activation: &Activation,
        observation_id: ObservationId,
        stance_phase: PhaseId,
        stance_pos: &Position,
        age: u32,
        entries: &[ApexEntry],
        rewards: &[Reward],
        writes: &mut Vec<ConsequenceWrite>,
    ) {

        // Record each policy-admitted apex target together with its share of this frame's rewards.
        for target in entries {
            self.append_single_apex_outcome(activation, observation_id, stance_phase, stance_pos, age, target, rewards, writes);
        }
    }

    /// Probe `apex.point_axis1` across `[from_coord..=to_coord]` and emit all targets within full spatial radius.
    #[allow(clippy::too_many_arguments)]
    fn append_axis1_neighbor_targets(
        &self,
        from_coord: i32,
        to_coord: i32,
        activation: &Activation,
        observation_id: ObservationId,
        stance_phase: PhaseId,
        stance_pos: &Position,
        holder_bounds: &SpatialBounds,
        age: u32,
        apex: &ApexIndex,
        rewards: &[Reward],
        writes: &mut Vec<ConsequenceWrite>,
    ) {

        // Visit every occupied coordinate bucket in the holder's radius-1 axis-1 span.
        for coord in from_coord..=to_coord {
            let Some(indices) = apex.point_axis1.get(&coord) else { continue; };
            self.append_indexed_apex_targets(
                indices,
                activation,
                observation_id,
                stance_phase,
                stance_pos,
                holder_bounds,
                age,
                apex,
                rewards,
                writes,
            );
        }
    }

    /// Emit outcomes for each apex entry referenced by `indices` whose footprint lies within shared spatial radius.
    #[allow(clippy::too_many_arguments)]
    fn append_indexed_apex_targets(
        &self,
        indices: &[usize],
        activation: &Activation,
        observation_id: ObservationId,
        stance_phase: PhaseId,
        stance_pos: &Position,
        holder_bounds: &SpatialBounds,
        age: u32,
        apex: &ApexIndex,
        rewards: &[Reward],
        writes: &mut Vec<ConsequenceWrite>,
    ) {

        // Filter each candidate apex target by shared spatial radius before emitting its consequence write.
        for &idx in indices {
            if !self.within_spatial_radius(holder_bounds, &apex.bounds[idx]) { continue; }
            self.append_single_apex_outcome(
                activation,
                observation_id,
                stance_phase,
                stance_pos,
                age,
                &apex.entries[idx],
                rewards,
                writes,
            );
        }
    }

    /// Whether `holder_bounds` and `target_bounds` lie within each shared spatial dimension's radius.
    fn within_spatial_radius(&self, holder_bounds: &SpatialBounds, target_bounds: &SpatialBounds) -> bool {

        // Check every shared spatial axis `1..`; unshared axes impose no restriction.
        let limit = holder_bounds.len().min(target_bounds.len());
        for axis in 1..limit {
            let (Some((h_min, h_max)), Some((t_min, t_max))) = (holder_bounds[axis], target_bounds[axis]) else {
                continue;
            };
            let radius = self.activation_dimensions[axis].radius;
            if t_min > h_max + radius || h_min > t_max + radius { return false; }
        }
        true
    }

    /// Emit one `ConsequenceWrite::Record` for `target` when `self.policy.future` admits `(activation.kind, target.kind)`.
    #[allow(clippy::too_many_arguments)]
    fn append_single_apex_outcome(
        &self,
        activation: &Activation,
        observation_id: ObservationId,
        stance_phase: PhaseId,
        stance_pos: &Position,
        age: u32,
        target: &ApexEntry,
        rewards: &[Reward],
        writes: &mut Vec<ConsequenceWrite>,
    ) {

        // Skip targets excluded by the future-consequence policy, then emit the outcome record.
        if !self.policy.future[activation.kind as usize][target.kind as usize] { return; }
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
