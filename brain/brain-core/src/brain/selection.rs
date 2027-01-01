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

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use super::types::{BucketCandidate, Proposal};
use crate::brain::{Brain, Output};
use crate::core::Position;
use crate::storage::{ConsequenceSummary, ConsequenceTarget, ConsequenceWrite, FunctionIndexUpdate, InferQuery};
use crate::types::*;

/// Aggregated voter ballots for the next frame, keyed by `(neuron_dimension, board_position)`.
#[derive(Default)]
struct BallotBox {
    table: FxHashMap<(NeuronDimensionId, Position), FxHashMap<u32, BucketCandidate>>,
    voters_at: FxHashMap<(NeuronDimensionId, Position), usize>,
    untried_at: FxHashMap<(NeuronDimensionId, Position), BTreeSet<u32>>,
    silent_share: FxHashMap<(NeuronDimensionId, Position), f64>,
}

/// Prepared electorate reads collected before the single fused end-of-frame `Thalamus` op.
struct ElectorateReads {
    candidates: Vec<ActivationId>,
    readers: Vec<ActivationId>,
    chain_of: FxHashMap<ActivationId, Vec<ActivationId>>,
    reads: Vec<InferQuery>,
}

impl Brain {
    /// Step 8 (Infer): execute the single fused end-of-frame `Thalamus` op (Credit -> Decommission
    /// `DropDeadNeurons` + `FunctionIndexUpdate`s -> Infer `ConsequenceSummary` reads), resolve
    /// inference for `frame_no + 1`, and stash weak predictions for the next frame.
    pub(crate) fn infer_next_frame(
        &mut self,
        consequence_tasks: Vec<(NeuronId, Vec<ConsequenceWrite>)>,
        pre_decommission_version: usize,
        decommission_updates: Vec<(NeuronId, Vec<FunctionIndexUpdate>)>,
    ) -> Vec<Output> {

        // Prepare electorate readers before running the single fused end-of-frame `Thalamus` op.
        let ahead = self.frame_no + 1;
        let electorate = self.collect_electorate_reads(ahead);
        let summaries = self.thalamus.execute_end_of_frame_op(
            consequence_tasks,
            pre_decommission_version,
            decommission_updates,
            electorate.reads,
        );

        // Apply ancestor inhibition, weigh ballots, resolve outputs, and stash weak predictions.
        let voters = self.build_voters_from_summaries(
            ahead,
            electorate.candidates,
            &electorate.readers,
            &electorate.chain_of,
            summaries,
        );
        let ballots = self.tally_ballots(&voters);
        let inference = self.resolve_inference(ballots, ahead);
        self.stash_pending_weak(&inference, ahead);
        inference
    }

    /// Collect all eligible voting activations in the temporal window, their covering ancestor chains,
    /// and the `(neuron_id, (phase_id, offset_t))` tally queries needed for `ahead`.
    fn collect_electorate_reads(&self, ahead: FrameNumber) -> ElectorateReads {

        // Eligible electorate: alive activations inside the temporal window; weak ones vote on their own frame only.
        let window = self.time_size() as FrameNumber;
        let mut candidates: Vec<ActivationId> = self
            .board
            .activations
            .values()
            .filter(|activation| {
                let age = self.frame_no - activation.pos[0] as FrameNumber;
                age >= 0 && age < window && (activation.strong || age == 0)
            })
            .map(|activation| activation.id)
            .collect();
        candidates.sort_unstable();

        // Include every covering Call above each candidate and attach each reader's live board neighbors.
        let (readers, chain_of) = self.collect_covering_chains(&candidates);
        let reads = self.build_electorate_queries(&readers, ahead);
        ElectorateReads { candidates, readers, chain_of, reads }
    }

    /// Build `InferQuery` payloads for `readers` in exact input order, parallelizing across cores when large.
    fn build_electorate_queries(&self, readers: &[ActivationId], ahead: FrameNumber) -> Vec<InferQuery> {

        // Read `Board` neighbor keys in parallel when the electorate is large enough to amortize dispatch.
        if readers.len() >= 32 {
            return readers
                .par_iter()
                .filter_map(|&activation_id| self.build_single_infer_query(activation_id, ahead))
                .collect();
        }
        readers
            .iter()
            .filter_map(|&activation_id| self.build_single_infer_query(activation_id, ahead))
            .collect()
    }

    /// Build one `InferQuery` for `activation_id` against `ahead` from `self.board`.
    fn build_single_infer_query(&self, activation_id: ActivationId, ahead: FrameNumber) -> Option<InferQuery> {

        // Read the activation metadata and collect its deduplicated live board neighbor keys.
        let activation = self.board.activation(activation_id)?;
        Some(InferQuery {
            neuron_id: activation.neuron_id,
            phase_id: activation.phase_id,
            offset_t: (ahead - activation.pos[0] as FrameNumber) as i32,
            covered_by: activation.covered_by.map(|state| state.neuron_id),
            neighbors: self.board.get_activation_neighbor_keys(activation.id),
        })
    }

    /// Gather deduplicated reader activation IDs and per-candidate covering ancestor chains.
    fn collect_covering_chains(
        &self,
        candidates: &[ActivationId],
    ) -> (Vec<ActivationId>, FxHashMap<ActivationId, Vec<ActivationId>>) {

        // Walk each candidate's linear `covered_by` chain and union all covering ancestors into `readers`.
        let mut readers: Vec<ActivationId> = candidates.to_vec();
        let mut chain_of: FxHashMap<ActivationId, Vec<ActivationId>> = FxHashMap::default();
        for &activation_id in candidates {
            let chain: Vec<ActivationId> = self
                .board
                .list_covering_states(activation_id)
                .iter()
                .map(|state| state.activation_id)
                .collect();
            readers.extend(chain.iter().copied());
            chain_of.insert(activation_id, chain);
        }
        readers.sort_unstable();
        readers.dedup();
        (readers, chain_of)
    }

    /// Convert raw reader consequence summaries into base proposals, apply ancestor inhibition, and record voter stats.
    fn build_voters_from_summaries(
        &mut self,
        ahead: FrameNumber,
        candidates: Vec<ActivationId>,
        readers: &[ActivationId],
        chain_of: &FxHashMap<ActivationId, Vec<ActivationId>>,
        summaries: Vec<Vec<ConsequenceSummary>>,
    ) -> Vec<(ActivationId, Vec<Proposal>)> {

        // Project each non-empty reader summary list into sorted base proposals.
        let mut proposals_of: FxHashMap<ActivationId, Vec<Proposal>> = FxHashMap::default();
        for (&activation_id, found) in readers.iter().zip(summaries) {
            if !found.is_empty() {
                proposals_of.insert(activation_id, self.list_proposals(activation_id, &found, ahead));
            }
        }

        // Silence covered activations in any dimension where a covering ancestor speaks and record voter counts.
        let voters = self.filter_unsilenced_voters(candidates, chain_of, &proposals_of);
        self.last_stats.voters = voters.len();
        self.last_stats.voters_above_base = voters
            .iter()
            .filter(|(activation_id, _)| self.board.activation(*activation_id).map_or(false, |a| a.height > 0))
            .count();
        voters
    }

    /// Turn what one activation's neuron recorded at its `(phase_id, offset_t = age + 1)` into the
    /// base symbols it proposes for `ahead`, one entry per symbol and position.
    fn list_proposals(
        &self,
        activation_id: ActivationId,
        summaries: &[ConsequenceSummary],
        ahead: FrameNumber,
    ) -> Vec<Proposal> {

        // Merge summaries projecting onto the same `(neuron_dimension, pos, bucket)` target.
        let Some(activation) = self.board.activation(activation_id) else { return Vec::new(); };
        let dim_count = self.activation_dimensions.len();
        let mut merged: FxHashMap<(NeuronDimensionId, Position, Option<u32>), (f64, f64, f64)> = FxHashMap::default();
        for summary in summaries {
            self.record_summary_proposal(&activation.pos, dim_count, summary, ahead, &mut merged);
        }

        // Collect merged proposals in deterministic `(neuron_dimension, pos, bucket)` order.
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

    /// Project one `ConsequenceSummary` onto `merged` (silence at zero in space, living base targets at `holder + offset`).
    fn record_summary_proposal(
        &self,
        holder_pos: &Position,
        dim_count: usize,
        summary: &ConsequenceSummary,
        ahead: FrameNumber,
        merged: &mut FxHashMap<(NeuronDimensionId, Position, Option<u32>), (f64, f64, f64)>,
    ) {

        // Silence in an action neuron dimension is proposed for the frame ahead, at zero in space.
        let named = match summary.target {
            ConsequenceTarget::Neuron(neuron, _) => neuron,
            ConsequenceTarget::Silent(neuron_dim) => {
                let silent_dims = self.neuron_dimension_activation_dimensions(neuron_dim);
                let pos = Position::make(dim_count, |axis| {
                    if axis == 0 { Some(ahead as i32) } else { silent_dims.has(axis).then_some(0) }
                });
                merged.entry((neuron_dim, pos, None)).or_insert((0.0, 0.0, 0.0)).0 += summary.count;
                return;
            }
        };

        // Only living base targets propose; interneurons wait for higher-level expansion and propose nothing.
        let Some(target) = self.thalamus.registry.get(named) else { return; };
        let Some(neuron_dim) = target.neuron_dimension else { return; };
        if !target.alive || target.kind == NeuronKind::Inter { return; }

        // Place the base target at `holder_pos + summary.offset` across its spatial activation dimensions.
        let target_dims = self.neuron_dimension_activation_dimensions(neuron_dim);
        let pos = Position::make(dim_count, |axis| {
            if axis == 0 {
                Some(ahead as i32)
            }
            else if target_dims.has(axis) {
                Some(holder_pos[axis] + summary.offset[axis])
            }
            else {
                None
            }
        });
        let entry = merged.entry((neuron_dim, pos, Some(target.bucket))).or_insert((0.0, 0.0, 0.0));
        entry.0 += summary.count;
        entry.1 += summary.total;
        entry.2 += summary.abs_total;
    }

    /// Silence each covered candidate in every neuron dimension where any covering ancestor proposes.
    fn filter_unsilenced_voters(
        &self,
        candidates: Vec<ActivationId>,
        chain_of: &FxHashMap<ActivationId, Vec<ActivationId>>,
        proposals_of: &FxHashMap<ActivationId, Vec<Proposal>>,
    ) -> Vec<(ActivationId, Vec<Proposal>)> {

        // Keep only non-silenced proposals for each voting candidate.
        let mut voters = Vec::new();
        for activation_id in candidates {
            let Some(proposals) = proposals_of.get(&activation_id) else { continue; };
            let silenced = Self::collect_silenced_dimensions(&chain_of[&activation_id], proposals_of);
            let kept: Vec<Proposal> = proposals
                .iter()
                .filter(|proposal| !silenced.contains(&proposal.neuron_dimension))
                .cloned()
                .collect();
            if !kept.is_empty() {
                voters.push((activation_id, kept));
            }
        }
        voters
    }

    /// Collect all neuron dimensions proposed by any covering ancestor in `ancestors`.
    fn collect_silenced_dimensions(
        ancestors: &[ActivationId],
        proposals_of: &FxHashMap<ActivationId, Vec<Proposal>>,
    ) -> Vec<NeuronDimensionId> {

        // Union every ancestor's proposed dimensions into `silenced`.
        let mut silenced = Vec::new();
        for ancestor in ancestors {
            if let Some(ancestor_proposals) = proposals_of.get(ancestor) {
                Self::extend_silenced_dimensions(ancestor_proposals, &mut silenced);
            }
        }
        silenced
    }

    /// Append unique `neuron_dimension` IDs from `proposals` onto `silenced`.
    fn extend_silenced_dimensions(proposals: &[Proposal], silenced: &mut Vec<NeuronDimensionId>) {

        // Record each proposed dimension once.
        for proposal in proposals {
            if !silenced.contains(&proposal.neuron_dimension) {
                silenced.push(proposal.neuron_dimension);
            }
        }
    }

    /// Accumulate each voter's height-, evidence-, and recency-weighted ballots, untried action buckets,
    /// and silent vote shares per `(neuron_dimension, board_position)`.
    fn tally_ballots(&self, voters: &[(ActivationId, Vec<Proposal>)]) -> BallotBox {

        // Cast each active voter's weighted proposals into the ballot box.
        let mut ballots = BallotBox::default();
        for (activation_id, named) in voters {
            self.tally_voter_ballots(*activation_id, named, &mut ballots);
        }
        ballots
    }

    /// Cast one voter's height-, evidence-, and recency-weighted ballots into `ballots`.
    fn tally_voter_ballots(&self, activation_id: ActivationId, named: &[Proposal], ballots: &mut BallotBox) {

        // Compute voter recency (`1 / (gap + 1)`) and per-key normalization scale.
        let Some(voter) = self.board.activation(activation_id) else { return; };
        let latest_frame = self.board.latest_covered_frame(activation_id);
        let gap = (self.frame_no - latest_frame).max(0) as f64;
        let recency = 1.0 / (gap + 1.0);
        let scale = Self::compute_voter_scale(named);

        // Record voter participation / untried buckets and cast weighted votes.
        self.record_voter_participation(&scale, named, ballots);
        Self::cast_voter_proposals(named, &scale, voter.height, recency, ballots);
    }

    /// Compute one voter's own `(total_count, symbol_count, abs_total)` per `(neuron_dimension, position)`.
    fn compute_voter_scale(named: &[Proposal]) -> FxHashMap<(NeuronDimensionId, Position), (f64, f64, f64)> {

        // Accumulate total observations and non-silent reward magnitude totals per `(neuron_dimension, pos)`.
        let mut scale: FxHashMap<(NeuronDimensionId, Position), (f64, f64, f64)> = FxHashMap::default();
        for proposal in named {
            let entry = scale.entry((proposal.neuron_dimension, proposal.pos.clone())).or_insert((0.0, 0.0, 0.0));
            entry.0 += proposal.count;
            if proposal.bucket.is_some() {
                entry.1 += proposal.count;
                entry.2 += proposal.abs_total;
            }
        }
        scale
    }

    /// Record voter counts and any untried action buckets for each key in `scale`.
    fn record_voter_participation(
        &self,
        scale: &FxHashMap<(NeuronDimensionId, Position), (f64, f64, f64)>,
        named: &[Proposal],
        ballots: &mut BallotBox,
    ) {

        // Increment `voters_at` and record untried action buckets for action dimensions with observations.
        for (key, &(_, symbols, _)) in scale {
            *ballots.voters_at.entry(key.clone()).or_default() += 1;
            let neuron_dim = &self.neuron_dimensions[key.0 as usize];
            if neuron_dim.kind != NeuronKind::Action || symbols <= 0.0 { continue; }
            let untried = ballots.untried_at.entry(key.clone()).or_default();
            Self::record_untried_action_buckets(key, neuron_dim.resolution, named, untried);
        }
    }

    /// Insert every bucket in `0..resolution` that `named` never observed at `key` into `untried`.
    fn record_untried_action_buckets(
        key: &(NeuronDimensionId, Position),
        resolution: u32,
        named: &[Proposal],
        untried: &mut BTreeSet<u32>,
    ) {

        // Mark any unobserved bucket at `key` as untried for negative-action exploration.
        for bucket in 0..resolution {
            let observed = named
                .iter()
                .any(|proposal| proposal.neuron_dimension == key.0 && proposal.pos == key.1 && proposal.bucket == Some(bucket));
            if !observed {
                untried.insert(bucket);
            }
        }
    }

    /// Cast one voter's silent shares and normalized/raw weighted bucket votes into `ballots`.
    fn cast_voter_proposals(
        named: &[Proposal],
        scale: &FxHashMap<(NeuronDimensionId, Position), (f64, f64, f64)>,
        height: u32,
        recency: f64,
        ballots: &mut BallotBox,
    ) {

        // Distribute this voter's weighted share and reward estimate across each of its proposals.
        for proposal in named {
            let key = (proposal.neuron_dimension, proposal.pos.clone());
            let (count, symbols, abs_total) = scale[&key];
            if count <= 0.0 || proposal.count <= 0.0 { continue; }
            let Some(bucket) = proposal.bucket else {
                *ballots.silent_share.entry(key).or_default() += proposal.count / count * recency;
                continue;
            };
            let mean = proposal.total / proposal.count;
            let mean_abs = abs_total / symbols;
            let weight = proposal.count.sqrt() * (1 + height) as f64 * recency;
            let candidate = ballots.table.entry(key).or_default().entry(bucket).or_default();
            candidate.share += proposal.count / count * recency;
            candidate.norm_weighted += weight * if mean_abs > 0.0 { mean / mean_abs } else { 0.0 };
            candidate.raw_weighted += weight * mean;
            candidate.weight_sum += weight;
        }
    }

    /// Resolve the winning bucket per `(neuron_dimension, position)`, applying silence and untried-action
    /// exploration policies, and translate output positions back into window coordinates.
    fn resolve_inference(&self, ballots: BallotBox, ahead: FrameNumber) -> Vec<Output> {

        // Resolve keys in deterministic sorted `(neuron_dimension, position)` order.
        let mut keys: Vec<(NeuronDimensionId, Position)> = ballots.table.keys().cloned().collect();
        keys.sort();
        let mut inference = Vec::new();
        for key in keys {
            if let Some(output) = self.resolve_key_output(&ballots, &key, ahead) {
                inference.push(output);
            }
        }
        inference
    }

    /// Resolve the single winning `Output` (if not suppressed by policy) for `(neuron_dimension, position)`.
    fn resolve_key_output(
        &self,
        ballots: &BallotBox,
        key: &(NeuronDimensionId, Position),
        ahead: FrameNumber,
    ) -> Option<Output> {

        // Pick the winning bucket and apply silence / negative-action exploration policies.
        let neuron_dim = &self.neuron_dimensions[key.0 as usize];
        let is_action = neuron_dim.kind == NeuronKind::Action;
        let (bucket, norm_est, share, estimate) = Self::select_best_bucket(&ballots.table[key], is_action)?;
        if is_action && self.is_silenced_by_policy(ballots, key) { return None; }
        let (bucket, share, estimate) =
            self.apply_negative_action_policy(ballots, key, is_action, norm_est, bucket, share, estimate)?;

        // Translate winning coordinates back into window space and construct the `Output`.
        let activation_dimensions = &self.channels[neuron_dim.channel as usize].activation_dimensions;
        let pos = self.board.to_window_pos(&key.1, ahead, activation_dimensions);
        Some(Output {
            neuron_dimension: key.0,
            bucket,
            pos,
            kind: neuron_dim.kind,
            estimate,
            share,
            voters: ballots.voters_at[key],
        })
    }

    /// Pick the best candidate bucket in `candidates`: normalized estimate for actions, share for events.
    fn select_best_bucket(
        candidates: &FxHashMap<u32, BucketCandidate>,
        is_action: bool,
    ) -> Option<(u32, f64, f64, f64)> {

        // Scan every candidate bucket and retain the best `(bucket, norm_est, share, raw_est)`.
        let mut best: Option<(u32, f64, f64, f64)> = None;
        for (&bucket, candidate) in candidates {
            let weighed = is_action && candidate.weight_sum > 0.0;
            let est = if weighed { candidate.norm_weighted / candidate.weight_sum } else { 0.0 };
            let raw = if weighed { candidate.raw_weighted / candidate.weight_sum } else { 0.0 };
            if Self::is_better_bucket(best, bucket, est, candidate.share, is_action) {
                best = Some((bucket, est, candidate.share, raw));
            }
        }
        best
    }

    /// True when `(bucket, est, share)` beats `best` under action or event resolution tie-breakers.
    fn is_better_bucket(
        best: Option<(u32, f64, f64, f64)>,
        bucket: u32,
        est: f64,
        share: f64,
        is_action: bool,
    ) -> bool {

        // First candidate always wins; otherwise compare estimate (for actions), then share, then lower bucket ID.
        let Some((best_bucket, best_est, best_share, _)) = best else { return true; };
        let by_share = share > best_share + 1e-12 || ((share - best_share).abs() <= 1e-12 && bucket < best_bucket);
        if is_action {
            est > best_est + 1e-12 || ((est - best_est).abs() <= 1e-12 && by_share)
        }
        else {
            by_share
        }
    }

    /// True when `ActionPolicy::Nothing` suppresses action output because silence outweighs every action.
    fn is_silenced_by_policy(&self, ballots: &BallotBox, key: &(NeuronDimensionId, Position)) -> bool {

        // Compare silent vote share against the highest bucket share at `key`.
        if self.policy.action != ActionPolicy::Nothing { return false; }
        let silent = ballots.silent_share.get(key).copied().unwrap_or(0.0);
        let most = ballots.table[key].values().map(|candidate| candidate.share).fold(0.0, f64::max);
        silent > most + 1e-12
    }

    /// When every observed action is negative, explore the first untried bucket or suppress under `ActionPolicy::Nothing`.
    #[allow(clippy::too_many_arguments)]
    fn apply_negative_action_policy(
        &self,
        ballots: &BallotBox,
        key: &(NeuronDimensionId, Position),
        is_action: bool,
        norm_est: f64,
        bucket: u32,
        share: f64,
        estimate: f64,
    ) -> Option<(u32, f64, f64)> {

        // Keep the chosen bucket when non-action or non-negative.
        if !is_action || norm_est >= 0.0 { return Some((bucket, share, estimate)); }

        // Explore the lowest untried bucket if one exists, otherwise defer to `self.policy.action`.
        if let Some(&first) = ballots.untried_at.get(key).and_then(|untried| untried.iter().next()) {
            let untried_share = ballots.table[key].get(&first).map_or(0.0, |candidate| candidate.share);
            return Some((first, untried_share, 0.0));
        }
        if self.policy.action == ActionPolicy::Nothing { return None; }
        Some((bucket, share, estimate))
    }

    /// Stash this frame's inferred outputs in board coordinates so the next frame can admit any
    /// unconfirmed predictions as weak base activations.
    fn stash_pending_weak(&mut self, inference: &[Output], ahead: FrameNumber) {

        // Translate each output's window coordinates into board coordinates for the next frame.
        self.pending_weak = inference
            .iter()
            .map(|output| {
                let neuron_id = self.find_base_neuron(output.neuron_dimension, output.bucket);
                let activation_dimensions = self.neuron_dimension_activation_dimensions(output.neuron_dimension);
                let held = self.board.to_board_pos(&output.pos, ahead, activation_dimensions);
                (neuron_id, held)
            })
            .collect();
    }
}
