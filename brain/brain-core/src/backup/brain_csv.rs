use std::collections::VecDeque;
use std::io::BufWriter;
use std::fs::File;
use std::path::Path;

use super::codec::CsvCodec;
use crate::board::Board;
use crate::brain::{Brain, FrameStats, DEFAULT_T};
use crate::core::{ActivationDimensions, EdgeSnapshot, Policy};
use crate::dictionary::{Function, Relation};
use crate::storage::{Neuron, NeuronFacts, Observation, OutcomeTarget, RewardOutcome};
use crate::types::*;

/// Headerless relational CSV writer and reader for all durable `Brain` state (12 tables matching `apps/db/db.sql`).
pub(super) struct BrainCsv;

impl BrainCsv {
    /// Write all 12 durable brain CSV tables into `folder`.
    pub(super) fn save(brain: &Brain, folder: &Path) -> Result<(), String> {

        // Write scalar metadata, dimensions, channels, neurons, functions, observations, and ledger.
        Self::write_brain_meta(brain, folder)?;
        Self::write_activation_dimensions(brain, folder)?;
        Self::write_channels(brain, folder)?;
        Self::write_neuron_dimensions(brain, folder)?;
        let neurons = brain.thalamus.export_all_neurons();
        Self::write_neurons(brain, &neurons, folder)?;
        Self::write_functions(&neurons, folder)?;
        Self::write_function_relations(&neurons, folder)?;
        Self::write_observations(&neurons, folder)?;
        Self::write_observation_edges(&neurons, folder)?;
        Self::write_observation_inner(&neurons, folder)?;
        Self::write_observation_rewards(&neurons, folder)?;
        Self::write_ledger(brain, folder)
    }

    /// Write `brain.csv` key-value scalar metadata rows.
    fn write_brain_meta(brain: &Brain, folder: &Path) -> Result<(), String> {

        // Emit every top-level durable brain scalar in deterministic key order.
        let mut writer = CsvCodec::create_writer(folder, "brain.csv")?;
        let rows = [
            ("h", brain.h.to_string()),
            ("policy_past", CsvCodec::format_policy_grid(&brain.policy.past)),
            ("policy_future", CsvCodec::format_policy_grid(&brain.policy.future)),
            ("action_policy", CsvCodec::format_action_policy(brain.policy.action)),
            ("same_channel_tiebreak", CsvCodec::format_bool(brain.same_channel_tiebreak)),
            ("frame_no", brain.frame_no.to_string()),
            ("alive", brain.alive.to_string()),
            ("base_count", brain.base_count.to_string()),
        ];
        for (key, value) in rows {
            CsvCodec::write_row(&mut writer, &[key.to_string(), value], "brain.csv")?;
        }
        Ok(())
    }

    /// Write `activation_dimensions.csv` (`idx, name, radius, size`).
    fn write_activation_dimensions(brain: &Brain, folder: &Path) -> Result<(), String> {

        // Emit one row per activation dimension starting with time at index 0.
        let mut writer = CsvCodec::create_writer(folder, "activation_dimensions.csv")?;
        for (idx, dim) in brain.activation_dimensions.iter().enumerate() {
            let cells = [idx.to_string(), dim.name.clone(), dim.radius.to_string(), dim.size.to_string()];
            CsvCodec::write_row(&mut writer, &cells, "activation_dimensions.csv")?;
        }
        Ok(())
    }

    /// Write `channels.csv` (`id, name, event_dim, action_dim, axes`).
    fn write_channels(brain: &Brain, folder: &Path) -> Result<(), String> {

        // Emit one row per declared channel in ID order.
        let mut writer = CsvCodec::create_writer(folder, "channels.csv")?;
        for channel in &brain.channels {
            let cells = [
                channel.id.to_string(),
                channel.name.clone(),
                CsvCodec::format_optional(channel.event),
                CsvCodec::format_optional(channel.action),
                CsvCodec::format_list(channel.activation_dimensions.space()),
            ];
            CsvCodec::write_row(&mut writer, &cells, "channels.csv")?;
        }
        Ok(())
    }

    /// Write `neuron_dimensions.csv` (`id, name, channel_id, kind, resolution, first_neuron_id`).
    fn write_neuron_dimensions(brain: &Brain, folder: &Path) -> Result<(), String> {

        // Emit one row per declared event/action neuron dimension in ID order.
        let mut writer = CsvCodec::create_writer(folder, "neuron_dimensions.csv")?;
        for dim in &brain.neuron_dimensions {
            let cells = [
                dim.id.to_string(),
                dim.name.clone(),
                dim.channel.to_string(),
                CsvCodec::format_kind(dim.kind),
                dim.resolution.to_string(),
                dim.first.to_string(),
            ];
            CsvCodec::write_row(&mut writer, &cells, "neuron_dimensions.csv")?;
        }
        Ok(())
    }

    /// Write `neurons.csv` combining `Registry.facts` and per-`Neuron` durable metadata.
    fn write_neurons(brain: &Brain, neurons: &[Neuron], folder: &Path) -> Result<(), String> {

        // Emit one row per neuron in ascending `NeuronId` order.
        let mut writer = CsvCodec::create_writer(folder, "neurons.csv")?;
        for neuron in neurons {
            let facts = &brain.thalamus.registry[neuron.id];
            let cells = [
                neuron.id.to_string(),
                CsvCodec::format_kind(facts.kind),
                CsvCodec::format_optional(facts.neuron_dimension),
                facts.bucket.to_string(),
                CsvCodec::format_optional(facts.channel),
                CsvCodec::format_bool(facts.alive && neuron.alive),
                neuron.h.to_string(),
                neuron.next_phase_id.to_string(),
                neuron.next_relation_id.to_string(),
                neuron.next_observation_id.to_string(),
            ];
            CsvCodec::write_row(&mut writer, &cells, "neurons.csv")?;
        }
        Ok(())
    }

    /// Write `functions.csv` (`interneuron_id, is_cycle, is_closed_shape, phases`).
    fn write_functions(neurons: &[Neuron], folder: &Path) -> Result<(), String> {

        // Emit one row for every neuron holding an owned `Function`.
        let mut writer = CsvCodec::create_writer(folder, "functions.csv")?;
        for neuron in neurons {
            let Some(function) = neuron.function.as_ref() else {
                continue;
            };
            let phases: Vec<PhaseId> = function.phases.iter().copied().collect();
            let cells = [
                neuron.id.to_string(),
                CsvCodec::format_bool(function.is_cycle),
                CsvCodec::format_bool(function.is_closed_shape),
                CsvCodec::format_list(&phases),
            ];
            CsvCodec::write_row(&mut writer, &cells, "functions.csv")?;
        }
        Ok(())
    }

    /// Write `function_relations.csv` (`interneuron_id, seq_idx, relation_id, offset, end_a, end_b`).
    fn write_function_relations(neurons: &[Neuron], folder: &Path) -> Result<(), String> {

        // Stream all relations for every neuron holding an owned `Function`.
        let mut writer = CsvCodec::create_writer(folder, "function_relations.csv")?;
        for neuron in neurons {
            if let Some(function) = neuron.function.as_ref() {
                Self::write_single_function_relations(&mut writer, neuron.id, function)?;
            }
        }
        Ok(())
    }

    /// Write the ordered relation rows of one `Function` into `function_relations.csv`.
    fn write_single_function_relations(
        writer: &mut BufWriter<File>,
        interneuron_id: NeuronId,
        function: &Function,
    ) -> Result<(), String> {

        // Emit one row per relation in `function.relations` order.
        for (seq_idx, relation) in function.relations.iter().enumerate() {
            let cells = [
                interneuron_id.to_string(),
                seq_idx.to_string(),
                relation.relation_id.to_string(),
                CsvCodec::format_offset(&relation.offset),
                CsvCodec::format_neuron_stack(&relation.end_a),
                CsvCodec::format_neuron_stack(&relation.end_b),
            ];
            CsvCodec::write_row(writer, &cells, "function_relations.csv")?;
        }
        Ok(())
    }

    /// Write `observations.csv` (`neuron_id, observation_id, activation_id, phase_id, covered_by`).
    fn write_observations(neurons: &[Neuron], folder: &Path) -> Result<(), String> {

        // Stream every neuron's observation history rows in chronological order.
        let mut writer = CsvCodec::create_writer(folder, "observations.csv")?;
        for neuron in neurons {
            Self::write_neuron_observations(&mut writer, neuron)?;
        }
        Ok(())
    }

    /// Write all observation header rows of one `Neuron`.
    fn write_neuron_observations(writer: &mut BufWriter<File>, neuron: &Neuron) -> Result<(), String> {

        // Emit one row per `Observation` in `neuron.history` (oldest first).
        for observation in &neuron.history {
            let cells = [
                neuron.id.to_string(),
                observation.id.to_string(),
                observation.activation_id.to_string(),
                observation.phase.to_string(),
                CsvCodec::format_optional(observation.covered_by),
            ];
            CsvCodec::write_row(writer, &cells, "observations.csv")?;
        }
        Ok(())
    }

    /// Write `observation_edges.csv` storing both outside (`is_absorbed=0`) and absorbed (`is_absorbed=1`) edges.
    fn write_observation_edges(neurons: &[Neuron], folder: &Path) -> Result<(), String> {

        // Stream outside and absorbed edge snapshots across every neuron's observation history.
        let mut writer = CsvCodec::create_writer(folder, "observation_edges.csv")?;
        for neuron in neurons {
            Self::write_neuron_observation_edges(&mut writer, neuron)?;
        }
        Ok(())
    }

    /// Write all outside and absorbed edge rows belonging to one `Neuron`.
    fn write_neuron_observation_edges(writer: &mut BufWriter<File>, neuron: &Neuron) -> Result<(), String> {

        // Write outside edges (`is_absorbed = false`) followed by absorbed edges (`is_absorbed = true`).
        for observation in &neuron.history {
            Self::write_edge_snapshot_list(writer, neuron.id, observation.id, false, &observation.edges)?;
            Self::write_edge_snapshot_list(writer, neuron.id, observation.id, true, &observation.absorbed)?;
        }
        Ok(())
    }

    /// Write a slice of `EdgeSnapshot`s for one observation into `observation_edges.csv`.
    fn write_edge_snapshot_list(
        writer: &mut BufWriter<File>,
        neuron_id: NeuronId,
        observation_id: ObservationId,
        is_absorbed: bool,
        snapshots: &[EdgeSnapshot],
    ) -> Result<(), String> {

        // Emit each snapshot preserving its sequence index within `edges` or `absorbed`.
        let flag = CsvCodec::format_bool(is_absorbed);
        for (seq_idx, snapshot) in snapshots.iter().enumerate() {
            let cells = [
                neuron_id.to_string(),
                observation_id.to_string(),
                flag.clone(),
                seq_idx.to_string(),
                snapshot.edge_id.to_string(),
                CsvCodec::format_offset(&snapshot.offset),
                CsvCodec::format_neuron_stack(&snapshot.end_a),
                CsvCodec::format_neuron_stack(&snapshot.end_b),
            ];
            CsvCodec::write_row(writer, &cells, "observation_edges.csv")?;
        }
        Ok(())
    }

    /// Write `observation_inner.csv` (`neuron_id, observation_id, seq_idx, relation_id, score`).
    fn write_observation_inner(neurons: &[Neuron], folder: &Path) -> Result<(), String> {

        // Stream all inner relation hit/miss records across every neuron's observations.
        let mut writer = CsvCodec::create_writer(folder, "observation_inner.csv")?;
        for neuron in neurons {
            Self::write_neuron_observation_inner(&mut writer, neuron)?;
        }
        Ok(())
    }

    /// Write all inner relation score rows belonging to one `Neuron`.
    fn write_neuron_observation_inner(writer: &mut BufWriter<File>, neuron: &Neuron) -> Result<(), String> {

        // Emit inner `(relation_id, score)` rows for each observation in `neuron.history`.
        for observation in &neuron.history {
            Self::write_single_observation_inner(writer, neuron.id, observation)?;
        }
        Ok(())
    }

    /// Write one observation's inner relation hit/miss rows.
    fn write_single_observation_inner(
        writer: &mut BufWriter<File>,
        neuron_id: NeuronId,
        observation: &Observation,
    ) -> Result<(), String> {

        // Emit each `(relation_id, score)` entry in exact recorded order.
        for (seq_idx, &(relation_id, score)) in observation.inner.iter().enumerate() {
            let cells = [
                neuron_id.to_string(),
                observation.id.to_string(),
                seq_idx.to_string(),
                relation_id.to_string(),
                score.to_string(),
            ];
            CsvCodec::write_row(writer, &cells, "observation_inner.csv")?;
        }
        Ok(())
    }

    /// Write `observation_rewards.csv` storing all recorded `RewardOutcome` rows.
    fn write_observation_rewards(neurons: &[Neuron], folder: &Path) -> Result<(), String> {

        // Stream all reward outcomes across every neuron's observation history.
        let mut writer = CsvCodec::create_writer(folder, "observation_rewards.csv")?;
        for neuron in neurons {
            Self::write_neuron_observation_rewards(&mut writer, neuron)?;
        }
        Ok(())
    }

    /// Write all reward outcome rows belonging to one `Neuron`.
    fn write_neuron_observation_rewards(writer: &mut BufWriter<File>, neuron: &Neuron) -> Result<(), String> {

        // Emit reward outcomes for every observation in `neuron.history`.
        for observation in &neuron.history {
            Self::write_single_observation_rewards(writer, neuron.id, observation)?;
        }
        Ok(())
    }

    /// Write one observation's reward outcome rows.
    fn write_single_observation_rewards(
        writer: &mut BufWriter<File>,
        neuron_id: NeuronId,
        observation: &Observation,
    ) -> Result<(), String> {

        // Encode each `RewardOutcome` (`target_kind`: 0 = Neuron, 1 = Silent).
        for (seq_idx, outcome) in observation.rewards.iter().enumerate() {
            let (target_kind, target_id, target_phase) = match outcome.target {
                OutcomeTarget::Neuron(target_neuron_id, phase_id) => ("0", target_neuron_id, phase_id),
                OutcomeTarget::Silent(dimension_id) => ("1", dimension_id, 0),
            };
            let cells = [
                neuron_id.to_string(),
                observation.id.to_string(),
                seq_idx.to_string(),
                outcome.holder_phase.to_string(),
                target_kind.to_string(),
                target_id.to_string(),
                target_phase.to_string(),
                CsvCodec::format_offset(&outcome.offset),
                outcome.frame.to_string(),
                outcome.reward.to_string(),
            ];
            CsvCodec::write_row(writer, &cells, "observation_rewards.csv")?;
        }
        Ok(())
    }

    /// Write `ledger.csv` (`seq_idx, neuron_id`).
    fn write_ledger(brain: &Brain, folder: &Path) -> Result<(), String> {

        // Emit each pending retired interneuron ID in queue order.
        let mut writer = CsvCodec::create_writer(folder, "ledger.csv")?;
        for (seq_idx, &neuron_id) in brain.ledger.iter().enumerate() {
            CsvCodec::write_row(&mut writer, &[seq_idx.to_string(), neuron_id.to_string()], "ledger.csv")?;
        }
        Ok(())
    }

    /// Load all 12 durable brain CSV tables from `folder` into fresh `brain` and rebuild all lookup indexes.
    pub(super) fn load(brain: &mut Brain, folder: &Path) -> Result<(), String> {

        // Restore scalar metadata, board dimensions, channels, neuron dimensions, and ledger.
        Self::read_brain_meta(brain, folder)?;
        brain.activation_dimensions = Self::read_activation_dimensions(folder)?;
        Self::normalize_activation_dimensions(&mut brain.activation_dimensions)?;
        brain.channels = Self::read_channels(folder)?;
        brain.neuron_dimensions = Self::read_neuron_dimensions(folder)?;
        brain.ledger = Self::read_ledger(folder)?;
        brain.last_stats = FrameStats::default();
        let board_size: Vec<i32> = brain.activation_dimensions.iter().map(|dim| dim.size).collect();
        brain.board = Board::new(board_size, brain.policy.clone());

        // Restore neurons, their owned functions, and their bounded observation histories.
        let (facts, mut neurons) = Self::read_neurons(folder)?;
        Self::read_functions(&mut neurons, folder)?;
        Self::read_function_relations(&mut neurons, folder)?;
        Self::read_observations(&mut neurons, folder)?;
        Self::read_observation_edges(&mut neurons, folder)?;
        Self::read_observation_inner(&mut neurons, folder)?;
        Self::read_observation_rewards(&mut neurons, folder)?;

        // Import neurons into `Thalamus` and rebuild per-neuron history indexes plus `function_index` / `used_by`.
        brain.thalamus.import_all_neurons(facts, neurons);
        Self::rebuild_interneuron_indexes(brain);
        Ok(())
    }

    /// Read `brain.csv` key-value scalar metadata into `brain`.
    fn read_brain_meta(brain: &mut Brain, folder: &Path) -> Result<(), String> {

        // Parse each `(key, value)` row into the matching `Brain` field.
        let mut policy = Policy::all_on();
        CsvCodec::read_rows(folder, "brain.csv", |line, fields| {
            CsvCodec::expect_columns("brain.csv", line, fields, 2)?;
            match fields[0].as_str() {
                "h" => brain.h = CsvCodec::parse_value::<usize>(&fields[1], "brain.csv", line, "h")?.max(1),
                "policy_past" => policy.past = CsvCodec::parse_policy_grid(&fields[1], "brain.csv", line)?,
                "policy_future" => policy.future = CsvCodec::parse_policy_grid(&fields[1], "brain.csv", line)?,
                "action_policy" => policy.action = CsvCodec::parse_action_policy(&fields[1], "brain.csv", line)?,
                "same_channel_tiebreak" => {
                    brain.same_channel_tiebreak =
                        CsvCodec::parse_bool(&fields[1], "brain.csv", line, "same_channel_tiebreak")?;
                }
                "frame_no" => brain.frame_no = CsvCodec::parse_value(&fields[1], "brain.csv", line, "frame_no")?,
                "alive" => brain.alive = CsvCodec::parse_value(&fields[1], "brain.csv", line, "alive")?,
                "base_count" => brain.base_count = CsvCodec::parse_value(&fields[1], "brain.csv", line, "base_count")?,
                _ => {}
            }
            Ok(())
        })?;
        brain.policy = policy;
        Ok(())
    }

    /// Read `activation_dimensions.csv` sorted by dimension index.
    fn read_activation_dimensions(folder: &Path) -> Result<Vec<ActivationDimension>, String> {

        // Parse `(idx, name, radius, size)` rows and sort by `idx`.
        let mut indexed = Vec::new();
        CsvCodec::read_rows(folder, "activation_dimensions.csv", |line, fields| {
            CsvCodec::expect_columns("activation_dimensions.csv", line, fields, 4)?;
            let idx: usize = CsvCodec::parse_value(&fields[0], "activation_dimensions.csv", line, "idx")?;
            let dim = ActivationDimension {
                name: fields[1].clone(),
                radius: CsvCodec::parse_value(&fields[2], "activation_dimensions.csv", line, "radius")?,
                size: CsvCodec::parse_value(&fields[3], "activation_dimensions.csv", line, "size")?,
            };
            indexed.push((idx, dim));
            Ok(())
        })?;
        indexed.sort_by_key(|(idx, _)| *idx);
        Ok(indexed.into_iter().map(|(_, dim)| dim).collect())
    }

    /// Validate restored activation dimensions, ensuring time exists and every spatial dimension has `size >= 1`.
    fn normalize_activation_dimensions(dimensions: &mut Vec<ActivationDimension>) -> Result<(), String> {

        // Default missing time dimension or invalid time size to `DEFAULT_T`.
        if dimensions.is_empty() {
            dimensions.push(ActivationDimension { name: "time".into(), radius: 1, size: DEFAULT_T });
            return Ok(());
        }
        if dimensions[0].size < 1 {
            dimensions[0].size = DEFAULT_T;
        }

        // Reject any spatial activation dimension with non-positive board extent.
        for dim in &dimensions[1..] {
            if dim.size < 1 {
                return Err(format!("activation dimension '{}' has invalid size {}", dim.name, dim.size));
            }
        }
        Ok(())
    }

    /// Read `channels.csv` sorted by `ChannelId`.
    fn read_channels(folder: &Path) -> Result<Vec<Channel>, String> {

        // Parse each channel row and sort by `id`.
        let mut channels = Vec::new();
        CsvCodec::read_rows(folder, "channels.csv", |line, fields| {
            CsvCodec::expect_columns("channels.csv", line, fields, 5)?;
            let axes: Vec<usize> = CsvCodec::parse_list(&fields[4], "channels.csv", line, "axis")?;
            channels.push(Channel {
                id: CsvCodec::parse_value(&fields[0], "channels.csv", line, "id")?,
                name: fields[1].clone(),
                event: CsvCodec::parse_optional(&fields[2], "channels.csv", line, "event_dim")?,
                action: CsvCodec::parse_optional(&fields[3], "channels.csv", line, "action_dim")?,
                activation_dimensions: ActivationDimensions::from_indices(&axes),
            });
            Ok(())
        })?;
        channels.sort_by_key(|channel| channel.id);
        Ok(channels)
    }

    /// Read `neuron_dimensions.csv` sorted by `NeuronDimensionId`.
    fn read_neuron_dimensions(folder: &Path) -> Result<Vec<NeuronDimension>, String> {

        // Parse each neuron dimension row and sort by `id`.
        let mut dims = Vec::new();
        CsvCodec::read_rows(folder, "neuron_dimensions.csv", |line, fields| {
            CsvCodec::expect_columns("neuron_dimensions.csv", line, fields, 6)?;
            dims.push(NeuronDimension {
                id: CsvCodec::parse_value(&fields[0], "neuron_dimensions.csv", line, "id")?,
                name: fields[1].clone(),
                channel: CsvCodec::parse_value(&fields[2], "neuron_dimensions.csv", line, "channel_id")?,
                kind: CsvCodec::parse_kind(&fields[3], "neuron_dimensions.csv", line)?,
                resolution: CsvCodec::parse_value(&fields[4], "neuron_dimensions.csv", line, "resolution")?,
                first: CsvCodec::parse_value(&fields[5], "neuron_dimensions.csv", line, "first_neuron_id")?,
            });
            Ok(())
        })?;
        dims.sort_by_key(|dim| dim.id);
        Ok(dims)
    }

    /// Read `neurons.csv` into densely indexed `(Vec<NeuronFacts>, Vec<Neuron>)`.
    fn read_neurons(folder: &Path) -> Result<(Vec<NeuronFacts>, Vec<Neuron>), String> {

        // Parse every neuron row and sort by ascending `NeuronId`.
        let mut rows = Vec::new();
        CsvCodec::read_rows(folder, "neurons.csv", |line, fields| {
            CsvCodec::expect_columns("neurons.csv", line, fields, 10)?;
            let id: NeuronId = CsvCodec::parse_value(&fields[0], "neurons.csv", line, "id")?;
            let alive = CsvCodec::parse_bool(&fields[5], "neurons.csv", line, "alive")?;
            let h: usize = CsvCodec::parse_value(&fields[6], "neurons.csv", line, "h")?;
            let facts = NeuronFacts {
                kind: CsvCodec::parse_kind(&fields[1], "neurons.csv", line)?,
                neuron_dimension: CsvCodec::parse_optional(&fields[2], "neurons.csv", line, "neuron_dimension_id")?,
                bucket: CsvCodec::parse_value(&fields[3], "neurons.csv", line, "bucket")?,
                channel: CsvCodec::parse_optional(&fields[4], "neurons.csv", line, "channel_id")?,
                alive,
            };
            let mut neuron = Neuron::new(id, h);
            neuron.alive = alive;
            neuron.next_phase_id = CsvCodec::parse_value(&fields[7], "neurons.csv", line, "next_phase_id")?;
            neuron.next_relation_id = CsvCodec::parse_value(&fields[8], "neurons.csv", line, "next_relation_id")?;
            neuron.next_observation_id =
                CsvCodec::parse_value(&fields[9], "neurons.csv", line, "next_observation_id")?;
            rows.push((id, facts, neuron));
            Ok(())
        })?;
        rows.sort_by_key(|(id, _, _)| *id);

        // Verify contiguous zero-based IDs and unzip into registry facts and neuron vectors.
        let mut facts = Vec::with_capacity(rows.len());
        let mut neurons = Vec::with_capacity(rows.len());
        for (expected_id, (id, fact, neuron)) in rows.into_iter().enumerate() {
            if id as usize != expected_id {
                return Err(format!("neurons.csv: expected neuron id {}, found {}", expected_id, id));
            }
            facts.push(fact);
            neurons.push(neuron);
        }
        Ok((facts, neurons))
    }

    /// Read `functions.csv` and attach empty `Function` shells onto their owning neurons.
    fn read_functions(neurons: &mut [Neuron], folder: &Path) -> Result<(), String> {

        // Attach each restored function header onto its owning neuron.
        CsvCodec::read_rows(folder, "functions.csv", |line, fields| {
            CsvCodec::expect_columns("functions.csv", line, fields, 4)?;
            let id: NeuronId = CsvCodec::parse_value(&fields[0], "functions.csv", line, "interneuron_id")?;
            let neuron = neurons
                .get_mut(id as usize)
                .ok_or_else(|| format!("functions.csv line {}: unknown neuron {}", line, id))?;
            let phases: Vec<PhaseId> = CsvCodec::parse_list(&fields[3], "functions.csv", line, "phase")?;
            neuron.function = Some(Function {
                relations: VecDeque::new(),
                phases: VecDeque::from(phases),
                is_cycle: CsvCodec::parse_bool(&fields[1], "functions.csv", line, "is_cycle")?,
                is_closed_shape: CsvCodec::parse_bool(&fields[2], "functions.csv", line, "is_closed_shape")?,
            });
            Ok(())
        })
    }

    /// Read `function_relations.csv` and append ordered `Relation`s onto each owning `Function`.
    fn read_function_relations(neurons: &mut [Neuron], folder: &Path) -> Result<(), String> {

        // Collect all relation rows, sort by `(interneuron_id, seq_idx)`, and push onto each `Function`.
        let mut rows: Vec<(NeuronId, usize, Relation)> = Vec::new();
        CsvCodec::read_rows(folder, "function_relations.csv", |line, fields| {
            CsvCodec::expect_columns("function_relations.csv", line, fields, 6)?;
            let id: NeuronId = CsvCodec::parse_value(&fields[0], "function_relations.csv", line, "interneuron_id")?;
            let seq_idx: usize = CsvCodec::parse_value(&fields[1], "function_relations.csv", line, "seq_idx")?;
            let relation = Relation {
                relation_id: CsvCodec::parse_value(&fields[2], "function_relations.csv", line, "relation_id")?,
                offset: CsvCodec::parse_offset(&fields[3], "function_relations.csv", line)?,
                end_a: CsvCodec::parse_neuron_stack(&fields[4], "function_relations.csv", line)?,
                end_b: CsvCodec::parse_neuron_stack(&fields[5], "function_relations.csv", line)?,
            };
            rows.push((id, seq_idx, relation));
            Ok(())
        })?;
        rows.sort_by_key(|(id, seq_idx, _)| (*id, *seq_idx));
        Self::attach_function_relations(neurons, rows)
    }

    /// Attach sorted `(interneuron_id, seq_idx, Relation)` rows onto their owning `Function`s.
    fn attach_function_relations(
        neurons: &mut [Neuron],
        rows: Vec<(NeuronId, usize, Relation)>,
    ) -> Result<(), String> {

        // Push each relation onto the matching interneuron's `Function.relations` deque.
        for (id, _, relation) in rows {
            let function = neurons
                .get_mut(id as usize)
                .and_then(|neuron| neuron.function.as_mut())
                .ok_or_else(|| format!("function_relations.csv: missing function for neuron {}", id))?;
            function.relations.push_back(relation);
        }
        Ok(())
    }

    /// Read `observations.csv` and populate each neuron's `history` ring in `observation_id` order.
    fn read_observations(neurons: &mut [Neuron], folder: &Path) -> Result<(), String> {

        // Parse every observation header row and sort by `(neuron_id, observation_id)`.
        let mut rows: Vec<(NeuronId, Observation)> = Vec::new();
        CsvCodec::read_rows(folder, "observations.csv", |line, fields| {
            CsvCodec::expect_columns("observations.csv", line, fields, 5)?;
            let neuron_id: NeuronId = CsvCodec::parse_value(&fields[0], "observations.csv", line, "neuron_id")?;
            let observation = Observation {
                id: CsvCodec::parse_value(&fields[1], "observations.csv", line, "observation_id")?,
                activation_id: CsvCodec::parse_value(&fields[2], "observations.csv", line, "activation_id")?,
                phase: CsvCodec::parse_value(&fields[3], "observations.csv", line, "phase_id")?,
                covered_by: CsvCodec::parse_optional(&fields[4], "observations.csv", line, "covered_by")?,
                edges: Vec::new(),
                absorbed: Vec::new(),
                inner: Vec::new(),
                rewards: Vec::new(),
            };
            rows.push((neuron_id, observation));
            Ok(())
        })?;
        rows.sort_by_key(|(neuron_id, observation)| (*neuron_id, observation.id));
        Self::attach_observations(neurons, rows)
    }

    /// Append sorted `(neuron_id, Observation)` rows onto their owning neurons' histories.
    fn attach_observations(neurons: &mut [Neuron], rows: Vec<(NeuronId, Observation)>) -> Result<(), String> {

        // Push each observation in ascending `ObservationId` order.
        for (neuron_id, observation) in rows {
            let neuron = neurons
                .get_mut(neuron_id as usize)
                .ok_or_else(|| format!("observations.csv: unknown neuron {}", neuron_id))?;
            neuron.history.push_back(observation);
        }
        Ok(())
    }

    /// Read `observation_edges.csv` and attach outside and absorbed edge snapshots onto observations.
    fn read_observation_edges(neurons: &mut [Neuron], folder: &Path) -> Result<(), String> {

        // Parse every edge row and sort by `(neuron_id, observation_id, is_absorbed, seq_idx)`.
        let mut rows: Vec<(NeuronId, ObservationId, bool, usize, EdgeSnapshot)> = Vec::new();
        CsvCodec::read_rows(folder, "observation_edges.csv", |line, fields| {
            CsvCodec::expect_columns("observation_edges.csv", line, fields, 8)?;
            let neuron_id: NeuronId = CsvCodec::parse_value(&fields[0], "observation_edges.csv", line, "neuron_id")?;
            let observation_id: ObservationId =
                CsvCodec::parse_value(&fields[1], "observation_edges.csv", line, "observation_id")?;
            let is_absorbed = CsvCodec::parse_bool(&fields[2], "observation_edges.csv", line, "is_absorbed")?;
            let seq_idx: usize = CsvCodec::parse_value(&fields[3], "observation_edges.csv", line, "seq_idx")?;
            let snapshot = EdgeSnapshot {
                edge_id: CsvCodec::parse_value(&fields[4], "observation_edges.csv", line, "edge_id")?,
                offset: CsvCodec::parse_offset(&fields[5], "observation_edges.csv", line)?,
                end_a: CsvCodec::parse_neuron_stack(&fields[6], "observation_edges.csv", line)?,
                end_b: CsvCodec::parse_neuron_stack(&fields[7], "observation_edges.csv", line)?,
            };
            rows.push((neuron_id, observation_id, is_absorbed, seq_idx, snapshot));
            Ok(())
        })?;
        rows.sort_by_key(|(neuron_id, observation_id, is_absorbed, seq_idx, _)| {
            (*neuron_id, *observation_id, *is_absorbed, *seq_idx)
        });
        Self::attach_observation_edges(neurons, rows)
    }

    /// Attach sorted edge snapshot rows onto each observation's `edges` or `absorbed` list.
    fn attach_observation_edges(
        neurons: &mut [Neuron],
        rows: Vec<(NeuronId, ObservationId, bool, usize, EdgeSnapshot)>,
    ) -> Result<(), String> {

        // Route each snapshot to `observation.absorbed` or `observation.edges`.
        for (neuron_id, observation_id, is_absorbed, _, snapshot) in rows {
            let observation =
                Self::find_observation_mut(neurons, neuron_id, observation_id, "observation_edges.csv")?;
            if is_absorbed {
                observation.absorbed.push(snapshot);
            }
            else {
                observation.edges.push(snapshot);
            }
        }
        Ok(())
    }

    /// Read `observation_inner.csv` and attach inner `(RelationId, f32)` scores onto observations.
    fn read_observation_inner(neurons: &mut [Neuron], folder: &Path) -> Result<(), String> {

        // Parse every inner score row and sort by `(neuron_id, observation_id, seq_idx)`.
        let mut rows: Vec<(NeuronId, ObservationId, usize, RelationId, f32)> = Vec::new();
        CsvCodec::read_rows(folder, "observation_inner.csv", |line, fields| {
            CsvCodec::expect_columns("observation_inner.csv", line, fields, 5)?;
            let neuron_id: NeuronId = CsvCodec::parse_value(&fields[0], "observation_inner.csv", line, "neuron_id")?;
            let observation_id: ObservationId =
                CsvCodec::parse_value(&fields[1], "observation_inner.csv", line, "observation_id")?;
            let seq_idx: usize = CsvCodec::parse_value(&fields[2], "observation_inner.csv", line, "seq_idx")?;
            let relation_id: RelationId =
                CsvCodec::parse_value(&fields[3], "observation_inner.csv", line, "relation_id")?;
            let score: f32 = CsvCodec::parse_value(&fields[4], "observation_inner.csv", line, "score")?;
            rows.push((neuron_id, observation_id, seq_idx, relation_id, score));
            Ok(())
        })?;
        rows.sort_by_key(|(neuron_id, observation_id, seq_idx, _, _)| (*neuron_id, *observation_id, *seq_idx));
        Self::attach_observation_inner(neurons, rows)
    }

    /// Attach sorted inner relation score rows onto their owning observations.
    fn attach_observation_inner(
        neurons: &mut [Neuron],
        rows: Vec<(NeuronId, ObservationId, usize, RelationId, f32)>,
    ) -> Result<(), String> {

        // Append each `(relation_id, score)` entry in recorded sequence order.
        for (neuron_id, observation_id, _, relation_id, score) in rows {
            let observation =
                Self::find_observation_mut(neurons, neuron_id, observation_id, "observation_inner.csv")?;
            observation.inner.push((relation_id, score));
        }
        Ok(())
    }

    /// Read `observation_rewards.csv` and attach `RewardOutcome` entries onto observations.
    fn read_observation_rewards(neurons: &mut [Neuron], folder: &Path) -> Result<(), String> {

        // Parse every reward outcome row and sort by `(neuron_id, observation_id, seq_idx)`.
        let mut rows: Vec<(NeuronId, ObservationId, usize, RewardOutcome)> = Vec::new();
        CsvCodec::read_rows(folder, "observation_rewards.csv", |line, fields| {
            CsvCodec::expect_columns("observation_rewards.csv", line, fields, 10)?;
            let neuron_id: NeuronId =
                CsvCodec::parse_value(&fields[0], "observation_rewards.csv", line, "neuron_id")?;
            let observation_id: ObservationId =
                CsvCodec::parse_value(&fields[1], "observation_rewards.csv", line, "observation_id")?;
            let seq_idx: usize = CsvCodec::parse_value(&fields[2], "observation_rewards.csv", line, "seq_idx")?;
            let target = Self::parse_outcome_target(&fields[4], &fields[5], &fields[6], line)?;
            let outcome = RewardOutcome {
                holder_phase: CsvCodec::parse_value(&fields[3], "observation_rewards.csv", line, "holder_phase")?,
                target,
                offset: CsvCodec::parse_offset(&fields[7], "observation_rewards.csv", line)?,
                frame: CsvCodec::parse_value(&fields[8], "observation_rewards.csv", line, "frame")?,
                reward: CsvCodec::parse_value(&fields[9], "observation_rewards.csv", line, "reward")?,
            };
            rows.push((neuron_id, observation_id, seq_idx, outcome));
            Ok(())
        })?;
        rows.sort_by_key(|(neuron_id, observation_id, seq_idx, _)| (*neuron_id, *observation_id, *seq_idx));
        Self::attach_observation_rewards(neurons, rows)
    }

    /// Decode `(target_kind, target_id, target_phase)` cells into an `OutcomeTarget`.
    fn parse_outcome_target(
        kind_text: &str,
        id_text: &str,
        phase_text: &str,
        line: usize,
    ) -> Result<OutcomeTarget, String> {

        // Map `0` to `OutcomeTarget::Neuron` and `1` to `OutcomeTarget::Silent`.
        let target_id: u32 = CsvCodec::parse_value(id_text, "observation_rewards.csv", line, "target_id")?;
        match kind_text {
            "0" => {
                let phase_id = CsvCodec::parse_value(phase_text, "observation_rewards.csv", line, "target_phase")?;
                Ok(OutcomeTarget::Neuron(target_id, phase_id))
            }
            "1" => Ok(OutcomeTarget::Silent(target_id)),
            _ => Err(format!("observation_rewards.csv line {}: invalid target_kind '{}'", line, kind_text)),
        }
    }

    /// Attach sorted `RewardOutcome` rows onto their owning observations.
    fn attach_observation_rewards(
        neurons: &mut [Neuron],
        rows: Vec<(NeuronId, ObservationId, usize, RewardOutcome)>,
    ) -> Result<(), String> {

        // Append each reward outcome in recorded sequence order.
        for (neuron_id, observation_id, _, outcome) in rows {
            let observation =
                Self::find_observation_mut(neurons, neuron_id, observation_id, "observation_rewards.csv")?;
            observation.rewards.push(outcome);
        }
        Ok(())
    }

    /// Locate a loaded `Observation` by `(neuron_id, observation_id)` in O(1) direct index or binary search.
    fn find_observation_mut<'a>(
        neurons: &'a mut [Neuron],
        neuron_id: NeuronId,
        observation_id: ObservationId,
        file_name: &str,
    ) -> Result<&'a mut Observation, String> {

        // Look up the neuron first, then index directly or binary-search its sorted `history` deque.
        let neuron = neurons
            .get_mut(neuron_id as usize)
            .ok_or_else(|| format!("{}: unknown neuron {}", file_name, neuron_id))?;
        let index = Self::locate_observation_index(&neuron.history, observation_id)
            .ok_or_else(|| format!("{}: unknown observation ({}, {})", file_name, neuron_id, observation_id))?;
        Ok(&mut neuron.history[index])
    }

    /// Find the index of `observation_id` in a sorted `VecDeque<Observation>`.
    fn locate_observation_index(history: &VecDeque<Observation>, observation_id: ObservationId) -> Option<usize> {

        // Fast O(1) direct offset when observation IDs are contiguous, with binary-search fallback.
        let first_id = history.front()?.id;
        let direct = observation_id
            .checked_sub(first_id)
            .map(|offset| offset as usize)
            .filter(|&index| history.get(index).map_or(false, |observation| observation.id == observation_id));
        if direct.is_some() {
            return direct;
        }
        history.binary_search_by_key(&observation_id, |observation| observation.id).ok()
    }

    /// Read `ledger.csv` sorted by `seq_idx`.
    fn read_ledger(folder: &Path) -> Result<Vec<NeuronId>, String> {

        // Parse `(seq_idx, neuron_id)` rows and sort by queue order.
        let mut rows: Vec<(usize, NeuronId)> = Vec::new();
        CsvCodec::read_rows(folder, "ledger.csv", |line, fields| {
            CsvCodec::expect_columns("ledger.csv", line, fields, 2)?;
            let seq_idx: usize = CsvCodec::parse_value(&fields[0], "ledger.csv", line, "seq_idx")?;
            let neuron_id: NeuronId = CsvCodec::parse_value(&fields[1], "ledger.csv", line, "neuron_id")?;
            rows.push((seq_idx, neuron_id));
            Ok(())
        })?;
        rows.sort_by_key(|(seq_idx, _)| *seq_idx);
        Ok(rows.into_iter().map(|(_, neuron_id)| neuron_id).collect())
    }

    /// Rebuild derived `function_index` and `used_by` entries for every living interneuron in ascending ID order.
    fn rebuild_interneuron_indexes(brain: &mut Brain) {

        // Re-register every living interneuron's function endpoints and referenced neurons on `Thalamus`.
        let living = brain.thalamus.living_interneurons();
        for interneuron_id in living {
            brain.thalamus.register_interneuron_indexes(interneuron_id);
        }
    }
}
