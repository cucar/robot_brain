use std::collections::VecDeque;
use std::path::Path;

use super::codec::CsvCodec;
use crate::board::{Activation, Board, Edge, Frame};
use crate::brain::Brain;
use crate::core::{ActivationDimensions, Position};
use crate::types::*;

/// Headerless CSV writer and reader for ephemeral `Board` context snapshots (5 files under `contexts/<label>/`).
pub(super) struct ContextCsv;

impl ContextCsv {
    /// Save the active `Board` context and `pending_weak` queue as headerless CSV files in `folder`.
    pub(super) fn save(brain: &Brain, folder: &Path) -> Result<(), String> {

        // Emit context metadata, frames, activations, edges, and pending weak predictions.
        Self::write_context_meta(&brain.board, folder)?;
        Self::write_frames(&brain.board, folder)?;
        Self::write_activations(&brain.board, folder)?;
        Self::write_edges(&brain.board, folder)?;
        Self::write_pending_weak(&brain.pending_weak, folder)
    }

    /// Write `context.csv` key-value scalar metadata (`next_activation_id`, `next_edge_id`, `origin`).
    fn write_context_meta(board: &Board, folder: &Path) -> Result<(), String> {

        // Emit the three board header fields in fixed key order.
        let mut writer = CsvCodec::create_writer(folder, "context.csv")?;
        let rows = [
            ("next_activation_id", board.next_activation_id.to_string()),
            ("next_edge_id", board.next_edge_id.to_string()),
            ("origin", CsvCodec::format_position(&board.origin)),
        ];
        for (key, value) in rows {
            CsvCodec::write_row(&mut writer, &[key.to_string(), value], "context.csv")?;
        }
        Ok(())
    }

    /// Write `frames.csv` (`no, events, actions, inferred_events, inferred_actions, calls, rewards`).
    fn write_frames(board: &Board, folder: &Path) -> Result<(), String> {

        // Emit one row per retained board frame in chronological `board.frames` order.
        let mut writer = CsvCodec::create_writer(folder, "frames.csv")?;
        for frame in &board.frames {
            let cells = [
                frame.no.to_string(),
                CsvCodec::format_list(&frame.events),
                CsvCodec::format_list(&frame.actions),
                CsvCodec::format_list(&frame.inferred_events),
                CsvCodec::format_list(&frame.inferred_actions),
                CsvCodec::format_list(&frame.calls),
                CsvCodec::format_rewards(&frame.rewards),
            ];
            CsvCodec::write_row(&mut writer, &cells, "frames.csv")?;
        }
        Ok(())
    }

    /// Write `activations.csv` sorted by `ActivationId`.
    fn write_activations(board: &Board, folder: &Path) -> Result<(), String> {

        // Sort live activations by ID for deterministic output and emit one row per activation.
        let mut sorted: Vec<&Activation> = board.activations.values().collect();
        sorted.sort_by_key(|activation| activation.id);
        let mut writer = CsvCodec::create_writer(folder, "activations.csv")?;
        for activation in sorted {
            let covered_by = activation
                .covered_by
                .as_ref()
                .map_or_else(String::new, CsvCodec::format_activation_state);
            let cells = [
                activation.id.to_string(),
                activation.neuron_id.to_string(),
                CsvCodec::format_kind(activation.kind),
                CsvCodec::format_optional(activation.channel),
                CsvCodec::format_list(activation.activation_dimensions.space()),
                CsvCodec::format_position(&activation.pos),
                CsvCodec::format_position(&activation.lo),
                CsvCodec::format_position(&activation.hi),
                activation.opened_at.to_string(),
                CsvCodec::format_bool(activation.strong),
                activation.height.to_string(),
                activation.phase_id.to_string(),
                activation.lap.to_string(),
                activation.step.to_string(),
                activation.stretch_count.to_string(),
                CsvCodec::format_list(&activation.covers),
                CsvCodec::format_past_tips(&activation.past_tips),
                covered_by,
                CsvCodec::format_optional(activation.covered_at),
                CsvCodec::format_optional(activation.covered_frame),
                CsvCodec::format_optional(activation.observation_id),
            ];
            CsvCodec::write_row(&mut writer, &cells, "activations.csv")?;
        }
        Ok(())
    }

    /// Write `edges.csv` sorted by `EdgeId`.
    fn write_edges(board: &Board, folder: &Path) -> Result<(), String> {

        // Sort active edges by ID for deterministic output and emit one row per edge.
        let mut sorted: Vec<&Edge> = board.edges.values().collect();
        sorted.sort_by_key(|edge| edge.id);
        let mut writer = CsvCodec::create_writer(folder, "edges.csv")?;
        for edge in sorted {
            let cells = [
                edge.id.to_string(),
                edge.a_base_activation_id.to_string(),
                edge.b_base_activation_id.to_string(),
                CsvCodec::format_offset(&edge.offset),
                CsvCodec::format_activation_stack(&edge.a_stack),
                CsvCodec::format_activation_stack(&edge.b_stack),
            ];
            CsvCodec::write_row(&mut writer, &cells, "edges.csv")?;
        }
        Ok(())
    }

    /// Write `pending_weak.csv` (`seq_idx, neuron_id, pos`).
    fn write_pending_weak(pending_weak: &[(NeuronId, Position)], folder: &Path) -> Result<(), String> {

        // Emit each pending weak prediction in queue order.
        let mut writer = CsvCodec::create_writer(folder, "pending_weak.csv")?;
        for (seq_idx, (neuron_id, pos)) in pending_weak.iter().enumerate() {
            let cells = [seq_idx.to_string(), neuron_id.to_string(), CsvCodec::format_position(pos)];
            CsvCodec::write_row(&mut writer, &cells, "pending_weak.csv")?;
        }
        Ok(())
    }

    /// Load a board context from CSV files in `folder` into `brain` and rebuild board indexes and edge matches.
    pub(super) fn load(brain: &mut Brain, folder: &Path) -> Result<(), String> {

        // Parse board metadata, frames, activations, edges, and pending weak predictions from disk.
        let (next_activation_id, next_edge_id, origin) = Self::read_context_meta(folder)?;
        let frames = Self::read_frames(folder)?;
        let activations = Self::read_activations(folder)?;
        let edges = Self::read_edges(folder)?;
        let pending_weak = Self::read_pending_weak(folder)?;

        // Reconstruct `Board`, restore activations and edges, and rebuild spatial position indexes.
        let mut board = Board::new(brain.board.size.clone(), brain.policy.clone());
        board.origin = Position::make(board.size.len(), |dim| Some(origin[dim]));
        board.next_activation_id = next_activation_id;
        board.next_edge_id = next_edge_id;
        board.frames = VecDeque::from(frames);
        Self::restore_board_activations(&mut board, activations);
        Self::restore_board_edges(&mut board, edges);
        board.rebuild_frame_positions();

        // Install the restored board, restore Call functions, and recompute edge relation matches.
        brain.board = board;
        Self::restore_call_functions(brain);
        let all_edge_ids: Vec<EdgeId> = brain.board.edges.keys().copied().collect();
        brain.refresh_edge_matches(&all_edge_ids);
        brain.pending_weak = pending_weak;
        Ok(())
    }

    /// Read `context.csv` key-value fields (`next_activation_id`, `next_edge_id`, `origin`).
    fn read_context_meta(folder: &Path) -> Result<(ActivationId, EdgeId, Position), String> {

        // Parse each `(key, value)` row into its board header value.
        let mut next_activation_id: ActivationId = 1;
        let mut next_edge_id: EdgeId = 1;
        let mut origin = Position::zero();
        CsvCodec::read_rows(folder, "context.csv", |line, fields| {
            CsvCodec::expect_columns("context.csv", line, fields, 2)?;
            match fields[0].as_str() {
                "next_activation_id" => {
                    next_activation_id = CsvCodec::parse_value(&fields[1], "context.csv", line, "next_activation_id")?;
                }
                "next_edge_id" => {
                    next_edge_id = CsvCodec::parse_value(&fields[1], "context.csv", line, "next_edge_id")?;
                }
                "origin" => {
                    origin = CsvCodec::parse_position(&fields[1], "context.csv", line)?;
                }
                _ => {}
            }
            Ok(())
        })?;
        Ok((next_activation_id, next_edge_id, origin))
    }

    /// Read `frames.csv` sorted by frame number.
    fn read_frames(folder: &Path) -> Result<Vec<Frame>, String> {

        // Parse every frame row and sort chronologically by `no`.
        let mut frames = Vec::new();
        CsvCodec::read_rows(folder, "frames.csv", |line, fields| {
            CsvCodec::expect_columns("frames.csv", line, fields, 7)?;
            frames.push(Frame {
                no: CsvCodec::parse_value(&fields[0], "frames.csv", line, "no")?,
                events: CsvCodec::parse_list(&fields[1], "frames.csv", line, "event")?,
                actions: CsvCodec::parse_list(&fields[2], "frames.csv", line, "action")?,
                inferred_events: CsvCodec::parse_list(&fields[3], "frames.csv", line, "inferred_event")?,
                inferred_actions: CsvCodec::parse_list(&fields[4], "frames.csv", line, "inferred_action")?,
                calls: CsvCodec::parse_list(&fields[5], "frames.csv", line, "call")?,
                rewards: CsvCodec::parse_rewards(&fields[6], "frames.csv", line)?,
            });
            Ok(())
        })?;
        frames.sort_by_key(|frame| frame.no);
        Ok(frames)
    }

    /// Read `activations.csv` into a vector of restored `Activation`s.
    fn read_activations(folder: &Path) -> Result<Vec<Activation>, String> {

        // Parse every activation row with full geometry, phase/lap, cover, and tip metadata.
        let mut activations = Vec::new();
        CsvCodec::read_rows(folder, "activations.csv", |line, fields| {
            CsvCodec::expect_columns("activations.csv", line, fields, 21)?;
            let axes: Vec<usize> = CsvCodec::parse_list(&fields[4], "activations.csv", line, "axis")?;
            let covered_by = if fields[17].is_empty() {
                None
            }
            else {
                Some(CsvCodec::parse_activation_state(&fields[17], "activations.csv", line)?)
            };
            activations.push(Activation {
                id: CsvCodec::parse_value(&fields[0], "activations.csv", line, "id")?,
                neuron_id: CsvCodec::parse_value(&fields[1], "activations.csv", line, "neuron_id")?,
                kind: CsvCodec::parse_kind(&fields[2], "activations.csv", line)?,
                function: None,
                channel: CsvCodec::parse_optional(&fields[3], "activations.csv", line, "channel")?,
                activation_dimensions: ActivationDimensions::from_indices(&axes),
                pos: CsvCodec::parse_position(&fields[5], "activations.csv", line)?,
                lo: CsvCodec::parse_position(&fields[6], "activations.csv", line)?,
                hi: CsvCodec::parse_position(&fields[7], "activations.csv", line)?,
                opened_at: CsvCodec::parse_value(&fields[8], "activations.csv", line, "opened_at")?,
                strong: CsvCodec::parse_bool(&fields[9], "activations.csv", line, "strong")?,
                height: CsvCodec::parse_value(&fields[10], "activations.csv", line, "height")?,
                phase_id: CsvCodec::parse_value(&fields[11], "activations.csv", line, "phase_id")?,
                lap: CsvCodec::parse_value(&fields[12], "activations.csv", line, "lap")?,
                step: CsvCodec::parse_value(&fields[13], "activations.csv", line, "step")?,
                stretch_count: CsvCodec::parse_value(&fields[14], "activations.csv", line, "stretch_count")?,
                covers: CsvCodec::parse_list(&fields[15], "activations.csv", line, "cover")?,
                past_tips: CsvCodec::parse_past_tips(&fields[16], "activations.csv", line)?,
                covered_by,
                covered_at: CsvCodec::parse_optional(&fields[18], "activations.csv", line, "covered_at")?,
                covered_frame: CsvCodec::parse_optional(&fields[19], "activations.csv", line, "covered_frame")?,
                observation_id: CsvCodec::parse_optional(&fields[20], "activations.csv", line, "observation_id")?,
            });
            Ok(())
        })?;
        Ok(activations)
    }

    /// Read `edges.csv` into a vector of restored `Edge`s (with empty `relation_matches` rebuilt later).
    fn read_edges(folder: &Path) -> Result<Vec<Edge>, String> {

        // Parse each active edge row and its bottom-to-top endpoint stacks.
        let mut edges = Vec::new();
        CsvCodec::read_rows(folder, "edges.csv", |line, fields| {
            CsvCodec::expect_columns("edges.csv", line, fields, 6)?;
            edges.push(Edge {
                id: CsvCodec::parse_value(&fields[0], "edges.csv", line, "id")?,
                a_base_activation_id: CsvCodec::parse_value(&fields[1], "edges.csv", line, "a_base_activation_id")?,
                b_base_activation_id: CsvCodec::parse_value(&fields[2], "edges.csv", line, "b_base_activation_id")?,
                offset: CsvCodec::parse_offset(&fields[3], "edges.csv", line)?,
                a_stack: CsvCodec::parse_activation_stack(&fields[4], "edges.csv", line)?,
                b_stack: CsvCodec::parse_activation_stack(&fields[5], "edges.csv", line)?,
                relation_matches: Vec::new(),
            });
            Ok(())
        })?;
        Ok(edges)
    }

    /// Read `pending_weak.csv` sorted by `seq_idx`.
    fn read_pending_weak(folder: &Path) -> Result<Vec<(NeuronId, Position)>, String> {

        // Parse `(seq_idx, neuron_id, pos)` rows and sort in queue order.
        let mut rows: Vec<(usize, NeuronId, Position)> = Vec::new();
        CsvCodec::read_rows(folder, "pending_weak.csv", |line, fields| {
            CsvCodec::expect_columns("pending_weak.csv", line, fields, 3)?;
            let seq_idx: usize = CsvCodec::parse_value(&fields[0], "pending_weak.csv", line, "seq_idx")?;
            let neuron_id: NeuronId = CsvCodec::parse_value(&fields[1], "pending_weak.csv", line, "neuron_id")?;
            let pos = CsvCodec::parse_position(&fields[2], "pending_weak.csv", line)?;
            rows.push((seq_idx, neuron_id, pos));
            Ok(())
        })?;
        rows.sort_by_key(|(seq_idx, _, _)| *seq_idx);
        Ok(rows.into_iter().map(|(_, neuron_id, pos)| (neuron_id, pos)).collect())
    }

    /// Insert restored activations into `board.activations`.
    fn restore_board_activations(board: &mut Board, activations: Vec<Activation>) {

        // Populate the board's activation map keyed by `ActivationId`.
        for activation in activations {
            board.activations.insert(activation.id, activation);
        }
    }

    /// Insert restored active edges into `board.edges` and rebuild `board.activation_edges`.
    fn restore_board_edges(board: &mut Board, edges: Vec<Edge>) {

        // Insert each edge and register its ID under every activation in both endpoint stacks.
        for edge in edges {
            let edge_id = edge.id;
            board.index_edge_stacks(&edge);
            board.edges.insert(edge_id, edge);
        }
    }

    /// Fetch `Arc<Function>` handles from `Thalamus` and attach them onto every restored Call on `board`.
    fn restore_call_functions(brain: &mut Brain) {
        let call_neuron_ids = brain.board.get_calls_neuron_ids();
        let functions = brain.thalamus.get_functions(&call_neuron_ids);
        brain.board.restore_call_functions(functions);
    }
}
