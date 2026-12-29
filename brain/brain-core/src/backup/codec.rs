use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::str::FromStr;

use crate::board::{ActivationStack, ActivationState};
use crate::core::{NeuronStack, Offset, Position};
use crate::types::*;

/// Headerless CSV encoding, decoding, and buffered file I/O helpers shared by backup and context persistence.
pub(super) struct CsvCodec;

impl CsvCodec {
    /// Open a buffered UTF-8 writer for CSV file `name` inside `folder`.
    pub(super) fn create_writer(folder: &Path, name: &str) -> Result<BufWriter<File>, String> {

        // Create the target CSV file inside `folder` with a descriptive I/O error on failure.
        let path = folder.join(name);
        let file = File::create(&path).map_err(|err| format!("Failed to create {}: {}", path.display(), err))?;
        Ok(BufWriter::new(file))
    }

    /// Write one headerless CSV row of pre-formatted cells terminated by `\n`.
    pub(super) fn write_row(writer: &mut BufWriter<File>, cells: &[String], name: &str) -> Result<(), String> {

        // Escape each cell as needed and write one comma-separated line terminated by `\n`.
        let escaped: Vec<String> = cells.iter().map(|cell| Self::escape_field(cell)).collect();
        writeln!(writer, "{}", escaped.join(","))
            .map_err(|err| format!("Failed to write {}: {}", name, err))
    }

    /// Escape one CSV field according to RFC-4180 / MySQL `OPTIONALLY ENCLOSED BY '"'`.
    pub(super) fn escape_field(value: &str) -> String {

        // Quote only values containing delimiter, quote, or newline characters.
        if !value.contains(',') && !value.contains('"') && !value.contains('\n') && !value.contains('\r') {
            return value.to_string();
        }
        format!("\"{}\"", value.replace('"', "\"\""))
    }

    /// Read all non-empty rows of CSV file `name` in `folder` and invoke `on_row` per parsed row.
    pub(super) fn read_rows<F>(folder: &Path, name: &str, mut on_row: F) -> Result<(), String>
    where
        F: FnMut(usize, &[String]) -> Result<(), String>,
    {

        // Open the CSV file and stream parsed lines one by one into `on_row`.
        let path = folder.join(name);
        let file = File::open(&path).map_err(|err| format!("Failed to read {}: {}", path.display(), err))?;
        let reader = BufReader::new(file);
        for (index, line_result) in reader.lines().enumerate() {
            let line = line_result.map_err(|err| format!("Failed to read {} line {}: {}", name, index + 1, err))?;
            if line.is_empty() {
                continue;
            }
            let fields = Self::parse_csv_line(&line);
            on_row(index + 1, &fields)?;
        }
        Ok(())
    }

    /// Parse one CSV line supporting optional double quotes and doubled embedded quotes.
    pub(super) fn parse_csv_line(line: &str) -> Vec<String> {

        // Step character-by-character through the CSV line to split fields cleanly.
        let mut fields = Vec::new();
        let mut current = String::new();
        let mut in_quotes = false;
        let mut pending_quote = false;
        for ch in line.chars() {
            Self::step_csv_char(ch, &mut in_quotes, &mut pending_quote, &mut current, &mut fields);
        }
        fields.push(current);
        fields
    }

    /// Advance the CSV parser state by one character `ch`.
    fn step_csv_char(
        ch: char,
        in_quotes: &mut bool,
        pending_quote: &mut bool,
        current: &mut String,
        fields: &mut Vec<String>,
    ) {

        // Handle quoted-field boundaries, escaped quotes, delimiters, and plain characters.
        match (*pending_quote, *in_quotes, ch) {
            (true, _, '"') => {
                *pending_quote = false;
                current.push('"');
            }
            (true, _, ',') => {
                *pending_quote = false;
                *in_quotes = false;
                fields.push(std::mem::take(current));
            }
            (true, _, other) => {
                *pending_quote = false;
                *in_quotes = false;
                current.push(other);
            }
            (false, true, '"') => {
                *pending_quote = true;
            }
            (false, true, other) => {
                current.push(other);
            }
            (false, false, '"') if current.is_empty() => {
                *in_quotes = true;
            }
            (false, false, ',') => {
                fields.push(std::mem::take(current));
            }
            (false, false, other) => {
                current.push(other);
            }
        }
    }

    /// Verify that a parsed CSV row has at least `expected` columns.
    pub(super) fn expect_columns(name: &str, line: usize, fields: &[String], expected: usize) -> Result<(), String> {
        if fields.len() < expected {
            return Err(format!("{} line {}: expected {} columns, got {}", name, line, expected, fields.len()));
        }
        Ok(())
    }

    /// Parse a required value of type `T` from a CSV cell with file and line context.
    pub(super) fn parse_value<T: FromStr>(text: &str, name: &str, line: usize, label: &str) -> Result<T, String> {
        text.parse::<T>()
            .map_err(|_| format!("{} line {}: invalid {} '{}'", name, line, label, text))
    }

    /// Format an optional value as empty string for `None` or its decimal string for `Some`.
    pub(super) fn format_optional<T: ToString>(value: Option<T>) -> String {
        value.map_or_else(String::new, |inner| inner.to_string())
    }

    /// Parse an optional value where an empty cell or `\N` means `None`.
    pub(super) fn parse_optional<T: FromStr>(
        text: &str,
        name: &str,
        line: usize,
        label: &str,
    ) -> Result<Option<T>, String> {
        if text.is_empty() || text == "\\N" {
            return Ok(None);
        }
        Self::parse_value(text, name, line, label).map(Some)
    }

    /// Format a boolean as `"1"` or `"0"`.
    pub(super) fn format_bool(value: bool) -> String {
        if value { "1".to_string() } else { "0".to_string() }
    }

    /// Parse `"1"` / `"true"` or `"0"` / `"false"` into a boolean.
    pub(super) fn parse_bool(text: &str, name: &str, line: usize, label: &str) -> Result<bool, String> {
        match text {
            "1" | "true" => Ok(true),
            "0" | "false" => Ok(false),
            _ => Err(format!("{} line {}: invalid {} '{}'", name, line, label, text)),
        }
    }

    /// Format a `NeuronKind` as its numeric discriminant (`0`, `1`, `2`).
    pub(super) fn format_kind(kind: NeuronKind) -> String {
        (kind as u8).to_string()
    }

    /// Parse a numeric discriminant (`0`, `1`, `2`) into a `NeuronKind`.
    pub(super) fn parse_kind(text: &str, name: &str, line: usize) -> Result<NeuronKind, String> {

        // Map numeric kind codes to the corresponding `NeuronKind` variant.
        match text {
            "0" => Ok(NeuronKind::Event),
            "1" => Ok(NeuronKind::Action),
            "2" => Ok(NeuronKind::Inter),
            _ => Err(format!("{} line {}: invalid neuron kind '{}'", name, line, text)),
        }
    }

    /// Format a `3x3` policy grid as 9 row-major `'0'`/`'1'` characters.
    pub(super) fn format_policy_grid(grid: &[[bool; 3]; 3]) -> String {

        // Flatten row-major `[row][col]` entries into a 9-character bit string.
        let mut out = String::with_capacity(9);
        for index in 0..9 {
            let value = grid[index / 3][index % 3];
            out.push(if value { '1' } else { '0' });
        }
        out
    }

    /// Parse a 9-character row-major `'0'`/`'1'` bit string into a `3x3` policy grid.
    pub(super) fn parse_policy_grid(text: &str, name: &str, line: usize) -> Result<[[bool; 3]; 3], String> {

        // Validate length and populate each `[row][col]` entry in row-major order.
        if text.len() != 9 {
            return Err(format!("{} line {}: policy grid must be 9 bits, got '{}'", name, line, text));
        }
        let mut grid = [[false; 3]; 3];
        for (index, ch) in text.chars().enumerate() {
            grid[index / 3][index % 3] = match ch {
                '1' => true,
                '0' => false,
                _ => return Err(format!("{} line {}: invalid policy bit '{}'", name, line, ch)),
            };
        }
        Ok(grid)
    }

    /// Format an `ActionPolicy` as `"leastBad"` or `"nothing"`.
    pub(super) fn format_action_policy(policy: ActionPolicy) -> String {
        match policy {
            ActionPolicy::LeastBad => "leastBad".to_string(),
            ActionPolicy::Nothing => "nothing".to_string(),
        }
    }

    /// Parse `"leastBad"` or `"nothing"` into an `ActionPolicy`.
    pub(super) fn parse_action_policy(text: &str, name: &str, line: usize) -> Result<ActionPolicy, String> {
        match text {
            "leastBad" => Ok(ActionPolicy::LeastBad),
            "nothing" => Ok(ActionPolicy::Nothing),
            _ => Err(format!("{} line {}: invalid action policy '{}'", name, line, text)),
        }
    }

    /// Encode a sparse `Offset` as colon-separated `Option<i32>` (`-` for `None`), preserving `present_mask`.
    pub(super) fn format_offset(offset: &Offset) -> String {

        // Serialize every slot through `offset.len()` so absent dimensions round-trip identically.
        let parts: Vec<String> = (0..offset.len())
            .map(|dim| offset.get(dim).map_or_else(|| "-".to_string(), |val| val.to_string()))
            .collect();
        parts.join(":")
    }

    /// Decode a colon-separated `Option<i32>` string into an `Offset`.
    pub(super) fn parse_offset(text: &str, name: &str, line: usize) -> Result<Offset, String> {

        // Parse each dimension coordinate (`-` -> `None`, integer -> `Some(v)`).
        let coords = Self::parse_sparse_coords(text, name, line, "offset")?;
        Ok(Offset::make(coords.len(), |dim| coords[dim]))
    }

    /// Encode a sparse `Position` as colon-separated `Option<i32>` (`-` for `None`).
    pub(super) fn format_position(pos: &Position) -> String {

        // Serialize every slot through `pos.len()` so absent dimensions round-trip identically.
        let parts: Vec<String> = (0..pos.len())
            .map(|dim| pos.get(dim).map_or_else(|| "-".to_string(), |val| val.to_string()))
            .collect();
        parts.join(":")
    }

    /// Decode a colon-separated `Option<i32>` string into a `Position`.
    pub(super) fn parse_position(text: &str, name: &str, line: usize) -> Result<Position, String> {

        // Parse each dimension coordinate (`-` -> `None`, integer -> `Some(v)`).
        let coords = Self::parse_sparse_coords(text, name, line, "position")?;
        Ok(Position::make(coords.len(), |dim| coords[dim]))
    }

    /// Parse a colon-separated list of `Option<i32>` coordinates (`-` -> `None`).
    fn parse_sparse_coords(text: &str, name: &str, line: usize, label: &str) -> Result<Vec<Option<i32>>, String> {

        // Split on `:` and decode each slot as either `-` (`None`) or a signed 32-bit integer.
        if text.is_empty() {
            return Err(format!("{} line {}: empty {}", name, line, label));
        }
        let mut coords = Vec::new();
        for token in text.split(':') {
            let value = if token == "-" {
                None
            }
            else {
                Some(Self::parse_value::<i32>(token, name, line, label)?)
            };
            coords.push(value);
        }
        Ok(coords)
    }

    /// Encode a `NeuronStack` as space-separated `neuron_id:phase_id:lap` frames.
    pub(super) fn format_neuron_stack(stack: &NeuronStack) -> String {

        // Format each frame bottom-to-top using colon-delimited fields.
        let parts: Vec<String> = stack
            .iter()
            .map(|frame| format!("{}:{}:{}", frame.neuron_id, frame.phase_id, frame.lap))
            .collect();
        parts.join(" ")
    }

    /// Decode space-separated `neuron_id:phase_id:lap` frames into a `NeuronStack`.
    pub(super) fn parse_neuron_stack(text: &str, name: &str, line: usize) -> Result<NeuronStack, String> {

        // Parse each whitespace-separated frame in bottom-to-top order.
        let mut frames = Vec::new();
        for token in text.split_whitespace() {
            frames.push(Self::parse_neuron_state(token, name, line)?);
        }
        Ok(NeuronStack::new(frames))
    }

    /// Parse one `neuron_id:phase_id:lap` token into a `NeuronState`.
    fn parse_neuron_state(token: &str, name: &str, line: usize) -> Result<NeuronState, String> {

        // Split the three colon-separated integer fields.
        let parts: Vec<&str> = token.split(':').collect();
        if parts.len() != 3 {
            return Err(format!("{} line {}: invalid neuron stack frame '{}'", name, line, token));
        }
        Ok(NeuronState {
            neuron_id: Self::parse_value(parts[0], name, line, "neuron_id")?,
            phase_id: Self::parse_value(parts[1], name, line, "phase_id")?,
            lap: Self::parse_value(parts[2], name, line, "lap")?,
        })
    }

    /// Encode an `ActivationState` as `activation_id:neuron_id:phase_id:lap:step`.
    pub(super) fn format_activation_state(state: &ActivationState) -> String {
        format!(
            "{}:{}:{}:{}:{}",
            state.activation_id, state.neuron_id, state.phase_id, state.lap, state.step
        )
    }

    /// Decode `activation_id:neuron_id:phase_id:lap:step` into an `ActivationState`.
    pub(super) fn parse_activation_state(token: &str, name: &str, line: usize) -> Result<ActivationState, String> {

        // Split the five colon-separated integer fields.
        let parts: Vec<&str> = token.split(':').collect();
        if parts.len() != 5 {
            return Err(format!("{} line {}: invalid activation state '{}'", name, line, token));
        }
        Ok(ActivationState {
            activation_id: Self::parse_value(parts[0], name, line, "activation_id")?,
            neuron_id: Self::parse_value(parts[1], name, line, "neuron_id")?,
            phase_id: Self::parse_value(parts[2], name, line, "phase_id")?,
            lap: Self::parse_value(parts[3], name, line, "lap")?,
            step: Self::parse_value(parts[4], name, line, "step")?,
        })
    }

    /// Encode an `ActivationStack` as space-separated `activation_id:neuron_id:phase_id:lap:step` frames.
    pub(super) fn format_activation_stack(stack: &ActivationStack) -> String {

        // Format each live frame bottom-to-top.
        let parts: Vec<String> = stack.iter().map(Self::format_activation_state).collect();
        parts.join(" ")
    }

    /// Decode space-separated `ActivationState` tokens into an `ActivationStack`.
    pub(super) fn parse_activation_stack(text: &str, name: &str, line: usize) -> Result<ActivationStack, String> {

        // Parse each whitespace-separated frame in bottom-to-top order.
        let mut frames = Vec::new();
        for token in text.split_whitespace() {
            frames.push(Self::parse_activation_state(token, name, line)?);
        }
        Ok(ActivationStack::new(frames))
    }

    /// Encode a Call's covered `(activation_id, phase_id, lap)` entries as space-separated `id:phase:lap` tokens.
    pub(super) fn format_covers(covers: &[(ActivationId, PhaseId, i32)]) -> String {
        covers
            .iter()
            .map(|&(activation_id, phase_id, lap)| format!("{}:{}:{}", activation_id, phase_id, lap))
            .collect::<Vec<String>>()
            .join(" ")
    }

    /// Decode space-separated `id:phase:lap` tokens into a Call's `covers` list.
    pub(super) fn parse_covers(
        text: &str,
        name: &str,
        line: usize,
    ) -> Result<Vec<(ActivationId, PhaseId, i32)>, String> {

        // Parse each whitespace-separated `activation_id:phase_id:lap` token.
        let mut covers = Vec::new();
        for token in text.split_whitespace() {
            let parts: Vec<&str> = token.split(':').collect();
            if parts.len() != 3 {
                return Err(format!("{}:{}: invalid cover entry '{}'", name, line, token));
            }
            let activation_id = Self::parse_value(parts[0], name, line, "cover_activation_id")?;
            let phase_id = Self::parse_value(parts[1], name, line, "cover_phase_id")?;
            let lap = Self::parse_value(parts[2], name, line, "cover_lap")?;
            covers.push((activation_id, phase_id, lap));
        }
        Ok(covers)
    }

    /// Encode a slice of integers as space-separated decimal strings.
    pub(super) fn format_list<T: ToString>(items: &[T]) -> String {
        items.iter().map(ToString::to_string).collect::<Vec<String>>().join(" ")
    }

    /// Decode a space-separated list of `T` values (empty string -> empty vector).
    pub(super) fn parse_list<T: FromStr>(text: &str, name: &str, line: usize, label: &str) -> Result<Vec<T>, String> {

        // Parse each whitespace-separated token into `T`.
        let mut items = Vec::new();
        for token in text.split_whitespace() {
            items.push(Self::parse_value(token, name, line, label)?);
        }
        Ok(items)
    }

    /// Encode frame `Reward` entries as semicolon-separated `reward|frames|ch1 ch2`.
    pub(super) fn format_rewards(rewards: &[Reward]) -> String {

        // Format each reward entry with pipe-separated scalar fields and space-separated channels.
        let parts: Vec<String> = rewards
            .iter()
            .map(|reward| format!("{}|{}|{}", reward.reward, reward.frames, Self::format_list(&reward.channels)))
            .collect();
        parts.join(";")
    }

    /// Decode semicolon-separated `reward|frames|ch1 ch2` entries into `Vec<Reward>`.
    pub(super) fn parse_rewards(text: &str, name: &str, line: usize) -> Result<Vec<Reward>, String> {

        // Skip empty cells and decode each semicolon-delimited reward entry.
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let mut rewards = Vec::new();
        for entry in text.split(';') {
            rewards.push(Self::parse_single_reward(entry, name, line)?);
        }
        Ok(rewards)
    }

    /// Parse one `reward|frames|ch1 ch2` reward entry.
    fn parse_single_reward(entry: &str, name: &str, line: usize) -> Result<Reward, String> {

        // Split the three pipe-delimited components of one `Reward`.
        let parts: Vec<&str> = entry.split('|').collect();
        if parts.len() != 3 {
            return Err(format!("{} line {}: invalid reward '{}'", name, line, entry));
        }
        Ok(Reward {
            reward: Self::parse_value(parts[0], name, line, "reward")?,
            frames: Self::parse_value(parts[1], name, line, "reward_frames")?,
            channels: Self::parse_list(parts[2], name, line, "reward_channel")?,
        })
    }

    /// Encode `Activation.past_tips` as semicolon-separated `frame|phase_id|position`.
    pub(super) fn format_past_tips(tips: &[(FrameNumber, PhaseId, Position)]) -> String {

        // Format each `(frame, phase_id, pos)` triple with pipe delimiters.
        let parts: Vec<String> = tips
            .iter()
            .map(|(frame, phase_id, pos)| format!("{}|{}|{}", frame, phase_id, Self::format_position(pos)))
            .collect();
        parts.join(";")
    }

    /// Decode semicolon-separated `frame|phase_id|position` entries into `past_tips`.
    pub(super) fn parse_past_tips(
        text: &str,
        name: &str,
        line: usize,
    ) -> Result<Vec<(FrameNumber, PhaseId, Position)>, String> {

        // Skip empty cells and decode each semicolon-delimited past-tip record.
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let mut tips = Vec::new();
        for entry in text.split(';') {
            tips.push(Self::parse_single_past_tip(entry, name, line)?);
        }
        Ok(tips)
    }

    /// Parse one `frame|phase_id|position` past-tip record.
    fn parse_single_past_tip(entry: &str, name: &str, line: usize) -> Result<(FrameNumber, PhaseId, Position), String> {

        // Split the three pipe-delimited components of one past tip.
        let parts: Vec<&str> = entry.split('|').collect();
        if parts.len() != 3 {
            return Err(format!("{} line {}: invalid past tip '{}'", name, line, entry));
        }
        Ok((
            Self::parse_value(parts[0], name, line, "tip_frame")?,
            Self::parse_value(parts[1], name, line, "tip_phase_id")?,
            Self::parse_position(parts[2], name, line)?,
        ))
    }
}
