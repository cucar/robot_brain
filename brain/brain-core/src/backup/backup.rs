use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};

use rustc_hash::FxHashMap;

use super::neuron_dump::NeuronDump;
use super::types::{BrainDump, ContextDump};
use crate::board::Board;
use crate::brain::{Brain, FrameStats, DEFAULT_T};
use crate::core::Position;
use crate::storage::Neuron;
use crate::types::*;

const MAX_BACKUPS: usize = 10;

// ── Folder management ───────────────────────────────────────────────────────

fn make_folder(root: &Path, label: &str) -> Result<PathBuf, String> {
    fs::create_dir_all(root).map_err(|e| format!("Failed to create {}: {}", root.display(), e))?;
    let folder = if label == "latest" {
        root.join(format_timestamp())
    } else {
        root.join(label)
    };
    if label != "latest" && folder.exists() {
        fs::remove_dir_all(&folder).map_err(|e| format!("Failed to clear {}: {}", folder.display(), e))?;
    }
    fs::create_dir_all(&folder).map_err(|e| format!("Failed to create {}: {}", folder.display(), e))?;
    Ok(folder)
}

fn find_folder(root: &Path, label: &str) -> Result<PathBuf, String> {
    if label != "latest" {
        let named = root.join(label);
        if !named.exists() {
            return Err(format!("no backup {}: {} does not exist", label, named.display()));
        }
        return Ok(named);
    }
    let mut stamped = list_timestamp_folders(root);
    stamped.sort();
    stamped
        .last()
        .map(|n| root.join(n))
        .ok_or_else(|| format!("no timestamped backup in {}", root.display()))
}

fn prune_folders(root: &Path) {
    let mut stamped = list_timestamp_folders(root);
    stamped.sort();
    let stale = stamped.len().saturating_sub(MAX_BACKUPS);
    for name in stamped.iter().take(stale) {
        let _ = fs::remove_dir_all(root.join(name));
    }
}

fn list_timestamp_folders(root: &Path) -> Vec<String> {
    let Ok(entries) = fs::read_dir(root) else {
        return Vec::new();
    };
    entries
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false))
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|n| is_timestamp_folder(n))
        .collect()
}

fn is_timestamp_folder(name: &str) -> bool {
    if name.len() != 19 {
        return false;
    }
    let b = name.as_bytes();
    b[4] == b'-'
        && b[7] == b'-'
        && b[10] == b'_'
        && b[13] == b'-'
        && b[16] == b'-'
        && b.iter()
            .enumerate()
            .filter(|&(i, _)| ![4, 7, 10, 13, 16].contains(&i))
            .all(|(_, c)| c.is_ascii_digit())
}

fn format_timestamp() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let (days, tod) = (secs / 86400, secs % 86400);
    let z = days as i64 + 719468;
    let era = z / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!("{:04}-{:02}-{:02}_{:02}-{:02}-{:02}", y, m, d, tod / 3600, (tod % 3600) / 60, tod % 60)
}

impl Brain {
    /// Save the brain's durable state to `<job_dir>/backups/<label>/brain.json`.
    pub fn save(&mut self, job_dir: &Path, label: &str) -> Result<PathBuf, String> {
        let root = job_dir.join("backups");
        let folder = make_folder(&root, label)?;
        let dump = BrainDump {
            h: self.h,
            policy: self.policy.clone(),
            same_channel_tiebreak: self.same_channel_tiebreak,
            frame_no: self.frame_no,
            alive: self.alive,
            base_count: self.base_count,
            activation_dimensions: self.activation_dimensions.clone(),
            neuron_dimensions: self.neuron_dimensions.clone(),
            channels: self.channels.clone(),
            facts: self.thalamus.registry.facts.clone(),
            neurons: self
                .thalamus
                .export_all_neurons()
                .iter()
                .map(NeuronDump::from_neuron)
                .collect(),
            ledger: self.ledger.clone(),
        };
        let path = folder.join("brain.json");
        let file = File::create(&path).map_err(|e| format!("Failed to create {}: {}", path.display(), e))?;
        serde_json::to_writer(BufWriter::new(file), &dump)
            .map_err(|e| format!("Failed to write {}: {}", path.display(), e))?;
        if label == "latest" {
            prune_folders(&root);
        }
        Ok(folder)
    }

    /// Load a backup from `<job_dir>/backups/<label>/brain.json` into a fresh brain.
    pub fn load(&mut self, job_dir: &Path, label: &str) -> Result<(), String> {
        if self.frame_no != 0 || !self.thalamus.registry.is_empty() {
            return Err("a backup loads only into a brain that has not run".into());
        }
        let folder = find_folder(&job_dir.join("backups"), label)?;
        let path = folder.join("brain.json");
        let file = File::open(&path).map_err(|e| format!("Failed to read {}: {}", path.display(), e))?;
        let dump: BrainDump = serde_json::from_reader(BufReader::new(file))
            .map_err(|e| format!("Failed to parse {}: {}", path.display(), e))?;

        self.h = dump.h;
        self.policy = dump.policy;
        self.same_channel_tiebreak = dump.same_channel_tiebreak;
        self.frame_no = dump.frame_no;
        self.alive = dump.alive;
        self.base_count = dump.base_count;
        self.activation_dimensions = dump.activation_dimensions;
        if self.activation_dimensions.is_empty() {
            self.activation_dimensions.push(ActivationDimension {
                name: "time".into(),
                radius: 1,
                size: DEFAULT_T,
            });
        } else {
            if self.activation_dimensions[0].size < 1 {
                self.activation_dimensions[0].size = DEFAULT_T;
            }
            for d in &self.activation_dimensions[1..] {
                if d.size < 1 {
                    return Err(format!("activation dimension '{}' has invalid size {}", d.name, d.size));
                }
            }
        }
        self.neuron_dimensions = dump.neuron_dimensions;
        self.channels = dump.channels;
        self.ledger = dump.ledger;
        self.last_stats = FrameStats::default();
        let board_size: Vec<i32> = self.activation_dimensions.iter().map(|d| d.size).collect();
        self.thalamus.board = Board::new(board_size, self.policy.clone());

        let neurons: Vec<Neuron> = dump.neurons.into_iter().map(NeuronDump::into_neuron).collect();
        self.thalamus.import_all_neurons(dump.facts, neurons);
        Ok(())
    }

    /// Save the active board context to `<job_dir>/contexts/<label>/context.json`.
    pub fn save_context(&self, job_dir: &Path, label: &str) -> Result<PathBuf, String> {
        let root = job_dir.join("contexts");
        let folder = make_folder(&root, label)?;
        let b = &self.thalamus.board;
        let dump = ContextDump {
            next_act_id: b.next_act_id,
            next_edge_id: b.next_edge_id,
            activations: b.activations.values().cloned().collect(),
            frames: b.frames.iter().cloned().collect(),
            edges: b.edges.values().cloned().collect(),
            pending_weak: self.pending_weak.clone(),
            origin: b.origin.clone(),
        };
        let path = folder.join("context.json");
        let file = File::create(&path).map_err(|e| format!("Failed to create {}: {}", path.display(), e))?;
        serde_json::to_writer(BufWriter::new(file), &dump)
            .map_err(|e| format!("Failed to write {}: {}", path.display(), e))?;
        if label == "latest" {
            prune_folders(&root);
        }
        Ok(folder)
    }

    /// Load an active board context from `<job_dir>/contexts/<label>/context.json`.
    pub fn load_context(&mut self, job_dir: &Path, label: &str) -> Result<(), String> {
        let folder = find_folder(&job_dir.join("contexts"), label)?;
        let path = folder.join("context.json");
        let file = File::open(&path).map_err(|e| format!("Failed to read {}: {}", path.display(), e))?;
        let dump: ContextDump = serde_json::from_reader(BufReader::new(file))
            .map_err(|e| format!("Failed to parse {}: {}", path.display(), e))?;

        let mut board = Board::new(self.thalamus.board.size.clone(), self.policy.clone());
        board.origin = Position::make(board.size.len(), |d| Some(dump.origin[d]));
        board.next_act_id = dump.next_act_id;
        board.next_edge_id = dump.next_edge_id;
        board.frames = VecDeque::from(dump.frames);
        for act in dump.activations {
            board.activations.insert(act.id, act);
        }
        let mut edges_by_act: FxHashMap<ActivationId, Vec<EdgeId>> = FxHashMap::default();
        for edge in dump.edges {
            let eid = edge.id;
            board.edge_by_base.insert((edge.a_base_activation_id, edge.b_base_activation_id), eid);
            edges_by_act.entry(edge.top_a().activation_id).or_default().push(eid);
            edges_by_act.entry(edge.top_b().activation_id).or_default().push(eid);
            board.edges.insert(eid, edge);
        }
        board.edges_by_activation = edges_by_act;
        // Rebuild `position_indexes` from restored base activations
        board.rebuild_position_indexes();
        self.thalamus.board = board;
        self.pending_weak = dump.pending_weak;
        Ok(())
    }
}
