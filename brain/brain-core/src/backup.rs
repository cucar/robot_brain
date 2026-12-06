/// Lossless JSON backup / restore for `Brain` durable state and ephemeral `Board` context.
///
/// Backups are written to `<job_dir>/backups/<label>/brain.json` and contexts to
/// `<job_dir>/contexts/<label>/context.json`. When `label == "latest"`, timestamped folders are
/// created and pruned to the newest `MAX_BACKUPS` entries.

use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use crate::board::{Activation, Board, Edge, FrameRec};
use crate::brain::{Brain, FrameStats};
use crate::dictionary::FuncDef;
use crate::neuron::{Conn, HistoryRow, Neuron};
use crate::thalamus::NeuronFacts;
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

// ── JSON-safe DTOs (maps converted to Vec pairs so non-string keys serialize cleanly) ──

#[derive(Serialize, Deserialize)]
struct NeuronDump {
    id: NeuronId,
    h: usize,
    alive: bool,
    defs: Vec<FuncDef>,
    next_phase_id: PhaseId,
    next_rel_id: RelId,
    listeners: Vec<((NeuronId, Offset), Vec<NeuronId>)>,
    used_by: Vec<(NeuronId, u32)>,
    history: Vec<HistoryRow>,
    next_row_seq: RowSeq,
    connections: Vec<((PhaseId, NeuronId, PhaseId, Offset), Conn)>,
}

impl NeuronDump {
    fn from_neuron(n: &Neuron) -> Self {
        NeuronDump {
            id: n.id,
            h: n.h,
            alive: n.alive,
            defs: n.defs.clone(),
            next_phase_id: n.next_phase_id,
            next_rel_id: n.next_rel_id,
            listeners: n.listeners.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
            used_by: n.used_by.clone(),
            history: n.history.iter().cloned().collect(),
            next_row_seq: n.next_row_seq,
            connections: n.connections.iter().map(|(k, v)| (k.clone(), *v)).collect(),
        }
    }

    fn into_neuron(self) -> Neuron {
        let mut n = Neuron::new(self.id, self.h);
        n.alive = self.alive;
        n.defs = self.defs;
        n.next_phase_id = self.next_phase_id;
        n.next_rel_id = self.next_rel_id;
        n.listeners = self.listeners.into_iter().collect();
        n.used_by = self.used_by;
        n.history = VecDeque::from(self.history);
        n.next_row_seq = self.next_row_seq;
        n.connections = self.connections.into_iter().collect();
        n.rebuild_indexes();
        n
    }
}

#[derive(Serialize, Deserialize)]
struct BrainDump {
    h: usize,
    policy: Policy,
    same_channel_tiebreak: bool,
    frame_no: FrameNumber,
    alive: usize,
    base_count: u32,
    max_reach_t: i32,
    span_s: i32,
    act_dims: Vec<ActDim>,
    dims: Vec<NeuronDim>,
    channels: Vec<Channel>,
    facts: Vec<NeuronFacts>,
    neurons: Vec<NeuronDump>,
    ledger: Vec<NeuronId>,
    reach_of: Vec<(NeuronId, i32)>,
}

#[derive(Serialize, Deserialize)]
struct ContextDump {
    next_act_id: ActId,
    next_edge_id: EdgeId,
    activations: Vec<Activation>,
    frames: Vec<FrameRec>,
    edges: Vec<Edge>,
    pending_weak: Vec<(NeuronId, Pos)>,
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
            max_reach_t: self.max_reach_t,
            span_s: self.span_s,
            act_dims: self.act_dims.clone(),
            dims: self.dims.clone(),
            channels: self.channels.clone(),
            facts: self.thalamus.registry.facts.clone(),
            neurons: self
                .thalamus
                .export_all_neurons()
                .iter()
                .map(NeuronDump::from_neuron)
                .collect(),
            ledger: self.ledger.clone(),
            reach_of: self.reach_of.iter().map(|(&k, &v)| (k, v)).collect(),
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
        self.max_reach_t = dump.max_reach_t;
        self.span_s = dump.span_s;
        self.act_dims = dump.act_dims;
        self.dims = dump.dims;
        self.channels = dump.channels;
        self.ledger = dump.ledger;
        self.reach_of = dump.reach_of.into_iter().collect();
        self.last_stats = FrameStats::default();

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

        let mut board = Board::new();
        board.next_act_id = dump.next_act_id;
        board.next_edge_id = dump.next_edge_id;
        board.frames = VecDeque::from(dump.frames);
        for act in dump.activations {
            board.activations.insert(act.id, act);
        }
        let mut edges_by_act: FxHashMap<ActId, Vec<EdgeId>> = FxHashMap::default();
        for edge in dump.edges {
            let eid = edge.id;
            board.edge_by_base.insert((edge.base_a, edge.base_b), eid);
            edges_by_act.entry(edge.top_a().act).or_default().push(eid);
            edges_by_act.entry(edge.top_b().act).or_default().push(eid);
            board.edges.insert(eid, edge);
        }
        board.edges_by_act = edges_by_act;
        // Rebuild `base_grid` from restored base activations
        board.rebuild_base_grid();
        self.thalamus.board = board;
        self.pending_weak = dump.pending_weak;
        Ok(())
    }
}
