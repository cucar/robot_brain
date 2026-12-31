/// `Brain`: top-level UCAR machine orchestrator.
///
/// Zero shadow maps, zero artificial level buckets, zero Space-before-Time splits.
/// Per-frame pipeline:
/// 1. `recognize_frame()`: open the frame (`start_frame()`) and recognize known functions to a fixed point, staging observations.
/// 2. Learning only:
///    - `learn_frame()`: flush observations alongside the candidate scan, update existing functions (`Leave` / `Cut-Split` / `Inline-Merge` / `Join`), and create new ones.
///    - `process_rewards()`: record apex outcomes and reward shares onto live observations.
/// 3. `board.prune_outside()`: drop activations and edges that fell outside the board window in time or space.
/// 4. Learning only:
///    - `decommission_neurons()`: retire empty interneurons once no activations remain on the board.
/// 5. `infer()`: live voting, ancestor inhibition, resolution, and stashing weak predictions for the next frame.
/// 6. `finish_frame()`: snapshot frame stats, record elapsed time, and store the inference.

use std::path::{Path, PathBuf};

use rustc_hash::FxHashMap;

use crate::backup::{BackupFolder, BrainCsv, ContextCsv};
use crate::board::Board;
use crate::brain::{DictionaryEntry, FrameStats, Output};
use crate::core::{ActivationDimensions, Offset, Policy, Position};
use crate::dictionary::Function;
use crate::recognition::ObservationBatch;
use crate::storage::{ConsequenceTarget, NeuronFacts, Registry, Thalamus};
use crate::types::*;

/// Default temporal board size `T` when not explicitly declared.
pub const DEFAULT_T: i32 = 10;

pub struct Brain {
    pub h: usize,
    pub policy: Policy,
    pub learning: bool,
    pub activation_dimensions: Vec<ActivationDimension>,
    pub neuron_dimensions: Vec<NeuronDimension>,
    pub channels: Vec<Channel>,
    pub(crate) board: Board,
    pub(crate) thalamus: Thalamus,
    pub alive: usize,
    pub max_neurons: usize,
    pub base_count: u32,
    pub frame_no: FrameNumber,
    pub(crate) pending_weak: Vec<(NeuronId, Position)>,
    pub(crate) ledger: Vec<NeuronId>,
    pub last_stats: FrameStats,
    pub last_inference: Vec<Output>,
}

impl Brain {

    /// Create a fresh UCAR Brain (h = history depth, the sole free parameter).
    pub fn new(
        h: usize,
        policy: Policy,
        regions: usize,
        columns: usize,
        learning: bool,
        mut activation_dimensions: Vec<ActivationDimension>, // board coordinates in order starting with time
    ) -> Self {

        // time dimension is always present - even if no activation dimensions are given
        if activation_dimensions.is_empty() {
            activation_dimensions.push(ActivationDimension {
                name: "time".into(),
                radius: 1,
                size: DEFAULT_T,
            });
        }

        Brain {
            h: h.max(1),
            board: Board::new(activation_dimensions.iter().map(|d| d.size).collect(), policy.clone()),
            thalamus: Thalamus::new(regions, columns),
            policy,
            learning,
            activation_dimensions,
            neuron_dimensions: Vec::new(),
            channels: Vec::new(),
            alive: 0,
            max_neurons: usize::MAX,
            base_count: 0,
            frame_no: 0,
            pending_weak: Vec::new(),
            ledger: Vec::new(),
            last_stats: FrameStats::default(),
            last_inference: Vec::new(),
        }
    }

    /// Temporal board size `T` (`activation_dimensions[0].size`, always `>= 1`).
    #[inline]
    pub fn time_size(&self) -> i32 {
        self.activation_dimensions[0].size
    }

    /// Declare a channel with optional event and action neuron dimensions and the board activation
    /// dimensions it spans. Must be called before the first frame.
    pub fn declare_channel(
        &mut self,
        name: &str,
        event: Option<(&str, u32)>,
        action: Option<(&str, u32)>,
        activation_dimensions: &[usize],
    ) -> ChannelId {
        assert_eq!(self.frame_no, 0, "channels are declared before the first frame");
        let id = self.channels.len() as ChannelId;

        // Validate that every referenced activation dimension exists on the board, then pack into a bitmask.
        for &a in activation_dimensions {
            assert!(a < self.activation_dimensions.len(), "undeclared activation dimension {}", a);
        }
        let mask = ActivationDimensions::from_indices(activation_dimensions);

        // Allocate base neurons for the optional event and action dimensions of this channel.
        let mut ev = None;
        let mut ac = None;
        if let Some((n, res)) = event {
            ev = Some(self.declare_neuron_dimension(n, id, NeuronKind::Event, res));
        }
        if let Some((n, res)) = action {
            ac = Some(self.declare_neuron_dimension(n, id, NeuronKind::Action, res));
        }

        // Register the channel metadata and return its index.
        self.channels.push(Channel {
            id,
            name: name.into(),
            event: ev,
            action: ac,
            activation_dimensions: mask,
        });
        id
    }

    /// Declare one base neuron dimension (event or action) under `channel`, allocating one contiguous
    /// block of `resolution` base neurons (`bucket` `0..resolution`) in `Thalamus`.
    fn declare_neuron_dimension(
        &mut self,
        name: &str,
        channel: ChannelId,
        kind: NeuronKind,
        resolution: u32,
    ) -> NeuronDimensionId {
        let id = self.neuron_dimensions.len() as NeuronDimensionId;
        // Record the starting NeuronId so `find_base_neuron(dim, bucket)` can compute `first + bucket` in O(1).
        let first = self.thalamus.registry.len() as NeuronId;

        // Allocate one base neuron per bucket (`0..resolution`) in the registry and its owning region/column.
        for b in 0..resolution {
            let facts = NeuronFacts {
                kind,
                neuron_dimension: Some(id),
                bucket: b,
                channel: Some(channel),
                alive: true,
                has_function: false,
            };
            self.thalamus.allocate_neuron(facts, self.h);
        }

        // Track totals and store the dimension descriptor.
        self.alive += resolution as usize;
        self.base_count += resolution;
        self.neuron_dimensions
            .push(NeuronDimension { id, name: name.into(), channel, kind, resolution, first });
        id
    }

    /// Lookup the base `NeuronId` for `(neuron_dimension, bucket)`.
    #[inline]
    pub fn find_base_neuron(&self, neuron_dimension: NeuronDimensionId, bucket: u32) -> NeuronId {
        self.neuron_dimensions[neuron_dimension as usize].first + bucket
    }

    /// The activation dimensions declared on the channel that owns `neuron_dimension`.
    #[inline]
    pub(crate) fn neuron_dimension_activation_dimensions(
        &self,
        neuron_dimension: NeuronDimensionId,
    ) -> &ActivationDimensions {
        let ch = self.neuron_dimensions[neuron_dimension as usize].channel;
        &self.channels[ch as usize].activation_dimensions
    }

    /// Clear all ephemeral board activations, edges, and pending weak predictions; keep learned
    /// functions and histories.
    pub fn reset_context(&mut self) {
        self.board.clear();
        self.pending_weak.clear();
    }

    // ───────────────────────────── Process Frame ─────────────────────────────

    /// Shift the spatial origin of the board window (e.g., after the application moves a sensor).
    /// Time (`d = 0`) is advanced automatically by `process_frame` and must be `0` or absent.
    pub fn shift(&mut self, offset: &Offset) {
        self.board.shift(offset);
    }

    /// Process one frame of world inputs and rewards; returns inferred outputs for `frame_no + 1`.
    pub fn process_frame(&mut self, inputs: &[Input], rewards: Vec<Reward>) -> Vec<Output> {

        // Start frame timing and reset per-frame statistics.
        let start = std::time::Instant::now();
        self.frame_no += 1;
        self.last_stats = FrameStats { frame: self.frame_no, ..Default::default() };

        // Step 1 (Recognize): open the frame, admit inputs, and recognize known functions to a fixed point.
        let recognition = self.recognize_frame(inputs, rewards);

        // Steps 2–5 (Remember -> Update -> Create -> Credit) when learning is enabled.
        let consequence_tasks = if !self.learning { Vec::new() } else {
            let reviews = self.remember_frame(recognition);
            self.update_functions(reviews);
            self.create_functions();
            self.collect_consequence_tasks()
        };

        // Step 6 (Prune Board): drop activations and edges that fell outside the window.
        self.board.prune_outside();

        // Step 7 (Decommission): retire emptied interneurons once no activations remain on `Board`.
        let pre_decommission_version = self.thalamus.history_ledger_version();
        let decommission_updates = if self.learning { self.decommission_neurons() } else { Vec::new() };

        // Step 8 (Infer): fused end-of-frame op applying Credit, Decommission rewrites/updates, and Infer reads.
        let inference = self.infer_next_frame(consequence_tasks, pre_decommission_version, decommission_updates);

        // Snapshot end-of-frame stats, record elapsed time, and store the inference.
        self.finish_frame(&inference, start);
        inference
    }

    /// Open the current frame on the board, activate strong world inputs plus any pending weak
    /// predictions, and (when learning) collect their initial observations and prior-frame neighbor
    /// edge updates into an `ObservationBatch` to flush once recognition reaches its fixed point.
    pub(crate) fn start_frame(
        &mut self,
        inputs: &[Input],
        rewards: Vec<Reward>,
    ) -> (Vec<ActivationId>, ObservationBatch) {

        // Advance the board's time origin to `frame_no`, open a new frame record, and reset per-frame tracking.
        self.board.start_frame(self.frame_no, rewards);

        // Activate reported world inputs first so strong activations claim positions before weak predictions.
        let mut admitted = Vec::new();
        self.admit_inputs(inputs, &mut admitted);
        self.admit_pending_weak(&mut admitted);

        // Collect initial observations for admitted bases and their live prior-frame neighbors.
        let observations = self.collect_base_observations(&admitted);

        // Record total base activations admitted on this frame for per-frame stats.
        self.last_stats.base_activations = admitted.len();
        (admitted, observations)
    }

    /// Activate strong world inputs on the board for the current frame.
    fn admit_inputs(&mut self, inputs: &[Input], admitted: &mut Vec<ActivationId>) {
        for inp in inputs {

            // Skip undeclared neuron dimensions or out-of-range buckets that do not correspond to any base neuron.
            let Some(neuron_dim) = self.neuron_dimensions.get(inp.neuron_dimension as usize) else {
                continue;
            };
            if inp.bucket >= neuron_dim.resolution {
                continue;
            }

            // Look up the base neuron, its kind (event or action), and the spatial axes its channel spans.
            let neuron_id = neuron_dim.first + inp.bucket;
            let kind = self.thalamus.registry[neuron_id].kind;
            let activation_dimensions = self.channels[neuron_dim.channel as usize].activation_dimensions.clone();

            // Translate window coordinates and activate on the board.
            if let Some(activation_id) = self.board.activate_input(
                neuron_id,
                inp.neuron_dimension,
                kind,
                Some(neuron_dim.channel),
                activation_dimensions,
                &inp.pos,
            ) {
                admitted.push(activation_id);
            }
        }
    }

    /// Activate last frame's inferred predictions on the board wherever no strong input claimed the slot.
    fn admit_pending_weak(&mut self, admitted: &mut Vec<ActivationId>) {

        // Take ownership of last frame's stashed predictions (already stored in board coordinates) so `pending_weak` starts empty.
        let weak = std::mem::take(&mut self.pending_weak);

        for (neuron_id, pos) in weak {

            // Look up the predicted neuron's registry metadata; skip if the neuron no longer exists.
            let Some(facts) = self.thalamus.registry.get(neuron_id).cloned() else {
                continue;
            };

            // Only base neurons belong to a neuron dimension; skip anything without one.
            let Some(dim_id) = facts.neuron_dimension else {
                continue;
            };

            // Fetch the spatial activation dimensions declared on the channel that owns this neuron dimension.
            let activation_dimensions = self.neuron_dimension_activation_dimensions(dim_id).clone();

            // Activate as weak (`strong = false`) if inside the window and unclaimed.
            if let Some(activation_id) = self.board.activate_base(
                neuron_id,
                dim_id,
                facts.kind,
                facts.channel,
                activation_dimensions,
                pos,
                false,
            ) {
                admitted.push(activation_id);
            }
        }
    }

    /// Collect initial observations for newly admitted base activations and their prior-frame neighbors
    /// into an `ObservationBatch`, returning an empty batch when `self.learning` is false.
    fn collect_base_observations(&self, admitted: &[ActivationId]) -> ObservationBatch {

        // Skip observation collection completely during inference-only runs or empty frames.
        let mut observations = ObservationBatch::default();
        if !self.learning || admitted.is_empty() {
            return observations;
        }

        // Collect new base observations first and prior-frame neighbor edge updates second.
        self.collect_self_observations(admitted, &mut observations);
        self.collect_neighbor_observations(admitted, &mut observations);
        observations
    }

    /// Stage new base observations for each newly admitted base activation.
    fn collect_self_observations(&self, admitted: &[ActivationId], observations: &mut ObservationBatch) {

        // Snapshot all edges currently touching each admitted base activation before Wave 1 mutates the board.
        for &activation_id in admitted {
            let Some(activation) = self.board.activation(activation_id) else { continue; };
            let edges = self.board.get_activation_edges(activation_id);
            observations.push_new_base(activation.neuron_id, activation_id, activation.phase_id, edges);
        }
    }

    /// Collect edge updates for prior-frame neighbor stacks touching `admitted`.
    fn collect_neighbor_observations(&self, admitted: &[ActivationId], observations: &mut ObservationBatch) {

        // Visit every admitted base activation's neighbor edges to update prior-frame peers.
        for &activation_id in admitted {
            self.collect_activation_neighbor_observations(activation_id, observations);
        }
    }

    /// Collect prior-frame peer edge updates for one newly admitted base activation.
    fn collect_activation_neighbor_observations(
        &self,
        activation_id: ActivationId,
        observations: &mut ObservationBatch,
    ) {

        // Coalesce newly arrived edges onto prior-frame peers; only uncovered apex peers enter learning activity.
        for (peer_id, edge) in self.board.get_neighbor_edges(activation_id) {
            let Some(peer) = self.board.activation(peer_id) else { continue; };
            if let Some(observation_id) = peer.observation_id {
                observations.upsert_prior_peer_edge(peer.neuron_id, observation_id, edge, peer.covered_by.is_none());
            }
        }
    }

    /// Snapshot end-of-frame statistics, record elapsed time, and store the inference.
    fn finish_frame(&mut self, inference: &[Output], start: std::time::Instant) {
        self.last_stats.apex_activations = self.board.apex_activations(self.frame_no).count();
        self.last_stats.neurons = self.alive;
        self.last_stats.patterns = self.thalamus.count_functions();
        self.last_stats.connections = self.thalamus.count_outcomes();
        self.last_stats.elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        self.last_inference = inference.to_vec();
    }

    // ───────────────────────────── Inspection ─────────────────────────────

    /// Read-only access to the active board.
    pub fn get_board(&self) -> &Board {
        &self.board
    }

    /// Read-only access to the neuron registry.
    pub fn get_registry(&self) -> &Registry {
        &self.thalamus.registry
    }

    /// Total number of living `Function`s across all living interneurons.
    pub fn count_functions(&self) -> usize {
        self.thalamus.count_functions()
    }

    /// Number of living functions that have never fired a Call (guaranteed 0 under immediate Fit & Elect).
    pub fn count_functions_never_called(&mut self) -> usize {
        self.thalamus.count_functions_never_called()
    }

    /// All living `Function`s across living interneurons in ascending `NeuronId` order.
    pub fn get_dictionary_entries(&mut self) -> Vec<DictionaryEntry> {
        let living = self.thalamus.living_interneurons();
        self.get_dictionary_entries_for(&living)
    }

    /// Living `Function`s for `ids` in the exact order requested (skipping missing or empty interneurons).
    pub fn get_dictionary_entries_for(&mut self, ids: &[NeuronId]) -> Vec<DictionaryEntry> {

        // Fetch the requested functions via parallel dispatch and format each living entry in order.
        let activation_dim_count = self.activation_dimensions.len();
        let functions = self.thalamus.get_functions(ids);
        let mut out = Vec::with_capacity(functions.len());
        for &interneuron_id in ids {
            let Some(def) = functions.get(&interneuron_id) else { continue; };
            let description = def.describe(interneuron_id, activation_dim_count);
            out.push(DictionaryEntry {
                interneuron_id,
                function: (**def).clone(),
                description,
            });
        }
        out
    }

    /// True when `interneuron_id` is alive and currently holds a `Function`.
    pub fn has_function(&self, interneuron_id: NeuronId) -> bool {
        self.thalamus.registry.has_function(interneuron_id)
    }

    /// The `Function` owned by `interneuron_id` (single-worker diagnostic access only).
    pub fn def_of(&self, interneuron_id: NeuronId) -> Option<&Function> {
        self.thalamus.def_of(interneuron_id)
    }

    /// Find the first interneuron holding an exact relation matching `(from_neuron_id, to_neuron_id, offset)`.
    pub fn find_holder(&mut self, from_neuron_id: NeuronId, to_neuron_id: NeuronId, offset: &Offset) -> Option<NeuronId> {
        self.thalamus.find_holder(from_neuron_id, to_neuron_id, offset)
    }

    /// Count living neurons by maximum activation height observed on the current board.
    pub fn count_heights(&self) -> Vec<usize> {
        let mut heights: FxHashMap<NeuronId, u32> = FxHashMap::default();
        for a in self.board.activations.values() {
            let e = heights.entry(a.neuron_id).or_default();
            if a.height > *e {
                *e = a.height;
            }
        }
        let mut v = Vec::new();
        for (id, _) in self.thalamus.registry.iter().filter(|(_, f)| f.alive) {
            let h = heights.get(&id).copied().unwrap_or(0) as usize;
            if v.len() <= h {
                v.resize(h + 1, 0);
            }
            v[h] += 1;
        }
        v
    }

    /// Human-readable description of named neurons: kind, observation count, functions, and the first 16
    /// reward outcomes tallied over `H` (count and mean reward per holder phase, target and offset).
    pub fn describe_neurons(&mut self, ids: &[NeuronId]) -> Vec<String> {

        // Fetch observation counts, functions, and tallies via parallel dispatch, then format each entry.
        let held = self.thalamus.inspect_neurons(ids.to_vec());
        let activation_dim_count = self.activation_dimensions.len();
        ids.iter()
            .zip(held)
            .map(|(&id, (rows, definition, conns))| {
                let Some(facts) = self.thalamus.registry.get(id) else {
                    return format!("#{} (missing)", id);
                };
                let mut s = match facts.kind {
                    NeuronKind::Inter => format!("#{} inter", id),
                    _ => format!("#{} {:?} dim{} b{}", id, facts.kind, facts.neuron_dimension.unwrap_or(0), facts.bucket),
                };
                s.push_str(&format!(" H={} conns={}\n", rows, conns.len()));
                if let Some(def) = definition.as_ref() {
                    s.push_str(&format!("  is {}\n", def.describe(id, activation_dim_count)));
                }
                for summary in conns.into_iter().take(16) {
                    let target = match summary.target {
                        ConsequenceTarget::Neuron(neuron, phase) => format!("#{}@p{}", neuron, phase),
                        ConsequenceTarget::Silent(dim) => format!("silent dim{}", dim),
                    };
                    s.push_str(&format!(
                        "    #{}@p{} -> {} @{:?} s={} est={:+.2}\n",
                        id,
                        summary.holder_phase,
                        target,
                        summary.offset.to_vec(activation_dim_count.max(summary.offset.len())),
                        summary.count,
                        summary.mean()
                    ));
                }
                s
            })
            .collect()
    }

    /// Save the brain's durable state as headerless CSV tables under `<job_dir>/backups/<label>/`.
    pub fn save(&mut self, job_dir: &Path, label: &str) -> Result<PathBuf, String> {

        // Flush any pending lazy history mutations, write all durable CSV tables, and prune old `"latest"` folders.
        self.thalamus.flush_history_ledger();
        let root = job_dir.join("backups");
        let folder = BackupFolder::make(&root, label)?;
        BrainCsv::save(self, &folder)?;
        if label == "latest" {
            BackupFolder::prune(&root);
        }
        Ok(folder)
    }

    /// Load durable brain state from headerless CSV tables under `<job_dir>/backups/<label>/` into a fresh brain.
    pub fn load(&mut self, job_dir: &Path, label: &str) -> Result<(), String> {

        // Guard against loading into an already-initialized brain, locate the folder, and load all CSV tables.
        if self.frame_no != 0 || !self.thalamus.registry.is_empty() {
            return Err("a backup loads only into a brain that has not run".into());
        }
        let folder = BackupFolder::find(&job_dir.join("backups"), label)?;
        BrainCsv::load(self, &folder)
    }

    /// Save the active board context as headerless CSV tables under `<job_dir>/contexts/<label>/`.
    pub fn save_context(&self, job_dir: &Path, label: &str) -> Result<PathBuf, String> {

        // Prepare the output directory, write all 5 context CSV tables, and prune old `"latest"` folders.
        let root = job_dir.join("contexts");
        let folder = BackupFolder::make(&root, label)?;
        ContextCsv::save(self, &folder)?;
        if label == "latest" {
            BackupFolder::prune(&root);
        }
        Ok(folder)
    }

    /// Load an active board context from headerless CSV tables under `<job_dir>/contexts/<label>/`.
    pub fn load_context(&mut self, job_dir: &Path, label: &str) -> Result<(), String> {

        // Locate the context folder and reconstruct the live board, indexes, and edge relation matches.
        let folder = BackupFolder::find(&job_dir.join("contexts"), label)?;
        ContextCsv::load(self, &folder)
    }
}
