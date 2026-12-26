/// `Brain`: top-level UCAR machine orchestrator.
///
/// Zero shadow maps, zero artificial level buckets, zero Space-before-Time splits.
/// Per-frame pipeline:
/// 1. `start_frame()`: advance time origin on `Board` and admit strong world inputs + weak pending predictions.
/// 2. `recognize_frame()`: recognition — recognize known functions on the board to a fixed point.
/// 3. Learning only:
///    - `learn_frame()`: learning — update existing functions (`Leave` / `Cut-Split` / `Inline-Merge` / `Join`) and create new ones.
///    - `process_rewards()`: record apex outcomes and reward shares onto live observations.
/// 4. `board.prune_outside()`: drop activations and edges that fell outside the board window in time or space.
/// 5. Learning only:
///    - `decommission_neurons()`: retire empty interneurons once no activations remain on the board.
/// 6. `infer()`: live voting, ancestor inhibition, resolution, and stashing weak predictions for the next frame.
/// 7. `finish_frame()`: snapshot frame stats, record elapsed time, and store the inference.

use rustc_hash::FxHashMap;

use crate::board::Board;
use crate::brain::{DictionaryEntry, FrameStats, Output};
use crate::core::{ActivationDimensions, EdgeSnapshot, Offset, Policy, Position};
use crate::dictionary::Function;
use crate::recognition::FrameActivity;
use crate::storage::{NeuronFacts, OutcomeTarget, Registry, Thalamus};
use crate::types::*;

/// Default temporal board size `T` when not explicitly declared.
pub const DEFAULT_T: i32 = 10;

pub struct Brain {
    pub h: usize,
    pub policy: Policy,
    /// Optional same-channel tie-break during Greedy Cover & Create (default `true`).
    pub same_channel_tiebreak: bool,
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
            same_channel_tiebreak: true,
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

        // Advance the board's time origin and activate reported inputs and weak predictions on the board.
        let (base_activations, activity) = self.start_frame(inputs, rewards);

        // Recognition: match active edges against `Thalamus` and apply winning fits on `Board` to a fixed point.
        let activity = self.recognize_frame(base_activations, activity);

        // Learning: update active functions, create new functions, and attribute rewards.
        if self.learning {
            self.learn_frame(&activity);
            self.process_rewards();
        }

        // Prune activations and edges that fell outside the board window in time or space.
        self.board.prune_outside();

        // Decommission retired interneurons once no activations remain on the board.
        if self.learning {
            self.decommission_neurons();
        }

        // Infer events and actions for the next frame and stash them as weak predictions.
        let inference = self.infer();

        // Snapshot end-of-frame stats, record elapsed time, and store the inference.
        self.finish_frame(&inference, start);
        inference
    }

    /// Open the current frame on the board, activate strong world inputs plus any pending weak
    /// predictions, and (when learning) let those base activations and their prior-frame neighbors
    /// observe each other in one batch through `Thalamus`.
    fn start_frame(&mut self, inputs: &[Input], rewards: Vec<Reward>) -> (Vec<ActivationId>, FrameActivity) {

        // Advance the board's time origin to `frame_no`, open a new frame record, and reset per-frame slot tracking.
        self.board.start_frame(self.frame_no, rewards);

        // Activate reported world inputs first so strong activations claim slots before weak predictions.
        let mut admitted = Vec::new();
        self.admit_inputs(inputs, &mut admitted);
        self.admit_pending_weak(&mut admitted);

        // Let the admitted base activations and their live prior-frame neighbors observe each other.
        let activity = self.observe_base_activations(&admitted);

        // Record total base activations admitted on this frame for per-frame stats.
        self.last_stats.base_activations = admitted.len();
        (admitted, activity)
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

    /// Let newly admitted base activations and their prior-frame neighbor stacks observe
    /// each other in a single parallel batch through `Thalamus`.
    /// Returns an empty `FrameActivity` without touching neurons when `self.learning` is false.
    fn observe_base_activations(&mut self, admitted: &[ActivationId]) -> FrameActivity {
        let mut activity = FrameActivity::default();

        // Skip neuron observation work completely during inference-only runs or empty frames.
        if !self.learning || admitted.is_empty() {
            return activity;
        }

        // Queue new observations first and prior-frame neighbor edge updates second, then dispatch together.
        let mut observations = Vec::new();
        self.collect_self_observations(admitted, &mut observations, &mut activity);
        self.collect_neighbor_observations(admitted, &mut observations, &mut activity);

        // Dispatch all observations through Thalamus and attach each returned `ObservationId` on the board.
        for (activation_id, obs_id) in self.thalamus.observe(observations) {
            if let Some(activation) = self.board.activation_mut(activation_id) {
                activation.observation_id = Some(obs_id);
            }
        }
        activity
    }

    /// Queue new observations (`observation_id = None`) for each newly admitted base activation
    /// and record those base neurons in `activity` so learning checks their `used_by` parents.
    fn collect_self_observations(
        &self,
        admitted: &[ActivationId],
        observations: &mut Vec<(NeuronId, (Option<ObservationId>, ActivationId, PhaseId, Vec<EdgeSnapshot>))>,
        activity: &mut FrameActivity,
    ) {
        for &activation_id in admitted {
            let Some(activation) = self.board.activation(activation_id) else {
                continue;
            };

            // Mark this base neuron as active on the current frame.
            activity.record(activation.neuron_id, activation.kind);

            // Snapshot all edges currently touching `activation_id` (both prior-frame and same-frame) and queue observation.
            let edges = self.board.get_activation_edges(activation_id);
            observations.push((activation.neuron_id, (None, activation_id, activation.phase_id, edges)));
        }
    }

    /// Queue edge updates for prior-frame neighbor stacks touching `admitted`, and record
    /// uncovered neighbor neurons in `activity` so learning can consider joining onto the new edge.
    fn collect_neighbor_observations(
        &self,
        admitted: &[ActivationId],
        observations: &mut Vec<(NeuronId, (Option<ObservationId>, ActivationId, PhaseId, Vec<EdgeSnapshot>))>,
        activity: &mut FrameActivity,
    ) {
        for &activation_id in admitted {
            for (peer_id, edge) in self.board.get_neighbor_edges(activation_id) {
                let Some(peer) = self.board.activation(peer_id) else {
                    continue;
                };

                // Only uncovered apex neighbors enter `activity` (covered children cannot initiate learning updates).
                if peer.covered_by.is_none() {
                    activity.record(peer.neuron_id, peer.kind);
                }

                // Only prior-frame activations already hold an `observation_id`; same-frame peers
                // already received this edge inside `collect_self_observations`.
                if let Some(obs_id) = peer.observation_id {
                    observations.push((peer.neuron_id, (Some(obs_id), peer_id, peer.phase_id, vec![edge])));
                }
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
    pub fn count_functions_never_called(&self) -> usize {
        self.thalamus
            .living_interneurons()
            .into_iter()
            .filter(|&id| self.thalamus.neuron(id).map_or(true, |n| n.history.is_empty()))
            .count()
    }

    /// All living `Function`s across living interneurons in ascending `NeuronId` order.
    pub fn get_dictionary_entries(&self) -> Vec<DictionaryEntry> {

        // Collect each living interneuron's function and formatted description in ascending ID order.
        let activation_dim_count = self.activation_dimensions.len();
        let mut out = Vec::new();
        for interneuron_id in self.thalamus.living_interneurons() {
            let Some(def) = self.thalamus.def_of(interneuron_id) else {
                continue;
            };
            let description = def.describe(interneuron_id, activation_dim_count);
            out.push(DictionaryEntry {
                interneuron_id,
                function: def.clone(),
                description,
            });
        }
        out
    }

    /// The `Function` owned by `interneuron_id`.
    pub fn def_of(&self, interneuron_id: NeuronId) -> Option<&Function> {
        self.thalamus.def_of(interneuron_id)
    }

    /// Find all interneurons holding an exact relation matching `(from_neuron_id, to_neuron_id, offset)`.
    pub fn find_holder(&self, from_neuron_id: NeuronId, to_neuron_id: NeuronId, offset: &Offset) -> Option<NeuronId> {
        let n = self.thalamus.neuron(from_neuron_id)?;
        n.function_index
            .get(&(to_neuron_id, offset.clone()))
            .and_then(|v| v.first().copied())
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
        let held = self.thalamus.inspect_neurons(ids.to_vec());
        let activation_dim_count = self.activation_dimensions.len();
        ids.iter()
            .zip(held)
            .map(|(&id, (rows, conns))| {
                let Some(facts) = self.thalamus.registry.get(id) else {
                    return format!("#{} (missing)", id);
                };
                let mut s = match facts.kind {
                    NeuronKind::Inter => format!("#{} inter", id),
                    _ => format!("#{} {:?} dim{} b{}", id, facts.kind, facts.neuron_dimension.unwrap_or(0), facts.bucket),
                };
                s.push_str(&format!(" H={} conns={}\n", rows, conns.len()));
                if let Some(def) = self.thalamus.def_of(id) {
                    s.push_str(&format!("  is {}\n", def.describe(id, activation_dim_count)));
                }
                for tally in conns.into_iter().take(16) {
                    let target = match tally.target {
                        OutcomeTarget::Neuron(neuron, phase) => format!("#{}@p{}", neuron, phase),
                        OutcomeTarget::Silent(dim) => format!("silent dim{}", dim),
                    };
                    s.push_str(&format!(
                        "    #{}@p{} -> {} @{:?} s={} est={:+.2}\n",
                        id,
                        tally.holder_phase,
                        target,
                        tally.offset.to_vec(activation_dim_count.max(tally.offset.len())),
                        tally.count,
                        tally.mean()
                    ));
                }
                s
            })
            .collect()
    }
}
