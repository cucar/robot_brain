/// `Brain`: top-level UCAR machine orchestrator (§2, §3, §6, §7, §8).
///
/// Zero shadow maps, zero artificial level buckets, zero Space-before-Time splits.
/// Per-frame pipeline:
/// 1. Open frame on `Board`, admit strong world inputs + weak pending predictions (`R40`).
/// 2. `recognize_frame()`: Pass 1 (recognize to fixed point) -> Pass 2 (`Update`: Leave / Cut-Split /
///    Inline-Merge / Join; `Create` waves).
/// 3. `record_outcomes()` (§7.1): apex outcomes and reward shares onto live `Observation.rewards`.
/// 4. `reap()` (`R38` decommissioning & lower-stack scrubbing).
/// 5. `select()` (§8 live voting from `Observation.rewards`, 1-to-1 electorate inhibition, resolution).
/// 6. `board.prune_outside()` (`D9`): whatever left the board `(T, X, Y, …)` goes.

use rustc_hash::{FxHashMap, FxHashSet};

use crate::board::Board;
use crate::brain::{DictionaryEntry, FrameStats, Output};
use crate::core::{ActivationDimensions, Offset, Policy, Position};
use crate::dictionary::FuncDef;
use crate::storage::{NeuronFacts, OutcomeTarget, Registry, Thalamus};
use crate::types::*;

/// Default temporal board size `T` when not explicitly declared.
pub const DEFAULT_T: i32 = 10;

pub struct Brain {
    pub h: usize,
    pub policy: Policy,
    /// Optional `R50` same-channel tie-break during Greedy Cover & Create (default `true`).
    pub same_channel_tiebreak: bool,
    pub learning: bool,
    pub activation_dimensions: Vec<ActivationDimension>,
    pub neuron_dimensions: Vec<NeuronDimension>,
    pub channels: Vec<Channel>,
    pub(crate) thalamus: Thalamus,
    pub alive: usize,
    pub max_neurons: usize,
    pub base_count: u32,
    pub frame_no: FrameNumber,
    pub(crate) pending_weak: Vec<(NeuronId, Position)>,
    pub(crate) ledger: Vec<NeuronId>,
    /// Interneurons whose function changed in this frame's Pass 2a; the next frame's Pass 1 probes their live Calls.
    pub(crate) mutated_defs: Vec<NeuronId>,
    pub last_stats: FrameStats,
    pub last_winners: Vec<Output>,
}

impl Brain {
    /// Create a fresh UCAR `Brain` (`h` = history depth, `R4` sole free parameter).
    ///
    /// `activation_dimensions` declares the board's coordinate dimensions in index order starting with time (`0`).
    /// Passing an empty `Vec` defaults to time-only with `DEFAULT_T`.
    pub fn new(
        h: usize,
        policy: Policy,
        regions: usize,
        columns: usize,
        learning: bool,
        mut activation_dimensions: Vec<ActivationDimension>,
    ) -> Self {
        if activation_dimensions.is_empty() {
            activation_dimensions.push(ActivationDimension {
                name: "time".into(),
                radius: 1,
                size: DEFAULT_T,
            });
        } else {
            for d in &mut activation_dimensions {
                assert!(d.size >= 1, "activation dimension '{}' size must be >= 1", d.name);
            }
        }
        let board_size: Vec<i32> = activation_dimensions.iter().map(|d| d.size).collect();
        let thalamus = Thalamus::new(regions, columns, board_size, policy.clone());
        Brain {
            h: h.max(1),
            policy,
            same_channel_tiebreak: true,
            learning,
            activation_dimensions,
            neuron_dimensions: Vec::new(),
            channels: Vec::new(),
            thalamus,
            alive: 0,
            max_neurons: usize::MAX,
            base_count: 0,
            frame_no: 0,
            pending_weak: Vec::new(),
            ledger: Vec::new(),
            mutated_defs: Vec::new(),
            last_stats: FrameStats::default(),
            last_winners: Vec::new(),
        }
    }

    /// Temporal board size `T` (`activation_dimensions[0].size`, always `>= 1`).
    #[inline]
    pub fn time_size(&self) -> i32 {
        self.activation_dimensions[0].size
    }

    /// Declare a channel with optional event and action neuron dimensions (`D3`).
    pub fn declare_channel(
        &mut self,
        name: &str,
        event: Option<(&str, u32)>,
        action: Option<(&str, u32)>,
        activation_dimensions: &[usize],
    ) -> ChannelId {
        assert!(self.frame_no == 0, "channels are declared before the first frame");
        let id = self.channels.len() as ChannelId;
        for &a in activation_dimensions {
            assert!(a < self.activation_dimensions.len(), "undeclared activation dimension {}", a);
        }
        let mask = ActivationDimensions::from_indices(activation_dimensions);
        let mut ev = None;
        let mut ac = None;
        if let Some((n, res)) = event {
            ev = Some(self.declare_neuron_dimension(n, id, NeuronKind::Event, res));
        }
        if let Some((n, res)) = action {
            ac = Some(self.declare_neuron_dimension(n, id, NeuronKind::Action, res));
        }
        self.channels.push(Channel {
            id,
            name: name.into(),
            event: ev,
            action: ac,
            activation_dimensions: mask,
        });
        id
    }

    fn declare_neuron_dimension(
        &mut self,
        name: &str,
        channel: ChannelId,
        kind: NeuronKind,
        resolution: u32,
    ) -> NeuronDimensionId {
        let id = self.neuron_dimensions.len() as NeuronDimensionId;
        let first = self.thalamus.registry.len() as NeuronId;
        for b in 0..resolution {
            let facts = NeuronFacts {
                kind,
                neuron_dimension: Some(id),
                bucket: b,
                channel: Some(channel),
                alive: true,
            };
            self.thalamus.allot_neuron(facts, self.h);
        }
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
        self.thalamus.board.clear();
        self.pending_weak.clear();
        self.mutated_defs.clear();
    }

    // ───────────────────────────── Process Frame ─────────────────────────────

    /// Process one frame from a static sensor: `Δt = +1` and no spatial shift (D9).
    pub fn process_frame(&mut self, inputs: &[Input], rewards: Vec<Reward>) -> Vec<Output> {
        let shift = Offset::make(self.activation_dimensions.len(), |d| if d == 0 { 1 } else { 0 });
        self.process_frame_with_shift(inputs, rewards, &shift)
    }

    /// Process one frame of world inputs and rewards arriving with the per-activation-dimension shift
    /// `(Δt, Δx, Δy, …)` (`Δt = +1` always); returns resolved winners for `frame_no + 1`.
    pub fn process_frame_with_shift(&mut self, inputs: &[Input], rewards: Vec<Reward>, shift: &Offset) -> Vec<Output> {
        let start = std::time::Instant::now();
        self.frame_no += 1;
        let fno = self.frame_no;
        self.last_stats = FrameStats { frame: fno, ..Default::default() };

        // 0. Slide the board: live coordinates shift by `(-Δt, -Δx, -Δy)` against the new origin (D9)
        self.thalamus.board.shift(fno, shift);
        let origin = self.thalamus.board.origin.clone();

        // 1. Start frame and admit strong inputs + weak predictions (D40, R40), wiring edges as each lands
        self.thalamus.board.start_frame(fno, rewards);
        let mut reported: FxHashSet<(NeuronDimensionId, Position)> = FxHashSet::default();
        let mut base_count = 0usize;
        let mut prior_notifies = Vec::new();
        for inp in inputs {
            let neuron_dim = &self.neuron_dimensions[inp.neuron_dimension as usize];
            if inp.bucket >= neuron_dim.resolution {
                continue;
            }
            let nid = neuron_dim.first + inp.bucket;
            let facts = self.thalamus.registry[nid].clone();
            let activation_dimensions = self.channels[neuron_dim.channel as usize].activation_dimensions.clone();

            // The input is laid out in window coordinates; the board keeps it offset by the cumulative origin.
            // The position has a value in the activation dimensions of its channel and in no other.
            let dim_count = self.activation_dimensions.len();
            let pos = Position::make(dim_count, |d| {
                if d == 0 {
                    Some(fno as i32)
                } else if activation_dimensions.has(d) {
                    Some(inp.pos[d] + origin[d])
                } else {
                    None
                }
            });
            if !reported.insert((inp.neuron_dimension, pos.clone())) {
                continue;
            }
            if let Some(notifies) = self
                .thalamus
                .board
                .add_base_activation(nid, facts.kind, activation_dimensions, pos, true)
            {
                base_count += 1;
                prior_notifies.extend(notifies);
            }
        }
        let weak = std::mem::take(&mut self.pending_weak);
        for (nid, p) in weak {
            let Some(facts) = self.thalamus.registry.get(nid).cloned() else {
                continue;
            };
            let Some(dim_id) = facts.neuron_dimension else {
                continue;
            };
            let activation_dimensions = self.neuron_dimension_activation_dimensions(dim_id).clone();
            let pos = p.with(0, fno as i32);
            if reported.contains(&(dim_id, pos.clone())) {
                continue;
            }

            // A guess the sensor has since moved away from is rejected by `add_base_activation` (D9).
            if let Some(notifies) = self
                .thalamus
                .board
                .add_base_activation(nid, facts.kind, activation_dimensions, pos, false)
            {
                base_count += 1;
                prior_notifies.extend(notifies);
            }
        }
        self.last_stats.base_acts = base_count;

        // 2. Unified Pass 1 (Recognize) + Pass 2 (Update & Create)
        self.recognize_frame(prior_notifies);

        // 3. Record apex outcomes and reward shares onto live observations (§7.1)
        self.record_outcomes();

        // 4. Decommission due interneurons (R38)
        if self.learning {
            self.reap();
        }

        // 5. Selection (§8): winners are output in window coordinates and held on the board's own
        let winners = self.select();
        let dim_count = self.activation_dimensions.len();
        self.pending_weak = winners
            .iter()
            .map(|w| {
                let nid = self.find_base_neuron(w.neuron_dimension, w.bucket);
                let held = Position::make(dim_count, |d| w.pos.get(d).map(|v| if d == 0 { v } else { v + origin[d] }));
                (nid, held)
            })
            .collect();

        // 6. Stats & board pruning (D9)
        self.last_stats.apex_acts = self
            .thalamus
            .board
            .activations
            .values()
            .filter(|a| a.on_apex() && (a.pos[0] as FrameNumber) == fno)
            .count();
        self.last_stats.neurons = self.alive;
        self.last_stats.patterns = self.thalamus.count_functions();
        self.last_stats.connections = self.thalamus.count_outcomes();
        self.thalamus.board.prune_outside();

        self.last_stats.elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        self.last_winners = winners.clone();
        winners
    }

    // ───────────────────────────── Inspection ─────────────────────────────

    /// Read-only access to the active board.
    pub fn get_board(&self) -> &Board {
        &self.thalamus.board
    }

    /// Read-only access to the neuron registry.
    pub fn get_registry(&self) -> &Registry {
        &self.thalamus.registry
    }

    /// Total number of living `FuncDef`s across all living interneurons.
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

    /// All living `FuncDef`s across living interneurons in ascending `NeuronId` order.
    pub fn get_dictionary_entries(&self) -> Vec<DictionaryEntry> {
        let activation_dim_count = self.activation_dimensions.len();
        let mut out = Vec::new();
        for inter in self.thalamus.living_interneurons() {
            let Some(def) = self.thalamus.def_of(inter) else {
                continue;
            };
            let description = def.describe(inter, activation_dim_count);
            out.push(DictionaryEntry {
                inter,
                def: def.clone(),
                description,
            });
        }
        out
    }

    /// The `FuncDef` owned by `interneuron`.
    pub fn def_of(&self, interneuron: NeuronId) -> Option<&FuncDef> {
        self.thalamus.def_of(interneuron)
    }

    /// Find all interneurons holding an exact relation matching `(from_neuron, to_neuron, offset)`.
    pub fn find_holder(&self, from_neuron: NeuronId, to_neuron: NeuronId, offset: &Offset) -> Option<NeuronId> {
        let n = self.thalamus.neuron(from_neuron)?;
        n.listeners
            .get(&(to_neuron, offset.clone()))
            .and_then(|v| v.first().copied())
    }

    /// Count living neurons by maximum activation height observed on the current board.
    pub fn count_heights(&self) -> Vec<usize> {
        let mut heights: FxHashMap<NeuronId, u32> = FxHashMap::default();
        for a in self.thalamus.board.activations.values() {
            let e = heights.entry(a.neuron).or_default();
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
