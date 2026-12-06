/// `Brain`: top-level UCAR machine orchestrator (§2, §3, §6, §7, §8).
///
/// Zero shadow maps, zero artificial level buckets, zero Space-before-Time splits.
/// Per-frame pipeline:
/// 1. Open frame on `Board`, admit strong world inputs + weak pending predictions (`R40`).
/// 2. `recognize_frame()`: Pass 1 (recognize to fixed point) -> Pass 2 (`Update`: Leave / Cut-Split /
///    Inline-Merge / Join; `Create` waves).
/// 3. `connect_board()` (§7.1) & `infer_board()` (§7.2).
/// 4. `reap()` (`R38` decommissioning & lower-stack scrubbing).
/// 5. `select()` (§8 matching, 1-to-1 electorate inhibition, share-weighted resolution).
/// 6. Update board retention span `S` and `board.prune_before(keep_from)` (`D9`).

use rustc_hash::{FxHashMap, FxHashSet};

use crate::board::Board;
use crate::dictionary::FuncDef;
use crate::thalamus::{NeuronFacts, Registry, Thalamus};
use crate::types::*;

/// One resolved prediction / action output for the frame ahead (§8.4, R47).
#[derive(Clone, Debug)]
pub struct Winner {
    pub dim: DimensionId,
    pub bucket: u32,
    pub pos: Pos,
    pub kind: Kind,
    pub estimate: f64,
    pub share: f64,
    pub voters: usize,
}

/// Summary counters for the most recently processed frame.
#[derive(Clone, Debug, Default)]
pub struct FrameStats {
    pub frame: FrameNumber,
    pub base_acts: usize,
    pub apex_acts: usize,
    pub levels: usize,
    pub added: usize,
    pub retired: usize,
    pub neurons: usize,
    pub patterns: usize,
    pub connections: usize,
    pub voters: usize,
    pub voters_above_base: usize,
    pub elapsed_ms: f64,
}

/// One living function entry exported for inspection & N-API serialization.
#[derive(Clone, Debug)]
pub struct DictionaryEntry {
    pub inter: NeuronId,
    pub def_idx: usize,
    pub def: FuncDef,
    pub description: String,
}

pub struct Brain {
    pub h: usize,
    pub policy: Policy,
    /// Optional `R50` same-channel tie-break during Greedy Cover & Create (default `true`).
    pub same_channel_tiebreak: bool,
    pub learning: bool,
    pub act_dims: Vec<ActDim>,
    pub dims: Vec<NeuronDim>,
    pub channels: Vec<Channel>,
    pub(crate) thalamus: Thalamus,
    pub alive: usize,
    pub max_neurons: usize,
    pub base_count: u32,
    pub frame_no: FrameNumber,
    pub(crate) pending_weak: Vec<(NeuronId, Pos)>,
    pub max_reach_t: i32,
    pub span_s: i32,
    pub(crate) ledger: Vec<NeuronId>,
    pub(crate) reach_of: FxHashMap<NeuronId, i32>,
    pub last_stats: FrameStats,
    pub last_winners: Vec<Winner>,
}

impl Brain {
    /// Create a fresh UCAR `Brain` (`h` = history depth, `R4` sole free parameter).
    pub fn new(h: usize, policy: Policy, regions: usize, columns: usize, learning: bool) -> Self {
        Brain {
            h: h.max(1),
            policy,
            same_channel_tiebreak: true,
            learning,
            act_dims: vec![ActDim { name: "time".into(), radius: 1 }],
            dims: Vec::new(),
            channels: Vec::new(),
            thalamus: Thalamus::new(regions, columns),
            alive: 0,
            max_neurons: usize::MAX,
            base_count: 0,
            frame_no: 0,
            pending_weak: Vec::new(),
            max_reach_t: 1,
            span_s: 1,
            ledger: Vec::new(),
            reach_of: FxHashMap::default(),
            last_stats: FrameStats::default(),
            last_winners: Vec::new(),
        }
    }

    /// Declare a spatial activation dimension (`D1`). Returns its index (`1..`).
    pub fn declare_axis(&mut self, name: &str, _radius: i32) -> usize {
        self.act_dims.push(ActDim { name: name.into(), radius: 1 });
        self.act_dims.len() - 1
    }

    /// Declare a channel with optional event and action dimensions (`D3`).
    pub fn declare_channel(
        &mut self,
        name: &str,
        event: Option<(&str, u32)>,
        action: Option<(&str, u32)>,
        axes: &[usize],
    ) -> ChannelId {
        assert!(self.frame_no == 0, "channels are declared before the first frame");
        let id = self.channels.len() as ChannelId;
        for &a in axes {
            assert!(a < self.act_dims.len(), "undeclared axis {}", a);
        }
        let mask = Axes::from_dims(axes);
        let mut ev = None;
        let mut ac = None;
        if let Some((n, res)) = event {
            ev = Some(self.declare_dim(n, id, Kind::Event, res, mask.clone()));
        }
        if let Some((n, res)) = action {
            ac = Some(self.declare_dim(n, id, Kind::Action, res, mask.clone()));
        }
        self.channels.push(Channel { id, name: name.into(), event: ev, action: ac, axes: mask });
        id
    }

    fn declare_dim(
        &mut self,
        name: &str,
        channel: ChannelId,
        kind: Kind,
        resolution: u32,
        axes: Axes,
    ) -> DimensionId {
        let id = self.dims.len() as DimensionId;
        let first = self.thalamus.registry.len() as NeuronId;
        for b in 0..resolution {
            let facts = NeuronFacts {
                kind,
                dim: Some(id),
                bucket: b,
                channel: Some(channel),
                axes: axes.clone(),
                alive: true,
            };
            self.thalamus.allot_neuron(facts, self.h);
        }
        self.alive += resolution as usize;
        self.base_count += resolution;
        self.dims.push(NeuronDim { id, name: name.into(), channel, kind, resolution, first });
        id
    }

    /// Lookup the base `NeuronId` for `(dim, bucket)`.
    #[inline]
    pub fn find_base_neuron(&self, dim: DimensionId, bucket: u32) -> NeuronId {
        self.dims[dim as usize].first + bucket
    }

    /// Clear all ephemeral board activations, edges, and pending weak predictions; keep learned
    /// functions, histories, and connections.
    pub fn reset_context(&mut self) {
        self.thalamus.board.clear();
        self.pending_weak.clear();
    }

    /// Board retention span `S` (`D9`): longest temporal reach among living interneurons (at least 1).
    pub(crate) fn measure_board_span(&self) -> i32 {
        let mut best = 1i32;
        for &rt in self.reach_of.values() {
            if rt > best {
                best = rt;
            }
        }
        for inter in self.thalamus.living_interneurons() {
            for def in self.thalamus.defs_of(inter) {
                let mut span_t = 0i32;
                for r in &def.rels {
                    span_t += r.offset[0].abs();
                }
                if span_t + 1 > best {
                    best = span_t + 1;
                }
            }
        }
        best
    }

    // ───────────────────────────── Process Frame ─────────────────────────────

    /// Process one frame of world inputs and rewards; returns resolved winners for `frame_no + 1`.
    pub fn process_frame(&mut self, inputs: &[Input], rewards: Vec<Reward>) -> Vec<Winner> {
        let start = std::time::Instant::now();
        self.frame_no += 1;
        let fno = self.frame_no;
        self.last_stats = FrameStats { frame: fno, ..Default::default() };

        // 1. Open frame and admit strong inputs + weak predictions (D40, R40)
        self.thalamus.board.open_frame(fno, rewards);
        let mut reported: FxHashSet<(DimensionId, Pos)> = FxHashSet::default();
        let mut base_count = 0usize;
        for inp in inputs {
            let dim = &self.dims[inp.dim as usize];
            if inp.bucket >= dim.resolution {
                continue;
            }
            let pos = inp.pos.with(0, fno as i32);
            if !reported.insert((inp.dim, pos.clone())) {
                continue;
            }
            let nid = dim.first + inp.bucket;
            let facts = self.thalamus.registry[nid].clone();
            self.thalamus.board.add_base_activation(
                nid,
                facts.kind,
                facts.axes,
                pos,
                fno,
                true,
                facts.channel,
            );
            base_count += 1;
        }
        let weak = std::mem::take(&mut self.pending_weak);
        for (nid, p) in weak {
            let Some(facts) = self.thalamus.registry.get(nid).cloned() else {
                continue;
            };
            let Some(dim_id) = facts.dim else {
                continue;
            };
            let pos = p.with(0, fno as i32);
            if reported.contains(&(dim_id, pos.clone())) {
                continue;
            }
            self.thalamus.board.add_base_activation(
                nid,
                facts.kind,
                facts.axes,
                pos,
                fno,
                false,
                facts.channel,
            );
            base_count += 1;
        }
        self.last_stats.base_acts = base_count;

        // 2. Unified Pass 1 (Recognize) + Pass 2 (Update & Create)
        self.span_s = self.measure_board_span();
        self.recognize_frame();

        // 3. Connect (§7.1) and Infer (§7.2)
        self.connect_board();
        self.infer_board();

        // 4. Decommission due interneurons (R38)
        if self.learning {
            self.reap();
        }

        // 5. Selection (§8)
        let winners = self.select();
        self.pending_weak = winners
            .iter()
            .map(|w| (self.find_base_neuron(w.dim, w.bucket), w.pos.clone()))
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
        self.last_stats.connections = self.thalamus.count_connections();

        let mut longest = 1i32;
        for a in self.thalamus.board.activations.values() {
            if (a.pos[0] as FrameNumber) + (a.reach_t as FrameNumber) >= fno {
                longest = longest.max(a.reach_t);
            }
        }
        self.max_reach_t = longest;
        self.span_s = self.measure_board_span();
        let keep_from = fno - self.max_reach_t.max(self.span_s) as FrameNumber - 1;
        self.thalamus.board.prune_before(keep_from);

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

    /// All living `FuncDef`s across living interneurons in deterministic `(inter, def_idx)` order.
    pub fn get_dictionary_entries(&self) -> Vec<DictionaryEntry> {
        let dims = self.act_dims.len();
        let mut out = Vec::new();
        for inter in self.thalamus.living_interneurons() {
            for (def_idx, def) in self.thalamus.defs_of(inter).iter().enumerate() {
                let description = def.describe(inter, dims);
                out.push(DictionaryEntry {
                    inter,
                    def_idx,
                    def: def.clone(),
                    description,
                });
            }
        }
        out
    }

    /// All `FuncDef`s owned by `interneuron`.
    pub fn defs_of(&self, interneuron: NeuronId) -> &[FuncDef] {
        self.thalamus.defs_of(interneuron)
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

    /// Human-readable description of named neurons: kind, history count, functions, and first 16 connections.
    pub fn describe_neurons(&mut self, ids: &[NeuronId]) -> Vec<String> {
        let held = self.thalamus.inspect_neurons(ids.to_vec());
        let dims = self.act_dims.len();
        ids.iter()
            .zip(held)
            .map(|(&id, (rows, conns))| {
                let Some(facts) = self.thalamus.registry.get(id) else {
                    return format!("#{} (missing)", id);
                };
                let mut s = match facts.kind {
                    Kind::Inter => format!("#{} inter", id),
                    _ => format!("#{} {:?} dim{} b{}", id, facts.kind, facts.dim.unwrap_or(0), facts.bucket),
                };
                s.push_str(&format!(" H={} conns={}\n", rows, conns.len()));
                for def in self.thalamus.defs_of(id) {
                    s.push_str(&format!("  is {}\n", def.describe(id, dims)));
                }
                for ((own_p, tgt_n, tgt_p, off), c) in conns.into_iter().take(16) {
                    s.push_str(&format!(
                        "    #{}@p{} -> #{}@p{} @{:?} s={:.0} est={:+.2}\n",
                        id,
                        own_p,
                        tgt_n,
                        tgt_p,
                        off.to_vec(dims.max(off.len())),
                        c.strength,
                        c.estimate()
                    ));
                }
                s
            })
            .collect()
    }
}
