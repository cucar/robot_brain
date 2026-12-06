/// First-class `Board`, `Activation`, and `Edge` (D8, D9, D24, D55).
///
/// Key invariants:
/// - Each adjacent base activation pair `{base_a, base_b}` spawns strictly ONE `Edge` with fixed
///   direction-only base touch-point `offset ∈ {-1, 0, +1}^d`.
/// - No lifecycle enum on `Edge`: on the board = active; covered or absorbed = leaves the board.
/// - Time = Space 1-call coverage: covering 1 relation immediately covers an activation (at most 1 Call).
/// - Lifting happens strictly IN PLACE (pushing the covering Call frame onto that end's stack).
/// - Internal Edge Absorption: any active `Edge` whose both ends are covered by the same Call is
///   immediately removed from the board (never a self-edge) and returned as an `EdgeSnapshot` for
///   `HistoryRow.absorbed`.
/// - `stretch = covers.len().max(1)` lives ONLY on the Call `Activation`, never on edges or history.

use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

use crate::types::*;

/// One standing inference held on an open activation (R45).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Inference {
    pub target_neuron: NeuronId,
    pub target_phase: PhaseId,
    pub offset: Offset,
    pub strength: f64,
    pub estimate: f64,
    pub struck: bool,
}

/// Slot metadata saved on a child activation when covered by a Call,
/// so newly arriving temporal edges in later frames can build the child's full lifted stack.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct CoveredSlot {
    pub phase_id: PhaseId,
    pub lap: u32,
    pub step: u32,
    pub proportion: Option<f32>,
}

/// One activation on the board: either a base symbol or an interneuron Call (D8, D37).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Activation {
    pub id: ActId,
    pub neuron: NeuronId,
    pub kind: Kind,
    pub axes: Axes,
    /// Latest covered frame's spacetime position (matches `phase_id`, used for board retention D9 & connections D25).
    pub pos: Pos,
    /// Bounding box across all covered children (used for spatial reach in connections D25).
    pub lo: Pos,
    pub hi: Pos,
    pub opened_at: FrameNumber,
    pub reach_t: i32,
    pub strong: bool,
    /// Hierarchy height (`0` for base, `1 + max(child.height)` for Calls).
    pub height: u32,
    /// Current tip `phase_id` (`0` for base; monotonic `PhaseId` for Calls, disambiguating `R43` defs).
    pub phase_id: PhaseId,
    /// Which `FuncDef` index on `neuron.defs` fired this Call (`0` for base).
    pub def_idx: usize,
    /// Current tip `lap` (`0` for base, open threads, and closed shapes; `0, 1, 2, ...` for advancing cycles).
    pub lap: u32,
    /// Current tip `step` (`0..stretch - 1`).
    pub step: u32,
    /// Total covered steps across this Call's lifetime (`>= 1`; survives pruning of older covered children).
    pub stretch_count: u32,
    /// Ordered child `ActId`s covered by this Call (empty for base).
    pub covers: Vec<ActId>,
    /// Prior `(frame, phase_id, pos)` tips held by an in-place extended temporal Call on recent frames,
    /// so `connect_board` writes exact `(prev_phase -> next_phase)` transitions and reward attribution.
    pub past_tips: Vec<(FrameNumber, PhaseId, Pos)>,
    /// Covering parent Call `ActId` (`None` iff uncovered / on apex).
    pub covered_by: Option<ActId>,
    /// Covering parent Call's interneuron `NeuronId`.
    pub covered_by_neuron: Option<NeuronId>,
    /// Age (in frames) at which this activation was covered (`None` until covered).
    pub covered_at: Option<u32>,
    /// Slot of this activation inside its covering parent Call (for building lifted stacks on future frames).
    pub covered_slot: Option<CoveredSlot>,
    /// `RowSeq` of this activation's `HistoryRow` on its neuron (`None` until activated).
    pub row_seq: Option<RowSeq>,
    pub activated: bool,
    pub inferences: Vec<Inference>,
}

impl Activation {
    /// Total steps covered by this activation (`stretch_count.max(1)`).
    /// Owned ONLY by the Call activation on the board — never stored on edges or history.
    #[inline]
    pub fn stretch(&self) -> u32 {
        self.stretch_count.max(1)
    }

    #[inline]
    pub fn on_apex(&self) -> bool {
        self.covered_by.is_none()
    }

    /// Whether another activation at `other_pos` on spatial axis `d >= 1` falls within this activation's reach.
    #[inline]
    pub fn sees_spatial(&self, d: usize, other_coord: i32) -> bool {
        other_coord >= self.lo[d] - 1 && other_coord <= self.hi[d] + 1
    }
}

/// One frame in an active board `Edge`'s lifted stack (bottom = base activation -> top = active frontier).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct EdgeStackFrame {
    pub act: ActId,
    pub neuron: NeuronId,
    pub phase_id: PhaseId,
    pub lap: u32,
    pub step: u32,
    pub proportion: Option<f32>,
}

impl EdgeStackFrame {
    #[inline]
    pub fn to_snap(&self) -> SnapFrame {
        SnapFrame {
            neuron: self.neuron,
            phase_id: self.phase_id,
            lap: self.lap,
            step: self.step,
            proportion: self.proportion,
        }
    }
}

/// First-class active `Edge` on the `Board` (D34, D55).
///
/// Born once per adjacent base pair `{base_a, base_b}` with fixed direction-only `offset ∈ {-1, 0, +1}^d`.
/// Lifted in place as Calls cover its ends; leaves the board immediately when covered or absorbed.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Edge {
    pub id: EdgeId,
    pub base_a: ActId,
    pub base_b: ActId,
    pub offset: Offset,
    pub end_a: Vec<EdgeStackFrame>,
    pub end_b: Vec<EdgeStackFrame>,
}

impl Edge {
    #[inline]
    pub fn top_a(&self) -> &EdgeStackFrame {
        self.end_a.last().expect("Edge.end_a non-empty")
    }

    #[inline]
    pub fn top_b(&self) -> &EdgeStackFrame {
        self.end_b.last().expect("Edge.end_b non-empty")
    }

    /// Snapshot oriented as stored (`end_a -> end_b`, `+offset`).
    pub fn snapshot(&self) -> EdgeSnapshot {
        EdgeSnapshot {
            edge_id: self.id,
            offset: self.offset.clone(),
            end_a: self.end_a.iter().map(EdgeStackFrame::to_snap).collect(),
            end_b: self.end_b.iter().map(EdgeStackFrame::to_snap).collect(),
        }
    }

    /// Snapshot oriented outward from `act` (`end_a.top.act == act`).
    /// Returns `None` if neither top end is `act`.
    pub fn snapshot_from(&self, act: ActId) -> Option<EdgeSnapshot> {
        if self.top_a().act == act {
            Some(self.snapshot())
        } else if self.top_b().act == act {
            Some(self.snapshot().reversed())
        } else {
            None
        }
    }
}

/// Per-frame record retained on the board for retention pruning and reward attribution.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FrameRec {
    pub no: FrameNumber,
    pub acts: Vec<ActId>,
    pub base_acts: Vec<ActId>,
    pub rewards: Vec<Reward>,
    pub actions_ran: Vec<(ChannelId, ActId)>,
}

/// Spatial bucket for O(1) radius-1 base neighbor lookup per `(FrameNumber, Axes)`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct AxesBucket {
    /// If `axes.space().is_empty()`, all acts sit under `Pos::zero()`;
    /// otherwise keyed by `pos.spatial_only()`.
    by_spatial: FxHashMap<Pos, Vec<ActId>>,
}

/// Ephemeral active board spanning `S` frames (D9, D55).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Board {
    pub next_act_id: ActId,
    pub next_edge_id: EdgeId,
    pub activations: FxHashMap<ActId, Activation>,
    pub frames: VecDeque<FrameRec>,
    /// Active edges on the board (on the board = active; covered/absorbed = removed).
    pub edges: FxHashMap<EdgeId, Edge>,
    /// Chess-board uniqueness: `(canonical_base_a, canonical_base_b) -> EdgeId`.
    pub edge_by_base: FxHashMap<(ActId, ActId), EdgeId>,
    /// Active edges indexed by top-of-stack `ActId` on each end.
    pub edges_by_act: FxHashMap<ActId, Vec<EdgeId>>,
    /// Newly created activations awaiting batch activation.
    pub unactivated: Vec<ActId>,
    /// Base activations grouped by `(frame_no, axes)` for fast radius-1 neighbor spawning.
    base_grid: FxHashMap<(FrameNumber, Axes), AxesBucket>,
}

impl Board {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.activations.clear();
        self.frames.clear();
        self.edges.clear();
        self.edge_by_base.clear();
        self.edges_by_act.clear();
        self.unactivated.clear();
        self.base_grid.clear();
    }

    #[inline]
    pub fn act(&self, id: ActId) -> Option<&Activation> {
        self.activations.get(&id)
    }

    #[inline]
    pub fn act_mut(&mut self, id: ActId) -> Option<&mut Activation> {
        self.activations.get_mut(&id)
    }

    #[inline]
    pub fn edge(&self, id: EdgeId) -> Option<&Edge> {
        self.edges.get(&id)
    }

    /// Start a new frame record on the board.
    pub fn open_frame(&mut self, no: FrameNumber, rewards: Vec<Reward>) {
        self.frames.push_back(FrameRec {
            no,
            acts: Vec::new(),
            base_acts: Vec::new(),
            rewards,
            actions_ran: Vec::new(),
        });
    }

    /// Add a base activation to the current (latest) frame.
    pub fn add_base_activation(
        &mut self,
        neuron: NeuronId,
        kind: Kind,
        axes: Axes,
        pos: Pos,
        frame_no: FrameNumber,
        strong: bool,
        channel: Option<ChannelId>,
    ) -> ActId {
        let id = self.next_act_id;
        self.next_act_id += 1;
        let spatial = pos.spatial_only();
        let act = Activation {
            id,
            neuron,
            kind,
            axes: axes.clone(),
            lo: pos.clone(),
            hi: pos.clone(),
            pos,
            opened_at: frame_no,
            reach_t: 1,
            strong,
            height: 0,
            phase_id: 0,
            def_idx: 0,
            lap: 0,
            step: 0,
            stretch_count: 1,
            covers: Vec::new(),
            past_tips: Vec::new(),
            covered_by: None,
            covered_by_neuron: None,
            covered_at: None,
            covered_slot: None,
            row_seq: None,
            activated: false,
            inferences: Vec::new(),
        };
        self.activations.insert(id, act);
        self.unactivated.push(id);
        if let Some(fr) = self.frames.back_mut() {
            fr.acts.push(id);
            fr.base_acts.push(id);
            if kind == Kind::Action && strong {
                if let Some(ch) = channel {
                    fr.actions_ran.push((ch, id));
                }
            }
        }
        self.base_grid
            .entry((frame_no, axes))
            .or_default()
            .by_spatial
            .entry(spatial)
            .or_default()
            .push(id);
        id
    }

    /// Walk up a base activation's existing `covered_by` chain to construct its full lifted stack.
    pub fn build_stack_for_base(&self, base_id: ActId) -> Vec<EdgeStackFrame> {
        let mut stack = Vec::new();
        let Some(base) = self.activations.get(&base_id) else {
            return stack;
        };
        stack.push(EdgeStackFrame {
            act: base.id,
            neuron: base.neuron,
            phase_id: 0,
            lap: 0,
            step: 0,
            proportion: Some(0.0),
        });
        let mut cur_id = base_id;
        let mut depth = 0;
        while let Some(cur) = self.activations.get(&cur_id) {
            let Some(parent_id) = cur.covered_by else {
                break;
            };
            let Some(parent) = self.activations.get(&parent_id) else {
                break;
            };
            let slot = cur.covered_slot.unwrap_or(CoveredSlot {
                phase_id: parent.phase_id,
                lap: parent.lap,
                step: parent.step,
                proportion: None,
            });
            stack.push(EdgeStackFrame {
                act: parent.id,
                neuron: parent.neuron,
                phase_id: slot.phase_id,
                lap: slot.lap,
                step: slot.step,
                proportion: slot.proportion,
            });
            cur_id = parent_id;
            depth += 1;
            if depth >= MAX_CALL_DEPTH {
                break;
            }
        }
        stack
    }

    /// Spawn canonical direction-only base edges (`offset ∈ {-1, 0, +1}^d`) for all base activations
    /// of `frame_no`, linking them to adjacent base activations on `frame_no` and `frame_no - 1`.
    ///
    /// Returns the list of newly spawned `(EdgeId, touched_prior_top_act)` pairs so live `HistoryRow`s
    /// of already-activated older activations can append the newly arrived edge (D18).
    pub fn spawn_base_edges(
        &mut self,
        frame_no: FrameNumber,
        policy: &Policy,
    ) -> Vec<(EdgeId, ActId)> {
        let new_bases: Vec<ActId> = match self.frames.back() {
            Some(fr) if fr.no == frame_no => fr.base_acts.clone(),
            _ => return Vec::new(),
        };
        if new_bases.is_empty() {
            return Vec::new();
        }
        // Collect candidate `(frame, axes)` buckets on `frame_no` and `frame_no - 1`
        let target_keys: Vec<(FrameNumber, Axes)> = self
            .base_grid
            .keys()
            .filter(|(f, _)| *f == frame_no || *f == frame_no - 1)
            .cloned()
            .collect();

        let mut candidate_pairs: Vec<(ActId, ActId)> = Vec::new();
        for &b_id in &new_bases {
            let (b_axes, b_pos, b_kind) = {
                let b = &self.activations[&b_id];
                (b.axes.clone(), b.pos.clone(), b.kind)
            };
            for (cand_frame, cand_axes) in &target_keys {
                let Some(bucket) = self.base_grid.get(&(*cand_frame, cand_axes.clone())) else {
                    continue;
                };
                if *cand_axes == b_axes && !b_axes.space().is_empty() && b_axes.space().len() <= 3 {
                    // Fast O(3^d) spatial grid probe!
                    let sp_axes = b_axes.space();
                    let mut offsets = vec![Pos::zero()];
                    for &d in sp_axes {
                        let base_v = b_pos[d];
                        let mut next = Vec::with_capacity(offsets.len() * 3);
                        for o in &offsets {
                            for delta in -1..=1 {
                                next.push(o.with(d, base_v + delta));
                            }
                        }
                        offsets = next;
                    }
                    for sp_key in offsets {
                        if let Some(ids) = bucket.by_spatial.get(&sp_key) {
                            for &a_id in ids {
                                if a_id == b_id {
                                    continue;
                                }
                                let a_kind = self.activations[&a_id].kind;
                                if !policy.past[b_kind as usize][a_kind as usize]
                                    && !policy.past[a_kind as usize][b_kind as usize]
                                {
                                    continue;
                                }
                                candidate_pairs.push((a_id, b_id));
                            }
                        }
                    }
                } else {
                    // Time-only or cross-axes check (shared axes must differ by <= 1)
                    for ids in bucket.by_spatial.values() {
                        for &a_id in ids {
                            if a_id == b_id {
                                continue;
                            }
                            let a = &self.activations[&a_id];
                            if !policy.past[b_kind as usize][a.kind as usize]
                                && !policy.past[a.kind as usize][b_kind as usize]
                            {
                                continue;
                            }
                            let mut ok = (b_pos[0] - a.pos[0]).abs() <= 1;
                            if ok {
                                for &d in b_axes.space() {
                                    if a.axes.has(d) && (b_pos[d] - a.pos[d]).abs() > 1 {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            if ok {
                                candidate_pairs.push((a_id, b_id));
                            }
                        }
                    }
                }
            }
        }

        let mut prior_notifies = Vec::new();
        for (x_id, y_id) in candidate_pairs {
            // Canonical ordering (Edge Case 3): earlier t, then smaller spatial pos, then smaller neuron, then id
            let (base_a, base_b) = {
                let x = &self.activations[&x_id];
                let y = &self.activations[&y_id];
                let ord = x.pos[0]
                    .cmp(&y.pos[0])
                    .then_with(|| x.pos.compare_space(&y.pos))
                    .then_with(|| x.neuron.cmp(&y.neuron))
                    .then_with(|| x.id.cmp(&y.id));
                if ord == std::cmp::Ordering::Less {
                    (x_id, y_id)
                } else {
                    (y_id, x_id)
                }
            };
            if self.edge_by_base.contains_key(&(base_a, base_b)) {
                continue;
            }
            // Compute direction-only offset over shared activation dimensions
            let offset = {
                let a = &self.activations[&base_a];
                let b = &self.activations[&base_b];
                let dims = a.axes.count().max(b.axes.count());
                Pos::make(dims, |d| {
                    if d == 0 || (a.axes.has(d) && b.axes.has(d)) {
                        b.pos[d] - a.pos[d]
                    } else {
                        0
                    }
                })
            };
            let end_a = self.build_stack_for_base(base_a);
            let end_b = self.build_stack_for_base(base_b);
            let top_a_act = end_a.last().unwrap().act;
            let top_b_act = end_b.last().unwrap().act;
            // Never spawn a self-edge if both bases already sit under the exact same top Call
            if top_a_act == top_b_act {
                continue;
            }
            let eid = self.next_edge_id;
            self.next_edge_id += 1;
            let edge = Edge { id: eid, base_a, base_b, offset, end_a, end_b };
            self.edges.insert(eid, edge);
            self.edge_by_base.insert((base_a, base_b), eid);
            self.edges_by_act.entry(top_a_act).or_default().push(eid);
            self.edges_by_act.entry(top_b_act).or_default().push(eid);

            if self.activations[&top_a_act].activated {
                prior_notifies.push((eid, top_a_act));
            }
            if self.activations[&top_b_act].activated {
                prior_notifies.push((eid, top_b_act));
            }
        }
        prior_notifies
    }

    /// Remove an active edge cleanly from all board maps.
    pub fn remove_edge(&mut self, eid: EdgeId) -> Option<Edge> {
        let edge = self.edges.remove(&eid)?;
        self.edge_by_base.remove(&(edge.base_a, edge.base_b));
        let top_a = edge.top_a().act;
        let top_b = edge.top_b().act;
        if let Some(list) = self.edges_by_act.get_mut(&top_a) {
            list.retain(|&id| id != eid);
        }
        if let Some(list) = self.edges_by_act.get_mut(&top_b) {
            list.retain(|&id| id != eid);
        }
        Some(edge)
    }

    /// Create a brand-new Call covering `covered_slots` and `matched_edges`, absorbing all remaining
    /// internal active edges between covered activations into `absorbed`, and lifting all outside active
    /// edges onto the new Call **in place** (D24, D55).
    ///
    /// Returns `(call_act_id, absorbed_snapshots, newly_lifted_other_ends)` where `newly_lifted_other_ends`
    /// is `(EdgeId, other_top_act)` for any already-activated peer activation whose edge was lifted.
    pub fn cover_new_call(
        &mut self,
        neuron: NeuronId,
        def_idx: usize,
        frame_no: FrameNumber,
        is_temporal: bool,
        covered_slots: &[(ActId, PhaseId, u32 /* lap */)],
        matched_edges: &[EdgeId],
    ) -> (ActId, Vec<EdgeSnapshot>, Vec<(EdgeId, ActId)>) {
        // Compute stretch, axes, bounding box, tip pos/phase/lap, height, strength, reach_t
        let stretch = covered_slots.len().max(1) as u32;
        let mut axes = Axes::time();
        let mut lo = Pos::zero();
        let mut hi = Pos::zero();
        let mut min_t = i32::MAX;
        let mut max_t = i32::MIN;
        let mut strong = false;
        let mut max_child_height = 0u32;
        // Tip is the slot with the latest time (and on a tie, the last slot in `covered_slots`),
        // guaranteeing `call_act.pos` is ALWAYS the exact position of `call_act.phase_id`.
        let mut tip_idx = covered_slots.len().saturating_sub(1);
        let mut tip_t = i32::MIN;
        for (idx, &(cid, _, _)) in covered_slots.iter().enumerate() {
            let c = &self.activations[&cid];
            axes = axes.union(&c.axes);
            if idx == 0 {
                lo = c.lo.clone();
                hi = c.hi.clone();
            } else {
                let dlen = lo.len().max(c.lo.len()).max(hi.len()).max(c.hi.len());
                lo = Pos::make(dlen, |d| lo[d].min(c.lo[d]));
                hi = Pos::make(dlen, |d| hi[d].max(c.hi[d]));
            }
            if c.pos[0] >= tip_t {
                tip_t = c.pos[0];
                tip_idx = idx;
            }
            min_t = min_t.min(c.pos[0]);
            max_t = max_t.max(c.pos[0]);
            strong |= c.strong;
            max_child_height = max_child_height.max(c.height);
        }
        let reach_t = (max_t - min_t + 1).max(1);
        let (tip_cid, tip_phase, tip_lap) = covered_slots[tip_idx];
        let tip_pos = self.activations[&tip_cid].pos.clone();
        let tip_step = tip_idx as u32;

        let call_id = self.next_act_id;
        self.next_act_id += 1;

        let tip_frame = tip_pos[0] as FrameNumber;
        let call_act = Activation {
            id: call_id,
            neuron,
            kind: Kind::Inter,
            axes,
            pos: tip_pos,
            lo,
            hi,
            opened_at: frame_no,
            reach_t,
            strong,
            height: max_child_height + 1,
            phase_id: tip_phase,
            def_idx,
            lap: tip_lap,
            step: tip_step,
            stretch_count: stretch,
            covers: covered_slots.iter().map(|&(c, _, _)| c).collect(),
            past_tips: Vec::new(),
            covered_by: None,
            covered_by_neuron: None,
            covered_at: None,
            covered_slot: None,
            row_seq: None,
            activated: false,
            inferences: Vec::new(),
        };
        self.activations.insert(call_id, call_act);
        self.unactivated.push(call_id);
        if let Some(fr) = self.frames.iter_mut().rev().find(|f| f.no == tip_frame) {
            fr.acts.push(call_id);
        } else if let Some(fr) = self.frames.back_mut() {
            fr.acts.push(call_id);
        }

        // 1. Remove matched edges from the active board
        for &eid in matched_edges {
            self.remove_edge(eid);
        }

        // 2. Mark all covered activations covered immediately (1-to-1) and compute each slot
        let mut slot_by_act: FxHashMap<ActId, CoveredSlot> = FxHashMap::default();
        for (step_idx, &(cid, phase_id, lap)) in covered_slots.iter().enumerate() {
            let step = step_idx as u32;
            let proportion = if is_temporal {
                None
            } else if stretch <= 1 {
                Some(0.0)
            } else {
                Some(step as f32 / (stretch - 1) as f32)
            };
            let slot = CoveredSlot { phase_id, lap, step, proportion };
            slot_by_act.insert(cid, slot);
            if let Some(child) = self.activations.get_mut(&cid) {
                let age = (frame_no - child.pos[0] as i64).max(0) as u32;
                child.covered_by = Some(call_id);
                child.covered_by_neuron = Some(neuron);
                child.covered_at = Some(age);
                child.covered_slot = Some(slot);
            }
        }

        // 3. Collect all remaining active edges touching any covered child:
        //    - both ends covered by this Call -> ABSORB (remove from board, snapshot into `absorbed`)
        //    - one end covered -> LIFT IN PLACE (push Call frame onto that end's stack)
        let mut touching: FxHashSet<EdgeId> = FxHashSet::default();
        for &(cid, _, _) in covered_slots {
            if let Some(list) = self.edges_by_act.remove(&cid) {
                touching.extend(list);
            }
        }
        let mut absorbed = Vec::new();
        let mut lifted_peers: Vec<(EdgeId, ActId)> = Vec::new();
        for eid in touching {
            let Some(edge) = self.edges.get_mut(&eid) else {
                continue;
            };
            let a_slot = slot_by_act.get(&edge.top_a().act).copied();
            let b_slot = slot_by_act.get(&edge.top_b().act).copied();
            match (a_slot, b_slot) {
                (Some(sa), Some(sb)) => {
                    // Both ends covered by this Call -> absorb off the board and snapshot!
                    edge.end_a.push(EdgeStackFrame {
                        act: call_id,
                        neuron,
                        phase_id: sa.phase_id,
                        lap: sa.lap,
                        step: sa.step,
                        proportion: sa.proportion,
                    });
                    edge.end_b.push(EdgeStackFrame {
                        act: call_id,
                        neuron,
                        phase_id: sb.phase_id,
                        lap: sb.lap,
                        step: sb.step,
                        proportion: sb.proportion,
                    });
                    let snap = edge.snapshot();
                    absorbed.push(snap);
                    // Clean up board maps
                    let (ba, bb) = (edge.base_a, edge.base_b);
                    self.edges.remove(&eid);
                    self.edge_by_base.remove(&(ba, bb));
                }
                (Some(sa), None) => {
                    let other_act = edge.top_b().act;
                    edge.end_a.push(EdgeStackFrame {
                        act: call_id,
                        neuron,
                        phase_id: sa.phase_id,
                        lap: sa.lap,
                        step: sa.step,
                        proportion: sa.proportion,
                    });
                    self.edges_by_act.entry(call_id).or_default().push(eid);
                    if self.activations.get(&other_act).map_or(false, |a| a.activated) {
                        lifted_peers.push((eid, other_act));
                    }
                }
                (None, Some(sb)) => {
                    let other_act = edge.top_a().act;
                    edge.end_b.push(EdgeStackFrame {
                        act: call_id,
                        neuron,
                        phase_id: sb.phase_id,
                        lap: sb.lap,
                        step: sb.step,
                        proportion: sb.proportion,
                    });
                    self.edges_by_act.entry(call_id).or_default().push(eid);
                    if self.activations.get(&other_act).map_or(false, |a| a.activated) {
                        lifted_peers.push((eid, other_act));
                    }
                }
                (None, None) => {}
            }
        }
        (call_id, absorbed, lifted_peers)
    }

    /// Extend an existing live Call `call_id` in place with newly covered activations & matched edges
    /// (Self-Stripping temporal extension, D34/D53).
    ///
    /// Returns any newly absorbed internal edges (connecting `call_id` or new activations to each other).
    pub fn extend_live_call(
        &mut self,
        call_id: ActId,
        frame_no: FrameNumber,
        new_slots: &[(ActId, PhaseId, u32 /* lap */)],
        matched_edges: &[EdgeId],
    ) -> (Vec<EdgeSnapshot>, Vec<(EdgeId, ActId)>) {
        let (call_neuron, base_step, old_frame) = {
            let c = &self.activations[&call_id];
            (c.neuron, c.stretch_count, c.pos[0] as FrameNumber)
        };
        // 1. Remove matched edges
        for &eid in matched_edges {
            self.remove_edge(eid);
        }
        // 2. Mark new children covered and append to call.covers
        let mut slot_by_act: FxHashMap<ActId, CoveredSlot> = FxHashMap::default();
        let mut lo = self.activations[&call_id].lo.clone();
        let mut hi = self.activations[&call_id].hi.clone();
        let mut extra_axes = self.activations[&call_id].axes.clone();
        let mut any_strong = self.activations[&call_id].strong;
        let mut max_h = self.activations[&call_id].height;
        let mut tip_new: Option<(Pos, PhaseId, u32, u32)> = None;
        for (k, &(cid, phase_id, lap)) in new_slots.iter().enumerate() {
            let step = base_step + k as u32;
            let slot = CoveredSlot { phase_id, lap, step, proportion: None };
            slot_by_act.insert(cid, slot);
            if let Some(child) = self.activations.get_mut(&cid) {
                let age = (frame_no - child.pos[0] as i64).max(0) as u32;
                child.covered_by = Some(call_id);
                child.covered_by_neuron = Some(call_neuron);
                child.covered_at = Some(age);
                child.covered_slot = Some(slot);
                let dlen = lo.len().max(child.lo.len()).max(hi.len()).max(child.hi.len());
                lo = Pos::make(dlen, |d| lo[d].min(child.lo[d]));
                hi = Pos::make(dlen, |d| hi[d].max(child.hi[d]));
                if tip_new.as_ref().map_or(true, |(p, _, _, _)| child.pos[0] >= p[0]) {
                    tip_new = Some((child.pos.clone(), phase_id, lap, step));
                }
                extra_axes = extra_axes.union(&child.axes);
                any_strong |= child.strong;
                max_h = max_h.max(child.height + 1);
            }
        }
        let mut moved_frame = false;
        if let Some(call) = self.activations.get_mut(&call_id) {
            if (call.pos[0] as FrameNumber) < frame_no {
                call.past_tips.push((call.pos[0] as FrameNumber, call.phase_id, call.pos.clone()));
            }
            for &(cid, _, _) in new_slots {
                call.covers.push(cid);
            }
            call.stretch_count += new_slots.len() as u32;
            if let Some((tip_pos, tip_phase, tip_lap, tip_step)) = tip_new {
                if (tip_pos[0] as FrameNumber) > old_frame {
                    moved_frame = true;
                }
                call.pos = tip_pos;
                call.phase_id = tip_phase;
                call.lap = tip_lap;
                call.step = tip_step;
            }
            call.lo = lo;
            call.hi = hi;
            call.axes = extra_axes;
            call.strong = any_strong;
            call.height = max_h;
        }
        // Keep the live Call listed in its current tip frame's FrameRec so it stands on the current apex
        // and never ages off prematurely when its original creation frame leaves the board.
        if moved_frame {
            for fr in self.frames.iter_mut() {
                if fr.no == old_frame {
                    fr.acts.retain(|&id| id != call_id);
                }
            }
            if let Some(fr) = self.frames.back_mut() {
                if !fr.acts.contains(&call_id) {
                    fr.acts.push(call_id);
                }
            }
        }
        // 3. Lift/absorb remaining edges touching the new children
        let mut touching: FxHashSet<EdgeId> = FxHashSet::default();
        for &(cid, _, _) in new_slots {
            if let Some(list) = self.edges_by_act.remove(&cid) {
                touching.extend(list);
            }
        }
        let mut absorbed = Vec::new();
        let mut lifted_peers: Vec<(EdgeId, ActId)> = Vec::new();
        for eid in touching {
            let Some(edge) = self.edges.get_mut(&eid) else {
                continue;
            };
            let top_a = edge.top_a().act;
            let top_b = edge.top_b().act;
            let a_new = slot_by_act.get(&top_a).copied();
            let b_new = slot_by_act.get(&top_b).copied();
            let a_already = top_a == call_id;
            let b_already = top_b == call_id;

            let a_in = a_new.is_some() || a_already;
            let b_in = b_new.is_some() || b_already;

            if a_in && b_in {
                if let Some(sa) = a_new {
                    edge.end_a.push(EdgeStackFrame {
                        act: call_id,
                        neuron: call_neuron,
                        phase_id: sa.phase_id,
                        lap: sa.lap,
                        step: sa.step,
                        proportion: sa.proportion,
                    });
                }
                if let Some(sb) = b_new {
                    edge.end_b.push(EdgeStackFrame {
                        act: call_id,
                        neuron: call_neuron,
                        phase_id: sb.phase_id,
                        lap: sb.lap,
                        step: sb.step,
                        proportion: sb.proportion,
                    });
                }
                let snap = edge.snapshot();
                absorbed.push(snap);
                let (ba, bb) = (edge.base_a, edge.base_b);
                self.edges.remove(&eid);
                self.edge_by_base.remove(&(ba, bb));
                if let Some(list) = self.edges_by_act.get_mut(&call_id) {
                    list.retain(|&id| id != eid);
                }
            } else if let Some(sa) = a_new {
                let other_act = top_b;
                edge.end_a.push(EdgeStackFrame {
                    act: call_id,
                    neuron: call_neuron,
                    phase_id: sa.phase_id,
                    lap: sa.lap,
                    step: sa.step,
                    proportion: sa.proportion,
                });
                self.edges_by_act.entry(call_id).or_default().push(eid);
                if self.activations.get(&other_act).map_or(false, |a| a.activated) {
                    lifted_peers.push((eid, other_act));
                }
                if self.activations.get(&call_id).map_or(false, |a| a.activated) {
                    lifted_peers.push((eid, call_id));
                }
            } else if let Some(sb) = b_new {
                let other_act = top_a;
                edge.end_b.push(EdgeStackFrame {
                    act: call_id,
                    neuron: call_neuron,
                    phase_id: sb.phase_id,
                    lap: sb.lap,
                    step: sb.step,
                    proportion: sb.proportion,
                });
                self.edges_by_act.entry(call_id).or_default().push(eid);
                if self.activations.get(&other_act).map_or(false, |a| a.activated) {
                    lifted_peers.push((eid, other_act));
                }
                if self.activations.get(&call_id).map_or(false, |a| a.activated) {
                    lifted_peers.push((eid, call_id));
                }
            }
        }
        (absorbed, lifted_peers)
    }

    /// Prune frames strictly older than `min_frame`, removing their activations and any edges whose
    /// base activations belonged to a pruned frame (D9).
    pub fn prune_before(&mut self, min_frame: FrameNumber) {
        let mut dead_acts: FxHashSet<ActId> = FxHashSet::default();
        while self.frames.front().map_or(false, |f| f.no < min_frame) {
            if let Some(fr) = self.frames.pop_front() {
                for aid in fr.acts {
                    // Keep any live temporal call whose latest covered activation is still >= min_frame
                    if let Some(a) = self.activations.get(&aid) {
                        if (a.pos[0] as FrameNumber) >= min_frame {
                            continue;
                        }
                    }
                    dead_acts.insert(aid);
                }
            }
        }
        if dead_acts.is_empty() {
            return;
        }
        self.base_grid.retain(|(f, _), _| *f >= min_frame);
        let dead_edges: Vec<EdgeId> = self
            .edges
            .values()
            .filter(|e| {
                dead_acts.contains(&e.base_a)
                    || dead_acts.contains(&e.base_b)
                    || dead_acts.contains(&e.top_a().act)
                    || dead_acts.contains(&e.top_b().act)
            })
            .map(|e| e.id)
            .collect();
        for eid in dead_edges {
            self.remove_edge(eid);
        }
        for aid in &dead_acts {
            self.activations.remove(aid);
            self.edges_by_act.remove(aid);
        }
        // Trim pruned child IDs and aged-off past tips on surviving live Calls
        for act in self.activations.values_mut() {
            if !act.covers.is_empty() {
                act.covers.retain(|cid| !dead_acts.contains(cid));
            }
            if !act.past_tips.is_empty() {
                act.past_tips.retain(|(t, _, _)| *t >= min_frame);
            }
        }
    }

    /// Rebuild `base_grid` from restored `frames` and `activations` (used by `backup::load_context`).
    pub fn rebuild_base_grid(&mut self) {
        self.base_grid.clear();
        for fr in &self.frames {
            for &aid in &fr.base_acts {
                if let Some(a) = self.activations.get(&aid) {
                    let spatial = a.pos.spatial_only();
                    self.base_grid
                        .entry((fr.no, a.axes.clone()))
                        .or_default()
                        .by_spatial
                        .entry(spatial)
                        .or_default()
                        .push(aid);
                }
            }
        }
    }
}
