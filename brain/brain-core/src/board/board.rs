use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

use crate::board::{Activation, ActivationState, Edge, Frame, LiveExtension, PositionIndex};
use crate::core::{ActivationDimensions, EdgeSnapshot, Offset, Policy, Position};
use crate::types::*;

/// Ephemeral working memory spanning the declared board window `(T, X, Y, …)` (D9, D55).
///
/// Only two primary things live on the board:
/// - `activations`: base leaves and covering interneuron Calls (a forest of trees whose roots are the apex).
/// - `edges`: active radius-1 links between adjacent base leaves sitting under different apex trees.
///
/// Everything below (`frames`, `edge_by_base`, `edges_by_act`, `unactivated`, `position_indexes`) is an index.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Board {
    // ── Window geometry & policy ─────────────────────────────────────────────
    /// Board size (number of points, `>= 1`) per activation dimension: `T` frames for time, extent for each spatial dimension.
    #[serde(default)]
    pub size: Vec<i32>,
    /// Cumulative origin of the sliding board: the current frame in time, the summed sensor shift in space.
    #[serde(default)]
    pub origin: Position,
    /// Neighborhood policy governing which base neuron kinds may form edges (D50).
    policy: Policy,

    // ── ID counters ──────────────────────────────────────────────────────────
    /// Monotonic ID allocators for newly created activations and edges.
    pub next_act_id: ActivationId,
    pub next_edge_id: EdgeId,

    // ── Primary state ────────────────────────────────────────────────────────
    /// All live activations on the board (base leaves and interneuron Calls).
    pub activations: FxHashMap<ActivationId, Activation>,
    /// Active edges on the board (on the board = active; covered/absorbed = removed).
    pub edges: FxHashMap<EdgeId, Edge>,

    // ── Indexes over activations and edges ───────────────────────────────────
    /// Recent frame records in chronological order, used for listing, reward attribution, and pruning.
    pub frames: VecDeque<Frame>,
    /// Chess-board uniqueness: `(canonical_base_a, canonical_base_b) -> EdgeId`.
    pub edge_by_base: FxHashMap<(ActivationId, ActivationId), EdgeId>,
    /// Active edges indexed by the top-of-stack `ActivationId` on each end.
    pub edges_by_act: FxHashMap<ActivationId, Vec<EdgeId>>,
    /// Newly created activations awaiting wave batch activation into their neurons' histories.
    pub unactivated: Vec<ActivationId>,
    /// Per-frame spatial trie indexing base activations by position for radius-1 neighbor lookup.
    position_indexes: FxHashMap<FrameNumber, PositionIndex>,
}

impl Board {
    // ══════════════════════════════════════════════════════════════════════════
    // 0. Setup
    // ══════════════════════════════════════════════════════════════════════════

    /// Create a fresh board with the declared size (`>= 1`) per activation dimension (index `0` is time `T`) and policy.
    pub fn new(size: Vec<i32>, policy: Policy) -> Self {
        assert!(!size.is_empty(), "board must have at least the time dimension");
        assert!(size.iter().all(|&s| s >= 1), "board size must be >= 1 in every activation dimension");
        let dim_count = size.len();
        Board {
            size,
            origin: Position::zeros(dim_count),
            policy,
            next_act_id: 0,
            next_edge_id: 0,
            activations: FxHashMap::default(),
            edges: FxHashMap::default(),
            frames: VecDeque::new(),
            edge_by_base: FxHashMap::default(),
            edges_by_act: FxHashMap::default(),
            unactivated: Vec::new(),
            position_indexes: FxHashMap::default(),
        }
    }

    // ══════════════════════════════════════════════════════════════════════════
    // 1. Slide the board window
    // ══════════════════════════════════════════════════════════════════════════

    /// Slide the board by one frame's coordinate shift (D9).
    /// Live activations keep their coordinates and the origin moves, so every relative offset is unchanged.
    pub fn shift(&mut self, frame_no: FrameNumber, shift: &Offset) {
        assert!(shift.len() <= self.size.len(), "shift has more dimensions than the board");
        self.origin = self.origin.plus_offset(shift).with(0, frame_no as i32);
    }

    // ══════════════════════════════════════════════════════════════════════════
    // 2. Start frame & admit base activations
    // ══════════════════════════════════════════════════════════════════════════

    /// Start a new frame record and its empty spatial position index on the board.
    pub fn start_frame(&mut self, no: FrameNumber, rewards: Vec<Reward>) {
        self.frames.push_back(Frame {
            no,
            events: Vec::new(),
            actions: Vec::new(),
            inferred_events: Vec::new(),
            inferred_actions: Vec::new(),
            calls: Vec::new(),
            rewards,
        });
        self.position_indexes.insert(no, PositionIndex::new(self.size.len()));
    }

    /// Add a base activation to the current (latest) frame and wire its radius-1 edges to existing neighbors
    /// on frames `t - 1` and `t`.
    ///
    /// Returns `None` if `pos` falls outside the board (D9); otherwise returns `Some(prior_notifies)` listing
    /// every `(EdgeId, prior_top_act)` where a new edge touched an already-activated prior-frame activation (D18).
    pub fn add_base_activation(
        &mut self,
        neuron: NeuronId,
        kind: NeuronKind,
        activation_dimensions: ActivationDimensions,
        pos: Position,
        strong: bool,
    ) -> Option<Vec<(EdgeId, ActivationId)>> {
        debug_assert!(kind != NeuronKind::Inter, "add_base_activation expects Event or Action");
        let frame_no = self
            .frames
            .back()
            .expect("start_frame must be called before add_base_activation")
            .no;

        // Reject activations that fall outside the current sliding board window.
        if !self.is_inside(&activation_dimensions, &pos, &pos) {
            return None;
        }

        // Allocate a leaf activation: single point (`lo == hi == pos`), height 0, uncovered, not yet logged to history.
        let id = self.next_act_id;
        self.next_act_id += 1;
        let act = Activation {
            id,
            neuron,
            kind,
            activation_dimensions: activation_dimensions.clone(),
            lo: pos.clone(),
            hi: pos.clone(),
            pos: pos.clone(),
            opened_at: frame_no,
            strong,
            height: 0,
            phase_id: 0,
            lap: 0,
            step: 0,
            stretch_count: 1,
            covers: Vec::new(),
            past_tips: Vec::new(),
            covered_by: None,
            covered_at: None,
            covered_frame: None,
            row_seq: None,
            activated: false,
        };

        // Store in primary board state and queue for Pass 1 wave batch activation.
        self.activations.insert(id, act);
        self.unactivated.push(id);

        // File into the current frame's bucket by kind (event/action) and strength (reported vs inferred).
        let fr = self.frames.back_mut().expect("current frame must exist");
        match (kind, strong) {
            (NeuronKind::Event, true) => fr.events.push(id),
            (NeuronKind::Action, true) => fr.actions.push(id),
            (NeuronKind::Event, false) => fr.inferred_events.push(id),
            (NeuronKind::Action, false) => fr.inferred_actions.push(id),
            (NeuronKind::Inter, _) => fr.calls.push(id),
        }

        // Wire radius-1 edges to all adjacent activations already on frames `t - 1` and `t` before indexing `id`.
        let prior_notifies = self.spawn_edges_for_base(id, frame_no, kind, &pos);

        // Index in `position_indexes` so later activations on frames `t` and `t + 1` find this activation.
        let dim_count = self.size.len();
        self.position_indexes
            .get_mut(&frame_no)
            .expect("position_index missing")
            .insert(&pos, dim_count, id);
        Some(prior_notifies)
    }

    /// Whether the bounds `lo..=hi` of an activation still meet the board (D9).
    fn is_inside(&self, activation_dimensions: &ActivationDimensions, lo: &Position, hi: &Position) -> bool {
        // Time: the board holds the last `T` frames.
        let t = self.size[0];
        if hi[0] < self.origin[0] - (t - 1) {
            return false;
        }

        // Space: every declared spatial activation dimension holds `[origin, origin + size)`.
        for &d in activation_dimensions.space() {
            let size = self.size[d];
            let from = self.origin[d];
            if hi[d] < from || lo[d] >= from + size {
                return false;
            }
        }
        true
    }

    /// Spawn canonical base edges between newly added `id` and every already-present neighbor on `t - 1` and `t`.
    fn spawn_edges_for_base(
        &mut self,
        id: ActivationId,
        frame_no: FrameNumber,
        kind: NeuronKind,
        pos: &Position,
    ) -> Vec<(EdgeId, ActivationId)> {

        // Skip immediately if `policy.past` forbids edges for this kind (e.g. actions under `eventsToActions`).
        if !self.policy.allows_any_past_neighbor(kind) {
            return Vec::new();
        }

        // Find every already-present adjacent base activation on frames `t - 1` and `t`.
        let neighbors = self.find_neighbors(frame_no, kind, pos);

        // Insert a canonical edge for each neighbor and collect notifications for already-activated prior ends.
        let mut prior_notifies = Vec::new();
        for neighbor_id in neighbors {
            self.insert_base_edge(neighbor_id, id, &mut prior_notifies);
        }
        prior_notifies
    }

    /// Find all already-present base activations on frames `t - 1` and `t` adjacent to `pos` under `D5`.
    fn find_neighbors(&self, frame_no: FrameNumber, kind: NeuronKind, pos: &Position) -> Vec<ActivationId> {

        // Gather radius-1 spatial neighbors from frame `t - 1` (if on the board) and earlier entries of frame `t`.
        let mut neighbors = Vec::new();
        if let Some(prev) = self.position_indexes.get(&(frame_no - 1)) {
            prev.collect_neighbors(pos, &mut neighbors);
        }
        let curr = self.position_indexes.get(&frame_no).expect("position_index missing");
        curr.collect_neighbors(pos, &mut neighbors);

        // Keep only neighbors permitted by `policy.past`.
        neighbors.retain(|a_id| self.policy.allows_past_neighbors(self.activations[a_id].kind, kind));
        neighbors
    }

    /// Insert one canonical base edge if unique and non-self, appending any prior-end notification to `prior_notifies` (D18).
    fn insert_base_edge(
        &mut self,
        x_id: ActivationId,
        y_id: ActivationId,
        prior_notifies: &mut Vec<(EdgeId, ActivationId)>,
    ) {

        // Orient canonically (D6) and enforce chess-board uniqueness per `(base_a, base_b)` pair.
        let (base_a, base_b) = self.orient_pair(x_id, y_id);
        if self.edge_by_base.contains_key(&(base_a, base_b)) {
            return;
        }

        // Compute direction-only offset and lift each end through any covering Calls standing over it.
        let offset = self.activations[&base_b].pos.minus(&self.activations[&base_a].pos);
        let end_a = self.build_stack_for_base(base_a);
        let end_b = self.build_stack_for_base(base_b);
        let top_a_act = end_a.last().unwrap().activation_id;
        let top_b_act = end_b.last().unwrap().activation_id;

        // Never spawn a self-edge if both bases already sit under the exact same top Call.
        if top_a_act == top_b_act {
            return;
        }

        // Allocate the edge and register it in primary state and both lookup indexes.
        let eid = self.next_edge_id;
        self.next_edge_id += 1;
        let edge = Edge { id: eid, base_a, base_b, offset, end_a, end_b };
        self.edges.insert(eid, edge);
        self.edge_by_base.insert((base_a, base_b), eid);
        self.edges_by_act.entry(top_a_act).or_default().push(eid);
        self.edges_by_act.entry(top_b_act).or_default().push(eid);

        // Notify any already-activated top end so Pass 1 appends this edge to its live `Observation`.
        if self.activations[&top_a_act].activated {
            prior_notifies.push((eid, top_a_act));
        }
        if self.activations[&top_b_act].activated {
            prior_notifies.push((eid, top_b_act));
        }
    }

    /// Canonical edge orientation (D6): earlier time, then smaller spatial pos, then smaller neuron, then smaller id.
    fn orient_pair(&self, x_id: ActivationId, y_id: ActivationId) -> (ActivationId, ActivationId) {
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
    }

    /// Walk up a base activation's existing `covered_by` chain to construct its full lifted stack.
    fn build_stack_for_base(&self, base_id: ActivationId) -> Vec<ActivationState> {
        let mut stack = Vec::new();
        let Some(base) = self.activations.get(&base_id) else {
            return stack;
        };

        // Bottom of every edge stack is always the base activation itself (`phase 0, lap 0, step 0`).
        stack.push(ActivationState {
            activation_id: base.id,
            neuron_id: base.neuron,
            phase_id: 0,
            lap: 0,
            step: 0,
        });

        // Climb the 1-to-1 `covered_by` chain up to the current apex Call (bounded by `MAX_CALL_DEPTH`).
        let mut cur_id = base_id;
        let mut depth = 0;
        while let Some(cur) = self.activations.get(&cur_id) {
            let Some(parent_state) = cur.covered_by else {
                break;
            };
            if !self.activations.contains_key(&parent_state.activation_id) {
                break;
            }
            stack.push(parent_state);
            cur_id = parent_state.activation_id;
            depth += 1;
            if depth >= MAX_CALL_DEPTH {
                break;
            }
        }
        stack
    }

    // ══════════════════════════════════════════════════════════════════════════
    // 4. Grow & rewrite Call trees (Pass 1 & Pass 2)
    // ══════════════════════════════════════════════════════════════════════════

    /// Create a brand-new Call covering `covered_slots` and `matched_edges`, absorbing all remaining
    /// internal active edges between covered activations into `absorbed`, and lifting all outside active
    /// edges onto the new Call **in place** (D24, D55).
    ///
    /// Returns `(call_act_id, absorbed_snapshots, newly_lifted_other_ends)` where `newly_lifted_other_ends`
    /// is `(EdgeId, other_top_act)` for any already-activated peer activation whose edge was lifted.
    pub fn cover_new_call(
        &mut self,
        neuron: NeuronId,
        frame_no: FrameNumber,
        covered_slots: &[(ActivationId, PhaseId, u32 /* lap */)],
        matched_edges: &[EdgeId],
    ) -> (ActivationId, Vec<EdgeSnapshot>, Vec<(EdgeId, ActivationId)>) {
        // Compute stretch, activation dimensions, bounding box, tip pos/phase/lap, height, strength
        let stretch = covered_slots.len().max(1) as u32;
        let mut activation_dimensions = ActivationDimensions::time();
        let mut lo = Position::zero();
        let mut hi = Position::zero();
        let mut strong = false;
        let mut max_child_height = 0u32;
        // Tip is the slot with the latest time (and on a tie, the last slot in `covered_slots`),
        // guaranteeing `call_act.pos` is ALWAYS the exact position of `call_act.phase_id`.
        let mut tip_idx = covered_slots.len().saturating_sub(1);
        let mut tip_t = i32::MIN;
        for (idx, &(cid, _, _)) in covered_slots.iter().enumerate() {
            let c = &self.activations[&cid];
            activation_dimensions = activation_dimensions.union(&c.activation_dimensions);
            if idx == 0 {
                lo = c.lo.clone();
                hi = c.hi.clone();
            } else {
                lo = lo.lower_to(&c.lo);
                hi = hi.raise_to(&c.hi);
            }
            if c.pos[0] >= tip_t {
                tip_t = c.pos[0];
                tip_idx = idx;
            }
            strong |= c.strong;
            max_child_height = max_child_height.max(c.height);
        }
        let (tip_cid, tip_phase, tip_lap) = covered_slots[tip_idx];
        let tip_pos = self.activations[&tip_cid].pos.clone();
        let tip_step = tip_idx as u32;

        let call_id = self.next_act_id;
        self.next_act_id += 1;

        let tip_frame = tip_pos[0] as FrameNumber;
        let call_act = Activation {
            id: call_id,
            neuron,
            kind: NeuronKind::Inter,
            activation_dimensions,
            pos: tip_pos,
            lo,
            hi,
            opened_at: frame_no,
            strong,
            height: max_child_height + 1,
            phase_id: tip_phase,
            lap: tip_lap,
            step: tip_step,
            stretch_count: stretch,
            covers: covered_slots.iter().map(|&(c, _, _)| c).collect(),
            past_tips: Vec::new(),
            covered_by: None,
            covered_at: None,
            covered_frame: None,
            row_seq: None,
            activated: false,
        };
        self.activations.insert(call_id, call_act);
        self.unactivated.push(call_id);
        if let Some(fr) = self.frames.iter_mut().rev().find(|f| f.no == tip_frame) {
            fr.calls.push(call_id);
        } else if let Some(fr) = self.frames.back_mut() {
            fr.calls.push(call_id);
        }

        // 1. Remove matched edges from the active board
        for &eid in matched_edges {
            self.remove_edge(eid);
        }

        // 2. Mark all covered activations covered immediately (1-to-1) and compute each parent ActivationState
        let mut slot_by_act: FxHashMap<ActivationId, ActivationState> = FxHashMap::default();
        for (step_idx, &(cid, phase_id, lap)) in covered_slots.iter().enumerate() {
            let state = ActivationState {
                activation_id: call_id,
                neuron_id: neuron,
                phase_id,
                lap,
                step: step_idx as u32,
            };
            slot_by_act.insert(cid, state);
            if let Some(child) = self.activations.get_mut(&cid) {
                let age = (frame_no - child.pos[0] as i64).max(0) as u32;
                child.covered_by = Some(state);
                child.covered_at = Some(age);
                child.covered_frame = Some(frame_no);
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
        let mut lifted_peers: Vec<(EdgeId, ActivationId)> = Vec::new();
        for eid in touching {
            let Some(edge) = self.edges.get_mut(&eid) else {
                continue;
            };
            let a_slot = slot_by_act.get(&edge.top_a().activation_id).copied();
            let b_slot = slot_by_act.get(&edge.top_b().activation_id).copied();
            match (a_slot, b_slot) {
                (Some(sa), Some(sb)) => {
                    // Both ends covered by this Call -> absorb off the board and snapshot!
                    edge.end_a.push(sa);
                    edge.end_b.push(sb);
                    let snap = edge.snapshot();
                    absorbed.push(snap);
                    // Clean up board maps
                    let (ba, bb) = (edge.base_a, edge.base_b);
                    self.edges.remove(&eid);
                    self.edge_by_base.remove(&(ba, bb));
                }
                (Some(sa), None) => {
                    let other_act = edge.top_b().activation_id;
                    edge.end_a.push(sa);
                    self.edges_by_act.entry(call_id).or_default().push(eid);
                    if self.activations.get(&other_act).map_or(false, |a| a.activated) {
                        lifted_peers.push((eid, other_act));
                    }
                }
                (None, Some(sb)) => {
                    let other_act = edge.top_a().activation_id;
                    edge.end_b.push(sb);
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

    /// Remove an active edge cleanly from all board maps.
    fn remove_edge(&mut self, eid: EdgeId) -> Option<Edge> {
        let edge = self.edges.remove(&eid)?;
        self.edge_by_base.remove(&(edge.base_a, edge.base_b));
        let top_a = edge.top_a().activation_id;
        let top_b = edge.top_b().activation_id;
        if let Some(list) = self.edges_by_act.get_mut(&top_a) {
            list.retain(|&id| id != eid);
        }
        if let Some(list) = self.edges_by_act.get_mut(&top_b) {
            list.retain(|&id| id != eid);
        }
        Some(edge)
    }

    /// Extend an existing live Call `call_id` in place with newly covered activations & matched edges
    /// (Self-Stripping extension, D34/D53), uncovered or under its covering Calls.
    pub fn extend_live_call(
        &mut self,
        call_id: ActivationId,
        frame_no: FrameNumber,
        new_slots: &[(ActivationId, PhaseId, u32 /* lap */)],
        matched_edges: &[EdgeId],
    ) -> LiveExtension {
        let (call_neuron, base_step, old_frame) = {
            let c = &self.activations[&call_id];
            (c.neuron, c.stretch_count, c.pos[0] as FrameNumber)
        };

        // The covering Calls over the extended Call, nearest first; the last one stands on the apex.
        let ancestors = self.list_covering_states(call_id);
        let apex = ancestors.last().map_or(call_id, |s| s.activation_id);
        let mut chain: Vec<ActivationId> = vec![call_id];
        chain.extend(ancestors.iter().map(|s| s.activation_id));

        // 1. Remove matched edges
        for &eid in matched_edges {
            self.remove_edge(eid);
        }

        // 2. Mark new children covered and append to call.covers
        let mut slot_by_act: FxHashMap<ActivationId, ActivationState> = FxHashMap::default();
        let mut lo = self.activations[&call_id].lo.clone();
        let mut hi = self.activations[&call_id].hi.clone();
        let mut extra_act_dims = self.activations[&call_id].activation_dimensions.clone();
        let mut any_strong = self.activations[&call_id].strong;
        let mut max_h = self.activations[&call_id].height;
        let mut tip_new: Option<(Position, PhaseId, u32, u32)> = None;
        for (k, &(cid, phase_id, lap)) in new_slots.iter().enumerate() {
            let step = base_step + k as u32;
            let state = ActivationState {
                activation_id: call_id,
                neuron_id: call_neuron,
                phase_id,
                lap,
                step,
            };
            slot_by_act.insert(cid, state);
            if let Some(child) = self.activations.get_mut(&cid) {
                let age = (frame_no - child.pos[0] as i64).max(0) as u32;
                child.covered_by = Some(state);
                child.covered_at = Some(age);
                child.covered_frame = Some(frame_no);
                lo = lo.lower_to(&child.lo);
                hi = hi.raise_to(&child.hi);
                if tip_new.as_ref().map_or(true, |(p, _, _, _)| child.pos[0] >= p[0]) {
                    tip_new = Some((child.pos.clone(), phase_id, lap, step));
                }
                extra_act_dims = extra_act_dims.union(&child.activation_dimensions);
                any_strong |= child.strong;
                max_h = max_h.max(child.height + 1);
            }
        }
        let mut new_frame = old_frame;
        if let Some(call) = self.activations.get_mut(&call_id) {
            if (call.pos[0] as FrameNumber) < frame_no {
                call.past_tips.push((call.pos[0] as FrameNumber, call.phase_id, call.pos.clone()));
            }
            for &(cid, _, _) in new_slots {
                call.covers.push(cid);
            }
            call.stretch_count += new_slots.len() as u32;
            if let Some((tip_pos, tip_phase, tip_lap, tip_step)) = tip_new {
                new_frame = tip_pos[0] as FrameNumber;
                call.pos = tip_pos;
                call.phase_id = tip_phase;
                call.lap = tip_lap;
                call.step = tip_step;
            }
            call.lo = lo.clone();
            call.hi = hi.clone();
            call.activation_dimensions = extra_act_dims.clone();
            call.strong = any_strong;
            call.height = max_h;
        }

        // Keep the live Call listed under the frame its tip stands in, never blindly under the latest frame.
        if new_frame != old_frame {
            self.file_under_frame(call_id, new_frame);
        }

        // Every covering Call grows its bounds over the new positions and keeps its anchor position.
        let mut below_height = max_h;
        for state in &ancestors {
            let Some(anc) = self.activations.get_mut(&state.activation_id) else {
                continue;
            };
            anc.lo = anc.lo.lower_to(&lo);
            anc.hi = anc.hi.raise_to(&hi);
            anc.activation_dimensions = anc.activation_dimensions.union(&extra_act_dims);
            anc.strong |= any_strong;
            anc.height = anc.height.max(below_height + 1);
            below_height = anc.height;
        }

        // 3. Lift/absorb remaining edges touching the new children
        let mut touching: FxHashSet<EdgeId> = FxHashSet::default();
        for &(cid, _, _) in new_slots {
            if let Some(list) = self.edges_by_act.remove(&cid) {
                touching.extend(list);
            }
        }
        let mut extension = LiveExtension { apex, covering: chain[1..].to_vec(), ..Default::default() };
        let apex_activated = self.activations.get(&apex).map_or(false, |a| a.activated);
        for eid in touching {
            let Some(edge) = self.edges.get_mut(&eid) else {
                continue;
            };
            let top_a = edge.top_a().activation_id;
            let top_b = edge.top_b().activation_id;
            let a_new = slot_by_act.get(&top_a).copied();
            let b_new = slot_by_act.get(&top_b).copied();

            // Lift each newly covered end through the extended Call and every Call covering it.
            if let Some(sa) = a_new {
                edge.end_a.push(sa);
                edge.end_a.extend(ancestors.iter().copied());
            }
            if let Some(sb) = b_new {
                edge.end_b.push(sb);
                edge.end_b.extend(ancestors.iter().copied());
            }

            // The lowest Call of the chain standing on both ends absorbs the edge.
            let depth_a = chain.iter().position(|id| edge.end_a.iter().any(|f| f.activation_id == *id));
            let depth_b = chain.iter().position(|id| edge.end_b.iter().any(|f| f.activation_id == *id));
            if let (Some(da), Some(db)) = (depth_a, depth_b) {
                let absorber = chain[da.max(db)];
                let mut snap = edge.snapshot();
                let cut_a = edge.end_a.iter().position(|f| f.activation_id == absorber).map_or(snap.end_a.len(), |i| i + 1);
                let cut_b = edge.end_b.iter().position(|f| f.activation_id == absorber).map_or(snap.end_b.len(), |i| i + 1);
                snap.end_a.truncate(cut_a);
                snap.end_b.truncate(cut_b);
                let (ba, bb) = (edge.base_a, edge.base_b);
                self.edges.remove(&eid);
                self.edge_by_base.remove(&(ba, bb));
                if let Some(list) = self.edges_by_act.get_mut(&apex) {
                    list.retain(|&id| id != eid);
                }
                if absorber == call_id {
                    extension.absorbed.push(snap);
                } else {
                    extension.ancestor_absorbed.push((absorber, snap));
                }
                continue;
            }

            // An outside edge now stands on the apex Call of the chain.
            let other_act = if a_new.is_some() { top_b } else { top_a };
            self.edges_by_act.entry(apex).or_default().push(eid);
            if self.activations.get(&other_act).map_or(false, |a| a.activated) {
                extension.lifted_peers.push((eid, other_act));
            }
            if apex_activated {
                extension.lifted_peers.push((eid, apex));
            }
        }
        extension
    }

    /// List Call `act_id` in the frame record of `frame` and in no other (D8, D9).
    fn file_under_frame(&mut self, act_id: ActivationId, frame: FrameNumber) {
        for fr in self.frames.iter_mut() {
            fr.calls.retain(|&id| id != act_id);
        }
        if let Some(fr) = self.frames.iter_mut().rev().find(|f| f.no == frame) {
            fr.calls.push(act_id);
        } else if let Some(fr) = self.frames.back_mut() {
            fr.calls.push(act_id);
        }
    }

    /// Rewrite live Calls and active edge stacks after open thread `child` was spliced into `parent` (R54).
    /// A live Call of `child` under a Call of `parent` hands its covered activations to that Call and leaves.
    /// A live Call of `child` standing bare becomes a Call of `parent` in place.
    pub fn inline_child_calls(
        &mut self,
        child: NeuronId,
        parent: NeuronId,
        parent_child_phase: PhaseId,
        child_to_parent_phase: &FxHashMap<PhaseId, PhaseId>,
        tip_phase: PhaseId,
    ) {
        let mut child_calls: Vec<ActivationId> =
            self.activations.values().filter(|a| a.neuron == child).map(|a| a.id).collect();
        child_calls.sort_unstable();

        for cid in child_calls {
            let Some(call) = self.activations.get(&cid).cloned() else {
                continue;
            };
            let over = call.covered_by.filter(|s| {
                s.neuron_id == parent
                    && s.phase_id == parent_child_phase
                    && self.activations.contains_key(&s.activation_id)
            });
            let Some(slot) = over else {
                self.relabel_bare_child_call(cid, parent, child_to_parent_phase);
                continue;
            };
            self.absorb_child_call(&call, slot, child_to_parent_phase);
        }

        // A prior tip of a parent Call that stood on the child bead now names the child's own tip bead.
        for act in self.activations.values_mut() {
            if act.neuron != parent {
                continue;
            }
            for tip in act.past_tips.iter_mut() {
                if tip.1 == parent_child_phase {
                    tip.1 = tip_phase;
                }
            }
            if act.phase_id == parent_child_phase {
                act.phase_id = tip_phase;
            }
        }

        // Every stack is its base activation's chain of covering Calls, so rebuild the stacks that named either.
        let stale: Vec<EdgeId> = self
            .edges
            .values()
            .filter(|e| e.end_a.iter().chain(e.end_b.iter()).any(|f| f.neuron_id == child || f.neuron_id == parent))
            .map(|e| e.id)
            .collect();
        for eid in stale {
            let (base_a, base_b) = {
                let e = &self.edges[&eid];
                (e.base_a, e.base_b)
            };
            let end_a = self.build_stack_for_base(base_a);
            let end_b = self.build_stack_for_base(base_b);
            if let Some(e) = self.edges.get_mut(&eid) {
                e.end_a = end_a;
                e.end_b = end_b;
            }
        }
    }

    /// Turn a live child Call that no parent Call covers into a Call of `parent` in place.
    fn relabel_bare_child_call(
        &mut self,
        call_id: ActivationId,
        parent: NeuronId,
        child_to_parent_phase: &FxHashMap<PhaseId, PhaseId>,
    ) {
        let covers = {
            let Some(call) = self.activations.get_mut(&call_id) else {
                return;
            };
            call.neuron = parent;
            call.row_seq = None;
            call.phase_id = child_to_parent_phase.get(&call.phase_id).copied().unwrap_or(call.phase_id);
            for tip in call.past_tips.iter_mut() {
                tip.1 = child_to_parent_phase.get(&tip.1).copied().unwrap_or(tip.1);
            }
            call.covers.clone()
        };
        for gid in covers {
            let Some(state) = self.activations.get_mut(&gid).and_then(|g| g.covered_by.as_mut()) else {
                continue;
            };
            if state.activation_id == call_id {
                state.neuron_id = parent;
                state.phase_id = child_to_parent_phase.get(&state.phase_id).copied().unwrap_or(state.phase_id);
            }
        }
    }

    /// Hand the activations a live child Call covers to the parent Call over it, then drop the child Call.
    fn absorb_child_call(
        &mut self,
        call: &Activation,
        slot: ActivationState,
        child_to_parent_phase: &FxHashMap<PhaseId, PhaseId>,
    ) {
        let parent_id = slot.activation_id;
        let grandchildren: Vec<ActivationId> =
            call.covers.iter().copied().filter(|g| self.activations.contains_key(g)).collect();

        // Each activation the child Call covered is now covered by the parent Call at the spliced bead.
        for &gid in &grandchildren {
            let Some(g) = self.activations.get_mut(&gid) else {
                continue;
            };
            let Some(old) = g.covered_by else {
                continue;
            };
            let phase_id = child_to_parent_phase.get(&old.phase_id).copied().unwrap_or(old.phase_id);
            g.covered_by = Some(ActivationState {
                activation_id: parent_id,
                neuron_id: slot.neuron_id,
                phase_id,
                lap: slot.lap,
                step: old.step,
            });
        }
        let tip_child = grandchildren
            .iter()
            .copied()
            .find(|g| self.activations.get(g).and_then(|a| a.covered_by).map_or(false, |s| s.step == call.step));

        // Splice the covered activations into the parent Call where the child Call stood.
        let (old_covers, old_stretch, parent_step) = {
            let p = &self.activations[&parent_id];
            (p.covers.clone(), p.stretch_count, p.step)
        };
        let tip_cover = old_covers
            .iter()
            .copied()
            .find(|c| self.activations.get(c).and_then(|a| a.covered_by).map_or(false, |s| s.step == parent_step));
        let mut covers: Vec<ActivationId> = Vec::with_capacity(old_covers.len() + grandchildren.len());
        for c in old_covers.iter().copied() {
            if c == call.id {
                covers.extend(grandchildren.iter().copied());
            } else {
                covers.push(c);
            }
        }
        if !old_covers.contains(&call.id) {
            covers.extend(grandchildren.iter().copied());
        }

        // Steps count every covered activation, so renumber them along the parent Call.
        let first_step = old_stretch.saturating_sub(old_covers.len() as u32);
        let mut max_height = 0u32;
        for (k, &c) in covers.iter().enumerate() {
            let Some(a) = self.activations.get_mut(&c) else {
                continue;
            };
            max_height = max_height.max(a.height);
            if let Some(state) = a.covered_by.as_mut() {
                if state.activation_id == parent_id {
                    state.step = first_step + k as u32;
                }
            }
        }
        let tip_of_parent = if tip_cover == Some(call.id) { tip_child } else { tip_cover };
        let tip_state = tip_of_parent.and_then(|t| self.activations.get(&t)).and_then(|a| a.covered_by);
        if let Some(p) = self.activations.get_mut(&parent_id) {
            p.stretch_count = first_step + covers.len() as u32;
            p.covers = covers;
            p.height = max_height + 1;
            if let Some(state) = tip_state {
                p.phase_id = state.phase_id;
                p.step = state.step;
            }
        }

        // The child Call leaves the board.
        self.activations.remove(&call.id);
        self.edges_by_act.remove(&call.id);
        self.unactivated.retain(|&id| id != call.id);
        for fr in self.frames.iter_mut() {
            fr.calls.retain(|&id| id != call.id);
        }
    }

    // ══════════════════════════════════════════════════════════════════════════
    // 5. Lookups & tree queries (used during recognition, learning, and voting)
    // ══════════════════════════════════════════════════════════════════════════

    #[inline]
    pub fn act(&self, id: ActivationId) -> Option<&Activation> {
        self.activations.get(&id)
    }

    #[inline]
    pub fn act_mut(&mut self, id: ActivationId) -> Option<&mut Activation> {
        self.activations.get_mut(&id)
    }

    #[inline]
    pub fn edge(&self, id: EdgeId) -> Option<&Edge> {
        self.edges.get(&id)
    }

    /// The topmost Call over `act_id` on its `covered_by` chain (`act_id` itself when uncovered).
    pub fn find_apex(&self, act_id: ActivationId) -> ActivationId {
        let mut cur = act_id;
        for _ in 0..MAX_CALL_DEPTH {
            let Some(parent) = self.activations.get(&cur).and_then(|a| a.covered_by) else {
                break;
            };
            if !self.activations.contains_key(&parent.activation_id) {
                break;
            }
            cur = parent.activation_id;
        }
        cur
    }

    /// The Calls covering `act_id`, nearest first, each as the state it holds on a lifted edge stack.
    pub fn list_covering_states(&self, act_id: ActivationId) -> Vec<ActivationState> {
        let mut states = Vec::new();
        let mut cur = act_id;
        for _ in 0..MAX_CALL_DEPTH {
            let Some(parent) = self.activations.get(&cur).and_then(|a| a.covered_by) else {
                break;
            };
            if !self.activations.contains_key(&parent.activation_id) {
                break;
            }
            states.push(parent);
            cur = parent.activation_id;
        }
        states
    }

    // ══════════════════════════════════════════════════════════════════════════
    // 6. End-of-frame pruning
    // ══════════════════════════════════════════════════════════════════════════

    /// Drop every activation whose bounds left the board, and every edge that touched one (D9).
    pub fn prune_outside(&mut self) {
        let t = self.size[0];
        let min_frame = (self.origin[0] - (t - 1)) as FrameNumber;

        // An activation lives while at least one position it covers is inside the board.
        let dead_acts: FxHashSet<ActivationId> = self
            .activations
            .values()
            .filter(|a| !self.is_inside(&a.activation_dimensions, &a.lo, &a.hi))
            .map(|a| a.id)
            .collect();

        // Frame records older than the window go; a Call still alive stays listed in the oldest one kept.
        let mut carried: Vec<ActivationId> = Vec::new();
        while self.frames.front().map_or(false, |f| f.no < min_frame) {
            if let Some(fr) = self.frames.pop_front() {
                carried.extend(fr.calls.into_iter().filter(|aid| !dead_acts.contains(aid)));
            }
        }
        if !carried.is_empty() {
            carried.retain(|aid| self.activations.contains_key(aid));
            if let Some(fr) = self.frames.front_mut() {
                carried.extend(fr.calls.iter().copied());
                fr.calls = carried;
            }
        }
        // Drop per-frame position indexes older than the temporal window in O(1) per expired frame.
        self.position_indexes.retain(|&fno, _| fno >= min_frame);
        if dead_acts.is_empty() {
            return;
        }

        // A base activation that scrolled off in space leaves its frame's position index as well.
        for aid in &dead_acts {
            let Some(a) = self.activations.get(aid) else {
                continue;
            };
            let fno = a.pos[0] as FrameNumber;
            if a.kind == NeuronKind::Inter || fno < min_frame {
                continue;
            }
            if let Some(index) = self.position_indexes.get_mut(&fno) {
                index.remove(&a.pos, *aid);
            }
        }
        for fr in self.frames.iter_mut() {
            fr.events.retain(|aid| !dead_acts.contains(aid));
            fr.actions.retain(|aid| !dead_acts.contains(aid));
            fr.inferred_events.retain(|aid| !dead_acts.contains(aid));
            fr.inferred_actions.retain(|aid| !dead_acts.contains(aid));
            fr.calls.retain(|aid| !dead_acts.contains(aid));
        }

        // An edge goes once either base touch-point, or the top of either stack, left the board.
        let dead_edges: Vec<EdgeId> = self
            .edges
            .values()
            .filter(|e| {
                dead_acts.contains(&e.base_a)
                    || dead_acts.contains(&e.base_b)
                    || dead_acts.contains(&e.top_a().activation_id)
                    || dead_acts.contains(&e.top_b().activation_id)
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
        self.unactivated.retain(|aid| !dead_acts.contains(aid));

        // Trim pruned child IDs and aged-off past tips on surviving live Calls
        for act in self.activations.values_mut() {
            if !act.covers.is_empty() {
                act.covers.retain(|cid| !dead_acts.contains(cid));
            }
            if !act.past_tips.is_empty() {
                act.past_tips.retain(|(f, _, _)| *f >= min_frame);
            }
        }
    }

    // ══════════════════════════════════════════════════════════════════════════
    // 7. Reset & backup restore
    // ══════════════════════════════════════════════════════════════════════════

    /// Drop every activation and edge; the declared window and its origin stay.
    pub fn clear(&mut self) {
        self.activations.clear();
        self.frames.clear();
        self.edges.clear();
        self.edge_by_base.clear();
        self.edges_by_act.clear();
        self.unactivated.clear();
        self.position_indexes.clear();
    }

    /// Rebuild `position_indexes` from restored `frames` and `activations` (used by `backup::load_context`).
    pub fn rebuild_position_indexes(&mut self) {
        self.position_indexes.clear();
        let dim_count = self.size.len();
        for fr in &self.frames {
            let index = self
                .position_indexes
                .entry(fr.no)
                .or_insert_with(|| PositionIndex::new(dim_count));
            let base_ids = fr
                .events
                .iter()
                .chain(&fr.actions)
                .chain(&fr.inferred_events)
                .chain(&fr.inferred_actions);
            for &aid in base_ids {
                if let Some(a) = self.activations.get(&aid) {
                    index.insert(&a.pos, dim_count, aid);
                }
            }
        }
    }
}
