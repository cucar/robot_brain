use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

use crate::board::{Activation, ActivationState, Edge, Frame, LiveExtension, PositionIndex};
use crate::core::{ActivationDimensions, EdgeSnapshot, Offset, Policy, Position};
use crate::types::*;

/// Ephemeral working memory spanning the declared board window `(T, X, Y, …)`.
///
/// Only two primary things live on the board:
/// - `activations`: base leaves and covering interneuron Calls (a forest of trees whose roots are the apex).
/// - `edges`: active radius-1 links between adjacent base leaves sitting under different apex trees.
///
/// Everything below (`frames`, `edges_by_activation`, `position_indexes`, `frame_slots`) is an index.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Board {
    // ── Window geometry & policy ─────────────────────────────────────────────
    /// Board size (number of points, `>= 1`) per activation dimension: `T` frames for time, extent for each spatial dimension.
    #[serde(default)]
    pub size: Vec<i32>,
    /// Cumulative origin of the sliding board: the current frame in time, the summed sensor shift in space.
    #[serde(default)]
    pub origin: Position,
    /// Neighborhood policy governing which base neuron kinds may form edges.
    policy: Policy,

    // ── ID counters ──────────────────────────────────────────────────────────
    /// Monotonic ID allocators for newly created activations and edges.
    pub next_activation_id: ActivationId,
    pub next_edge_id: EdgeId,

    // ── Primary state ────────────────────────────────────────────────────────
    /// All live activations on the board (base leaves and interneuron Calls).
    pub activations: FxHashMap<ActivationId, Activation>,
    /// Active edges on the board (on the board = active; covered/absorbed = removed).
    pub edges: FxHashMap<EdgeId, Edge>,

    // ── Indexes over activations and edges ───────────────────────────────────
    /// Recent frame records in chronological order, used for listing, reward attribution, and pruning.
    pub frames: VecDeque<Frame>,
    /// Active edges indexed by the top-of-stack `ActivationId` on each end.
    pub edges_by_activation: FxHashMap<ActivationId, Vec<EdgeId>>,
    /// Per-frame spatial trie indexing base activations by position for radius-1 neighbor lookup.
    position_indexes: FxHashMap<FrameNumber, PositionIndex>,
    /// `(neuron_dimension, board_position)` slots already claimed on the current frame (at most one base activation per slot).
    #[serde(skip)]
    frame_slots: FxHashSet<(NeuronDimensionId, Position)>,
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
            next_activation_id: 0,
            next_edge_id: 0,
            activations: FxHashMap::default(),
            edges: FxHashMap::default(),
            frames: VecDeque::new(),
            edges_by_activation: FxHashMap::default(),
            position_indexes: FxHashMap::default(),
            frame_slots: FxHashSet::default(),
        }
    }

    // ══════════════════════════════════════════════════════════════════════════
    // 1. Slide the board window
    // ══════════════════════════════════════════════════════════════════════════

    /// Slide the spatial board origin by `offset` (`d >= 1`). Time (`d = 0`) is owned by `start_frame`
    /// and must be `0` or absent. Live activations keep their coordinates and the origin moves, so every
    /// relative offset is unchanged.
    pub fn shift(&mut self, offset: &Offset) {
        assert!(offset.len() <= self.size.len(), "shift has more dimensions than the board");
        assert_eq!(offset[0], 0, "time origin is advanced by start_frame, not shift");
        self.origin = self.origin.plus_offset(offset);
    }

    /// Translate a window-relative position into board coordinates at `frame`, keeping only time
    /// (`d = 0`) and the spatial activation dimensions in `activation_dimensions`.
    pub fn to_board_pos(
        &self,
        window_pos: &Position,
        frame: FrameNumber,
        activation_dimensions: &ActivationDimensions,
    ) -> Position {
        Position::make(self.size.len(), |d| {
            if d == 0 {
                Some(frame as i32)
            } else if activation_dimensions.has(d) {
                Some(window_pos[d] + self.origin[d])
            } else {
                None
            }
        })
    }

    /// Translate a board position into window-relative coordinates at `frame`, keeping only time
    /// (`d = 0`) and the spatial activation dimensions in `activation_dimensions`.
    pub fn to_window_pos(
        &self,
        board_pos: &Position,
        frame: FrameNumber,
        activation_dimensions: &ActivationDimensions,
    ) -> Position {
        Position::make(self.size.len(), |d| {
            if d == 0 {
                Some(frame as i32)
            } else if activation_dimensions.has(d) {
                Some(board_pos[d] - self.origin[d])
            } else {
                None
            }
        })
    }

    // ══════════════════════════════════════════════════════════════════════════
    // 2. Start frame & admit base activations
    // ══════════════════════════════════════════════════════════════════════════

    /// Advance the board's time origin to `no` and start a new frame record and spatial position index.
    pub fn start_frame(&mut self, no: FrameNumber, rewards: Vec<Reward>) {
        self.origin = self.origin.with(0, no as i32);
        self.frame_slots.clear();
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

    /// Current frame number (stored in `origin[0]`).
    #[inline]
    pub fn frame_no(&self) -> FrameNumber {
        self.origin[0] as FrameNumber
    }

    /// Translate a strong world input's window-relative position into board coordinates for the current
    /// frame and admit it onto the board.
    ///
    /// Returns `None` if the position falls outside the board window or its `(neuron_dimension, pos)`
    /// slot was already claimed on this frame; otherwise returns `Some(activation_id)`.
    pub fn activate_input(
        &mut self,
        neuron_id: NeuronId,
        neuron_dimension: NeuronDimensionId,
        kind: NeuronKind,
        activation_dimensions: ActivationDimensions,
        window_pos: &Position,
    ) -> Option<ActivationId> {
        let pos = self.to_board_pos(window_pos, self.frame_no(), &activation_dimensions);
        self.activate_base(neuron_id, neuron_dimension, kind, activation_dimensions, pos, true)
    }

    /// Add a base activation at board-coordinate `pos` on the current (latest) frame and wire its
    /// radius-1 edges to existing neighbors on frames `t - 1` and `t`.
    ///
    /// Returns `None` if `pos` falls outside the board or its `(neuron_dimension, pos)` slot was
    /// already claimed on this frame; otherwise inserts the activation and returns `Some(activation_id)`.
    pub fn activate_base(
        &mut self,
        neuron_id: NeuronId,
        neuron_dimension: NeuronDimensionId,
        kind: NeuronKind,
        activation_dimensions: ActivationDimensions,
        pos: Position,
        strong: bool,
    ) -> Option<ActivationId> {
        debug_assert!(kind != NeuronKind::Inter, "activate_base expects Event or Action");
        let frame_no = self.frame_no();
        let pos = pos.with(0, frame_no as i32);

        // Reject activations that fall outside the current sliding board window.
        if !self.is_inside(&activation_dimensions, &pos, &pos) {
            return None;
        }

        // Enforce at most one base activation per `(neuron_dimension, position)` on the current frame.
        if !self.frame_slots.insert((neuron_dimension, pos.clone())) {
            return None;
        }

        // Allocate a leaf activation: single point (`lo == hi == pos`), height 0, uncovered.
        let id = self.next_activation_id;
        self.next_activation_id += 1;
        let activation = Activation {
            id,
            neuron_id,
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
            observation_id: None,
        };

        // Store in primary board state.
        self.activations.insert(id, activation);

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
        self.spawn_edges_for_base(id, frame_no, kind, &pos);

        // Index in `position_indexes` so later activations on frames `t` and `t + 1` find this activation.
        let dim_count = self.size.len();
        self.position_indexes
            .get_mut(&frame_no)
            .expect("position_index missing")
            .insert(&pos, dim_count, id);
        Some(id)
    }

    /// Whether the bounds `lo..=hi` of an activation still meet the board.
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
    ) {

        // Skip immediately if `policy.past` forbids edges for this kind (e.g. actions under `eventsToActions`).
        if !self.policy.allows_any_past_neighbor(kind) {
            return;
        }

        // Find every already-present adjacent base activation on frames `t - 1` and `t`.
        let neighbors = self.find_neighbors(frame_no, kind, pos);

        // Insert a canonical edge for each neighbor.
        for neighbor_id in neighbors {
            self.insert_base_edge(neighbor_id, id);
        }
    }

    /// Find all already-present base activations on frames `t - 1` and `t` adjacent to `pos`.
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

    /// Insert one canonical base edge between an already-present neighbor and a newly admitted base activation,
    /// lifting `neighbor_id` if it already sits under Calls from frame `t - 1`.
    fn insert_base_edge(
        &mut self,
        neighbor_id: ActivationId,
        new_activation_id: ActivationId,
    ) {

        // Only `neighbor_id` (when from frame `t - 1`) can already be covered by Calls;
        // `new_activation_id` was just created on frame `t` before recognition and is always uncovered.
        let neighbor_stack = self.build_stack_for_base(neighbor_id);
        let neighbor_top = neighbor_stack.last().unwrap().activation_id;
        debug_assert_ne!(neighbor_top, new_activation_id, "new base activation cannot share a top Call");

        // Create the new stack for the edge.
        let new_activation = &self.activations[&new_activation_id];
        debug_assert!(new_activation.covered_by.is_none());
        let new_stack = vec![ActivationState {
            activation_id: new_activation_id,
            neuron_id: new_activation.neuron_id,
            phase_id: 0,
            lap: 0,
            step: 0,
        }];

        // Orient canonically to de-dupe, keeping each base activation paired with its stack.
        let ((a_base_activation_id, a_stack), (b_base_activation_id, b_stack)) =
            if self.is_canonical_order(neighbor_id, new_activation_id) {
                ((neighbor_id, neighbor_stack), (new_activation_id, new_stack))
            } else {
                ((new_activation_id, new_stack), (neighbor_id, neighbor_stack))
            };

        // Compute the direction-only offset `b - a` on shared activation dimensions.
        let offset = self.activations[&b_base_activation_id]
            .pos
            .minus(&self.activations[&a_base_activation_id].pos);

        // Allocate the edge and register it in primary state and the per-activation lookup index.
        let edge_id = self.next_edge_id;
        self.next_edge_id += 1;
        let edge = Edge { id: edge_id, a_base_activation_id, b_base_activation_id, offset, a_stack, b_stack };
        self.edges.insert(edge_id, edge);
        self.edges_by_activation.entry(neighbor_top).or_default().push(edge_id);
        self.edges_by_activation.entry(new_activation_id).or_default().push(edge_id);
    }

    /// Whether `x_id` precedes `y_id` in canonical edge orientation: earlier time, then
    /// smaller spatial position on shared dimensions, then smaller neuron, then smaller activation id.
    fn is_canonical_order(&self, x_id: ActivationId, y_id: ActivationId) -> bool {
        let x = &self.activations[&x_id];
        let y = &self.activations[&y_id];

        // Compare only the dimensions both endpoints share (via `y.pos - x.pos`), so unshared
        // dimensions never leak raw coordinates into edge orientation.
        let diff = y.pos.minus(&x.pos);
        let shared_ord = (0..diff.len())
            .find_map(|d| match diff.get(d) {
                Some(v) if v > 0 => Some(std::cmp::Ordering::Less),    // x[d] < y[d] (earlier frame / smaller coord)
                Some(v) if v < 0 => Some(std::cmp::Ordering::Greater), // x[d] > y[d]
                _ => None,
            })
            .unwrap_or(std::cmp::Ordering::Equal);

        // When all shared dimensions match (`offset == 0`), tie-break by neuron id, then activation id.
        let ord = shared_ord
            .then_with(|| x.neuron_id.cmp(&y.neuron_id))
            .then_with(|| x.id.cmp(&y.id));

        ord == std::cmp::Ordering::Less
    }

    /// Walk up a base activation's existing `covered_by` chain to construct its full lifted stack.
    fn build_stack_for_base(&self, base_id: ActivationId) -> Vec<ActivationState> {
        let base = self.activations.get(&base_id).expect("base activation missing from board");

        // Bottom of every edge stack is always the base activation itself (`phase 0, lap 0, step 0`).
        let mut stack = vec![ActivationState {
            activation_id: base.id,
            neuron_id: base.neuron_id,
            phase_id: 0,
            lap: 0,
            step: 0,
        }];

        // Climb the 1-to-1 `covered_by` chain up to the current apex Call.
        let mut cur = base;
        while let Some(parent_state) = cur.covered_by {

            // Every covering parent's bounds enclose its covered children, so a live child's parent must be on the board.
            let parent = self
                .activations
                .get(&parent_state.activation_id)
                .expect("covering parent activation missing from board");

            // Push the exact `(call, phase, lap, step)` state at which this parent covered `cur`, then step up.
            stack.push(parent_state);
            cur = parent;
        }
        stack
    }

    // ══════════════════════════════════════════════════════════════════════════
    // 4. Grow & rewrite Call trees (recognition & learning)
    // ══════════════════════════════════════════════════════════════════════════

    /// Create a brand-new Call covering `covered_slots` and `matched_edges`, absorbing all remaining
    /// internal active edges between covered activations into `absorbed`, and lifting all outside active
    /// edges onto the new Call **in place**.
    ///
    /// Returns `(call_activation_id, absorbed_snapshots, newly_lifted_other_ends)` where `newly_lifted_other_ends`
    /// is `(EdgeId, other_top_activation_id)` for any already-activated peer activation whose edge was lifted.
    pub fn cover_new_call(
        &mut self,
        neuron_id: NeuronId,
        frame_no: FrameNumber,
        covered_slots: &[(ActivationId, PhaseId, u32 /* lap */)],
        matched_edge_ids: &[EdgeId],
    ) -> (ActivationId, Vec<EdgeSnapshot>, Vec<(EdgeId, ActivationId)>) {
        // Compute stretch, activation dimensions, bounding box, tip pos/phase/lap, height, strength
        let stretch = covered_slots.len().max(1) as u32;
        let mut activation_dimensions = ActivationDimensions::time();
        let mut lo = Position::zero();
        let mut hi = Position::zero();
        let mut strong = false;
        let mut max_child_height = 0u32;
        // Tip is the slot with the latest time (and on a tie, the last slot in `covered_slots`),
        // guaranteeing `call_activation.pos` is ALWAYS the exact position of `call_activation.phase_id`.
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

        let height = max_child_height + 1;
        assert!(
            (height as usize) <= MAX_CALL_DEPTH,
            "call depth {} exceeded MAX_CALL_DEPTH ({})",
            height,
            MAX_CALL_DEPTH
        );

        let call_id = self.next_activation_id;
        self.next_activation_id += 1;

        let tip_frame = tip_pos[0] as FrameNumber;
        let call_activation = Activation {
            id: call_id,
            neuron_id,
            kind: NeuronKind::Inter,
            activation_dimensions,
            pos: tip_pos,
            lo,
            hi,
            opened_at: frame_no,
            strong,
            height,
            phase_id: tip_phase,
            lap: tip_lap,
            step: tip_step,
            stretch_count: stretch,
            covers: covered_slots.iter().map(|&(c, _, _)| c).collect(),
            past_tips: Vec::new(),
            covered_by: None,
            covered_at: None,
            covered_frame: None,
            observation_id: None,
        };
        self.activations.insert(call_id, call_activation);
        if let Some(fr) = self.frames.iter_mut().rev().find(|f| f.no == tip_frame) {
            fr.calls.push(call_id);
        } else if let Some(fr) = self.frames.back_mut() {
            fr.calls.push(call_id);
        }

        // 1. Remove matched edges from the active board
        for &edge_id in matched_edge_ids {
            self.remove_edge(edge_id);
        }

        // 2. Mark all covered activations covered immediately (1-to-1) and compute each parent ActivationState
        let mut slot_by_activation_id: FxHashMap<ActivationId, ActivationState> = FxHashMap::default();
        for (step_idx, &(cid, phase_id, lap)) in covered_slots.iter().enumerate() {
            let state = ActivationState {
                activation_id: call_id,
                neuron_id,
                phase_id,
                lap,
                step: step_idx as u32,
            };
            slot_by_activation_id.insert(cid, state);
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
            if let Some(list) = self.edges_by_activation.remove(&cid) {
                touching.extend(list);
            }
        }
        let mut absorbed = Vec::new();
        let mut lifted_peers: Vec<(EdgeId, ActivationId)> = Vec::new();
        for edge_id in touching {
            let Some(edge) = self.edges.get_mut(&edge_id) else {
                continue;
            };
            let a_slot = slot_by_activation_id.get(&edge.top_a().activation_id).copied();
            let b_slot = slot_by_activation_id.get(&edge.top_b().activation_id).copied();
            match (a_slot, b_slot) {
                (Some(sa), Some(sb)) => {
                    // Both ends covered by this Call -> absorb off the board and snapshot!
                    edge.a_stack.push(sa);
                    edge.b_stack.push(sb);
                    let snap = edge.snapshot();
                    absorbed.push(snap);
                    // Clean up board maps
                    self.edges.remove(&edge_id);
                }
                (Some(sa), None) => {
                    edge.a_stack.push(sa);
                    self.edges_by_activation.entry(call_id).or_default().push(edge_id);
                    // Update every level on the opposite stack at its own height.
                    for frame in &edge.b_stack {
                        lifted_peers.push((edge_id, frame.activation_id));
                    }
                }
                (None, Some(sb)) => {
                    edge.b_stack.push(sb);
                    self.edges_by_activation.entry(call_id).or_default().push(edge_id);
                    // Update every level on the opposite stack at its own height.
                    for frame in &edge.a_stack {
                        lifted_peers.push((edge_id, frame.activation_id));
                    }
                }
                (None, None) => {}
            }
        }
        (call_id, absorbed, lifted_peers)
    }

    /// Remove an active edge cleanly from all board maps.
    fn remove_edge(&mut self, edge_id: EdgeId) -> Option<Edge> {
        let edge = self.edges.remove(&edge_id)?;
        let top_a = edge.top_a().activation_id;
        let top_b = edge.top_b().activation_id;
        if let Some(list) = self.edges_by_activation.get_mut(&top_a) {
            list.retain(|&id| id != edge_id);
        }
        if let Some(list) = self.edges_by_activation.get_mut(&top_b) {
            list.retain(|&id| id != edge_id);
        }
        Some(edge)
    }

    /// Remove matched edges from the active board before lifting or absorbing remaining neighbor edges.
    fn remove_edges(&mut self, edge_ids: &[EdgeId]) {

        // Drop each matched edge from both `self.edges` and `self.edges_by_activation`.
        for &edge_id in edge_ids {
            self.remove_edge(edge_id);
        }
    }

    /// Mark newly extended children as covered by `call_id` and compute updated Call bounds, height, and tip.
    fn mark_extended_children(
        &mut self,
        call_id: ActivationId,
        call_neuron_id: NeuronId,
        base_step: u32,
        frame_no: FrameNumber,
        new_slots: &[(ActivationId, PhaseId, u32)],
    ) -> (
        FxHashMap<ActivationId, ActivationState>,
        Position,
        Position,
        ActivationDimensions,
        bool,
        u32,
        Option<(Position, PhaseId, u32, u32)>,
    ) {

        // Seed accumulated Call bounds and metadata from the existing Call activation.
        let call = &self.activations[&call_id];
        let mut lo = call.lo.clone();
        let mut hi = call.hi.clone();
        let mut extra_dimensions = call.activation_dimensions.clone();
        let mut any_strong = call.strong;
        let mut max_height = call.height;
        let mut slot_by_activation_id: FxHashMap<ActivationId, ActivationState> = FxHashMap::default();
        let mut tip_new: Option<(Position, PhaseId, u32, u32)> = None;

        // Mark each new child covered and fold its bounds, strength, height, and latest-time tip.
        for (offset_idx, &(child_id, phase_id, lap)) in new_slots.iter().enumerate() {
            let step = base_step + offset_idx as u32;
            let state = ActivationState { activation_id: call_id, neuron_id: call_neuron_id, phase_id, lap, step };
            slot_by_activation_id.insert(child_id, state);
            let Some(child) = self.activations.get_mut(&child_id) else {
                continue;
            };
            let age = (frame_no - child.pos[0] as i64).max(0) as u32;
            child.covered_by = Some(state);
            child.covered_at = Some(age);
            child.covered_frame = Some(frame_no);
            lo = lo.lower_to(&child.lo);
            hi = hi.raise_to(&child.hi);
            if tip_new.as_ref().map_or(true, |(pos, _, _, _)| child.pos[0] >= pos[0]) {
                tip_new = Some((child.pos.clone(), phase_id, lap, step));
            }
            extra_dimensions = extra_dimensions.union(&child.activation_dimensions);
            any_strong |= child.strong;
            max_height = max_height.max(child.height + 1);
        }
        (slot_by_activation_id, lo, hi, extra_dimensions, any_strong, max_height, tip_new)
    }

    /// Apply extended children's bounds, tip (never regressing backward in time), and covers onto `call_id`.
    /// Returns the Call's resulting tip frame.
    fn apply_extension_to_call(
        &mut self,
        call_id: ActivationId,
        old_frame: FrameNumber,
        new_slots: &[(ActivationId, PhaseId, u32)],
        lo: &Position,
        hi: &Position,
        extra_dimensions: &ActivationDimensions,
        any_strong: bool,
        max_height: u32,
        tip_new: Option<(Position, PhaseId, u32, u32)>,
    ) -> FrameNumber {

        // Append newly covered children and update stretch, bounds, strength, and height.
        let Some(call) = self.activations.get_mut(&call_id) else {
            return old_frame;
        };
        call.covers.extend(new_slots.iter().map(|&(child_id, _, _)| child_id));
        call.stretch_count += new_slots.len() as u32;
        call.lo = lo.clone();
        call.hi = hi.clone();
        call.activation_dimensions = extra_dimensions.clone();
        call.strong = any_strong;
        assert!(
            (max_height as usize) <= MAX_CALL_DEPTH,
            "call depth {} exceeded MAX_CALL_DEPTH ({})",
            max_height,
            MAX_CALL_DEPTH
        );
        call.height = max_height;

        // Advance the Call's tip only when `tip_new` is at or after the current tip frame (record `past_tips` on forward time steps).
        let Some((tip_pos, tip_phase, tip_lap, tip_step)) = tip_new else {
            return old_frame;
        };
        if tip_pos[0] < call.pos[0] {
            return old_frame;
        }
        if tip_pos[0] > call.pos[0] {
            call.past_tips.push((call.pos[0] as FrameNumber, call.phase_id, call.pos.clone()));
        }
        let new_frame = tip_pos[0] as FrameNumber;
        call.pos = tip_pos;
        call.phase_id = tip_phase;
        call.lap = tip_lap;
        call.step = tip_step;
        new_frame
    }

    /// Expand every covering ancestor Call's bounds, dimensions, strength, and height while preserving its anchor `pos`.
    fn grow_ancestor_bounds(
        &mut self,
        ancestors: &[ActivationState],
        lo: &Position,
        hi: &Position,
        extra_dimensions: &ActivationDimensions,
        any_strong: bool,
        child_height: u32,
    ) {

        // Propagate bounds and height upward from nearest covering Call to the apex.
        let mut below_height = child_height;
        for state in ancestors {
            let Some(ancestor) = self.activations.get_mut(&state.activation_id) else {
                continue;
            };
            ancestor.lo = ancestor.lo.lower_to(lo);
            ancestor.hi = ancestor.hi.raise_to(hi);
            ancestor.activation_dimensions = ancestor.activation_dimensions.union(extra_dimensions);
            ancestor.strong |= any_strong;
            ancestor.height = ancestor.height.max(below_height + 1);
            assert!(
                (ancestor.height as usize) <= MAX_CALL_DEPTH,
                "call depth {} exceeded MAX_CALL_DEPTH ({})",
                ancestor.height,
                MAX_CALL_DEPTH
            );
            below_height = ancestor.height;
        }
    }

    /// Detach all remaining active edge IDs touching `new_slots` from `edges_by_activation`.
    fn take_touching_edges(&mut self, new_slots: &[(ActivationId, PhaseId, u32)]) -> FxHashSet<EdgeId> {

        // Remove each newly covered child's adjacency bucket and deduplicate shared edges.
        let mut touching: FxHashSet<EdgeId> = FxHashSet::default();
        for &(child_id, _, _) in new_slots {
            if let Some(list) = self.edges_by_activation.remove(&child_id) {
                touching.extend(list);
            }
        }
        touching
    }

    /// Absorb an extended edge into `absorber` (either `call_id` or a covering ancestor) and remove it from `self.edges`.
    fn absorb_extended_edge(
        &mut self,
        edge_id: EdgeId,
        call_id: ActivationId,
        apex: ActivationId,
        absorber: ActivationId,
        extension: &mut LiveExtension,
    ) {

        // Truncate both stack snapshots to `absorber`'s level and remove the edge from active board indexes.
        let Some(edge) = self.edges.remove(&edge_id) else {
            return;
        };
        let mut snap = edge.snapshot();
        let cut_a = edge.a_stack.iter().position(|f| f.activation_id == absorber).map_or(snap.end_a.len(), |i| i + 1);
        let cut_b = edge.b_stack.iter().position(|f| f.activation_id == absorber).map_or(snap.end_b.len(), |i| i + 1);
        snap.end_a.truncate(cut_a);
        snap.end_b.truncate(cut_b);
        if let Some(list) = self.edges_by_activation.get_mut(&apex) {
            list.retain(|&id| id != edge_id);
        }

        // Route the absorbed snapshot to the extended Call or the absorbing ancestor.
        if absorber == call_id {
            extension.absorbed.push(snap);
        } else {
            extension.ancestor_absorbed.push((absorber, snap));
        }
    }

    /// Lift one edge touching newly covered children through `chain` (`[call_id, ancestors...]`),
    /// absorbing it at the lowest Call standing on both ends or re-indexing it onto `apex`.
    fn lift_or_absorb_extended_edge(
        &mut self,
        edge_id: EdgeId,
        call_id: ActivationId,
        apex: ActivationId,
        ancestors: &[ActivationState],
        chain: &[ActivationId],
        slot_by_activation_id: &FxHashMap<ActivationId, ActivationState>,
        extension: &mut LiveExtension,
    ) {

        // Push the new Call state and covering ancestors onto whichever end(s) were newly covered.
        let Some(edge) = self.edges.get_mut(&edge_id) else {
            return;
        };
        let a_new = slot_by_activation_id.get(&edge.top_a().activation_id).copied();
        let b_new = slot_by_activation_id.get(&edge.top_b().activation_id).copied();
        if let Some(sa) = a_new {
            edge.a_stack.push(sa);
            edge.a_stack.extend(ancestors.iter().copied());
        }
        if let Some(sb) = b_new {
            edge.b_stack.push(sb);
            edge.b_stack.extend(ancestors.iter().copied());
        }

        // Absorb the edge if both ends now pass through any Call in `chain`.
        let depth_a = chain.iter().position(|id| edge.a_stack.iter().any(|f| f.activation_id == *id));
        let depth_b = chain.iter().position(|id| edge.b_stack.iter().any(|f| f.activation_id == *id));
        if let (Some(da), Some(db)) = (depth_a, depth_b) {
            self.absorb_extended_edge(edge_id, call_id, apex, chain[da.max(db)], extension);
            return;
        }

        // Otherwise keep the edge on `apex` and notify all stack levels on both ends.
        self.edges_by_activation.entry(apex).or_default().push(edge_id);
        let other_stack = if a_new.is_some() { &edge.b_stack } else { &edge.a_stack };
        extension.lifted_peers.extend(other_stack.iter().map(|frame| (edge_id, frame.activation_id)));
        extension.lifted_peers.extend(chain.iter().map(|&cid| (edge_id, cid)));
    }

    /// Extend an existing live Call `call_id` in place with newly covered activations & matched edges
    /// (uncovered or under its covering Calls).
    pub fn extend_live_call(
        &mut self,
        call_id: ActivationId,
        frame_no: FrameNumber,
        new_slots: &[(ActivationId, PhaseId, u32 /* lap */)],
        matched_edge_ids: &[EdgeId],
    ) -> LiveExtension {

        // Read existing Call metadata and its covering ancestor chain up to the apex.
        let call = &self.activations[&call_id];
        let (call_neuron_id, base_step, old_frame) = (call.neuron_id, call.stretch_count, call.pos[0] as FrameNumber);
        let ancestors = self.list_covering_states(call_id);
        let apex = ancestors.last().map_or(call_id, |s| s.activation_id);
        let mut chain: Vec<ActivationId> = vec![call_id];
        chain.extend(ancestors.iter().map(|s| s.activation_id));

        // Remove matched edges, mark new children covered, update the Call and its covering ancestors.
        self.remove_edges(matched_edge_ids);
        let (slot_by_activation_id, lo, hi, extra_dimensions, any_strong, max_height, tip_new) =
            self.mark_extended_children(call_id, call_neuron_id, base_step, frame_no, new_slots);
        let new_frame = self.apply_extension_to_call(
            call_id,
            old_frame,
            new_slots,
            &lo,
            &hi,
            &extra_dimensions,
            any_strong,
            max_height,
            tip_new,
        );
        if new_frame != old_frame {
            self.file_under_frame(call_id, new_frame);
        }
        self.grow_ancestor_bounds(&ancestors, &lo, &hi, &extra_dimensions, any_strong, max_height);

        // Lift or absorb every remaining active edge touching the newly covered children.
        let touching = self.take_touching_edges(new_slots);
        let mut extension = LiveExtension { apex, covering: chain[1..].to_vec(), ..Default::default() };
        for edge_id in touching {
            self.lift_or_absorb_extended_edge(
                edge_id,
                call_id,
                apex,
                &ancestors,
                &chain,
                &slot_by_activation_id,
                &mut extension,
            );
        }
        extension
    }

    /// List Call `activation_id` in the frame record of `frame` and in no other.
    fn file_under_frame(&mut self, activation_id: ActivationId, frame: FrameNumber) {
        for fr in self.frames.iter_mut() {
            fr.calls.retain(|&id| id != activation_id);
        }
        if let Some(fr) = self.frames.iter_mut().rev().find(|f| f.no == frame) {
            fr.calls.push(activation_id);
        } else if let Some(fr) = self.frames.back_mut() {
            fr.calls.push(activation_id);
        }
    }

    /// Rewrite live Calls and active edge stacks after open thread `child` was spliced into `parent` via Inline-Merge.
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
            self.activations.values().filter(|a| a.neuron_id == child).map(|a| a.id).collect();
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
        for activation in self.activations.values_mut() {
            if activation.neuron_id != parent {
                continue;
            }
            for tip in activation.past_tips.iter_mut() {
                if tip.1 == parent_child_phase {
                    tip.1 = tip_phase;
                }
            }
            if activation.phase_id == parent_child_phase {
                activation.phase_id = tip_phase;
            }
        }

        // Every stack is its base activation's chain of covering Calls, so rebuild the stacks that named either.
        let stale: Vec<EdgeId> = self
            .edges
            .values()
            .filter(|e| e.a_stack.iter().chain(e.b_stack.iter()).any(|f| f.neuron_id == child || f.neuron_id == parent))
            .map(|e| e.id)
            .collect();
        for edge_id in stale {
            let (base_a, base_b) = {
                let e = &self.edges[&edge_id];
                (e.a_base_activation_id, e.b_base_activation_id)
            };
            let end_a = self.build_stack_for_base(base_a);
            let end_b = self.build_stack_for_base(base_b);
            if let Some(e) = self.edges.get_mut(&edge_id) {
                e.a_stack = end_a;
                e.b_stack = end_b;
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
            call.neuron_id = parent;
            call.observation_id = None;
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
        self.edges_by_activation.remove(&call.id);
        for fr in self.frames.iter_mut() {
            fr.calls.retain(|&id| id != call.id);
        }
    }

    // ══════════════════════════════════════════════════════════════════════════
    // 5. Lookups & tree queries (used during recognition, learning, and voting)
    // ══════════════════════════════════════════════════════════════════════════

    #[inline]
    pub fn activation(&self, id: ActivationId) -> Option<&Activation> {
        self.activations.get(&id)
    }

    #[inline]
    pub fn activation_mut(&mut self, id: ActivationId) -> Option<&mut Activation> {
        self.activations.get_mut(&id)
    }

    #[inline]
    pub fn edge(&self, id: EdgeId) -> Option<&Edge> {
        self.edges.get(&id)
    }

    /// Return deduplicated active edges touching any activation in `activation_ids`.
    pub fn get_edges(&self, activation_ids: &[ActivationId]) -> Vec<&Edge> {

        // Gather unique edge IDs indexed under each activation and resolve them to `&Edge`.
        let mut seen: FxHashSet<EdgeId> = FxHashSet::default();
        for &activation_id in activation_ids {
            if let Some(ids) = self.edges_by_activation.get(&activation_id) {
                seen.extend(ids.iter().copied());
            }
        }
        seen.into_iter().filter_map(|id| self.edges.get(&id)).collect()
    }

    /// Return all active edges touching `activation_id`, oriented outward from `activation_id` so the neuron
    /// can save them into its `Observation`.
    pub fn get_activation_edges(&self, activation_id: ActivationId) -> Vec<EdgeSnapshot> {
        let mut edges = Vec::new();

        // Look up the active edge IDs indexed under `activation_id` and orient each edge outward from `activation_id`.
        if let Some(edge_ids) = self.edges_by_activation.get(&activation_id) {
            for &edge_id in edge_ids {
                if let Some(snap) = self.edge(edge_id).and_then(|e| e.snapshot_from(activation_id)) {
                    edges.push(snap);
                }
            }
        }
        edges
    }

    /// For every active edge touching `activation_id`, return each activation sitting on the opposite
    /// stack paired with that edge oriented outward from that neighbor.
    pub fn get_neighbor_edges(&self, activation_id: ActivationId) -> Vec<(ActivationId, EdgeSnapshot)> {
        let mut neighbors = Vec::new();

        // Walk every active edge incident on `activation_id`.
        let Some(edge_ids) = self.edges_by_activation.get(&activation_id) else {
            return neighbors;
        };
        for &edge_id in edge_ids {
            let Some(edge) = self.edge(edge_id) else {
                continue;
            };

            // Pick the stack on the far side of the edge from `activation_id`.
            let other_stack = if edge.a_stack.iter().any(|f| f.activation_id == activation_id) {
                &edge.b_stack
            } else {
                &edge.a_stack
            };

            // Emit one `(neighbor_activation, outward_edge)` entry for every stack level on the far side.
            for frame in other_stack {
                if let Some(snap) = edge.snapshot_from(frame.activation_id) {
                    neighbors.push((frame.activation_id, snap));
                }
            }
        }
        neighbors
    }

    /// Append active edges on `activation_id`'s apex whose stack actually contains `activation_id`.
    fn collect_edges_touching_activation<'a>(
        &'a self,
        activation_id: ActivationId,
        seen: &mut FxHashSet<EdgeId>,
        out: &mut Vec<&'a Edge>,
    ) {

        // Climb to the apex where active edges are indexed and keep those containing `activation_id`.
        let apex = self.find_apex(activation_id);
        let Some(apex_edge_ids) = self.edges_by_activation.get(&apex) else {
            return;
        };
        for &edge_id in apex_edge_ids {
            let Some(edge) = self.edges.get(&edge_id) else {
                continue;
            };
            let touches = edge
                .a_stack
                .iter()
                .chain(edge.b_stack.iter())
                .any(|frame| frame.activation_id == activation_id);
            if touches && seen.insert(edge_id) {
                out.push(edge);
            }
        }
    }

    /// Return deduplicated active edges on the board that touch any current activation
    /// of `neuron_id` (whether that activation is on the apex or covered inside an edge's stack).
    pub fn get_neuron_edges(&self, neuron_id: NeuronId) -> Vec<&Edge> {

        // Gather every deduplicated active edge touching any live activation of `neuron_id`.
        let mut seen: FxHashSet<EdgeId> = FxHashSet::default();
        let mut edges: Vec<&Edge> = Vec::new();
        for activation in self.activations.values().filter(|a| a.neuron_id == neuron_id) {
            self.collect_edges_touching_activation(activation.id, &mut seen, &mut edges);
        }
        edges
    }

    /// Uncovered apex activations whose tip stands on `frame_no`.
    pub fn apex_activations(&self, frame_no: FrameNumber) -> impl Iterator<Item = &Activation> {
        self.activations
            .values()
            .filter(move |a| a.on_apex() && (a.pos[0] as FrameNumber) == frame_no)
    }

    /// The topmost Call over `activation_id` on its `covered_by` chain (`activation_id` itself when uncovered).
    pub fn find_apex(&self, activation_id: ActivationId) -> ActivationId {
        let mut cur = activation_id;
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

    /// The Calls covering `activation_id`, nearest first, each as the state it holds on a lifted edge stack.
    pub fn list_covering_states(&self, activation_id: ActivationId) -> Vec<ActivationState> {
        let mut states = Vec::new();
        let mut cur = activation_id;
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

    /// Drop every activation whose bounds left the board, and every edge that touched one.
    pub fn prune_outside(&mut self) {
        let t = self.size[0];
        let min_frame = (self.origin[0] - (t - 1)) as FrameNumber;

        // An activation lives while at least one position it covers is inside the board.
        let dead_activations: FxHashSet<ActivationId> = self
            .activations
            .values()
            .filter(|a| !self.is_inside(&a.activation_dimensions, &a.lo, &a.hi))
            .map(|a| a.id)
            .collect();

        // Frame records older than the window go; a Call still alive stays listed in the oldest one kept.
        let mut carried: Vec<ActivationId> = Vec::new();
        while self.frames.front().map_or(false, |f| f.no < min_frame) {
            if let Some(fr) = self.frames.pop_front() {
                carried.extend(fr.calls.into_iter().filter(|activation_id| !dead_activations.contains(activation_id)));
            }
        }
        if !carried.is_empty() {
            carried.retain(|activation_id| self.activations.contains_key(activation_id));
            if let Some(fr) = self.frames.front_mut() {
                carried.extend(fr.calls.iter().copied());
                fr.calls = carried;
            }
        }
        // Drop per-frame position indexes older than the temporal window in O(1) per expired frame.
        self.position_indexes.retain(|&fno, _| fno >= min_frame);
        if dead_activations.is_empty() {
            return;
        }

        // A base activation that scrolled off in space leaves its frame's position index as well.
        for activation_id in &dead_activations {
            let Some(a) = self.activations.get(activation_id) else {
                continue;
            };
            let fno = a.pos[0] as FrameNumber;
            if a.kind == NeuronKind::Inter || fno < min_frame {
                continue;
            }
            if let Some(index) = self.position_indexes.get_mut(&fno) {
                index.remove(&a.pos, *activation_id);
            }
        }
        for fr in self.frames.iter_mut() {
            fr.events.retain(|activation_id| !dead_activations.contains(activation_id));
            fr.actions.retain(|activation_id| !dead_activations.contains(activation_id));
            fr.inferred_events.retain(|activation_id| !dead_activations.contains(activation_id));
            fr.inferred_actions.retain(|activation_id| !dead_activations.contains(activation_id));
            fr.calls.retain(|activation_id| !dead_activations.contains(activation_id));
        }

        // An edge goes once either base touch-point, or the top of either stack, left the board.
        let dead_edge_ids: Vec<EdgeId> = self
            .edges
            .values()
            .filter(|e| {
                dead_activations.contains(&e.a_base_activation_id)
                    || dead_activations.contains(&e.b_base_activation_id)
                    || dead_activations.contains(&e.top_a().activation_id)
                    || dead_activations.contains(&e.top_b().activation_id)
            })
            .map(|e| e.id)
            .collect();
        for edge_id in dead_edge_ids {
            self.remove_edge(edge_id);
        }
        for activation_id in &dead_activations {
            self.activations.remove(activation_id);
            self.edges_by_activation.remove(activation_id);
        }

        // Trim pruned child IDs and aged-off past tips on surviving live Calls
        for activation in self.activations.values_mut() {
            if !activation.covers.is_empty() {
                activation.covers.retain(|cid| !dead_activations.contains(cid));
            }
            if !activation.past_tips.is_empty() {
                activation.past_tips.retain(|(f, _, _)| *f >= min_frame);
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
        self.edges_by_activation.clear();
        self.position_indexes.clear();
        self.frame_slots.clear();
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
            for &activation_id in base_ids {
                if let Some(a) = self.activations.get(&activation_id) {
                    index.insert(&a.pos, dim_count, activation_id);
                }
            }
        }
    }
}
