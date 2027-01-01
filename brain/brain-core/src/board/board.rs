use std::collections::VecDeque;
use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHashSet};

use crate::board::{Activation, ActivationStack, ActivationState, Edge, Frame, PositionIndex};
use crate::core::{ActivationDimensions, EdgeSnapshot, Offset, Policy, Position};
use crate::dictionary::Function;
use crate::types::*;

/// Oriented active-edge lookup key `(near_top_neuron, near_top_phase, far_top_neuron, offset)`.
pub type OrientedEdgeKey = (NeuronId, PhaseId, NeuronId, Offset);

/// Ephemeral working memory spanning the declared board window `(T, X, Y, …)`.
///
/// Two primary things live on the board:
/// - `activations`: base leaves and covering interneuron Calls (a forest of trees whose roots are the apex).
/// - `edges`: active radius-1 links between adjacent base leaves sitting under different apex trees.
///
/// Everything below (`frames`, `activation_edges`, `frame_positions`, `current_frame_positions`, `function_matches`, `edge_matched_functions`) is an index.
#[derive(Clone, Debug)]
pub struct Board {
    // ── Window geometry & policy ─────────────────────────────────────────────
    /// Board size (number of points, `>= 1`) per activation dimension: `T` frames for time, extent for each spatial dimension.
    pub size: Vec<i32>,
    /// Cumulative origin of the sliding board: the current frame in time, the summed sensor shift in space.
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
    /// Active edges indexed by every `ActivationId` in either endpoint stack (`a_stack` or `b_stack`).
    pub activation_edges: FxHashMap<ActivationId, Vec<EdgeId>>,
    /// Active edges indexed by their current top endpoint neuron IDs (`top_a.neuron_id`, `top_b.neuron_id`).
    pub top_neuron_edges: FxHashMap<NeuronId, Vec<EdgeId>>,
    /// Active edges indexed by both oriented top-endpoint keys `(near_neuron, near_phase, far_neuron, offset)`.
    pub oriented_key_edges: FxHashMap<OrientedEdgeKey, Vec<EdgeId>>,
    /// Per-frame spatial trie indexing base activations by position for radius-1 neighbor lookup.
    frame_positions: FxHashMap<FrameNumber, PositionIndex>,
    /// `(neuron_dimension, board_position)` slots already claimed on the current frame (at most one base activation per slot).
    current_frame_positions: FxHashSet<(NeuronDimensionId, Position)>,
    /// Active full-stack matches grouped directly by interneuron as flat `Vec<RelationMatch>` lists.
    function_matches: FxHashMap<NeuronId, FunctionMatches>,
    /// Reverse index mapping each active `EdgeId` to the interneurons currently holding matches on it.
    edge_matched_functions: FxHashMap<EdgeId, Vec<NeuronId>>,
}

impl Board {
    // ══════════════════════════════════════════════════════════════════════════
    // 1. Setup
    // ══════════════════════════════════════════════════════════════════════════

    /// Create a fresh board with the declared size (`>= 1`) per activation dimension (index `0` is time `T`) and policy.
    pub fn new(size: Vec<i32>, policy: Policy) -> Self {

        // Validate that at least the time dimension is present and every dimension has size >= 1.
        assert!(!size.is_empty(), "board must have at least the time dimension");
        assert!(size.iter().all(|&s| s >= 1), "board size must be >= 1 in every activation dimension");
        let dim_count = size.len();

        // Initialize empty board storage and all indexes.
        Board {
            size,
            origin: Position::zeros(dim_count),
            policy,
            next_activation_id: 0,
            next_edge_id: 0,
            activations: FxHashMap::default(),
            edges: FxHashMap::default(),
            frames: VecDeque::new(),
            activation_edges: FxHashMap::default(),
            top_neuron_edges: FxHashMap::default(),
            oriented_key_edges: FxHashMap::default(),
            frame_positions: FxHashMap::default(),
            current_frame_positions: FxHashSet::default(),
            function_matches: FxHashMap::default(),
            edge_matched_functions: FxHashMap::default(),
        }
    }

    // ══════════════════════════════════════════════════════════════════════════
    // 2. Start frame & slide the board window
    // ══════════════════════════════════════════════════════════════════════════

    /// Advance the board's time origin to `no` and start a new frame record and spatial position index.
    pub fn start_frame(&mut self, no: FrameNumber, rewards: Vec<Reward>) {

        // Advance time origin, clear single-frame position tracking, and register the new frame record.
        self.origin = self.origin.with(0, no as i32);
        self.current_frame_positions.clear();
        self.frames.push_back(Frame {
            no,
            events: Vec::new(),
            actions: Vec::new(),
            inferred_events: Vec::new(),
            inferred_actions: Vec::new(),
            calls: Vec::new(),
            rewards,
        });
        self.frame_positions.insert(no, PositionIndex::new(self.size.len()));
    }

    /// Current frame number (stored in `origin[0]`).
    #[inline]
    pub fn frame_no(&self) -> FrameNumber {
        self.origin[0] as FrameNumber
    }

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
    // 3. Admit base activations & spawn radius-1 edges
    // ══════════════════════════════════════════════════════════════════════════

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
        channel: Option<ChannelId>,
        activation_dimensions: ActivationDimensions,
        window_pos: &Position,
    ) -> Option<ActivationId> {
        let pos = self.to_board_pos(window_pos, self.frame_no(), &activation_dimensions);
        self.activate_base(neuron_id, neuron_dimension, kind, channel, activation_dimensions, pos, true)
    }

    /// Add a base activation at board-coordinate `pos` on the current (latest) frame and wire its
    /// radius-1 edges to existing neighbors on frames `t - 1` and `t`.
    ///
    /// Returns `None` if `pos` falls outside the board or its `(neuron_dimension, pos)` slot was
    /// already claimed on this frame; otherwise inserts the activation and returns `Some(activation_id)`.
    #[allow(clippy::too_many_arguments)]
    pub fn activate_base(
        &mut self,
        neuron_id: NeuronId,
        neuron_dimension: NeuronDimensionId,
        kind: NeuronKind,
        channel: Option<ChannelId>,
        activation_dimensions: ActivationDimensions,
        pos: Position,
        strong: bool,
    ) -> Option<ActivationId> {
        debug_assert!(kind != NeuronKind::Inter, "activate_base expects Event or Action");
        let frame_no = self.frame_no();
        let pos = pos.with(0, frame_no as i32);

        // Reject activations that fall outside the current sliding board window.
        if !self.is_inside(&activation_dimensions, &pos) { return None; }

        // Enforce at most one base activation per `(neuron_dimension, position)` on the current frame.
        if !self.current_frame_positions.insert((neuron_dimension, pos.clone())) { return None; }

        // Allocate a leaf activation at `pos`, height 0, uncovered.
        let id = self.next_activation_id;
        self.next_activation_id += 1;
        let activation = Activation {
            id,
            neuron_id,
            kind,
            function: None,
            channel,
            activation_dimensions: activation_dimensions.clone(),
            pos: pos.clone(),
            strong,
            height: 0,
            phase_id: 0,
            lap: 0,
            step: 0,
            covers: Vec::new(),
            past_tips: Vec::new(),
            covered_by: None,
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

        // Index in `frame_positions` so later activations on frames `t` and `t + 1` find this activation.
        let dim_count = self.size.len();
        self.frame_positions
            .get_mut(&frame_no)
            .expect("position_index missing")
            .insert(&pos, dim_count, id);
        Some(id)
    }

    /// Whether a base activation at `pos` stands inside the current sliding board window.
    fn is_inside(&self, activation_dimensions: &ActivationDimensions, pos: &Position) -> bool {

        // Time: the board holds the last `T` frames.
        let t = self.size[0];
        if pos[0] < self.origin[0] - (t - 1) { return false; }

        // Space: every declared spatial activation dimension holds `[origin, origin + size)`.
        for &d in activation_dimensions.space() {
            let size = self.size[d];
            let from = self.origin[d];
            if pos[d] < from || pos[d] >= from + size { return false; }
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
        if let Some(prev) = self.frame_positions.get(&(frame_no - 1)) {
            prev.collect_neighbors(pos, &mut neighbors);
        }
        let curr = self.frame_positions.get(&frame_no).expect("position_index missing");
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
        debug_assert_ne!(
            neighbor_stack.top().activation_id,
            new_activation_id,
            "new base activation cannot share a top Call"
        );

        // Create the new stack for the edge.
        let new_activation = &self.activations[&new_activation_id];
        debug_assert!(new_activation.covered_by.is_none());
        let new_stack = ActivationStack::single(ActivationState {
            activation_id: new_activation_id,
            neuron_id: new_activation.neuron_id,
            phase_id: 0,
            lap: 0,
            step: 0,
        });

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
        let edge = Edge {
            id: edge_id,
            a_base_activation_id,
            b_base_activation_id,
            offset,
            a_stack,
            b_stack,
        };
        self.index_edge_stacks(&edge);
        self.index_edge_top_neurons(&edge);
        self.edges.insert(edge_id, edge);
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
    fn build_stack_for_base(&self, base_id: ActivationId) -> ActivationStack {
        let base = self.activations.get(&base_id).expect("base activation missing from board");

        // Bottom of every edge stack is always the base activation itself (`phase 0, lap 0, step 0`).
        let mut stack = ActivationStack::single(ActivationState {
            activation_id: base.id,
            neuron_id: base.neuron_id,
            phase_id: 0,
            lap: 0,
            step: 0,
        });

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
    // 4. Recognition shared helpers: edges, fits & match maintenance
    // ══════════════════════════════════════════════════════════════════════════

    /// Append `call_id` to the frame record matching `frame` (falling back to the latest frame).
    pub(super) fn push_call_to_frame(&mut self, call_id: ActivationId, frame: FrameNumber) {

        // Find the matching frame from newest to oldest, or append to the latest frame if aged.
        if let Some(fr) = self.frames.iter_mut().rev().find(|f| f.no == frame) {
            fr.calls.push(call_id);
        }
        else if let Some(fr) = self.frames.back_mut() {
            fr.calls.push(call_id);
        }
    }

    /// Look up which top activations of `edge_id` were newly covered in `state_by_activation_id`,
    /// clearing stale matches if at least one side is covered.
    pub(super) fn prepare_covered_edge_lift(
        &mut self,
        edge_id: EdgeId,
        state_by_activation_id: &FxHashMap<ActivationId, ActivationState>,
    ) -> Option<(Option<ActivationState>, Option<ActivationState>)> {

        // Check both top activations against `state_by_activation_id` and exit if neither was covered.
        let (top_a, top_b) = self.edges.get(&edge_id).map(|e| (e.top_a().activation_id, e.top_b().activation_id))?;
        let a_state = state_by_activation_id.get(&top_a).copied();
        let b_state = state_by_activation_id.get(&top_b).copied();
        if a_state.is_none() && b_state.is_none() { return None; }

        // Clear stale relation matches before callers mutate the edge's stacks or absorb it.
        self.clear_edge_relation_matches(edge_id);
        Some((a_state, b_state))
    }

    /// Capture `(activation_id, neuron_id, observation_id)` for each child before covering.
    pub(super) fn snapshot_covered_children(
        &self,
        covered_activations: &[(ActivationId, PhaseId, i32)],
    ) -> Vec<(ActivationId, NeuronId, Option<ObservationId>)> {

        // Read pre-cover metadata from `self.activations` for observation syncing in `Brain`.
        covered_activations
            .iter()
            .filter_map(|&(activation_id, _, _)| {
                let activation = self.activations.get(&activation_id)?;
                Some((activation_id, activation.neuron_id, activation.observation_id))
            })
            .collect()
    }

    /// Collect deduplicated active edge IDs touching any activation in `covered_activations` without detaching them.
    pub(super) fn collect_touching_edges(&self, covered_activations: &[(ActivationId, PhaseId, i32)]) -> FxHashSet<EdgeId> {

        // Read each newly covered child's adjacency list and deduplicate shared edges.
        let mut touching: FxHashSet<EdgeId> = FxHashSet::default();
        for &(child_id, _, _) in covered_activations {
            if let Some(list) = self.activation_edges.get(&child_id) {
                touching.extend(list.iter().copied());
            }
        }
        touching
    }

    /// Index `edge.id` under every `ActivationId` in `edge.a_stack` and `edge.b_stack`.
    pub(crate) fn index_edge_stacks(&mut self, edge: &Edge) {
        for frame in edge.a_stack.iter().chain(edge.b_stack.iter()) {
            self.activation_edges.entry(frame.activation_id).or_default().push(edge.id);
        }
    }

    /// Unindex `edge.id` from every `ActivationId` in `edge.a_stack` and `edge.b_stack`.
    pub(super) fn unindex_edge_stacks(&mut self, edge: &Edge) {

        // Remove `edge.id` from the adjacency list of every stack frame on both ends.
        for frame in edge.a_stack.iter().chain(edge.b_stack.iter()) {
            if let Some(list) = self.activation_edges.get_mut(&frame.activation_id) {
                list.retain(|&id| id != edge.id);
            }
        }
    }

    /// Index `edge.id` under its current top endpoint neurons and oriented top-endpoint keys.
    pub(crate) fn index_edge_top_neurons(&mut self, edge: &Edge) {
        let top_a = (edge.top_a().neuron_id, edge.top_a().phase_id);
        let top_b = (edge.top_b().neuron_id, edge.top_b().phase_id);
        self.index_top_endpoint_pair(edge.id, top_a, top_b, &edge.offset);
    }

    /// Unindex `edge.id` from its current top endpoint neurons and oriented top-endpoint keys.
    pub(super) fn unindex_edge_top_neurons(&mut self, edge: &Edge) {
        let top_a = (edge.top_a().neuron_id, edge.top_a().phase_id);
        let top_b = (edge.top_b().neuron_id, edge.top_b().phase_id);
        self.unindex_top_endpoint_pair(edge.id, top_a, top_b, &edge.offset);
    }

    /// Update `top_neuron_edges` and `oriented_key_edges` when lifting `edge_id` changes its top endpoints.
    pub(super) fn retarget_edge_top_neurons(
        &mut self,
        edge_id: EdgeId,
        old_top_a: (NeuronId, PhaseId),
        old_top_b: (NeuronId, PhaseId),
        new_top_a: (NeuronId, PhaseId),
        new_top_b: (NeuronId, PhaseId),
        offset: &Offset,
    ) {
        if old_top_a == new_top_a && old_top_b == new_top_b { return; }
        self.unindex_top_endpoint_pair(edge_id, old_top_a, old_top_b, offset);
        self.index_top_endpoint_pair(edge_id, new_top_a, new_top_b, offset);
    }

    /// Insert `edge_id` into both `top_neuron_edges` and `oriented_key_edges` (deduplicated on self-matches).
    pub(super) fn index_top_endpoint_pair(
        &mut self,
        edge_id: EdgeId,
        top_a: (NeuronId, PhaseId),
        top_b: (NeuronId, PhaseId),
        offset: &Offset,
    ) {

        // Index both top endpoint neurons and both oriented `(near, phase, far, offset)` keys.
        self.top_neuron_edges.entry(top_a.0).or_default().push(edge_id);
        if top_b.0 != top_a.0 {
            self.top_neuron_edges.entry(top_b.0).or_default().push(edge_id);
        }
        let key_a = (top_a.0, top_a.1, top_b.0, offset.clone());
        let key_b = (top_b.0, top_b.1, top_a.0, offset.negated());
        let same_oriented = key_a == key_b;
        self.oriented_key_edges.entry(key_a).or_default().push(edge_id);
        if !same_oriented {
            self.oriented_key_edges.entry(key_b).or_default().push(edge_id);
        }
    }

    /// Remove `edge_id` from both `top_neuron_edges` and `oriented_key_edges` (deduplicated on self-matches).
    pub(super) fn unindex_top_endpoint_pair(
        &mut self,
        edge_id: EdgeId,
        top_a: (NeuronId, PhaseId),
        top_b: (NeuronId, PhaseId),
        offset: &Offset,
    ) {

        // Remove from both top-neuron buckets and both oriented-key buckets, pruning empty entries.
        self.remove_top_neuron_edge(top_a.0, edge_id);
        if top_b.0 != top_a.0 {
            self.remove_top_neuron_edge(top_b.0, edge_id);
        }
        let key_a = (top_a.0, top_a.1, top_b.0, offset.clone());
        let key_b = (top_b.0, top_b.1, top_a.0, offset.negated());
        let same_oriented = key_a == key_b;
        self.remove_oriented_key_edge(&key_a, edge_id);
        if !same_oriented {
            self.remove_oriented_key_edge(&key_b, edge_id);
        }
    }

    /// Remove `edge_id` from `self.top_neuron_edges[neuron_id]`, pruning the bucket when empty.
    fn remove_top_neuron_edge(&mut self, neuron_id: NeuronId, edge_id: EdgeId) {

        // Swap-remove `edge_id` in O(1) write and drop the map entry if no edges remain.
        let Some(list) = self.top_neuron_edges.get_mut(&neuron_id) else { return; };
        if let Some(pos) = list.iter().position(|&id| id == edge_id) {
            list.swap_remove(pos);
        }
        if list.is_empty() {
            self.top_neuron_edges.remove(&neuron_id);
        }
    }

    /// Remove `edge_id` from `self.oriented_key_edges[key]`, pruning the bucket when empty.
    fn remove_oriented_key_edge(&mut self, key: &OrientedEdgeKey, edge_id: EdgeId) {

        // Swap-remove `edge_id` in O(1) write and drop the map entry if no edges remain.
        let Some(list) = self.oriented_key_edges.get_mut(key) else { return; };
        if let Some(pos) = list.iter().position(|&id| id == edge_id) {
            list.swap_remove(pos);
        }
        if list.is_empty() {
            self.oriented_key_edges.remove(key);
        }
    }

    /// Active edge IDs whose top endpoint on either side is `neuron_id`.
    #[inline]
    pub fn top_neuron_edge_ids(&self, neuron_id: NeuronId) -> &[EdgeId] {
        self.top_neuron_edges.get(&neuron_id).map_or(&[], Vec::as_slice)
    }

    /// Active edge IDs matching oriented top-endpoint key `(near_neuron, near_phase, far_neuron, offset)`.
    #[inline]
    pub fn oriented_key_edge_ids(
        &self,
        near_neuron: NeuronId,
        near_phase: PhaseId,
        far_neuron: NeuronId,
        offset: &Offset,
    ) -> &[EdgeId] {
        self.oriented_key_edges
            .get(&(near_neuron, near_phase, far_neuron, offset.clone()))
            .map_or(&[], Vec::as_slice)
    }

    /// Return the shorter `top_neuron_edges` bucket for `(neuron_a_id, neuron_b_id)` in O(1).
    #[inline]
    pub fn candidate_edge_ids_for_pair(&self, neuron_a_id: NeuronId, neuron_b_id: NeuronId) -> &[EdgeId] {
        let edges_a = self.top_neuron_edge_ids(neuron_a_id);
        if neuron_a_id == neuron_b_id { return edges_a; }
        let edges_b = self.top_neuron_edge_ids(neuron_b_id);
        if edges_a.len() <= edges_b.len() { edges_a } else { edges_b }
    }

    /// Remove matched edges from the active board before lifting or absorbing remaining neighbor edges.
    pub(super) fn remove_edges(&mut self, edge_ids: &[EdgeId]) {

        // Drop each matched edge from both `self.edges` and `self.activation_edges`.
        for &edge_id in edge_ids {
            self.remove_edge(edge_id);
        }
    }

    /// Remove an active edge cleanly from all board maps and stored function matches.
    fn remove_edge(&mut self, edge_id: EdgeId) -> Option<Edge> {

        // Remove the edge, clear its entries from stored function matches, and drop it from stack lists.
        let edge = self.edges.remove(&edge_id)?;
        self.clear_edge_relation_matches(edge_id);
        self.unindex_edge_stacks(&edge);
        self.unindex_edge_top_neurons(&edge);
        Some(edge)
    }

    /// Borrow the stored `FunctionMatches` for `interneuron_id`, if any active edges currently match it.
    #[inline]
    pub(super) fn function_matches(&self, interneuron_id: NeuronId) -> Option<&FunctionMatches> {
        self.function_matches.get(&interneuron_id)
    }

    /// Clear stale matches on `edge_ids`, store every incoming `FunctionMatches` batch on `Board`,
    /// and return `(interneuron_id, new_matches_start)` offsets marking where each function's newly
    /// appended matches begin.
    pub fn set_edges_matches(
        &mut self,
        edge_ids: &[EdgeId],
        batches: Vec<FunctionMatches>,
    ) -> Vec<(NeuronId, usize)> {

        // Clear stale matches on `edge_ids` first so incoming matches never duplicate existing entries.
        self.clear_edges_matches(edge_ids);

        // Append every incoming per-function match batch and record where its newly added matches start.
        let mut new_match_starts = Vec::with_capacity(batches.len());
        for batch in batches {
            let interneuron_id = batch.interneuron_id;
            if let Some(new_matches_start) = self.store_function_matches(batch) {
                new_match_starts.push((interneuron_id, new_matches_start));
            }
        }
        new_match_starts
    }

    /// Clear stale matches across `edge_ids` for all functions.
    fn clear_edges_matches(&mut self, edge_ids: &[EdgeId]) {

        // Remove every function's matches referencing each edge in `edge_ids`.
        for &edge_id in edge_ids {
            self.clear_edge_relation_matches(edge_id);
        }
    }

    /// Append one `FunctionMatches` batch into `self.function_matches` and update `self.edge_matched_functions`.
    /// Returns the starting slice index of the newly appended matches inside `self.function_matches[id].matches`.
    pub fn store_function_matches(&mut self, mut batch: FunctionMatches) -> Option<usize> {

        // Keep only live-function matches whose edges are still active on the board, filtering in place.
        if batch.function.is_none() || batch.matches.is_empty() { return None; }
        batch.matches.retain(|relation_match| self.edges.contains_key(&relation_match.edge_id));
        if batch.matches.is_empty() { return None; }

        // Index each matched edge under `edge_matched_functions` in O(1) (matches on the same edge are adjacent).
        let interneuron_id = batch.interneuron_id;
        for relation_match in &batch.matches {
            let bucket = self.edge_matched_functions.entry(relation_match.edge_id).or_default();
            if bucket.last() != Some(&interneuron_id) {
                bucket.push(interneuron_id);
            }
        }

        // Merge into the interneuron's stored matches, returning where the newly appended slice begins.
        if let Some(existing) = self.function_matches.get_mut(&interneuron_id) {
            let new_matches_start = existing.matches.len();
            existing.function = batch.function;
            existing.matches.extend(batch.matches);
            return Some(new_matches_start);
        }
        self.function_matches.insert(interneuron_id, batch);
        Some(0)
    }

    /// Strip all stored matches belonging to `interneuron_id` across the board.
    pub fn clear_relation_matches(&mut self, interneuron_id: NeuronId) {

        // Drop `interneuron_id`'s stored matches in O(1) and unindex it from the edges that held them.
        let Some(removed) = self.function_matches.remove(&interneuron_id) else { return; };
        for relation_match in removed.matches {
            self.remove_function_from_edge_index(relation_match.edge_id, interneuron_id);
        }
    }

    /// Clear all stored matches referencing `edge_id` across every function (used before lift or removal).
    pub(super) fn clear_edge_relation_matches(&mut self, edge_id: EdgeId) {

        // Drop `edge_id`'s reverse-index bucket and remove its entries only from those functions.
        let Some(interneuron_ids) = self.edge_matched_functions.remove(&edge_id) else { return; };
        for interneuron_id in interneuron_ids {
            self.remove_edge_from_function_matches(interneuron_id, edge_id);
        }
    }

    /// Remove every match referencing `edge_id` from `interneuron_id`'s stored matches, pruning when empty.
    fn remove_edge_from_function_matches(&mut self, interneuron_id: NeuronId, edge_id: EdgeId) {

        // Retain only matches on other edges and remove the entry if no matches remain.
        let Some(entry) = self.function_matches.get_mut(&interneuron_id) else { return; };
        entry.matches.retain(|relation_match| relation_match.edge_id != edge_id);
        if entry.matches.is_empty() {
            self.function_matches.remove(&interneuron_id);
        }
    }

    /// Remove `interneuron_id` from `edge_matched_functions[edge_id]`, pruning the bucket when empty.
    fn remove_function_from_edge_index(&mut self, edge_id: EdgeId, interneuron_id: NeuronId) {

        // Strip `interneuron_id` and drop the edge entry if no functions still reference it.
        let Some(bucket) = self.edge_matched_functions.get_mut(&edge_id) else { return; };
        bucket.retain(|&id| id != interneuron_id);
        if bucket.is_empty() {
            self.edge_matched_functions.remove(&edge_id);
        }
    }

    // ══════════════════════════════════════════════════════════════════════════
    // 7. Learning: refresh Call functions & rewrite Call trees (Inline-Merge)
    // ══════════════════════════════════════════════════════════════════════════

    /// Update or clear `activation.function` on all Calls of `interneuron_id` after learning mutated or emptied it.
    pub fn set_call_functions(&mut self, interneuron_id: NeuronId, function: Option<Arc<Function>>) {

        // Keep standing Calls on the board pointing at the latest `Function` after `update_functions`.
        for activation in self.activations.values_mut() {
            if activation.kind == NeuronKind::Inter && activation.neuron_id == interneuron_id {
                activation.function = function.clone();
            }
        }
    }

    /// Rewrite live Calls and active edge stacks after open thread `child` was spliced into `parent` via Inline-Merge.
    /// A live Call of `child` under a Call of `parent` hands its covered activations to that Call and leaves.
    /// A live Call of `child` standing bare becomes a Call of `parent` in place.
    /// Returns the `EdgeId`s whose stacks were rebuilt so `Brain` can refresh their `relation_matches`.
    pub fn inline_child_calls(
        &mut self,
        child: NeuronId,
        parent: NeuronId,
        parent_child_phase: PhaseId,
        child_to_parent_phase: &FxHashMap<PhaseId, PhaseId>,
        tip_phase: PhaseId,
    ) -> Vec<EdgeId> {

        // Collect all live Calls of `child` in deterministic order and splice or relabel them.
        let mut child_calls: Vec<ActivationId> =
            self.activations.values().filter(|a| a.neuron_id == child).map(|a| a.id).collect();
        child_calls.sort_unstable();
        self.apply_inline_to_child_calls(&child_calls, parent, parent_child_phase, child_to_parent_phase);

        // Update parent Call tips and rebuild stacks on every active edge mentioning `child` or `parent`.
        self.update_parent_inline_tips(parent, parent_child_phase, tip_phase);
        let stale: Vec<EdgeId> = self
            .edges
            .values()
            .filter(|e| e.a_stack.iter().chain(e.b_stack.iter()).any(|f| f.neuron_id == child || f.neuron_id == parent))
            .map(|e| e.id)
            .collect();
        self.rebuild_inline_edge_stacks(&stale);
        stale
    }

    /// Apply inline-merge rewriting across all live Calls of `child` on the board.
    fn apply_inline_to_child_calls(
        &mut self,
        child_calls: &[ActivationId],
        parent: NeuronId,
        parent_child_phase: PhaseId,
        child_to_parent_phase: &FxHashMap<PhaseId, PhaseId>,
    ) {

        // Absorb covered child Calls into their parent Call, or relabel bare child Calls in place.
        for &cid in child_calls {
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
    }

    /// Turn a live child Call that no parent Call covers into a Call of `parent` in place.
    fn relabel_bare_child_call(
        &mut self,
        call_id: ActivationId,
        parent: NeuronId,
        child_to_parent_phase: &FxHashMap<PhaseId, PhaseId>,
    ) {

        // Retarget the bare child Call to `parent` and collect its covered entries.
        let Some(covers) = self.retarget_bare_child_call(call_id, parent, child_to_parent_phase) else { return; };

        // Update each covered child's `covered_by` state to match `parent` and its remapped phase.
        for (gid, _, _) in covers {
            let Some(state) = self.activations.get_mut(&gid).and_then(|g| g.covered_by.as_mut()) else { continue; };
            if state.activation_id != call_id { continue; }
            state.neuron_id = parent;
            state.phase_id = child_to_parent_phase.get(&state.phase_id).copied().unwrap_or(state.phase_id);
        }
    }

    /// Retarget `call_id` to `parent`, remap its tip, `covers`, and `past_tips`, and return a copy of `covers`.
    fn retarget_bare_child_call(
        &mut self,
        call_id: ActivationId,
        parent: NeuronId,
        child_to_parent_phase: &FxHashMap<PhaseId, PhaseId>,
    ) -> Option<Vec<(ActivationId, PhaseId, i32)>> {

        // Update the Call's neuron identity, tip phase, and covered phase records in place.
        let call = self.activations.get_mut(&call_id)?;
        call.neuron_id = parent;
        call.observation_id = None;
        call.phase_id = child_to_parent_phase.get(&call.phase_id).copied().unwrap_or(call.phase_id);
        call.covers.iter_mut().for_each(|(_, phase_id, _)| {
            *phase_id = child_to_parent_phase.get(phase_id).copied().unwrap_or(*phase_id);
        });

        // Remap past tip phases and return the updated cover list for updating covered children.
        for tip in call.past_tips.iter_mut() {
            tip.1 = child_to_parent_phase.get(&tip.1).copied().unwrap_or(tip.1);
        }
        Some(call.covers.clone())
    }

    /// Hand the activations a live child Call covers to the parent Call over it, then drop the child Call.
    fn absorb_child_call(
        &mut self,
        call: &Activation,
        slot: ActivationState,
        child_to_parent_phase: &FxHashMap<PhaseId, PhaseId>,
    ) {

        // Reparent every grandchild of `call` onto `parent_id` and record all spliced cover entries.
        let parent_id = slot.activation_id;
        let spliced_covers = self.reparent_inlined_grandchildren(&call.covers, slot, child_to_parent_phase);
        let tip_child = call
            .covers
            .iter()
            .map(|&(g, _, _)| g)
            .find(|g| self.activations.get(g).and_then(|a| a.covered_by).map_or(false, |s| s.step == call.step));

        // Splice the covered activations into the parent Call where the child Call stood.
        let (old_covers, parent_step) = {
            let p = &self.activations[&parent_id];
            (p.covers.clone(), p.step)
        };
        let tip_cover = old_covers
            .iter()
            .map(|&(c, _, _)| c)
            .find(|c| self.activations.get(c).and_then(|a| a.covered_by).map_or(false, |s| s.step == parent_step));
        let covers = Self::splice_inlined_covers(&old_covers, call.id, &spliced_covers);

        // Renumber steps along the spliced parent Call and update its height and tip metadata.
        let max_height = self.renumber_parent_cover_steps(parent_id, &covers);
        let tip_of_parent = if tip_cover == Some(call.id) { tip_child } else { tip_cover };
        let tip_state = tip_of_parent.and_then(|t| self.activations.get(&t)).and_then(|a| a.covered_by);
        if let Some(p) = self.activations.get_mut(&parent_id) {
            p.covers = covers;
            p.height = max_height + 1;
            p.phase_id = tip_state.map_or(p.phase_id, |state| state.phase_id);
            p.step = tip_state.map_or(p.step, |state| state.step);
        }

        // Remove the absorbed child Call from the board and every frame's call list.
        self.activations.remove(&call.id);
        self.activation_edges.remove(&call.id);
        for fr in self.frames.iter_mut() {
            fr.calls.retain(|&id| id != call.id);
        }
    }

    /// Reparent each surviving grandchild onto `slot.activation_id` and return all spliced `(id, phase_id, lap)` entries.
    fn reparent_inlined_grandchildren(
        &mut self,
        child_covers: &[(ActivationId, PhaseId, i32)],
        slot: ActivationState,
        child_to_parent_phase: &FxHashMap<PhaseId, PhaseId>,
    ) -> Vec<(ActivationId, PhaseId, i32)> {

        // Map every covered entry of the child Call into the parent Call, updating live grandchildren in place.
        let mut spliced_covers: Vec<(ActivationId, PhaseId, i32)> = Vec::with_capacity(child_covers.len());
        for &(gid, old_phase, _) in child_covers {
            let phase_id = child_to_parent_phase.get(&old_phase).copied().unwrap_or(old_phase);
            spliced_covers.push((gid, phase_id, slot.lap));
            let Some(g) = self.activations.get_mut(&gid) else { continue; };
            let Some(old) = g.covered_by else { continue; };
            g.covered_by = Some(ActivationState {
                activation_id: slot.activation_id,
                neuron_id: slot.neuron_id,
                phase_id,
                lap: slot.lap,
                step: old.step,
            });
        }
        spliced_covers
    }

    /// Replace `child_call_id` inside `old_covers` with `spliced_covers` (or append if already absent).
    fn splice_inlined_covers(
        old_covers: &[(ActivationId, PhaseId, i32)],
        child_call_id: ActivationId,
        spliced_covers: &[(ActivationId, PhaseId, i32)],
    ) -> Vec<(ActivationId, PhaseId, i32)> {

        // Copy `old_covers` in order, expanding `child_call_id` into `spliced_covers` where it stood.
        let mut covers: Vec<(ActivationId, PhaseId, i32)> =
            Vec::with_capacity(old_covers.len() + spliced_covers.len());
        let mut replaced_child = false;
        for &entry in old_covers {
            if entry.0 == child_call_id {
                covers.extend(spliced_covers.iter().copied());
                replaced_child = true;
            }
            else {
                covers.push(entry);
            }
        }
        if !replaced_child {
            covers.extend(spliced_covers.iter().copied());
        }
        covers
    }

    /// Renumber `covered_by.step` sequentially along `covers` for `parent_id` and return the max child height.
    fn renumber_parent_cover_steps(
        &mut self,
        parent_id: ActivationId,
        covers: &[(ActivationId, PhaseId, i32)],
    ) -> u32 {

        // Steps count every covered activation, so renumber live entries owned by `parent_id` in order.
        let mut max_height = 0u32;
        for (k, &(c, _, _)) in covers.iter().enumerate() {
            let Some(a) = self.activations.get_mut(&c) else { continue; };
            max_height = max_height.max(a.height);
            let Some(state) = a.covered_by.as_mut() else { continue; };
            if state.activation_id == parent_id {
                state.step = k as u32;
            }
        }
        max_height
    }

    /// Update tip and past-tip phases on live Calls of `parent` whose tip stood on `parent_child_phase`.
    fn update_parent_inline_tips(&mut self, parent: NeuronId, parent_child_phase: PhaseId, tip_phase: PhaseId) {

        // Rewrite `phase_id`, `past_tips`, and any surviving `covers` phase entries on Calls of `parent`.
        for activation in self.activations.values_mut() {
            if activation.neuron_id != parent { continue; }
            activation
                .past_tips
                .iter_mut()
                .filter(|tip| tip.1 == parent_child_phase)
                .for_each(|tip| tip.1 = tip_phase);
            activation
                .covers
                .iter_mut()
                .filter(|(_, phase_id, _)| *phase_id == parent_child_phase)
                .for_each(|(_, phase_id, _)| *phase_id = tip_phase);
            if activation.phase_id == parent_child_phase {
                activation.phase_id = tip_phase;
            }
        }
    }

    /// Rebuild stacks on all active edges in `stale` from their base activations' `covered_by` chains.
    fn rebuild_inline_edge_stacks(&mut self, stale: &[EdgeId]) {

        // Clear stale relation matches and reconstruct `a_stack`, `b_stack`, and `activation_edges` in place.
        for &edge_id in stale {
            self.clear_edge_relation_matches(edge_id);
            let Some(mut edge) = self.edges.remove(&edge_id) else {
                continue;
            };
            self.unindex_edge_stacks(&edge);
            self.unindex_edge_top_neurons(&edge);
            edge.a_stack = self.build_stack_for_base(edge.a_base_activation_id);
            edge.b_stack = self.build_stack_for_base(edge.b_base_activation_id);
            self.index_edge_stacks(&edge);
            self.index_edge_top_neurons(&edge);
            self.edges.insert(edge_id, edge);
        }
    }

    // ══════════════════════════════════════════════════════════════════════════
    // 8. Lookups & tree queries (recognition, learning, voting)
    // ══════════════════════════════════════════════════════════════════════════

    #[inline]
    pub fn activation(&self, id: ActivationId) -> Option<&Activation> {
        self.activations.get(&id)
    }

    #[inline]
    pub fn activation_mut(&mut self, id: ActivationId) -> Option<&mut Activation> {
        self.activations.get_mut(&id)
    }

    /// Deepest hierarchy height among live activations in `activation_ids` (`0` if empty or all base).
    pub fn max_height(&self, activation_ids: &[ActivationId]) -> usize {

        // Scan the requested activations and return their maximum `height` (`0` when none exist).
        activation_ids
            .iter()
            .filter_map(|&activation_id| self.activation(activation_id))
            .map(|activation| activation.height as usize)
            .max()
            .unwrap_or(0)
    }

    #[inline]
    pub fn edge(&self, id: EdgeId) -> Option<&Edge> {
        self.edges.get(&id)
    }

    /// Resolve `edge_ids` to live `&Edge` references currently present on the board.
    pub fn get_edges_by_ids(&self, edge_ids: &[EdgeId]) -> Vec<&Edge> {
        edge_ids.iter().filter_map(|edge_id| self.edges.get(edge_id)).collect()
    }

    /// Return deduplicated active edges touching any activation in `activation_ids`.
    pub fn get_activations_edges(&self, activation_ids: &[ActivationId]) -> Vec<&Edge> {
        self.get_edges_by_ids(&self.get_activations_edge_ids(activation_ids))
    }

    /// Return deduplicated active `EdgeId`s touching any activation in `activation_ids`.
    pub fn get_activations_edge_ids(&self, activation_ids: &[ActivationId]) -> Vec<EdgeId> {

        // Gather unique live edge IDs indexed under each activation in `activation_ids`.
        let mut seen: FxHashSet<EdgeId> = FxHashSet::default();
        for &activation_id in activation_ids {
            if let Some(ids) = self.activation_edges.get(&activation_id) {
                seen.extend(ids.iter().copied());
            }
        }
        seen.into_iter().filter(|id| self.edges.contains_key(id)).collect()
    }

    /// Return all active edges touching `activation_id`, oriented outward from `activation_id` so the neuron
    /// can save them into its `Observation`.
    pub fn get_activation_edges(&self, activation_id: ActivationId) -> Vec<EdgeSnapshot> {
        let mut edges = Vec::new();

        // Look up the active edge IDs indexed under `activation_id` and orient each edge outward from `activation_id`.
        if let Some(edge_ids) = self.activation_edges.get(&activation_id) {
            for &edge_id in edge_ids {
                if let Some(snap) = self.edge(edge_id).and_then(|e| e.snapshot_from(activation_id)) {
                    edges.push(snap);
                }
            }
        }
        edges
    }

    /// Return deduplicated `(neighbor_top_neuron_id, oriented_offset)` keys for all active edges touching `activation_id`.
    pub fn get_activation_neighbor_keys(&self, activation_id: ActivationId) -> Vec<(NeuronId, Offset)> {

        // Extract oriented `(far_top_neuron, offset)` pairs directly from indexed edges without allocating snapshots.
        let Some(edge_ids) = self.activation_edges.get(&activation_id) else { return Vec::new(); };
        let mut neighbors = Vec::with_capacity(edge_ids.len());
        for &edge_id in edge_ids {
            let Some(edge) = self.edge(edge_id) else { continue; };
            if edge.a_stack.contains_activation(activation_id) {
                neighbors.push((edge.top_b().neuron_id, edge.offset.clone()));
            }
            else if edge.b_stack.contains_activation(activation_id) {
                neighbors.push((edge.top_a().neuron_id, edge.offset.negated()));
            }
        }
        neighbors.sort_unstable();
        neighbors.dedup();
        neighbors
    }

    /// For every active edge touching `activation_id`, return each activation sitting on the opposite
    /// stack paired with that edge oriented outward from that neighbor.
    pub fn get_neighbor_edges(&self, activation_id: ActivationId) -> Vec<(ActivationId, EdgeSnapshot)> {
        let mut neighbors = Vec::new();

        // Walk every active edge incident on `activation_id`.
        let Some(edge_ids) = self.activation_edges.get(&activation_id) else {
            return neighbors;
        };
        for &edge_id in edge_ids {
            let Some(edge) = self.edge(edge_id) else {
                continue;
            };

            // Pick the stack on the far side of the edge from `activation_id`.
            let other_stack = if edge.a_stack.contains_activation(activation_id) {
                &edge.b_stack
            }
            else {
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

    /// Append active edges directly indexed under `activation_id` into `out` without duplicates.
    fn collect_edges_touching_activation<'a>(
        &'a self,
        activation_id: ActivationId,
        seen: &mut FxHashSet<EdgeId>,
        out: &mut Vec<&'a Edge>,
    ) {

        // Read `activation_edges[activation_id]` directly and emit each unseen live edge.
        let Some(edge_ids) = self.activation_edges.get(&activation_id) else {
            return;
        };
        for &edge_id in edge_ids {
            if !seen.insert(edge_id) {
                continue;
            }
            if let Some(edge) = self.edges.get(&edge_id) {
                out.push(edge);
            }
        }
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

    /// Return the latest frame covered by `activation_id` (`pos[0]` for base; max live covered leaf `pos[0]` for Calls).
    pub fn latest_covered_frame(&self, activation_id: ActivationId) -> FrameNumber {
        let Some(root) = self.activations.get(&activation_id) else { return 0; };
        if root.kind != NeuronKind::Inter { return root.pos[0] as FrameNumber; }
        self.max_covered_leaf_frame(activation_id, root.pos[0] as FrameNumber)
    }

    /// Walk live covered descendants of `root_id` and return the maximum base leaf `pos[0]` (or `fallback`).
    fn max_covered_leaf_frame(&self, root_id: ActivationId, fallback: FrameNumber) -> FrameNumber {

        // Traverse the live cover hierarchy iteratively to find the most recent covered base frame.
        let mut latest = fallback;
        let mut stack = vec![root_id];
        while let Some(id) = stack.pop() {
            let Some(activation) = self.activations.get(&id) else { continue; };
            if activation.kind == NeuronKind::Inter {
                stack.extend(activation.covers.iter().map(|&(child_id, _, _)| child_id));
            }
            else {
                latest = latest.max(activation.pos[0] as FrameNumber);
            }
        }
        latest
    }

    // ══════════════════════════════════════════════════════════════════════════
    // 9. End-of-frame pruning
    // ══════════════════════════════════════════════════════════════════════════

    /// Drop activations, edges, and frame records that fell outside the sliding board window.
    pub fn prune_outside(&mut self) {

        // Find every base activation outside the window and every Call with no surviving covered child.
        let t = self.size[0];
        let min_frame = (self.origin[0] - (t - 1)) as FrameNumber;
        let dead_activations = self.collect_dead_activations();

        // Expire old frame records and temporal position indexes, then exit early if nothing died.
        self.expire_old_frames(min_frame, &dead_activations);
        self.frame_positions.retain(|&fno, _| fno >= min_frame);
        if dead_activations.is_empty() { return; }

        // Remove dead activations from spatial indexes, frame records, edges, and primary maps.
        self.prune_spatial_frame_positions(min_frame, &dead_activations);
        self.prune_frame_lists(&dead_activations);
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
        self.remove_edges(&dead_edge_ids);
        self.remove_dead_activations_and_trim(min_frame, &dead_activations);
    }

    /// Collect dead activations bottom-up: base activations outside the window, then Calls with no live covered child.
    fn collect_dead_activations(&self) -> FxHashSet<ActivationId> {

        // Start with base activations whose single position fell outside the sliding board window.
        let mut dead_activations = self.collect_dead_base_activations();

        // Mark Calls dead in ascending height order whenever none of their covered children survives.
        self.mark_dead_calls_bottom_up(&mut dead_activations);
        dead_activations
    }

    /// Collect every base activation whose single position has left the sliding board window.
    fn collect_dead_base_activations(&self) -> FxHashSet<ActivationId> {
        self.activations
            .values()
            .filter(|a| a.kind != NeuronKind::Inter && !self.is_inside(&a.activation_dimensions, &a.pos))
            .map(|a| a.id)
            .collect()
    }

    /// Mark Calls dead in ascending `height` order whenever none of their covered children remains alive.
    fn mark_dead_calls_bottom_up(&self, dead_activations: &mut FxHashSet<ActivationId>) {

        // Sort Calls by ascending height so every child Call is decided before any Call covering it.
        let mut calls: Vec<(u32, ActivationId)> = self
            .activations
            .values()
            .filter(|a| a.kind == NeuronKind::Inter)
            .map(|a| (a.height, a.id))
            .collect();
        calls.sort_unstable();

        // A Call survives iff at least one child in `covers` is still present on the board and alive.
        for (_, call_id) in calls {
            let has_live_child = self.activations[&call_id]
                .covers
                .iter()
                .any(|&(child_id, _, _)| self.activations.contains_key(&child_id) && !dead_activations.contains(&child_id));
            if !has_live_child {
                dead_activations.insert(call_id);
            }
        }
    }

    /// Drop expired frame records older than `min_frame`, carrying still-alive Calls onto the oldest kept frame.
    fn expire_old_frames(&mut self, min_frame: FrameNumber, dead_activations: &FxHashSet<ActivationId>) {

        // Pop expired frames while keeping track of any Calls that still span inside the window.
        let mut carried: Vec<ActivationId> = Vec::new();
        while self.frames.front().map_or(false, |f| f.no < min_frame) {
            if let Some(fr) = self.frames.pop_front() {
                carried.extend(fr.calls.into_iter().filter(|activation_id| !dead_activations.contains(activation_id)));
            }
        }
        if carried.is_empty() {
            return;
        }

        // Re-attach surviving Calls to the frontmost retained frame record.
        carried.retain(|activation_id| self.activations.contains_key(activation_id));
        if let Some(fr) = self.frames.front_mut() {
            carried.extend(fr.calls.iter().copied());
            fr.calls = carried;
        }
    }

    /// Remove spatially scrolled-off base activations in `dead_activations` from retained frame position indexes.
    fn prune_spatial_frame_positions(&mut self, min_frame: FrameNumber, dead_activations: &FxHashSet<ActivationId>) {

        // Unindex base activations whose frame is still inside the temporal window.
        for activation_id in dead_activations {
            let Some(activation) = self.activations.get(activation_id) else {
                continue;
            };
            let fno = activation.pos[0] as FrameNumber;
            if activation.kind == NeuronKind::Inter || fno < min_frame {
                continue;
            }
            if let Some(index) = self.frame_positions.get_mut(&fno) {
                index.remove(&activation.pos, *activation_id);
            }
        }
    }

    /// Strip `dead_activations` from all retained frame records.
    fn prune_frame_lists(&mut self, dead_activations: &FxHashSet<ActivationId>) {

        // Retain only live activations in every frame bucket.
        for fr in self.frames.iter_mut() {
            fr.events.retain(|activation_id| !dead_activations.contains(activation_id));
            fr.actions.retain(|activation_id| !dead_activations.contains(activation_id));
            fr.inferred_events.retain(|activation_id| !dead_activations.contains(activation_id));
            fr.inferred_actions.retain(|activation_id| !dead_activations.contains(activation_id));
            fr.calls.retain(|activation_id| !dead_activations.contains(activation_id));
        }
    }

    /// Remove all dead activations from primary board maps and trim dead children and aged tips on survivors.
    fn remove_dead_activations_and_trim(
        &mut self,
        min_frame: FrameNumber,
        dead_activations: &FxHashSet<ActivationId>,
    ) {

        // Delete dead activations from primary storage and per-activation edge lookup.
        dead_activations.iter().for_each(|activation_id| {
            self.activations.remove(activation_id);
            self.activation_edges.remove(activation_id);
        });

        // Trim aged-off past tips on surviving live Calls (keep `covers` so pruned `(phase_id, lap)` entries never reopen).
        for activation in self.activations.values_mut() {
            if !activation.past_tips.is_empty() {
                activation.past_tips.retain(|(f, _, _)| *f >= min_frame);
            }
        }
    }

    // ══════════════════════════════════════════════════════════════════════════
    // 10. Reset & backup restore
    // ══════════════════════════════════════════════════════════════════════════

    /// Drop every activation and edge; the declared window and its origin stay.
    pub fn clear(&mut self) {

        // Clear all primary board maps, frame records, and spatial/edge indexes.
        self.activations.clear();
        self.frames.clear();
        self.edges.clear();
        self.activation_edges.clear();
        self.top_neuron_edges.clear();
        self.oriented_key_edges.clear();
        self.frame_positions.clear();
        self.current_frame_positions.clear();
        self.function_matches.clear();
        self.edge_matched_functions.clear();
    }

    /// Rebuild `frame_positions` from restored `frames` and `activations` (used by `backup::load_context`).
    pub fn rebuild_frame_positions(&mut self) {

        // Clear existing position indexes and build one fresh spatial trie per restored frame.
        self.frame_positions.clear();
        let dim_count = self.size.len();
        for frame in &self.frames {
            let index = Self::build_frame_position_index(frame, &self.activations, dim_count);
            self.frame_positions.insert(frame.no, index);
        }
    }

    /// Build a spatial `PositionIndex` containing every base activation belonging to `frame`.
    fn build_frame_position_index(
        frame: &Frame,
        activations: &FxHashMap<ActivationId, Activation>,
        dim_count: usize,
    ) -> PositionIndex {

        // Insert every event, action, inferred event, and inferred action activation into the trie.
        let mut index = PositionIndex::new(dim_count);
        let base_ids = frame
            .events
            .iter()
            .chain(&frame.actions)
            .chain(&frame.inferred_events)
            .chain(&frame.inferred_actions);
        for &activation_id in base_ids {
            if let Some(activation) = activations.get(&activation_id) {
                index.insert(&activation.pos, dim_count, activation_id);
            }
        }
        index
    }

    /// Return deduplicated interneuron IDs of all Calls currently standing on the board.
    pub fn get_calls_neuron_ids(&self) -> Vec<NeuronId> {

        // Gather distinct neuron ids across all interneuron Call activations on the board.
        let mut ids: Vec<NeuronId> = self
            .activations
            .values()
            .filter(|activation| activation.kind == NeuronKind::Inter)
            .map(|activation| activation.neuron_id)
            .collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    /// Attach `Arc<Function>` handles onto restored Calls after `load_context`.
    pub fn restore_call_functions(&mut self, functions: FxHashMap<NeuronId, Arc<Function>>) {

        // Point each restored Call activation at its interneuron's shared `Function`.
        for activation in self.activations.values_mut() {
            if activation.kind == NeuronKind::Inter {
                activation.function = functions.get(&activation.neuron_id).cloned();
            }
        }
    }
}
