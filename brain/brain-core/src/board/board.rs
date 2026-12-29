use std::cmp::Reverse;
use std::collections::VecDeque;
use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHashSet};

use super::call_extension::CallExtension;
use super::fit::Fit;
use super::fit_index::FitIndex;
use super::types::ExtendedEdges;
use crate::board::{
    Activation, ActivationStack, ActivationState, AppliedCallExtension, AppliedFit, Edge, Frame, PositionIndex,
};
use crate::core::{ActivationDimensions, EdgeSnapshot, Offset, Policy, Position};
use crate::dictionary::Function;
use crate::types::*;

/// Ephemeral working memory spanning the declared board window `(T, X, Y, …)`.
///
/// Two primary things live on the board:
/// - `activations`: base leaves and covering interneuron Calls (a forest of trees whose roots are the apex).
/// - `edges`: active radius-1 links between adjacent base leaves sitting under different apex trees.
///
/// Everything below (`frames`, `activation_edges`, `frame_positions`, `current_frame_positions`, `interneuron_match_counts`) is an index.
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
    /// Per-frame spatial trie indexing base activations by position for radius-1 neighbor lookup.
    frame_positions: FxHashMap<FrameNumber, PositionIndex>,
    /// `(neuron_dimension, board_position)` slots already claimed on the current frame (at most one base activation per slot).
    current_frame_positions: FxHashSet<(NeuronDimensionId, Position)>,
    /// Number of active edges on the board currently holding a full-stack match for each interneuron.
    interneuron_match_counts: FxHashMap<NeuronId, u32>,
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
            frame_positions: FxHashMap::default(),
            current_frame_positions: FxHashSet::default(),
            interneuron_match_counts: FxHashMap::default(),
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
        if !self.is_inside(&activation_dimensions, &pos, &pos) {
            return None;
        }

        // Enforce at most one base activation per `(neuron_dimension, position)` on the current frame.
        if !self.current_frame_positions.insert((neuron_dimension, pos.clone())) {
            return None;
        }

        // Allocate a leaf activation: single point (`lo == hi == pos`), height 0, uncovered.
        let id = self.next_activation_id;
        self.next_activation_id += 1;
        let activation = Activation {
            id,
            neuron_id,
            kind,
            function: None,
            channel,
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

        // Index in `frame_positions` so later activations on frames `t` and `t + 1` find this activation.
        let dim_count = self.size.len();
        self.frame_positions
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
            relation_matches: Vec::new(),
        };
        self.index_edge_stacks(&edge);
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
    // 4. Recognition Phase 1: extend existing Calls locally
    // ══════════════════════════════════════════════════════════════════════════

    /// Phase 1 of recognition: extend Calls touching `wave_edge_ids` locally using each Call's `function`
    /// (zero `Thalamus` calls), sorting competing 1-neighbor proposals, applying winners in place, and
    /// removing consumed or lifted edges from `wave_edge_ids` so only untouched edges enter Phase 2.
    pub fn extend_calls(
        &mut self,
        wave_edge_ids: &mut Vec<EdgeId>,
        only_interneuron_id: Option<NeuronId>,
    ) -> Vec<AppliedCallExtension> {

        // Gather every Call (`call_id` = Call's `ActivationId`) sitting at stack layer >= 1 on `wave_edge_ids`.
        let call_ids = self.get_edges_call_ids(wave_edge_ids, only_interneuron_id);

        // Collect and sort all 1-neighbor `CallExtension` proposals once (highest priority last for `pop`).
        let mut extensions = self.get_call_extensions(&call_ids);

        // Pop the highest-priority extension, prune conflicting proposals, and apply it in place.
        let mut applied = Vec::new();
        while let Some(extension) = extensions.pop() {

            // Drop remaining proposals targeting the same neighbor or `(call, phase, lap)` before mutating the board.
            Self::prune_invalidated_extensions(&mut extensions, &extension);

            // Apply the winning extension directly onto `extension.call_id` and record its board receipt.
            applied.push(self.apply_call_extension(extension));
        }

        // Remove edges consumed or lifted during Phase 1 so `wave_edge_ids` holds only untouched Phase-2 edges.
        if !applied.is_empty() {
            self.remove_touched_wave_edges(wave_edge_ids, &applied);
        }
        applied
    }

    /// Return sorted, deduplicated `call_id`s (each a Call's `ActivationId`) standing at stack layer `>= 1`
    /// on any active edge in `edge_ids`, optionally filtered to `only_interneuron_id`.
    fn get_edges_call_ids(
        &self,
        edge_ids: &[EdgeId],
        only_interneuron_id: Option<NeuronId>,
    ) -> Vec<ActivationId> {

        // Scan both stacks of every active edge in `edge_ids` for covering Call frames.
        let mut call_ids = Vec::new();
        for &edge_id in edge_ids {
            let Some(edge) = self.edges.get(&edge_id) else { continue; };
            call_ids.extend(edge.a_stack.get_call_ids(only_interneuron_id));
            call_ids.extend(edge.b_stack.get_call_ids(only_interneuron_id));
        }
        call_ids.sort_unstable();
        call_ids.dedup();
        call_ids
    }

    /// Collect all eligible 1-neighbor `CallExtension` proposals across `call_ids` and sort them
    /// worst-to-best so `Vec::pop` always returns the highest-priority extension.
    fn get_call_extensions(&self, call_ids: &[ActivationId]) -> Vec<CallExtension> {

        // Gather every Call's boundary extension proposals into one flat list.
        let mut extensions = Vec::new();
        for &call_id in call_ids {
            extensions.extend(self.find_call_extensions(call_id));
        }

        // Sort once worst-to-best (`Vec::retain` preserves this order when pruning invalidated entries).
        extensions.sort_by_cached_key(|extension| self.extension_sort_key(extension));
        extensions
    }

    /// Deterministic worst-to-best priority tuple for sorting `CallExtension` proposals.
    fn extension_sort_key(
        &self,
        extension: &CallExtension,
    ) -> (i64, i64, bool, Reverse<NeuronId>, Reverse<ActivationId>, Reverse<ActivationId>, Reverse<PhaseId>, Reverse<i32>) {

        // Quantize float scores to micro-units (`1e-6`) and pair with deterministic tie-breakers.
        let net_micros = (extension.net_savings() * 1_000_000.0).round() as i64;
        let neg_miss_micros = -((extension.misses() * 1_000_000.0).round() as i64);

        // TODO: same-channel tie-breaking may be an area of experimentation (e.g., whether cross-channel fits should compete equally).
        let same_channel = self.activations.get(&extension.neighbor_id).and_then(|a| a.channel).is_some();
        let interneuron_id = self.activations[&extension.call_id].neuron_id;
        (
            net_micros,
            neg_miss_micros,
            same_channel,
            Reverse(interneuron_id),
            Reverse(extension.neighbor_id),
            Reverse(extension.call_id),
            Reverse(extension.target_phase),
            Reverse(extension.lap),
        )
    }

    /// Apply a winning `CallExtension` proposal on the board and return its `AppliedCallExtension`.
    fn apply_call_extension(&mut self, extension: CallExtension) -> AppliedCallExtension {

        // Read the Call's interneuron and snapshot the target neighbor before `extend_call` marks it covered.
        let interneuron_id = self.activations[&extension.call_id].neuron_id;
        let new_slots = [(extension.neighbor_id, extension.target_phase, extension.lap)];
        let covered_children = self.snapshot_covered_children(&new_slots);

        // Remove the matched boundary edges, cover the neighbor, grow Call/ancestor bounds, and lift/absorb its remaining edges.
        let matched_edge_ids: Vec<EdgeId> = extension.matched_edges.iter().map(|&(edge_id, _, _)| edge_id).collect();
        let extended = self.extend_call(extension.call_id, &new_slots, &matched_edge_ids);

        // Package the board changes into an `AppliedCallExtension` receipt for Phase 4 observation syncing.
        AppliedCallExtension {
            interneuron_id,
            call_id: extension.call_id,
            apex: extended.apex,
            covered_children,
            matched_edges: extension.matched_edges,
            absorbed: extended.absorbed,
            covering: extended.covering,
            ancestor_absorbed: extended.ancestor_absorbed,
            lifted_peers: extended.lifted_peers,
        }
    }

    /// Extend an existing Call `call_id` in place with newly covered activations & matched edges
    /// (uncovered or under its covering Calls), returning the resulting `ExtendedEdges`.
    fn extend_call(
        &mut self,
        call_id: ActivationId,
        new_slots: &[(ActivationId, PhaseId, i32 /* lap */)],
        matched_edge_ids: &[EdgeId],
    ) -> ExtendedEdges {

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
            self.mark_extended_children(call_id, call_neuron_id, base_step, new_slots);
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
        let touching = self.collect_touching_edges(new_slots);
        let mut extended = ExtendedEdges { apex, covering: chain[1..].to_vec(), ..Default::default() };
        for edge_id in touching {
            self.lift_or_absorb_extended_edge(
                edge_id,
                call_id,
                &ancestors,
                &chain,
                &slot_by_activation_id,
                &mut extended,
            );
        }
        extended
    }

    /// Mark newly extended children as covered by `call_id` and compute updated Call bounds, height, and tip.
    fn mark_extended_children(
        &mut self,
        call_id: ActivationId,
        call_neuron_id: NeuronId,
        base_step: u32,
        new_slots: &[(ActivationId, PhaseId, i32)],
    ) -> (
        FxHashMap<ActivationId, ActivationState>,
        Position,
        Position,
        ActivationDimensions,
        bool,
        u32,
        Option<(Position, PhaseId, i32, u32)>,
    ) {

        // Seed accumulated Call bounds and metadata from the existing Call activation.
        let frame_no = self.frame_no();
        let call = &self.activations[&call_id];
        let mut lo = call.lo.clone();
        let mut hi = call.hi.clone();
        let mut extra_dimensions = call.activation_dimensions.clone();
        let mut any_strong = call.strong;
        let mut max_height = call.height;
        let mut slot_by_activation_id: FxHashMap<ActivationId, ActivationState> = FxHashMap::default();
        let mut tip_new: Option<(Position, PhaseId, i32, u32)> = None;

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
        new_slots: &[(ActivationId, PhaseId, i32)],
        lo: &Position,
        hi: &Position,
        extra_dimensions: &ActivationDimensions,
        any_strong: bool,
        max_height: u32,
        tip_new: Option<(Position, PhaseId, i32, u32)>,
    ) -> FrameNumber {

        // Append newly covered children and update stretch, bounds, strength, and height.
        let Some(call) = self.activations.get_mut(&call_id) else {
            return old_frame;
        };
        call.covers.extend_from_slice(new_slots);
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

        // Advance the Call's tip only when `tip_new` does not regress in time (or backward in lap on the same frame).
        let Some((tip_pos, tip_phase, tip_lap, tip_step)) = tip_new else {
            return old_frame;
        };
        if tip_pos[0] < call.pos[0] || (tip_pos[0] == call.pos[0] && tip_lap < call.lap) {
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

    /// List Call `activation_id` in the frame record of `frame` and in no other.
    fn file_under_frame(&mut self, activation_id: ActivationId, frame: FrameNumber) {

        // Remove `activation_id` from any prior frame record, then append it to `frame` (or the latest frame).
        for fr in self.frames.iter_mut() {
            fr.calls.retain(|&id| id != activation_id);
        }
        if let Some(fr) = self.frames.iter_mut().rev().find(|f| f.no == frame) {
            fr.calls.push(activation_id);
        }
        else if let Some(fr) = self.frames.back_mut() {
            fr.calls.push(activation_id);
        }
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

    /// Lift one edge touching newly covered children through `chain` (`[call_id, ancestors...]`),
    /// absorbing it at the lowest Call standing on both ends or indexing it under every Call in `chain`.
    fn lift_or_absorb_extended_edge(
        &mut self,
        edge_id: EdgeId,
        call_id: ActivationId,
        ancestors: &[ActivationState],
        chain: &[ActivationId],
        slot_by_activation_id: &FxHashMap<ActivationId, ActivationState>,
        extended: &mut ExtendedEdges,
    ) {

        // Push the new Call state and covering ancestors onto whichever end(s) were newly covered.
        let Some((top_a, top_b)) = self.edges.get(&edge_id).map(|e| (e.top_a().activation_id, e.top_b().activation_id)) else {
            return;
        };
        let a_new = slot_by_activation_id.get(&top_a).copied();
        let b_new = slot_by_activation_id.get(&top_b).copied();
        if a_new.is_some() || b_new.is_some() {
            self.clear_edge_relation_matches(edge_id);
        }
        let Some(edge) = self.edges.get_mut(&edge_id) else {
            return;
        };
        if let Some(sa) = a_new {
            edge.a_stack.push(sa);
            edge.a_stack.extend_from_slice(ancestors);
        }
        if let Some(sb) = b_new {
            edge.b_stack.push(sb);
            edge.b_stack.extend_from_slice(ancestors);
        }

        // Absorb the edge if both ends now pass through any Call in `chain`.
        let depth_a = chain.iter().position(|id| edge.a_stack.contains_activation(*id));
        let depth_b = chain.iter().position(|id| edge.b_stack.contains_activation(*id));
        if let (Some(da), Some(db)) = (depth_a, depth_b) {
            self.absorb_extended_edge(edge_id, call_id, chain[da.max(db)], extended);
            return;
        }

        // Otherwise notify both stacks and index `edge_id` under every newly pushed Call in `chain`.
        let other_stack = if a_new.is_some() { &edge.b_stack } else { &edge.a_stack };
        extended.lifted_peers.extend(other_stack.iter().map(|frame| (edge_id, frame.activation_id)));
        extended.lifted_peers.extend(chain.iter().map(|&cid| (edge_id, cid)));
        self.index_edge_for_activations(edge_id, chain);
    }

    /// Absorb an extended edge into `absorber` (either `call_id` or a covering ancestor) and remove it from `self.edges`.
    fn absorb_extended_edge(
        &mut self,
        edge_id: EdgeId,
        call_id: ActivationId,
        absorber: ActivationId,
        extended: &mut ExtendedEdges,
    ) {

        // Truncate both stack snapshots to `absorber`'s level and unindex the absorbed edge from all stack activations.
        let Some(edge) = self.edges.remove(&edge_id) else {
            return;
        };
        self.unindex_edge_stacks(&edge);
        let mut snap = edge.snapshot();
        let cut_a = edge.a_stack.position_of_activation(absorber).map_or(snap.end_a.len(), |i| i + 1);
        let cut_b = edge.b_stack.position_of_activation(absorber).map_or(snap.end_b.len(), |i| i + 1);
        snap.end_a.truncate(cut_a);
        snap.end_b.truncate(cut_b);

        // Route the absorbed snapshot to the extended Call or the absorbing ancestor.
        if absorber == call_id {
            extended.absorbed.push(snap);
        }
        else {
            extended.ancestor_absorbed.push((absorber, snap));
        }
    }

    /// Drop remaining extension proposals invalidated by `chosen`:
    /// any proposal targeting `chosen.neighbor_id`, and any proposal on `chosen.call_id`
    /// targeting the same `(chosen.target_phase, chosen.lap)`.
    fn prune_invalidated_extensions(extensions: &mut Vec<CallExtension>, chosen: &CallExtension) {

        // Retain only proposals whose neighbor is still uncovered and whose Call `(phase, lap)` was not just claimed.
        extensions.retain(|extension| {

            // The neighbor `chosen.neighbor_id` is about to be covered, so no other proposal may claim it.
            if extension.neighbor_id == chosen.neighbor_id { return false; }

            // On the winning Call, drop competing proposals for the now-filled `(target_phase, lap)`.
            if extension.call_id == chosen.call_id
                && extension.target_phase == chosen.target_phase
                && extension.lap == chosen.lap
            {
                return false;
            }
            true
        });
    }

    /// Remove from `wave_edge_ids` every edge consumed or lifted during `applied` Phase-1 extensions.
    fn remove_touched_wave_edges(&self, wave_edge_ids: &mut Vec<EdgeId>, applied: &[AppliedCallExtension]) {

        // Collect lifted edges so they wait for the next wave alongside edges removed from `self.edges`.
        let mut lifted: FxHashSet<EdgeId> = FxHashSet::default();
        for extension in applied {
            lifted.extend(extension.lifted_peers.iter().map(|&(edge_id, _)| edge_id));
        }
        wave_edge_ids.retain(|edge_id| !lifted.contains(edge_id) && self.edges.contains_key(edge_id));
    }

    // ══════════════════════════════════════════════════════════════════════════
    // 5. Recognition Phase 3: elect & place new Calls
    // ══════════════════════════════════════════════════════════════════════════

    /// Phase 3 of recognition: store incoming full-stack `edge_matches`, assemble candidate new-Call
    /// fits into an ephemeral `FitIndex`, and greedily elect and place all non-overlapping winners.
    pub fn elect_new_calls(
        &mut self,
        edge_matches: Vec<(EdgeId, Vec<RelationMatch>)>,
        only_interneuron_id: Option<NeuronId>,
    ) -> Vec<AppliedFit> {

        // Skip immediately when Phase 2 produced no matched frontier edges.
        if edge_matches.is_empty() { return Vec::new(); }

        // Store incoming edge matches and seed an ephemeral `FitIndex` with all assembled new-Call fits.
        let updated_ids = self.apply_incoming_edge_matches(edge_matches, only_interneuron_id);
        let mut fit_index = FitIndex::default();
        fit_index.insert_all(self.assemble_fits_for_edges(&updated_ids, only_interneuron_id));

        // Greedily pop and apply the highest-ranked new-Call fit until the ephemeral index is drained.
        let mut applied = Vec::new();
        while let Some(best) = fit_index.pop_best() {
            #[cfg(debug_assertions)]
            self.debug_assert_fit_valid(&best);
            let covered_children = self.snapshot_covered_children(&best.slots);
            applied.push(self.apply_new_fit(best, only_interneuron_id, covered_children, &mut fit_index));
        }
        applied
    }

    /// Attach incoming `edge_matches` onto their edges and return the updated `EdgeId`s.
    fn apply_incoming_edge_matches(
        &mut self,
        edge_matches: Vec<(EdgeId, Vec<RelationMatch>)>,
        only_interneuron_id: Option<NeuronId>,
    ) -> Vec<EdgeId> {

        // Merge matches for `only_interneuron_id` on edges that already carry other functions' matches; replace otherwise.
        let mut updated_ids = Vec::with_capacity(edge_matches.len());
        for (edge_id, matches) in edge_matches {
            let has_existing = self.edges.get(&edge_id).map_or(false, |edge| !edge.relation_matches.is_empty());
            if let Some(interneuron_id) = only_interneuron_id.filter(|_| has_existing) {
                self.replace_interneuron_edge_matches(edge_id, interneuron_id, matches);
            }
            else {
                self.set_edge_matches(edge_id, matches);
            }
            updated_ids.push(edge_id);
        }
        updated_ids
    }

    /// Debug-only invariant check verifying that the ephemeral `FitIndex` never yields a stale `Fit`.
    #[cfg(debug_assertions)]
    fn debug_assert_fit_valid(&self, fit: &Fit) {

        // Every matched edge must remain active and every target slot uncovered.
        let edges_ok = fit.matched_edges.iter().all(|&(edge_id, _, _)| self.edges.contains_key(&edge_id));
        let slots_ok = fit
            .slots
            .iter()
            .all(|&(activation_id, _, _)| self.activations.get(&activation_id).map_or(false, |a| a.covered_by.is_none()));
        debug_assert!(
            edges_ok && slots_ok,
            "Board FitIndex yielded stale fit for interneuron {} (edges_ok={}, slots_ok={})",
            fit.interneuron_id,
            edges_ok,
            slots_ok
        );
    }

    /// Apply a winning brand-new Call `Fit`, invalidate affected fits in `fit_index`, re-assemble surviving
    /// fits internally, and return `AppliedFit`.
    fn apply_new_fit(
        &mut self,
        fit: Fit,
        only_interneuron_id: Option<NeuronId>,
        covered_children: Vec<(ActivationId, NeuronId, NeuronKind, Option<ObservationId>)>,
        fit_index: &mut FitIndex,
    ) -> AppliedFit {

        // Place the new Call on the board and remove all fits invalidated by its covered slots and edges.
        let interneuron_id = fit.interneuron_id;
        let matched_edge_ids: Vec<EdgeId> = fit.matched_edges.iter().map(|&(edge_id, _, _)| edge_id).collect();
        let (call_id, absorbed, lifted_peers) =
            self.cover_new_call(interneuron_id, fit.function, &fit.slots, &matched_edge_ids);
        let covered_ids: Vec<ActivationId> = fit.slots.iter().map(|&(cid, _, _)| cid).collect();
        let mut affected_edges = matched_edge_ids;
        affected_edges.extend(absorbed.iter().map(|snap| snap.edge_id));
        affected_edges.extend(lifted_peers.iter().map(|&(edge_id, _)| edge_id));
        let invalidated = fit_index.remove_affected(&covered_ids, &affected_edges);

        // Re-assemble surviving fits from untouched stored edge matches directly inside `Board`.
        fit_index.insert_all(self.reassemble_invalidated_fits(&invalidated, only_interneuron_id));
        AppliedFit {
            interneuron_id,
            call_id,
            covered_children,
            matched_edges: fit.matched_edges,
            absorbed,
            lifted_peers,
        }
    }

    /// Create a brand-new Call covering `covered_slots` and `matched_edge_ids`, absorbing all remaining
    /// internal active edges between covered activations into `absorbed`, and lifting all outside active
    /// edges onto the new Call **in place**.
    ///
    /// Returns `(call_activation_id, absorbed_snapshots, lifted_peers)`.
    fn cover_new_call(
        &mut self,
        neuron_id: NeuronId,
        function: Arc<Function>,
        covered_slots: &[(ActivationId, PhaseId, i32 /* lap */)],
        matched_edge_ids: &[EdgeId],
    ) -> (ActivationId, Vec<EdgeSnapshot>, Vec<(EdgeId, ActivationId)>) {

        // Compute aggregate Call bounds, tip position/phase/lap, height, and allocate the Call activation.
        let frame_no = self.frame_no();
        let stretch = covered_slots.len().max(1) as u32;
        let (activation_dimensions, lo, hi, tip_idx, strong, max_child_height) =
            self.compute_new_call_metadata(covered_slots);
        let (tip_cid, tip_phase, tip_lap) = covered_slots[tip_idx];
        let tip_pos = self.activations[&tip_cid].pos.clone();
        let height = max_child_height + 1;
        assert!(
            (height as usize) <= MAX_CALL_DEPTH,
            "call depth {} exceeded MAX_CALL_DEPTH ({})",
            height,
            MAX_CALL_DEPTH
        );
        let call_id = self.next_activation_id;
        self.next_activation_id += 1;

        // Insert the Call activation (owning `function` moved from its `Fit`) and file it under its tip frame.
        let tip_frame = tip_pos[0] as FrameNumber;
        let call_activation = Activation {
            id: call_id,
            neuron_id,
            kind: NeuronKind::Inter,
            function: Some(function),
            channel: None,
            activation_dimensions,
            pos: tip_pos,
            lo,
            hi,
            opened_at: frame_no,
            strong,
            height,
            phase_id: tip_phase,
            lap: tip_lap,
            step: tip_idx as u32,
            stretch_count: stretch,
            covers: covered_slots.to_vec(),
            past_tips: Vec::new(),
            covered_by: None,
            covered_at: None,
            covered_frame: None,
            observation_id: None,
        };
        self.activations.insert(call_id, call_activation);
        if let Some(fr) = self.frames.iter_mut().rev().find(|f| f.no == tip_frame) {
            fr.calls.push(call_id);
        }
        else if let Some(fr) = self.frames.back_mut() {
            fr.calls.push(call_id);
        }

        // Remove matched edges, mark covered children, and absorb or lift remaining neighbor edges.
        self.remove_edges(matched_edge_ids);
        let slot_by_activation_id = self.mark_new_call_children(call_id, neuron_id, covered_slots);
        let touching = self.collect_touching_edges(covered_slots);
        let mut absorbed = Vec::new();
        let mut lifted_peers = Vec::new();
        for edge_id in touching {
            self.lift_or_absorb_new_call_edge(
                edge_id,
                call_id,
                &slot_by_activation_id,
                &mut absorbed,
                &mut lifted_peers,
            );
        }
        (call_id, absorbed, lifted_peers)
    }

    /// Compute bounding box, dimensions, tip index, strength, and max child height across `covered_slots`.
    fn compute_new_call_metadata(
        &self,
        covered_slots: &[(ActivationId, PhaseId, i32)],
    ) -> (ActivationDimensions, Position, Position, usize, bool, u32) {

        // Scan each covered child once to build the union bounds and locate the latest-time tip.
        let mut activation_dimensions = ActivationDimensions::time();
        let mut lo = Position::zero();
        let mut hi = Position::zero();
        let mut strong = false;
        let mut max_child_height = 0u32;
        let mut tip_idx = covered_slots.len().saturating_sub(1);
        let mut tip_t = i32::MIN;
        for (idx, &(cid, _, _)) in covered_slots.iter().enumerate() {
            let child = &self.activations[&cid];
            activation_dimensions = activation_dimensions.union(&child.activation_dimensions);
            lo = if idx == 0 { child.lo.clone() } else { lo.lower_to(&child.lo) };
            hi = if idx == 0 { child.hi.clone() } else { hi.raise_to(&child.hi) };
            if child.pos[0] >= tip_t {
                tip_t = child.pos[0];
                tip_idx = idx;
            }
            strong |= child.strong;
            max_child_height = max_child_height.max(child.height);
        }
        (activation_dimensions, lo, hi, tip_idx, strong, max_child_height)
    }

    /// Mark all children in `covered_slots` as covered by `call_id` and return their parent `ActivationState` map.
    fn mark_new_call_children(
        &mut self,
        call_id: ActivationId,
        neuron_id: NeuronId,
        covered_slots: &[(ActivationId, PhaseId, i32)],
    ) -> FxHashMap<ActivationId, ActivationState> {

        // Record 1-to-1 `covered_by` metadata on each child activation.
        let frame_no = self.frame_no();
        let mut slot_by_activation_id: FxHashMap<ActivationId, ActivationState> = FxHashMap::default();
        for (step_idx, &(cid, phase_id, lap)) in covered_slots.iter().enumerate() {
            let state = ActivationState { activation_id: call_id, neuron_id, phase_id, lap, step: step_idx as u32 };
            slot_by_activation_id.insert(cid, state);
            if let Some(child) = self.activations.get_mut(&cid) {
                let age = (frame_no - child.pos[0] as i64).max(0) as u32;
                child.covered_by = Some(state);
                child.covered_at = Some(age);
                child.covered_frame = Some(frame_no);
            }
        }
        slot_by_activation_id
    }

    /// Lift or absorb a single active edge touching newly covered children of `call_id`.
    fn lift_or_absorb_new_call_edge(
        &mut self,
        edge_id: EdgeId,
        call_id: ActivationId,
        slot_by_activation_id: &FxHashMap<ActivationId, ActivationState>,
        absorbed: &mut Vec<EdgeSnapshot>,
        lifted_peers: &mut Vec<(EdgeId, ActivationId)>,
    ) {

        // Push the new Call state onto whichever endpoint(s) were covered, clearing stale relation matches first.
        let Some((top_a, top_b)) = self.edges.get(&edge_id).map(|e| (e.top_a().activation_id, e.top_b().activation_id)) else {
            return;
        };
        let a_slot = slot_by_activation_id.get(&top_a).copied();
        let b_slot = slot_by_activation_id.get(&top_b).copied();
        if a_slot.is_none() && b_slot.is_none() {
            return;
        }
        self.clear_edge_relation_matches(edge_id);
        let Some(edge) = self.edges.get_mut(&edge_id) else {
            return;
        };
        match (a_slot, b_slot) {
            (Some(sa), Some(sb)) => {
                edge.a_stack.push(sa);
                edge.b_stack.push(sb);
                absorbed.push(edge.snapshot());
                if let Some(removed) = self.edges.remove(&edge_id) {
                    self.unindex_edge_stacks(&removed);
                }
            }
            (Some(sa), None) => {
                edge.a_stack.push(sa);
                self.activation_edges.entry(call_id).or_default().push(edge_id);
                lifted_peers.extend(edge.b_stack.iter().map(|state| (edge_id, state.activation_id)));
            }
            (None, Some(sb)) => {
                edge.b_stack.push(sb);
                self.activation_edges.entry(call_id).or_default().push(edge_id);
                lifted_peers.extend(edge.a_stack.iter().map(|state| (edge_id, state.activation_id)));
            }
            (None, None) => {}
        }
    }

    // ══════════════════════════════════════════════════════════════════════════
    // 6. Recognition shared helpers: edges, fits & match maintenance
    // ══════════════════════════════════════════════════════════════════════════

    /// Capture `(activation_id, neuron_id, kind, observation_id)` for each slot before covering.
    fn snapshot_covered_children(
        &self,
        slots: &[(ActivationId, PhaseId, i32)],
    ) -> Vec<(ActivationId, NeuronId, NeuronKind, Option<ObservationId>)> {

        // Read pre-cover metadata from `self.activations` for observation syncing in `Brain`.
        slots
            .iter()
            .filter_map(|&(activation_id, _, _)| {
                let activation = self.activations.get(&activation_id)?;
                Some((activation_id, activation.neuron_id, activation.kind, activation.observation_id))
            })
            .collect()
    }

    /// Collect deduplicated active edge IDs touching any activation in `new_slots` without detaching them.
    fn collect_touching_edges(&self, new_slots: &[(ActivationId, PhaseId, i32)]) -> FxHashSet<EdgeId> {

        // Read each newly covered child's adjacency list and deduplicate shared edges.
        let mut touching: FxHashSet<EdgeId> = FxHashSet::default();
        for &(child_id, _, _) in new_slots {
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

    /// Index `edge_id` under every `ActivationId` in `activation_ids`.
    fn index_edge_for_activations(&mut self, edge_id: EdgeId, activation_ids: &[ActivationId]) {
        for &activation_id in activation_ids {
            self.activation_edges.entry(activation_id).or_default().push(edge_id);
        }
    }

    /// Unindex `edge.id` from every `ActivationId` in `edge.a_stack` and `edge.b_stack`.
    fn unindex_edge_stacks(&mut self, edge: &Edge) {

        // Remove `edge.id` from the adjacency list of every stack frame on both ends.
        for frame in edge.a_stack.iter().chain(edge.b_stack.iter()) {
            if let Some(list) = self.activation_edges.get_mut(&frame.activation_id) {
                list.retain(|&id| id != edge.id);
            }
        }
    }

    /// Remove matched edges from the active board before lifting or absorbing remaining neighbor edges.
    fn remove_edges(&mut self, edge_ids: &[EdgeId]) {

        // Drop each matched edge from both `self.edges` and `self.activation_edges`.
        for &edge_id in edge_ids {
            self.remove_edge(edge_id);
        }
    }

    /// Remove an active edge cleanly from all board maps and match counts.
    fn remove_edge(&mut self, edge_id: EdgeId) -> Option<Edge> {

        // Remove the edge, unindex its relation match counts, and drop it from every stack activation's list.
        let edge = self.edges.remove(&edge_id)?;
        if !edge.relation_matches.is_empty() {
            self.adjust_match_counts(&edge.relation_matches, false);
        }
        self.unindex_edge_stacks(&edge);
        Some(edge)
    }

    /// Update or clear `activation.function` on all Calls of `interneuron_id` after learning mutated or emptied it.
    pub fn set_call_functions(&mut self, interneuron_id: NeuronId, function: Option<Arc<Function>>) {

        // Keep standing Calls on the board pointing at the latest `Function` after `update_functions`.
        for activation in self.activations.values_mut() {
            if activation.kind == NeuronKind::Inter && activation.neuron_id == interneuron_id {
                activation.function = function.clone();
            }
        }
    }

    /// Number of active edges currently holding at least one full-stack match for `interneuron_id`.
    #[inline]
    pub(super) fn matched_edge_count(&self, interneuron_id: NeuronId) -> u32 {
        self.interneuron_match_counts.get(&interneuron_id).copied().unwrap_or(0)
    }

    /// Replace all stored `relation_matches` on `edge_id` and keep `interneuron_match_counts` in sync.
    pub fn set_edge_matches(&mut self, edge_id: EdgeId, matches: Vec<RelationMatch>) {

        // Increment counts for incoming matches, swap onto the edge, and decrement old match counts.
        if !self.edges.contains_key(&edge_id) {
            return;
        }
        if !matches.is_empty() {
            self.adjust_match_counts(&matches, true);
        }
        let old_matches = std::mem::replace(&mut self.edges.get_mut(&edge_id).unwrap().relation_matches, matches);
        if !old_matches.is_empty() {
            self.adjust_match_counts(&old_matches, false);
        }
    }

    /// Replace only `interneuron_id`'s stored `relation_matches` on `edge_id`, preserving other functions' matches.
    pub fn replace_interneuron_edge_matches(
        &mut self,
        edge_id: EdgeId,
        interneuron_id: NeuronId,
        new_matches: Vec<RelationMatch>,
    ) {

        // Swap `interneuron_id`'s entries in place and update its edge count if full-stack presence changed.
        let Some(edge) = self.edges.get_mut(&edge_id) else {
            return;
        };
        let had_full = edge.relation_matches.iter().any(|m| m.interneuron_id == interneuron_id);
        let has_full = !new_matches.is_empty();
        edge.relation_matches.retain(|m| m.interneuron_id != interneuron_id);
        edge.relation_matches.extend(new_matches);
        if had_full != has_full {
            self.adjust_single_match_count(interneuron_id, has_full);
        }
    }

    /// Strip all stored `relation_matches` belonging to `interneuron_id` across the board.
    pub fn clear_relation_matches(&mut self, interneuron_id: NeuronId) {

        // Remove `interneuron_id`'s entries from every active edge and match-count index.
        self.interneuron_match_counts.remove(&interneuron_id);
        for edge in self.edges.values_mut() {
            if !edge.relation_matches.is_empty() {
                edge.relation_matches.retain(|m| m.interneuron_id != interneuron_id);
            }
        }
    }

    /// Clear all stored `relation_matches` on `edge_id` (used before lifting or absorbing an edge).
    fn clear_edge_relation_matches(&mut self, edge_id: EdgeId) {

        // Take the edge's stored matches and decrement `interneuron_match_counts` accordingly.
        let Some(edge) = self.edges.get_mut(&edge_id) else {
            return;
        };
        if edge.relation_matches.is_empty() {
            return;
        }
        let old_matches = std::mem::take(&mut edge.relation_matches);
        self.adjust_match_counts(&old_matches, false);
    }

    /// Increment or decrement `self.interneuron_match_counts` once per distinct interneuron in `matches`.
    fn adjust_match_counts(&mut self, matches: &[RelationMatch], increment: bool) {

        // Deduplicate interneuron IDs on this single edge before updating counts.
        let mut seen: Vec<NeuronId> = matches.iter().map(|relation_match| relation_match.interneuron_id).collect();
        seen.sort_unstable();
        seen.dedup();
        for interneuron_id in seen {
            self.adjust_single_match_count(interneuron_id, increment);
        }
    }

    /// Increment or decrement `self.interneuron_match_counts` for a single `interneuron_id`.
    fn adjust_single_match_count(&mut self, interneuron_id: NeuronId, increment: bool) {

        // Increment directly, or decrement and remove the entry once it reaches zero.
        if increment {
            *self.interneuron_match_counts.entry(interneuron_id).or_insert(0) += 1;
            return;
        }
        let Some(count) = self.interneuron_match_counts.get_mut(&interneuron_id) else {
            return;
        };
        if *count <= 1 {
            self.interneuron_match_counts.remove(&interneuron_id);
        } else {
            *count -= 1;
        }
    }

    // ══════════════════════════════════════════════════════════════════════════
    // 7. Learning: rewrite Call trees (Inline-Merge)
    // ══════════════════════════════════════════════════════════════════════════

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

        // Reparent every surviving grandchild of `call` onto `parent_id` and record its spliced cover entry.
        let parent_id = slot.activation_id;
        let grandchildren: Vec<ActivationId> = call
            .covers
            .iter()
            .map(|&(g, _, _)| g)
            .filter(|g| self.activations.contains_key(g))
            .collect();
        let spliced_covers = self.reparent_inlined_grandchildren(&grandchildren, slot, child_to_parent_phase);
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
            .map(|&(c, _, _)| c)
            .find(|c| self.activations.get(c).and_then(|a| a.covered_by).map_or(false, |s| s.step == parent_step));
        let covers = Self::splice_inlined_covers(&old_covers, call.id, &spliced_covers);

        // Renumber steps along the spliced parent Call and update its height and tip metadata.
        let first_step = old_stretch.saturating_sub(old_covers.len() as u32);
        let max_height = self.renumber_parent_cover_steps(parent_id, &covers, first_step);
        let tip_of_parent = if tip_cover == Some(call.id) { tip_child } else { tip_cover };
        let tip_state = tip_of_parent.and_then(|t| self.activations.get(&t)).and_then(|a| a.covered_by);
        if let Some(p) = self.activations.get_mut(&parent_id) {
            p.stretch_count = first_step + covers.len() as u32;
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

    /// Reparent each surviving grandchild onto `slot.activation_id` and return the spliced `(id, phase_id, lap)` entries.
    fn reparent_inlined_grandchildren(
        &mut self,
        grandchildren: &[ActivationId],
        slot: ActivationState,
        child_to_parent_phase: &FxHashMap<PhaseId, PhaseId>,
    ) -> Vec<(ActivationId, PhaseId, i32)> {

        // Reassign each grandchild's `covered_by` state to the parent Call at its remapped phase and lap.
        let mut spliced_covers: Vec<(ActivationId, PhaseId, i32)> = Vec::with_capacity(grandchildren.len());
        for &gid in grandchildren {
            let Some(g) = self.activations.get_mut(&gid) else { continue; };
            let Some(old) = g.covered_by else { continue; };
            let phase_id = child_to_parent_phase.get(&old.phase_id).copied().unwrap_or(old.phase_id);
            spliced_covers.push((gid, phase_id, slot.lap));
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
        first_step: u32,
    ) -> u32 {

        // Steps count every covered activation, so renumber live entries owned by `parent_id` in order.
        let mut max_height = 0u32;
        for (k, &(c, _, _)) in covers.iter().enumerate() {
            let Some(a) = self.activations.get_mut(&c) else { continue; };
            max_height = max_height.max(a.height);
            let Some(state) = a.covered_by.as_mut() else { continue; };
            if state.activation_id == parent_id {
                state.step = first_step + k as u32;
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
            edge.a_stack = self.build_stack_for_base(edge.a_base_activation_id);
            edge.b_stack = self.build_stack_for_base(edge.b_base_activation_id);
            self.index_edge_stacks(&edge);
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

    // ══════════════════════════════════════════════════════════════════════════
    // 9. End-of-frame pruning
    // ══════════════════════════════════════════════════════════════════════════

    /// Drop activations, edges, frame records, and fits that fell outside the sliding board window.
    pub fn prune_outside(&mut self) {

        // Find every activation whose bounding box has completely left the sliding board window.
        let t = self.size[0];
        let min_frame = (self.origin[0] - (t - 1)) as FrameNumber;
        let dead_activations: FxHashSet<ActivationId> = self
            .activations
            .values()
            .filter(|a| !self.is_inside(&a.activation_dimensions, &a.lo, &a.hi))
            .map(|a| a.id)
            .collect();

        // Expire old frame records and temporal position indexes, then exit early if nothing died.
        self.expire_old_frames(min_frame, &dead_activations);
        self.frame_positions.retain(|&fno, _| fno >= min_frame);
        if dead_activations.is_empty() {
            return;
        }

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

    /// Drop every activation whose bounds left the board, and every edge that touched one.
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
        self.frame_positions.clear();
        self.current_frame_positions.clear();
        self.interneuron_match_counts.clear();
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

        // Gather distinct `neuron_id`s across all interneuron Call activations on the board.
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
