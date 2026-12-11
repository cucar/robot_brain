use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

use super::types::AxesBucket;
use crate::board::{Activation, ActivationState, Edge, FrameRec, LiveExtension};
use crate::core::{Axes, EdgeSnapshot, Offset, Policy, Position};
use crate::types::*;

/// Ephemeral active board spanning the declared board window `(T, X, Y, …)` (D9, D55).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Board {
    /// Board size per activation dimension: `T` frames for time; `0` on a spatial axis is no bound.
    #[serde(default)]
    pub size: Vec<i32>,
    /// Cumulative origin of the sliding board: the current frame in time, the summed sensor shift in space.
    #[serde(default)]
    pub origin: Position,
    pub next_act_id: ActivationId,
    pub next_edge_id: EdgeId,
    pub activations: FxHashMap<ActivationId, Activation>,
    pub frames: VecDeque<FrameRec>,
    /// Active edges on the board (on the board = active; covered/absorbed = removed).
    pub edges: FxHashMap<EdgeId, Edge>,
    /// Chess-board uniqueness: `(canonical_base_a, canonical_base_b) -> EdgeId`.
    pub edge_by_base: FxHashMap<(ActivationId, ActivationId), EdgeId>,
    /// Active edges indexed by top-of-stack `ActId` on each end.
    pub edges_by_act: FxHashMap<ActivationId, Vec<EdgeId>>,
    /// Newly created activations awaiting batch activation.
    pub unactivated: Vec<ActivationId>,
    /// Base activations grouped by `(frame_no, axes)` for fast radius-1 neighbor spawning.
    base_grid: FxHashMap<(FrameNumber, Axes), AxesBucket>,
}

impl Default for Board {
    fn default() -> Self {
        Self::new()
    }
}

impl Board {
    pub fn new() -> Self {
        Board {
            size: vec![DEFAULT_T],
            origin: Position::zero(),
            next_act_id: 0,
            next_edge_id: 0,
            activations: FxHashMap::default(),
            frames: VecDeque::new(),
            edges: FxHashMap::default(),
            edge_by_base: FxHashMap::default(),
            edges_by_act: FxHashMap::default(),
            unactivated: Vec::new(),
            base_grid: FxHashMap::default(),
        }
    }

    /// Temporal board size `T` (always `>= 1`).
    #[inline]
    pub fn t(&self) -> i32 {
        self.size.first().copied().unwrap_or(DEFAULT_T).max(1)
    }

    /// Set the temporal board size `T` (`>= 1`).
    pub fn set_t(&mut self, t: i32) {
        let t = t.max(1);
        if self.size.is_empty() {
            self.size.push(t);
        } else {
            self.size[0] = t;
        }
    }

    /// Append the size for a newly declared spatial axis (`0` = unbounded).
    pub fn push_axis_size(&mut self, size: i32) {
        if self.size.is_empty() {
            self.size.push(DEFAULT_T);
        }
        self.size.push(size.max(0));
    }

    /// Drop every activation and edge; the declared window and its origin stay.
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

    /// Slide the board by one frame's coordinate shift (D9).
    /// Live activations keep their coordinates and the origin moves, so every relative offset is unchanged.
    pub fn shift(&mut self, frame_no: FrameNumber, shift: &Offset) {

        let dims = self.origin.len().max(shift.len()).max(1);
        let origin = &self.origin;
        self.origin = Position::make(dims, |d| if d == 0 { frame_no as i32 } else { origin[d] + shift[d] });
    }

    /// Whether the bounds `lo..=hi` of an activation still meet the board (D9).
    pub fn is_inside(&self, axes: &Axes, lo: &Position, hi: &Position) -> bool {

        // Time: the board holds the last `T` frames.
        let t = self.t();
        if hi[0] < self.origin[0] - (t - 1) {
            return false;
        }

        // Space: a declared axis holds `[origin, origin + size)`.
        for &d in axes.space() {
            let size = self.size.get(d).copied().unwrap_or(0);
            if size <= 0 {
                continue;
            }
            let from = self.origin[d];
            if hi[d] < from || lo[d] >= from + size {
                return false;
            }
        }
        true
    }

    /// Start a new frame record on the board.
    pub fn start_frame(&mut self, no: FrameNumber, rewards: Vec<Reward>) {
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
        kind: NeuronKind,
        axes: Axes,
        pos: Position,
        frame_no: FrameNumber,
        strong: bool,
        channel: Option<ChannelId>,
    ) -> ActivationId {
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
        self.activations.insert(id, act);
        self.unactivated.push(id);
        if let Some(fr) = self.frames.back_mut() {
            fr.acts.push(id);
            fr.base_acts.push(id);
            if kind == NeuronKind::Action && strong {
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
    pub fn build_stack_for_base(&self, base_id: ActivationId) -> Vec<ActivationState> {
        let mut stack = Vec::new();
        let Some(base) = self.activations.get(&base_id) else {
            return stack;
        };
        stack.push(ActivationState {
            activation_id: base.id,
            neuron_id: base.neuron,
            phase_id: 0,
            lap: 0,
            step: 0,
        });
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

    /// Spawn canonical direction-only base edges (`offset ∈ {-1, 0, +1}^d`) for all base activations
    /// of `frame_no`, linking them to adjacent base activations on `frame_no` and `frame_no - 1`.
    ///
    /// Returns the list of newly spawned `(EdgeId, touched_prior_top_act)` pairs so live `Observation`s
    /// of already-activated older activations can append the newly arrived edge (D18).
    pub fn spawn_base_edges(
        &mut self,
        frame_no: FrameNumber,
        policy: &Policy,
    ) -> Vec<(EdgeId, ActivationId)> {
        let new_bases: Vec<ActivationId> = match self.frames.back() {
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

        let mut candidate_pairs: Vec<(ActivationId, ActivationId)> = Vec::new();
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
                    let mut spatial_keys = vec![Position::zero()];
                    for &d in sp_axes {
                        let base_v = b_pos[d];
                        let mut next = Vec::with_capacity(spatial_keys.len() * 3);
                        for key in &spatial_keys {
                            for delta in -1..=1 {
                                next.push(key.with(d, base_v + delta));
                            }
                        }
                        spatial_keys = next;
                    }
                    for sp_key in spatial_keys {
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
                Offset::make(dims, |d| {
                    if d == 0 || (a.axes.has(d) && b.axes.has(d)) {
                        b.pos[d] - a.pos[d]
                    } else {
                        0
                    }
                })
            };
            let end_a = self.build_stack_for_base(base_a);
            let end_b = self.build_stack_for_base(base_b);
            let top_a_act = end_a.last().unwrap().activation_id;
            let top_b_act = end_b.last().unwrap().activation_id;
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
        // Compute stretch, axes, bounding box, tip pos/phase/lap, height, strength
        let stretch = covered_slots.len().max(1) as u32;
        let mut axes = Axes::time();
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
            axes = axes.union(&c.axes);
            if idx == 0 {
                lo = c.lo.clone();
                hi = c.hi.clone();
            } else {
                let dlen = lo.len().max(c.lo.len()).max(hi.len()).max(c.hi.len());
                lo = Position::make(dlen, |d| lo[d].min(c.lo[d]));
                hi = Position::make(dlen, |d| hi[d].max(c.hi[d]));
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
            axes,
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
            fr.acts.push(call_id);
        } else if let Some(fr) = self.frames.back_mut() {
            fr.acts.push(call_id);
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

    /// The Calls covering `act_id`, nearest first, each as the frame it holds on a lifted edge stack.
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

    /// List `act_id` in the frame record of `frame` and in no other (D8, D9).
    fn file_under_frame(&mut self, act_id: ActivationId, frame: FrameNumber) {

        for fr in self.frames.iter_mut() {
            fr.acts.retain(|&id| id != act_id);
        }
        if let Some(fr) = self.frames.iter_mut().rev().find(|f| f.no == frame) {
            fr.acts.push(act_id);
        } else if let Some(fr) = self.frames.back_mut() {
            fr.acts.push(act_id);
        }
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
        let mut extra_axes = self.activations[&call_id].axes.clone();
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
                let dlen = lo.len().max(child.lo.len()).max(hi.len()).max(child.hi.len());
                lo = Position::make(dlen, |d| lo[d].min(child.lo[d]));
                hi = Position::make(dlen, |d| hi[d].max(child.hi[d]));
                if tip_new.as_ref().map_or(true, |(p, _, _, _)| child.pos[0] >= p[0]) {
                    tip_new = Some((child.pos.clone(), phase_id, lap, step));
                }
                extra_axes = extra_axes.union(&child.axes);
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
            call.axes = extra_axes.clone();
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
            let dlen = lo.len().max(anc.lo.len()).max(hi.len()).max(anc.hi.len());
            anc.lo = Position::make(dlen, |d| lo[d].min(anc.lo[d]));
            anc.hi = Position::make(dlen, |d| hi[d].max(anc.hi[d]));
            anc.axes = anc.axes.union(&extra_axes);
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
            fr.acts.retain(|&id| id != call.id);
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

    /// Drop every activation whose bounds left the board, and every edge that touched one (D9).
    pub fn prune_outside(&mut self) {

        let t = self.t();
        let min_frame = (self.origin[0] - (t - 1)) as FrameNumber;

        // An activation lives while at least one position it covers is inside the board.
        let dead_acts: FxHashSet<ActivationId> = self
            .activations
            .values()
            .filter(|a| !self.is_inside(&a.axes, &a.lo, &a.hi))
            .map(|a| a.id)
            .collect();

        // Frame records older than the window go; a Call still alive stays listed in the oldest one kept.
        let mut carried: Vec<ActivationId> = Vec::new();
        while self.frames.front().map_or(false, |f| f.no < min_frame) {
            if let Some(fr) = self.frames.pop_front() {
                carried.extend(fr.acts.into_iter().filter(|aid| !dead_acts.contains(aid)));
            }
        }
        if !carried.is_empty() {
            carried.retain(|aid| self.activations.contains_key(aid));
            if let Some(fr) = self.frames.front_mut() {
                carried.extend(fr.acts.iter().copied());
                fr.acts = carried;
            }
        }
        self.base_grid.retain(|(f, _), _| *f >= min_frame);
        if dead_acts.is_empty() {
            return;
        }

        // A base activation that scrolled off in space leaves its frame's grid as well.
        for aid in &dead_acts {
            let Some(a) = self.activations.get(aid) else {
                continue;
            };
            if a.kind == NeuronKind::Inter || (a.pos[0] as FrameNumber) < min_frame {
                continue;
            }
            let key = (a.pos[0] as FrameNumber, a.axes.clone());
            if let Some(ids) = self.base_grid.get_mut(&key).and_then(|b| b.by_spatial.get_mut(&a.pos.spatial_only())) {
                ids.retain(|id| id != aid);
            }
        }
        for fr in self.frames.iter_mut() {
            fr.acts.retain(|aid| !dead_acts.contains(aid));
            fr.base_acts.retain(|aid| !dead_acts.contains(aid));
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
