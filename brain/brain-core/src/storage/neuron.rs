/// Neuron: durable per-neuron state.
///
/// An interneuron owns one `FuncDef` (`def`) along with monotonic per-neuron `next_phase_id` and
/// `next_relation_id` counters (so a Call needs only `neuron` and `phase_id`, with zero `FuncId`).
/// Participating neurons hold outgoing `listeners` (single reverse index for recognition Finding and
/// relation uniqueness — no separate `exact_relations` map) and `used_by` back-references (for learning non-firing
/// Leave/Cut-Split checks, Inline-Merge stack updates, and decommissioning scrubbing).

use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

use crate::core::{EdgeSnapshot, Offset};
use crate::dictionary::{match_oriented, match_snap_either, FuncDef, FuncRelation};
use crate::storage::{Observation, OutcomeTally, OutcomeTarget, OutcomeWrite};
use crate::types::*;

/// Durable neuron state owned inside a `Column`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Neuron {
    pub id: NeuronId,
    pub h: usize,
    pub alive: bool,
    /// Interneurons only: the one owned function definition (`None` for a base neuron or an emptied interneuron).
    #[serde(default)]
    pub def: Option<FuncDef>,
    /// Monotonic per-neuron `PhaseId` allocator (never reused, never renumbered).
    pub next_phase_id: PhaseId,
    /// Monotonic per-neuron `RelationId` allocator (unique in `inner_index`).
    pub next_relation_id: RelationId,
    /// Outgoing axons `(neighbor_top_neuron, offset) -> Vec<interneuron_id>` (Finding & uniqueness).
    pub listeners: FxHashMap<(NeuronId, Offset), Vec<NeuronId>>,
    /// Back-references `(parent_interneuron, min_stack_depth)` where `0` = top level, `> 0` = deeper in stack.
    pub used_by: Vec<(NeuronId, u32)>,
    /// Bounded ring buffer of the last `H` observations (oldest first): neighborhoods and rewards.
    pub history: VecDeque<Observation>,
    pub next_observation_id: ObservationId,
    /// Outside edge index `(neighbor_top_neuron, offset) -> Vec<ObservationId>`.
    pub hist_index: FxHashMap<(NeuronId, Offset), Vec<ObservationId>>,
    /// Calls only: inside relation hit/miss index `RelationId -> Vec<(ObservationId, f32)>`.
    pub inner_index: FxHashMap<RelationId, Vec<(ObservationId, f32)>>,
}

impl Neuron {
    pub fn new(id: NeuronId, h: usize) -> Self {
        Neuron {
            id,
            h: h.max(1),
            alive: true,
            def: None,
            next_phase_id: 0,
            next_relation_id: 0,
            listeners: FxHashMap::default(),
            used_by: Vec::new(),
            history: VecDeque::with_capacity(h.min(256)),
            next_observation_id: 1,
            hist_index: FxHashMap::default(),
            inner_index: FxHashMap::default(),
        }
    }

    pub fn alloc_phase_id(&mut self) -> PhaseId {
        let p = self.next_phase_id;
        self.next_phase_id += 1;
        p
    }

    pub fn alloc_relation_id(&mut self) -> RelationId {
        let r = self.next_relation_id;
        self.next_relation_id += 1;
        r
    }

    /// Clear everything when decommissioned.
    pub fn clear(&mut self) {
        self.alive = false;
        self.def = None;
        self.listeners.clear();
        self.used_by.clear();
        self.history.clear();
        self.hist_index.clear();
        self.inner_index.clear();
    }

    // ── Listener & used_by registration ─────────────────────────────────────

    pub fn add_listener(&mut self, neighbor: NeuronId, offset: Offset, interneuron_id: NeuronId) {
        let entry = self.listeners.entry((neighbor, offset)).or_default();
        if !entry.contains(&interneuron_id) {
            entry.push(interneuron_id);
        }
    }

    pub fn remove_listener_interneuron(&mut self, interneuron_id: NeuronId) {
        self.listeners.retain(|_, list| {
            list.retain(|&id| id != interneuron_id);
            !list.is_empty()
        });
    }

    pub fn add_used_by(&mut self, parent: NeuronId, depth: u32) {
        if let Some(existing) = self.used_by.iter_mut().find(|(p, _)| *p == parent) {
            if depth < existing.1 {
                existing.1 = depth;
            }
        } else {
            self.used_by.push((parent, depth));
        }
    }

    pub fn remove_used_by(&mut self, parent: NeuronId) {
        self.used_by.retain(|(p, _)| *p != parent);
    }

    // ── History & index management ──────────────────────────────────────────

    fn find_observation_mut(&mut self, id: ObservationId) -> Option<&mut Observation> {
        let first = self.history.front()?.id;
        if id < first {
            return None;
        }
        let idx = (id - first) as usize;
        self.history.get_mut(idx).filter(|o| o.id == id)
    }

    pub fn find_observation(&self, id: ObservationId) -> Option<&Observation> {
        let first = self.history.front()?.id;
        if id < first {
            return None;
        }
        let idx = (id - first) as usize;
        self.history.get(idx).filter(|o| o.id == id)
    }

    /// Observe an activation and its edges in this neuron's `H`-bounded history.
    ///
    /// - When `observation_id` is `None`: creates a new `Observation` (evicting the oldest if
    ///   `len >= H`) and returns its assigned `ObservationId`.
    /// - When `observation_id` is `Some(id)`: merges `edges` into that existing live `Observation`
    ///   (appending new edges or replacing lifted edges in place) and returns `id`.
    pub fn observe(
        &mut self,
        observation_id: Option<ObservationId>,
        activation_id: ActivationId,
        phase: PhaseId,
        edges: Vec<EdgeSnapshot>,
        absorbed: Vec<EdgeSnapshot>,
        inner: Vec<(RelationId, f32)>,
    ) -> ObservationId {
        if let Some(id) = observation_id {
            for snap in edges {
                self.merge_edge(id, snap);
            }
            return id;
        }
        if self.history.len() >= self.h {
            if let Some(evicted) = self.history.pop_front() {
                self.unindex_observation(&evicted);
            }
        }
        let id = self.next_observation_id;
        self.next_observation_id += 1;
        let obs = Observation {
            id,
            activation_id,
            phase,
            covered_by: None,
            edges,
            absorbed,
            inner,
            rewards: Vec::new(),
        };
        self.index_observation(&obs);
        self.history.push_back(obs);
        id
    }

    fn index_observation(&mut self, obs: &Observation) {
        let mut seen_keys: FxHashSet<(NeuronId, Offset)> = FxHashSet::default();
        for snap in &obs.edges {
            if let Some(tb) = snap.top_b() {
                let key = (tb.neuron_id, snap.offset.clone());
                if seen_keys.insert(key.clone()) {
                    self.hist_index.entry(key).or_default().push(obs.id);
                }
            }
        }
        for &(relation_id, score) in &obs.inner {
            self.inner_index.entry(relation_id).or_default().push((obs.id, score));
        }
    }

    fn unindex_observation(&mut self, obs: &Observation) {
        let mut seen_keys: FxHashSet<(NeuronId, Offset)> = FxHashSet::default();
        for snap in &obs.edges {
            if let Some(tb) = snap.top_b() {
                let key = (tb.neuron_id, snap.offset.clone());
                if seen_keys.insert(key.clone()) {
                    if let Some(list) = self.hist_index.get_mut(&key) {
                        list.retain(|&s| s != obs.id);
                        if list.is_empty() {
                            self.hist_index.remove(&key);
                        }
                    }
                }
            }
        }
        let mut seen_relation_ids: FxHashSet<RelationId> = FxHashSet::default();
        for &(relation_id, _) in &obs.inner {
            if seen_relation_ids.insert(relation_id) {
                if let Some(list) = self.inner_index.get_mut(&relation_id) {
                    list.retain(|(s, _)| *s != obs.id);
                    if list.is_empty() {
                        self.inner_index.remove(&relation_id);
                    }
                }
            }
        }
    }

    /// Rebuild `hist_index` and `inner_index` cleanly from `self.history` (used after decommissioning / stack rewrites / load).
    pub fn rebuild_indexes(&mut self) {
        self.hist_index.clear();
        self.inner_index.clear();
        let rows: Vec<Observation> = self.history.iter().cloned().collect();
        for obs in &rows {
            self.index_observation(obs);
        }
    }

    /// Append a newly arrived outside edge or replace a lifted edge in place on an existing
    /// `Observation`, keeping `hist_index` exact.
    fn merge_edge(&mut self, id: ObservationId, snap: EdgeSnapshot) {
        let new_key = snap.top_b().map(|tb| (tb.neuron_id, snap.offset.clone()));
        let mut stale_old_key: Option<(NeuronId, Offset)> = None;
        {
            let Some(obs) = self.find_observation_mut(id) else {
                return;
            };
            if let Some(existing) = obs.edges.iter_mut().find(|e| e.edge_id == snap.edge_id) {
                let old_key = existing.top_b().map(|tb| (tb.neuron_id, existing.offset.clone()));
                *existing = snap;
                if old_key != new_key {
                    if let Some(ok) = old_key {
                        let still_has = obs.edges.iter().any(|e| {
                            e.top_b().map(|tb| (tb.neuron_id, e.offset.clone())).as_ref() == Some(&ok)
                        });
                        if !still_has {
                            stale_old_key = Some(ok);
                        }
                    }
                }
            } else {
                obs.edges.push(snap);
            }
        }
        if let Some(ok) = stale_old_key {
            if let Some(list) = self.hist_index.get_mut(&ok) {
                list.retain(|&s| s != id);
                if list.is_empty() {
                    self.hist_index.remove(&ok);
                }
            }
        }
        if let Some(k) = new_key {
            let list = self.hist_index.entry(k).or_default();
            if !list.contains(&id) {
                list.push(id);
            }
        }
    }

    /// Live causal update (Edge Case 2): append newly matched inner hits and absorbed edges when a live Call extends,
    /// and drop consumed (matched or absorbed) edges from `obs.edges` / `hist_index` so they no longer linger
    /// as phantom outside neighbors.
    pub fn record_live_extension(
        &mut self,
        id: ObservationId,
        new_inner: &[(RelationId, f32)],
        new_absorbed: &[EdgeSnapshot],
        consumed_edge_ids: &[EdgeId],
    ) {
        let mut stale_keys: Vec<(NeuronId, Offset)> = Vec::new();
        {
            let Some(obs) = self.find_observation_mut(id) else {
                return;
            };
            if !consumed_edge_ids.is_empty() {
                let mut removed_keys: Vec<(NeuronId, Offset)> = Vec::new();
                obs.edges.retain(|e| {
                    if consumed_edge_ids.contains(&e.edge_id) {
                        if let Some(tb) = e.top_b() {
                            removed_keys.push((tb.neuron_id, e.offset.clone()));
                        }
                        false
                    } else {
                        true
                    }
                });
                for key in removed_keys {
                    let still_has = obs
                        .edges
                        .iter()
                        .any(|e| e.top_b().map(|tb| (tb.neuron_id, e.offset.clone())).as_ref() == Some(&key));
                    if !still_has && !stale_keys.contains(&key) {
                        stale_keys.push(key);
                    }
                }
            }
            for &(relation_id, score) in new_inner {
                // If an earlier 0.0 miss placeholder existed for `relation_id` (e.g., partial unfolding thread), replace it
                if let Some(slot) = obs.inner.iter_mut().find(|(slot_relation_id, s)| *slot_relation_id == relation_id && *s == 0.0) {
                    slot.1 = score;
                } else {
                    obs.inner.push((relation_id, score));
                }
            }
            for abs in new_absorbed {
                obs.absorbed.push(abs.clone());
            }
        }
        for key in stale_keys {
            if let Some(list) = self.hist_index.get_mut(&key) {
                list.retain(|&s| s != id);
                if list.is_empty() {
                    self.hist_index.remove(&key);
                }
            }
        }
        // Keep `inner_index` synchronized for updated `relation_id`s
        for &(relation_id, score) in new_inner {
            let list = self.inner_index.entry(relation_id).or_default();
            if let Some(slot) = list.iter_mut().find(|(s, v)| *s == id && *v == 0.0) {
                slot.1 = score;
            } else {
                list.push((id, score));
            }
        }
    }

    /// Mark an activation's `Observation.covered_by` once a parent Call covers it.
    pub fn set_covered_by(&mut self, id: ObservationId, parent: NeuronId) {
        if let Some(obs) = self.find_observation_mut(id) {
            obs.covered_by = Some(parent);
        }
    }

    // ── Strength & worth queries ────────────────────────────────────────────

    /// Count raw strength of oriented relation `relation` (`end_a.top.neuron == self.id`) across this neuron's
    /// `H` observations, respecting `covered_by` (`None` or `Some(for_func)`).
    /// When `for_func == Some(f)`, applies the Self-Stripping Rule to `snap.end_b` if `f`
    /// already lifted the far endpoint (so relations newly joined onto `f` or advancing cycles of `f`
    /// see their real endpoint history without thrashing, while still dropping cleanly to `0` once
    /// those observations flush out of `H`!).
    /// Each observation contributes `1.0 - best_error` for its best matching edge (`error < 0.5`).
    pub fn raw_strength_for(&self, relation: &FuncRelation, for_func: Option<NeuronId>) -> f32 {
        let mut obs_ids: Vec<ObservationId> = Vec::new();
        let key_direct = (relation.top_b().neuron_id, relation.offset.clone());
        if let Some(list) = self.hist_index.get(&key_direct) {
            obs_ids.extend(list.iter().copied());
        }
        if let Some(f_id) = for_func {
            if f_id != relation.top_b().neuron_id {
                let key_lifted = (f_id, relation.offset.clone());
                if let Some(list) = self.hist_index.get(&key_lifted) {
                    for &s in list {
                        if !obs_ids.contains(&s) {
                            obs_ids.push(s);
                        }
                    }
                }
            }
        }
        if obs_ids.is_empty() {
            return 0.0;
        }
        let mut total = 0.0f32;
        for id in obs_ids {
            let Some(row) = self.find_observation(id) else {
                continue;
            };
            let allowed = match (row.covered_by, for_func) {
                (None, _) => true,
                (Some(cov), Some(f)) => cov == f,
                (Some(_), None) => false,
            };
            if !allowed {
                continue;
            }
            let mut best_gain = 0.0f32;
            for snap in &row.edges {
                if let Some(err) = match_oriented(relation, &snap.end_a, &snap.end_b, &snap.offset) {
                    let g = 1.0 - err;
                    if g > best_gain {
                        best_gain = g;
                    }
                }
                if let Some(f_id) = for_func {
                    if snap.end_b.len() >= 2 && snap.end_b.last().map_or(false, |tb| tb.neuron_id == f_id) {
                        let stripped_b = &snap.end_b[..snap.end_b.len() - 1];
                        if let Some(err) = match_oriented(relation, &snap.end_a, stripped_b, &snap.offset) {
                            let g = 1.0 - err;
                            if g > best_gain {
                                best_gain = g;
                            }
                        }
                    }
                }
            }
            total += best_gain;
        }
        total
    }

    /// Count how many rows of this neuron had `covered_by == None` (uncovered / standalone) and held an
    /// edge matching `relation` — used for Symmetric Cut-Split bare-edge loss counting.
    pub fn uncovered_strength(&self, relation: &FuncRelation) -> f32 {
        self.raw_strength_for(relation, None)
    }

    /// Unified **`inside + beside`** `(with, without)` count over this interneuron's last `H` calls.
    ///
    /// For each Call row in `self.history`:
    /// - If `relation.relation_id` is recorded in `row.inner` (Call ran *after* `relation` joined): sum all hit scores
    ///   for `relation.relation_id`; if `> 0.0`, add to `with` (multi-lap Calls accumulate hits per lap; stopping after
    ///   >= 1 lap is never a miss!), else add `1.0` to `without`.
    /// - Otherwise (Call ran *before* `relation` joined): check `beside` in `row.edges` (stripping `self` off
    ///   `end_a` at `attach_phase`) and `row.absorbed` (stripping `self` off both ends). If matched with
    ///   `error < 0.5`, add `1.0 - best_err` to `with`, else add `1.0` to `without`.
    pub fn count_inside_beside(
        &self,
        relation: &FuncRelation,
        phase_a: PhaseId,
        phase_b: PhaseId,
        neighbor_relation_ids: &[RelationId],
    ) -> (f32, f32) {
        let mut with = 0.0f32;
        let mut without = 0.0f32;
        for row in &self.history {
            let mut has_inner = false;
            let mut inner_sum = 0.0f32;
            for &(relation_id, score) in &row.inner {
                if relation_id == relation.relation_id {
                    has_inner = true;
                    inner_sum += score;
                }
            }
            if has_inner {
                if inner_sum > 0.0 {
                    with += inner_sum;
                } else {
                    without += 1.0;
                }
                continue;
            }
            // Skip ancient pre-growth calls that ran before the attachment bead existed in this FuncDef.
            if !neighbor_relation_ids.is_empty()
                && !row.inner.iter().any(|&(relation_id, _)| neighbor_relation_ids.contains(&relation_id))
            {
                continue;
            }
            // Pre-join Call: check `beside` (`row.edges` and `row.absorbed`) via Self-Stripping!
            let best_beside = self.best_beside_match_in_row(row, relation, phase_a, phase_b);
            if best_beside > 0.0 {
                with += best_beside;
            } else {
                without += 1.0;
            }
        }
        (with, without)
    }

    /// Best `(1.0 - error)` match for `relation` standing **beside** (or **absorbed** in) `row`, using
    /// the Self-Stripping Rule: strip `self.id` from `end_a` (and from `end_b` when an adjacent
    /// Call of `self.id` stands at the opposite end), or from both ends for `absorbed`.
    pub fn best_beside_match_in_row(
        &self,
        row: &Observation,
        relation: &FuncRelation,
        phase_a: PhaseId,
        phase_b: PhaseId,
    ) -> f32 {
        let mut best = 0.0f32;
        for snap in &row.edges {
            let Some(top_a) = snap.end_a.last() else {
                continue;
            };
            if top_a.neuron_id != self.id || snap.end_a.len() < 2 {
                continue;
            }
            let stripped_a = &snap.end_a[..snap.end_a.len() - 1];
            let top_b = snap.end_b.last();
            let b_is_self = top_b.map_or(false, |tb| tb.neuron_id == self.id && snap.end_b.len() >= 2);
            let stripped_b = if b_is_self {
                &snap.end_b[..snap.end_b.len() - 1]
            } else {
                &snap.end_b[..]
            };

            if top_a.phase_id == phase_a && (!b_is_self || top_b.unwrap().phase_id == phase_b) {
                if let Some(err) = match_oriented(relation, stripped_a, stripped_b, &snap.offset) {
                    best = best.max(1.0 - err);
                }
            }
            if top_a.phase_id == phase_b && (!b_is_self || top_b.unwrap().phase_id == phase_a) {
                if let Some(err) = match_oriented(relation, stripped_b, stripped_a, &snap.offset.negated()) {
                    best = best.max(1.0 - err);
                }
            }
        }
        for snap in &row.absorbed {
            let (Some(ta), Some(tb)) = (snap.end_a.last(), snap.end_b.last()) else {
                continue;
            };
            if ta.neuron_id != self.id || tb.neuron_id != self.id || snap.end_a.len() < 2 || snap.end_b.len() < 2 {
                continue;
            }
            let sa = &snap.end_a[..snap.end_a.len() - 1];
            let sb = &snap.end_b[..snap.end_b.len() - 1];
            if ta.phase_id == phase_a && tb.phase_id == phase_b {
                if let Some(err) = match_oriented(relation, sa, sb, &snap.offset) {
                    best = best.max(1.0 - err);
                }
            }
            if ta.phase_id == phase_b && tb.phase_id == phase_a {
                if let Some(err) = match_oriented(relation, sb, sa, &snap.offset.negated()) {
                    best = best.max(1.0 - err);
                }
            }
        }
        best
    }

    // ── Bounded H-row & stack maintenance (decommissioning, Cut-Split, Inline-Merge)

    /// Lower-stack & history scrubbing when `dead_id` is decommissioned:
    /// - Removes `dead_id` from `listeners`, `used_by`, and the recorded reward outcomes.
    /// - In `history`: drops edges whose TOP neuron is `dead_id`, and strips `dead_id` from lower
    ///   stack positions (`[W, HBar, SubShape] -> [W, SubShape]`).
    /// - Clears `covered_by` if it was `Some(dead_id)`.
    pub fn forget_neuron(&mut self, dead_id: NeuronId) {
        self.remove_listener_interneuron(dead_id);
        self.listeners.retain(|(nb, _), _| *nb != dead_id);
        self.remove_used_by(dead_id);
        let mut changed = false;
        for row in &mut self.history {
            if row.covered_by == Some(dead_id) {
                row.covered_by = None;
            }
            row.rewards.retain(|o| o.target.read_neuron() != Some(dead_id));
            for list in [&mut row.edges, &mut row.absorbed] {
                let before = list.len();
                list.retain_mut(|snap| {
                    if snap.top_a().map_or(true, |f| f.neuron_id == dead_id)
                        || snap.top_b().map_or(true, |f| f.neuron_id == dead_id)
                    {
                        return false;
                    }
                    let la = snap.end_a.len();
                    let lb = snap.end_b.len();
                    snap.end_a.retain(|f| f.neuron_id != dead_id);
                    snap.end_b.retain(|f| f.neuron_id != dead_id);
                    if snap.end_a.len() != la || snap.end_b.len() != lb {
                        changed = true;
                    }
                    !snap.end_a.is_empty() && !snap.end_b.is_empty()
                });
                if list.len() != before {
                    changed = true;
                }
            }
        }
        if changed {
            self.rebuild_indexes();
        }
    }

    /// Rewrite stack frames across `self.history` for `Cut-Split`:
    /// replaces every frame `(old_neuron_id, old_phase)` in `phase_map` with `(new_neuron_id, new_phase)`.
    pub fn rewrite_cut_split(
        &mut self,
        old_neuron_id: NeuronId,
        new_neuron_id: NeuronId,
        phase_map: &FxHashMap<PhaseId, PhaseId>,
    ) {
        let mut hist_changed = false;
        for row in &mut self.history {
            for list in [&mut row.edges, &mut row.absorbed] {
                for snap in list.iter_mut() {
                    for stack in [&mut snap.end_a, &mut snap.end_b] {
                        for frame in stack.iter_mut() {
                            if frame.neuron_id == old_neuron_id {
                                if let Some(&new_p) = phase_map.get(&frame.phase_id) {
                                    frame.neuron_id = new_neuron_id;
                                    frame.phase_id = new_p;
                                    hist_changed = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        if hist_changed {
            self.rebuild_indexes();
        }
    }

    /// Rewrite `self.history` for `Inline-Merge` of open thread `child` into `parent`:
    /// stacked `[..., child@p_i, parent@p_child, ...]` and bare `[..., child@p_i]` both become
    /// `[..., parent@mapped_p_i, ...]`, and reward outcomes that named either follow the same map.
    pub fn rewrite_inline_merge(
        &mut self,
        child: NeuronId,
        parent: NeuronId,
        parent_child_phase: PhaseId,
        child_to_parent_phase: &FxHashMap<PhaseId, PhaseId>,
        tip_phase: PhaseId,
    ) {

        let is_parent = self.id == parent;
        let mut hist_changed = false;
        for row in &mut self.history {

            // An observation the child covered is covered by the parent from now on.
            if row.covered_by == Some(child) {
                row.covered_by = Some(parent);
                hist_changed = true;
            }

            // A parent observation that stood on the child bead now stands on the child's own tip bead.
            if is_parent && row.phase == parent_child_phase {
                row.phase = tip_phase;
            }
            for list in [&mut row.edges, &mut row.absorbed] {
                for snap in list.iter_mut() {
                    for stack in [&mut snap.end_a, &mut snap.end_b] {
                        if rewrite_stack_inline(stack, child, parent, parent_child_phase, child_to_parent_phase) {
                            hist_changed = true;
                        }
                    }
                }
            }

            // Reward outcomes migrate with the splice: the holder phase on the parent, the target everywhere.
            for outcome in row.rewards.iter_mut() {
                if is_parent && outcome.holder_phase == parent_child_phase {
                    outcome.holder_phase = tip_phase;
                }
                let OutcomeTarget::Neuron(target, phase) = outcome.target else {
                    continue;
                };
                if target == child {
                    let mapped = child_to_parent_phase.get(&phase).copied().unwrap_or(tip_phase);
                    outcome.target = OutcomeTarget::Neuron(parent, mapped);
                } else if target == parent && phase == parent_child_phase {
                    outcome.target = OutcomeTarget::Neuron(parent, tip_phase);
                }
            }
        }
        if hist_changed {
            self.rebuild_indexes();
        }
    }

    // ── Observation rewards ─────────────────────────────────────────────────

    /// Record apex outcomes and reward shares onto this neuron's live observations.
    /// A write whose observation has left `H` is dropped.
    pub fn record_outcomes(&mut self, writes: Vec<OutcomeWrite>) {

        for write in writes {
            match write {

                // A new occurrence is appended with the share of the frame it stood in.
                OutcomeWrite::Record { observation_id, outcome } => {
                    if let Some(obs) = self.find_observation_mut(observation_id) {
                        obs.rewards.push(outcome);
                    }
                }

                // An earlier-frame share adds into what that stance recorded for that frame.
                OutcomeWrite::Share { observation_id, holder_phase, offset_t, frame, target, reward } => {
                    let Some(obs) = self.find_observation_mut(observation_id) else {
                        continue;
                    };
                    for o in obs.rewards.iter_mut() {
                        let recorded = o.frame == frame && o.holder_phase == holder_phase && o.offset[0] == offset_t;
                        let Some(named) = o.target.read_neuron() else {
                            continue;
                        };
                        if recorded && target.map_or(true, |t| t == named) {
                            o.reward += reward;
                        }
                    }
                }
            }
        }
    }

    /// Tally the outcomes recorded across the `H` observations at `holder_phase` and temporal offset
    /// `offset_t`, one entry per target and full offset.
    pub fn tally_outcomes(&self, holder_phase: PhaseId, offset_t: i32) -> Vec<OutcomeTally> {

        let mut tallies: Vec<OutcomeTally> = Vec::new();
        let mut slot_of: FxHashMap<(OutcomeTarget, Offset), usize> = FxHashMap::default();
        for row in &self.history {
            for o in &row.rewards {
                if o.holder_phase != holder_phase || o.offset[0] != offset_t {
                    continue;
                }
                let key = (o.target, o.offset.clone());
                let at = *slot_of.entry(key).or_insert_with(|| {
                    tallies.push(OutcomeTally {
                        holder_phase,
                        target: o.target,
                        offset: o.offset.clone(),
                        count: 0,
                        total: 0.0,
                        abs_total: 0.0,
                    });
                    tallies.len() - 1
                });
                let tally = &mut tallies[at];
                tally.count += 1;
                tally.total += o.reward;
                tally.abs_total += o.reward.abs();
            }
        }
        tallies
    }

    /// Number of reward outcomes held across the `H` observations.
    pub fn count_outcomes(&self) -> usize {
        self.history.iter().map(|row| row.rewards.len()).sum()
    }

    /// Inspect helper for `describe_neurons` / debugging: observation count and every outcome tally.
    pub fn inspect(&self) -> (usize, Vec<OutcomeTally>) {

        let mut tallies: Vec<OutcomeTally> = Vec::new();
        let mut slot_of: FxHashMap<(PhaseId, OutcomeTarget, Offset), usize> = FxHashMap::default();
        for row in &self.history {
            for o in &row.rewards {
                let key = (o.holder_phase, o.target, o.offset.clone());
                let at = *slot_of.entry(key).or_insert_with(|| {
                    tallies.push(OutcomeTally {
                        holder_phase: o.holder_phase,
                        target: o.target,
                        offset: o.offset.clone(),
                        count: 0,
                        total: 0.0,
                        abs_total: 0.0,
                    });
                    tallies.len() - 1
                });
                let tally = &mut tallies[at];
                tally.count += 1;
                tally.total += o.reward;
                tally.abs_total += o.reward.abs();
            }
        }
        tallies.sort_by(|a, b| {
            (a.holder_phase, a.target, &a.offset).cmp(&(b.holder_phase, b.target, &b.offset))
        });
        (self.history.len(), tallies)
    }

    /// Check if any `FuncDef` on this neuron already holds a relation matching `cand` in either
    /// orientation under the Static top gate + per-edge match threshold (`error < 0.5`).
    pub fn holds_matching_relation(&self, cand: &FuncRelation) -> bool {
        let neg_off = cand.offset.negated();
        self.def.as_ref().map_or(false, |def| {
            def.relations.iter().any(|r| {
                match_oriented(r, &cand.end_a, &cand.end_b, &cand.offset).is_some()
                    || match_oriented(r, &cand.end_b, &cand.end_a, &neg_off).is_some()
            })
        })
    }

    /// Check if `self.history` has any call where `relation` matched either direction (`inside` or `beside`).
    pub fn has_any_match_in_history(&self, relation: &FuncRelation) -> bool {
        self.history.iter().any(|row| {
            row.edges
                .iter()
                .any(|s| match_snap_either(relation, s).is_some())
        })
    }
}

/// Relabel `child` frames of a `NeuronState` stack onto `parent` after an Inline-Merge:
/// stacked `[..., child@p_i, parent@p_child, ...]` collapses to `[..., parent@mapped_p_i, ...]`,
/// and a `child@p_i` frame with no parent frame over it becomes `parent@mapped_p_i` in place.
pub fn rewrite_stack_inline(
    stack: &mut Vec<NeuronState>,
    child: NeuronId,
    parent: NeuronId,
    parent_child_phase: PhaseId,
    child_to_parent_phase: &FxHashMap<PhaseId, PhaseId>,
) -> bool {

    let mut changed = false;
    let mut i = 0;
    while i < stack.len() {
        let mapped = (stack[i].neuron_id == child)
            .then(|| child_to_parent_phase.get(&stack[i].phase_id).copied())
            .flatten();
        let Some(mapped_p) = mapped else {
            i += 1;
            continue;
        };
        let stacked = stack
            .get(i + 1)
            .map_or(false, |up| up.neuron_id == parent && up.phase_id == parent_child_phase);
        if stacked {
            stack[i + 1].phase_id = mapped_p;
            stack.remove(i);
        } else {
            stack[i].neuron_id = parent;
            stack[i].phase_id = mapped_p;
            i += 1;
        }
        changed = true;
    }
    changed
}
