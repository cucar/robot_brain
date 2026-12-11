/// Neuron: durable per-neuron state (D2, D18, D25, D47, D53, D56).
///
/// An interneuron owns one `FuncDef` (`def`) along with monotonic per-neuron `next_phase_id` and
/// `next_rel_id` counters (so a Call needs only `neuron` and `phase_id`, with zero `FuncId`).
/// Participating neurons hold outgoing `listeners` (single reverse index for Pass 1 Finding R53 and
/// D36 uniqueness — no separate `exact_rels` map) and `used_by` back-references (for Pass 2 non-firing
/// Leave/Cut-Split checks, Inline-Merge stack updates, and R38 scrubbing).

use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

use crate::core::{EdgeSnapshot, Offset};
use crate::dictionary::{match_oriented, match_snap_either, FuncDef, FuncRelation};
use crate::storage::{ActivateItem, Observation, OutcomeTally, OutcomeTarget, OutcomeWrite};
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
    /// Monotonic per-neuron `RelId` allocator (unique in `inner_index`).
    pub next_rel_id: RelId,
    /// Outgoing axons `(neighbor_top_neuron, offset) -> Vec<interneuron_id>` (Finding R53 & D36 uniqueness).
    pub listeners: FxHashMap<(NeuronId, Offset), Vec<NeuronId>>,
    /// Back-references `(parent_interneuron, min_stack_depth)` where `0` = top level, `> 0` = deeper in stack.
    pub used_by: Vec<(NeuronId, u32)>,
    /// Bounded ring buffer of the last `H` observations (oldest first, D18): neighborhoods and rewards.
    pub history: VecDeque<Observation>,
    pub next_row_seq: RowSeq,
    /// Outside edge index `(neighbor_top_neuron, offset) -> Vec<RowSeq>` (D47).
    pub hist_index: FxHashMap<(NeuronId, Offset), Vec<RowSeq>>,
    /// Calls only: inside relation hit/miss index `RelId -> Vec<(RowSeq, f32)>` (D47).
    pub inner_index: FxHashMap<RelId, Vec<(RowSeq, f32)>>,
    /// Bumped by every change to `history` or its indexes, so a value read from them can be kept until it changes.
    #[serde(skip)]
    pub hist_version: u64,
}

impl Neuron {
    pub fn new(id: NeuronId, h: usize) -> Self {
        Neuron {
            id,
            h: h.max(1),
            alive: true,
            def: None,
            next_phase_id: 0,
            next_rel_id: 0,
            listeners: FxHashMap::default(),
            used_by: Vec::new(),
            history: VecDeque::with_capacity(h.min(256)),
            next_row_seq: 1,
            hist_index: FxHashMap::default(),
            inner_index: FxHashMap::default(),
            hist_version: 0,
        }
    }

    pub fn alloc_phase_id(&mut self) -> PhaseId {
        let p = self.next_phase_id;
        self.next_phase_id += 1;
        p
    }

    pub fn alloc_rel_id(&mut self) -> RelId {
        let r = self.next_rel_id;
        self.next_rel_id += 1;
        r
    }

    /// Clear everything when decommissioned (R38).
    pub fn clear(&mut self) {
        self.hist_version += 1;
        self.alive = false;
        self.def = None;
        self.listeners.clear();
        self.used_by.clear();
        self.history.clear();
        self.hist_index.clear();
        self.inner_index.clear();
    }

    // ── Listener & used_by registration ─────────────────────────────────────

    pub fn add_listener(&mut self, neighbor: NeuronId, offset: Offset, inter: NeuronId) {
        let entry = self.listeners.entry((neighbor, offset)).or_default();
        if !entry.contains(&inter) {
            entry.push(inter);
        }
    }

    pub fn remove_listener_inter(&mut self, inter: NeuronId) {
        self.listeners.retain(|_, list| {
            list.retain(|&id| id != inter);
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

    // ── History & index management (D18, D47, R20) ──────────────────────────

    fn find_row_mut(&mut self, seq: RowSeq) -> Option<&mut Observation> {
        self.hist_version += 1;
        let first = self.history.front()?.seq;
        if seq < first {
            return None;
        }
        let idx = (seq - first) as usize;
        self.history.get_mut(idx).filter(|r| r.seq == seq)
    }

    /// A row whose change no strength reads (its rewards, inner hits or absorbed edges): the version stays.
    fn find_row_keeping_version(&mut self, seq: RowSeq) -> Option<&mut Observation> {
        let first = self.history.front()?.seq;
        if seq < first {
            return None;
        }
        let idx = (seq - first) as usize;
        self.history.get_mut(idx).filter(|r| r.seq == seq)
    }

    pub fn find_row(&self, seq: RowSeq) -> Option<&Observation> {
        let first = self.history.front()?.seq;
        if seq < first {
            return None;
        }
        let idx = (seq - first) as usize;
        self.history.get(idx).filter(|r| r.seq == seq)
    }

    /// Admit a batch of newly activated items (evicting oldest rows if `len > H`),
    /// returning each item's assigned `(ActId, RowSeq)`.
    pub fn activate_batch(&mut self, items: Vec<ActivateItem>, learning: bool) -> Vec<(ActivationId, RowSeq)> {
        self.hist_version += 1;
        let mut out = Vec::with_capacity(items.len());
        if !learning {
            return out;
        }
        for item in items {
            if self.history.len() >= self.h {
                if let Some(evicted) = self.history.pop_front() {
                    self.unindex_row(&evicted);
                }
            }
            let seq = self.next_row_seq;
            self.next_row_seq += 1;
            let row = Observation {
                seq,
                act: item.act,
                phase: item.phase,
                covered_by: None,
                edges: item.edges,
                absorbed: item.absorbed,
                inner: item.inner,
                rewards: Vec::new(),
            };
            self.index_row(&row);
            self.history.push_back(row);
            out.push((item.act, seq));
        }
        out
    }

    fn index_row(&mut self, row: &Observation) {
        self.hist_version += 1;
        let mut seen_keys: FxHashSet<(NeuronId, Offset)> = FxHashSet::default();
        for snap in &row.edges {
            if let Some(tb) = snap.top_b() {
                let key = (tb.neuron_id, snap.offset.clone());
                if seen_keys.insert(key.clone()) {
                    self.hist_index.entry(key).or_default().push(row.seq);
                }
            }
        }
        for &(rel_id, score) in &row.inner {
            self.inner_index.entry(rel_id).or_default().push((row.seq, score));
        }
    }

    fn unindex_row(&mut self, row: &Observation) {
        self.hist_version += 1;
        let mut seen_keys: FxHashSet<(NeuronId, Offset)> = FxHashSet::default();
        for snap in &row.edges {
            if let Some(tb) = snap.top_b() {
                let key = (tb.neuron_id, snap.offset.clone());
                if seen_keys.insert(key.clone()) {
                    if let Some(list) = self.hist_index.get_mut(&key) {
                        list.retain(|&s| s != row.seq);
                        if list.is_empty() {
                            self.hist_index.remove(&key);
                        }
                    }
                }
            }
        }
        let mut seen_rels: FxHashSet<RelId> = FxHashSet::default();
        for &(rel_id, _) in &row.inner {
            if seen_rels.insert(rel_id) {
                if let Some(list) = self.inner_index.get_mut(&rel_id) {
                    list.retain(|(s, _)| *s != row.seq);
                    if list.is_empty() {
                        self.inner_index.remove(&rel_id);
                    }
                }
            }
        }
    }

    /// Rebuild `hist_index` and `inner_index` cleanly from `self.history` (used after `R38` / stack rewrites / load).
    pub fn rebuild_indexes(&mut self) {
        self.hist_version += 1;
        self.hist_index.clear();
        self.inner_index.clear();
        let rows = std::mem::take(&mut self.history);
        for row in &rows {
            self.index_row(row);
        }
        self.history = rows;
    }

    /// Live causal update (Edge Case 2): append a newly arrived outside edge or replace a lifted
    /// edge in place on an activation's existing `Observation`, keeping `hist_index` exact.
    pub fn append_live_edge(&mut self, seq: RowSeq, snap: EdgeSnapshot) {
        let new_key = snap.top_b().map(|tb| (tb.neuron_id, snap.offset.clone()));
        let mut stale_old_key: Option<(NeuronId, Offset)> = None;
        {
            let Some(row) = self.find_row_mut(seq) else {
                return;
            };
            if let Some(existing) = row.edges.iter_mut().find(|e| e.edge_id == snap.edge_id) {
                let old_key = existing.top_b().map(|tb| (tb.neuron_id, existing.offset.clone()));
                *existing = snap;
                if old_key != new_key {
                    if let Some(ok) = old_key {
                        let still_has = row.edges.iter().any(|e| {
                            e.top_b().map(|tb| (tb.neuron_id, e.offset.clone())).as_ref() == Some(&ok)
                        });
                        if !still_has {
                            stale_old_key = Some(ok);
                        }
                    }
                }
            } else {
                row.edges.push(snap);
            }
        }
        if let Some(ok) = stale_old_key {
            if let Some(list) = self.hist_index.get_mut(&ok) {
                list.retain(|&s| s != seq);
                if list.is_empty() {
                    self.hist_index.remove(&ok);
                }
            }
        }
        if let Some(k) = new_key {
            let list = self.hist_index.entry(k).or_default();
            if !list.contains(&seq) {
                list.push(seq);
            }
        }
    }

    /// Live causal update (Edge Case 2): append newly matched inner hits and absorbed edges when a live Call extends,
    /// and drop consumed (matched or absorbed) edges from `row.edges` / `hist_index` so they no longer linger
    /// as phantom outside neighbors.
    pub fn record_live_extension(
        &mut self,
        seq: RowSeq,
        new_inner: &[(RelId, f32)],
        new_absorbed: &[EdgeSnapshot],
        consumed_edges: &[EdgeId],
    ) {
        let mut stale_keys: Vec<(NeuronId, Offset)> = Vec::new();
        // Only consumed edges change what a strength reads; new inner hits and absorbed edges keep the version.
        if !consumed_edges.is_empty() {
            self.hist_version += 1;
        }
        {
            let Some(row) = self.find_row_keeping_version(seq) else {
                return;
            };
            if !consumed_edges.is_empty() {
                let mut removed_keys: Vec<(NeuronId, Offset)> = Vec::new();
                row.edges.retain(|e| {
                    if consumed_edges.contains(&e.edge_id) {
                        if let Some(tb) = e.top_b() {
                            removed_keys.push((tb.neuron_id, e.offset.clone()));
                        }
                        false
                    } else {
                        true
                    }
                });
                for key in removed_keys {
                    let still_has = row
                        .edges
                        .iter()
                        .any(|e| e.top_b().map(|tb| (tb.neuron_id, e.offset.clone())).as_ref() == Some(&key));
                    if !still_has && !stale_keys.contains(&key) {
                        stale_keys.push(key);
                    }
                }
            }
            for &(rel_id, score) in new_inner {
                // If an earlier 0.0 miss placeholder existed for `rel_id` (e.g., partial unfolding thread), replace it
                if let Some(slot) = row.inner.iter_mut().find(|(id, s)| *id == rel_id && *s == 0.0) {
                    slot.1 = score;
                } else {
                    row.inner.push((rel_id, score));
                }
            }
            for abs in new_absorbed {
                row.absorbed.push(abs.clone());
            }
        }
        for key in stale_keys {
            if let Some(list) = self.hist_index.get_mut(&key) {
                list.retain(|&s| s != seq);
                if list.is_empty() {
                    self.hist_index.remove(&key);
                }
            }
        }
        // Keep `inner_index` synchronized for updated `rel_id`s
        for &(rel_id, score) in new_inner {
            let list = self.inner_index.entry(rel_id).or_default();
            if let Some(slot) = list.iter_mut().find(|(s, v)| *s == seq && *v == 0.0) {
                slot.1 = score;
            } else {
                list.push((seq, score));
            }
        }
    }

    /// Mark an activation's `Observation.covered_by` once a parent Call covers it (D10, D18).
    pub fn set_covered_by(&mut self, seq: RowSeq, parent: NeuronId) {
        if let Some(row) = self.find_row_mut(seq) {
            row.covered_by = Some(parent);
        }
    }

    // ── Strength & worth queries (D47, D57) ─────────────────────────────────

    /// Count raw strength of oriented relation `rel` (`end_a.top.neuron == self.id`) across this neuron's
    /// `H` rows, respecting `covered_by` (`None` or `Some(for_func)`).
    /// When `for_func == Some(f)`, applies the Self-Stripping Rule (`D34`) to `snap.end_b` if `f`
    /// already lifted the far endpoint (so relations newly joined onto `f` or advancing cycles of `f`
    /// see their real endpoint history without thrashing, while still dropping cleanly to `0` once
    /// those rows flush out of `H`!).
    /// Each row contributes `1.0 - best_error` for its best matching edge (`error < 0.5`).
    pub fn raw_strength_for(&self, rel: &FuncRelation, for_func: Option<NeuronId>) -> f32 {
        let mut seqs: Vec<RowSeq> = Vec::new();
        let key_direct = (rel.top_b().neuron_id, rel.offset.clone());
        if let Some(list) = self.hist_index.get(&key_direct) {
            seqs.extend(list.iter().copied());
        }
        if let Some(f_id) = for_func {
            if f_id != rel.top_b().neuron_id {
                let key_lifted = (f_id, rel.offset.clone());
                if let Some(list) = self.hist_index.get(&key_lifted) {
                    for &s in list {
                        if !seqs.contains(&s) {
                            seqs.push(s);
                        }
                    }
                }
            }
        }
        if seqs.is_empty() {
            return 0.0;
        }
        // Only an edge whose far top is `rel`'s far top, or `for_func` to strip off, can match.
        let rb = rel.top_b().neuron_id;
        let mut total = 0.0f32;
        for seq in seqs {
            let Some(row) = self.find_row(seq) else {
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
                let Some(far) = snap.end_b.last().map(|tb| tb.neuron_id) else {
                    continue;
                };
                if far != rb && Some(far) != for_func {
                    continue;
                }
                if let Some(err) = match_oriented(rel, &snap.end_a, &snap.end_b, &snap.offset) {
                    let g = 1.0 - err;
                    if g > best_gain {
                        best_gain = g;
                    }
                }
                if let Some(f_id) = for_func {
                    if snap.end_b.len() >= 2 && far == f_id {
                        let stripped_b = &snap.end_b[..snap.end_b.len() - 1];
                        if let Some(err) = match_oriented(rel, &snap.end_a, stripped_b, &snap.offset) {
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
    /// edge matching `rel` — used for Symmetric `D13` Cut-Split bare-edge loss counting (R54).
    pub fn uncovered_strength(&self, rel: &FuncRelation) -> f32 {
        self.raw_strength_for(rel, None)
    }

    /// Unified **`inside + beside`** `(with, without)` count over this interneuron's last `H` calls (D57, R18).
    ///
    /// For each Call row in `self.history`:
    /// - If `rel.rel_id` is recorded in `row.inner` (Call ran *after* `rel` joined): sum all hit scores
    ///   for `rel.rel_id`; if `> 0.0`, add to `with` (multi-lap Calls accumulate hits per lap; stopping after
    ///   >= 1 lap is never a miss!), else add `1.0` to `without`.
    /// - Otherwise (Call ran *before* `rel` joined): check `beside` in `row.edges` (stripping `self` off
    ///   `end_a` at `attach_phase`) and `row.absorbed` (stripping `self` off both ends). If matched with
    ///   `error < 0.5`, add `1.0 - best_err` to `with`, else add `1.0` to `without`.
    pub fn count_inside_beside(
        &self,
        rel: &FuncRelation,
        phase_a: PhaseId,
        phase_b: PhaseId,
        neighbor_rids: &[RelId],
    ) -> (f32, f32) {
        let mut with = 0.0f32;
        let mut without = 0.0f32;
        for row in &self.history {
            let mut has_inner = false;
            let mut inner_sum = 0.0f32;
            for &(rid, score) in &row.inner {
                if rid == rel.rel_id {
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
            if !neighbor_rids.is_empty()
                && !row.inner.iter().any(|&(rid, _)| neighbor_rids.contains(&rid))
            {
                continue;
            }
            // Pre-join Call: check `beside` (`row.edges` and `row.absorbed`) via Self-Stripping!
            let best_beside = self.best_beside_match_in_row(row, rel, phase_a, phase_b);
            if best_beside > 0.0 {
                with += best_beside;
            } else {
                without += 1.0;
            }
        }
        (with, without)
    }

    /// Best `(1.0 - error)` match for `rel` standing **beside** (or **absorbed** in) `row`, using
    /// the Self-Stripping Rule (D34): strip `self.id` from `end_a` (and from `end_b` when an adjacent
    /// Call of `self.id` stands at the opposite end), or from both ends for `absorbed`.
    pub fn best_beside_match_in_row(
        &self,
        row: &Observation,
        rel: &FuncRelation,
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
                if let Some(err) = match_oriented(rel, stripped_a, stripped_b, &snap.offset) {
                    best = best.max(1.0 - err);
                }
            }
            if top_a.phase_id == phase_b && (!b_is_self || top_b.unwrap().phase_id == phase_a) {
                if let Some(err) = match_oriented(rel, stripped_b, stripped_a, &snap.offset.negated()) {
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
                if let Some(err) = match_oriented(rel, sa, sb, &snap.offset) {
                    best = best.max(1.0 - err);
                }
            }
            if ta.phase_id == phase_b && tb.phase_id == phase_a {
                if let Some(err) = match_oriented(rel, sb, sa, &snap.offset.negated()) {
                    best = best.max(1.0 - err);
                }
            }
        }
        best
    }

    // ── Bounded H-row & stack maintenance (R38, Cut-Split, Inline-Merge) ────

    /// `R38` lower-stack & history scrubbing when the neurons in `dead` are decommissioned, in one pass:
    /// - Removes them from `listeners`, `used_by`, and the recorded reward outcomes.
    /// - In `history`: drops edges whose TOP neuron is dead, and strips dead neurons from lower
    ///   stack positions (`[W, HBar, SubShape] -> [W, SubShape]`).
    /// - Clears `covered_by` if it was a dead neuron.
    pub fn forget_neurons(&mut self, dead: &FxHashSet<NeuronId>) {
        self.listeners.retain(|_, list| {
            list.retain(|id| !dead.contains(id));
            !list.is_empty()
        });
        self.listeners.retain(|(nb, _), _| !dead.contains(nb));
        self.used_by.retain(|(p, _)| !dead.contains(p));
        let mut changed = false;
        // Whether a row's cover changed: the history version moves on only where something a strength reads changed.
        let mut uncovered = false;
        for row in &mut self.history {
            if row.covered_by.map_or(false, |c| dead.contains(&c)) {
                row.covered_by = None;
                uncovered = true;
            }
            row.rewards.retain(|o| o.target.read_neuron().map_or(true, |n| !dead.contains(&n)));
            for list in [&mut row.edges, &mut row.absorbed] {
                let before = list.len();
                list.retain_mut(|snap| {
                    if snap.top_a().map_or(true, |f| dead.contains(&f.neuron_id))
                        || snap.top_b().map_or(true, |f| dead.contains(&f.neuron_id))
                    {
                        return false;
                    }
                    let la = snap.end_a.len();
                    let lb = snap.end_b.len();
                    snap.end_a.retain(|f| !dead.contains(&f.neuron_id));
                    snap.end_b.retain(|f| !dead.contains(&f.neuron_id));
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
        } else if uncovered {
            self.hist_version += 1;
        }
    }

    /// Rewrite stack frames across `self.history` for `Cut-Split`:
    /// replaces every frame `(old_neuron, old_phase)` in `phase_map` with `(new_neuron, new_phase)`.
    pub fn rewrite_cut_split(
        &mut self,
        old_neuron: NeuronId,
        new_neuron: NeuronId,
        phase_map: &FxHashMap<PhaseId, PhaseId>,
    ) {
        self.hist_version += 1;
        let mut hist_changed = false;
        for row in &mut self.history {
            for list in [&mut row.edges, &mut row.absorbed] {
                for snap in list.iter_mut() {
                    for stack in [&mut snap.end_a, &mut snap.end_b] {
                        for frame in stack.iter_mut() {
                            if frame.neuron_id == old_neuron {
                                if let Some(&new_p) = phase_map.get(&frame.phase_id) {
                                    frame.neuron_id = new_neuron;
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

    /// Rewrite `self.history` for `Inline-Merge` of open thread `child` into `parent` (R54):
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
        self.hist_version += 1;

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

    // ── Observation rewards (D25, R31, R33) ─────────────────────────────────

    /// Record apex outcomes and reward shares onto this neuron's live observations (§7.1).
    /// A write whose observation has left `H` is dropped.
    pub fn record_outcomes(&mut self, writes: Vec<OutcomeWrite>) {

        for write in writes {
            match write {

                // A new occurrence is appended with the share of the frame it stood in.
                OutcomeWrite::Record { seq, outcome } => {
                    if let Some(row) = self.find_row_keeping_version(seq) {
                        row.rewards.push(outcome);
                    }
                }

                // An earlier-frame share adds into what that stance recorded for that frame.
                OutcomeWrite::Share { seq, holder_phase, offset_t, frame, target, reward } => {
                    let Some(row) = self.find_row_keeping_version(seq) else {
                        continue;
                    };
                    for o in row.rewards.iter_mut() {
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
    /// `offset_t`, one entry per target and full offset (D25).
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
    /// orientation under the Static top gate + per-edge `D54` (`error < 0.5`) rule (D36).
    pub fn holds_matching_rel(&self, cand: &FuncRelation) -> bool {
        let neg_off = cand.offset.negated();
        self.def.as_ref().map_or(false, |def| {
            def.rels.iter().any(|r| {
                match_oriented(r, &cand.end_a, &cand.end_b, &cand.offset).is_some()
                    || match_oriented(r, &cand.end_b, &cand.end_a, &neg_off).is_some()
            })
        })
    }

    /// Check if `self.history` has any call where `rel` matched either direction (`inside` or `beside`).
    pub fn has_any_match_in_history(&self, rel: &FuncRelation) -> bool {
        self.history.iter().any(|row| {
            row.edges
                .iter()
                .any(|s| match_snap_either(rel, s).is_some())
        })
    }
}

/// Relabel `child` frames of a `NeuronState` stack onto `parent` after an Inline-Merge (R54):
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
