/// Neuron: durable per-neuron state.
///
/// An interneuron owns one `Function` (`function`) along with monotonic per-neuron `next_phase_id` and
/// `next_relation_id` counters (so a Call needs only `neuron` and `phase_id`, with zero `FuncId`).
/// Participating neurons hold `function_index` (single reverse index for recognition Finding and
/// relation uniqueness — no separate `exact_relations` map) and `used_by` back-references (for learning non-firing
/// Leave/Cut-Split checks, Inline-Merge stack updates, and decommissioning scrubbing).

use std::collections::VecDeque;
use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHashSet};

use crate::board::{Board, Edge};
use crate::core::{EdgeSnapshot, Offset};
use crate::dictionary::{Function, Relation};
use crate::storage::edge_index_data::{EdgeIndexData, EdgeIndexKey};
use crate::storage::outcome_index_data::{ConsequenceIndexData, ConsequenceIndexKey};
use crate::storage::relation_index_data::RelationIndexData;
use crate::storage::{
    Consequence, ConsequenceSummary, ConsequenceTarget, ConsequenceWrite, FunctionIndexUpdate, HistoryRewrite,
    LeaveCandidate, Observation, RecognitionOp, SplitCandidate, UpdateSupportQuery,
};
use crate::types::*;

/// Uncovered `edge_index` key `(top_a.phase_id, top_b.neuron_id, offset)` qualifying for `Create` (`upper_bound >= 3`).
pub type CreateCandidateKey = (PhaseId, NeuronId, Offset);

/// Durable neuron state owned inside a `Column`.
#[derive(Clone, Debug)]
pub struct Neuron {
    pub id: NeuronId,
    pub h: usize,
    pub alive: bool,
    /// Interneurons only: the one owned function (`None` for a base neuron or an emptied interneuron).
    pub function: Option<Function>,
    /// Monotonic per-neuron `PhaseId` allocator (never reused, never renumbered).
    pub next_phase_id: PhaseId,
    /// Monotonic per-neuron `RelationId` allocator (unique in `relation_index`).
    pub next_relation_id: RelationId,
    /// Reverse index `(neighbor_top_neuron, offset) -> Vec<interneuron_id>` (Finding & uniqueness).
    pub function_index: FxHashMap<(NeuronId, Offset), Vec<NeuronId>>,
    /// Back-references `(parent_interneuron, min_stack_depth)` where `0` = top level, `> 0` = deeper in stack.
    pub used_by: Vec<(NeuronId, u32)>,
    /// Bounded ring buffer of the last `H` observations (oldest first): neighborhoods and rewards.
    pub history: VecDeque<Observation>,
    pub next_observation_id: ObservationId,
    /// Partitioned outside-edge index `(covered_by, top_a.phase_id, top_b.neuron_id, offset) -> EdgeIndexData`.
    pub edge_index: FxHashMap<EdgeIndexKey, EdgeIndexData>,
    /// Exact derived subset of `edge_index` keys that can mathematically qualify for outside `Join`:
    /// uncovered keys (`covered_by == None`) with `len >= 2`, plus `len == 1` self-neighbor keys (`top_b == self.id`).
    pub join_candidate_keys: FxHashSet<EdgeIndexKey>,
    /// Exact derived subset of uncovered `edge_index` keys whose support upper bound reaches `>= 3` (`Create`).
    pub create_candidate_keys: FxHashSet<CreateCandidateKey>,
    /// Calls only: inside relation hit/miss summary index `RelationId -> RelationIndexData`.
    pub relation_index: FxHashMap<RelationId, RelationIndexData>,
    /// Consequence summary index `(holder_phase, offset_t) -> ConsequenceIndexData` (votable base/silent targets only).
    pub outcome_index: FxHashMap<ConsequenceIndexKey, ConsequenceIndexData>,
    /// Total number of `Consequence` entries held across `self.history` (including interneuron targets).
    pub outcome_count: usize,
    /// Upper bound (`< base_neuron_count`) distinguishing votable base neurons from interneurons.
    base_neuron_count: NeuronId,
    /// Index into `Thalamus.history_ledger` marking the last lazy mutation already applied to `self.history`.
    pub synced_version: usize,
    /// Compact bitset of `NeuronId`s that appear anywhere in `self.history` for O(1) lazy-sync skipping.
    history_seen: Vec<u64>,
}

impl Neuron {
    /// Allocate a fresh living `Neuron` with an `H`-bounded observation ring buffer.
    pub fn new(id: NeuronId, h: usize) -> Self {

        // Clamp history capacity to at least 1 so `observe` always retains the latest row.
        Neuron {
            id,
            h: h.max(1),
            alive: true,
            function: None,
            next_phase_id: 0,
            next_relation_id: 0,
            function_index: FxHashMap::default(),
            used_by: Vec::new(),
            history: VecDeque::new(),
            next_observation_id: 1,
            edge_index: FxHashMap::default(),
            join_candidate_keys: FxHashSet::default(),
            create_candidate_keys: FxHashSet::default(),
            relation_index: FxHashMap::default(),
            outcome_index: FxHashMap::default(),
            outcome_count: 0,
            base_neuron_count: 0,
            synced_version: 0,
            history_seen: Vec::new(),
        }
    }

    /// Set the neuron's lazy history-ledger cursor (used on fresh allocation or backup restore).
    #[inline]
    pub fn set_synced_version(&mut self, version: usize) {
        self.synced_version = version;
    }

    /// Record `neuron_id` into a compact bitset word vector.
    #[inline]
    fn set_seen_bit(history_seen: &mut Vec<u64>, neuron_id: NeuronId) {

        // Grow the word vector if needed and set the bit corresponding to `neuron_id`.
        let word = (neuron_id as usize) >> 6;
        let bit = 1u64 << ((neuron_id as usize) & 63);
        if word >= history_seen.len() {
            history_seen.resize(word + 1, 0);
        }
        history_seen[word] |= bit;
    }

    /// Record `neuron_id` in this neuron's compact `history_seen` bitset.
    #[inline]
    fn mark_neuron_seen(&mut self, neuron_id: NeuronId) {
        Self::set_seen_bit(&mut self.history_seen, neuron_id);
    }

    /// True when `neuron_id` may appear somewhere in `self.history` (false positives are safe; false negatives impossible).
    #[inline]
    fn seen_in_history(&self, neuron_id: NeuronId) -> bool {
        let word = (neuron_id as usize) >> 6;
        let bit = 1u64 << ((neuron_id as usize) & 63);
        self.history_seen.get(word).map_or(false, |&mask| (mask & bit) != 0)
    }

    /// Record every `NeuronId` present in `edge.end_a` and `edge.end_b` into `self.history_seen`.
    fn mark_edge_seen(&mut self, edge: &EdgeSnapshot) {
        Self::mark_stack_seen_into(&mut self.history_seen, edge.end_a.as_slice());
        Self::mark_stack_seen_into(&mut self.history_seen, edge.end_b.as_slice());
    }

    /// Record every `NeuronId` in a stack slice into `history_seen`.
    fn mark_stack_seen_into(history_seen: &mut Vec<u64>, frames: &[NeuronState]) {
        for frame in frames {
            Self::set_seen_bit(history_seen, frame.neuron_id);
        }
    }

    /// Record every `NeuronId` present in an edge list into `history_seen`.
    fn mark_edge_list_seen_into(history_seen: &mut Vec<u64>, edges: &[EdgeSnapshot]) {
        for edge in edges {
            Self::mark_stack_seen_into(history_seen, edge.end_a.as_slice());
            Self::mark_stack_seen_into(history_seen, edge.end_b.as_slice());
        }
    }

    /// Record every `NeuronId` present in an edge list into `self.history_seen`.
    fn mark_edge_list_seen(&mut self, edges: &[EdgeSnapshot]) {
        Self::mark_edge_list_seen_into(&mut self.history_seen, edges);
    }

    /// Record every target `NeuronId` present in `rewards` into `history_seen`.
    fn mark_rewards_seen_into(history_seen: &mut Vec<u64>, rewards: &[Consequence]) {
        for outcome in rewards {
            if let Some(target_id) = outcome.target.read_neuron() {
                Self::set_seen_bit(history_seen, target_id);
            }
        }
    }

    /// Record every `NeuronId` present anywhere in `observation` into `history_seen`.
    fn mark_observation_seen_into(history_seen: &mut Vec<u64>, observation: &Observation) {

        // Mark covering parent, outside edges, absorbed edges, and reward targets.
        if let Some(parent_id) = observation.covered_by {
            Self::set_seen_bit(history_seen, parent_id);
        }
        Self::mark_edge_list_seen_into(history_seen, &observation.edges);
        Self::mark_edge_list_seen_into(history_seen, &observation.absorbed);
        Self::mark_rewards_seen_into(history_seen, &observation.rewards);
    }

    /// Record every `NeuronId` present anywhere in `observation` into `self.history_seen`.
    fn mark_observation_seen(&mut self, observation: &Observation) {
        Self::mark_observation_seen_into(&mut self.history_seen, observation);
    }

    /// Rebuild `self.history_seen` cleanly from `self.history` without cloning observations.
    fn rebuild_history_seen(&mut self) {
        self.history_seen.clear();
        for observation in &self.history {
            Self::mark_observation_seen_into(&mut self.history_seen, observation);
        }
    }

    /// Record the brain's fixed count of base neurons (`0..base_neuron_count`) for `outcome_index` filtering.
    #[inline]
    pub fn set_base_neuron_count(&mut self, base_neuron_count: NeuronId) {
        self.base_neuron_count = base_neuron_count;
    }

    /// Whether `target` is votable during inference (a silent action dimension or a base neuron `< base_neuron_count`).
    #[inline]
    fn is_votable_target(target: ConsequenceTarget, base_neuron_count: NeuronId) -> bool {
        match target {
            ConsequenceTarget::Silent(_) => true,
            ConsequenceTarget::Neuron(neuron_id, _) => neuron_id < base_neuron_count,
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

    /// Clear everything when decommissioned, releasing all backing heap buffers immediately.
    pub fn clear(&mut self) {

        // Mark dead and replace all collections with empty defaults so heap capacity is freed.
        self.alive = false;
        self.function = None;
        self.function_index = FxHashMap::default();
        self.used_by = Vec::new();
        self.history = VecDeque::new();
        self.edge_index = FxHashMap::default();
        self.join_candidate_keys = FxHashSet::default();
        self.create_candidate_keys = FxHashSet::default();
        self.relation_index = FxHashMap::default();
        self.outcome_index = FxHashMap::default();
        self.outcome_count = 0;
        self.history_seen = Vec::new();
    }

    /// Retire this neuron in place, returning its `used_by` parent IDs before clearing its durable state.
    pub fn retire(&mut self) -> Vec<NeuronId> {
        let parents: Vec<NeuronId> = self.used_by.iter().map(|&(parent_id, _)| parent_id).collect();
        self.clear();
        parents
    }

    /// Scrub all `dead_ids` from `self.function`, returning `(changed, became_empty, old_refs, updated_function)`.
    pub fn scrub_dead_neurons(
        &mut self,
        dead_ids: &FxHashSet<NeuronId>,
    ) -> (bool, bool, Vec<NeuronId>, Option<Function>) {

        // Skip dead or function-less neurons immediately.
        if !self.alive { return (false, false, Vec::new(), None); }
        let Some(old_function) = self.function.take() else { return (false, false, Vec::new(), None); };
        let old_refs: Vec<NeuronId> = old_function.referenced_neurons().into_iter().map(|(id, _)| id).collect();
        if !old_refs.iter().any(|id| dead_ids.contains(id)) {
            self.function = Some(old_function);
            return (false, false, Vec::new(), None);
        }

        // Scrub every dead ID from `old_function` in deterministic order and store the surviving definition.
        let mut surviving = Some(old_function);
        let mut sorted_dead: Vec<NeuronId> = dead_ids.iter().copied().collect();
        sorted_dead.sort_unstable();
        for dead_id in sorted_dead {
            surviving = surviving.and_then(|function| function.scrub_dead_neuron(dead_id));
            if surviving.is_none() { break; }
        }
        let became_empty = surviving.is_none();
        self.function = surviving.clone();
        (true, became_empty, old_refs, surviving)
    }

    /// Apply a batch of lookup-index (`function_index` / `used_by`) updates to this neuron.
    pub fn apply_function_index_updates(&mut self, updates: Vec<FunctionIndexUpdate>) {

        // Apply each update in order so removals precede re-registrations on the same interneuron.
        for update in updates {
            match update {
                FunctionIndexUpdate::ClearFor(interneuron_id) => {
                    self.remove_function_index(interneuron_id);
                    self.remove_used_by(interneuron_id);
                }
                FunctionIndexUpdate::AddFunctionIndex { neighbor_id, offset, interneuron_id } => {
                    self.add_function_index(neighbor_id, offset, interneuron_id);
                }
                FunctionIndexUpdate::AddUsedBy { interneuron_id, depth } => {
                    self.add_used_by(interneuron_id, depth);
                }
            }
        }
    }

    /// Lazily replay missed `HistoryRewrite` entries from `ledger[self.synced_version..target_version]`
    /// onto `self.history`, using `self.history_seen` to skip untouched neurons in O(1).
    pub fn sync_history_ledger(&mut self, ledger: &[HistoryRewrite], target_version: usize) {

        // Fast path: skip immediately when already caught up or dead.
        if !self.alive || self.synced_version >= target_version {
            self.synced_version = self.synced_version.max(target_version);
            return;
        }

        // Replay only entries targeting a neuron present in `self.history_seen`.
        for entry in &ledger[self.synced_version..target_version] {
            self.apply_history_rewrite(entry);
        }
        self.synced_version = target_version;
    }

    /// Apply one lazy `HistoryRewrite` entry to `self.history` if its target ID appears in `self.history_seen`.
    fn apply_history_rewrite(&mut self, entry: &HistoryRewrite) {

        // Check `self.history_seen` first so ~95-99% of entries skip with zero history scan.
        match entry {
            HistoryRewrite::DropDeadNeurons { dead_ids, dead_list } => {
                if !dead_list.iter().any(|&id| self.seen_in_history(id)) { return; }
                self.scrub_history_dead_neurons(dead_ids);
            }
            HistoryRewrite::ReassignPhases { from_neuron, to_neuron, phase_map } => {
                if !self.seen_in_history(*from_neuron) { return; }
                self.rewrite_cut_split(*from_neuron, *to_neuron, phase_map);
                self.mark_neuron_seen(*to_neuron);
            }
            HistoryRewrite::SpliceChildIntoParent {
                child_id,
                parent_id,
                parent_child_phase,
                child_to_parent_phase,
                tip_phase,
            } => {
                if !self.seen_in_history(*child_id) && !self.seen_in_history(*parent_id) { return; }
                self.rewrite_inline_merge(*child_id, *parent_id, *parent_child_phase, child_to_parent_phase, *tip_phase);
                self.mark_neuron_seen(*parent_id);
            }
        }
    }

    // ── Function index & used_by registration ───────────────────────────────

    /// Register `interneuron_id` under `(neighbor, offset)` in `self.function_index`.
    pub fn add_function_index(&mut self, neighbor: NeuronId, offset: Offset, interneuron_id: NeuronId) {
        let entry = self.function_index.entry((neighbor, offset)).or_default();
        if !entry.contains(&interneuron_id) {
            entry.push(interneuron_id);
        }
    }

    /// Remove `interneuron_id` from every bucket of `self.function_index`, pruning empty entries.
    pub fn remove_function_index(&mut self, interneuron_id: NeuronId) {
        self.function_index.retain(|_, list| {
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

    // ── Local edge-to-relation matching (Recognition Phase 2) ───────────────

    /// Return all parent `NeuronId`s currently recorded in `self.used_by`.
    pub fn used_by_parent_ids(&self) -> Vec<NeuronId> {
        self.used_by.iter().map(|&(parent_id, _)| parent_id).collect()
    }

    /// Return all interneuron IDs indexed under `(neighbor_id, offset)` in `self.function_index`.
    pub fn lookup_function_index(&self, neighbor_id: NeuronId, offset: &Offset) -> Vec<NeuronId> {
        self.function_index
            .get(&(neighbor_id, offset.clone()))
            .cloned()
            .unwrap_or_default()
    }

    /// Hop 1: get potential matching interneuron IDs from `self.function_index` for each
    /// `(edge_idx, neighbor_id, offset)` query.
    pub fn get_edge_functions(&self, queries: &[(usize, NeuronId, &Offset)]) -> Vec<(usize, Vec<NeuronId>)> {

        // Query only this neuron's local `function_index` for every edge starting at `self.id`.
        let mut hits = Vec::new();
        for &(edge_idx, neighbor_id, offset) in queries {
            let Some(interneuron_ids) = self.function_index.get(&(neighbor_id, offset.clone())) else { continue; };
            if !interneuron_ids.is_empty() {
                hits.push((edge_idx, interneuron_ids.clone()));
            }
        }
        hits
    }

    /// Hop 2: match every edge indexed by `edge_indices` against `self.function`'s relations (forward and reversed),
    /// Match each targeted edge in `edge_indices` against `self.function`'s relations in both orientations,
    /// returning `Some(FunctionMatches)` only when at least one edge matches (sharing one `Arc<Function>`).
    pub fn match_edge_relations(&self, edges: &[&Edge], edge_indices: &[usize]) -> Option<FunctionMatches> {

        // Skip retired interneurons or neurons holding no non-empty `Function`.
        if !self.alive { return None; }
        let function = self.function.as_ref()?;
        if function.is_empty() { return None; }

        // Match each targeted edge against `self.function`; wrap `function` only if any matched.
        let mut matches = Vec::new();
        for &edge_idx in edge_indices {
            self.match_edge(edges[edge_idx], &mut matches);
        }
        if matches.is_empty() { return None; }
        Some(FunctionMatches { interneuron_id: self.id, function: Some(Arc::new(function.clone())), matches })
    }

    /// Query `board.top_neuron_edges` for only the active edges whose top neurons can match
    /// `self.function`, returning `(current_function, matches)`.
    pub fn refresh_edge_matches_from_board(&self, board: &Board) -> (Option<Arc<Function>>, Vec<RelationMatch>) {

        // Return empty immediately if this interneuron is retired or holds no non-empty `Function`.
        if !self.alive { return (None, Vec::new()); }
        let Some(function) = self.function.as_ref() else { return (None, Vec::new()); };
        if function.is_empty() { return (None, Vec::new()); }

        // Gather deduplicated active candidate edges across every relation's smaller top-neuron bucket.
        let candidate_ids = Self::collect_board_candidate_edge_ids(function, board);
        let mut matches = Vec::new();
        for edge_id in candidate_ids {
            let Some(edge) = board.edge(edge_id) else { continue; };
            self.match_edge(edge, &mut matches);
        }
        (Some(Arc::new(function.clone())), matches)
    }

    /// Collect sorted deduplicated active `EdgeId`s on `board` whose top neuron pair matches any relation of `function`.
    fn collect_board_candidate_edge_ids(function: &Function, board: &Board) -> Vec<EdgeId> {

        // Query each relation's smaller `top_neuron_edges` bucket and deduplicate shared edges across relations.
        let mut seen: FxHashSet<EdgeId> = FxHashSet::default();
        let mut candidate_ids = Vec::new();
        for relation in &function.relations {
            Self::append_relation_board_candidates(relation, board, &mut seen, &mut candidate_ids);
        }
        candidate_ids.sort_unstable();
        candidate_ids
    }

    /// Append unseen active `EdgeId`s from `board.top_neuron_edges` whose top pair matches `relation`.
    fn append_relation_board_candidates(
        relation: &Relation,
        board: &Board,
        seen: &mut FxHashSet<EdgeId>,
        out: &mut Vec<EdgeId>,
    ) {

        // Inspect only the shorter endpoint bucket and filter to exact top-neuron pairs in either orientation.
        let relation_a = relation.top_a().neuron_id;
        let relation_b = relation.top_b().neuron_id;
        for &edge_id in board.candidate_edge_ids_for_pair(relation_a, relation_b) {
            let Some(edge) = board.edge(edge_id) else { continue; };
            let top_a_id = edge.top_a().neuron_id;
            let top_b_id = edge.top_b().neuron_id;
            let pair_matches =
                (top_a_id == relation_a && top_b_id == relation_b) || (top_a_id == relation_b && top_b_id == relation_a);
            if pair_matches && seen.insert(edge_id) {
                out.push(edge_id);
            }
        }
    }

    /// Filter active `edges` against `self.function`'s top neurons and match qualifying edges locally,
    /// returning `(current_function, matches)` for `refresh_interneuron_edge_matches`.
    pub fn refresh_edge_matches(&self, edges: &[&Edge]) -> (Option<Arc<Function>>, Vec<RelationMatch>) {

        // Return empty immediately if this interneuron is retired or holds no non-empty `Function`.
        if !self.alive { return (None, Vec::new()); }
        let Some(function) = self.function.as_ref() else { return (None, Vec::new()); };
        if function.is_empty() { return (None, Vec::new()); }

        // Pre-filter active edges by top neurons and collect all full-stack matches for `self.function`.
        let mut matches = Vec::new();
        for &edge in edges {
            if !self.edge_matches_function_tops(edge) { continue; }
            self.match_edge(edge, &mut matches);
        }
        (Some(Arc::new(function.clone())), matches)
    }

    /// Match one edge against every relation of `self.function` in both forward (`a -> b`) and reversed (`b -> a`) orientations.
    fn match_edge(&self, edge: &Edge, out: &mut Vec<RelationMatch>) {

        // Skip if `self.function` is absent or `edge` is missing either stack; read top IDs and negated offset once.
        let Some(function) = self.function.as_ref() else { return; };
        if edge.a_stack.is_empty() || edge.b_stack.is_empty() { return; }
        let top_a = edge.top_a().activation_id;
        let top_b = edge.top_b().activation_id;
        let negated_offset = edge.offset.negated();

        // Check every relation of `self.function` against `edge` in both orientations.
        for (relation_no, relation) in function.relations.iter().enumerate() {

            // Forward orientation (`a_stack -> b_stack` at `+offset`): record match oriented `top_a -> top_b`.
            if let Some(error) = relation.match_oriented(&edge.a_stack, &edge.b_stack, &edge.offset) {
                out.push(RelationMatch {
                    edge_id: edge.id,
                    from_id: top_a,
                    to_id: top_b,
                    relation_id: relation.relation_id,
                    relation_no: relation_no as u16,
                    error,
                });
            }

            // Reversed orientation (`b_stack -> a_stack` at `-offset`): record match oriented `top_b -> top_a`.
            if let Some(error) = relation.match_oriented(&edge.b_stack, &edge.a_stack, &negated_offset) {
                out.push(RelationMatch {
                    edge_id: edge.id,
                    from_id: top_b,
                    to_id: top_a,
                    relation_id: relation.relation_id,
                    relation_no: relation_no as u16,
                    error,
                });
            }
        }
    }

    /// Whether `edge`'s top neuron pair matches any relation of `self.function` in either orientation.
    #[inline]
    fn edge_matches_function_tops(&self, edge: &Edge) -> bool {

        // Compare the edge's top neuron pair against every relation's top neurons in both orientations.
        let Some(function) = self.function.as_ref() else { return false; };
        let top_a_id = edge.top_a().neuron_id;
        let top_b_id = edge.top_b().neuron_id;
        function.relations.iter().any(|relation| {
            let relation_a = relation.top_a().neuron_id;
            let relation_b = relation.top_b().neuron_id;
            (top_a_id == relation_a && top_b_id == relation_b) || (top_a_id == relation_b && top_b_id == relation_a)
        })
    }

    // ── History & index management ──────────────────────────────────────────

    /// Look up an `Observation` by `id` directly in a history ring buffer (allowing disjoint field borrows).
    fn find_observation_in_history_mut(
        history: &mut VecDeque<Observation>,
        id: ObservationId,
    ) -> Option<&mut Observation> {

        // Index directly via the monotonic first observation ID in `history`.
        let first = history.front()?.id;
        if id < first {
            return None;
        }
        let index = (id - first) as usize;
        history.get_mut(index).filter(|observation| observation.id == id)
    }

    /// Look up a mutable `Observation` by `id` in `self.history`.
    fn find_observation_mut(&mut self, id: ObservationId) -> Option<&mut Observation> {
        Self::find_observation_in_history_mut(&mut self.history, id)
    }

    pub fn find_observation(&self, id: ObservationId) -> Option<&Observation> {
        let first = self.history.front()?.id;
        if id < first {
            return None;
        }
        let idx = (id - first) as usize;
        self.history.get(idx).filter(|o| o.id == id)
    }

    /// Open a new observation in this neuron's `H`-bounded history directly under its final `covered_by`,
    /// evicting the oldest observation when `len >= H`, and return its assigned `ObservationId`.
    pub fn open_observation(
        &mut self,
        activation_id: ActivationId,
        phase: PhaseId,
        covered_by: Option<NeuronId>,
        mut edges: Vec<EdgeSnapshot>,
        absorbed: Vec<EdgeSnapshot>,
        inner: Vec<(RelationId, f32)>,
    ) -> ObservationId {

        // Evict the oldest observation when the bounded history ring is full.
        if self.history.len() >= self.h {
            self.evict_oldest_observation();
        }

        // Base neurons never run `Join`, so keep their `edges` sorted by `edge_id` for O(log E) lookup.
        if self.function.is_none() {
            edges.sort_unstable_by_key(|edge| edge.edge_id);
        }

        // Allocate the next monotonic ID, index the observation under its final `covered_by`, and push it.
        let id = self.next_observation_id;
        self.next_observation_id += 1;
        let observation = Observation {
            id,
            activation_id,
            phase,
            covered_by,
            edges,
            absorbed,
            inner,
            rewards: Vec::new(),
        };
        self.index_observation(&observation);
        self.mark_observation_seen(&observation);
        self.history.push_back(observation);
        id
    }

    /// Pop and unindex the oldest observation from `self.history`.
    fn evict_oldest_observation(&mut self) {
        if let Some(evicted) = self.history.pop_front() {
            self.unindex_observation(&evicted);
        }
    }

    /// Locate `edge_id` inside `Observation.edges` (O(log E) binary search on base neurons,
    /// linear scan on interneurons whose edge order drives `Join` tie-breaking).
    #[inline]
    pub(crate) fn find_observation_edge_pos(
        edges: &[EdgeSnapshot],
        edge_id: EdgeId,
        sorted_by_id: bool,
    ) -> Option<usize> {

        // Binary-search base neurons whose `edges` are maintained in ascending `edge_id` order.
        if sorted_by_id {
            return edges.binary_search_by_key(&edge_id, |edge| edge.edge_id).ok();
        }
        edges.iter().position(|edge| edge.edge_id == edge_id)
    }

    /// Exact integer upper bound on uncovered support for one `EdgeIndexData` partition
    /// (every distinct observation contributes at most `1.0`, even when multiple physical edges share the key).
    #[inline]
    pub(crate) fn edge_index_upper_bound(index_data: &EdgeIndexData) -> usize {
        index_data.distinct_observations() as usize
    }

    /// Keep `join_candidate_keys` and `create_candidate_keys` exact for `key` after an `edge_index` update.
    #[inline]
    fn sync_derived_edge_keys(
        track_join: bool,
        neuron_id: NeuronId,
        join_candidate_keys: &mut FxHashSet<EdgeIndexKey>,
        create_candidate_keys: &mut FxHashSet<CreateCandidateKey>,
        key: &EdgeIndexKey,
        distinct_observations: usize,
    ) {

        // Uncovered partitions feed both `create_candidate_keys` (`>= 3` obs) and interneuron `join_candidate_keys`.
        if key.0.is_some() { return; }
        Self::sync_create_candidate_key(create_candidate_keys, key, distinct_observations);
        if track_join {
            Self::sync_join_candidate_key(neuron_id, join_candidate_keys, key, distinct_observations);
        }
    }

    /// Keep `create_candidate_keys` exact for uncovered `key`: present iff `distinct_observations >= 3`.
    #[inline]
    fn sync_create_candidate_key(
        create_candidate_keys: &mut FxHashSet<CreateCandidateKey>,
        key: &EdgeIndexKey,
        distinct_observations: usize,
    ) {

        // Insert only when `distinct_observations >= 3`; remove otherwise.
        let create_key = (key.1, key.2, key.3.clone());
        if distinct_observations < 3 {
            create_candidate_keys.remove(&create_key);
            return;
        }
        create_candidate_keys.insert(create_key);
    }

    /// Keep `join_candidate_keys` exact for uncovered `key` on an interneuron: present iff
    /// `distinct_observations >= 2` or `(distinct_observations == 1 && top_b_neuron_id == neuron_id)`.
    #[inline]
    fn sync_join_candidate_key(
        neuron_id: NeuronId,
        join_candidate_keys: &mut FxHashSet<EdgeIndexKey>,
        key: &EdgeIndexKey,
        distinct_observations: usize,
    ) {

        // Insert only when this uncovered partition can participate in a positive-gain Join.
        let qualifies = distinct_observations >= 2 || (distinct_observations == 1 && key.2 == neuron_id);
        if !qualifies {
            join_candidate_keys.remove(key);
            return;
        }
        if !join_candidate_keys.contains(key) {
            join_candidate_keys.insert(key.clone());
        }
    }

    /// Insert all outside edges of `observation` into `edge_index` and sync `join_candidate_keys` / `create_candidate_keys`.
    ///
    /// Takes index maps directly (instead of `&mut self`) so `rebuild_indexes` can iterate
    /// `&mut self.history` without cloning observations.
    fn index_edges(
        track_join: bool,
        neuron_id: NeuronId,
        edge_index: &mut FxHashMap<EdgeIndexKey, EdgeIndexData>,
        join_candidate_keys: &mut FxHashSet<EdgeIndexKey>,
        create_candidate_keys: &mut FxHashSet<CreateCandidateKey>,
        observation: &Observation,
    ) {

        // Index each outside edge under its `(covered_by, phase_a, top_b_neuron_id, offset)` key.
        for snap in &observation.edges {
            let Some(key) = snap.index_key(observation.covered_by) else { continue; };
            let entry = edge_index.entry(key.clone()).or_default();
            entry.insert(observation.id, snap.edge_id, snap.is_base_exact());
            let distinct_observations = Self::edge_index_upper_bound(entry);
            Self::sync_derived_edge_keys(
                track_join,
                neuron_id,
                join_candidate_keys,
                create_candidate_keys,
                &key,
                distinct_observations,
            );
        }
    }

    /// Insert all inside relation hit/miss records of `observation` into `relation_index`.
    fn index_relations(
        relation_index: &mut FxHashMap<RelationId, RelationIndexData>,
        observation: &Observation,
    ) {

        // Aggregate each `(relation_id, score)` record into its per-relation summary entry.
        for &(relation_id, score) in &observation.inner {
            relation_index
                .entry(relation_id)
                .or_default()
                .record_score(observation.id, score);
        }
    }

    /// Insert votable consequences of `observation` into `outcome_index` and bump `outcome_count` for all entries.
    fn index_outcomes(
        outcome_index: &mut FxHashMap<ConsequenceIndexKey, ConsequenceIndexData>,
        outcome_count: &mut usize,
        base_neuron_count: NeuronId,
        observation: &Observation,
    ) {

        // Count every outcome and index votable base/silent targets under `(holder_phase, offset_t)`.
        for outcome in &observation.rewards {
            *outcome_count += 1;
            if !Self::is_votable_target(outcome.target, base_neuron_count) {
                continue;
            }
            let key = (outcome.holder_phase, outcome.offset[0]);
            outcome_index
                .entry(key)
                .or_default()
                .record(outcome.target, outcome.offset.clone(), outcome.reward);
        }
    }

    /// Add a newly recorded `observation` to `self.edge_index`, `self.relation_index`, and `self.outcome_index`.
    fn index_observation(&mut self, observation: &Observation) {

        // Populate outside-edge, inner-relation, and consequence indexes from `observation`.
        let track_join = self.function.is_some();
        Self::index_edges(
            track_join,
            self.id,
            &mut self.edge_index,
            &mut self.join_candidate_keys,
            &mut self.create_candidate_keys,
            observation,
        );
        Self::index_relations(&mut self.relation_index, observation);
        Self::index_outcomes(&mut self.outcome_index, &mut self.outcome_count, self.base_neuron_count, observation);
    }

    /// Remove one `(observation_id, edge_id)` entry from `self.edge_index` under `key`,
    /// pruning `key` if empty and syncing `join_candidate_keys` and `create_candidate_keys`.
    fn remove_edge_from_index(&mut self, key: &EdgeIndexKey, observation_id: ObservationId, edge_id: EdgeId) {

        // Look up the partition entry, remove this edge, prune if empty, and sync derived candidate keys.
        let Some(index_data) = self.edge_index.get_mut(key) else { return; };
        index_data.remove_edge(observation_id, edge_id);
        let remaining_obs = Self::edge_index_upper_bound(index_data);
        if remaining_obs == 0 {
            self.edge_index.remove(key);
        }
        Self::sync_derived_edge_keys(
            self.function.is_some(),
            self.id,
            &mut self.join_candidate_keys,
            &mut self.create_candidate_keys,
            key,
            remaining_obs,
        );
    }

    /// Remove all `edge_index` entries belonging to an evicted `observation`, pruning empty keys.
    fn unindex_observation_edges(&mut self, observation: &Observation) {

        // Deduplicate keys so each affected `EdgeIndexData` removes `observation.id` once.
        let track_join = self.function.is_some();
        let mut seen_keys: FxHashSet<EdgeIndexKey> = FxHashSet::default();
        for snap in &observation.edges {
            let Some(key) = snap.index_key(observation.covered_by) else { continue; };
            if !seen_keys.insert(key.clone()) { continue; }
            let Some(index_data) = self.edge_index.get_mut(&key) else { continue; };
            index_data.remove_observation(observation.id);
            let remaining_obs = Self::edge_index_upper_bound(index_data);
            if remaining_obs == 0 {
                self.edge_index.remove(&key);
            }
            Self::sync_derived_edge_keys(
                track_join,
                self.id,
                &mut self.join_candidate_keys,
                &mut self.create_candidate_keys,
                &key,
                remaining_obs,
            );
        }
    }

    /// Remove all `relation_index` entries belonging to an evicted `observation`, pruning empty keys.
    fn unindex_observation_relations(&mut self, observation: &Observation) {

        // Deduplicate relation IDs so each affected `RelationIndexData` removes `observation.id` once.
        let mut seen_relation_ids: FxHashSet<RelationId> = FxHashSet::default();
        for &(relation_id, _) in &observation.inner {
            if !seen_relation_ids.insert(relation_id) {
                continue;
            }
            let Some(index_data) = self.relation_index.get_mut(&relation_id) else {
                continue;
            };
            index_data.remove_observation(observation.id);
            if index_data.is_empty() {
                self.relation_index.remove(&relation_id);
            }
        }
    }

    /// Remove votable `outcome_index` entries belonging to an evicted `observation` and update `outcome_count`.
    fn unindex_observation_outcomes(&mut self, observation: &Observation) {

        // Decrement total count for every evicted outcome and remove votable targets from `outcome_index`.
        for outcome in &observation.rewards {
            self.outcome_count = self.outcome_count.saturating_sub(1);
            if !Self::is_votable_target(outcome.target, self.base_neuron_count) {
                continue;
            }
            let key = (outcome.holder_phase, outcome.offset[0]);
            let Some(index_data) = self.outcome_index.get_mut(&key) else {
                continue;
            };
            index_data.remove(outcome.target, &outcome.offset, outcome.reward);
            if index_data.is_empty() {
                self.outcome_index.remove(&key);
            }
        }
    }

    /// Remove all `edge_index`, `relation_index`, and `outcome_index` entries belonging to an evicted
    /// `observation`, pruning any index keys that become empty.
    fn unindex_observation(&mut self, observation: &Observation) {
        self.unindex_observation_edges(observation);
        self.unindex_observation_relations(observation);
        self.unindex_observation_outcomes(observation);
    }

    /// Rebuild only `edge_index`, `join_candidate_keys`, and `create_candidate_keys` cleanly from `self.history`.
    fn rebuild_edge_index(&mut self) {

        // Clear edge indexes, then re-index outside edges chronologically.
        let track_join = self.function.is_some();
        self.edge_index.clear();
        self.join_candidate_keys.clear();
        self.create_candidate_keys.clear();
        for observation in &self.history {
            Self::index_edges(
                track_join,
                self.id,
                &mut self.edge_index,
                &mut self.join_candidate_keys,
                &mut self.create_candidate_keys,
                observation,
            );
        }
    }

    /// Rebuild `edge_index`, `join_candidate_keys`, `create_candidate_keys`, `relation_index`,
    /// `outcome_index`, and `outcome_count` cleanly from `self.history` while restoring sorted invariants.
    pub fn rebuild_indexes(&mut self) {

        // Clear all derived indexes, restore sorted `edges`/`rewards`, and re-index in chronological order.
        let track_join = self.function.is_some();
        self.edge_index.clear();
        self.join_candidate_keys.clear();
        self.create_candidate_keys.clear();
        self.relation_index.clear();
        self.outcome_index.clear();
        self.outcome_count = 0;
        for observation in &mut self.history {
            if !track_join {
                observation.edges.sort_unstable_by_key(|edge| edge.edge_id);
            }
            observation.rewards.sort_by_key(|entry| (entry.holder_phase, entry.offset[0]));
            Self::index_edges(
                track_join,
                self.id,
                &mut self.edge_index,
                &mut self.join_candidate_keys,
                &mut self.create_candidate_keys,
                observation,
            );
            Self::index_relations(&mut self.relation_index, observation);
            Self::index_outcomes(&mut self.outcome_index, &mut self.outcome_count, self.base_neuron_count, observation);
        }
        self.rebuild_history_seen();
    }

    /// Append a newly arrived outside edge or replace a lifted edge in place on an existing
    /// `Observation`, keeping `edge_index`, `join_candidate_keys`, and `create_candidate_keys` exact.
    fn merge_edge(&mut self, id: ObservationId, snap: EdgeSnapshot) {

        // Record stack IDs in `history_seen` and update `observation.edges` in place.
        self.mark_edge_seen(&snap);
        let edge_id = snap.edge_id;
        let new_base = snap.is_base_exact();
        let Some((old_key, new_key)) = self.upsert_observation_edge(id, snap) else { return; };

        // Remove the stale index entry if the edge moved keys or changed base-exactness.
        if let Some(stale_key) = old_key {
            self.remove_edge_from_index(&stale_key, id, edge_id);
        }

        // Insert the updated edge under its new key and sync derived candidate keys.
        if let Some(key) = new_key {
            let entry = self.edge_index.entry(key.clone()).or_default();
            entry.insert(id, edge_id, new_base);
            let distinct_observations = Self::edge_index_upper_bound(entry);
            Self::sync_derived_edge_keys(
                self.function.is_some(),
                self.id,
                &mut self.join_candidate_keys,
                &mut self.create_candidate_keys,
                &key,
                distinct_observations,
            );
        }
    }

    /// Insert or replace `snap` in `observation_id`'s `edges` slice (maintaining sorted `edge_id`
    /// order on base neurons), returning `None` if gone or `(index_key, is_base_exact)` did not change.
    fn upsert_observation_edge(
        &mut self,
        id: ObservationId,
        snap: EdgeSnapshot,
    ) -> Option<(Option<EdgeIndexKey>, Option<EdgeIndexKey>)> {

        // Locate the live observation and upsert `snap` using sorted order on base neurons.
        let is_base_neuron = self.function.is_none();
        let observation = self.find_observation_mut(id)?;
        let covered_by = observation.covered_by;
        let new_key = snap.index_key(covered_by);
        let new_base = snap.is_base_exact();
        let previous = if is_base_neuron {
            Self::upsert_sorted_edge(&mut observation.edges, snap)
        }
        else {
            Self::upsert_unsorted_edge(&mut observation.edges, snap)
        };
        let Some(previous) = previous else { return Some((None, new_key)); };

        // Skip index updates when neither key nor base-exactness changed.
        let old_key = previous.index_key(covered_by);
        if old_key == new_key && previous.is_base_exact() == new_base {
            return None;
        }
        Some((old_key, new_key))
    }

    /// Insert `snap` into a `edge_id`-sorted slice, returning the replaced snapshot if `edge_id` existed.
    fn upsert_sorted_edge(edges: &mut Vec<EdgeSnapshot>, snap: EdgeSnapshot) -> Option<EdgeSnapshot> {

        // Fast path: append monotonically growing edge IDs in O(1).
        if edges.last().map_or(true, |last| last.edge_id < snap.edge_id) {
            edges.push(snap);
            return None;
        }
        match edges.binary_search_by_key(&snap.edge_id, |edge| edge.edge_id) {
            Ok(pos) => Some(std::mem::replace(&mut edges[pos], snap)),
            Err(pos) => {
                edges.insert(pos, snap);
                None
            }
        }
    }

    /// Replace `snap.edge_id` in place or append to `edges`, preserving original interneuron edge order.
    fn upsert_unsorted_edge(edges: &mut Vec<EdgeSnapshot>, snap: EdgeSnapshot) -> Option<EdgeSnapshot> {

        // Preserve exact insertion order on interneurons so `Join` tie-breaking is untouched.
        let Some(pos) = edges.iter().position(|edge| edge.edge_id == snap.edge_id) else {
            edges.push(snap);
            return None;
        };
        Some(std::mem::replace(&mut edges[pos], snap))
    }

    /// Merge newly matched inner relation scores into `inner`, upgrading any earlier
    /// `0.0` miss placeholder for the same `relation_id` in place.
    fn merge_inner_scores(inner: &mut Vec<(RelationId, f32)>, new_inner: &[(RelationId, f32)]) {

        // Upgrade existing 0.0 miss placeholders (partial unfolding thread) or append new hits.
        for &(relation_id, score) in new_inner {
            if let Some(entry) = inner
                .iter_mut()
                .find(|(entry_relation_id, existing_score)| *entry_relation_id == relation_id && *existing_score == 0.0)
            {
                entry.1 = score;
            }
            else {
                inner.push((relation_id, score));
            }
        }
    }

    /// Remove a batch of `(key, edge_id)` entries for `observation_id` from `self.edge_index`,
    /// pruning any key whose `EdgeIndexData` becomes empty.
    fn remove_indexed_edges(&mut self, observation_id: ObservationId, removed_edges: Vec<(EdgeIndexKey, EdgeId)>) {
        // Drop each consumed outside edge from its partition and prune empty keys.
        for (key, edge_id) in removed_edges {
            self.remove_edge_from_index(&key, observation_id, edge_id);
        }
    }

    /// Keep `self.relation_index` synchronized after live inner relation scores are merged onto `observation_id`.
    fn sync_relation_index_updates(&mut self, observation_id: ObservationId, new_inner: &[(RelationId, f32)]) {

        // Add each newly arrived score into `observation_id`'s aggregated relation summary.
        for &(relation_id, score) in new_inner {
            self.relation_index
                .entry(relation_id)
                .or_default()
                .record_score(observation_id, score);
        }
    }

    /// Live causal update: append newly matched inner hits and absorbed edges when a Call extends,
    /// and drop consumed (matched or absorbed) edges from `obs.edges` / `edge_index` so they no
    /// longer linger as phantom outside neighbors.
    pub fn record_live_extension(
        &mut self,
        id: ObservationId,
        new_inner: &[(RelationId, f32)],
        new_absorbed: &[EdgeSnapshot],
        consumed_edge_ids: &[EdgeId],
    ) {

        // Update the observation in place and collect the `edge_index` keys of consumed edges.
        let Some(observation) = self.find_observation_mut(id) else {
            return;
        };
        let removed_edges = Self::drop_consumed_edges(observation, consumed_edge_ids);
        Self::merge_inner_scores(&mut observation.inner, new_inner);
        observation.absorbed.extend_from_slice(new_absorbed);

        // Propagate consumed outside edges and updated inner hits to the lookup indexes.
        self.mark_edge_list_seen(new_absorbed);
        self.remove_indexed_edges(id, removed_edges);
        self.sync_relation_index_updates(id, new_inner);
    }

    /// Apply a wave's ordered `RecognitionOp`s belonging to this neuron, returning `(ActivationId, ObservationId)`
    /// for every newly opened Call observation.
    pub fn apply_recognition_ops(&mut self, ops: Vec<RecognitionOp>) -> Vec<(ActivationId, ObservationId)> {

        // Execute each operation in exact election order so history eviction and live updates stay deterministic.
        let mut created = Vec::new();
        for op in ops {
            if let Some(pair) = self.apply_recognition_op(op) {
                created.push(pair);
            }
        }
        created
    }

    /// Apply one `RecognitionOp` belonging to this neuron, returning `Some((ActivationId, ObservationId))`
    /// when a new observation was opened.
    pub fn apply_recognition_op(&mut self, op: RecognitionOp) -> Option<(ActivationId, ObservationId)> {

        // Dispatch the operation variant directly onto this neuron's durable state.
        match op {
            RecognitionOp::OpenObservation {
                activation_id,
                phase_id,
                covered_by,
                edges,
                absorbed,
                matched_hits,
                extended_hits,
                is_call,
            } => {
                let observation_id = self.open_recognition_observation(
                    activation_id,
                    phase_id,
                    covered_by,
                    edges,
                    absorbed,
                    matched_hits,
                    extended_hits,
                    is_call,
                );
                Some((activation_id, observation_id))
            }
            RecognitionOp::ExtendCall { observation_id, inner, absorbed, consumed_edge_ids } => {
                self.record_live_extension(observation_id, &inner, &absorbed, &consumed_edge_ids);
                None
            }
            RecognitionOp::MarkCovered { observation_id, covering_interneuron_id } => {
                self.set_covered_by(observation_id, covering_interneuron_id);
                None
            }
            RecognitionOp::UpdatePeerEdge { observation_id, edge } => {
                self.merge_edge(observation_id, edge);
                None
            }
        }
    }

    /// Open a newly admitted base or Call observation, filling missed Call relations before merging
    /// any same-frame extension hits.
    fn open_recognition_observation(
        &mut self,
        activation_id: ActivationId,
        phase_id: PhaseId,
        covered_by: Option<NeuronId>,
        edges: Vec<EdgeSnapshot>,
        absorbed: Vec<EdgeSnapshot>,
        matched_hits: Vec<(RelationId, f32)>,
        extended_hits: Vec<(RelationId, f32)>,
        is_call: bool,
    ) -> ObservationId {

        // Base activations carry no inner relation scores or absorbed edges.
        if !is_call {
            return self.open_observation(activation_id, phase_id, covered_by, edges, Vec::new(), Vec::new());
        }

        // Complete initial Call hits with `0.0` misses, then apply any same-frame extension hits.
        let mut inner = self.complete_new_call_inner(matched_hits);
        if !extended_hits.is_empty() {
            Self::merge_inner_scores(&mut inner, &extended_hits);
        }
        self.open_observation(activation_id, phase_id, covered_by, edges, absorbed, inner)
    }

    /// Append `(relation_id, 0.0)` for every relation of `self.function` not hit by `matched_hits`.
    fn complete_new_call_inner(&self, mut inner: Vec<(RelationId, f32)>) -> Vec<(RelationId, f32)> {

        // Advancing cycles that completed at least one full lap have no missed relations to append.
        let Some(function) = self.function.as_ref() else {
            return inner;
        };
        if function.is_advancing_cycle() && inner.len() >= function.relations.len() {
            return inner;
        }

        // Append a `0.0` miss entry for every relation in `function` absent from `inner`.
        let hit_ids: FxHashSet<RelationId> = inner.iter().map(|&(relation_id, _)| relation_id).collect();
        for relation in &function.relations {
            if !hit_ids.contains(&relation.relation_id) {
                inner.push((relation.relation_id, 0.0));
            }
        }
        inner
    }

    /// Remove edges in `consumed_edge_ids` from `observation.edges` and return their `(key, edge_id)` pairs.
    fn drop_consumed_edges(
        observation: &mut Observation,
        consumed_edge_ids: &[EdgeId],
    ) -> Vec<(EdgeIndexKey, EdgeId)> {

        // Skip scanning `observation.edges` when no outside edge was consumed.
        let mut removed_edges = Vec::new();
        if consumed_edge_ids.is_empty() {
            return removed_edges;
        }

        // Drop each consumed edge and record its index key for removal from `edge_index`.
        let covered_by = observation.covered_by;
        observation.edges.retain(|edge| {
            if !consumed_edge_ids.contains(&edge.edge_id) {
                return true;
            }
            if let Some(key) = edge.index_key(covered_by) {
                removed_edges.push((key, edge.edge_id));
            }
            false
        });
        removed_edges
    }

    /// Collect `(old_key, new_key, edge_id, is_base)` re-indexing moves when `observation.covered_by`
    /// transitions from `old_covered` to `Some(parent_id)`.
    fn collect_covered_by_moves(
        observation: &Observation,
        old_covered: Option<NeuronId>,
        parent_id: NeuronId,
    ) -> Vec<(EdgeIndexKey, EdgeIndexKey, EdgeId, bool)> {
        let mut moves = Vec::with_capacity(observation.edges.len());

        // Pair each outside edge's previous `covered_by` key with its new `Some(parent_id)` key.
        for snap in &observation.edges {
            if let (Some(old_key), Some(new_key)) = (
                snap.index_key(old_covered),
                snap.index_key(Some(parent_id)),
            ) {
                moves.push((old_key, new_key, snap.edge_id, snap.is_base_exact()));
            }
        }

        moves
    }

    /// Apply a list of `(old_key, new_key, edge_id, is_base)` partition moves in `self.edge_index`.
    fn apply_covered_by_moves(
        &mut self,
        observation_id: ObservationId,
        moves: Vec<(EdgeIndexKey, EdgeIndexKey, EdgeId, bool)>,
    ) {
        // Move each edge out of its old partition (pruning empty keys) and into the new partition.
        for (old_key, new_key, edge_id, is_base) in moves {
            self.remove_edge_from_index(&old_key, observation_id, edge_id);

            self.edge_index
                .entry(new_key)
                .or_default()
                .insert(observation_id, edge_id, is_base);
        }
    }

    /// Mark an activation's `Observation.covered_by` once a parent Call covers it and move its
    /// indexed edges from the uncovered partition into `Some(parent)`.
    pub fn set_covered_by(&mut self, id: ObservationId, parent: NeuronId) {
        // Update `covered_by` on the observation and collect the required `edge_index` partition moves.
        let moves = {
            let Some(observation) = self.find_observation_mut(id) else {
                return;
            };

            let old_covered = observation.covered_by;

            if old_covered == Some(parent) {
                return;
            }

            observation.covered_by = Some(parent);
            Self::collect_covered_by_moves(observation, old_covered, parent)
        };

        // Mark the covering parent in `history_seen` and move indexed edges into its partition.
        self.mark_neuron_seen(parent);
        self.apply_covered_by_moves(id, moves);
    }

    // ── Relation support & worth queries ────────────────────────────────────

    /// Count historical support for oriented `relation` (`end_a.top.neuron == self.id`) across this
    /// neuron's `H` observations, including uncovered observations (`covered_by == None`) plus
    /// observations covered by `owner_id` (when `Some`).
    /// When `owner_id == Some(id)`, also applies the Self-Stripping Rule to `snap.end_b` if `id`
    /// already lifted the far endpoint.
    /// Each observation contributes `1.0 - best_error` for its best matching edge (`error < 0.5`).
    pub fn relation_support(&self, relation: &Relation, owner_id: Option<NeuronId>) -> f32 {
        self.sum_relation_support(relation, owner_id, None)
    }

    /// True iff this neuron's support for `relation` reaches at least `min_support`, stopping as
    /// soon as the accumulated support crosses `min_support - FLOAT_EPS`.
    pub fn has_relation_support(&self, relation: &Relation, owner_id: Option<NeuronId>, min_support: f32) -> bool {
        self.sum_relation_support(relation, owner_id, Some(min_support)) >= min_support - FLOAT_EPS
    }

    /// Evaluate a batch of consolidated `Leave` / `Cut-Split` support queries on this neuron,
    /// returning `(query_id, uncovered_support, has_support, side_support)` for each query.
    pub fn evaluate_update_support_queries(&self, queries: &[UpdateSupportQuery<'_>]) -> Vec<(usize, f32, bool, f32)> {

        // Answer each support query locally, reusing uncovered support to short-circuit owner support checks.
        queries.iter().map(|query| self.evaluate_single_update_support_query(query)).collect()
    }

    /// Answer one `UpdateSupportQuery` on this neuron without redundant history scans.
    fn evaluate_single_update_support_query(&self, query: &UpdateSupportQuery<'_>) -> (usize, f32, bool, f32) {

        // Measure uncovered support when requested (`Cut-Split`) and short-circuit `>= min_support` when already met.
        if query.measure_uncovered {
            let uncovered = self.relation_support(query.relation, None);
            let (has_support, side_support) = match query.owner_id {
                None => (true, uncovered),
                Some(_) if uncovered >= query.min_support - FLOAT_EPS => (true, uncovered),
                Some(owner_id) => {
                    let measured = self.sum_relation_support(query.relation, Some(owner_id), Some(query.min_support));
                    (measured >= query.min_support - FLOAT_EPS, measured)
                }
            };
            return (query.query_id, uncovered, has_support, side_support);
        }

        // `Leave`-only check: run early-exiting threshold check and keep the exact sum when it fails.
        let measured = self.sum_relation_support(query.relation, query.owner_id, Some(query.min_support));
        let has_support = measured >= query.min_support - FLOAT_EPS;
        (query.query_id, 0.0, has_support, measured)
    }

    /// Drop relation `drop_index` from `self.function` (emptying sole relations) and match `board`
    /// via `top_neuron_edges` in one column call, returning `(old_refs, surviving_def, function_matches)`.
    pub fn apply_leave_drop(
        &mut self,
        drop_index: usize,
        board: &Board,
    ) -> (Vec<NeuronId>, Option<Function>, FunctionMatches) {

        // Capture old referenced neurons and remove `drop_index` (or empty the function if sole relation).
        let Some(mut function) = self.function.take() else {
            return (Vec::new(), None, FunctionMatches { interneuron_id: self.id, function: None, matches: Vec::new() });
        };
        let old_refs: Vec<NeuronId> = function.referenced_neurons().into_iter().map(|(id, _)| id).collect();
        Self::remove_function_relation(&mut function, drop_index);
        if function.is_empty() {
            return (old_refs, None, FunctionMatches { interneuron_id: self.id, function: None, matches: Vec::new() });
        }

        // Install the shrunk definition and match indexed `board` edges while hot in cache.
        self.function = Some(function.clone());
        let (arc_function, matches) = self.refresh_edge_matches_from_board(board);
        let board_matches = FunctionMatches { interneuron_id: self.id, function: arc_function, matches };
        (old_refs, Some(function), board_matches)
    }

    /// Remove `drop_index` from `function` via cycle-opening or front/back popping.
    fn remove_function_relation(function: &mut Function, drop_index: usize) {

        // Cycles open into linear threads at `drop_index`; open threads pop the matching end.
        if function.is_cycle {
            function.open_loop_at(drop_index);
        }
        else if drop_index == 0 {
            function.pop_front_relation();
        }
        else {
            function.pop_back_relation();
        }
    }

    /// Evaluate a batch of `(query_id, relation, owner_id, stop_at)` historical support queries on `self`.
    pub fn measure_owner_supports(
        &self,
        queries: &[(usize, &Relation, Option<NeuronId>, Option<f32>)],
    ) -> Vec<(usize, f32)> {

        // Score each support query locally on `self.edge_index` with optional early-exit threshold.
        queries
            .iter()
            .map(|&(query_id, relation, owner_id, stop_at)| {
                (query_id, self.sum_relation_support(relation, owner_id, stop_at))
            })
            .collect()
    }

    /// Evaluate which `(check_id, relation)` pairs match any relation currently held in `self.function`.
    pub fn check_matching_relations(&self, queries: &[(usize, &Relation)]) -> Vec<usize> {

        // Return every `check_id` whose relation matches `self.function` in either orientation.
        if !self.alive || self.function.is_none() { return Vec::new(); }
        queries
            .iter()
            .filter(|&&(_, relation)| self.holds_matching_relation(relation))
            .map(|&(check_id, _)| check_id)
            .collect()
    }

    /// Collect all `LeaveCandidate`s for this interneuron's owned `Function` locally inside its
    /// column, computing `inside + beside` worth for multi-relation functions in parallel.
    pub fn collect_leave_candidates(&self) -> Vec<LeaveCandidate> {

        // Skip base neurons or interneurons whose function is already empty.
        let Some(definition) = self.function.as_ref() else { return Vec::new(); };
        if definition.is_empty() { return Vec::new(); }

        // Sole relation (`k == 1`) needs only a `>= 3.0` historical support check.
        let k = definition.relations.len();
        if k == 1 {
            return vec![LeaveCandidate {
                interneuron_id: self.id,
                relation_no: 0,
                relation: definition.relations[0].clone(),
                worth: 0.0,
                fails_worth: false,
                min_support: 3.0,
            }];
        }

        // Multi-relation (`k >= 2`): evaluate local `inside + beside` worth for every eligible relation.
        let step_count = if definition.is_cycle { k } else { 2 };
        let mut checks = Vec::with_capacity(step_count);
        for step in 0..step_count {
            let relation_no = Self::leave_relation_index(definition.is_cycle, step, k);
            let (worth, fails_worth) = self.evaluate_leave_worth(definition, relation_no);
            checks.push(LeaveCandidate {
                interneuron_id: self.id,
                relation_no,
                relation: definition.relations[relation_no].clone(),
                worth,
                fails_worth,
                min_support: 2.0,
            });
        }
        checks
    }

    /// Map loop iteration `step` to the checked relation index (all `k` on cycles, front/back on threads).
    #[inline]
    pub fn leave_relation_index(is_cycle: bool, step: usize, k: usize) -> usize {
        if is_cycle { return step; }
        if step == 0 { 0 } else { k - 1 }
    }

    /// Compute local `(worth, fails_worth)` for `definition.relations[relation_no]` over this neuron's history.
    pub fn evaluate_leave_worth(&self, definition: &Function, relation_no: usize) -> (f32, bool) {

        // Gather the relation, its phases, and adjacent relation IDs without heap allocations.
        let k = definition.relations.len();
        let relation = &definition.relations[relation_no];
        let (phase_a, phase_b) = definition.relation_phases(relation_no);
        let (neighbor_buffer, neighbor_len) = Self::adjacent_relation_ids(definition, relation_no, k);

        // Compute `inside + beside` worth over recorded Calls (interneurons with zero Calls never fail worth).
        let (with, without) = if self.history.is_empty() {
            (0.0, 0.0)
        }
        else {
            self.count_inside_beside(relation, phase_a, phase_b, &neighbor_buffer[..neighbor_len])
        };
        let worth = with - without - 1.0;
        let fails_worth = !self.history.is_empty() && (with + without > 0.0) && worth <= FLOAT_EPS;
        (worth, fails_worth)
    }

    /// Collect the 1 or 2 relation IDs adjacent to `relation_no` in `definition` without heap allocation.
    fn adjacent_relation_ids(definition: &Function, relation_no: usize, k: usize) -> ([RelationId; 2], usize) {

        // Cycles have two adjacent relations; open-thread ends each have one interior neighbor.
        if definition.is_cycle {
            let prev_id = definition.relations[(relation_no + k - 1) % k].relation_id;
            let next_id = definition.relations[(relation_no + 1) % k].relation_id;
            return ([prev_id, next_id], 2);
        }
        let neighbor_index = if relation_no == 0 { 1 } else { k - 2 };
        ([definition.relations[neighbor_index].relation_id, 0], 1)
    }

    /// Collect local `Cut-Split` data for this interneuron when it is an open thread of length `>= 3`,
    /// precomputing `misses_paid` for every interior relation inside its owning column.
    pub fn collect_split_candidate(&self) -> Option<SplitCandidate> {

        // Require an open thread holding at least 3 relations so an interior relation exists.
        let definition = self.function.as_ref()?;
        let k = definition.relations.len();
        if definition.is_cycle || k < 3 { return None; }

        // Precompute interior miss costs locally on `self.history` and clone the thread's relations and phases.
        let relations: Vec<Relation> = definition.relations.iter().cloned().collect();
        let phases: Vec<PhaseId> = definition.phases.iter().copied().collect();
        let interior_misses: Vec<f32> = relations[1..(k - 1)]
            .iter()
            .map(|relation| self.count_cut_misses_paid(relation.relation_id))
            .collect();
        Some(SplitCandidate { interneuron_id: self.id, relations, phases, interior_misses })
    }

    /// Count total misses paid across `self.history` on rows where `mid_relation_id` missed (`score == 0.0`).
    fn count_cut_misses_paid(&self, mid_relation_id: RelationId) -> f32 {

        // Sum all zero-score inner entries on every history row where `mid_relation_id` missed.
        let mut misses_paid = 0.0f32;
        for observation in &self.history {
            let mid_missed = observation
                .inner
                .iter()
                .any(|&(relation_id, score)| relation_id == mid_relation_id && score == 0.0);
            if mid_missed {
                misses_paid += Self::count_zero_inner_scores(&observation.inner);
            }
        }
        misses_paid
    }

    /// Count how many `(relation_id, score)` entries in `inner` have `score == 0.0`.
    #[inline]
    fn count_zero_inner_scores(inner: &[(RelationId, f32)]) -> f32 {
        inner.iter().filter(|&&(_, score)| score == 0.0).count() as f32
    }

    /// Return `Some(parent_id)` when this neuron is an open-thread interneuron whose entire `H`
    /// history is 100% covered by its sole top-level (`depth == 0`) parent.
    pub fn sole_inline_merge_parent(&self) -> Option<NeuronId> {

        // Require an open-thread interneuron with non-empty history.
        let child_def = self.function.as_ref()?;
        if child_def.is_cycle || child_def.is_empty() || self.history.is_empty() { return None; }

        // Confirm every historical Call is covered by `first_parent` and no other `depth == 0` parent exists.
        let first_parent = self.history.front()?.covered_by?;
        if !self.history.iter().all(|row| row.covered_by == Some(first_parent)) { return None; }
        let top_parents: Vec<NeuronId> = self
            .used_by
            .iter()
            .filter(|&&(_, depth)| depth == 0)
            .map(|&(parent_id, _)| parent_id)
            .collect();
        if top_parents.len() != 1 || top_parents[0] != first_parent { return None; }
        Some(first_parent)
    }

    /// Intersect this neuron's `create_candidate_keys` (`upper_bound >= 3`) against `board` using the
    /// smaller side (`min(|create_candidate_keys|, |board.top_neuron_edge_ids(self.id)|)`), returning
    /// active `EdgeId`s on `board` that can mathematically qualify for `Create` from `self`.
    pub fn collect_board_create_edge_ids(&self, board: &Board) -> Vec<EdgeId> {

        // Skip immediately when either this neuron has no `>= 3` uncovered keys or no active board edges.
        if self.create_candidate_keys.is_empty() { return Vec::new(); }
        let board_edges = board.top_neuron_edge_ids(self.id);
        if board_edges.is_empty() { return Vec::new(); }
        if self.create_candidate_keys.len() <= board_edges.len() {
            return self.collect_create_edges_from_keys(board);
        }
        self.collect_create_edges_from_board_bucket(board, board_edges)
    }

    /// Probe `board.oriented_key_edges` for each key in `self.create_candidate_keys`.
    fn collect_create_edges_from_keys(&self, board: &Board) -> Vec<EdgeId> {

        // Emit all active board `EdgeId`s matching each `>= 3` uncovered key on `self`.
        let mut edge_ids = Vec::new();
        for (phase_a, top_b, offset) in &self.create_candidate_keys {
            let bucket = board.oriented_key_edge_ids(self.id, *phase_a, *top_b, offset);
            if !bucket.is_empty() {
                edge_ids.extend_from_slice(bucket);
            }
        }
        edge_ids
    }

    /// Filter `board_edges` touching `self.id` against `self.create_candidate_keys` in both orientations.
    fn collect_create_edges_from_board_bucket(&self, board: &Board, board_edges: &[EdgeId]) -> Vec<EdgeId> {

        // Keep any active edge whose near orientation from `self.id` is present in `self.create_candidate_keys`.
        let mut edge_ids = Vec::new();
        for &edge_id in board_edges {
            let Some(edge) = board.edge(edge_id) else { continue; };
            let top_a = edge.top_a();
            let top_b = edge.top_b();
            let matches_a = top_a.neuron_id == self.id
                && self.create_candidate_keys.contains(&(top_a.phase_id, top_b.neuron_id, edge.offset.clone()));
            let matches_b = !matches_a
                && top_b.neuron_id == self.id
                && self.create_candidate_keys.contains(&(top_b.phase_id, top_a.neuron_id, edge.offset.negated()));
            if matches_a || matches_b {
                edge_ids.push(edge_id);
            }
        }
        edge_ids
    }

    /// Evaluate a batch of `(query_id, relation, check_stripped_self)` `Create` queries on this neuron,
    /// returning `(query_id, support, function_index_hits, is_stripped_self_dup)` for each passing query.
    pub fn measure_create_queries(
        &self,
        queries: &[(usize, &Relation, bool)],
        min_support: f32,
    ) -> Vec<(usize, f32, Vec<NeuronId>, bool)> {

        // Score each query with O(1) upper-bound pruning and piggyback uniqueness index hits on survivors.
        let mut passing = Vec::new();
        for &(query_id, relation, check_stripped_self) in queries {
            let Some(support) = self.uncovered_relation_support_at_least(relation, min_support) else { continue; };
            let index_hits = self.lookup_function_index(relation.top_b().neuron_id, &relation.offset);
            let stripped_dup = check_stripped_self && self.holds_stripped_self_relation(relation);
            passing.push((query_id, support, index_hits, stripped_dup));
        }
        passing
    }

    /// Whether `self` is an advancing cycle that already holds `relation` stripped of its outer self Calls.
    fn holds_stripped_self_relation(&self, relation: &Relation) -> bool {

        // Require an advancing cycle on `self` and lifted stacks on both ends of `relation`.
        if relation.end_a.len() < 2 || relation.end_b.len() < 2 { return false; }
        let Some(function) = self.function.as_ref() else { return false; };
        if !function.is_advancing_cycle() { return false; }

        // Strip the outer cycle Call frame from both ends and test exact matching against `self.function`.
        let mut stripped = relation.clone();
        stripped.end_a.pop();
        stripped.end_b.pop();
        self.holds_matching_relation(&stripped)
    }

    /// Evaluate a batch of `(query_id, relation)` uncovered historical-support queries on this
    /// neuron, returning `(query_id, support)` for each query reaching at least `min_support`.
    pub fn measure_uncovered_relations(
        &self,
        queries: &[(usize, &Relation)],
        min_support: f32,
    ) -> Vec<(usize, f32)> {

        // Score each query with O(1) upper-bound pruning and return only those reaching `min_support`.
        let mut passing = Vec::new();
        for &(query_id, relation) in queries {
            if let Some(support) = self.uncovered_relation_support_at_least(relation, min_support) {
                passing.push((query_id, support));
            }
        }
        passing
    }

    /// O(1) upper bound on uncovered (`covered_by == None`) support for an edge keyed by
    /// `(phase_a, top_b_neuron_id, offset)` in `self.edge_index`.
    pub fn uncovered_support_upper_bound(
        &self,
        phase_a: PhaseId,
        top_b_neuron_id: NeuronId,
        offset: &Offset,
    ) -> usize {

        // Look up the uncovered partition without touching `self.history`.
        self.edge_index
            .get(&(None, phase_a, top_b_neuron_id, offset.clone()))
            .map_or(0, Self::edge_index_upper_bound)
    }

    /// Uncovered (`covered_by == None`) historical support for `relation` if it reaches at least
    /// `min_support`, bailing out in O(1) or mid-bucket whenever remaining observations cannot qualify.
    pub fn uncovered_relation_support_at_least(&self, relation: &Relation, min_support: f32) -> Option<f32> {

        // Look up the uncovered partition and reject immediately when distinct observations < `min_support`.
        let phase_a = relation.top_a().phase_id;
        let top_b_neuron_id = relation.top_b().neuron_id;
        let index_data = self
            .edge_index
            .get(&(None, phase_a, top_b_neuron_id, relation.offset.clone()))?;
        let upper_bound = index_data.distinct_observations() as f32;
        if upper_bound < min_support - FLOAT_EPS {
            return None;
        }

        // O(1) exact path when both ends are bare base activations and every entry in the partition is base-exact.
        if relation.is_base_exact() && !index_data.has_non_base_entries() {
            return Some(index_data.exact_base_observation_count() as f32);
        }

        // Score the uncovered partition with remaining-observation early bail-out.
        self.sum_uncovered_index_data_at_least(index_data, relation, min_support)
    }

    /// Sum per-observation best match gains across one uncovered `EdgeIndexData`,
    /// returning `None` as soon as the remaining entries cannot possibly reach `min_support`.
    fn sum_uncovered_index_data_at_least(
        &self,
        index_data: &EdgeIndexData,
        relation: &Relation,
        min_support: f32,
    ) -> Option<f32> {

        // Initialize running totals over the observation-ordered entry list.
        let total_entries = index_data.len();
        let mut total = 0.0f32;
        let mut current_observation_id: Option<ObservationId> = None;
        let mut current_best = 0.0f32;

        // Flush `current_best` on each observation boundary and bail out once remaining entries cannot reach `min_support`.
        for (entry_index, (observation_id, edge_id, _)) in index_data.iter().enumerate() {
            if current_observation_id != Some(observation_id) {
                total += current_best;
                current_observation_id = Some(observation_id);
                current_best = 0.0;
            }
            let remaining_upper_bound = (total_entries - entry_index) as f32;
            if total + current_best + remaining_upper_bound < min_support - FLOAT_EPS {
                return None;
            }
            if current_best >= 1.0 - FLOAT_EPS {
                continue;
            }
            let gain = self.score_observation_edge(observation_id, edge_id, relation, None);
            if gain > current_best {
                current_best = gain;
            }
        }

        // Flush the final observation and return `Some(total)` only if `min_support` was reached.
        total += current_best;
        (total >= min_support - FLOAT_EPS).then_some(total)
    }

    /// Evaluate a single indexed edge snapshot against `relation` (including self-stripping when `owner_id` is set).
    #[inline]
    fn score_indexed_edge(relation: &Relation, owner_id: Option<NeuronId>, snap: &EdgeSnapshot) -> f32 {

        // First score the edge directly without stripping `end_b`.
        let best = relation
            .match_oriented(&snap.end_a, &snap.end_b, &snap.offset)
            .map_or(0.0, |err| 1.0 - err);

        // When checking support for `owner_id`, also try stripping `owner_id` off the top of `end_b`.
        let Some(owner_neuron_id) = owner_id else {
            return best;
        };
        if snap.end_b.len() < 2 || snap.end_b.top().map_or(true, |tb| tb.neuron_id != owner_neuron_id) {
            return best;
        }
        let stripped_b = snap.end_b.lower_slice();
        let stripped_gain = relation
            .match_oriented(&snap.end_a, stripped_b, &snap.offset)
            .map_or(0.0, |err| 1.0 - err);
        best.max(stripped_gain)
    }

    /// Look up `(observation_id, edge_id)` in `self.history` and score it against `relation`,
    /// returning `0.0` if the observation or edge is no longer present.
    fn score_observation_edge(
        &self,
        observation_id: ObservationId,
        edge_id: EdgeId,
        relation: &Relation,
        owner_id: Option<NeuronId>,
    ) -> f32 {

        // Resolve the observation and outside edge snapshot, then score it.
        let Some(observation) = self.find_observation(observation_id) else { return 0.0; };
        let Some(pos) = Self::find_observation_edge_pos(&observation.edges, edge_id, self.function.is_none()) else {
            return 0.0;
        };
        Self::score_indexed_edge(relation, owner_id, &observation.edges[pos])
    }

    /// Sum per-observation best match gains across a single `EdgeIndexData` (zero allocations).
    fn sum_edge_index_data(
        &self,
        index_data: &EdgeIndexData,
        relation: &Relation,
        owner_id: Option<NeuronId>,
        mut total: f32,
        stop_at: Option<f32>,
    ) -> f32 {
        let mut current_observation_id: Option<ObservationId> = None;
        let mut current_best = 0.0f32;

        // Entries are ordered by `ObservationId`, so flush `current_best` whenever the observation changes.
        for (observation_id, edge_id, _) in index_data.iter() {
            if current_observation_id != Some(observation_id) {
                if current_observation_id.is_some() {
                    total += current_best;

                    if stop_at.is_some_and(|limit| total >= limit - FLOAT_EPS) {
                        return total;
                    }
                }

                current_observation_id = Some(observation_id);
                current_best = 0.0;
            }

            // Skip extra edges on the same observation once it already achieved a full 1.0 score.
            if current_best >= 1.0 - FLOAT_EPS {
                continue;
            }

            let gain = self.score_observation_edge(observation_id, edge_id, relation, owner_id);

            if gain > current_best {
                current_best = gain;
            }
        }

        // Add the final observation's best score after the loop ends.
        if current_observation_id.is_some() {
            total += current_best;
        }

        total
    }

    /// Accumulate per-observation best match gains from `index_data` into `best_by_observation`
    /// and `total`, returning `true` once `stop_at` is reached.
    fn accumulate_edge_support(
        &self,
        index_data: &EdgeIndexData,
        relation: &Relation,
        owner_id: Option<NeuronId>,
        best_by_observation: &mut FxHashMap<ObservationId, f32>,
        total: &mut f32,
        stop_at: Option<f32>,
    ) -> bool {
        // Keep only the highest gain per observation across direct and self-stripped index entries.
        for (observation_id, edge_id, _) in index_data.iter() {
            let prev = best_by_observation.get(&observation_id).copied().unwrap_or(0.0);

            if prev >= 1.0 - FLOAT_EPS {
                continue;
            }

            let gain = self.score_observation_edge(observation_id, edge_id, relation, owner_id);

            if gain <= prev {
                continue;
            }

            *total += gain - prev;
            best_by_observation.insert(observation_id, gain);

            if stop_at.is_some_and(|limit| *total >= limit - FLOAT_EPS) {
                return true;
            }
        }

        false
    }

    /// Sum per-observation best match gains for one `covered_by` partition, merging the direct
    /// `top_b_neuron_id` entry and optional self-stripped `owner_id` entry without double-counting.
    fn sum_partition(
        &self,
        covered_by: Option<NeuronId>,
        phase_a: PhaseId,
        top_b_neuron_id: NeuronId,
        relation: &Relation,
        owner_id: Option<NeuronId>,
        mut total: f32,
        stop_at: Option<f32>,
    ) -> f32 {
        // Look up the direct neighbor key and, if `owner_id` differs, the self-stripped neighbor key.
        let direct = self
            .edge_index
            .get(&(covered_by, phase_a, top_b_neuron_id, relation.offset.clone()));
        let lifted = owner_id
            .filter(|&owner_neuron_id| owner_neuron_id != top_b_neuron_id)
            .and_then(|owner_neuron_id| {
                self.edge_index
                    .get(&(covered_by, phase_a, owner_neuron_id, relation.offset.clone()))
            });

        match (direct, lifted) {
            (None, None) => total,
            (Some(index_data), None) => {
                // O(1) exact path when both `relation` and every edge in this direct partition are bare base-to-base.
                if relation.is_base_exact() && !index_data.has_non_base_entries() {
                    return total + index_data.exact_base_observation_count() as f32;
                }

                self.sum_edge_index_data(index_data, relation, owner_id, total, stop_at)
            }
            (None, Some(index_data)) => {
                self.sum_edge_index_data(index_data, relation, owner_id, total, stop_at)
            }
            (Some(direct_data), Some(lifted_data)) => {
                // Both direct and self-stripped entries exist for this `covered_by`: keep max per observation.
                let mut best_by_observation: FxHashMap<ObservationId, f32> = FxHashMap::default();

                if self.accumulate_edge_support(
                    direct_data,
                    relation,
                    owner_id,
                    &mut best_by_observation,
                    &mut total,
                    stop_at,
                ) {
                    return total;
                }

                self.accumulate_edge_support(
                    lifted_data,
                    relation,
                    owner_id,
                    &mut best_by_observation,
                    &mut total,
                    stop_at,
                );
                total
            }
        }
    }

    /// Accumulate relation support across `covered_by == None` (and `Some(owner_id)` if given),
    /// stopping early once `stop_at` is reached.
    fn sum_relation_support(
        &self,
        relation: &Relation,
        owner_id: Option<NeuronId>,
        stop_at: Option<f32>,
    ) -> f32 {
        let phase_a = relation.top_a().phase_id;
        let top_b_neuron_id = relation.top_b().neuron_id;

        // Always include uncovered (`covered_by == None`) observations.
        let mut total = self.sum_partition(None, phase_a, top_b_neuron_id, relation, owner_id, 0.0, stop_at);

        if let Some(limit) = stop_at {
            if total >= limit - FLOAT_EPS {
                return total;
            }
        }

        // When checking support for a specific function, also include observations covered by it.
        if let Some(owner_neuron_id) = owner_id {
            total = self.sum_partition(
                Some(owner_neuron_id),
                phase_a,
                top_b_neuron_id,
                relation,
                owner_id,
                total,
                stop_at,
            );
        }

        total
    }

    // ── Outside-edge Join scoring via edge_index ────────────────────────────

    /// Score a single outside `EdgeSnapshot` against a `Join` candidate relation, applying the
    /// Self-Stripping Rule to `end_a` (and to `end_b` when closing an advancing cycle against `self.id`).
    #[inline]
    fn score_outside_join_snapshot(
        &self,
        snap: &EdgeSnapshot,
        relation: &Relation,
        attach_phase: PhaseId,
        other_phase: PhaseId,
        at_back: bool,
        closes_cycle: bool,
    ) -> Option<f32> {

        // Require `end_a` to be a lifted Call of `self.id` at `attach_phase`.
        let top_a = snap.end_a.last()?;
        if top_a.neuron_id != self.id || top_a.phase_id != attach_phase || snap.end_a.len() < 2 {
            return None;
        }

        // Strip `self.id` off `end_a` and check whether `end_b` is an adjacent Call of `self.id`.
        let stripped_a = &snap.end_a[..snap.end_a.len() - 1];
        let top_b = snap.end_b.last();
        let far_is_self = top_b.map_or(false, |frame| frame.neuron_id == self.id && snap.end_b.len() >= 2);
        if far_is_self && (!closes_cycle || top_b.unwrap().phase_id != other_phase) {
            return None;
        }

        // Strip `self.id` off `end_b` as well when matching a cycle-closing self-neighbor edge.
        let stripped_b = if far_is_self {
            &snap.end_b[..snap.end_b.len() - 1]
        } else {
            &snap.end_b[..]
        };

        // Match the stripped stacks in `relation`'s orientation and convert error to score.
        let error = if at_back {
            relation.match_oriented(stripped_a, stripped_b, &snap.offset)?
        }
        else {
            relation.match_oriented(stripped_b, stripped_a, &snap.offset.negated())?
        };
        Some(1.0 - error)
    }

    /// Score one indexed `(observation_id, edge_id)` outside edge for a `Join` candidate.
    fn score_outside_join_edge(
        &self,
        observation_id: ObservationId,
        edge_id: EdgeId,
        relation: &Relation,
        attach_phase: PhaseId,
        other_phase: PhaseId,
        at_back: bool,
        closes_cycle: bool,
    ) -> Option<f32> {
        let observation = self.find_observation(observation_id)?;
        let pos = Self::find_observation_edge_pos(&observation.edges, edge_id, self.function.is_none())?;
        self.score_outside_join_snapshot(&observation.edges[pos], relation, attach_phase, other_phase, at_back, closes_cycle)
    }

    /// Commit a finished observation's best outside `Join` hit into `seen_edge_ids`, `with_sum`,
    /// and `hit_count`.
    #[inline]
    fn commit_best_join_hit(
        current_best: &mut Option<(f32, EdgeId)>,
        seen_edge_ids: &mut FxHashSet<EdgeId>,
        with_sum: &mut f32,
        hit_count: &mut usize,
    ) {

        // Record the winning edge so later observations cannot reuse the same physical edge.
        let Some((best_gain, best_edge_id)) = current_best.take() else {
            return;
        };
        seen_edge_ids.insert(best_edge_id);
        *with_sum += best_gain;
        *hit_count += 1;
    }

    /// Score a non-absorbed `Join` candidate across a single `EdgeIndexData` partition in
    /// chronological `ObservationId` order, returning `(with_sum, hit_observation_count)`.
    fn score_single_join_index_data(
        &self,
        index_data: &EdgeIndexData,
        relation: &Relation,
        attach_phase: PhaseId,
        other_phase: PhaseId,
        at_back: bool,
        closes_cycle: bool,
        eligible_uncovered: &FxHashSet<ObservationId>,
    ) -> (f32, usize) {

        // Track running hit totals, claimed edge IDs, and the best match for the current observation.
        let mut with_sum = 0.0f32;
        let mut hit_count = 0usize;
        let mut seen_edge_ids: FxHashSet<EdgeId> = FxHashSet::default();
        let mut current_observation_id: Option<ObservationId> = None;
        let mut current_best: Option<(f32, EdgeId)> = None;

        // Walk entries in non-decreasing `ObservationId` order to preserve exact `seen_edge_ids` order.
        for (observation_id, edge_id, _) in index_data.iter() {
            if current_observation_id != Some(observation_id) {
                Self::commit_best_join_hit(&mut current_best, &mut seen_edge_ids, &mut with_sum, &mut hit_count);
                current_observation_id = Some(observation_id);
            }

            if !eligible_uncovered.contains(&observation_id) || seen_edge_ids.contains(&edge_id) {
                continue;
            }

            let Some(gain) = self.score_outside_join_edge(
                observation_id,
                edge_id,
                relation,
                attach_phase,
                other_phase,
                at_back,
                closes_cycle,
            ) else {
                continue;
            };

            if current_best.map_or(true, |(best_gain, _)| gain > best_gain) {
                current_best = Some((gain, edge_id));
            }
        }

        // Flush the final observation's best hit and return the accumulated totals.
        Self::commit_best_join_hit(&mut current_best, &mut seen_edge_ids, &mut with_sum, &mut hit_count);
        (with_sum, hit_count)
    }

    /// Append every eligible uncovered `ObservationId` appearing in `index_data` to `out`.
    fn collect_eligible_join_observations(
        index_data: &EdgeIndexData,
        eligible_uncovered: &FxHashSet<ObservationId>,
        out: &mut Vec<ObservationId>,
    ) {
        for (observation_id, _, _) in index_data.iter() {
            if eligible_uncovered.contains(&observation_id) {
                out.push(observation_id);
            }
        }
    }

    /// Find the best matching outside edge in `observation.edges` for a `Join` candidate,
    /// preserving `observation.edges` tie-breaking when both direct and self-stripped edges coexist.
    fn best_outside_join_hit_in_observation(
        &self,
        observation: &Observation,
        relation: &Relation,
        attach_phase: PhaseId,
        other_phase: PhaseId,
        at_back: bool,
        closes_cycle: bool,
        seen_edge_ids: &FxHashSet<EdgeId>,
    ) -> Option<(f32, EdgeId)> {

        // Evaluate each unclaimed outside edge in its original order to match exact tie-breaking.
        let mut best_hit: Option<(f32, EdgeId)> = None;
        for snap in &observation.edges {
            if seen_edge_ids.contains(&snap.edge_id) {
                continue;
            }

            let Some(gain) =
                self.score_outside_join_snapshot(snap, relation, attach_phase, other_phase, at_back, closes_cycle)
            else {
                continue;
            };

            if best_hit.map_or(true, |(best_gain, _)| gain > best_gain) {
                best_hit = Some((gain, snap.edge_id));
            }
        }
        best_hit
    }

    /// Score a cycle-closing `Join` candidate across the sorted union of eligible observations from
    /// both its direct and self-stripped `EdgeIndexData` partitions.
    fn score_merged_join_observations(
        &self,
        observation_ids: &[ObservationId],
        relation: &Relation,
        attach_phase: PhaseId,
        other_phase: PhaseId,
        at_back: bool,
        closes_cycle: bool,
    ) -> (f32, usize) {

        // Track accumulated hit score, hit count, and claimed edge IDs in chronological order.
        let mut with_sum = 0.0f32;
        let mut hit_count = 0usize;
        let mut seen_edge_ids: FxHashSet<EdgeId> = FxHashSet::default();

        // Visit candidate observations in chronological order so `seen_edge_ids` claims match history order.
        for &observation_id in observation_ids {
            let Some(observation) = self.find_observation(observation_id) else {
                continue;
            };

            let Some((gain, edge_id)) = self.best_outside_join_hit_in_observation(
                observation,
                relation,
                attach_phase,
                other_phase,
                at_back,
                closes_cycle,
                &seen_edge_ids,
            ) else {
                continue;
            };

            seen_edge_ids.insert(edge_id);
            with_sum += gain;
            hit_count += 1;
        }
        (with_sum, hit_count)
    }

    /// Score a non-absorbed `Join` candidate directly through `self.edge_index` (`gain = with - without - 1.0`),
    /// returning `None` if the gain does not exceed `FLOAT_EPS`.
    ///
    /// Applies an O(1) upper-bound check against indexed entry counts before opening any observations.
    pub fn score_outside_join(
        &self,
        relation: &Relation,
        attach_phase: PhaseId,
        other_phase: PhaseId,
        at_back: bool,
        closes_cycle: bool,
        eligible_total: usize,
        eligible_uncovered: &FxHashSet<ObservationId>,
    ) -> Option<f32> {

        // Compute the expected `(None, attach_phase, neighbor_id, expected_offset)` lookup keys.
        let expected_offset = if at_back {
            relation.offset.clone()
        } else {
            relation.offset.negated()
        };
        let direct_neighbor_id = if at_back {
            relation.top_b().neuron_id
        } else {
            relation.top_a().neuron_id
        };

        // Fetch the direct neighbor partition and, when closing a cycle, the self-neighbor partition.
        let direct_data = self
            .edge_index
            .get(&(None, attach_phase, direct_neighbor_id, expected_offset.clone()));
        let self_data = if closes_cycle && self.id != direct_neighbor_id {
            self.edge_index
                .get(&(None, attach_phase, self.id, expected_offset))
        } else {
            None
        };

        // O(1) upper-bound prune: even if every distinct observation were a 1.0 hit on a distinct eligible
        // observation, `with - without - 1 <= 2 * max_hits - eligible_total - 1`.
        let total_obs = direct_data.map_or(0, |d| d.distinct_observations() as usize)
            + self_data.map_or(0, |d| d.distinct_observations() as usize);
        let max_hits = total_obs.min(eligible_uncovered.len());
        if 2.0 * (max_hits as f32) - (eligible_total as f32) - 1.0 <= FLOAT_EPS {
            return None;
        }

        // Evaluate only the matching partition(s) without scanning unrelated observations or edges.
        let (with_sum, hit_count) = match (direct_data, self_data) {
            (None, None) => return None,
            (Some(index_data), None) | (None, Some(index_data)) => self.score_single_join_index_data(
                index_data,
                relation,
                attach_phase,
                other_phase,
                at_back,
                closes_cycle,
                eligible_uncovered,
            ),
            (Some(direct), Some(lifted)) => {
                let mut observation_ids = Vec::with_capacity(direct.len() + lifted.len());
                Self::collect_eligible_join_observations(direct, eligible_uncovered, &mut observation_ids);
                Self::collect_eligible_join_observations(lifted, eligible_uncovered, &mut observation_ids);
                observation_ids.sort_unstable();
                observation_ids.dedup();
                self.score_merged_join_observations(
                    &observation_ids,
                    relation,
                    attach_phase,
                    other_phase,
                    at_back,
                    closes_cycle,
                )
            }
        };

        // Compute net Join gain (`with - without - 1`) and reject non-positive candidates.
        let without_count = eligible_total.saturating_sub(hit_count) as f32;
        let gain = with_sum - without_count - 1.0;
        if gain <= FLOAT_EPS {
            return None;
        }
        Some(gain)
    }

    /// Sum all recorded `inner` scores for `target_relation_id`, returning `None` if it was absent.
    fn sum_inner_relation_score(inner: &[(RelationId, f32)], target_relation_id: RelationId) -> Option<f32> {

        // Accumulate every entry matching `target_relation_id` (multi-lap Calls can hold several hits).
        let mut found = false;
        let mut score_sum = 0.0f32;
        for &(relation_id, score) in inner {
            if relation_id == target_relation_id {
                found = true;
                score_sum += score;
            }
        }
        found.then_some(score_sum)
    }

    /// Unified **`inside + beside`** `(with, without)` count over this interneuron's last `H` calls.
    ///
    /// Uses `self.relation_index` in O(1) whenever every observation in `self.history` has an entry
    /// for `relation.relation_id` (steady state after pre-join Calls flush out of `H`).
    /// While pre-join Calls are still in `self.history`, falls back to scanning `self.history` so
    /// pre-join Calls are evaluated via `beside` (`row.edges` / `row.absorbed`) with Self-Stripping.
    pub fn count_inside_beside(
        &self,
        relation: &Relation,
        phase_a: PhaseId,
        phase_b: PhaseId,
        neighbor_relation_ids: &[RelationId],
    ) -> (f32, f32) {

        // O(1) fast path: return summary counters directly when no pre-join Calls remain in `self.history`.
        if self.history.is_empty() {
            return (0.0, 0.0);
        }
        if let Some(index_data) = self
            .relation_index
            .get(&relation.relation_id)
            .filter(|data| data.observation_count() == self.history.len())
        {
            return (index_data.with_sum(), index_data.without_count() as f32);
        }

        // Pre-join transition fallback: scan `self.history` to score both inside and beside Calls.
        let negated_offset = relation.offset.negated();
        let mut with = 0.0f32;
        let mut without = 0.0f32;
        for row in &self.history {
            if let Some(inner_sum) = Self::sum_inner_relation_score(&row.inner, relation.relation_id) {
                let has_hit = inner_sum > 0.0;
                with += if has_hit { inner_sum } else { 0.0 };
                without += if has_hit { 0.0 } else { 1.0 };
                continue;
            }
            let predates_neighbor = !neighbor_relation_ids.is_empty()
                && !row
                    .inner
                    .iter()
                    .any(|&(relation_id, _)| neighbor_relation_ids.contains(&relation_id));
            if predates_neighbor {
                continue;
            }
            let best_beside = self.best_beside_match_in_row_with_negated(row, relation, &negated_offset, phase_a, phase_b);
            let matched = best_beside > 0.0;
            with += if matched { best_beside } else { 0.0 };
            without += if matched { 0.0 } else { 1.0 };
        }
        (with, without)
    }

    /// Score a single outside `EdgeSnapshot` standing beside a pre-join Call using Self-Stripping.
    #[inline]
    fn score_beside_outside_edge(
        &self,
        snap: &EdgeSnapshot,
        relation: &Relation,
        negated_offset: &Offset,
        phase_a: PhaseId,
        phase_b: PhaseId,
    ) -> f32 {

        // Require `end_a` to be a lifted Call of `self.id` matching either `(phase_a, +offset)` or `(phase_b, -offset)`.
        let Some(top_a) = snap.end_a.last() else {
            return 0.0;
        };
        if top_a.neuron_id != self.id || snap.end_a.len() < 2 {
            return 0.0;
        }
        let try_forward = top_a.phase_id == phase_a && snap.offset == relation.offset;
        let try_reverse = top_a.phase_id == phase_b && snap.offset == *negated_offset;
        if !try_forward && !try_reverse {
            return 0.0;
        }

        // Strip `self.id` off `end_a` (and off `end_b` when an adjacent Call of `self.id` stands at the far end).
        let stripped_a = &snap.end_a[..snap.end_a.len() - 1];
        let top_b = snap.end_b.last();
        let b_is_self = top_b.map_or(false, |tb| tb.neuron_id == self.id && snap.end_b.len() >= 2);
        let stripped_b = if b_is_self {
            &snap.end_b[..snap.end_b.len() - 1]
        } else {
            &snap.end_b[..]
        };

        // Score the qualifying orientation(s) without allocating a negated offset.
        let mut best = 0.0f32;
        if try_forward && (!b_is_self || top_b.unwrap().phase_id == phase_b) {
            best = best.max(relation.match_oriented(stripped_a, stripped_b, &snap.offset).map_or(0.0, |err| 1.0 - err));
        }
        if try_reverse && (!b_is_self || top_b.unwrap().phase_id == phase_a) {
            best = best.max(relation.match_oriented(stripped_b, stripped_a, &relation.offset).map_or(0.0, |err| 1.0 - err));
        }
        best
    }

    /// Best `(1.0 - error)` beside match across `edges`, returning early once a perfect `1.0` hit is found.
    fn best_beside_outside_in_row(
        &self,
        edges: &[EdgeSnapshot],
        relation: &Relation,
        negated_offset: &Offset,
        phase_a: PhaseId,
        phase_b: PhaseId,
    ) -> f32 {

        // Scan outside edges and exit immediately as soon as an exact `1.0` match is found.
        let mut best = 0.0f32;
        for snap in edges {
            let gain = self.score_beside_outside_edge(snap, relation, negated_offset, phase_a, phase_b);
            if gain > best {
                best = gain;
            }
            if best >= 1.0 - FLOAT_EPS {
                return best;
            }
        }
        best
    }

    /// Score a single absorbed internal `EdgeSnapshot` against `relation` by stripping `self.id` off both ends.
    #[inline]
    fn score_beside_absorbed_edge(
        &self,
        snap: &EdgeSnapshot,
        relation: &Relation,
        negated_offset: &Offset,
        phase_a: PhaseId,
        phase_b: PhaseId,
    ) -> f32 {

        // Require both ends to be lifted Calls of `self.id`.
        if snap.end_a.len() < 2 || snap.end_b.len() < 2 {
            return 0.0;
        }
        let (Some(top_a), Some(top_b)) = (snap.end_a.last(), snap.end_b.last()) else {
            return 0.0;
        };
        if top_a.neuron_id != self.id || top_b.neuron_id != self.id {
            return 0.0;
        }

        // Check forward `(phase_a -> phase_b, +offset)` and reversed `(phase_b -> phase_a, -offset)` orientations.
        let try_forward = top_a.phase_id == phase_a && top_b.phase_id == phase_b && snap.offset == relation.offset;
        let try_reverse = top_a.phase_id == phase_b && top_b.phase_id == phase_a && snap.offset == *negated_offset;
        if !try_forward && !try_reverse {
            return 0.0;
        }
        let stripped_a = snap.end_a.lower_slice();
        let stripped_b = snap.end_b.lower_slice();
        let mut best = 0.0f32;
        if try_forward {
            best = best.max(relation.match_oriented(stripped_a, stripped_b, &snap.offset).map_or(0.0, |err| 1.0 - err));
        }
        if try_reverse {
            best = best.max(relation.match_oriented(stripped_b, stripped_a, &relation.offset).map_or(0.0, |err| 1.0 - err));
        }
        best
    }

    /// Best `(1.0 - error)` beside match across `absorbed`, returning early once a perfect `1.0` hit is found.
    fn best_beside_absorbed_in_row(
        &self,
        absorbed: &[EdgeSnapshot],
        relation: &Relation,
        negated_offset: &Offset,
        phase_a: PhaseId,
        phase_b: PhaseId,
    ) -> f32 {

        // Scan absorbed internal edges and exit immediately as soon as an exact `1.0` match is found.
        let mut best = 0.0f32;
        for snap in absorbed {
            let gain = self.score_beside_absorbed_edge(snap, relation, negated_offset, phase_a, phase_b);
            if gain > best {
                best = gain;
            }
            if best >= 1.0 - FLOAT_EPS {
                return best;
            }
        }
        best
    }

    /// Best `(1.0 - error)` match for `relation` standing beside or absorbed in `row`,
    /// reusing a precomputed `negated_offset`.
    fn best_beside_match_in_row_with_negated(
        &self,
        row: &Observation,
        relation: &Relation,
        negated_offset: &Offset,
        phase_a: PhaseId,
        phase_b: PhaseId,
    ) -> f32 {

        // Check outside edges first and skip absorbed edges if an exact `1.0` match was already found.
        let best = self.best_beside_outside_in_row(&row.edges, relation, negated_offset, phase_a, phase_b);
        if best >= 1.0 - FLOAT_EPS || row.absorbed.is_empty() {
            return best;
        }
        best.max(self.best_beside_absorbed_in_row(&row.absorbed, relation, negated_offset, phase_a, phase_b))
    }

    /// Best `(1.0 - error)` match for `relation` standing **beside** (or **absorbed** in) `row`, using
    /// the Self-Stripping Rule: strip `self.id` from `end_a` (and from `end_b` when an adjacent
    /// Call of `self.id` stands at the opposite end), or from both ends for `absorbed`.
    pub fn best_beside_match_in_row(
        &self,
        row: &Observation,
        relation: &Relation,
        phase_a: PhaseId,
        phase_b: PhaseId,
    ) -> f32 {
        let negated_offset = relation.offset.negated();
        self.best_beside_match_in_row_with_negated(row, relation, &negated_offset, phase_a, phase_b)
    }

    // ── Bounded H-row & stack maintenance (decommissioning, Cut-Split, Inline-Merge)

    /// Drop edges whose top neuron is in `dead_ids` and strip `dead_ids` from lower stack frames,
    /// returning `true` if any edge was removed or modified.
    fn scrub_edge_list_dead_neurons(edges: &mut Vec<EdgeSnapshot>, dead_ids: &FxHashSet<NeuronId>) -> bool {

        // Remove dead-top edges and strip dead lower stack frames in a single pass.
        let before_len = edges.len();
        let mut stack_changed = false;
        edges.retain_mut(|snap| {
            let dead_top_a = snap.top_a().map_or(true, |frame| dead_ids.contains(&frame.neuron_id));
            let dead_top_b = snap.top_b().map_or(true, |frame| dead_ids.contains(&frame.neuron_id));
            if dead_top_a || dead_top_b {
                return false;
            }
            let len_a = snap.end_a.len();
            let len_b = snap.end_b.len();
            if len_a > 1 {
                snap.end_a.retain(|frame| !dead_ids.contains(&frame.neuron_id));
            }
            if len_b > 1 {
                snap.end_b.retain(|frame| !dead_ids.contains(&frame.neuron_id));
            }
            stack_changed |= snap.end_a.len() != len_a || snap.end_b.len() != len_b;
            !snap.end_a.is_empty() && !snap.end_b.is_empty()
        });
        stack_changed || edges.len() != before_len
    }

    /// Scrub references to `dead_ids` from one `Observation`, returning `(edge_changed, removed_rewards)`.
    fn scrub_observation_dead_neurons(observation: &mut Observation, dead_ids: &FxHashSet<NeuronId>) -> (bool, usize) {

        // Clear `covered_by` if the covering parent died and drop reward outcomes naming dead neurons.
        let mut edge_changed = false;
        if observation.covered_by.is_some_and(|parent_id| dead_ids.contains(&parent_id)) {
            observation.covered_by = None;
            edge_changed = true;
        }
        let rewards_before = observation.rewards.len();
        observation
            .rewards
            .retain(|outcome| !outcome.target.read_neuron().is_some_and(|neuron_id| dead_ids.contains(&neuron_id)));
        let removed_rewards = rewards_before - observation.rewards.len();

        // Scrub dead neurons from both outside and absorbed edge snapshots.
        edge_changed |= Self::scrub_edge_list_dead_neurons(&mut observation.edges, dead_ids);
        edge_changed |= Self::scrub_edge_list_dead_neurons(&mut observation.absorbed, dead_ids);
        (edge_changed, removed_rewards)
    }

    /// Batch-scrub a set of decommissioned `dead_ids` from `function_index`, `used_by`, and `history`
    /// in a single pass, updating `edge_index` and `outcome_index` independently without unnecessary rebuilds.
    pub fn forget_neurons(&mut self, dead_ids: &FxHashSet<NeuronId>) {

        // Remove dead neighbor keys, dead indexed interneurons, and dead `used_by` parents in one pass.
        self.function_index.retain(|(neighbor_id, _), interneurons| {
            if dead_ids.contains(neighbor_id) {
                return false;
            }
            interneurons.retain(|interneuron_id| !dead_ids.contains(interneuron_id));
            !interneurons.is_empty()
        });
        self.used_by.retain(|(parent_id, _)| !dead_ids.contains(parent_id));
        self.scrub_history_dead_neurons(dead_ids);
    }

    /// Scrub `dead_ids` from `self.history` (`covered_by`, `edges`, `absorbed`, `rewards`), rebuilding
    /// `edge_index` only when edges changed and refreshing `self.history_seen`.
    fn scrub_history_dead_neurons(&mut self, dead_ids: &FxHashSet<NeuronId>) {

        // Scrub all history observations in one pass, tracking edge and reward changes separately.
        let mut edge_changed = false;
        let mut removed_rewards = 0usize;
        for row in &mut self.history {
            let (row_edge_changed, row_removed_rewards) = Self::scrub_observation_dead_neurons(row, dead_ids);
            edge_changed |= row_edge_changed;
            removed_rewards += row_removed_rewards;
        }

        // Rebuild `edge_index` only if edges changed, subtract dropped rewards, and refresh `history_seen`.
        if edge_changed {
            self.rebuild_edge_index();
        }
        if removed_rewards > 0 {
            self.outcome_count = self.outcome_count.saturating_sub(removed_rewards);
        }
        self.rebuild_history_seen();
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

    /// Rewrite all edge stacks in `edges` for an `Inline-Merge`, returning `true` if any stack changed.
    fn rewrite_edge_list_inline(
        edges: &mut [EdgeSnapshot],
        child: NeuronId,
        parent: NeuronId,
        parent_child_phase: PhaseId,
        child_to_parent_phase: &FxHashMap<PhaseId, PhaseId>,
    ) -> bool {

        // Relabel `child` frames on both endpoints of every snapshot in `edges`.
        let mut changed = false;
        for snapshot in edges {
            changed |= snapshot
                .end_a
                .rewrite_inline(child, parent, parent_child_phase, child_to_parent_phase);
            changed |= snapshot
                .end_b
                .rewrite_inline(child, parent, parent_child_phase, child_to_parent_phase);
        }
        changed
    }

    /// Rewrite consequence holder phases and targets in `rewards` for an `Inline-Merge`,
    /// returning `true` if any entry changed.
    fn rewrite_rewards_inline(
        rewards: &mut [Consequence],
        is_parent: bool,
        child: NeuronId,
        parent: NeuronId,
        parent_child_phase: PhaseId,
        child_to_parent_phase: &FxHashMap<PhaseId, PhaseId>,
        tip_phase: PhaseId,
    ) -> bool {

        // Migrate each consequence's holder phase (on `parent`) and neuron target (everywhere).
        let mut changed = false;
        for outcome in rewards {

            // Relabel holder phase when this observation stood on the spliced child phase of `parent`.
            if is_parent && outcome.holder_phase == parent_child_phase {
                outcome.holder_phase = tip_phase;
                changed = true;
            }

            // Skip silent targets; relabel neuron targets naming `child` or `parent`'s child phase.
            let ConsequenceTarget::Neuron(target, phase) = outcome.target else { continue; };
            if target == child {
                let mapped = child_to_parent_phase.get(&phase).copied().unwrap_or(tip_phase);
                outcome.target = ConsequenceTarget::Neuron(parent, mapped);
                changed = true;
            }
            else if target == parent && phase == parent_child_phase {
                outcome.target = ConsequenceTarget::Neuron(parent, tip_phase);
                changed = true;
            }
        }
        changed
    }

    /// Rewrite one `Observation` for an `Inline-Merge`, returning `true` if any indexed field changed.
    fn rewrite_observation_inline(
        observation: &mut Observation,
        is_parent: bool,
        child: NeuronId,
        parent: NeuronId,
        parent_child_phase: PhaseId,
        child_to_parent_phase: &FxHashMap<PhaseId, PhaseId>,
        tip_phase: PhaseId,
    ) -> bool {

        // Migrate `covered_by` and parent bead phase onto `parent`'s spliced tip phase.
        let mut changed = false;
        if observation.covered_by == Some(child) {
            observation.covered_by = Some(parent);
            changed = true;
        }
        if is_parent && observation.phase == parent_child_phase {
            observation.phase = tip_phase;
        }

        // Migrate outside edges, absorbed edges, and reward outcomes.
        changed |= Self::rewrite_edge_list_inline(
            &mut observation.edges,
            child,
            parent,
            parent_child_phase,
            child_to_parent_phase,
        );
        changed |= Self::rewrite_edge_list_inline(
            &mut observation.absorbed,
            child,
            parent,
            parent_child_phase,
            child_to_parent_phase,
        );
        changed |= Self::rewrite_rewards_inline(
            &mut observation.rewards,
            is_parent,
            child,
            parent,
            parent_child_phase,
            child_to_parent_phase,
            tip_phase,
        );
        changed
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

        // Rewrite every observation in `self.history` and rebuild indexes once if anything changed.
        let is_parent = self.id == parent;
        let mut history_changed = false;
        for observation in &mut self.history {
            history_changed |= Self::rewrite_observation_inline(
                observation,
                is_parent,
                child,
                parent,
                parent_child_phase,
                child_to_parent_phase,
                tip_phase,
            );
        }
        if history_changed {
            self.rebuild_indexes();
        }
    }

    // ── Observation consequences ────────────────────────────────────────────

    /// Append one newly recorded `Consequence` to `observation_id` in sorted `(holder_phase, offset_t)`
    /// order and update `outcome_count` (indexing into `outcome_index` only for votable base and silent targets).
    fn record_single_consequence(&mut self, observation_id: ObservationId, consequence: Consequence) {

        // Look up the live observation; drop the write if it has already been evicted from `H`.
        let Some(observation) = Self::find_observation_in_history_mut(&mut self.history, observation_id) else {
            return;
        };

        // Index votable targets under `(holder_phase, offset_t)`, bump `outcome_count`, and store sorted on `observation`.
        if Self::is_votable_target(consequence.target, self.base_neuron_count) {
            let key = (consequence.holder_phase, consequence.offset[0]);
            self.outcome_index
                .entry(key)
                .or_default()
                .record(consequence.target, consequence.offset.clone(), consequence.reward);
        }
        self.outcome_count += 1;
        let target_neuron = consequence.target.read_neuron();
        Self::insert_sorted_consequence(&mut observation.rewards, consequence);
        if let Some(target_id) = target_neuron {
            self.mark_neuron_seen(target_id);
        }
    }

    /// Insert `consequence` into `rewards` preserving stable ascending `(holder_phase, offset_t)` order.
    fn insert_sorted_consequence(rewards: &mut Vec<Consequence>, consequence: Consequence) {

        // Fast path: append in O(1) when chronological arrival already preserves sorted order.
        let key = (consequence.holder_phase, consequence.offset[0]);
        if rewards.last().map_or(true, |last| (last.holder_phase, last.offset[0]) <= key) {
            rewards.push(consequence);
            return;
        }
        let pos = rewards.partition_point(|entry| (entry.holder_phase, entry.offset[0]) <= key);
        rewards.insert(pos, consequence);
    }

    /// Locate the contiguous slice range in sorted `rewards` matching `(holder_phase, offset_t)`.
    #[inline]
    fn reward_range_for_key(rewards: &[Consequence], holder_phase: PhaseId, offset_t: i32) -> std::ops::Range<usize> {
        let key = (holder_phase, offset_t);
        let start = rewards.partition_point(|entry| (entry.holder_phase, entry.offset[0]) < key);
        let end = start + rewards[start..].partition_point(|entry| (entry.holder_phase, entry.offset[0]) == key);
        start..end
    }

    /// Add a later-frame reward `share` onto matching consequences on `observation_id` and update `outcome_index`.
    fn share_consequence_reward(
        &mut self,
        observation_id: ObservationId,
        holder_phase: PhaseId,
        offset_t: i32,
        frame: FrameNumber,
        target: Option<NeuronId>,
        reward: f64,
    ) {

        // Look up the live observation and narrow directly to its `(holder_phase, offset_t)` slice.
        let Some(observation) = Self::find_observation_in_history_mut(&mut self.history, observation_id) else {
            return;
        };
        let range = Self::reward_range_for_key(&observation.rewards, holder_phase, offset_t);
        if range.is_empty() { return; }
        let key = (holder_phase, offset_t);
        let base_neuron_count = self.base_neuron_count;

        // Add `reward` to each matching recorded consequence and update `outcome_index` for votable targets.
        for consequence in &mut observation.rewards[range] {

            // Skip entries that do not match this frame and optional target neuron.
            let Some(named) = consequence.target.read_neuron() else { continue; };
            if consequence.frame != frame || !target.map_or(true, |expected| expected == named) { continue; }

            // Update the stored reward and keep `self.outcome_index` synchronized for votable targets.
            let old_reward = consequence.reward;
            let new_reward = old_reward + reward;
            consequence.reward = new_reward;
            if named >= base_neuron_count { continue; }
            if let Some(index_data) = self.outcome_index.get_mut(&key) {
                index_data.update_reward(consequence.target, &consequence.offset, old_reward, new_reward);
            }
        }
    }

    /// Apply one `ConsequenceWrite` (`Record` or `Share`) onto `self.history` and `self.outcome_index`.
    fn apply_consequence_write(&mut self, write: ConsequenceWrite) {

        // Dispatch record vs. reward-share updates through dedicated helpers.
        match write {
            ConsequenceWrite::Record { observation_id, consequence } => {
                self.record_single_consequence(observation_id, consequence);
            }
            ConsequenceWrite::Share { observation_id, holder_phase, offset_t, frame, target, reward } => {
                self.share_consequence_reward(observation_id, holder_phase, offset_t, frame, target, reward);
            }
        }
    }

    /// Record apex consequences and reward shares onto this neuron's live observations.
    /// A write whose observation has left `H` is dropped.
    pub fn record_consequences(&mut self, writes: Vec<ConsequenceWrite>, base_neuron_count: NeuronId) {

        // Record `base_neuron_count` and apply every queued write in arrival order.
        self.base_neuron_count = base_neuron_count;
        for write in writes {
            self.apply_consequence_write(write);
        }
    }

    /// Summarize the consequences recorded across the `H` observations at `holder_phase` and temporal
    /// offset `offset_t`, one entry per target and full offset, directly from `self.outcome_index`.
    pub fn summarize_consequences(&self, holder_phase: PhaseId, offset_t: i32) -> Vec<ConsequenceSummary> {
        self.outcome_index
            .get(&(holder_phase, offset_t))
            .map_or_else(Vec::new, |index_data| index_data.to_summaries(holder_phase))
    }

    /// Summarize consequences at `(holder_phase, offset_t)` weighted by `1 + Jaccard(C, P)`
    /// (`1 + |C ∩ P| / |C ∪ P|` over causal edges), where neuron `self` contributes `1.0` and its
    /// neighborhood similarity adds `[0, 1]`; uses `outcome_index` for the base `1.0` weight and adds
    /// `|C ∩ P| / |C ∪ P|` only for matched rows.
    pub fn summarize_consequences_weighted(
        &self,
        holder_phase: PhaseId,
        offset_t: i32,
        covered_by: Option<NeuronId>,
        neighbors: &[(NeuronId, Offset)],
    ) -> Vec<ConsequenceSummary> {

        // Fast path: skip neighbor lookup when unconditioned or no votable consequences exist here.
        if neighbors.is_empty() || !self.outcome_index.contains_key(&(holder_phase, offset_t)) {
            return self.summarize_consequences(holder_phase, offset_t);
        }

        // Count shared live neighbors via `edge_index`; zero matches means every row keeps exact weight `1.0`.
        let Some(match_counts) = self.count_neighbor_edge_matches(holder_phase, covered_by, neighbors) else {
            return self.summarize_consequences(holder_phase, offset_t);
        };
        self.accumulate_weighted_consequences(holder_phase, offset_t, neighbors.len(), &match_counts)
    }

    /// Count how many distinct live `neighbors` appeared in each past observation via `self.edge_index`,
    /// indexed directly by `self.history` position (`None` when zero observations matched).
    fn count_neighbor_edge_matches(
        &self,
        holder_phase: PhaseId,
        covered_by: Option<NeuronId>,
        neighbors: &[(NeuronId, Offset)],
    ) -> Option<Vec<u32>> {

        // Allocate a compact direct-indexed counter aligned with `self.history` (`<= H` entries, zero hashing).
        let first_id = self.history.front()?.id;
        let history_len = self.history.len();
        let mut counts = vec![0u32; history_len];
        let any_match = match covered_by {
            None => self.count_uncovered_neighbor_matches(holder_phase, neighbors, first_id, &mut counts),
            Some(parent_id) => {
                self.count_covered_neighbor_matches(holder_phase, parent_id, neighbors, first_id, &mut counts)
            }
        };
        any_match.then_some(counts)
    }

    /// Count distinct neighbor matches across uncovered (`covered_by == None`) buckets using O(1) sorted dedup.
    fn count_uncovered_neighbor_matches(
        &self,
        holder_phase: PhaseId,
        neighbors: &[(NeuronId, Offset)],
        first_id: ObservationId,
        counts: &mut [u32],
    ) -> bool {

        // Each `EdgeIndexData` bucket is ordered by `ObservationId`, so a single `last_id` deduplicates in O(1).
        let mut any_match = false;
        for (neighbor_id, offset) in neighbors {
            let Some(data) = self.edge_index.get(&(None, holder_phase, *neighbor_id, offset.clone())) else {
                continue;
            };
            any_match |= Self::tally_sorted_bucket_matches(data, first_id, counts);
        }
        any_match
    }

    /// Increment `counts` once per distinct `ObservationId` in a single `ObservationId`-ordered `EdgeIndexData`.
    #[inline]
    fn tally_sorted_bucket_matches(
        data: &EdgeIndexData,
        first_id: ObservationId,
        counts: &mut [u32],
    ) -> bool {

        // Entries in `data` are non-decreasing by `observation_id`, so consecutive checks avoid any hash set.
        let mut any_match = false;
        let mut last_observation_id = 0 as ObservationId;
        for (observation_id, _, _) in data.iter() {
            if observation_id == last_observation_id || observation_id < first_id { continue; }
            last_observation_id = observation_id;
            let idx = (observation_id - first_id) as usize;
            if idx < counts.len() {
                counts[idx] += 1;
                any_match = true;
            }
        }
        any_match
    }

    /// Count distinct neighbor matches across both `None` and `Some(parent_id)` buckets using a stamp array.
    fn count_covered_neighbor_matches(
        &self,
        holder_phase: PhaseId,
        parent_id: NeuronId,
        neighbors: &[(NeuronId, Offset)],
        first_id: ObservationId,
        counts: &mut [u32],
    ) -> bool {

        // Use a per-neighbor monotonic stamp so an observation present in both partitions is counted once.
        let mut seen_stamp = vec![0u32; counts.len()];
        let mut any_match = false;
        for (step, (neighbor_id, offset)) in neighbors.iter().enumerate() {
            let stamp = (step as u32) + 1;
            any_match |= self.tally_stamped_bucket(None, holder_phase, *neighbor_id, offset, first_id, stamp, &mut seen_stamp, counts);
            any_match |= self.tally_stamped_bucket(Some(parent_id), holder_phase, *neighbor_id, offset, first_id, stamp, &mut seen_stamp, counts);
        }
        any_match
    }

    /// Increment `counts` once per observation in `edge_index[(covered_by, holder_phase, neighbor_id, offset)]`
    /// whose `seen_stamp` differs from `stamp`.
    #[allow(clippy::too_many_arguments)]
    fn tally_stamped_bucket(
        &self,
        covered_by: Option<NeuronId>,
        holder_phase: PhaseId,
        neighbor_id: NeuronId,
        offset: &Offset,
        first_id: ObservationId,
        stamp: u32,
        seen_stamp: &mut [u32],
        counts: &mut [u32],
    ) -> bool {

        // Credit each live observation at most once for the current `stamp`.
        let Some(data) = self.edge_index.get(&(covered_by, holder_phase, neighbor_id, offset.clone())) else {
            return false;
        };
        let mut any_match = false;
        for (observation_id, _, _) in data.iter() {
            if observation_id < first_id { continue; }
            let idx = (observation_id - first_id) as usize;
            if idx < counts.len() && seen_stamp[idx] != stamp {
                seen_stamp[idx] = stamp;
                counts[idx] += 1;
                any_match = true;
            }
        }
        any_match
    }

    /// Aggregate `1 + Jaccard(C, P)`-weighted `ConsequenceSummary` entries by starting from the
    /// indexed `1.0` baseline and adding `|C ∩ P| / |C ∪ P|` over causal edges for matched rows.
    fn accumulate_weighted_consequences(
        &self,
        holder_phase: PhaseId,
        offset_t: i32,
        neighbor_count: usize,
        match_counts: &[u32],
    ) -> Vec<ConsequenceSummary> {

        // Seed every `(target, offset)` summary with the exact `1.0` baseline from `outcome_index`.
        let (mut summaries, mut index_of) = self.seed_base_weighted_summaries(holder_phase, offset_t);

        // Walk matched observations in exact ascending `self.history` order (already sorted by `ObservationId`).
        let max_causal_t = offset_t - 1;
        for (idx, &matches) in match_counts.iter().enumerate() {
            if matches == 0 { continue; }
            let row = &self.history[idx];
            let range = Self::reward_range_for_key(&row.rewards, holder_phase, offset_t);
            if range.is_empty() { continue; }
            let matches_usize = matches as usize;
            let past_count = Self::count_causal_edges(&row.edges, max_causal_t).max(matches_usize);
            let union = neighbor_count + past_count - matches_usize;
            let jaccard = matches_usize as f64 / union as f64;
            self.accumulate_weighted_row_consequences(
                &row.rewards[range],
                holder_phase,
                jaccard,
                &mut summaries,
                &mut index_of,
            );
        }
        summaries.sort_by(|a, b| (a.target, &a.offset).cmp(&(b.target, &b.offset)));
        summaries
    }

    /// Count edges in `edges` with `edge.offset[0] <= max_causal_t` (O(1) when `max_causal_t >= 1`
    /// because every radius-1 board edge satisfies `edge.offset[0] <= 1`).
    #[inline]
    fn count_causal_edges(edges: &[EdgeSnapshot], max_causal_t: i32) -> usize {
        if max_causal_t >= 1 {
            debug_assert!(edges.iter().all(|edge| edge.offset[0] <= 1));
            return edges.len();
        }
        edges.iter().filter(|edge| edge.offset[0] <= max_causal_t).count()
    }

    /// Read all indexed consequence summaries at `(holder_phase, offset_t)` and build a lookup index
    /// by `(target, offset)`.
    fn seed_base_weighted_summaries(
        &self,
        holder_phase: PhaseId,
        offset_t: i32,
    ) -> (Vec<ConsequenceSummary>, FxHashMap<(ConsequenceTarget, Offset), usize>) {

        // Index each baseline summary's slot for O(1) matched-row updates.
        let summaries = self.summarize_consequences(holder_phase, offset_t);
        let mut index_of: FxHashMap<(ConsequenceTarget, Offset), usize> =
            FxHashMap::with_capacity_and_hasher(summaries.len(), Default::default());
        for (position, summary) in summaries.iter().enumerate() {
            index_of.insert((summary.target, summary.offset.clone()), position);
        }
        (summaries, index_of)
    }

    /// Merge one pre-sliced `(holder_phase, offset_t)` reward slice's votable consequences into
    /// `summaries` scaled by `weight`.
    fn accumulate_weighted_row_consequences(
        &self,
        rewards: &[Consequence],
        holder_phase: PhaseId,
        weight: f64,
        summaries: &mut Vec<ConsequenceSummary>,
        index_of: &mut FxHashMap<(ConsequenceTarget, Offset), usize>,
    ) {

        // Accumulate weighted count, reward sum, and reward-magnitude sum per `(target, offset)`.
        for consequence in rewards {
            if !Self::is_votable_target(consequence.target, self.base_neuron_count) { continue; }
            let key = (consequence.target, consequence.offset.clone());
            let at = *index_of.entry(key).or_insert_with(|| {
                summaries.push(ConsequenceSummary {
                    holder_phase,
                    target: consequence.target,
                    offset: consequence.offset.clone(),
                    count: 0.0,
                    total: 0.0,
                    abs_total: 0.0,
                });
                summaries.len() - 1
            });
            let summary = &mut summaries[at];
            summary.count += weight;
            summary.total += weight * consequence.reward;
            summary.abs_total += weight * consequence.reward.abs();
        }
    }

    /// Number of recorded consequences held across the `H` observations in O(1).
    #[inline]
    pub fn count_outcomes(&self) -> usize {
        self.outcome_count
    }

    /// Inspect helper for `describe_neurons` / debugging: observation count and every consequence summary.
    pub fn inspect(&self) -> (usize, Vec<ConsequenceSummary>) {

        // Aggregate all recorded consequences across `self.history` in deterministic order.
        let mut summaries: Vec<ConsequenceSummary> = Vec::new();
        let mut index_of: FxHashMap<(PhaseId, ConsequenceTarget, Offset), usize> = FxHashMap::default();
        for row in &self.history {
            Self::accumulate_row_consequences(&row.rewards, &mut summaries, &mut index_of);
        }
        summaries.sort_by(|a, b| {
            (a.holder_phase, a.target, &a.offset).cmp(&(b.holder_phase, b.target, &b.offset))
        });
        (self.history.len(), summaries)
    }

    /// Accumulate one observation row's recorded consequences into `summaries`.
    fn accumulate_row_consequences(
        rewards: &[Consequence],
        summaries: &mut Vec<ConsequenceSummary>,
        index_of: &mut FxHashMap<(PhaseId, ConsequenceTarget, Offset), usize>,
    ) {

        // Merge each consequence into its `(holder_phase, target, offset)` summary bucket.
        for consequence in rewards {
            let key = (consequence.holder_phase, consequence.target, consequence.offset.clone());
            let at = *index_of.entry(key).or_insert_with(|| {
                summaries.push(ConsequenceSummary {
                    holder_phase: consequence.holder_phase,
                    target: consequence.target,
                    offset: consequence.offset.clone(),
                    count: 0.0,
                    total: 0.0,
                    abs_total: 0.0,
                });
                summaries.len() - 1
            });
            let summary = &mut summaries[at];
            summary.count += 1.0;
            summary.total += consequence.reward;
            summary.abs_total += consequence.reward.abs();
        }
    }

    /// Check if any `Function` on this neuron already holds a relation matching `candidate` in either
    /// orientation under the Static top gate + per-edge match threshold (`error < 0.5`).
    pub fn holds_matching_relation(&self, candidate: &Relation) -> bool {

        // Check every relation in `self.function` in both forward and reversed orientations.
        let negated_offset = candidate.offset.negated();
        self.function.as_ref().map_or(false, |def| {
            def.relations.iter().any(|existing| {
                existing
                    .match_oriented(&candidate.end_a, &candidate.end_b, &candidate.offset)
                    .is_some()
                    || existing
                        .match_oriented(&candidate.end_b, &candidate.end_a, &negated_offset)
                        .is_some()
            })
        })
    }

    /// Check if `self.history` has any call where `relation` matched either direction (`inside` or `beside`).
    pub fn has_any_match_in_history(&self, relation: &Relation) -> bool {
        self.history
            .iter()
            .any(|row| row.edges.iter().any(|snap| relation.match_snapshot(snap).is_some()))
    }
}
