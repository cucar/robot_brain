use rustc_hash::FxHashMap;

use crate::types::*;

/// Match count threshold above which `MatchLookup` builds `(activation_id, relation_no)` index buckets.
const FLAT_SCAN_LIMIT: usize = 16;

/// Read-only step lookup over one function's flat `&[RelationMatch]` slice on `Board`.
///
/// Small match lists (`<= 16` matches) scan the contiguous slice directly with zero heap allocations;
/// larger match lists build compact `usize`-index adjacency buckets once so walks step in O(1).
pub(super) enum MatchLookup<'a> {
    Flat(&'a [RelationMatch]),
    Indexed {
        matches: &'a [RelationMatch],
        outgoing: FxHashMap<(ActivationId, u16), Vec<usize>>,
        incoming: FxHashMap<(ActivationId, u16), Vec<usize>>,
    },
}

impl<'a> MatchLookup<'a> {
    /// Wrap `matches` as a zero-allocation flat view when small, or build index buckets when large.
    pub(super) fn new(matches: &'a [RelationMatch]) -> Self {

        // Stay zero-allocation for small match slices that fit comfortably in a few cache lines.
        if matches.len() <= FLAT_SCAN_LIMIT { return Self::Flat(matches); }

        // Index larger match slices by `(from_id, relation_no)` and `(to_id, relation_no)` using slice indices.
        let mut outgoing: FxHashMap<(ActivationId, u16), Vec<usize>> = FxHashMap::default();
        let mut incoming: FxHashMap<(ActivationId, u16), Vec<usize>> = FxHashMap::default();
        for (idx, relation_match) in matches.iter().enumerate() {
            outgoing.entry((relation_match.from_id, relation_match.relation_no)).or_default().push(idx);
            incoming.entry((relation_match.to_id, relation_match.relation_no)).or_default().push(idx);
        }
        Self::Indexed { matches, outgoing, incoming }
    }

    /// Find the lowest-error match leaving `cur_id` (if `going_forward`) or entering `cur_id`
    /// along `relation_no` whose neighbor is not already in `placed`.
    pub(super) fn best_step(
        &self,
        cur_id: ActivationId,
        relation_no: u16,
        going_forward: bool,
        placed: &[((i32, usize), ActivationId, PhaseId)],
    ) -> Option<(EdgeId, ActivationId, RelationId, f32)> {

        // Pick the lowest-error candidate whose target activation is not yet placed.
        let hit = self.best_candidate(cur_id, relation_no, going_forward, |next_id| {
            !placed.iter().any(|&(_, id, _)| id == next_id)
        })?;
        let next_id = if going_forward { hit.to_id } else { hit.from_id };
        Some((hit.edge_id, next_id, hit.relation_id, hit.error))
    }

    /// Find the lowest-error match directly connecting `u_id -> v_id` on `relation_no`.
    pub(super) fn best_between(
        &self,
        u_id: ActivationId,
        v_id: ActivationId,
        relation_no: u16,
    ) -> Option<(EdgeId, RelationId, f32)> {

        // Pick the lowest-error outgoing candidate from `(u_id, relation_no)` ending at `v_id`.
        let hit = self.best_candidate(u_id, relation_no, true, |to_id| to_id == v_id)?;
        Some((hit.edge_id, hit.relation_id, hit.error))
    }

    /// Find the lowest-error match on `(source_id, relation_no, going_forward)` passing `accept(next_id)`.
    fn best_candidate(
        &self,
        source_id: ActivationId,
        relation_no: u16,
        going_forward: bool,
        accept: impl Fn(ActivationId) -> bool,
    ) -> Option<&'a RelationMatch> {

        // Scan either the small flat slice directly or the pre-indexed directional bucket.
        match self {
            Self::Flat(matches) => Self::pick_best(
                matches.iter().filter(|m| {
                    let match_source = if going_forward { m.from_id } else { m.to_id };
                    m.relation_no == relation_no && match_source == source_id
                }),
                going_forward,
                accept,
            ),
            Self::Indexed { matches, outgoing, incoming } => {
                let table = if going_forward { outgoing } else { incoming };
                let bucket = table.get(&(source_id, relation_no))?;
                Self::pick_best(bucket.iter().map(|&idx| &matches[idx]), going_forward, accept)
            }
        }
    }

    /// Select the lowest-error match (tie-broken by lowest `EdgeId`) from `candidates` passing `accept(next_id)`.
    fn pick_best<'m>(
        candidates: impl Iterator<Item = &'m RelationMatch>,
        going_forward: bool,
        accept: impl Fn(ActivationId) -> bool,
    ) -> Option<&'m RelationMatch> {

        // Filter candidates by `accept(next_id)` and retain the best `(error, edge_id)`.
        let mut best: Option<&'m RelationMatch> = None;
        for relation_match in candidates {
            let next_id = if going_forward { relation_match.to_id } else { relation_match.from_id };
            if !accept(next_id) { continue; }
            if Self::is_better_edge(relation_match.error, relation_match.edge_id, best) {
                best = Some(relation_match);
            }
        }
        best
    }

    /// Whether `(error, edge_id)` beats `best` (lower error, then lower `EdgeId`).
    #[inline]
    fn is_better_edge(error: f32, edge_id: EdgeId, best: Option<&RelationMatch>) -> bool {
        match best {
            None => true,
            Some(cur) => error < cur.error - 1e-6 || ((error - cur.error).abs() <= 1e-6 && edge_id < cur.edge_id),
        }
    }
}
