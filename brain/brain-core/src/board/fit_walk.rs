use rustc_hash::FxHashSet;

use super::match_lookup::MatchLookup;
use crate::dictionary::Function;
use crate::types::*;

/// One cursor position `(activation_id, phase_number, lap)` during a bidirectional `FitWalk`.
type WalkCursor = (ActivationId, usize, i32);

/// Visited `(edge_id, relation_no, from_id)` anchors shared across walks of one function.
pub(super) type VisitedAnchors = FxHashSet<(EdgeId, u16, ActivationId)>;

/// Ephemeral state for tracing one connected candidate `Fit` outward from a seed `RelationMatch`.
///
/// Works uniformly for open threads (stops at ends), closed shapes (records the closing edge when
/// wrapping back onto an already-placed phase), and advancing cycles (tracks laps across the seam).
pub(super) struct FitWalk<'a> {
    function: &'a Function,
    lookup: &'a MatchLookup<'a>,
    forward_start: WalkCursor,
    backward_start: WalkCursor,
    placed: Vec<((i32, usize), ActivationId, PhaseId)>,
    matched: Vec<((i32, usize), EdgeId, RelationId, f32)>,
    visited_anchors: &'a mut VisitedAnchors,
}

impl<'a> FitWalk<'a> {
    /// Seed a new walk from `anchor`, placing its two activations and recording its matched edge.
    pub(super) fn from_anchor(
        function: &'a Function,
        lookup: &'a MatchLookup<'a>,
        anchor: &RelationMatch,
        visited_anchors: &'a mut VisitedAnchors,
    ) -> Self {

        // Resolve the anchor relation's two phase numbers, `PhaseId`s, and starting lap numbers.
        let relation_count = function.relations.len();
        let anchor_relation_no = anchor.relation_no as usize;
        let (from_phase_no, to_phase_no) = function.relation_phase_numbers(anchor_relation_no);
        let (from_phase, to_phase) = function.relation_phases(anchor_relation_no);
        let from_lap = 0i32;
        let to_lap = if function.is_advancing_cycle() && anchor_relation_no + 1 == relation_count { 1 } else { 0 };

        // Seed `placed` and `matched` with the anchor edge and store both outward walk starting cursors.
        let mut placed = Vec::with_capacity(relation_count + 1);
        placed.push(((from_lap, from_phase_no), anchor.from_id, from_phase));
        placed.push(((to_lap, to_phase_no), anchor.to_id, to_phase));
        let mut matched = Vec::with_capacity(relation_count);
        matched.push(((from_lap, anchor_relation_no), anchor.edge_id, anchor.relation_id, anchor.error));
        FitWalk {
            function,
            lookup,
            forward_start: (anchor.to_id, to_phase_no, to_lap),
            backward_start: (anchor.from_id, from_phase_no, from_lap),
            placed,
            matched,
            visited_anchors,
        }
    }

    /// Walk forward from the anchor's target activation along `self.function`.
    pub(super) fn extend_forward(&mut self) {
        self.walk_direction(self.forward_start, true);
    }

    /// Walk backward from the anchor's source activation along `self.function`.
    pub(super) fn extend_backward(&mut self) {
        self.walk_direction(self.backward_start, false);
    }

    /// Whether the walk matched strictly more than half of `self.function`'s relations (`> k / 2`).
    pub(super) fn has_strict_majority(&self) -> bool {
        self.matched.len() > self.function.relations.len() / 2
    }

    /// Consume the walk and return canonically ordered `(covers, matched_edges)` with `min_lap` normalized to `0`.
    pub(super) fn into_covers_and_edges(
        mut self,
    ) -> (Vec<(ActivationId, PhaseId, i32)>, Vec<(EdgeId, RelationId, f32)>) {

        // Sort placed phases by `(lap, phase_number)` and shift laps so the earliest lap is 0.
        self.placed.sort_unstable_by_key(|&(order, _, _)| order);
        let min_lap = self.placed.first().map_or(0, |&((lap, _), _, _)| lap);
        let covers = self
            .placed
            .into_iter()
            .map(|((lap, _), activation_id, phase_id)| (activation_id, phase_id, lap - min_lap))
            .collect();

        // Sort matched edges by `(relation_lap, relation_no)` into deterministic relation order.
        self.matched.sort_unstable_by_key(|&(order, _, _, _)| order);
        let matched_edges = self
            .matched
            .into_iter()
            .map(|(_, edge_id, relation_id, error)| (edge_id, relation_id, error))
            .collect();
        (covers, matched_edges)
    }

    /// Step along `self.function` from `start` in `going_forward` direction, placing each best unplaced
    /// neighbor until reaching a thread end, a missing edge, or an already-placed loop phase.
    fn walk_direction(&mut self, mut cur: WalkCursor, going_forward: bool) {

        // Cap steps at `MAX_LAPS * k` (open threads and closed shapes terminate naturally in `<= k - 1` steps).
        let max_steps = MAX_LAPS as usize * self.function.relations.len();
        for _ in 0..max_steps {

            // Ask `Function` for the next relation and target `(phase_number, phase_id, lap)`.
            let Some((relation_no, next_phase_number, next_phase, next_lap)) =
                self.function.step_phase_position(cur.1, cur.2, going_forward)
            else {
                break;
            };

            // Stop if this `(relation_lap, relation_no)` was already matched earlier in the walk.
            let relation_lap = if going_forward { cur.2 } else { next_lap };
            if self.has_matched_relation(relation_lap, relation_no) { break; }

            // If `(next_lap, next_phase_number)` is already placed (e.g. a closed square wrapping back to phase 0),
            // check for the direct closing edge connecting `cur` back to it and stop walking.
            if let Some(existing_id) = self.placed_activation(next_lap, next_phase_number) {
                self.record_closing_edge(cur.0, existing_id, going_forward, relation_no, relation_lap);
                break;
            }

            // Otherwise pick the lowest-error matching edge to an unplaced neighbor and advance onto it.
            let Some((edge_id, next_id, relation_id, error)) =
                self.lookup.best_step(cur.0, relation_no as u16, going_forward, &self.placed)
            else {
                break;
            };
            let from_id = if going_forward { cur.0 } else { next_id };
            self.placed.push(((next_lap, next_phase_number), next_id, next_phase));
            self.record_match(relation_lap, relation_no, edge_id, relation_id, from_id, error);
            cur = (next_id, next_phase_number, next_lap);
        }
    }

    /// Whether `(relation_lap, relation_no)` has already been matched during this walk.
    fn has_matched_relation(&self, relation_lap: i32, relation_no: usize) -> bool {
        self.matched.iter().any(|&(key, _, _, _)| key == (relation_lap, relation_no))
    }

    /// Return the `ActivationId` already placed at `(lap, phase_number)`, if any.
    fn placed_activation(&self, lap: i32, phase_number: usize) -> Option<ActivationId> {
        self.placed
            .iter()
            .find(|&&(key, _, _)| key == (lap, phase_number))
            .map(|&(_, activation_id, _)| activation_id)
    }

    /// Check if a direct board edge connects `cur_id` back to an already-placed phase `existing_id`
    /// (closing a loop such as the last side of a closed shape) and record it if present.
    fn record_closing_edge(
        &mut self,
        cur_id: ActivationId,
        existing_id: ActivationId,
        going_forward: bool,
        relation_no: usize,
        relation_lap: i32,
    ) {

        // Orient `(from_id, to_id)` along the relation's source -> target direction.
        let (from_id, to_id) = if going_forward { (cur_id, existing_id) } else { (existing_id, cur_id) };

        // Record the lowest-error closing edge between `from_id` and `to_id` if one exists on the board.
        if let Some((edge_id, relation_id, error)) = self.lookup.best_between(from_id, to_id, relation_no as u16) {
            self.record_match(relation_lap, relation_no, edge_id, relation_id, from_id, error);
        }
    }

    /// Record a matched relation edge in `self.matched` and mark its anchor visited to avoid re-walking it.
    fn record_match(
        &mut self,
        relation_lap: i32,
        relation_no: usize,
        edge_id: EdgeId,
        relation_id: RelationId,
        from_id: ActivationId,
        error: f32,
    ) {
        self.matched.push(((relation_lap, relation_no), edge_id, relation_id, error));
        self.visited_anchors.insert((edge_id, relation_no as u16, from_id));
    }
}
