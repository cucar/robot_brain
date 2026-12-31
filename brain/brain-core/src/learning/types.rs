/// Plain data used during learning (`Remember`, `Update`, and `Create`).

use rustc_hash::{FxHashMap, FxHashSet};

use crate::core::Offset;
use crate::dictionary::{Function, Relation};
use crate::storage::{FunctionIndexUpdate, LeaveCandidate, SplitCandidate};
use crate::types::{EdgeId, NeuronId, NeuronState, ObservationId, PhaseId, RelationId};

/// Precomputed positive-gain `Join` scan for one recognized open-thread interneuron from `Remember`,
/// carrying its `old_def` and depth-1 `direct_used_by` parents so commit needs zero extra reads.
pub(crate) struct JoinNeuronScan {
    pub(crate) interneuron_id: NeuronId,
    pub(crate) old_def: Function,
    pub(crate) direct_used_by: Vec<NeuronId>,
    pub(crate) scored_candidates: Vec<(JoinCandidate, f32)>,
}

/// Local structural review collected for one interneuron during Step 2 (`Remember`), exposing
/// all four `Update` candidate types explicitly.
pub(crate) struct FunctionReview {
    pub(crate) interneuron_id: NeuronId,
    /// Relations eligible to drop (`Leave`: sole relation, open-thread ends, or all cycle relations).
    pub(crate) leave_candidates: Vec<LeaveCandidate>,
    /// Open thread (`K >= 3`) eligible to cut an interior relation (`Cut-Split`).
    pub(crate) split_candidate: Option<SplitCandidate>,
    /// Sole top-level covering parent if 100% of this neuron's history is covered by it (`Inline-Merge`).
    pub(crate) merge_parent: Option<NeuronId>,
    /// Positive-gain thread extensions for recognized open threads (`Join`).
    pub(crate) join_scan: Option<JoinNeuronScan>,
}

/// One deduplicated child co-occurrence query routed across `top_a` and `top_b` during `gather_evidence`.
pub(crate) struct PendingSupportQuery {
    pub(crate) review_index: usize,
    pub(crate) forward: Relation,
    pub(crate) reversed: Relation,
    pub(crate) owner_id: Option<NeuronId>,
    pub(crate) min_support: f32,
    pub(crate) measure_uncovered: bool,
    pub(crate) leave_index: Option<usize>,
    pub(crate) split_relation_index: Option<usize>,
}

/// Cross-neuron evidence gathered in Step 3 (`gather_evidence`), aligned 1-to-1 with `Vec<FunctionReview>`.
pub(crate) struct UpdateEvidence {
    pub(crate) leave_has_support: Vec<Vec<bool>>,
    pub(crate) leave_side_support: Vec<Vec<f32>>,
    pub(crate) split_uncovered: Vec<Vec<f32>>,
    pub(crate) split_has_support: Vec<Vec<bool>>,
    /// Depth-2 `used_by` expansion piggybacked for `Join` candidates' direct parents.
    pub(crate) join_depth2_used_by: FxHashMap<NeuronId, Vec<NeuronId>>,
    /// Piggybacked `function_index` hits keyed by `(review_index, candidate_index)`.
    pub(crate) join_index_hits: FxHashMap<(usize, usize), Vec<NeuronId>>,
}

/// Prepared `Inline-Merge` splice parameters validated before commit.
pub(crate) struct PreparedInlineMerge {
    pub(crate) child_id: NeuronId,
    pub(crate) parent_id: NeuronId,
    pub(crate) parent_child_phase: PhaseId,
    pub(crate) child_to_parent_phase: FxHashMap<PhaseId, PhaseId>,
    pub(crate) tip_phase: PhaseId,
    pub(crate) merged_def: Function,
    pub(crate) new_next_phase_id: PhaseId,
    pub(crate) new_next_relation_id: RelationId,
    pub(crate) remapped_child_inners: Vec<Vec<(RelationId, f32)>>,
    pub(crate) higher_parents: Vec<NeuronId>,
    pub(crate) raw_index_updates: Vec<(NeuronId, FunctionIndexUpdate)>,
}

/// Candidate relation proposed by Thread `Join`.
#[derive(Clone)]
pub(crate) struct JoinCandidate {
    /// Oriented along the thread: `back -> new` (or `back -> front`), or `new -> front`.
    pub(crate) relation: Relation,
    pub(crate) at_back: bool,
    pub(crate) closes_cycle: bool,
    pub(crate) is_absorbed: bool,
    /// For external outside edges, the far top neuron ID checked against `used_by` ancestors.
    pub(crate) external_neighbor_id: Option<NeuronId>,
}

/// Precomputed observation eligibility for scoring `Join` candidates on one interneuron.
pub(crate) struct JoinEligibility {
    /// Total observations in `history` where the front relation already existed in `inner`.
    pub(crate) front_total: usize,
    /// Total observations in `history` where the back relation already existed in `inner`.
    pub(crate) back_total: usize,
    /// Total observations in `history` where both front and back relations already existed in `inner`.
    pub(crate) both_total: usize,
    /// Count of uncovered observations where both front and back relations existed in `inner`.
    pub(crate) both_uncovered_count: usize,
    /// Uncovered (`covered_by == None`) observations eligible to match a front `Join` candidate.
    pub(crate) front_uncovered: FxHashSet<ObservationId>,
    /// Uncovered (`covered_by == None`) observations eligible to match a back `Join` candidate.
    pub(crate) back_uncovered: FxHashSet<ObservationId>,
}

/// Thread end context and O(1) deduplication state used while collecting `Join` candidates.
pub(crate) struct JoinCollectionContext<'a> {
    pub(crate) interneuron_id: NeuronId,
    pub(crate) definition: &'a Function,
    pub(crate) front_phase: PhaseId,
    pub(crate) back_phase: PhaseId,
    pub(crate) front_neuron_id: NeuronId,
    pub(crate) back_neuron_id: NeuronId,
    pub(crate) front_top_frame: NeuronState,
    pub(crate) back_top_frame: NeuronState,
    pub(crate) thread_offset_sum: Offset,
    pub(crate) allow_front: bool,
    pub(crate) allow_back: bool,
    pub(crate) seen_keys: FxHashSet<(bool, bool, bool, Relation)>,
    pub(crate) candidates: Vec<JoinCandidate>,
}

/// Standing uncovered strong board edges grouped by their structural `(a_stack, b_stack, offset)` signature
/// as a candidate new 1-relation function during Step 4 (`Create`).
pub(crate) struct CandidatePattern {
    pub(crate) relation: Relation,
    pub(crate) edge_ids: Vec<EdgeId>,
    pub(crate) same_channel: bool,
}

/// Child co-occurrence & uniqueness-index evidence collected for one `CandidatePattern` during `Create`.
#[derive(Clone, Default)]
pub(crate) struct CreatePatternEvidence {
    pub(crate) support: Option<f32>,
    pub(crate) index_hits: Vec<NeuronId>,
    pub(crate) stripped_self_dup: bool,
}
