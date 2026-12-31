/// Plain data used during learning (`Update` and `Create`).

use rustc_hash::{FxHashMap, FxHashSet};

use crate::core::Offset;
use crate::dictionary::{Function, Relation};
use crate::storage::{CutSplitNeuronCheck, LeaveRelationCheck};
use crate::types::{EdgeId, NeuronId, NeuronState, ObservationId, PhaseId};

/// Precomputed positive-gain `Join` scan for one recognized open-thread interneuron from Hop 1,
/// carrying its `old_def` and depth-1 `direct_used_by` parents so commit needs zero extra reads.
pub(crate) struct JoinNeuronScan {
    pub(crate) interneuron_id: NeuronId,
    pub(crate) old_def: Function,
    pub(crate) direct_used_by: Vec<NeuronId>,
    pub(crate) scored_candidates: Vec<(JoinCandidate, f32)>,
}

/// All local `update_functions` checks collected from one candidate interneuron in Hop 1.
pub(crate) struct CandidateUpdateScan {
    pub(crate) candidate_offset: usize,
    pub(crate) interneuron_id: NeuronId,
    pub(crate) leave_checks: Vec<LeaveRelationCheck>,
    pub(crate) cut_split_check: Option<CutSplitNeuronCheck>,
    pub(crate) inline_merge_parent: Option<NeuronId>,
    pub(crate) join_scan: Option<JoinNeuronScan>,
}

/// One deduplicated support query routed across `top_a` and `top_b` during Learn Op 1 or fallback Op 2.
pub(crate) struct PendingUpdateSupport {
    pub(crate) forward: Relation,
    pub(crate) reversed: Relation,
    pub(crate) owner_id: Option<NeuronId>,
    pub(crate) min_support: f32,
    pub(crate) measure_uncovered: bool,
    pub(crate) ready_candidate_index: usize,
    pub(crate) leave_check_index: Option<usize>,
    pub(crate) cut_split_flat_index: Option<usize>,
}

/// Precomputed per-candidate support arrays collected inside Learn Op 1 for a pre-scanned candidate.
pub(crate) struct ReadySupportBuffer {
    pub(crate) leave_has_support: Vec<bool>,
    pub(crate) leave_side_support: Vec<f32>,
    pub(crate) cut_split_uncovered: Vec<f32>,
    pub(crate) cut_split_has_support: Vec<bool>,
}

/// Pre-fetched Wave-1 `Create` support & uniqueness-index result for one standing edge group.
#[derive(Clone, Default)]
pub(crate) struct CreateGroupReadResult {
    pub(crate) support: Option<f32>,
    pub(crate) index_hits: Vec<NeuronId>,
    pub(crate) stripped_self_dup: bool,
}

/// Consolidated 2-op precomputed plan covering all four `update_functions` passes plus `Create` Wave 1.
pub(crate) struct UpdateScanPlan {
    pub(crate) candidates: Vec<NeuronId>,
    pub(crate) leave_checks: Vec<LeaveRelationCheck>,
    pub(crate) leave_has_support: Vec<bool>,
    pub(crate) leave_side_support: Vec<f32>,
    pub(crate) cut_split_checks: Vec<CutSplitNeuronCheck>,
    pub(crate) cut_split_uncovered: Vec<f32>,
    pub(crate) cut_split_has_support: Vec<bool>,
    pub(crate) inline_merge_candidates: Vec<(usize, NeuronId, NeuronId)>,
    pub(crate) join_scans: Vec<JoinNeuronScan>,
    /// Depth-2 `used_by` expansion piggybacked onto Op 2 for `Join` candidates' direct parents.
    pub(crate) join_depth2_used_by: FxHashMap<NeuronId, Vec<NeuronId>>,
    /// Piggybacked `function_index` hits for `(join_scan_idx, candidate_idx)` from Op 2.
    pub(crate) join_index_hits: FxHashMap<(usize, usize), Vec<NeuronId>>,
    /// Pre-fetched `Create` Wave-1 results aligned with `wave1_create_groups` (valid when `Update` didn't mutate).
    pub(crate) create_wave1_results: Vec<CreateGroupReadResult>,
}

/// Candidate relation proposed by learning's Thread `Join`.
#[derive(Clone)]
pub(crate) struct JoinCandidate {
    /// Oriented along the thread: `back -> new` (or `back -> front`), or `new -> front`.
    pub(crate) relation: Relation,
    pub(crate) at_back: bool,
    pub(crate) closes_cycle: bool,
    pub(crate) is_absorbed: bool,
    /// For external outside edges, the far top neuron ID checked against `used_by` ancestors after Hop 1.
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

/// Standing active edges that share one exact structural relation, grouped by learning's `Create`.
pub(crate) struct Group {
    pub(crate) relation: Relation,
    pub(crate) edge_ids: Vec<EdgeId>,
    pub(crate) same_channel: bool,
}
