/// Plain data used during learning (`Update` and `Create`).

use rustc_hash::FxHashSet;

use crate::core::Offset;
use crate::dictionary::{Function, Relation};
use crate::storage::{CutSplitNeuronCheck, LeaveRelationCheck};
use crate::types::{EdgeId, NeuronId, NeuronState, ObservationId, PhaseId};

/// All local `update_functions` checks collected from one candidate interneuron in Hop 1.
pub(crate) struct CandidateUpdateScan {
    pub(crate) candidate_offset: usize,
    pub(crate) interneuron_id: NeuronId,
    pub(crate) leave_checks: Vec<LeaveRelationCheck>,
    pub(crate) cut_split_check: Option<CutSplitNeuronCheck>,
    pub(crate) inline_merge_parent: Option<NeuronId>,
    pub(crate) join_candidates: Vec<(JoinCandidate, f32)>,
}

/// One deduplicated support query routed across `top_a` and `top_b` during `update_functions` Hop 2.
pub(crate) struct PendingUpdateSupport {
    pub(crate) forward: Relation,
    pub(crate) reversed: Relation,
    pub(crate) owner_id: Option<NeuronId>,
    pub(crate) min_support: f32,
    pub(crate) measure_uncovered: bool,
    pub(crate) leave_check_index: Option<usize>,
    pub(crate) cut_split_flat_index: Option<usize>,
}

/// Consolidated 2-hop precomputed plan covering all four `update_functions` passes on the common path.
pub(crate) struct UpdateScanPlan {
    pub(crate) leave_checks: Vec<LeaveRelationCheck>,
    pub(crate) leave_has_support: Vec<bool>,
    pub(crate) cut_split_checks: Vec<CutSplitNeuronCheck>,
    pub(crate) cut_split_uncovered: Vec<f32>,
    pub(crate) cut_split_has_support: Vec<bool>,
    pub(crate) inline_merge_candidates: Vec<(usize, NeuronId, NeuronId)>,
    pub(crate) join_candidates: Vec<(NeuronId, Vec<(JoinCandidate, f32)>)>,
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
