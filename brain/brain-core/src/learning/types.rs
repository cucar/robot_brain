/// Plain data used during learning (`Update` and `Create`).

use rustc_hash::FxHashSet;

use crate::dictionary::FuncRelation;
use crate::types::ObservationId;

/// Candidate relation proposed by learning's Thread `Join`.
#[derive(Clone)]
pub(crate) struct JoinCandidate {
    /// Oriented along the thread: `back -> new` (or `back -> front`), or `new -> front`.
    pub(crate) relation: FuncRelation,
    pub(crate) at_back: bool,
    pub(crate) closes_cycle: bool,
    pub(crate) is_absorbed: bool,
}

/// Precomputed observation eligibility for scoring outside `Join` candidates on one interneuron.
pub(crate) struct JoinEligibility {
    /// Total observations in `history` where the front relation already existed in `inner`.
    pub(crate) front_total: usize,
    /// Total observations in `history` where the back relation already existed in `inner`.
    pub(crate) back_total: usize,
    /// Uncovered (`covered_by == None`) observations eligible to match a front `Join` candidate.
    pub(crate) front_uncovered: FxHashSet<ObservationId>,
    /// Uncovered (`covered_by == None`) observations eligible to match a back `Join` candidate.
    pub(crate) back_uncovered: FxHashSet<ObservationId>,
}

/// Standing active edges that share one exact structural relation, grouped by learning's `Create`.
pub(crate) struct Group {
    pub(crate) relation: FuncRelation,
    pub(crate) standing_count: usize,
    pub(crate) same_channel: bool,
}
