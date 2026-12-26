/// Plain data used during learning (`Update` and `Create`).

use rustc_hash::FxHashSet;

use crate::core::Offset;
use crate::dictionary::{Function, Relation};
use crate::types::{EdgeId, NeuronId, NeuronState, ObservationId, PhaseId};

/// Candidate relation proposed by learning's Thread `Join`.
#[derive(Clone)]
pub(crate) struct JoinCandidate {
    /// Oriented along the thread: `back -> new` (or `back -> front`), or `new -> front`.
    pub(crate) relation: Relation,
    pub(crate) at_back: bool,
    pub(crate) closes_cycle: bool,
    pub(crate) is_absorbed: bool,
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

/// Thread endpoint context and O(1) deduplication state used while collecting `Join` candidates.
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
    pub(crate) allow_absorbed: bool,
    pub(crate) ancestor_neuron_ids: FxHashSet<NeuronId>,
    pub(crate) seen_keys: FxHashSet<(bool, bool, Relation)>,
    pub(crate) candidates: Vec<JoinCandidate>,
}

/// Standing active edges that share one exact structural relation, grouped by learning's `Create`.
pub(crate) struct Group {
    pub(crate) relation: Relation,
    pub(crate) edge_ids: Vec<EdgeId>,
    pub(crate) same_channel: bool,
}

/// Evaluation outcome for one candidate `Group` inside a `Create` wave iteration.
pub(crate) enum WaveGroupOutcome {
    /// Group can never qualify again during the rest of this wave (prune permanently).
    Disqualified,
    /// Group did not beat the current iteration winner, but may still qualify on a later iteration.
    Skip,
    /// Group beats the current iteration winner with this exact uncovered support.
    Support(f32),
}
