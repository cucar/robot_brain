/// Plain data held by, or handed to, a neuron.

use rustc_hash::{FxHashMap, FxHashSet};

use crate::core::{EdgeSnapshot, Offset};
use crate::dictionary::Relation;
use crate::storage::ConsequenceTarget;
use crate::types::*;

/// One apex consequence recorded on an `Observation` within the board window.
#[derive(Clone, Debug, PartialEq)]
pub struct Consequence {
    /// Phase of the recording neuron at the stance point (`0` for base).
    pub holder_phase: PhaseId,
    pub target: ConsequenceTarget,
    /// Signed offset from the stance position to the target (`1 <= offset_t <= T`).
    pub offset: Offset,
    /// Frame the target stood in, so a later reward share finds the occurrence it pays.
    pub frame: FrameNumber,
    /// Total reward share accumulated for this occurrence (`0.0` for events and for silence).
    pub reward: f64,
}

/// One observation of a neuron's `H`-bounded history ring: strictly 1 per activation/Call.
#[derive(Clone, Debug)]
pub struct Observation {
    pub id: ObservationId,
    pub activation_id: ActivationId,
    pub phase: PhaseId,
    /// Parent interneuron that covered this activation (`None` if standalone).
    pub covered_by: Option<NeuronId>,
    /// Outside active edges touching this activation (oriented outward: `end_a.top.neuron == self.id`).
    pub edges: Vec<EdgeSnapshot>,
    /// Calls only: active edges whose both ends were covered by this Call (removed from board).
    pub absorbed: Vec<EdgeSnapshot>,
    /// Calls only: inside relations of this neuron keyed by permanent local `RelationId` -> hit score (`1-err` / `0.0`).
    /// Multi-lap Calls append additional hit entries for the same `RelationId` as laps accumulate.
    pub inner: Vec<(RelationId, f32)>,
    /// Apex consequences observed on the frames after this activation, permitted by the `future` policy.
    pub rewards: Vec<Consequence>,
}

/// One update to the recorded consequences of a live observation.
#[derive(Clone, Debug)]
pub enum ConsequenceWrite {
    /// A new occurrence, carrying the reward share of the frame the target stood in.
    Record { observation_id: ObservationId, consequence: Consequence },
    /// An earlier-frame reward share, added into what the stance already recorded for `frame`.
    /// `target` of `None` pays every consequence recorded there that names a neuron.
    Share {
        observation_id: ObservationId,
        holder_phase: PhaseId,
        offset_t: i32,
        frame: FrameNumber,
        target: Option<NeuronId>,
        reward: f64,
    },
}

/// Fixed neuron metadata (`alive` flips to `false` on decommissioning; `has_function` tracks non-empty `Function`).
#[derive(Clone, Debug)]
pub struct NeuronFacts {
    pub kind: NeuronKind,
    pub neuron_dimension: Option<NeuronDimensionId>,
    pub bucket: u32,
    pub channel: Option<ChannelId>,
    pub alive: bool,
    pub has_function: bool,
}

/// One per-neuron observation update produced by frame admission and recognition on `Board`.
#[derive(Clone, Debug)]
pub enum RecognitionOp {
    /// Open a new base or Call observation on its owning neuron directly under its final `covered_by`.
    /// When `is_call` is true, missing inner relations are filled locally before applying `extended_hits`.
    OpenObservation {
        activation_id: ActivationId,
        phase_id: PhaseId,
        covered_by: Option<NeuronId>,
        edges: Vec<EdgeSnapshot>,
        absorbed: Vec<EdgeSnapshot>,
        matched_hits: Vec<(RelationId, f32)>,
        extended_hits: Vec<(RelationId, f32)>,
        is_call: bool,
    },
    /// Append inner hits, absorbed edges, and consumed-edge drops onto an existing Call observation.
    ExtendCall {
        observation_id: ObservationId,
        inner: Vec<(RelationId, f32)>,
        absorbed: Vec<EdgeSnapshot>,
        consumed_edge_ids: Vec<EdgeId>,
    },
    /// Mark a covered child's existing observation as covered by `covering_interneuron_id`.
    MarkCovered {
        observation_id: ObservationId,
        covering_interneuron_id: NeuronId,
    },
    /// Attach or update a lifted or newly arrived outside edge snapshot on an existing peer observation.
    UpdatePeerEdge {
        observation_id: ObservationId,
        edge: EdgeSnapshot,
    },
}

/// One relation evaluated locally on its owning interneuron as a `Leave` candidate during `Remember`.
#[derive(Clone, Debug)]
pub struct LeaveCandidate {
    pub interneuron_id: NeuronId,
    pub relation_no: usize,
    pub relation: Relation,
    pub worth: f32,
    pub fails_worth: bool,
    pub min_support: f32,
}

/// One open-thread interneuron (`K >= 3`) collected locally as a `Cut-Split` candidate during `Remember`.
#[derive(Clone, Debug)]
pub struct SplitCandidate {
    pub interneuron_id: NeuronId,
    pub relations: Vec<Relation>,
    pub phases: Vec<PhaseId>,
    /// Precomputed `misses_paid` for each interior relation `1..(K - 1)`.
    pub interior_misses: Vec<f32>,
}

/// One oriented co-occurrence query routed to `relation.top_a` during `Update::gather_evidence`.
#[derive(Clone, Copy, Debug)]
pub struct UpdateSupportQuery<'a> {
    pub query_id: usize,
    pub relation: &'a Relation,
    /// Owner interneuron for `>= min_support` check (`None` when only uncovered support is needed).
    pub owner_id: Option<NeuronId>,
    /// Minimum support threshold for `has_relation_support` (`2.0` or `3.0`; ignored when `owner_id` is `None`).
    pub min_support: f32,
    /// Whether to also measure exact uncovered (`covered_by == None`) support (for `Cut-Split`).
    pub measure_uncovered: bool,
}

/// Summary of function edits, new allocations, board matches, and retirements from `Update`.
#[derive(Clone, Debug, Default)]
pub struct FunctionEditEffects {
    pub mutated: Vec<NeuronId>,
    pub retired: Vec<NeuronId>,
    pub added: usize,
    pub function_matches: Vec<FunctionMatches>,
    pub inline_merges: Vec<InlineMergeEvent>,
    pub extended_interneurons: Vec<NeuronId>,
}

/// Board-facing splice metadata emitted when `Update` completes one `Inline-Merge`.
#[derive(Clone, Debug)]
pub struct InlineMergeEvent {
    pub child_id: NeuronId,
    pub parent_id: NeuronId,
    pub parent_child_phase: PhaseId,
    pub child_to_parent_phase: FxHashMap<PhaseId, PhaseId>,
    pub tip_phase: PhaseId,
    pub mutated_higher_parents: Vec<NeuronId>,
    pub function_matches: Vec<FunctionMatches>,
}

/// Summary of one `Thalamus::decommission_neurons` batch pass.
#[derive(Clone, Debug, Default)]
pub struct DecommissionOutcome {
    pub deferred: Vec<NeuronId>,
    pub decommissioned: usize,
    pub cascaded_retired: usize,
    pub index_updates: Vec<(NeuronId, Vec<FunctionIndexUpdate>)>,
}

/// One lazy history rewrite entry appended to `Thalamus.history_ledger` so neurons catch up
/// on their next visit without global broadcasts.
#[derive(Clone, Debug)]
pub enum HistoryRewrite {
    /// Scrub decommissioned neuron IDs from `history` (`covered_by`, `edges`, `absorbed`, `rewards`).
    DropDeadNeurons {
        dead_ids: FxHashSet<NeuronId>,
        dead_list: Vec<NeuronId>,
    },
    /// Rewrite `Cut-Split` stack frames `(from_neuron, old_phase) -> (to_neuron, new_phase)`.
    ReassignPhases {
        from_neuron: NeuronId,
        to_neuron: NeuronId,
        phase_map: FxHashMap<PhaseId, PhaseId>,
    },
    /// Rewrite `Inline-Merge` stack frames and consequence entries for `child_id -> parent_id`.
    SpliceChildIntoParent {
        child_id: NeuronId,
        parent_id: NeuronId,
        parent_child_phase: PhaseId,
        child_to_parent_phase: FxHashMap<PhaseId, PhaseId>,
        tip_phase: PhaseId,
    },
}

/// One lookup-index (`function_index` / `used_by`) update applied in batch via `Thalamus::dispatch`.
#[derive(Clone, Debug)]
pub enum FunctionIndexUpdate {
    /// Remove all `function_index` and `used_by` entries referencing `interneuron_id`.
    ClearFor(NeuronId),
    /// Register `(neighbor_id, offset) -> interneuron_id` in `function_index`.
    AddFunctionIndex {
        neighbor_id: NeuronId,
        offset: Offset,
        interneuron_id: NeuronId,
    },
    /// Register `(interneuron_id, depth)` in `used_by`.
    AddUsedBy {
        interneuron_id: NeuronId,
        depth: u32,
    },
}

/// One end-of-frame inference query routed to a voting activation's neuron with its live board neighbors.
#[derive(Clone, Debug)]
pub struct InferQuery {
    pub neuron_id: NeuronId,
    pub phase_id: PhaseId,
    pub offset_t: i32,
    pub covered_by: Option<NeuronId>,
    pub neighbors: Vec<(NeuronId, Offset)>,
}
