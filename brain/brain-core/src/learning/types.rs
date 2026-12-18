/// Plain data used during learning (`Update` and `Create`).

use crate::dictionary::FuncRelation;

/// Candidate relation proposed by learning's Thread `Join`.
#[derive(Clone)]
pub(crate) struct JoinCand {
    /// Oriented along the thread: `back -> new` (or `back -> front`), or `new -> front`.
    pub(crate) relation: FuncRelation,
    pub(crate) at_back: bool,
    pub(crate) closes_cycle: bool,
    pub(crate) is_absorbed: bool,
}

/// Standing active edges that share one exact structural relation, grouped by learning's `Create`.
pub(crate) struct Group {
    pub(crate) relation: FuncRelation,
    pub(crate) standing_count: usize,
    pub(crate) same_channel: bool,
}
