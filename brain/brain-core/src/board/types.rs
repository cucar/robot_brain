/// Plain data carried by the board.

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use crate::core::{EdgeSnapshot, Position};
use crate::types::*;

/// What extending a live Call in place did to the edges around it (D34, D55).
#[derive(Clone, Debug, Default)]
pub struct LiveExtension {
    /// The Call standing on the apex over the extended Call (the extended Call itself when uncovered).
    pub apex: ActivationId,
    /// The Calls covering the extended Call, nearest first.
    pub covering: Vec<ActivationId>,
    /// Edges now inside the extended Call, each stack cut at that Call.
    pub absorbed: Vec<EdgeSnapshot>,
    /// Edges now inside a Call covering the extended Call, each with the Call that absorbed it.
    pub ancestor_absorbed: Vec<(ActivationId, EdgeSnapshot)>,
    /// Already-activated `(edge_id, act_id)` pairs whose live observations must take the lifted edge.
    pub lifted_peers: Vec<(EdgeId, ActivationId)>,
}

/// Per-frame record retained on the board for listing and reward attribution.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FrameRec {
    pub no: FrameNumber,
    pub acts: Vec<ActivationId>,
    pub base_acts: Vec<ActivationId>,
    pub rewards: Vec<Reward>,
    pub actions_ran: Vec<(ChannelId, ActivationId)>,
}

/// Spatial bucket for O(1) radius-1 base neighbor lookup per `(FrameNumber, Axes)`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct AxesBucket {
    /// If `axes.space().is_empty()`, all acts sit under `Position::zero()`;
    /// otherwise keyed by `pos.spatial_only()`.
    pub(crate) by_spatial: FxHashMap<Position, Vec<ActivationId>>,
}
