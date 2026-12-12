/// Plain data carried by the board.

use serde::{Deserialize, Serialize};

use crate::core::EdgeSnapshot;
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

/// One frame retained on the board for listing and reward attribution.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Frame {
    pub no: FrameNumber,
    /// Strong (world-reported) event activations admitted on this frame.
    pub events: Vec<ActivationId>,
    /// Strong (world-reported) action activations that ran on this frame.
    pub actions: Vec<ActivationId>,
    /// Weak (inferred/predicted) event activations admitted from the previous frame.
    pub inferred_events: Vec<ActivationId>,
    /// Weak (inferred/predicted) action activations admitted from the previous frame.
    pub inferred_actions: Vec<ActivationId>,
    /// Interneuron Calls filed under this frame (whose tip stands here, or carried forward).
    pub calls: Vec<ActivationId>,
    pub rewards: Vec<Reward>,
}
