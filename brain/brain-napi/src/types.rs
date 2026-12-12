/// JS-facing structs: every `#[napi(object)]` the `Brain` class takes or returns.

use napi_derive::napi;

#[napi(object)]
pub struct ActivationDimensionSpec {
    pub name: String,
    pub size: u32,
}

#[napi(object)]
pub struct BrainOptions {
    pub h: Option<u32>,
    pub t: Option<u32>,
    pub activation_dimensions: Option<Vec<ActivationDimensionSpec>>,
    pub policy: Option<String>,
    pub action_policy: Option<String>,
    pub regions: Option<u32>,
    pub columns: Option<u32>,
    pub learning: Option<bool>,
}

#[napi(object)]
pub struct NeuronDimensionSpec {
    pub name: String,
    pub resolution: u32,
}

#[napi(object)]
pub struct ChannelSpec {
    pub name: String,
    pub event: Option<NeuronDimensionSpec>,
    pub action: Option<NeuronDimensionSpec>,
    pub activation_dimensions: Option<Vec<u32>>,
}

#[napi(object)]
pub struct ChannelIds {
    pub channel_id: u32,
    pub event_dim: Option<u32>,
    pub action_dim: Option<u32>,
}

#[napi(object)]
pub struct ChannelOut {
    pub channel_id: u32,
    pub name: String,
    pub event_dim: Option<u32>,
    pub action_dim: Option<u32>,
    pub activation_dimensions: Vec<u32>,
}

#[napi(object)]
pub struct ApexCounts {
    pub calls: u32,
    pub events: u32,
    pub actions: u32,
}

#[napi(object)]
pub struct InputSpec {
    pub dim: u32,
    pub bucket: u32,
    pub position: Option<Vec<i32>>,
}

#[napi(object)]
pub struct RewardSpec {
    pub reward: f64,
    pub channels: Option<Vec<u32>>,
    pub frames: Option<u32>,
}

#[napi(object)]
pub struct OutputSpec {
    pub dim: u32,
    pub bucket: u32,
    pub position: Vec<i32>,
    pub kind: String,
    pub estimate: f64,
    pub share: f64,
    pub voters: u32,
}

#[napi(object)]
pub struct StatsOut {
    pub frame: i64,
    pub levels: u32,
    pub apex_activations: u32,
    pub functions_added: u32,
    pub functions_retired: u32,
    pub voters: u32,
    pub neurons: u32,
    pub functions: u32,
    pub connections: u32,
}

#[napi(object)]
pub struct NeuronOut {
    pub id: u32,
    pub kind: String,
    pub dim: Option<u32>,
    pub bucket: u32,
    pub channel: Option<u32>,
    pub alive: bool,
}

#[napi(object)]
pub struct RelationOut {
    pub from: u32,
    pub to: u32,
    pub offset: Vec<i32>,
    pub diff: Vec<i32>,
}

#[napi(object)]
pub struct FunctionOut {
    pub id: u32,
    pub description: String,
    pub nodes: Vec<u32>,
    pub relations: Vec<RelationOut>,
    pub interneuron: Option<u32>,
    pub is_cycle: bool,
    pub origin: Option<u32>,
}

#[napi(object)]
pub struct PoseOut {
    pub neuron: u32,
    pub from: u32,
    pub to: u32,
    pub laps: u32,
}

#[derive(Clone)]
#[napi(object)]
pub struct ActRefOut {
    pub frame: i64,
    pub index: u32,
}

#[napi(object)]
pub struct BoardRelationOut {
    pub other: ActRefOut,
    pub offset: Vec<i32>,
    pub strength: f64,
}

#[napi(object)]
pub struct ActivationOut {
    pub index: u32,
    pub neuron: u32,
    pub pose: u32,
    pub phase: Option<PoseOut>,
    pub pose_text: String,
    pub numbers: Vec<i32>,
    pub kind: String,
    pub frame: i64,
    pub time: i64,
    pub position: Vec<i32>,
    pub reach: Vec<i32>,
    pub strong: bool,
    pub on_apex: bool,
    pub gone: bool,
    pub level: u32,
    pub covered_at: Option<u32>,
    pub covers: Vec<ActRefOut>,
    pub coverers: Vec<ActRefOut>,
    pub fired_by: Option<u32>,
    pub relations: Vec<BoardRelationOut>,
}

#[napi(object)]
pub struct FrameOut {
    pub frame: i64,
    pub activations: Vec<ActivationOut>,
}
