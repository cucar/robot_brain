/// Plain shared types for the UCAR machine (docs/algorithm.md): ids, constants, enums and data-only structs.
///
/// The value classes that carry methods live in `core/`.

use serde::{Deserialize, Serialize};

use crate::core::{ActivationDimensions, Position};

pub type NeuronId = u32;
pub type ActivationId = u64;
pub type EdgeId = u64;
pub type PhaseId = u32;
pub type RelationId = u32;
pub type ObservationId = u64;
pub type NeuronDimensionId = u32;
pub type ChannelId = u32;
pub type FrameNumber = i64;

/// Safety guards against runaway loops.
pub const MAX_LAPS: u32 = 4096;
pub const MAX_CALL_DEPTH: usize = 256;
pub const MAX_WAVES: usize = 512;

/// Floating-point tolerance used when comparing accumulated match scores and support counts.
pub const FLOAT_EPS: f32 = 1e-6;

/// The three kinds the neighborhood policy distinguishes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum NeuronKind {
    Event = 0,
    Action = 1,
    Inter = 2,
}

/// A neuron dimension: an event or action alphabet of one channel.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NeuronDimension {
    pub id: NeuronDimensionId,
    pub name: String,
    pub channel: ChannelId,
    pub kind: NeuronKind,
    pub resolution: u32,
    /// Id of the base neuron for bucket 0; bucket `b` is `first + b`.
    pub first: NeuronId,
}

/// An activation dimension: a board coordinate dimension with its radius and board size.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ActivationDimension {
    pub name: String,
    pub radius: i32,
    /// Size (number of points, `>= 1`) along this activation dimension: `T` frames for time, the extent for a spatial one.
    #[serde(default)]
    pub size: i32,
}

/// A channel: its neuron dimensions and the activation dimensions it is laid out over.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Channel {
    pub id: ChannelId,
    pub name: String,
    pub event: Option<NeuronDimensionId>,
    pub action: Option<NeuronDimensionId>,
    pub activation_dimensions: ActivationDimensions,
}

/// What an action dimension outputs when every candidate is negative.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum ActionPolicy {
    LeastBad,
    Nothing,
}

/// A reward as the world reports it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Reward {
    pub reward: f64,
    /// Action channels it pays; empty means every channel.
    pub channels: Vec<ChannelId>,
    /// Span of frames, counted back from the arriving frame; 0 means the temporal board window `T`.
    pub frames: u32,
}

/// One symbol reported by the world in a frame.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Input {
    pub neuron_dimension: NeuronDimensionId,
    pub bucket: u32,
    pub pos: Position,
}

/// Abstract neuron state in an `EdgeSnapshot` or `FuncRelation` stack.
/// Base activations have `phase_id == 0, lap == 0`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub struct NeuronState {
    pub neuron_id: NeuronId,
    pub phase_id: PhaseId,
    pub lap: u32,
}
