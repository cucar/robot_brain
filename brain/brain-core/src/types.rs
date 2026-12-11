/// Plain shared types for the UCAR machine (docs/algorithm.md): ids, constants, enums and data-only structs.
///
/// The value classes that carry methods live in `core/`.

use serde::{Deserialize, Serialize};

use crate::core::{Axes, Position};

pub type NeuronId = u32;
pub type ActivationId = u64;
pub type EdgeId = u64;
pub type PhaseId = u32;
pub type RelId = u32;
pub type RowSeq = u64;
pub type DimensionId = u32;
pub type ChannelId = u32;
pub type FrameNumber = i64;

/// Safety guards against runaway loops and default board window size.
pub const MAX_LAPS: u32 = 4096;
pub const MAX_CALL_DEPTH: usize = 256;
pub const MAX_WAVES: usize = 512;
pub const DEFAULT_T: i32 = 10;

/// The three kinds the neighborhood policy distinguishes (D50).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum NeuronKind {
    Event = 0,
    Action = 1,
    Inter = 2,
}

/// A neuron dimension: an event or action alphabet of one channel (D1).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NeuronDim {
    pub id: DimensionId,
    pub name: String,
    pub channel: ChannelId,
    pub kind: NeuronKind,
    pub resolution: u32,
    /// Id of the base neuron for bucket 0; bucket `b` is `first + b`.
    pub first: NeuronId,
}

/// An activation dimension: an axis with its radius and its board window size (D1, D9, R4).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ActivationDim {
    pub name: String,
    pub radius: i32,
    /// size (number of points) along this axis: `T` frames for time, the extent for a spatial axis.
    /// `0` on a spatial axis declares no bound. board window size in one dimension.
    #[serde(default)]
    pub size: i32,
}

/// A channel: its neuron dimensions and the axes it is laid out over (D3).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Channel {
    pub id: ChannelId,
    pub name: String,
    pub event: Option<DimensionId>,
    pub action: Option<DimensionId>,
    pub axes: Axes,
}

/// What an action dimension outputs when every candidate is negative (D51).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum ActionPolicy {
    LeastBad,
    Nothing,
}

/// A reward as the world reports it (D35).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Reward {
    pub reward: f64,
    /// Action channels it pays; empty means every channel.
    pub channels: Vec<ChannelId>,
    /// Span of frames, counted back from the arriving frame; 0 means the temporal board window `T`.
    pub frames: u32,
}

/// One symbol reported by the world in a frame (§2.3).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Input {
    pub dim: DimensionId,
    pub bucket: u32,
    pub pos: Position,
}

/// Abstract neuron state in an `EdgeSnapshot` or `FuncRelation` stack (D34).
/// Base activations have `phase_id == 0, lap == 0`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord, Serialize, Deserialize)]
pub struct NeuronState {
    pub neuron_id: NeuronId,
    pub phase_id: PhaseId,
    pub lap: u32,
}
