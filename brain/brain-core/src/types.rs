/// Plain shared types for the UCAR machine (docs/algorithm.md): ids, constants, enums and data-only structs.
///
/// The value classes that carry methods live in `core/`.

use std::sync::Arc;

use crate::core::{ActivationDimensions, Position};
use crate::dictionary::Function;

pub type NeuronId = u32;
pub type ActivationId = u64;
pub type EdgeId = u64;
pub type FitId = u64;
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
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum NeuronKind {
    Event = 0,
    Action = 1,
    Inter = 2,
}

/// A neuron dimension: an event or action alphabet of one channel.
#[derive(Clone, Debug)]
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
#[derive(Clone, Debug)]
pub struct ActivationDimension {
    pub name: String,
    pub radius: i32,
    /// Size (number of points, `>= 1`) along this activation dimension: `T` frames for time, the extent for a spatial one.
    pub size: i32,
}

/// A channel: its neuron dimensions and the activation dimensions it is laid out over.
#[derive(Clone, Debug)]
pub struct Channel {
    pub id: ChannelId,
    pub name: String,
    pub event: Option<NeuronDimensionId>,
    pub action: Option<NeuronDimensionId>,
    pub activation_dimensions: ActivationDimensions,
}

/// What an action dimension outputs when every candidate is negative.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ActionPolicy {
    LeastBad,
    Nothing,
}

/// A reward as the world reports it.
#[derive(Clone, Debug)]
pub struct Reward {
    pub reward: f64,
    /// Action channels it pays; empty means every channel.
    pub channels: Vec<ChannelId>,
    /// Span of frames, counted back from the arriving frame; 0 means the temporal board window `T`.
    pub frames: u32,
}

/// One symbol reported by the world in a frame.
#[derive(Clone, Debug)]
pub struct Input {
    pub neuron_dimension: NeuronDimensionId,
    pub bucket: u32,
    pub pos: Position,
}

/// Abstract neuron state in an `EdgeSnapshot` or `Relation` stack.
/// Base activations have `phase_id == 0, lap == 0`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct NeuronState {
    pub neuron_id: NeuronId,
    pub phase_id: PhaseId,
    pub lap: i32,
}

/// Zero-allocation read-only view of one stack frame as a `(neuron_id, phase_id, lap)` state.
pub trait StackFrame {
    /// Read this stack frame's `(neuron_id, phase_id, lap)` without allocating.
    fn neuron_state(&self) -> NeuronState;
}

impl StackFrame for NeuronState {
    /// Return a copy of this `NeuronState` directly.
    #[inline]
    fn neuron_state(&self) -> NeuronState {
        *self
    }
}

/// One full-stack directed relation match on an active board `Edge`, already oriented `from_id -> to_id`.
#[derive(Clone, Copy, Debug)]
pub struct RelationMatch {
    /// Active board edge that matched.
    pub edge_id: EdgeId,
    /// Top activation matching the relation's source end.
    pub from_id: ActivationId,
    /// Top activation matching the relation's target end.
    pub to_id: ActivationId,
    /// Local `RelationId` within the owning `Function`.
    pub relation_id: RelationId,
    /// 0-based position of this relation in `Function.relations` (`0..relations.len()`).
    pub relation_no: u16,
    /// Stack-alignment error in `[0.0, 0.5)`.
    pub error: f32,
}

/// All full-stack `RelationMatch`es produced for a single interneuron in one batch or stored on `Board`.
/// `function == None` signals that the interneuron's `Function` was emptied and its matches should be cleared.
#[derive(Clone, Debug)]
pub struct FunctionMatches {
    /// Function interneuron owning these matches.
    pub interneuron_id: NeuronId,
    /// Shared `Function` definition of `interneuron_id` (`None` when emptied).
    pub function: Option<Arc<Function>>,
    /// Flat list of directed relation matches on active board edges.
    pub matches: Vec<RelationMatch>,
}
