use std::ops::Deref;

use crate::board::ActivationState;
use crate::core::NeuronStack;
use crate::types::*;

/// Bottom (base) -> top stack of live board `ActivationState`s on an active `Edge`.
#[derive(Clone, Debug, Default)]
pub struct ActivationStack(Vec<ActivationState>);

impl ActivationStack {
    /// Wrap a bottom-to-top vector of `ActivationState` frames into an `ActivationStack`.
    #[inline]
    pub fn new(frames: Vec<ActivationState>) -> Self {
        Self(frames)
    }

    /// Build a single-frame `ActivationStack` containing only `frame`.
    #[inline]
    pub fn single(frame: ActivationState) -> Self {
        Self(vec![frame])
    }

    /// Borrow the underlying bottom-to-top slice of `ActivationState` frames.
    #[inline]
    pub fn as_slice(&self) -> &[ActivationState] {
        &self.0
    }

    /// Topmost `ActivationState` frame on this live stack.
    #[inline]
    pub fn top(&self) -> &ActivationState {
        self.0.last().expect("ActivationStack must be non-empty")
    }

    /// Push a lifted Call frame onto the top of this stack.
    #[inline]
    pub fn push(&mut self, frame: ActivationState) {
        self.0.push(frame);
    }

    /// Append a sequence of ancestor frames onto the top of this stack.
    #[inline]
    pub fn extend_from_slice(&mut self, frames: &[ActivationState]) {
        self.0.extend_from_slice(frames);
    }

    /// Whether `activation_id` appears at any level of this stack.
    #[inline]
    pub fn contains_activation(&self, activation_id: ActivationId) -> bool {
        self.0.iter().any(|frame| frame.activation_id == activation_id)
    }

    /// Index of `activation_id` in this stack (bottom = 0), if present.
    #[inline]
    pub fn position_of_activation(&self, activation_id: ActivationId) -> Option<usize> {
        self.0.iter().position(|frame| frame.activation_id == activation_id)
    }

    /// Whether `interneuron_id` appears as a covering Call at any lifted layer (`idx >= 1`).
    #[inline]
    pub fn contains_call(&self, interneuron_id: NeuronId) -> bool {
        self.0.len() > 1 && self.0[1..].iter().any(|frame| frame.neuron_id == interneuron_id)
    }

    /// Iterate over Call `ActivationId`s (`call_id`s) standing at lifted layers (`idx >= 1`),
    /// optionally filtered to `only_interneuron_id`.
    #[inline]
    pub fn get_call_ids(&self, only_interneuron_id: Option<NeuronId>) -> impl Iterator<Item = ActivationId> + '_ {
        self.0
            .iter()
            .skip(1)
            .filter(move |state| only_interneuron_id.is_none_or(|only| only == state.neuron_id))
            .map(|state| state.activation_id)
    }

    /// Project the full stack into an abstract `NeuronStack`.
    pub fn to_neuron_stack(&self) -> NeuronStack {
        NeuronStack::new(self.0.iter().map(ActivationState::to_neuron_state).collect())
    }

    /// Project frames `0..=inclusive_index` into an abstract `NeuronStack`.
    pub fn to_neuron_stack_up_to(&self, inclusive_index: usize) -> NeuronStack {
        let frames = self.0[..=inclusive_index].iter().map(ActivationState::to_neuron_state).collect();
        NeuronStack::new(frames)
    }
}

impl Deref for ActivationStack {
    type Target = [ActivationState];

    /// Dereference `ActivationStack` as a read-only slice of `ActivationState` frames.
    #[inline]
    fn deref(&self) -> &[ActivationState] {
        &self.0
    }
}

impl From<Vec<ActivationState>> for ActivationStack {
    /// Convert a `Vec<ActivationState>` into an `ActivationStack`.
    #[inline]
    fn from(frames: Vec<ActivationState>) -> Self {
        Self(frames)
    }
}

impl<'a> IntoIterator for &'a ActivationStack {
    type Item = &'a ActivationState;
    type IntoIter = std::slice::Iter<'a, ActivationState>;

    /// Iterate over shared references to the frames of this `ActivationStack`.
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}
