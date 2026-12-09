use rustc_hash::FxHashSet;

use crate::types::*;

/// Neurons touched during Pass 1, used to scope Pass 2a's Update checks.
#[derive(Default)]
pub(crate) struct FrameActivity {
    pub(crate) all_neurons: FxHashSet<NeuronId>,
    pub(crate) pass1_inters: FxHashSet<NeuronId>,
}

impl FrameActivity {
    pub(crate) fn record(&mut self, neuron: NeuronId, kind: NeuronKind) {
        self.all_neurons.insert(neuron);
        if kind == NeuronKind::Inter {
            self.pass1_inters.insert(neuron);
        }
    }

    pub(crate) fn record_inter(&mut self, neuron: NeuronId) {
        self.all_neurons.insert(neuron);
        self.pass1_inters.insert(neuron);
    }
}
