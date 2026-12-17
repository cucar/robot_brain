use rustc_hash::FxHashSet;

use crate::types::*;

/// Neurons touched during recognition, used to scope learning's `Update` checks.
#[derive(Default)]
pub(crate) struct FrameActivity {
    pub(crate) all_neurons: FxHashSet<NeuronId>,
    pub(crate) recognized_inters: FxHashSet<NeuronId>,
}

impl FrameActivity {
    pub(crate) fn record(&mut self, neuron: NeuronId, kind: NeuronKind) {
        self.all_neurons.insert(neuron);
        if kind == NeuronKind::Inter {
            self.recognized_inters.insert(neuron);
        }
    }

    pub(crate) fn record_inter(&mut self, neuron: NeuronId) {
        self.all_neurons.insert(neuron);
        self.recognized_inters.insert(neuron);
    }
}
