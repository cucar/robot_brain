use rustc_hash::FxHashSet;

use crate::types::*;

/// Neurons touched during recognition, used to scope learning's `Update` checks.
#[derive(Default)]
pub(crate) struct FrameActivity {
    pub(crate) all_neuron_ids: FxHashSet<NeuronId>,
    pub(crate) recognized_interneuron_ids: FxHashSet<NeuronId>,
}

impl FrameActivity {
    pub(crate) fn record(&mut self, neuron_id: NeuronId, kind: NeuronKind) {
        self.all_neuron_ids.insert(neuron_id);
        if kind == NeuronKind::Inter {
            self.recognized_interneuron_ids.insert(neuron_id);
        }
    }

    pub(crate) fn record_interneuron(&mut self, interneuron_id: NeuronId) {
        self.all_neuron_ids.insert(interneuron_id);
        self.recognized_interneuron_ids.insert(interneuron_id);
    }
}
