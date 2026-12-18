/// Learning: update existing functions touched during recognition and create new functions
/// from remaining strong standing edges.

use crate::brain::Brain;
use crate::recognition::FrameActivity;

impl Brain {
    /// Learn from what recognition left on the board: update touched functions and create new ones.
    pub(crate) fn learn_frame(&mut self, activity: &FrameActivity) {
        // Update touched functions (Leave, Cut-Split, Inline-Merge, Join).
        self.update_functions(&activity.all_neuron_ids, &activity.recognized_interneuron_ids);

        // Create new functions in waves from remaining strong standing edges.
        self.last_stats.levels += self.create_functions();
    }
}
