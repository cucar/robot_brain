/// Learning: update existing functions touched during recognition and create new functions
/// from remaining strong standing edges.

use rustc_hash::FxHashMap;

use crate::brain::Brain;
use crate::recognition::{FrameActivity, PendingCallData};
use crate::types::*;

impl Brain {
    /// Learn from what recognition left on the board: update touched functions and create new ones.
    pub(crate) fn learn_frame(&mut self, activity: &FrameActivity) {
        let mut pending: FxHashMap<ActivationId, PendingCallData> = FxHashMap::default();

        // Update touched functions (Leave, Cut-Split, Inline-Merge, Join).
        self.update_functions(&activity.all_neurons, &activity.recognized_inters);

        // Create new functions in waves from remaining strong standing edges.
        self.last_stats.levels += self.create_functions(&mut pending);

        // Flush any remaining unactivated Calls created on the final wave.
        if !self.board.unactivated.is_empty() {
            self.activate_unactivated_batch(&mut pending);
        }
    }
}
