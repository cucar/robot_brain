/// Recognition: recognize the frame to a fixed point (Find & Fit -> Elect), then hand over to learning.

use rustc_hash::FxHashSet;

use super::elector::elect_fits;
use super::fitter::find_and_fit;
use super::frame_activity::FrameActivity;
use crate::brain::Brain;
use crate::types::*;

impl Brain {
    /// Recognition: recognize known functions on the board to a fixed point without mutating definitions.
    /// Starts from the base activations admitted in `start_frame`, repeatedly running recognition waves
    /// until no new or extended Calls remain to probe, and returns the updated `FrameActivity` for learning.
    pub(crate) fn recognize_frame(
        &mut self,
        mut frontier: Vec<ActivationId>,
        mut activity: FrameActivity,
    ) -> FrameActivity {
        let mut waves = 0usize;

        for wave in 0..MAX_WAVES {

            // Stop once no new or extended activations remain to probe.
            if frontier.is_empty() {
                break;
            }
            waves = wave + 1;

            // Run one recognition wave over the current frontier and advance to any newly elected Calls.
            frontier = self.run_recognition_wave(&frontier, &mut activity);
        }

        self.last_stats.levels = waves;
        activity
    }

    /// Run a single recognition wave over `frontier`: collect touching edges, find & fit known
    /// functions, and greedily elect non-overlapping Calls onto the board.
    /// Returns the newly created or extended Call activations to probe in the next wave.
    fn run_recognition_wave(
        &mut self,
        frontier: &[ActivationId],
        activity: &mut FrameActivity,
    ) -> Vec<ActivationId> {

        // Gather active edges touching this wave's frontier activations.
        let probe_edge_ids = self.collect_probe_edges(frontier);
        if probe_edge_ids.is_empty() {
            return Vec::new();
        }

        // Find and fit all eligible functions anchored on those active edges.
        let fits = find_and_fit(&self.thalamus, &self.board, &probe_edge_ids, None);
        if fits.is_empty() {
            return Vec::new();
        }

        // Greedily elect non-overlapping Calls (and Call extensions) onto the board.
        elect_fits(
            &mut self.thalamus,
            &mut self.board,
            fits,
            self.frame_no,
            self.learning,
            self.same_channel_tiebreak,
            Some(activity),
        )
    }

    /// Collect deduplicated active edge IDs touching this wave's frontier activations.
    fn collect_probe_edges(&self, frontier: &[ActivationId]) -> Vec<EdgeId> {
        let mut probe_edge_ids: FxHashSet<EdgeId> = FxHashSet::default();
        for &activation_id in frontier {
            if let Some(edge_ids) = self.board.edges_by_activation.get(&activation_id) {
                probe_edge_ids.extend(edge_ids.iter().copied());
            }
        }
        probe_edge_ids.into_iter().collect()
    }
}
