/// Recognition: recognize the frame to a fixed point (Find & Fit -> Elect), then hand over to learning.

use rustc_hash::FxHashSet;

use super::elector::elect_fits;
use super::fitter::find_and_fit;
use super::frame_activity::FrameActivity;
use crate::brain::Brain;
use crate::types::*;

impl Brain {
    /// Recognition: recognize known functions on the board to a fixed point without mutating definitions.
    /// Starts from the base activations admitted in `start_frame` and returns the updated `FrameActivity`
    /// to scope learning's updates.
    pub(crate) fn recognize_frame(
        &mut self,
        base_activations: Vec<ActivationId>,
        mut activity: FrameActivity,
    ) -> FrameActivity {
        // Re-probe functions mutated on the previous frame against edges already standing at their live Calls.
        let mutated = std::mem::take(&mut self.mutated_defs);
        let extra_probe_edges = self.list_edges_at_live_calls(&mutated);

        // Run the recognition wave loop until no new or extended Calls remain to probe.
        let waves = self.run_recognition_waves(base_activations, &extra_probe_edges, &mut activity);

        self.last_stats.levels = waves;
        activity
    }

    /// Active edges incident on the live Calls of `inters`, wherever those Calls sit in an edge's stack.
    fn list_edges_at_live_calls(&self, inters: &[NeuronId]) -> Vec<EdgeId> {
        if inters.is_empty() {
            return Vec::new();
        }
        let board = &self.board;
        let mut edges: Vec<EdgeId> = Vec::new();
        for call in board.activations.values().filter(|a| inters.contains(&a.neuron_id)) {
            // The edges of a covered Call stand on the Call that covers it at the apex.
            let apex = board.find_apex(call.id);
            let Some(eids) = board.edges_by_activation.get(&apex) else {
                continue;
            };
            for &eid in eids {
                let touches = board.edge(eid).map_or(false, |e| {
                    e.a_stack.iter().chain(e.b_stack.iter()).any(|f| f.activation_id == call.id)
                });
                if touches {
                    edges.push(eid);
                }
            }
        }
        edges.sort_unstable();
        edges.dedup();
        edges
    }

    /// Recognition fixed-point wave loop: collect edges -> Find & Fit -> Elect.
    fn run_recognition_waves(
        &mut self,
        mut frontier: Vec<ActivationId>,
        extra_probe_edges: &[EdgeId],
        activity: &mut FrameActivity,
    ) -> usize {
        let fno = self.frame_no;
        let mut waves = 0usize;

        for wave in 0..MAX_WAVES {
            // Stop once no new or extended activations remain to probe.
            let has_standing_probes = wave == 0 && !extra_probe_edges.is_empty();
            if frontier.is_empty() && !has_standing_probes {
                break;
            }
            waves = wave + 1;

            // Gather active edges touching this wave's frontier activations.
            let probe_edges = self.collect_probe_edges(wave, extra_probe_edges, &frontier);
            if probe_edges.is_empty() {
                break;
            }

            // Find and fit all eligible functions anchored on those active edges.
            let fits = find_and_fit(&self.thalamus, &self.board, &probe_edges, None);
            if fits.is_empty() {
                break;
            }

            // Greedily elect non-overlapping Calls (and live-Call extensions) onto the board.
            let next_frontier = elect_fits(
                &mut self.thalamus,
                &mut self.board,
                fits,
                fno,
                self.learning,
                self.same_channel_tiebreak,
                Some(activity),
            );
            if next_frontier.is_empty() {
                break;
            }
            frontier = next_frontier;
        }

        waves
    }

    /// Collect deduplicated active edges touching this wave's frontier activations
    /// (plus standing edges of functions mutated on the previous frame, on wave 0).
    fn collect_probe_edges(
        &self,
        wave: usize,
        extra_probe_edges: &[EdgeId],
        frontier: &[ActivationId],
    ) -> Vec<EdgeId> {
        let mut probe_set: FxHashSet<EdgeId> = FxHashSet::default();
        if wave == 0 {
            probe_set.extend(extra_probe_edges.iter().copied());
        }
        for &aid in frontier {
            if let Some(eids) = self.board.edges_by_activation.get(&aid) {
                probe_set.extend(eids.iter().copied());
            }
        }
        probe_set.into_iter().collect()
    }
}
