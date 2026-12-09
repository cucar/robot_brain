/// Connect and Infer calls (§7, R31, R33, R36, R37).
///
/// Connections are keyed directly by `(holder_phase, target_neuron, target_phase, offset)` —
/// independent of `lap` (`D25`) and with zero `Sym`/`SYM_CALL` indirection.
/// Past->future edges between adjacent base pairs already append live into `HistoryRow.edges`
/// during `recognize_frame()`, so `connect_board()` handles only connections and reward shares.

use std::sync::Arc;

use rustc_hash::FxHashMap;

use super::types::ApexEntry;
use crate::board::Activation;
use crate::brain::Brain;
use crate::core::{Axes, Offset, Position};
use crate::storage::ConnectionWrite;
use crate::types::*;

impl Brain {
    /// Share of this frame's rewards a connection targeting `target` takes (R33):
    /// every reward naming no channels, plus rewards naming the target's channel if it is a base action.
    fn share_reward(&self, rewards: &[Reward], target: NeuronId) -> f64 {
        let mut total = 0.0;
        let t = &self.thalamus.registry[target];
        for rw in rewards {
            if rw.channels.is_empty() {
                total += rw.reward;
            } else if t.kind == NeuronKind::Action && t.channel.map_or(false, |ch| rw.channels.contains(&ch)) {
                total += rw.reward;
            }
        }
        total
    }

    /// Exact connection offset from holder `h` (standing at `holder_pos`) to target `(target_axes, target_pos)`
    /// at time difference `age > 0` (`D25`); returns `None` if outside `h`'s spatial reach.
    fn make_connection_offset(
        &self,
        h: &Activation,
        holder_pos: &Position,
        target_axes: &Axes,
        target_pos: &Position,
        age: u32,
    ) -> Option<Offset> {
        for &d in h.axes.space() {
            let d = d as usize;
            if target_axes.has(d) && !h.sees_spatial(d, target_pos[d]) {
                return None;
            }
        }
        let dims = holder_pos.len().max(target_pos.len()).max(1);
        Some(Offset::make(dims, |d| {
            if d == 0 {
                age as i32
            } else if h.axes.has(d) && target_axes.has(d) {
                target_pos[d] - holder_pos[d]
            } else {
                0
            }
        }))
    }

    /// List what stood strong on the apex of an earlier frame `frame` (R31, R33).
    fn list_stood_at(&self, frame: FrameNumber) -> Vec<ApexEntry> {
        let mut out = Vec::new();
        for a in self.thalamus.board.activations.values() {
            if !a.strong {
                continue;
            }
            if !(0..3).any(|h| self.policy.future[h][a.kind as usize]) {
                continue;
            }
            // Active tip standing at `frame` and not covered on that same frame (`covered_at > 0` or uncovered)
            if (a.pos[0] as FrameNumber) == frame && a.covered_at.map_or(true, |c| c > 0) {
                out.push(ApexEntry {
                    neuron: a.neuron,
                    phase: a.phase_id,
                    kind: a.kind,
                    axes: a.axes.clone(),
                    pos: a.pos.clone(),
                });
            }
            // Prior tips of an in-place extended live Call that stood on `frame`
            for (pt_f, pt_phase, pt_pos) in &a.past_tips {
                if *pt_f == frame {
                    out.push(ApexEntry {
                        neuron: a.neuron,
                        phase: *pt_phase,
                        kind: a.kind,
                        axes: a.axes.clone(),
                        pos: pt_pos.clone(),
                    });
                }
            }
        }
        out
    }

    /// §7.1 Connect: every open strong activation (and recent past tips of extended live Calls) at
    /// age `1..=reach_t` connects to strong apex activations of this frame (or once more to its
    /// covering Call if covered this frame, D10), and applies reward shares for this frame and
    /// earlier frames within reward spans (R31, R33).
    pub(crate) fn connect_board(&mut self) {
        if !self.learning {
            return;
        }
        let fno = self.frame_no;
        let span_default = self.max_reach_t.max(1) as u32;

        // Strong apex activations standing at the current frame `fno`
        let apex: Vec<ApexEntry> = self
            .thalamus
            .board
            .activations
            .values()
            .filter(|b| b.strong && b.on_apex() && (b.pos[0] as FrameNumber) == fno)
            .map(|b| ApexEntry {
                neuron: b.neuron,
                phase: b.phase_id,
                kind: b.kind,
                axes: b.axes.clone(),
                pos: b.pos.clone(),
            })
            .collect();

        let rewards: Vec<Reward> = self
            .thalamus
            .board
            .frames
            .back()
            .filter(|f| f.no == fno)
            .map(|f| f.rewards.clone())
            .unwrap_or_default();

        // What stood strong on earlier frames paid by channel-less rewards
        let far = rewards
            .iter()
            .filter(|rw| rw.channels.is_empty())
            .map(|rw| if rw.frames == 0 { span_default } else { rw.frames })
            .max()
            .unwrap_or(0);
        let stood: Vec<Vec<ApexEntry>> = (1..far).map(|d| self.list_stood_at(fno - d as i64)).collect();

        // Tuple: (holder_neuron, holder_phase, target_neuron, target_phase, offset, share)
        let mut writes: Vec<(NeuronId, PhaseId, NeuronId, PhaseId, Offset, f64)> = Vec::new();
        let mut shares: Vec<(NeuronId, PhaseId, NeuronId, PhaseId, Offset, f64)> = Vec::new();

        for a in self.thalamus.board.activations.values() {
            if !a.strong {
                continue;
            }

            // Collect all open stance points of `a`: its current tip (if age >= 1) plus any prior tips
            // of an in-place extended temporal Call still within `reach_t`.
            let mut stances: Vec<(FrameNumber, PhaseId, Position, bool /* is_current_tip */)> = Vec::new();
            let tip_f = a.pos[0] as FrameNumber;
            if fno - tip_f >= 1 && fno - tip_f <= a.reach_t as i64 {
                stances.push((tip_f, a.phase_id, a.pos.clone(), true));
            }
            for (pt_f, pt_phase, pt_pos) in &a.past_tips {
                let age = fno - *pt_f;
                if age >= 1 && age <= a.reach_t as i64 {
                    stances.push((*pt_f, *pt_phase, pt_pos.clone(), false));
                }
            }

            for (st_f, st_phase, st_pos, is_current_tip) in stances {
                let age = (fno - st_f) as u32;
                // Check coverage status relative to this stance's age
                let covered_at_stance = if is_current_tip {
                    a.covered_at
                } else {
                    // For a past tip of a live Call, it was only covered if the Call itself got covered
                    a.covered_by.and_then(|parent| {
                        self.thalamus
                            .board
                            .act(parent.activation_id)
                            .map(|c| (c.opened_at - st_f).max(0) as u32)
                    })
                };
                if covered_at_stance.map_or(false, |c| c < age) {
                    continue;
                }

                // Uncovered on the apex (or covered THIS frame after voting on the prior frame, D10):
                // connect to every strong apex activation at `fno` (covering Call + any actions that ran!).
                for b in &apex {
                    if b.neuron == a.neuron && b.pos == st_pos {
                        continue;
                    }
                    if !self.policy.future[a.kind as usize][b.kind as usize] {
                        continue;
                    }
                    let Some(off) = self.make_connection_offset(a, &st_pos, &b.axes, &b.pos, age) else {
                        continue;
                    };
                    writes.push((
                        a.neuron,
                        st_phase,
                        b.neuron,
                        b.phase,
                        off,
                        self.share_reward(&rewards, b.neuron),
                    ));
                }

                // Earlier-frame reward shares (R33): distance `d` lands at `offset_t = age - d`
                for rw in &rewards {
                    let s = if rw.frames == 0 { span_default } else { rw.frames };
                    for d in 1..s.min(age + 1) {
                        if covered_at_stance.map_or(false, |c| c <= age - d) {
                            continue;
                        }
                        let share = rw.reward * (s - d) as f64 / s as f64;
                        if rw.channels.is_empty() {
                            let Some(then) = stood.get(d as usize - 1) else {
                                continue;
                            };
                            for b in then {
                                if !self.policy.future[a.kind as usize][b.kind as usize] {
                                    continue;
                                }
                                let Some(off) =
                                    self.make_connection_offset(a, &st_pos, &b.axes, &b.pos, age - d)
                                else {
                                    continue;
                                };
                                shares.push((a.neuron, st_phase, b.neuron, b.phase, off, share));
                            }
                            continue;
                        }
                        // Reward naming specific action channels: pay the action(s) that ran at `fno - d`
                        let Some(fr) = self.thalamus.board.frames.iter().find(|x| x.no == fno - d as i64) else {
                            continue;
                        };
                        for &(ch, ar) in &fr.actions_ran {
                            if !rw.channels.contains(&ch) {
                                continue;
                            }
                            let Some(b) = self.thalamus.board.act(ar) else {
                                continue;
                            };
                            if !self.policy.future[a.kind as usize][b.kind as usize] {
                                continue;
                            }
                            let Some(off) =
                                self.make_connection_offset(a, &st_pos, &b.axes, &b.pos, age - d)
                            else {
                                continue;
                            };
                            shares.push((a.neuron, st_phase, b.neuron, b.phase_id, off, share));
                        }
                    }
                }
            }
        }

        // Batch-dispatch writes and shares to owning neurons via Thalamus
        let mut by_holder: FxHashMap<NeuronId, Vec<ConnectionWrite>> = FxHashMap::default();
        let mut order: Vec<NeuronId> = Vec::new();
        let mut walks: FxHashMap<(NeuronId, PhaseId), Arc<Vec<Vec<NeuronId>>>> = FxHashMap::default();
        let empty_walk: Arc<Vec<Vec<NeuronId>>> = Arc::new(Vec::new());

        for (exposure, list) in [(true, writes), (false, shares)] {
            for (holder, holder_phase, target_neuron, target_phase, offset, share) in list {
                let walk = if share != 0.0 {
                    walks
                        .entry((target_neuron, target_phase))
                        .or_insert_with(|| Arc::new(self.read_walk(target_neuron, target_phase)))
                        .clone()
                } else {
                    empty_walk.clone()
                };
                if !by_holder.contains_key(&holder) {
                    order.push(holder);
                }
                by_holder.entry(holder).or_default().push(ConnectionWrite {
                    holder_phase,
                    target_neuron,
                    target_phase,
                    offset,
                    share,
                    exposure,
                    walk,
                });
            }
        }

        let tasks: Vec<(NeuronId, Vec<ConnectionWrite>)> = order
            .into_iter()
            .map(|nid| (nid, by_holder.remove(&nid).unwrap()))
            .collect();
        self.thalamus.connect_neurons(tasks);
    }

    /// R37 trial order: per base action dimension that `(target_neuron, target_phase)` acts in,
    /// its base action neurons in declared order.
    pub(crate) fn read_walk(&self, target_neuron: NeuronId, target_phase: PhaseId) -> Vec<Vec<NeuronId>> {
        let mut dims: Vec<DimensionId> = Vec::new();
        let Some(t) = self.thalamus.registry.get(target_neuron) else {
            return Vec::new();
        };
        if t.kind == NeuronKind::Action {
            if let Some(d) = t.dim {
                dims.push(d);
            }
        } else if t.kind == NeuronKind::Inter {
            let expanded = self.expand_from(target_neuron, target_phase, Position::zero(), FrameNumber::MIN);
            for (n, _) in expanded {
                if let Some(nn) = self.thalamus.registry.get(n) {
                    if nn.kind == NeuronKind::Action {
                        if let Some(d) = nn.dim {
                            if !dims.contains(&d) {
                                dims.push(d);
                            }
                        }
                    }
                }
            }
        }
        dims.into_iter()
            .map(|d| {
                let dim = &self.dims[d as usize];
                (0..dim.resolution).map(|b| dim.first + b).collect()
            })
            .collect()
    }

    // ───────────────────────────── infer (R36) ─────────────────────────────

    /// §7.2 Infer at age 0: every activation standing at the current frame `fno` (both newly opened
    /// activations and live temporal Calls extended to `fno`) reads its neuron's connections under
    /// its current `phase_id`.
    pub(crate) fn infer_board(&mut self) {
        let fno = self.frame_no;
        let mut reads: Vec<(ActivationId, NeuronId, PhaseId)> = Vec::new();
        for (&aid, a) in &self.thalamus.board.activations {
            if (a.pos[0] as FrameNumber) == fno {
                reads.push((aid, a.neuron, a.phase_id));
            }
        }
        let queries: Vec<(NeuronId, PhaseId)> = reads.iter().map(|&(_, n, p)| (n, p)).collect();
        let results = self.thalamus.read_connections(queries);
        for ((aid, _, _), conns) in reads.into_iter().zip(results) {
            let infs = conns
                .into_iter()
                .map(|(target_neuron, target_phase, offset, strength, estimate)| crate::board::Inference {
                    target_neuron,
                    target_phase,
                    offset,
                    strength,
                    estimate,
                    struck: false,
                })
                .collect();
            if let Some(a) = self.thalamus.board.act_mut(aid) {
                a.inferences = infs;
            }
        }
    }
}
