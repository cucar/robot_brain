/// Pass 2 Step 2b (`Create` waves) and interneuron slot allocation.

use rayon::prelude::*;
use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::hash::{BuildHasher, BuildHasherDefault, Hash, Hasher};

use rustc_hash::{FxBuildHasher, FxHashMap};

use super::elector::elect_fits;
use super::fitter::find_and_fit;
use super::types::{Group, PendingCallData};
use crate::board::{ActivationState, Edge};
use crate::brain::Brain;
use crate::core::{Axes, Offset};
use crate::dictionary::{FuncDef, FuncRelation};
use crate::storage::{NeuronFacts, Thalamus};
use crate::types::*;

impl Brain {
    // ────────────────────────── Pass 2 Step 2b: Create Waves ─────────────────

    /// Create new interneurons ONE AT A TIME and immediately Fit & Elect each one,
    /// activating each wave's newly created Calls together in batch, and repeating only for
    /// new higher functions whose standing edges now reach strength `>= 3`.
    pub(super) fn create_pass_2b(&mut self, pending: &mut FxHashMap<ActivationId, PendingCallData>) -> usize {
        let fno = self.frame_no;
        let mut waves_run = 0usize;
        self.drop_stale_strengths();

        for _wave in 0..MAX_WAVES {
            let mut created_in_wave = false;
            loop {
                if self.alive >= self.max_neurons {
                    break;
                }
                // Group standing active edges between already-activated uncovered nodes by exact structural relation
                // Each standing edge's relation is read side by side, with the hash of its group's key; the groups are
                // then made in the edges' order, each key hashed once and moved in, never copied.
                let edges: Vec<&Edge> = self.thalamus.board.edges.values().collect();
                let read = |edge: &&Edge| {
                    self.read_group_entry(edge).map(|(rel, same_channel)| {
                        let hash = FxBuildHasher.hash_one((&rel.offset, &rel.end_a, &rel.end_b));
                        (GroupKey { hash, parts: (rel.offset, rel.end_a, rel.end_b) }, same_channel)
                    })
                };
                let entries: Vec<Option<(GroupKey, bool)>> = if edges.len() >= 256 {
                    edges.par_iter().map(read).collect()
                } else {
                    edges.iter().map(read).collect()
                };
                let mut tallies: HashMap<GroupKey, GroupTally, BuildHasherDefault<HashPassed>> = HashMap::default();
                for (edge, entry) in edges.iter().zip(entries) {
                    let Some((key, same_channel)) = entry else {
                        continue;
                    };
                    match tallies.entry(key) {
                        Entry::Occupied(mut found) => {
                            let t = found.get_mut();
                            t.count += 1;
                            t.oldest_eid = t.oldest_eid.min(edge.id);
                        }
                        Entry::Vacant(slot) => {
                            slot.insert(GroupTally { count: 1, oldest_eid: edge.id, same_channel });
                        }
                    }
                }
                let groups: Vec<Group> = tallies
                    .into_iter()
                    .map(|(GroupKey { parts: (offset, end_a, end_b), .. }, t)| Group {
                        rel: FuncRelation { rel_id: 0, offset, end_a, end_b },
                        standing_count: t.count,
                        oldest_eid: t.oldest_eid,
                        same_channel: t.same_channel,
                    })
                    .collect();

                // Pick single best candidate with raw uncovered strength >= 3
                let strengths = self.read_create_strengths(&groups);
                let mut best: Option<(FuncRelation, usize, f32, bool, EdgeId)> = None;
                for (g, raw_str) in groups.into_iter().zip(strengths) {
                    if raw_str < 3.0 - 1e-6 {
                        continue;
                    }
                    let pick = match &best {
                        None => true,
                        Some((_, bc, bs, bsc, bo)) => {
                            if g.standing_count != *bc {
                                g.standing_count > *bc
                            } else if self.same_channel_tiebreak && g.same_channel != *bsc {
                                g.same_channel
                            } else if (raw_str - *bs).abs() > 1e-6 {
                                raw_str > *bs
                            } else {
                                g.oldest_eid < *bo
                            }
                        }
                    };
                    if pick {
                        best = Some((g.rel, g.standing_count, raw_str, g.same_channel, g.oldest_eid));
                    }
                }

                let Some((rel_template, _, _, _, _)) = best else {
                    break;
                };

                // Allocate 1 new interneuron immediately (R16)
                let mut axes = Axes::time();
                for nid in [rel_template.top_a().neuron_id, rel_template.top_b().neuron_id] {
                    if let Some(f) = self.thalamus.registry.get(nid) {
                        axes = axes.union(&f.axes);
                    }
                }
                let new_inter = self.allocate_interneuron_slot(axes);
                let is_self_cycle = rel_template.end_a == rel_template.end_b && !rel_template.offset.is_zero();
                {
                    let n = self.thalamus.neuron_mut(new_inter).unwrap();
                    let rid = n.alloc_rel_id();
                    let p0 = n.alloc_phase_id();
                    let p1 = if is_self_cycle { None } else { Some(n.alloc_phase_id()) };
                    let mut rel = rel_template;
                    rel.rel_id = rid;
                    n.def = Some(FuncDef::new_single(rel, p0, p1));
                }
                self.thalamus.register_interneuron_indexes(new_inter);

                // Immediately Fit & Elect `new_inter` on the remaining active board!
                let all_eids: Vec<EdgeId> = self.thalamus.board.edges.keys().copied().collect();
                let fits = find_and_fit(&self.thalamus, &all_eids, Some(new_inter));
                let elected = elect_fits(&mut self.thalamus, fits, fno, self.same_channel_tiebreak);
                if elected.is_empty() {
                    // Safety net: never leave an unused interneuron!
                    let refs: Vec<NeuronId> = self
                        .thalamus
                        .neuron(new_inter)
                        .map(|n| {
                            n.def
                                .iter()
                                .flat_map(|d| d.referenced_neurons().into_iter().map(|(id, _)| id))
                                .collect()
                        })
                        .unwrap_or_default();
                    if let Some(n) = self.thalamus.neuron_mut(new_inter) {
                        n.def = None;
                    }
                    self.thalamus.sync_interneuron_indexes(new_inter, &refs);
                    self.queue_decommission(new_inter);
                    break;
                }
                self.last_stats.added += 1;
                created_in_wave = true;
                self.apply_elected_calls(elected, pending);
            }

            if !created_in_wave || self.thalamus.board.unactivated.is_empty() {
                break;
            }
            // Wave Activate: activate all newly created Calls of this wave together in batch
            waves_run += 1;
            self.activate_unactivated_batch(pending);
        }

        if self.last_stats.added > 0 {
        }
        waves_run
    }

    /// Forget each kept strength whose relation's top neurons have changed their histories since it was read.
    fn drop_stale_strengths(&mut self) {
        let thalamus = &self.thalamus;
        let version = |id: NeuronId| thalamus.neuron(id).map_or(u64::MAX, |n| n.hist_version);
        self.strengths
            .retain(|rel, kept| kept.0 == version(rel.top_a().neuron_id) && kept.1 == version(rel.top_b().neuron_id));
    }

    /// The raw uncovered strength of each group's relation, in the groups' order.
    /// A strength is read again only where a history it is read from changed since it was last read; the reads that
    /// are needed run in parallel, and each is kept for the Creates that follow.
    fn read_create_strengths(&mut self, groups: &[Group]) -> Vec<f32> {
        let thalamus = &self.thalamus;
        let kept = &self.strengths;
        let version = |id: NeuronId| thalamus.neuron(id).map_or(u64::MAX, |n| n.hist_version);
        let look = |g: &Group| {
            let (va, vb) = (version(g.rel.top_a().neuron_id), version(g.rel.top_b().neuron_id));
            let known = kept.get(&g.rel).filter(|k| k.0 == va && k.1 == vb).map(|k| k.2);
            (va, vb, known)
        };
        let looked: Vec<(u64, u64, Option<f32>)> =
            if groups.len() >= 256 { groups.par_iter().map(look).collect() } else { groups.iter().map(look).collect() };
        let missing: Vec<usize> = (0..groups.len()).filter(|&i| looked[i].2.is_none()).collect();
        let read = |i: &usize| relation_raw_strength_in(thalamus, &groups[*i].rel);
        let found: Vec<f32> = if missing.len() >= 64 {
            missing.par_iter().map(read).collect()
        } else {
            missing.iter().map(read).collect()
        };
        let mut strengths: Vec<f32> = looked.iter().map(|l| l.2.unwrap_or(0.0)).collect();
        for (i, strength) in missing.into_iter().zip(found) {
            strengths[i] = strength;
            let (va, vb, _) = looked[i];
            match self.strengths.get_mut(&groups[i].rel) {
                Some(kept) => *kept = (va, vb, strength),
                None => {
                    self.strengths.insert(groups[i].rel.clone(), (va, vb, strength));
                }
            }
        }
        strengths
    }

    /// What a standing edge brings to Create's groups: its relation and whether its two tops share a channel, or
    /// nothing where an end is not activated or is covered, or an existing function already holds the relation.
    fn read_group_entry(&self, edge: &Edge) -> Option<(FuncRelation, bool)> {
        let ta = edge.top_a();
        let tb = edge.top_b();
        let act_a = self.thalamus.board.act(ta.activation_id)?;
        let act_b = self.thalamus.board.act(tb.activation_id)?;
        if !act_a.activated || !act_b.activated {
            return None;
        }
        if act_a.covered_by.is_some() || act_b.covered_by.is_some() {
            return None;
        }
        let rel = FuncRelation {
            rel_id: 0,
            offset: edge.offset.clone(),
            end_a: edge.end_a.iter().map(ActivationState::to_neuron_state).collect(),
            end_b: edge.end_b.iter().map(ActivationState::to_neuron_state).collect(),
        };
        // Skip if any existing listener already holds this exact relation (D36)
        if self.any_listener_holds_exact(&rel) {
            return None;
        }

        // A lifted edge between two Calls of one advancing cycle that holds its stripped form
        // is that cycle's own continuation (D34): Pass 1 covers it, nothing wraps it.
        if self.holds_stripped_self_relation(&rel) {
            return None;
        }
        let same_ch = match (
            self.thalamus.registry.get(ta.neuron_id).and_then(|f| f.channel),
            self.thalamus.registry.get(tb.neuron_id).and_then(|f| f.channel),
        ) {
            (Some(ca), Some(cb)) => ca == cb,
            _ => false,
        };
        Some((rel, same_ch))
    }

    /// Helper to allocate one interneuron slot in `Thalamus` and bump `self.alive`.
    pub(crate) fn allocate_interneuron_slot(&mut self, axes: Axes) -> NeuronId {
        let facts = NeuronFacts {
            kind: NeuronKind::Inter,
            dim: None,
            bucket: 0,
            channel: None,
            axes,
            alive: true,
        };
        let id = self.thalamus.allot_neuron(facts, self.h);
        self.alive += 1;
        id
    }

    /// Whether `rel` joins two Calls of one advancing cycle that already holds `rel` stripped of those Calls.
    fn holds_stripped_self_relation(&self, rel: &FuncRelation) -> bool {

        let inter = rel.top_a().neuron_id;
        if inter != rel.top_b().neuron_id || rel.end_a.len() < 2 || rel.end_b.len() < 2 {
            return false;
        }
        let is_cycle = self.thalamus.def_of(inter).map_or(false, |def| def.is_advancing_cycle());
        if !is_cycle {
            return false;
        }
        let mut stripped = rel.clone();
        stripped.end_a.pop();
        stripped.end_b.pop();
        self.thalamus.neuron(inter).map_or(false, |n| n.holds_matching_rel(&stripped))
    }
}

/// Raw uncovered strength of `rel`: the larger of its two top neurons' readings over their `H` histories (as
/// `Brain::relation_raw_strength` with no function), from the thalamus alone so that reads can run in parallel.
fn relation_raw_strength_in(thalamus: &Thalamus, rel: &FuncRelation) -> f32 {
    let a = thalamus.neuron(rel.top_a().neuron_id).map_or(0.0, |n| n.raw_strength_for(rel, None));
    let rev = rel.reversed();
    let b = thalamus.neuron(rel.top_b().neuron_id).map_or(0.0, |n| n.raw_strength_for(&rev, None));
    a.max(b)
}

/// What a group is keyed by: its relation's offset and its two ends, with the hash an `FxHashMap` keyed by those
/// parts gives them, so a map of these keys holds its groups in the order such a map would.
struct GroupKey {
    hash: u64,
    parts: (Offset, Vec<NeuronState>, Vec<NeuronState>),
}

impl PartialEq for GroupKey {
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash && self.parts == other.parts
    }
}

impl Eq for GroupKey {}

impl Hash for GroupKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash);
    }
}

/// The hasher of a map of `GroupKey`s: the hash is the one the key carries.
#[derive(Default)]
struct HashPassed(u64);

impl Hasher for HashPassed {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, _: &[u8]) {
        unreachable!("a group key writes only its hash");
    }

    fn write_u64(&mut self, hash: u64) {
        self.0 = hash;
    }
}

/// A group's count over the standing edges: how many it holds, its oldest, and whether the first one's two tops
/// share a channel.
struct GroupTally {
    count: usize,
    oldest_eid: EdgeId,
    same_channel: bool,
}
