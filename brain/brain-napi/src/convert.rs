/// Pure conversions between `brain-core` values and the JS-facing structs.

use napi::bindgen_prelude::*;
use rustc_hash::FxHashMap;

use brain_core::board::{Activation, Board, FrameRec};
use brain_core::brain::{DictionaryEntry, FrameStats, Winner};
use brain_core::core::{Policy, Position};
use brain_core::dictionary::{FuncDef, FuncRelation};
use brain_core::storage::NeuronFacts;
use brain_core::types::*;

use crate::types::*;

pub(crate) fn encode_func_id(inter: NeuronId, def_idx: usize) -> u32 {
    if def_idx == 0 {
        inter
    } else {
        ((def_idx as u32) << 20) | inter
    }
}

pub(crate) fn decode_func_id(id: u32) -> (NeuronId, usize) {
    let def_idx = (id >> 20) as usize;
    let inter = id & ((1u32 << 20) - 1);
    (inter, def_idx)
}

pub(crate) fn make_policy(options: &BrainOptions) -> Result<Policy> {
    let mut policy = match options.policy.as_deref().unwrap_or("eventsToActions") {
        "eventsToActions" => Policy::events_to_actions(),
        "allOn" => Policy::all_on(),
        other => return Err(Error::from_reason(format!("unknown policy {}", other))),
    };
    policy.action = match options.action_policy.as_deref().unwrap_or("leastBad") {
        "leastBad" => ActionPolicy::LeastBad,
        "nothing" => ActionPolicy::Nothing,
        other => return Err(Error::from_reason(format!("unknown action policy {}", other))),
    };
    Ok(policy)
}

pub(crate) fn describe_kind(kind: Kind) -> String {
    match kind {
        Kind::Event => "event",
        Kind::Action => "action",
        Kind::Inter => "inter",
    }
    .to_string()
}

pub(crate) fn make_pos(position: &Option<Vec<i32>>) -> Position {
    let places: Vec<i32> = position.iter().flatten().copied().collect();
    Position::make(places.len() + 1, |d| if d == 0 { 0 } else { places[d - 1] })
}

pub(crate) fn read_places(pos: &Position, dims: usize) -> Vec<i32> {
    (1..dims).map(|d| pos[d]).collect()
}

pub(crate) fn make_input(spec: &InputSpec) -> Input {
    Input { dim: spec.dim, bucket: spec.bucket, pos: make_pos(&spec.position) }
}

pub(crate) fn make_reward(spec: &RewardSpec) -> Reward {
    Reward {
        reward: spec.reward,
        channels: spec.channels.clone().unwrap_or_default(),
        frames: spec.frames.unwrap_or(0),
    }
}

pub(crate) fn describe_winner(w: &Winner, dims: usize) -> WinnerOut {
    WinnerOut {
        dim: w.dim,
        bucket: w.bucket,
        position: read_places(&w.pos, dims),
        kind: describe_kind(w.kind),
        estimate: w.estimate,
        share: w.share,
        voters: w.voters as u32,
    }
}

pub(crate) fn describe_stats(stats: &FrameStats) -> StatsOut {
    StatsOut {
        frame: stats.frame,
        levels: stats.levels as u32,
        apex_activations: stats.apex_acts as u32,
        functions_added: stats.added as u32,
        functions_retired: stats.retired as u32,
        voters: stats.voters as u32,
        neurons: stats.neurons as u32,
        functions: stats.patterns as u32,
        connections: stats.connections as u32,
    }
}

pub(crate) fn describe_neuron(id: u32, facts: &NeuronFacts) -> NeuronOut {
    NeuronOut {
        id,
        kind: describe_kind(facts.kind),
        dim: facts.dim,
        bucket: facts.bucket,
        channel: facts.channel,
        alive: facts.alive,
    }
}

pub(crate) fn describe_channel(c: &Channel) -> ChannelOut {
    let axes = c.axes.space().iter().map(|d| *d as u32).collect();
    ChannelOut {
        channel_id: c.id,
        name: c.name.clone(),
        event_dim: c.event,
        action_dim: c.action,
        axes,
    }
}

pub(crate) fn describe_func_relation(r: &FuncRelation, dims: usize) -> RelationOut {
    RelationOut {
        from: r.top_a().neuron,
        to: r.top_b().neuron,
        offset: r.offset.to_vec(dims.max(r.offset.len())),
        diff: vec![
            r.top_a().phase_id as i32,
            r.top_a().lap as i32,
            r.top_b().phase_id as i32,
            r.top_b().lap as i32,
        ],
    }
}

pub(crate) fn def_nodes(def: &FuncDef) -> Vec<u32> {
    let mut nodes: Vec<u32> = Vec::with_capacity(def.phases.len());
    for (i, r) in def.rels.iter().enumerate() {
        nodes.push(r.top_a().neuron);
        if !def.is_cycle && i + 1 == def.rels.len() {
            nodes.push(r.top_b().neuron);
        }
    }
    nodes
}

pub(crate) fn describe_function_entry(entry: &DictionaryEntry, dims: usize) -> FunctionOut {
    let nodes = def_nodes(&entry.def);
    let origin = nodes.first().copied();
    FunctionOut {
        id: encode_func_id(entry.inter, entry.def_idx),
        description: entry.description.clone(),
        nodes,
        relations: entry
            .def
            .rels
            .iter()
            .map(|r| describe_func_relation(r, dims))
            .collect(),
        interneuron: Some(entry.inter),
        is_cycle: entry.def.is_cycle,
        origin,
    }
}

pub(crate) fn stamp_def(inter: NeuronId, def: &FuncDef) -> f64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    std::hash::Hash::hash(&(inter, &def.rels, &def.phases, def.is_cycle), &mut hasher);
    (std::hash::Hasher::finish(&hasher) & ((1u64 << 52) - 1)) as f64
}

pub(crate) fn build_ref_map(board: &Board) -> FxHashMap<ActId, ActRefOut> {
    let mut map = FxHashMap::default();
    for f in &board.frames {
        for (idx, &aid) in f.acts.iter().enumerate() {
            map.insert(aid, ActRefOut { frame: f.no, index: idx as u32 });
        }
    }
    map
}

pub(crate) fn describe_activation(
    frame: i64,
    index: usize,
    a: &Activation,
    board: &Board,
    ref_map: &FxHashMap<ActId, ActRefOut>,
    with_relations: bool,
    dims: usize,
) -> ActivationOut {
    let reach: Vec<i32> = (0..dims)
        .map(|d| {
            if d == 0 {
                a.reach_t
            } else if a.axes.has(d) {
                (a.hi[d] - a.lo[d] + 1).max(1)
            } else {
                0
            }
        })
        .collect();

    let relations = if with_relations {
        board
            .edges_by_act
            .get(&a.id)
            .map(|eids| {
                eids.iter()
                    .filter_map(|&eid| {
                        let e = board.edge(eid)?;
                        let (other_id, off) = if e.top_a().act == a.id {
                            (e.top_b().act, e.offset.clone())
                        } else if e.top_b().act == a.id {
                            (e.top_a().act, e.offset.negated())
                        } else {
                            return None;
                        };
                        let other = ref_map.get(&other_id)?.clone();
                        Some(BoardRelationOut {
                            other,
                            offset: off.to_vec(dims.max(off.len())),
                            strength: 1.0,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    ActivationOut {
        index: index as u32,
        neuron: a.neuron,
        pose: a.neuron,
        phase: if a.kind == Kind::Inter {
            Some(PoseOut {
                neuron: a.neuron,
                from: a.phase_id,
                to: a.phase_id,
                laps: a.lap,
            })
        } else {
            None
        },
        pose_text: if a.kind == Kind::Inter {
            format!("#{}@p{}(lap={})", a.neuron, a.phase_id, a.lap)
        } else {
            format!("#{}", a.neuron)
        },
        numbers: vec![a.phase_id as i32, a.lap as i32, a.stretch() as i32],
        kind: describe_kind(a.kind),
        frame,
        time: a.pos[0] as i64,
        position: read_places(&a.pos, dims),
        reach,
        strong: a.strong,
        on_apex: a.on_apex(),
        gone: false,
        level: a.height,
        covered_at: a.covered_at,
        covers: a.covers.iter().filter_map(|cid| ref_map.get(cid).cloned()).collect(),
        coverers: a
            .covered_by
            .and_then(|cid| ref_map.get(&cid).cloned())
            .into_iter()
            .collect(),
        fired_by: if a.kind == Kind::Inter {
            Some(encode_func_id(a.neuron, a.def_idx))
        } else {
            None
        },
        relations,
    }
}

pub(crate) fn describe_frame(
    f: &FrameRec,
    board: &Board,
    ref_map: &FxHashMap<ActId, ActRefOut>,
    with_relations: bool,
    dims: usize,
) -> FrameOut {
    let activations = f
        .acts
        .iter()
        .enumerate()
        .filter_map(|(i, &aid)| {
            let a = board.act(aid)?;
            Some(describe_activation(f.no, i, a, board, ref_map, with_relations, dims))
        })
        .collect();
    FrameOut { frame: f.no, activations }
}

pub(crate) fn to_error(message: String) -> Error {
    Error::from_reason(message)
}
