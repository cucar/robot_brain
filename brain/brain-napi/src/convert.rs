/// Pure conversions between `brain-core` values and the JS-facing structs.

use napi::bindgen_prelude::*;
use rustc_hash::FxHashMap;

use brain_core::board::{Activation, Board, Frame};
use brain_core::brain::{DictionaryEntry, FrameStats, Output};
use brain_core::core::{Policy, Position};
use brain_core::dictionary::{Function, Relation};
use brain_core::storage::NeuronFacts;
use brain_core::types::*;

use crate::types::{
    ActRefOut, ActivationOut, BoardRelationOut, BrainOptions, ChannelOut, FrameOut, FunctionOut,
    InputSpec, NeuronOut, OutputSpec, PoseOut, RelationOut, RewardSpec, StatsOut,
};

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

pub(crate) fn describe_kind(kind: NeuronKind) -> String {
    match kind {
        NeuronKind::Event => "event",
        NeuronKind::Action => "action",
        NeuronKind::Inter => "inter",
    }
    .to_string()
}

pub(crate) fn make_pos(position: &Option<Vec<i32>>) -> Position {
    let numbers: Vec<i32> = std::iter::once(0).chain(position.iter().flatten().copied()).collect();
    Position::from_slice(&numbers)
}

pub(crate) fn read_places(pos: &Position, activation_dim_count: usize) -> Vec<i32> {
    (1..activation_dim_count).map(|d| pos[d]).collect()
}

pub(crate) fn make_input(spec: &InputSpec) -> Input {
    Input {
        neuron_dimension: spec.dim,
        bucket: spec.bucket,
        pos: make_pos(&spec.position),
    }
}

pub(crate) fn make_reward(spec: &RewardSpec) -> Reward {
    Reward {
        reward: spec.reward,
        channels: spec.channels.clone().unwrap_or_default(),
        frames: spec.frames.unwrap_or(0),
    }
}

pub(crate) fn describe_output(w: &Output, activation_dim_count: usize) -> OutputSpec {
    OutputSpec {
        dim: w.neuron_dimension,
        bucket: w.bucket,
        position: read_places(&w.pos, activation_dim_count),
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
        apex_activations: stats.apex_activations as u32,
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
        dim: facts.neuron_dimension,
        bucket: facts.bucket,
        channel: facts.channel,
        alive: facts.alive,
    }
}

pub(crate) fn describe_channel(c: &Channel) -> ChannelOut {
    let activation_dimensions = c.activation_dimensions.space().iter().map(|d| *d as u32).collect();
    ChannelOut {
        channel_id: c.id,
        name: c.name.clone(),
        event_dim: c.event,
        action_dim: c.action,
        activation_dimensions,
    }
}

/// Convert one core `Relation` into the N-API `RelationOut` representation.
pub(crate) fn describe_relation(relation: &Relation, activation_dim_count: usize) -> RelationOut {

    // Extract top neuron IDs, full offset vector, and `(phase, lap)` metadata for both endpoints.
    RelationOut {
        from: relation.top_a().neuron_id,
        to: relation.top_b().neuron_id,
        offset: relation.offset.to_vec(activation_dim_count.max(relation.offset.len())),
        diff: vec![
            relation.top_a().phase_id as i32,
            relation.top_a().lap as i32,
            relation.top_b().phase_id as i32,
            relation.top_b().lap as i32,
        ],
    }
}

/// Collect the ordered bead neuron IDs along `def` (including the trailing bead for open threads).
pub(crate) fn def_nodes(def: &Function) -> Vec<u32> {

    // Walk relations in thread order, appending the final `top_b` when the function is an open thread.
    let mut nodes: Vec<u32> = Vec::with_capacity(def.phases.len());
    for (idx, relation) in def.relations.iter().enumerate() {
        nodes.push(relation.top_a().neuron_id);
        if !def.is_cycle && idx + 1 == def.relations.len() {
            nodes.push(relation.top_b().neuron_id);
        }
    }
    nodes
}

/// Convert one `DictionaryEntry` into the N-API `FunctionOut` representation.
pub(crate) fn describe_function_entry(entry: &DictionaryEntry, activation_dim_count: usize) -> FunctionOut {

    // Collect the bead node list and convert every relation along the definition.
    let nodes = def_nodes(&entry.function);
    let origin = nodes.first().copied();
    FunctionOut {
        id: entry.interneuron_id,
        description: entry.description.clone(),
        nodes,
        relations: entry
            .function
            .relations
            .iter()
            .map(|relation| describe_relation(relation, activation_dim_count))
            .collect(),
        interneuron: Some(entry.interneuron_id),
        is_cycle: entry.function.is_cycle,
        origin,
    }
}

/// Compute a 52-bit JS-safe structural hash of `def` for dictionary change detection.
pub(crate) fn stamp_def(interneuron_id: NeuronId, def: &Function) -> f64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    std::hash::Hash::hash(&(interneuron_id, &def.relations, &def.phases, def.is_cycle), &mut hasher);
    (std::hash::Hasher::finish(&hasher) & ((1u64 << 52) - 1)) as f64
}

pub(crate) fn build_ref_map(board: &Board) -> FxHashMap<ActivationId, ActRefOut> {
    let mut map = FxHashMap::default();
    for f in &board.frames {
        let all = f
            .events
            .iter()
            .chain(&f.actions)
            .chain(&f.inferred_events)
            .chain(&f.inferred_actions)
            .chain(&f.calls);
        for (idx, &activation_id) in all.enumerate() {
            map.insert(activation_id, ActRefOut { frame: f.no, index: idx as u32 });
        }
    }
    map
}

/// Convert one board `Activation` into its JS-facing `ActivationOut` inspection record.
pub(crate) fn describe_activation(
    frame: i64,
    index: usize,
    a: &Activation,
    board: &Board,
    ref_map: &FxHashMap<ActivationId, ActRefOut>,
    with_relations: bool,
    activation_dim_count: usize,
) -> ActivationOut {

    // Compute per-dimension span (`reach`) covered by `a` from its live covered base leaves.
    let window_t = board.size[0];
    let leaf_positions = collect_covered_base_positions(board, a.id);
    let reach: Vec<i32> = (0..activation_dim_count)
        .map(|d| {
            if d == 0 {
                window_t - 1
            }
            else if a.activation_dimensions.has(d) {
                dimension_span(&leaf_positions, d)
            }
            else {
                0
            }
        })
        .collect();

    // Optionally collect active outward board relations touching `a`.
    let relations = if with_relations {
        board
            .activation_edges
            .get(&a.id)
            .map(|edge_ids| {
                edge_ids.iter()
                    .filter_map(|&edge_id| {
                        let edge = board.edge(edge_id)?;
                        let (other_id, off) = if edge.top_a().activation_id == a.id {
                            (edge.top_b().activation_id, edge.offset.clone())
                        } else if edge.top_b().activation_id == a.id {
                            (edge.top_a().activation_id, edge.offset.negated())
                        } else {
                            return None;
                        };
                        let other = ref_map.get(&other_id)?.clone();
                        Some(BoardRelationOut {
                            other,
                            offset: off.to_vec(activation_dim_count.max(off.len())),
                            strength: 1.0,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    // Assemble the JS-facing activation summary record.
    ActivationOut {
        index: index as u32,
        neuron: a.neuron_id,
        pose: a.neuron_id,
        phase: if a.kind == NeuronKind::Inter {
            Some(PoseOut {
                neuron: a.neuron_id,
                from: a.phase_id,
                to: a.phase_id,
                laps: a.lap,
            })
        } else {
            None
        },
        pose_text: if a.kind == NeuronKind::Inter {
            format!("#{}@p{}(lap={})", a.neuron_id, a.phase_id, a.lap)
        } else {
            format!("#{}", a.neuron_id)
        },
        numbers: vec![a.phase_id as i32, a.lap as i32, a.stretch() as i32],
        kind: describe_kind(a.kind),
        frame,
        time: a.pos[0] as i64,
        position: read_places(&a.pos, activation_dim_count),
        reach,
        strong: a.strong,
        on_apex: a.on_apex(),
        gone: false,
        level: a.height,
        covered_at: a.covered_frame.map(|covered| (covered - a.pos[0] as i64).max(0) as u32),
        covers: a.covers.iter().filter_map(|&(cid, _, _)| ref_map.get(&cid).cloned()).collect(),
        coverers: a
            .covered_by
            .and_then(|parent| ref_map.get(&parent.activation_id).cloned())
            .into_iter()
            .collect(),
        fired_by: if a.kind == NeuronKind::Inter {
            Some(a.neuron_id)
        } else {
            None
        },
        relations,
    }
}

/// Collect live base leaf positions covered beneath `root_id`.
fn collect_covered_base_positions<'a>(board: &'a Board, root_id: ActivationId) -> Vec<&'a Position> {

    // Traverse the live cover hierarchy iteratively, collecting base activation positions.
    let mut positions = Vec::new();
    let mut stack = vec![root_id];
    while let Some(id) = stack.pop() {
        let Some(activation) = board.activation(id) else { continue; };
        if activation.kind == NeuronKind::Inter {
            stack.extend(activation.covers.iter().map(|&(child_id, _, _)| child_id));
        }
        else {
            positions.push(&activation.pos);
        }
    }
    positions
}

/// Compute the covered coordinate span (`max - min + 1`, at least `1`) along dimension `dim`.
fn dimension_span(positions: &[&Position], dim: usize) -> i32 {

    // Find the minimum and maximum coordinate along `dim` across all leaves carrying `dim`.
    let mut min_val = i32::MAX;
    let mut max_val = i32::MIN;
    for pos in positions {
        let Some(val) = pos.get(dim) else { continue; };
        min_val = min_val.min(val);
        max_val = max_val.max(val);
    }
    if min_val > max_val { return 1; }
    (max_val - min_val + 1).max(1)
}

pub(crate) fn describe_frame(
    f: &Frame,
    board: &Board,
    ref_map: &FxHashMap<ActivationId, ActRefOut>,
    with_relations: bool,
    activation_dim_count: usize,
) -> FrameOut {
    let activations = f
        .events
        .iter()
        .chain(&f.actions)
        .chain(&f.inferred_events)
        .chain(&f.inferred_actions)
        .chain(&f.calls)
        .enumerate()
        .filter_map(|(i, &activation_id)| {
            let a = board.activation(activation_id)?;
            Some(describe_activation(f.no, i, a, board, ref_map, with_relations, activation_dim_count))
        })
        .collect();
    FrameOut { frame: f.no, activations }
}

pub(crate) fn to_error(message: String) -> Error {
    Error::from_reason(message)
}
