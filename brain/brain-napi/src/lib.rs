/// N-API bindings for `brain-core`: exposes the `Brain` class to Node.js (`apps/`).

use std::cell::RefCell;
use std::path::Path;

use napi::bindgen_prelude::*;
use napi_derive::napi;
use rustc_hash::FxHashMap;

use brain_core::board::{Activation, Board, FrameRec};
use brain_core::brain::{Brain as CoreBrain, DictionaryEntry, FrameStats, Winner};
use brain_core::dictionary::{FuncDef, FuncRelation};
use brain_core::thalamus::NeuronFacts;
use brain_core::types::*;

// ── JS-facing structs ───────────────────────────────────────────────────────

#[napi(object)]
pub struct BrainOptions {
    pub h: Option<u32>,
    pub policy: Option<String>,
    pub action_policy: Option<String>,
    pub regions: Option<u32>,
    pub columns: Option<u32>,
    pub learning: Option<bool>,
}

#[napi(object)]
pub struct DimSpec {
    pub name: String,
    pub resolution: u32,
}

#[napi(object)]
pub struct ChannelSpec {
    pub name: String,
    pub event: Option<DimSpec>,
    pub action: Option<DimSpec>,
    pub axes: Option<Vec<u32>>,
}

#[napi(object)]
pub struct ChannelIds {
    pub channel_id: u32,
    pub event_dim: Option<u32>,
    pub action_dim: Option<u32>,
}

#[napi(object)]
pub struct ChannelOut {
    pub channel_id: u32,
    pub name: String,
    pub event_dim: Option<u32>,
    pub action_dim: Option<u32>,
    pub axes: Vec<u32>,
}

#[napi(object)]
pub struct ApexCounts {
    pub calls: u32,
    pub events: u32,
    pub actions: u32,
}

#[napi(object)]
pub struct InputSpec {
    pub dim: u32,
    pub bucket: u32,
    pub position: Option<Vec<i32>>,
}

#[napi(object)]
pub struct RewardSpec {
    pub reward: f64,
    pub channels: Option<Vec<u32>>,
    pub frames: Option<u32>,
}

#[napi(object)]
pub struct WinnerOut {
    pub dim: u32,
    pub bucket: u32,
    pub position: Vec<i32>,
    pub kind: String,
    pub estimate: f64,
    pub share: f64,
    pub voters: u32,
}

#[napi(object)]
pub struct StatsOut {
    pub frame: i64,
    pub levels: u32,
    pub apex_activations: u32,
    pub functions_added: u32,
    pub functions_retired: u32,
    pub voters: u32,
    pub neurons: u32,
    pub functions: u32,
    pub connections: u32,
}

#[napi(object)]
pub struct NeuronOut {
    pub id: u32,
    pub kind: String,
    pub dim: Option<u32>,
    pub bucket: u32,
    pub channel: Option<u32>,
    pub alive: bool,
}

#[napi(object)]
pub struct RelationOut {
    pub from: u32,
    pub to: u32,
    pub offset: Vec<i32>,
    pub diff: Vec<i32>,
}

#[napi(object)]
pub struct FunctionOut {
    pub id: u32,
    pub description: String,
    pub nodes: Vec<u32>,
    pub relations: Vec<RelationOut>,
    pub interneuron: Option<u32>,
    pub is_cycle: bool,
    pub origin: Option<u32>,
}

#[napi(object)]
pub struct PoseOut {
    pub neuron: u32,
    pub from: u32,
    pub to: u32,
    pub laps: u32,
}

#[derive(Clone)]
#[napi(object)]
pub struct ActRefOut {
    pub frame: i64,
    pub index: u32,
}

#[napi(object)]
pub struct BoardRelationOut {
    pub other: ActRefOut,
    pub offset: Vec<i32>,
    pub strength: f64,
}

#[napi(object)]
pub struct ActivationOut {
    pub index: u32,
    pub neuron: u32,
    pub pose: u32,
    pub phase: Option<PoseOut>,
    pub pose_text: String,
    pub numbers: Vec<i32>,
    pub kind: String,
    pub frame: i64,
    pub time: i64,
    pub position: Vec<i32>,
    pub reach: Vec<i32>,
    pub strong: bool,
    pub on_apex: bool,
    pub gone: bool,
    pub level: u32,
    pub covered_at: Option<u32>,
    pub covers: Vec<ActRefOut>,
    pub coverers: Vec<ActRefOut>,
    pub fired_by: Option<u32>,
    pub relations: Vec<BoardRelationOut>,
}

#[napi(object)]
pub struct FrameOut {
    pub frame: i64,
    pub activations: Vec<ActivationOut>,
}

// ── Conversions ─────────────────────────────────────────────────────────────

fn encode_func_id(inter: NeuronId, def_idx: usize) -> u32 {
    if def_idx == 0 {
        inter
    } else {
        ((def_idx as u32) << 20) | inter
    }
}

fn decode_func_id(id: u32) -> (NeuronId, usize) {
    let def_idx = (id >> 20) as usize;
    let inter = id & ((1u32 << 20) - 1);
    (inter, def_idx)
}

fn make_policy(options: &BrainOptions) -> Result<Policy> {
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

fn describe_kind(kind: Kind) -> String {
    match kind {
        Kind::Event => "event",
        Kind::Action => "action",
        Kind::Inter => "inter",
    }
    .to_string()
}

fn make_pos(position: &Option<Vec<i32>>) -> Pos {
    let places: Vec<i32> = position.iter().flatten().copied().collect();
    Pos::make(places.len() + 1, |d| if d == 0 { 0 } else { places[d - 1] })
}

fn read_places(pos: &Pos, dims: usize) -> Vec<i32> {
    (1..dims).map(|d| pos[d]).collect()
}

fn make_input(spec: &InputSpec) -> Input {
    Input { dim: spec.dim, bucket: spec.bucket, pos: make_pos(&spec.position) }
}

fn make_reward(spec: &RewardSpec) -> Reward {
    Reward {
        reward: spec.reward,
        channels: spec.channels.clone().unwrap_or_default(),
        frames: spec.frames.unwrap_or(0),
    }
}

fn describe_winner(w: &Winner, dims: usize) -> WinnerOut {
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

fn describe_stats(stats: &FrameStats) -> StatsOut {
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

fn describe_neuron(id: u32, facts: &NeuronFacts) -> NeuronOut {
    NeuronOut {
        id,
        kind: describe_kind(facts.kind),
        dim: facts.dim,
        bucket: facts.bucket,
        channel: facts.channel,
        alive: facts.alive,
    }
}

fn describe_channel(c: &Channel) -> ChannelOut {
    let axes = c.axes.space().iter().map(|d| *d as u32).collect();
    ChannelOut {
        channel_id: c.id,
        name: c.name.clone(),
        event_dim: c.event,
        action_dim: c.action,
        axes,
    }
}

fn describe_func_relation(r: &FuncRelation, dims: usize) -> RelationOut {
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

fn def_nodes(def: &FuncDef) -> Vec<u32> {
    let mut nodes: Vec<u32> = Vec::with_capacity(def.phases.len());
    for (i, r) in def.rels.iter().enumerate() {
        nodes.push(r.top_a().neuron);
        if !def.is_cycle && i + 1 == def.rels.len() {
            nodes.push(r.top_b().neuron);
        }
    }
    nodes
}

fn describe_function_entry(entry: &DictionaryEntry, dims: usize) -> FunctionOut {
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

fn stamp_def(inter: NeuronId, def: &FuncDef) -> f64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    std::hash::Hash::hash(&(inter, &def.rels, &def.phases, def.is_cycle), &mut hasher);
    (std::hash::Hasher::finish(&hasher) & ((1u64 << 52) - 1)) as f64
}

fn build_ref_map(board: &Board) -> FxHashMap<ActId, ActRefOut> {
    let mut map = FxHashMap::default();
    for f in &board.frames {
        for (idx, &aid) in f.acts.iter().enumerate() {
            map.insert(aid, ActRefOut { frame: f.no, index: idx as u32 });
        }
    }
    map
}

fn describe_activation(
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

fn describe_frame(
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

fn to_error(message: String) -> Error {
    Error::from_reason(message)
}

// ── The Brain class ─────────────────────────────────────────────────────────

#[napi(js_name = "Brain")]
pub struct JsBrain {
    inner: RefCell<CoreBrain>,
}

#[napi]
impl JsBrain {
    #[napi(constructor)]
    pub fn new(options: Option<BrainOptions>) -> Result<Self> {
        let options = options.unwrap_or(BrainOptions {
            h: None,
            policy: None,
            action_policy: None,
            regions: None,
            columns: None,
            learning: None,
        });
        let policy = make_policy(&options)?;
        let h = options.h.unwrap_or(256) as usize;
        let regions = options.regions.unwrap_or(1) as usize;
        let columns = options.columns.unwrap_or(1) as usize;
        let brain = CoreBrain::new(h, policy, regions, columns, options.learning.unwrap_or(true));
        Ok(JsBrain { inner: RefCell::new(brain) })
    }

    #[napi]
    pub fn declare_axis(&self, name: String) -> u32 {
        self.inner.borrow_mut().declare_axis(&name, 1) as u32
    }

    #[napi]
    pub fn declare_channel(&self, spec: ChannelSpec) -> ChannelIds {
        let mut brain = self.inner.borrow_mut();
        let axes: Vec<usize> = spec.axes.iter().flatten().map(|a| *a as usize).collect();
        let event = spec.event.as_ref().map(|d| (d.name.as_str(), d.resolution));
        let action = spec.action.as_ref().map(|d| (d.name.as_str(), d.resolution));
        let id = brain.declare_channel(&spec.name, event, action, &axes);
        let channel = &brain.channels[id as usize];
        ChannelIds {
            channel_id: id,
            event_dim: channel.event,
            action_dim: channel.action,
        }
    }

    #[napi]
    pub fn list_axes(&self) -> Vec<String> {
        self.inner
            .borrow()
            .act_dims
            .iter()
            .skip(1)
            .map(|d| d.name.clone())
            .collect()
    }

    #[napi]
    pub fn list_channels(&self) -> Vec<ChannelOut> {
        self.inner
            .borrow()
            .channels
            .iter()
            .map(describe_channel)
            .collect()
    }

    #[napi]
    pub fn process_frame(&self, inputs: Vec<InputSpec>, rewards: Vec<RewardSpec>) -> Vec<WinnerOut> {
        let inputs: Vec<Input> = inputs.iter().map(make_input).collect();
        let rewards: Vec<Reward> = rewards.iter().map(make_reward).collect();
        let mut brain = self.inner.borrow_mut();
        let winners = brain.process_frame(&inputs, rewards);
        let dims = brain.act_dims.len();
        winners.iter().map(|w| describe_winner(w, dims)).collect()
    }

    #[napi]
    pub fn reset_context(&self) {
        self.inner.borrow_mut().reset_context();
    }

    #[napi]
    pub fn get_stats(&self) -> StatsOut {
        describe_stats(&self.inner.borrow().last_stats)
    }

    #[napi]
    pub fn get_frame_number(&self) -> i64 {
        self.inner.borrow().frame_no
    }

    #[napi]
    pub fn count_living_neurons(&self) -> u32 {
        self.inner.borrow().alive as u32
    }

    #[napi]
    pub fn count_neurons(&self) -> u32 {
        self.inner.borrow().get_registry().len() as u32
    }

    #[napi]
    pub fn get_longest_reach(&self) -> i32 {
        self.inner.borrow().max_reach_t
    }

    #[napi]
    pub fn find_base_neuron(&self, dim: u32, bucket: u32) -> u32 {
        self.inner.borrow().find_base_neuron(dim, bucket)
    }

    #[napi]
    pub fn read_neurons(&self, ids: Vec<u32>) -> Result<Vec<NeuronOut>> {
        let brain = self.inner.borrow();
        let registry = brain.get_registry();
        ids.iter()
            .map(|&id| {
                registry
                    .get(id)
                    .map(|f| describe_neuron(id, f))
                    .ok_or_else(|| to_error(format!("no neuron {}", id)))
            })
            .collect()
    }

    #[napi]
    pub fn describe_neurons(&self, ids: Vec<u32>) -> Vec<String> {
        self.inner.borrow_mut().describe_neurons(&ids)
    }

    #[napi]
    pub fn count_heights(&self) -> Vec<u32> {
        self.inner
            .borrow()
            .count_heights()
            .into_iter()
            .map(|n| n as u32)
            .collect()
    }

    #[napi]
    pub fn count_functions_never_called(&self) -> u32 {
        self.inner.borrow().count_functions_never_called() as u32
    }

    #[napi]
    pub fn get_dictionary(&self) -> Vec<FunctionOut> {
        let brain = self.inner.borrow();
        let dims = brain.act_dims.len();
        brain
            .get_dictionary_entries()
            .iter()
            .map(|e| describe_function_entry(e, dims))
            .collect()
    }

    #[napi]
    pub fn read_dictionary_fingerprint(&self) -> String {
        let brain = self.inner.borrow();
        let mut descriptions: Vec<String> = brain
            .get_dictionary_entries()
            .into_iter()
            .map(|e| e.description)
            .collect();
        descriptions.sort();
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        std::hash::Hash::hash(&descriptions, &mut hasher);
        format!("{:016x}", std::hash::Hasher::finish(&hasher))
    }

    #[napi]
    pub fn read_function_stamps(&self) -> Vec<f64> {
        let brain = self.inner.borrow();
        brain
            .get_dictionary_entries()
            .iter()
            .flat_map(|e| [encode_func_id(e.inter, e.def_idx) as f64, stamp_def(e.inter, &e.def)])
            .collect()
    }

    #[napi]
    pub fn describe_functions(&self, ids: Vec<u32>) -> Vec<FunctionOut> {
        let brain = self.inner.borrow();
        let dims = brain.act_dims.len();
        ids.into_iter()
            .filter_map(|fid| {
                let (inter, def_idx) = decode_func_id(fid);
                let def = brain.defs_of(inter).get(def_idx)?;
                let entry = DictionaryEntry {
                    inter,
                    def_idx,
                    description: def.describe(inter, dims),
                    def: def.clone(),
                };
                Some(describe_function_entry(&entry, dims))
            })
            .collect()
    }

    #[napi]
    pub fn count_functions(&self) -> u32 {
        self.inner.borrow().count_functions() as u32
    }

    #[napi]
    pub fn describe_pose(&self, pose: u32) -> String {
        format!("#{}", pose)
    }

    #[napi]
    pub fn read_pose(&self, _pose: u32) -> Option<PoseOut> {
        None
    }

    #[napi]
    pub fn list_functions_of(&self, interneuron: u32) -> Vec<u32> {
        let brain = self.inner.borrow();
        (0..brain.defs_of(interneuron).len())
            .map(|idx| encode_func_id(interneuron, idx))
            .collect()
    }

    #[napi]
    pub fn canon_relation(
        &self,
        from: u32,
        to: u32,
        offset: Vec<i32>,
        diff: Option<Vec<i32>>,
    ) -> RelationOut {
        let dims = self.inner.borrow().act_dims.len();
        let off = Pos::from_slice(&offset);
        let flip = off[0] < 0 || (off[0] == 0 && (from > to || (from == to && off < off.negated())));
        if flip {
            RelationOut {
                from: to,
                to: from,
                offset: off.negated().to_vec(dims.max(off.len())),
                diff: diff.unwrap_or_default(),
            }
        } else {
            RelationOut {
                from,
                to,
                offset: off.to_vec(dims.max(off.len())),
                diff: diff.unwrap_or_default(),
            }
        }
    }

    #[napi]
    pub fn find_holder(&self, relation: RelationOut) -> Option<u32> {
        let brain = self.inner.borrow();
        let off = Pos::from_slice(&relation.offset);
        brain.find_holder(relation.from, relation.to, &off)
    }

    #[napi]
    pub fn get_board(&self, with_relations: Option<bool>) -> Vec<FrameOut> {
        let with_relations = with_relations.unwrap_or(false);
        let brain = self.inner.borrow();
        let board = brain.get_board();
        let dims = brain.act_dims.len();
        let ref_map = build_ref_map(board);
        board
            .frames
            .iter()
            .map(|f| describe_frame(f, board, &ref_map, with_relations, dims))
            .collect()
    }

    #[napi]
    pub fn count_apex(&self) -> ApexCounts {
        let brain = self.inner.borrow();
        let board = brain.get_board();
        let mut counts = ApexCounts { calls: 0, events: 0, actions: 0 };
        if let Some(last) = board.frames.back() {
            for &aid in &last.acts {
                if let Some(a) = board.act(aid) {
                    if a.on_apex() {
                        match a.kind {
                            Kind::Inter => counts.calls += 1,
                            Kind::Event => counts.events += 1,
                            Kind::Action => counts.actions += 1,
                        }
                    }
                }
            }
        }
        counts
    }

    #[napi]
    pub fn get_last_frame(&self, with_relations: Option<bool>) -> Option<FrameOut> {
        let with_relations = with_relations.unwrap_or(false);
        let brain = self.inner.borrow();
        let board = brain.get_board();
        let dims = brain.act_dims.len();
        let ref_map = build_ref_map(board);
        board
            .frames
            .back()
            .map(|f| describe_frame(f, board, &ref_map, with_relations, dims))
    }

    #[napi]
    pub fn save(&self, job_dir: String, label: String) -> Result<String> {
        let folder = self
            .inner
            .borrow_mut()
            .save(Path::new(&job_dir), &label)
            .map_err(to_error)?;
        Ok(folder.display().to_string())
    }

    #[napi]
    pub fn load(&self, job_dir: String, label: String) -> Result<()> {
        self.inner
            .borrow_mut()
            .load(Path::new(&job_dir), &label)
            .map_err(to_error)
    }

    #[napi]
    pub fn save_context(&self, job_dir: String, label: String) -> Result<String> {
        let folder = self
            .inner
            .borrow()
            .save_context(Path::new(&job_dir), &label)
            .map_err(to_error)?;
        Ok(folder.display().to_string())
    }

    #[napi]
    pub fn load_context(&self, job_dir: String, label: String) -> Result<()> {
        self.inner
            .borrow_mut()
            .load_context(Path::new(&job_dir), &label)
            .map_err(to_error)
    }
}
