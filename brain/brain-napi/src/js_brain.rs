/// The `Brain` class exposed to Node.js.

use std::cell::RefCell;
use std::path::Path;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use brain_core::brain::{Brain as CoreBrain, DEFAULT_T};
use brain_core::core::Offset;
use brain_core::types::*;

use crate::convert::*;
use crate::types::*;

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
            t: None,
            activation_dimensions: None,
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
        let t = match options.t {
            Some(0) => return Err(Error::from_reason("t must be >= 1")),
            Some(v) => v as i32,
            None => DEFAULT_T,
        };
        let mut activation_dimensions = vec![ActivationDimension {
            name: "time".into(),
            radius: 1,
            size: t,
        }];
        if let Some(spatial) = options.activation_dimensions {
            for spec in spatial {
                if spec.size == 0 {
                    return Err(Error::from_reason(format!(
                        "activation dimension '{}' size must be >= 1",
                        spec.name
                    )));
                }
                activation_dimensions.push(ActivationDimension {
                    name: spec.name,
                    radius: 1,
                    size: spec.size as i32,
                });
            }
        }
        let brain = CoreBrain::new(
            h,
            policy,
            regions,
            columns,
            options.learning.unwrap_or(true),
            activation_dimensions,
        );
        Ok(JsBrain { inner: RefCell::new(brain) })
    }

    #[napi]
    pub fn declare_channel(&self, spec: ChannelSpec) -> ChannelIds {
        let mut brain = self.inner.borrow_mut();
        let activation_dimensions: Vec<usize> = spec
            .activation_dimensions
            .iter()
            .flatten()
            .map(|a| *a as usize)
            .collect();
        let event = spec.event.as_ref().map(|d| (d.name.as_str(), d.resolution));
        let action = spec.action.as_ref().map(|d| (d.name.as_str(), d.resolution));
        let id = brain.declare_channel(&spec.name, event, action, &activation_dimensions);
        let channel = &brain.channels[id as usize];
        ChannelIds {
            channel_id: id,
            event_dim: channel.event,
            action_dim: channel.action,
        }
    }

    #[napi]
    pub fn list_activation_dimensions(&self) -> Vec<String> {
        self.inner
            .borrow()
            .activation_dimensions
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
    pub fn shift(&self, deltas: Vec<i32>) {
        let mut brain = self.inner.borrow_mut();
        // `deltas` names each spatial activation dimension in index order; time is owned by `process_frame`.
        let activation_dim_count = brain.activation_dimensions.len();
        let offset = Offset::make(activation_dim_count, |d| {
            Some(if d == 0 { 0 } else { deltas.get(d - 1).copied().unwrap_or(0) })
        });
        brain.shift(&offset);
    }

    #[napi]
    pub fn process_frame(
        &self,
        inputs: Vec<InputSpec>,
        rewards: Vec<RewardSpec>,
    ) -> Vec<OutputSpec> {
        let inputs: Vec<Input> = inputs.iter().map(make_input).collect();
        let rewards: Vec<Reward> = rewards.iter().map(make_reward).collect();
        let mut brain = self.inner.borrow_mut();
        let winners = brain.process_frame(&inputs, rewards);
        let activation_dim_count = brain.activation_dimensions.len();
        winners.iter().map(|w| describe_output(w, activation_dim_count)).collect()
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
        self.inner.borrow().time_size()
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

    /// Return the number of living functions whose observation history is still empty.
    #[napi]
    pub fn count_functions_never_called(&self) -> u32 {
        self.inner.borrow_mut().count_functions_never_called() as u32
    }

    /// Return all living dictionary functions formatted for JS callers.
    #[napi]
    pub fn get_dictionary(&self) -> Vec<FunctionOut> {

        // Fetch all living dictionary entries and convert each to `FunctionOut`.
        let mut brain = self.inner.borrow_mut();
        let activation_dim_count = brain.activation_dimensions.len();
        brain
            .get_dictionary_entries()
            .iter()
            .map(|e| describe_function_entry(e, activation_dim_count))
            .collect()
    }

    /// Return a deterministic hex fingerprint of all living dictionary descriptions.
    #[napi]
    pub fn read_dictionary_fingerprint(&self) -> String {

        // Collect sorted dictionary descriptions and hash them into a 64-bit hex digest.
        let mut brain = self.inner.borrow_mut();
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

    /// Return flattened `[interneuron_id, structural_stamp, ...]` pairs for every living function.
    #[napi]
    pub fn read_function_stamps(&self) -> Vec<f64> {

        // Hash each living dictionary entry into a JS-safe 52-bit stamp paired with its ID.
        let mut brain = self.inner.borrow_mut();
        brain
            .get_dictionary_entries()
            .iter()
            .flat_map(|e| [e.interneuron_id as f64, stamp_def(e.interneuron_id, &e.function)])
            .collect()
    }

    /// Describe the requested interneuron functions in the order given.
    #[napi]
    pub fn describe_functions(&self, ids: Vec<u32>) -> Vec<FunctionOut> {

        // Fetch requested dictionary entries via parallel dispatch and format each into a JS `FunctionOut`.
        let mut brain = self.inner.borrow_mut();
        let activation_dim_count = brain.activation_dimensions.len();
        brain
            .get_dictionary_entries_for(&ids)
            .iter()
            .map(|entry| describe_function_entry(entry, activation_dim_count))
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

    /// Return `[interneuron]` when `interneuron` currently holds a living function, or empty otherwise.
    #[napi]
    pub fn list_functions_of(&self, interneuron: u32) -> Vec<u32> {
        let brain = self.inner.borrow();
        if brain.has_function(interneuron) { vec![interneuron] } else { Vec::new() }
    }

    #[napi]
    pub fn canon_relation(
        &self,
        from: u32,
        to: u32,
        offset: Vec<i32>,
        diff: Option<Vec<i32>>,
    ) -> RelationOut {
        let activation_dim_count = self.inner.borrow().activation_dimensions.len();
        let off = Offset::from_slice(&offset);
        let flip = off[0] < 0 || (off[0] == 0 && (from > to || (from == to && off < off.negated())));
        if flip {
            RelationOut {
                from: to,
                to: from,
                offset: off.negated().to_vec(activation_dim_count.max(off.len())),
                diff: diff.unwrap_or_default(),
            }
        } else {
            RelationOut {
                from,
                to,
                offset: off.to_vec(activation_dim_count.max(off.len())),
                diff: diff.unwrap_or_default(),
            }
        }
    }

    /// Find the first interneuron indexed for `relation` via parallel column dispatch.
    #[napi]
    pub fn find_holder(&self, relation: RelationOut) -> Option<u32> {
        let mut brain = self.inner.borrow_mut();
        let off = Offset::from_slice(&relation.offset);
        brain.find_holder(relation.from, relation.to, &off)
    }

    #[napi]
    pub fn get_board(&self, with_relations: Option<bool>) -> Vec<FrameOut> {
        let with_relations = with_relations.unwrap_or(false);
        let brain = self.inner.borrow();
        let board = brain.get_board();
        let activation_dim_count = brain.activation_dimensions.len();
        let ref_map = build_ref_map(board);
        board
            .frames
            .iter()
            .map(|f| describe_frame(f, board, &ref_map, with_relations, activation_dim_count))
            .collect()
    }

    #[napi]
    pub fn count_apex(&self) -> ApexCounts {
        let brain = self.inner.borrow();
        let board = brain.get_board();
        let mut counts = ApexCounts { calls: 0, events: 0, actions: 0 };
        if let Some(last) = board.frames.back() {
            let on_apex = |activation_id: &ActivationId| board.activation(*activation_id).map_or(false, |a| a.on_apex());
            counts.events = last.events.iter().chain(&last.inferred_events).filter(|a| on_apex(a)).count() as u32;
            counts.actions = last.actions.iter().chain(&last.inferred_actions).filter(|a| on_apex(a)).count() as u32;
            counts.calls = last.calls.iter().filter(|a| on_apex(a)).count() as u32;
        }
        counts
    }

    #[napi]
    pub fn get_last_frame(&self, with_relations: Option<bool>) -> Option<FrameOut> {
        let with_relations = with_relations.unwrap_or(false);
        let brain = self.inner.borrow();
        let board = brain.get_board();
        let activation_dim_count = brain.activation_dimensions.len();
        let ref_map = build_ref_map(board);
        board
            .frames
            .back()
            .map(|f| describe_frame(f, board, &ref_map, with_relations, activation_dim_count))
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
