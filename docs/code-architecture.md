# Code Architecture

How the UCAR machine of [algorithm.md](algorithm.md) is structured in code: the layers from the Rust core to the
Node.js jobs, the high-level object model (`Brain`, `Board`, `Thalamus`, `Neuron`), the exact frame pipeline, and
persistence. The specification itself lives in [algorithm.md](algorithm.md); multi-threaded parallelization lives
in [proposals/parallelization.md](proposals/parallelization.md).

---

## The Layers

| Layer | Where | What it does |
| --- | --- | --- |
| The core | `brain/brain-core` (Rust) | The machine: `Brain`, `Board`, `Thalamus`, `Neuron`, recognition, learning, rewards, inference, backup |
| The addon | `brain/brain-napi` (Rust, N-API) | Exposes `Brain` to Node.js with typed options, channels, inputs, shifts, rewards, and inspection reads |
| The library | `libs/node` (`robot-brain`) | Re-exports the addon with the `Job` base class and runner every job uses |
| The jobs | `apps/*/jobs` | Declare channels and feed frames: stocks, text, MNIST, shapes, tap |
| The benchmarks | `apps/benchmarks` | Runs the benchmark suite with fixed settings and compares stdout with `docs/demos/output` |

Build the native addon with `brain/build.ps1` (Windows) or `brain/build.sh` (Linux/macOS), which compiles
`brain-napi` in release mode and copies the binary to `brain/brain-napi/brain-napi.node`.

---

## High-Level Object Model

```text
Brain (frame orchestrator, config, channels, pending_weak, ledger)
 ├── Board     — ephemeral sliding-window state (no Thalamus dependency)
 │     ├── activations, frames, edges (lifted stacks + precomputed RelationMatches)
 │     ├── PositionIndex per retained frame (spatial neighbor lookup)
 │     └── fits, FitIndex, fitter (fit assembly & incremental greedy election)
 └── Thalamus  — durable neuron store & stateless matcher (no Board dependency)
       ├── Registry (fixed metadata + alive flag per NeuronId)
       ├── matcher (stateless edge-stack & Call-layer matching)
       └── Neurons (base neurons & interneurons)
             ├── def: Option<FuncDef> (owned function definition, monotonic phase/relation IDs)
             ├── function_index & used_by (reverse indexes over living functions)
             ├── history: VecDeque<Observation> (H-bounded: edges, absorbed, inner, rewards)
             └── edge_index, relation_index, outcome_index (derived indexes rebuilt on load)
```

The key boundary is **strict separation between `Board` and `Thalamus`**:
- **`Brain`** coordinates both, translating between board activations/edges and durable neuron state.
- **`Board`** knows nothing about `Thalamus` or `Neuron` internals. It owns activations, lifted edges, spatial
  indexes, stored `RelationMatch`es on edges, fit assembly, and greedy election.
- **`Thalamus`** knows nothing about `Board`. It owns the `Neuron` population and `Registry`, matches edge stacks
  against `function_index` / `FuncDef`s, and applies observation, reward, and decommissioning updates to neurons.
- **`Neuron`** owns its `H`-bounded `Observation` ring (neighborhoods + rewards), its derived indexes, and (for
  interneurons) its single `FuncDef`.

---

## Module Layout (`brain/brain-core/src/`)

| Module | Contents |
| --- | --- |
| `brain/` | `Brain` orchestrator (`brain.rs`), outcome & reward recording (`connect.rs`), live voting & resolution (`selection.rs`), decommissioning (`death.rs`), higher-level expansion (`expansion.rs`, under construction) |
| `board/` | Sliding-window `Board` (`board.rs`), `Activation`, `ActivationState`, `Edge`, `PositionIndex`, `Fit`, `FitRank`, `FitIndex`, and pure-board fit assembly (`fitter.rs`) |
| `recognition/` | Per-wave recognition coordinator (`recognize.rs`) and `FrameActivity` |
| `learning/` | `learn_frame` (`learn.rs`), `Leave`/`Cut-Split`/`Inline-Merge`/`Join` (`update.rs`), and `Create` waves (`create.rs`) |
| `storage/` | `Thalamus` (`thalamus.rs`), stateless matcher (`matcher.rs`), `Registry`, `Neuron` (`neuron.rs`), and derived index data (`edge_index_data.rs`, `relation_index_data.rs`, `outcome_index_data.rs`) |
| `dictionary/` | Origin-free `FuncDef` (`func_def.rs`) and `Relation` stack matching (`relation.rs`) |
| `core/` | `Position`, `Offset`, `ActivationDimensions`, `EdgeSnapshot`, and `Policy` |
| `backup/` | JSON snapshot save/load (`backup.rs`, `neuron_dump.rs`, `types.rs`) |

---

## The Frame Flow (`Brain::process_frame`)

`Brain::process_frame(inputs, rewards)` advances `frame_no` by `1` and runs one deterministic pipeline:

1. **`start_frame`** (`brain.rs` → `Board` → `Thalamus`):
   - `Board::start_frame` advances the time origin by `+1` and opens a new `Frame` record holding `rewards`.
   - `Brain` admits strong world `inputs` first and unconfirmed `pending_weak` predictions second via
     `Board::activate_input` / `activate_base`, which queries `PositionIndex` to spawn radius-1 base edges
     (`{-1, 0, +1}^d`) lifting any prior-frame neighbor stacks.
   - When `learning` is enabled, `Brain` collects snapshots of new edges for admitted base activations and their
     prior-frame neighbors and writes them to `Thalamus::observe`, recording active neurons in `FrameActivity`.
2. **`recognize_frame`** (`recognize.rs` → `Thalamus` → `Board`):
   - Runs synchronous recognition waves to a fixed point without mutating any `FuncDef`.
   - Each wave sends frontier edge stacks (and internal Call layers) to `Thalamus::match_edge_stacks` /
     `match_call_layer`, then hands the resulting `RelationMatch`es to `Board::apply_best_fit`.
   - `Board` assembles candidate `Fit`s (`fitter.rs`), indexes them in `FitIndex`, and drains non-overlapping
     winning fits (creating new Calls or extending live Calls in place, including covered advancing cycles),
     absorbing internal edges and lifting outside edges in place.
   - `Brain` syncs `Thalamus` observations for each applied fit (new Call observation, covered children's
     `covered_by`, lifted peer edges, and ancestor extensions) and repeats on newly lifted edges until a wave
     elects nothing.
3. **`learn_frame`** *(learning only)* (`learning/update.rs`, `learning/create.rs`):
   - **`update_functions`:** Over touched interneurons and `used_by` parents of frame-activated neurons, runs
     (1) `Leave`, (2) `Cut-Split`, (3) `Inline-Merge` (rewriting `Observation`s, live `Board` Calls/edges, and
     reward phases), and (4) `Join` on open threads. Mutated interneurons refresh their stored edge matches on
     `Board`, and `Join` / `Inline-Merge` immediately recognize the updated interneuron on standing edges.
   - **`create_functions`:** Runs creation waves over remaining strong uncovered edges (`support >= 3`), picking
     the highest-priority group one at a time, allocating a 1-relation interneuron in `Thalamus`, and immediately
     recognizing it on `Board` via `recognize_edges`.
4. **`process_rewards`** *(learning only)* (`brain/connect.rs` → `Thalamus`):
   - Collects strong apex activations of `frame_no`, this frame's rewards, and (under `ActionPolicy::Nothing`)
     silent action dimensions.
   - For every strong live activation not covered before `frame_no` (across its current tip and `past_tips` within
     window `1..=T`), writes new `RewardOutcome`s and distributes multi-frame reward shares to earlier frames via
     `Thalamus::record_outcomes`.
5. **`board.prune_outside`** (`board/board.rs`):
   - Drops activations whose bounds `lo..=hi` left the sliding window `[-(T-1)..=0] × [0..X) × [0..Y)`, removes
     edges whose base or top endpoints left, expires old `Frame` records (carrying surviving Calls forward),
     updates `frame_positions` and `fit_index`, and trims dead `covers` / aged `past_tips`.
6. **`decommission_neurons`** *(learning only)* (`brain/death.rs` → `Thalamus`):
   - Retires every empty interneuron on `self.ledger` with no activation left on `Board`, scrubs it from `used_by`
     parents (cascading if a parent empties), and calls `Neuron::forget_neurons` across living neurons.
7. **`infer`** (`brain/selection.rs` → `Board` → `Thalamus`):
   - Gathers eligible voters in `0 <= age < T`, their `covered_by` chains, and each voter's live board neighbor keys
     `C` from `Board`, reads `1 + Jaccard(C, P)` neighbor-weighted consequence summaries via the fused end-of-frame op
     (`Neuron::summarize_consequences_weighted`, using `outcome_index` for the `1.0` base plus `edge_index` for
     matched rows), silences covered activations where any covering ancestor proposes, tallies weighted ballots per
     `(neuron_dimension, position)`, resolves one winner per dimension (applying dynamic untried-action exploration
     when all action estimates are negative), and stashes the winners in `pending_weak` for the next frame.
8. **`finish_frame`** (`brain/brain.rs`):
   - Snapshots `FrameStats` (`base_activations`, `apex_activations`, `levels`, `added`, `retired`, `neurons`,
     `patterns`, `connections` = total outcome count, `voters`, `voters_above_base`, `elapsed_ms`) and stores
     `last_inference`.

---

## Settings (`BrainOptions`)

Configured when constructing a `Brain`:

| Option | Default | Role |
| --- | --- | --- |
| `h` | `256` | Depth of every neuron's `Observation` ring |
| `t` | `10` | Temporal board window size `T` (used if `activationDimensions` omits time or is omitted) |
| `activationDimensions` | `[{ name: "time", size: t }]` | Ordered board axes (time first, then spatial axes), each with `size >= 1` |
| `policy` | `"eventsToActions"` | `past` / `future` neighborhood policy (`"allOn"` or `"eventsToActions"`) |
| `actionPolicy` | `"leastBad"` | Action output when every candidate is negative and no untried action remains (`"leastBad"` or `"nothing"`) |
| `learning` | `true` | When `false`, skips `learn_frame`, `process_rewards`, `decommission_neurons`, and observation writes |

*(Frozen evaluation loads a saved backup into a new `Brain` constructed with `learning: false`.)*

---

## Persistence (`backup/`)

Two headerless CSV snapshot pairs save and restore state independently (zero `serde` dependency):

| Snapshot | Path | What it stores | Rebuilt on load |
| --- | --- | --- | --- |
| Brain backup (`save` / `load`) | `<jobDir>/backups/<label>/` (12 headerless CSVs) | `brain.csv`, `activation_dimensions.csv`, `channels.csv`, `neuron_dimensions.csv`, `neurons.csv`, `functions.csv`, `function_relations.csv`, `observations.csv`, `observation_edges.csv`, `observation_inner.csv`, `observation_rewards.csv`, `ledger.csv` (directly loadable into MySQL via `apps/db/import.js`) | `function_index`, `used_by`, `edge_index`, `relation_index`, `outcome_index` |
| Context (`saveContext` / `loadContext`) | `<jobDir>/contexts/<label>/` (5 headerless CSVs) | `context.csv` (`origin`, next IDs), `frames.csv`, `activations.csv`, `edges.csv`, and `pending_weak.csv` | `frame_positions` (`PositionIndex` per frame) and per-edge `relation_matches` |

Timestamped backups under label `"latest"` retain the 10 most recent folders.

---

## Node Addon (`brain-napi`) & `Job` (`libs/node`)

The N-API `Brain` class exposes:
- **Setup:** `new Brain(options)`, `declareChannel({ name, event, action, activationDimensions })`
- **Execution:** `shift(deltas)` (explicit spatial window shift), `processFrame(inputs, rewards)` (returns winners for `frame_no + 1`), `resetContext()` (clears `Board` and `pending_weak`, keeps learned neurons)
- **Inspection:** `getStats`, `getFrameNumber`, `countLivingNeurons`, `countNeurons`, `getLongestReach` (returns `T`), `findBaseNeuron`, `readNeurons`, `describeNeurons`, `countHeights`, `countFunctions`, `countFunctionsNeverCalled`, `getDictionary`, `readDictionaryFingerprint`, `readFunctionStamps`, `describeFunctions`, `getBoard`, `getLastFrame`, `countApex`
- **Persistence:** `save`, `load`, `saveContext`, `loadContext`

`Job` (`libs/node/src/job.js`) wraps `Brain` for all runnable jobs in `apps/`: parses CLI flags (`--save-brain`, `--load-brain`, `--save-context`, `--load-context`, `--disable-learning`), constructs or loads the brain, declares channels, runs `executeJob()`, prints summaries, and saves backups on completion or Ctrl+C. `runJob(import.meta, MyJob)` runs a job when invoked directly.
