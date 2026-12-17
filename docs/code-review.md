# Code Review & Cleanup Tracker (`wavefront`)

Living checklist of every unreviewed change, open design decision, documentation update, rename, and structural refactor carried forward from the `wavefront` algorithm updates (`docs/algorithm-updates.md` + voting/silence refinements + bugs 1, 3, 4, 5).

**How to use this file:**
- Work through one section at a time in a fresh session.
- **Review for correctness and design flaws first** (defer refactors to Sections 6–8).
- Delete each section as soon as it is reviewed/resolved; delete this file when empty.

**Checkpoint state at commit:**
- 24/24 `brain-core` unit tests pass; zero warnings in debug, test, and release builds.
- All 19 quick benchmarks pass (~24s total).
- Note: `docs/benchmarks/output/` currently reflects the run *before* the `D2` tie-break (`create.rs`) and `PositionIndex` edits; re-record after review settles.

---

## 1. Remaining `Board` & `Position` Review

Already reviewed in `brain-core/src/board/board.rs`: `Board::new` / `size` / `origin` / `policy`, `shift`, `start_frame`, `add_base_activation`, `is_inside`, `PositionIndex` (`board/position_index.rs`), `find_neighbors`, `insert_base_edge`, `orient_pair`, `Frame` field split, `ActivationDimensions` (`core/activation_dimensions.rs`).

Still to review:
- [ ] **`board.rs` — `cover_new_call` & `remove_edge`:** lifting outside edges in place, internal edge absorption, `covered_by` 1-to-1 coverage.
- [ ] **`board.rs` — `extend_live_call` & `file_under_frame`:**
  - Bug 4 fix: extended Call is filed under the frame its tip stands in.
  - Option C (extension under cover): covered advancing cycle keeps extending; ancestor bounds grow while `pos` stays; exit edges lift onto ancestors.
- [ ] **`board.rs` — `inline_child_calls` / `relabel_bare_child_call` / `absorb_child_call`:** live board rewrite during Seamless Inline-Merge.
- [ ] **`board.rs` — Lookups & `prune_outside`:** `act`, `act_mut`, `edge`, `find_apex`, `list_covering_states`; window pruning keeps a Call while its `lo..=hi` meets the board, drops an edge when either base or top activation leaves, removes spatially scrolled base activations from `position_indexes`.
- [ ] **`board/activation.rs` & `board/types.rs`:** removal of `reach_t`, `max_reach_t`, `span_s`, `Inference`, `Activation.inferences`; `lo`/`hi`/`pos`, `past_tips`, `LiveExtension`.
- [ ] **`core/position.rs`:** `[Option<i32>; 4]` inline + `extra: Vec<Option<i32>>` (trimming trailing `None`s). Verify the places where a missing dimension still reads as `0`: Call bounds over children with different dimensions, outcome offset from a Call whose tip lacks a dimension, proposal/silence positions, JS output.
- [ ] **Cleanup noted during `insert_base_edge` review:** `Board.edge_by_base` is now write-only (never read outside the duplicate guard in `insert_base_edge`, which is structurally unreachable since edges spawn before indexing in `position_indexes`), and `top_a_act == top_b_act` in `insert_base_edge` is also unreachable. Decide whether to remove both.

---

## 2. Rewards, Outcomes & Live Voting (Priority 1 — Audit First)

This scope drove the `ten-stocks` jump and the `tap` / `kgc` fixes; audit carefully for correctness and any accidental lookahead.

- [ ] **Storage refactor (`storage/neuron.rs`, `storage/types.rs`, `storage/thalamus.rs`):**
  - `HistoryRow` → `Observation` (holds both neighborhood and `Observation.rewards`).
  - `Conn`, `ConnectionWrite`, `Neuron.connections`, `storage/conn.rs`, and `infer_board` deleted.
  - Check unbounded `Observation.rewards` growth on an advancing Call that extends for a long time.
- [ ] **Outcome & reward recording (`brain/connect.rs`):**
  - `connect_board` replaced with `record_outcomes` / `record_rewards`.
  - Outcomes recorded at age `1..=T`; past tips of an extended Call record outcomes, only the current tip votes.
  - Check `RewardOutcome.frame` (extra field not in the spec tuple, used so delayed reward shares find the occurrence they pay).
  - Check unscoped rewards: pays every recorded outcome of the frame (`§7.1` table) vs. `R33` text ("base actions").
  - Check base targets only (interneuron targets skipped).
- [ ] **Live Observation voting (`brain/selection.rs`):**
  - Votes read live from `Observation.rewards` at age `0..T`.
  - Verify the actual weighting/normalization in place (`wavefront_alpha` refinements — evolved from `max |r|` / equal weight to **mean `|r|` normalization + `sqrt(n) * (1 + height)` evidence/hierarchy weighting + `1 / (fno - hi[0] + 1)` recency decay**).
  - Verify `R48` 1-to-1 electorate inhibition (silencing covered children) and dynamic vote-time `R37` (untried action exploration without writing an observation).
- [ ] **`Silent(dim)` outcomes on `ActionPolicy::Nothing` dimensions (`connect.rs`, `selection.rs`, `neuron.rs`):**
  - Check the three implementation choices:
    1. Dimension silence tested against any strong action activation of that dimension in the frame (not apex-only).
    2. A voter that observed only silence at a position adds no untried action (cannot trigger exploration).
    3. `Output.voters`, `stats.connections`, and neuron descriptions include silent voters/outcomes (`silent dimN`).
- [ ] **Design change — Remove `ActionPolicy`:** replace `ActionPolicy::LeastBad` / `ActionPolicy::Nothing` (and `Silent(dim)` special-casing) with an explicit `"no action"` action bucket. Evaluate impact on `tap`, stocks, and MNIST.

---

## 3. Recognition Updates & Bug Fixes

- [ ] **Seamless Inline-Merge (`learning/update.rs`, `storage/neuron.rs`, `board/board.rs`):**
  - Bare and stacked stacks, live Call rewrite, live edge stack rewrite, and `Observation.rewards` phase remap.
  - `hist_changed` set when `covered_by` changes.
- [ ] **Extension under cover — Option C (`recognition/fitter.rs`, `recognition/elector.rs`, `recognition/recognize.rs`):**
  - Covered advancing cycle continues extending under its cover; ancestor bounds grow and exit edges lift onto ancestors.
- [ ] **Bug 1 fix (`recognition/recognize.rs`):**
  - `mutated_defs` re-probes edges at live Calls whose definition changed in the previous frame's learning (`Update`).
  - Note: currently triggers on *every* learning `Update` mutation (Leave, Cut-Split, Inline-Merge, Join), not only Join — verify whether that scope is intended.
- [ ] **Bug 3 fix (`learning/create.rs`) — FLAGGED AS PROBLEMATIC:**
  - Full stack equality condition (`end_a == end_b`) + `holds_stripped_self_relation` guard against building `F → F` when `F` already holds the stripped relation.
  - **Check carefully:** this caused MNIST to converge later because a relation between two Calls of the same function at different laps is born a thread instead of a cycle and takes longer to close. Verify whether the fix is right or needs refinement.
- [ ] **Tie-breaking & same-frame Join/Create notes:**
  - `create.rs` now breaks ties by `D2` older neurons (`older_relation`), **but `fitter.rs` (`L78`, `L218`) still breaks equal-error edge ties by `EdgeId` (`eid < beid`)**, making `three-stocks`, `four-stocks`, and `two-six-bar-laps` sensitive to edge creation order.
  - Learning `Join` + `Create` in the same frame: when a relation between two threads joins one of them, `Create` can also spawn a temporary function for the lifted relation on the same frame (which leaves/merges a few laps later).

---

## 4. N-API, Backup, Death, Tests & JS Jobs

- [ ] **N-API boundary (`brain-napi/src/js_brain.rs`, `types.rs`, `convert.rs`, `index.d.ts`, `libs/node/src/job.js`):**
  - `BrainOptions.t`, `BrainOptions.activationDimensions` (with required `size >= 1`), `processFrame` `shift`.
  - Changed JS meanings to verify: `getLongestReach()` returns `T`, `stats.connections` is outcome count, `Output.estimate` is normalized estimate (`0` for events).
- [ ] **Backup & Context (`backup/backup.rs`, `backup/neuron_dump.rs`, `backup/types.rs`):**
  - `size >= 1` validation on load, `rebuild_position_indexes`, `Board::new(size, policy)`, compatibility of saved `brain.json` / `context.json`.
- [ ] **Decommissioning (`brain/death.rs`):** liveness check against live Calls on the board.
- [ ] **Unit tests (`brain-core/src/tests.rs`):** review the 17 new/rewritten tests (24 total) for accuracy and remove any dead or redundant tests.
- [ ] **Spatial JS jobs (`apps/mnist/jobs/test.js`, `apps/shapes/jobs/shapes.js`, `moved-two.js`, `varied-two.js`):** verify declared spatial board sizes match each job's grid.
- [ ] **Full `ten-stocks` verification:** re-run full 5,373-frame `ten-stocks` once code review is complete to confirm the result still holds after `D2` tie-break, `PositionIndex`, and any review fixes.

---

## 5. Documentation Updates

- [ ] **Update `docs/algorithm.md`** with the refinements from `wavefront_alpha`:
  - Mean `|r|` normalization + `sqrt(n) * (1 + height)` evidence/hierarchy weighting + `1 / (fno - hi[0] + 1)` recency decay.
  - `Silent(dim)` outcomes on `ActionPolicy::Nothing` dimensions (or updated rule if `ActionPolicy` is replaced with `"no action"`).
  - Verify `D9` (all activation dimensions require `size >= 1`) and `R50` (`D2` older neurons on tie — already updated at line 1326).
- [ ] **Update `docs/bugs.md`:** mark Bugs 1, 3, 4, and 5 fixed once verified.
- [ ] **Re-record `docs/benchmarks/output/`** and update demo tables in `docs/stock-demos.md`, `docs/shape-demos.md`, `docs/mnist-demos.md`, `docs/text-demos.md`, `docs/tap-demos.md`.
- [ ] **Delete `docs/algorithm-updates.md`** once all scopes above are reviewed and committed.
- [ ] **Clean up untracked scratch outputs** in `apps/benchmarks/got/uncommitted/`.

---

## 6. Dead Code Removal

- [ ] Remove dead tests and unused methods across `brain-core` and `brain-napi`.
- [ ] Remove or resolve `brain/brain-core/src/brain/expansion.rs` (currently `#[allow(dead_code)]`).
- [ ] Remove `Board.edge_by_base` (write-only) and unreachable `top_a_act == top_b_act` check in `insert_base_edge` (from Section 1).
- [ ] Clean up any CRLF-only diff on `brain/.cargo/config.toml`.

---

## 7. Class Renames & Moving Free Functions onto Classes (Separate Pass)

Verify all 19 quick benchmarks are byte-identical before committing this pass.

### Class renames
| Current | Role | Target |
|---|---|---|
| `FuncRelation` / `FuncDef` | One directed relation link / one function definition owned by an interneuron | `Relation` / `FunctionDef` |
| `Registry` / `NeuronFacts` | Read-only neuron metadata table (`kind`, `neuron_dimension`, `bucket`, `channel`, `alive`) | `NeuronRegistry` / `NeuronMetadata` |
| `ActivateItem` | Batch payload carrying `(act, phase, edges, absorbed, inner)` to record an observation | `ObservationInput` |
| `CandidateFit` / `RankedFit` | Scored fit on the board + thin `Ord` heap wrapper for Greedy Election | Merge `Ord` onto `CandidateFit` (or keep `RankedFit` private inside `Elector`) |
| `FrameActivity` | Tracks neurons/interneurons touched during recognition so learning only inspects them | Keep `FrameActivity` |
| `PendingCallData` | Temporary `{ inner, absorbed }` held between Election and batch activation | `PendingObservation` |
| `JoinCand` | One candidate edge priced during learning `Join` | `JoinCandidate` |
| `Group` | Local helper in learning `Create` grouping identical standing edges to pick best Create candidate | `CreateCandidate` |
| `FrameStats` | Per-frame telemetry counters | Keep `FrameStats` |
| `DictionaryEntry` | Read-only export of one living function | Keep `DictionaryEntry` |
| `ApexEntry` | Internal snapshot of one strong apex activation during reward attribution | `ApexSnapshot` |
| `Cand` | Local vote accumulator inside selection (`{ share, weighted }`) | `VoteCandidate` |
| `BrainDump` / `ContextDump` / `NeuronDump` | JSON serialization snapshots (`NeuronDump` is already in `backup/neuron_dump.rs`) | Decide: `BrainBackup` / `ContextBackup` / `NeuronBackup` or keep `*Dump` |
| `brain-napi` `*Spec` / `*Out` / `ApexCounts` / `ChannelIds` (18 structs) | Plain JS boundary DTOs required by `napi-rs` | Keep in `brain-napi/src/types.rs` (preserves JS API compatibility) |

*(Already deleted: `Inference`, `ConnectionWrite`. Keep `listeners` vs. `used_by` distinct: `listeners` = recognition trigger map `(neighbor, offset) -> interneurons`; `used_by` = reverse parent list `(parent, stack_depth)` for learning & `R38` decommissioning.)*

### Move free functions onto classes
- [ ] **`dictionary/`:** Move `score_end_stack`, `match_oriented`, `match_snap_either` onto `Relation` (`dictionary/relation.rs`) — zero free functions.
- [ ] **`recognition/`:** Move free functions in `fitter.rs` / `elector.rs` (`fit_open_thread`, `fit_closed_shape`, `fit_advancing_cycle`, `fit_extend_live_call`, `fit_extend_non_advancing_call`, `find_and_fit`, `elect_fits`) onto classes.
- [ ] Run all 19 benchmarks (confirm identical) and commit.

---

## 8. Split `Brain` & Move `Board` + `Registry` to `Brain` (Separate Pass)

Verify all 19 quick benchmarks are byte-identical before committing this pass.

- [ ] Break `fitter.rs` (~906 lines) and `elector.rs` into real classes:
  - `Fitter` (`recognition/fitter.rs`, split into `thread_fitter.rs` / `cycle_fitter.rs` / `extension_fitter.rs` if needed)
  - `Elector` (`recognition/elector.rs`)
- [ ] Break `recognition/recognize.rs` and `learning/` (`learn.rs`, `update.rs` ~1,270 lines, `create.rs`) out of `impl Brain` into focused classes (~150–300 lines each):
  - `Recognizer` (`recognition/recognizer.rs`) — recognition fixed-point loop
  - `Pruner` (`learning/pruner.rs`) — `R18` Leave
  - `Splitter` (`learning/splitter.rs`) — `R54` Cut-Split
  - `Merger` (`learning/merger.rs`) — `R54` Inline-Merge
  - `Joiner` (`learning/joiner.rs`) — `R50` Join
  - `Creator` (`learning/creator.rs`) — `R50` learning Create waves
- [ ] Extract remaining `impl Brain` files into dedicated classes:
  - `Connector` (`brain/connector.rs`), `Selector` (`brain/selector.rs`), `Reaper` (`brain/reaper.rs`), `BackupManager` (`backup/backup_manager.rs`), and `Expander` (`brain/expander.rs`, if kept).
- [ ] Slim `Brain` (`brain/brain.rs`) to one single `impl Brain` block (~350 lines) that wires and delegates.
- [ ] **Move `Board` and `Registry` from `Thalamus` to `Brain`** (`Brain` coordinates memory/board and regions; `Thalamus` handles external translation / neuron dispatch).
- [ ] Run all 19 benchmarks (confirm identical) and commit.

---

## 9. Performance (`docs/performance.md` + `wavefront_alpha`)

- [ ] Address scaling bottlenecks documented in `docs/performance.md` and observed on full 5,373-frame `ten-stocks` (dictionary grew to 3,172 functions, time per 100 frames rose from 12s to >4m; target is scaling to ~2,000 stocks/day).
