# Code Review Tracker (Frame Processing Order)

Structured directly around `Brain::process_frame` ([brain.rs](../brain/brain-core/src/brain/brain.rs#L172-L207)) so each review session inspects one small, self-contained stage of the frame pipeline — including correctness checks, implemented algorithm updates, and the stage's single-threaded performance optimizations (rule: every optimization must preserve exact output across all benchmarks).

---

## Pipeline Progress

| Stage | Entry Point | Status |
| --- | --- | --- |
| **0. `start_frame`** | `Brain::start_frame` | **Done** |
| **1. `recognize_frame`** | `Brain::recognize_frame` | **Mostly done** (refactored; light checks left) |
| **1b. Backup & Remove `serde`** | `backup/` & all core structs | **Done** (headerless CSV + MySQL v2, zero `serde`) |
| **1c. Refactor `Board`** | `board/board.rs` | Pending (split oversized `Board` into focused files + check `extend_calls` indexing) |
| **2. `update_functions`** | `Brain::update_functions` | Pending (4 small sub-steps: Leave, Cut-Split, Inline-Merge, Join) |
| **3. `create_functions`** | `Brain::create_functions` | Pending |
| **4. `process_rewards`** | `Brain::process_rewards` | Pending |
| **5. `prune_outside` & `decommission_neurons`** | `Board::prune_outside` → `Brain::decommission_neurons` | Pending |
| **6. `infer`** | `Brain::infer` | Pending |
| **7. `finish_frame`** | `Brain::finish_frame` | Pending |
| **8. Post-Pipeline** | N-API, Tests, Docs, Refactors | After Stages 2–7 |

---

## Stage 0 — `start_frame` *(Done)*

Already reviewed:
- [x] `Brain::start_frame`, `admit_inputs`, `admit_pending_weak`, `observe_base_activations` ([brain.rs](../brain/brain-core/src/brain/brain.rs#L212-L353)).
- [x] `Board::new`, `shift`, `start_frame`, `activate_input`, `activate_base`, `is_inside`, `find_neighbors`, `insert_base_edge`, `orient_pair` ([board.rs](../brain/brain-core/src/board/board.rs#L65-L410)), `PositionIndex` ([position_index.rs](../brain/brain-core/src/board/position_index.rs)), `Frame` split, `ActivationDimensions` ([activation_dimensions.rs](../brain/brain-core/src/core/activation_dimensions.rs)).
- [x] **Sliding board window (`D9`):** Board window `(T, X, Y, …)` with per-frame time origin advance and explicit spatial `shift()`, dropping `reach_t`.

---

## Stage 1 — `recognize_frame` *(Mostly Done — Light Remaining Checks)*

Refactored significantly (fit assembly & `FitIndex` moved onto `Board`, stateless batch matching & wave observation syncs on `Thalamus`, per-wave recognition in `recognize.rs`). Only targeted verification remains:

- **Files:** [recognize.rs](../brain/brain-core/src/recognition/recognize.rs), [matcher.rs](../brain/brain-core/src/storage/matcher.rs), [extender.rs](../brain/brain-core/src/board/extender.rs), [fitter.rs](../brain/brain-core/src/board/fitter.rs), [fit_walk.rs](../brain/brain-core/src/board/fit_walk.rs), [match_lookup.rs](../brain/brain-core/src/board/match_lookup.rs), [fit_index.rs](../brain/brain-core/src/board/fit_index.rs), [board.rs](../brain/brain-core/src/board/board.rs).
- **Implemented updates to spot-check:**
  - [x] **Phase 1 Call extension (`extend_wave_calls`, `find_call_extensions`, `Function::match_phase_relation`):** unified bidirectional extension across open threads, closed shapes, and advancing cycles with signed seam-based `lap`, persistent `Activation.covers` across pruning (and lossless CSV backup/restore), hard board-invariant assertions, and single `Option<CallExtension>` per edge.
  - [x] **Phase 2 Edge matching (`match_wave_edges`, `Thalamus::match_edges`):** refactored into symmetric 2-hop parallel neuron-local matching (`get_edge_functions` → `match_edge_relations`) routed through `Thalamus::dispatch_read → Region::run_read → Column::run_read`, eliminating all cross-column `self.neuron(...)` reads from [matcher.rs](../brain/brain-core/src/storage/matcher.rs). Verified 21/21 benchmarks bit-for-bit identical and `1×1` vs `1×3`/`2×2`/`4×4` deterministic.
  - [x] **Phase 3 New-Call election (`elect_new_calls`, [fitter.rs](../brain/brain-core/src/board/fitter.rs), [fit_walk.rs](../brain/brain-core/src/board/fit_walk.rs), [match_lookup.rs](../brain/brain-core/src/board/match_lookup.rs), [fit_index.rs](../brain/brain-core/src/board/fit_index.rs)):** moved all of Phase 3 out of `board.rs` into `fitter.rs` in top-down Stepdown order; removed `Edge.relation_matches` and `Thalamus::collect_edge_relations` so Phase 2 returns `Vec<FunctionMatches>` straight into `Board.function_matches` (with slim `Copy` `RelationMatch` dropping `forward` and `Arc<Function>` per match); unified all 3 function types into one `FitWalk` using `Function::step_phase_position` + `MatchLookup` (`Flat` `<= 16`, indexed `> 16`), fast-pathed 1-relation open threads, made `FitRankKey` tie-breaking fully deterministic via `Reverse(sorted_activation_ids)` (folding `fit_rank.rs` and dropping `FitIndex.key_by_id`), and flattened `elect_new_calls` to mirror `extend_wave_calls`.
  - [ ] **Phase 4 recognition spot-check:** `sync_wave_observations` (and `extend_call` + `update_covering_ancestors` if needed).
  - [x] **Moved Call frame filing (fixed Bug 4):** `apply_extension_to_call` calls `file_under_frame(call_id, new_frame)` directly in [extender.rs](../brain/brain-core/src/board/extender.rs) whenever the Call's tip moves to a different frame.
  - [ ] **Unified Space = Time (`R26`):** No `offset_t == 0` priority; verify `same_channel_tiebreak` in `FitRank` ([fit_rank.rs](../brain/brain-core/src/board/fit_rank.rs)) and `Board::extension_sort_key`.
  - [x] **Mixed-dimension Call bounds & redundant `Activation` fields:** Removed bounding boxes (`Activation.lo`/`hi`, `Position::lower_to`/`raise_to`) and redundant fields (`opened_at`, `covered_at`, `stretch_count`); replaced with exact bottom-up liveness in `Board::prune_outside` and on-demand `Board::latest_covered_frame` for inference recency. Remaining review candidates (`step`, `past_tips`, `channel`, `activation_dimensions`, `strong`, `height`, `covered_frame`) are annotated with `TODO(review)` on [activation.rs](../brain/brain-core/src/board/activation.rs).
  - [ ] **Edge tie-breaking note:** `add_or_replace_edge` ([call_extension.rs](../brain/brain-core/src/board/call_extension.rs#L30-L47)) and `fitter.rs` still break equal-error edge ties by `EdgeId` (`edge_id < best_id`), making multi-stock runs sensitive to edge creation order — decide whether to replace with a deterministic `D2`/position tie-break.
  - [ ] **Lower-stack `lap` & multi-touch-point edges on multi-frame Calls (observed on `kgc-gld` / `four-stocks`):** with bidirectional advancing cycles + seam-based `lap`, two occurrences of the same multi-frame Calls can meet at different touch-point edges (`t=0` vs `t=+1`) or carry different lower-stack `lap` numbers on child advancing cycles, causing `Create`/`Join` to spawn duplicate stalled 2-relation parent functions (`f14..f17` on `kgc-gld`, `24 → 37` funcs on `four-stocks`) that fail strict majority (`1/2 = 50%`) and delay stabilization. Revisit during Stages 2 & 3 (`Relation` stack matching, `Join`, and `Create`).
- **Completed refactors & performance (Tier 2 — done):**
  - [x] **Per-edge stack allocations & full-board refresh scan:** eliminated per-edge `Vec<NeuronState>` conversions via zero-allocation `StackFrame` trait (`types.rs`, `board/activation_state.rs`, `dictionary/relation.rs`), removed `Vec<NeuronId>` / double lookup in `Thalamus::match_edge_stacks` (`storage/matcher.rs`), and pre-filtered standing edges in `Thalamus::match_interneuron_edges`. Verified 21/21 benchmarks `different: 0`.
  - [x] **Coarse `Thalamus` batch boundary across the entire frame pipeline (`recognize`, `update`, `create`, `death`):** zero `thalamus.neuron()` / `neuron_mut()` / `def_of()` calls on `Brain`'s hot path (`Thalamus::match_edges`, `match_interneuron_edges`, `apply_recognition_batch`, `collect_update_candidates`, `run_leave_pass`, `run_cut_split_pass`, `run_inline_merge_step`, `run_join_step`, `filter_create_edge_bounds`, `pick_create_winner`, `create_single_relation_function`, `decommission_neurons`). Verified 21/21 benchmarks `different: 0` + full 5,373-frame `ten-stocks` exact match (`$2,278,178.80`).

---

## Stage 1b — Backup & Context: Restore CSV/MySQL & Remove All `serde` *(Done)*

- **Files:** [backup.rs](../brain/brain-core/src/backup/backup.rs), [brain_csv.rs](../brain/brain-core/src/backup/brain_csv.rs), [context_csv.rs](../brain/brain-core/src/backup/context_csv.rs), [codec.rs](../brain/brain-core/src/backup/codec.rs), [Cargo.toml](../brain/brain-core/Cargo.toml), [apps/db/db.sql](../apps/db/db.sql), [apps/db/import.js](../apps/db/import.js), [apps/db/export.js](../apps/db/export.js), and all `brain-core` structs.
- [x] **Restore headerless CSV backups** matching a v2 MySQL schema (12 durable CSV tables directly loadable via `LOAD DATA LOCAL INFILE`, plus 5 context CSV tables), and updated `apps/db/` (`db.sql`, `import.js`, `export.js`).
- [x] **Remove all `serde` / `serde_json` everywhere:** deleted `serde` and `serde_json` from `brain/brain-core/Cargo.toml`, stripped every `#[derive(Serialize, Deserialize)]` and `#[serde(...)]` attribute from every struct/enum in `brain-core`, and deleted `neuron_dump.rs` / `backup/types.rs` (`BrainDump` / `ContextDump` / `NeuronDump`).
- [x] **Verify load integrity:** `size >= 1` validation on load, `rebuild_frame_positions`, `refresh_all_edge_matches`, `register_interneuron_indexes` rebuild, 27/27 unit tests, MNIST backup/restore + MySQL round-trip, and `KGC,GOLD,SPY` MySQL round-trip.

---

## Stage 1c — Refactor `Board` *(Pending)*

- **File:** [board.rs](../brain/brain-core/src/board/board.rs) (~2,050 lines — too large as a single file).
- [ ] **Split `Board` into focused `impl Board` modules** under `brain/brain-core/src/board/` (following the pattern already established by [fitter.rs](../brain/brain-core/src/board/fitter.rs)): e.g., frame lifecycle & base admission, Phase 1 Call extension, Phase 3 new-Call election & placement, Inline-Merge Call-tree rewriting, queries/inspection, pruning, and backup restore.
- [ ] **Evaluate indexing for `extend_calls`:** check whether replacing the flat `Vec` scan (`pop_best_scored_extension` / `rescore_overlapping_extensions`) with an indexed structure (or unifying with `FitIndex`) and narrowing `find_best_extension_start` edge scans improves clarity and performance on dense multi-channel boards (e.g., 20–50 stocks).
- [ ] **Eliminate `only_interneuron_id` plumbing (with Stages 2 & 3):** remove the `Option<NeuronId>` filter threaded through `recognize_edges` / `Thalamus::match_edges` / `Board::extend_calls` / `Board::apply_best_fit` / `fitter.rs` by either converting post-learning recognition (`Create` / `Join` / `Inline-Merge`) to a batch pass or calling targeted `Board` methods directly with that `interneuron_id`.

---

## Stage 2 — `update_functions`

Entry point: `Brain::update_functions` ([update.rs](../brain/brain-core/src/learning/update.rs#L58-L97)). Split into 4 independent sub-steps so each can be reviewed cleanly on its own:

### 2a. Candidate Set & `Leave` (`try_leave_interneuron`)
- **Files:** [update.rs](../brain/brain-core/src/learning/update.rs#L58-L290), [neuron.rs](../brain/brain-core/src/storage/neuron.rs#L610-L937) (`relation_support`, `has_relation_support`) & [neuron.rs](../brain/brain-core/src/storage/neuron.rs#L1240-L1475) (`count_inside_beside`), [relation_index_data.rs](../brain/brain-core/src/storage/relation_index_data.rs).
- [ ] Verify candidate selection (`recognized_interneuron_ids` union `used_by` of `frame_activated_neuron_ids`).
- [ ] Verify `plan_leave_interneuron` / `evaluate_leave_relation` / `find_worst_leaving_relation` / `finish_leave_plan` (sole relation `< 3`, multi-relation end/loop `worth <= 0` or support `< 2`, loop rotation without renumbering).
- [ ] Verify index sync, `refresh_interneuron_edge_matches`, and `queue_decommission` when empty.
- **Performance (Tier 1 — ~30% of `three-stocks`, ~10% of `ten-stocks`):**
  - [ ] **Whole-dictionary `Update` sweep (`update_functions`, [update.rs](../brain/brain-core/src/learning/update.rs#L58-L97)):** `check_set` takes `used_by` across **all stack depths** of every neuron that activated this frame, sweeping 360–504 interneurons/frame (99.9% unchanged).
    - *Fix:* restrict non-firing `used_by` sweeps to interneurons whose endpoint support could actually have **decreased** this frame (an endpoint evicted an observation from `H` or had an observation newly covered by a different parent — if it only gained observations, passing relations cannot drop below `2.0` or `3.0`). Also check whether deep lower-stack `used_by` (`depth > 0`) needs to trigger `Leave` / `Cut-Split` when top-level endpoints (`depth == 0`) were untouched.

### 2b. `Cut-Split` (`try_cut_split_interneuron` & `execute_cut_split`)
- **Files:** [update.rs](../brain/brain-core/src/learning/update.rs#L292-L586), [neuron.rs](../brain/brain-core/src/storage/neuron.rs#L1557-L1585) (`rewrite_cut_split`).
- [ ] Verify interior cut scoring (`is_dead` vs `failure_cost = bare_edges + misses_paid > 2.0`), half selection, and split-off `F2` liveness gate (`>= 3.0`).
- [ ] Verify `inner` carry-over to `F2`, `rewrite_cut_split` across living neurons, and `rewrite_parent_defs_for_cut_split` bridge-seam handling.
- [ ] Check whether live `Board` Calls/edges of `interneuron_id` need any update or if `refresh_interneuron_edge_matches` is sufficient.

### 2c. `Inline-Merge` (`try_inline_merge_child`)
- **Files:** [update.rs](../brain/brain-core/src/learning/update.rs#L588-L865), [neuron.rs](../brain/brain-core/src/storage/neuron.rs#L1587-L1720) & [L1884-L1915](../brain/brain-core/src/storage/neuron.rs#L1884-L1915), [board.rs](../brain/brain-core/src/board/board.rs#L1305-L1518) (`inline_child_calls`, `relabel_bare_child_call`, `absorb_child_call`, `update_parent_inline_tips`, `rebuild_inline_edge_stacks`).
- [ ] **Seamless `Inline-Merge` (`R54`, fixed Bug 5):**
  - Eligibility guards: open thread `!is_cycle`, 100% `covered_by == Some(parent)`, sole top-level (`depth == 0`) parent, single bead touching open ends only (no hairpin).
  - `Observation` rewrites: both stacked `[..., child@p_i, parent@p_child, ...]` and bare `[..., child@p_i]` rewritten to `[..., parent@mapped_p_i, ...]`; `changed = true` set when `covered_by` changes; `Observation.rewards` `holder_phase` and `target` remapped.
  - Live `Board` rewrite: covered child Calls absorbed into parent Call (`absorb_child_call`), bare child Calls relabeled in place (`relabel_bare_child_call`), parent tips updated, stale active edge stacks rebuilt, affected fits dropped, and `refresh_edge_matches(&stale_edges)` + `recognize_interneuron(parent_id)` run immediately.

### 2d. `Join` (`try_join_interneuron`)
- **Files:** [update.rs](../brain/brain-core/src/learning/update.rs#L867-L1559), [neuron.rs](../brain/brain-core/src/storage/neuron.rs#L939-L1238) (`score_outside_join`).
- [ ] Verify eligibility precomputation (`collect_join_eligibility`, `can_join_gain_be_positive`) and ancestor cycle guard (`collect_ancestor_neurons`).
- [ ] Verify candidate collection (`collect_join_candidates`: external front/back, self-neighbor advancing cycle closing, absorbed closed-shape cycle closing with `offset != 0` and `bead_count >= 3`).
- [ ] Verify scoring (`score_join_candidate`, `score_outside_join`, `score_absorbed_join_candidate`, `any_function_holds_exact`).
- [ ] **Implemented fix (fixed Bug 1):** Verify `apply_join_winner` calling `refresh_interneuron_edge_matches(interneuron_id)` + `recognize_interneuron(interneuron_id)` immediately on the same frame (replacing the old `mutated_defs` mechanism).
- **Performance (Tier 1 — ~14% of `three-stocks`, ~7% of `ten-stocks`):**
  - [ ] **`collect_join_candidates` scans full `history` × all edges ([update.rs](../brain/brain-core/src/learning/update.rs#L1296-L1337)):** scans every uncovered observation in `neuron.history` and every edge in `observation.edges`, allocating `Relation` (`Vec<NeuronState>` stacks) to probe `seen_keys`, even though `Neuron.edge_index` already partitions uncovered edges by `(None, attach_phase, neighbor_id, offset)`.
    - *Fix:* collect non-absorbed `Join` candidates directly from the interneuron's uncovered `edge_index` partitions at `front_phase` and `back_phase` (skipping covered observations and unrelated phases, and pruning partitions whose entry count cannot pass `can_join_gain_be_positive` before building `Relation`).

---

## Stage 3 — `create_functions`

- **Files:** [create.rs](../brain/brain-core/src/learning/create.rs), [neuron.rs](../brain/brain-core/src/storage/neuron.rs#L622-L710) (`uncovered_support_upper_bound`, `uncovered_relation_support_at_least`), [function.rs](../brain/brain-core/src/dictionary/function.rs).
- [ ] **Wave loop & candidate ranking:** `collect_wave_candidate_groups`, `evaluate_wave_group`, `pick_and_prune_wave_winner` (standing count → `same_channel_tiebreak` → uncovered support `>= 3` → `D2` older-neuron tie-break `compare_relation_age`).
- [ ] **1-bead self-cycle check (fixed Bug 3 — FLAGGED FOR CAREFUL CHECK):**
  - `create_single_relation_interneuron` checks full stack equality `relation.end_a == relation.end_b && !relation.offset.is_zero()` plus `holds_stripped_self_relation`.
  - **Review focus:** This fixed broken 1-bead cycles on `KGC`, but caused MNIST to converge later because two Calls of the same function at different laps start as a thread instead of a cycle. Decide whether `end_a == end_b` is right or needs refinement.
- [ ] **Immediate recognition & same-frame Join+Create:** Verify `recognize_new_interneuron` (`matching_board_edge_ids` → `recognize_edges`), `remove_covered_edges`, and whether a temporary function spawned on the same frame a `Join` runs is acceptable.

---

## Stage 4 — `process_rewards`

- **Files:** [connect.rs](../brain/brain-core/src/brain/connect.rs), [neuron.rs](../brain/brain-core/src/storage/neuron.rs#L1725-L1825) (`record_outcomes`, `record_single_outcome`, `share_outcome_reward`), [storage/types.rs](../brain/brain-core/src/storage/types.rs) (`Observation`, `RewardOutcome`, `OutcomeTarget`, `OutcomeWrite`), [outcome_index_data.rs](../brain/brain-core/src/storage/outcome_index_data.rs).
- [ ] **`Observation` storage & window-based reward recording (`D18`/`D25`/`R33`):**
  - `HistoryRow` → `Observation` (holding both neighborhood and `Observation.rewards`); `Conn` / `ConnectionWrite` / `Neuron.connections` / `storage/conn.rs` deleted.
  - `process_rewards` replaces `connect_board`: records strong apex outcomes at `age = 1..=T` (window = `self.time_size()`) on strong activations not covered before `frame_no`, using both current tip and `past_tips`.
  - Unscoped reward span defaults to `T` (`rw.frames == 0`).
- [ ] **Specific correctness checks:**
  - Check potential unbounded growth of `Observation.rewards` on a long-running advancing Call that keeps extending for many frames.
  - Check `RewardOutcome.frame` (extra field used so delayed reward shares find the occurrence they pay).
  - Check unscoped rewards paying every recorded neuron outcome of the frame (`§7.1` table) vs. `R33` text ("base actions").
  - Check `make_outcome_offset` ([connect.rs](../brain/brain-core/src/brain/connect.rs#L35-L56)) when a holder Call's tip lacks a spatial dimension (`position.rs`).
  - Check `Silent(dim)` recording under `ActionPolicy::Nothing`: silence is tested against any strong action activation of that dimension in the frame (not apex-only) and stored at `Offset::make(1, |_| Some(age))`.

---

## Stage 5 — `prune_outside` & `decommission_neurons`

### 5a. `Board::prune_outside`
- **Files:** [board.rs](../brain/brain-core/src/board/board.rs#L1687-L1805), [activation.rs](../brain/brain-core/src/board/activation.rs).
- [ ] **Sliding board window & Call liveness (`D9`):**
  - Unified Space = Time Call liveness (`collect_dead_activations`): base activations live iff `is_inside(&a.activation_dimensions, &a.pos)` meets `[-(T-1)..=0] × [0..X) × [0..Y)`, and Calls live bottom-up iff at least one covered child survives.
  - Edge pruning drops edges when either `base_a`/`base_b` or `top_a`/`top_b` leaves the window.
  - `expire_old_frames` carries surviving Calls forward onto the oldest kept frame; `prune_spatial_frame_positions` removes spatially scrolled-off base activations from `frame_positions`; `remove_dead_activations_and_trim` trims dead `covers` and aged-off `past_tips`; `remove_affected_fits` cleans `fit_index`.

### 5b. `Brain::decommission_neurons` & `Thalamus::decommission_neurons`
- **Files:** [brain/death.rs](../brain/brain-core/src/brain/death.rs), [storage/death.rs](../brain/brain-core/src/storage/death.rs), [neuron.rs](../brain/brain-core/src/storage/neuron.rs#L1477-L1554) (`forget_neurons`).
- [ ] Verify liveness guard (`collect_board_neuron_ids`): retired empty interneurons wait on `self.ledger` until no standing activation remains on the board.
- [ ] Verify parent scrubbing (`scrub_dead_neuron_from_parent`, `scrub_top_neuron_from_def`, `strip_lower_stack_neuron`) and cascading decommissioning.
- [ ] Verify `forget_neurons` across living neurons (`function_index`, `used_by`, `covered_by`, `edges`, `absorbed`, `rewards`, `edge_index` rebuild, `outcome_count` decrement). *(Note: `refresh_interneuron_edge_matches` is not called on parents mutated by `scrub_dead_neuron_from_parent` — verify whether any standing edge could hold a stale match for a mutated parent.)*
- **Performance (Tier 1 — ~9% of `ten-stocks`):**
  - [ ] **`forget_neurons` scans full `history` across every living neuron ([neuron.rs](../brain/brain-core/src/storage/neuron.rs#L1503-L1554)):** on every decommission batch, scans all `H` observations × all `edges`, `absorbed`, and `rewards` on every living neuron (1,000+ neurons on `ten-stocks`), even when a neuron's history never referenced any ID in `dead_ids`.
    - *Fix:* track or index which neurons appear in a neuron's observations (or short-circuit when no dead ID appears in indexed keys / referenced neuron set) so untouched living neurons skip scanning `H`.

---

## Stage 6 — `infer`

- **Files:** [selection.rs](../brain/brain-core/src/brain/selection.rs), [brain/types.rs](../brain/brain-core/src/brain/types.rs) (`Output`, `Proposal`, `Cand`), [neuron.rs](../brain/brain-core/src/storage/neuron.rs#L1814-L1821) (`tally_outcomes`), [outcome_index_data.rs](../brain/brain-core/src/storage/outcome_index_data.rs).
- [ ] **Live `Observation` voting & exploration (`R37`/`R47`/`R48`):**
  - `infer_board()`, `Activation.inferences`, and `Inference` removed; voters read `Observation.rewards` live at `(phase_id, offset_t = age + 1)` for `0 <= age < T`.
  - `R48` 1-to-1 electorate inhibition: covered activation silenced in every dimension where any covering ancestor proposes.
  - Dynamic vote-time `R37` exploration (no fake observations written): if all candidates have `norm_est < 0.0`, pick the first untried action bucket.
  - Verify `wavefront_alpha` weighting/normalization currently in `selection.rs` (evolved from `algorithm.md`'s `max |r|` / equal weight): **`mean |r|` normalization + `sqrt(count) * (1 + height) * recency`** (`recency = 1 / (frame_no - hi[0] + 1)`), and verify `Output.estimate` returns raw expected reward (`raw_weighted / weight_sum`).
- [ ] **Specific correctness & design checks:**
  - Verify `list_proposals` position computation (`a.pos[d] + tally.offset[d]` and silent position at `0` in space — `position.rs` missing-dim behavior).
  - Verify `Silent(dim)` behavior under `ActionPolicy::Nothing`: a voter observing only silence (`symbols == 0`) adds no untried action, and silence suppresses output when `silent > most`.
  - Verify `stash_pending_weak` coordinate translation (`to_window_pos` → `to_board_pos`).
  - **Open design decision — Remove `ActionPolicy`:** evaluate replacing `ActionPolicy::LeastBad` / `ActionPolicy::Nothing` (and `Silent(dim)` special-casing) with an explicit `"no action"` action bucket across `tap`, stocks, and MNIST.
- **Performance (Tier 2 — primary cost inside `infer` on `ten-stocks`):**
  - [ ] **Proposal & ballot map allocations ([selection.rs](../brain/brain-core/src/brain/selection.rs#L37-L98), [L187-L255](../brain/brain-core/src/brain/selection.rs#L187-L255)):** `list_proposals` allocates a fresh `FxHashMap` and sorts a new `Vec<Proposal>` per voting activation; `tally_ballots` allocates another `FxHashMap` (`scale`) per voter and repeatedly clones `Position`.
    - *Fix:* reuse scratch buffers or index directly by `(NeuronDimensionId, Position)` without per-voter map rebuilds and redundant `Position` clones (especially for 1D time-only workloads where all proposals for `ahead` share a single position).

---

## Stage 7 — `finish_frame`

- **Files:** [brain.rs](../brain/brain-core/src/brain/brain.rs#L355-L363), [brain/types.rs](../brain/brain-core/src/brain/types.rs#L21-L35) (`FrameStats`).
- [ ] Verify `last_stats` fields: `base_activations`, `apex_activations`, `levels` (`recognize_frame` max height + 1, plus `create_functions` waves), `added`, `retired`, `neurons`, `patterns`, `connections` (now total recorded reward outcome count via `thalamus.count_outcomes()`), `voters`, `voters_above_base`, `elapsed_ms`.
- [ ] Verify `last_inference` snapshot and inspection helpers (`describe_neurons`, `count_heights`, `get_dictionary_entries`).

---

## Stage 8 — Post-Pipeline Review, Docs & Deferred Refactors

Work through these **after** Stages 2–7 are verified:

### 8a. Boundaries, Tests & Benchmarks
- [ ] **N-API boundary** ([js_brain.rs](../brain/brain-napi/src/js_brain.rs), [convert.rs](../brain/brain-napi/src/convert.rs), [types.rs](../brain/brain-napi/src/types.rs), `index.d.ts`, `libs/node/src/job.js`): `BrainOptions.t`, `activationDimensions` (`size >= 1`), `shift`, `getLongestReach()` returning `T`, `stats.connections` = outcome count, `Output.estimate` = expected reward (`0` for events), JS position output for missing dims.
- [ ] **Unit tests** ([tests.rs](../brain/brain-core/src/tests.rs)): review tests for accuracy and remove dead/redundant ones.
- [ ] **Spatial JS jobs** (`apps/mnist/jobs/test.js`, `apps/shapes/jobs/shapes.js`, `moved-two.js`, `varied-two.js`): verify declared spatial board sizes match each job's grid.
- [ ] **Full `ten-stocks` verification:** re-run full 5,373-frame `ten-stocks` after review fixes settle.
- [ ] **Delayed reward & regime-shift checks:** add a delayed multi-frame reward test for `R33` linear decay (both scoped span and default span `T`) and verify how quickly `H`-bounded `Observation.rewards` + `Leave`/`Create` adapt on a mid-run regime shift.

### 8b. Documentation & Scratch Cleanup
- [ ] **Update [docs/algorithm.md](algorithm.md):** sync `wavefront_alpha` voting refinements (`mean |r|`, `sqrt(count) * (1 + height) * recency`, `Silent(dim)` or `"no action"` decision), `D9` `size >= 1`, and scrub unsanctioned `"bead"` terminology (replace with `phase` across `algorithm.md`, `dictionary/function.rs`, `board/fitter.rs`, `brain/expansion.rs`, `learning/`, `tests.rs`, and `brain-napi/src/convert.rs`).
- [ ] **Update stale doc notes** in [docs/demos/mnist-demos.md](demos/mnist-demos.md) and [docs/demos/stock-demos.md](demos/stock-demos.md) that still mention the deleted `bugs.md` / `performance.md`.
- [ ] **Clean up untracked scratch outputs** in `apps/benchmarks/got/uncommitted/`.

### 8c. Dead Code & Structural Refactors *(Separate Pass — Must Stay Byte-Identical on All 21 Benchmarks)*
*(Already completed: `FuncDef` → `Function`, `Neuron.def`/`DictionaryEntry.def` → `.function`, `FuncRelation` → `Relation`, `JoinCand` → `JoinCandidate`, `CandidateFit`/`RankedFit` → `Fit`/`FitRank`, `ActivateItem`/`PendingCallData` removed, `Board` moved onto `Brain`, `Board.edge_by_base` removed, `recognition/fitter.rs` & `elector.rs` replaced by `board/fitter.rs` & `board/fit_index.rs`, coarse `Thalamus` batch boundary across `recognize`/`update`/`create`/`death`.)*

- [ ] **Dead code & under-construction `expansion.rs`:** resolve or remove [brain/expansion.rs](../brain/brain-core/src/brain/expansion.rs) (`#[allow(dead_code)]`) and any unused methods/tests. When higher-level inference expansion (`R28`/`R36`/`R45`/`R49`) is resumed, two known items remain in `expansion.rs`: (1) remove the `.unwrap_or(0)` bead-0 fallback in `find_def_and_anchor`, and (2) account for child Call spatial spans instead of adding direction-only touch-point offsets directly onto anchor positions.
- [ ] **Remaining struct renames to decide:**
  - `Registry` / `NeuronFacts` → `NeuronRegistry` / `NeuronMetadata`
  - `Group` (`learning/types.rs`) → `CreateCandidate`
  - `ApexEntry` / `Cand` (`brain/types.rs`) → `ApexSnapshot` / `VoteCandidate`
- [x] **Move remaining free functions onto structs:** `match_oriented`, `match_snap_either` onto `Relation`, stack alignment/rewriting onto `NeuronStack` / `ActivationStack`, `fit_dedup_key` onto `Fit`, `is_base_exact_ends` / `edge_index_key` onto `EdgeSnapshot`, `scrub_top_neuron_from_def` / `strip_lower_stack_neuron` onto `Function`.
- [ ] **Split remaining `impl Brain` modules into dedicated structs:** `learning/` (`update.rs` into `Pruner`/`Splitter`/`Merger`/`Joiner`, `create.rs` into `Creator`), `connect.rs` (`Connector`), `selection.rs` (`Selector`), `death.rs` (`Reaper`), `backup.rs` (`BackupManager`), and optionally move `Registry` from `Thalamus` to `Brain`.
- [ ] **Multi-threaded parallelization:** see [docs/proposals/parallelization.md](proposals/parallelization.md).
