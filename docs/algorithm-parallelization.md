# Parallelization Proposal (Phase 2B)

A holistic parallelization plan for `brain/brain-core`, deferred until after the upcoming code review of `learning/update.rs` and `learning/create.rs`.

**Status:** Proposed (recorded after completing Phase 1 and Phase 2A single-threaded and index optimizations at commit `3de82ac`).

---

## 1. Current Baseline (After Phase 1 + Phase 2A)

Single-threaded algorithmic and structural index optimizations (`edge_index`, `relation_index`, `outcome_index`, O(1) `outcome_count`, batched `forget_neurons`, compact 32-byte `Offset`, and wave-level survivor pruning in `Create`) reduced runtimes dramatically with zero output diffs:

| Workload | Pre-`edge_index` | Pre-Phase-1 (post-`edge_index`) | Post-Phase-1 (`e4bd335`) | Post-Phase-2A (`3de82ac`) |
| --- | ---: | ---: | ---: | ---: |
| 19 quick benchmarks | ~`26.0s` | `11.3s` | `10.4s` | **`7.2–8.0s`** (`mnist-1000`: **`1.5–1.6s`**) |
| `three-stocks` Lap 1 (5,373 frames) | ~`180.0s` | `58.5s` | `20.8s` | **`16.9–17.1s`** |
| `ten-stocks` (1,000 frames) | `282.5s` | `120.7s` | `31.8–34.3s` | **`26.7–27.0s`** |

### Remaining Hotspots

From the post-Phase-1 phase profile (adjusted for Phase 2A eliminating `finish_frame` and cutting `infer` and `create_*`):

- **`three-stocks` Lap 1 (`17.0s`):**
  - `update_leave` (~`5.2s`, ~30%) — 360.4 candidates/frame, 99.9% unchanged.
  - `update_join_collect` + `update_join_score` (~`3.8s`, ~22%) — open-thread recognized interneurons.
  - `recognition_find_and_fit` + `recognition_elect` (~`1.9s`, ~11%).
  - `create_group` + `create_pick` (~`1.5–2.0s`).
- **`ten-stocks` (`26.7s`):**
  - `create_group` + `create_pick` (largest remaining share; thousands of standing board edges on wave iteration 1).
  - `update_join_collect` + `update_join_score` (~`3.7s`, ~14%).
  - `update_leave` (~`2.5s`, ~10%) — 503.9 candidates/frame, 99.9% unchanged.
  - `decommission` (~`2.5s`, ~9%) — already parallelized in `Column::run_living`.
  - `recognition_find_and_fit` + `recognition_elect` (~`2.6s`, ~10%).
  - `infer` (remainder is proposal/ballot tallying in `brain/selection.rs`).

---

## 2. Core Design Principles

1. **Coarse barriers only, gated by work-size thresholds:**
   Spawning a Rayon barrier has measurable fixed overhead (demonstrated when `finish_frame` regressed 3–11× from accidentally routing `count_outcomes()` through `Column::run_living`). Every parallel pass must fall back to a plain sequential loop below its work threshold so small workloads (`mnist-1000`, unit tests, synthetic demos) pay zero thread-pool overhead.
2. **Read-only parallel plan → deterministic sequential apply:**
   Every parallel pass borrows `&self` (or `(&Thalamus, &Board)`) read-only, collects results in exact original order, and applies mutations sequentially. This guarantees:
   - **100% bit-for-bit deterministic output** (zero diffs across all benchmarks),
   - **No caches or `hist_version` invalidation state.**
3. **Land and benchmark one barrier at a time:**
   Measure `19 quick`, `three-stocks` Lap 1, and `ten-stocks` after each step and keep a barrier only if it yields a net speedup with zero regression on smaller benchmarks.

---

## 3. Proposed Parallel Passes (Ordered by Impact)

### 3.1 Parallel `Leave` Planning (`brain/brain-core/src/learning/update.rs`)
- **Barrier:** 1 Rayon pass per frame when `candidates.len() >= LEAVE_PARALLEL_THRESHOLD` (e.g., `64`).
- **Target:** `update_leave` (~30% of `three-stocks`, ~10% of `ten-stocks`).
- **Mechanism:**
  - `Brain::plan_leave_interneuron(&self, interneuron_id)` is already read-only and zero-allocation on unchanged interneurons.
  - Run `candidates.par_iter().filter_map(|&id| self.plan_leave_interneuron(id).map(|new_def| (id, new_def))).collect()` to gather only the ~0–2 interneurons that actually changed.
  - Apply each `(interneuron_id, new_def)` sequentially in original candidate order (updating `neuron.def`, syncing `listeners`/`used_by`, and queueing decommission if emptied).
- **Exactness:** `try_leave_interneuron(A)` mutates only `A.def` and `A`'s `listeners`/`used_by` — never any neuron's `history`, `edge_index`, or `relation_index`. Candidates are 100% independent, so no re-verification is ever needed.

### 3.2 Parallel `Join` Search (`brain/brain-core/src/learning/update.rs`)
- **Barrier:** 1 Rayon pass per frame when `join_candidates.len() >= JOIN_PARALLEL_THRESHOLD` (e.g., `8`).
- **Target:** `update_join_collect` + `update_join_score` (~22% of `three-stocks`, ~14% of `ten-stocks`).
- **Mechanism:**
  - `Brain::find_winning_join_candidate(&self, interneuron_id)` is already read-only with zero history cloning.
  - Evaluate `find_winning_join_candidate` in parallel across `join_candidates`, preserving candidate order.
  - During sequential application: track `mutated = false`. Before any Join wins on this frame, apply the precomputed winner directly and set `mutated = true`. Once `mutated == true` (a rare `< 1%` multi-winner frame where board/history/listeners changed), re-run `find_winning_join_candidate` sequentially for any remaining candidates in the frame.
- **Exactness:** Zero `hist_version` counters, zero dependency-tracking caches, and 100% identical output even with immediate board covering inside `apply_join_winner`.

### 3.3 Parallel `Create` Wave Evaluation (`brain/brain-core/src/learning/create.rs`)
- **Barrier:** 1 Rayon pass on large waves (`ten-stocks` iteration 1).
- **Target:** Largest remaining phase on `ten-stocks` (scanning thousands of board edges in `collect_wave_candidate_groups` and evaluating hundreds of candidate groups in `pick_and_prune_wave_winner`).
- **Mechanism:**
  - Gate strictly on large board/group counts (e.g., `board.edges.len() >= 1024` for pre-filtering standing edges, or `groups.len() >= 128` for evaluating top-tier groups in parallel).
  - Merge edge groups and select the winning group sequentially in exact priority order (`standing_count`, `same_channel`, `support`, `compare_relation_age`).
  - Stays 100% sequential on small frames (MNIST and most `three-stocks` frames).

### 3.4 Parallel `Recognition` (`brain/brain-core/src/recognition/fitter.rs`)
- **Barrier:** 1 Rayon pass inside `find_and_fit` when `edge_ids.len() >= FIT_PARALLEL_THRESHOLD` (e.g., `64`).
- **Target:** `recognition_find_and_fit` (~5–10% across workloads).
- **Mechanism:**
  - `find_and_fit(&Thalamus, &Board, edge_ids, only_interneuron_id)` is already completely read-only.
  - Pre-deduplicate live Call IDs (`fit_extend_live_call`) and anchor edges, run fitting in parallel across Rayon workers, and merge into `best_by_key` sequentially in the exact original order.

---

## 4. What Stays Sequential

- **`finish_frame` (`Thalamus::count_outcomes`):** O(living neurons) sequential sum of `neuron.outcome_count` — takes microseconds and must never spawn Rayon.
- **`recognition_elect`:** Mutates board coverage and lifts edges in strict deterministic priority order.
- **`update_cut_split`, `update_inline_merge`, `process_rewards`, `prune_outside`:** Each is `< 1.5%` of runtime; barrier overhead would exceed any gain.
- **`decommission_neurons` (`forget_neurons`):** Already parallelized across living neurons inside `Column::run_living` (threshold `>= 64`).
- **Small batches below threshold** in `Leave`, `Join`, `Create`, and `Recognition`.

---

## 5. Implementation Order (When Resumed)

1. Parallel `Leave` planning (`update.rs`) → verify `26/26` Rust tests + `check-rust-style.mjs` + `19 quick` + `three-stocks` Lap 1 + `ten-stocks`.
2. Parallel `Join` search (`update.rs`) → verify full suite.
3. Parallel `Create` wave evaluation (`create.rs`) → verify full suite.
4. Parallel `Recognition` (`fitter.rs`) → verify full suite.
5. Re-run all 21 benchmarks (including full 5 laps of `three-stocks-5-laps`) and update benchmark documentation once code reviews and parallelization are complete.
