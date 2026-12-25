# Parallelization Plan (`brain/brain-core`)

A holistic multi-threaded parallelization plan for `brain/brain-core`.

- **Single-threaded bottlenecks** are tracked inline by frame stage in [docs/code-review.md](../code-review.md).
- **Rule:** Every parallel pass must preserve exact deterministic output (`zero diffs` across all benchmarks).

---

## 1. Current Baseline & Parallelizable Hotspots

| Workload | Wall Time | Main Parallelizable Targets |
| --- | ---: | --- |
| 19 quick benchmarks (`mnist-1000`: `1.5–1.6s`) | `7.2–8.0s` | Small per-frame batches — should remain sequential via work thresholds |
| `three-stocks` Lap 1 (5,373 frames) | `16.9–17.1s` | `update_leave` (~30%), `update_join_collect` + `update_join_score` (~22%), `recognition_find_and_fit` (~5%) |
| `ten-stocks` (1,000 frames) | `26.7–27.0s` | `create` wave evaluation, `update_join_collect` + `update_join_score` (~14%), `update_leave` (~10%), `recognition_find_and_fit` (~5%) |

---

## 2. Core Design Principles

1. **Coarse barriers only, gated by work-size thresholds:**
   Spawning a Rayon barrier carries fixed thread-pool overhead. Every parallel pass must fall back to a plain sequential loop below its work threshold so small workloads (`mnist-1000`, unit tests, synthetic demos) pay zero dispatch overhead.
2. **Read-only parallel plan → deterministic sequential apply:**
   Every parallel pass borrows `&self` (or `(&Thalamus, &Board)`) read-only, returns results in exact original order, and applies mutations sequentially. This guarantees 100% deterministic output with zero caches or version-tracking state.
3. **Land and benchmark one barrier at a time:**
   Verify `19 quick`, `three-stocks` Lap 1, and `ten-stocks` after each change and keep a barrier only when it delivers a net speedup with zero regression on smaller benchmarks.

---

## 3. Proposed Parallel Passes (Ordered by Impact)

### 3.1 Parallel `Leave` Planning ([update.rs](../../brain/brain-core/src/learning/update.rs))
- **Barrier:** 1 Rayon pass per frame when `candidates.len() >= LEAVE_PARALLEL_THRESHOLD` (e.g., `64`).
- **Target:** `update_leave` (~30% of `three-stocks`, ~10% of `ten-stocks`; 360–504 candidates/frame, 99.9% unchanged).
- **Mechanism:**
  - `Brain::plan_leave_interneuron(&self, interneuron_id)` is read-only and zero-allocation on unchanged interneurons.
  - Evaluate `plan_leave_interneuron` in parallel with `par_iter().filter_map(...)`, collecting only the ~0–2 `(interneuron_id, new_def)` that actually changed.
  - Apply each change sequentially in original candidate order (updating `neuron.def`, syncing `listeners`/`used_by`, and queueing decommission if emptied).
- **Exactness:** `try_leave_interneuron(A)` mutates only `A.def` and `A`'s `listeners`/`used_by` — never any neuron's `history`, `edge_index`, or `relation_index`. Candidates are completely independent.

### 3.2 Parallel `Join` Search ([update.rs](../../brain/brain-core/src/learning/update.rs))
- **Barrier:** 1 Rayon pass per frame when `join_candidates.len() >= JOIN_PARALLEL_THRESHOLD` (e.g., `8`).
- **Target:** `update_join_collect` + `update_join_score` (~22% of `three-stocks`, ~14% of `ten-stocks`).
- **Mechanism:**
  - `Brain::find_winning_join_candidate(&self, interneuron_id)` is read-only with zero history cloning.
  - Evaluate `find_winning_join_candidate` in parallel across `join_candidates`, preserving candidate order.
  - During sequential application, track `mutated = false`. Before any Join wins on this frame, apply the precomputed winner directly and set `mutated = true`. Once `mutated == true` (a rare multi-winner frame where board, history, or listeners changed), re-run `find_winning_join_candidate` sequentially for any remaining candidates in the frame.
- **Exactness:** Requires no dependency cache or history-version fields and produces identical output with immediate board covering inside `apply_join_winner`.

### 3.3 Parallel `Create` Wave Evaluation ([create.rs](../../brain/brain-core/src/learning/create.rs))
- **Barrier:** 1 Rayon pass on large waves (`ten-stocks` wave iteration 1).
- **Target:** Scanning thousands of standing board edges in `collect_wave_candidate_groups` and scoring hundreds of candidate groups in `pick_and_prune_wave_winner`.
- **Mechanism:**
  - Gate strictly on large board/group counts (e.g., `board.edges.len() >= 1024` for pre-filtering standing edges, or `groups.len() >= 128` for evaluating top-tier groups in parallel).
  - Merge edge groups and select the winner sequentially in exact priority order (`standing_count`, `same_channel`, `support`, `compare_relation_age`).
  - Stays 100% sequential on small frames (MNIST and most `three-stocks` frames).

### 3.4 Parallel `Recognition` ([fitter.rs](../../brain/brain-core/src/board/fitter.rs))
- **Barrier:** 1 Rayon pass inside `find_and_fit` when `edge_ids.len() >= FIT_PARALLEL_THRESHOLD` (e.g., `64`).
- **Target:** `recognition_find_and_fit` (~5–10% across workloads).
- **Mechanism:**
  - `find_and_fit(&Thalamus, &Board, edge_ids, only_interneuron_id)` is read-only.
  - Pre-deduplicate live Call IDs (`fit_extend_live_call`) and anchor edges, run fitting in parallel across Rayon workers, and merge into `best_by_key` sequentially in exact original order.

### 3.5 Threshold-Gate Multi-Region / Multi-Column `Thalamus` Dispatch ([thalamus.rs](../../brain/brain-core/src/storage/thalamus.rs), [region.rs](../../brain/brain-core/src/storage/region.rs), [column.rs](../../brain/brain-core/src/storage/column.rs))
- **Current partitioning structure:**
  - `Thalamus` stores neurons across `Region × R` → `Column × C` (configured via `BrainOptions.{regions, columns}` / CLI `--regions`, `--columns`, defaulting to `1 × 1`).
  - Each neuron is routed deterministically by ID: region `id % R`, then column `(id / R) % C` (or column slot within the region). Batch calls (`observe`, `record_outcomes`, `tally_outcomes`, `dispatch_living`) group tasks by neuron, fan them out across regions and columns via Rayon, and return results in the original task order.
- **Target:** Multi-region (`regions > 1`) and multi-column (`columns > 1`) configurations when task batches are tiny.
- **What happens:**
  - `Thalamus::dispatch` short-circuits to sequential execution when `regions == 1 && columns == 1`, but still invokes Rayon `.par_iter_mut()` whenever `regions > 1` or `columns > 1`, even when `tasks.len() <= 1` or the batch is tiny.
- **Fix:**
  - Short-circuit `Thalamus::dispatch` and `Region::run` to a plain sequential loop whenever `tasks.len()` is below a small parallel threshold (e.g., `< 16`).

---

## 4. What Stays Sequential

- **`finish_frame` (`Thalamus::count_outcomes`):** O(living neurons) sequential sum of `neuron.outcome_count`; takes microseconds and must never spawn Rayon.
- **`recognition_elect`:** Mutates board coverage and lifts edges in strict deterministic priority order.
- **`update_cut_split`, `update_inline_merge`, `process_rewards`, `prune_outside`:** Each is `< 1.5%` of runtime; barrier overhead outweighs any speedup.
- **`decommission_neurons` (`forget_neurons`):** Already parallelized across living neurons in `Column::run_living` (threshold `>= 64`).
- **Small batches below threshold** in `Leave`, `Join`, `Create`, `Recognition`, and `Thalamus::dispatch`.

---

## 5. Implementation Order

1. Parallel `Leave` planning ([update.rs](../../brain/brain-core/src/learning/update.rs)).
2. Parallel `Join` search ([update.rs](../../brain/brain-core/src/learning/update.rs)).
3. Parallel `Create` wave evaluation ([create.rs](../../brain/brain-core/src/learning/create.rs)).
4. Parallel `Recognition` ([fitter.rs](../../brain/brain-core/src/board/fitter.rs)).
5. Multi-region / multi-column tiny-batch gating ([thalamus.rs](../../brain/brain-core/src/storage/thalamus.rs), [region.rs](../../brain/brain-core/src/storage/region.rs)).
