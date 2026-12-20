# Performance Issues & Optimization Plan (`brain/brain-core`)

This document tracks open **single-threaded, correctness-preserving performance bottlenecks** in `brain/brain-core`, ordered by measured impact.

- **Design / spec questions** live in [docs/algorithm-updates.md](algorithm-updates.md).
- **Correctness bugs** live in [docs/bugs.md](bugs.md).
- **Multi-threaded parallelization plans** live in [docs/algorithm-parallelization.md](algorithm-parallelization.md).
- **Rule:** Every optimization must preserve exact output across all benchmarks (`zero diffs`).

---

## Current Baseline

| Workload | Wall Time | Primary Single-Threaded Hotspots |
| --- | ---: | --- |
| 19 quick benchmarks (`mnist-1000`: `1.5–1.6s`) | `7.2–8.0s` | `update_leave`, `recognition`, `update_join_collect` |
| `three-stocks` Lap 1 (5,373 frames) | `16.9–17.1s` | `update_leave` (~30%), `update_join_collect` + `update_join_score` (~22%), `recognition` (~11%), `create` (~10%) |
| `ten-stocks` (1,000 frames) | `26.7–27.0s` | `create`, `update_join_collect` + `update_join_score` (~14%), `update_leave` (~10%), `decommission` (~9%), `recognition` (~10%), `infer` |

---

## Tier 1 — Dominant Single-Threaded Bottlenecks

### Perf 1 — Whole-Dictionary `Update` Sweep (`Leave` / `Cut-Split` / `Inline-Merge`)
- **Location:** [brain/brain-core/src/learning/update.rs](../brain/brain-core/src/learning/update.rs) (`update_functions`)
- **Measured impact:** ~30% of `three-stocks` (`~5.2s`), ~10% of `ten-stocks` (`~2.5s`).
- **What happens:**
  - `update_functions` builds `check_set` by taking `used_by` across **all stack depths** of every neuron that activated this frame. Because base neurons activate on almost every frame and sit at the bottom of most lifted stacks, `check_set` sweeps **360–504 interneurons per frame** (99.9% unchanged), checking `has_relation_support` on every candidate every frame.
- **Proposed fix:**
  - Restrict non-firing `used_by` sweeps to interneurons whose endpoint support could actually have **decreased** this frame (an endpoint evicted an observation from `H` or had an observation newly covered by a different parent — if an endpoint only gained observations, passing relations cannot drop below `2.0` or `3.0`).
  - Check whether deep lower-stack `used_by` references (`depth > 0`) need to trigger `Leave` / `Cut-Split` when top-level endpoints (`depth == 0`) were untouched.

---

### Perf 2 — `update_join_collect` Scans Full `history` × All Edges
- **Location:** [brain/brain-core/src/learning/update.rs](../brain/brain-core/src/learning/update.rs) (`collect_join_candidates`)
- **Measured impact:** ~14% of `three-stocks` (`~2.6s`), ~7% of `ten-stocks` (`~2.1s`).
- **What happens:**
  - For every recognized open-thread interneuron that passes eligibility, `collect_join_candidates` scans every observation in `neuron.history` and every edge in `observation.edges`, allocating `Relation` (`Vec<NeuronState>` stacks) to probe `seen_keys` even though `Neuron.edge_index` already partitions uncovered edges by `(None, attach_phase, neighbor_id, offset)`.
- **Proposed fix:**
  - Collect non-absorbed `Join` candidates directly from the interneuron's uncovered `edge_index` partitions at `front_phase` and `back_phase` (skipping covered observations and unrelated phases, and pruning partitions whose entry count cannot beat `can_join_gain_be_positive` before building `Relation`).

---

### Perf 3 — `forget_neurons` Scans Full `history` Across Every Living Neuron
- **Location:** [brain/brain-core/src/storage/neuron.rs](../brain/brain-core/src/storage/neuron.rs) (`forget_neurons`, `scrub_observation_dead_neurons`)
- **Measured impact:** ~9% of `ten-stocks` (`~2.5s` across 123 decommission batches).
- **What happens:**
  - When a batch of retired interneurons is decommissioned, `forget_neurons` scans all `H` observations × all `edges`, `absorbed`, and `rewards` on **every living neuron** (1,000+ neurons on `ten-stocks`), even when a neuron's history never referenced any neuron ID in `dead_ids`.
- **Proposed fix:**
  - Track or index which neurons appear in a neuron's observations (or short-circuit per-observation edge scrubbing when no dead ID appears in the neuron's indexed keys / referenced neuron set) so untouched living neurons skip scanning all `H` observations.

---

## Tier 2 — Hot-Loop Allocations & Per-Frame Overhead

### Perf 4 — `infer` Proposal & Ballot Map Allocations
- **Location:** [brain/brain-core/src/brain/selection.rs](../brain/brain-core/src/brain/selection.rs) (`list_proposals`, `tally_ballots`)
- **Measured impact:** Primary remaining cost inside `infer` on large-electorate runs (`ten-stocks`).
- **What happens:**
  - `list_proposals` allocates a fresh `FxHashMap<(NeuronDimensionId, Position, Option<u32>), ...>` and sorts a new `Vec<Proposal>` for every voting activation on the board.
  - `tally_ballots` allocates another `FxHashMap<(NeuronDimensionId, Position), ...>` (`scale`) per voter and repeatedly clones `Position` when probing `ballots.table`, `ballots.voters_at`, `ballots.untried_at`, and `ballots.silent_share`.
- **Proposed fix:**
  - Reuse scratch buffers or index directly by `(NeuronDimensionId, Position)` without per-voter map rebuilds and redundant `Position` clones (especially for 1D time-only workloads where all proposals for `ahead` share a single position).

---

### Perf 5 — Hot-Loop `edge.snapshot()` Heap Allocations Before O(1) Top Hard Gate
- **Locations:** [brain/brain-core/src/recognition/fitter.rs](../brain/brain-core/src/recognition/fitter.rs)
  - `find_best_matching_edge` (line 48)
  - `fit_closed_shape` → `match_between` (line 209)
  - `fit_extend_live_call` (line 453)
  - `fit_extend_non_advancing_call` (line 566)
  - `find_closing_edge_to_call` (line 735)
  - `find_and_fit` (line 838)
- **What happens:**
  - Every time recognition inspects an active board `Edge`, it calls `edge.snapshot()` — allocating two fresh `Vec<NeuronState>`s on the heap — **before** checking the O(1) top hard gate (`offset`, `top_a.(neuron_id, phase_id, lap)`, `top_b.(neuron_id, phase_id, lap)`), which rejects the vast majority of candidate edges immediately.
- **Proposed fix:**
  - Make `match_oriented` generic over a zero-allocation stack-frame view (implemented by both `ActivationState` and `NeuronState`), or add a direct `match_oriented_edge` helper that checks the top hard gate and reads `&edge.a_stack` / `&edge.b_stack` without allocating `EdgeSnapshot`.
