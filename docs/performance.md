# Performance Issues & Optimization Plan (`brain/brain-core`)

This document tracks **correctness-preserving runtime performance bottlenecks** in the current working-directory `brain/brain-core` implementation, ordered by real profiled impact.

- **Design / spec questions** live in [docs/algorithm-updates.md](algorithm-updates.md) §10.
- **Correctness bugs** live in [docs/bugs.md](bugs.md).
- **Rule:** Land correctness fixes first; then apply and benchmark these optimizations with zero behavior change.

---

## Profile Baseline (14×14 Spatial / MNIST Workload)

Measured profile with black pixels firing (dense background):
- **`Join` (`try_join_interneuron`):** **75% of frame time at image 300**, **85% at image 600** (~187 ms/image at image 300).
- **`Leave` / `Update` sweep (`update_pass_2a`):** **~10% of frame time** (~59 ms/image at 459 functions, growing linearly with dictionary size).
- **`Create` (`create_pass_2b`):** ~9 ms/image at 14×14 (expected to grow significantly at 28×28 where ~10–13 functions are added per image).
- **Pass 1 (`find`, `fit`, `elect`, `activate`):** stays flat at **~8–18 ms/image** regardless of dictionary size.
- **Workload contrast (`--silent-black`):** `--silent-black` averaged **5.9 ms/image** vs. **294 ms/image** with black pixels firing over 1,000 images (~50× faster) — confirming that dense background firing is what blows up `Join` candidate counts and triggers whole-dictionary `used_by` sweeps every frame.

---

## Tier 1 — Measured Dominant Bottlenecks (Pass 2: ~85–95% of Runtime)

### Perf 1 — `try_join_interneuron` Candidate Explosion, Linear Dedup, Unmemoized DFS, & Full-History Clones (`~75–85% of frame time`)
- **Location:** [brain/brain-core/src/recognize.rs](../brain/brain-core/src/recognize.rs#L1041-L1397)
- **What happens:** For every Pass-1 activated open-thread interneuron (~6 functions examined per 14×14 image, producing **~4,300 candidates**):
  1. **Deep-clones the entire `H`-row history** ([recognize.rs](../brain/brain-core/src/recognize.rs#L1092-L1096)) — cloning every `HistoryRow` and every `EdgeSnapshot` stack `Vec` purely to dodge borrow-checker conflicts with `&self` read helpers.
  2. **Linear-scan deduplication (`O(C²)`):** `push_unique` ([recognize.rs](../brain/brain-core/src/recognize.rs#L1081-L1090)) scans the entire `raw_cands` vector via `structural_eq` for every edge of every uncovered row in `H`.
  3. **Unmemoized DFS per edge:** `self.reaches_down_def(tb.neuron, inter)` ([recognize.rs](../brain/brain-core/src/recognize.rs#L1168)) walks the definition DAG from scratch for every single edge, even though the same `tb.neuron` appears hundreds of times.
  4. **Unbounded `O(C × H × M)` full scoring:** Lines [1255–1351](../brain/brain-core/src/recognize.rs#L1255-L1351) score **every single candidate** across **every row and every edge** of `history_clone`, with zero upper-bound pruning.
- **Verified fix & measured payoff:**
  1. Deduplicate candidates with a hash set keyed by `(at_back, closes_cycle, offset, end_a, end_b)` (accumulating a per-candidate occurrence count / upper-bound `max_with` during the single collection pass — no `history_clone` needed since collection and scoring only need `&self`!).
  2. Memoize `reaches_down_def(tb.neuron, inter)` per `(inter, tb.neuron)` (or build the ancestor set of `inter` once per frame/call).
  3. **Upper-bound pruning before full scoring:** Skip any candidate whose upper-bound `with` (from `hist_index` or collection pass) satisfies `max_with - 1.0 <= best_gain` (impossible to beat `0.0` or the current winner `best_gain`).
  - *Trial benchmark result:* Cut `Join` from **187 ms → 11 ms** at image 300 (~17× faster) with **identical output** over 300 images.

---

### Perf 2 — Whole-Dictionary `Leave` / `Cut-Split` / `Inline-Merge` Sweep + Unbounded `raw_strength_for` (`~10% of frame time`, `O(N × H)`)
- **Locations:**
  - [brain/brain-core/src/recognize.rs](../brain/brain-core/src/recognize.rs#L320-L352) (`update_pass_2a` candidate set)
  - [brain/brain-core/src/neuron.rs](../brain/brain-core/src/neuron.rs#L370-L427) (`raw_strength_for`)
- **What happens:**
  1. `update_pass_2a` builds `check_set` by taking `used_by` of **every neuron that activated this frame** (`recognize.rs:321-327`). Because base pixels (white/black) activate on every image frame and sit at the bottom of almost every lifted stack (`used_by` tracks all stack depths), `check_set` sweeps **nearly every living function in the entire dictionary** on every single frame (~59 ms/image at 459 functions, growing linearly with dictionary size!).
  2. Inside `try_leave_interneuron` and `try_cut_split_interneuron`, every checked function calls `relation_raw_strength` → `raw_strength_for` (`neuron.rs:370-427`), which scans **all `H` indexed rows and all their edges** — even though callers ONLY ever test whether raw strength is `< 2.0` or `< 3.0`!
- **Fix:**
  1. **Early-exit threshold in `raw_strength_for`:** Add `raw_strength_at_least(rel, for_func, threshold: f32) -> f32` (stop scanning rows as soon as `total >= threshold`, i.e., `2.0` or `3.0` — typically returning after 2–3 rows instead of scanning all `H = 256` rows!).
  2. **Incremental / dirty-only Pass 2a sweep:** Only check non-firing functions in `used_by` whose endpoint raw strength could actually have **decreased** this frame (i.e., an endpoint neuron had a history row evicted or newly covered by a different parent — if an endpoint only *gained* rows or had no eviction, a passing relation's raw strength cannot have dropped below `2` or `3`!). Also check `used_by` at `depth == 0` (direct relation endpoints) for raw-strength checks rather than deep lower-stack ancestors whose top-level relations didn't touch the activated neuron.

---

### Perf 3 — `create_pass_2b` Rebuilds All Candidates and Scans the Entire Board After Every Single Created Interneuron
- **Location:** [brain/brain-core/src/recognize.rs](../brain/brain-core/src/recognize.rs#L1433-L1568)
- **What happens:**
  1. Inside the inner `loop`, after allocating just **one** new interneuron, `create_pass_2b` scans **every active edge on `self.thalamus.board.edges`** (`recognize.rs:1447`), builds an `EdgeSnapshot` and `FuncRelation` per edge, calls `any_listener_holds_exact(&rel)`, groups them into a fresh `FxHashMap`, and recomputes `self.relation_raw_strength(&g.rel, None)` across `H` rows for every group (`O(created × active_edges × H)` per wave!).
  2. At `recognize.rs:1543`, it passes `all_eids: Vec<EdgeId>` (every edge on the entire board!) to `find_and_fit(&self.thalamus, &all_eids, Some(new_inter))`, even though we already know the winning group's exact matching edge IDs.
- **Measured impact:** ~9 ms/image at 14×14, scaling up sharply on 28×28 where ~10–13 functions are added per image.
- **Fix:**
  - Store `Vec<EdgeId>` per candidate `Group` on the first scan, pass only the winning group's `EdgeId`s (plus incident edges of matched activations if extending a cycle) to `find_and_fit`, and incrementally update/invalidate only groups affected by removed/lifted edges instead of rescanning the entire board after each single creation.

---

## Tier 2 — Hot-Loop Allocations & Indexing Overhead (Pass 1 / Large-Board Scaling)

### Perf 4 — Hot-Loop `edge.snapshot()` Heap Allocations Before the O(1) Top Hard Gate in `election.rs`
- **Locations:**
  - [brain/brain-core/src/election.rs](../brain/brain-core/src/election.rs#L116) (`find_best_matching_edge`)
  - [brain/brain-core/src/election.rs](../brain/brain-core/src/election.rs#L281) (`fit_closed_shape` → `match_between`)
  - [brain/brain-core/src/election.rs](../brain/brain-core/src/election.rs#L521) (`fit_extend_live_call`)
  - [brain/brain-core/src/election.rs](../brain/brain-core/src/election.rs#L643) (`fit_extend_non_advancing_call`)
  - [brain/brain-core/src/election.rs](../brain/brain-core/src/election.rs#L822) (`find_closing_edge_to_call`)
  - [brain/brain-core/src/election.rs](../brain/brain-core/src/election.rs#L897) (`find_and_fit`)
- **What happens:** Every single time Fitting inspects an active board `Edge`, it calls `edge.snapshot()` — allocating two fresh `Vec<SnapFrame>`s and cloning `Offset` on the heap — **before** checking the O(1) top hard gate (`offset`, `top_a.(neuron, phase_id, lap)`, `top_b.(neuron, phase_id, lap)`), which rejects the vast majority of candidate edges immediately.
- **Fix:** Make `match_oriented` generic over a zero-allocation `StackFrameView` trait (implemented by both `EdgeStackFrame` and `SnapFrame`), or provide `match_oriented_edge` reading `&edge.end_a` and `&edge.end_b` directly.

---

### Perf 5 — `score_end_stack()` Allocates Nested `Vec<Vec<...>>` on Every Non-Exact Stack Comparison
- **Location:** [brain/brain-core/src/dictionary.rs](../brain/brain-core/src/dictionary.rs#L273-L339)
- **What happens:** Whenever `match_oriented` falls past the exact-equality fast path into symmetric union stack error (`score_end_stack`), it allocates `2 × (m + 2)` heap `Vec`s (`best_err: Vec<Vec<f32>>` and `best_units: Vec<Vec<usize>>`), even though lifted stacks are typically 1–6 frames deep.
- **Fix:** Use a flat fixed-size stack array (e.g., `const MAX_INLINE: usize = 16`, `[f32; 256]` + `[usize; 256]` on the stack, falling back to a single flat `Vec` only if `m >= 16 || n >= 16`).

---

### Perf 6 — `Neuron::rebuild_indexes()` Deep-Clones the Entire `H`-Row History
- **Location:** [brain/brain-core/src/neuron.rs](../brain/brain-core/src/neuron.rs#L271-L278)
- **What happens:** `let rows: Vec<HistoryRow> = self.history.iter().cloned().collect();` deep-clones all `H` `HistoryRow`s and all their `EdgeSnapshot`s just to avoid borrowing `&self.history` while mutating `self.hist_index` / `self.inner_index`.
- **Fix:** Extract a free helper `index_row_into(&mut hist_index, &mut inner_index, row: &HistoryRow)` and iterate `for row in &self.history` with zero clones.

---

### Perf 7 — `O(H²)` Dedup and Linear `Vec::retain` / `Vec::contains` on `hist_index` Lists
- **Locations:**
  - [brain/brain-core/src/neuron.rs](../brain/brain-core/src/neuron.rs#L370-L387) (`raw_strength_for`: `if !seqs.contains(&s) { seqs.push(s); }` is `O(H²)` when merging `key_direct` and `key_lifted`, plus clones `Offset` per map lookup)
  - [brain/brain-core/src/neuron.rs](../brain/brain-core/src/neuron.rs#L249), [neuron.rs](../brain/brain-core/src/neuron.rs#L261), [neuron.rs](../brain/brain-core/src/neuron.rs#L308), [neuron.rs](../brain/brain-core/src/neuron.rs#L316) (`hist_index` / `inner_index` lists are `Vec<RowSeq>` linearly scanned via `.contains()` and `.retain()` on every admission, live update, and eviction)
- **Fix:** Since `RowSeq` is strictly monotonic, store `hist_index` lists as sorted `VecDeque<RowSeq>` (push back on admission, `binary_search` on live update, `pop_front` on oldest-row eviction → `O(1)` eviction and `O(H)` merge).

---

## Tier 3 — Minor Per-Frame / Small-Batch Overhead

### Perf 8 — Per-Frame Whole-Registry Scans (`measure_board_span`, `count_functions`, `count_connections`)
- **Locations:**
  - [brain/brain-core/src/brain.rs](../brain/brain-core/src/brain.rs#L262) & [brain.rs](../brain/brain-core/src/brain.rs#L300) (`measure_board_span()` runs **twice** every frame over all living interneurons and their definitions)
  - [brain/brain-core/src/brain.rs](../brain/brain-core/src/brain.rs#L290) (`count_functions()` scans the whole registry every frame)
  - [brain/brain-core/src/brain.rs](../brain/brain-core/src/brain.rs#L291) & [thalamus.rs](../brain/brain-core/src/thalamus.rs#L257-L259) (`count_connections()` dispatches Rayon across **all living neurons** every frame solely for `last_stats.connections`)
- **Fix:** Maintain `total_functions` and `total_connections` counters incrementally, and recompute `measure_board_span()` only when `reach_of` or living `FuncDef`s actually change.

---

### Perf 9 — `Neuron::read_connections(holder_phase)` Linearly Scans Every Connection Across All Phases
- **Location:** [brain/brain-core/src/neuron.rs](../brain/brain-core/src/neuron.rs#L100), [neuron.rs](../brain/brain-core/src/neuron.rs#L686-L692)
- **What happens:** `connections` is a flat `FxHashMap<(PhaseId, NeuronId, PhaseId, Offset), Conn>`, so `read_connections(holder_phase)` scans all phases' connections on every `infer` call.
- **Fix:** Partition by `holder_phase`: `FxHashMap<PhaseId, FxHashMap<(NeuronId, PhaseId, Offset), Conn>>`.

---

### Perf 10 — `Brain::match_board()` Rebuilds `stood_by_frame` When Zero Interneuron Inferences Exist
- **Location:** [brain/brain-core/src/selection.rs](../brain/brain-core/src/selection.rs#L211-L227)
- **What happens:** Every frame, `match_board()` allocates `stood_by_frame` and clones `Axes`/`Pos` for every board activation even when no standing inference targets a `Kind::Inter` neuron (e.g., all `eventsToActions` stock runs).
- **Fix:** Early return if no activation holds any non-struck inference targeting a living `Kind::Inter` neuron.

---

### Perf 11 — Unconditional Rayon Parallel Dispatch on Single-Region / Tiny Batches
- **Location:** [brain/brain-core/src/thalamus.rs](../brain/brain-core/src/thalamus.rs#L196-L227)
- **What happens:** `Thalamus::dispatch` and `dispatch_living` always invoke Rayon `.par_iter_mut()`, even when `self.regions.len() == 1` or `tasks.len() <= 1`.
- **Fix:** Short-circuit to a plain sequential loop whenever `self.regions.len() <= 1` or `tasks.len() <= 1`.
