# Coding Bugs & Invariant Defects (`brain/brain-core`)

This document tracks **concrete coding bugs and invariant defects** in the current working-directory Static Wavefront implementation of `brain/brain-core`.

- **Specification** → [docs/algorithm.md](algorithm.md)
- **Runtime performance bottlenecks** (correctness-preserving speedups) → [docs/performance.md](performance.md)
- **Rule:** Do not modify Rust code without explicit user approval for each specific bug fix.

*(Old Bugs #4 [`reach_t` miscomputation], #7 [`infer_board()` skipping `< fno`], and #10 [`expansion.rs` `find_def_and_anchor` fallback] were removed after dropping `reach_t` and moving `R28`/`R36`/`R45`/`R49` under construction.)*

---

## Bug 1 — Pass 1 Never Re-Probes Existing Active Edges at Live Call Tips After a Pass 2a `Join` (`A2`: `#7 = #5 → #5` in `six-bar-lap`)

- **Location:** [brain/brain-core/src/recognize.rs](../brain/brain-core/src/recognize.rs#L87-L96)
- **What the spec says:** `docs/algorithm.md` (R50 — No retroactive `cover_by_join`): when a relation joins an existing function in Pass 2a, *"Pass 1 covers it cleanly from the next frame on."*
- **What the code actually does:**
  ```rust
  // Collect active edges touching `newly_act` and any in-place extended Calls (+ prior-frame edges on wave 0)
  let mut probe_set: FxHashSet<EdgeId> = FxHashSet::default();
  if wave == 0 {
      probe_set.extend(extra_probe_edges.iter().copied());
  }
  for &aid in newly_act.iter().chain(extended_acts.iter()) {
      if let Some(eids) = self.thalamus.board.edges_by_act.get(&aid) {
          probe_set.extend(eids.iter().copied());
      }
  }
  ```
  Pass 1 **only** probes edges touching `newly_act`, `extended_acts`, or `extra_probe_edges` (newly spawned base edges on the current frame). It **never** re-probes an already-existing active edge touching the tip of a live Call from an earlier frame.
- **Verified failure trace on `six-bar-lap` (30 laps):**
  - **Frame 39 (Bar 3):** `spawn_base_edges` spawns `[#6@f38, #5@f38] —(+1)— [#0@f39]` and puts it in `extra_probe_edges`. Pass 1 runs before `#5` has its closing relation, so nothing matches. Then Pass 2a `Join` adds `#6 → #0` to `#5`, closing `#5` into a cycle.
  - **Frames 40–43:** `spawn_base_edges` spawns `[#0@f39] —(+1)— [#1@f40]` (touching `#0@f39` and `#1@f40`, *not* `#5@f38`). Because Pass 1 wave 0 never probes active edges standing at live Call `#5@f38`'s tip, `[#6@f38, #5@f38] — [#0@f39]` is **never tested again**! `#5@f38` sits stranded and never extends.
  - **Frame 44:** A *second* `#5` Call is created for the new lap, and `#5`'s newly joined closing relation leaves (`R18`).
  - **Frame 45:** The closing relation joins `#5` again.
  - **Frame 50:** A *third* `#5` Call fires, reaching strength 3 on `#5 → #5`, so Pass 2b spawns the redundant wrapper `#7(cycle): #5 → #5`.
  - **Frame 56:** `#5`'s closing relation leaves again and `#5` stays a thread inside `#7`.
- **Proposed fix:**
  1. In Pass 1 Wave 0 (`recognize.rs:88-96`), also include active edges incident on live Calls whose interneuron's `FuncDef` mutated in the previous frame's Pass 2a (or live Calls in general) in `probe_set`, so Self-Stripping tests the newly joined relation on the very next frame (`Frame 40`) exactly as `algorithm.md` specifies.
  2. **Secondary guard to verify in `create_pass_2b` (`recognize.rs:1464`):** Check whether `any_listener_holds_exact` in `create_pass_2b` should also apply Self-Stripping (`D34`) when testing a lifted edge `[..., F@p_back] — [..., F@p_front]` (in case a lifted `#5 → #5` edge already has strength `>= 3` on the exact same frame `F` joins its stripped closing relation, before the next frame's Pass 1 runs).

---

## Bug 2 — `fit_extend_live_call` Computes `lap` from `call.covers.len()` Instead of `call.stretch_count`

- **Location:** [brain/brain-core/src/election.rs](../brain/brain-core/src/election.rs#L560) (compare with [board.rs](../brain/brain-core/src/board.rs#L68), [board.rs](../brain/brain-core/src/board.rs#L747), [board.rs](../brain/brain-core/src/board.rs#L953))
- **What happens:**
  - `Activation` explicitly keeps a separate `stretch_count: u32` field because board pruning trims aged-off child `ActId`s out of `call.covers` (`board.rs:953`: `act.covers.retain(|cid| !dead_acts.contains(cid))`).
  - `extend_live_call()` properly uses `c.stretch_count` (`board.rs:747`).
  - **However**, `fit_extend_live_call()` still computes:
    ```rust
    let base_step = call.covers.len(); // index of first new step
    ...
    let first_lap = if is_adv { (base_step / k) as u32 } else { 0 };
    ...
    let lap = if is_adv { (step_idx / k) as u32 } else { 0 };
    ```
- **Impact:** Once an advancing temporal cycle runs longer than the temporal board window `T` and pruning trims older children out of `call.covers`, `call.covers.len()` stops growing (stays bounded by `~T`). Every subsequent extension computes the wrong `lap` (frozen or oscillating), corrupting `call.lap`, `CoveredSlot.lap`, and lifted `EdgeStackFrame.lap`!
- **Proposed fix:** Replace `let base_step = call.covers.len();` at `election.rs:560` with `let base_step = call.stretch_count as usize;`.

---

## Bug 3 — `create_pass_2b` Prematurely Seals 1-Bead Self-Cycles on `neuron` Alone, Ignoring `phase_id` and `lap` (`B2`: `KGC` `f5` & `f8`)

- **Location:** [brain/brain-core/src/recognize.rs](../brain/brain-core/src/recognize.rs#L1529-L1530) (compare with [dictionary.rs](../brain/brain-core/src/dictionary.rs#L101-L103) and [dictionary.rs](../brain/brain-core/src/dictionary.rs#L363-L374))
- **What the spec / doc comment says:** `FuncDef::new_single` (`dictionary.rs:102`) and `docs/algorithm.md` (`R50`) state: *"is_cycle = true immediately if `end_a == end_b` and `offset != 0`"* (e.g., `W —(+1,0)— W`).
- **What the code actually does:**
  ```rust
  let is_self_cycle = rel_template.top_a().neuron == rel_template.top_b().neuron
      && !rel_template.offset.is_zero();
  ```
  It checks **only** `top_a().neuron == top_b().neuron`, completely ignoring `phase_id` and `lap` (and lower stack frames).
- **Verified impact on single-channel `KGC` (`--mode one --laps 30`):**
  - On `KGC` (`UDUDUDU` 7-bar streak followed by `UDUDU` 5-bar streak), the lifted edge from a finished `#4` streak to the next `#4` streak has different laps on its two ends: `#4@p0(lap=3) → #4@p0(lap=0)` (and `#4@p0(lap=2) → #4@p0(lap=0)`).
  - Because `top_a().neuron == top_b().neuron == #4`, `create_pass_2b` immediately marks it `is_cycle = true` at birth!
  - In the live baseline output of `KGC --mode one --laps 30`, the dictionary literally contains **two separate** broken 1-bead cycles over `f4`:
    - `function f5 | level 2 | nodes call(f4) | relations call(f4) → call(f4) at t1 | a cycle`
    - `function f8 | level 2 | nodes call(f4) | relations call(f4) → call(f4) at t1 | a cycle | a call in the last cycle`
  - Because `try_join_interneuron` skips cycles (`recognize.rs:1054`: `if d.is_cycle ... { continue; }`), neither `f5` nor `f8` can ever `Join` the other transition to form the clean 2-bead 12-bar cycle!
- **Proposed fix:** Check full stack equality `rel_template.end_a == rel_template.end_b` (matching `FuncDef::new_single`'s doc comment and `R50`):
  ```rust
  let is_self_cycle = rel_template.end_a == rel_template.end_b
      && !rel_template.offset.is_zero();
  ```
  *(Note: verify whether `top_a() == top_b()` vs `end_a == end_b` is needed for lifted 1-bead cycles like `#WhiteRow — #WhiteRow` where both ends share the same base pixel neuron and `(neuron, phase_id, lap)`.)*

---

## Bug 4 — `extend_live_call` Files Moved Calls Under `frames.back_mut()` (`fno`) Instead of `fr.no == new_frame` (`B5`)

- **Location:** [brain/brain-core/src/board.rs](../brain/brain-core/src/board.rs#L808-L819) (compare with `cover_new_call` at [board.rs](../brain/brain-core/src/board.rs#L622-L626))
- **What the spec says:** `docs/algorithm.md` (`D8`, `D9`): a Call's positions and board-window liveness track its covered bounds `lo..=hi`, not blindly the latest frame `fno`.
- **What the code actually does:**
  ```rust
  if moved_frame {
      for fr in self.frames.iter_mut() {
          if fr.no == old_frame {
              fr.acts.retain(|&id| id != call_id);
          }
      }
      if let Some(fr) = self.frames.back_mut() {
          if !fr.acts.contains(&call_id) {
              fr.acts.push(call_id);
          }
      }
  }
  ```
  Unlike `cover_new_call` (which properly searches `self.frames.iter_mut().rev().find(|f| f.no == tip_frame)`), `extend_live_call` blindly files `call_id` under `self.frames.back_mut()` (`fno`) even when `call.pos[0]` (`new_frame`) is `< fno`!
- **Observed on live build:** In `KGC+GLD` at frame `116`, a Call with tip at frame `111` was listed under frame `113`. And if that Call later moves forward again, `fr.no == old_frame` fails to remove the misfiled entry in frame `113`.
- **Proposed fix:** Remove `call_id` from all `FrameRec`s (or `old_frame` plus safety retain) and insert it into the `FrameRec` matching `new_frame = call.pos[0] as FrameNumber` (falling back to `frames.back_mut()` only if `new_frame` is absent)—or reconcile directly with board-window liveness (`D9`).

---

## Bug 5 — Board Pruning Deletes Active Lifted Edges When `base_a`/`base_b` Scrolls Off Even While `top_a` and `top_b` Are Alive (`B2`)

- **Location:** [brain/brain-core/src/board.rs](../brain/brain-core/src/board.rs#L932-L945)
- **What the spec says:** `docs/algorithm.md` (`D9`): a Call stays alive as long as at least one covered position remains inside the board window `(T, X, Y, …)`. Active board `Edge`s survive as long as both top activations (`top_a`, `top_b`) stay alive.
- **What the code actually does:**
  ```rust
  let dead_edges: Vec<EdgeId> = self
      .edges
      .values()
      .filter(|e| {
          dead_acts.contains(&e.base_a)
              || dead_acts.contains(&e.base_b)
              || dead_acts.contains(&e.top_a().act)
              || dead_acts.contains(&e.top_b().act)
      })
      .map(|e| e.id)
      .collect();
  ```
- **Why this is a bug:** When a live Call `C` spans several frames or positions and its earliest covered base activation (`base_b`) scrolls off the board window while `C` stays alive, checking `dead_acts.contains(&e.base_a) || dead_acts.contains(&e.base_b)` destroys active lifted edges between two living top Calls (`top_a` and `top_b`).
- **Proposed fix:** Prune active edges strictly when either **top** activation is dead:
  `dead_acts.contains(&e.top_a().act) || dead_acts.contains(&e.top_b().act)`.

---

## Bug 6 — Incomplete `Inline-Merge` Bookkeeping (`A3a/A3b`)

- **Locations:**
  - [brain/brain-core/src/neuron.rs](../brain/brain-core/src/neuron.rs#L625-L650) (`Neuron::rewrite_inline_merge`)
  - [brain/brain-core/src/neuron.rs](../brain/brain-core/src/neuron.rs#L737-L761) (`rewrite_snap_stack_inline`)
  - [brain/brain-core/src/recognize.rs](../brain/brain-core/src/recognize.rs#L865-L1034) (`try_inline_merge_child`)
- **Four defects (all specified in `docs/algorithm.md` `R54`):**
  1. **Missing `hist_changed = true` on `covered_by` updates (`neuron.rs:634-636`):**
     ```rust
     if row.covered_by == Some(child) {
         row.covered_by = Some(parent);
     }
     ```
     If only `covered_by` changed on a neuron, `hist_changed` stays `false` and `rebuild_indexes()` is skipped.
  2. **Bare `[..., child@p_i]` observations not rewritten (`neuron.rs:737-761`):**
     `rewrite_snap_stack_inline` only collapses adjacent pairs `[child@p_i, parent@p_child]`. Per `R54`, bare `[..., child@p_i]` stacks must also rewrite to `[..., parent@mapped_p_i]` so `parent` keeps its newly spliced relation's strength.
  3. **Live `Board` Calls and active `Edge` stacks out of sync (`recognize.rs:979-1034`):**
     `try_inline_merge_child` updates `parent.defs` and `Neuron.history` but leaves live `Board` Calls and active `Edge` stacks carrying `child` and `parent`'s old `parent_child_phase`. Per `R54`, live Calls and active edges must be rewritten immediately in place.
  4. **Orphaned reward phases on `parent`:**
     When `parent_child_phase` is replaced by `mapped_p_i`, remap `holder_phase` on `parent`'s `Observation.rewards` alongside `edges` and `inner`.

---

## Bug 7 — Silent Fallback to Parent Tip Phase When `covered_slot` Is Missing

- **Location:** [brain/brain-core/src/board.rs](../brain/brain-core/src/board.rs#L343-L348)
- **What the code does:**
  ```rust
  let slot = cur.covered_slot.unwrap_or(CoveredSlot {
      phase_id: parent.phase_id,
      lap: parent.lap,
      step: parent.step,
      proportion: None,
  });
  ```
- **Why this is a bug:** Every covered activation (`cur.covered_by.is_some()`) MUST have `cur.covered_slot.is_some()` set when covered (`cover_new_call` line 651, `extend_live_call` line 770). Silently substituting the parent's *tip* `(phase_id, lap, step)` masks invariant corruption and fabricates wrong lifted edge stacks whenever `covered_slot` is accidentally unset.
- **Proposed fix:** Replace the silent fallback with `debug_assert!(cur.covered_slot.is_some(), ...)` / `expect(...)` (or skip/error explicitly if a corrupt backup is loaded).

---

## Known Under-Construction Features (Tracked for Visibility)

### `expansion.rs` (Higher-Level Inference Expansion `R28` & Multi-Level Spatial Offsets)
- **Location:** [brain/brain-core/src/expansion.rs](../brain/brain-core/src/expansion.rs#L32-L106)
- **Status:** Higher-level interneuron inference (`R36`), standing plans (`R45`), inference expansion (`R28`/`R30`), and plan matching (`R49`) are under construction (while the current code milestone uses direct 1-frame base-action voting from `Observation.rewards`). When finishing `expansion.rs`, two known issues remain to fix:
  1. Remove the silent fallback to `defs[0]` bead `0` in `find_def_and_anchor` (return `None` when `phase_id` is absent).
  2. **Multi-level spatial touch-point offsets:** Because board edges store direction-only corner/touch-point offsets (`{-1, 0, +1}^d`) rather than full child spans, `expand_once` currently adds `(+1, 0)` directly onto a child Call's anchor position instead of accounting for the child Call's spatial span (e.g., placing a `RightVBar` 1 pixel away from a 5-pixel `TopHBar`'s anchor instead of 5 pixels away). This only affects multi-level 2D/3D spatial expansion.
