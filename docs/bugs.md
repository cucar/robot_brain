# Coding Bugs & Invariant Defects (`brain/brain-core`)

This document tracks **concrete coding bugs and invariant defects** in the current working-directory Static Wavefront implementation of `brain/brain-core`.

- **Design / spec questions** (where the code matches `docs/algorithm.md` or where the spec itself is silent/ambiguous) are tracked separately in [docs/algorithm-updates.md](algorithm-updates.md) §10.
- **Performance bottlenecks** (correctness-preserving speedups) are tracked separately in [docs/performance.md](performance.md).
- **Rule:** Do not modify Rust code without explicit user approval for each specific bug fix.

---

## Bug 1 — Pass 1 Never Re-Probes Existing Active Edges at Live Call Tips After a Pass 2a `Join` (`A2`: `#7 = #5 → #5` in `six-bar-lap`)

- **Location:** [brain/brain-core/src/recognize.rs](../brain/brain-core/src/recognize.rs#L87-L96)
- **What the spec says:** `docs/algorithm.md:1305` (R50 — No retroactive `cover_by_join`): when a relation joins an existing function in Pass 2a, *"Pass 1 covers it cleanly from the next frame on."*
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
  - **Frame 50:** A *third* `#5` Call fires, reaching strength 3 on `#5 → #5`, so Pass 2b spawns the redundant wrapper `#7(cycle): #5 → #5` (11 frames after the first Join — *not* on the same frame as `gemini-fuckup.md` erroneously claimed).
  - **Frame 56:** `#5`'s closing relation leaves again and `#5` stays a thread inside `#7`.
- **Why Gemini's reverted Change 2 was wrong:** Re-running `find_and_fit` + `elect_fits` inside Pass 2a directly violates `R26` (*"never re-enters Pass 1"*) and `R50` (*"No retroactive `cover_by_join`"*).
- **Proposed fix:**
  1. In Pass 1 Wave 0 (`recognize.rs:88-96`), also include active edges incident on live uncovered Calls (or specifically Calls whose interneuron's `FuncDef` mutated in the previous frame's Pass 2a) in `probe_set`, so Self-Stripping tests the newly joined relation on the very next frame (`Frame 40`) exactly as `algorithm.md:1305` specifies.
  2. **Secondary guard to verify in `create_pass_2b` (`recognize.rs:1464`):** Check whether `any_listener_holds_exact` in `create_pass_2b` should also apply Self-Stripping (`D34`) when testing a lifted edge `[..., F@p_back] — [..., F@p_front]` (in case a lifted `#5 → #5` edge *does* already have strength `>= 3` on the exact same frame `F` joins its stripped closing relation, before the next frame's Pass 1 runs).

---

## Bug 2 — `fit_extend_live_call` Computes `lap` from `call.covers.len()` Instead of `call.stretch_count`

- **Location:** [brain/brain-core/src/election.rs](../brain/brain-core/src/election.rs#L560) (compare with [board.rs](../brain/brain-core/src/board.rs#L68), [board.rs](../brain/brain-core/src/board.rs#L747), [board.rs](../brain/brain-core/src/board.rs#L953))
- **What happens:**
  - `Activation` explicitly keeps a separate `stretch_count: u32` field because `prune_before()` trims aged-off child `ActId`s out of `call.covers` (`board.rs:953`: `act.covers.retain(|cid| !dead_acts.contains(cid))`).
  - `extend_live_call()` properly uses `c.stretch_count` (`board.rs:747`).
  - **However**, `fit_extend_live_call()` still computes:
    ```rust
    let base_step = call.covers.len(); // index of first new step
    ...
    let first_lap = if is_adv { (base_step / k) as u32 } else { 0 };
    ...
    let lap = if is_adv { (step_idx / k) as u32 } else { 0 };
    ```
- **Impact:** Once an advancing temporal cycle runs longer than the board retention span `S` and `prune_before` trims older children out of `call.covers`, `call.covers.len()` stops growing (stays bounded by `~S`). Every subsequent extension computes the wrong `lap` (frozen or oscillating), corrupting `call.lap`, `CoveredSlot.lap`, and lifted `EdgeStackFrame.lap`!
- **Proposed fix:** Replace `let base_step = call.covers.len();` at `election.rs:560` with `let base_step = call.stretch_count as usize;`.

---

## Bug 3 — `create_pass_2b` Prematurely Seals 1-Bead Self-Cycles on `neuron` Alone, Ignoring `phase_id` and `lap` (`B2`: `KGC` `f5` & `f8`)

- **Location:** [brain/brain-core/src/recognize.rs](../brain/brain-core/src/recognize.rs#L1529-L1530) (compare with [dictionary.rs](../brain/brain-core/src/dictionary.rs#L101-L103) and [dictionary.rs](../brain/brain-core/src/dictionary.rs#L363-L374))
- **What the spec / doc comment says:** `FuncDef::new_single` (`dictionary.rs:102`) and `docs/algorithm-updates.md:300` state: *"is_cycle = true immediately if `end_a == end_b` and `offset != 0`"* (e.g., `W —(+1,0)— W`).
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
  - *(Correction to `gemini-fuckup.md` B2: `dictionary.rs:363-374` hard-gates `oa_top.lap != ra_top.lap`, so `D54` does NOT merge `l3` and `l2` at `0.25 < 0.5`; instead `is_self_cycle` seals them into separate dead-end 1-bead cycles!)*
- **Proposed fix:** Check full top-frame equality (or full stack equality `rel_template.end_a == rel_template.end_b`, matching `FuncDef::new_single`'s doc comment and `algorithm-updates.md:300`):
  ```rust
  let is_self_cycle = rel_template.end_a == rel_template.end_b
      && !rel_template.offset.is_zero();
  ```
  *(Note: verify whether `top_a() == top_b()` vs `end_a == end_b` is needed for lifted 1-bead cycles like `#WhiteRow — #WhiteRow` where both ends share the same base pixel neuron and `(neuron, phase_id, lap)`.)*

---

## Bug 4 — `cover_new_call` Under-Counts `reach_t` Using Direct Children's Tip Frames Instead of Full Covered Spans (`B3`)

- **Location:** [brain/brain-core/src/board.rs](../brain/brain-core/src/board.rs#L575-L584)
- **What the spec says:** `docs/algorithm.md:369-371` (`D4`): *"a call's temporal reach spans back to the earliest frame of anything it covers (stopping at one lap on an advancing cycle), and the same number `reach_t` runs forward as the span over which its neuron connects (D9, D25)."*
- **What the code actually does:**
  ```rust
  min_t = min_t.min(c.pos[0]);
  max_t = max_t.max(c.pos[0]);
  ...
  let reach_t = (max_t - min_t + 1).max(1);
  ```
  It uses `c.pos[0]` (each direct child's **tip** frame) instead of `c.lo[0]` and `c.hi[0]` (the full covered frame span).
- **Observed on live build:**
  - In `six-bar-lap`, `#7` at frame `764` covers two `#5` Calls with tips `758` and `764` (spanning 12 frames total, `753..=764`), yet gets `reach_t = 764 - 758 + 1 = 7`.
  - On any hierarchical parent covering child A (`f1..f6`, tip `f6`) and child B (`f7..f12`, tip `f12`), `reach_t` is `7` instead of `12`, so its connections cannot even reach across its own 12-frame span.
- **Proposed fix:** Compute `reach_t` from `lo[0]..=hi[0]` (capping an advancing cycle's own `reach_t` to 1 lap per `D4`, while letting non-advancing parents span the full `lo[0]..=hi[0]` of their covered children). *(Depends on confirming Question 1 in [docs/algorithm-updates.md](algorithm-updates.md) §10 that `reach_t` remains in `D4`/`D9`/`D25`.)*

---

## Bug 5 — `extend_live_call` Files Moved Calls Under `frames.back_mut()` (`fno`) Instead of `fr.no == new_frame` (`B5`)

- **Location:** [brain/brain-core/src/board.rs](../brain/brain-core/src/board.rs#L808-L819) (compare with `cover_new_call` at [board.rs](../brain/brain-core/src/board.rs#L622-L626))
- **What the spec says:** `docs/algorithm.md:280` (`D8`): a call *"stands at the frame of its latest covered activation for board retention (D9)."*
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
- **Proposed fix:** Remove `call_id` from all `FrameRec`s (or `old_frame` plus safety retain) and insert it into the `FrameRec` matching `new_frame = call.pos[0] as FrameNumber` (falling back to `frames.back_mut()` only if `new_frame` is absent).

---

## Bug 6 — `prune_before` Deletes Active Lifted Edges When `base_a`/`base_b` Ages Off Even While `top_a` and `top_b` Are Alive (`B2`)

- **Location:** [brain/brain-core/src/board.rs](../brain/brain-core/src/board.rs#L932-L945)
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
- **Why this is a bug:** When a live temporal Call `C` spans several frames (e.g., `f1..f7`, tip at `f7 >= min_frame`), its earliest covered base activation (`base_b = f1`) ages off (`f1 < min_frame`) while `C` itself is **still alive on the board**. Checking `dead_acts.contains(&e.base_a) || dead_acts.contains(&e.base_b)` destroys active lifted edges connecting two **living** top Calls (`top_a` and `top_b`), severing the lifted graph prematurely!
- **Proposed fix:** Prune active edges strictly when either **top** activation is dead:
  `dead_acts.contains(&e.top_a().act) || dead_acts.contains(&e.top_b().act)`.
  (Do **not** add Gemini's 1-hop uncovered peer rescue — that violates `D9` and is tracked separately in [docs/algorithm-updates.md](algorithm-updates.md) §10 Question 5.)

---

## Bug 7 — `infer_board()` Skips Calls Created or Extended Onto a Tip Frame `< fno` (`B4`)

- **Location:** [brain/brain-core/src/connect.rs](../brain/brain-core/src/connect.rs#L339-L346)
- **What the code actually does:**
  ```rust
  for (&aid, a) in &self.thalamus.board.activations {
      if (a.pos[0] as FrameNumber) == fno {
          reads.push((aid, a.neuron, a.phase_id));
      }
  }
  ```
- **What goes wrong:** Whenever a Call is created or extended during frame `fno` onto a child whose tip is `fno - 1`:
  - A **brand-new** Call is skipped and has `inferences = []` for its entire lifetime.
  - An **extended** Call is skipped and keeps its **stale `inferences`** from its *previous* `phase_id`, now evaluated relative to its *new* `pos[0]` — shifting old predictions onto the wrong future bars!
- **Spec cross-reference:** See [docs/algorithm-updates.md](algorithm-updates.md) §10 Question 7 (`algorithm.md:1553` is currently silent on Calls created/extended after their latest covered frame).
- **Proposed fix (once Question 7 is confirmed):** Add `needs_infer: bool` on `Activation` (set `true` on base creation, `cover_new_call`, `extend_live_call`, and any phase-changing rewrite; cleared in `infer_board()` after reading connections).

---

## Bug 8 — Incomplete `Inline-Merge` Bookkeeping (`A3a/A3b`)

- **Locations:**
  - [brain/brain-core/src/neuron.rs](../brain/brain-core/src/neuron.rs#L625-L650) (`Neuron::rewrite_inline_merge`)
  - [brain/brain-core/src/neuron.rs](../brain/brain-core/src/neuron.rs#L737-L761) (`rewrite_snap_stack_inline`)
  - [brain/brain-core/src/recognize.rs](../brain/brain-core/src/recognize.rs#L792-L1034) (`try_inline_merge_child`)
- **Four distinct defects:**
  1. **Missing `hist_changed = true` on `covered_by` updates (`neuron.rs:634-636`):**
     ```rust
     if row.covered_by == Some(child) {
         row.covered_by = Some(parent);
     }
     ```
     If only `row.covered_by` changed on a neuron, `hist_changed` stays `false` and `rebuild_indexes()` is skipped.
  2. **Orphaned `connections` on `parent` and higher neurons (`recognize.rs:901-905, 979-1034`):**
     `try_inline_merge_child` allocates brand-new `PhaseId`s (`mapped_p_i`) on `parent` to replace `parent_child_phase`, but **never** updates `parent.connections` keyed on `holder_phase == parent_child_phase` or other neurons' connections targeting `(parent, parent_child_phase)`. All learned reward estimates attached to `parent_child_phase` are silently orphaned!
  3. **Bare `[..., child@p_i]` history rows (`neuron.rs:737-761`):**
     `rewrite_snap_stack_inline` only collapses adjacent pairs `[child@p_i, parent@p_child]`. Base-neuron history rows holding bare `[..., child@p_i]` are left referencing `child` and later stripped by `reap()` → `forget_neuron(child)`. *(Spec decision required first — see [docs/algorithm-updates.md](algorithm-updates.md) §10 Question 3.)*
  4. **Live `Board` `Activation`s and active `Edge` stacks out of sync (`recognize.rs:979-1034`):**
     `try_inline_merge_child` rewrites `FuncDef`s and `Neuron.history` immediately, leaving live `Board` Calls and active `Edge` stacks carrying `child` and `parent`'s old `parent_child_phase`. *(Spec decision required first — see [docs/algorithm-updates.md](algorithm-updates.md) §10 Question 3.)*

---

## Bug 9 — Silent Fallback to Parent Tip Phase When `covered_slot` Is Missing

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
- **Why this is a bug:** This is a direct leftover of the old fallback pattern. Every covered activation (`cur.covered_by.is_some()`) MUST have `cur.covered_slot.is_some()` set when covered (`cover_new_call` line 651, `extend_live_call` line 770). Silently substituting the parent's *tip* `(phase_id, lap, step)` masks invariant corruption and fabricates wrong lifted edge stacks whenever `covered_slot` is accidentally unset.
- **Proposed fix:** Replace the silent fallback with `debug_assert!(cur.covered_slot.is_some(), ...)` / `expect(...)` (or skip/error explicitly if a corrupt backup is loaded).

---

## Bug 10 — Silent Fallback to `defs[0]` Bead `0` in `find_def_and_anchor` When `phase_id` Is Missing

- **Location:** [brain/brain-core/src/expansion.rs](../brain/brain-core/src/expansion.rs#L32-L40)
- **What the code does:**
  ```rust
  fn find_def_and_anchor(&self, neuron: NeuronId, phase_id: PhaseId) -> Option<(&FuncDef, usize)> {
      let n = self.thalamus.neuron(neuron)?;
      for def in &n.defs {
          if let Some(idx) = def.phases.iter().position(|&p| p == phase_id) {
              return Some((def, idx));
          }
      }
      n.defs.first().map(|d| (d, 0))
  }
  ```
- **Why this is a bug:** If a `phase_id` was removed by `Leave`, `Cut-Split`, or `Inline-Merge`, `find_def_and_anchor` silently expands `defs[0]` anchored at bead `0` instead of returning `None` — silently placing expanded child symbols at the **wrong** spacetime positions and corrupting `R49` matching and `R28` expansion!
- **Proposed fix:** Return `None` when `phase_id` is not found in any `FuncDef` of `neuron` (remove line 39's fallback).

---

## Known Deferred Incomplete Feature (Tracked for Visibility)

### Multi-Level Spatial Expansion Composes Direction-Only Touch-Point Offsets Directly
- **Location:** [brain/brain-core/src/expansion.rs](../brain/brain-core/src/expansion.rs#L60-L106)
- **What happens:** `expand_once` adds `def.rels[i].offset` (now direction-only base touch-point offsets `{-1, 0, +1}^d`) directly onto child Call positions. This is exact for 1D time-only streams (where consecutive steps touch at `+1`), but misplaces child Calls on multi-level 2D/3D spatial shapes (e.g., bars of length > 1 meeting at corners).
- **Status:** Intentionally deferred in [docs/algorithm-updates.md](algorithm-updates.md) §8.2 until the Static recognition core is proven.
