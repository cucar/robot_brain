# UCAR Algorithm & Architecture Updates (Working Design Log)

This document tracks the ongoing design review and planned overhaul of [algorithm.md](algorithm.md) and `brain/brain-core`. Decisions are being worked through one by one before updating `algorithm.md` and refactoring the Rust core.

---

## 1. Audit of Current Issues (Why We Are Overhauling)

### 1.1 Architectural rot in `brain/brain-core`
- **`Brain` god-struct (~35 shadow maps):** Election union-find state (`joined`, `jparent`, `jmembers`, `jdirty`, `jlog_seen`, `joined_at`, `joined_stash`, `refused`, `rel_log`), relation/lifting maps (`covered_rel`, `lifted`, `cov_inc`, `lift_forms`, `form_src`, `form_pre`, `taken`, `rel_holders`, `call_edges`, `call_thru`, `call_fit`, `kind_of`, `taken_by_join`, `lift_pending`, `lifts_due`, `grown`), and grouping `RefCell` caches all live directly on `Brain`.
  - `process_frame` must manually `.retain(...)` 13 separate maps every frame.
  - `reset_context()` only clears 4 fields, leaking stale coverage/lifting/refusal state across resets.
- **No first-class `Relation` object on the board:** Relations live only as asymmetric `Vec<BoardRel>` on one end (`Act.rels`), and almost all tracking maps are keyed by bare `(ActRef, ActRef)`, assuming at most one relation per pair of activations.
  - This breaks multi-edges between two calls (covering or refusing one lifted relation between calls `A` and `B` silently covers/refuses all of them; `cover.rs` skips adding a lifted relation if *any* relation already exists between `c` and `x`; deduplication ignores stacks).
- **Type abuse & memory leak in `Pos` (`types.rs`):** `Pos` is an interned `&'static [i32]` leaked forever via `Box::leak` in a global `SPACES` set. Stacks (`make_under`) and fraction pairs (`pair_of_fractions`) are bit-packed into `Pos` with `+1`/`+2` biases to dodge trailing-zero stripping, leaking process memory indefinitely.
- **Cleanup debris:** Leftover `TMPT`/`TMPF`/`TMPK` debug counters and hardcoded frame `eprintln!`s in production code, plus ~40 `*.before-*` / `tmp-*` files in the repo root.

### 1.2 Spec vs. code mismatches & internal `algorithm.md` contradictions
- **Three conflicting offset conventions & broken expansion:**
  - `algorithm.md` contradicts itself: D10 says a lifted relation keeps the original base-to-base offset, while D24 and D18 say it uses the offset from the call's position.
  - The code uses base-to-base (touch-point) offsets for lifted relations (`cover.rs`, `board.rs:305`), call-origin-to-call-origin offsets for two calls sharing an activation (`board.rs:329`), and assumes call-origin-to-call-origin offsets during expansion (`expansion.rs`), misplacing child calls whenever a parent function uses lifted relations.
- **Exact-key lookup vs. error-fit matching:** Fitting matches with error fit (`list_holders_at_any_position`), while grouping checks `by_rel` with exact equality (`find_holder`), allowing duplicate functions over slightly shifted matches.
- **Post-climb mutation bug:** `climb_levels` activates levels 0, 1, 2… (writing history rows), then returns to level 0 grouping and calls `cover_by_join`, retroactively mutating already-activated calls' `covers`, `numbers`, `numbers_at`, and `fired_by.held`.
- **Internal spec contradictions:**
  - Multi-edges between calls: D26 & D55 (L567) allow one edge per lifted relation; D55 (L632) says one edge stands for all of them.
  - Row updates on lift: D10 says rows never take calls; D18 & D55 say the other end's row takes the lifted call (implemented in code).
  - Where `with`/`without` is counted: D57/R50 (L1718–1733) describes counting on the attaching node's neuron; R50 (L1761–1773) describes counting over the interneuron's call rows (implemented in code).
  - Growing anywhere vs. leaving only from `find_end()` (an arbitrary BFS leaf on branching trees).
- **Other gaps:** `Neuron::forget` does not scrub dead `NeuronId`s from `own_under`/`under` stacks or `row.inner`/`row.inner_missed`. Variables (D38/D41/D44), generalizing (R52), and neuron capacity `N` (R16) are in `algorithm.md` but not yet implemented in code.

---

## 2. Core Target Architecture (Agreed Direction)

- **Clean separation of board vs. definition naming:**
  - **Neuron** (definition) → **Activation** (board instance)
  - **Function** (definition) → **Call** (board instance)
  - **Relation** (definition, with types `static`, `periodic`, `scaling`) → **`Edge`** (board instance)
- **First-class `Edge` instances on the `Board`:** Edges are real objects owned by `Board`, born at the base level for each adjacent pair of base activations `{base_a, base_b}` with a fixed base touch-point `offset`, and **lifted in place** as calls cover their ends.
- **No lifecycle enum on the board:** If an `Edge` is on the board, it is active; once covered, it leaves the board.
- **Stacks on both ends:** Each end of an `Edge` carries a stack of activations starting with the base activation at the bottom. Lifting pushes the covering call onto that end's stack in place.
- **Raw stacks in history:** A neuron's history row (`D18`) stores the observed `Edge` stacks (copying `neuron_id`s out since activations eventually leave the board)—no third relation type needed. While an activation is still live/unfolding, new observations append to its existing row (`inner` if extended, `edges` if outside); once the activation finishes, its row is frozen.
- **Error-fit matching:** Functions match their `Relation`s against board/history `Edge`s using error fit. A perfect match saves `1` edge; error reduces savings toward `0` (error `1` = failure). Error is evaluated across both ends.
- **Ordered activation view:** A function represents its covered neurons activating in a canonical order, even when covering space.
- **Strict UCAR constraint (R4):** History depth `H` remains the only free parameter—no magic constants or arbitrary thresholds.

---

## 3. Decision 1 — Terminology, Relation Types, Error Fit & Transitions

**Status:** Core model locked. **Sub-item remaining:** exact **Relation keys** (how relations are keyed/indexed in the dictionary and neuron relation index).

### 3.1 Clean Terminology
Replacing the previously overloaded use of "phase" (and keeping "position" strictly for spacetime coordinates):

| Term | Definition | Source |
|---|---|---|
| **phase** | Which node of the function's definition is active (`1..K`). A 4-node cycle has 4 phases; a 1-node line has 1 phase; a base neuron has 1 phase. Used by connections (`D25`), inference (`R36`), and periodic relations. | Function definition only |
| **lap** | Which pass round an advancing cycle (`0, 1, 2, …`; always `0` for non-cycles and closed shapes). | The fit |
| **step** | Where along the call's ordered traversal a covered activation sits (`0, 1, 2, …`), combining **phase** and **lap**. | The fit |
| **stretch** | Total steps covered by a call (edges `E = stretch - 1`). Applies to both space and time: complete once the call finishes, growing while an advancing cycle is still unfolding in time. **Not stored on relations or in history.** | The fit (board call only) |

### 3.2 Concrete Observations (`Edge`s / History) vs. Function `Relation` Specs
A critical separation that avoids ever comparing different relation types against each other:

- **Board `Edge`s and history rows are NEVER typed as static, periodic, or scaling.** Each stack level on an edge end records only the concrete raw observation:
  ```text
  (act / neuron, phase, step, Option<proportion>)
  ```
  - On the board, each stack frame points to the `Activation` handle (which owns its `neuron_id` and `stretch`); when snapshotting into history, `neuron_id` is stored directly so history outlives the board.
  - For a **base activation**: trivial single phase (`phase = 0, step = 0, proportion = Some(0.0)`).
  - For a **completed call (space)**: the call owns its `stretch` on the board, so `proportion = Some(step / (stretch - 1))` (or `0.0` if `stretch == 1`) is computed at observation time. `stretch` itself is not stored on the edge or in history.
  - For a **live unfolding call (time)**: `stretch` does not exist yet (causality), so `proportion = None`. We do **not** retroactively backfill `proportion` onto past edges once the call later ends. (Note: while a call is still live, new causal observations—new `inner` hits on extension, new outside `edges` on later frames, and `covered_by`—do append to that call's row per Section 7.1.)
- **Only a function's `Relation`** carries a typed spec per stack level (`Static`, `Periodic`, or `Scaling`).
- **Error is ALWAYS computed between a Function's `Relation` Spec and a Concrete `Edge`/History Observation**—never between two specs (never `Static` vs `Periodic`, or `Periodic` vs `Scaling`).

### 3.3 The Three Relation Types
Multiple distinct relations **must** be allowed between the same pair of neurons at the same offset (e.g., `HorizontalBar` and `VerticalBar` at offset `(0, +1)` form `L` at `0.0`, `T` at `0.5`, `7` at `1.0`, and a comb periodically every `5` laps).

For a non-cycle or closed shape, `lap` is always `0` and `stretch` is fixed by the definition, so static and scaling coincide and periodic does not apply. For an advancing cycle, each stack level of a function's relation holds one of three specs:

1. **Static `(step)`**
   - Anchored to a specific `step` from the start of the call (no `stretch` stored).
   - **Error (space and time):** Strictly exact — `0.0` if `obs.step == want_step`, else `1.0` (fail).
   - *(Note: keeping static exact ensures shifted/stretched occurrences are not fuzzily swallowed, allowing clean transitions to periodic or scaling.)*
2. **Periodic `(phase, laps)`**
   - Anchored to a `phase` repeating every `laps` laps (e.g. `(phase 1, laps 1)` = beat 1 every lap; `(phase 1, laps 3)` = beat 1 every 3rd lap; on a 1-node line, `(phase 1, laps 5)` = every 5 pixels).
   - Free-start: does **not** specify which lap it starts on, only the phase and how many laps between repeats.
   - **Error:** Exact (`0.0` on beat, `1.0` off beat) as baseline; linear error (`0.0` on beat → `1.0` maximally out of phase midway between two beats) noted as an easy isolated variant to test on benchmarks later.
3. **Scaling `(proportion)`**
   - A single real number `proportion ∈ [0, 1]` (no `stretch` stored).
   - **Space only** (requires `obs.proportion = Some(p)`; not applied in live unfolding time due to causality).
   - **Error:** `|obs.proportion - want_proportion|` (`0.0` at exact proportion, `1.0` at opposite ends).

### 3.4 Coexistence, Selection & Transitions
All three types can coexist in the dictionary (when the world has genuinely different patterns over the same neuron pair) and compete purely through UCAR's existing **worth** / **greedy cover** machinery:

- **Efficiency first, specific-to-general on ties:** Grouping evaluates candidate `static`, `periodic`, and `scaling` specs over all concrete history observations and standing instances, picking by highest **worth** (efficiency across all instances). Ties break **`static > periodic > scaling`**.
- **Direct creation:** If initial occurrences already vary in lap or stretch (e.g. a continuous temporal loop `step = 0, 4, 8, 12` or three bars of lengths `10, 14, 20` touched at `0.5`), no single `static(step)` reaches strength 3—so `periodic` or `scaling` can start directly.
- **Upgrading (`static → periodic`, `static → scaling`):** If initial occurrences happen to share the exact same step, the relation starts `static` (by tie-break). If later observations occur at repeating laps or proportional steps so that `periodic` or `scaling` achieves **strictly higher worth** over concrete history observations, the function's relation upgrades in place. (Per R54, nothing changes on a tie.)
- **Coexistence:** If genuinely different patterns occur over the same neuron pair (e.g. a static bracket at `step = 2` and a scaling T-junction at `proportion = 0.5`), each stays in its own function and wins its own instances in the election.

---

## 4. Decision 1b (Part 1) — Board `Edge`s, `Activation`s & Time = Space Coverage

**Status:** Locked!

- **Naming:** **`Edge`** = board instance; **`Relation`** = function definition (whose types are `static`, `periodic`, `scaling`). Zero overloading.
- **Uniqueness on the chess board:** Each adjacent pair of base activations `{base_a, base_b}` spawns **one `Edge`** with a fixed base touch-point `offset = base_b.pos - base_a.pos`. As calls cover its ends, the stacks grow, but it remains the same `Edge`.
- **Lifting in place:** When a call covers an activation at one end of an active `Edge`, the call is **pushed onto that end's stack in place** (updating board end-indexes) rather than creating a separate edge object.
- **No lifecycle enum on the board:** If an `Edge` is on the board, it is active. Once covered, it leaves the board.
- **History rows:** A neuron's history row (`D18`) records the full observed `Edge` stacks for that activation (copying `neuron_id`s out so history outlives the board). While an activation is still live on the board, new causal observations append to its row (`inner` on extension, outside `edges` on later frames, `covered_by` when covered); once finished, no observations are fabricated (only bounded `H`-row schema maintenance on `R38` / Cut-Split / Inline-Merge).
- **Time = Space coverage (1 call covers an activation immediately):**
  - Covering **one** relation of an activation immediately covers that activation in **both** space and time—each activation is covered by at most **one** call.
  - **Consequences:** Lifting in place is strictly 1-to-1 everywhere (zero edge cloning/forking), no synthetic `{b, b}` shared-activation edges exist, and deadlocks (`refused`, `joined`, `jparent`, `jmembers`, `jdirty`, `joined_stash`, `mark_refused`) are structurally impossible and deleted completely.
  - **Advancing cycles in time (`x → y → x`):** Strict `D54` (`matches > misses`) applies everywhere with **no half-lap cycle exception**. For 2-relation `x → y → x`, Frame 1 `x1` and Frame 2 `y1` stay uncovered on the board; on Frame 3 when `x2` fires, both `x1 → y1` and `y1 → x2` match (`2 > 0`), so call `C1` covers `x1, y1, x2` immediately (`phase = x, lap = 1`). On Frame 4 when `y2` fires, `x2` is covered by `C1`, so `y2`'s edge carries stack `[x2, C1(phase = x)]`, and Fitting extends `C1` by one step/lap. (A 1-relation cycle like `W — W` has `1 > 0` right away, so it starts on `W1 — W2` and extends on `W3, W4, …`.)
  - **Closing a cycle in grouping:** Before `F` is a cycle (`F = x → y`, 1 relation), `1 > 0` so `C1(phase = y)` covers `x1, y1` on Frame 2; on Frame 3 when `x2` fires, `C1`'s history sees `x2` touching `y1` inside the stack—so `y1 → x2` can be offered to join and close `F` into a cycle.
  - **Unfolding non-cycles (`a → b → c → d`):** Strict `D54` waits until `> K/2` relations match (e.g., Frame 3 for `a → b → c`, covering `2/2` cleanly without stealing `a → b` from `a → b → d`; or Frame 3 for `a → b → c → d`, landing at `2/3` and extending to `d` on Frame 4 if `d` arrives, or lifting `{c, z}` onto `C1` if `z` arrives instead).
  - **Doc reminder:** Also update [algorithm-xy.md](algorithm-xy.md) to reflect 1-call temporal coverage, strict `D54` (no half-lap cycle exception), and stack-based cycle closing.

### 4.1 Neuron-Owned Definitions & The Frame Loop (No "Levels")
- **Interneurons own their definitions (no `FuncId` on Calls):**
  - Each interneuron stores its own function definition (its `Relation`s and nodes), read by the machine through the `Thalamus` neuron interface.
  - Participating neurons hold lightweight outgoing listener indexes pointing to the interneurons whose definitions name them (for Finding `R53`).
  - A Call activation holds only `neuron: NeuronId` (no `FuncId`). Even under `R43` reuse (if an interneuron holds >1 definition), the Call's `phase` disambiguates which definition fired it.
  - Every function gets its interneuron at creation (or reuses an existing one via `R43`); no unused functions are ever created.
- **No artificial "levels" and NO separate Space vs. Time passes (`level: u32` and `inside: bool` halves removed):**
  - There are no level buckets and no hardcoded Space-before-Time split—only ONE unified active `Board` over ALL active `Edge`s (space, associations, and time together), letting pure compression efficiency (`coverage - price` / standing instances) decide what compresses first!
  - **Tie-breaker:** on a tie, **inside-channel before cross-channel** (`R50`) so a single channel's clean temporal pattern (e.g. a stock's cycle) isn't broken by a tied random cross-channel coincidence.
  - **Frame Loop (Unified Space + Time):**
    1. **Pass 1 — Recognize (cover what we already know, to fixed point):**
       - Repeat while any `unactivated` activations exist: activate them (write history rows, return edge strengths) → Find & Fit known interneurons on active `Edge`s → Elect (greedy cover), removing covered edges/activations and lifting remaining active `Edge`s in place.
       - No definitions change during Pass 1.
    2. **Pass 2 — Learn (work strictly on what remains on the board):**
       - **Update existing interneurons** (`join` / `leave` / `upgrade` static → periodic or scaling), then Fit & Elect any updated interneuron on remaining active `Edge`s. *(Exact mechanics to be finalized next.)*
       - **Create new interneurons — ONE at a time, and USE IT immediately:**
         - While any active `Edge` between already-activated nodes can start a new interneuron (strength ≥ 3, free neuron slot): pick the single best standing relation (efficiency first, inside-channel before cross-channel, tie-break `static > periodic > scaling`) → check `R43` reuse or allocate one interneuron `n` → **immediately Fit & Elect `n`** (guaranteed ≥ 1 call, covers its edges & lifts neighboring active `Edge`s in place—no fake `claimed` set, no unused interneurons).
         - Once no more edges of already-activated nodes can start a function, activate the newly created calls together (so peer calls like `#WhiteRow` and `#BlackRow` already have their edges lifted on both ends before writing history rows) and continue if new standing edges qualify.

### 4.2 Storage Schema & Origin-Free Thread Model
*(Focusing on **Static** relations first; `Scaling`, `Periodic`, and `R52` refactoring layer cleanly onto `RelStackFrame` afterward.)*

- **Origin-free continuous (unbranched) threads & pure loops (no branching trees inside a function):**
  - A function is strictly a **single continuous, unbranched thread** (`is_cycle = false`, stored as `VecDeque`) or a **pure loop** (`is_cycle = true`)—never a branching tree and never a tail hanging off a loop. (Each relation in the thread can still point in *any* direction across all activation dimensions `{-1, 0, +1}^d`; branching shapes like `T`/`E` and lollipop patterns like `6` or `a b (c d e)+` compose hierarchically across levels.)
  - **No fixed "origin" and no separate `nodes` array:** `rels[i]` flows directly into `rels[i + 1]` with the exact invariant **`rels[i].end_b.top.neuron == rels[i + 1].end_a.top.neuron`** (sharing the same Call activation on the board, even if entered at one step/phase and exited at another, e.g. a square's 4 bars). Fitting can anchor on **any** matched relation anywhere along the thread/loop and walk outward in both directions—no origin needed.
  - **Decision 4 (Canonical 2D ordering) solved automatically:** the continuous thread order *is* the canonical activation order, even in space. No `direction` flag needed on nodes because the stack already preserves each child call's own phase/step.
- **Monotonic `PhaseId`s & `RelId`s (immune to renumbering or phase-meaning drift):**
  - Each bead slot in `FuncDef` holds a permanent, never-reused `phase_id: u32` (`phases: VecDeque<PhaseId>`, `next_phase_id: u32`), and each relation holds a permanent local `RelId`.
  - `RelStackFrame` stores **`(neuron, phase_id, lap)`** for Static relations (rather than raw `step`). For open threads and closed spatial shapes, `lap` is always `0`—so adding or dropping beads at either end, or cutting a loop at any failing relation, **never renumbers any `phase_id` or `RelId`** and breaks zero parent relations, connections (`D25`), or `inner_index` entries.
- **Both-ends `Join` & `Leave` (open threads) + any-relation `Leave` (loops):**
  - **Join (open thread):** `rels.push_front(r)` onto `phases.front()` OR `rels.push_back(r)` onto `phases.back()`, identically in space and time (no forward-vs-backward temporal asymmetry). A relation may close a loop **only** by connecting the two ends (`phases.back()` ↔ `phases.front()`), putting every relation on the loop.
  - **Leave (open thread):** `rels.pop_front()` OR `rels.pop_back()` from either end when its worth `<= 0` (or strength `< 2`, or `< 3` if sole relation).
  - **Leave (loop):** **any** failing relation `rels[i]` may leave (lowest-worth first), rotating `rels` & `phases` so the cut sits at the ends (`is_cycle = false`) without renumbering a single `phase_id` or `RelId`.
- **Complete Schema (`Board` + `Neuron`):**
  ```text
  // ── Board (ephemeral, spans S frames) ──
  Activation { id: ActId, neuron: NeuronId, pos: Pos, strong: bool, covers: Vec<ActId> } // stretch = covers.len().max(1)
  Edge { id: EdgeId, offset: Offset, end_a: Vec<EdgeStackFrame>, end_b: Vec<EdgeStackFrame> } // Unique: {base_a, base_b}
  EdgeStackFrame { act: ActId, phase_id: PhaseId, lap: u32, step: u32, proportion: Option<f32> }
  // Board indexes: edge_by_base, edges_by_act (top of stack), edges_by_neuron_level (both ends, every level), unactivated

  // ── Neuron (durable, partitioned across Region / Column) ──
  Neuron {
      defs:          Vec<FuncDef>,                                          // Interneurons only (1 normally, >1 under R43 reuse)
      next_phase_id: u32,                                                   // monotonic per Neuron (disambiguates across R43 defs)
      next_rel_id:   u32,                                                   // monotonic per Neuron (unique across R43 defs)
      listeners:     HashMap<(NeuronId, Offset), Vec<NeuronId>>,            // Outgoing axons (Finding R53 & D36 uniqueness)
      used_by:       Vec<(NeuronId, u32 /* stack_level */)>,                // R38 cascade & stack queries
      history:       VecDeque<HistoryRow>,                                  // D18 bounded ring of H rows
      hist_index:    HashMap<(NeuronId, Offset), Vec<RowSeq>>,              // D47 outside edge counts
      inner_index:   HashMap<RelId, Vec<(RowSeq, f32)>>,                    // Calls only: inside relation hit/miss index
      connections:   HashMap<(PhaseId, NeuronId, PhaseId, Offset), Conn>,   // D25 future connections
  }

  FuncDef {
      rels:     VecDeque<FuncRelation>,  // continuous thread; Join/Leave at either end, or cut loop anywhere
      phases:   VecDeque<PhaseId>,       // monotonic phase_id per bead (unique across Neuron's defs, never reused)
      is_cycle: bool,                    // if true: rels.back().end_b closes back onto phases.front()
  }

  FuncRelation {
      rel_id: RelId,                     // local monotonic ID per unique FuncRelKey in this Neuron
      offset: Offset,                    // base touch-point offset, oriented ALONG the chain (end_a -> end_b)
      end_a:  Vec<RelStackFrame>,        // bottom (base) -> top
      end_b:  Vec<RelStackFrame>,        // bottom (base) -> top
  }

  RelStackFrame { neuron: NeuronId, phase_id: PhaseId, lap: u32 } // Static-only baseline (extends to RelSpec later)

  HistoryRow {
      act:        ActId,
      phase:      PhaseId,               // phase of N that fired (0 for base)
      covered_by: Option<NeuronId>,      // parent interneuron that covered this activation (None if standalone)
      edges:      Vec<EdgeSnapshot>,     // outside active Edges touching this activation (full stacks)
      absorbed:   Vec<EdgeSnapshot>,     // Calls only: active Edges whose both ends were covered by this Call (removed from board)
      inner:      Vec<(RelId, f32)>,     // Calls only: inside relations of N -> observed score (1.0 hit / 0.0 fail / 1-err)
  }
  ```

---

## 5. Decisions 2 & 3 — Direction-Only Offsets, Symmetric Stack Error & Cartoonization

**Status:** Locked!

- **Direction-only offsets (`{-1, 0, +1}` per shared dimension):**
  - Because every `Edge` is born at the base level (radius `1`), every `Edge` and `Relation` `offset` has components strictly in `{-1, 0, +1}`—never arbitrary multi-step distances.
  - **`reach` is NOT needed for recognition** (base activations see `{-1, 0, +1}`; higher calls see only edges lifted onto them). `reach` / `span_s` remain only for future `Connections` (`D25`) and board retention span (`D9`).
- **Hard precondition for candidate matching:**
  - **`offset`** must match (`{-1, 0, +1}^d`).
  - **Top `(neuron, phase_id)`** must match on both ends (prevents `W–W` firing on top of `Digit2`/`Digit4`, prevents `Square@p0` confusing with `Square@p2`, and keeps Finding `R53` O(1)).
  - **Top call `spec_error < 1.0`** on both ends (for Static: top `(neuron, phase_id, lap)` must match, preventing `┌` `H@(p0, lap 0)` from swallowing `┐` `H@(p0, lap 3)`; for Scaling later: opposite ends `0.0` vs `1.0` fail while `0.55` vs `0.85` still partial-fits and cartoonizes).
  - **Self-Stripping Rule (for `F`'s own Call `C1` only):**
    - *Pass 1 (Finding + Extending `C1`):* Any active `Edge` whose top frame on one end is a live Call `C1` of `F` automatically notifies **`F` itself** as a self-extension candidate (no `listeners` lookup needed). When `F` tests that edge against its next expected relation from `C1`'s tip `phase_id`, **`F` strips its own top frame `C1` off that end** (exposing the covered activation underneath, e.g., `[y1, C1(F1)]` → `[y1]`) before running the exact same hard gate and symmetric union stack error.
    - *Pass 2 (`Join` & cycle closing on `F`):* Same rule—when `F` inspects its own Call `C1`'s outside `HistoryRow.edges` (touching `rels.last()`), `F` strips its own top frame `C1` off `C1`'s end (and off *both* ends for `HistoryRow.absorbed`) to expose the underlying edge as the candidate `FuncRelation`.
    - **No other function may ever strip `C1`**, so `W–W` still cannot fire under `Digit2` or `Square`.
- **Symmetric union stack error (linear interpolation over `[0, 1]`):**
  - Replaces the flawed `0.5`-per-end split.
  - Everything below the top hard gate has **no hard gate**—align `rel_stack` and `obs_stack` on each end in order by matching `neuron` (scoring the top call's `spec` plus every level below top, including base level `0`):
    - **Matched level** (`neuron` in both stacks) → `1` unit, error = `spec_error(rel.spec, obs) ∈ [0.0, 1.0]` (`0` for `Base`; `0`/`1` for `Static`; `|obs - want|` for `Scaling` later).
    - **Missing level** (in `Relation`, absent from `Edge`) → `1` unit, error = `1.0`.
    - **Extra level** (in `Edge`, absent from `Relation`) → `1` unit, error = `1.0`.
  - Overall error across both ends combined:
    $$\text{error} = \frac{\sum \text{unit\_errors}}{\text{matched} + \text{missing} + \text{extra}}$$
    *(Everything fits → `0.0`; nothing fits → `1.0`; symmetric for missing vs. extra stack levels.)*
  - **Per-edge `D54` match threshold (`error < 0.5`):** Derived directly from `D54` (`1 - error > error`, strictly more hit than miss—zero free parameters). An edge with `error >= 0.5` is refused as a miss and stays uncovered on the board rather than being swallowed by a multi-relation fit.
- **Coverage exclusivity & Cartoonization:**
  - Edges covered via error fit leave the active board and cannot be claimed by another function.
  - **Structural cartoonization** (distilling a shape like digit `4` down to its core lines) already occurs naturally via `Join` (adding consistent core lines) and `Leave` (pruning inconsistent noisy strokes) over `H` partial-fit calls.
  - **Future note — Geometric cartoonization (when `Scaling` is designed):** recording the concrete matched observation in `inner` lets a `Scaling` relation drift its target proportion to the **median** of its `H` matched calls whenever that strictly raises `worth` (L1-optimal, zero free parameters)—automatically distilling a lopsided first example into the prototypical core shape.

---

## 6. Decision 4b — Internal Edge Absorption & Cycle Closing (Associations / Cliques)

**Status:** Locked!

- **Universal Internal Edge Absorption (no self-edges on the board):**
  - Whenever a Call `C` covers its activations, **any active `Edge` whose both ends are now covered by `C` is immediately absorbed**: it is removed from the active board (never lifted onto `C` as a self-edge) **and recorded in `C`'s `HistoryRow.absorbed`** (with both ends' stacks and the `phase_id`s of `C` that covered them).
  - **Why record absorbed edges instead of dropping them silently:**
    - Redundant clique chords (like `{A, C}` inside an association `A —(0)— B —(0)— C`) are cleanly removed from the active board with zero special cases during covering/lifting.
    - Genuine closing edges on open shapes (like the 4th corner `e3` of a Hollow Square once `F` already covers 3 corners `e0, e1, e2` across `H1, V1, H2, V2`) are absorbed off the board *and* preserved in `C`'s history—so Pass 2 still observes that `e3` consistently came true with `F` and can join `e3` to close the cycle (`is_cycle = true`).
- **Pass-2 Cycle-Closing Guards (for absorbed internal edges only):**
  - An absorbed internal edge connecting `phases.back()` back to `phases.front()` of the **same** Call `C` may join `F` to close a cycle (`rels.push_back(e)`, `is_cycle = true`) **only** if both guards hold:
    1. **`offset != 0` (must move in space or time):** Association edges (`offset == 0`) between simultaneous activations at the same spacetime point (e.g. stock channels `A, B, C` at frame `t`) can **never** close a cycle. `{A, C}` stays absorbed and ignored as a cycle candidate, allowing `D, E, …` to keep joining cleanly into one flat chain `A — B — C — D — …`.
    2. **`phases.back()` and `phases.front()` are not already joined by a relation in `F` (i.e., `K >= 3`):** Prevents a second parallel edge between two already-connected nodes (e.g., multiple touching pixels between two adjacent bars `H1` and `H2`) from sealing a fake 2-node loop.
  - **Outside edges are unaffected by Guard 2:** Advancing cycles in space or time (`K = 1` such as `W — W`, or `K = 2` such as `x → y → x`) close from **outside** edges connecting an end of `C` to a *distinct* activation outside `C` whose neuron matches the other end, so they still close freely.
- **Stocks / multi-channel priority (already resolved by Section 4.1):**
  - Because Space and Time run in one unified pass with **inside-channel before cross-channel** (`R50`) as tie-breaker, a single stock's temporal pattern (`offset = -1`) naturally beats a tied cross-channel coincidence (`offset = 0`), while stronger cross-channel associations (`offset = 0`) still win whenever they achieve higher compression efficiency.

---

## 7. Decision 5 — Static Function Lifecycle (`Join`, `Leave`, Symmetric `D13` Cut-Split & Inline-Merge, `Decommission`)

**Status:** Locked! (Entire Static baseline architecture is now complete.)

- **No `exact_rels` map:**
  - `listeners: HashMap<(NeuronId, Offset), Vec<NeuronId>>` is the single reverse index for both Pass 1 Finding (`R53`) and `D36` uniqueness checks (just inspect the few interneurons in `listeners` rather than maintaining a duplicate `exact_rels` map).
- **`Join` — No retroactive `cover_by_join`:**
  - When a relation `r` joins `F` in Pass 2 (at either `phases.front()` or `phases.back()`), update `F.def` and `listeners`, and **never** retroactively mutate already-activated Pass 1 Calls or their `HistoryRow`s.
  - Because `listeners` now exposes `r` on `F`, `Create` won't spawn a duplicate function for `r` on the same frame; from the next frame on, Pass 1 naturally fits and covers `r` as part of `F`.
- **Drop `R54` leaf-stealing (replace with symmetric `D13` Cut-Split ↔ Inline-Merge):**
  - `Join` absorbs only **uncovered** outside edges (or absorbed cycle-closing edges per Section 6), never ripping a covered node out of another function `F2`.
  - Adjacent functions `F1` and `F2` compose hierarchically (`F3 = F1 — F2`), and collapse back into one flat thread via **Inline-Merge** whenever `F1` has no standalone value outside `F3` (exact `D13` dual of Cut-Split below).
- **Unified Thread `Leave` & `Decommission` (`R38`) — zero Space-vs-Time special cases:**
  - **Who gets checked in Step 2a:** Every interneuron that fired in Pass 1 (for `with`/`without` `Leave` & `Join`), **plus** every interneuron in `used_by` of any neuron that activated on this frame (so non-firing zombie functions are caught as soon as their constituent neurons' histories change!).
  - **Open thread (`is_cycle == false`):** either end (`rels.front()` or `rels.back()`) leaves when its worth `<= 0` (or raw strength `< 2`, or `< 3` if sole relation).
  - **Loop (`is_cycle == true`):** **any** failing relation `rels[i]` leaves (lowest-worth first), rotating `rels`/`phases` so the cut sits at the ends (`is_cycle = false`) while keeping every `phase_id` and `RelId` intact.
  - **Universal `inside + beside` `with` / `without` rule across threads, closed spatial shapes, AND advancing temporal cycles:**
    - Over `F`'s last `H` calls: each call counts relation `r` whether `r` hit **inside** (`C.inner`, calls after join — multi-lap calls accumulate hits per lap; ending cleanly after ≥1 lap is *not* a miss) **or stood beside** (`C.edges` / `C.absorbed`, calls before join, matching `algorithm.md` L1771 so a newly joined relation seamlessly keeps its pre-join `with` count instead of resetting to `1`!).
    - If a Call `C` finishes with **0 hits** of `r` (neither inside nor beside), that Call adds `1` to **`without`**.
  - **Raw strength check respects `covered_by`:** An edge on neuron `N`'s `HistoryRow` counts toward raw strength for function `F` only when `N`'s row was not already covered by a different parent (`covered_by == None` or `covered_by == Some(F)`).
  - **Multi-relation function (`K >= 2`):** an eligible end/loop relation leaves when `with - without - 1 <= 0` over `F`'s `H` calls, or when its raw strength drops below `2`.
  - **Sole-relation function (`K == 1`, thread or 1-node cycle like `W — W`):** a Call only starts when that relation hits (`without == 0`), so it leaves when raw strength drops below `3` (cannot pay for 1 relation + 1 interneuron entry).
  - **Empty `FuncDef` → Decommission (`R38`):** once `rels` is empty, the interneuron is decommissioned (after Connect/Infer for the frame) and cleanly scrubbed from all `used_by` parents:
    - *Top-level references:* remove relations naming the dead neuron (via end-pop, loop-open, or Cut-Split if interior; cascading decommission if a parent's `rels` becomes empty).
    - *Lower-stack references* (e.g., `[W, HBar, Digit2]` if `Digit2` survives): strip the dead `NeuronId` frame from the stack (`[W, Digit2]`) in both `FuncDef` and `H` history rows so no ghost dead ID ever lingers.
- **Symmetric `D13` Cut-Split ↔ Inline-Merge (zero magic constants, exact mirror-image twins):**
  - **Cut-Split (open thread interior relation `r_mid`):** Fires when **either**:
    1. `r_mid` is dead (`raw strength < 2` in its constituent neurons' histories), **OR**
    2. Splitting strictly beats the extra dictionary entries in `D13`: total failure cost without `r_mid` in `H` (**bare uncovered edges + misses paid by `F`**) strictly exceeds `2` (the 2 extra entries of hierarchy `F1, F2, F3`).
    - **Action (exact mirror of Inline-Merge, reusing the same carry-over + stack-rewrite helper):** Cut `F` at `r_mid` into `left` and `right`. The **longer** half (tie-break: higher total raw strength, then front half) stays on `F` (keeping its exact `phase_id`s, `RelId`s, and real history). For the split-off half: if alive (`strength >= 3`), allocate `F2` directly, carry over the split-off half's real `inner` records from `F`'s calls, and rewrite `[…, F@p_i, …] → […, F2@p_i, …]` in higher `used_by` definitions and `H` history rows (if a parent thread bridges *across* both halves `F` and `F2` with no link between them, cut that parent at the seam too so the continuous-thread invariant is never violated); if dead (`strength < 3`), simply release it.
  - **Inline-Merge (exact `D13` dual — collapsing a redundant child thread `F1` into parent `F3`):** Fires when:
    1. `F1` is an open thread (`!F1.is_cycle`),
    2. **100% of `F1`'s `H` calls** have `covered_by == Some(F3)` (`0` standalone calls → keeping `F1` saves `0 < 1` entry),
    3. `F3` is `F1`'s **only top-level parent** in `used_by` (higher parents like `Digit` that only see `F1` *underneath `F3`* do not block Inline-Merge), and
    4. `F3` only touches `F1`'s ends (`front()`/`back()`), so splicing preserves the unbranched thread invariant.
    - **Action:** Splice `F1.rels` into `F3.rels`, carry over `F1`'s real `inner` hit/miss records onto `F3`'s matching `H` calls (1-to-1 real data), rewrite `[…, F1@p_i, F3@p_F1, …] → […, F3@p_new_i, …]` in higher `used_by` definitions and `H` history rows (same bounded `H`-row maintenance as `R38` `forget neuron`), and decommission `F1` via `R38`.
  - **Symmetry check:** Both operations share one carry-over + stack-rewrite pass in opposite directions without breaking higher parents (`Digit`). For any failure rate `b` of `r_mid` in `H` on `A — B — C — D`: `b = 0` converges to **Flat `F`** from both sides; `b >= 2` converges to **Hierarchy `F1, F2, F3`** from both sides; `b = 1` is an exact `D13` tie (`2 == 2`) with zero oscillation.

### 7.1 Static Edge Cases (Locked)
1. **Strict `D54` (`matches > misses`) everywhere in Space & Time:** No half-lap cycle exception. A new Call starts only once `Σ(1 - error) > Σ(missed)`; once started, it extends step-by-step in time via the edge stack.
2. **Per-activation `HistoryRow` live updates & `R38` maintenance:** Strictly 1 `HistoryRow` per activation/Call. While a Call is still live/unfolding, new observations update its existing row in place (`inner` + `inner_index` when extended; `edges` + `hist_index` when new outside edges arrive on later frames; `covered_by` when covered by a parent Call; no-op if already evicted from `H`). Once finished, no new observations are fabricated; only bounded `H`-row schema maintenance (`R38` `forget neuron` / Inline-Merge stack rewrite) updates decommissioned neuron references.
3. **Canonical `Edge` orientation & bidirectional lookup:** Each base pair `{base_a, base_b}` spawns one `Edge` ordered deterministically (`t_a < t_b`, then `pos_a < pos_b`, then `neuron_a < neuron_b` for `offset == 0`) to prevent duplicate mirror functions in `Create`; Finding/Fitting/Join check `listeners` from both ends (`+offset` and `-offset`) so threads can walk in any direction.
4. **Origin-Free Both-Ends Thread Growth (Space = Time):** Open threads grow on **either end** (`push_front` / `push_back`) identically in space and time (past & future, left & right), and drop from either end (`pop_front` / `pop_back`); loops drop any failing relation cleanly. Fitting anchors on any matched link and walks outward in both directions; `R28` expansion likewise walks in either direction from any `phase_id`.
5. **Election scoring & tie-breaking:** Greedy Election ranks eligible fits (`matches > misses`) by: (1) highest net savings `matches - misses`, (2) fewest misses/errors, (3) deterministic (`NeuronId`, `ActId`). *(Same-channel tie-breaker `R50` kept out of core rules; flagged as an A/B benchmark toggle on `stock-demos`.)* Winning fits cover `fit.covers` immediately, absorb internal edges, lift outside edges in place, and invalidate overlapping fits.
6. **Pass 2 wave order (`Update` → `Create` waves, never re-entering Pass 1):**
   - **Step 2a (`Update`):** On Pass 1's activated interneurons + `used_by` of this frame's activated neurons: run Thread `Leave` (inside+beside worth, ends of open thread or any relation of a loop), `Cut-Split` (dead or `D13`-wasteful interior relation), `Inline-Merge` (`0` standalone calls under sole top-level parent), and `Join` (uncovered outside edges touching `phases.front()` / `phases.back()`, plus absorbed internal cycle-closing edges passing both Section 6 guards; cycle-closing wins ties). No retroactive `cover_by_join`.
   - **Step 2b (`Create` waves):** Repeatedly pick the single best uncovered standing `Edge` between already-activated nodes (strength `>= 3`, not already held by any listener's `FuncDef.rels`; `is_cycle = true` immediately if `end_a == end_b` and `offset != 0`, e.g. `W — W`) → allocate 1 new interneuron → immediately Fit & Elect it on the remaining board. When no more edges between already-activated nodes qualify, activate that wave's newly created Calls together in batch (so peer calls see each other's lifted edges symmetrically when writing `HistoryRow`s), then repeat `Create` only if edges between those newly activated Calls now reach strength `>= 3` (strictly new functions, e.g., 4 `#WhiteRow`s → `#WhiteBlock`). Stop when a wave creates nothing.

---

## 8. Deferred (Post-Static Proof-of-Concept)

Held until the Static core is updated in `algorithm.md`, rebuilt cleanly in `brain/brain-core`, and proven on tests/examples:

1. **Non-Static Relations (`Scaling`, `Periodic`) & Variable Refactoring (`R52` / `D38`):**
   - **Key insight to explore:** `Periodic` relations may reduce cleanly to static relations on cycles + a **lap variable** (`any lap` on `phase_id`), avoiding separate periodic machinery altogether.
   - `Scaling` (spatial proportion + geometric cartoonization via median) may likewise unify with neuron/lap/phase variables under one **variable refactoring** mechanism rather than ad-hoc relation types.
   - Until then, `RelStackFrame` stays strictly `Static { neuron, phase_id, lap }` (and `EdgeStackFrame` keeps `proportion: Option<f32>` ready for future use without adding relation-type branching).
2. **Expansion (`R28`) with Touch-Point Offsets:**
   - Revisit spatial/temporal expansion once recognition and the core policies need multi-level expansion.

---

## 9. Execution Plan

1. Walk through remaining Static edge cases (Fitting, Election, Activation/History, `x-y` unfolding).
2. Review and resolve the 6–7 design issues raised externally.
3. Update [algorithm.md](algorithm.md) (resolving all Section 1.2 contradictions) and [algorithm-xy.md](algorithm-xy.md).
4. Rewrite/fix `brain/brain-core` on the clean Static architecture, build, and test.
