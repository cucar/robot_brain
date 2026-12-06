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

## 9. Implementation Status (What Is Done vs. What Remains)

### 9.1 Completed (Implemented in Working Directory, Uncommitted)

All Static core architecture decisions from Sections 2–7 have been written into the specification and implemented in `brain/brain-core` (and rebuilt into `brain/brain-napi/brain-napi.node`):

- **Spec updated:** [docs/algorithm.md](algorithm.md) and [docs/algorithm-xy.md](algorithm-xy.md) were updated to the Unified Space=Time Static Wavefront design (1-call coverage `D24`, first-class lifted `Edge`s `D55`, Origin-Free Thread Model `D15`, monotonic `PhaseId`/`RelId`, Self-Stripping `D34`, strict `D54` `matches > misses`, unified Pass 1 / Pass 2 `R26`, no `cover_by_join` `R50`, and symmetric `D13` Cut-Split / Inline-Merge `R54`).
- **Rust core rewritten:** `brain/brain-core/src/` (`board.rs`, `brain.rs`, `connect.rs`, `death.rs`, `dictionary.rs`, `election.rs`, `expansion.rs`, `neuron.rs`, `recognize.rs`, `selection.rs`, `thalamus.rs`, `types.rs`, `backup.rs`, plus `cover.rs` deleted) and `brain/brain-napi/src/lib.rs` were refactored onto the clean Static core.
- **Unapproved temporal patches reverted:** All 8 unilateral temporal edits logged in [gemini-fuckup.md](../gemini-fuckup.md) have been reverted, and `brain-napi.node` was rebuilt from the clean Static baseline.
- **Verified baseline test results (current working directory):**
  - `cargo test -p brain-core`: `7/7` passing.
  - `six-bar-lap` 30 laps (`node apps/stocks/jobs/synthetic-cycle-test.js 30 256`): `158/177` (89.3%), last 10 laps `58/60` (96.7%; bar 6 = `8/10`), 4 functions (`#4`, `#5`, `#6`, `#7`), dictionary last changed at frame 56.
  - `six-bar-lap` 150 laps (`node apps/stocks/jobs/synthetic-cycle-test.js 150 256`): `840/897` (93.6%), last 10 laps `59/60` (98.3%; bar 6 = `118` right / `32` wrong, `9/10` last 10 laps), 4 functions (`#5`, `#6`, `#7`, `#8`), dictionary last changed at frame 810. (Note: at frame 782 `Inline-Merge` folds `#4` into `#6`; at frame 783 `#6` loses `0 → 1` and becomes thread `1 → 0`; 15 wrong actions follow in frames 787–816; `#8` forms at frame 804; last 10 laps recover to `59/60`.)
  - Single-channel `KGC` 30 laps (`node apps/stocks/jobs/multi-channel-test.js --mode one --laps 30`): `307/358`, 13 functions (last changed at frame 315), `91.67%` (`11/12`, pattern `RRRRRRRRRRWR`) on every lap from cycle 15 to 30. *(Note: `gemini-fuckup.md` erroneously reported `KGC` alone as stuck at 1 function and 75%; the actual baseline produces 13 functions and 11/12 per lap from cycle 15 onward.)*
  - Multi-channel `KGC+GLD` 10 laps (`node apps/stocks/jobs/multi-channel-test.js --mode two --laps 10`): `KGC 94/118`, `GLD 93/118` (vs. old Space-before-Time benchmark in [docs/benchmarks/output/kgc-gld.out](benchmarks/output/kgc-gld.out): `KGC 107/118`, `GLD 106/118`, 100% from cycle 5), 14 functions (last changed at frame 118), `0` same-frame combination calls on every frame (`000000000000`), apex at frame 120 holds `f21 {113}`, `f22 {114..118}`, `f11 {119, 120}`.

### 9.2 What Remains (Tracked Across 3 Documents)

`algorithm-updates.md` is **not** complete yet. While the initial Static core rewrite is done, testing on temporal stock benchmarks exposed **7 open design questions** (Section 10 below) alongside **plain implementation bugs** and **performance fixes**:

- **Design questions & spec decisions:** Section 10 of this document ([docs/algorithm-updates.md](algorithm-updates.md)) — every open question must be decided and written into [docs/algorithm.md](algorithm.md) before changing rules in code.
- **Coding bugs & invariant fixes:** [docs/bugs.md](bugs.md) — concrete defects where `brain/brain-core` diverges from the current spec or corrupts internal invariants.
- **Performance optimizations:** [docs/performance.md](performance.md) — hot-loop allocations, per-frame `O(N)` scans, and redundant rebuilds.
- **Deferred post-Static features:** Section 8 of this document (`Scaling`, `Periodic`, `R52` Variable Refactoring, and multi-level `R28` touch-point spatial expansion).

---

## 10. Open Design Questions to Resolve (Full Details)

No code should be changed for any of the items below until each design rule is explicitly decided and written into [docs/algorithm.md](algorithm.md).

---

### Question 1 — `reach_t`: Keep on Future/Board (`D4`, `D9`, `D25`, `R33`, `R45`), or Drop / Rethink?

- **What was already removed:** Recognition reach (`D4`, `D6`, `D55`). Base activations only spawn radius-1 edges (`offset ∈ {-1, 0, +1}^d`), and Calls above the base never scan the board out to a radius — they only see active edges lifted in place onto them from their covered children.
- **Why `reach_t` is still in `algorithm.md` and the code** (per Section 5, line 209, and `algorithm.md` D4 lines 367–371):
  1. **Future connections (`D25`, `R31` — `connect.rs:165`):** Every open activation connects to the apex for `age = 1..=reach_t` frames forward (at offsets `+1, +2, …, +reach_t`). This is how:
     - a Call that fires once per multi-frame cycle (like `#7` firing at Bar 2 in `six-bar-lap`) can directly connect to and predict Bars 3, 4, 5, 6, 1, 2 at offsets `+1..+6`, and
     - an activation can launch a multi-frame future program (`R36`, `algorithm.md:1759-1762`) whose completion stands `b` frames ahead.
  2. **Standing inferences (`R45`, `R46` — `selection.rs:64`):** An activation's inferences remain open and eligible to vote while `(a.pos[0] as FrameNumber) + a.reach_t >= ahead`.
  3. **Unscoped reward span (`R33` — `connect.rs:116`):** When a reward omits `frames`, the default span is `max_reach_t`.
  4. **Board retention / pruning (`D9` — `brain.rs:293-302`):** Old frames are pruned once older than `keep_from = fno - max_reach_t.max(span_s) - 1`.
- **Why this question is central:** `reach_t` is directly entangled with multiple temporal problems:
  - In **Question 2** (`six-bar-lap` Bar 6, `KGC` Bar 12, `KGC+GLD` Frame 116), a long-`reach_t` Call standing several frames in the past (`age = 3..9`, voting at offset `+4..+10`) collides with a fresh uncovered base event (`age = 0`, voting at offset `+1`).
  - In **Question 5** (`D9` board pruning vs. multi-lap streaks), capping an advancing cycle's `reach_t` to 1 lap causes `D9` to prune a finished multi-lap streak before the next multi-lap streak completes.
  - In **`bugs.md` Bug #4** (`B3`), `cover_new_call` miscomputes `reach_t` from children's tip frames `c.pos[0]` instead of `c.lo[0]..=c.hi[0]`.
- **Decision needed:**
  - **Option A:** Keep `reach_t` on Future Connections (`D25`), Standing Inferences (`R45`), Unscoped Rewards (`R33`), and Board Span (`D9`) as currently specified in `algorithm.md` (and fix `B3` so `reach_t` uses `lo[0]..=hi[0]`).
  - **Option B:** Drop or redefine `reach_t` on connections and/or board retention (e.g., if activations only connected at `+1`, or if board retention used a different mechanism). Note that dropping multi-frame connection reach would break `R36` multi-frame program launching and prevent any non-stepping Call from predicting past `+1` unless every pattern flattens into a 1-frame-per-step advancing cycle.

---

### Question 2 — Multiple Un-Nested Voters on the Apex, `R47` Share-Weighting Self-Muting, Coarse-Magnitude Override, & `R37` Deadlock (`A1` + `B6`)

This single voting mechanism causes persistent misses across **all three** temporal stock tests on the current build, and the build is doing **exactly what `algorithm.md` currently specifies** (`R46` line 1963: *"the open activations … less every inhibited activation"*; `R47` line 1979: *"the mean of the estimates its voters named it with, each weighted by that voter's share"*, computed in `selection.rs:152-159`):

#### Observed Evidence on the Current Build

1. **`six-bar-lap` (`[+1, -2, -3, +2, +3, -1]` → `1, 0, 0, 1, 1, 0`), Frame 767 (Bar 5 = `+3%`), choosing for Frame 768 (Bar 6 = `-1%`, `disown`):**
   - Two un-nested voters stand open on the apex:
     - **Specific Call `#7`** (covers the whole lap, tip at Frame 764, `age = 3`, predicting offset `+4` = Bar 6):
       - `disown`: `97` exposures, estimate `+1.00`, share `97 / 119 = 0.815`
       - `own`: `22` exposures, estimate `-1.00`, share `22 / 119 = 0.185`
     - **Uncovered base event `#1` (up)** (Bar 5, `age = 0`, uncovered because `#4: 1 → 0` cannot fire until Bar 6 arrives, predicting offset `+1`):
       - `disown`: `230` exposures, estimate `+1.51`, share `230 / 381 = 0.604`
       - `own`: `151` exposures, estimate `+2.25`, share `151 / 381 = 0.396`
   - **`R47` share-weighted mean:**
     - `own`: `(0.185 × (-1.00) + 0.396 × 2.25) / (0.185 + 0.396) ≈ +1.219` (share `0.583`)
     - `disown`: `(0.815 × 1.00 + 0.604 × 1.51) / (0.815 + 0.604) ≈ +1.217`
   - **Result:** The machine chooses `own` (`+1.219 > +1.217`) and loses `-1%`. Between frames 102 and 768, `own` ran wrongly at Bar 6 **22 times** (`32` total misses over 150 laps).
   - *(Note: `gemini-fuckup.md` misstated the bar/polarity in prose as predicting `down` for Bar 1 `+1%` with `1` losing exposure; the actual run fails on Bar 5 predicting Bar 6 `-1%`, where `#7`'s losing exposure count keeps climbing `1 → 2 → … → 22` as periodic misses repeat.)*

2. **Single-channel `KGC` (`--mode one --laps 30`), Frame 359 (Bar 11), choosing for Bar 12 (`+1.02%`, `own`):**
   - Two un-nested voters:
     - **Specific Call `#15`:** `out` (`4` exposures, `-1.02`), `own` (`1` exposure, `0.00` — wired by `R37` exploration!).
     - **Uncovered up event of Bar 11:** `out` (`110` exposures, `+1.28`), `own` (`3` exposures, `-2.45`).
   - **Result:** Machine chooses `out` at estimate `+0.244` and pays `-1.02%`. Every lap from cycle 15 to 30 scores `11/12` (`RRRRRRRRRRWR`), missing this same action repeatedly.
   - **Critical check:** Even **unweighted** averaging (Gemini's reverted Change 1) STILL picks the wrong action here (`out = (-1.02 + 1.28)/2 = +0.13` vs. `own = (0.00 - 2.45)/2 = -1.225`), proving that simply dropping `share` weights does **not** solve the underlying problem!

3. **Multi-channel `KGC+GLD` (`--mode two --laps 10`), Frame 116 (and GLD Bars 6 & 9):**
   - At Frame 116: GLD's uncovered up event votes `own` at `+1.99` with share `0.773`; the two other voters vote `own` at `-0.71` and `-0.74`. `own` wins at `+0.539` and pays `-0.69`.
   - Same structural failure occurs whenever a specific voter knows a small-magnitude reward (e.g., `+0.05%` vs. `-0.05%`) or wires an `R37` untried trial at `0.00%` while an uncovered coarse voter has a large-magnitude opposing marginal (e.g., `+0.40%` / `-1.34%`): averaging permanently deadlocks `R37` and lets the coarse marginal swamp the specific voter.

#### The Two Distinct Mathematical Flaws in `R47` / `R37`
1. **Self-muting of avoided actions in `R47`:** Weighting a voter's estimate of candidate `b` by `share_b = s_b / total_s` conflates *how often the voter chose `b`* with *how much to trust the voter's estimate of `b`*. Because a smart voter **avoids** a losing action `b`, `s_b` stays small while `total_s` grows, driving `share_b → 0` and silencing its negative warning until a coarse voter with high share on `b` hijacks `b`.
2. **Coarse-magnitude override & `R37` exploration deadlock:** Whenever an older multi-frame Call and a newer uncovered base/inner activation both vote on `f + 1` (not nested in a `covered_by` chain, so `R48` does not silence the base/inner activation), **any** linear average (share-weighted OR unweighted) allows:
   - a coarse voter's large-magnitude marginal (`+2.25%` or `-2.45%`) to override a specific voter's exact smaller-magnitude reward (`±1.00%` or `±0.05%`), and
   - a coarse voter's negative marginal (`-2.45%`) to pull a specific voter's `R37` untried trial (`0.00%`) below the negative consensus on the losing action, permanently blocking exploration.

#### Decision Needed
This is a **spec-level design choice** in `R46` / `R47` / `R48` / `R37` (do not silently hack `selection.rs`!). Possible directions to evaluate:
- **Direction A (Compression/Coverage side):** Should `six-bar-lap` / periodic patterns flatten into a single stepping cycle (so the Call covers the base activation on every frame and only 1 voter stands on the apex)? *(Helps `six-bar-lap`, but does NOT eliminate un-nested multi-voter collisions in general multi-channel or partial-fit worlds like `KGC` and `KGC+GLD`.)*
- **Direction B (Fix `R47` voting rule):** How should `R47` combine estimates across voters without self-muting avoided actions, without letting a coarse marginal swamp a sharp specific estimate, and without introducing arbitrary rank/threshold constants (`R4`)?
- **Direction C (Protect `R37` exploration):** When a voter has wired an untried action (`0.00%` at `strength = 1` via `R37`) because its known action turned negative, how should `R47` prevent another voter's negative marginal from permanently preventing that trial from ever running once?

---

### Question 3 — `Inline-Merge` (`R54`) Semantics: Bare `child@p_i` History Rows, Live Board Calls, & Connection Migration (`A3a/A3b`)

#### What Actually Happens at Frame 782 of 150-Lap `six-bar-lap` (Baseline Build)
- At Frame 782 (determined by `H = 256`; with `H = 128` it happens at Frame 398), `Inline-Merge` (`R54`, `recognize.rs:792-1034`) satisfies all 4 spec conditions (`algorithm.md:1341-1348`): `#4` (`1 → 0`, open thread) has 100% of its `H` calls covered by sole top-level parent `#6` (`#4 → #4`).
- `Inline-Merge` splices `#4` into `#6`, turning `#6` into the 2-relation advancing cycle `1 → 0 ; 0 → 1`, and queues `#4` for decommissioning (`R38`).
- At Frame 783, `#6` immediately loses `0 → 1` and collapses into thread `1 → 0`. 15 wrong actions follow in frames 787–816; `#8` forms at frame 804; last 10 laps recover to `59/60`. *(The permanent `0/10` on Bars 5 and 6 reported in `gemini-fuckup.md` only occurred when combined with its unapproved Changes 1 & 2, NOT on the reverted baseline.)*

#### Three Spec Gaps Exposed by `Inline-Merge`
1. **Bare `[..., child@p_i]` history rows:** `algorithm.md:1350` specifies rewriting `[…, F1@p_i, F3@p_F1, …] → […, F3@p_new_i, …]`. `rewrite_snap_stack_inline` (`neuron.rs:737-761`) implements exactly that pair-collapse. It says **nothing** about base-neuron history rows that hold bare `[base, child@p_i]` without `parent` on top (captured before `parent` lifted onto `child`, or on an edge whose other end hadn't lifted yet).
   - If left untouched, `reap()` later calls `forget_neuron(child)` and strips/deletes those edges.
   - If rewritten to `[base, parent@mapped_p_i]` (as Gemini's reverted Change 3 did), that conflicts with `algorithm.md:1080` (*"never fabricate observations that did not occur"*), since `parent` had not stood on that row at the time.
   - **Spec needs one explicit sentence:** Should bare `[..., child@p_i]` rows be (a) stripped/left for `R38` `forget_neuron`, (b) rewritten to `[..., parent@mapped_p_i]` (justified because 100% of `child`'s `H` calls *were* covered by `parent`), or (c) avoided because `append_live_edge` should have already lifted them?
2. **Live Calls on the Board during `Inline-Merge`:** `algorithm.md` currently says nothing about live `Activation`s and active `Edge` stacks sitting on the `Board` when `Inline-Merge` mutates `parent.defs` in place.
   - **Options:** (a) Explicitly rewrite live board `Activation`s and active `Edge` stacks in `Board::rewrite_inline_merge` (syncing `covers`, `phase_id`, `covered_slot`, and `Edge` stacks), OR (b) defer `Inline-Merge` until `child` has no live activations on the board (mirroring `R38` `reap()`, though `parent` calls may still be live), OR (c) let live board calls mismatch/age off naturally for one cycle.
3. **Migrating `connections` (`D25`) across `Inline-Merge`:** `Inline-Merge` replaces `parent_child_phase` on `parent` with newly allocated `PhaseId`s (`mapped_p_i`), but `algorithm.md` does not specify what happens to `parent.connections` keyed by `holder_phase = parent_child_phase` or higher neurons' connections targeting `(parent, parent_child_phase)`. Without a migration rule, all reward history learned on `parent` under `parent_child_phase` is silently orphaned!

---

### Question 4 — Covering an Unfolding Advancing Temporal Cycle Mid-Streak (`A3c` — `D24` / `D54` / `R24`)

- **The Space vs. Time causality asymmetry:**
  - In **Space**, a 5-pixel `HBar` arrives completely in one frame, so `fit_advancing_cycle` walks all 5 pixels in Pass 1 *before* `Square` tries to cover `HBar`.
  - In **Time**, an advancing cycle unfolds one frame at a time. When `#6` becomes the 2-relation advancing cycle `1 → 0 ; 0 → 1`, strict `D54` (`matches > misses`) fires `#6` on **Bar 1** (`1, 0, 1`: `2 > 0`) — one frame *before* the 4-bar streak finishes on **Bar 2** (`0`).
  - Because `#5` (`0 → 1 → #6`) touches `#6` at `#6`'s *entry* (`1` at Bar 5), `#5` immediately covers `#6` on Bar 1 (`covered_by = Some(#5)`).
  - Because `fit_extend_live_call` (`election.rs:487`) requires `call.covered_by.is_none()`, covering `#6` **freezes `#6` mid-streak**! On Bar 2 (`0`), `#6` cannot extend, Bar 2 is orphaned outside both `#6` and `#5`, and `#5`'s tip and learned action offsets shift by 1 frame.
- **Why Gemini's Change 4 violated the spec:** `algorithm.md:771` explicitly states *"A call is inhibited where a parent call covers it, identically to a base activation."* Blocking parents from covering an advancing temporal cycle while `pos[0] == frame_no` is an invented rule not in `algorithm.md`, and introduces a 1-frame recognition delay for every parent of an advancing cycle.
- **Decision needed:**
  - **Option A (Keep current spec):** Parents may cover an advancing cycle as soon as `D54` passes; accept that any cycle covered at its entry freezes there (and rely on the orphaned tail to either join or form a different structure).
  - **Option B (Explicit causal completion rule in `algorithm.md`):** Formally specify in `D28`/`D54` that an advancing temporal cycle Call is **open** while its tip stands at `frame_no` (still eligible to extend) and only becomes eligible to be covered by a parent once a frame passes without extending it (proving the streak ended). *(Note: this requires cleanly specifying Question 7 for `fno - 1` calls and verifying Wave-0 probing in Pass 1.)*
  - **Option C (Allow covered advancing cycle to continue extending inside its parent?):** Complex — would mutate an already-covered child's `pos`/`stretch`/`lo`/`hi` inside a parent Call.

---

### Question 5 — Board Retention Span (`D9`) vs. Multi-Lap Temporal Streaks (`B2`)

- **The problem:** Under `D4` and `D9` (`algorithm.md:283-290, 369-371`), an advancing cycle's `reach_t` is capped at 1 lap (e.g., `reach_t = 3` for `KGC`'s `D ↔ U` cycle `#4`), and the board prunes everything older than `fno - max_reach_t.max(span_s) - 1`.
  - When a temporal stream alternates multi-lap streaks longer than 1 lap (e.g., `KGC`'s 7-frame `UDUDUDU` followed by a 5-frame `UDUDU`), by the time streak #2 finishes, streak #1's tip is already older than `S = 3` and has been pruned off the board.
- **Why Gemini's Change 6 was rejected:** Rescuing arbitrary 1-hop uncovered peers in `prune_before` violates `D9` (*"every activation stands that long, whatever its own reach"*) and can chain-retain activations indefinitely.
- **Note:** Separate from `D9` span length, `prune_before` also has a plain coding bug where it kills active edges on dead `base_a`/`base_b` even while `top_a`/`top_b` are alive (tracked in [docs/bugs.md](bugs.md) Bug #6), and `create_pass_2b` has the `is_self_cycle` bug (tracked in [docs/bugs.md](bugs.md) Bug #3).
- **Decision needed:**
  - **Option A:** Keep `D9` strictly tied to `max_reach_t` capped at 1 lap (accepting that streaks longer than `S` cannot directly link across consecutive streaks unless intermediate functions grow `S`).
  - **Option B:** Let board retention span `S` (`D9`) track the longest *actual* temporal span (`hi[0] - lo[0] + 1`) of any living Call on the board, while keeping `reach_t` for *connections* (`D25`) capped at 1 lap.

---

### Question 6 — Multi-Channel Space = Time Priority (`B1` — `R26` / `R50` on `KGC+GLD`)

- **Empirical contrast:**
  - **Old Space-before-Time build** ([docs/benchmarks/output/kgc-gld.out](benchmarks/output/kgc-gld.out)): builds the 4 same-frame `(KGC, GLD)` combination calls (`offset = 0`) first (`111111111111` from Cycle 2 onward), turning 2 channels into 1 synchronized stream of 4 symbols → reaches **100% on both KGC and GLD from Cycle 5** (`KGC 107/118`, `GLD 106/118`).
  - **Current Unified Space=Time build** (`algorithm.md:1226`, `R26`): `GLD↓ → GLD↓[+1]` hits strength 3 on Frame 5 (one frame before `KGC↑ + GLD↓[0]` hits strength 3 on Frame 6). Under 1-call exclusive coverage (`D24`), `GLD`'s temporal cycle (`f8`) claims `GLD↓` and `KGC`'s `D↔U` (`f9`) claims `KGC`, producing **zero** same-frame combinations (`000000000000` on all 10 cycles), 14 cross-channel temporal functions, and stalling at `KGC 94/118`, `GLD 93/118` (never reaching sustained 100%).
- **Decision needed:**
  - **Option A (Keep strictly unified Space = Time):** Keep `R26` as written (no priority for `offset_t == 0`), accepting that multi-channel streams with single-channel streaks will compress per-channel temporal cycles first and align them hierarchically via lifted cross-channel edges (which then depends heavily on resolving Questions 2, 4, and 5).
  - **Option B (Prioritize simultaneous `offset_t == 0` over temporal `offset_t != 0` on the unified board):** Keep the single unified `Board` (no `level` buckets, no `inside: bool` shadow maps), but settle simultaneous (`offset_t == 0`, spatial + cross-channel associations) fits/creations before temporal (`offset_t != 0`) ones within each frame. That restores same-frame `(KGC, GLD)` combinations while keeping all of the new `Edge`/stack/1-call architecture intact.

---

### Question 7 — `infer` (`R36`) Semantics for Calls Created or Extended After Their Latest Frame (`B4`)

- **The spec gap:** `algorithm.md:1553` says `infer` runs **at age 0, and only then** (`connect.rs:343` implements this literally as `(a.pos[0] as FrameNumber) == fno`). The spec is currently **silent** on what happens if a Call is created or extended during frame `fno` whose latest covered activation stands at `fno - 1` (age 1 at creation/extension):
  - Right now, `infer_board()` skips it completely: brand-new `fno - 1` Calls get empty `inferences`, and extended `fno - 1` Calls keep stale `inferences` read under their *previous* `phase_id`, now offset from their *new* `pos[0]`!
  - Note that `connect_board()` (`connect.rs:165`) already treats `fno - tip_f == 1` as `age = 1` and writes connections at `offset_t = +1` on frame `fno`.
- **Decision needed:**
  - Confirm whether `algorithm.md` `R36` / §7.2 should specify: *"Every activation reads its connections once when it is created (or when a live Call extends to a new `phase_id`), regardless of whether its latest covered activation stands at `fno` or an earlier frame."* (If yes, implement via `needs_infer: bool` as tracked in [docs/bugs.md](bugs.md) Bug #7.)

---

## 11. Next Execution Plan

1. **Resolve the concrete coding bugs** in [docs/bugs.md](bugs.md) that do not require spec changes (Bugs #1–#6 and #9–#10, plus the non-controversial parts of Bug #8), one at a time with explicit approval and benchmark verification.
2. **Walk through and lock Open Design Questions 1–7** in Section 10 above, updating [docs/algorithm.md](algorithm.md) first before editing any rule in `brain/brain-core`.
3. **Apply performance fixes** from [docs/performance.md](performance.md) once correctness is locked.
4. **Revisit Section 8 deferred features** (`Scaling`, `Periodic`, `R52` Variables, and multi-level `R28` spatial expansion).
