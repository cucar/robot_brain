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
- **Raw stacks in history:** A neuron's history row (`D18`) stores an immutable observation snapshot of the full observed `Edge` stacks (copying `neuron_id`s out since activations eventually leave the board)—no third relation type needed.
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
  - For a **live unfolding call (time)**: `stretch` does not exist yet (causality), so `proportion = None`. We do **not** rewrite past history rows later.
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
- **History snapshots:** A neuron's history row (`D18`) saves an immutable observation snapshot of the full observed `Edge` stacks.
- **Time = Space coverage (1 call covers an activation immediately):**
  - Covering **one** relation of an activation immediately covers that activation in **both** space and time—each activation is covered by at most **one** call.
  - **Consequences:** Lifting in place is strictly 1-to-1 everywhere (zero edge cloning/forking), no synthetic `{b, b}` shared-activation edges exist, and deadlocks (`refused`, `joined`, `jparent`, `jmembers`, `jdirty`, `joined_stash`, `mark_refused`) are structurally impossible and deleted completely.
  - **Advancing cycles in time (`x → y → x`):** Frame 1 `x1`, Frame 2 `y1` → call `C1` covers `x1` and `y1` immediately (`phase = y`). On Frame 3 when `x2` fires, `y1` is covered by `C1`, so `x2`'s edge carries stack `[y1, C1(phase = y)]`. Fitting recognizes `C1` as a call of `F` at `phase = y` (with `y1` visible in the stack) and extends `C1` by one step/lap.
  - **Closing a cycle in grouping:** Before `F` is a cycle (`F = x → y`), when `x2` fires after `C1(phase = y)`, `C1`'s history sees `x2` touching `y1` inside the stack—so `x2 → y1` can be offered to join and close `F` into a cycle.
  - **Unfolding non-cycles (`a → b → c`):** On Frame 2, `C1(phase = b)` covers `a` and `b`. On Frame 3, if `c` fires, `C1` advances to `phase = c` via the stack; if `d` fires instead, `{b, d}` lifts onto `C1` (`[b, C1(phase = b)] — [d]`), preserving context identically to space.
  - **Doc reminder:** Also update [algorithm-xy.md](algorithm-xy.md) to reflect 1-call temporal coverage and clarify how joining / closing a cycle works through the edge stack.

### 4.1 Neuron-Owned Definitions & The Frame Loop (No "Levels")
- **Interneurons own their definitions (no `FuncId` on Calls):**
  - Each interneuron stores its own function definition (its `Relation`s and nodes), read by the machine through the `Thalamus` neuron interface.
  - Participating neurons hold lightweight outgoing listener indexes pointing to the interneurons whose definitions name them (for Finding `R53`).
  - A Call activation holds only `neuron: NeuronId` (no `FuncId`). Even under `R43` reuse (if an interneuron holds >1 definition), the Call's `phase` disambiguates which definition fired it.
  - Every function gets its interneuron at creation (or reuses an existing one via `R43`); no unused functions are ever created.
- **No artificial "levels" (`level: u32` removed):**
  - There are no level buckets—only the active `Board`, `Edge`s lifting their stacks in place, and newly fired `unactivated` calls.
- **Frame Loop (Space first, then Time):**
  1. **Pass 1 — Recognize (cover what we already know, to fixed point):**
     - Repeat while any `unactivated` activations exist: activate them (write history rows, return edge strengths) → Find & Fit known interneurons on active `Edge`s → Elect (greedy cover), removing covered edges/activations and lifting remaining active `Edge`s in place.
     - No definitions change during Pass 1.
  2. **Pass 2 — Learn (work strictly on what remains on the board):**
     - **Update existing interneurons** (`join` / `leave` / `upgrade` static → periodic or scaling), then Fit & Elect any updated interneuron on remaining active `Edge`s. *(Exact mechanics to be finalized next.)*
     - **Create new interneurons — ONE at a time, and USE IT immediately:**
       - While any active `Edge` between already-activated nodes can start a new interneuron (strength ≥ 3, free neuron slot): pick the single best standing relation (efficiency first, tie-break `static > periodic > scaling`) → check `R43` reuse or allocate one interneuron `n` → **immediately Fit & Elect `n`** (guaranteed ≥ 1 call, covers its edges & lifts neighboring active `Edge`s in place—no fake `claimed` set, no unused interneurons).
       - Once no more edges of already-activated nodes can start a function, activate the newly created calls together (so peer calls like `#WhiteRow` and `#BlackRow` already have their edges lifted on both ends before writing history rows) and continue if new standing edges qualify.

---

## 5. Open Design Decisions (Next Up)

To work through one by one before editing `algorithm.md` and rewriting code:

1. **Decision 1b (cont.) — Function `Relation` Structures, Keys, Transitions & Indexing:**
   - Exact structure and uniqueness key for `Relation` (including reduced rational `(num, den)` vs float for `Scaling`).
   - Exact end/level indexes on `Board` and Neurons (finding from either end at any stack level).
   - Exact mechanics of `Update existing interneurons` (`join` / `leave` / `upgrade` transitions between `static`, `periodic`, and `scaling`).
2. **Decision 2 — 0.5-Per-End Error Weighting:**
   - Error is calculated on both ends, each worth `0.5` (perfect match saves `1` edge).
   - Decide what happens when one end is a **base neuron** (always `0` error): if the call end is at the completely opposite end (`error = 1.0`), does `0.5 * 1.0 + 0.5 * 0.0 = 0.5` still count as a match saving `0.5` edges, or should either end hitting `1.0` fail the match (or should a base-to-call relation weight the single call end at `1.0`)?
3. **Decision 3 — Multi-Level Stack Error & Identity:**
   - How per-level errors across a multi-level stack combine with relation types (`static`, `periodic`, `scaling`) into each end's `0.5` error budget.
   - How matching handles stacks of different depths or different intermediate neurons (e.g. noisy parse where a lower-level call differed or didn't fire).
   - How to prevent history/dictionary fragmentation across varying bottom-up parses.
4. **Decision 4 — Canonical Step Ordering in 2D Space:**
   - Replace history-dependent insertion order (`1..=nodes.len()`) with a deterministic canonical ordering of nodes in 2D space for chains, branching trees (`T`, `+`), and closed shapes (squares/loops).
5. **Decision 5 — Touch-Point Offsets & Expansion (`R28`):**
   - Resolve the offset contradiction between lifting (base touch-point offset) and expansion (call-origin offset): compute child call positions during expansion from touch-point offset + both ends' phases/steps.
   - Note for later exploration: whether spatial functions can expand bidirectionally from any touched node.

---

## 6. Execution Plan (Once All Decisions Are Locked)

1. Apply all locked decisions to [algorithm.md](algorithm.md).
2. Run a full consistency & contradiction-cleanup pass over `algorithm.md` (resolving all Section 1.2 contradictions).
3. Design and implement the clean Rust architecture in `brain/brain-core` (`Board`, first-class `Edge`s, `Relation`s, typed stack frames, clean `ElectionState`, no `Pos` bit-packing or shadow maps).
