# Generalization: Variables, Scaling, and Emergent Hierarchy

A design proposal for [algorithm.md](../algorithm.md) on how generalization can emerge directly from UCAR's own compression mechanics—without domain-specific geometry engines or separate generalization rules per data type.

**Status:** Proposed (nothing implemented in `brain/brain-core` yet).

**Foundations:** Builds on two earlier foundations: (1) the original UCAR variable specification (`D38`, `D41`, `D44`, `R52`, and binding rules), moved out of `algorithm.md` into [Appendix A](#appendix-a-original-variable-foundation-moved-from-algorithmmd) below and substantially revised by Sections 2–3, and (2) the earlier whole-number 2D geometric exploration in [phases.md](phases.md).

**Core thesis:** Structures form through recurring local relationships. Uncompressed parts of a relation become variables. Repeated bindings become compressed. Uncompressed state survives upward lifting. General functions replace the specific functions they subsume. Higher levels compress the relationships between those surviving open values.

Every rule here is **domain-independent**: none mentions pixels, angles, circles, or 2D grids. All six principles apply uniformly across 1D text, time series/stocks, tap, 2D images, and 3D space.

---

## Contents

1. [Motivation](#1-motivation)
2. [The Six Principles](#2-the-six-principles)
   - [2.1 Variables as Uncompressed Slots (Unified Error Fit)](#21-variables-as-uncompressed-slots-unified-error-fit)
   - [2.2 Upward Information Flow (Preservation Invariant)](#22-upward-information-flow-preservation-invariant)
   - [2.3 General Replaces Specific (R52)](#23-general-replaces-specific-r52)
   - [2.4 Degenerate (0-Lap) Cycle Matching](#24-degenerate-0-lap-cycle-matching)
   - [2.5 Scaling Relations (Internal & External Ratios)](#25-scaling-relations-internal--external-ratios)
   - [2.6 Continuity Priority (Self-First, Then Ordered Closeness)](#26-continuity-priority-self-first-then-ordered-closeness)
3. [Variable Lifecycle: Birth, Indexing, Inference, and Dissolution](#3-variable-lifecycle-birth-indexing-inference-and-dissolution)
   - [3.1 Errors Are Variables: Two O(1) Birth Paths](#31-errors-are-variables-two-o1-birth-paths)
   - [3.2 Unifying Classes (D41) and Parameters (D44): Economics & Inference](#32-unifying-classes-d41-and-parameters-d44-economics--inference)
   - [3.3 Offset-First O(1) Indexing, ActivationState Bindings, and Pair-Variables](#33-offset-first-o1-indexing-activationstate-bindings-and-pair-variables)
   - [3.4 Dissolution: General Back to Specific](#34-dissolution-general-back-to-specific)
4. [Worked Hypothesis: All 2D Grid Lines in Three Levels](#4-worked-hypothesis-all-2d-grid-lines-in-three-levels)
5. [Spec and Code Map](#5-spec-and-code-map)
6. [Implementation Order and Positive/Negative Tests](#6-implementation-order-and-positivenegative-tests)
7. [Open Questions](#7-open-questions)
8. [Appendix A — Original Variable Foundation (Moved from `algorithm.md`)](#appendix-a-original-variable-foundation-moved-from-algorithmmd)

---

## 1. Motivation

Today's machine in `brain/brain-core` already generalizes **translation** (edges hold direction-only offsets `{-1, 0, +1}^d`, never coordinates) and **length** for 1-bead cycles (a cycle counts `laps` automatically). Everything else is exact:

- A different color (`#1`, `#2`, `#3`) builds a separate function.
- A different step direction (`→`, `↓`, `↗`, `↘`) builds a separate function.
- A sloped line (`→→↗→→↗`) freezes the departure lap (`#14@l2 → #14@l0`), so `end_a != end_b`, `Create` does not birth it as a cycle (`learning/create.rs:314`), and staircases explode into brittle threads for each run length and run count.
- Corners freeze both arm directions and the first arm's exact departure lap (`#14@l3`, `#14@l5`).
- As measured in [proposal-generalization.md](proposal-generalization.md), flat `-1.0` binding costs in `D13` prevent R52 neuron variables from ever breaking even on 1-relation functions (`1 − 1 = 0`).

An earlier exploration ([phases.md](phases.md)) solved 2D lines, corners, and curves using specialized 2D digital geometry (Bresenham remainders, a 14-integer digital straight-line reader, a 17-case circular arc reader, and affine frames). While mathematically sound in isolation, that approach embeds a 2D computer-vision engine into UCAR's universal core.

This proposal takes the opposite path: keep UCAR's local graph hierarchy intact and ask **what minimal, domain-independent changes to compression, matching, and lifting allow generalization—including 2D lines, scaling, and shading—to emerge naturally.**

---

## 2. The Six Principles

### 2.1 Variables as Uncompressed Slots (Unified Error Fit)

A board edge connects two activation stacks across a subset of shared activation dimensions (`T, X, Y, …`), with one direction (`-1, 0, +1`) per shared axis. Each stack frame holds `(neuron, phase, lap)`.

Any of those four elements—**neuron, phase, lap, or offset direction**—may be left open as a variable in a `Relation`. Leaving a slot open simply means **that part of the edge is not compressed** when first bound:

- **Fixed and matched:** `0` error (compressed).
- **Open variable, first time bound:** pays its binding error (not compressed; had to be read from the board).
- **Open variable, reused and matched elsewhere in the Call:** `0` error (compressed—the function genuinely predicted equality).
- **Partially matched offset:** `open_dims / shared_dims` error (e.g., fixing `dx = +1` while leaving `dy` open earns partial credit).

**Traversal-order invariance requirement:** Because UCAR is origin-free (fitting can anchor on any relation and walk outward in both directions, `D31`), total binding cost **must not depend on traversal order**. Binding cost is defined over the set of **unique variable bindings** $V_{\text{unique}}$ of the Call:

$$E_{\text{binding}} = \sum_{v \in V_{\text{unique}}} C(v)$$

Reuse of an already-bound variable contributes zero additional error.

**Illustrative progression (starting heuristic: edge split into 3 equal parts `end_a`, `end_b`, `offset`, with `offset` normalized to 1 unit total so high-dimensional spaces do not drown out neurons):**

| Function | Unique bindings | Edge 1 | Edge 2+ | Eligible under `D54` (`matches > misses`)? |
|---|---|---|---|---|
| `A —(→)— B` (exact) | none | `err = 0` | — | Yes, at 1 edge (same as today) |
| `any(X, Y, any_off)` (all open) | `X, Y, off` | `err = 3/3 = 1.0` | — | **No** (`0 < 1`) |
| `X —(→)— Y` (2 unrelated vars) | `X, Y` | `err = 2/3` | — | **No** (`0.33 < 0.67`) |
| `run(#1, dir)` (fixed color, open `dir`) | `dir` | `err = 1/3` | `err = 0` | Yes, at 1+ edges |
| `run(X, dir)` (open color & `dir`) | `X, dir` | `err = 2/3` (`end_b == X` hits!) | `err = 0` | No at 1 edge (`0.33 < 0.67`); **yes at 2+ edges (3 pixels)** (`1.33 > 0.67`) |
| `line` (`run@end —(dir+turn)— run@start`) | `turn` | `err = 1/3` | `err = 0` | Yes, at 1+ edges (2+ runs) |

**No unconstrained leaf wildcards:** An open parameter (`D44`, "anything") is valid only if it is **constrained**—either reused at two or more places in the function/cycle, or bridging fixed parts (`A — X — C`). A dangling unconstrained leaf (`A — X`) predicts nothing beyond `A` itself and must not be formed.

This replaces the blunt `-1.0` per-binding charge (`D12`/`D13`) with one unified error-fit rule (`D54`).

---

### 2.2 Upward Information Flow (Preservation Invariant)

When an elected Call covers a board edge:
1. **The covered edge always leaves the board** (exclusive ownership, `D55`—no double-covering).
2. **Fixed / predicted structure is erased** (hidden off the apex because the Call's neuron ID implies it).
3. **Uncompressed structure survives attached to the Call and flows upward** to voting/rewards and to higher-level parent functions.

**Formal Preservation Invariant:**
> A Call must preserve enough information to reconstruct every distinction that it did not intentionally compress away—including unique variable bindings, multiplicity (`lap`/`stretch`), relative positions, and boundary information.

**Call state vs. Relation state:** Every end of a relation touching a Call carries two distinct kinds of state about that Call:
- **Call state** (owned by the Call as a whole, shared by every edge touching it): `neuron`, bound variables (`X`, `dir`, …), and total `stretch` (e.g., all 7 pixels of the top bar of a `T`, or all 10 frames of a temporal Call).
- **Relation state** (specific to *this* edge's point of attachment on the Call): `phase`, `step`/`lap`, and internal ratio `r_i = step / (stretch − 1)` (e.g., the middle pixel `1/2` where a `T`'s vertical stem meets the top bar, or frame `5` of a 10-frame temporal Call).

A single Call can therefore participate in a relation as a whole while being contacted at one or more distinct interior Relation states (such as `T`, `H`, `+`, or multiple events touching one ongoing temporal Call at different frames).

Operational meaning by variable type:
- **Non-neuron variables (`lap`, `phase`, `dir`):** Call variables (`dir`, `stretch`) live on the Call's `Activation`; per-edge Relation state (`phase_id`, `lap`, `step`) is stamped onto each lifted outside edge's `ActivationState` (extending how `brain-core` already works). A parent above `run` sees both Call state (`call_a.dir`, `call_b.dir`, `stretch_a`, `stretch_b`) and Relation state (`r_i` at each contact), and can compress relationships between them (`dir_b == dir_a`, `turn = +1`, `stretch_b / stretch_a = 1:1`, or `r_i = 1/2` for a `T`).
- **Neuron variables (`X`):** Follow "bound is half covered" ([Appendix A, `D10`](#foundational-variable-mechanics-across-the-machine)). In `c — X — t` matching `cat`, the absorbed horizontal edges leave the board, `c` and `t` are inhibited, and `a` remains audible on the apex and linked as `bound[X]` on the Call. In a cycle `run(X)` over `red — red — red — red`, **only one** `red` represents the uncompressed binding `X = red` (the other three matched `X` and are compressed/inhibited), while Call `stretch = 4` preserves the multiplicity so parents still distinguish runs of 3, 4, and 10.

---

### 2.3 General Replaces Specific (R52)

Keeping general and specific functions side by side in the dictionary causes two problems:
1. **No dictionary savings:** keeping 4 specific directions *plus* 1 general `run` uses 5 entries instead of 4.
2. **Hierarchy fragmentation:** if exact `#14` wins flat lines while general `run` wins unseen directions/colors, Level-2 functions above them see a mix of `#14` and `run` and fail to pool evidence.

Following [`R52`](#r52--generalizing), when a general function's total worth (including saved dictionary entries) beats the combined worth of the specific functions it stands for, **the general function enters the dictionary and the subsumed specific functions leave it**. Higher layers then see one uniform neuron (`run`) with its open bindings flowing upward.

---

### 2.4 Degenerate (0-Lap) Cycle Matching

A 1-bead advancing cycle `C = X —(step)— X` represents *"one or more `X`s chained by `step`."* A lone uncovered activation of `X` (`lap = 0, stretch = 1`) does not spawn a Call of `C` on its own (it covers 0 edges and saves nothing).

However, **when a parent relation expects a 1-bead cycle `C`, an uncovered activation of `C`'s bead `X` satisfies that expectation as a degenerate 0-lap instance `C(lap = 0, stretch = 1)`** (whose single element acts as both `start` and `end`).

**Exclusive activation-reuse constraint:**
> A single bare activation may satisfy both endpoints (`start` and `end`) of the **same** degenerate 0-lap cycle, but it **cannot** independently satisfy two separate activation slots in the same parent Call (nor be claimed by two separate Calls) unless the parent relation explicitly permits shared reuse.

This prevents accidental "free compression" by double-counting one singleton activation as two distinct children.

---

### 2.5 Scaling Relations (Internal & External Ratios)

Instead of freezing raw `lap` constants (`@l1`, `@l2`, `@l3`, `@l5`), relations between Calls use **two distinct whole-number ratios**:

1. **Internal ratio (Relation state proportion):** Where along a Call an edge attaches, expressed in reduced rational form from ordered `step` (Relation state) and `stretch` (Call state):
   - For `stretch > 1`: `r_i = step / (stretch − 1)` (canonicalized by GCD: `0/1` = start, `1/2` = middle, `1/1` = end).
   - For `stretch == 1` (degenerate 0-lap singleton): explicit boundary semantics—matches `start` (`0/1`) and `end` (`1/1`) without dividing by zero (see Open Question 6).
   - Example (`T`): the relation between the top bar and vertical stem holds Call states `(run, dir=→, stretch=7)` and `(run, dir=↓, stretch=5)` together with Relation states `r_i = 1/2` (middle of the top bar) and `r_i = 0/1` (start of the stem).
   - Immediate effect on staircases: `#14@l1 → #14@l0`, `#14@l2 → #14@l0`, `#14@l3 → #14@l0`, and corners `#14@l3 → #15@l0`, `#14@l5 → #15@l0` all become `end (1/1) → start (0/1)`. Because both ends now play the same boundary role in a repeating staircase, `Create` (`learning/create.rs:314`) can birth a staircase as a **cycle** rather than a chain of fixed-length threads.

2. **External ratio (sibling scale):** How two connected Calls compare in size:
   - `r_e = stretch_b / stretch_a` (canonicalized by GCD).
   - `1:1` expresses equal run lengths in a uniform staircase or equal sides in a square; `1:2` expresses a 2:1 rectangle; changing ratios signal curves or tapering shapes.

---

### 2.6 Continuity Priority (Self-First, Then Ordered Closeness)

From delta-coding / predictive-coding first principles:
- **`Δ = 0` (identical neighbors `A — A`):** zero change, minimum surprise, highest compressibility.
- **Small `|Δ|` on ordered signals** (e.g., shaded greyscale `220 — 230`, smooth stock moves `50 — 51`): low surprise, smooth interior of an object or trend.
- **Large `|Δ|`** (e.g., bright stroke `230` next to black background `0`): high surprise, natural object boundary.

**Rule:**
- **Universal (all base dimensions and all interneurons):** prefer `A == A` (`Δ = 0`) over `A != B`.
- **Ordered (scalar) base dimensions only** (explicitly declared in `D1`, e.g., brightness, price, audio—**never** categorical alphabets like text characters or arbitrary interneuron IDs): break remaining ties by smaller `|b2 − b1|`.
- **Scope:**
  - In **`Create`**: prefer self-relations / smaller `|Δ|` among uncovered candidate groups (subject to empirical verification—see Open Question 10).
  - In **`Election`**: use strictly as a **tie-breaker** when net savings are equal—never allow a tiny 1-edge self-cycle to override an already-learned longer pattern with strictly higher net savings (e.g., `l — l` saving `1` must not break `"ball"` saving `3`).

*(Bonus consequence on ordered dimensions: a smooth shading gradient `1 → 2 → 3 → 4` or rising trend `50 → 51 → 52` is simply a 1-bead cycle with constant bucket delta `Δb = +1`, using the same machinery as a spatial run with `Δx = +1`.)*

---

## 3. Variable Lifecycle: Birth, Indexing, Inference, and Dissolution

### 3.1 Errors Are Variables: Two O(1) Birth Paths

Errors and variables are two sides of the same coin: when a function matches an input under `D54` (`matches > misses`), whatever did not match is recorded as an error on that Call's observation (`D18`). If that mismatch never recurs or never pays back its cost, it remains a plain error. If it recurs and improves compression, it crystallizes into a variable.

Because Finding (`R53`) must remain strictly **O(1)**—never scanning the whole dictionary per edge—variables are born through **two complementary O(1) paths**:

1. **Path A — Partial overlap (live error-fit promotion):**
   - Example: `F` is `c — a — t`, and `c — o — t` arrives.
   - The matching anchors (`c`, `t`) wake `F` directly in O(1) via `listeners[offset]`.
   - `F` matches with `matches > misses` and logs the mismatch `(slot p1: expected a, saw o)` in `F`'s `H`-bounded history.
   - In Pass 2, if `p1`'s history shows one-off noise (`a` 99×, `x` 1×), `p1` stays fixed `a`. Once recurring substitutions (`a` 20×, `o` 18×, `u` 15×) make opening `p1` beat fixing it in `D13` worth (including retiring duplicate specifics), Pass 2 promotes `p1` into a variable slot inside `F` and updates its listener registration.

2. **Path B — Zero neuron overlap (`shape_index` + `R52`):**
   - Example: `#14` (`red —(→)— red`) exists, and `blue —(→)— blue —(→)— blue` arrives.
   - Because `red` and `blue` share zero neurons, `#14` does **not** wake up on `blue` (preserving O(1) Finding).
   - `Create` builds `#15` (`blue —(→)— blue`).
   - A structural **`shape_index`** (already envisioned in [`D36`](#foundational-variable-mechanics-across-the-machine)) indexes functions by topology and offsets—e.g. `(is_cycle = true, rel_offsets = [→])`. Looking up `#15`'s shape returns `[#14]` in **O(1)**.
   - `R52` compares `#14` and `#15`, sees they differ only in the bead neuron (`end_a == end_b`), merges them into `run_flat: X —(→)— X` (retiring `#14` and `#15`), and registers `run_flat` in `listeners[→].same_open`.
   - When `green —(→)— green —(→)— green` arrives (never seen before), it hits `listeners[→].same_open` in **O(1)** and is recognized immediately on its first appearance with zero new functions.
   - *(Similarly, if directions are also opened, `shape_index` over `(is_cycle = true, 1 rel, plane = (X, Y))` pairs `flat` and `upright` in O(1) and merges them into `run(X, dir)` in `listeners_plane[(X, Y)].same_open`.)*

---

### 3.2 Unifying Classes (D41) and Parameters (D44): Economics & Inference

Instead of two unrelated variable subsystems, there is **one unified variable** (an error-substitution slot with an `H`-bounded member history), whose two roles fall directly out of **equality in the Call's mismatch table**:

- **Independent / single-position slot → Class (`D41`):**
  - Detected when only 1 slot mismatches (`c — o — t` → `[(p1: o)]`), or multiple slots mismatch with *different* values (`[(p0: x), (p2: y)]`).
  - **How a Class pays (`D13`):** Never inside a single Call (where it must still specify which member appeared). It pays **across the dictionary (MDL)** by collapsing `M` specific functions that share a large context (e.g., `"the quick brown [fox|dog|cat|rat|bat] jumped"`), or by sharing one member set across multiple functions (`"the [Animal] ran"`, `"fed the [Animal]"`) so a newly seen member transfers immediately. Tiny 2-edge pairs (`cat`/`cot`) rightly stay separate until dictionary savings outweigh per-call binding errors.
  - **Inference (`R28`):** A Class does not force a single deterministic substitution. During expansion, it narrows candidates to its observed members (weighted by frequency/reward outcomes in `H`), or stays open for surrounding context / a linked Parameter to select the winner.

- **Linked / reused slot → Parameter (`D44`):**
  - Detected when the **exact same mismatched value** appears at ≥ 2 slots in the same Call (`[(p0: c), (p2: c)]`) or across repeated laps of a cycle (`blue — blue — blue`).
  - **How a Parameter pays (`D13`):** Directly **inside a single Call**—1 binding error on first occurrence, `0` error on every reuse.
  - **Detecting reuse in time (`"and the killer is ..."`):**
    - *Learning is retroactive:* In completed past episodes (`"Alice held the knife … and the killer is Alice"`), frame 1 logs `Alice` as a pending mismatch at `p0`; frame 100 sees `Alice` again at `p_last`, matches `p_last == p0` at `0` error, and records the link `p0 == p_last`. After recurring across Alice, Bob, Carol, `(p0, p_last)` promotes to a linked Parameter.
    - *Inference is proactive:* In a new story (`"Charlie held the knife … and the killer is [?]"`), the learned link `p0 == p_last` already exists. Frame 1 binds `X = Charlie`; frame 99 runs the Call's substitution map in reverse during expansion (`R28`) and predicts `Charlie` before frame 100 arrives.

---

### 3.3 Offset-First O(1) Indexing, ActivationState Bindings, and Pair-Variables

**Offset-first listener index:** Rather than repeating `offset` across every neuron's map, `listeners` keys on `offset` first (only 4 undirected offsets in 2D, 1 in 1D):

```text
listeners[offset]
  ├── exact:      Map<(a, b), Vec<InterId>>   // fixed top neurons A —(off)— B (includes open lap/phase/ratio!)
  ├── right_open: Map<a,      Vec<InterId>>   // A —(off)— X
  ├── left_open:  Map<b,      Vec<InterId>>   // X —(off)— B
  └── same_open:  Vec<InterId>                // X —(off)— X  (1-bead cycles; tiny Vec)
```

*(Optionally, `listeners_plane[plane].same_open` holds the 1–2 functions with both `X` and `dir` open on a 2D plane.)*

- **No multi-level stack indexing:** Only the **top fixed neuron** of each end (or the highest fixed neuron in the stack if the top frame is open) is indexed. Lower stack levels, open `lap`/`phase` fields, and scaling ratios are evaluated only *after* O(1) Finding wakes the candidate.
- **Variable value = `ActivationState`:** A single-end variable binds an `ActivationState` (`activation_id, neuron_id, phase_id, lap, step`, plus Call `stretch`/`dir`).
- **Pair-variables `V(state_a, state_b)`:** A relation may hold **one joint variable over both ends** capturing their invariant relationship: external scale ratio (`stretch_b / stretch_a`), relative turn (`dir_b − dir_a`), and shared-neuron equality (`X_a == X_b`). On a square or multi-run staircase, Lap 1 binds the pair-variable once and Laps 2..N reuse it at `0` error. Finding still wakes `(run, run)` via `exact` (or `same_open`) in O(1) without indexing on ratios.
- **What stays active (concretely):** Each Call `Activation` stores `bindings: Vec<ActivationState>` (one entry per unique variable slot). Lifted outside edges carry `call_id`, so parents inspect `call.bindings` directly for uncompressed state (`X`, `dir`, `stretch`, `ratio`). When a variable leaves the **neuron** open (`X`), that `activation_id` stays un-inhibited (audible on the apex for voting and rewards) without its absorbed internal edges.

---

### 3.4 Dissolution: General Back to Specific

Generalization is symmetric and reversible via UCAR's `H`-bounded observation ring (`D18`):
- Every variable slot records the values that actually filled it within the last `H` observations.
- **Single member remaining:** If only one value (e.g., `red`) has filled `X` over the last `H` frames, all older members age out and the variable **dissolves automatically back into a fixed `red` node** (`0` binding error, matching [`D41`](#d41--class)).
- **Overwhelming dominant member:** If one value accounts for nearly all hits (e.g., 99% `red`, 1% `blue`), the same `D13` worth check closes the slot back to fixed `red` (1 error on `blue`, 0 on 99 `red`s beats paying binding error on all 100 Calls), guarded by a hysteresis margin (like `R54` Cut-Split/Inline-Merge) to prevent oscillation.

---

## 4. Worked Hypothesis: All 2D Grid Lines in Three Levels

*Status: **Proposed / Hypothesis** (not yet verified in `brain-core`).*

Under the six principles above, every straight line on a 2D grid is hypothesized to form a **3-level emergent hierarchy**—with no Bresenham math, no DSS reader, and no hardcoded vision rules:

- **Level 1 — `run`:** 1-bead cycle `X —(dir)— X` (open `X`, open `dir`).
  - Covers every axis-aligned and diagonal run (`→→→`, `↑↑`, `↗↗↗`).
  - Exposes `X`, `dir`, and `laps`/`stretch` upward.
- **Level 2 — `set of runs`:** 1-bead cycle `run@end —(dir + turn)— run@start` with internal touch-point `1/1 → 0/1`, external sibling ratio `1:1` (equal interior run length `n`), and relative step `turn ∈ {+1, −1}` against `run.dir`.
  - Covers every uniform slope `1/k` (`3, 3, 3, 3` or `2, 2, 2, 2`) and cut-end slopes like `→→→↗` (`3, 0`) or `→↗↗→` (`0, 2, 0`) via 0-lap matching.
  - Rotating the whole line changes only `run.dir`; `turn` stays invariant.
- **Level 3 — `set of sets of runs`:** 2-bead cycle alternating a Level-2 `set` of length-`n` runs with a Level-2 `set` of length-`(n ± 1)` runs, connected by the same `end → start` and `dir + turn`.
  - Via 0-lap matching, slopes with alternating run lengths share the same Level-3 structure:
    - `3, 3, 2, 3, 3, 2` (slope `3/11`) → `set(n=3, m=1) ↔ set(n=2, m=0)`
    - `3, 2, 3, 2` (slope `2/7`) → `set(n=3, m=0) ↔ set(n=2, m=0)`

This bears a strong structural resemblance to **continued fractions** (Sturmian word renormalization), where each level compresses the run lengths of the level below. That equivalence is treated here as a **hypothesis to verify**, not a claimed proof (see Open Question 12).

---

## 5. Spec and Code Map

| Area | Spec ([algorithm.md](../algorithm.md)) | Code (`brain/brain-core/src/`) |
|---|---|---|
| **Ordered dimensions** | **D1:** Add `ordered: bool` (scalar vs. categorical) to `NeuronDimension` | `types.rs`: add `pub ordered: bool` to `NeuronDimension` |
| **Open slots, pair-variables & scaling** | **D34, D38:** Allow `Relation` frames to hold variable `ActivationState` slots, joint pair-variables `V(state_a, state_b)` (ratio, turn, `X_a == X_b`), and canonical internal/external ratios | `dictionary/relation.rs`, `core/offset.rs`: extend `Relation` and `Offset` with variable descriptors & ratios |
| **Unified error fit & live promotion** | **D12, D13, D34, D54, D41, D44:** Account unique variable bindings in error fit (traversal-order independent); log mismatches on `Observation`; promote recurring single-slot mismatches to Class and reused mismatches to Parameter; dissolve back to fixed via `H`-bounded forgetting | `dictionary/relation.rs`, `recognition/fitter.rs`, `learning/update.rs`: track per-fit unique bindings, log mismatch tables, and run Pass-2 promotion/dissolution checks |
| **Offset-first O(1) indexing & `shape_index`** | **R53, D36:** Key `listeners` by `offset` first (`exact`, `right_open`, `left_open`, `same_open`, plus optional plane bucket); index functions by topology/offset in `shape_index` for O(1) `R52` pairing | `storage/thalamus.rs`, `storage/neuron.rs`: replace per-neuron repeated-offset maps with offset-first listener buckets + `shape_index` |
| **Upward-flowing Call & Relation state** | **D8, D37, D38:** Formalize the Preservation Invariant and Call state vs. Relation state; store `bindings: Vec<ActivationState>` and `stretch` on Call, and per-edge Relation state (`phase`, `lap`, `step`, `r_i`) on lifted edges; keep 1 audible bound neuron on apex per neuron variable | `board/activation.rs`, `board/activation_state.rs`: carry Call `bindings` & `stretch` on `Activation`, and per-edge Relation state on `ActivationState` |
| **0-lap degenerate matching** | **D31, D34, D55:** Parent relation expecting 1-bead cycle `C(X)` accepts uncovered `X` as `(lap=0, stretch=1)` with exclusive-slot constraint | `recognition/fitter.rs`, `storage/thalamus.rs`: allow 1-bead cycle top-gate & listener lookup to match bare `X` without double-claiming |
| **Continuity priority** | **R50 (`Create`), R24 (`Election`):** Prefer `A == A`, then smaller `|b2 − b1|` on ordered dims in `Create` (tunable/testable) and as tie-breaker in `Election` | `learning/create.rs`, `recognition/elector.rs`, `recognition/ranked_fit.rs` |
| **Generalization with replacement** | **R52:** Pair zero-overlap siblings via `shape_index`; replace subsumed specifics when total worth wins | New `learning/generalize.rs` invoked in `learning/learn.rs` |

---

## 6. Implementation Order and Positive/Negative Tests

Build one invariant at a time. **Every step requires both positive tests (desired generalization works) and negative tests (useful distinctions are not destroyed).**

| Step | What to build | What it proves | Positive & negative tests |
|---|---|---|---|
| **1** | **Ordered dimensions & continuity priority** (`types.rs`, `learning/create.rs`, `recognition/ranked_fit.rs`) | Whether local continuity improves dictionary structure without harming categorical domains | **Pos:** white runs form before white–black boundaries; shaded strokes stay grouped. **Neg:** text (`a—b` vs `a—t`) is unaffected; `l—l` never breaks a learned longer word like `"ball"`. |
| **2** | **Internal touch-point ratios & 0-lap matching** (`dictionary/relation.rs`, `recognition/fitter.rs`, `learning/create.rs:314`) | Whether scale-independent boundaries emerge and staircases birth as cycles | **Pos:** runs of 2, 3, 4, 5 share `end → start`; bare pixel matches 0-lap `run` on `→→→↗`. **Neg:** one bare pixel cannot satisfy two independent parent slots; unrelated patterns do not collapse via 0-lap over-matching. |
| **3** | **Offset-first indexing, unified error fit & live promotion/dissolution** (`storage/thalamus.rs`, `dictionary/relation.rs`, `recognition/fitter.rs`, `learning/update.rs`) | Whether variables emerge from errors in O(1) without flat `-1.0` penalties and dissolve cleanly when unused | **Pos:** `run(X, dir)` fits at 3+ pixels regardless of anchor edge; `cat`/`cot`/`cut` promotes `p1`; aged-out members dissolve back to fixed. **Neg:** `any(X, Y, any_off)` and dangling leaf `A — X` are rejected; reversing walk order produces identical score. |
| **4** | **Upward-flowing `Activation.bindings` & Preservation Invariant** (`board/activation.rs`, `board/activation_state.rs`) | Whether uncompressed `ActivationState` bindings, `dir`, and `stretch` survive lifting to parents and voting | **Pos:** parents distinguish `run(red, 3)` from `run(red, 4)` and `run(blue, 3)`; bound `X` still votes on apex. **Neg:** internal repeated laps in `red—red—red—red` do not leak 4 duplicate apex votes. |
| **5** | **`shape_index` + R52 generalization with replacement** (`learning/generalize.rs`, `storage/thalamus.rs`) | Whether zero-overlap siblings (`red`/`blue` lines, `flat`/`upright`) merge in O(1) without fragmenting higher levels | **Pos:** `red` + `blue` flat lines merge into `X —(→)— X` and retire, recognizing unseen `green` immediately; corners above them pool cleanly. **Neg:** unrelated functions are not merged just for dictionary savings; hysteresis prevents promote/dissolve oscillation. |
| **6** | **Pair-variables (external ratios & relative turns) & Level-3 hierarchy** | Whether uniform slopes, alternating slopes, corners, squares, and rectangles emerge end-to-end | **Pos:** all 8 octants, reversed directions, arbitrary rational slopes (`1/3`, `2/7`, `3/11`), squares, rectangles. **Neg:** curves (`5, 3, 1`) and bent strokes are not falsely equated with straight lines; missing-pixel noise degrades gracefully. |

---

## 7. Open Questions

### Variable Semantics & Error Fit
1. **Per-edge `error < 0.5` gate vs. Call-level unique binding error:** Today `D34`/`D54` rejects any individual edge with `error >= 0.5`. When comparing observed `ActivationState` stacks against a relation's stacks (§3.1, §3.3), Edge 1 of a Call may temporarily exceed `error >= 0.5` when first binding a variable (e.g., binding both `X` and `dir` if `dir` is open, or binding a pair-variable `V(state_a, state_b)`), even though Edges 2+ reuse that binding at `0` error and the Call as a whole passes `matches > misses`. Should first-time binding error be charged **at the Call level** over $V_{\text{unique}}$ (leaving the per-edge `< 0.5` gate for fixed/reused mismatches only), so origin-free traversal order never causes Edge 1 to fail early?
2. **Weighting `offset` vs. `ActivationState` stack frames:** Because `offset` (dimensions and directions) is the primary constant key of `listeners[offset]` (§3.3), it is already matched before stack comparison starts. Should `offset` still count as a `1/3` unit alongside `end_a` and `end_b` (as in §2.1's starting heuristic), or should error fit score strictly over the **activation states in the two stacks**? And within an `ActivationState`, should `neuron`, `phase`, `lap`, and `stretch` carry equal weight or scale with information content?
3. **Strictly constant `offset` vs. open `dir` and relative direction across dimensions:** Keeping `(dimensions, directions)` strictly immutable per relation eliminates plane-wildcard buckets (leaving 4 directional `run` functions in 2D: `→, ↓, ↗, ↘`). Conversely, unifying all directions into one `run(X, dir)` requires `listeners_plane[(X, Y)].same_open` plus relative direction (`dir_b − dir_a`) inside pair-variables `V(state_a, state_b)`. Which trade-off is better—and if relative direction is included, how does it generalize cleanly to 1D (`±1`), 2D (`8` neighbors), 3D (`26` neighbors), and mixed `(T, X, Y)` spacetime without special-casing 2D rings?

### Upward Flow, Voting & R52 Replacement
4. **How do rewards and voting read non-neuron bound variables (`dir`, `lap`, `turn`)?** By `R34`, structure is priced strictly in compression, never reward. If R52 replaces `flat` (reward `+1`) and `upright` (reward `−1`) with one `run(X, dir)`, `X` is a neuron that can stay audible on the apex—**but `dir` is not a neuron!** How does reward voting distinguish `run(dir = →)` from `run(dir = ↑)` without losing predictive accuracy?
5. **Hysteresis & partial re-specialization during dissolution:** `H`-bounded member aging (§3.4) handles clean dissolution when old members vanish or one member dominates, **but** what exact hysteresis margin prevents promote/dissolve oscillation at the boundary—and when should a single dominant member split out as a separate specific shortcut rather than closing the whole variable?

### 0-Lap Matching & Scaling Ratios
6. **Singleton (`stretch = 1`) ratio semantics and approximate ratios:**
   - When `stretch = 1`, `step / (stretch − 1)` is `0/0`. Defining singleton `stretch = 1` to match both `start (0/1)` and `end (1/1)` is clean—does it also match interior ratios like `middle (1/2)` (risking over-matching), or only boundary ratios?
   - On discrete grids, an exact ratio like `1/2` cannot fall on an integer pixel of an even-length bar (e.g., 6 pixels have steps `0..5`, so the center sits between `2/5` and `3/5`). How much tolerance (exact reduced fractions vs. nearest-pixel interval) should scaling ratios allow?
7. **Cut ends vs. interior runs under `1:1` external ratio:** On a straight line like `→→↗→→→↗→→→↗→` (runs `2, 3, 3, 1`), the interior runs have exact `1:1` ratio (`3, 3`), while the first and last runs are clipped shorter (`<= n`). How should `line` allow clipped boundary runs without letting genuinely curved/tapering strokes (`4, 3, 2, 1`) pass as straight?
8. **Over-matching risk of 0-lap cycles:** Beyond preventing a single bare pixel from filling two independent slots in one parent, does allowing bare `X` to match any 1-bead cycle `C(X)` cause unrelated sparse patterns to falsely collapse into the same general function?

### Continuity Priority
9. **Absolute vs. relative bucket distance:** On ordered dimensions, `|b2 − b1| = 1` means different things on linear vs. logarithmic scales (e.g. `$10→$11` vs. `$100→$101`, or dark vs. bright lighting). Should bucket closeness assume the input channel already quantizes on a perceptually/economically uniform scale (like percentage-return buckets in `apps/stocks`), or should the brain use a normalized / entropy-based distance?
10. **Hard vs. soft `Δ = 0` priority in `Create`:** Does hard-prioritizing self-relations (`A — A`) during `Create` always produce a better dictionary, or can an overly eager self-cycle block a much stronger recurring cross-neighbor motif (e.g., in text or multi-channel signals)? Needs empirical A/B testing across shapes, MNIST, text, and stocks.

### The 3-Level Vision Hierarchy
11. **Does Level 3 preserve geometric straightness?** Collapsing `3, 3, 2, 3, 3, 2` and `3, 2, 3, 2` into one Level-3 function via 0-lap matching is structurally clean, **but** what ensures the two alternating run lengths differ by at most `1` (`n` and `n ± 1`) rather than matching a bent/wavy stroke (`5, 2, 5, 2`)? And how do real-world cases behave: all 8 octants, reversed travel direction, `1/2` symmetry ties (`→↗→↗`), T/X-intersections, thick multi-pixel strokes, and 1-pixel noise?
12. **Continued-fraction equivalence:** Is the 3-level `run → set of runs → set of sets of runs` hierarchy formally equivalent to continued-fraction expansion of rational slopes, or are there slopes/lengths where greedy bottom-up covering diverges from the true straight line?

### Temporal Relation States & Long-Range Dependencies (`t > 1`)
13. **In-flight temporal `stretch` (frame 5 of a 10-frame Call):** In space (a `T`), a Call's full `stretch` is known immediately. In time, when activation `B` attaches to an ongoing temporal Call `A` at frame 5, `A`'s final `stretch = 10` does not exist yet—so `step = 5` initially looks like `end (5/5 = 1/1)` and only shifts to `middle (5/9)` as `A` extends through frames 6–9. How should temporal Relation states handle absolute timing (`step = 5`) vs. retroactive proportional matching (`r_i = 1/2`), without an `end` pattern prematurely locking onto `A + B` at frame 5?
14. **Long-range temporal relations (`t > 1`, e.g. `"and the killer is ..."`):** When a prediction depends on a specific clue hundreds of frames in the past—far beyond `D4`'s `t = ±1` radius and `D9`'s `T = 10` board window—how does UCAR form and match a relation to that past point without introducing O(N²) all-pairs attention? Three candidate UCAR-native mechanisms to explore: (a) **hierarchical time compression + upward variable flow** (boilerplate is compressed away while open bindings like `X = Alice` flow up onto high-level `Scene` Calls that *are* adjacent at `t = +1`), (b) **working-memory persistence on the apex** (unresolved open bindings remain alive on the apex while intervening filler compresses away), and (c) **content-addressed associative recall** (a cue neuron like `"killer"`/`"knife"` jumps directly to its own past activation via `H`-bounded neuron history).

### Variable Lifecycle, Indexing & Pair-Variables
15. **Indexing stacks whose top frame is open:** In `listeners[offset]` (§3.3), when a relation leaves the top stack frame open while fixing a lower frame (e.g., `[#1, X]`), how should Finding check lower frames of an incoming board edge's stack without multiplying per-edge lookup work?
16. **Exact structure and discovery of pair-variables `V(state_a, state_b)`:** Which invariants belong inside a joint pair-variable (`stretch_b / stretch_a`, `dir_b − dir_a`, `X_a == X_b`, phase delta), how is partial error scored when only part of the pair-variable matches, and how does `R52` decide to form one pair-variable rather than two separate single-end variables?
17. **Cross-function Class sharing:** A Class pays best when shared across multiple functions (`"the [Animal] ran"`, `"fed the [Animal]"`). How does Pass 2 detect in O(1) that two independent variable slots in different functions have accumulated the same member set and unify them into one shared Class (`D41`)?
18. **Exact `D13` promotion threshold for live error-fit Classes:** When `c — a — t` logs recurring mismatches `o` and `u` at `p1` (§3.1 Path A), what exact `D13` worth formula compares keeping `p1` fixed vs. promoting `p1` to a Class—including accounting for specific functions (`cot`, `cut`) that would otherwise be created?

---

## Appendix A — Original Variable Foundation (Moved from `algorithm.md`)

The definitions and rules below were originally part of [algorithm.md](../algorithm.md). They form the conceptual foundation for variables in UCAR—open nodes, classes, parameters, binding on the apex, and generalizing across functions—and are superseded/modified where noted by Sections 2–3 above (in particular: flat `-1.0` binding costs in `D12`/`D13`/`D54` are replaced by unified error fit in §2.1, separate `D41`/`D44` machinery is unified in §3.2, and indexing is revised in §3.3).

### D38 — Variables

**A function's body is its relations, and the nodes they name.** Some nodes are fixed, a particular neuron; some are **variables**, nodes where the function is general. A variable is a hole in the graph: it names the position and leaves open what stands in it. What stands in a variable on one occasion is the variable's **value**, and the values of a call's variables are its arguments (`D37`). A variable exists only inside a function, is never fit alone, and promotes no interneuron: what stands in it stays on the apex, bound (`D10`).

> **D38 — Variables.** A variable is an open node: a node of a function that leaves open which neuron stands at
> its position. The machine makes variables, never a neuron (R52): a variable says what is general across several
> functions, which no one activation shows. It is of one of two types, closed in opposite ways:
>
> | Variable | In the dictionary, once | In the call, each time | Closed on |
> |---|---|---|---|
> | a class (D41) | which class, and the class's members | the member that stood, one number | its members: a neuron that is not a member does not fit, and any function may use the class at any node |
> | a parameter (D44) | the node, open | the neuron that stood, one number | nothing: any neuron fits, seen before or not |
>
> **A variable is one node, like any node.** Where the same thing has to stand at two positions, the function says
> so the way it says anything twice: the node is reached again, by a cycle (D15). So a parameter is listed at
> most twice, the second time as the node that closes the cycle, and the fit reads it as many times as the
> cycle runs: `a` after `P` and `P` after `a` is `P a P a …` for as long as it holds. Nothing ties positions but
> the graph.
>
> **A function holds nothing but its nodes and relations**: no branch, no loop but a cycle. What branches is
> which function fires; what loops is the frame; what a variable held is on the apex, bound beside the call
> neuron. On every occasion it is priced as part of the call (D12, D22).

### D41 — Class

> **D41 — Class.** A set of neurons the dictionary holds, its **members**, and nothing else: **one of these
> stands here**. In the dictionary it costs nothing (D13). A function has it at a node as a variable
> (D38); several functions may have one class, and a function may have one class at several nodes, a member
> bound at each. Members stand for one another: two neurons that have stood together where the class is
> used are never both members.
>
> **Its value**, at a node, is the member that stood there, which stays on the apex, bound (D10). Where no
> member stands at a node the class is at, that node's relations did not come true (D22), and the variable does
> not hold there.
>
> **A class is not a neuron.** It is made by generalizing functions that differ at that node (R52). A neuron
> joins it when it stands at the node in an occurrence where the rest of a function using the class holds, and
> leaves when that no longer recurs in the histories (R18). So what is
> learned about a member at one position holds at every other. A class is deleted when no function has it, or when
> it is left with one member, which is an ordinary fixed node.

### D44 — Parameter

> **D44 — Parameter.** An open node of one function that any neuron may fill: **whatever stands here**. Beside
> it the function keeps its **members**, the neurons that have stood there within the window. The list is a
> record and not a condition. It says nothing about what may stand, and it prices nothing (D13).
>
> **Its value** is the neuron that stood at the node. It stays on the apex, bound (D10). Where the node is
> reached again by a cycle and holds something else, the value is the neuron that stood the first time, and the
> relation that reached it again did not come true (D22).
>
> **It is open on its members and closed on where.** Any neuron fits, seen before or not: a thing that comes for
> the first time is the parameter's value the first time, and is a member from then on. It is made by
> generalizing functions that differ at that node (R52).
>
> **Bound from what has happened, expanded at what has not.** When an inferred call is expanded with no argument
> for a parameter (R28), and the node is reached once in frames that have happened and again in frames to come,
> it takes its value from what stood the first time and expands to it the second. That is how a value is carried
> forward in time, and it is the whole of copying.

### R52 — Generalizing

> **R52 — Generalizing.** Two functions are compared as graphs, and the comparison is a fit of one onto the
> other with the names ignored (D15, D31): grown from one relation of each with the same dimension and offset,
> through the nodes the relations share, until every relation of each has landed on one of the other. Where
> that holds, the two have the same shape, and their nodes are paired. What is compared is what each
> interneuron stands for, its expansion to base symbols (D36), since two functions that stand for the same
> shape may hold it through different calls.
>
> For each pair of nodes:
>
> - where both hold the same neuron, the node is fixed;
> - where they differ, the node is a parameter where the two neurons have each stood there with nothing in
>   common but the position (D44), and a class whose members are the two neurons otherwise (D41).
>
> The general function is a new function over base symbols, with those variables at those nodes and the shape's
> relations. It **stands for** every function in the dictionary of its shape that holds, at each node, the
> neuron it holds there or a neuron its variable takes there: the two it was read from, and every other that
> differs from them only at those nodes.
>
> **It is taken where it saves more than the functions it stands for save together.** What each saves is its
> worth, read over the same histories (D57). At one activation the general function covers what one of them
> covers and pays one binding for each variable besides (D13), so it saves less there than they do. It has
> more activations than they have: every occasion one of them held, and every occasion its relations held
> with a neuron at a variable's node that none of them holds there (D47). And it is one entry in the
> dictionary where they are several. Where its worth is higher than their worths together, it joins the
> dictionary and they leave it. Its one entry against their several is in that comparison (D13). Where its
> worth is not higher, it is not made, and they stay (R54).
>
> So a general function that saves nothing at an activation is never taken: one relation for one binding, or
> two relations for two. A class fits only its members (D41), so a function over a class has no occasion the
> functions it stands for do not have, and is taken only where the entries it saves outweigh its bindings.
>
> **The comparison is made when an interneuron fires and the index gives a function of the same shape**
> (D36), over the histories as they then stand. A general function that was not taken is compared again at
> the next such activation. Where the dictionary already holds the general function, it is not made again. A
> function grouped beside it that it stands for is taken like any function, and leaves the dictionary as soon
> as its interneuron fires and the index gives the general function, which already stands for it. The general
> function is held like any function: find reaches it through its open ends (R53), the election takes it
> where it pays (R24), and its worth is read like any function's (D57).
>
> **The pairing runs along the threads.** Two open threads of the same length are paired end-to-end (testing
> forward and reversed orientation); two loops are paired from any bead round the loop, and the pairing that lands
> every relation is taken.

Generalizing needs two functions to start from, each built on something that recurred. After that, a new thing fits the general function directly: any neuron for a parameter, and a member for a class.

### Foundational Variable Mechanics Across the Machine

The remaining variable clauses originally distributed across `algorithm.md`:

- **Call arguments & strength (`D37`, `D40`, `D48`):** A Call carries its **arguments** (bound variables) alongside `covers`. An accepted interneuron is strong when any activation it covers **or binds** is strong.
- **Inhibition — Bound is half covered (`D10`, `D7`, `D24`, `D28`):** An activation standing in a variable of an accepted function is **bound**. The call covers the relations to it; its binding is paid with the call. It stays on the apex, it is heard, and it connects to what follows: a call hides what is fixed and leaves visible what varies. An activation bound in a variable is a neighbor like any other (the neuron that stood, at its own position; which variable it stood in is the call's business, not the neighbor's).
- **Dictionary & indexes (`D56`, `D36`, `R53`):** `FuncDef` holds `open nodes & members` (class ID or parameter + member records, costing nothing), and each class holds `members` (costing nothing). The dictionary is additionally indexed by `(neuron, ?, offset)` / `(?, neuron, offset)` for Finding open-variable relations (`R53`), and by what an interneuron stands for (functions of the same shape) for generalizing (`R52`).
- **Original flat binding cost (`D12`, `D13`, `D22`, `D31`, `D54`, `R22`):** On the apex, a Call originally paid `1` edge per bound variable argument (added into `misses`), while the bound activation itself cost nothing of its own and classes/parameters cost nothing in the dictionary. *(Revised by §2.1's unified error fit.)*
- **Bound neighbor relations (`§5.2`):** A neighbor bound in a variable at a lower level costs nothing in each relation its binding covered, so that relation is marked (holds a node and covers nothing); a relation to it that its binding left open costs like any other.
- **Inference, expansion, match & activation (`R36`, `R28`, `R49`, `R40`):**
  - A recognized Call's arguments stand on the apex, bound, and expand directly to the neuron that stood there (`R28`).
  - An inferred Call brings no arguments, so expansion binds its parameters from what stood at their nodes in frames that have happened and substitutes that value where reached again in frames to come (`R36`, `R28`, `R40`); where not yet observed, a parameter or class expands to its most frequent member (oldest on a tie).
  - In `R49` (Match), a variable is bound from what stands at its node where that has happened (crediting its relations), or charges its relation when nothing stands there.

### Conceptual Notes (Moved from `algorithm-remarks.md`)

- **Memorizing and equalizing are one rule (`D38`):** A fixed node says what neuron stands at an offset; a class says one of its members does; a parameter says the same neuron stands at several positions. Putting a class or parameter where examples differ is anti-unification (Plotkin, Reynolds, 1970)—the fixed nodes that remain are what the examples agreed on.
- **Carrying a value forward is copying (`D44`):** A function with a parameter spanning an earlier frame and a later frame, inferred with no argument and expanded, binds the value from what stood in the earlier frame and places it at the later frame. Nothing in the design copies anything else: `a => a` is a function of one parameter over time.
- **Branching is dispatch (`D38`):** There is no `if` inside a function body. Two situations are two functions, and which one fires is the whole of branching ("if there is a carry, write 1" is a carry function with one outcome and a no-carry function with another; nothing inspects a condition because recognition already did).
- **Attention vs. place-addressed slots (`D38`):** A transformer's attention head does with vectors what a variable slot does with symbols—query as the slot, key as what fits it, value as the binding, softmax picking where the cover picks one. Induction heads ("find the earlier `A`, read what followed it, emit that") implement the same primitive behind in-context learning. Two differences run the other way: attention is content-addressed at any distance whereas UCAR slots are place/offset-addressed, and attention binds softly (weighted sums that can blur) whereas a UCAR variable binds a discrete neuron.
- **Joint combinations of bound variables:** Where an outcome depends on a *combination* of multiple open variables (such as adding two digits in [algorithm-addition.md](../examples/algorithm-addition.md)) rather than each variable independently, separate per-variable apex votes only sum marginal tendencies. Resolving joint combinations requires either conjunctive higher-level Calls or higher-level inference expansion and matching (`R28`/`R49`).
- **Near-duplicate patterns prior to generalization:** In the Static core (Version 2), two patterns differing by one symbol, color, or direction become separate interneurons; Version 3's `shape_index` + `R52` unification is specifically designed to pool these without losing distinguishing bindings.
