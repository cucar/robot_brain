# Variables, Scaling, and Emergent Hierarchy

A design proposal for [algorithm.md](algorithm.md) on how generalization can emerge directly from UCAR's own compression mechanics—without domain-specific geometry engines or separate generalization rules per data type.

**Status:** Proposed (nothing implemented in `brain/brain-core` yet).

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
3. [Worked Hypothesis: All 2D Grid Lines in Three Levels](#3-worked-hypothesis-all-2d-grid-lines-in-three-levels)
4. [Spec and Code Map](#4-spec-and-code-map)
5. [Implementation Order and Positive/Negative Tests](#5-implementation-order-and-positivenegative-tests)
6. [Open Questions](#6-open-questions)

---

## 1. Motivation

Today's machine in `brain/brain-core` already generalizes **translation** (edges hold direction-only offsets `{-1, 0, +1}^d`, never coordinates) and **length** for 1-bead cycles (a cycle counts `laps` automatically). Everything else is exact:

- A different color (`#1`, `#2`, `#3`) builds a separate function.
- A different step direction (`→`, `↓`, `↗`, `↘`) builds a separate function.
- A sloped line (`→→↗→→↗`) freezes the departure lap (`#14@l2 → #14@l0`), so `end_a != end_b`, `Create` does not birth it as a cycle (`recognition/create.rs:116`), and staircases explode into brittle threads for each run length and run count.
- Corners freeze both arm directions and the first arm's exact departure lap (`#14@l3`, `#14@l5`).
- As measured in [proposal-generalization.md](proposal-generalization.md), flat `-1.0` binding costs in `D13` prevent R52 neuron variables from ever breaking even on 1-relation functions (`1 − 1 = 0`).

An earlier exploration ([algorithm-phases.md](algorithm-phases.md)) solved 2D lines, corners, and curves using specialized 2D digital geometry (Bresenham remainders, a 14-integer digital straight-line reader, a 17-case circular arc reader, and affine frames). While mathematically sound in isolation, that approach embeds a 2D computer-vision engine into UCAR's universal core.

This proposal takes the opposite path: keep UCAR's local graph hierarchy intact and ask **what minimal, domain-independent changes to compression, matching, and lifting allow generalization—including 2D lines, scaling, and shading—to emerge naturally.**

---

## 2. The Six Principles

### 2.1 Variables as Uncompressed Slots (Unified Error Fit)

A board edge connects two activation stacks across a subset of shared activation dimensions (`T, X, Y, …`), with one direction (`-1, 0, +1`) per shared axis. Each stack frame holds `(neuron, phase, lap)`.

Any of those four elements—**neuron, phase, lap, or offset direction**—may be left open as a variable in a `FuncRelation`. Leaving a slot open simply means **that part of the edge is not compressed** when first bound:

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
- **Neuron variables (`X`):** Follow "bound is half covered" ([algorithm.md](algorithm.md#L792-L794)). In `c — X — t` matching `cat`, the absorbed horizontal edges leave the board, `c` and `t` are inhibited, and `a` remains audible on the apex and linked as `bound[X]` on the Call. In a cycle `run(X)` over `red — red — red — red`, **only one** `red` represents the uncompressed binding `X = red` (the other three matched `X` and are compressed/inhibited), while Call `stretch = 4` preserves the multiplicity so parents still distinguish runs of 3, 4, and 10.

---

### 2.3 General Replaces Specific (R52)

Keeping general and specific functions side by side in the dictionary causes two problems:
1. **No dictionary savings:** keeping 4 specific directions *plus* 1 general `run` uses 5 entries instead of 4.
2. **Hierarchy fragmentation:** if exact `#14` wins flat lines while general `run` wins unseen directions/colors, Level-2 functions above them see a mix of `#14` and `run` and fail to pool evidence.

Following [algorithm.md R52](algorithm.md#L990-L997), when a general function's total worth (including saved dictionary entries) beats the combined worth of the specific functions it stands for, **the general function enters the dictionary and the subsumed specific functions leave it**. Higher layers then see one uniform neuron (`run`) with its open bindings flowing upward.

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
   - Immediate effect on staircases: `#14@l1 → #14@l0`, `#14@l2 → #14@l0`, `#14@l3 → #14@l0`, and corners `#14@l3 → #15@l0`, `#14@l5 → #15@l0` all become `end (1/1) → start (0/1)`. Because both ends now play the same boundary role in a repeating staircase, `Create` (`create.rs:116`) can birth a staircase as a **cycle** rather than a chain of fixed-length threads.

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
  - In **`Create`**: prefer self-relations / smaller `|Δ|` among uncovered candidate groups (subject to empirical verification—see Open Question 6).
  - In **`Election`**: use strictly as a **tie-breaker** when net savings are equal—never allow a tiny 1-edge self-cycle to override an already-learned longer pattern with strictly higher net savings (e.g., `l — l` saving `1` must not break `"ball"` saving `3`).

*(Bonus consequence on ordered dimensions: a smooth shading gradient `1 → 2 → 3 → 4` or rising trend `50 → 51 → 52` is simply a 1-bead cycle with constant bucket delta `Δb = +1`, using the same machinery as a spatial run with `Δx = +1`.)*

---

## 3. Worked Hypothesis: All 2D Grid Lines in Three Levels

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

This bears a strong structural resemblance to **continued fractions** (Sturmian word renormalization), where each level compresses the run lengths of the level below. That equivalence is treated here as a **hypothesis to verify**, not a claimed proof (see Open Question 7).

---

## 4. Spec and Code Map

| Area | Spec ([algorithm.md](algorithm.md)) | Code (`brain/brain-core/src/`) |
|---|---|---|
| **Ordered dimensions** | **D1:** Add `ordered: bool` (scalar vs. categorical) to `NeuronDim` | `types.rs`: add `pub ordered: bool` to `NeuronDim` |
| **Open slots & scaling in relations** | **D34, D38:** Allow `FuncRelation` frames to hold variable slots `(neuron/var, phase/var, lap/ratio)`, relative/open `offset`, and optional external `stretch` ratio | `dictionary/func_relation.rs`, `core/offset.rs`: extend `FuncRelation` and `Offset` with variable descriptors & canonical ratios (building on `LAP_LAST` in `types.rs:23`) |
| **Unified error fit** | **D12, D13, D34, D54:** Account unique variable bindings in error fit (traversal-order independent); reuse = `0` error; remove flat `-1.0` binding charge; ban unconstrained leaf parameters | `dictionary/func_relation.rs`, `recognition/fitter.rs`: track per-fit unique bindings across the walk and score matches/misses at the Call level |
| **Upward-flowing Call & Relation state** | **D8, D37, D38:** Formalize the Preservation Invariant and Call state vs. Relation state; store bound args (`X`, `dir`, …) and `stretch` on Call, and per-edge Relation state (`phase`, `lap`, `step`, `r_i`) on lifted edges; keep 1 audible bound neuron on apex per neuron variable | `board/activation.rs`, `board/activation_state.rs`: carry Call bound args & `stretch` on `Activation`, and per-edge Relation state on `ActivationState` |
| **0-lap degenerate matching** | **D31, D34, D55:** Parent relation expecting 1-bead cycle `C(X)` accepts uncovered `X` as `(lap=0, stretch=1)` with exclusive-slot constraint | `recognition/fitter.rs`, `storage/thalamus.rs`: allow 1-bead cycle top-gate & listener lookup to match bare `X` without double-claiming |
| **Continuity priority** | **R50 (`Create`), R24 (`Election`):** Prefer `A == A`, then smaller `|b2 − b1|` on ordered dims in `Create` (tunable/testable) and as tie-breaker in `Election` | `recognition/create.rs`, `recognition/elector.rs`, `recognition/ranked_fit.rs` |
| **Generalization with replacement** | **R52:** Generalize across differing neurons, offsets, or touch-point laps; replace subsumed specifics when total worth wins | New `recognition/generalize.rs` invoked in Pass 2 + wildcard/plane listener buckets in `storage/thalamus.rs` |

---

## 5. Implementation Order and Positive/Negative Tests

Build one invariant at a time. **Every step requires both positive tests (desired generalization works) and negative tests (useful distinctions are not destroyed).**

| Step | What to build | What it proves | Positive & negative tests |
|---|---|---|---|
| **1** | **Ordered dimensions & continuity priority** (`types.rs`, `create.rs`, `ranked_fit.rs`) | Whether local continuity improves dictionary structure without harming categorical domains | **Pos:** white runs form before white–black boundaries; shaded strokes stay grouped. **Neg:** text (`a—b` vs `a—t`) is unaffected; `l—l` never breaks a learned longer word like `"ball"`. |
| **2** | **Internal touch-point ratios & 0-lap matching** (`func_relation.rs`, `fitter.rs`, `create.rs:116`) | Whether scale-independent boundaries emerge and staircases birth as cycles | **Pos:** runs of 2, 3, 4, 5 share `end → start`; bare pixel matches 0-lap `run` on `→→→↗`. **Neg:** one bare pixel cannot satisfy two independent parent slots; unrelated patterns do not collapse via 0-lap over-matching. |
| **3** | **Unified variable bindings & order-independent error fit** (`func_relation.rs`, `fitter.rs`) | Whether generalization emerges purely from compression without flat `-1.0` penalties | **Pos:** `run(X, dir)` fits at 3+ pixels regardless of anchor edge; `any(X, Y, any_off)` is rejected. **Neg:** dangling leaf `A — X` is rejected; reversing walk order produces identical score. |
| **4** | **Upward-flowing Call state & Preservation Invariant** (`activation.rs`, `activation_state.rs`) | Whether uncompressed bindings, `dir`, and `stretch` survive lifting to parents and voting | **Pos:** parents distinguish `run(red, 3)` from `run(red, 4)` and `run(blue, 3)`; bound `X` still votes on apex. **Neg:** internal repeated laps in `red—red—red—red` do not leak 4 duplicate apex votes. |
| **5** | **R52 generalization with replacement** (`recognition/generalize.rs`, `thalamus.rs`) | Whether dictionary converges to general functions without fragmenting higher levels | **Pos:** flat + upright merge into one `run` and retire; corners above them pool cleanly. **Neg:** unrelated functions are not merged just for dictionary savings; lost distinctions remain recoverable. |
| **6** | **External sibling ratios (`1:1`, `p:q`) & Level-3 hierarchy** | Whether uniform slopes, alternating slopes, corners, squares, and rectangles emerge end-to-end | **Pos:** all 8 octants, reversed directions, arbitrary rational slopes (`1/3`, `2/7`, `3/11`), squares, rectangles. **Neg:** curves (`5, 3, 1`) and bent strokes are not falsely equated with straight lines; missing-pixel noise degrades gracefully. |

---

## 6. Open Questions

### Variable Semantics & Error Fit
1. **Per-edge `error < 0.5` gate vs. Call-level binding error:** Today `D34`/`D54` rejects any individual edge with `error >= 0.5`. On `run(X, dir)`, Edge 1 binds both `X` and `dir` (`error = 2/3 >= 0.5`), even though Edge 2+ has `error = 0` and the Call as a whole passes (`1.33 > 0.67`). Should first-time binding error be charged **at the Call level** over $V_{\text{unique}}$ (leaving the per-edge `< 0.5` gate for fixed/reused mismatches only), so traversal order never causes Edge 1 to fail early?
2. **Component weighting (`1/3` heuristic vs. information content):** Splitting an edge equally into `end_a` (`1/3`), `end_b` (`1/3`), and `offset` (`1/3`) is simple, but a neuron `X` (out of 1,000 neurons) carries much more information than a direction `dir` (out of 8) or a relative turn (`+1`/`−1`, 1 bit). Should binding cost $C(v)$ stay a uniform constant/fraction, or scale with the entropy / alphabet size of the variable?
3. **Exact definition of "relative offset" across dimensions:** Coding `turn ∈ {+1, −1}` on a 2D 8-direction ring works cleanly for 2D grids, but how does relative offset generalize to 1D (only `±1`), 3D (26 neighbors), or mixed `(T, X, Y)` spacetime without special-casing 2D rings?

### Upward Flow, Voting & R52 Replacement
4. **How do rewards and voting read non-neuron bound variables (`dir`, `lap`, `turn`)?** By `R34`, structure is priced strictly in compression, never reward. If R52 replaces `flat` (reward `+1`) and `upright` (reward `−1`) with one `run(X, dir)`, `X` is a neuron that can stay audible on the apex—**but `dir` is not a neuron!** How does reward voting distinguish `run(dir = →)` from `run(dir = ↑)` without losing predictive accuracy?
5. **Reversibility of R52 replacement:** If a general function replaces specific functions and later proves too coarse (or a specific specialization recurs heavily enough to pay back its dictionary entry), how does UCAR recover or re-specialize without oscillation?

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
