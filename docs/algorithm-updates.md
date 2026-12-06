# UCAR Algorithm Updates (Open Design Questions & Deferred Spec)

This document tracks **open algorithm/spec design questions** that must be decided and written into [algorithm.md](algorithm.md) before changing rules in code, plus **deferred post-Static features** whose spec definitions come next.

- **Implementation bugs & invariant defects** → [docs/bugs.md](bugs.md)
- **Runtime performance bottlenecks** → [docs/performance.md](performance.md)

---

## 1. Open Design Questions to Resolve (Full Details)

No code should be changed for any of the 7 items below until each design rule is explicitly decided and written into [docs/algorithm.md](algorithm.md).

---

### Question 1 — `reach_t`: Keep on Future/Board (`D4`, `D9`, `D25`, `R33`, `R45`), or Drop / Rethink?

- **What was already removed:** Recognition reach (`D4`, `D6`, `D55`). Base activations only spawn radius-1 edges (`offset ∈ {-1, 0, +1}^d`), and Calls above the base never scan the board out to a radius — they only see active edges lifted in place onto them from their covered children.
- **Why `reach_t` is still in `algorithm.md` and the code** (`algorithm.md` D4 lines 367–371):
  1. **Future connections (`D25`, `R31` — `connect.rs:165`):** Every open activation connects to the apex for `age = 1..=reach_t` frames forward (at offsets `+1, +2, …, +reach_t`). This is how:
     - a Call that fires once per multi-frame cycle (like `#7` firing at Bar 2 in `six-bar-lap`) can directly connect to and predict Bars 3, 4, 5, 6, 1, 2 at offsets `+1..+6`, and
     - an activation can launch a multi-frame future program (`R36`, `algorithm.md:1759-1762`) whose completion stands `b` frames ahead.
  2. **Standing inferences (`R45`, `R46` — `selection.rs:64`):** An activation's inferences remain open and eligible to vote while `(a.pos[0] as FrameNumber) + a.reach_t >= ahead`.
  3. **Unscoped reward span (`R33` — `connect.rs:116`):** When a reward omits `frames`, the default span is `max_reach_t`.
  4. **Board retention / pruning (`D9` — `brain.rs:293-302`):** Old frames are pruned once older than `keep_from = fno - max_reach_t.max(span_s) - 1`.
- **Why this question is central:** `reach_t` is directly entangled with multiple temporal problems:
  - In **Question 2** (`six-bar-lap` Bar 6, `KGC` Bar 12, `KGC+GLD` Frame 116), a long-`reach_t` Call standing several frames in the past (`age = 3..9`, voting at offset `+4..+10`) collides with a fresh uncovered base event (`age = 0`, voting at offset `+1`).
  - In **Question 5** (`D9` board pruning vs. multi-lap streaks), capping an advancing cycle's `reach_t` to 1 lap causes `D9` to prune a finished multi-lap streak before the next multi-lap streak completes.
  - In **[docs/bugs.md](bugs.md) Bug #4** (`B3`), `cover_new_call` miscomputes `reach_t` from children's tip frames `c.pos[0]` instead of `c.lo[0]..=c.hi[0]`.
- **Decision needed:**
  - **Option A:** Keep `reach_t` on Future Connections (`D25`), Standing Inferences (`R45`), Unscoped Rewards (`R33`), and Board Span (`D9`) as currently specified in `algorithm.md` (and fix Bug #4 so `reach_t` uses `lo[0]..=hi[0]`).
  - **Option B:** Drop or redefine `reach_t` on connections and/or board retention (e.g., connecting only at `+1`, or separating board retention from connection reach). Note that dropping multi-frame connection reach would break `R36` multi-frame program launching and prevent any non-stepping Call from predicting past `+1` unless every pattern flattens into a 1-frame-per-step advancing cycle.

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

2. **Single-channel `KGC` (`--mode one --laps 30`), Frame 359 (Bar 11), choosing for Bar 12 (`+1.02%`, `own`):**
   - Two un-nested voters:
     - **Specific Call `#15`:** `out` (`4` exposures, `-1.02`), `own` (`1` exposure, `0.00` — wired by `R37` exploration).
     - **Uncovered up event of Bar 11:** `out` (`110` exposures, `+1.28`), `own` (`3` exposures, `-2.45`).
   - **Result:** Machine chooses `out` at estimate `+0.244` and pays `-1.02%`. Every lap from cycle 15 to 30 scores `11/12` (`RRRRRRRRRRWR`), missing this same action repeatedly.
   - **Critical check:** Even **unweighted** averaging STILL picks the wrong action here (`out = (-1.02 + 1.28)/2 = +0.13` vs. `own = (0.00 - 2.45)/2 = -1.225`), proving that simply dropping `share` weights does **not** solve the underlying problem.

3. **Multi-channel `KGC+GLD` (`--mode two --laps 10`), Frame 116 (and GLD Bars 6 & 9):**
   - At Frame 116: GLD's uncovered up event votes `own` at `+1.99` with share `0.773`; the two other voters vote `own` at `-0.71` and `-0.74`. `own` wins at `+0.539` and pays `-0.69`.
   - Same structural failure occurs whenever a specific voter knows a small-magnitude reward (e.g., `+0.05%` vs. `-0.05%`) or wires an `R37` untried trial at `0.00%` while an uncovered coarse voter has a large-magnitude opposing marginal (e.g., `+0.40%` / `-1.34%`): averaging permanently deadlocks `R37` and lets the coarse marginal swamp the specific voter.

#### The Two Distinct Mathematical Flaws in `R47` / `R37`
1. **Self-muting of avoided actions in `R47`:** Weighting a voter's estimate of candidate `b` by `share_b = s_b / total_s` conflates *how often the voter chose `b`* with *how much to trust the voter's estimate of `b`*. Because a smart voter **avoids** a losing action `b`, `s_b` stays small while `total_s` grows, driving `share_b → 0` and silencing its negative warning until a coarse voter with high share on `b` hijacks `b`.
2. **Coarse-magnitude override & `R37` exploration deadlock:** Whenever an older multi-frame Call and a newer uncovered base/inner activation both vote on `f + 1` (not nested in a `covered_by` chain, so `R48` does not silence the base/inner activation), **any** linear average (share-weighted OR unweighted) allows:
   - a coarse voter's large-magnitude marginal (`+2.25%` or `-2.45%`) to override a specific voter's exact smaller-magnitude reward (`±1.00%` or `±0.05%`), and
   - a coarse voter's negative marginal (`-2.45%`) to pull a specific voter's `R37` untried trial (`0.00%`) below the negative consensus on the losing action, permanently blocking exploration.

#### Decision Needed
This is a **spec-level design choice** in `R46` / `R47` / `R48` / `R37` (do not silently hack `selection.rs`):
- **Direction A (Compression/Coverage side):** Should periodic patterns flatten into a single stepping cycle so the Call covers the base activation on every frame and only 1 voter stands on the apex? *(Helps `six-bar-lap`, but does NOT eliminate un-nested multi-voter collisions in general multi-channel or partial-fit worlds like `KGC` and `KGC+GLD`.)*
- **Direction B (Fix `R47` voting rule):** How should `R47` combine estimates across voters without self-muting avoided actions, without letting a coarse marginal swamp a sharp specific estimate, and without introducing arbitrary rank/threshold constants (`R4`)?
- **Direction C (Protect `R37` exploration):** When a voter has wired an untried action (`0.00%` at `strength = 1` via `R37`) because its known action turned negative, how should `R47` prevent another voter's negative marginal from permanently preventing that trial from ever running once?

---

### Question 3 — `Inline-Merge` (`R54`) Semantics: Bare `child@p_i` History Rows, Live Board Calls, & Connection Migration (`A3a/A3b`)

#### What Actually Happens at Frame 782 of 150-Lap `six-bar-lap` (Baseline Build)
- At Frame 782 (determined by `H = 256`; with `H = 128` it happens at Frame 398), `Inline-Merge` (`R54`, `recognize.rs:792-1034`) satisfies all 4 spec conditions (`algorithm.md:1341-1348`): `#4` (`1 → 0`, open thread) has 100% of its `H` calls covered by sole top-level parent `#6` (`#4 → #4`).
- `Inline-Merge` splices `#4` into `#6`, turning `#6` into the 2-relation advancing cycle `1 → 0 ; 0 → 1`, and queues `#4` for decommissioning (`R38`).
- At Frame 783, `#6` immediately loses `0 → 1` and collapses into thread `1 → 0`. 15 wrong actions follow in frames 787–816; `#8` forms at frame 804; last 10 laps recover to `59/60`.

#### Three Spec Gaps Exposed by `Inline-Merge`
1. **Bare `[..., child@p_i]` history rows:** `algorithm.md:1350` specifies rewriting `[…, F1@p_i, F3@p_F1, …] → […, F3@p_new_i, …]`. `rewrite_snap_stack_inline` (`neuron.rs:737-761`) implements exactly that pair-collapse. The spec says **nothing** about base-neuron history rows that hold bare `[base, child@p_i]` without `parent` on top (captured before `parent` lifted onto `child`, or on an edge whose other end hadn't lifted yet).
   - If left untouched, `reap()` later calls `forget_neuron(child)` and strips/deletes those edges.
   - Rewriting them to `[base, parent@mapped_p_i]` conflicts with `algorithm.md:1080` (*"never fabricate observations that did not occur"*), since `parent` had not stood on that row at the time.
   - **Spec needs one explicit sentence:** Should bare `[..., child@p_i]` rows be (a) stripped/left for `R38` `forget_neuron`, (b) rewritten to `[..., parent@mapped_p_i]` (justified because 100% of `child`'s `H` calls were covered by `parent`), or (c) prevented earlier when `append_live_edge` lifts them?
2. **Live Calls on the Board during `Inline-Merge`:** `algorithm.md` currently says nothing about live `Activation`s and active `Edge` stacks sitting on the `Board` when `Inline-Merge` mutates `parent.defs` in place.
   - **Options:** (a) Rewrite live board `Activation`s and active `Edge` stacks in `Board::rewrite_inline_merge`, (b) defer `Inline-Merge` until `child` has no live activations on the board (mirroring `R38` `reap()`), or (c) let live board calls mismatch/age off for one cycle.
3. **Migrating `connections` (`D25`) across `Inline-Merge`:** `Inline-Merge` replaces `parent_child_phase` on `parent` with newly allocated `PhaseId`s (`mapped_p_i`), but `algorithm.md` does not specify what happens to `parent.connections` keyed by `holder_phase = parent_child_phase` or higher neurons' connections targeting `(parent, parent_child_phase)`. Without a migration rule, all reward history learned on `parent` under `parent_child_phase` is silently orphaned.

---

### Question 4 — Covering an Unfolding Advancing Temporal Cycle Mid-Streak (`A3c` — `D24` / `D54` / `R24`)

- **The Space vs. Time causality asymmetry:**
  - In **Space**, a 5-pixel `HBar` arrives completely in one frame, so `fit_advancing_cycle` walks all 5 pixels in Pass 1 *before* `Square` tries to cover `HBar`.
  - In **Time**, an advancing cycle unfolds one frame at a time. When `#6` becomes the 2-relation advancing cycle `1 → 0 ; 0 → 1`, strict `D54` (`matches > misses`) fires `#6` on **Bar 1** (`1, 0, 1`: `2 > 0`) — one frame *before* the 4-bar streak finishes on **Bar 2** (`0`).
  - Because `#5` (`0 → 1 → #6`) touches `#6` at `#6`'s *entry* (`1` at Bar 5), `#5` immediately covers `#6` on Bar 1 (`covered_by = Some(#5)`).
  - Because `fit_extend_live_call` (`election.rs:487`) requires `call.covered_by.is_none()`, covering `#6` **freezes `#6` mid-streak**! On Bar 2 (`0`), `#6` cannot extend, Bar 2 is orphaned outside both `#6` and `#5`, and `#5`'s tip and learned action offsets shift by 1 frame.
- **Current spec stance:** `algorithm.md:771` states *"A call is inhibited where a parent call covers it, identically to a base activation."*
- **Decision needed:**
  - **Option A (Keep current spec):** Parents may cover an advancing cycle as soon as `D54` passes; accept that any cycle covered at its entry freezes there.
  - **Option B (Explicit causal completion rule in `algorithm.md`):** Formally specify in `D28`/`D54` that an advancing temporal cycle Call is **open** while its tip stands at `frame_no` (still eligible to extend) and only becomes eligible to be covered by a parent once a frame passes without extending it (proving the streak ended). *(Requires cleanly specifying Question 7 for `fno - 1` calls and Wave-0 probing in Pass 1.)*
  - **Option C (Allow covered advancing cycle to continue extending inside its parent):** Complex — would mutate an already-covered child's `pos`/`stretch`/`lo`/`hi` inside a parent Call.

---

### Question 5 — Board Retention Span (`D9`) vs. Multi-Lap Temporal Streaks (`B2`)

- **The problem:** Under `D4` and `D9` (`algorithm.md:283-290, 369-371`), an advancing cycle's `reach_t` is capped at 1 lap (e.g., `reach_t = 3` for `KGC`'s `D ↔ U` cycle `#4`), and the board prunes everything older than `fno - max_reach_t.max(span_s) - 1`.
  - When a temporal stream alternates multi-lap streaks longer than 1 lap (e.g., `KGC`'s 7-frame `UDUDUDU` followed by a 5-frame `UDUDU`), by the time streak #2 finishes, streak #1's tip is already older than `S = 3` and has been pruned off the board.
- **Separate plain coding bugs already tracked in [docs/bugs.md](bugs.md):** `prune_before` killing active edges on dead `base_a`/`base_b` even while `top_a`/`top_b` are alive (Bug #6), and `create_pass_2b` sealing `#4(lap=3) → #4(lap=0)` into a dead-end 1-bead self-cycle (Bug #3).
- **Decision needed:**
  - **Option A:** Keep `D9` strictly tied to `max_reach_t` capped at 1 lap (accepting that streaks longer than `S` cannot directly link across consecutive streaks unless intermediate functions grow `S`).
  - **Option B:** Let board retention span `S` (`D9`) track the longest *actual* temporal span (`hi[0] - lo[0] + 1`) of any living Call on the board, while keeping `reach_t` for *connections* (`D25`) capped at 1 lap.

---

### Question 6 — Multi-Channel Space = Time Priority (`B1` — `R26` / `R50` on `KGC+GLD`)

- **Empirical contrast:**
  - **Old Space-before-Time build** ([docs/benchmarks/output/kgc-gld.out](benchmarks/output/kgc-gld.out) in previous commit): built the 4 same-frame `(KGC, GLD)` combination calls (`offset = 0`) first (`111111111111` from Cycle 2 onward), turning 2 channels into 1 synchronized stream of 4 symbols → reached **100% on both KGC and GLD from Cycle 5** (`KGC 107/118`, `GLD 106/118`).
  - **Current Unified Space=Time build** (`algorithm.md:1226`, `R26`): `GLD↓ → GLD↓[+1]` hits strength 3 on Frame 5 (one frame before `KGC↑ + GLD↓[0]` hits strength 3 on Frame 6). Under 1-call exclusive coverage (`D24`), `GLD`'s temporal cycle (`f8`) claims `GLD↓` and `KGC`'s `D↔U` (`f9`) claims `KGC`, producing **zero** same-frame combinations (`000000000000` on all 10 cycles), 14 cross-channel temporal functions, and stalling at `KGC 94/118`, `GLD 93/118` (never reaching sustained 100%). The same lack of same-frame channel sync also affects `three-stocks`, `four-stocks`, and `three-stocks-5-laps`.
- **Decision needed:**
  - **Option A (Keep strictly unified Space = Time):** Keep `R26` as written (no priority for `offset_t == 0`), accepting that multi-channel streams with single-channel streaks compress per-channel temporal cycles first and align them hierarchically via lifted cross-channel edges (depends heavily on resolving Questions 2, 4, and 5).
  - **Option B (Prioritize simultaneous `offset_t == 0` over temporal `offset_t != 0` on the unified board):** Keep the single unified `Board` (no `level` buckets, no `inside: bool` shadow maps), but settle simultaneous (`offset_t == 0`, spatial + cross-channel associations) fits/creations before temporal (`offset_t != 0`) ones within each frame. That restores same-frame `(KGC, GLD)` combinations while keeping all of the new `Edge`/stack/1-call architecture intact.

---

### Question 7 — `infer` (`R36`) Semantics for Calls Created or Extended After Their Latest Frame (`B4`)

- **The spec gap:** `algorithm.md:1553` says `infer` runs **at age 0, and only then** (`connect.rs:343` implements this literally as `(a.pos[0] as FrameNumber) == fno`). The spec is currently **silent** on what happens if a Call is created or extended during frame `fno` whose latest covered activation stands at `fno - 1` (age 1 at creation/extension):
  - Currently, `infer_board()` skips it completely: brand-new `fno - 1` Calls get empty `inferences`, and extended `fno - 1` Calls keep stale `inferences` read under their *previous* `phase_id`, now offset from their *new* `pos[0]`.
  - Meanwhile, `connect_board()` (`connect.rs:165`) already treats `fno - tip_f == 1` as `age = 1` and writes connections at `offset_t = +1` on frame `fno`.
- **Decision needed:**
  - Confirm whether `algorithm.md` `R36` / §7.2 should specify: *"Every activation reads its connections once when it is created (or when a live Call extends to a new `phase_id`), regardless of whether its latest covered activation stands at `fno` or an earlier frame."* (If yes, implement via `needs_infer: bool` as tracked in [docs/bugs.md](bugs.md) Bug #7.)

---

## 2. Deferred Features (Post-Static Core)

Held until the Static core bugs ([docs/bugs.md](bugs.md)), Open Design Questions (§1 above), and Pass 2 performance bottlenecks ([docs/performance.md](performance.md)) are resolved:

1. **Non-Static Relations (`Scaling`, `Periodic`) & Variable Refactoring (`R52` / `D38`):**
   - `Periodic` relations may reduce cleanly to static relations on cycles + a **lap variable** (`any lap` on `phase_id`), avoiding separate periodic machinery altogether.
   - `Scaling` (spatial proportion `proportion ∈ [0, 1]` with `|obs - want|` error + L1 median geometric cartoonization) may likewise unify with neuron/lap/phase variables under one **variable refactoring** mechanism rather than ad-hoc relation types.
   - Until then, `RelStackFrame` stays strictly `Static { neuron, phase_id, lap }` (and `EdgeStackFrame` keeps `proportion: Option<f32>` ready for future use).
2. **Multi-Level Spatial Expansion (`R28`) with Touch-Point Offsets:**
   - Currently `expansion.rs` adds direction-only `{-1, 0, +1}` touch-point offsets directly onto child Call positions (exact for 1D time-only streams, off for multi-level 2D/3D spatial shapes). Revisit once multi-level spatial expansion is needed.
