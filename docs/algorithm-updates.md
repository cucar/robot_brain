# UCAR Algorithm Updates (Resolved Design Decisions & Deferred Spec)

This document records the **7 resolved algorithm/spec design decisions** (now written into [algorithm.md](algorithm.md), ready for code implementation), plus **deferred post-Static features** whose spec definitions come next.

- **Implementation bugs & invariant defects** → [docs/bugs.md](bugs.md)
- **Runtime performance bottlenecks** → [docs/performance.md](performance.md)

---

## 1. Design Decisions (All 7 Resolved & Written into [docs/algorithm.md](algorithm.md))

All 7 items below have been decided and written into [docs/algorithm.md](algorithm.md). Ready for code implementation in `brain/brain-core` and `brain/brain-napi`.

---

### Question 1 — `reach_t`: Keep on Future/Board (`D4`, `D9`, `D25`, `R33`, `R45`), or Drop / Rethink? — **DECIDED**

- **Decision:**
  - **Drop `reach_t` completely** (`D4`, `D9`, `D25`, `R33`, `R45`; old Bug #4 is eliminated).
  - **Declare board window `(T, X, Y, …)` uniformly across all activation dimensions (sliding coordinate shift):**
    - Every activation dimension has a declared board window (`T` for time with **default `T = 10`**, `X, Y` for space), forming `[-(T-1)..=0] × [0..X) × [0..Y)`.
    - Each arriving frame carries a per-axis shift `(Δt, Δx, Δy)`: `Δt = +1` always, while spatial shifts `(Δx, Δy)` default to `0` for static sensors and report the actual shift when a motor action moves a sensor.
    - On each frame, live board coordinates shift by `(-Δt, -Δx, -Δy)`. All relative offsets `b.pos - a.pos ∈ {-1, 0, +1}^d` stay invariant.
    - **Unified Space = Time Call liveness (`D9`):** A Call is active across every position it covers, each at its own phase. Covered positions that shift outside the board window scroll off the board; **a Call stays alive as long as at least one covered position remains inside the board window**, while active edges prune once `base_a` or `base_b` scrolls off the window.
    - **Future reward recording & voting:** Every alive uncovered activation records reward outcomes at `age = 1..=T` and votes on `f + 1` at `offset_t = age + 1` (`0 <= age < T`).
    - **Unscoped reward span (`R33`):** Defaults to `T` (`10`) when `frames` is omitted.
  - **Rename `HistoryRow` → `Observation` (neighborhoods + rewards) & temporary 1-frame base-action voting milestone:**
    - Rename `HistoryRow` to **`Observation`**. A neuron's `History` is an `H`-bounded ring of `Observation`s, each holding its **neighborhood** (`edges`, `absorbed`, `inner` — gated by `past` policy) and its **rewards** (`Observation.rewards`, gated by `future` policy).
    - As a temporary code milestone while proving the Static compression core (matching `main`'s capability), replace separate unbounded `connections`, `infer_board()`, standing inferences (`R45`), inference expansion (`R28`/`R30`), and plan matching (`R49`) with live 1-frame base-action/event voting from `Observation.rewards`. Higher-level interneuron inference and expansion remain part of [docs/algorithm.md](algorithm.md) (marked under construction).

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

### Question 2 — Multiple Un-Nested Voters on the Apex, `R47` Share-Weighting Self-Muting, Coarse-Magnitude Override, & `R37` Deadlock (`A1` + `B6`) — **DECIDED**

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

#### Decision — **DECIDED**
1. **Per-voter reward normalization (`max |r|`):** For each voter `v` and action dimension, let `S_v = max |r|` be the largest single reward magnitude across `v`'s `H` observations in that dimension. Normalize each action's average reward as `e_norm(v, a) = mean(r_{v,a}) / S_v ∈ [-1, +1]`. This preserves reward ratios within one voter, prevents noisy/unrelated voters from being amplified, and stops coarse voters with large swings from drowning out specific voters with smaller exact rewards.
2. **Equal weight per voter (no `share` weighting on action rewards):** Each candidate action's combined estimate is the **unweighted mean** of `e_norm(v, a)` across all voters that have observations for `a` (eliminating share-weighting self-muting). `share` remains for event resolution and tie-breaking.
3. **Dynamic vote-time `R37` exploration (no fake observations written to `History`):**
   - Pick the candidate with the highest combined estimate if it is `>= 0.0`.
   - If **every** candidate has a combined estimate `< 0.0` and any voter still has an untried base action in that dimension, select the first untried base action in declared order.
   - Otherwise (all actions tried by all voters and all `< 0.0`), fall back to `D51` (`LeastBad` or `Nothing`).

---

### Question 3 — `Inline-Merge` (`R54`) Semantics: Bare `child@p_i` History Rows, Live Board Calls, & Reward Migration (`A3a/A3b`) — **DECIDED**

- **Decision:** When `Inline-Merge` splices open-thread child `F1` into sole top-level parent `F3` (note: `F1` must be `!is_cycle`, so cycles are never inline-merged), apply the rename cleanly and immediately everywhere so the merge is seamless:
  1. **`History` (`Observation`) stacks:** Rewrite **both** stacked pairs `[…, F1@p_i, F3@p_F1, …] → […, F3@p_new_i, …]` **and** bare `[…, F1@p_i] → […, F3@p_new_i]` (justified because 100% of `F1`'s `H` calls were covered by `F3`), setting `hist_changed = true` whenever `covered_by` or stacks change (fixing [Bug 6](bugs.md)).
  2. **Live `Board` Calls & active `Edge`s:** Rewrite live `Board` Calls and active `Edge` stacks immediately in place during `Inline-Merge` (absorb live `F1` Calls' `covers` into `F3`, update `F3`'s `phase_id` / `covered_slot` to `mapped_p_i`, and rewrite active `Edge` stacks to match) so `F3` continues matching/extending without a 1-cycle glitch.
  3. **Rewards on `Observation`s:** Remap `holder_phase` (`parent_child_phase → mapped_p_i`) on carried-over/rewritten `Observation` reward outcomes alongside `edges`/`inner` (no separate `connections` table remains per Q1).

---

### Question 4 — Covering an Unfolding Advancing Temporal Cycle Mid-Streak (`A3c` — `D24` / `D54` / `R24`) — **DECIDED**

- **Decision: Option C — Allow covered advancing cycles to keep extending inside their covering parent(s)** so higher-level patterns can recognize developing situations in real time without freezing lower cycles mid-streak:
  1. **Extend under cover:** Remove the `call.covered_by.is_none()` blocker on advancing-cycle extension (`fit_extend_live_call` / Finding Self-Stripping). When a new active edge touches a live advancing cycle Call `#6`'s tip — even if `#6` is covered by an ancestor `#5` in the edge's stack — `#6` may still extend onto the new activation.
  2. **Propagate upward through ancestors:** When `#6` extends onto a new activation while covered by `#5` (and any higher ancestors), `#6` covers the new activation (updating `covers`, `phase_id`, `lap`, `step`, `stretch`, and its bounds `lo..=hi`), each covering ancestor's bounds `lo..=hi` expand to include the new position (preserving board-window liveness from Q1/Q5), and new outside edges touching the newly covered activation lift through `#6` up onto `#5` (carrying `#6`'s updated exit `(phase_id, lap)` underneath `#5` so `#5` can extend onto whatever follows `#6`).
  3. **Preserve ancestor reward offsets:** While `#6` extends inside `#5`, `#5` keeps its anchor `pos` where its bead phase `p_#6` matched (only expanding its bounds `lo..=hi`), so `#5`'s reward recording/voting keeps distinct `age` offsets (`+1`, `+2`, …) across each step of `#6`.

---

### Question 5 — Board Retention Span (`D9`) vs. Multi-Lap Temporal Streaks (`B2`) — **DECIDED**

- **Decision:** Resolved by **Q1** — drop `reach_t` and use the declared board window `(T, X, Y, …)` (default `T = 10`) with per-frame coordinate shift `(-Δt, -Δx, -Δy)` and unified Space = Time Call liveness:
  - A Call stays alive on the board as long as **at least one covered position remains inside the board window** `[-(T-1)..=0] × [0..X) × [0..Y)` (even as earlier covered constituents or old laps scroll off).
  - Active edges stay alive while their base touch-point (`base_a` and `base_b`) remains inside the board window (and prune once either base scrolls off so stale edges do not accumulate between parallel long cycles), keeping multi-lap streaks like `KGC` (`7-bar → 5-bar`) linked cleanly at the frontier whenever the gap fits inside `T`.

---

### Question 6 — Multi-Channel Space = Time Priority (`B1` — `R26` / `R50` on `KGC+GLD`) — **DECIDED**

- **Decision: Option A — Keep strictly unified Space = Time (`R26` unchanged; no special priority for `offset_t == 0`).**
  - Pure compression efficiency decides whether a channel compresses temporally first or associates across channels first, preserving full Space = Time symmetry and avoiding combinatorial pairing of independent channels.
  - Cross-channel alignment over per-channel cycles will be re-evaluated empirically once the resolved Q1–Q5 changes and [docs/bugs.md](bugs.md) fixes land.

---

### Question 7 — `infer` (`R36`) Semantics for Calls Created or Extended After Their Latest Frame (`B4`) — **DECIDED (Eliminated)**

- **Decision:** **Eliminated by Q1's `Observation`-based live voting decision.** Because voters read reward outcomes directly from their neuron's `History` (`H` `Observation`s) at selection time instead of freezing age-0 snapshots in `infer_board()` (`R36`/`R45`), `Activation.inferences`, `infer_board()`, and old Bug #7 are removed completely. *(Revisit only if/when standing multi-frame inferences are added back in §2.)*

- **The spec gap:** `algorithm.md:1553` says `infer` runs **at age 0, and only then** (`connect.rs:343` implements this literally as `(a.pos[0] as FrameNumber) == fno`). The spec is currently **silent** on what happens if a Call is created or extended during frame `fno` whose latest covered activation stands at `fno - 1` (age 1 at creation/extension):
  - Currently, `infer_board()` skips it completely: brand-new `fno - 1` Calls get empty `inferences`, and extended `fno - 1` Calls keep stale `inferences` read under their *previous* `phase_id`, now offset from their *new* `pos[0]`.
  - Meanwhile, `connect_board()` (`connect.rs:165`) already treats `fno - tip_f == 1` as `age = 1` and writes connections at `offset_t = +1` on frame `fno`.
- **Decision needed:**
  - Confirm whether `algorithm.md` `R36` / §7.2 should specify: *"Every activation reads its connections once when it is created (or when a live Call extends to a new `phase_id`), regardless of whether its latest covered activation stands at `fno` or an earlier frame."* (If yes, implement via `needs_infer: bool` as tracked in [docs/bugs.md](bugs.md) Bug #7.)

---

## 2. Deferred Features (Post-Static Core)

Held until the Static core bugs ([docs/bugs.md](bugs.md)), Open Design Questions (§1 above), and learning performance bottlenecks ([docs/performance.md](performance.md)) are resolved:

1. **Non-Static Relations (`Scaling`, `Periodic`) & Variable Refactoring (`R52` / `D38`):**
   - `Periodic` relations may reduce cleanly to static relations on cycles + a **lap variable** (`any lap` on `phase_id`), avoiding separate periodic machinery altogether.
   - `Scaling` (spatial proportion `proportion ∈ [0, 1]` with `|obs - want|` error + L1 median geometric cartoonization) may likewise unify with neuron/lap/phase variables under one **variable refactoring** mechanism rather than ad-hoc relation types.
   - Until then, `RelStackFrame` stays strictly `Static { neuron, phase_id, lap }` (and `EdgeStackFrame` keeps `proportion: Option<f32>` ready for future use).
2. **Multi-Level Spatial Expansion (`R28`) with Touch-Point Offsets:**
   - Currently `expansion.rs` adds direction-only `{-1, 0, +1}` touch-point offsets directly onto child Call positions (exact for 1D time-only streams, off for multi-level 2D/3D spatial shapes). Revisit once multi-level spatial expansion is needed.
3. **Standing Inferences, Multi-Frame Program Launching, & Inference Expansion (`R28`, `R36`, `R45`, `R49`):**
   - Deferred in favor of direct 1-frame-ahead base-action inference backed by `Observation` rewards (see Q1 decision above) until the Static compression core is proven.
