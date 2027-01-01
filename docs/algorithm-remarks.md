# UCAR — Theorems and Commentary

Everything here elaborates [algorithm.md](algorithm.md) and none of it is normative. **T** is a theorem: a claim
that follows from the definitions and rules, stated with its argument. Everything else is commentary — why the
design is shaped the way it is, what the alternative would have cost, and worked examples. Items are keyed by
the D, R, or section they belong to, in the order [algorithm.md](algorithm.md) introduces them.

*(Conceptual notes on variables, branching via dispatch, copying via parameters, and attention vs. place-addressed
slots live with the generalization proposal in [proposals/generalization.md](proposals/generalization.md).)*

---

# 1. The Falsifiable Claim

Nothing in UCAR optimizes structure for reward, and nothing structural reads a reward (R34). A recurring situation
acquires reward estimates of its own the moment compression names it with an interneuron (R35, R48). The core
falsifiable claim is therefore a **by-product thesis**:

> **Reward earned and prediction accuracy should improve as compression reduces the apex, with zero reward
> signal entering structure learning.**

The standing metrics to plot together over exposure are **apex edge count and uncovered apex activations per
frame**, **dictionary size (`patterns`) and hierarchy depth (`levels`)**, **domain reward / accuracy**, and the
share of votes cast by learned interneurons (`voters_above_base / voters`).

---

# 2. World & Frame

**On §2 — every structural decision in the frame is made on complete evidence.** Base neighborhoods and lifted
edges are whole the moment the frame's inputs arrive (D7, D55), and nothing structural reads anything about the
future — so no structural step is a bet, nothing is committed early, and nothing is revisited (R1). What later
frames deliver is what stood on the apex afterward and what it earned, recorded into `Observation.rewards` (D25)
and read only when selection chooses for the frame ahead (§8).

**On D8 — events and actions are simultaneous, not sequential.** An action reported on frame `f` ran alongside
that frame's events (having been chosen at frame `f − 1`, R29). Treating an action as a reply appended after the
frame puts it a frame late and breaks every offset measured across events and actions.

**On D35 & R33 — why reward scope is the environment's to give and not the machine's to infer.** An environment
that can name the action channels and span of frames a reward pays is reporting something it already knows, and
there is nothing for the machine to work out. One that cannot is not withholding information — it does not have
it, and no machinery on the machine's side could recover it. So scope is an optional input with a default (every
action channel, over the board window `T`), and the default is an honest statement of ignorance rather than a
separate fallback path: the same arithmetic runs either way, over a wider span and more channels.

---

# 3. The Machine

## 3.1 Spacetime, Edges & Neighborhood Policy

**On D4 & D6 — why base vision is radius 1 and offsets are never rounded.** An earlier design scaled each
neuron's search radius with its span (`span + R`) and compressed distant offsets into logarithmic `2^g` buckets.
Both are gone. Every board edge is born strictly between adjacent base activations (`offset ∈ {-1, 0, +1}^d`,
D4, D6) and lifted **in place** onto the Calls covering its ends without changing its offset (D55). Longer
distances reach the dictionary through lifting and hierarchy alone: a chain of adjacent symbols becomes one Call,
and edges touching its ends connect things many steps apart while keeping every base touch-point offset exact.
Nothing is rounded anywhere, no search radius has to be derived or scanned, and placement loss disappears.

**On D55 — why edges lift in place and absorb internally.** When a Call covers an activation, every remaining
outside active edge touching that activation pushes the Call onto that end's stack in place (keeping its `EdgeId`
and base touch-point `offset`). Because each activation is covered by at most one Call (D24), lifting is strictly
1-to-1 with zero edge forking and zero synthetic shared-activation edges. Any active edge whose **both** ends are
covered by the same Call is immediately absorbed off the board into `Observation.absorbed`: redundant clique
chords (such as `{A, C}` inside an `offset == 0` association `A — B — C`) vanish cleanly instead of cluttering
the board as self-edges, while genuine cycle-closing edges (such as the 4th corner of a hollow square) stay
visible in history for learning `Join` (R50).

**On D5 — why adjacency across channels is not declared.** A conjunction over shared activation dimensions
already says everything a per-channel visibility table would, with nothing to maintain: whichever activation
dimensions a channel spans settles which channels can be adjacent to it. The one visibility table in the machine
is `D50` (kind-by-kind `past` and `future` policy), declared once for the whole machine.

**On D50 — the neighborhood policy, and the two settings in use.** The policy exists because two kinds of world
need different machines:
- In a **program world** where the machine acts step by step, what it did a frame ago is as much context as what
  it saw, so every entry of `past` and `future` is on.
- In a **market or classification world** that pays per channel and does not move because the machine acted, an
  action is no one's neighbor (`past` excludes actions) so no function names an action and actions stay bare on
  the apex; `future` reaches actions alone so every exposure of an action after a situation pools cleanly on the
  holder's `Observation.rewards`, where scoped rewards find it.

The policy is not a second inference mode. Apex infers apex in every setting; the two 3×3 tables only say which
kinds of targets enter `Observation.edges` and `Observation.rewards`.

**On D7 — one compression mechanism across space, time, events, and actions.** There are four combinations only
because two declarations cross: an offset may be spatial (`offset_t == 0`), temporal (`offset_t != 0`), or an
association (`offset == 0`), and a base neuron may be an event or an action. Neither is a separate mechanism.
Because the machine observes its own executed actions on the next frame (D8), an action is a symbol read back
just like a pixel, and a function over actions is learned by the exact same edge counting. **You could not tell
from a function definition which of the four you were holding.** The sole asymmetry lives outside compression:
an action is chosen by reward estimates and an event is only observed (R35).

## 3.2 Board Window, Identity & Activation Strength

**On D9 — why `reach_t` is gone and a single sliding board window governs liveness.** Earlier designs kept a
per-activation `reach_t` to govern board retention, reward span, and voting horizon. That entangled recognition
span with multi-lap survival and caused long-reach Calls from many frames back to collide unpredictably with
fresh activations. Replacing `reach_t` with one declared board window `[-(T-1)..=0] × [0..X) × [0..Y)` unifies
space and time under one liveness rule: a Call stays alive as long as **any** covered position (`lo..=hi`)
intersects the window, while an active board `Edge` prunes once either base touch-point (`base_a` or `base_b`)
scrolls off the window so stale touch-point edges never accumulate between long-running cycles.

**On D11 — translation invariance.** A neuron's identity is its type alone, never where it occurred. The same
shape at two positions is two activations of one neuron: they pool into the same `H` observations, so a shape
learned anywhere is recognized everywhere and held once in the dictionary. If position-specific behavior matters
in a world, nearby landmarks distinguish the positions through hierarchy; the core graph never stores coordinates.

**On D40 — weak and strong, and why both events and actions share the distinction.** The boundary with the world
is identical for events and actions: the machine infers for `f + 1`, and the world reports what ran and what was
seen. Where the world confirms the inference, the activation is strong; where the world is silent in that
dimension, the inference peeks through weakly for one frame; where the world reports another symbol, the
inference is overridden. A weak activation participates in its frame's recognition and may vote once from its
neuron's strong history, but covers nothing, records no rewards, and is never recorded as an outcome: an expected
event that recorded outcomes would mix imagination into reality, and an unexecuted action that recorded outcomes
would learn from a phantom limb. This mirrors efference copy in motor control (von Holst & Mittelstaedt, Sperry,
1950; Wolpert, Ghahramani & Jordan, 1995).

**On D40 — teaching and trying are told apart by nothing.** An action the environment executes as a demonstration
and an action the machine inferred and the environment executed arrive identically on the next frame — strong,
with their reward — and every uncovered activation learns from both alike. Demonstration is not a special mode;
it is simply the environment moving first.

## 3.3 Functions, Relations & Interneurons

**On D15 — why a function is an origin-free thread or pure loop, not a star from one fixed node.** Writing a
pattern as offsets from a distinguished owner node forces arbitrary choices: where fitting starts, which node
counts as origin, and how two owners agree on one arrangement. Writing a function as an origin-free continuous
thread or pure loop of consecutive relations (`rels[i].end_b.top.neuron == rels[i+1].end_a.top.neuron`) removes
all of that:
- Fitting anchors on **any** matched relation along the thread and walks outward in both directions (D31).
- Open threads grow and shrink cleanly at **either** end (`push_front`/`push_back`, `pop_front`/`pop_back`) in
  space and time alike without ever renumbering `phase_id`s or `RelId`s.
- Loops open at **any** failing relation by rotating `rels` and `phases` without renumbering.
- Restricting each function to an unbranched thread or pure loop keeps traversal canonical in any dimension;
  branching shapes (`T`, `E`) and lollipop patterns (`6`, `a b (c d e)+`) compose cleanly over Calls.

**On D34 — why concrete board `Edge`s stay untyped, and why `error < 0.5` has zero free parameters.** A board
`Edge` records only what happened (`offset` and the lifted `ActivationState` stacks on both ends); neurons record
concrete observations, never typed relations. When matching a `FuncRelation` against an edge, the top
`(neuron, phase_id, lap)` gate prevents unrelated functions from colliding, while lower stack differences are
scored symmetrically by union alignment `error ∈ [0.0, 1.0]`. The acceptance cutoff `error < 0.5` is not a tuned
threshold: it comes directly from `D54` (`1 - error > error`, strictly more hit than miss).

**On D34 — why Self-Stripping extends advancing cycles even under cover.** When an advancing cycle Call `C1` (say
a repeating bar or temporal rhythm) is covered by a parent Call `P` mid-streak, freezing `C1` would shatter one
continuous streak into fragments. Allowing `C1`'s own interneuron `F` (and *only* `F`) to strip `C1` and any
ancestors above it off the edge stack lets `C1` keep extending in place inside `P`, expanding `P`'s bounds
`lo..=hi` while keeping `P`'s anchor `pos` fixed so `P`'s reward offsets stay distinct across each step of `C1`.
Because no other function may strip `C1`, unrelated functions stay strictly isolated.

**On D53 & D56 — one interneuron, one function, zero unused entries.** Every function owns one interneuron from
creation (`Create` immediately Fits & Elects it on the standing board, guaranteeing `>= 1` Call). Calls need
only `(neuron_id, phase_id)` — no `FuncId` or `def_idx` — and `listeners` on participating neurons serves as the
single reverse index for both O(1) Finding (`R53`) and `D36` uniqueness checks (no separate global `exact_rels`
table).

## 3.4 Apex, Inhibition & Coverage

**On D49 — why the apex is a wavefront.** Drawing neighborhoods from a single level forced base neurons beneath
a Call to keep speaking alongside it while hiding lower uncovered activations from higher layers. Reading
adjacency and voting from the **apex** — everything uncovered across all heights at once — unifies both
directions in one set: looking back it is the frontier that costs are measured over (D12); looking ahead it is
the situation that records outcomes and votes (D25, R46).

**On D10 — three consequences of having no rest value:**
- **Blank regions cost nothing** — no activation, no edge, no history, no compute.
- **A frame is a set** — variable-size, containing only what happened.
- **Absence discriminates in one direction only** — a function naming a filled disk is measurably wrong on a
  hollow circle because its interior relations fail (`misses`, D54). A hollow-circle function on a filled disk
  simply covers the rim and leaves the interior uncovered at its ordinary edge cost. What separates them is
  coverage (`matches - misses`), not a penalty for unnamed pixels. Whether a `0` pixel is a black symbol or
  silence is the encoder's choice; nothing in UCAR depends on sparsity, it only profits from it.

**On D10 — why a covered activation takes one final reward update.** Suppose situation `S` is followed a frame
later by action `A`. The first few times, `S` is uncovered when `A` arrives, so `S` records `A` with its reward.
Once a function `S → A` forms, its Call covers `S` in the very frame `A` arrives. If coverage blocked outcome
recording on that same frame, `S` would stop learning the instant what followed it was named beside it, freezing
its estimate at its earliest rewards. Giving `S` one last update on the frame of coverage (and stopping afterward)
keeps its outcomes current while handing all subsequent frames to the covering Call.

**On D24 — why 1-Call-per-activation coverage eliminates deadlocks.** Covering one relation of an activation
covers that activation immediately in both space and time (at most one Call per activation). Because two Calls
never share a covered activation, multi-call deadlock chains cannot exist, and no `Refused` / `Blocked` edge
states or union-find machinery are needed.

## 3.5 Costs, Savings & Worth

**On D12 — why the cost holds nothing about the future and nothing about the search.** A function is a claim
about what has happened, never what will follow. Earlier drafts scored forward predictions inside the compression
objective, which mixed two objectives and created unresolved ownership conflicts. Removing forward claims from
the cost leaves a clean graph compressor over the active board; what followed an activation lives exclusively in
`Observation.rewards` (D25) and is never priced structurally (R34). Likewise, strengths, fits, estimates, and
worths are internal search state — expanding an apex Call needs only `covers` / `FuncDef`, never how it was
found.

**On D12 — an uncovered edge is not an error.** A reader used to reconstruction loss expects uncovered edges on
the apex to be penalized as errors. They are not: an uncovered edge simply stands as itself at cost `1`, exactly
as it would with no dictionary at all. The only thing a Call is ever charged for is a relation of its function
that failed (`1.0`) or matched with partial stack error (`error < 0.5`). Leaving something unnamed is free beyond
the coverage forgone.

> **T1 — Unit-edge pricing has no probability terms.** Every active edge costs `1`, every function of `m`
> relations in the dictionary costs `m + 1` (`m` relations plus `1` entry), and names, phases, laps, and indexes
> cost nothing (D13, D56). Nothing about symbol frequency enters a price — no entropy coder, no `log₂` moving
> alphabet sizes, no smoothing, and no boundary corrections. Frequency enters solely through counts over `H`
> observations when evaluating worth (D57).

**On D54 — why strict `matches > misses` applies uniformly everywhere.** Allowing a temporal function to fire on
1 edge out of 2 (`matches == misses`, net savings `0`) lets `a → b → c` steal `a → b` on Frame 2 before Frame 3
reveals whether `c` or `d` arrives. Enforcing strict `matches > misses` everywhere — space, time, open threads,
closed shapes, and advancing cycles alike — ensures every brand-new Call strictly reduces the board's edge cost
(e.g., `a → b → c` waits for `2/2`, 2-relation cycle `x → y → x` waits for 1 full lap `2/2`, and 1-relation cycle
`W — W` fires immediately at `1 > 0`). Once a live Call exists, Self-Stripping extends it one edge at a time
(`1 - error > error`).

**On D57 — why `inside + beside` worth prevents post-Join whipsaw.** On the frame a relation `r` joins function
`F`, none of `F`'s older calls in `H` contain `r` in `Observation.inner` — `r` stood *beside* them in
`Observation.edges` (or `Observation.absorbed`). Counting hits across both `inside` (calls after `r` joined) and
`beside` (calls before `r` joined) ensures `r` keeps its exact pre-join worth on the very next frame instead of
immediately failing `Leave`. Similarly, raw strength counts only observations with `covered_by == None ||
covered_by == Some(F)` so one function cannot treat edges already owned by another function as free support.

**On R4 — why `H` is the only free algorithm parameter.** The alphabet (D1), board window `(T, X, Y, …)` (D9),
neighborhood policy (D50), and action policy (D51) declare the world the machine lives in. Base radius `1` (D4),
exact offsets `{-1, 0, +1}^d` (D6), unit edge cost `1` (D13), and strict majority matching `error < 0.5` /
`matches > misses` (D34, D54) are all fixed by the compression algebra. `H` is the single algorithmic knob: it
sets both structural adaptation speed and reward estimation depth, and both move monotonically with it.

---

# 4–5. Neuron & Observation History

**On D18 — why `H` counts activations, not frames (one denominator, adaptation not forgetting).** A shared frame
window gives a rare neuron almost no evidence while flooding a frequent neuron. Counting each neuron's own `H`
activations gives every neuron the same denominator for worth tests (D57). A neuron that keeps firing sheds old
observations as new ones arrive, so outdated functions lose support and leave (R18). A neuron that falls silent
sheds nothing — it holds its `H` observations and functions intact indefinitely and resumes the moment its
situation returns. Structure is never dropped merely for being old; absence of evidence is never treated as
evidence that a structure died. And because eviction runs only on arrival, nothing sweeps silent neurons per
frame.

**On D18 & D25 — why reward outcomes live inside `Observation.rewards` instead of a separate lifetime table.**
An earlier design kept an unbounded lifetime `connections` table outside `H`, arguing that responsiveness should
come strictly from minting new interneurons while old connections kept exact lifetime means. In practice,
unbounded connections grew without bound, could not adapt when a recurring situation's payoff shifted, and
required separate phase-migration machinery during `Inline-Merge`. Placing `rewards` inside each `Observation`
binds both structure and reward to the same `H` ring with zero decay parameters: old outcomes evict naturally
with old observations, and `Inline-Merge` migrates `holder_phase` alongside `edges` and `inner` in one pass.

**On R1 — why batch activation runs after peer Calls lift their edges.** When two peer Calls (such as adjacent
`#WhiteRow` and `#BlackRow`) are elected in the same recognition wave or `Create` wave, lifting all elected
Calls' edges on both ends *before* writing their `Observation`s guarantees both peers record symmetric lifted
edges to each other, independent of which Call happened to be elected first.

**On R21 — why raw strength takes the larger of the two ends.** Suppose frequent neuron `A` and rare neuron `B`
co-occur in edge `A — B`. `A`'s `H`-ring turns over rapidly and may evict older `A — B` occurrences while `B`'s
`H`-ring still holds all of them. Because neither neuron can fabricate an occurrence that did not happen, each
end's count is a lower bound on true recent co-occurrence; taking `max(count_A, count_B)` recovers the intact
record without widening `H`.

---

# 6. Recognition, Learning & Decommissioning

**On D23 — covering everything is not the goal.** An uncovered activation or edge is still stated faithfully on
the apex at cost `1`. Reading coverage as fidelity turns a pricing question into a correctness one: coverage
only varies cost, never what the board represents.

**On R26 — why there are no level buckets and no Space-before-Time split.** Separating a spatial pass from a
temporal pass forces an artificial boundary that cannot represent mixed spacetime patterns until one pass
finishes, and assigning fixed integer `level` buckets breaks whenever a higher Call joins a lower uncovered
activation. Putting Space, Associations, and Time on one unified active board lets pure compression efficiency
(`matches - misses`) decide whether a pattern compresses spatially, temporally, or diagonally across both — and
recognition runs to a fixed point with zero definition mutations before learning touches what remains.

**On D28 & R24 — why Greedy Election invalidates overlapping fits after each take.** Scoring every fit once
against the initial board and accepting overlapping winners lets a rejected or partial fit claim edges that a
better surviving fit needed. Example (every edge exact, `error = 0`):
- Fit `A` covers 4 edges (`e1..e4`, savings `4`),
- Fit `D` covers 3 edges (`e1, e2, e5`, misses `0` initially, savings `3`),
- Fit `E` covers 2 edges (`e5, e6`, savings `2`).

If `D` kept its stale claim on `e5` after `A` took `e1, e2`, `D` would drop to `1` match / `2` misses (ineligible)
while blocking `E`, leaving `e5, e6` bare (cost `2`). Re-checking invalidated fits after `A` takes `e1..e4` drops
`D` immediately and lets `E` take `e5, e6` (cost `0`). With `Board`'s `FitIndex`, only fits actually touching
covered activations or edges are invalidated and re-assembled — never a full board re-scan.

**On R23 & D24 — earlier-frame coverage commitment.** Once a Call covers an activation on frame `f`, a
higher-savings fit arriving on frame `f + 1` cannot retroactively reclaim that activation. This is a deliberate
trade-off: letting frame `f + 1` undo frame `f`'s coverage would force re-lifting and observation rewrites to
ripple upward through higher Calls that already built on it.

**On R50 — why there is no retroactive `cover_by_join`, and why Cycle-Closing needs two guards.**
- **No retroactive `cover_by_join`:** Mutating recognition's already-activated Calls retroactively would require
  unwinding lifted edges and parent observations across the board. Instead, updating `F.def` refreshes `F`'s
  `listeners`/edge matches immediately so `Create` does not build a duplicate and standing Calls extend cleanly
  onto the newly joined edge.
- **Guard 1 (`offset != 0` on absorbed edges):** Simultaneous `offset == 0` associations (`A, B, C` at one
  spacetime point) form a complete clique; after `A — B — C` covers all three, the absorbed chord `{A, C}` is
  just clique redundancy, not a geometric loop. Forbidding `offset == 0` cycle closure keeps associations flat so
  `D, E, …` keep joining cleanly.
- **Guard 2 (`K >= 3` on absorbed edges):** Prevents a second parallel base touch-point edge between two
  already-joined multi-pixel Calls (like two adjacent bars) from sealing a bogus 2-node closed shape, while
  leaving outside-edge advancing cycles (`W — W` at `K = 1` and `x → y → x` at `K = 2`) completely unrestricted.

**On R54 — why symmetric `Cut-Split` and `Inline-Merge` replace leaf-stealing (and never oscillate).** Legacy
neuron-stealing let one function strip leaves off another, causing thrashing and broken connectivity. Under
`R54`, flat threads and 2-level hierarchies are exact `D13` duals:
- On `A — B — C — D` with `b` occurrences in `H` where interior link `B — C` is absent:
  - Flat `F` (1 entry, 3 relations) costs `4` dictionary edges plus `b` failures/bare edges.
  - Hierarchy `F1(A—B), F2(C—D), F3(F1—F2)` (3 entries, 3 relations) costs `6` dictionary edges (`+2` extra
    entries) and `0` failures when `B — C` is absent.
- At `b = 0`, `Inline-Merge` collapses redundant `F1` into `F3` (flat wins). At `b >= 2`, `Cut-Split` breaks `F`
  at `B — C` (hierarchy wins). At `b = 1`, `2 == 2` is an exact tie and **neither** move fires — guaranteeing
  zero oscillation from either direction.

**On R18 & R38 — why `Leave` checks `used_by`, and why decommissioning scrubs lower stacks.** A dead function
whose constituent neurons keep firing in new arrangements may stop firing Calls of its own; checking `used_by`
of frame-activated neurons catches those non-firing zombie functions as soon as their endpoints' `H` histories
drop below support `2` (or `3` for a sole relation). When an interneuron is retired, decommissioning waits until
its last activation leaves the board window (D9), then scrubs top-level dead relations from parents and strips
the dead `NeuronId` out of **lower** stack positions (`[W, HBar, SubShape] → [W, SubShape]`) so no ghost ID can
cause permanent stack mismatches or collide if IDs are ever reused.

## 6.1 Structural Theorems

> **T2 — Every loop in a frame is bounded, and nothing scales with total run length.** Recognition waves are
> bounded by the finite set of active edges on the board (each elected Call consumes `>= 1` edge and never adds
> edges). Learning `Update` inspects only activated interneurons and `used_by` parents over their `H`-bounded
> histories. `Create` waves consume at least one standing edge per created interneuron. Pruning and
> decommissioning scan only the sliding board window and retired ledger. Every bound follows directly from board
> size, `FuncDef` length, and `H` — nothing grows with frame count.

> **T3 — Multi-call coverage deadlocks are impossible.** Under 1-to-1 coverage (D24), each activation belongs to
> at most one Call, and lifting an edge pushes that Call onto its end in place without duplicating the edge. No
> two Calls can ever hold a cyclic claim over shared activations.

> **T4 — Every accepted Call strictly reduces board edge count and covers at least two activations.** An eligible
> fit requires `matches > misses` (D54), so `matches > 0`, meaning at least one active edge (`error < 0.5`) is
> removed from the board and its two distinct endpoint activations are covered. A Call adds `0` edges of its own
> (outside edges lift in place, internal edges absorb), so accepting any Call strictly lowers the active board's
> edge count.

> **T5 — Depth is paid for in extent and bounded by recurrence within `H`.** A Call of height `h` covers at least
> one child of height `h − 1` plus at least one other activation (T4), so by induction it stands for at least
> `h + 1` distinct base activations. Because every new function requires raw support `>= 3` within `H` (R50), a
> height-`h` Call represents a contiguous spacetime configuration of at least `h + 1` base activations that has
> recurred across `H`.

> **T6 — Recognition resolves inside the frame with zero cross-frame latency.** Every board edge connects active
> nodes already on the board (`Δt ∈ {-1, 0}`), and recognition waves lift edges and elect higher Calls within the
> same frame. A multi-frame Call is recognized on the exact frame its closing activation arrives, and is
> immediately available to record rewards and vote on that frame.

---

# 7–8. Rewards, Inference & Selection

**On R29 — why an action cannot sit at offset 0 for the frame that chose it.** Frame `f`'s events are recognized
before selection chooses frame `f + 1`'s action. When `f + 1` arrives, the executed action fires at `t = f + 1`
(offset `+1` from frame `f`) together with its reward, so the two-frame cycle (infer at `f` → execute & reward
at `f + 1`) requires no extra hold-open frame.

**On R31 & R32 — why every uncovered activation learns what actually happened, and stops after coverage.**
No voter is credited for having voted right or wrong: whatever actually stood on the apex at `f + 1` is recorded
with its reward by every alive uncovered strong activation at `1 <= age <= T`. Stopping outcome writes once an
activation is covered (after its one final update on the coverage frame, D10) ensures that far offsets (`+2, +3,
…`) on a neuron's `Observation.rewards` are taught strictly by futures in which that neuron stayed uncovered —
the exact futures in which it will later be heard — while the covering Call samples the narrower covered
situation.

**On R33 — linear, not exponential.** An exponential decay drops near zero within a few frames, leaving delayed
rewards effectively unattributed — and delayed rewards are the very case multi-frame spans exist for. A linear
fall `reward · (S − d) / S` keeps nonzero credit across the entire span `S` (defaulting to `T`). Unrelated
earlier frames also receive small shares, which average out over exposures and never distort structure (R34).

**On R34 — why reward cannot price structure.** A policy is not a description: compression states what happened,
whereas rewards score which action paid better. Compression reads only `edges`, `absorbed`, and `inner`;
selection reads only `rewards`. Sharing the `H`-bounded `Observation` ring lets both adapt over the same
activity horizon without letting reward bias what patterns exist.

**On R35 — why nothing is wired at birth, and nothing runs unbidden.** Wiring a default action at birth or
emitting a default when no voter speaks creates fake exposures nobody observed and makes a silent machine act
when nothing was asked of it. In UCAR, a dimension with no outcomes outputs nothing: the first action in a novel
situation is the world's lesson, arriving strong with its reward, and from then on voters carry real outcomes.

**On R35 — why a base action's vote is a habit.** An action neuron's `Observation.rewards` record what followed
taking that action, conditioned on nothing else — a habit. It votes like any apex activation and is priced by
reward; when context matters, a function naming the action beside its events covers it and speaks with a sharper
estimate, and when the habit pays on its own, it stays.

**On R46 — why `1 + Jaccard(C, P)` neighbor weighting needs no free parameters and never drops rows.** Before
compression binds a recurring co-occurrence `(A, B)` into a dedicated Call, neuron `A` holds observations from both
`(A, B)` and `(A, C)` in its `H` ring. Weighting each past observation `i` by `w_i = 1 + |C ∩ P_i| / |C ∪ P_i|` over
causal edges (`edge.offset_t <= offset_t - 1`) gives neuron `self` a fixed `1.0` baseline and adds `[0, 1]` from its
live neighborhood overlap:
1. **Zero free parameters:** Self and neighborhood share equal `[0, 1]` scale with no tunable temperature or `beta`.
2. **No zero weights / no shrunk voter evidence:** Every observation retains weight `>= 1.0`, so sparse matches on
   dense graphs (like multi-stock boards with ~20 neighbors per day) never discard history or crush busy voters'
   `sqrt(count)` relative to sparse voters.
3. **Noise resilience on dense graphs:** A single coincidental neighbor match out of 20 adds only `~0.026` (`1.026`
   vs `1.0`), whereas an exact contextual match (`A+B` vs `A+C`) doubles the observation's weight (`2.0` vs `1.0`).
4. **O(matched observations) fast path:** Because the baseline `1.0` sum is already stored in `outcome_index`, only
   historical observations sharing at least one live neighbor edge via `edge_index` need to be visited.

**On R47 — why per-voter `mean |r|` normalization and `sqrt(count) · (1 + height) · recency` weighting replace
share-weighted raw averages.** Two mathematical flaws break naive share-weighted averaging of raw rewards:
1. **Self-muting of avoided actions:** Weighting a voter's estimate of action `a` by `share_a = count_a /
   total_count` conflates *how often the voter picked `a`* with *how much to trust its estimate of `a`*. A smart
   voter that learns to avoid a losing action drives `share_a → 0`, muting its own negative warning until a
   coarser voter hijacks `a`. Weighting by `sqrt(count_a) · (1 + height) · recency` scales smoothly with evidence,
   abstraction level, and recency without self-muting rare negative warnings.
2. **Coarse-magnitude override:** When an older multi-frame Call and a fresh uncovered base activation both vote
   on `f + 1` (un-nested, so `R48` does not silence the base), a coarse voter with large average swings (`±2.4%`)
   can swamp a specific voter's exact smaller-magnitude reward (`±0.5%`). Normalizing each voter's action means
   by its own weighted `mean |r|` in that dimension preserves reward ratios within one voter while preventing
   scale mismatches across voters.

**On R47 — why height is a smooth factor, not a hard override.** Letting a higher Call unconditionally override a
lower activation regardless of estimate lets compression override reward (violating R34): a high Call with a negative
estimate would beat an un-nested voter with a strong positive estimate. Where a Call *does* cover an activation,
`R48` already silences that covered activation; un-nested voters meet via `(1 + height)` alongside evidence and
recency on normalized estimates.

**On R48 — why speaking falls through a covering Call, and when it stops.** A newly created interneuron names a
situation its covered children were already in, so until it accumulates outcomes of its own in a dimension,
falling through to its covered children gives the best estimate available for free. The moment any covering Call
above an activation has recorded outcomes in that dimension for `f + 1`, the covered child is silenced so its
coarser marginal cannot dilute the specific situation the Call was minted to distinguish.

**On R37 — deterministic satisficing exploration without fake observations.** A machine whose best known action
is `>= 0.0` exploits it; only when **every** observed action has a negative combined estimate (`< 0.0`) does
dynamic `R37` select the first untried action in declared alphabet order — without writing fake `0.0`
observations into `History`. That makes runs strictly deterministic and reproducible, and keeps `History` free of
synthetic data. Its trade-off is the ordinary greedy-bandit limit: an action that looks merely acceptable
(`>= 0.0`) is not abandoned to search for a better one, and an environment that wants an action discovered must
make inaction or the wrong action cost something. Because outcomes live inside the `H`-bounded `Observation`
ring, an action that ages out of `H` naturally becomes untried again if every remaining option turns negative.

**On R28, R36, R45 & R49 *(under construction)* — recognition and execution run in opposite directions.**
Recognition composes bottom-up from base edges to Calls; higher-level inference unfolds top-down by expanding an
inferred Call back to base symbols. Placing an inferred Call at its **completion** (`offset_t = b`) rather than
its start lets a voter launch a full program when `b` exceeds the program's length and carry the tail of an
already-running program from any shorter offset — and lets reach compound across hierarchy levels as expansion
steps backward from completion to `f + 1`. *(Open for higher-level plans: deciding how a multi-channel Call
spanning actions in two channels receives per-channel scoped rewards under `R33`.)*

---

# 9. What Is Provable About Compression

The claim the specification can make, and the one it cannot, stated once.

## Provable, per move, on the evidence in hand

Every structural move strictly reduces `D13` edge cost over the population it is evaluated on at the moment it
runs (nothing moves on a tie):

- **Create (`R50`).** Strict. A new 1-relation interneuron costs `2` dictionary edges (`1` relation + `1` entry)
  and is created only at uncovered raw support `>= 3` (`worth = strength - 2 >= 1`), immediately covering its
  standing edge(s) on the board.
- **Join (`R50`).** Strict. Adding a relation costs `1` dictionary edge and `1` failure per call without it, and
  saves `1 - error` per hit; `Join` runs only when `with - without - 1 > 0` over `F`'s `H` calls.
- **Leave (`R18`).** Strict. A relation leaves when `with - without - 1 <= 0` or its raw support drops below `2`
  (or `< 3` for a sole relation), removing an entry that no longer pays its dictionary and miss cost.
- **Cut-Split & Inline-Merge (`R54`).** Strict. `Cut-Split` splits only when interior failure cost strictly
  exceeds the `2` extra dictionary entries (or the link is dead `< 2`); `Inline-Merge` collapses an open child
  only when 100% of its `H` calls are covered by its sole top-level parent (`0` standalone savings `< 1` extra
  entry). Exact ties (`2 == 2`) do not move.
- **Greedy Election (`D28`, `R24`).** Strict. Every accepted Call satisfies `matches > misses` (`D54`) over
  disjoint covered activations (`D24`), so the covered board is strictly shorter in edges than stating the frame
  bare.

## Provable, per frame, against the best available

Greedy Election (`D28`, `R24`) is greedy weighted set cover over the candidate fits offered by `Finding` (`R53`),
with every uncovered edge acting as a unit-cost singleton. Because exact weighted set cover is NP-hard, greedy
selection by highest net savings (`matches - misses`) gives a fast, deterministic per-frame improvement without
requiring a global solver.

## Not provable, and why

- **Across frames.** Every incoming frame adds new base activations and edges and evicts old observations from
  `H`, while reward outcomes sit outside compression (R34). "Total cost falls from frame `f` to frame `f + 1`"
  does not hold for any streaming compressor.
- **Global dictionary optimality across neurons.** Each interneuron evaluates `Join`, `Leave`, `Cut-Split`, and
  `Inline-Merge` over its own `H`-bounded observations (and endpoint `H` histories) rather than over the entire
  run globally.
- **Beyond a local optimum.** Single-move coordinate descent (`Create`, `Join`, `Leave`, `Cut-Split`,
  `Inline-Merge`) stops when no single move improves `D13` cost; it does not search exponentially over arbitrary
  multi-function dictionary rewrites.

## The theorem, as it can be stated

> **T7 — Every structural move (`Create`, `Join`, `Leave`, `Cut-Split`, `Inline-Merge`) is a strict descent on
> `D13` edge cost over the `H`-bounded evidence in hand (with zero movement on ties), and Greedy Election on each
> frame strictly reduces the active board's edge count whenever any Call is accepted.**
