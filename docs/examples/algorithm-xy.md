# An alternating pair

A worked case for [algorithm.md](../algorithm.md): how `x, y, x, y, …` is seen by the two neurons in it, the
origin-free thread that becomes a 2-bead advancing cycle, how 1-call temporal coverage and the Self-Stripping Rule
extend a single Call lap after lap, and how strict `D54` (`matches > misses`) works after a break. Nothing here
is normative.

---

# 1. The stream

One channel, `letters`, laid out over time alone (D1). Each adjacent pair of frames spawns one canonical board
`Edge` oriented past → future (`offset_t = +1`, D6): `x` at frame 1 and `y` at frame 2 share the board `Edge`
`[x1] —(+1)— [y1]`, recorded in both neurons' `HistoryRow.edges` (D18: `y1` records it on frame 2; `x1`'s live row
appends it when frame 2 arrives).

The stream runs `x, y, x, y, …` for a stretch, then falls silent for longer than the board span `S`, then runs
`a, b, a, b, …`, then `m, n, m, n, …`, and so on. An activation stands on the board through `f + S` (D9): with
only base neurons and 2-relation cycles, the board holds the current frame and the two frames before it.

# 2. What the letters build

**Frames 1–5 (counting up to strength 3).**
- Frame 1 (`x1`): bare `x1` activates (`HistoryRow` written).
- Frame 2 (`y1`): edge `[x1] —(+1)— [y1]` spawns; `x —(+1)— y` has strength 1.
- Frame 3 (`x2`): edge `[y1] —(+1)— [x2]` spawns; `y —(+1)— x` has strength 1.
- Frame 4 (`y2`): `x —(+1)— y` reaches strength 2 (`worth = 2 - 2 = 0`; nothing built, D57).
- Frame 5 (`x3`): `y —(+1)— x` reaches strength 2 (`worth = 0`; nothing built).

**Frame 6 — The first function (`XY`) is created and immediately elected.**
At frame 6 (`y3`), `x —(+1)— y` reaches **strength 3** (`worth = 3 - 2 = +1`, R50).
In learning (`Create`):
- The machine allocates interneuron **`XY`** (`R16`), owning `FuncDef { rels: [x —(+1)— y], phases: [p0(x), p1(y)],
  is_cycle: false }`, and registers `listeners` and `used_by` (D56).
- `XY` is **immediately Fit & Elected** on the active board (`1 > 0`, strict D54): Call **`C1`** covers `x3` and
  `y3` **immediately (1-call-per-activation, Time = Space, D24)**!
- The matched edge `[x3] — [y3]` leaves the board. The outside edge `[y2] — [x3]` is **lifted in place** onto
  `C1`: `[y2] — [x3, C1(XY, p0, lap=0)]` (D55).
- `C1` activates, writing its `HistoryRow` (`inner = [(rel0, 1.0)]`).

**Frames 7–9 — Closing the cycle through the edge stack (Self-Stripping).**
- **Frame 7 (`x4`):** Because `y3` is already covered by `C1`, the new edge touching `y3` carries `C1` at the top
  of `end_a`: **`[y3, C1(XY, p1, lap=0)] —(+1)— [x4]`**. `C1`'s live `HistoryRow.edges` appends this outside edge
  (D18).
  - In learning (`Update` — `Join`), `XY` inspects `C1`'s outside edge touching `phases.back() = p1(y)` and applies
    the **Self-Stripping Rule (D34)**—stripping `C1` off `end_a` to expose `[y3] —(+1)— [x4]`.
  - `XY` has only 1 call so far (`with = 1, without = 0` → `gain = 1 - 0 - 1 = 0`, not `> 0`), so it waits.
  - In learning (`Create`), the lifted standing edge `XY — x` has strength only `1 < 3`, so no spurious parent is
    created.
- **Frame 8 (`y4`):** `[x4] —(+1)— [y4]` matches `XY` in recognition (`1 > 0`) → **Call `C2`** covers `x4` and `y4`,
  activating with `inner = [(rel0, 1.0)]`.
- **Frame 9 (`x5`):** New edge `[y4, C2(XY, p1, lap=0)] —(+1)— [x5]` appends to `C2`'s live `HistoryRow.edges`.
  - In learning (`Update` — `Join`), `XY` strips its own Call off `end_a` across its 2 calls (`C1` and `C2`): both
    held `y —(+1)— x` beside `p1(y)` (`with = 2, without = 0` → **`gain = 2 - 0 - 1 = +1 > 0`**)!
  - Because the far end (`x`) matches `phases.front() = p0(x)` across an **outside** edge (Guard 2 only restricts
    absorbed internal edges, R50), `y —(+1)— x` joins `XY` and closes it into a **pure 2-bead advancing cycle**:
    `FuncDef { rels: [x —(+1)— y, y —(+1)— x], phases: [p0(x), p1(y)], is_cycle: true }`!
  - **No retroactive `cover_by_join`:** `C2` is not mutated mid-frame on Frame 9; `[y4, C2(XY, p1)] — [x5]` stays
    on the active board.

**Frame 10 onward — Every letter extends the single Call via Self-Stripping.**
- **Frame 10 (`y5`):** Active board holds `[y4, C2(XY, p1, lap=0)] — [x5]` and `[x5] — [y5]`.
  - Recognition Finding sees `C2` (a live Call of `XY`) at the top of `end_a` and directly notifies **`XY`** via the
    **Self-Stripping Rule (D34)**: stripping `C2` exposes `y4 —(+1)— x5` (matching `rels[1]`, advancing `C2` to
    `p0(x), lap = 1`), and then `x5 —(+1)— y5` extends `C2` to `p1(y), lap = 1`!
  - `C2` covers `x5` and `y5` in place, incrementing `stretch` and appending the new `rels[1]` and `rels[0]` hits
    to `C2`'s single existing `HistoryRow.inner` (D18).
- **Frame 11 (`x6`), Frame 12 (`y6`), …:** Each arriving letter creates one edge touching `C2`'s tip
  (`[y, C2(XY, p1)] — [x]` or `[x, C2(XY, p0)] — [y]`). Recognition strips `C2`, matches the next relation of the loop,
  and extends `C2` in place (`lap = 1, 2, 3, …`)—one Call on the apex for the entire stretch at zero cost per
  letter.

**After a break (Strict `D54` — no half-lap cycle exception).**
The stream falls silent (past board span `S`) and `x, y, x, y, …` starts again:
- **Letter 1 (`x`):** bare on the board.
- **Letter 2 (`y`):** edge `[x] —(+1)— [y]` matches only `1` of `XY`'s `2` relations (`1` match vs `1` miss).
  Under **strict `D54` (`matches > misses`)**, `1` is not `> 1`—so `XY` **waits** (never stealing `x → y` on Frame
  2 if a competing function `x → y → z` also exists!).
- **Letter 3 (`x`):** both `[x] — [y]` and `[y] — [x]` stand on the board (`2 > 0`, 1 full lap!). Call **`C3`**
  of `XY` is elected, immediately covering `x, y, x` (`phase = p0(x), lap = 1`).
- **Letter 4 (`y`) onward:** `C3` extends step by step via Self-Stripping, exactly as above.

**Other pairs.** `a, b, a, b, …` builds `AB` and `m, n, m, n, …` builds `MN` the same way—each a 2-bead advancing
cycle owned by its own interneuron.

# 3. The call at the present

At every frame of the stretch, the live Call stands uncovered on the apex and infers from its connections (R36).
Its connections are keyed by **`phase_id`** alone—independent of `lap` (D25): standing at `p0(x)` it connects to
`(XY, p1(y))` at `offset_t = +1`; standing at `p1(y)` it connects to `(XY, p0(x))` at `offset_t = +1`. Each is
learned once and strengthened on every lap regardless of how long the stretch runs.

# 4. Worth and leaving (Unified `inside + beside` rule)

`XY`'s worth is evaluated over `XY`'s last `H` calls using the single universal **`inside + beside`** rule (D57,
R18):
- While `x, y, x, y, …` runs, every multi-lap Call accumulates hits for both `x → y` and `y → x` in `inner` (and
  ending cleanly after `>= 1` lap is not a miss), and `C1`/`C2`'s pre-join `beside` hits seamlessly carry across
  Frame 9's join.
- If the stream changes permanently to `x, y, z, x, y, z, …`: under strict `D54`, `XY` stops landing on `x → y`
  (`1 < 2`), while `x` and `y` keep activating and flushing `y → x` out of their `H` histories. Because learning
  `Update` checks `Leave` on `used_by` of activated neurons (`x` and `y`), as soon as `y → x`'s raw strength
  drops below `2`, `y → x` leaves (`R18`), cleanly opening `XY` back into the 1-relation thread `x → y` without
  blocking `x → y` or leaving a zombie function!
- If both `x → y` and `y → x` stop coming, the sole remaining relation's raw strength drops below `3` and `XY` is
  decommissioned (`R38`).

# 5. Generalizing (Post-Static Note)

`XY`, `AB`, and `MN` have the same shape: two beads, two relations, `offset_t = +1` each way. Under `R52`
(deferred until after the Static proof-of-concept), generalizing them into a 2-parameter cycle `P → P′ → P` would
pay 2 bindings per call to cover 2 relations (saving `0` per call), so it is never preferred over the concrete
pair functions.

# 6. The same thing as code

| in the code | in the machine |
|---|---|
| a loop that alternates two things | a 2-bead advancing cycle (`is_cycle = true`), one live Call on the apex |
| the loop body | the two `FuncRelation`s (`x → y`, `y → x`) |
| where in the loop we are | `phase_id` (`p0(x)` or `p1(y)`) |
| how many times it ran | `lap` and `stretch` on the Call |
| extending the loop on the next frame | Self-Stripping Rule (D34) stripping `XY`'s own Call off the edge stack |
