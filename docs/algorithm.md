# Universal Compression with Actions and Rewards (UCAR)

UCAR is an algorithm that detects patterns in space and time, and gives each pattern that keeps recurring a
neuron of its own. Those neurons are symbols too, so the patterns they form get neurons in turn, level by
level, and what the machine sees comes to be stated more and more briefly. A pattern is held as how its parts
stand relative to one another, never where they stood, so a pattern learned at one position is known
everywhere. Every neuron also remembers what followed it and what reward that earned in its history of
observations. Each frame, the neurons that describe the present infer from their observations what usually comes
next and how well it paid, and the machine acts on the best estimate. That is the whole algorithm: it compresses
what it sees into names, and acts on what the names have observed.

A machine running it is a **UCAR machine**, and like a Turing machine it is defined by two alphabets: the
**event alphabet** it can observe and the **action alphabet** it can execute. Every symbol, base or learned,
event or action, is a **neuron**.

Its inputs are the events observed, the actions that ran and the rewards earned. Its output is what it infers
at the frame ahead, written in the base alphabet: the actions and the events it infers.

**What it compresses is a graph.** Every activation of a neuron is a node. Every concrete connection between two
adjacent activations, one at a fixed base touch-point offset from the other in time and space together, is a
board **edge**. The graph spans time and every dimension of space, and it is the only record the machine keeps of
what happened: it holds direction-only offsets (`-1`, `0`, or `+1` per shared dimension), never coordinates. A
neuron sees the edges around each of its own activations and reports them with how often each has held. The
machine groups edges into **functions**, origin-free continuous threads and pure loops over neurons that keep
recurring, gives each its own **interneuron** (which owns the function's definition), and from then on that
interneuron's **call** stands where the function recurs. A call covers its activations immediately in both space
and time, and every remaining active edge touching a covered activation is **lifted in place** onto the call by
pushing the call onto that end's stack; edges whose both ends are covered by the same call are absorbed off the
board into the call's observation. Each node bead of a function has a permanent monotonic **phase** (`phase_id`), and
an advancing cycle's call tracks its **lap**, **step**, and **stretch**. A function's **relation** matches board
edges by top-of-stack gate and symmetric stack error fit. Where a function is general it leaves a **variable**, a
node whose neuron changes from one occurrence to the next and is filled by what stands there. The interneurons
are nodes like any other, so functions compose hierarchically over their calls, and the dictionary is a hierarchy
of named threads and loops.

**A function is a procedure in a very small language.** Its instructions are the base symbols, each at a
position in space and time; a line may call another procedure at a position; a variable is bound where it is
first read and tested where it is read again; a cycle is a goto to a line already read, run while its test
holds. There is no return value: a procedure's effect is what it expands to, and what follows it is held outside
the function's definition, as reward outcomes inside its neuron's observations (D18, D25). Recognition matches
along the thread from any matched relation, and expansion walks it in either direction from any phase.

What no function covers is the **apex**: the machine's state on the board, the situation it is in, and the set
that infers the frame to come. Every neuron's history is a bounded ring of `H` **observations**, each holding
its neighborhood and its rewards within the board window `(T, X, Y, …)` (D9, D18, D25). Each frame, alive
activations on the apex infer from their observations. Inferences naming interneurons expand down to base symbols
and are matched against what has stood, and resolution outputs one winner per dimension (R47). The environment
executes the actions, and reports what ran, what was observed, and what it earned.

**D** is a definition and **R** a rule; together they are the machine.

---

# Part I — Structure

# 1. Objectives

There are two objectives: **compress what is observed**, and **act on the best reward estimate**. The
compression decides what the current situation *is*, and that is handed to the second objective as its input.

## 1.1 Compression: classify the situation

**The machine compresses by naming.** A function is a graph over neurons that keeps recurring, and its
interneuron stands for it wherever it does. The graph of the run is stated shorter by the name standing for the
graph. Functions may name base symbols or the interneurons of other functions. This substitution is the whole
mechanism of compression.

**A function is what has happened, and observation rewards are what followed.** A function is an origin-free
continuous thread or pure loop of relations across space and time together (D15). A new call starts only once
strictly more than half of its relations match (`matches > misses`, D54). A live call in time then extends step by
step through its edge stack as later frames arrive, even while covered by a parent (D34, D54). An open thread
grows and shrinks cleanly at either end in both space and time (R50). What followed each activation and what it
earned lives in its neuron's `H`-bounded observations (D18, D25), where selection reads it.

**The compression is lossy in one way, and it is a limit of the neuron.** A neuron has limited memory: it
remembers only its most recent activations, and reports its relations over those, so what it saw earlier no
longer shapes the dictionary (D18).

**A neuron's vision is a limit, not a loss.** A base neuron sees its neighbors one position away in each
dimension (`-1`, `0`, or `+1`) and nothing beyond (D4). What lies farther reaches the dictionary through lifting
and hierarchy: every edge is born between adjacent base activations with a fixed direction-only offset and lifted
in place onto the calls covering its ends, so each higher layer relates things the layer below could not see
together. Nothing is rounded anywhere: every offset the machine holds is exact.

The loss is what lets the machine generalize: a neuron that remembers recently reports what recurs, not the
instances it happened to meet. Imagine the graph of the run stated under the functions as they now stand, and
read the objective as: make that shorter.

## 1.2 Execution: the best estimate for the situation

Each neuron's `H`-bounded history of **observations** (D18) holds two things: its neighborhood (for compression)
and its **rewards** (D25), which record what stood on the apex within the board window `T` (D9) and what it
earned (R31, R33). Each frame, alive activations on the apex infer from their neuron's observations (R36), with
covered activations falling through where no covering call speaks (R48). If an inference names an interneuron, it
expands down to base symbols (R28) and is matched against what stood (R49).

In each action dimension, every voter normalizes its per-action average rewards by its own `max |reward|` in that
dimension and casts one equal vote per action. The action with the highest unweighted mean wins if it is `>= 0.0`.
If every candidate is negative, dynamic exploration picks the first untried action (R47, R37). In each event
dimension, the event with the largest voter share wins, and reward is not read. That is the whole of it: **act on
the best normalized estimate you hold, for the situation you are actually in.** *(Higher-level interneuron
inference, expansion, and matching — §7.2 and §8.1–§8.3 — are still under construction, alongside scaling
relations and variables.)*

**Inference does not inhibit.** What is inferred covers nothing. Only a call recognized at the present covers, and
only what has happened (D54, R40). An action is chosen by observation rewards, never by a function: a function
records what was done, afterward.

**A reward pays frames and channels.** It arrives with a frame and may name the action channels it pays and the
span of frames it pays over (D35). A reward that names no channels pays every action channel. One that names no
span pays over the declared temporal board window `T` (D9). Its share falls linearly with distance back from the
current frame and lands on the outcomes recorded at that frame (R33).

**Compression decides which neurons exist, and the neurons hold the observations.** A recurring situation is named
by a function. Its interneuron then stands on the apex and accumulates observations of its own. Until then, the
neurons beneath it speak for it (R35, R48).

---

# 2. World

The world is everything outside the machine. The two meet once per frame. The world reports what it observed,
what actions ran and what they earned. The machine outputs the actions and the events it infers for the frame
ahead. The actions run in the world, and the next frame reports what came of them.

## 2.1 Dimensions

> **D1 — Dimensions.** There are two types of dimensions.
>
> A **neuron dimension** says what a symbol is. It is an **event dimension** or an **action dimension**, and is
> declared with its **resolution**, its bucket count. A base symbol is a dimension–bucket pair. The neuron
> dimensions together are the alphabet.
>
> An **activation dimension** says where one instance of a symbol happened relative to the others. It is an axis
> of the world: time or an axis of space. Every world has time. Every activation dimension has a declared **board
> window** size: `T` frames for time (default `T = 10`) and `(X, Y, …)` for each spatial axis. Together they define
> the board window `[-(T-1)..=0] × [0..X) × [0..Y)` (D9). An input arrives laid out over the activation dimensions
> of its channel, and the layout says which inputs are beside which, and at what distance. The activation
> dimensions are declared in a fixed order, time first.

For example, a pixel's color could be a neuron dimension, an event dimension of 256 buckets. A motor's
direction could be another, an action dimension of three buckets: forward, back and stop.

An image's `x` and `y` are activation dimensions, and so is time. The world lays an image out as pixels at
coordinates, and lays frames out in order. The machine lays a frame out the same way, so that every activation
has a position on the board, and reads the layout for one thing: the offset between any two activations in each
dimension (D6). The graph keeps the offsets and nothing of the positions.

## 2.2 Channels

> **D3 — Channels.** A channel is defined by an event dimension, an action dimension, and spatial activation
> dimensions. A channel has an event dimension, an action dimension or both, and owns them exclusively. The same
> activation dimensions may be shared by several channels. Each frame, the channel reports a symbol of each of
> its neuron dimensions at each point of its layout.

For example, a vision channel is laid out over `x`, `y` and time. A stream of prices could use time alone.

Three color channels of one camera use the same `x` and `y`, so a red pixel and a green pixel can stand at the
same position in one camera. Two cameras with separate screens name separate axes.

The machine declares its channels once, and the set is fixed over the whole run.

## 2.3 Frame

A frame arrives carrying what each event dimension observed, what each action dimension executed (D8), and any
rewards for actions already run (D35). It also carries an optional per-axis **coordinate shift** `(Δt, Δx, Δy, …)`:
`Δt = +1` always, while spatial shifts default to `0` for static sensors and report the actual sensor shift when a
motor action moves a sensor (D9). An event dimension carries what was observed, quantized to its buckets. An action
dimension carries the action that ran.

An event is a base symbol of an event dimension (D1), and it fires when the environment reports that it was
observed (D8). An action is a base symbol of an action dimension, and it fires when the environment reports
that it ran.

At most one symbol is reported per dimension per point of the layout in a frame (D8): one event observed, one
action run. The machine outputs what it infers for the frame ahead, one symbol per dimension per point, an
event in each event dimension and an action in each action dimension (R47). The actions run in the world. The
next frame reports what was observed and what ran, and a symbol has happened when the input names it.

## 2.4 Reward

> **D35 — Reward.** A frame carries an array of rewards for actions already executed. Each has three fields:
>
> | Field | What it holds |
> |---|---|
> | `reward` | a signed number |
> | `channels` | the set of action channels it pays |
> | `frames` | the span of frames it pays over, counted back from the frame it arrives in |
>
> `channels` and `frames` are optional, and an omitted one means all of them.

A reward is an input, not a symbol: nothing fires for it and no function names it. Zero is neutral, a positive
reward is good and a negative one is bad. The numbers are the world's to choose. The only condition is that
they are consistent with one another, a larger reward always meaning a better outcome, since the machine only
ever compares them.

A reward is **scoped** when it names channels, a span, or both, and **unscoped** when it names neither. When the
world knows what it is paying for, it scopes the reward. Example: a stock channel, and the frames a position was
held. When the world does not know, the reward pays every action channel over the declared temporal board window `T` (D9). A scoped reward reaches only the base actions of the channels it names.

# 3. Machine

The machine is a processor with its own memory and a population of **neurons**, each a processor with a memory
of its own.

**The machine** carries what passes between the world and the neurons, holds the dictionary, and records
outcomes on neuron observations. It runs two procedures once per frame: **recognition** and **selection**. Each
frame shifts the board window (D9), rises through the frame as recognition, records rewards on alive observations,
infers forward, expands down to base symbols, and outputs one winner per dimension.

**The graph is the machine's own memory.** Nothing is written out and nothing is stored twice: the neurons hold
the relations they saw, the machine holds the dictionary and the board of the frame, and every cost in the
design is the number of edges it would take to state the graph of the run with the functions as they stand
(D12, D13). The cost is how the machine compares one way of covering the board with another, and it is never
computed as a whole (§3.12).

**It has two capacities, both the hardware's.** Its **precision** `P` is the range of one number: every id and
offset it holds is a number below `P`. Its **neuron capacity** `N` is the neurons it holds, fewer than `P`,
since each has an id.

## 3.1 Neurons

> **D2 — Neuron.** A neuron is a symbol, and a type: its activations are its instances (D8). It is identified
> by its id, fixed at allocation. The machine keeps the order neurons were allocated in, so an older neuron is
> one allocated earlier, and a decommissioned neuron allocated again is the youngest. It is a processor with a
> memory of its own, and that memory holds a **history** of `H` **observations** (neighborhoods and rewards, D18,
> D25), relation indexes over it (`hist_index` and, for interneurons, `inner_index`, D47), outgoing `listeners`
> (R53) and `used_by` back-references (R38), and—for an interneuron—its owned function definition(s) (`defs`) with
> monotonic per-neuron counters `next_phase_id` and `next_rel_id` (D15, D53). It is a base neuron (D52) or an
> interneuron (D53).

Older neurons were allocated earlier. That is how ties are broken.

A neuron records what it sees and returns it when the machine calls it through the neuron interface (§4.1). An
interneuron stores its own function definition(s), while participating neurons keep lightweight outgoing
`listeners` pointing to the interneurons whose definitions name them; pricing, fitting, election and lifecycle
updates remain the machine's.

The machine holds an index of its neurons by id. Every function, connection, activation and deletion that names
a neuron names it by id, and reaches it through this index.

## 3.2 Base neurons

> **D52 — Base neuron.** A symbol of the alphabet: an event or an action of one dimension of one channel (D1,
> D3). At declaration the machine maps each base symbol `(dimension, bucket)` to a base neuron, in declaration
> order, and keeps the map. The base neurons are the first neurons the machine holds.

Neuron dimensions belong to the base alphabet and to nothing above it.

The map is the machine's index of its base neurons by base symbol: a symbol a frame reports reaches the neuron
that fires through it (D8), and expansion ends on base symbols read back through it (R28).

## 3.3 Activations

> **D8 — Activation.** A neuron is activated (fires) only when something happens: an event neuron when its event
> is observed, an action neuron when its action runs, and an interneuron when a fit of its function is accepted
> (R24) or an inference names it (R36).
>
> **A neuron may fire many times in one frame**, and those activations are instances of one type.
>
> **At the base, at most one neuron fires per dimension per point of the layout in a frame.** The input reports
> one symbol per channel at each point, and a dimension with nothing to report there is silent. That bound is a
> property of the input, not a rule the machine imposes.
>
> **Above the base, each activation is covered by at most one call** (D24). One function fitting at several
> positions is one interneuron that fires at each (D15). Two distinct activations at one spacetime position (for
> example, base neurons of different channels at the same `(t, x, y)`, or two non-overlapping calls standing at
> one position) relate at offset zero: an **association** (D34).
>
> **Clean terminology for activations and calls.** The specification keeps board instances and definitions strictly
> apart: a **Neuron** instantiates an **Activation**; a **Function** instantiates a **Call**; a **Relation**
> (definition) matches an **Edge** (board instance). For any activation or call:
>
> | Term | Definition | Owned by |
> |---|---|---|
> | **phase** (`phase_id`) | Which bead of the function's definition is active, a monotonic never-reused `u32` allocated per `Neuron` (`0` for a base neuron). Uniquely disambiguates even when `R43` places multiple definitions on one interneuron, so a Call carries no `FuncId`. Used by relations (D34), observation rewards (D25), and inference (R36, R46). | Function definition (`Neuron`) |
> | **lap** | Which pass round an advancing cycle (`0, 1, 2, …`; always `0` for open threads and closed shapes). | The fit (board edge stack / call) |
> | **step** | Position along the call's ordered traversal (`0..stretch - 1`), combining phase and lap. | The fit (board edge stack / call) |
> | **stretch** | Total steps covered by a call (`covers.len().max(1)`). Applies to space and time alike: fixed once a spatial call finishes, growing while an advancing temporal cycle unfolds. **Never stored on edges, relations, or observations.** | The Call Activation on the board only |
> | **pose** | A neuron together with its `phase_id` (and `lap` on an advancing cycle). | Activation / board edge frame |
> | **Edge** | A concrete board instance between two adjacent base activations `{base_a, base_b}` with a fixed base touch-point `offset ∈ {-1, 0, +1}^d` and lifted activation stacks on both ends (`end_a`, `end_b`). | `Board` |
> | **Relation** | A function definition link (`FuncRelation`) with a local monotonic `RelId`, directed `offset`, and typed `RelStackFrame` specs on both ends (D34). | `FuncDef` (on interneuron) |
>
> **A call carries `covers`, its bounds `lo..=hi`, its `phase_id` / `lap` / `step`, and its `stretch`.** A base
> activation covers itself (`stretch = 1`, `phase_id = 0`, `lap = 0`, `step = 0`). A call is active across **every
> position it covers**, each at its own phase, in space and time alike. It stays alive on the board while at least
> one covered position remains inside the board window (D9). Nothing in a phase, lap, step, or stretch costs (D13).

> **D9 — Board window & activation liveness (`(T, X, Y, …)`).** Every activation dimension has a declared board
> window size (D1): `T` frames for time (default `T = 10`) and `(X, Y, …)` for space. Together they form the
> **board window** `[-(T-1)..=0] × [0..X) × [0..Y)`. **`reach_t` is removed.**
>
> **Per-frame coordinate shift (`Space = Time`).** When a frame arrives with shift `(Δt, Δx, Δy, …)`, every live
> activation's coordinates shift by `(-Δt, -Δx, -Δy, …)`. In time, `Δt = +1` always. In space, `(Δx, Δy)` defaults
> to `0` for static sensors and reports the actual shift when a motor action moves a sensor. *(Equivalently,
> incoming activations are offset by the cumulative origin while the board window slides forward.)* All relative
> offsets `b.pos - a.pos ∈ {-1, 0, +1}^d` stay invariant under the shift.
>
> **Unified Space = Time Call liveness.** A call is active across every position it covers, each at its own phase.
> Covered positions that shift outside the board window scroll off the board. **A call stays alive as long as at
> least one covered position remains inside the board window** (`lo..=hi` intersects `[-(T-1)..=0] × [0..X) ×
> [0..Y)`). This rule is identical in space and time, even after earlier covered constituents or old laps scroll off.
> Active board `Edge`s survive as long as both top activations (`top_a`, `top_b`) stay alive on the board, never
> pruned merely because `base_a` or `base_b` scrolled off.
>
> **Reward & voting window.** At frame `f`, live activations stand at temporal ages `0 <= a < T` and vote on `f + 1`
> at `offset_t = a + 1` (`1 <= offset_t <= T`). When frame `f + 1` shifts coordinates by `-1`, those activations
> stand at ages `1 <= a <= T`, receive this frame's reward update (§7.1), and anything outside `[-(T-1)..=0]` is
> pruned at the end of the frame:
>
> | Input | Description | References |
> |---|---|---|
> | the apex | Strong activations standing on the apex of this frame admitted by the `future` policy (D50), while uncovered (and once more to its covering call on the frame it is covered, D10). | D25, R31 |
> | the rewards | Rewards for this frame and earlier frames the reward spans, each at its distance back. | R29, R33 |
>
> The machine holds one `Activation` per `ActId` on the board. It stores `neuron`, anchor `pos` (where its current
> `phase_id` matched), bounds `lo..=hi`, `strong`, `covers`, `covered_by`, `covered_at`, and `phase_id` / `lap` /
> `step` / `stretch`. A call carries no `FuncId`.
>
> **Covered at** is the age at which the activation was covered (D24), none until then. Covering one relation of an
> activation covers it immediately in both space and time (at most one call per activation, D24). Covering comes
> after the activation fires (R27), and nothing undoes it: it never returns to the apex. *(A covered advancing
> cycle call may still extend in place inside its covering parent, D34/D54.)*

There is no rest value. A dimension where nothing happens supplies no symbol, and silence is what expansion
assumes for anything no node states.

> **D40 — Strength of an activation.** An activation is **strong** when the environment reported it, and
> **weak** when an inference named it (§8.5). That holds for events and actions alike: an event and an action
> the machine infers are both weak, and the input replaces both. The neuron is the same either
> way: a weak activation is an activation of the neuron the environment would have reported.
>
> **A weak activation is an input of its frame like a strong one.** It is adjacent to its radius-1 base neighbors
> (`{-1, 0, +1}^d`, D4), enters histories, may be covered, and may stand on the apex and vote once (R46) from the
> `Observation` rewards its neuron's strong activations recorded. **It differs in one thing: it lasts its one
> frame.** It records no reward outcomes, nothing records it as an outcome, and no reward reaches it (R31). **It
> covers nothing** (R40).
>
> **The input is checked first**, and an inferred base symbol has one of three outcomes. Where the input has
> that symbol at that position, it is strong. Where the input has nothing in its dimension at that position,
> it is weak, and the inference peeks through: an inferred action that did not run, and an inferred event
> that was not seen, are what the machine had in that frame. Where the input has another symbol in its
> dimension at that position, it is **overridden**. A dimension holds one symbol at a position (D8), and the
> input's symbol has it, so the inferred one does not fire. An inferred interneuron is checked the same way,
> through what it expands to (R40).
>
> **An interneuron is as strong as what it covers.** An accepted function's interneuron is strong when any
> activation it covers or binds is strong, and weak when every one of them is: a situation made entirely of
> inferred inputs is inferred.

> **D37 — Call.** One activation of a call neuron (D48), together with its covered child activations (`covers`),
> its bounds `lo..=hi`, its tip `phase_id` / `lap` / `step`, its `stretch = covers.len().max(1)`, and its
> **arguments** (bound variables, D10, D38). It is made in one of two ways: **Recognized** when election accepts a
> fit (R24), firing as strong as what it covers (D40, D53); or **Inferred** *(under construction)* when an
> observation outcome names the call neuron at a `phase_id` and offset and expansion reads it weakly (R36, R28). A
> call carries no `FuncId`, costs nothing of its own (D13), and stays alive while at least one covered position
> remains inside the board window (D9).

**A function is recognized or inferred, and both kinds of member take part in both.** Recognized, a function says
that its events stood and its actions ran. Inferred, it is expanded (R28): its actions stand inferred as the
machine's output and its events beside them, both weakly, and the input makes strong what ran and what was seen.
What follows any activation and what it earned is held inside its neuron's `H`-bounded `Observation`s (D18, D25).

## 3.4 Spacetime

> **D4 — Neighborhood radius (no `reach_t`).** A base activation sees one position: the positions within one of it
> (`-1`, `0`, or `+1`) in every dimension of space, in this frame and the frame before. Every board **edge** is born
> at this base level between an adjacent pair of base activations `{base_a, base_b}` with a fixed direction-only
> offset in `{-1, 0, +1}^d` (D6).
>
> **No `reach_t` anywhere in the machine.** Above the base, a call never scans the board out to a radius; it sees
> only the active edges **lifted** onto it in place from the activations it covered (D55, D10). Board retention,
> reward recording, voting horizon, and unscoped reward spans all use the declared board window `(T, X, Y, …)`
> directly (D9, D25, R33).

> **D6 — Offsets.** Every board edge and function relation carries a **direction-only** base touch-point offset
> `offset = base_b.pos - base_a.pos`, with every component strictly in `{-1, 0, +1}` (one component per activation
> dimension the two base activations share, D1). Because every edge is born between adjacent base activations
> (radius 1) and lifted in place without changing its offset (D55), no recognition relation ever carries an
> arbitrary multi-step distance.
>
> **Canonical edge orientation on the board (for uniqueness and `Create`).** Each adjacent base pair `{base_a, base_b}`
> spawns **one** board `Edge`, ordered deterministically: earlier frame first (`t_a < t_b`, so `offset_t = +1`),
> then smaller spatial position (`pos_a < pos_b` lexicographically), then smaller `neuron_a < neuron_b` when
> `offset == 0` (associations). During Finding, Fitting, and `Join`, the machine reads `listeners` from **both**
> ends (`+offset` from `end_a`, `-offset` from `end_b`), so threads can walk in any direction while never creating
> duplicate mirror functions.
>
> *(Reward outcomes in D25 still store full signed offsets from the activation's anchor `pos` to apex targets
> within the declared board window `(T, X, Y, …)`.)*

> **D5 — Adjacency.** Two base activations `base_a` and `base_b` are adjacent when they differ by at most `1` in
> every shared activation dimension (`offset ∈ {-1, 0, +1}^d`), are distinct activations (two different channels at
> the same `(t, x, y)` are adjacent at `offset == 0`, an association), and the neighborhood policy allows them
> (D50). Each adjacent base pair spawns **one first-class `Edge`** on the `Board` (D55).
>
> **Above the base, adjacency is strictly lifted edges.** Each activation is covered by at most **one** call, in
> both space and time (D24). When a call covers an activation, it is pushed onto that end's stack of every
> remaining active edge touching the covered activation (D55, D10). Any active edge whose **both** ends are covered
> by the same call is immediately **absorbed**—removed from the active board (never lifted as a self-edge) and
> recorded in the call's `Observation.absorbed` (D18). Two calls are adjacent on the board if and only if one or
> more lifted active edges run between them; there are no synthetic shared-activation edges because no activation
> is ever covered by two calls.

Events and actions are compressed in the same functions: above the base a function may name what was seen and
what was done together.

> **D50 — Neighborhood policy.** Declared once for the machine, as the alphabet is (D1). For it a neuron is of
> one of three kinds: an **event** or an **action**, a base neuron of that kind of dimension (D1), or an
> **interneuron**, whatever its function names (D2). The policy is two tables of booleans, the kind of the
> holder by the kind of the target, nine entries each:
>
> | Table  | An entry on says                                                          | And so decides            |
> |--------|---------------------------------------------------------------------------|---------------------------|
> | past   | a target of that kind may stand in a holder of that kind's neighborhood (D5) | what functions are built from |
> | future | a holder of that kind may record reward outcomes for a target of that kind in its `Observation`s (D25) | what selection reads |
>
> With every entry on, anything may be a neighbor of anything and any base target may be recorded in `Observation`
> rewards. An entry off removes that kind of target from that kind of holder's neighborhoods or `Observation`
> rewards, and nothing else: what stands on the apex votes in every setting (D49), and the policy restricts only
> what it records.

> **D26 — Neighbor.** A neighbor of an activation is the opposite end of an active board `Edge` touching it (D5,
> D55), carrying that edge's full lifted stack (`end_a` / `end_b`) and direction-only `offset ∈ {-1, 0, +1}^d`.
>
> **A neuron can be its own neighbor.** Two distinct activations of one neuron at nonzero spatial or temporal offset
> (`W —(+1,0)— W` or `a —(t=+1)— a`) are connected by an edge. Offset zero in every component connects only distinct
> activations at the same `(t, x, y)` (for example, different stock channels firing on the same frame). Above the
> base, multiple distinct base touch-points lifted between the same two calls remain distinct first-class `Edge`s,
> each keeping its own fixed base touch-point `offset` and end stacks.

> **D7 — Neighborhood.** The set of active edges touching an activation when it activates is its **neighborhood**
> (recorded in its `Observation.edges`, D18). In a text stream with time alone, `s` in `p a r i s` sees its edge to
> `i` (`offset_t = +1`). In an image stream with `(t, x, y)`, a base pixel sees edges to its 8 spatial neighbors in
> this frame and its 9 neighbors in the frame before. As later frames create new edges touching an activation still
> on the board, those edges append to its `Observation.edges` so both past and future edges are visible in history
> (D18).
>
> **An activation bound in a variable is a neighbor like any other** (D10): the neuron that stood, at its own
> position. Which variable it stood in is the call's business, not the neighbor's.

> **D34 — Relation vs. Board `Edge`.** The design strictly separates concrete board observations from function
> definitions:
>
> - **Board `Edge` (concrete observation, untyped):** Born once per adjacent base activation pair `{base_a, base_b}`
>   with a fixed direction-only `offset ∈ {-1, 0, +1}^d` and two stacks (`end_a`, `end_b`) of
>   `EdgeStackFrame { act, phase_id, lap, step, proportion: Option<f32> }` from bottom (base) to top. When copied
>   into a neuron's `Observation`, `act` is replaced by `neuron_id` so history outlives the board. `stretch` is never
>   stored on edges or in history (`proportion` is `Some(step / (stretch - 1))` for completed spatial calls, `None`
>   for live unfolding calls in time, kept ready for future non-static/variable generalization).
> - **Function `Relation` (`FuncRelation`, inside a `FuncDef`):** A directed link along a function's thread carrying
>   a local monotonic `rel_id: RelId`, a direction-only `offset ∈ {-1, 0, +1}^d` oriented along `end_a → end_b`, and
>   two stacks (`end_a`, `end_b`) of `RelStackFrame`. In the **Static** baseline, every `RelStackFrame` holds
>   `{ neuron, phase_id, lap }` (exact match on `(neuron, phase_id, lap)`).
>
> **Space, Time, and Associations are unified (no artificial Space-vs-Time split).** A single board holds all active
> edges—spatial (`offset_t == 0`, spatial `!= 0`), temporal (`offset_t != 0`), and associations (`offset == 0`, two
> activations at the same spacetime point)—and a single function thread may freely combine any directions across
> `{-1, 0, +1}^d`. The only distinction for `offset == 0` associations is the cycle-closing guard (R50): an
> absorbed `offset == 0` clique chord can never close a cycle.
>
> **Hard precondition & Self-Stripping Rule.** A `FuncRelation` matches an active board `Edge` (oriented forward
> with `+offset` or reversed with `-offset`) only if the hard gate passes:
> 1. **`offset` matches** (`{-1, 0, +1}^d`).
> 2. **Top `(neuron, phase_id, lap)` matches on both ends** (Static exact top gate—so `W—W` never fires on top of
>    `Digit2`, `Square@p0` never confuses with `Square@p2`, and `┌` at `H@(p0, lap=0)` never swallows `┐` at
>    `H@(p0, lap=3)`).
> 3. **Self-Stripping Rule (for `F`'s own Call `C1` only — including under cover):**
>    - *Pass 1 (Finding + Extending `C1`):* When an active `Edge` has a live Call `C1` of `F` at `C1`'s tip—either
>      at the top of the stack, or underneath covering parent(s) if `C1` is an advancing cycle—notify `F` directly as
>      a self-extension candidate. When testing its next relation from `C1`'s tip `phase_id`, **`F` strips `C1` and
>      any covering ancestors above `C1` off that end** (e.g., `[y1, C1(F1), P]` → `[y1]`). Extending `C1` under
>      cover updates `C1` in place, expands each covering ancestor's bounds `lo..=hi` (keeping each ancestor's anchor
>      `pos` unchanged for reward offsets), and lifts new outside edges upward onto those ancestors.
>    - *Pass 2 (`Join` & cycle closing on `F`):* When `F` inspects its own Call `C1`'s outside `Observation.edges`
>      touching `phases.front()` or `phases.back()`, `F` strips `C1` off `C1`'s end (and off *both* ends for
>      `Observation.absorbed`) to expose the underlying edge as the candidate `FuncRelation`.
>    - **No other function may ever strip `C1`**, keeping unrelated functions strictly isolated.
>
> **Symmetric union stack error & per-edge `D54` threshold (`error < 0.5`).** Once the top hard gate passes,
> everything below the top has no hard gate. On each end, align `rel_stack` and `obs_stack` in order by matching
> `neuron` (scoring the top call plus every level below it down to base level `0`):
> - **Matched level** (`neuron` in both stacks) → `1` unit; error = `0.0` if `(phase_id, lap)` matches (`0.0` for
>   base), else `1.0`.
> - **Missing level** (present in `Relation`, absent from `Edge`) → `1` unit, error = `1.0`.
> - **Extra level** (present in `Edge`, absent from `Relation`) → `1` unit, error = `1.0`.
>
> Combined symmetrically across both ends:
> `error = sum(unit_errors) / (matched + missing + extra)` ∈ `[0.0, 1.0]`.
>
> **Per-edge `D54` match threshold (`error < 0.5`):** Derived directly from `D54` (`1 - error > error`, strictly
> more hit than miss—zero free parameters). An edge with `error < 0.5` matches with savings `1 - error` (paying
> `error` as partial miss) and, once covered by an elected Call, leaves the board exclusively (cannot be claimed by
> another function). An edge with `error >= 0.5` is refused as a miss and stays uncovered on the board.
>
> *(Under construction: non-static relation generalization—such as `Scaling` proportions with median geometric
> cartoonization and `Periodic` / lap-variable refactoring—will layer onto `RelStackFrame` alongside variables.)*

> **D11 — Identity.** A neuron's identity is its type alone, a base symbol or an interneuron's id (D2), so
> nothing about where it occurred is part of it. **The same shape at two positions is two activations of one
> neuron**, and they pool: both carry the same relations, so the same functions cover them and one function
> serves both. A shape learned anywhere is learned everywhere, and the dictionary holds it once.

## 3.5 The graph

> **D55 — Graph & Board `Edge`s.** What a run leaves: a set of **nodes** (`Activation`s, D8) and a set of
> first-class **board `Edge`s** (D34). Each `Edge` is born once for an adjacent base activation pair `{base_a, base_b}`
> with fixed base touch-point `offset ∈ {-1, 0, +1}^d` and two stacks (`end_a`, `end_b`), starting with `base_a` and
> `base_b` at the bottom. A node's world coordinate is never part of a function: only exact direction-only offsets
> exist in the graph.
>
> **No lifecycle enum on the board.** An `Edge` on the `Board` is active; once covered (or absorbed), it leaves the
> board. There are no `Refused` or `Blocked` edges.
>
> **Time = Space coverage (1 call covers an activation immediately).** Covering **one** relation of an activation
> immediately covers that activation in **both** space and time (at most one Call per activation, D24). Covering is
> therefore strictly 1-to-1 everywhere:
>
> ```
>   ( a ) ──── ( b ) ──── ( c ) ──── ( d )      without the call
>
>   ( a ) ──────── ( bc ) ──────── ( d )        the call bc covers b–c, and b and c with it
> ```
>
> | | active edges on the board | count |
> |---|---|---|
> | without the call | `[a]—[b]`, `[b]—[c]`, `[c]—[d]` | 3 |
> | with the call `bc` | `[a]—[b, bc]`, `[c, bc]—[d]` | 2 |
>
> **Lifting in place.** When Call `C` covers an activation `v` at one end of an active `Edge` whose other end is
> outside `C`, the `Edge` is **not** cloned or replaced by a new object: `C`'s frame `(C, phase_id, lap, step,
> proportion)` is **pushed onto `v`'s stack in place** (updating board end-indexes), keeping the exact same
> `EdgeId` and fixed base touch-point `offset`. Lifting is strictly 1-to-1 (zero edge forking), and multiple
> distinct base touch-points between the same two calls remain distinct first-class `Edge`s on the board, each
> carrying its own base touch-point `offset` and stacks.
>
> **Universal Internal Edge Absorption (no self-edges on the board).** Whenever Call `C` covers its activations,
> any remaining active `Edge` whose **both** ends are now covered by `C` is immediately **absorbed**: it is removed
> from the active board (never lifted onto `C` as a self-edge) and recorded in `C`'s `Observation.absorbed` (with
> both ends' stacks and the `phase_id`s of `C` that covered them). Redundant clique chords (like `{A, C}` inside an
> `offset == 0` association `A — B — C`) leave the board cleanly, while genuine cycle-closing edges (like the 4th
> corner of a Hollow Square) remain visible in `C`'s history for Pass 2 `Join` (R50).
>
> **Deadlocks are structurally impossible.** Because each activation is covered by at most one Call in both space
> and time, no two Calls ever share an activation, so multi-call deadlock chains cannot exist and no refusal or
> union-find machinery is needed.
>
> **Every edge costs one.** No neuron sees a path, only its touching edges. So an active edge between two nodes is
> paid whether or not a longer path of other edges already fixes the offset between them.

**Everything in the design is this one object.** What a neuron returns is the edges at one node, with how often
each has held (R21). A function is a graph over neurons that recurs (D15). The dictionary is those graphs, held
once each. The board is the graph of the frame as it stands, with the calls standing for the pieces they cover
(D12). Covering is substituting a name for a piece. Expansion is putting the piece back (R28).

## 3.6 Functions

> **D15 — Function (Origin-Free Thread Model).** A function (`FuncDef`, owned by its interneuron, D53) is strictly
> an **origin-free continuous (unbranched) thread** (`is_cycle = false`) or a **pure loop** (`is_cycle = true`) of
> directed relations (`rels: VecDeque<FuncRelation>`) over a sequence of beads (`phases: VecDeque<PhaseId>`). Never
> a branching tree and never a tail hanging off a loop—branching shapes (such as `T` or `E`) and lollipop patterns
> (such as `6` or `a b (c d e)+`) compose hierarchically over calls.
>
> **No fixed origin, no separate `nodes` array, and no direction flag.** Consecutive relations flow directly along
> the thread with the exact invariant **`rels[i].end_b.top.neuron == rels[i + 1].end_a.top.neuron`** (sharing the
> same covered activation on the board, even if entered at one step/phase and exited at another, e.g., a square's
> four bars). Every bead carries a permanent, monotonic, never-reused `phase_id: u32` allocated from its owning
> `Neuron.next_phase_id`, and every link carries a permanent local `rel_id: RelId` from `Neuron.next_rel_id`.
> Each relation can point in **any** direction across all activation dimensions `{-1, 0, +1}^d` (combining space,
> time, and associations freely in one thread).
>
> **Canonical order & origin-free growth/shrinking (Space = Time):**
> - The thread order `rels.front() .. rels.back()` is itself the canonical activation traversal order, even in 2D
>   or 3D space.
> - **Both-ends `Join` (open thread):** An open thread grows cleanly at **either end** (`push_front` onto
>   `phases.front()`, or `push_back` onto `phases.back()`)—identically in space and time (past & future, left &
>   right). No `phase_id` or `RelId` ever renumbers.
> - **Both-ends `Leave` (open thread):** Either end (`pop_front` or `pop_back`) leaves cleanly when it stops paying
>   (R18), keeping every remaining `phase_id` and `RelId` intact.
> - **Interior split & merge:** If an interior relation fails or stops paying, symmetric `D13` Cut-Split and
>   Inline-Merge (R54) preserve connectivity without fabricating history.
> - **Any-relation `Leave` (loop):** Removing any failing relation `rels[i]` from a loop rotates `rels` and
>   `phases` so the cut sits at the ends (`is_cycle = false`), keeping every `phase_id` and `RelId` intact.
> - **Fitting & expansion without an origin:** Fitting anchors on **any** matched relation anywhere along the
>   thread or loop and walks outward in both directions (D31, D54); expansion walks in either direction from any
>   `phase_id` (R28).
>
> **A loop (cycle) is pure.** A relation closes an open thread into a loop (`is_cycle = true`) **only** by joining
> `phases.back()` to `phases.front()` (putting every relation of the function on the loop; closing onto an interior
> bead is forbidden). No relation joins a closed loop. A 1-relation edge whose both ends are the same neuron at a
> nonzero offset (`W —(+1,0)— W`, `a —(t=+1)— a`) is a 1-bead loop from creation.
>
> **A loop is one of two kinds (recorded explicitly on `FuncDef` at cycle-closing time, since multi-pixel Call touch-point offsets omit internal Call spans):**
> - **Advancing cycle (`is_closed_shape = false`):** Closes via an outside edge onto a distinct activation (or starts as a
>   1-bead self-cycle like `W —(+1,0)— W` in space or `x → y → x` in time). A lap lands on a new activation, so each Call
>   counts `lap = 0, 1, 2, …` from its own first covered activation (e.g., leftmost pixel of a bar, earliest frame of a streak).
> - **Closed shape (`is_closed_shape = true`):** Closes via an absorbed internal edge (`row.absorbed`) back onto the same
>   Call's opposite end (e.g., a Hollow Square or Filled Square). A lap closes back onto the same starting activation, so
>   `lap` is always `0`.
>
> **A function is not an observation.** An observation is what one activation saw (neighborhood + rewards, bounded
> by `H`, D18); a function is a durable structural claim owned by an interneuron. What followed an activation lives
> in its `Observation`'s rewards (D25), never inside the function's definition.
>
> **A function is a procedure.** Read as code, its fixed beads are instructions, its variables are assignments
> (D41, D44), and a loop is a goto back to its first bead while its closing relation holds (D54). Straight-line
> threads and pure loops live inside one function; branches and multi-loop programs compose hierarchically over
> calls.
>
> **In the dictionary it costs `m + 1`:** its `m` relations (`1` each) plus `1` for its interneuron entry (D13).

**A function's body is its relations, and the nodes they name.** Some nodes are fixed, a particular neuron;
some are **variables**, nodes where the function is general. A variable is a hole in the graph: it names the
position and leaves open what stands in it. What stands in a variable on one occasion is the variable's **value**,
and the values of a call's variables are its arguments (D37). A variable exists only inside a function, is
never fit alone, and promotes no interneuron: what stands in it stays on the apex, bound (D10).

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

## 3.7 Interneurons

> **D53 — Interneuron.** The neuron allocated immediately when a function is created (R16, R50), owning its
> function definition(s) (`defs: Vec<FuncDef>`, normally 1; `>1` only under `R43` reuse), together with per-neuron
> monotonic `next_phase_id` and `next_rel_id` counters. No unused function without an interneuron is ever created:
> `Create` allocates (or reuses via `R43`) an interneuron and immediately Fits & Elects it on the standing board
> (R50).
>
> **It fires once per accepted fit**, covering its matched activations immediately in both space and time (D24).
> Internal edges absorb into `Observation.absorbed` and outside edges lift in place (D55). When a later frame
> extends a live call via Self-Stripping (D34)—including when a covered advancing cycle extends inside its
> parent—the same call extends in place. Its `step`, `lap`, `stretch`, bounds `lo..=hi` (and covering ancestors'
> bounds), and `Observation.inner` update without spawning a second call (D18). The call costs nothing of its own;
> only its failures, partial errors, and bindings cost (D13).

An interneuron is not an event or an action, though what it stands for may be either. Nothing in the pricing reads
where it stands.

A neuron is never made or destroyed. It is **allocated** when a function is created, and **decommissioned** when
its last function becomes empty and its last activation leaves the board, to be allocated again. When none of the
machine's `N` neurons is free, no new function is created (R16, R50).

> **D56 — Dictionary (Neuron-Owned Definitions).** The dictionary is distributed across the interneurons themselves
> (`Neuron.defs`), read by the machine through the neuron interface (§4.1), and every cost in the design is read
> over these fields (D13).
>
> | Thing | Field | What it holds | Costs |
> |---|---|---|---|
> | an interneuron (`Neuron`) | `defs` | its `FuncDef`(s), normally one (more than one only under `R43` reuse) | one entry per function |
> | | `next_phase_id`, `next_rel_id` | monotonic per-neuron counters disambiguating phases & relations across all of its `defs` | nothing |
> | a function (`FuncDef`) | `rels` | `VecDeque<FuncRelation>`: continuous thread of relations (`rel_id`, direction-only `offset`, `end_a`/`end_b` `RelStackFrame` stacks, D34) | one per relation |
> | | `phases` | `VecDeque<PhaseId>`: monotonic `phase_id` per bead (never reused, never renumbered) | nothing |
> | | `is_cycle` | whether `rels.back().end_b` closes back onto `phases.front()` | nothing |
> | | open nodes & members | which beads are variables (class id or parameter) and parameter member records (D38, D44) | nothing |
> | a class | members | its member neurons, by id (D41) | nothing |
>
> **Two lightweight reverse indexes live on participating neurons** (rebuilt directly from `FuncDef.rels`, so they
> cost nothing):
> - `listeners: HashMap<(NeuronId, Offset), Vec<NeuronId>>` — outgoing axons on each neuron pointing to the
>   interneurons whose `FuncDef.rels` name `(self, neighbor, offset)`. Serves as the **single** lookup index for
>   both Pass 1 Finding (R53) and `D36` uniqueness checks (no separate `exact_rels` map).
> - `used_by: Vec<(NeuronId, stack_level)>` — back-references to every interneuron whose `FuncDef.rels` mention
>   this neuron (at top level or lower in a stack), driving Pass 2 `Leave`/Cut-Split checks on non-firing functions,
>   Inline-Merge stack updates, and `R38` decommissioning cascades.
>
> So a function of `m` relations costs `m + 1`, whatever its beads, and variables/indexes cost nothing.

> **D36 — Interneuron index & uniqueness.** The neuron-owned dictionary (D56) is reached four ways:
>
> | By | Reaches |
> |---|---|
> | an interneuron id | its own `defs` (`FuncDef`), directly on the `Neuron` |
> | `(neuron_a, neuron_b, offset)` via `listeners` | every interneuron holding a relation with those top neurons and offset, serving both Finding (R53) and uniqueness (checking the few listed interneurons' `FuncDef.rels` before `Create`—no separate `exact_rels` map) |
> | `(neuron, ?, offset)` / `(?, neuron, offset)` | every interneuron holding a relation with that neuron at one end and a variable at the other (D38) |
> | what an interneuron stands for | the interneuron, for reuse when a stretch comes round (R43), and functions of the same shape, for generalizing (R52) |
>
> **The same relations are the same function.** A function is owned by its interneuron from creation. An interneuron
> may hold more than one `FuncDef` under `R43` reuse; because `next_phase_id` lives on `Neuron`, every bead's
> `phase_id` is unique across all `defs` on that interneuron, so a Call carries only `neuron` and `phase_id` (zero
> `FuncId`).
>
> **A function names other interneurons by id**, and through them it may come back to its own (§6.7). **What an
> interneuron stands for** is its expansion down to base symbols (R28), stopping if it meets an interneuron already
> expanded. Reuse (`R43`) searches by this expansion to recognize when a stretch comes round to an existing
> interneuron.

**A function lives on its interneuron.** The machine reads and updates `FuncDef`s, `listeners`, and `used_by`
through the neuron interface (§4.1); no Call activation stores a `FuncId` or copies a `FuncDef`.

> **D48 — Call neuron.** A function's interneuron: allocated at function creation (R16, R50). It owns its
> `FuncDef`(s), fires once per accepted fit covering its fixed beads immediately (D24) while leaving bound variable
> activations on the apex (D10), and holds its own `history` (`H` `Observation`s of neighborhoods + rewards),
> `hist_index`, and `inner_index` like any neuron. Its reward outcomes are keyed by `phase_id` (independent of
> `lap`, D25).

## 3.8 Apex

> **D49 — Apex.** The activations alive on the board that no accepted call covers, base neurons and interneurons
> alike: a base neuron no function found worth naming stands in it beside an interneuron many layers deep.
> It is the machine's whole state on the board, and it has four names for the four things it is. It is the
> **frontier**, looking back: everything underneath it is recovered by expanding `covers`, so it is what the cost
> is read over (D12). It is the **situation**: what records rewards and what votes (D24). It is the
> **wavefront** of recognition: where Pass 1 and Pass 2 stopped (R26), and from where live voting reads each
> neuron's `Observation`s ahead. And it is the apex, the top of the hierarchy as it stands.
> Because covering one relation immediately covers an activation in both space and time (D24), an activation that
> is covered leaves every role at once (D10, D24)—except that a covered advancing cycle Call may still extend in
> place inside its covering parent (D34, D54).
>
> **An expected input never stays on the apex.** Once a function's call satisfies strict `D54` (`matches > misses`)
> or extends an existing live call in time (D53, D54), it immediately covers its matched activations so the apex
> holds only the covering call (and anything still uncovered).
>
> **Partway through the frame it is the active board.** While Pass 1 and Pass 2 run, the active board holds every
> uncovered activation and every active `Edge` (D55). The apex of the frame is what remains uncovered once Pass 2
> finishes.

> **D10 — Inhibition.** A call that covers an activation as a fixed bead does three things to it immediately, in
> both space and time (D24):
> 1. **Takes it out of the cost and lifts its edges in place:** every matched edge leaves the board; any active
>    edge whose both ends are covered by the same call is absorbed off the board into `Observation.absorbed` (D55);
>    every remaining outside active edge has the call pushed onto that end's stack **in place**, keeping its exact
>    fixed base touch-point `offset ∈ {-1, 0, +1}^d` (D6, D55). Because covering is strictly 1-to-1 (at most one
>    call per activation), lifting never forks an edge and never creates synthetic shared-activation edges.
> 2. **Silences it from voting (inhibited):** selection reads the covering call's live `Observation` outcomes, not
>    its own (D24, R46), falling through only where no call over it has recorded outcomes in that neuron dimension
>    (R48).
> 3. **Stops recording new future outcomes after one last update:** its `Observation.covered_by` is set to the
>    covering call's interneuron (`Some(F)`, D18). In the frame it is covered, the activation takes that frame's
>    final reward update (R31), and writes no further outcomes afterward.
>
> **A call is inhibited where a parent call covers it**, identically to a base activation. One causal rule applies
> to advancing cycles: **a covered advancing cycle call may still extend in place inside its covering parent**
> (D34, D54). Extending expands each covering ancestor's bounds `lo..=hi` and lifts new exit edges upward, while
> leaving each ancestor's anchor `pos` unchanged.
>
> **What stands before coverage stands.** A neuron is covered only after it has fired (R27). Coverage acquired at
> a later age revokes nothing before it: the reward outcomes recorded in its `Observation` while uncovered stand,
> and earlier-frame reward shares still reach them (R33).
>
> **Fallthrough when the covering call has not yet observed a dimension.** An inhibited activation still votes in a
> neuron dimension if no covering call over it has any recorded `Observation` outcomes for `f + 1` in that
> dimension (D24, R48)—for example, when a newly allocated interneuron fires for the first time before any action
> has run after it.
>
> **Bound is half covered.** An activation standing in a variable of an accepted function (D38) is **bound**.
> The call covers the relations to it; its binding is one edge paid with the call (D12, D13). It stays on the
> apex, it is heard, and it connects to what follows. A call hides what is fixed and leaves visible what varies.

## 3.9 Costs

> **D12 — Cost of the graph.** What it takes to state the graph of the run as it stands on the apex, with the
> accepted calls standing for what they cover: every edge between activations on the apex, the calls among
> them. Nothing joins a node to the graph but its edges, and a node costs nothing of its own, base or call: a
> base node its neuron related to nothing has no part in the cost, and neither has a call with no failure and
> no binding.
>
> | On the apex | Costs |
> |---|---|
> | a bare activation | nothing of its own |
> | an active edge between two activations on the apex | `1` |
> | a call | nothing for the activation; `1` for each relation of its function that did not come true; `error` for each relation matched with stack error `< 0.5` (D34); and `1` for each bound variable argument |
> | an activation bound in a variable | nothing of its own: its binding is paid with the call, and the relations the function fixes are the call's |
>
> **What a call takes out of the board** is the active edges its matched relations landed on (plus any internal
> edges between its covered activations, absorbed into `Observation.absorbed`, D55), and the fixed activations they
> joined, which it covers immediately. Every remaining outside active edge lifts onto the call in place (D10, D55).
> The call adds nothing of its own.

**A call pays its differences and nothing else.** The function's relations are in the dictionary. Each call
pays for which of its relations did not come true and for what it binds. What the relations fix is not paid
again: the offsets among the nodes they join.

**A failure is a relation that did not come true.** It is paid with the call, one edge. Whatever stood
where the relation said is on the apex, uncovered, with its own relations. So a wrong neuron costs the failure
and whatever joins it to the rest, and nothing there costs the relation alone.

**A relation that holds with lower-stack mismatch is paid in part.** When a board edge passes the top hard gate
and symmetric union stack error `error < 0.5` (D34), it saves `1 - error` and pays `error` as partial miss. The
edge is covered and leaves the board exclusively. An edge with `error >= 0.5` is refused as a miss and stays
uncovered on the board.

**Both types are in it.** An action the machine executed is a neuron that fired (D8), and it stands in the
cost exactly as an observed event does, compressed by the same functions (D5).

**It holds nothing about the future.** A function is what has happened. A neuron's observation rewards—what
followed its activations and what the actions earned—are in neither the graph nor the dictionary (D25), and neither
is a vote that did not run (R32).

**It holds nothing about the search either.** Strengths, fits, estimates and worths are the machine's and
the neurons' and enter no cost, because expanding an apex neuron needs the functions and nothing else.

**It holds the bindings.** What stands in a variable stays on the apex, bound, the edge from it to the call
paid with the call (D13), and expansion puts it back at its node (R28).

**Two runs that differ only in where things stand cost the same.** The graph has no coordinates, so a shape at
one position and the same shape at another cost the same, and nothing in the costs reads a coordinate
(D11).

> **D13 — Cost.** Every cost in the design is a number of edges of the graph, a relation between two activations
> being one (D55, D34): how many it takes to state a piece of the graph, over the fields the dictionary holds
> (D56). Nothing is stored for it; the
> cost is how the machine compares choices. Every edge costs the same, `1`, and a name costs nothing: a node
> is in the graph through its edges, and a pose is a name (D8). Three things cost on the apex: a relation
> standing there; a failure, a relation of the function that did not come true where its call stands; and a
> binding, the edge from a bound activation to the call it is an argument of. A call is a node like any other:
> it is in the graph through its edges and costs nothing of its own, whatever it covers (D53). In the
> dictionary a function costs its relations and one edge more, for its entry: the edge the dictionary holds it
> by (D56). So one function of two relations costs less than two functions of one.
>
> | What | Edges |
> |---|---|
> | a bare activation on the apex | nothing of its own |
> | a relation on the apex | `1` |
> | a call on the apex | one per relation that did not come true, one per argument; nothing for itself (D12) |
> | a function in the dictionary, of `m` relations | `m + 1`: its relations, and one for its entry (D56) |
> | a class or a parameter, in the dictionary | nothing |

The precision `P` and the neuron capacity `N` are the hardware's (§3), not prices. Neither enters a cost. They
set what can exist: how many neurons there are to allocate (R16), and how far an offset can reach.

**Every saving is a comparison of two costs.** Each savings and each worth in the design is the cost of stating
the same thing two ways, A less B, and nothing else: a piece of the graph stated bare against stated through a
function (D22), a relation paid on the apex at every occurrence against held in the dictionary once (D57).
Nothing is priced that is not in A and left out of B.

**Covering an activation saves exactly what it cost.** A fixed node that came true saves the relations the
function fixes at it. A variable that came true saves them too, and its binding is paid with the call.

**Nothing about frequency enters a price.** A symbol costs the same however often it occurs. How often it
occurs is what the worth measures (D57).

## 3.10 Savings

> **D54 — Fit (Strict `matches > misses` everywhere in Space & Time).** A function fits where stating what it names
> through it costs less than stating it bare: **`matches > misses`** (strictly positive net savings, D22).
> - **`matches`** = `Σ(1 - error)` over its matched board edges (each passing D34's hard gate and `error < 0.5`).
> - **`misses`** = `Σ(error)` on matched edges + `1.0` for each unmatched relation in `FuncDef.rels` (+ `1.0` per
>   bound variable argument).
>
> **No half-lap cycle exception and no eager 1-edge temporal firing.** Strict `D54` (`matches > misses`) applies
> identically to space, time, open threads, closed shapes, and advancing cycles:
> - A brand-new Call starts **only** once strictly more than half of `FuncDef.rels` match on the active board
>   (e.g., `a → b → c` waits until Frame 3 for `2/2`, never stealing `a → b` from `a → b → d`; 2-relation cycle
>   `x → y → x` waits until Frame 3 for `2/2` = 1 full lap; 1-relation cycle `W — W` has `1 > 0` right away).
> - **Extending a live Call in time (Self-Stripping, D34 — including under cover):** Once a Call `C1` of `F` exists
>   on the board, a later active edge touching `C1`'s tip (`[y, C1(F)] — [x]`, or `[y, C1(F), P] — [x]` if `C1` is a
>   covered advancing cycle) triggers `F` via Self-Stripping. `F` strips `C1` and any ancestors above it, extends
>   `C1` in place by one step/lap, updates `C1`'s `Observation.inner` (D18), expands covering ancestors' bounds
>   `lo..=hi` (leaving their anchor `pos` unchanged), and lifts new outside edges upward.
>
> **Origin-free fitting along the thread.** Because a function has no fixed origin (D15), Fitting can anchor on
> **any** matched relation `rels[k]` anywhere along the thread or loop (found via `listeners` in R53, checking both
> `+offset` and `-offset`), and walk **outward in both directions** along active board edges. Missing an edge stops
> walking past that gap (Fitting never jumps across missing edges); every unreached relation counts as `1.0` miss.
>
> **Advancing cycles vs. closed shapes:**
> - On a **closed shape** (offsets compose to `0`), Fitting walks round once (`lap = 0`); any missing relation is a
>   miss (`1.0`).
> - On an **advancing cycle** (offsets compose to nonzero), once at least one full lap satisfies `matches > misses`,
>   Fitting continues round `lap = 0, 1, 2, …` in space (or extends frame by frame in time via Self-Stripping) while
>   consecutive edges match, stopping cleanly when the streak ends (stopping after ≥1 full lap is not a miss).
>
> **Coming true.** Each relation of a function matches an active board edge where the hard gate (D34) passes,
> `error < 0.5`, and the far activation matches what the bead admits (fixed neuron, class member D41, or parameter
> D44). Competing fits over the same active edges are all measured, and Greedy Election picks among them (D28, R24).

> **D22 — Savings.** What one fit saves on the board: **`matches - misses`**, where `matches = Σ(1 - error)` over
> matched board edges (D34, D54) and `misses = Σ(error) + unmatched_rels + bindings` (D12). A fit is eligible iff
> `matches > misses` (`savings > 0`).
>
> **A call's cost stays with the call.** What a call covers leaves the board exclusively: matched edges are covered
> and removed, other active edges between covered activations are absorbed into `Observation.absorbed`, and outside
> active edges lift in place onto the call (D55).

**What a function's call stands in for is what it covers** (`matches`); what it pays is its errors, misses, and
bindings (`misses`). An activation the fit does not cover cancels from both sides.

> **D57 — Worth (Unified `inside + beside` over the function's `H` calls).** Grouping and lifecycle rules (R50,
> R54, R18) read a relation's worth over the **function's own `H` calls** (the rows of its interneuron's `history`,
> D18), using one universal rule across open threads, closed spatial shapes, and advancing temporal cycles alike:
>
> | Term | Definition over `F`'s last `H` calls |
> |---|---|
> | **`with`** | Sum across `F`'s last `H` calls of each hit `(1 - error)` of relation `r`—whether `r` hit **inside** the call (`C.inner`, calls after `r` joined; multi-lap calls accumulate hits per lap, and ending cleanly after ≥1 lap is *not* a miss) **or stood beside** the call (`C.edges` via Self-Stripping, or `C.absorbed`, calls before `r` joined). Counting both inside and beside ensures a newly joined relation seamlessly keeps its pre-join `with` count on the frame after joining! |
> | **`without`** | Number of `F`'s last `H` calls in which relation `r` recorded **0 hits** (neither inside nor beside—e.g., a partial-fit Hollow Square missing a corner, or a 3-relation temporal thread `a→b→c→d` that landed at `2/3` on `a→b→c` and saw `z` instead of `d`). |
> | **worth of a relation in `F`** | `with - without - 1`: one edge saved per hit, one failure per call without it, and `1` for its relation in `FuncDef.rels` (D13). |
> | **worth of a sole-relation function (`K == 1`)** | `raw_strength - 2`: `1` for its relation plus `1` for its interneuron entry. Starts at `raw_strength >= 3` (`worth >= 1`) and leaves when `raw_strength < 3` (R50, R18). |
>
> **Raw strength respects `covered_by`.** When checking a relation's raw strength (`D47`, for `Create`, `< 2` dead
> relation checks, or `< 3` sole-relation checks), an edge on neuron `N`'s `Observation` counts for function `F`
> only when that observation was not already covered by a different parent (`covered_by == None || covered_by == Some(F)`).
>
> **Every structural change (`Join`, `Leave`, `Cut-Split`, `Inline-Merge`, `Create`) is priced strictly by `D13`
> compression worth—nothing moves on a tie (R54).**

**This is the only valuation in the design**, read by three rules:

| Read by | Over | Against | Settles |
|---|---|---|---|
| Election (R22, R24) | candidate fits | the active board | which calls are elected and cover edges |
| Pass 2 Lifecycle (R50, R54, R18) | relations & threads | interneuron + member `H` histories | `Leave`, `Cut-Split`, `Inline-Merge`, `Join`, `Create` |
| Match (R49, *under construction*) | an inferred call | frames it reaches back into | whether a multi-frame inference is proposed |

> **D28 — Greedy cover (Unified Space + Time, 1-call-per-activation).** Covers the active board with candidate
> fits, with zero Space-vs-Time split, zero `refused` edges, and zero `blocked` edges:
>
> 1. **Eligibility:** Only fits satisfying strict `D54` (`matches > misses`, with every matched edge passing
>    `error < 0.5`) compete.
> 2. **Rank & Take:** Pick the eligible fit with:
>    - **(1) highest net savings (`matches - misses`)**,
>    - **(2) fewest misses/errors** (cleaner fit wins on a tie),
>    - **(3) deterministic tie-break** (lowest/oldest `NeuronId`, then lowest `ActId`).
>    *(Note: a same-channel tie-breaker before cross-channel, legacy R50, is kept out of the core rule and reserved
>    as an optional benchmark toggle.)*
> 3. **Cover immediately (1-to-1):** Accepting a fit immediately creates (or extends) its Call, marks every fixed
>    activation in `fit.covers` covered (at most 1 Call per activation in both space and time, D24), removes matched
>    edges from the board, absorbs any other active edges whose both ends are covered by that Call into
>    `Observation.absorbed`, and pushes the Call onto the stack of every remaining outside active edge **in place**
>    (D55). Bound variable activations stay on the apex (D10).
> 4. **Invalidate & Repeat:** Any remaining candidate fit whose matched activation or edge was just covered is
>    re-checked against the remaining board (or skipped if invalid). Repeat until no eligible fit remains.

## 3.11 Generalizing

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
> every relation is taken. *(Under construction: variable/non-static refactoring R52 alongside scaling relations
> and higher-level inference/expansion.)*

Generalizing needs two functions to start from, each built on something that recurred. After that, a
new thing fits the general function directly: any neuron for a parameter, and a member for a class.

## 3.12 The objective

The cost of the run is the cost of two things (D13): the dictionary, every function's relations; and the
graph of the run, its edges with the calls standing for what they cover. There is one reading of it. A call is
its cost, what the call covers stands inside it, and what it bound stands beside it. A neuron above prices
an interneuron at what it cost below, so nothing is saved by naming it again and nothing is gained by pricing
it twice. The election takes nodes off the frontier and puts
a call standing for them (R22). Grouping and the moves do the same to the dictionary, one relation at a time (R50,
R54). Nothing computes the total: every quantity the design uses is a **difference**, which is finite however
long the run is.

## 3.13 Parameters

> **R4 — `H` is the only free algorithm parameter.** One algorithmic knob is the designer's to pick: `H`, the depth
> of every neuron's `Observation` history (D18). Nothing else in the algorithm is a tunable threshold. The alphabet
> (D1), board window `(T, X, Y, …)` (default `T = 10`, D1/D9), neighborhood policy (D50), and action policy (D51)
> declare the machine's dimensions and world kind. Base neighborhood radius (D4), adjacency (D5), and offsets (D6)
> are fixed (`{-1, 0, +1}^d`). Precision `P` and neuron capacity `N` are hardware capacities (§3). **No rule
> introduces an arbitrary constant, threshold, or cap of its own.**

A base neuron sees one position because that is where every longer distance comes from. A relation across a
stretch is a chain of relations of one, each a function of its own or part of one, and the interneuron over the
chain sees one position beyond it, so its relations span the stretch in one offset. Every distance the
dictionary holds is built this way, level by level, and none is declared. Where a stretch is unpredictable
in its middle, a variable has to form there before the stretch can be covered (R52), and that is
the price of seeing one position: a deeper hierarchy, never a number nobody can derive.

# 4. Neuron

What this section defines belongs to one neuron: what it holds, and what it records. Each neuron holds its own
`history` (`H` `Observation`s: neighborhoods + rewards), `hist_index`, `inner_index` (for interneurons),
`listeners`, `used_by`, and—for an interneuron—its owned `FuncDef`(s) (`defs`), `next_phase_id`, and `next_rel_id`.

## 4.1 Interface

A neuron is a symbol, and a type (D2). **The machine reaches a neuron through its interface (`Thalamus`):**

| Call | Description | References |
|---|---|---|
| allocate neuron | Allocate a free interneuron immediately when `Create` or `Cut-Split` builds a function, installing its `FuncDef` and registering `listeners` / `used_by`. | R16, R50 |
| activate | Activate a batch of newly fired base activations or Calls together (once peer Calls have lifted each other's edges): write their `Observation`s (`edges`, `absorbed`, `inner`), refresh `hist_index` / `inner_index`, and return edge strengths. | §5, R20 |
| update observation | While an activation/Call is still live on the board, append new causal observations to its existing `Observation` (`inner` on temporal extension, new outside `edges` on later frames, `covered_by` when covered). | D18 |
| forget / rewrite | Bounded `H`-observation and `FuncDef` schema maintenance on `R38` decommissioning (stripping dead neurons from stacks and `history`) and `Cut-Split` / `Inline-Merge` stack & reward-phase relabeling. | R38, R54 |
| record rewards | After Pass 2 finishes, for every strong alive activation at age `1..=T`: record strong apex outcomes (admitted by `future` policy) with their reward shares onto its `Observation.rewards` (D18, D25). | §7.1, R31, R33 |
| read outcomes | During selection (§8), read a voter neuron's `H` `Observation`s for recorded outcomes at `(phase_id, offset)` (expanding interneuron targets under R28). | §7.2, §8.4, R46, R47 |

> **R1 — Batch activation.** Base activations of a frame activate together at the start of Pass 1; each round's
> newly elected Calls activate together in batch (in both Pass 1 and Pass 2 `Create` waves) *after* all Calls of
> that round have lifted their edges, so peer Calls observe symmetric lifted edges on both ends when writing their
> `Observation`s.

## 4.2 History (`Observation`)

> **D18 — History (`VecDeque<Observation>`).** A neuron's bounded ring buffer of its last `H` **observations**,
> oldest first. Strictly **1 `Observation` per activation/Call**, made of its **neighborhood** (for compression)
> and its **rewards** (for selection):
>
> | Field | What it holds |
> |---|---|
> | `act` | `ActId` of the activation on the board |
> | `phase` | `PhaseId` of this neuron that fired (`0` for base) |
> | `covered_by` | `Option<NeuronId>` — parent interneuron that covered this activation (`None` if standalone) |
> | `edges` | `Vec<EdgeSnapshot>` — outside active `Edge`s touching this activation (neighborhood gated by `past` policy; full stacks storing `neuron_id` so history outlives the board; never storing `stretch`) |
> | `absorbed` | `Vec<EdgeSnapshot>` (Calls only) — active `Edge`s whose both ends were covered by this Call (removed from the active board, preserved for Pass 2 cycle closing, D55) |
> | `inner` | `Vec<(RelId, f32)>` (Calls only) — inside relations of this interneuron keyed by monotonic `RelId` → observed hit score (`1 - error` on hit, `0.0` on miss; multi-lap calls accumulate hits per lap) |
> | `rewards` | `Vec<RewardOutcome>` — apex outcomes observed within the board window (`(holder_phase, target_neuron, target_phase, offset, reward)`, `1 <= offset_t <= T`, gated by `future` policy, D25, R31) |
>
> **Live causal updates vs. no fabricated observations:**
> - While an activation or Call stays live on the board, new causal data updates its `Observation` in place (no-op
>   if already evicted from `H`): new `inner` hits when a Call extends, new outside `edges` on later frames,
>   `covered_by` when covered, and `rewards` arriving at `age = 1..=T` while uncovered (and on the frame it is
>   covered, D10).
> - We never retroactively mutate a Call's coverage (`cover_by_join` does not exist), never write fake exploration
>   observations into `History` (`R37` runs dynamically at selection time), never retroactively backfill `proportion`
>   onto past edges, and never fabricate observations that did not occur.
> - Bounded `H`-observation maintenance (`R38` `forget neuron`, `Cut-Split`, and `Inline-Merge`) updates dead neuron
>   references, remaps `holder_phase` on `Observation.rewards`, and carries over real `inner` records across the last
>   `H` observations without fabricating events.
>
> **`H` is declared once for the machine and is the same for every neuron (R4).** It counts that neuron's **own
> activations**, not frames, evicting the oldest `Observation` once `len == H`. Because reward outcomes live inside
> `Observation`, both compression and reward estimates adapt naturally over the same `H` window.

## 4.3 Relations

**A neuron records concrete edge observations** (never typed as static, periodic, or scaling). What is general
across neighbors is built by the machine (R52).

> **D47 — Relation indexes (`hist_index` & `inner_index`).**
> - `hist_index: HashMap<(NeuronId, Offset), Vec<RowSeq>>` indexes outside `edges` across the last `H` rows by top
>   neighbor neuron and direction-only offset. Raw strength of a candidate relation for function `F` counts rows in
>   `hist_index` matching the relation's stacks where `row.covered_by == None || row.covered_by == Some(F)` (and the
>   machine takes the larger of the two ends' counts since each neuron's `H` window can only miss occasions).
> - `inner_index: HashMap<RelId, Vec<(RowSeq, f32)>>` (Calls only) indexes inside relation scores across the
>   interneuron's last `H` calls by permanent local `RelId`. Together with `hist_index` / `absorbed` (for calls
>   before a relation joined), it answers `inside + beside` `with` and `without` in O(H) (D57).
> - Both indexes stay in sync on row admission, live update, eviction, and `R38` / Cut-Split / Inline-Merge
>   maintenance.

How the index is laid out is the implementation's. What it holds is not: a relation's strength is the number of
rows of the history that hold it, and which rows those are leaves the neuron for nothing.

## 4.4 Observation Rewards (`D25`)

What followed an activation enters no compression cost (D12) and no structural test. Instead of a separate
unbounded `connections` table, future outcomes live directly inside each `Observation`'s `rewards` list (D18),
bounded by the same `H` window:

> **D25 — Observation rewards.** Each `Observation` in a neuron's `H`-bounded `History` records what stood strong on
> the apex on frames `1..=T` after it within the board window `(T, X, Y, …)` (D9), filtered by the `future` policy
> (D50). Each entry holds:
>
> | Component | Description |
> |---|---|
> | `holder_phase` | `PhaseId` of this neuron at the stance point (`0` for base; independent of `lap`, D8) |
> | `target_neuron` | `NeuronId` (base symbol or interneuron) that stood on the apex |
> | `target_phase` | `PhaseId` of the target (`0` for base) |
> | `offset` | Signed offset `(dt, dx, dy, …)` from the holder's stance `pos` to the target (`1 <= dt <= T`) |
> | `reward` | Total reward share accumulated for this occurrence (R33; `0.0` for events) |
>
> During selection for frame `f + 1` (§8.4), a neuron aggregates its `H` `Observation`s matching `(holder_phase,
> offset)`:
> - **count (strength):** number of recorded entries for `(target_neuron, target_phase)` at `(holder_phase, offset)`.
> - **mean reward:** average of `reward` across those entries.
> - **normalization scale `S_v`:** `max |reward|` across all individual action entries of that voter in that action
>   dimension (R47).
>
> Every neuron holds them—base events, base actions, and interneurons alike. Because outcomes live inside
> `Observation`, `Inline-Merge` (R54) migrates reward history by remapping `holder_phase` on `Observation.rewards`
> alongside `edges` and `inner`.

Nine cases are worked by hand on these definitions, listed in Part VI.

# Part II — Past and present: a neuron

# 5. Activate call

> **R20 — Call, in batch.** Whenever a wave of newly fired activations (frame base activations at the start of Pass
> 1, or a round's newly elected Calls in Pass 1 or Pass 2 `Create`) activates together, the machine hands each
> neuron every activation of it from that batch at once, each with its current active board edges (and, for Calls,
> its `absorbed` edges and `inner` scores, D18).
>
> | Step | Description |
> |---|---|
> | refresh history | Evict the oldest rows as needed (`len == H`), and admit the batch's rows (D18). |
> | refresh indexes | Update `hist_index` and (for Calls) `inner_index` for admitted and evicted rows (D47). |
> | return | Active touching edges with their strengths across `H` rows (R21). |

The call runs before the machine fits and elects (R53, R24), and after each `Create` wave's Calls have lifted
their edges on both ends (R1).

## 5.1 Refresh history

The history holds `H` activations (D18). A frame bringing `A` activations evicts the `A` oldest once the
history is full, and fewer before, as many as it takes to make room. The frame's activations then join the
history, whole (D7). A frame bringing more activations of one neuron than `H` fills the history with the first
`H` of them, in the order the input lays them out, and the rest are not recorded; the machine reports it. `H` is
the designer's to pick (R4), and a report says it was picked below the most activations a neuron can have in one
frame.

## 5.2 Refresh index

The index follows the rows (D47).

**An admitted row adds its relations.** Every neighbor in the row gives one relation: that neuron, at its offset
from the activation (D6). The relation's strength goes up by one.

**A bound neighbor gives worthless relations where its binding covered it.** A neighbor bound in a variable at a
lower level costs nothing in each relation its binding covered, so that relation is marked: it holds a node and
covers nothing (D10, D22). A relation to it that its binding left open costs an offset, and costs like any
other.

**An evicted row takes its relations away.** Each edge it held is removed from `hist_index` (and `inner_index` for
Calls).

**A decommissioned neuron is forgotten.** `forget / rewrite` (§4.1) removes or strips every dead `NeuronId` from
`FuncDef`s, `history`, `hist_index`, and `inner_index` (R38).

## 5.3 Return

> **R21 — What the call returns.** For each activated node, the machine reads its active touching `Edge`s (each
> stored once canonically on the board, D6) and queries `hist_index` at both ends—taking the larger of the two
> raw strengths (counted over rows where `covered_by == None || covered_by == Some(F)`, D47), since each neuron's
> `H` window can only miss occasions. When a new frame creates an edge to an activation from an earlier frame still
> on the board, that earlier activation's live `Observation.edges` and `hist_index` also record the new edge (D18).

A relation held in one row cannot recur yet, so **nothing is ever built on a single occurrence** (D57, R50); it is
still visible to Pass 1 Finding because an existing function may already hold it (R53).

## 5.4 Cost of the call

With `A` activations this frame and `M` neighbors per row:

| Step | Work |
|---|---|
| refresh history | `A` rows admitted, as many evicted |
| refresh index | `A · M` relations counted in and out |
| return | `A · M` relations, each with one number |

# Part III — Past and present: the machine

# 6. Recognition

> **D23 — Recognition.** The machine covers the board with interneurons, each fit taken when the relations it
> covers cost more than its call's cost, never adding what its function costs in the dictionary (R22, R24).
>
> **Covering everything is not the goal.** An activation no accepted function covers stays in the cost as
> itself, at what it cost (D13), and that is the lower cost whenever no function could hold it for less.
> **What coverage varies is the cost, never the fidelity.**
>
> It is **axis-general**: a function names nodes at offsets, so an interneuron replaces a piece of the graph
> however it lies across time and space. A purely spatial function is the case where every offset in time is
> zero. A temporal function is recognized at its latest node, in the frame that node fires, over what has
> happened.

**The active board** holds every alive activation within the declared sliding board window `(T, X, Y, …)` (D9) and
every active `Edge` among them (D55). There are **no artificial level buckets (`level: u32`)**, **no `reach_t`**,
and **no separate Space-before-Time passes (`inside: bool` halves removed)**: Space, Associations, and Time live
together on one unified active board, and pure compression efficiency decides what compresses first (strict Space =
Time, no special priority for `offset_t == 0`).

**The machine processes a frame in one sliding-window shift followed by two unified passes:**

| Pass | Step | Description |
|---|---|---|
| **Pre-frame** | coordinate shift | Shift all live board coordinates by `(-Δt, -Δx, -Δy, …)` (`Δt = +1`; spatial shifts `0` unless sensor moved, D9). |
| **Pass 1 — Recognize** *(to fixed point; zero definition changes)* | activate batch | Activate all unactivated activations together in batch (frame base activations first, then each round's newly elected Calls once peer Calls have lifted their edges, R1, R20). |
| | find & fit | On active `Edge`s touching newly activated nodes, look up `listeners` on both ends (`+offset` and `-offset`)—plus notify `F` directly via Self-Stripping whenever a live Call of `F` stands at its tip on an edge (either at top of stack, or underneath covering parents if `F` is an advancing cycle, D34, R53)—and fit every reached function (D31, D54). |
| | elect | Run Greedy Cover (D28, R24) over all eligible fits (`matches > misses`, per-edge `error < 0.5`). Winning Calls cover their activations (1-call-per-activation), remove matched edges, absorb internal edges into `Observation.absorbed`, and lift outside edges in place (D55). Extending a covered advancing cycle propagates its bounds `lo..=hi` and lifted exit edges upward through its covering ancestors (D34). Repeat Pass 1 while any newly elected Call remains unactivated. |
| **Pass 2 — Learn** *(strictly on what remains; never re-enters Pass 1)* | Step 2a — `Update` | On Pass 1's activated interneurons **plus** every interneuron in `used_by` of any neuron that activated this frame: run Thread `Leave` (R18), Symmetric `D13` `Cut-Split` & `Inline-Merge` (R54, updating observation stacks, live board Calls/edges, and `Observation.rewards` phases in place), and Thread `Join` (R50). **No retroactive `cover_by_join`**: Pass 1's already-activated Calls are never retroactively mutated. |
| | Step 2b — `Create` waves | Repeatedly pick the single best uncovered standing `Edge` between already-activated nodes (strength `>= 3`, not already held by any listener's `FuncDef.rels`; `is_cycle = true` immediately if `end_a == end_b` and `offset != 0`) → allocate/reuse 1 interneuron (`R16`/`R43`) → **immediately Fit & Elect it** on the remaining board (guaranteed `>= 1` Call, no unused interneurons). When no more edges between already-activated nodes qualify, activate that wave's newly created Calls together in batch (writing their `Observation`s), and repeat `Create` only if edges between those newly activated Calls now reach strength `>= 3` (strictly for new functions, e.g., 4 `#WhiteRow`s → `#WhiteBlock`). Stop when a wave creates nothing. |
| **Post-frame** | record rewards & select | Record apex outcomes onto alive `Observation.rewards` (`age = 1..=T`, §7), then expand/match *(under construction)* and resolve winners for `f + 1` (§8: per-voter `max |r|` normalization, equal voter weight, dynamic `R37`). |
| | prune & decommission | Prune activations whose bounds `lo..=hi` have shifted completely outside the board window `(T, X, Y, …)` (D9) and active edges whose `top_a` or `top_b` died. Decommission every interneuron whose `FuncDef` is empty and whose last activation has left the board (`R38`), scrubbing it cleanly from `used_by` parents and `H` observations. |

## 6.1 Unified Frame Loop & Lifecycle Rules

**A frame settles as a set of uncovered apex Calls and bare activations** (D37, D49).

> **R26 — Unified Space + Time Recognition (No Level Buckets, Strict Space = Time).** There are no hardcoded
> `level` buckets, no separate Space-before-Time pass split, and no special priority for `offset_t == 0` over
> `offset_t != 0`:
> - **Pass 1 (Recognize to fixed point)** covers everything the dictionary already knows across Space,
>   Associations, and Time together, activating each round's newly elected Calls in batch before finding higher
>   functions over their lifted edges. Zero `FuncDef`s mutate during Pass 1.
> - **Pass 2 (Learn strictly on what remains)** updates existing interneurons (`Update`: `Leave`, `Cut-Split`,
>   `Inline-Merge`, `Join`) and then creates new interneurons one at a time in `Create` waves, immediately fitting
>   and electing each newly created interneuron on the remaining board so no unused interneuron is ever allocated.
>   Pass 2 never jumps back into Pass 1 (brand-new interneurons have no existing higher listeners).

> **R53 — Finding.** Finding is O(1) per active `Edge`, with zero whole-dictionary scans:
> 1. **Outgoing `listeners` lookup (bidirectional):** For each active `Edge` `(end_a, end_b, offset)` touching a
>    newly activated node, look up `end_a.top.neuron.listeners[(end_b.top.neuron, +offset)]` AND
>    `end_b.top.neuron.listeners[(end_a.top.neuron, -offset)]` (plus open-variable listener entries when variables
>    D38 are enabled).
> 2. **Self-Stripping notification for live Calls (D34 — including under cover):** Whenever an active `Edge` has a
>    live Call `C1` of interneuron `F` at `C1`'s tip—either at the top of one end's stack, or underneath covering
>    parent(s) when `C1` is a live advancing cycle—notify **`F` itself** directly as a self-extension candidate (no
>    `listeners` lookup needed).
>
> Every reached interneuron is fit on the active board (D31); competing fits over the same active edges are all
> scored and handed together to Greedy Election (D28, R24).

> **D31 — Fitting a function (Origin-Free Thread Walk).** A function reached by Finding (R53) is fit on active
> board `Edge`s (never on covered or absorbed edges):
> 1. **Extending a live Call `C1` (Self-Stripping, D34 — including under cover):** If the edge contains `F`'s live
>    Call `C1` at `C1`'s tip `phase_id` (at top of stack, or underneath covering ancestors if `C1` is an advancing
>    cycle), strip `C1` and any ancestors above it and test against `F`'s next relation (D34 hard gate, `error <
>    0.5`). On match, extend `C1` in place (`step += 1`, `lap` advancing on wrap), propagate bounds `lo..=hi` and
>    lifted exit edges upward through covering ancestors, and leave their anchor `pos` unchanged.
> 2. **Starting a new Call (strict `D54`, origin-free):** Anchor on any matched relation `rels[k]` along `FuncDef.rels`
>    (passing D34's hard gate and `error < 0.5`) and walk **outward in both directions** along active board `Edge`s
>    (stopping at the first missing edge on either side—never jumping across a gap). On an advancing cycle, once
>    at least 1 full lap matches, continue round `lap = 0, 1, 2, …` in space while consecutive edges match.
> 3. **Eligibility (`D54`):** A brand-new Call is eligible **only** if `matches > misses` (`Σ(1 - error) > Σ(error) +
>    unmatched + bindings`), where every matched edge satisfies `error < 0.5`. The same match reached from two of
>    its relations produces one fit.

> **R50 — Grouping (`Join` & `Create`).**
>
> **Thread `Join` (Step 2a, open threads only—no relation joins a closed loop):**
> - **Candidates:** Over `F`'s last `H` calls (`F.history`), inspect:
>   1. **Uncovered outside edges** in `C.edges` touching **either open end** (`phases.front()` or `phases.back()`),
>      applying the **Self-Stripping Rule** (D34) to strip `C`'s own top frame off `C`'s end and expose the candidate
>      `FuncRelation`. The far end must be uncovered (no neuron stealing from another function!).
>   2. **Absorbed internal edges** in `C.absorbed` (D55) connecting `phases.back()` back to `phases.front()` of the
>      same Call `C` (stripping `C` from both ends), subject to **both Pass-2 Cycle-Closing Guards**:
>      - **Guard 1 (`offset != 0`):** Association edges (`offset == 0`, e.g., simultaneous stock channels `A, B, C`)
>        can **never** close a cycle. Their internal chord `{A, C}` stays absorbed and ignored, allowing `D, E, …`
>        to keep joining cleanly into one flat thread `A — B — C — D — …`.
>      - **Guard 2 (`phases.back()` and `phases.front()` are not already joined in `F`, i.e., `K >= 3`):** Prevents
>        a second parallel edge between two already-joined nodes (such as two adjacent bars `H1` and `H2`) from
>        sealing a fake 2-node loop. *(Outside edges are unaffected by Guard 2, so 1-bead `W — W` and 2-bead
>        `x → y → x` advancing cycles close freely from outside edges!)*
>   - Closing onto an interior bead (creating a lollipop tail) is forbidden: a cycle closes only onto the opposite
>     end (`phases.front()` ↔ `phases.back()`).
> - **Gain & Selection:** Read `with` and `without` over `F`'s last `H` calls (D57). Pick the candidate with highest
>   positive gain (`with - without - 1 > 0`); on a tie, a cycle-closing candidate beats adding a new bead. Push onto
>   `rels.front()` / `phases.front()` or `rels.back()` / `phases.back()` (allocating a new `phase_id` from
>   `Neuron.next_phase_id` and `rel_id` from `Neuron.next_rel_id`), and update `listeners` and `used_by`.
> - **No retroactive `cover_by_join`:** Updating `F.def` never mutates Pass 1's already-activated Calls or their
>   `Observation`s. Because `listeners` now exposes the joined relation on `F`, `Create` will not spawn a duplicate
>   function for it on this frame; Pass 1 covers it cleanly from the next frame on.
>
> **Creating New Interneurons (Step 2b, one at a time, immediately Fit & Elect):**
> - Consider uncovered standing active `Edge`s whose **both** top activations are already activated, whose relation
>   is **not** already held by any interneuron in `listeners` (`D36` uniqueness), and whose raw strength (`D47`,
>   `covered_by == None`) is **`>= 3`** (`worth = strength - 2 >= 1`).
> - Pick the single best candidate (highest standing count / efficiency; oldest standing instance on tie).
> - Check `R43` reuse or allocate 1 free interneuron (`R16`), install its 1-relation `FuncDef` (`is_cycle = true`
>   immediately if `end_a == end_b` and `offset != 0`, e.g., `W —(+1,0)— W`), register `listeners` & `used_by`, and
>   **immediately Fit & Elect it** on the remaining active board (covering its edges, absorbing internal edges, and
>   lifting outside edges in place—guaranteeing `>= 1` Call and zero unused interneurons).
> - Repeat until no more edges between already-activated nodes qualify. Then **activate all newly created Calls of
>   this wave together in batch** (writing their `Observation`s), and repeat `Create` only if edges between those
>   newly activated Calls now reach strength `>= 3` (strictly new higher functions, e.g., 4 `#WhiteRow`s →
>   `#WhiteBlock`). Stop when a wave creates nothing.

> **R54 — Symmetric `D13` Cut-Split & Inline-Merge (Replaces Legacy Leaf-Stealing).**
> Legacy neuron-stealing (`M` losing a leaf node to `N`) is removed. Adjacent functions compose hierarchically
> (`F3 = F1 — F2`), and the dictionary maintains exact `D13` structural symmetry between flat threads and hierarchy
> via two mirror-image operations sharing one carry-over + stack-rewrite helper (nothing moves on a tie):
>
> 1. **Cut-Split (interior relation `r_mid` of an open thread `F = left — r_mid — right`):**
>    - **Triggers when either:**
>      - `r_mid` is dead (`raw strength < 2`, D47), **OR**
>      - Splitting strictly beats the extra dictionary entries in `D13`: total failure cost without `r_mid` over `H`
>        (**bare uncovered edges of `left`/`right` standing without `r_mid` + misses paid by `F`**) strictly exceeds
>        `2` (the 2 extra entries of hierarchy `F1, F2, F3`).
>    - **Action:** Cut `F` at `r_mid` into `left` and `right`. The **longer** half (tie-break: higher total raw
>      strength, then front half) stays on `F` (keeping its exact `phase_id`s, `RelId`s, and real history). For the
>      split-off half: if alive (`raw strength >= 3`), allocate `F2` directly, carry over the split-off half's real
>      `inner` records from `F`'s calls, and rewrite `[…, F@p_i, …] → […, F2@p_i, …]` in higher `used_by`
>      definitions and `H` observations (if a parent thread bridges *across* both halves `F` and `F2` with no link
>      between them, cut that parent at the seam too so the continuous-thread invariant is never violated); if dead
>      (`strength < 3`), simply release it.
> 2. **Inline-Merge (exact `D13` dual—collapsing redundant child open thread `F1` into parent `F3`):**
>    - **Triggers when all four hold:**
>      - `F1` is an open thread (`!F1.is_cycle`),
>      - **100% of `F1`'s `H` calls** have `covered_by == Some(F3)` (`0` standalone calls → keeping `F1` saves
>        `0 < 1` extra entry),
>      - `F3` is `F1`'s **only top-level parent** in `used_by` (higher parents like `Digit` that only see `F1`
>        *underneath `F3`* do not block Inline-Merge), and
>      - `F3` only touches `F1`'s ends (`phases.front()` / `phases.back()`), so splicing keeps `F3` an unbranched
>        thread.
>    - **Action:** Splice `F1.rels` into `F3.rels` and carry over `F1`'s real `inner` records onto `F3`'s matching
>      `H` observations. Relabel `F1 → F3` everywhere in place:
>      1. **`Observation` stacks:** Rewrite both stacked `[…, F1@p_i, F3@p_F1, …]` and bare `[…, F1@p_i]` to
>         `[…, F3@p_new_i, …]` in higher `used_by` definitions and `H` observations (valid because 100% of `F1`'s `H`
>         calls were covered by `F3`). Rebuild indexes whenever `covered_by` or stacks change.
>      2. **Live `Board` Calls & active `Edge`s:** Update live Calls and active `Edge` stacks immediately in place:
>         absorb live `F1` Calls' `covers` into `F3`, update `F3`'s `phase_id` and `covered_slot` to `p_new_i`, and
>         rewrite active `Edge` stacks.
>      3. **`Observation.rewards`:** Remap `holder_phase` (`p_F1 → p_new_i`) on `F3`'s carried-over and rewritten
>         `Observation.rewards` alongside `edges` and `inner`.
>      Then decommission `F1` via `R38`.
>
> **Symmetry guarantee:** On `A — B — C — D` with `b` missing occurrences of `B — C` in `H`: `b = 0` converges to
> **Flat `F`** from both sides; `b >= 2` converges to **Hierarchy `F1, F2, F3`** from both sides; `b = 1` is an
> exact `D13` tie (`2 == 2`) with zero oscillation.

> **R18 — Prune (`Leave`).** Checked in Step 2a on Pass 1's activated interneurons **plus** every interneuron in
> `used_by` of any neuron that activated this frame (catching non-firing zombie functions as soon as their
> constituent neurons' `H` histories update):
> - **Open thread (`K >= 2`):** Either end (`rels.front()` or `rels.back()`) leaves when its **`inside + beside`**
>   worth (`with - without - 1`, D57) is `<= 0` OR its raw strength (`D47`, respecting `covered_by`) drops below
>   `2`. *(Interior relations are handled by Cut-Split, R54.)*
> - **Loop (`is_cycle == true`, `K >= 2`):** **Any** relation `rels[i]` leaves (lowest-worth first on ties) when its
>   `inside + beside` worth `<= 0` OR raw strength `< 2`, rotating `rels` and `phases` so the cut sits at the ends
>   (`is_cycle = false`) without renumbering any `phase_id` or `RelId`.
> - **Sole relation (`K == 1`, thread or 1-bead loop like `W — W`):** Leaves when raw strength drops below `3`
>   (cannot pay for `1` relation + `1` interneuron entry).
> - **Empty `FuncDef`:** Once `rels` becomes empty, the function is removed and its interneuron is queued for
>   decommissioning (`R38`). Remaining relations are re-priced one at a time until stable.

## 6.2 Election

> **R22 — What a fit covers on the board, and what it costs.** A function is fit on active board `Edge`s (D31,
> D54). The machine reads the fit against the active board and derives both numbers:
>
> | | |
> |---|---|
> | `matches` | `Σ(1 - error)` over its matched active board `Edge`s (each passing D34's hard gate and `error < 0.5`) |
> | `misses` | `Σ(error)` on matched edges + `1.0` per unmatched relation in `FuncDef.rels` + `1.0` per bound variable argument |
> | net savings | `matches - misses` (must be strictly `> 0` by D54) |
>
> **A fit is not charged for lifted edges.** Outside active edges touching covered activations lift in place onto
> the new Call (D55) and are not charged against the fit's price.
>
> **An edge and its activations are covered exclusively (1-to-1).** Every matched edge leaves the board, every
> fixed activation in `fit.covers` is covered immediately (at most 1 Call per activation in both space and time,
> D24), and any other active edge whose both ends are covered by the Call is absorbed into `Observation.absorbed`
> (D55). Any competing fit touching an already-covered activation or edge is re-evaluated or skipped (D28).

**The election proposes nothing.** Every fit comes from Finding (R53) or from `Create` (R50). The election only
accepts or declines fits by `matches - misses`; it never edits a function.

> **D24 — Coverage (Time = Space, 1 Call per Activation).** Covering **one** relation of an activation immediately
> covers that activation in **both** space and time—every activation is covered by at most **one** Call.
>
> - **Board state needs no lifecycle enum:** An activation or `Edge` on the active board is uncovered/active; once
>   covered (or absorbed), an `Edge` leaves the board and a covered activation leaves the active frontier (`covered_by
>   = Some(F)`). There are no `refused` edges, no `blocked` edges, and no space-vs-time split!
> - **Lifting in place (strictly 1-to-1):** Any remaining outside active `Edge` touching a covered activation pushes
>   the covering Call onto that end's stack in place (D55), keeping its fixed base touch-point `offset`.
> - **Internal Edge Absorption:** Any active `Edge` whose both ends are now covered by the same Call leaves the
>   board immediately (never lifted as a self-edge) and is recorded in `Observation.absorbed` (D55).
> - **Associations (`offset == 0`) at one position:** If 3+ simultaneous channels `A, B, C, D` stand at `(t, x, y)`,
>   the first Call covering `A —(0)— B` lifts `{B, C}` onto the Call (`[B, C1] — [C]`); once `A — B — C` is one
>   Call, the clique chord `{A, C}` is absorbed off the board and Guard 1 (`offset != 0`, R50) prevents closing a
>   fake triangle cycle so `D, E, …` keep joining cleanly into one flat thread!
> - **Deadlocks cannot exist:** Because no activation is ever covered by two Calls, deadlock chains are structurally
>   impossible and all union-find / refusal state is deleted.
> - **Inhibition & apex:** Because 1 Call covers an activation immediately, **covered** and **inhibited** coincide:
>   a covered activation leaves the apex immediately, stops recording new future reward outcomes after its final
>   update on the frame of coverage (D10), and falls through to vote only if no Call over it has recorded outcomes in
>   a neuron dimension (R48). Bound variable activations remain on the apex (D10). *(Covered advancing cycles may
>   still extend in place inside their covering parent, D34.)*

> **R23 — Fits against the active board.** Covering takes effect inside Greedy Election as each fit is accepted
> (D28). Because every fixed activation in `fit.covers` is covered immediately (1-call-per-activation), no later
> fit in the round can land on a covered activation or edge. All newly elected Calls of a round are activated
> **together in batch** once Election finishes lifting all their edges on both ends (R1), so peer Calls (such as
> adjacent `#WhiteRow` and `#BlackRow`) see symmetric lifted edges when writing their `Observation`s.
>
> **A later frame reads the past as it stands on the board.** An uncovered activation from an earlier frame still
> inside the declared board window `(T, X, Y, …)` (D9) stands as itself; a covered activation stands behind its
> covering Call in the edge stack, where `F` itself can extend its own live Call via the Self-Stripping Rule (D34,
> D53—including under cover for advancing cycles) while other functions see only the top Call.

**That sum is the objective; R24 is the procedure that serves it.** Fits are taken greedily one at a time while
`matches > misses`; every covered activation and edge is owned by exactly one Call.

> **R24 — Greedy Election (D28, Unified Space + Time).** Runs in Pass 1 over all fits found on the active board,
> and in Pass 2 immediately after each newly created interneuron is allocated (`Step 2b`, R50). There is no
> Space-before-Time split.
>
> Eligible fits (`matches > misses`, per-edge `error < 0.5`) are ranked by:
> 1. **Highest net savings (`matches - misses`)**,
> 2. **Fewest misses/errors** (exact fit beats fuzzy/partial fit on equal net savings),
> 3. **Deterministic tie-break** (lowest/oldest `NeuronId`, then lowest `ActId`).
> *(Optional A/B benchmark toggle: inside-channel before cross-channel ahead of step 3.)*
>
> Taking a fit immediately covers `fit.covers`, removes matched edges, absorbs internal edges into
> `Observation.absorbed`, lifts outside edges in place, and skips/re-evaluates any overlapping lower-ranked fit.
> Stops when no eligible fit remains.

## 6.3 Allocate interneurons

Every function owns an interneuron from creation—no unused function without an interneuron is ever allocated.

> **R16 — Allocation at creation.** When `Create` (R50) or `Cut-Split` (R54) builds a new function and a neuron
> slot is free (`< N`), the machine allocates a free interneuron immediately (unless `R43` reuses an existing
> interneuron), installs its `FuncDef`, registers `listeners` and `used_by`, and (in `Create`) immediately Fits &
> Elects it on the standing board so it is guaranteed `>= 1` Call. Where no neuron is free, no new function is
> created.
>
> **Release is the reverse:** when a neuron's last `FuncDef` becomes empty (`R18`) or is folded via `Inline-Merge`
> (`R54`), its interneuron is queued for decommissioning (`R38`).

> **R43 — Reuse.** Before allocating a fresh interneuron, the machine checks whether an existing interneuron
> already stands for the same base expansion (D36). If so, the new `FuncDef` is added to that interneuron's `defs`
> (its monotonic per-neuron `next_phase_id` and `next_rel_id` disambiguate phases and relations across all `defs`
> without any `FuncId`). Otherwise a free interneuron is allocated (R16).

## 6.4 Activate interneurons

Newly elected Calls of a round (in Pass 1, or in a Pass 2 `Create` wave) activate **together in batch** (R1, R20)
after all Calls of that round have lifted their edges on both ends, writing their `Observation`s (`edges`,
`absorbed`, `inner`) and refreshing `hist_index` / `inner_index`. Every activation no accepted Call covers stands
on the apex as itself.

> **R27 — The apex is a frontier.** It is every active activation **that is not covered** (D49, D24), base neurons
> and interneurons alike: the frontier the cost is read over (D12), the one that records reward outcomes (D25), and
> the one that votes (§8.4). Covering an activation silences it across all roles immediately (its final reward update
> on the frame of coverage aside, D10, and advancing-cycle extension under cover, D34). Everything underneath the
> frontier is recovered by expanding `covers`.
>
> **Named, not covered.** An activation whose competing fit lost Election stays uncovered on the frontier.

The frontier cuts across the hierarchy:

```
                                    ┌────── ▣ ──────┐
                          ┌─── ▣ ───┐               │
                ┌─ ▣ ─┐   │         │       │       │
                a     b   c         d   e   f   g   h        i     j
                                                             ▣     ▣

   frontier  =  { the interneuron over (a,b),  the interneuron over (c,d),  the interneuron over (e,f,g,h),  i,  j }
```

**Events and actions run together on the same unified board.** Reward outcomes are recorded on alive `Observation`s
after Pass 2 settles (§7.1, R31).

---

## 6.5 Decommission interneurons

> **R38 — Decommissioning & Scrubbing.** An interneuron is decommissioned after the frame's reward recording and
> selection (§7–§8) and board pruning (D9), once its last `FuncDef` leaves the dictionary (via `R18` or
> `Inline-Merge`, R54) and its last activation leaves the board (D9).
>
> When an interneuron `D` is decommissioned, the machine cleanly scrubs `D` from every parent in `D.used_by` and
> every `H` observation referencing `D`:
> - **Top-level references (a parent `P`'s `FuncDef` has `D` at the top of a bead/relation, or names a removed
>   `phase_id`):** remove the dead relations naming `D` via end-pop (if at `front`/`back`), loop-open (if `P` is a
>   loop), or Cut-Split (if interior—keeping `P`'s longest surviving segment if `>= 1` relation, or cascading
>   decommission onto `P` if `P.rels` becomes empty).
> - **Lower-stack references (e.g., `[W, HBar, SubShape]` where `HBar` died but `SubShape` at the top survived):**
>   strip the dead `NeuronId` frame out of the stack (`[W, SubShape]`) in both `FuncDef` and `H` observations so no
>   ghost dead ID ever lingers to cause permanent mismatches or collide when `D`'s ID is later recycled.
>
> **A call outlives its function on the board.** Until a Call's activation ages off the board, expansion reads its
> recorded `covers` (R28), not the dictionary.

## 6.6 Cost per pass

With `E` active board edges touching newly activated nodes, `L` relations per function, and `H` history depth:

| Step | Work |
|---|---|
| find (`R53`) | O(1) `listeners` lookup per active edge (both ends) + direct self-notify for live Calls |
| fit (`D31`) | walk outward along active edges per reached function (`O(L)` per match) |
| elect (`R24`) | greedy cover over eligible fits |
| update (`Step 2a`) | `Leave` / `Cut-Split` / `Inline-Merge` / `Join` bounded by `H` rows on activated interneurons + `used_by` |
| create (`Step 2b`) | one-at-a-time creation & immediate Fit/Elect on remaining active board |

Everything is strictly bounded by the active board and `H`; nothing scales with the total run length.

## 6.7 Cycles

Two kinds of repetition stay cleanly separated:

**Within a function, a pure loop (`is_cycle = true`).** An open thread closes into a pure loop when its two ends
(`phases.back()` and `phases.front()`) join (via an outside edge, or via an absorbed internal edge passing both
Cycle-Closing Guards in R50: `offset != 0` and `K >= 3`). A 1-bead loop like `W —(+1,0)— W` or `a —(t=+1)— a` is
a loop from creation. On an advancing cycle (`x → y → x`, `W — W`), a brand-new Call starts once strict `D54`
(`matches > misses`) holds (e.g., 1 full lap `x → y → x` = `2 > 0`), and then extends step-by-step via the
Self-Stripping Rule (D34, D53) as subsequent edges arrive. On a closed spatial shape (e.g., Hollow Square), a
single lap completes with `lap = 0`. Any failing relation on a loop can leave (R18), opening the loop cleanly
into a thread without renumbering any `phase_id`.

**Through interneurons, recursion.** A periodic pattern whose order cannot be held inside one pure loop composes
hierarchically as a chain of interneurons (`R43` reuse). Because every activation is covered by at most one Call
(D24), multi-call deadlock chains cannot exist.

# Part IV — Future: a neuron

# 7. Recording observation rewards & inference

Once Pass 2 has finished, the machine updates `Observation.rewards` on every strong activation alive at age
`1 <= a <= T` (D9, D18, D25). Then selection reads neurons' `H` `Observation`s to infer what comes next (§7.2,
§8).

The neuron chooses nothing when recording rewards and is told nothing of what came of its inferences. Choosing
among voters is the machine's, and is selection (§8).

> **R29 — Two frames: infer, then execute and reward.** What is chosen in one frame is output for the next, and
> what ran, with what it earned, arrives with that frame.
>
> | Frame | | |
> |---|---|---|
> | `f` | infer & select | the frame's events are recognized, alive activations infer from their `Observation`s (R36, R46), resolution chooses winners (R47, R37), and outputs are emitted for `f + 1` |
> | `f + 1` | execute | the input names what ran, and its neuron fires strong on the board |
> | `f + 1` | reward | alongside this frame's events, every alive uncovered activation at age `1..=T` records what stood strong on the apex and its reward shares into `Observation.rewards` (R31, R33) |
>
> **The reward arrives with the frame the action ran in.** The environment reports what it observed and what the
> action earned together, so no action is on the books without its outcome (D9).

## 7.1 Recording outcomes (`Observation.rewards`)

**After Pass 2 finishes, the machine updates `Observation.rewards` on every strong alive activation at age
`1 <= a <= T`** (and recent past stance points of an in-place extended live Call still within `T`) with two
things:

| | |
|---|---|
| the apex | Strong activations standing on the apex of this frame admitted by the `future` policy (D50), while uncovered (and once more on the frame it is covered, D10; covered earlier takes no further writes). |
| the rewards | Any reward that arrived for this frame (`d = 0`) and earlier frames the reward spans (`1 <= d < S`, R33). A scoped reward pays the base actions of its named channels; an unscoped reward pays every strong apex outcome of that frame. |

Each activation appends `(holder_phase, target_neuron, target_phase, offset, reward)` to its `Observation.rewards`
(D18, D25). Earlier-frame reward shares at distance `d` add into the outcome recorded at `offset_t = a − d`. An
activation covered before a reward arrives takes none of it; its covering call takes rewards for what follows it
(D10). **Nothing is decided, priced, or compared here.**

> **R31 — Observation outcomes carry rewards.** What stands at `f + 1` is known only when `f + 1` arrives (D40).
> After Pass 2 finishes, **every alive uncovered strong activation at `1 <= age <= T` records every strong
> activation standing on the apex of `f + 1` admitted by the `future` policy** (D25, D50), along with that frame's
> reward share (R33). An activation covered on that frame takes one final update and writes no further outcomes
> afterward (D10). Weak activations record nothing and take no rewards.
>
> **Every activation records across `1 <= age <= T` while alive and uncovered.** The offset is the exact signed
> displacement from the activation's stance `pos` to the target (`dt = age`, `dx, dy, …`), keyed by its own
> `phase_id` (independent of `lap`, D8). When a covered advancing cycle extends inside a parent `P` (D34), `P`
> keeps its anchor `pos` where `P`'s bead matched, so `P` records distinct offsets `+1`, `+2`, … across each step
> of its child.
>
> **Bounded by `H` (natural adaptation).** Because outcomes live inside the neuron's `H`-bounded `Observation` ring
> (D18), evicting an old `Observation` retires its old outcomes. Reward estimates adapt naturally when the world
> changes, with zero decay parameters.
>
> **No fake exploration observations are ever written.** `R37` runs dynamically during selection (§8.4) and never
> inserts synthetic entries into `History` (D18).

> **R32 — What is learned is what happened.** No vote is credited and nothing is in control: what actually ran at
> `f + 1` is what every alive uncovered activation records with its reward (R31), whether that activation voted for
> it, voted for something else, or had no opinion. Before any function exists the apex is the base symbols, so the
> rule holds across all of development.

> **R33 — A reward names what it pays for, and the machine fills in the rest.** A reward (D35) pays the channels
> it names over the span it names, every action channel and the declared temporal board window `T` when it names
> none.
>
> **Distance is counted back from the frame the reward arrives in**, `0` being that frame itself (R29). **What
> reaches distance `d` falls linearly with `d`**: over a span of `S` frames the share at distance `d` is
> `reward · (S − d) / S` for `d = 0..S − 1`. A span of `1` gives `share(0) = reward`.
>
> **Default span is `T`.** When a reward omits `frames`, `S = T` (the declared temporal board window, default `10`,
> D9). No `reach_t` is used anywhere.
>
> **Nothing is being divided up.** Every distance `0..S - 1` receives its share `reward · (S − d) / S`. At `d = 0`
> the share is stored with the newly recorded outcome at `offset_t = age`; for `d >= 1` (`d < age`), it adds into
> the activation's previously recorded outcome at `offset_t = age − d` (if the activation was uncovered at `age −
> d` and still uncovered when the reward arrived, D10). A scoped reward naming channels pays only base actions of
> those channels; an unscoped reward naming no channels pays every base action recorded at that frame. Rewards in
> one frame are independent and accumulate additively on the matching outcome.

> **R34 — Two objectives, meeting at one point.** Everything structural is priced strictly in compression cost
> (D13); reward prices nothing structural and cannot. Compression reads only `Observation.edges`, `absorbed`, and
> `inner`; selection reads only `Observation.rewards`. Both live inside the same `H`-bounded `Observation` ring
> (D18), so both adapt over the same `H` window with zero decay parameters.

## 7.2 Higher-Level Inference (`R36`) *(Under Construction)*

> *Note: Higher-level interneuron inference (`R36`), standing multi-frame plans (`R45`), inference expansion
> (`R28`/`R30`), and plan matching (`R49`) are still under construction, alongside scaling relations and variables.*

> **R36 — Inference.** An activation reads the outcomes in its neuron's `H` `Observation`s (D25), naming base
> symbols or interneurons at offsets within the declared board window `(T, X, Y, …)` (D9).
>
> **An inference stands at its completion, and an outcome means what it recorded.** An outcome at offset `b` was
> recorded when that neuron stood on the apex `b` frames after the activation's frame (R31), so an inference at
> offset `b` stands `b` frames after the activation that made it, and at the offset's components in every other
> activation dimension from its position, as a neighbor is read (R28). An inference that names a base symbol infers
> it there. One that names a call neuron infers a call there, in the phase it names, weak (D37), and the call's
> function hangs from it (R28): its nodes at the frames back from it, every one carrying the count and estimate of
> the outcome it came from, its parameters bound from what stands at their nodes where those have happened (D44).
> What its expansion puts at the frame ahead is what it proposes there, and the machine expands no more of it than
> that (R45): at distance 1 the last thing a function reaches, at distance ten the one ten from its end, and the
> first only when its completion stands its whole length ahead. An inference is proposed only where its match holds
> (R49), and resolution runs at the base and only there (R47). **This is what launches a program**: an activation
> can start a program from an offset at least as far out as the program is long (within `T`), and can carry the
> tail of a longer one to completion from any offset.
>
> **Two positions are two voters.** Two activations of one neuron read the same neuron's `Observation`s (D11) and
> name the same inference from two positions: in a channel whose only activation dimension is time that is one
> proposal twice, and in a channel with a layout it is a proposal at each of two positions, each resolved where it
> lands (R47).

# Part V — Future: the machine

# 8. Selection

Once Pass 2 and reward recording (§7) have finished, the machine selects one winner per base dimension for the
frame ahead (`f + 1`), working from the apex down to the base alphabet:

| Step | Description |
|---|---|
| electorate | Collect alive uncovered activations in the `T`-frame window, plus covered activations falling through via `R48` in any dimension where no covering ancestor speaks for `f + 1` (R46, R48). |
| expand & match *(under construction)* | For inferences naming interneurons, expand what comes due at `f + 1` (R28) and match already-elapsed nodes against what stood (R49). |
| resolve | One winner per base dimension per position at `f + 1`: in each action dimension by unweighted mean of per-voter `max |r|`-normalized estimates (with dynamic `R37` exploration when all candidates are negative, and `D51` fallback); in each event dimension by voter share (R47, R37, D51). |
| activate | The winner of every dimension is output for `f + 1` and fires weakly if not overridden by the next frame's input (R40, D40). |

No neuron takes part in any of it. Choosing among every voter's proposals is the machine's alone, and a neuron
learns of the outcome only what actually happened (R32).

## 8.1 Standing inferences *(Under Construction)*

> **R45 — Standing inferences.** The machine holds every multi-frame inference of every alive activation while it
> remains inside the board window `(T, X, Y, …)` (D9): these are the **standing inferences**, and they are what
> expands and votes across frames (R46). Each is held as what its outcome named—the neuron and its completion—with
> the count and estimate it was read with, and the machine expands of it only what comes due: the part that falls
> at or before the current frame is matched against what stood (R49), and the part that lands at the frame ahead is
> what it proposes there (R47). **A standing inference is dropped** when its activation leaves the board window or
> when its match fails (R49). An inference stands whether its activation is inhibited or not; inhibition decides
> whether it is heard (R46, D24).

## 8.2 Expansion *(Under Construction)*

> **R28 — Expansion.** A neuron above the base is not yet anything in the base alphabet. Expanding it recovers
> what its function covered and bound, down to base symbols.
>
> **A recognized call expands to what its fit landed on.** The machine holds, with every call on the board,
> the activations its fit landed on and bound, credited or not (D9, R24). Expanding the call is reading them:
> each landed activation that is an interneuron is expanded the same way, through what its own fit landed on,
> and each bound activation is the argument, the neuron that stood there (D37). Nothing is read from the
> dictionary, so a function that has changed since the call fired changes nothing about what the call expands to.
>
> **An inferred call expands through its function**, since it covers nothing yet (R36): the `FuncDef` on its
> interneuron whose `phases` contain the call's `phase_id` (R43). Because `FuncDef.rels` is an origin-free
> continuous thread or loop (D15), expansion walks **in either direction** along `FuncDef.rels` from that anchor
> `phase_id` (forward using `+offset`, backward using `-offset`):
>
> 1. **Start** at the anchor `phase_id` named by the outcome (R36, D37), at the inferred call's position.
> 2. **Follow** `FuncDef.rels` outward in both directions (negating offsets when walking backward). Round an
>    advancing cycle the laps the phase says (or extrapolating forward from partial matches on the board); a closed
>    shape is read once round (`lap = 0`, D15).
> 3. **Expand** each expanded bead that is an interneuron the same way, through its function. Expand each variable
>    to its bound argument or most frequent member as below.
>
> A fixed node expands to its neuron; a variable expands to its argument.
>
> **Every expansion is exact.** A node is read at its composed offset from the anchor node; nothing is rounded on
> the way down. **Fitting and expansion are one rule read in two directions.** Fitting (D31) lands the function's
> relations on the board; expansion starts at a node and lands the relations back on the board. **What travels down
> with a symbol is what the outcome carried**: every base symbol an inference's expansion reads carries the count
> and estimate of the outcome it came from, and nothing is re-weighted on the way down.
>
> **Expansion substitutes the arguments.** A recognized call's arguments stand on the apex, bound, and need no
> substituting. An inferred call brought none, so its variables are bound from what has happened: a parameter from
> what stands at its node where that has happened, and expanded where the node is reached again; where it has not
> happened it expands to its most frequent member. A class with no argument expands to its most frequent member,
> the oldest on a tie. **Two words, never one.** A function is **expanded**, downward, into what it covers; an
> observation outcome is **inferred**, forward, into the frames ahead (D25).

> **R30 — Execution is an expansion**, of the selected function (R47) through its nodes and relations in the
> dictionary (R28). A high function becomes its nodes at the offsets it records, down to base symbols. Its base
> actions are output, each in the frame its expansion reads it in, the nearest being `+1` (R29); its base events
> stand in theirs. Both fire weakly (D40), and the input replaces them: the actions it names as run and the events
> it names as seen become strong, and the rest last their frame. A weak function's expansion reads no action: what
> is output is chosen by estimate, never by a function that was itself inferred.
>
> **Execution activates what it expands, where it won.** A base action or a base event fires weakly in the frame
> R47 selected it, and an interneuron the expansion passed through fires weakly when its expansion completes, at
> its position, provided the standing inference that named it still stands (R45) and what it named at that frame
> was selected (R47). Where the input makes its actions strong, recognition builds the strong activation of the
> same function at the same position, replacing the weak one (D40). Where a base symbol it expands to in that frame
> is overridden, it is overridden with it and does not fire (R40).

## 8.3 Match *(Under Construction)*

> **R49 — Match.** The machine reads one standing inference (R45) against the frames its function reaches back
> into, and proposes it where the function would pay there and strikes it where it would not. It runs every frame
> the inference stands, over the part of the function that has come to lie in the past. Nothing competes in it,
> nothing is credited and nothing is covered: it is the one valuation (D22) read over its third set (§3.10).
>
> **What is read.** The inferred interneuron's function, as it stands in the dictionary (R28): its fixed nodes,
> each at an offset, and its variables, each at its node, read back from the completion the inference names, one
> expansion down and no deeper. Whatever is read at the frame ahead or beyond is what the inference proposes, and
> is not judged. Against them stands every activation of each frame inside the temporal board window `T`, covered
> or not (D9, D24).
>
> **What each expanded node is worth.**
>
> | Expanded node | Worth |
> |---|---|
> | a neighbor standing at its offset | credits what it cost |
> | a neighbor standing nowhere at its offset | charges its relation, one failure (D13) |
> | a variable | bound from what stands at its node where that has happened (D44), crediting its relations; a node holding nothing it could take charges its relation |
>
> **The test.** The inference is proposed when what the expanded nodes credit exceeds what they charge, and struck
> otherwise. Proposed, the inference's nodes ahead contend for their positions (R46, R47). Struck, it leaves the
> standing inferences (R45).

## 8.4 Resolution

> **R35 — Selection.** No fit says which action to take; it says only what a situation was followed by.
> Choosing comes from the reward outcomes in the `H` `Observation`s of the voters standing on the apex, and **the
> machine outputs the best. Nothing else decides it.**
>
> **A situation is the apex** (D49): what stands uncovered on the board, base neurons and interneurons alike. No
> neuron stands for it whole unless a function has covered it, so it is read a neuron at a time: a voter is one
> alive activation, speaking live from its own neuron's `H` `Observation`s.
>
> **A voter is one alive activation that is heard** (D24, R46). A base neuron's observation rewards are a marginal
> over every situation it has stood in; an interneuron's are over the recurring situation its function names. **A
> function's interneuron is how one recurring situation acquires estimates of its own**, which is why an inhibited
> neuron is silenced (D24) and the call over it speaks instead, falling through only when no call over it has
> recorded outcomes in that dimension (R48).
>
> **Every alive apex activation that is heard votes**, base actions included.
>
> **Nothing runs where nothing votes.** An action dimension no voter has outcomes for outputs nothing. The first
> action in a dimension is the world's lesson: it stands on the board, every alive uncovered activation records it
> with its reward by the ordinary path (R31), and from then on it is an action the machine can vote on.

> **R46 — Electorate.** At frame `f`, the voters for `f + 1` (R35) are all activations alive on the board within
> the declared temporal window (`0 <= age < T`, D9), less every inhibited activation (D24). An inhibited activation
> still votes in each neuron dimension in which no covering Call over it, at any height, has recorded outcomes for
> `f + 1` (R48).
>
> Each voter `(neuron, phase_id, pos)` reads its neuron's `H` `Observation`s (D25), proposing what lands at `f + 1`
> (base targets directly at `offset_t = age + 1`, and interneuron targets expanded down to base symbols at `f + 1`
> via R28/R49 once higher-level expansion is in place). Because outcomes are read from `H` `Observation`s, newly
> created or extended Calls vote with up-to-date rewards.

> **R47 — Resolution.** One winner per base dimension per position at `f + 1`, action and event alike, with no
> hierarchy rank bias. Every voter meets on normalized estimate (actions) or share (events) alone.
>
> **An action dimension resolves by unweighted mean of per-voter normalized estimates:**
> 1. **Per-voter `max |r|` normalization:** For each voter `v` with outcomes in action dimension `d` at `(phase_id,
>    offset_t = age + 1)`, let `S_v = max |r|` be the largest single reward magnitude across `v`'s individual entries
>    in dimension `d` at that `(phase_id, offset)` within `H`. Normalize each observed action `a`'s mean reward as:
>
>    $$\hat{e}_{v,a} = \frac{\text{mean}(r_{v,a})}{S_v} \in [-1, +1]$$
>
>    (or `0.0` if `S_v == 0`). This preserves reward ratios within one voter, keeps noisy voters near `0`, and stops
>    coarse voters with large swings from drowning out specific voters with smaller exact rewards.
> 2. **Equal weight per voter (no `share` weighting on action estimates):** For each candidate base action `a`
>    observed by at least one voter, its combined estimate is the **unweighted mean** of $\hat{e}_{v,a}$ across all
>    voters `V_a` that observed `a`:
>
>    $$E(a) = \frac{1}{|V_a|} \sum_{v \in V_a} \hat{e}_{v,a}$$
>
>    Every voter carries weight `1` on `a` regardless of how rarely it picked `a`, so avoiding a losing action never
>    self-mutes a voter's warning. Per-voter `share` (`count_a / total_count_v`) is accumulated strictly for
>    tie-breaking and event dimensions.
> 3. **Winner selection, dynamic `R37`, and `D51`:**
>    - If the highest combined estimate `max_a E(a) >= 0.0`, output that action (ties go to larger accumulated share,
>      then older/lower action bucket).
>    - If **every** observed candidate has `E(a) < 0.0` and any voter in that dimension still has an **untried**
>      base action, output the first untried base action in declared alphabet order (`R37`).
>    - Otherwise (every voter has tried every action and all `E(a) < 0.0`), follow `D51` (least bad or nothing).
>
> **An event dimension resolves by share of voters.** Every base event named by voters' `Observation`s is a
> candidate. Each voter splits one vote across the events it observed at `(phase_id, offset_t = age + 1)` by count
> (`share = count / total_count`). **The candidate with the largest accumulated share is output** (R40; ties go to
> the older/lower event bucket). Reward is not read for event dimensions.

> **D51 — Action policy.** Declared once for the machine, as the alphabet and the neighborhood policy are (D1,
> D50): what an action dimension outputs when every candidate in it carries a negative combined estimate (R47) and
> no voter has an untried action left for `R37`: **the least bad, or nothing**. The first is for a world that acts
> whether or not the machine does; the second is for a world in which silence is an action in its own right and
> costs nothing.

> **R48 — Speaking falls through the call.** An inhibited activation supplies nothing in a neuron dimension while
> any covering Call over it, at any height, has recorded `Observation` outcomes for `f + 1` in that dimension
> (D24, D10). Where no covering Call over it has any recorded outcomes for `f + 1` in that dimension, the covered
> activation speaks there—down to the base. A newly allocated interneuron therefore starts with the voices of what
> it landed on until it accumulates `Observation` rewards of its own (R35), and from then on speaks for itself.

> **R37 — Dynamic Vote-Time Exploration.** Explore–exploit is resolved without randomness and **without writing
> fake observations into `History`** (D18): **the action alphabet is declared in order**, and during resolution
> (`R47`), whenever **every** observed candidate action in a dimension carries a negative combined estimate (`< 0.0`)
> and any voter in that dimension has at least one base action it has never observed at `(phase_id, offset_t = age
> + 1)` in its `H` `Observation`s, the machine selects the **first untried base action** in declared order.
>
> Once that untried action actually runs on the next frame, its real reward enters the voters' `Observation`s
> naturally through `R31`. If no voter has any untried action left and every candidate remains `< 0.0`, `D51`
> decides between the least bad action and nothing.

## 8.5 Activation

> **R40 — An inference is weak until the input makes it strong.** Resolution leaves one winner per base dimension
> per position (R47), and each is output for `f + 1`. When `f + 1` arrives, the input is checked first: where the
> input reports that symbol, it fires strong; where the input has nothing in that dimension, the output fires weak
> for that one frame (D40); where the input reports another symbol, the winner is overridden. Where an expansion
> reaches a parameter, what fires is its value bound from what has happened (D44). A weak activation participates
> in its frame's recognition as a neighbor and may vote once, but **covers nothing**, records no rewards, and is
> never recorded as an outcome (R31).
>
> **An inferred interneuron fires the same way *(under construction)*.** An interneuron an expansion passed through
> fires weakly in the frame its expansion completes (R30), replaced by recognition's strong Call if recognized
> (D40), or overridden if any base symbol it expands to in that frame is overridden.

# Part VI — Beyond the specification

# 9. Examples

Nine cases, each worked by hand in a file of its own; each follows the definitions through one small job. Each
is to be rewalked under this document, with its graph and its costs written out.

| Case | File | The job |
|---|---|---|
| Alternation | [algorithm-xy.md](algorithm-xy.md) | A stream in which a pair of letters alternates: the two-node cycle it becomes, entered at either letter, one call per frame over the whole stretch, and why nothing general is made of the pairs. |
| Addition | [algorithm-addition.md](algorithm-addition.md) | A request with each column, a function per case that writes the answer, and a carry the world shows while it teaches and the machine infers afterwards. |
| Copy | [algorithm-copy.md](algorithm-copy.md) | Shown a digit and asked, the machine says it, by a parameter tying the digit shown to the digit said. |
| Equal | [algorithm-equal.md](algorithm-equal.md) | Shown four digits in one frame and asked, the machine says the third where the first two are the same and the fourth where they differ. |
| Hit | [algorithm-hit.md](algorithm-hit.md) | The machine hits whatever comes at it, wherever the two of them are, since a function is written in offsets and nothing else. |
| Loop | [algorithm-loop.md](algorithm-loop.md) | The machine taps in the frame after every `go` and runs `done` after a `stop`: the cues a cycle, the second cue a function over its call, the actions held as connections under a neighborhood policy that makes no action a neighbor, with no counter. |
| MNIST | [algorithm-mnist.md](algorithm-mnist.md) | An image channel with two spatial dimensions and two base neurons, black and white, every pixel firing one of them; runs of one color become lines, lines become strokes and corners, and so on up; a digit action taught by demonstration and resolved by a vote. |
| Stocks | [algorithm-stocks.md](algorithm-stocks.md) | A price channel per instrument with own and disown as its actions, a world that runs the right action wherever the machine has none, and a reward scoped to the channel and the frame. |
| Text | [algorithm-text.md](algorithm-text.md) | A stream of letters: triples at the base, a pair never paying, and stretches of any length, each letter's function naming the interneuron a frame before. |

# 10. Further reading

Each document is written in the terms of this specification and references its keys.

| Document | What it holds |
|---|---|
| [algorithm-remarks.md](algorithm-remarks.md) | The theorems, and the commentary on why the design is shaped this way, keyed by the same D and R numbers. |
| [algorithm-evaluation.md](algorithm-evaluation.md) | The falsifiable claim, the risks with what would be done about each, and the open questions. |
| [hippocampus.md](hippocampus.md) | An addendum: the second organ, running beside this machine over the same neurons, with rules keyed **H**. |
