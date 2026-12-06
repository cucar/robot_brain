# Universal Compression with Actions and Rewards (UCAR)

UCAR is an algorithm that detects patterns in space and time, and gives each pattern that keeps recurring a
neuron of its own. Those neurons are symbols too, so the patterns they form get neurons in turn, level by
level, and what the machine sees comes to be stated more and more briefly. A pattern is held as how its parts
stand relative to one another, never where they stood, so a pattern learned at one position is known
everywhere. Every neuron also remembers what followed it and what reward that earned. Each frame, the neurons
that describe the present say what usually comes next and how well it paid, and the machine acts on the best
estimate. That is the whole algorithm: it compresses what it sees into names, and acts on what the names have
learned.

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
board into the call's history. Each node bead of a function has a permanent monotonic **phase** (`phase_id`), and
an advancing cycle's call tracks its **lap**, **step**, and **stretch**. A function's **relation** matches board
edges by top-of-stack gate and symmetric stack error fit. Where a function is general it leaves a **variable**, a
node whose neuron changes from one occurrence to the next and is filled by what stands there. The interneurons
are nodes like any other, so functions compose hierarchically over their calls, and the dictionary is a hierarchy
of named threads and loops.

**A function is a procedure in a very small language.** Its instructions are the base symbols, each at a
position in space and time; a line may call another procedure at a position; a variable is bound where it is
first read and tested where it is read again; a cycle is a goto to a line already read, run while its test
holds. There is no return value: a procedure's effect is what it expands to, and what follows
it is held outside it, as connections from its call. Recognition matches along the thread from any matched
relation, and expansion walks it in either direction from any phase.

What no function covers is the **apex**: the machine's state at a frame, the situation it is in, and the set
that infers the frame to come. Every neuron records what followed its activations along with their rewards.
Each frame, every activation still on the apex connects to what stands on the apex
now, building a network of apex-to-apex connections. The machine expands the inferences those connections make
and resolves them at the base, matching them against what is observed. One winner is resolved per dimension, and
the machine outputs them: the actions and the events it infers. The environment executes the actions, and
reports what ran, what was observed and what it earned.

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

**A function is what has happened, and a connection is what followed.** A function is an origin-free continuous
thread or pure loop of relations across space and time together (D15). A new call starts only once strictly more
than half of its relations match (`matches > misses`, D54), and a live call in time then extends step by step
through its edge stack as later frames arrive. An open thread grows and shrinks cleanly at either end in both
space and time (R50), while what followed any activation is held on its neuron as connections with an estimate
(D25), and the reward lives there, where the choice is.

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

A connection of a neuron names the neuron that stood on the apex at an offset after it (D25). It holds two
numbers: strength and earnings. Strength is the number of times the connection was seen. Earnings are the total
reward paid in those frames (R31). Its estimate is its earnings over its strength, the average reward per time
seen. Every frame, each neuron standing on the apex infers from its connections what follows it (R36). If an
inference names a neuron above the base, it is expanded down to the base neurons it stands for (R28). The base
neurons inferred at the frame ahead are then resolved into the machine's output. In each action dimension the
machine outputs the action inferred there with the largest estimate (R47). In each event dimension it outputs the
event the most inferences name there, and reads no estimate. That is the whole of it: **act on the best
estimate you hold, for the situation you are actually in.**

**Inference does not inhibit.** What a connection infers covers nothing. Only a call recognized at the present
covers, and only what has happened (D54, R40). An action is chosen by connections and their estimates, never
by a function: a function records what was done, afterward.

**A reward pays frames and channels.** It arrives with a frame and may name the action channels it pays and the
span of frames it pays over (D35). A reward that names no channels pays every action channel. One that names no
span pays as far back as any neuron can still see, the longest reach in time the machine holds. The share of it
reaching each frame of the span falls linearly with that frame's distance from the one it arrived in, and lands
on the connections written at that frame (R33).

**Compression decides which neurons exist, and the neurons hold the connections.** A situation that recurs is
named by a function. The function's interneuron then stands on the apex for it, and holds connections of
its own. Until then, the neurons that make up the situation each hold their own (R35).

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
> of the world: time or an axis of space. Every world has time. An input arrives laid out over the activation
> dimensions of its channel, and the layout says which inputs are beside which, and at what distance. The
> activation dimensions are declared in a fixed order, time first.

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
rewards for actions already run (D35). An event dimension carries what was observed, quantized to its buckets.
An action dimension carries the action that ran.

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
held. When the world does not know, the reward pays every action channel over the longest span any neuron is
active for. A scoped reward reaches only the base actions of the channels it names.

# 3. Machine

The machine is a processor with its own memory and a population of **neurons**, each a processor with a memory
of its own.

**The machine** carries what passes between the world and the neurons, holds the dictionary, and weaves the
connections between neurons. It runs two procedures once per frame, **recognition** and **inference**. Each
frame is one wave through the neurons. It rises through the frame as recognition, runs forward into the frame
ahead as inference, and comes down to the base as expansion, where one winner per dimension is output.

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
> memory of its own, and that memory holds a history (D18), relation indexes over it (`hist_index` and, for
> interneurons, `inner_index`, D47), outgoing `listeners` (R53) and `used_by` back-references (R38), its
> connections (D25), and—for an interneuron—its owned function definition(s) (`defs`) with monotonic per-neuron
> counters `next_phase_id` and `next_rel_id` (D15, D53). It is a base neuron (D52) or an interneuron (D53).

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
> | **phase** (`phase_id`) | Which bead of the function's definition is active, a monotonic never-reused `u32` allocated per `Neuron` (`0` for a base neuron). Uniquely disambiguates even when `R43` places multiple definitions on one interneuron, so a Call carries no `FuncId`. Used by relations (D34), connections (D25), and inference (R36). | Function definition (`Neuron`) |
> | **lap** | Which pass round an advancing cycle (`0, 1, 2, …`; always `0` for open threads and closed shapes). | The fit (board edge stack / call) |
> | **step** | Position along the call's ordered traversal (`0..stretch - 1`), combining phase and lap. | The fit (board edge stack / call) |
> | **stretch** | Total steps covered by a call (`covers.len().max(1)`). Applies to space and time alike: fixed once a spatial call finishes, growing while an advancing temporal cycle unfolds. **Never stored on edges, relations, or history rows.** | The Call Activation on the board only |
> | **pose** | A neuron together with its `phase_id` (and `lap` on an advancing cycle). | Activation / board edge frame |
> | **Edge** | A concrete board instance between two adjacent base activations `{base_a, base_b}` with a fixed base touch-point `offset ∈ {-1, 0, +1}^d` and lifted activation stacks on both ends (`end_a`, `end_b`). | `Board` |
> | **Relation** | A function definition link (`FuncRelation`) with a local monotonic `RelId`, directed `offset`, and typed `RelStackFrame` specs on both ends (D34). | `FuncDef` (on interneuron) |
>
> **A call carries `covers`, its `phase_id` / `lap` / `step`, and its `stretch`.** A base activation covers itself
> (`stretch = 1`, `phase_id = 0`, `lap = 0`, `step = 0`). A call activation covers its matched child activations in
> canonical thread order (`covers`), and stands at the frame of its latest covered activation for board retention
> (D9). Nothing in a phase, lap, step, or stretch costs (D13).

> **D9 — Activation window.** An activation at position `f` in time has two spans. It **stands on the board**
> through `f + S`. `S` is the **board span**: the longest reach in time among the neurons the machine holds
> (D4). A neuron's reach is the longest any activation of it has had. A neuron counts for as long as it lives,
> with or without an activation open (R38). The board span is one number for the whole machine: every
> activation stands that long, whatever its own reach. For that long a fit may land on it, and an interneuron
> whose reach extends to it sees it. The board span goes up in the frame a call fires with a longer reach. It
> goes down when the neuron that had the longest is decommissioned. It is **open**, connecting, through
> `f + reach_t`, its own reach in time (D4): a neuron learns what followed only as far as it sees. Two things
> reach it while it is open, one frame at a time, by the connect call after Pass 2 finishes (§7.1):
>
> | Input           | Description                                                                                                 | References |
> |-----------------|-------------------------------------------------------------------------------------------------------------|------------|
> | the apex        | What stands on the apex of that frame within reach (R27, D25), while the activation is uncovered; in the frame it is covered, the neuron that covered it (D10). | D25, R31   |
> | the rewards     | For the actions of that frame, and of earlier frames the reward spans, each at the distance its frame names. | R29, R33   |
>
> The machine holds the activation open, not the neuron. There is one open activation per `(ActId)` on the board,
> holding: its `neuron`, its `pos` (latest covered frame for board retention), `strong`, `covers`, its age, and the
> age it was covered at, if it has been (`covered_by`). An interneuron's Call carries no `FuncId`—its `phase_id`
> uniquely identifies its definition and bead even under `R43` reuse—and holds what expansion reads (R28): its
> covered child activations (`covers`) and bound variable arguments.
>
> **Age is per activation, and a neuron can carry several ages at once.** An activation's age is the frames
> elapsed since the frame of its position, `0` through `reach_t`; a new activation is the one at age 0, base and
> interneuron alike.
>
> **Covered at** is the age at which the activation was covered (D24), none until then. Covering **one** relation of
> an activation immediately covers that activation in **both** space and time (at most one Call per activation,
> D24). Covering comes after the activation has fired (R27), and nothing undoes it: later functions may name the
> call that covered it (D10), and it never returns to the apex. So this one number says for every frame of the
> window whether the activation stood on the apex there: it did at every age before it, and at none from it on.
>
> **An open activation carries no commitment beyond that.** It infers once, at age 0, and the machine keeps
> what it inferred (R45); what it does for the rest of its life is connect to what ran, in the `connect` call.

There is no rest value. A dimension where nothing happens supplies no symbol, and silence is what expansion
assumes for anything no node states.

> **D40 — Strength of an activation.** An activation is **strong** when the environment reported it, and
> **weak** when an inference named it (§8.5). That holds for events and actions alike: an event and an action
> the machine infers are both weak, and the input replaces both. The neuron is the same either
> way: a weak activation is an activation of the neuron the environment would have reported.
>
> **A weak activation is an input of its frame like a strong one.** It is in the neighborhood of everything that
> fires within reach of it, at whatever offset, so it enters histories, and functions name it and price it like
> any neighbor; its neuron is called with it, it may be covered, and it may stand on the apex and vote once
> (R46), with the connections its neuron's strong activations strengthened. **It differs in one thing: it lasts
> its one frame.** It is not open afterward: it writes no connection, nothing connects to it, and no reward
> reaches it (R31). **It covers nothing** (R40).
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
> its tip `phase_id` / `lap` / `step`, its `stretch = covers.len().max(1)`, and its **arguments** (activations
> bound in its function's variables on that occasion, D10, D38). It is made in one of two ways and is the same
> thing either way. **Recognized**: the election accepts a fit (R24), and the call neuron fires once, at the frame
> of the latest activation the fit landed on, at age 0, as strong as what it covers (D40, D53). It costs nothing
> of its own (D13); its arguments are what stood in the variables. **Inferred**: a connection names the call
> neuron at a `phase_id` and offset, and an expansion reads the call there weakly (R36), walking its thread in
> either direction from that `phase_id` (R28). A call carries no `FuncId` and no copy of its function's
> definition: what it is stands on its interneuron, and what it records is what lifting and expansion need (D9).

**A function is recognized or inferred, and both kinds of member take part in both.** Recognized, a function
says that its events stood and its actions ran. Inferred, it is expanded (R28): its actions stand inferred as the
machine's output and its events beside them, both weakly, and the input makes strong what ran and what was
seen. What follows any activation is held on its neuron as connections (D25), one kind, and an inference is a
connection read.

## 3.4 Spacetime

> **D4 — Reach.** How far an activation sees, in each activation dimension (D1), and in all of them at once. A
> base activation sees one position: the positions within one of it (`-1`, `0`, or `+1`) in every dimension of
> space, in this frame and the frame before. Every board **edge** is born at this base level between an adjacent
> pair of base activations `{base_a, base_b}` with a fixed direction-only offset in `{-1, 0, +1}^d` (D6).
>
> **Reach is not used for recognition above the base.** A call never scans the board out to a radius; it sees only
> the active edges **lifted** onto it in place from the activations it covered (D55, D10). `reach` and `reach_t`
> remain only for board retention span (`S`, D9) and future `Connections` (D25): a call's temporal reach spans back
> to the earliest frame of anything it covers (stopping at one lap on an advancing cycle), and the same number
> `reach_t` runs forward as the span over which its neuron connects (D9, D25).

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
> *(Connections in D25 still store full signed multi-frame offsets between apex activations out to `reach_t`.)*

> **D5 — Adjacency.** Two base activations `base_a` and `base_b` are adjacent when they differ by at most `1` in
> every shared activation dimension (`offset ∈ {-1, 0, +1}^d`), are distinct activations (two different channels at
> the same `(t, x, y)` are adjacent at `offset == 0`, an association), and the neighborhood policy allows them
> (D50). Each adjacent base pair spawns **one first-class `Edge`** on the `Board` (D55).
>
> **Above the base, adjacency is strictly lifted edges.** Each activation is covered by at most **one** call, in
> both space and time (D24). When a call covers an activation, it is pushed onto that end's stack of every
> remaining active edge touching the covered activation (D55, D10). Any active edge whose **both** ends are covered
> by the same call is immediately **absorbed**—removed from the active board (never lifted as a self-edge) and
> recorded in the call's `HistoryRow.absorbed` (D18). Two calls are adjacent on the board if and only if one or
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
> | future | a holder of that kind may hold a connection to a target of that kind (D25)   | what inference reads      |
>
> With every entry on, anything may be a neighbor of anything and anything may connect to anything. An entry
> off removes that kind of target from that kind of holder's neighborhoods or connections, and nothing else:
> what stands on the apex infers in every setting (D49), and the policy restricts only what it reaches.

> **D26 — Neighbor.** A neighbor of an activation is the opposite end of an active board `Edge` touching it (D5,
> D55), carrying that edge's full lifted stack (`end_a` / `end_b`) and direction-only `offset ∈ {-1, 0, +1}^d`.
>
> **A neuron can be its own neighbor.** Two distinct activations of one neuron at nonzero spatial or temporal offset
> (`W —(+1,0)— W` or `a —(t=+1)— a`) are connected by an edge. Offset zero in every component connects only distinct
> activations at the same `(t, x, y)` (for example, different stock channels firing on the same frame). Above the
> base, multiple distinct base touch-points lifted between the same two calls remain distinct first-class `Edge`s,
> each keeping its own fixed base touch-point `offset` and end stacks.

> **D7 — Neighborhood.** The set of active edges touching an activation when it activates is its **neighborhood**
> (recorded in its `HistoryRow.edges`, D18). In a text stream with time alone, `s` in `p a r i s` sees its edge to
> `i` (`offset_t = +1`). In an image stream with `(t, x, y)`, a base pixel sees edges to its 8 spatial neighbors in
> this frame and its 9 neighbors in the frame before. As later frames create new edges touching an activation still
> on the board, those edges append to its `HistoryRow.edges` so both past and future edges are visible in history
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
>   into a neuron's `HistoryRow`, `act` is replaced by `neuron_id` so history outlives the board. `stretch` is never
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
> 3. **Self-Stripping Rule (for `F`'s own Call `C1` only):**
>    - *Pass 1 (Finding + Extending `C1`):* Any active `Edge` whose top frame on one end is a live Call `C1` of `F`
>      automatically notifies `F` itself as a self-extension candidate (no `listeners` lookup needed). When `F` tests
>      that edge against its next expected relation from `C1`'s tip `phase_id`, **`F` strips its own top frame `C1`
>      off that end** (e.g., `[y1, C1(F1)]` → `[y1]`) before running the hard gate and stack error below.
>    - *Pass 2 (`Join` & cycle closing on `F`):* When `F` inspects its own Call `C1`'s outside `HistoryRow.edges`
>      touching `phases.front()` or `phases.back()`, `F` strips its own top frame `C1` off `C1`'s end (and off
>      *both* ends for `HistoryRow.absorbed`) to expose the underlying edge as the candidate `FuncRelation`.
>    - **No other function may ever strip `C1`**, preserving complete isolation across unrelated functions.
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
> *(Deferred post-Static proof-of-concept: non-static relation generalization—such as `Scaling` proportions with
> median geometric cartoonization and `Periodic` / lap-variable refactoring—will layer onto `RelStackFrame` once
> the Static core is proven.)*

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
> from the active board (never lifted onto `C` as a self-edge) and recorded in `C`'s `HistoryRow.absorbed` (with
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
> **A function is not a neighborhood.** A neighborhood is what one activation saw where it fired, bounded by `H`; a
> function is a durable claim owned by an interneuron. What followed is in neither, and is held as connections (D25).
>
> **A function is a procedure.** Read as code, its fixed beads are instructions, its variables are assignments
> (D41, D44), and a loop is a goto back to its first bead while its closing relation holds (D54). It returns
> nothing: what it does is what its expansion reads (R28), and what comes after it sits in connections from its
> call (D25). Straight-line threads and pure loops live inside one function; branches and multi-loop programs
> compose hierarchically over calls.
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
> **It fires once per accepted fit**, at the frame of the latest covered activation, at age 0, covering its matched
> activations immediately in both space and time (D24), absorbing internal edges into `HistoryRow.absorbed` and
> lifting outside edges in place (D55). Where an arriving activation extends a live call in time (via the
> Self-Stripping Rule, D34), the same call extends in place, incrementing its `step`/`lap`/`stretch` and updating
> its existing `HistoryRow.inner` (D18) without spawning a second call. The call costs nothing of its own: its
> failures, partial errors, and bindings are its cost (D13).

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
> activations on the apex (D10), and holds its own `history`, `hist_index`, `inner_index`, and `connections` like
> any neuron. Its connections are keyed by `phase_id` (independent of `lap`, D25).

## 3.8 Apex

> **D49 — Apex.** The activations of a frame that no accepted call covers, base neurons and interneurons
> alike: a base neuron no function found worth naming stands in it beside an interneuron many layers deep.
> It is the machine's whole state at that frame, and it has four names for the four things it is. It is the
> **frontier**, looking back: everything underneath it is recovered by expanding it, so it is what the cost
> is read over (D12). It is the **situation**: what connects to what ran and what votes (D24). It is the
> **wavefront** of recognition: where Pass 1 and Pass 2 stopped (R26), and from where the wave runs forward, each
> activation of it reading its own connections ahead. And it is the apex, the top of the hierarchy as it stands.
> Because covering one relation immediately covers an activation in both space and time (D24), an activation that
> is covered leaves every role at once (D10, D24).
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
>    edge whose both ends are covered by the same call is absorbed off the board into `HistoryRow.absorbed` (D55);
>    every remaining outside active edge has the call pushed onto that end's stack **in place**, keeping its exact
>    fixed base touch-point `offset ∈ {-1, 0, +1}^d` (D6, D55). Because covering is strictly 1-to-1 (at most one
>    call per activation), lifting never forks an edge and never creates synthetic shared-activation edges.
> 2. **Silences it from voting (inhibited):** resolution reads the covering call's standing inferences, not its own
>    (D24, R46), falling through only where no call over it speaks in a neuron dimension (R48).
> 3. **Stops connecting after one last connection:** its `HistoryRow.covered_by` is set to the covering call's
>    interneuron (`Some(F)`, D18). In the frame it is covered, the activation connects once more to the interneuron
>    that covered it (at the D6 offset, taking that frame's reward, R31), and writes no further connections
>    afterward.
>
> **A call is inhibited where a parent call covers it**, identically to a base activation.
>
> **What stands before coverage stands.** A neuron is covered only after it has fired (R27). Coverage acquired at
> a later age revokes nothing before it: the connections the activation strengthened while uncovered stand, and
> a reward for one of those frames still reaches them (R33).
>
> **One exception, on being heard alone.** Every activation infers at its age 0, inhibited or not, and the
> machine keeps what it inferred (R45). An inhibited activation's inferences are heard in a neuron
> dimension only where no call over it has anything for the frame ahead in that dimension (D24, R48), as a newly
> allocated interneuron has nothing until something has run under it.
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
> edges between its covered activations, absorbed into `HistoryRow.absorbed`, D55), and the fixed activations they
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

**It holds nothing about the future.** A function is what has happened. A neuron's connections, what followed
its activations, event and action alike, and what the actions earned, are in neither the graph nor the
dictionary (D25), and neither is an inference that did not run (R32).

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
> - **Extending a live Call in time (via Self-Stripping, D34):** Once a Call `C1` of `F` exists on the board, any
>   subsequent frame bringing an active edge touching `C1`'s live tip (`[y, C1(F)] — [x]`) triggers `F` via the
>   Self-Stripping Rule (stripping `C1` off that end to expose `y`), extending `C1` in place by one step/lap and
>   updating `C1`'s existing `HistoryRow.inner` (D18) without creating a second Call.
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
> and removed, other active edges between covered activations are absorbed into `HistoryRow.absorbed`, and outside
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
> relation checks, or `< 3` sole-relation checks), an edge on neuron `N`'s `HistoryRow` counts for function `F`
> only when that row was not already covered by a different parent (`covered_by == None || covered_by == Some(F)`).
>
> **Every structural change (`Join`, `Leave`, `Cut-Split`, `Inline-Merge`, `Create`) is priced strictly by `D13`
> compression worth—nothing moves on a tie (R54).**

**This is the only valuation in the design**, read by three rules:

| Read by | Over | Against | Settles |
|---|---|---|---|
| Election (R22, R24) | candidate fits | the active board | which calls are elected and cover edges |
| Pass 2 Lifecycle (R50, R54, R18) | relations & threads | interneuron + member `H` histories | `Leave`, `Cut-Split`, `Inline-Merge`, `Join`, `Create` |
| Match (R49) | an inferred call | frames it reaches back into | whether the inference is proposed |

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
>    `HistoryRow.absorbed`, and pushes the Call onto the stack of every remaining outside active edge **in place**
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
> every relation is taken. *(Note: variable/non-static refactoring R52 is deferred until after the Static core is
> proven.)*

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

> **R4 — `H` is the only free parameter.** One thing is the designer's to pick: `H`, the depth of every
> neuron's history (D18). Nothing else is. The alphabet (D1) states the
> problem and is not a knob. The reach (D4), adjacency (D5) and the offsets (D6) are fixed: a base neuron sees
> one position in each dimension, and an interneuron one beyond what its function covers, each through the
> calls that stand there (D4). The precision `P` and
> the neuron capacity `N` are the hardware's (§3). The neighborhood policy (D50) and the action policy (D51) are
> declarations like the alphabet: each states the kind of world the machine is in, and neither is a knob. **No
> rule introduces a constant, a threshold, a window or a cap of its own.**

A base neuron sees one position because that is where every longer distance comes from. A relation across a
stretch is a chain of relations of one, each a function of its own or part of one, and the interneuron over the
chain sees one position beyond it, so its relations span the stretch in one offset. Every distance the
dictionary holds is built this way, level by level, and none is declared. Where a stretch is unpredictable
in its middle, a variable has to form there before the stretch can be covered (R52), and that is
the price of seeing one position: a deeper hierarchy, never a number nobody can derive.

# 4. Neuron

What this section defines belongs to one neuron: what it holds, and what it records. Each neuron holds its own
`history`, `hist_index`, `inner_index` (for interneurons), `listeners`, `used_by`, `connections`, and—for an
interneuron—its owned `FuncDef`(s) (`defs`), `next_phase_id`, and `next_rel_id`.

## 4.1 Interface

A neuron is a symbol, and a type (D2). **The machine reaches a neuron through its interface (`Thalamus`):**

| Call | Description | References |
|---|---|---|
| allocate neuron | Allocate a free interneuron immediately when `Create` or `Cut-Split` builds a function, installing its `FuncDef` and registering `listeners` / `used_by`. | R16, R50 |
| activate | Activate a batch of newly fired base activations or Calls together (once peer Calls have lifted each other's edges): write their `HistoryRow`s (`edges`, `absorbed`, `inner`), refresh `hist_index` / `inner_index`, and return edge strengths. | §5, R20 |
| update row | While an activation/Call is still live on the board, append new causal observations to its existing `HistoryRow` (`inner` on temporal extension, new outside `edges` on later frames, `covered_by` when covered). | D18 |
| forget / rewrite | Bounded `H`-row and `FuncDef` schema maintenance on `R38` decommissioning (stripping dead neurons from stacks and `history`) and `Cut-Split` / `Inline-Merge` stack relabeling. | R38, R54 |
| connect | After Pass 2 finishes, for every open activation at age 1..`reach_t`: strengthen connections to the apex while uncovered (or one last connection on coverage) and deliver rewards. | §7.1, R31 |
| infer | After Pass 2 finishes, for every activation at age 0: return its standing inferences. | §7.2, R36 |

> **R1 — Batch activation.** Base activations of a frame activate together at the start of Pass 1; each round's
> newly elected Calls activate together in batch (in both Pass 1 and Pass 2 `Create` waves) *after* all Calls of
> that round have lifted their edges, so peer Calls observe symmetric lifted edges on both ends when writing their
> `HistoryRow`s.

## 4.2 History

> **D18 — History.** A neuron's bounded ring buffer (`VecDeque<HistoryRow>`) of its last `H` activations, oldest
> first. Strictly **1 `HistoryRow` per activation/Call**:
>
> | Field | What it holds |
> |---|---|
> | `act` | `ActId` of the activation on the board |
> | `phase` | `PhaseId` of this neuron that fired (`0` for base) |
> | `covered_by` | `Option<NeuronId>` — parent interneuron that covered this activation (`None` if standalone) |
> | `edges` | `Vec<EdgeSnapshot>` — outside active `Edge`s touching this activation (full stacks, storing `neuron_id` so history outlives the board; never storing `stretch`) |
> | `absorbed` | `Vec<EdgeSnapshot>` (Calls only) — active `Edge`s whose both ends were covered by this Call (removed from the active board, preserved for Pass 2 cycle closing, D55) |
> | `inner` | `Vec<(RelId, f32)>` (Calls only) — inside relations of this interneuron keyed by monotonic `RelId` → observed hit score (`1 - error` on hit, `0.0` on miss; multi-lap calls accumulate hits per lap) |
>
> **Live causal updates vs. no fabricated observations:**
> - While an activation or Call is still live on the board, new causal observations update its existing `HistoryRow`
>   in place (no-op if already evicted from `H`): new `inner` hits when a temporal Call extends, new outside `edges`
>   arriving on later frames, and `covered_by` when a parent Call covers it.
> - We never retroactively mutate a Call's coverage (`cover_by_join` does not exist), never retroactively backfill
>   `proportion` onto past edges once a temporal cycle ends, and never fabricate observations that did not occur.
> - Bounded `H`-row schema maintenance (`R38` `forget neuron`, `Cut-Split` / `Inline-Merge` stack relabeling and
>   real `inner` carry-over) updates decommissioned neuron references across the last `H` rows without fabricating
>   events.
>
> **`H` is declared once for the machine and is the same for every neuron (R4).** It counts that neuron's **own
> activations**, not frames, evicting the oldest row once `len == H`. The neuron's connections are not in the
> history and `H` does not bound them (R31).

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

## 4.4 Connections

What follows an activation enters no cost (D12) and no test. It is held only here, as connections: what stood
on the apex in the frames after it, event and action alike.

> **D25 — Connections.** A neuron holds, per phase of its own and per `(neuron, offset)`, the neuron in its
> phase, one **connection**: a **strength**, the number of times an activation of the neuron in that phase saw
> that neuron stand on the apex at that offset, and its **earnings**, the total reward the actions of those
> frames received. Its **estimate** is its earnings over its strength,
> and is read, never stored. The offset is a full D6 offset from the holder's activation's position: positive in
> time, because what is connected to comes after, and signed in every other activation dimension. A connection
> to a call names it in its phase and is at its offset (D53, D34). **A connection reaches as far as a
> neighbor does, in every dimension at once** (D4): an activation connects to what stands on the apex within
> its reach in every activation dimension the two share, the window in time (D9) and the same reach in every
> other, and to nothing beyond it. What is connected to may differ from the activation in several dimensions,
> as a neighbor may (D5), so a thing that moved is connected to where it went: that is where displacement is
> learned. **A connection is written only where the future table of the policy admits the target's kind among
> the holder's kind's connections** (D50). Nothing about any one activation is kept. A call's connections are
> keyed by its `phase_id` (independent of `lap`, D8), and a call a connection names is named by its
> `(neuron, phase_id)` the same way. So a cycle's call standing at one bead of the cycle learns apart from one
> standing at another, in one neuron (D48), and a running cycle learns what follows each of its beads once,
> for every length it reaches. An open thread in time does the same: its call at one `phase_id` learns and infers
> apart from its call at another (D54).
>
> | Component | Description                                                                              |
> |-----------|------------------------------------------------------------------------------------------|
> | key       | `(holder_phase_id, target_neuron, target_phase_id, offset)`, the offset strictly positive in time |
> | strength  | the number of exposures: the times an activation saw that neuron on the apex at that offset |
> | earnings  | the total reward those exposures received                                                |
> | estimate  | earnings / strength, read whenever the connection is read                                |
>
> Every neuron holds them, base events and base actions included.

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
> on the board, that earlier activation's live `HistoryRow.edges` and `hist_index` also record the new edge (D18).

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

**The active board** holds every uncovered activation within the board retention span `S` (D9) and every active
`Edge` among them (D55). There are **no artificial level buckets (`level: u32`)** and **no separate Space-before-Time
passes (`inside: bool` halves removed)**: Space, Associations, and Time live together on one unified active board,
and pure compression efficiency decides what compresses first.

**The machine compresses a frame in two unified passes:**

| Pass | Step | Description |
|---|---|---|
| **Pass 1 — Recognize** *(to fixed point; zero definition changes)* | activate batch | Activate all unactivated activations together in batch (frame base activations first, then each round's newly elected Calls once peer Calls have lifted their edges, R1, R20). |
| | find & fit | On active `Edge`s touching newly activated nodes, look up `listeners` on both ends (`+offset` and `-offset`)—plus notify `F` directly via Self-Stripping whenever a live Call of `F` sits on top of an edge (D34, R53)—and fit every reached function (D31, D54). |
| | elect | Run Greedy Cover (D28, R24) over all eligible fits (`matches > misses`, per-edge `error < 0.5`). Winning Calls immediately cover their activations (1-call-per-activation), remove matched edges, absorb internal edges into `HistoryRow.absorbed`, and lift outside edges in place (D55). Repeat Pass 1 while any newly elected Call remains unactivated. |
| **Pass 2 — Learn** *(strictly on what remains; never re-enters Pass 1)* | Step 2a — `Update` | On Pass 1's activated interneurons **plus** every interneuron in `used_by` of any neuron that activated this frame: run Thread `Leave` (R18), Symmetric `D13` `Cut-Split` & `Inline-Merge` (R54), and Thread `Join` (R50). **No retroactive `cover_by_join`**: Pass 1's already-activated Calls are never retroactively mutated. |
| | Step 2b — `Create` waves | Repeatedly pick the single best uncovered standing `Edge` between already-activated nodes (strength `>= 3`, not already held by any listener's `FuncDef.rels`; `is_cycle = true` immediately if `end_a == end_b` and `offset != 0`) → allocate/reuse 1 interneuron (`R16`/`R43`) → **immediately Fit & Elect it** on the remaining board (guaranteed `>= 1` Call, no unused interneurons). When no more edges between already-activated nodes qualify, activate that wave's newly created Calls together in batch (writing their `HistoryRow`s), and repeat `Create` only if edges between those newly activated Calls now reach strength `>= 3` (strictly for new functions, e.g., 4 `#WhiteRow`s → `#WhiteBlock`). Stop when a wave creates nothing. |
| **Post-frame** | connect & infer | Run `connect` (age `1..reach_t`) and `infer` (age `0`) on open activations (§7). |
| | decommission | Decommission every interneuron whose `FuncDef` is empty and whose last activation has left the board (`R38`), scrubbing it cleanly from `used_by` parents and `H` histories. |

## 6.1 Unified Frame Loop & Lifecycle Rules

**A frame settles as a set of uncovered apex Calls and bare activations** (D37, D49).

> **R26 — Unified Space + Time Recognition (No Level Buckets).** There are no hardcoded `level` buckets and no
> separate Space-before-Time pass split:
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
> 2. **Self-Stripping notification for live Calls (D34):** Whenever an active `Edge` has a live Call `C1` of
>    interneuron `F` at the top of one end, notify **`F` itself** directly as a self-extension candidate (no
>    `listeners` lookup needed).
>
> Every reached interneuron is fit on the active board (D31); competing fits over the same active edges are all
> scored and handed together to Greedy Election (D28, R24).

> **D31 — Fitting a function (Origin-Free Thread Walk).** A function reached by Finding (R53) is fit on active
> board `Edge`s (never on covered or absorbed edges):
> 1. **Extending an existing live Call `C1` (Self-Stripping, D34):** If the reached edge has `F`'s own Call `C1` at
>    the top of one end (at `C1`'s tip `phase_id`), strip `C1` off that end and test the stripped edge against `F`'s
>    next relation from `C1`'s tip (passing D34's hard gate and `error < 0.5`). If it matches, produce an
>    extension fit that advances `C1` in place (`step += 1`, `lap` advancing on cycle wrap).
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
>   `HistoryRow`s. Because `listeners` now exposes the joined relation on `F`, `Create` will not spawn a duplicate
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
>   this wave together in batch** (writing their `HistoryRow`s), and repeat `Create` only if edges between those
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
>      definitions and `H` history rows (if a parent thread bridges *across* both halves `F` and `F2` with no link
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
>    - **Action:** Splice `F1.rels` into `F3.rels`, carry over `F1`'s real `inner` hit/miss records onto `F3`'s
>      matching `H` calls (1-to-1 real data), rewrite `[…, F1@p_i, F3@p_F1, …] → […, F3@p_new_i, …]` in higher
>      `used_by` definitions and `H` history rows (same bounded `H`-row pass as `R38`), and decommission `F1` via
>      `R38`.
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
> D24), and any other active edge whose both ends are covered by the Call is absorbed into `HistoryRow.absorbed`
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
>   board immediately (never lifted as a self-edge) and is recorded in `HistoryRow.absorbed` (D55).
> - **Associations (`offset == 0`) at one position:** If 3+ simultaneous channels `A, B, C, D` stand at `(t, x, y)`,
>   the first Call covering `A —(0)— B` lifts `{B, C}` onto the Call (`[B, C1] — [C]`); once `A — B — C` is one
>   Call, the clique chord `{A, C}` is absorbed off the board and Guard 1 (`offset != 0`, R50) prevents closing a
>   fake triangle cycle so `D, E, …` keep joining cleanly into one flat thread!
> - **Deadlocks cannot exist:** Because no activation is ever covered by two Calls, deadlock chains are structurally
>   impossible and all union-find / refusal state is deleted.
> - **Inhibition & apex:** Because 1 Call covers an activation immediately, **covered** and **inhibited** coincide:
>   a covered activation leaves the apex immediately, stops connecting after its one last connection to its coverer
>   (D10), and falls through to vote only if no Call over it speaks in a neuron dimension (R48). Bound variable
>   activations remain on the apex (D10).

> **R23 — Fits against the active board.** Covering takes effect inside Greedy Election as each fit is accepted
> (D28). Because every fixed activation in `fit.covers` is covered immediately (1-call-per-activation), no later
> fit in the round can land on a covered activation or edge. All newly elected Calls of a round are activated
> **together in batch** once Election finishes lifting all their edges on both ends (R1), so peer Calls (such as
> adjacent `#WhiteRow` and `#BlackRow`) see symmetric lifted edges when writing their `HistoryRow`s.
>
> **A later frame reads the past as it stands on the board.** An uncovered activation from an earlier frame still
> within the board span `S` (D9) stands as itself; a covered activation stands behind its covering Call in the edge
> stack, where `F` itself can extend its own live Call via the Self-Stripping Rule (D34, D53) while other
> functions see only the top Call.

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
> `HistoryRow.absorbed`, lifts outside edges in place, and skips/re-evaluates any overlapping lower-ranked fit.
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
after all Calls of that round have lifted their edges on both ends, writing their `HistoryRow`s (`edges`,
`absorbed`, `inner`) and refreshing `hist_index` / `inner_index`. Every activation no accepted Call covers stands
on the apex as itself.

> **R27 — The apex is a frontier.** It is every active activation **that is not covered** (D49, D24), base neurons
> and interneurons alike: the frontier the cost is read over (D12), the one that learns what ran (D25), and the
> one that votes (§8.4). Covering an activation silences it across all roles immediately (its one last connection
> aside, D10). Everything underneath the frontier is recovered by expanding `covers` (R28).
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

**Events and actions run together on the same unified board.** Connections are formed after Pass 2 settles, in the
`connect` call (R31).

---

## 6.5 Decommission interneurons

> **R38 — Decommissioning & Scrubbing.** An interneuron is decommissioned after the frame's `connect` and `infer`
> calls (§7) once its last `FuncDef` leaves the dictionary (via `R18` or `Inline-Merge`, R54) and its last
> activation leaves the board (D9).
>
> When an interneuron `D` is decommissioned, the machine cleanly scrubs `D` from every parent in `D.used_by` and
> every `H` history row referencing `D`:
> - **Top-level references (a parent `P`'s `FuncDef` has `D` at the top of a bead/relation, or names a removed
>   `phase_id`):** remove the dead relations naming `D` via end-pop (if at `front`/`back`), loop-open (if `P` is a
>   loop), or Cut-Split (if interior—keeping `P`'s longest surviving segment if `>= 1` relation, or cascading
>   decommission onto `P` if `P.rels` becomes empty).
> - **Lower-stack references (e.g., `[W, HBar, SubShape]` where `HBar` died but `SubShape` at the top survived):**
>   strip the dead `NeuronId` frame out of the stack (`[W, SubShape]`) in both `FuncDef` and `H` history rows so no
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

# 7. Connect and infer calls

Once Pass 2 has finished, the machine calls every open activation once more, and what the neuron does
with that call is the whole of this part. Which call it is depends on the activation's age, and the two never
meet on one visit:

| Call    | Description                                                                                                                            |
|---------|----------------------------------------------------------------------------------------------------------------------------------------|
| connect | At every age from 1 to `reach_t`: the activation connects to what stands on the apex this frame, with any reward at its distance (R31, R33). It returns nothing (§7.1). |
| infer   | At age 0, and only then: the activation returns what its neuron is connected to at every offset, each with its strength and estimate: its inferences (R36). It writes nothing (§7.2). |

**Nothing is written at age 0 and nothing is returned after it.** A connection's offset is the activation's age,
and an offset is strictly positive in time (D25), so the visit at age 0 has nothing to write, and a reward
share at distance `d` lands at offset `a − d`, which at age 0 is offset 0 again (R33). The visits after age 0
have nothing to say: the inferences are read once, in the frame the activation fires (R36).

The neuron chooses nothing in either call and is told nothing of what came of its inferences. Choosing among the
inferences of every activation is the machine's, and is selection.

> **R29 — Two frames: infer, then execute and reward.** What is chosen in one frame is output for the next, and
> what ran, with what it earned, arrives with that frame.
>
> | Frame | | |
> |---|---|---|
> | `f` | infer | the frame's events are recognized, `infer` returns the inferences, the inference resolves (R47), and an action is output for the frame ahead |
> | `f + 1` | execute | the input names what ran, and its neuron fires strong in this frame's column |
> | `f + 1` | reward | alongside this frame's events, every uncovered activation open connects to the apex; what the action earned arrives as this frame's input, and the connection it strengthens takes the reward in the same write (R31) |
>
> **The reward is part of the frame the action ran in.** The environment reports what it observed and what the
> action in effect during that frame earned together, so an action is never on the books without its outcome,
> and no activation has to stay open for a reward that arrives later than the action it pays for (D9).

## 7.1 Connection

**The machine calls `connect` on every open activation at age 1 and beyond**, once per frame of its window, with
two things:

| | |
|---|---|
| the apex | every activation standing on the apex this frame within the activation's reach in every dimension but time (R27, D25). The activation's row takes each at its age, as what followed it, covered or not (D18). Its connections take them only while it is uncovered: one an accepted function covered this frame connects to the neuron that covered it and to nothing else, and one covered earlier connects to nothing more (D10, D25, R31). |
| the reward | any reward that arrived, for this frame and for any earlier frame the reward spans, at the distance each one names. With a reward that names channels comes the action that ran at that frame in each channel it pays. With one that names no channels comes what stood strong on the apex of that frame (D24, R33). |

The neuron writes each apex activation into the row at its offset (D18) and, while uncovered, strengthens a
connection per apex activation: the connection at `(neuron, age)` under its own phase, created at strength 1 or
incremented (R31), and
for each reward share the earnings of the connections it names (R33). For this frame, the connections just
strengthened, in the same write. A share for an earlier frame, at distance `d`, goes into the connections at offset
`a − d`, the activation's age less the distance. An activation covered before the frame the reward arrives in
takes none of it, not for the frames before it was covered either. The call that covered it takes the reward for
what follows it, through its own connections (D10). The share of a
reward that names channels goes into the connection to the action the machine hands it for that frame. The share
of a reward that names no channels goes into every connection the activation wrote at that frame. The activation
keeps nothing of it. **Nothing is decided, priced or compared
here**, and no test is waiting on any of it.

> **R31 — A connection carries an estimate.** What stands on the apex at `f + 1` is not known at `f`: the action
> is settled only when the input names what ran, and the events only when the environment reports them (D40).
> So at `f + 1`, once Pass 2 has finished, **every uncovered activation open at that frame connects to
> every strong activation standing on the apex of that frame within its reach that the policy admits** (R27,
> D25, D50) at its own age (§7.1), and the reward of that frame's actions goes into
> each. An activation covered in that frame connects once more, to the neuron that covered it where that is
> strong, and to nothing else (D10). A weak activation is connected to by nothing: it is a proposal, not a fact.
> That connection binds what the neuron stands for to what followed, formed against what actually stood, so
> **a neuron that inferred something else, or nothing, learns from what happened.**
>
> **A call connects to what follows it like any activation**, its own function's later nodes included once a
> longer function holds them: a connection and a relation to the same node are one fact priced in two
> currencies, the relation in the cost and the connection in the reward, and the reward is learned on the
> connection (R34).
>
> **One activation connects to the apex of every frame it is open through, and one strong apex activation is
> connected to by every uncovered activation open when it stood.** The offset is the age, the distance from the
> activation's position to the frame the call ran, exact (D6), so a neuron open at ages 1, 2 and 3 holds the same
> neuron at three offsets, and the exposure at each age strengthens its own. A neuron that stood at two ages
> over one activation is two exposures: each frame has its own reward, and each connection keeps its own (D25).
> A connection to a call names it in its phase and is at its offset (D34).
>
> **An exposure is written at its age, and an inference stands at its offset.** An activation that saw a
> neuron at age 2 strengthens the connection at offset 2, and an inference at that offset stands exactly 2
> frames after the activation that reads it (R36). So a replay of what was seen at age 2 completes at 2, and
> what it earns lands on the connection it was learned from. Fan-out is the apex within reach: a neuron connects
> to what stood uncovered in the frames after it, as far as it sees in every other dimension, and to nothing
> beneath that, and one exposure per apex activation per frame means a neuron of reach `r` in time holds at
> most `r` offsets per neuron it has seen.
>
> **Making and strengthening are one operation.** A neuron's connection at `(neuron, offset)` has a
> **strength**, the number of its exposures, the times an activation of the neuron saw that neuron on the apex
> at that offset, and its **earnings**, the total reward those exposures received (R33). The first exposure
> creates the connection at strength 1 and earnings 0 and every later one adds 1 to the strength; each share of
> reward adds to the earnings. The estimate is the earnings over the strength, the exact average over the
> connection's exposures, and no rate is chosen. **Nothing leaves.** No exposure is ever subtracted, no strength
> ever falls, and no window bounds a connection: it is the whole of what the neuron has seen follow it at that
> offset, over its life.
>
> **Every neuron holds them, base neurons included.** No operation derives what an interneuron was worth from
> what the neurons under it earned or the reverse, so a connection held only at the frontier would be lost at
> the next allocation. Every neuron keeps its own connections over its own activations (D25).
>
> **A connection dies with either of its ends.** Nothing else removes one (R34).
>
> **A connection wired ahead of any exposure is created at strength 1 and earnings 0.** The walk (R37) is the
> one thing that creates a connection nothing has yet been seen to follow; it is created exactly as a first
> exposure at neutral reward would create it, and from then on it is a connection like any other.

> **R32 — What is learned is what happened.** No inference is credited and nothing is in control: what stood on
> the apex is what every uncovered activation connects to and what its reward lands on (R31), whether that
> activation inferred it, inferred something else, or inferred nothing. Before any function exists the apex is
> the base symbols, so the rule holds across all of development.
>
> **A function earns what its program earned.** It fires when its expansion completes (R30), so what arrived in
> that frame lands on it directly, and what arrived over the frames its program occupied reaches it through the
> span a reward names (R33). That is what makes a multi-frame candidate comparable to a single-frame one.

> **R33 — A reward names what it pays for, and the machine fills in the rest.** A reward (D35) pays the
> channels it names over the span it names, every channel and the whole window when it names none.
>
> **Distance is counted back from the frame the reward arrives in**, `0` being that frame itself, the frame
> whose action the reward is for in the two-frame cycle (R29). **What reaches distance `d` falls linearly with
> `d`**, because the further back a frame is the less likely it is to have caused what arrived. Over a span of
> `S` frames the share at distance `d` is `reward · (S − d) / S`, for `d` from `0` to `S − 1`, so the frame the
> reward arrived in takes the whole reward, the far end of the span takes `reward / S`, and nothing along the
> way takes nothing. A span of one frame is the degenerate case, `share(0) = reward`, and it is what an
> environment that pays each frame's action as it goes reports.
>
> **The whole window is the longest open one.** When no span is named, `S` is the longest reach in time among
> the neurons the machine holds as active, the ones with an activation open (D9). An activation of that
> neuron is open through `S` frames, so the furthest
> back any open activation could have seen an action run is `S − 1` frames, and no share can reach further than
> the connections that would take it. With base neurons alone that is `S = 1`, the degenerate case above.
>
> **Nothing is being divided up.** Every distance in the span is paid, and the shares are not a partition of the
> reward: a reward is not in short supply, and the point of spreading it is not to conserve it but to say how
> likely each frame is to have earned it. What is genuinely responsible recurs and accumulates; what is not is
> sampled once and averaged away. **Each share is delivered, in the `connect` call (§7.1), to every open
> activation past age 0, and the activation picks the connections from its age and the reward's channels.** For
> a reward that names channels, the machine hands it, for the frame each distance names, the action that ran
> there in each of them, from the window it keeps (D24). For a reward that names no channels, the machine hands
> it what stood strong on the apex of that frame. An activation at age `a` takes the share at distance `d`, `d`
> at most `a`, into its neuron's connections at offset `a − d`. **An activation covered before the frame the
> reward arrives in takes none of it**, not for the frames before it was covered either. A call that covers an
> activation is the wider situation the action ran in, and it is the one rewarded: it takes the reward for what
> follows it, through its own connections (D10). A share for a frame before the call fired does not reach the call,
> since a connection names only what follows the activation that holds it (D25). So what the covered activation
> would have taken of that share goes to no one. A share
> of a reward that names channels goes into the connection to that action. A share of a reward that names no
> channels goes into every connection the activation wrote at that frame. At distance `0` these are the
> connections this call strengthens, in the same write; further back they are ones strengthened `d` frames ago
> (R31). An activation whose window has closed is not called, so a share reaches no further back than the open
> activations that would take it.
>
> **A scoped reward reaches base actions of the channels it names, and nothing else.** A connection names a
> neuron (D25). A share of a reward that names channels is delivered only to a connection whose neuron is a base
> action of one of them; a connection to an event or to an interneuron takes none of it. An interneuron belongs
> to no channel (D2), and a share read through its expansion would give a call spanning two channels one
> estimate, read in both at resolution (R47). A reward that names no channels reaches every connection written
> at the frames it pays, the earlier ones as much as the one it arrives in. A machine whose policy lets interneurons be connected to (D50) and whose rewards name channels leaves
> those connections unpriced by them; the two are not declared together.
>
> **Rewards in one frame are independent.** A connection at one `(neuron, offset)` takes the sum of the shares
> that reach it, and nothing coordinates one reward with another.
>
> **The unscoped form is the general case, and the machine sorts out the attribution itself.** An environment
> that knows what it is paying for names it, a stock channel, and the frames a position was held, and the credit
> is exact. One that does not names nothing, and the reward spreads over every channel and the whole window: the
> shares landing on a channel or a distance that had nothing to do with the outcome are noise around zero and
> average out over exposures, while the shares landing on the ones that did accumulate. **No structure is priced
> on either** (R34), so a coarse reward costs accuracy in the estimate and nothing in the cost. What it does
> move is the walk: an unscoped reward carries its sign into every estimate it reaches, so the sign test R37
> reads shifts the same way for all of them, and the walk runs while the world is going badly overall and rests
> while it is going well. That is the meaning of a signed reward, and it is intended.

> **R34 — Two objectives, meeting at one point.** Everything structural is priced in cost; reward prices
> nothing structural and cannot. The machine runs **two** objectives: compression, which decides what structure
> exists, and reward, which decides which of it is executed. They meet at exactly one position, a neuron's action
> connections, and connections enter no cost and are not priced by the one valuation.
>
> **Estimates are not decayed, and not windowed.** A connection's estimate is its earnings over its strength,
> the plain average over every exposure it has had, with no cap, no rate and no horizon; nothing ever leaves it
> (R31). **Non-choice moves nothing**: an action not taken keeps the value it had. What makes an estimate
> specific is the neuron that holds it, not how recent its exposures are: an interneuron's connections are over
> the one situation its function names (R35), and a changed situation is answered by a new interneuron, never by
> forgetting.

## 7.2 Inference

**At age 0, and only then, the machine calls `infer`, and the call returns what the activation infers.** It
reads its own neuron's connections at every offset, out to its reach, and returns each with its strength and
estimate, covered or not. Those are its **inferences** (R36), each naming a neuron, base or interneuron (D25),
and the machine keeps them for as long as the activation is open (R45); at every later age the machine calls
`connect` instead (§7.1), which delivers and asks nothing. A base neuron infers from its own connections like
any other; what it infers is the marginal over every situation it fires in, and it is heard only because
nothing more specific has landed on it. A newly allocated
interneuron has no connections and infers nothing: what it landed on speaks for it (R48).

**An activation's window closes at age `reach_t`** (D9), once that frame's exposure is taken. The window closing
stops the connect calls and drops its standing inferences (R45), and nothing else: no call marks it and nothing
is saved twice.

> **R36 — Inference.** One connection read by one activation at age 0: it names a neuron, base or interneuron
> (D25), and carries the strength and the estimate the connection held then. An activation reads every
> connection its neuron holds, at every offset out to its reach, once, in the frame it fires (§7.2), and never
> again: what the walk wires or a reward moves afterwards is read by the neuron's next activation. The winner of
> every dimension is chosen from the inferences and nothing else (R47).
>
> **An inference stands at its completion, and a connection means what it recorded.** A connection at offset
> `b` was written when that neuron stood on the apex `b` frames after the activation's frame (R31), so an
> inference at offset `b` stands `b` frames after the activation that made it, and at the offset's components
> in every other activation dimension from its position, as a neighbor is read (R28). An inference that names a
> base symbol infers it there. One that names a call neuron infers a call there, in the phase it names, weak
> (D37), and the call's function hangs from it (R28): its nodes at the frames back from it, every one carrying
> the strength and the estimate of the connection it came from, its parameters bound from what stands at their
> nodes where those have happened (D44). What its expansion puts at the frame ahead is what it proposes there,
> and the machine expands no more of it than that (R45): at distance 1 the last thing a function reaches, at
> distance ten the one ten from its end, and the first only when its completion stands its whole length
> ahead. An inference is proposed only where its match holds (R49), and resolution runs at the base and only
> there (R47). **This is what launches a program**, and it is why every offset is read and not the next one
> alone: an activation can start a program only from an offset at least as far out as the program is long, and
> can carry the tail of a longer one to completion from any offset. A situation whose reach is shorter than a
> program never starts it, and that is correct: it cannot see that far.
>
> **Two positions are two voters.** Two activations of one neuron read one set of connections (D11) and name the
> same inference from two positions: in a channel whose only activation dimension is time that is one proposal
> twice, and in a channel with a layout it is a proposal at each of two positions, each resolved where it lands
> (R47).

# Part V — Future: the machine

# 8. Selection

Once every open activation has been called (§7), the machine holds what the apex infers, and it works from
there down to the base alphabet, in this order and no other:

| Step     | Description                                                                                                                                  |
|----------|----------------------------------------------------------------------------------------------------------------------------------------------|
| keep     | Hold every inference an activation returned at age 0 as a standing inference, until that activation's window closes (R45).                     |
| expand   | Expand of every standing inference what comes due: the base symbols it expands to at the frame ahead are what it proposes (R28).                   |
| match    | Read each standing inference's function against the frames it reaches back into; propose it where the function would pay there, strike it where it would not (R49). |
| resolve  | One winner per dimension at the frame ahead: in each action dimension by estimate, in each event dimension by share of voters (R47).           |
| activate | The winner of every dimension fires weakly at the frame ahead (D40), action and event alike, and both are output; the input replaces them, in part or in whole, and what ran arrives with its reward (R40). |

No neuron takes part in any of it. What an activation returned is kept, fit, expanded, matched, resolved and
fired by the machine alone, as the election is the machine's alone (R24), and a neuron learns of the outcome only what
happened (R32).

## 8.1 Standing inferences

> **R45 — Standing inferences.** The machine holds every inference of every open activation, from the
> activation's age 0 until its window closes (D9), and nothing is read twice: these are the **standing
> inferences**, and they are what votes (R46). Each is held as what its connection named, the neuron and its
> completion, with the strength and the estimate it was read with, and the machine expands of it only what
> comes due: at age 0 the part that falls at or before the frame, which is matched against what stood (R49),
> and in each frame after the part that lands at the frame ahead, which is what it proposes there (R47). A
> program a hundred frames long is one standing inference, unrolled a frame at a time. **A standing inference is
> dropped** when its activation's window closes, and when its match fails (R49): a plan holds because it keeps
> being what happened, and nothing is retracted. An inference stands whether its activation is inhibited or not;
> inhibition decides whether it is heard (R46, D24).
>
> **What stands is what was read.** A reward may move an estimate after an activation's age 0, and the walk may
> wire a connection. The neuron's next activation reads them (R36). This one does not. A situation that launched
> a plan keeps proposing it at the estimate it read, until its window closes or its match fails. The rewards the
> plan's actions bring as they run fold into the connection's estimate on the neuron (R31). The standing
> inference does not read it again.

## 8.2 Expansion

> **R28 — Expansion.** A neuron above the base is not yet anything in the base alphabet. Expanding it recovers
> what its function covered and bound, down to base symbols.
>
> **A recognized call expands to what its fit landed on.** The machine holds, with every call on the board,
> the activations its fit landed on and bound, credited or not (D9, R24). Expanding the call is reading them:
> each landed activation that is an interneuron is expanded the same way, through what its own fit landed on,
> and each bound activation is the argument, the neuron that stood there (D37). Nothing is read from the dictionary,
> so a function that has changed since the call fired changes nothing about what the call expands to:
> expansion follows what actually fired, frame by frame, back to where it began, and it ends there, even
> where a function comes back to its own interneuron (§6.7).
>
> **An inferred call expands through its function**, since it covers nothing yet (R36): the `FuncDef` on its
> interneuron whose `phases` contain the call's `phase_id` (R43). Because `FuncDef.rels` is an origin-free
> continuous thread or loop (D15), expansion walks **in either direction** along `FuncDef.rels` from that anchor
> `phase_id` (forward using `+offset`, backward using `-offset`):
>
> 1. **Start** at the anchor `phase_id` named by the connection (R36, D37), at the inferred call's position.
> 2. **Follow** `FuncDef.rels` outward in both directions (negating offsets when walking backward). Round an
>    advancing cycle the laps the phase says (or extrapolating forward from partial matches on the board); a closed
>    shape is read once round (`lap = 0`, D15).
> 3. **Expand** each expanded bead that is an interneuron the same way, through its function. Expand each variable
>    to its bound argument or most frequent member as below.
>
> *(Note: multi-level spatial touch-point expansion details are deferred until after the Static recognition core is
> proven.)*
>
> A fixed node expands to its neuron; a variable expands to its argument.
>
> **Every expansion is exact.** A node is read at exactly the offset its relation names, composed along the path
> from the node the expansion started at, and an expansion many levels deep reads its farthest base symbols
> exactly where the relations along the path put them. Nothing is rounded on the way down.
>
> **Fitting and expansion are one rule read in two directions.** Fitting (D31) lands the function's relations on
> the board from the node the fit enters at. Expansion starts at a node and lands the relations back on the board.
> Both read the function and what the call recorded and nothing else, so what one covered the other recovers.
>
> **This is the one expansion in the design.** It recovers the run from the dictionary and the calls (D12): a
> class to the member bound at its node, a parameter to the neuron bound at its node. And it turns an inferred
> function into a program (R30): the actions it expands to run, and the events it expands to fire weakly beside them
> (D40). It reads the dictionary only. **What travels down with a symbol is what the connection carried**: every
> base symbol an inference's expansion reads carries the strength and the estimate of the connection it came
> from, and nothing is re-weighted on the way down.
>
> **Expansion substitutes the arguments.** A recognized call's arguments stand on the apex, bound, and need no
> substituting. An inferred call brought none, so its variables are bound from what has happened: a parameter
> from what stands at its node where that has happened, and expanded where the node is reached again, which is
> how a value is carried forward; where it has not happened it expands to its most frequent member. A class with no
> argument expands to its most frequent member, the oldest on a tie. A function above that names an interneuron
> alone expands to the call with its arguments left to be bound, and one that names the interneuron and a bound
> activation expands to the call with that argument. **Two words, never one.** A function is **expanded**,
> downward, into what it covers; a connection is **inferred**, forward, into the frames ahead (D25); what a call
> does and what follows it are different directions.
>
> **A connection is read the way a neighbor is.** A connection at offset `b`, read by an activation at its age
> 0 (R36), puts the neuron it names `b` frames after the activation's frame, that is where it completes, and its
> expansion hangs from there, its base symbols at the frames back from it. At a later age `a`, the frames
> elapsed (D9), that completion is `b − a` frames ahead. So the base symbols of a long program reach the frame
> ahead one at a time, in order, each at exactly one age, from one connection and with nothing held: what an
> activation infers beyond the frame ahead it infers again next frame, one frame nearer.

> **R30 — Execution is an expansion**, of the selected function (R47) through its nodes and relations in the
> dictionary (R28). A high function becomes its nodes at the offsets it records, down to base symbols. Its base
> actions are output, each in the frame its expansion reads it in, the nearest being `+1` (R29); its base
> events stand in theirs. Both fire weakly (D40), and the input replaces them: the actions it names as run
> and the events it names as seen become strong, and the rest last their frame. Execution is not a second
> mechanism; it is this expansion read as a program. A weak function's expansion reads no action: what is
> output is chosen by estimate, never by a function that was itself inferred.
>
> **Execution activates what it expands, where it won.** A base action or a base event fires weakly in the frame
> R47 selected it, and an interneuron the expansion passed through fires weakly when its expansion completes, at
> its position, the last frame of what it covers, which is the position recognition would have given it, provided the
> standing inference that named it still stands (R45) and what it named at that frame was selected (R47). An
> inference that lost its dimensions, or whose match failed on the way, fires nothing. Where the input makes
> its actions strong, recognition builds the strong activation of the same function at the same position, and it
> replaces the weak one (D40). Where a base symbol it expands to in that frame is overridden, it is
> overridden with it, and it does not fire (R40). An executed function therefore participates in its frame's
> recognition like a recognized one: it is
> activated, may be covered (§6.1), and every uncovered activation open at that frame connects to it (D25).
> While its program runs, what stands on the apex at each frame is the base action it named there, or a lower
> function as it completes; the whole stands on the apex only in the frame it completes, and what the program
> earned reaches it through the span a reward names (R33).

## 8.3 Match

> **R49 — Match.** The machine reads one standing inference (R45) against the frames its function reaches back
> into, and proposes it where the function would pay there and strikes it where it would not. It runs every
> frame the inference stands, over the part of the function that has come to lie in the past. Nothing competes
> in it, nothing is credited and nothing is covered: it is the one valuation (D22) read over its third set
> (§3.10).
>
> **What is read.** The inferred interneuron's function, as it stands in the dictionary (R28): its fixed nodes,
> each at an offset, and its variables, each at its node, read back from the completion the inference names,
> one expansion down and no deeper. Whatever is read at the frame ahead or beyond is what the inference
> proposes, and is not judged. Against them stands every activation of each frame within the longest reach in
> time, covered or not, as the machine keeps it (D24).
>
> **What each expanded node is worth.**
>
> | Expanded node | Worth |
> |---|---|
> | a neighbor standing at its offset | credits what it cost |
> | a neighbor standing nowhere at its offset | charges its relation, one failure (D13) |
> | a variable | bound from what stands at its node where that has happened (D44), crediting its relations; a node holding nothing it could take charges its relation |
>
> An offset is read exactly (D6): a neighbor stands at its offset or it does not, and a neuron of the right
> kind at another position is not it.
>
> **The test.** The inference is proposed when what the expanded nodes credit exceeds what they charge, the
> relations that did not come true included, and struck otherwise. The call's cost is not charged: the match
> covers nothing, it only asks whether the frames that have happened bear the inference out, so it is D22's test
> over the nodes that have happened, with B holding the relations that did not come true and nothing else.
>
> **What it decides.** Proposed, the inference's nodes ahead contend for their positions (R46, R47). Struck,
> it leaves the standing inferences (R45). An inference that was proposed and stops matching as its nodes
> come due is struck then, which is the whole of how a plan ends before its span does.
>
> **Where it stands among the three.** The election reads the fits against the board and credits them
> (R24). The worth reads a relation against the neurons' histories (D57). The match reads one inferred
> function against the frames it points back into and admits or strikes it. The prices are the same; the
> questions are not.

## 8.4 Resolution

> **R35 — Selection.** No fit says which action to take; it says only what a situation was followed by.
> Choosing comes from the connections of the neurons standing on the apex, each carrying the reward that arrived
> averaged over its exposures, and **the machine outputs the best. Nothing else decides it.**
>
> **A situation is the apex** (D49): what stands uncovered at the frame, base neurons and interneurons alike. No
> neuron stands for it whole unless a function has covered it, so it is read a neuron at a time: a voter is one
> activation of it, and what it holds is its own neuron's record of what followed.
>
> **A voter is one apex activation that is heard** (D24), speaking from the connections its neuron held when it fired (R36). A base
> neuron's estimate is a marginal over every situation it has stood in; an interneuron's is over those its
> function recurs in, one situation; so the same frame reads
> differently to a base neuron, to the interneuron covering part of it and to the interneuron covering the
> whole. **A function's interneuron is how one recurring situation acquires an estimate of its own**, which is
> why an inhibited neuron is silenced (D24) and the call over it speaks instead, and the only reason a base neuron's
> marginal ever speaks is that nothing more specific was bought over it.
>
> **Every apex activation that is heard votes**, base actions included. A function that names what was done beside what was
> seen votes knowing the situation; an interneuron over actions alone, or a base action, votes what followed it,
> a habit, and reward prices the habit like anything else. What an inference names in an event dimension is
> resolved the same way, and the winner is output (R47, R30).
>
> **Nothing runs where nothing infers.** An action dimension no inference reaches is output nothing: no call
> runs, nothing fires in it, and the frame carries silence there as an event dimension with nothing to report
> does. The first action in a dimension is the world's. An action the environment executes on its own is a
> lesson: it stands on the apex of its frame, every uncovered activation connects to it with its reward by the
> ordinary path (R31), and from then on it is an action the machine can infer. A neuron is born holding no
> connection at all: a base neuron at cold start and a newly allocated interneuron alike say nothing about the
> next action until something has run under them, and what they then hold is whatever was executed. R37's walk
> is the only thing that wires an action ahead of its running, one at a time and only where the best known has
> been judged and found wanting.

> **R46 — Electorate.** At frame `f` the voters on the frame ahead, `f + 1` (R35), are the open activations the
> machine holds at `f` (D9), less every inhibited activation (D24). An inhibited activation
> is a voter in each neuron dimension in which no call over it, at any height, has an inference for `f + 1`
> (R48). What
> each voter proposes is what its standing inferences name at `f + 1` (R45): a base action by the inference at
> the offset one ahead of its age (R29), a base symbol a function reaches by a farther one, and nothing where
> none of them lands there. A
> voter is read as `(neuron, position)`: the inferences are its neuron's (D11), and the inference is from its position
> (R36).

> **R47 — Resolution.** One winner per dimension per position at `f + 1`, action and event alike (R30), and
> nothing about where a voter stands in the hierarchy is read in it: an interneuron's inference and a base
> voter's meet on the estimate or the share alone, and a specific situation wins over a general one only by
> being right about what pays, never by rank.
>
> **An action dimension resolves by estimate.** At each position of it, every base action some voter's expansion
> named there is a candidate (D8). **A candidate's estimate is the mean of the estimates its voters named it
> with, each weighted by that voter's share**, one vote per voter, split across the actions it named at that
> position by strength, so a voter that hedges between two actions counts as one voter and not two, and **the
> candidate with the largest estimate is output**, unless every candidate's estimate is negative, where the
> action policy decides between the least bad and nothing (D51). Ties go to the larger share of voters, and then
> to the older action. **Nothing corrects for how many exposures an estimate rests on**, so a sharp estimate on
> three exposures outranks a coarse one on two hundred.
>
> **An event dimension resolves by share of voters.** At each position of it, every base event some voter's
> expansion read there is a candidate, and every voter whose expansion read one is one vote, split across
> the events it read at that position by strength, as above. **The candidate with the largest share is output**
> (R40). The estimate is not read here: it is the reward of the actions of those frames, and an event is what
> followed, not what paid. Ties go to the older event. A position no voter reaches outputs nothing.
>
> **A bad plan is worn down, not cut.** A standing inference carries the estimate it read at age 0 (R45). Each
> frame it names what comes due at the frame ahead: actions in their dimensions, events in theirs, at their
> positions, all at that estimate. Activations that fired after a reward moved the estimate name candidates at the
> moved number, or the walk's untried action at zero (R37). Where the largest estimate is one of those, the
> plan's action does not run; where the world reports an event other than the one the plan named, that event
> did not stand. Each such node is a failed neighbor to the plan's match (R49). The plan stands while what
> it found still pays for what it missed, and is dropped when it no longer does.
>
> **Each dimension is resolved on its own**: a plan that loses its action dimension still counts for the events
> it named, and one that wins is not favored for them, so what an event dimension outputs is what the most
> voters named, whichever inference named it, and an inference that names events alone is resolved like any
> other.

> **D51 — Action policy.** Declared once for the machine, as the alphabet and the neighborhood policy are (D1,
> D50): what an action dimension outputs when every candidate in it carries a negative estimate (R47), **the
> least bad, or nothing**. The first is for a world that acts whether or not the machine does, where silence
> hands the frame to the world's own action and the machine learns from that (R35); the second is for a world
> in which silence is an action in its own right and costs nothing. The walk is the same under either (R37); the
> policy decides only what runs once the walk has nothing left to wire in a dimension.

> **R48 — Speaking falls through the call.** An inhibited neuron supplies nothing in a neuron dimension
> while any call over it, at any height, speaks in that dimension (D24, D10). Where no call over it has an
> inference for the frame ahead in that dimension, it speaks there. So where a call has nothing, what it
> inhibits speaks for it, and what they inhibit in theirs, down to the base; nothing is output where nothing down to the base has anything. A newly
> allocated interneuron therefore starts with the voices of what it landed on, the neuron at its start among them, with
> the standing inferences each made at its age 0: they say what usually followed them, it learns what ran under it
> (R35), and from then on it speaks for itself. At the base a neuron with nothing outputs nothing, and the walk
> (R37) wires the next action where an estimate turns negative.

> **R37 — Exploration.** Explore–exploit is resolved without randomness: **the action alphabet is declared in
> order**, and **a connection whose estimate turns negative wires the next action in that order**, the first one
> the neuron holds no connection to at that offset, at strength 1 and earnings 0 (R31). **The walk runs for
> every neuron, and its dimensions are the connection's.** A neuron above the base is not an alphabet: it was
> created when a function paid, it has no declared order, and nothing could name the next one. The base actions
> are the one ordered alphabet there is, so what a negative connection wires is base actions, in the dimensions
> its target acted in, read off the target's expansion (R28): a base action, its own dimension; an interneuron,
> every action dimension its expansion reads an action in, one untried base action each; an event, or an
> interneuron that positions no action, nothing. An interneuron whose plan hurt therefore tries, at that offset,
> one other action in each dimension the plan acted in, and nothing at any other offset. **What the walk finds,
> compression names.** The untried action is a base action under a situation an interneuron stands for, named
> by the neuron that walked; where it pays it recurs, where it recurs the activations under that situation
> return the relation to it, and it joins a function (R50, R54), so that function's interneuron has the walked
> action inside it, found as a lesson's action is found, one base action at a time and then named. What stands
> in a call's variables is never searched: it is whatever stands at their nodes when the call runs (D41, D44).
>
> **The walk is in the same currency as everything else**: an untried action becomes a candidate by becoming a
> connection, so R46 enumerates it like any other and needs no second source of inferences. The trigger is one
> connection at one offset, never a reading over the neuron's whole set.
>
> **A reward is signed, and zero is where everything starts.** The environment reports an action as good or bad,
> strictly greater than zero or strictly less, and zero is neither. It is also the estimate every connection is
> created at, which is what makes the walk work: a connection at zero has not been judged, so it outranks
> anything negative and yields to anything positive.
>
> **The walk ends when the alphabet does.** Once a neuron holds a connection to every action in a dimension at
> that offset there is nothing left to wire there, and what the dimension does when every candidate in it is
> negative is the action policy's (D51): the least bad, or nothing.

## 8.5 Activation

> **R40 — An inference is weak until the input makes it strong.** Resolution leaves one winner per dimension,
> action and event alike (R47), and each fires in the frame it was named in (D40), the action to run and the
> event to come, and both are the machine's output. The input is checked first. Where the input has the
> winner at that position, the winner is strong. Where the input has nothing in that dimension at that
> position, the winner is weak: an action that did not run, or an event that was not seen, lasts its frame
> and is gone. Where the input has another symbol in that dimension at that position, that symbol stands
> and the winner is overridden: it does not fire (D40). Where the expansion reaches a parameter, what fires
> is its value,
> bound from what has happened (D44). An inferred event above the base is expanded in turn, one frame at a time
> as its nodes come due, so the events a plan infers reach the base as inputs exactly as its actions reach the
> base as output. A weak activation is an input of its frame: it is recognized as a neighbor, it may be covered
> or stand on the apex and vote once, and then it is gone. **It covers nothing**: inference does not inhibit,
> and only a recognized call covers the present (D10). It carries no reward, connects to nothing, and is
> connected to by nothing (R31).
>
> **An inferred interneuron fires the same way.** An interneuron the expansion passed through fires in the
> frame its expansion completes, at the position recognition would give it (R30). It fires once. Where
> recognition builds its call at that position, that call is its activation, as strong as what it covers
> (D40). Where recognition does not, it is weak. A weak call lasts its one frame. It expands (R28), and every
> symbol it expands to in that frame fires too. Each is checked as a winner is: strong where the input has
> it, weak where the input has nothing there.
>
> **A weak call is overridden through its expansion.** A call has no dimension, so the input never has
> another call in its position. Where a base symbol the call expands to in that frame is overridden, the
> call is overridden with it, and it does not fire. So a weak call is taken much as a fit is, on
> its expansion (D31): each symbol it expands to in that frame stands or is overridden, as each relation of
> a fit comes true or does not. Where recognition takes its function there all the same, with that relation a
> failure, the call is recognized, and it is strong by the ordinary rule (R24, D40).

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
