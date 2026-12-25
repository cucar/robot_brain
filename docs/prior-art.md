# Prior Art & Theoretical Context

This document maps the **actually close** ideas in the literature to **UCAR** ([algorithm.md](algorithm.md)) —
omitting distant or superficial analogies — and clarifies both what UCAR shares with prior traditions and where
its mechanism differs.

---

## 1. The Proposition Being Positioned

UCAR is not claiming simply that "compression is intelligence" — a compressor can shrink a file without helping
an agent understand its environment or decide what to do. UCAR's concrete hypothesis is narrower and more
specific:

> **Continually compressing recurring spacetime experience into reusable hierarchical graph structures (named
> functions) can serve as the representation engine for prediction and reward-driven action — online, without
> gradients or replay buffers.**

Mechanically, UCAR combines two halves in one architecture:
1. **Online hierarchical spacetime graph compression:** Adjacent base activations spawn exact direction-only
   edges (`{-1, 0, +1}^d`) across space and time together. Recurring edge threads and cycles are named by
   interneurons whenever naming saves more `D13` edges than it costs (`Create`, `Join`, `Leave`, `Cut-Split`,
   `Inline-Merge`), lifting remaining outside edges in place so higher levels compress over lower Calls.
2. **Prediction and action off the compressed frontier:** Every neuron holds an `H`-bounded ring of observations
   recording both its neighborhood (for compression) and what stood on the apex afterward with its reward (for
   selection). Compression never reads rewards; better policies emerge as a by-product when compression names
   recurring situations with sharper interneurons.

Several strong research traditions support individual halves of this proposition. The closest precedents are
grouped below.

---

## 2. Closest Precedents

### A. Compression-Driven Structure & Hierarchy (Closest Algorithmic Precedents)

#### 1. SUBDUE — Hierarchical Graph Compression via MDL
- **Key work:** Cook, D. J., & Holder, L. B. (1994). *Substructure Discovery Using Minimum Description Length and
  Background Knowledge.* Journal of Artificial Intelligence Research (JAIR), 1, 231–255; Cook & Holder (2003),
  *Graph-Based Data Mining.*
- **Why it is the closest structural precedent:** SUBDUE searches labeled graphs for recurring substructures
  using Minimum Description Length, replaces every matched instance of a discovered subgraph with a single
  representative vertex (re-attaching incident edges), and repeats the process on the compressed graph to build
  a hierarchy of abstractions. Mechanically, that is a direct precedent for UCAR's graph-compression-by-naming
  and hierarchical edge lifting.
- **Where UCAR diverges:** SUBDUE is an offline batch beam search over static labeled graphs. It has no live
  temporal stream, no sliding board window or `H`-bounded local neuron forgetting, no incremental Call extension
  across unfolding frames, no stack-error matching, and no prediction, action, or reward loop.

#### 2. Sequitur & Grammar-Based Hierarchical Compression
- **Key work:** Nevill-Manning, C. G., & Witten, I. H. (1997). *Identifying Hierarchical Structure in Sequences:
  A Linear-Time Algorithm.* JAIR, 7, 67–82. (Related: Re-Pair, Larsson & Moffat 1999.)
- **Why it is close:** Sequitur discovers a hierarchical grammar **online** in linear time as a symbol stream
  arrives, enforcing two invariants: *digram uniqueness* (recurring pairs are replaced by a named non-terminal
  rule) and *rule utility* (a rule used fewer than twice is dissolved back into its parent — directly analogous
  to UCAR's `Leave` and `Inline-Merge`).
- **Where UCAR diverges:** Sequitur operates strictly on 1D symbol strings. UCAR generalizes online naming to
  multi-dimensional spacetime graphs with exact offsets, handles advancing cycles and closed shapes, tolerates
  partial lower-stack mismatch (`error < 0.5`), forgets locally per neuron over `H` activations, and attaches
  reward-driven prediction and action to every discovered symbol.

#### 3. SP Theory of Intelligence
- **Key work:** Wolff, J. G. (2013). *The SP Theory of Intelligence: An Overview.* Information, 4(3), 283–341.
- **Why it is the closest conceptual precedent:** Wolff explicitly argues that perception, learning, recognition,
  inference, and reasoning all unify under information compression through matching, unification, and the
  *Discovery of Natural Structures Via Information Compression* (DONSVIC). Conceptually, this aligns closely
  with UCAR's premise that compression discovers reusable structure that then drives inference.
- **Where UCAR diverges:** The SP machine operates over symbolic pattern lists using heuristic **multiple
  alignment** and calculates probabilities over alignments. UCAR operates over live spacetime activation graphs
  with exact direction-only offsets, lifted edge stacks, local `H`-bounded neuron observations, and direct
  observation-reward voting for actions.

#### 4. Minimum Description Length (MDL)
- **Key work:** Rissanen, J. (1978). *Modeling by Shortest Data Description.* Automatica; Grünwald, P. (2007).
  *The Minimum Description Length Principle.* MIT Press.
- **Why it is close:** MDL supplies the mathematical principle behind UCAR's `D13` cost (`model + data`): a
  function enters or stays in the dictionary only when the edges it saves outweigh its dictionary cost (`m + 1`)
  and misses.
- **Where UCAR diverges:** MDL is a general statistical principle for model selection, not an online agent
  architecture; UCAR instantiates a unit-edge, local, online version of it inside a continuously acting machine.

---

### B. Compression, Predictive Representations & Action (Closest Agent-Level Precedents)

#### 5. AIXI & MC-AIXI-CTW
- **Key work:** Hutter, M. (2005). *Universal Artificial Intelligence.* Springer; Veness, J., Ng, K. S., Hutter,
  M., Uther, W., & Silver, D. (2011). *A Monte-Carlo AIXI Approximation.* JAIR, 40, 95–142.
- **Why it is close:** AIXI is the foundational formal theory connecting universal compression/prediction
  (Solomonoff induction) directly with reward-maximizing sequential action. MC-AIXI-CTW turns it into a concrete
  agent using Context Tree Weighting (a universal lossless compressor) paired with Monte-Carlo tree search.
- **Where UCAR diverges:** AIXI is uncomputable, and MC-AIXI-CTW compresses raw history with a fixed-depth
  context tree over bits/bytes plus online tree search. UCAR compresses multi-dimensional spacetime graphs into
  explicit reusable hierarchical interneurons and reads `H`-bounded reward outcomes directly off the active apex
  (with offline episodic planning deferred to Version 4, [proposals/hippocampus.md](proposals/hippocampus.md)).

#### 6. Predictive Representations, Successor Representation & Temporal Abstraction
- **Key work:** Carvalho, W., Tomov, M. S., de Cothi, W., Barry, C., & Gershman, S. J. (2024). *Predictive
  Representations: Building Blocks of Intelligence.* Neural Computation, 36(10); Machado, M. C., Barreto, A.,
  Precup, D., & Bowling, M. (2023). *Temporal Abstraction in Reinforcement Learning with the Successor
  Representation.* JMLR, 24, 1–69.
- **Why it is close:** This lineage directly supports the second half of UCAR's thesis: representations that
  encode expected future outcomes support transfer, exploration, and hierarchical temporal abstraction, with a
  feedback loop in which representations discover reusable abstractions and those abstractions enrich the
  representations.
- **Where UCAR diverges:** Successor-representation methods build abstractions from policy-conditioned
  state-visitation expectations (often via value gradients or eigenvectors). UCAR builds structural abstractions
  strictly from edge compression — independent of reward — and attaches local `H`-bounded outcome tallies to each
  discovered interneuron.

#### 7. Active Inference
- **Key work:** Friston, K., Parr, T., & Pezzulo, G. — Active Inference framework.
- **Why it is close:** Active inference treats perception, prediction, and action as parts of one unified loop
  driven by internal predictive models rather than separate perceptual and control modules.
- **Where UCAR diverges:** Active inference minimizes variational free energy over continuous probabilistic
  generative models. UCAR uses discrete exact-offset graph compression for structure and direct normalized
  observation-reward voting for action selection.

---

### C. Two Narrow Adjacent Neighbors

- **Hierarchical Temporal Memory (HTM)** *(Hawkins & Ahmad, Numenta)* — Shares online, non-gradient, continual
  streaming learning without replay buffers, but uses fixed columnar sparse distributed representations (SDRs)
  and thresholded dendritic coincidence counts rather than demand-driven MDL graph compression into named
  functions.
- **Compression-Based Library Learning** *(DreamCoder, Ellis et al. 2021; Stitch, Bowers et al., POPL 2023)* —
  Closest offline neighbor to **Version 3** ([proposals/generalization.md](proposals/generalization.md))
  generalization (`R52`): extracting parameterized functions from a corpus when `uses × savings > definition
  cost`. Differs by running offline over static program corpora rather than online over streaming spacetime
  graphs.

---

## 3. Summary Comparison

| Tradition / System | Compression-built hierarchy | Multi-dim spacetime graph | Online with local forgetting | Prediction & reward-driven action | Gradient-free |
| --- | --- | --- | --- | --- | --- |
| **SUBDUE** (Cook & Holder) | Yes (MDL subgraph replacement) | Static labeled graphs | No (offline batch) | No | Yes |
| **Sequitur** (Nevill-Manning & Witten) | Yes (online grammar rules) | No (1D strings only) | Partial (online, no window) | No | Yes |
| **SP Theory** (Wolff) | Yes (multiple alignment) | Symbolic pattern lists | Partial | Conceptual / alignment-based | Yes |
| **MC-AIXI-CTW** (Veness et al.) | Fixed-depth context tree | No (1D symbol stream) | Online | Yes (MCTS + reward) | Yes |
| **SR / Temporal Abstraction** (Machado et al.; Gershman et al.) | Via predictive value structure | State graphs / MDPs | Online RL | Yes | Typically gradient / TD |
| **Active Inference** (Friston et al.) | Generative hierarchy | Continuous state models | Online | Yes (free energy) | Variational inference |
| **HTM** (Hawkins & Ahmad) | Fixed columns / layers | Separate spatial & temporal poolers | Yes (online, no replay) | Prediction (limited action) | Yes |
| **UCAR (Robot Brain)** | **Yes (online `D13` edge naming)** | **Yes (exact `{-1,0,+1}^d` lifted graph)** | **Yes (per-neuron `H` ring)** | **Yes (`Observation.rewards` + `R47`/`R37`)** | **Yes** |

---

## 4. Positioning Summary

How the closest traditions map onto UCAR's thesis:

| Part of UCAR's proposition | Closest theoretical & algorithmic precedent |
| --- | --- |
| Recurring structure discovered by compression | MDL, **SUBDUE** (graphs), **Sequitur** (online streams), **SP Theory** |
| Reusable abstractions form a hierarchy | **SUBDUE**, **Sequitur**, **SP Theory**, library learning (for Version 3) |
| Compressed representations support prediction & transfer | Predictive representations (**Gershman et al. 2024**), **HTM** |
| Unified perception, prediction, and reward-driven action | **AIXI / MC-AIXI-CTW**, **Active Inference**, **Machado et al. 2023** |

No single precedent combines **online MDL graph compression over unified spacetime offsets** (SUBDUE + Sequitur
lineage) with **per-neuron `H`-bounded observation rewards driving prediction and action** in one concrete,
gradient-free architecture. That combination — and whether compression-built structure reliably yields adaptive
behavior across domains — is the exact scientific claim UCAR tests empirically in [docs/demos/](demos/).
