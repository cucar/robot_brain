# Short-Term Roadmap

Ordered backlog for completing **Version 2 (`wavefront`)**, shipping it to `main`, and building out applications
on top of the Static Wavefront core.

*(Longer-term workstreams — **Version 3: Generalization**, **Version 4: Hippocampus**, new modalities, Python/MPI
bindings, and robotics — live in [future-work.md](future-work.md).)*

---

## 1. Version 2 (`wavefront`) Code Review & Performance

- Complete the remaining frame-order review stages in [code-review.md](code-review.md) (`recognize_frame` checks →
  `update_functions` → `create_functions` → `process_rewards` → `prune_outside` & `decommission_neurons` →
  `infer` → `finish_frame` → N-API, backup, tests, and structural cleanup).
- Land the stage-local single-threaded performance fixes tracked in [code-review.md](code-review.md) (and
  selective multi-threaded passes from [proposals/parallelization.md](proposals/parallelization.md) where
  benchmarks justify them).
- Verify all benchmarks (including full 5,373-frame `ten-stocks`) and add delayed multi-frame reward (`R33`) and
  regime-shift checks.

---

## 2. Merge Version 2 to `main`

- Re-record final benchmark outputs in [docs/demos/output/](demos/output/) once code review and fixes settle.
- Clean up scratch outputs and merge the `wavefront` branch (Version 2) into `main`.

---

## 3. Documentation, Packaging & Publishing

- Sync [algorithm.md](algorithm.md) and [algorithm-remarks.md](algorithm-remarks.md) with any final Stage 6
  voting / `ActionPolicy` decisions, and refresh demo tables in [docs/demos/](demos/).
- Package and publish `robot-brain` to npm, and ensure apps can consume either the published npm package or the
  local workspace package cleanly.

---

## 4. Applications & High-Level Inference Phase

Even before Version 3 generalization, the Static Wavefront core supports real sequential and spatial
applications. After the Version 2 merge and publish:

- **First application — Overnight Stock Trader (paper trading):** build and live paper-trade an automated
  `overnight` trader (e.g., via Alpaca MOC/MOO orders) to test the backtest edge against real-world fills,
  liquidity/slippage, and live market regimes before risking capital.
- **Higher-level inference, expansion & action composition (`R28`, `R30`, `R36`, `R45`, `R49`):** finish and test
  inferring interneurons, expanding inferred Calls down to base actions and events (`brain/brain-core/src/brain/expansion.rs`),
  and matching standing multi-frame plans.
- **Additional applications & worked examples:** implement and test further concrete applications (including cases from
  [docs/examples/](examples/) and practical static-pattern domains; exact set to be decided upon entering this
  phase).
