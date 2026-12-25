# Text & Language Demos

Applying the brain to character-sequence prediction: one channel, the letter, a byte a frame; at each frame the brain
says the byte it expects next. For the other demos see [mnist-demos.md](mnist-demos.md),
[stock-demos.md](stock-demos.md), [shape-demos.md](shape-demos.md) and [tap-demos.md](tap-demos.md).

---

## Text Sequence Learning

The brain reads a text again and again; between episodes the context is reset and what it learned is kept.

```bash
node apps/text/jobs/test.js --file abramov.txt --episodes 5
```

A file named without a folder is read from `apps/text/data`. `--iterations <n>` repeats the text within each
episode, and `--describe <letters>` prints the dictionary and the letters' neurons at the end.

**Expected output:**
```
EPISODE 1 | right 7615/33053 (23.04%) | functions 631
EPISODE 2 | right 7990/33053 (24.17%) | functions 1014
EPISODE 3 | right 8104/33053 (24.52%) | functions 1377
EPISODE 4 | right 8342/33053 (25.24%) | functions 1730
EPISODE 5 | right 8693/33053 (26.30%) | functions 1987
right 8693/33053 | neurons 2243 alive of 8928 | patterns 1987 | heights [2240, 1, 0, 1, 1]
```

The text is 33,054 bytes. The share of bytes said right climbs every episode, from 23.04% to 26.30% in five, and is
still climbing at the fifth; the dictionary grows by 383, 363, 353 and 257 functions from one episode to the next. The
last line counts the living neurons by height: 2,240 at height 0, 1 at height 1, 0 at height 2, 1 at height 3 and 1 at
height 4. The run takes about 1 minute.

---

## Short texts

The same job on a text given on the command line, one pass, with the dictionary and the neurons of the letter `h`
printed at the end:

```bash
node apps/text/jobs/test.js "the the the the the the the the the " --describe h
node apps/text/jobs/test.js theathebthecthedthefthegtheithejthek --describe h
```

| text | right | functions | neurons |
|---|---|---|---|
| `the the the the the the the the the ` | 31/35 | 1 | 257 alive of 257 |
| `theathebthecthedthefthegtheithejthek` | 23/35 | 1 | 257 alive of 257 |

Each runs in under a second.

## The alternation

The letters x and y alternating, a letter a frame, on a channel of 26 letters (the worked case of
[algorithm-xy.md](../examples/algorithm-xy.md)). Each frame prints the letter, what the brain had said for it, what stands on the
apex, and the dictionary as it changes.

```bash
node apps/text/jobs/alternation.js 33
```

**Expected output** (the end):
```
right 30/30 | neurons 27 | functions 1
alternation inference 30/30 | wrong at frames []
recognition: 1 function(s): #26(cycle): #23@p0(l0)→#24@p1(l0)[+1] ; #24@p1(l0)→#23@p0(l0)[+1] | the dictionary last changed at frame 7
```

30 of 30 said right, none wrong, with one function at the end: a cycle over the two letters, the dictionary's last
change at frame 7.

The short texts and the alternation are benchmarks (see [Benchmarks](../../README.md#benchmarks)).
