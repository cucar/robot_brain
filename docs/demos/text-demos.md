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
EPISODE 1 | right 7732/33053 (23.39%) | functions 631
EPISODE 2 | right 8060/33053 (24.39%) | functions 1017
EPISODE 3 | right 8175/33053 (24.73%) | functions 1378
EPISODE 4 | right 8392/33053 (25.39%) | functions 1650
EPISODE 5 | right 8670/33053 (26.23%) | functions 1880
right 8670/33053 | neurons 2136 alive of 8870 | patterns 1880 | heights [2133, 1, 0, 1, 1]
```

The text is 33,054 bytes. The share of bytes said right climbs every episode, from 23.39% to 26.23% in five, and is
still climbing at the fifth; the dictionary grows by 386, 361, 272 and 230 functions from one episode to the next. The
last line counts the living neurons by height: 2,133 at height 0, 1 at height 1, 0 at height 2, 1 at height 3 and 1 at
height 4. The run takes about 2½ minutes (`--columns 8`).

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
