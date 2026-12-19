# Phases: one function for every line, one for every corner, one rule for every curve

A design note for [algorithm.md](algorithm.md), on generalizing what the machine recognizes. It is not yet a
design. It is the part of one that has been worked out and checked, written as close to a design as it gets
today. Nothing here is normative, and none of it is in `brain/brain-core`.

**The idea.** A line is `X —(step)— X`, a loop of one bead, called as `line(X, laps, phase)`. `X` is what
stands on every pixel, `laps` is the length, and `phase` is the angle: the angle of a line is the phase of its
loop. A corner is two calls of `line` and one more phase between them, the turn. A curve is a line whose phase
turns as it goes, by the same rule and one more number, the bend. A shape holds each of its numbers as a share
of a frame, and the call binds the frame. All of these are whole numbers. A line, an arc and a circle are
drawn and read back from their pixels, and a line is turned, with no angle, no sine and no rounding.

**Why it matters.** Generalizing is refactoring. Functions that differ in one thing become one function with a
variable there. That costs a little at each activation and saves entries in the dictionary. Shown plain lines
and corners, today's machine builds one function for each colour, direction, slope, run length and corner.
`line` and `corner` cover all of those, and every line and corner it has not seen yet. Shown circles, it
learns every radius afresh (§10.7). A stroke with a bend covers every one of them, and a frame carries a whole
shape to any size, rotation and slant (§11).

**What stands behind it.** Every rule marked *Checked* below was run on every case of its kind, with no
failure: 131,056 pixel patterns for single lines, 245,964 corners, 5,528 squares, 46,831 circles and 8,896
ovals drawn, and 4,020 circles read back as one arc each. The arc reader agrees with brute force on every one
of 7,992 drawn chains and on all 65,536 chains of five steps (§10.5). The checks, the runs on today's machine
and the pictures are one file beside this one, [algorithm-phases.js](algorithm-phases.js), with no
dependencies:

```
node docs/algorithm-phases.js           the pictures, in a browser: a line, a corner, a square, a stroke with a bend, a face in a frame, an arc read back
node docs/algorithm-phases.js check     every check quoted here, run again (about 17 seconds)
node docs/algorithm-phases.js brain     lines, corners, circles and a face shown to today's machine (libs/node has to be built)
```

Every statement here carries one of five marks:

| Mark | Meaning |
|---|---|
| **Checked** | run by `check` with no failure, on every case of its kind unless it says random cases, and against brute force where there is one |
| **Seen** | printed by today's machine in the `brain` run |
| **Decided** | settled in discussion |
| **Proposed** | worked out on paper, not run |
| **Open** | not worked out |

**Contents**

1. [Summary](#1-summary)
2. [What today's machine builds](#2-what-todays-machine-builds): the 18 functions and 4 threads this replaces
3. [The ring and the phase](#3-the-ring-and-the-phase): `k + a/b`, and the same thing as a pair
4. [Drawing: how a line steps](#4-drawing-how-a-line-steps)
5. [Turning: the notches](#5-turning-the-notches): rotation in whole numbers
6. [Reading: recognizing a line from its pixels](#6-reading-recognizing-a-line-from-its-pixels)
7. [The line function](#7-the-line-function)
8. [Corners](#8-corners)
9. [Shapes and scaling](#9-shapes-and-scaling)
10. [Curves: the stroke](#10-curves-the-stroke): a line that turns its own pair, arcs and circles, drawn and
    read back
11. [Frames and shares](#11-frames-and-shares): one shape at any size, rotation and slant
12. [Variables and price](#12-variables-and-price)
13. [What would change in the specification](#13-what-would-change-in-the-specification-proposed)
14. [Every check, in one place](#14-every-check-in-one-place)
15. [Open questions](#15-open-questions)
16. [Order of work](#16-order-of-work-proposed)

Appendices: [words used here](#appendix-a-words-used-here), [sources](#appendix-b-sources).

---

# 1. Summary

| Part | What it says | Mark |
|---|---|---|
| The line | `line(X, laps, phase)` is one function for every line: every colour, length and rotation (§7) | Decided as the goal |
| The phase | `k + a/b`: one of the 8 grid directions, and the share of steps that go one direction further round (§3) | Checked |
| Drawing | one addition and one comparison per step (§4) | Checked |
| Turning | the next notch is the next fraction, and arriving at `c/d` moves every d-th pixel one place (§5) | Checked, at all 464 notches of a 13-step line |
| Reading | one whole-number test per pixel. The call holds the simplest phase that fits and stops at a corner (§6) | Checked, 131,056 patterns |
| The corner | `line —(turn)— line`. The turn is a pair of whole numbers, read as the simplest one that fits (§8) | Checked, 245,228 corners |
| The square | `line`, turn 2, four laps. It closes exactly at every rotation (§9) | Checked, 5,528 squares |
| The stroke | a line whose pair turns by each step it takes, times a whole-number bend. Bend 0 is the line, any other bend an arc (§10) | Checked, 8,496 lines and 46,831 circles |
| The circle | a stroke with a bend, left to run, comes back exactly. Four equal quarters: `quarter`, turn 2, four laps (§10.2) | Checked |
| Reading an arc | each step read cuts the room left for the centre with straight lines. The call stops at the pixel no circle fits, and holds the simplest circle that does (§10.5) | Checked against brute force, and on 4,020 whole circles |
| A curve as strokes | a chain of pixels read as lines and arcs, each taking every step it can. A closed chain of equal parts is laps of one part (§10.6) | Run on 15 drawn shapes. Which split to hold is Open |
| The frame | a shape holds its numbers as shares of one pair or two. A turned, scaled or slanted copy has the same shares (§11) | Checked as arithmetic. Reading in a frame is Proposed |
| Scaling | a side ratio and a turn are one ratio of two pairs (§9.2): a share of a frame of one pair (§11.2) | Checked as arithmetic. Reading it is Open |
| Today's machine | 18 functions for the lines and 4 threads for the corners that `line` and `corner` cover (§2). 43 functions for six circles (§10.7). None for a face whose parts do not touch (§11.7) | Seen |
| Price | a number left open costs one binding, like any argument (§12) | Decided |
| Getting there | the phase opens when two loops differ only in their offset: R52, widened (§13) | Proposed |
| Real strokes | thick and shaded ones (§15) | Open |

The line of thought, in order:

1. A line of one colour is "X, then X again one step away". That is a loop of one bead, and the machine
   already builds it.
2. A sloped line on a grid uses two neighbouring directions and nothing else. Which of the two each step takes
   is decided by a remainder that goes round a loop of its own.
3. So the slope is how fast that remainder runs. The angle is the phase.
4. Turning the line is moving to the next fraction. No notch needs a number that is not whole.
5. Reading a seen line is the same arithmetic backwards, one test per pixel.
6. The pixel at which no phase fits is a corner. The corner is the second line's phase seen from the first.
7. A shape is a loop of lines whose phase advances by the turn at every lap.
8. A curve is a line whose pair turns by each step it takes. The bend is how fast. Left to run, it is a
   circle.
9. Reading a curve is the same rule backwards. Each step says of one point that it is inside the circle or
   outside it, and that leaves the centre less room, cut by straight lines.
10. A shape's numbers are shares of a frame. Turning, scaling and slanting the shape change the frame and
    nothing else.

---

# 2. What today's machine builds

**The run.** `H` = 256, the `eventsToActions` policy, one image channel with an x and a y axis and four pixel
buckets, called colours here. Each picture is one frame. Each stage shows six pictures, moved about a little,
and the context is reset after each. `node docs/algorithm-phases.js brain` prints everything quoted below.

**How to read a function.**

```
#17(thread): #14@p0(l3)→#15@p1(l0)[+0,+1,+0]
```

- **`#17(thread)`:** function 17 is a thread, an open chain. `(cycle)` marks a loop.
- **`#14@p0(l3)`:** its bead `p0` is function 14 at lap 3. Laps count from 0, so this is the fourth pixel of a
  call of `#14`.
- **`#15@p1(l0)`:** its bead `p1` is function 15 at lap 0, the first pixel of a call of `#15`.
- **`[+0,+1,+0]`:** the offset from the first to the second, as `[time, x, y]`. Here it is one step in x.
- **The board:** y points down on it.

## 2.1 Lines (Seen)

Lines of 3 to 8 pixels in three colours and four directions, then staircases: flat runs of 2, 3, 4 or 5
pixels, each run one step diagonally on from the end of the last. The machine built 18 functions:

```
#14(cycle):  #1@p0(l0)→#1@p0(l0)[+0,+1,+0]       flat, colour 1
#15(cycle):  #2@p0(l0)→#2@p0(l0)[+0,+1,+0]       flat, colour 2
#16(cycle):  #3@p0(l0)→#3@p0(l0)[+0,+1,+0]       flat, colour 3
#17(cycle):  #1@p0(l0)→#1@p0(l0)[+0,+0,+1]       upright, colour 1
#18(cycle):  #1@p0(l0)→#1@p0(l0)[+0,+1,+1]       diagonal, colour 1
#19(cycle):  #1@p0(l0)→#1@p0(l0)[+0,+1,-1]       the other diagonal, colour 1
#20(thread): #14@p0(l2)→#14@p1(l0)[+0,+1,+1]     two runs of 3
#21(thread): #20@p0(l0)→#20@p1(l0)[+0,+1,+1]     four runs of 3
#28(thread): #20@p0(l0)→#14@p1(l0)[+0,+1,+1]     three runs of 3
#29(thread): #21@p0(l0)→#14@p1(l0)[+0,+1,+1]     five runs of 3
#22(thread): #14@p0(l3)→#14@p1(l0)[+0,+1,+1]     two runs of 4
#23(thread): #22@p0(l0)→#22@p1(l0)[+0,+1,+1]     four runs of 4
#24(thread): #14@p0(l1)→#14@p1(l0)[+0,+1,+1]     two runs of 2
#25(thread): #24@p0(l0)→#24@p1(l0)[+0,+1,+1]     four runs of 2
#26(thread): #14@p0(l4)→#14@p1(l0)[+0,+1,+1]     two runs of 5
#27(thread): #26@p0(l0)→#26@p1(l0)[+0,+1,+1]     four runs of 5
#30(thread): #15@p0(l2)→#15@p1(l0)[+0,+1,+1]     two runs of 3, colour 2
#31(thread): #30@p0(l0)→#30@p1(l0)[+0,+1,+1]     four runs of 3, colour 2
```

- **Length is already free.** Each cycle covered every length from 3 to 8 with one call.
- **A sloped line is a staircase of flat lines.** `#20` reads: the third pixel of a flat run, one step
  diagonally, the first pixel of the next flat run.
- **Everything else is exact.** There is one function for each colour, each direction, each run length and each
  number of runs.
- **More runs than seen:** six to eight runs of 3 made no new function and ended as two activations each.
- **Uneven runs:** runs of 3 and 4 in turn made no new function and ended as one activation each. Which call
  covered them was not examined.
- **Leaving:** `#17`, `#18` and `#19` left the dictionary later in the run, when their lines were no longer
  shown.

## 2.2 Corners (Seen)

A fresh machine, so the numbers start again. It is shown flat, upright and diagonal lines, then corners:

```
#14(cycle):  #1@p0(l0)→#1@p0(l0)[+0,+1,+0]       flat
#15(cycle):  #1@p0(l0)→#1@p0(l0)[+0,+0,+1]       upright
#20(cycle):  #1@p0(l0)→#1@p0(l0)[+0,+1,+1]       diagonal
#17(thread): #14@p0(l3)→#15@p1(l0)[+0,+1,+0]     flat 5 then down 5
#18(thread): #14@p0(l5)→#15@p1(l0)[+0,+1,+0]     flat 7 then down 7
#19(thread): #14@p0(l4)→#15@p1(l3)[+0,+1,-1]     the same corner turned a quarter: down 5 then left 5
#21(thread): #14@p0(l3)→#20@p1(l0)[+0,+1,+0]     flat 5 then diagonal 5
```

- **A corner is already made the right way:** a thread that joins two line calls.
- **`#17` reads:** the flat line's fourth pixel, one step in x, the upright line's first pixel. The corner
  pixel went to the upright line.
- **What is frozen:** the lap at which the first line is left (`l3` for an arm of 5 pixels, `l5` for 7), both
  directions (`#14`, `#15`) and the offset between the arms.
- **The second arm's length is free.** `#17` covered down-arms of 5 to 8 pixels in one call. Arms of 3 and 4
  ended as two activations, and why was not examined.
- **The first arm's length is not.** Flat arms of 3 to 8 pixels, shown once each, ended as two activations
  each, except the arm of 5.
- **Turned, it is another function.** The same corner a quarter turn on is `#19`, and the corner to the
  diagonal is `#21`.
- **A line is held one way round.** The arm drawn leftwards in the turned corner is covered by `#14`, like any
  flat line.

## 2.3 What differs between these functions

Every function above differs from another in one of six things. Each becomes a variable.

| What differs | In the runs | Becomes | In the specification today |
|---|---|---|---|
| The neuron, the same at both ends | `#1→#1`, `#2→#2`, `#3→#3` | `X` | Yes: the parameter (D38, D44) |
| The offset of a loop | `[+1,+0]`, `[+0,+1]`, `[+1,+1]`, `[+1,-1]` | the whole part of the phase | No: R52 pairs relations "with the same dimension and offset" |
| The lap at which a run is left | `@l1` to `@l4` | the fraction of the phase | Named as under construction: `Periodic` / lap-variable refactoring |
| How many runs | threads of two, three, four and five | `laps` | A cycle already counts laps |
| The lap at which one line meets the next | `#14@l3`, `#14@l5` | "its last lap" | Named as under construction: `Scaling` proportions |
| The two directions of a corner and the offset between its arms | `#14→#15 [+1,+0]`, `#14→#15 [+1,-1]`, `#14→#20` | the turn | No |

---

# 3. The ring and the phase

## 3.1 Eight directions on a ring

A pixel has 8 neighbours. Numbered round, they form a ring, and direction `k + 1` is an eighth of a turn on
from direction `k`. Direction 8 is direction 0 again.

```
   3   2   1            k   step        k   step
     ↖ ↑ ↗              0   [+1, 0]     4   [-1, 0]
   4 ← · → 0            1   [+1,+1]     5   [-1,-1]
     ↙ ↓ ↘              2   [ 0,+1]     6   [ 0,-1]
   5   6   7            3   [-1,+1]     7   [+1,-1]
```

Pictures in this note have y pointing up. The board has y pointing down, which mirrors every picture and
changes none of the arithmetic.

## 3.2 A phase

A phase is `k + a/b`, three whole numbers:

- **`k`** is a direction on the ring, 0 to 7.
- **`a/b`** is a fraction from 0 up to, but not including, 1, in lowest terms. Of every `b` steps, `a` go in
  direction `k + 1` and the other `b − a` go in direction `k`.

A step in direction `k + 1` is called a **turned** step here. A phase with `a = 0` is a whole direction and is
written `k`.

| Phase | One period of steps | In words |
|---|---|---|
| `0` | `→` | flat |
| `0 + 1/3` | `→ → ↗` | one step in three is turned |
| `0 + 2/5` | `→ → ↗ → ↗` | two steps in five are turned |
| `1` | `↗` | the diagonal |
| `1 + 2/5` | `↗ ↗ ↑ ↗ ↑` | the same pattern, one place round the ring |
| `2 + 2/5` | `↑ ↑ ↖ ↑ ↖` | and one place more |

```
               ......#    #....
               ......#    .#...
               .....#.    .#...
               .....#.    ..#..
               ....#..    ..#..
               ...#...    ..#..
..........#    ...#...    ...#.
........##.    ..#....    ...#.
.....###...    ..#....    ....#
...##......    .#.....    ....#
###........    #......    ....#
0 + 2/5        1 + 2/5    2 + 2/5        ten steps each
```

## 3.3 The same phase as a pair of whole numbers

A phase is also one pair `(x, y)`: where one period of the line ends up.

```
k + a/b    is the pair    (b − a) steps of direction k,  plus  a steps of direction k + 1
```

| Phase | Pair | | Phase | Pair |
|---|---|---|---|---|
| `0` | `(1, 0)` | | `1 + 4/7` | `(3, 7)` |
| `0 + 1/3` | `(3, 1)` | | `2` | `(0, 1)` |
| `0 + 2/5` | `(5, 2)` | | `2 + 2/5` | `(−2, 5)` |
| `1` | `(1, 1)` | | `7 + 1/2` | `(2, −1)` |

Back from a pair to a phase, in whole numbers. Divide out any common factor. Find the two neighbouring
directions `A` and `D` the pair lies between, counting `A` itself in. Then

```
a = A × pair        b = a + pair × D        where  (p, q) × (r, s)  means  p·s − q·r
```

For `(3, 7)`: it lies between `(1, 1)` and `(0, 1)`, so `k = 1`, `a = 1·7 − 1·3 = 4`, and
`b = 4 + (3·1 − 7·0) = 7`. The phase is `1 + 4/7`. This works because `A × D` is 1 for every pair of
neighbouring directions.

Both forms are used. The fraction says how a line steps (§4) and is what a call holds as it reads (§6). The
pair is what turns (§8).

## 3.4 The other end (Checked)

The same pixels walked from the other end give the same fraction, four places round the ring: the phase plus
4, the pair with both signs changed. So a line by itself has no direction of travel, and its phase can be kept
in half the ring, from 0 up to 4. Today's machine already holds each line one way round (§2.2).

---

# 4. Drawing: how a line steps

The call keeps one more whole number as it runs, the **remainder** `e`. It says where the call stands in its
period, which is what `phase_id` says for a loop of several beads.

```
e starts at 0
each lap:     e = e + a
              if e >= b:    e = e − b,  and step in direction k + 1
              otherwise:                    step in direction k
```

```
phase 0 + 2/5      remainder:  2  4  1  3  0      steps:  →  →  ↗  →  ↗
phase 2 + 2/5      remainder:  2  4  1  3  0      steps:  ↑  ↑  ↖  ↑  ↖
```

The remainder goes round a loop of `b` places, `a` places at a time. Each time it comes round, the line takes
its turned step. **The angle is how fast the phase runs.** A flat line is `→` on every lap. One notch on from
it is the same loop with `↗` on one lap. Turning never breaks the loop.

The same rule in one line: number the directions round the ring, add the phase at every lap, and each step's
direction is how far the whole part of the sum moved.

```
direction of step i  =  ⌊(i + 1) · phase⌋ − ⌊i · phase⌋        which is always k or k + 1
```

What follows from the rule:

- **Two directions only**, and they are neighbours on the ring.
- **The turned steps are spread as evenly as whole numbers allow.** Any two stretches of the same length
  differ by at most one turned step. That is also the whole of what "straight" means on a grid: the two tests
  agree on every pattern tried (**Checked**).
- **Runs come in two lengths.** Between one turned step and the next there are `⌊b/a⌋` or `⌈b/a⌉` steps.
  Runs of 3 and 4 in turn are the phase `0 + 2/7`, with no rule of their own.
- **Straight is rare.** Of the 8,192 patterns of 13 steps over two neighbouring directions, 282 are straight
  (**Checked**).

**Where the line starts in its period.** Starting the remainder at `e0` and not at 0 gives the same line
entered at another place in its period: `b` patterns for one phase. A call holds this start with the phase
(§6.6).

---

# 5. Turning: the notches

Turning a line is not a conversion from an angle. A line of `n` steps can show only certain phases, they come
in a fixed order, and turning is moving to the next one.

## 5.1 The notches of a line

**The phases a line of `n` steps can show are the fractions `a/b` with `b` no larger than `n`** (**Checked**:
a call never holds a bottom number larger than its steps so far, and every such fraction, drawn, reads back
as itself). In order, between one direction and the next, these are the notches of its rotation. A 14-pixel
line has 13 steps, so its first notch is 1 in 13.

A 5-step line has 10 notches between flat and the diagonal:

```
                                                                                .....#
                                                                        .....#  ....#.
                                                .....#  .....#  ....##  ....#.  ...#..
                                .....#  ....##  ....#.  ...##.  ...#..  ...#..  ..#...
        .....#  ....##  ...###  ...##.  ..##..  ..##..  ..#...  ..#...  ..#...  .#....
######  #####.  ####..  ###...  ###...  ##....  ##....  ##....  ##....  ##....  #.....
0       1/5     1/4     1/3     2/5     1/2     3/5     2/3     3/4     4/5     1
```

| Steps in the line | Notches in an eighth of a turn | All the way round |
|---|---|---|
| 3 | 4 | 32 |
| 5 | 10 | 80 |
| 8 | 22 | 176 |
| 13 | 58 | 464 |

A longer line has every notch of a shorter one and more between them.

## 5.2 The next notch, in whole numbers

From two notches in a row, `a/b` then `c/d`, the next one is

```
(j·c − a) / (j·d − b)        with  j = ⌊(n + b) / d⌋
```

starting from `0/1` and `1/n`. For 5 steps: `0/1`, `1/5`, then `j = ⌊6/5⌋ = 1` gives `1/4`, then
`j = ⌊10/4⌋ = 2` gives `1/3`, then `j = ⌊9/3⌋ = 3` gives `2/5`, and so on to `1/1`, where the next direction
begins.

## 5.3 What moves at a notch (Checked)

**On arriving at notch `c/d`, every d-th pixel counted from the foot moves one place, and nothing else
moves.** On arriving at a whole direction, every pixel moves one place. This held at all 32, 80, 176 and 464
notches of lines of 3, 5, 8 and 13 steps.

A 14-pixel upright line, turned towards `↖`. Each digit is how far that pixel has moved sideways, foot first:

```
notch   phase       pixels, foot first    moved
  0     2           00000000000000
  1     2 + 1/13    00000000000001        13, the top one
  2     2 + 1/12    00000000000011        12
  3     2 + 1/11    00000000000111        11
  4     2 + 1/10    00000000001111        10
  5     2 + 1/9     00000000011111        9
  6     2 + 1/8     00000000111111        8
  7     2 + 1/7     00000001111111        7
  8     2 + 2/13    00000001111112        13 again
  9     2 + 1/6     00000011111122        6 and 12
 10     2 + 2/11    00000011111222        11
 11     2 + 1/5     00000111112222        5 and 10
 12     2 + 2/9     00000111122222        9
 ...
 58     3           each pixel one further than the one below
```

The shifted block grows down to the middle. Then the top pixel moves a second place, and so on. It is 58
notches to the diagonal, 116 for a quarter turn and 464 all the way round.

## 5.4 Finer notches are built from coarser ones (Checked)

Between two neighbouring notches `a/b` and `c/d`, a longer line adds `(a+c)/(b+d)`. Its pattern is the first
pattern followed by the second:

```
1/3  → → ↗       1/2  → ↗        between them   2/5  → → ↗ → ↗
```

This held for all 115 pairs of neighbours with bottom numbers up to 13. So no slope is ever missing or
irrational at a given length. A line holds the notch its length allows, and a longer line holds a finer one
that lies between the same two neighbours.

## 5.5 Notches are not evenly spaced

On 13 steps there are 9 notches in the 10 degrees next to an axis and 16 in the 10 degrees next to a diagonal.
So the number of notches between two lines is not a measure of the corner between them: the same corner,
turned, spans a different count. What stays the same is the turn as a pair (§8).

## 5.6 Turning about the middle

Turning a line about its middle, not its foot, is the same notches with the line entered at another place in
its period. One picture of it needs correcting. A 14-pixel upright with its top pixel moved one way and its
bottom pixel the other is not the first notch about the middle. Read by §6 it is `2 + 1/12`, entered at the
last place of its period: two turned steps 12 apart are one in every 12. The first notch, `2 + 1/13`, is the
top pixel alone.

---

# 6. Reading: recognizing a line from its pixels

This is the recognition half. A call of `line` takes one pixel at a time and does one whole-number test on it.
The rule is published (Debled-Rennesson and Reveillès, 1995, appendix B). What is new here is using it as the
phase of a loop.

## 6.1 What the call holds

| Held | Meaning |
|---|---|
| `k`, `a`, `b` | the phase: the simplest one that fits the pixels so far |
| `x`, `y` | the steps so far, and how many of them were turned |
| `m` | the lowest remainder so far. A pixel's remainder is `r = a·x − b·y`, and the call allows `m` to `m + b − 1` |
| `UF`, `UL` | the first and the last pixel with remainder `m`: the ones that have turned most |
| `LF`, `LL` | the first and the last pixel with remainder `m + b − 1`: the ones that have turned least |

A pixel is written as its own `(x, y)`: its steps from the start, and how many of them were turned. That is 14
small whole numbers for a call, whatever its length.

## 6.2 The first steps

While every step has gone the same way, the call holds that whole direction `d` and nothing more. The first
step that differs settles the octant:

- **one direction further round, `d + 1`:** `k = d`, and the steps so far all went straight on;
- **one direction back, `d − 1`:** `k = d − 1`, and the steps so far were all turned steps;
- **any other direction:** no line fits.

## 6.3 The test for each new pixel

For the new pixel `(x, y)` work out `r = a·x − b·y`.

| `r` | Meaning | What changes |
|---|---|---|
| `m` to `m + b − 1` | the pixel fits | nothing, but if `r = m` it becomes `UL`, and if `r = m + b − 1` it becomes `LL` |
| `m − 1` | one place out on the side that has turned most: the same line, finer | `a/b` is read from `UF` to this pixel; `LF` becomes `LL`; this pixel becomes `UL`; `m` is its remainder |
| `m + b` | one place out on the side that has turned least: the same line, finer | `a/b` is read from `LF` to this pixel; `UF` becomes `UL`; this pixel becomes `LL`; `m` is its remainder less `b − 1` |
| anything else | no line fits | the call ends at the pixel before. This is a corner |

The whole of it, as it stands in `algorithm-phases.js`:

```js
function feed(s, dir) {
	if (s.n === 0) { s.d0 = dir; s.n = 1; return true; }
	if (s.k < 0) {
		if (dir === s.d0) { s.n++; return true; }
		const n = s.n;
		if (dir === next(s.d0)) {
			// the steps so far went straight on: n steps, none turned
			s.k = s.d0; s.a = 0; s.b = 1; s.m = 0; s.x = n; s.y = 0;
			s.UF = [0, 0]; s.LF = [0, 0]; s.UL = [n, 0]; s.LL = [n, 0];
		} else if (dir === prev(s.d0)) {
			// the steps so far were the turned ones: n steps, all turned
			s.k = dir; s.a = 1; s.b = 1; s.m = 0; s.x = n; s.y = n;
			s.UF = [0, 0]; s.LF = [0, 0]; s.UL = [n, n]; s.LL = [n, n];
		} else return false;
	} else if (dir !== s.k && dir !== next(s.k)) return false;
	const x = s.x + 1, y = s.y + (dir === s.k ? 0 : 1);
	const r = s.a * x - s.b * y;
	if (r >= s.m && r < s.m + s.b) {
		if (r === s.m) s.UL = [x, y];
		if (r === s.m + s.b - 1) s.LL = [x, y];
	} else if (r === s.m - 1) {
		s.LF = s.LL; s.UL = [x, y];
		s.a = y - s.UF[1]; s.b = x - s.UF[0]; s.m = s.a * x - s.b * y;
	} else if (r === s.m + s.b) {
		s.UF = s.UL; s.LL = [x, y];
		s.a = y - s.LF[1]; s.b = x - s.LF[0]; s.m = s.a * x - s.b * y - s.b + 1;
	} else return false;
	s.x = x; s.y = y; s.n++;
	return true;
}
```

It is two multiplications and a few comparisons for each pixel, with no search and no table.

## 6.4 A worked line

A line drawn at `0 + 5/13`, read one step at a time:

```
steps: → → ↗ → → ↗ → ↗ → → ↗ → ↗

step   holds        fits any phase between     a/b    m   UF     UL      LF     LL
  1 →  0            7 and 1
  2 →  0            7 + 1/2 and 0 + 1/2
  3 ↗  0 + 1/3      0 and 0 + 1/2              1/3    0   0,0    3,1     2,0    2,0
  4 →  0 + 1/3      0 and 0 + 1/2              1/3    0   0,0    3,1     2,0    2,0
  5 →  0 + 1/3      0 and 0 + 2/5              1/3    0   0,0    3,1     2,0    5,1
  6 ↗  0 + 1/3      0 + 1/4 and 0 + 2/5        1/3    0   0,0    6,2     2,0    5,1
  7 →  0 + 1/3      0 + 1/4 and 0 + 2/5        1/3    0   0,0    6,2     2,0    5,1
  8 ↗  0 + 3/8      0 + 1/3 and 0 + 2/5        3/8    0   0,0    8,3     5,1    5,1
  9 →  0 + 3/8      0 + 1/3 and 0 + 2/5        3/8    0   0,0    8,3     5,1    5,1
 10 →  0 + 3/8      0 + 1/3 and 0 + 2/5        3/8    0   0,0    8,3     5,1    5,1
 11 ↗  0 + 3/8      0 + 1/3 and 0 + 2/5        3/8    0   0,0    8,3     5,1    5,1
 12 →  0 + 3/8      0 + 1/3 and 0 + 2/5        3/8    0   0,0    8,3     5,1    5,1
 13 ↗  0 + 5/13     0 + 3/8 and 0 + 2/5        5/13   0   0,0    13,5    5,1    5,1
```

Step 8 in full. The pixel is `(8, 3)`: 8 steps, 3 of them turned. The call holds `1/3` with `m = 0`, so
`r = 1·8 − 3·3 = −1`, which is `m − 1`. The line is still straight but finer. The new fraction is read from
`UF = (0, 0)` to this pixel: `a = 3 − 0`, `b = 8 − 0`, so `3/8`.

And a line that turns a corner:

```
steps: → → ↗ → → ↗ ↗ ↗ ↗

  6 ↗  holds 0 + 1/3, fits any phase between 0 + 1/4 and 0 + 2/5
  7 ↗  r = 1·7 − 3·3 = −2: no line fits. The call ends at the pixel before.
```

## 6.5 What it guarantees (Checked)

Every pattern of 1 to 13 steps over two neighbouring directions, in each of the 8 octants: 131,056 patterns,
each compared with brute force over all pairs of its pixels.

- **Straight or not:** the call takes exactly the straight patterns and stops every other one at the first
  pixel that breaks it. 0 differences.
- **What it holds:** always the simplest phase that fits, which is the one with the smallest bottom number.
  0 differences.
- **Never finer than its length:** the bottom number is never larger than the steps so far.
- **From either end:** the same pixels read from the other end give the same fraction and the same range,
  four places round the ring.

Simplest matters. It makes the phase a name for the pixels: the same pixels always give the same phase, and
the cheapest loop that draws them.

## 6.6 The start is held too (Checked)

`−m` is the remainder the line started with. The step rule of §4, started at `e0 = −m` with the phase held,
draws exactly the pixels that were read, for every straight pattern. So `X`, `laps`, the phase and this start
state a line completely.

## 6.7 The range of phases that fit (Checked)

A stretch of pixels fits more than one phase. All the phases it fits lie strictly between two ends, and both
ends are read off the same four pixels, with no search:

```
lowest:    from LF to one turned step short of UL      (UL.y − LF.y − 1) / (UL.x − LF.x)
highest:   from UF to one turned step beyond LL        (LL.y − UF.y + 1) / (LL.x − UF.x)
```

At step 13 above, `UL = (13, 5)`, `LF = LL = (5, 1)` and `UF = (0, 0)`: lowest `(5 − 1 − 1)/(13 − 5) = 3/8`,
highest `(1 − 0 + 1)/(5 − 0) = 2/5`.

A run of `n` steps in one direction `d` fits everything between `n − 1` steps of `d` plus one step of
`d − 1`, and `n − 1` steps of `d` plus one step of `d + 1`. Five flat steps fit everything between `(5, −1)`
and `(5, 1)`.

The range is what a corner is read from (§8.3). It agreed with brute force on every pattern.

## 6.8 Longer lines sharpen

An exact slope is never needed. A short line holds a coarse phase, a longer one a finer phase, and the finer
one always lies inside what the coarser one allowed. An irrational slope is a phase that keeps sharpening for
as long as the line goes on.

## 6.9 Read back (Checked)

- **From the start of its period:** a line drawn at any notch reads back as that notch. This held at all 32,
  80, 176 and 464 notches.
- **Entered anywhere in its period:** the drawn phase always lies inside the range read (5,600 lines, no
  exception). The phase held is the drawn one for 78%, 62%, 61% and 53% of lines of 3, 5, 8 and 13 steps, and
  a simpler one that fits the same pixels for the rest. Three steps `→ ↗ →` drawn at `1/3` are also two steps
  of `1/2` and one more, and `1/2` is the simpler.
- **Patterns and phases:** the 282 straight patterns of 13 steps hold 59 different phases between them. The
  start remainder tells apart the patterns that share a phase.

---

# 7. The line function

```
line:    X —(step)— X                 one bead, one loop, like today's #14
call:    line(X, laps, phase)
```

- **`X`** is whatever stands on every pixel: D44's parameter, as it is written today. It is bound by the first
  pixel, and each further lap has to hold the same neuron.
- **`laps`** is the length, as today.
- **`phase`** is `k + a/b`.
- **`step`** is the one thing that is new in the function. Today a loop's relation has one fixed offset. Here
  the offset is direction `k` or `k + 1` of the ring, chosen at each lap by the remainder (§4), and tested at
  each lap by the reader (§6).

## 7.1 A call, next to today's (Proposed)

| | Today's `#14` | `line` |
|---|---|---|
| The function | `#1 → #1 [+1,+0]` | `X → X [step]` |
| Bound in the call | nothing | `X`, `laps`, `phase` |
| Each covered pixel | bead `p0`, lap | bead `p0`, lap, and how many laps were turned |
| The call's tip | `phase_id`, `lap`, `step` | the same, and the reader of §6.1 |
| Grows by | the next pixel at the fixed offset | the next pixel in direction `k` or `k + 1`, if it passes the test |
| Ends | where the next pixel is missing | where no phase fits |

A pixel's place in the line follows from its two counts: `x − y` steps of direction `k` and `y` steps of
direction `k + 1` from the start.

## 7.2 What it replaces

The 18 functions of §2.1, each as this one function with a different binding:

| Today | As the one function |
|---|---|
| `#14`, `#15`, `#16`, flat in colours 1 to 3 | `line(1, laps, 0)`, `line(2, laps, 0)`, `line(3, laps, 0)` |
| `#17`, upright | `line(1, laps, 2)` |
| `#18`, `#19`, the two diagonals | `line(1, laps, 1)`, `line(1, laps, 3)` |
| `#20`, `#28`, `#21`, `#29`, runs of 3 | `line(1, laps, 0 + 1/3)` |
| `#22`, `#23`, runs of 4 | `line(1, laps, 0 + 1/4)` |
| `#24`, `#25`, runs of 2 | `line(1, laps, 0 + 1/2)` |
| `#26`, `#27`, runs of 5 | `line(1, laps, 0 + 1/5)` |
| `#30`, `#31`, runs of 3 in colour 2 | `line(2, laps, 0 + 1/3)` |
| runs of 3 and 4 in turn | `line(1, laps, 0 + 2/7)` |

A green line at `2 + 3/8`, never seen, is `line(green, laps, 2 + 3/8)` with no new function.

## 7.3 Today's machine is halfway there

`#20` is `#14@l2 → #14@l0`: the lap inside a run counts 0, 1, 2, and then the diagonal step sets it back to 0.
That lap is the remainder, for the phases `1/b`. The line function does two things to it. The length of the
count becomes a variable, `b`. And the count advances by `a` at each lap, not by 1.

An earlier reading of the staircase was a line of lines, `line(line(black, 3, →), n, ↘)`. The phase replaces
it. A line of lines needs a rule for uneven runs and has none. The phase needs none.

---

# 8. Corners

## 8.1 What a corner is

```
corner:   line@last —(turn)— line@first
call:     corner(X, laps1, phase1, laps2, turn)
```

Two calls of `line` and one number between them. The second line's phase is the first's, turned by `turn`.
The turn is a phase like any other: `2` is a quarter turn, `1` an eighth, `0 + 1/2` a slight bend.

## 8.2 Turning in whole numbers

Take both lines as pairs (§3.3).

```
to turn (x, y) by the turn (c, d):                      (c·x − d·y,  d·x + c·y)
to read the turn, the second line seen from the first:   (x1·x2 + y1·y2,  x1·y2 − y1·x2)
```

A turn is a pair too, so it has a phase: `(0, 1)` is 2, `(1, 1)` is 1, `(2, 1)` is `0 + 1/2`.

```
(5, 2) at 0 + 2/5    turned by (0, 1), turn 2          gives (−2, 5) at 2 + 2/5
(5, 2) at 0 + 2/5    turned by (1, 1), turn 1          gives (3, 7)  at 1 + 4/7
(4, 1) at 0 + 1/4    turned by (2, 1), turn 0 + 1/2    gives (7, 6)  at 0 + 6/7
```

Read back, `(3, 7)` seen from `(5, 2)` is `(29, 29)`, which is `(1, 1)` again.

- **Adding phases is exact only for quarter turns.** An eighth turn of `0 + 2/5` is `1 + 4/7`, not
  `1 + 2/5`. Multiplying pairs is exact for every turn.
- **Only quarter turns keep the length.** A quarter turn maps the grid onto itself: the pattern of steps is the
  same, two places round the ring. Any other turn changes the bottom number, here from 5 to 7.
- **In fractions,** `a/b` turned by `c/d` lands on `(a·d + b·c) / (b·d − a·c)`. `1/3` turned by `1/2` is `5/5`,
  the diagonal.
- **A mirror image** has the turn `(c, −d)`: 2 becomes 6, and 1 becomes 7.

## 8.3 Reading a corner

Pixels are numbered along the stroke from 0. The reader of §6 takes them in that order.

1. **How far each line reaches.** The first line is read from the start until no phase fits. It reaches pixel
   `f`. The second line is read from the far end backwards, the same way. It reaches back to pixel `g`.
2. **The corner zone** is pixels `g` to `f`, which either line could claim. A quarter turn has a zone of one
   pixel, the corner itself.
3. **Each line's range.** Each line is read again from the steps only it can claim, the first up to pixel `g`
   and the second from pixel `f`. That gives each a range of directions, two pairs (§6.7).
4. **The range of turns.** Seen from the first line's highest direction, the second's lowest is the lowest
   turn that fits. Seen from the first's lowest, the second's highest is the highest turn that fits.
5. **The turn held is the simplest one in that range.** That is a whole turn if one lies inside. If several
   do, it is the one nearest the turn between the two phases held. If none does, it is the fraction with the
   smallest bottom number, as for a line.

```
............+        steps: → → → → → → ↗ ↗ ↗ ↗ ↗ ↗
...........+.
..........+..        #  only the first line can claim
.........+...        +  only the second
........+....        o  the zone: pixels 5 to 7
.......o.....
#####oo......
```

The first line can take the first `↗` and reaches pixel 7. The second can take the last `→` and reaches back
to pixel 5. From its own five steps the first line fits everything between `(5, −1)` and `(5, 1)`, and the
second everything between `(5, 4)` and `(4, 5)`. So the turn fits anything between `(29, 15)` and `(15, 29)`,
which is `0 + 15/29` and `1 + 14/29`. One whole turn lies inside, and the corner holds `1`.

The same corner at four rotations. Both lines change. The turn read does not:

```
                                                                                       +.........
                                                                                       .+........
                                                                                       ..+.......
                                                      ...+......                       ...+......
                                                      ....+.....                       ....+.....
                                                      .....+....                       .....+....
                     ......+...                       .....+....                       ......+...
                     .......+..                       ......+...                       .......+..
                     .......+..                       .......+..                       ........+.
.........+           .......+..                       .......+..                       .........o
.........+           ........+.                       ........+.                       ........#.
.........+           ........+.                       .........+                       .......#..
.........+           ........+.                       .........o                       ......#...
.........+           .........+                       ........#.                       .....#....
.........+           .........+                       ......##..                       ....#.....
.........+           .........o                       .....#....                       ...#......
.........+           ......###.                       ...##.....                       ..#.......
.........+           ...###....                       ..#.......                       .#........
#########o           ###.......                       ##........                       #.........
0 then 2: reads 2    0 + 1/3 then 2 + 1/3: reads 2    0 + 2/3 then 2 + 2/3: reads 2    1 then 3: reads 2
```

## 8.4 Checking a corner the machine already knows

A learned corner has its turn in the dictionary, as a pair. On a seen corner it either lies in the range of
step 4 or it does not:

```
lowest × turn > 0     and     turn × highest > 0
```

That is two whole-number comparisons.

## 8.5 Which end meets which

A line has two ends and is held one way round (§3.4). A corner gives it a direction: the walk goes along the
first line to the corner and away along the second. So a corner names the end of each line that meets, as
today's threads do: `#17` joins the flat line's last pixel to the upright's first, and `#19` joins the flat
line's last pixel to the upright's fourth.

The first line is walked forwards when the corner is at its last lap, and the second when the corner is at its
first lap. Otherwise the line is walked backwards, and its pair changes sign before the turn is taken.
Changing one sign moves the turn 4 places round. Nothing else is needed for the four ways two lines can meet
(**Proposed**).

## 8.6 What the checks showed (Checked)

Every corner was drawn with the first line at every notch and every start remainder, and the second line at
three start remainders: 245,964 corners, with lines of 5, 8 and 13 steps and 15 turns.

**The drawn turn always fits.** With each line read from the steps only it can claim, the drawn turn lay
inside the range read in 245,228 of the 245,228 corners that read as two lines.

**How often the turn held is exactly the turn drawn:**

| Turn drawn | 5 steps each | 8 steps | 13 steps |
|---|---|---|---|
| 1, 2, 3, 5, 6, 7 | 100% | 100% | 100% |
| `0 + 1/2`, `1 + 1/2`, `7 + 1/2` | 41% to 87% | 98% to 100% | 100% |
| `0 + 1/3`, `0 + 2/3`, `1 + 2/3` | 0.5% to 15% | 52% to 76% | 96% to 99% |
| `0 + 1/4`, `0 + 2/5`, `0 + 1/5` | under 1% | 2% to 13% | 39% to 74% |

- **A miss is a coarser reading, not a wrong one.** Whenever the turn held was not the turn drawn, a simpler
  turn also fitted the pixels and was held, as the rule says: `0 + 1/2` for a drawn `0 + 1/3`.
- **It is the same law as a line.** A short corner holds a coarse turn and a longer one a finer turn.
- **Whole turns read exactly at every length tried**, at every rotation.
- **The zone:** one pixel for turns 2, 3, 5 and 6, always. One to three pixels for the eighth turns 1 and 7.
  For a slight bend it is long, up to 21 pixels on 13-step lines, because most pixels could belong to either
  line.
- **One line:** 736 slight bends between short lines read as one straight line. They are straight, to that
  length.
- **Three lines:** never.

**Reading forwards only.** If the first line simply takes everything it can, zone included, the second line
never has to be read backwards. That is sharper on slight bends: `0 + 1/4` on 13 steps is read exactly in 88%
of cases, against 74%. But it can be wrong. The range it gives left the drawn turn outside in up to 1.6% of
cases, and on lines of 8 and 13 steps it misread turn 1 in 1.5%. Leaving the zone out was never wrong. The
full tables are in §14.

## 8.7 What it replaces

| Today (§2.2) | As one function |
|---|---|
| `#17`, flat 5 then down 5 | `corner(1, laps1, 0, laps2, 2)` |
| `#18`, flat 7 then down 7 | the same function, with another `laps1` |
| `#19`, the same corner a quarter turn on | the same function, with `phase1` at 2 |
| `#21`, flat then diagonal | `corner(1, laps1, 0, laps2, 1)`: the same function if the turn is left open |

`@l3` and `@l5` become "its last lap". The two directions and the offset become the turn.

---

# 9. Shapes and scaling

## 9.1 The square (Checked)

```
square:   line@last —(turn 2)— line@first        a loop of one bead, where the bead is a line
call:     square(X, laps, phase)                    four laps
```

At each lap of this loop the line's phase advances by the turn, the way a line's remainder advances by `a` at
each lap of its own loop.

```
                                      ......o......
                                      .....#.#.....
                                      ....#...#....
                        .....#o...    ...#.....#...
           ....##o..    ...##..#..    ..#.......#..
           .###...#.    .##....#..    .#.........#.
o#####o    o......#.    o.......#.    o...........o
#.....#    #......#.    #.......#.    .#.........#.
#.....#    #.......#    .#.......#    ..#.......#..
#.....#    .#......#    .#.......o    ...#.....#...
#.....#    .#......o    ..#....##.    ....#...#....
#.....#    .#...###.    ..#..##...    .....#.#.....
o#####o    ..o##....    ...o#.....    ......o......
0          0 + 1/3      0 + 1/2       1                six steps a side
```

Squares of 5, 8 and 13 steps a side, at every notch and every start remainder: 5,528 squares.

- **The loop closes exactly**, every time. A quarter turn maps the grid onto itself, so the four sides are one
  pattern.
- **Every corner reads as turn 2:** 22,112 of 22,112.

## 9.2 Sides in a ratio (Proposed)

The lengths of two lines of a shape are two lap counts. As with any number, three things can be true of them:

- **always the same:** a constant, which is today's fixed lap;
- **in a fixed ratio to another number:** a scaling relation, holding that ratio;
- **free:** a variable of its own.

Squares of 3, 4 and 5 have sides that vary together in the ratio 1, so `square(X, laps, phase)` has one length.
A rectangle's ratio varies, so it has two. A ratio is a fraction `p/q`, the same kind of number as the
fraction of a phase: the side ratio of a rectangle is the slope of its diagonal.

**The turn and the ratio are one number.** Take two sides as pairs, start to end. The second, seen from the
first by the rule of §8.2 and divided by the first's own length squared, is one ratio of pairs. Its direction
is the turn and its size is the scale:

```
first side (6, 2), second side (−1, 3)

second seen from first:   (6·(−1) + 2·3,  6·3 − 2·(−1))  =  (0, 20)
first, with itself:       6·6 + 2·2                      =  40
relation:                 (0, 20) / 40  =  (0, 1) / 2       turn 2, half as long
```

So the scaling relation between two sides is the corner's turn with a bottom number. A square is `(0, 1)/1`.
This is exact for the pairs. Reading it from pixels has the corner zone to deal with, and is **Open**.

§11 makes this relation the way a shape holds every one of its numbers.

## 9.3 The other cases raised (Proposed)

- **A filled rectangle** is a line of lines: `line(line(black, a, 0), b, 2)`, the same function used twice,
  with the inner call as the outer one's `X`.
- **A line as a rectangle one pixel wide:** anything can stand as a one-lap line of itself. A bare row where a
  stack of rows is expected is that stack with one lap.
- **A striped line:** five colours repeating is `line(P, laps, phase)`, where `P` is the thread of the five
  colours. Then `laps` counts repetitions of `X` whatever `X` is, and what tells the striped line from the
  solid one is `X` itself.
- **Touch points:** "the stem meets the bar at lap 3 of 7" becomes "at 1/2 of the bar". One T then fits every
  size, and an L and a T differ only in that share (§11).
- **Curves:** a phase that changes along the stroke. A closed round shape is the phase going once round the
  ring. This is now §10.

---

# 10. Curves: the stroke

A line holds one pair for its whole length. A curve is a line whose pair turns as it goes. One rule draws
both: the rule of §4, and one thing more.

## 10.1 One rule for a line and an arc (Checked)

A call holds a **pair** `w`, a **remainder** `H` and a **bend** `g`, all whole numbers. At each lap:

```
the two candidate steps are the ring directions either side of the pair: k and k + 1

for each candidate s        H(s) = H − 2·(w × s) + g·(s · s)        × is the cross product, · the dot product
take the step               whose H(s) is nearer 0
then                        w = w + g·(s turned a quarter)
```

On a tie the step that leaves the pixel outside the curve is taken. For a line that is the step in
direction `k`. A pair that lies exactly on a ring direction has that direction as one candidate. The other is
the next direction the way the stroke bends: one further round for a line and for a stroke to the left, one
back for a stroke to the right.

- **Bend 0 is the line of §4.** The pair never changes. `H` rises by `2a` at a step in direction `k` and falls
  by `2(b − a)` at a turned step. That is the remainder of §4, doubled and centred on 0: it stays between
  `−b` and `b`, where §4's stays between 0 and `b`. At every notch of a 13-step line and every start
  remainder, 8,496 strokes, each one is a line of §4 and reads back as its own phase. From remainder 0, a
  stroke of pair `(x, y)` ends exactly on `(x, y)`: 1,680 pairs.
- **Any other bend is an arc.** Its radius is the length of the pair divided by the bend. Its centre lies
  where the pair, turned a quarter and divided by the bend, points from the pixel. So bend 1 puts the centre
  on a pixel, bend 2 on a half pixel, and bend `g` on a grid `g` times finer than the pixels.
- **A positive bend goes round the way the ring is numbered**, to the left. A negative bend goes to the right.
- **Left and right are mirror images.** The stroke with pair `(−x, y)`, bend `−g` and remainder `−H` is the
  stroke with pair `(x, y)`, bend `g` and remainder `H` seen in a mirror, step for step: 14,416 pairs of whole
  circles and 43,988 pairs of strokes of 24 laps, none differing.
- **What the numbers are.** The pair is the spoke from the centre to the pixel, turned a quarter and
  multiplied by the bend. The remainder is the bend times how far the pixel is off the true circle, in
  squared distance. Nearest 0 is nearest the curve, as it is for a line.
- **The start remainder moves the radius a little**, as a line's start remainder moves the line sideways.

A quarter of the circle of radius 5. The call starts on the rightmost pixel with pair `(0, 5)`, bend 1 and
remainder 0:

```
lap   pair       a step in k leaves   a step in k + 1 leaves   step taken   remainder
1     (0, 5)     ↑    1               ↖   −8                   ↑             1
2     (−1, 5)    ↑    4               ↖   −5                   ↑             4
3     (−2, 5)    ↑    9               ↖    0                   ↖             0
4     (−3, 4)    ↑    7               ↖    0                   ↖             0
5     (−4, 3)    ↖    4               ←   −5                   ↖             4
6     (−5, 2)    ↖   12               ←    1                   ←             1
7     (−5, 1)    ↖   11               ←    0                   ←             0
```

After seven laps the pair is `(−5, 0)`: the first pair turned a quarter. The next seven laps are the same
seven, two ring places on.

## 10.2 Circles (Checked)

A stroke with a bend, left to run, comes back to its first pixel.

```
...#####...
..#.....#..
.#.......#.
#.........#
#.........#
#....+....#         radius 5 about the pixel marked +: 28 pixels
#.........#         four quarters of 7 steps:   ↑ ↑ ↖ ↖ ↖ ← ←   then the same, two ring places on
#.........#
.#.......#.
..#.....#..
...#####...
```

- **It comes back exactly:** on its first pixel, with the pair and the remainder it started with. Every radius
  squared from 1 to 3,600 about a pixel, 14,399 circles about a pixel corner, and 28,832 more from every
  start pair up to 30 each way at bends 1, 2, 3 and 5, to the left and to the right: no failure.
- **Bend 1 about a pixel is the classic circle.** For radius 1 to 120 the pixels are those of the midpoint
  circle, and none is more than half a pixel from the true circle. From any start pair, at any of those
  bends, the furthest pixel is 0.49 to 0.56 of a pixel off, the same to the right as to the left.
- **Four equal quarters.** Each quarter is the one before, two ring places on, in every circle about a pixel
  or a pixel corner. So a circle is a loop of the same kind as the square of §9.1:

  ```
  square:   line    —(turn 2)— line        four laps
  circle:   quarter —(turn 2)— quarter     four laps
  ```

- **Sizes come in notches, as slopes do.** A range of radius gives one and the same circle. Radius 1 to 60
  about a pixel holds 1,211 different circles.

  | Radius | The same pixels for every radius squared from | Pixels |
  |---|---|---|
  | 3 | 8 to 10 | 16 |
  | 5 | 25 to 28 | 28 |
  | 10 | 100 to 105 | 56 |
  | 20 | 397 to 405 | 112 |
  | 40 | 1,600 to 1,602 | 228 |

## 10.3 A circle is a line's rotation, laid end to end (Checked)

Going round a circle, the direction passes through every phase in ring order. The line reader of §6, fed a
circle, takes one line after another, each further round than the last.

| Radius | Pixels | Lines read | Longest line, steps |
|---|---|---|---|
| 2 | 12 | 4 | 3 |
| 3 | 16 | 6 | 3 |
| 4 | 24 | 8 | 4 |
| 5 | 28 | 8 | 5 |
| 6 | 32 | 8 | 5 |
| 7 | 40 | 8 | 6 |
| 8 | 44 | 8 | 6 |
| 9 | 52 | 9 | 7 |
| 10 | 56 | 8 | 8 |
| 14 | 80 | 16 | 9 |
| 20 | 112 | 16 | 11 |
| 40 | 228 | 20 | 16 |
| 100 | 564 | 44 | 26 |
| 200 | 1,132 | 64 | 38 |

Circles of radius 2 to 200 read as 8,265 lines, with 8,066 joints between them.

- **Every line agrees with the circle.** The circle's own direction at a pixel is the spoke turned a quarter.
  At one pixel or more of every line, that direction lies inside the range the line holds (§6.7): 8,265 of
  8,265.
- **A curve looks straight for a while.** From radius 4 up, the longest line in a circle of radius `R` is 2 to
  2.72 times `√R` steps. At radius 10 it is 8 steps.
- **Small circles are polygons.** Radius 4 to 8 each read as 8 lines. Of the 55 circles of radius squared 2
  to 56 about a pixel, radius 1.4 to 7.5, 54 read as 4 to 8 lines and one as 12. Those are the sizes a 14×14
  board can hold.
- **The lines come in ring order.** The range of the next line never lies wholly before the range of the last:
  0 of 8,066 joints. The phases held are not a safe guide: at 117 joints the simplest phase of the next line
  is an earlier one. Compare ranges.
- **A circle is not each notch once.** One period of every notch of an `n`-step line, laid end to end in ring
  order, closes exactly, for 3, 5, 8 and 13 steps. It is not round: its nearest corner is 0.94 of its
  furthest from the middle. A circle holds each notch for as long as the rule of §10.1 says, and that
  differs from notch to notch.

## 10.4 The stroke function, and a curve as a thread of strokes (Proposed)

```
stroke:   X —(step)— X                    the loop of §7, where the step also turns the pair
call:     stroke(X, laps, pair, bend)     with bend 0 it is line(X, laps, phase), the pair being the phase
circle:   stroke(X, pair, bend)           run until the pair is the first pair again
```

- **A stroke ends when its pair has turned a set amount**, or after a set number of laps. A quarter circle
  ends when the pair is the first pair turned a quarter, at any radius. Held that way, nothing in the stroke
  depends on its size.
- **A curve is a thread of strokes.** At a joint the pair carries over or turns. Carried over, the curve is
  smooth there. Turned, it is a corner, and the turn is §8's.
- **An S**, drawn by the rule: bend +1 from the pair `(−5, 0)` until the pair is `(5, 0)`, then bend −1 until
  it is `(−5, 0)` again. Each half takes 14 laps:

  ```
  ← ← ↙ ↙ ↙ ↓ ↓ ↓ ↓ ↘ ↘ ↘ → →  |  → → ↘ ↘ ↘ ↓ ↓ ↓ ↓ ↙ ↙ ↙ ← ←
  ```

What is the same again at every lap decides what the stroke is:

| The same again at every lap | The stroke | Where |
|---|---|---|
| the step | a line along one of the 8 directions: today's loop of one bead | §2.1 |
| the pair | a line at any slope | §7 |
| the bend: the pair turns by each step | an arc, and all the way round a circle | §10.1 |

What changes between strokes decides the shape. The pair turns once at a corner (§8). It turns by the same
turn after every side of a square (§9.1). The bend changes sign in the middle of an S.

A digit would be a short thread of strokes: a 1 is a line, a 7 is two lines and a turn, a 0 is an oval, a 3 is
two arcs with a corner between them. Drawn shapes of this kind are read back as such threads in §10.6. No
digit of MNIST has been read.

## 10.5 Reading an arc (Checked)

The arc's counterpart of §6. A call reads a stroke one step at a time, holds every circle that is still
possible, and stops at the first pixel no circle fits. Neither the centre nor the radius is known beforehand.
Panel 6 of the pictures shows it at work.

**What one step says.** The rule of §10.1 has a plain meaning. Of its two candidate steps, one leads to a
pixel further out and the other to that pixel's neighbour, one place inward. Take the point half way between
those two pixels:

```
the outer step is taken      exactly when that point is inside the circle of radius squared R² − 1/4, or on it
```

So each step read says of one point that it is **inside**, or that it is **outside**. The first pixel says it
of two more. A stroke starts on the pixel of its row or column that the circle passes nearest, so the point
half a pixel inward of the first pixel is inside, and the point half a pixel outward of it is outside.

**What that leaves for the centre.** Some radius puts every inside point inside and every outside point
outside exactly when every inside point is nearer the centre than every outside point. "Nearer to this point
than to that one" is one side of a straight line: the line half way between the two points. So the **room**
left for the centre is cut out by straight lines, and each step read cuts it again. The radius is not held.
At any centre still possible, it is whatever lies between the furthest inside point and the nearest outside
point.

**Cases.** Which two steps are the candidates depends on the octant of the pair, and the pair is the spoke
from the centre turned a quarter. The reader does not know the centre. So it holds one **case** for each run
of octants the pairs at the pixels could have been in. Along an arc the octant stays, or moves on by one, so
at each step a case becomes two at most, and a case ends when its room is cut away. Within a case each pixel
adds two more lines: the centre has to lie where that pixel's pair is in that octant.

**What the call holds.**

| Held | What it is |
|---|---|
| The way round | left or right. An arc to the left and an arc to the right are read by two calls |
| The cases | 17 at most at any time, in every run below |
| In each case, the room | an area with straight sides, a stretch of one line, or a single point |
| In each case, the points that still matter | a point is dropped when another says more wherever the centre can still be |

Every test is the sign of a whole number worked out from three lines, as a line's test is the sign of a cross
product. The numbers stay small. In a separate run over whole circles up to radius 60, 340 steps, the largest
was 3.7 × 10⁹.

**Read step by step.** The circle of radius 10 about a pixel, from its rightmost pixel. *Radius left* is a
bound: no circle still possible is smaller than the first number or larger than the second. The *simplest
circle* is the one the call would name: the smallest bend that has a centre left on its grid, then the
shortest pair, then the remainder nearest 0.

```
step      cases   radius left      a line still fits   simplest circle: pair, bend, remainder, and its radius
 1  ↑       2     0.5 and up       yes                 (0, 1),  1, −1      1.41
 2  ↑       3     1.2 and up       yes                 (1, 1),  1,  0      1.41
 3  ↑       4     1.8 and up       yes                 (1, 3),  1, −1      3.32
 4  ↖       3     1.8 and up       yes                 (1, 3),  1, −1      3.32
 5  ↑       3     3.6 and up       yes                 (1, 5),  1, −3      5.39
 6  ↖       3     4.1 and up       no                  (1, 6),  1,  0      6.08
 7  ↖       6     4.9 to 26.9      no                  (1, 7),  1,  0      7.07
 8  ↖       6     5.9 to 20.6      no                  (1, 8),  1,  0      8.06
 9  ↖       7     7.1 to 19.6      no                  (1, 9),  1,  4      8.83
10  ←       6     7.1 to 14.6      no                  (1, 9),  1,  4      8.83
11  ↖       6     8.2 to 14.6      no                  (1, 9),  1,  4      8.83
12  ←       6     8.2 to 14.4      no                  (1, 9),  1,  4      8.83
13  ←       6     8.2 to 13.4      no                  (1, 9),  1,  4      8.83
14  ←       8     8.2 to 12.9      no                  (1, 9),  1,  4      8.83
15  ←      10     8.5 to 12.5      no                  (1, 9),  1,  4      8.83
16  ←       9     8.8 to 12.4      no                  (0, 10), 1,  0     10.00
17  ←       8     9.2 to 12.4      no                  (0, 10), 1,  0     10.00
18  ↙       6     9.2 to 11.1      no                  (0, 10), 1,  0     10.00
19  ←       6     9.4 to 11.1      no                  (0, 10), 1,  0     10.00
20  ↙       6     9.4 to 10.9      no                  (0, 10), 1,  0     10.00
21  ↙       6     9.4 to 10.7      no                  (0, 10), 1,  0     10.00
22  ↙       8     9.4 to 10.7      no                  (0, 10), 1,  0     10.00
23  ↙       8     9.7 to 10.7      no                  (0, 10), 1,  0     10.00
24  ↓       8     9.7 to 10.6      no                  (0, 10), 1,  0     10.00
```

- **Step 6 is where a line stops fitting.** A call of `line` ends there. The arc goes on.
- **From step 7 the radius has an upper limit**, and it closes in from both sides.
- **From step 16 the simplest circle is the circle drawn:** pair `(0, 10)`, bend 1, remainder 0. That is two
  sevenths of the way round.

**The reader agrees with brute force.** Strokes of 5, 8 and 14 steps were drawn from every centre whose
coordinates are whole pixels, halves or thirds, 2.5 to 7 pixels from the first pixel, both ways round, from
every start remainder that keeps the first pixel the nearest of its row or column. The 14-step strokes have
centres on whole and half pixels, up to 6 pixels off.

| Steps | Strokes drawn | Different chains | The remainders that draw a chain are not the range read at that centre | A centre draws a chain and is left out | A centre is kept and does not draw it |
|---|---|---|---|---|---|
| 5 | 175,584 | 728 | 0 | 0 | 0 |
| 8 | 175,584 | 3,768 | 0 | 0 | 0 |
| 14 | 26,528 | 3,496 | 0 | 0 | 0 |

- **Chains that are not arcs are refused.** Every chain of 5 steps over the 8 directions was read both ways
  round: 65,536 readings. A circle fits 1,328 of them. Against the same centres, none is left out and none is
  kept that does not draw the chain.
- **Larger circles, against a second brute force.** It is written apart from the reader and works from the
  pairs. 297 stretches of circles of radius 10, 20 and 33 were tried at every centre on a pixel within reach,
  8,676,072 centres. One or the other finds a circle at 2,742 of them, and they give the same radii at every
  one.

**Whole circles read as one arc.** 4,020 circles, 221,456 steps, the longest 340 steps.

| Circles | Number | Not read as one arc | Own circle not among those kept |
|---|---|---|---|
| About a pixel, every radius squared from 4 to 150 | 147 | 0 | 0 |
| About a pixel, every 7th radius squared from 151 to 3,600 | 493 | 0 | 0 |
| Bend 2, every start pair of radius 3 to 7 | 504 | 0 | 0 |
| Bend 3, the same | 1,124 | 0 | 0 |
| Bends −1, −2 and −3, the same | 124, 504 and 1,124 | 0 | 0 |

For each of the first 147, the simplest circle read has the centre drawn.

**How fast the radius is fixed.** Stretches cut from a circle about a pixel, one starting on every pixel of
its round: 2,120 stretches. The circle drawn is among those kept in every one. The whole table is in §14.

| Radius drawn | Steps read | Part of the round | Radius left, middle case | Widest case | A line also fits | The simplest circle has the centre drawn |
|---|---|---|---|---|---|---|
| 5 | 7 | 0.25 | 3.6 to 8.9 | 3.3 to 11.3 | none | 16 of 28 |
| 5 | 10 | 0.36 | 4.3 to 6.1 | 4.1 to 7.2 | none | 28 of 28 |
| 10 | 8 | 0.14 | 6.3 to 26.4 | 4.9 and up | 8 of 56 | none of the other 48 |
| 10 | 13 | 0.23 | 8.5 to 13.4 | 7.6 to 13.8 | none | 24 of 56 |
| 10 | 21 | 0.38 | 9.5 to 10.7 | 9.4 to 11.0 | none | 56 of 56 |
| 20 | 21 | 0.19 | 17.8 to 22.9 | 17.2 to 26.7 | none | 64 of 112 |
| 20 | 34 | 0.30 | 19.3 to 20.7 | 19.2 to 22.2 | none | 112 of 112 |
| 40 | 34 | 0.15 | 37.9 to 41.4 | 36.0 to 46.9 | none | 112 of 228 |
| 40 | 55 | 0.24 | 39.6 to 40.4 | 39.1 to 40.6 | none | 228 of 228 |

- **A larger circle needs a smaller part of itself:** 10 steps of 28 at radius 5, 21 of 56 at radius 10, 34 of
  112 at radius 20, and 55 of 228 at radius 40 bring the simplest circle to the centre drawn every time.
- **The circle held draws the steps again.** In all 2,092 stretches that no line fits, the simplest circle
  read, drawn by the rule of §10.1, gives the same steps.
- **Short stretches are lines too.** At radius 10, 8 of the 56 stretches of 8 steps also read as a line. From
  13 steps on, none does.

**Wrong steps.** 17,699 arcs of 6 to 35 steps were drawn at random and given up to two wrong steps each.
A circle still fits 7,875 of them. A simplest circle is found for 7,769, and it draws the changed steps again
in every one. For the other 106 a circle fits, but no centre is found on a grid up to bend 12.

**Where the reader is narrower than the drawing rule.** About a centre that is not on a pixel, the rule of
§10.1 now and then passes through a pixel that is not the nearest of its row or column: just over half a
pixel off, next to where the octant changes. A stretch that starts on such a pixel still reads as an arc. The
circle that drew it is not among those kept.

| Bend | Circles | Quarter rounds, one from every pixel | No circle fits | The circle drawn is among those kept | First pixel not the nearest of its row or column |
|---|---|---|---|---|---|
| 1 | 124 | 3,568 | 0 | 3,568 | 0 |
| 2 | 504 | 14,800 | 0 | 14,784 (99.89%) | 16 |
| 3 | 1,124 | 33,008 | 0 | 32,884 (99.62%) | 124 |
| −2 | 504 | 14,800 | 0 | 14,784 (99.89%) | 16 |

**The lines read on the way are not enough.** Take only the lines of §10.3 and ask which centres agree with
every one of them. The radius stays loose: at radius 20, four lines over 30 pixels leave 15.3 to 28.9, where
the arc reader, on 34 steps, leaves 19.3 to 20.7. The reader has to work on the steps themselves.

**What it does not do.**

- **Ovals.** Only plain circles are read as one stroke. An oval reads as two arcs or more (§10.6).
- **Radius 1.** Its four steps each turn a quarter, and the octant moves on by two. Circles about a pixel
  read as one arc from radius 2 up. The brute-force runs start at radius 2.5.
- **Thick strokes and pixels out of order**, as for lines (§15).

It is also more to hold than a line's four pixels: up to 17 cases, each with its room.

## 10.6 A curve read as strokes

A chain of pixels is read as strokes, each taking every step it can. Three calls read side by side from the
same pixel: a line (§6), an arc to the left and an arc to the right (§10.5). The one that gets furthest is
the stroke, a line when it gets as far as either arc. The next stroke starts on the pixel after it.

Fifteen drawn shapes, read back. `check` prints each in full.

| Drawn | Read as |
|---|---|
| A circle about a pixel: radius squared 9, 21, 25 and 100 | one arc all the way round, about the centre drawn |
| An S: two half circles of radius 5 | an arc of 16 steps to the left, then one of 12 steps to the right, about the two centres drawn |
| An S: two half circles of radius 12 | an arc of 37 steps to the left, then one of 31 to the right, about the two centres drawn |
| A 3: a half circle of radius 4 over one of radius 5 | two arcs to the right, 12 and 14 steps: the two circles drawn, centre and radius |
| A hook: 12 steps down, then a half circle of radius 4 | a line of 15 steps, then an arc of 9 about the centre drawn, radius 4 |
| A square, 8 steps a side | 4 laps of one line of 8 steps, each lap 2 ring places on: §9.1 |
| A square with round corners: sides of 8 steps, corners of radius 4 | 4 laps of one arc of 14 steps, radius 5.4 to 6.0, each lap 2 ring places on |
| The same with sides of 20 steps and corners of radius 8 | 4 laps of a line of 24 steps and an arc of 7, each lap 2 ring places on |
| An oval 18 by 12: the circle of the frame `(9, 0)` and `(0, 6)` | 2 laps of one arc of 22 steps, radius 10.1 to 10.4, each lap 4 ring places on |
| A slanted oval: the circle of the frame `(6, 0)` and `(3, 6)` | 2 laps of two arcs, 11 and 7 steps, each lap 4 ring places on |
| A line at `0 + 2/5`, 20 steps | one line at `0 + 2/5` |
| A corner: a line at `0 + 1/3`, then the same a quarter turn on | two lines, at `0 + 1/3` and `2 + 1/3` |

- **Every arc read draws its own steps again**, from the simplest circle held for it. (Checked, on these.)
- **A closed chain has no first pixel.** When one stroke goes all the way round, that is the reading. When
  the chain is 4 or 2 equal parts, each the one before turned round the ring, one part is read and the rest
  are laps of it. The reading starts on the first pixel that leaves the fewest strokes. This is the loop of
  §9.1, found from the pixels: the square comes out as `line`, turn 2, four laps.
- **Small shapes read simpler than they were drawn.** The round-cornered square 16 pixels across was drawn
  as four lines and four quarter circles. Half a side, a corner and half the next side are also, pixel for
  pixel, one arc of radius 5.85. So it reads as four arcs where it was drawn as eight strokes. The oval of 18
  by 12 is two arcs of radius 10.3 in the same way. Both descriptions draw the same pixels, and the reading is
  the shorter one.
- **The first stroke takes the joint.** In the S of radius 5 the first arc takes 16 steps where 14 were
  drawn. The two flat steps after the joint fit both circles: they are a zone, as at a corner (§8.3). The
  second arc is read from the 12 steps left. The circle held for it has the centre drawn, and radius 5.29
  where 5 was drawn. The hook's line takes 3 steps of its curve the same way.

**Open: which split to hold.** Each stroke taking all it can gives the fewest strokes from where it starts.
It is not the only split, and it puts the joints late. Who covers a zone is open question 4, now for arcs
too.

## 10.7 What today's machine builds for circles (Seen)

One machine, set up as in §2, with only the circle's own pixels on the board. Circles of radius 3, 4, 5, 6, 8
and 10 in one colour, each shown 8 times at shifted places, then each once more, then radius 7 and 9 for the
first time.

| Shown | Functions after | Activations left on the apex, show by show |
|---|---|---|
| radius 3, 8 times | 6 | 8 8 4 4 1 1 1 1 |
| radius 4, 8 times | 12 | 10 10 5 5 1 1 1 1 |
| radius 5, 8 times | 21 | 10 10 5 7 6 3 3 3 |
| radius 6, 8 times | 26 | 7 7 4 4 3 2 2 2 |
| radius 8, 8 times | 35 | 14 14 8 10 5 4 3 3 |
| radius 10, 8 times | 43 | 16 16 9 9 6 5 3 3 |
| radius 3, 4, 5, 6, 8, 10, once more each | 47 | 1, 11, 3, 4, 2, 2 |
| radius 7, never shown | 49 | 13 |
| radius 9, never shown | 50 | 14 |

- **Every radius is learned afresh:** 43 functions for six circles, 5 to 13 new ones for each.
- **A radius never shown is in pieces:** 13 and 14 of them. Its straight runs are covered. The circle is not.
- **Learning the larger circles undid a smaller one.** Radius 4 was one activation after its eight shows, and
  11 again when it came back.

`stroke(X, pair, bend)` would be one function for all of these, and for radius 7 and 9.

---

# 11. Frames and shares

A shape is several strokes. What is the same in every copy of a shape, whatever its size, rotation or slant,
is how each stroke stands to the others. So a function holds each of its numbers as a **share of a frame**,
and the call binds the frame. This is where the scaling relation of §9.2 leads.

## 11.1 A frame and a share

A **frame** is one pair, or two. A **share** is a pair or a point as seen from the frame. It is made of dot
and cross products, so it is whole numbers over one whole number.

```
a frame of one pair e          v seen from e, by the rule of §8.2     ( e · v ,  e × v )
                               over e with itself                     e · e
                               so far along e, and so far to its left

a frame of two pairs e1, e2    p = s·e1 + t·e2        s = (p × e2) / (e1 × e2)        t = (e1 × p) / (e1 × e2)
```

The first is the relation of §9.2: its direction is a turn and its size is a ratio of lengths. A place is
held the same way as a direction, as the pair from one part of the shape to another.

## 11.2 One pair: turned and scaled (Checked)

Turn a whole shape by a pair `z`, by the rule of §8.2. Every pair in it is multiplied by `z`. One of its pairs
seen from another is then the same two numbers as before, both multiplied by the length of `z` squared, over
a bottom multiplied by the same. The share has not changed. This is an identity of the arithmetic. `check`
tries 200,000 random cases, none wrong.

```
first side (6, 2), second side (−1, 3)           second seen from first    (0, 20) / 40     =  (0, 1) / 2
both turned by (2, 1):
first side (10, 10), second side (−5, 5)         second seen from first    (0, 100) / 200   =  (0, 1) / 2
```

So a function that holds its sides as shares of its first side fits every turned and scaled copy, and the
call binds one pair: the first side.

Turning by a pair also scales by its length, so the exact copies are turned and scaled together. A copy that
is turned and not scaled lands between pixels. The ranges of §6.7 and §8.3 take that up: the share held has
to lie inside the range read. That is the test that never failed on the 245,228 corners of §8.6.

## 11.3 Two pairs: slanted and stretched (Checked)

A slant or a stretch is a whole-number change `M` of every point. It multiplies every cross product by the
same number, `det M`. A share of two pairs is a cross product over a cross product, so it does not change.
Again an identity, with 200,000 random cases tried and none wrong.

A slant does change turns and ratios of lengths. A slanted square is not a square, and its corners no longer
read as turn 2. What a number is held as decides which copies the function fits:

| A number held as | Stays the same when the shape is |
|---|---|
| a lap count or an offset, as today | moved |
| a turn and a ratio, seen from one pair | moved, turned, scaled |
| a share of two pairs | moved, turned, scaled, slanted, stretched |

For the second row the call binds one pair, two numbers. For the third it binds two pairs, four numbers.

## 11.4 The circle of a frame (Checked)

In a frame of two pairs, the circle is every point whose two shares, squared, add up to 1. In whole numbers:

```
(p × e2)² + (e1 × p)²  =  (e1 × e2)²
```

It is a plain circle when the second pair is the first turned a quarter, and an oval otherwise. The rule of
§10.1 draws it. A step is measured in the frame instead of by `g·(s · s)`, and turned a quarter in the frame:

```
a = e1y² + e2y²        h = −(e1x·e1y + e2x·e2y)        c = e1x² + e2x²

for each candidate s        H(s) = H − 2·(w × s) + (a·sx² + 2h·sx·sy + c·sy²)
then                        w = w + (−h·sx − c·sy,  a·sx + h·sy)
```

It starts on the end of the first pair with remainder 0.

First pairs up to 10 each way, with second pairs of even numbers up to 10 each way to their left: 8,896
frames, 120 of them plain circles. The 16,880 frames whose sharpest bend is tighter than a circle of radius 2
were left out.

- **Every one comes back** to its first pixel with the same pair and remainder.
- **Its two halves are alike**, each the other four ring places on.
- **It passes through the frame's own four points:** the ends of both pairs, and of both pairs reversed.
- **No pixel is more than about 0.6 of a pixel from the true curve.**

## 11.5 One face in four frames

```
face(X, e1, e2):
    outline     the circle of the frame (e1, e2)
    eyes        at shares (−1/3, 1/3) and (1/3, 1/3)
    mouth       the line from share (−1/3, −1/3) to share (1/3, −1/3)
```

The same function in four frames. Each is drawn by the rules above. Nothing here has been read back.

```
                  .......###.......
                  .....##...##.....
.....#####.....   ....#.......#....   .........#####...
....#.....#....   ...#.........#...   .......##.....#..
...#.......#...   ..#......o....#..   .....##.......#..
..#.........#..   ..#...........#..   ....#..........#.
.#...o...o...#.   .#...o.........#.   ...#...o...o...#.
.#...........#.   .#.............#.   ...#..........#..
.#...........#.   .#.........=...#.   ..#...........#..   ...###...
.#...........#.   ..#......==...#..   ..#..........#...   ..#...#..
.#...=====...#.   ..#....==.....#..   .#...=====...#...   .#.o.o.#.
..#.........#..   ...#.........#...   .#..........#....   .#.....#.
...#.......#...   ....#.......#....   ..#.......##.....   .#.===.#.
....#.....#....   .....##...##.....   ..#.....##.......   ..#...#..
.....#####.....   .......###.......   ...#####.........   ...###...
upright           turned, larger      slanted             half size
```

| Frame | Outline | Eyes | Mouth |
|---|---|---|---|
| upright: `(6, 0)` and `(0, 6)` | 32 pixels, a circle | (−2, 2) and (2, 2) | 5 pixels, (−2, −2) to (2, −2) |
| turned, a little larger: `(6, 3)` and `(−3, 6)` | 36 pixels, a circle | (−3, 1) and (1, 3) | 5 pixels, (−1, −3) to (3, −1) |
| slanted: `(6, 0)` and `(3, 6)` | 36 pixels, an oval | (−1, 2) and (3, 2) | 5 pixels, (−3, −2) to (1, −2) |
| half size: `(3, 0)` and `(0, 3)` | 16 pixels, a circle | (−1, 1) and (1, 1) | 3 pixels, (−1, −1) to (1, −1) |

`check` draws the face in ten frames, and the fifth picture of the visual shows each of them.

The call binds the frame: four numbers at most. Every other number of the face follows from it. That is the
saving: the places, lengths and directions of all the parts for the price of one frame.

## 11.6 Reading in a frame (Proposed)

- **The first part read binds the frame**, inside a range. One pair comes from the first stroke. The second
  pair comes from the first stroke that is not parallel to it. Where the function holds no slant, the second
  pair is the first turned a quarter and nothing more is bound.
- **Each further part is predicted** from the frame and the share the function holds, and tested the way a
  corner is in §8.4: the predicted pair has to lie inside the range read.
- **Each part read narrows the frame**, as each pixel narrows the phase of a line in §6.7.
- **Generalizing two functions is finding one frame.** Two functions of the same shape whose numbers differ
  are one function with the frame open, when one frame carries every number of the first onto the second.

## 11.7 What today's machine builds for a face (Seen)

One machine, with only the inked pixels on the board. An outline of radius 7, two eyes of 2 pixels and a
mouth of 5 pixels, with nothing touching.

| Shown | Functions after | Activations left on the apex |
|---|---|---|
| the outline alone, 8 times | 11 | 16 16 8 8 1 1 1 1 |
| the whole face, 10 times | 11 | 4 every time |
| the outline alone, again | 11 | 1 |
| the eyes and the mouth alone | 11 | 3 |
| the face with the eyes one pixel higher | 11 | 4 |
| the face with the mouth turned upright | 11 | 4 |

Ten shows of the face make no function. It stays four activations, and it is four just the same with the eyes
moved or the mouth turned. A board edge joins neighbouring pixels only (D5, D6), so parts that do not touch
have no relation between them, and there is nothing for a function to be made of.

## 11.8 What a frame still needs (Open)

- **Parts that do not touch.** Either a relation may hold a place as a share of the frame, which is a new
  kind of relation, or the ground between the parts is on the board and carries the distance as a chain of
  its own pixels. Neither is worked out. A digit is mostly one piece, so digits do not wait on this.
- **How far a frame may go.** With any slant allowed, a 7, an L and a V are one shape. With any turn allowed,
  a 6 is a 9. A frame's number has to be able to hold a range it has been seen in, and not only "anything".
  For a neuron that is the class of D41. For a number it is not defined.

---

# 12. Variables and price

## 12.1 Three kinds of value

| Variable | Its value | A relation between two of them |
|---|---|---|
| `X` | a neuron: D38's parameter or class | the same neuron again, by a cycle (D38) |
| `laps` | a whole number | a ratio `p/q` |
| `phase`, `turn` | a pair of whole numbers | a turn |
| `bend` | a whole number | the same bend again, or the opposite one (§10.4) |
| a frame | one pair, or two | a share: one pair seen from another (§11.1) |

A number stops being free in three ways, and each is a relation: it equals a constant, it equals another
number, or it stands in a fixed ratio or turn to another number.

## 12.2 Price (Decided)

**A number left open costs one binding**, like any argument. D12 and D54 already charge `1` for each bound
variable argument, so nothing new is needed.

What follows has been derived from that price and not run. A solid black row of 5 pixels saves 4 edges. What
the call pays depends on what the function leaves open:

| Function | Open in the call | Net saving |
|---|---|---|
| a black row of exactly 5 | nothing | 4 |
| `line(black, laps, 0)` | `laps` | 3 |
| `line(X, laps, phase)` | `X`, `laps`, `phase` | 1 |

- **All three can be in the dictionary together.** Election takes the highest net saving, which is the most
  specific function that fits. The general one catches everything else, so a length, colour or rotation never
  seen is recognized at once, for a few bindings.
- **A relation between numbers earns its place by saving a binding.** `square` is `rectangle` and one relation
  more, and its worth is read like any relation's (D57).
- **Bindings flow up.** A covered call's open numbers become its parent's arguments unless one of the parent's
  relations fixes them. So the apex pays for exactly what the dictionary cannot predict: a square of any size
  and rotation is three bindings.
- **Generalizing becomes two operations.** *Open:* two functions of the same shape that differ in a constant
  get a general sibling with that place open. This is R52, widened to laps and offsets. *Close:* within one
  function's own calls, a number that keeps the same value, or the same ratio to another, becomes a relation.
- **Short lines stop being calls.** The fully general line pays 3, so it needs 5 pixels to fit by D54.
- **Today's exact functions stay possible** as the case where everything is a constant. Each survives only
  where it recurs enough to beat the general one.
- **A bend is one more number.** A stroke binds its bend where the function leaves it open. A circle of any
  size, anywhere, is `X`, a pair and a bend.
- **A frame is bound once.** One pair, or two. Every number the function holds as a share of it then costs
  nothing more. A square of any size and rotation was three bindings above. In a frame it is `X` and one pair.

## 12.3 Not settled

- **The start remainder** (§6.6). Today a cycle call may begin on any bead and D13 prices a pose at nothing.
  The start remainder is the same thing for `line`, so it should be free. It is not decided.
- **A phase as one binding.** A phase is one pair. Whether it is one binding or one for each number is not
  decided. The same holds for each pair of a frame.

## 12.4 A line whose pixels all differ (Proposed)

People see a line even when every pixel of it is different, though less easily, and only against an even
ground. Here that is `line` with `X` bound again at each lap and not once: the member of a class named at
each node (D41) where the solid line has one parameter bound for the whole call (D44).

By the price above it never pays for itself. Bare, `n` different pixels in a row cost `n − 1` edges. As a call
they cost `n` names, `laps` and `phase`: 3 more, at every length. So such a call is elected only for what its
pixels share: a stripe that repeats (§9.3), or one ground they all stand out from. This has been derived from
the price and not run. It comes after the general function.

---

# 13. What would change in the specification (Proposed)

| Item | Today | Change |
|---|---|---|
| D34, a function's relation | one fixed offset in `{-1, 0, +1}^d` | a loop's relation may be `step`: direction `k` or `k + 1` of the ring, chosen by the call's phase and remainder. Board edges do not change |
| D34, a stroke | none | a `step` relation may carry a bend: after each step the call's pair turns by that step, times the bend (§10.1). Bend 0 is the line |
| A relation between two calls | a lap on each side and an offset: `#14@l3 → #15@l0 [+1,+0]` | one pair seen from another: the turn, the ratio and the place of one call in the frame of the other (§11) |
| A call's arguments | neurons | also a frame, one pair or two, bound by the first parts read and narrowed by the rest (§11.6) |
| The test of a learned number | the relation's offset matches or it does not | the number lies inside the range read: two cross products (§8.4) |
| A call's tip | `phase_id`, `lap`, `step` | for a `step` relation the call also holds the reader of §6.1, and for a stroke with a bend the cases of §10.5 |
| D38, D41, D44, variables | an open node: a neuron | a variable may also be a number: a lap count, a phase or a turn |
| D12, D54, price | `1` for each bound variable argument | unchanged: an open number is an argument |
| D13, pose | a pose, a neuron with its `phase_id` and lap, is a name and costs nothing | the length of a call, left open, is a binding (§12.2); the start remainder stays part of the pose (§12.3) |
| R52, generalizing | pairs relations "with the same dimension and offset" | also pairs loops that differ only in their offset, and threads that differ only in the turn between their two callees; the variable made is the phase or the turn |
| R52, laps | lap constants are compared as they are | a lap that is always its callee's last becomes "its last lap" |
| R53, finding | a listener keyed on the neuron at the other end and the offset | `line` has no fixed neuron: its entry is "both ends hold the same neuron" |
| Create, `recognition/create.rs:116` | a function is born a cycle only when both ends are identical, lap included | with "its last lap" as an end, a run followed by the same run is a cycle at birth |
| `EdgeStackFrame.proportion` | `Option<f32>`, `step / (stretch − 1)` | the same share kept as two whole numbers |

**How the machine would arrive at `line`.**

1. Create makes the first loop as today: `#14`, flat, one colour.
2. A second loop that differs only in its offset appears, such as the upright `#17`. R52, widened, pairs the
   two and makes the general function with the offset open. That open offset is the phase.
3. From then on the loop's relation is `step`. The reader of §6 takes whole directions and everything between
   them, so a staircase is one call of `line` at `0 + 1/3`, and the threads `#20` to `#31` have nothing left
   to form on.
4. A second colour opens `X`, as D44 does today.
5. A thread of two line calls that recurs at another rotation, or with another first length, opens the turn's
   two lines and "its last lap" the same way, and is `corner`.

Steps 3 and 5 are what is expected. Neither has been run.

**What this means for the code.**

- **Functions hold pairs.** Today a thread reads `#14@l3 → #15@l0 [+1,+0]`: a lap number on each side and an
  offset. Each of those is a share of a frame instead.
- **One stroke function at the bottom.** A pair, a remainder and a bend. Lines, arcs and circles are its
  calls.
- **Two readers in a call's tip.** A line's is four pixels and one test (§6). An arc's is up to 17 cases,
  each with the room left for the centre, and tests of the same kind (§10.5).
- **One test everywhere.** A learned number is tested against the range read, by cross products. A line's
  phase, a corner's turn and a part's place in a frame all use it.
- **Every call binds a frame and pays for it:** two numbers, or four.
- **Generalizing two functions is finding one frame** that carries the numbers of one onto the other (§11.6).

---

# 14. Every check, in one place

`node docs/algorithm-phases.js check` prints all of this. Each count is a number of failures unless it says
otherwise.

**Reading one line.** Every pattern of 1 to 13 steps over two neighbouring directions, in each of the 8
octants: 131,056 patterns, 16,382 in each octant.

| Check | Result |
|---|---|
| Straight patterns by length, 1 to 13 steps | 2, 4, 8, 14, 24, 36, 54, 76, 104, 136, 178, 224, 282 |
| That count against the known formula `1 + Σ (n − i + 1)·φ(i)` | 0 differences |
| The reader takes a pattern that is not straight, or stops on one that is | 0 |
| The phase held is not the simplest one that fits | 0 |
| The bottom number of the phase held is larger than the steps so far | 0 |
| The four pixels the reader keeps differ from their definition | 0 |
| The range read off those four pixels differs from brute force | 0 |
| The phase held, drawn again from the start the reader holds, gives other pixels | 0 |
| Reading from the other end gives another phase or range | 0 |
| "Equal stretches differ by at most one turned step" disagrees with brute force | 0 |

**Drawing and turning.**

| Steps | Notches all round | Moved pixels are not "every d-th, one place" | Read back as another notch |
|---|---|---|---|
| 3 | 32 | 0 | 0 |
| 5 | 80 | 0 | 0 |
| 8 | 176 | 0 | 0 |
| 13 | 464 | 0 | 0 |

| Steps | Lines, every notch and start remainder | Not straight | Drawn phase outside the range held | Read back as the notch drawn |
|---|---|---|---|---|
| 3 | 72 | 0 | 0 | 56 (77.8%) |
| 5 | 296 | 0 | 0 | 184 (62.2%) |
| 8 | 984 | 0 | 0 | 600 (61.0%) |
| 13 | 4,248 | 0 | 0 | 2,248 (52.9%) |

Joining rule (§5.4): 115 pairs of neighbouring notches, 0 wrong.

**Corners.** *Zone left out*: each line is read from the steps only it can claim (§8.3). *First line greedy*:
the first line takes the zone (§8.6). *Corner known*: the lines are cut at the pixel the corner was drawn at,
which a reader cannot know. *Fits*: the drawn turn lies inside the range read. *Exact*: the turn held is the
turn drawn.

```
LINES OF 5 STEPS EACH
turn drawn   corners  one line  3 lines |  zone left out: fits   exact | first line greedy: fits   exact | corner known: exact | zone pixels avg / max
2                856         0        0 |              856/856  100.0% |                  100.0%  100.0% |              100.0% |       1.00 / 1
1                848         0        0 |              848/848  100.0% |                  100.0%  100.0% |              100.0% |       1.92 / 3
3                848         0        0 |              848/848  100.0% |                  100.0%  100.0% |              100.0% |       1.00 / 1
6                856         0        0 |              856/856  100.0% |                  100.0%  100.0% |              100.0% |       1.00 / 1
7                848         0        0 |              848/848  100.0% |                  100.0%  100.0% |              100.0% |       1.75 / 3
5                848         0        0 |              848/848  100.0% |                  100.0%  100.0% |              100.0% |       1.00 / 1
0 + 1/2          828         4        0 |              824/824   40.8% |                   99.5%   72.8% |               94.7% |       3.46 / 8
1 + 1/2          828         0        0 |              828/828   87.0% |                  100.0%   88.9% |               88.9% |       1.39 / 2
7 + 1/2          828         0        0 |              828/828   45.9% |                   99.5%   79.7% |               88.9% |       3.05 / 7
0 + 1/3          844        72        0 |              772/772    4.1% |                   99.5%   18.7% |               31.6% |       4.28 / 9
0 + 2/3          824         0        0 |              824/824    0.5% |                  100.0%    1.9% |                1.5% |       2.79 / 6
1 + 2/3          844         0        0 |              844/844   15.2% |                  100.0%   15.2% |               15.2% |       1.21 / 2
0 + 1/4          816       132        0 |              684/684    0.6% |                  100.0%    2.3% |                5.8% |       5.09 / 9
0 + 2/5          848        44        0 |              804/804    0.0% |                  100.0%    0.0% |                0.0% |       3.93 / 9
0 + 1/5          824       188        0 |              636/636    0.0% |                   99.4%    0.0% |                0.0% |       5.27 / 9

LINES OF 8 STEPS EACH
turn drawn   corners  one line  3 lines |  zone left out: fits   exact | first line greedy: fits   exact | corner known: exact | zone pixels avg / max
2               2920         0        0 |            2920/2920  100.0% |                  100.0%  100.0% |              100.0% |       1.00 / 1
1               2912         0        0 |            2912/2912  100.0% |                   98.5%   98.5% |              100.0% |       1.81 / 3
3               2912         0        0 |            2912/2912  100.0% |                  100.0%  100.0% |              100.0% |       1.00 / 1
6               2920         0        0 |            2920/2920  100.0% |                  100.0%  100.0% |              100.0% |       1.00 / 1
7               2912         0        0 |            2912/2912  100.0% |                   98.9%   98.9% |              100.0% |       1.64 / 3
5               2912         0        0 |            2912/2912  100.0% |                  100.0%  100.0% |              100.0% |       1.00 / 1
0 + 1/2         2892         0        0 |            2892/2892   98.3% |                   99.3%   99.2% |              100.0% |       2.96 / 7
1 + 1/2         2892         0        0 |            2892/2892  100.0% |                  100.0%  100.0% |              100.0% |       1.30 / 2
7 + 1/2         2892         0        0 |            2892/2892   98.8% |                   99.3%   99.3% |              100.0% |       2.73 / 6
0 + 1/3         2880         0        0 |            2880/2880   51.8% |                   99.6%   75.3% |               84.2% |      4.11 / 12
0 + 2/3         2828         0        0 |            2828/2828   51.8% |                   99.0%   59.1% |               63.4% |       2.47 / 4
1 + 2/3         2880         0        0 |            2880/2880   75.8% |                  100.0%   76.4% |               76.4% |       1.17 / 2
0 + 1/4         2852       104        0 |            2748/2748   12.7% |                   99.9%   36.2% |               41.3% |      4.87 / 15
0 + 2/5         2856         0        0 |            2856/2856    2.0% |                   99.9%    3.6% |                4.8% |      3.60 / 11
0 + 1/5         2888       176        0 |            2712/2712    2.7% |                   99.6%   12.1% |               12.8% |      5.48 / 15

LINES OF 13 STEPS EACH
turn drawn   corners  one line  3 lines |  zone left out: fits   exact | first line greedy: fits   exact | corner known: exact | zone pixels avg / max
2              12712         0        0 |          12712/12712  100.0% |                  100.0%  100.0% |              100.0% |       1.00 / 1
1              12704         0        0 |          12704/12704  100.0% |                   98.5%   98.5% |              100.0% |       1.66 / 3
3              12704         0        0 |          12704/12704  100.0% |                  100.0%  100.0% |              100.0% |       1.00 / 1
6              12712         0        0 |          12712/12712  100.0% |                  100.0%  100.0% |              100.0% |       1.00 / 1
7              12704         0        0 |          12704/12704  100.0% |                   99.0%   99.0% |              100.0% |       1.55 / 3
5              12704         0        0 |          12704/12704  100.0% |                  100.0%  100.0% |              100.0% |       1.00 / 1
0 + 1/2        12684         0        0 |          12684/12684  100.0% |                   98.6%   98.6% |              100.0% |       2.64 / 6
1 + 1/2        12684         0        0 |          12684/12684  100.0% |                   99.2%   99.2% |              100.0% |       1.23 / 2
7 + 1/2        12684         0        0 |          12684/12684  100.0% |                   98.7%   98.7% |              100.0% |       2.50 / 5
0 + 1/3        12672         0        0 |          12672/12672   96.4% |                   98.8%   97.4% |               99.7% |       3.52 / 9
0 + 2/3        12620         0        0 |          12620/12620   96.5% |                   98.4%   95.6% |               97.8% |       2.17 / 4
1 + 2/3        12672         0        0 |          12672/12672   98.8% |                   99.5%   98.3% |               98.8% |       1.12 / 2
0 + 1/4        12608         0        0 |          12608/12608   74.4% |                   99.1%   88.3% |               89.9% |      4.48 / 16
0 + 2/5        12564         0        0 |          12564/12564   59.7% |                   99.6%   67.5% |               70.2% |       3.17 / 7
0 + 1/5        12600        16        0 |          12584/12584   39.3% |                   99.4%   61.9% |               65.4% |      5.21 / 21

corners drawn: 245964; read as two lines: 245228; as one line: 736; as three: 0
with the zone left out, the drawn turn lies inside the range read: 245228 of 245228
stretches read as a line on the way (up to 26 steps): 16872; differing from brute force: 0
```

**Squares.**

| Steps a side | Squares | Loop does not close | Corners | Corners not read as turn 2 |
|---|---|---|---|---|
| 5 | 296 | 0 | 1,184 | 0 |
| 8 | 984 | 0 | 3,936 | 0 |
| 13 | 4,248 | 0 | 16,992 | 0 |

**Strokes.**

| Check | Cases | Result |
|---|---|---|
| Bend 0, every notch of a 13-step line and every start remainder: not a line of §4, or read back as another phase | 8,496 | 0 |
| Bend 0 from remainder 0, every pair up to 20 each way: does not end on its own pair with remainder 0 | 1,680 | 0 |
| Bend 1, radius 1 to 120 about a pixel: differs from the midpoint circle, or has a pixel more than half a pixel from the true circle | 120 | 0 |
| Every radius squared from 1 to 3,600 about a pixel: does not come back to its start, or its quarters are not alike | 3,600 | 0 |
| Different circles among those 3,600 | | 1,211 |
| Centre on a pixel corner, four times the radius squared from 2 to 14,400: does not come back, or its quarters are not alike | 14,399 | 0 |

| Bend | Circles, from every start pair up to 30 each way | Does not come back with the same pair and remainder | Furthest pixel from the true circle |
|---|---|---|---|
| 1 | 3,712 | 0 | 0.496 |
| 2 | 3,676 | 0 | 0.493 |
| 3 | 3,612 | 0 | 0.515 |
| 5 | 3,416 | 0 | 0.557 |
| −1 | 3,712 | 0 | 0.496 |
| −2 | 3,676 | 0 | 0.493 |
| −3 | 3,612 | 0 | 0.515 |
| −5 | 3,416 | 0 | 0.557 |

That is 28,832 circles, and 46,831 with the two rows above.

| A stroke to the right against the mirror image of the stroke to the left, bends 1, 2, 3 and 5 | Pairs | Not mirror images |
|---|---|---|
| Whole circles from remainder 0, every start pair up to 30 each way | 14,416 | 0 |
| 24 laps from every remainder within a pixel of the circle, start pairs up to 12 each way | 43,988 | 0 |

**Circles read by the line reader.** Radius 2 to 200 about a pixel. The table of §10.3 is printed in full.

| Check | Cases | Result |
|---|---|---|
| A line's range holds the circle's own direction at none of its pixels | 8,265 lines | 0 |
| The range of the next line lies wholly before the range of the last | 8,066 joints | 0 |
| The simplest phase of the next line is an earlier one | 8,066 joints | 117 |
| The longest line, over the square root of the radius | radius 2 to 200 | 2.72 at most, at radius 122 |
| Radius squared 2 to 56: lines read | 55 circles | 4 to 12, and more than 8 for one |

| Steps | Notches, one period each, laid end to end | Pixels round | Closes | Nearest corner over furthest |
|---|---|---|---|---|
| 3 | 32 | 72 | exactly | 0.944 |
| 5 | 80 | 296 | exactly | 0.939 |
| 8 | 176 | 984 | exactly | 0.941 |
| 13 | 464 | 4,248 | exactly | 0.942 |

Two more tables are printed: what a stretch of a circle says of its radius among circles about a pixel alone,
by brute force, and what the lines alone say (§10.5).

**Arcs read back** (§10.5). The tables of §10.5 are printed in full: the reader against brute force at every
centre on whole, half and third pixels, every chain of five steps, the second brute force at radius 10, 20 and
33, whole circles, quarter rounds at finer bends, and arcs with wrong steps. The whole table of stretches:

| Radius drawn | Steps read | Part of the round | The circle drawn is kept | A line also fits | Radius left, middle case | Widest case | The simplest circle has the centre drawn | It draws the steps again |
|---|---|---|---|---|---|---|---|---|
| 5 | 4 | 0.14 | 28 of 28 | 20 of 28 | 2.1 and up | 1.8 and up | 0 of 8 | 8 of 8 |
| 5 | 7 | 0.25 | 28 of 28 | 0 | 3.6 to 8.9 | 3.3 to 11.3 | 16 of 28 | 28 of 28 |
| 5 | 10 | 0.36 | 28 of 28 | 0 | 4.3 to 6.1 | 4.1 to 7.2 | 28 of 28 | 28 of 28 |
| 5 | 14 | 0.50 | 28 of 28 | 0 | 4.7 to 5.8 | 4.6 to 5.8 | 28 of 28 | 28 of 28 |
| 5 | 28 | 1.00 | 28 of 28 | 0 | 4.9 to 5.3 | 4.9 to 5.3 | 28 of 28 | 28 of 28 |
| 10 | 8 | 0.14 | 56 of 56 | 8 of 56 | 6.3 to 26.4 | 4.9 and up | 0 of 48 | 48 of 48 |
| 10 | 13 | 0.23 | 56 of 56 | 0 | 8.5 to 13.4 | 7.6 to 13.8 | 24 of 56 | 56 of 56 |
| 10 | 21 | 0.38 | 56 of 56 | 0 | 9.5 to 10.7 | 9.4 to 11.0 | 56 of 56 | 56 of 56 |
| 10 | 28 | 0.50 | 56 of 56 | 0 | 9.8 to 10.5 | 9.8 to 10.6 | 56 of 56 | 56 of 56 |
| 10 | 56 | 1.00 | 56 of 56 | 0 | 10.0 to 10.3 | 10.0 to 10.3 | 56 of 56 | 56 of 56 |
| 20 | 13 | 0.12 | 112 of 112 | 0 | 14.4 to 34.8 | 12.4 and up | 8 of 112 | 112 of 112 |
| 20 | 21 | 0.19 | 112 of 112 | 0 | 17.8 to 22.9 | 17.2 to 26.7 | 64 of 112 | 112 of 112 |
| 20 | 34 | 0.30 | 112 of 112 | 0 | 19.3 to 20.7 | 19.2 to 22.2 | 112 of 112 | 112 of 112 |
| 20 | 56 | 0.50 | 112 of 112 | 0 | 19.8 to 20.2 | 19.8 to 20.2 | 112 of 112 | 112 of 112 |
| 20 | 112 | 1.00 | 112 of 112 | 0 | 19.9 to 20.1 | 19.9 to 20.1 | 112 of 112 | 112 of 112 |
| 40 | 21 | 0.09 | 228 of 228 | 0 | 34.3 to 48.0 | 25.4 to 70.0 | 8 of 228 | 228 of 228 |
| 40 | 34 | 0.15 | 228 of 228 | 0 | 37.9 to 41.4 | 36.0 to 46.9 | 112 of 228 | 228 of 228 |
| 40 | 55 | 0.24 | 228 of 228 | 0 | 39.6 to 40.4 | 39.1 to 40.6 | 228 of 228 | 228 of 228 |
| 40 | 114 | 0.50 | 228 of 228 | 0 | 39.9 to 40.1 | 39.9 to 40.1 | 228 of 228 | 228 of 228 |
| 40 | 228 | 1.00 | 228 of 228 | 0 | 40.0 to 40.0 | 40.0 to 40.0 | 228 of 228 | 228 of 228 |

The radius left is a bound worked out from the corners of the room. Against every circle found on the grids
of bends 1 to 6, in a separate run of 163 stretches, no circle lay outside it, and it was wider than they
were by 0.29 at most below and 0.44 above.

**Curves read as strokes** (§10.6). The fifteen shapes are printed stroke by stroke, with the circle held for
each arc.

**Frames.**

| Check | Cases | Result |
|---|---|---|
| Turned by a pair `z`: one pair seen from another is not the same two numbers, both times the length of `z` squared | 200,000 random | 0 |
| Under a whole-number slant `M`: the three numbers of a share are not all multiplied by `det M` | 200,000 random | 0 |
| The circle of a frame does not come back to its start | 8,896 frames | 0 |
| Its halves are not alike | 8,896 frames | 0 |
| It misses one of the frame's own four points | 8,896 frames | 0 |
| Furthest pixel from the true curve | 8,896 frames | about 0.60 |
| The face: the outline does not close, or the mouth does not end on its far share | 10 frames | 0 |

**What the checks do not cover.** Every line in them is one pixel wide and of one colour, and its pixels are
given to the reader in order along the stroke. No turn sharper than three eighths was drawn. The arc reader
was held against brute force for centres on whole, half and third pixels, 2.5 to 7 pixels off, and for centres
on a pixel up to radius 33. Whole circles were read up to radius 60. Ovals are read as arcs, not as one
stroke, and the face was drawn and not read back: there is no reader of frames (§11.6). Nothing was run inside
the machine.

---

# 15. Open questions

1. **The order of the pixels.** The reader takes a stroke's pixels in order. On the board a call grows lap by
   lap along active edges, which gives that order for a stroke one pixel wide. Where two neighbours both hold
   `X`, the call has a choice, and the rule for it is not worked out.
2. **Real strokes.** A digit's strokes are thick, shaded and curved. Curves are §10. A thick stroke may be a
   line of short lines across it (§9.3) and shading a class of grey levels as `X`. Neither has been tried. A
   filled area also reads two ways, as rows of columns or columns of rows, and election has to choose the
   same one every time.
3. **Sharp corners.** With a turn past three eighths the two lines run side by side near the tip, and their
   pixels touch. The arithmetic is the same. What the board's edges do there is not examined.
4. **Who covers the zone pixels.** Either call can. The turn does not depend on it, but the fit needs a rule,
   and a call may have to give a pixel back.
5. **Price of the start remainder and of a phase** (§12.3).
6. **When the phase opens.** Proposed: at the second direction seen (§13). Whether the phases between
   directions should come with it at once, as proposed, or be opened by a staircase, is not settled.
7. **Several whole turns in range.** Short lines can fit more than one whole turn. The rule used takes the one
   nearest the turn between the two phases held. It was never wrong on whole turns, and it is still a choice.
8. **Reading a ratio from pixels** (§9.2), with the zone's few pixels of doubt in each length.
9. **Closed shapes.** A loop of lines has no first corner. Which lap is lap 0 is a pose, like the start
   remainder.
10. **Time.** A line in time and value is a trend, and only the half of the ring that goes forward in time
    exists. Not examined.
11. **More than two axes.** Directions in space form a sphere, not a ring. Not examined.
12. **Which split of a curve to hold** (§10.6). Each stroke taking every step it can is one split of several.
    It puts the joints late, and at small sizes it reads a line, a corner arc and a line as one arc. The
    steps at a joint that both strokes fit are a zone, as in question 4.
13. **When the bend opens.** A circle read as lines is a thread of line calls whose phases advance (§10.3).
    The bend is what those advances have in common. The step from that thread to one stroke with a bend is
    not worked out. The reader that the stroke then needs is §10.5.
14. **Thick strokes, read by their outline.** Where ink meets ground is a closed curve one pixel wide, and the
    rules here read it as they stand: a thick 1 is a thin loop of two long lines and two short ends. Not
    tried. It is an alternative to the line of short lines of question 2.
15. **Parts that do not touch** (§11.8). They need a relation at a distance, or the ground on the board.
16. **How far a frame may go** (§11.8). A frame's number has to be able to hold a learned range.
17. **Where and what.** A relation between two calls says where the second is and what it is. Holding the two
    apart, a place in the frame and a callee, would let one shape take another part in the same place. To be
    taken up after generalization.
18. **A line whose pixels all differ** (§12.4). After the general function.
19. **An oval as one stroke.** A plain circle is read as one arc (§10.5). The circle of a frame of two pairs
    is drawn by the same rule (§11.4) and reads as two arcs or more. Reading it as one stroke means reading
    the frame with it, and is not worked out.
20. **The first pixel of an arc** (§10.5). The reader takes the first pixel to be the nearest of its row or
    column to the circle. About a centre off the pixels, the drawing rule leaves that by a hair at 1 to 4
    pixels in a thousand. Either the rule or the reader should give way.

---

# 16. Order of work (Proposed)

Each step ends in a test on pictures the machine has not seen.

| Step | Build | Test |
|---|---|---|
| 1 | The `step` relation and the reader of §6 in a call's tip | The lines run of §2.1: one function where there are 18. A colour, length and slope never shown is one call and makes no new function |
| 2 | R52 widened to offsets: the phase opens | Starting from nothing, flat then upright lines give `line` with the phase open |
| 3 | The corner thread with "its last lap" and the turn | The corners run of §2.2: one function where there are four threads. The corner at a rotation never shown is one call |
| 4 | A loop of lines | A square of a size and rotation never shown is one call with three bindings |
| 5 | Frames over threads of lines: each relation between two calls held as a pair seen from a pair (§11) | A shape of lines at a size, rotation and slant never shown is one call |
| 6 | The bend, with the arc reader of §10.5 in a call's tip | A circle of a radius never shown is one call |
| 7 | Strokes: thickness and shading (open questions 1 to 4 and 14) | MNIST strokes covered by few calls |
| 8 | MNIST, 14×14, `--silent-black`, on images never shown | The neuron count stops growing with further showings, and digits not seen are recognized |

Steps 1 to 4 are specified by this note. Step 5 is specified as arithmetic, and its reader is proposed
(§11.6). Step 6 has its reader (§10.5). How the bend opens is not worked out (question 13). Step 7 is not
designed.

Lines, corners and frames come before the bend because small curves are polygons: a circle that a 14×14 board
can hold reads as 4 to 8 lines, with one exception of 12 (§10.3).

---

# Appendix A. Words used here

| Word | Meaning |
|---|---|
| Ring | the 8 directions of the grid in order, direction 8 being direction 0 again |
| Phase | `k + a/b`: a direction on the ring and the share of steps that go one direction further round |
| Turned step | a step in direction `k + 1` |
| Remainder | where a call stands in its period: `a` is added at each lap, and the line takes a turned step when it reaches `b` |
| Start remainder | the remainder at lap 0: where in its period the line begins |
| Notch | one of the phases a line of a given length can show: a fraction with bottom number up to its steps |
| Pair | a phase as two whole numbers `(x, y)`: where one period of the line ends up |
| Turn | the phase of one line seen from another, as a pair |
| Range | the two pairs between which every phase, or turn, that fits the pixels lies |
| Simplest | a whole direction first, then the fraction with the smallest bottom number |
| Zone | the pixels of a corner that either line could claim |
| Octant | the eighth of the ring between direction `k` and direction `k + 1` |
| Stroke | a call that holds a pair, a remainder and a bend, and takes one step at each lap |
| Bend | the whole number by which a stroke's pair turns at each step: 0 for a line |
| Circle, oval | a stroke with a bend, run until it is back on its first pixel. An oval is the circle of a frame whose two pairs are not a quarter turn apart |
| Way | the side a stroke with a bend goes round to: left for a positive bend, right for a negative one |
| Inside point, outside point | a point half way between two pixels. A step read puts it inside the circle or outside it |
| Room | what the steps read leave for the centre of an arc: an area with straight sides, a stretch of one line, or a point |
| Case | one run of octants the pairs at an arc's pixels could have been in, with the room that goes with it |
| Seen from | one pair seen from another: their dot product and their cross product, which say how far the one lies along the other and to its left |
| Frame | one pair, or two, bound by a call. The function's numbers are shares of it |
| Share | a pair or a point as seen from a frame: whole numbers over one whole number |

# Appendix B. Sources

The arithmetic is established mathematics. Using it as the phase of a loop, and the turn as a pair between two
loops, is what this note adds.

- **The notches** are the Farey sequence, and the rule for the next one (§5.2) is its standard next-term rule.
- **Finer from coarser** (§5.4) is the Stern–Brocot tree. The patterns are Christoffel words.
- **Straightness on a grid** (§4): Freeman's chain code, and A. Rosenfeld, "Digital straight line segments",
  IEEE Transactions on Computers, 1974.
- **The reading rule** (§6): I. Debled-Rennesson and J.-P. Reveillès, "A linear algorithm for segmentation of
  digital curves", International Journal of Pattern Recognition and Artificial Intelligence, 1995.
- **The remainder** (§4) is the error term of J. Bresenham's line algorithm, 1965.
- **Turning pairs** (§8.2) is multiplication of Gaussian integers.
- **The count of straight patterns** (§14) is a known formula for digital straight segments. The check
  confirms it for 1 to 13 steps.
- **The stroke with a bend** (§10.1) is the midpoint circle: M. L. V. Pitteway, "Algorithm for drawing
  ellipses or hyperbolae with a digital plotter", The Computer Journal, 1967, and J. Bresenham, "A linear
  algorithm for incremental digital display of circular arcs", Communications of the ACM, 1977. Carrying the
  pair and turning it by each step is how it is written here, so that a line is the same rule with bend 0.
- **Reading an arc** (§10.5): the room left for the centre, cut by the lines half way between an inside and
  an outside point, is the arc centre domain of D. Coeurjolly, Y. Gérard, J.-P. Reveillès and L. Tougne, "An
  elementary algorithm for digital arc segmentation", Discrete Applied Mathematics, 2004. See also
  T. P. Nguyen and I. Debled-Rennesson, "Arc segmentation in linear time", CAIP 2011. Taking the inside and
  outside points from the stroke rule's own steps, one step at a time, with a case for each run of octants,
  is how it is written here. That part was worked out for this note and rests on the checks of §10.5.
- **Shares of two pairs** (§11.3) are affine coordinates. A slant multiplies every area by its determinant.
