# MNIST Demos — Vision & Continual Learning

Handwritten digits on the brain. The image is one channel laid out over x and y, with one event dimension: a
pixel's value, black (0) or white (1) by default. Every pixel fires in every frame. A second channel, `digit`, holds
ten digit actions. For the other demos see [stock-demos.md](stock-demos.md), [text-demos.md](text-demos.md),
[shape-demos.md](shape-demos.md) and [tap-demos.md](tap-demos.md).

Each training image is two frames: the image, then the image's digit, run as a lesson and rewarded +1, scoped to the
digit channel and that one frame. The context is reset after each image, so no image sees another. An evaluation
loads a trained brain with learning off: each test image's answer runs, unrewarded, and nothing of the brain changes.

There is no backpropagation and no gradient: the brain learns online, one image at a time, by naming the patterns
of pixels that recur and recording which digit followed them.

---

## Quick start

Download the MNIST data first (one-time, ~11 MB into `apps/mnist/data/`):

```bash
node apps/mnist/jobs/download.js
```

This fetches the four standard IDX files (60k train, 10k test) from Google's MNIST mirror. Files that already exist
are skipped, so it is safe to re-run.

### The train → evaluate workflow

Training and evaluation are **separate runs**. First train and save the brain; then load it with learning off and
evaluate it on the held-out test set. Each test image is classified on its own: no learning, no adaptation to the
test set.

```bash
# 1. Train on 500 images of each digit at 14x14 (blacks silent), and evaluate on 10,000 held-out test images
node apps/mnist/jobs/test.js --image-size 14 --silent-black --per-class 500 --max-test-images 10000
```

*(You can also split training and evaluation across runs with `--save-brain mnist14` and `--load-brain mnist14 --disable-learning --test-data`.)*

The options:

| option | |
|---|---|
| `--image-size <n>` | the image side: 28, 14, 7 or 4 (each block of the 28×28 image averaged); 7 by default |
| `--buckets <n>` | a pixel's values; 2 by default (black and white: white where the block's mean reaches 128) |
| `--per-class <n>` | train on the first n images of each digit, in the file's order; 0, by default, takes as many as the smallest digit has (5,421, so 54,210 images) |
| `--train-images <n>` | train on the first n images instead, unbalanced |
| `--no-balance` | train on the whole training set |
| `--episodes <n>` | passes over the training images; 1 by default |
| `--max-test-images <n>` | evaluate on at most n images; 0, by default, is all |
| `--test-data` | evaluate on the held-out test set; without it, on the training images |
| `--silent-black` | black pixels (bucket 0) report nothing; disconnected white pieces are joined into one piece |
| `--split` | Split-MNIST (below) |

**Expected output of the 14×14 run (`--silent-black`, 5,000 train / 10,000 test):**
```
EPISODE 1 | dictionary changed | functions 968 | right 1462/5000 | calls on the apex per image 3.4
TEST after episode 1 | 10000 unseen images, learning off | spoke 10000 | right 2961 (29.6%) | calls on the apex per image 3.5 | 9s
```

**29.6% on the held-out test set from 5,000 training images**, one pass (`968` functions, training takes about 111 seconds
and frozen evaluation on 10,000 test images takes about 9 seconds). *(Regression from 56.9% on the previous build —
largely driven by Bug #3 `is_self_cycle` in [bugs.md](bugs.md) sealing bars of different lengths into dead-end 1-bead
cycles so 948 of 968 functions stay at 1 relation.)*

---

## Results

Each row is one training pass with `--silent-black`, then a frozen evaluation on held-out test images.

| image | training images | test images | held-out test | train pass | evaluation | functions |
| --- | --- | --- | --- | --- | --- | --- |
| 14×14 | 5,000 (500 per digit) | 10,000 | **29.6%** | about 111 s | about 9 s (about 0.9 ms an image) | 968 |
| 28×28 | 1,000 (100 per digit) | 2,000 | **18.9%** | about 47 s | about 6 s (about 3.0 ms an image) | 428 |

```bash
node apps/mnist/jobs/test.js --image-size 28 --silent-black --per-class 100 --max-test-images 2000
```

The two rows differ in training size as well as in resolution, so they do not compare one to the other.

Reference results on MNIST, for scale (each trained on the full 60,000 images):

| Method | Held-out test |
| --- | --- |
| Naive Bayes (independent pixels) | ~83–84% |
| Linear / logistic regression | ~92% |
| k-NN (pure template matching) | ~97% |
| LeNet-5 (LeCun et al., 1998) | ~99.0% |
| Modern CNN | ~99.7% |

---

## Split-MNIST — class-incremental continual learning

Five tasks of two digits each, `{0,1} {2,3} {4,5} {6,7} {8,9}` (citing van de Ven & Tolias 2019 and Hsu et al.
2018), trained strictly in turn: each task once, never revisited, **no task given**, the answers always all ten
digits. Then a copy of the brain with learning off is tested on the test set.

**Forgetting is measured against regular training.** The same 10,000 images, 1,000 of each digit, are taught to a
second brain with the digits mixed, in the file's order, and that brain is tested on the same test images. The two
brains see the same training images and the same test images. Only the order differs. What regular training gets
right and split training does not is the forgetting.

```bash
# split: two digits at a time
node apps/mnist/jobs/test.js --image-size 14 --silent-black --split --per-class 1000 --max-test-images 2000

# regular: the same images, the digits mixed
node apps/mnist/jobs/test.js --image-size 14 --silent-black --per-class 1000 --max-test-images 2000
```

| training on the same 10,000 images (`--silent-black`) | right, of the same 2,000 test images | functions |
|---|---|---|
| regular, the digits mixed | 556 (27.8%) | 1,652 |
| split, two digits at a time | 414 (20.7%) | 1,588 |
| **forgetting** | 142 (**7.1 points**) | |

Learning the digits two at a time builds a dictionary of similar size to learning them mixed, and loses 142 of the
556 answers (**7.1 points** forgetting, vs. 7.5 points on the previous build — though headline accuracy is regressed
from 52.9% / 45.4% due to the open Wavefront bugs in [bugs.md](bugs.md)).

The split run prints its figure on the line `TEST after task 4`, and the regular run on `TEST after episode 1`.

The split run takes about 6½ minutes (`3s` test). The regular run takes about 7¾ minutes (`2s` test).

**Literature baselines:** naive backprop ~20%, EWC / regularization methods ~20–25%, replay-based methods 70–90% (but
they store and replay old examples), joint-training upper bound ~98%. Citations: van de Ven & Tolias 2019; Hsu et al.
2018.

### Vanilla-MLP baseline — the contrast figure

A plain 2-layer MLP run through the *identical* protocol shows the collapse standard SGD suffers with no
continual-learning machinery. It is a self-contained NumPy script (no torch, separate from the brain) reading the same
gzipped IDX files:

```bash
python apps/mnist/jobs/split_mnist_mlp.py
```

```
Joint training (all 10 classes at once, same MLP): 94.52%   <- the ceiling

Retention matrix  T0(0,1)   T1(2,3)   T2(4,5)   T3(6,7)   T4(8,9)
  after T0         99.9%     0.0%     0.0%     0.0%     0.0%
  after T1          0.0%    98.0%     0.0%     0.0%     0.0%
  after T2          0.0%     0.0%    99.2%     0.0%     0.0%
  after T3          0.0%     0.0%     0.0%    99.5%     0.0%
  after T4          0.0%     0.0%     0.0%     0.2%    97.7%

  Average accuracy after Task 4 (headline): 19.58%

The collapse: 94.5% (joint) -> 19.4% (sequential), a 75pp drop to the ~20% chance floor.
```

Each task hits ~98–99% the moment it is trained, then drops to **0%** as the next task overwrites those weights.

By the measure above, the MLP forgets 75 points: 94.5% trained on all ten digits at once, 19.6% trained in turn. The
brain forgets 7.1 points: 27.8% with the digits mixed, 20.7% in turn.

---

## The MNIST benchmarks

Four runs at 14×14 on the first training images in the file's order with `--silent-black` (black pixels silent,
disconnected white pieces joined), each image taught, no test images. They are benchmarks (see
[Benchmarks](../README.md#benchmarks)); their full outputs are saved in [benchmarks/output](benchmarks/output).

```bash
node apps/mnist/jobs/test.js --image-size 14 --silent-black --train-images <n> --episodes <e>
```

| benchmark | training images × episodes | right | functions | the dictionary last changed | run time |
|---|---|---|---|---|---|
| `mnist-1x60` | 1 × 60 | 1/1 in the last episode; 59/60 over the run | 11 | episode 15 | about 0.3 s |
| `mnist-10x20` | 10 × 20 | 10/10 in the last episode; 183/200 over the run | 39 | episode 11 | about 0.4 s |
| `mnist-100` | 100 × 10 | 99/100 in the last episode; 743/1,000 over the run | 270 | episode 10 (still changing) | about 5.0 s |
| `mnist-1000` | 1,000 × 1 | 229/1,000 | 265 | still changing | about 4.6 s |

One image shown again and again is said right from the second episode on, and its dictionary settles at episode 15;
ten images are all right from the fourth episode on.

The data are the four raw (gunzipped) idx files of the standard MNIST set; their MD5 sums:

| file | MD5 |
|---|---|
| `train-images-idx3-ubyte` | `6bbc9ace898e44ae57da46a324031adb` |
| `train-labels-idx1-ubyte` | `a25bea736e30d166cdddb491f175f624` |
| `t10k-images-idx3-ubyte` | `2646ac647ad5339dbf082846283269ea` |
| `t10k-labels-idx1-ubyte` | `27ae3e4e09519cfbb04c329615203637` |
