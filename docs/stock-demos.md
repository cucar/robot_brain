# Stock & Time-Series Demos

These demos apply the brain to financial time series: laps that repeat, real daily history with a trader, and
sequence memorization. Stock trading is **one application** of the architecture, not its focus; for the other demos
see [mnist-demos.md](mnist-demos.md), [text-demos.md](text-demos.md), [shape-demos.md](shape-demos.md) and
[tap-demos.md](tap-demos.md).

Each stock is one channel: the price's move from one bar to the next, up or down, is the event, and own or out is the
action. The reward of a bar is the move, signed by the action that stood over it, scoped to that stock's channel and
that one frame. Where the brain says nothing for a stock, the world runs the move itself as a lesson. With `--volume`,
each stock also gets a channel of its own for its volume's move, up or down. It is off by default. The trading demo and
the sequence memorization below turn it on.

The daily histories fill the days before a stock was listed, and the days it did not trade, with its price held and a
volume of 0 (PLTR before its listing in September 2020, most of GOLD's early years, some of UUUU's). No trading
happened on such a day, so the jobs skip it: the stock reports nothing that frame, runs nothing and earns nothing, and
a prediction made for it is not graded. A filled day holds the volume of the last day the stock traded, as it holds
the price, so the first trading day after it moves against that day.

The included `1D` timeframe data is ready to use — **no API key needed** for these demos. To download fresh or
different data, see [Downloading Fresh Stock Data](#downloading-fresh-stock-data) at the end.

---

## One stock on a lap

KGC alone: the first 12 daily opens of its history, their 12 moves (the last to the first) shown 20 times over. With
no other channel, the brain has nothing to lean on but the one stock's lap.

```bash
node apps/stocks/jobs/synthetic-extended-test.js
```

**Expected output:**
```
CYCLE 20 | neurons 15 | functions 11 | highest call level in the cycle 4 | the dictionary last changed at frame 231 | right KGC 91.67%
inference KGC: right 197 of 238 | every bar right from cycle never
```

197 of 238 bars right (82.8%), settling at 11/12 (91.7%) per lap from cycle 15 on.

## The six-bar lap

One stock on the bars +1% −2% −3% +2% +3% −1%, repeated for 30 laps.

```bash
node apps/stocks/jobs/synthetic-cycle-test.js 30
```

| | |
|---|---|
| right, every inference against the bar it was made for | 159/178 |
| lessons (frames where the brain said nothing) | 3 |
| first lap all right | 8 |
| functions at the end | 4 |
| the dictionary last changed | frame 56 |

58 of 60 bars (96.7%) are right over the last 10 laps (bar 6 misses twice).

## Three stocks on a lap

KGC, GLD and SPY, each the first 12 daily opens of its history, shown 20 times over; one channel each.

```bash
node apps/stocks/jobs/multi-channel-test.js
```

**Expected output:**
```
CYCLE 20 | neurons 47 | functions 35 | highest call level in the cycle 4 | the dictionary last changed at frame 240 | right KGC 91.67%, GLD 83.33%, SPY 100.00%
inference KGC: right 187 of 239 | every bar right from cycle never
inference GLD: right 182 of 239 | every bar right from cycle never
inference SPY: right 188 of 239 | every bar right from cycle 19
```

557 of 717 bars right (77.7%) over the run.

### More laps

`multi-channel-test.js --mode <mode> --laps <n>` runs the other laps:

| command | right | of | every bar right from lap | functions |
|---|---|---|---|---|
| `--mode two --laps 10` (KGC, GLD) | KGC 94, GLD 93 | 118 each | never, never | 14 |
| `--mode lap --laps 30` (A +1 −2 −3 +2 +3 −1, B +2 +1 −1 −3 +3 −2) | A 176, B 139 | 179 each | 4, never | 5 |
| `--mode lap65 --laps 12` (A on six bars, B on five: they repeat together every 30) | A 250, B 277 | 359 each | never, never | 38 |
| `--mode three --laps 100` | KGC 1068, GLD 1007, SPY 1092 | 1199 each | never, never, never | 44 |
| `--mode three4 --laps 100 --all4` | KGC 1113, GLD 1004, SPY 1007, Q 1163 | 1199 each | 100, never, never, 93 | 71 |

---

## Stock Trading

Ten stocks over the first 1,000 trading days (`--max-frames 1000`, ~4 years starting January 2005; capped from the full
5,373-bar history pending the Pass 2 performance fixes in [performance.md](performance.md)), a price channel and a
volume channel each, with a trader. At each bar the trader brings its holdings in line with what the brain last said:
each stock is owned or out, at most three owned at once, the value split evenly among them, a cost of 0.02% on every
trade. It starts with $15,000.

```bash
node apps/stocks/jobs/test.js --symbols SO,VALE,STLD,GOOGL,MU,PLTR,UUUU,PFE,CRM,HAL --max-positions 3 --transaction-cost 0.02 --every 100 --max-frames 1000 --volume
```

**Expected output** (the end of the lap):
```
TRADER lap 1 | net profit $-5147.10 | ROI -34.31% | -0.042020%/frame | Sharpe -0.39 | transaction cost $3871.44 | trades 4684
CYCLE 1 | neurons 1182 | functions 1122 | highest call level in the cycle 3 | the dictionary last changed at frame 1000 | right SO 51.95%, VALE 51.15%, STLD 51.35%, GOOGL 49.65%, MU 48.95%, PLTR 0.00%, UUUU 55.88%, PFE 51.85%, CRM 48.85%, HAL 51.75% | net profit $-5147.10, ROI -34.31% (4684 trades)
```

**In one pass, the brain does not predict the next day's move.** Overall accuracy is `50.95%` (every active stock is
around 49–56%; PLTR was not listed during 2005–2008). Net profit climbed to `+$10,055.60` at frame 900 before dropping
to `-$5,147.10` (ROI `-34.31%`, Sharpe `-0.39`) during the 2008 crash in frames 900–1000. The 1,000-frame run takes
about 5 minutes (`303s`).

The ride is rough. The portfolio holds three stocks on 84% of the bars, nearly always fully invested, with no cash
cushion:

| | |
|---|---|
| drawdowns deeper than 10% / 20% / 30% / 50% | 17 / 8 / 4 / 2 |
| the deepest | −63.2%, from January 2006 ($24,585) to November 2008 ($9,058); back above the 2006 peak in October 2010 |
| daily volatility | 2.4% (38.1% a year) |
| days moving more than 5% / 10% | 221 / 27 |
| worst and best day | −19.4% (10 October 2008), +36.5% (24 May 2010) |
| losing years | 2007, 2008, 2011, 2014, 2015, 2022 (the worst 2022, −36.0%) |

What the brain does with these stocks is memorize their history, lap after lap: the next demos after the random
baseline.

### Random Baseline Comparison

To see what the trader earns without the brain, the same job runs with `--random-baseline`: the brain is left out, and
at each bar a coin says all out half the time and, the other half, own one of the stocks picked at random. The trader
sizes and trades on that exactly as it does on the brain's actions. The coin is seeded (`--seed`, 1 by default), so a
run repeats; different seeds are different draws.

```bash
node apps/stocks/jobs/test.js --symbols SO,VALE,STLD,GOOGL,MU,PLTR,UUUU,PFE,CRM,HAL --random-baseline --seed 1
```

Over seeds 1 to 10, against the brain's single pass over the same ten stocks with the same settings:

| settings | random: profit, seeds 1–10 | random: Sharpe | the brain, first pass | beats |
|---|---|---|---|---|
| one stock at a time, no cost, without volume | $7,819 to $2,625,508 (middle about $68,000) | −0.08 to 0.58 | $590,561, Sharpe 0.22 | 9 of 10 seeds |
| three stocks, 0.02% cost, with volume | −$6,883 to $915,496 (middle about $15,000) | −0.22 to 0.44 | $181,521, Sharpe 0.19 | 9 of 10 seeds |

The coin owns at most one stock in either row; the settings are the brain's, and the cost is the coin's too. On its
first pass the brain earns more than most coins but not more than a lucky one: with daily moves right half the
time, its single-pass profit is within the range chance gives. Each random run takes under a second.

## Action Learning in Low Accuracy

The same ten stocks over five laps of their history, without volume, one stock owned at a time, no transaction cost. The brain keeps
what it learned from lap to lap; the trader starts each lap from $15,000.

```bash
node apps/stocks/jobs/test.js --symbols SO,VALE,STLD,GOOGL,MU,PLTR,UUUU,PFE,CRM,HAL --episodes 5
```

| lap | right, average of the ten | Sharpe | per-frame return | trades |
|---|---|---|---|---|
| 1 | 50.49% | 0.22 | +0.069% | 9,064 |
| 2 | 53.46% | 2.00 | +0.453% | 9,185 |
| 3 | 58.49% | 3.78 | +0.836% | 9,176 |
| 4 | 67.05% | 6.18 | +1.551% | 9,192 |
| 5 | 77.62% | 8.88 | +2.292% | 9,157 |

All ten stocks climb together: in lap 5 every one is right on 76–80% of its bars. The trader's return per bar and its
Sharpe ratio climb with them, and ahead of the share right: at 53.46% right in lap 2 the Sharpe ratio is already 2.00.
The first lap's
profit is $590,561 (ROI +3,937%); from there the profit compounds within each lap past any real figure, so the
per-frame return and the Sharpe ratio are the numbers to read. This is memorization of the history the brain trades
on, not a forward return. The run takes about 6 minutes.

## Stock Sequence Memorization

KGC, GOLD and SPY over their whole history (5,373 moves each), five laps, each stock with its volume channel, one
stock owned at a time, no cost.

```bash
node apps/stocks/jobs/test.js --symbols KGC,GOLD,SPY --episodes 5 --volume
```

| lap | right KGC | right GOLD | right SPY | Sharpe | functions |
|---|---|---|---|---|---|
| 1 | 51.02% | 48.59% | 53.61% | 0.13 | 884 |
| 2 | 51.96% | 49.75% | 53.84% | 0.83 | 1,162 |
| 3 | 49.79% | 51.36% | 53.97% | 0.06 | 658 |
| 4 | 52.71% | 53.53% | 53.66% | 0.69 | 496 |
| 5 | 54.89% | 55.96% | 56.88% | 1.85 | 776 |

**Note (known regression on current Wavefront core):** This benchmark is currently **broken/severely regressed**
compared to the previous build (`83.51% / 86.08% / 81.87%`, Sharpe `8.77`, `4,576` functions in ~6 min). Here it only
reaches `55–57%` by lap 5 (Sharpe `1.85`), the dictionary collapses mid-run from `1,162` down to `496` functions on laps
3–4, and runtime blows up to ~48 minutes due to the open temporal/Pass 2 issues tracked in
[algorithm-updates.md](algorithm-updates.md), [bugs.md](bugs.md), and [performance.md](performance.md). GOLD is graded
only on its real bars, 15,234 over the five laps, against 26,864 for KGC and SPY.

Without `--volume` the fifth lap ends at 67.36%, 80.14% and 68.36%, with 2,266 functions, in about 2½ minutes. The
volume gives the brain more to tell one day from another, and it memorizes the history faster.

---

## Downloading Fresh Stock Data

To download new data or different timeframes, you need a free [Alpaca](https://alpaca.markets) account:

1. Sign up at [alpaca.markets](https://alpaca.markets) (free paper trading account)
2. Get your API key and secret from the dashboard
3. Add them to `apps/stocks/.env` (copy `apps/stocks/.env.example`)
4. Run the downloader for the symbols and timeframe you want

The included `1D` data covers ~21 years and is enough to reproduce every demo above without an account.

The six-bar lap, the laps of the table above, the trading run and the sequence memorization are also benchmarks (see
[Benchmarks](../README.md#benchmarks)).
