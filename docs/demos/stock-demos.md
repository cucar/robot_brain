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
CYCLE 20 | neurons 6 | functions 2 | highest call level in the cycle 2 | the dictionary last changed at frame 57 | right KGC 100.00%
inference KGC: right 225 of 238 | every bar right from cycle 7
```

225 of 238 bars right (94.5%), settling at 12/12 (100.0%) per lap from cycle 7 on.

## The six-bar lap

One stock on the bars +1% −2% −3% +2% +3% −1%, repeated for 30 laps.

```bash
node apps/stocks/jobs/synthetic-cycle-test.js 30
```

| | |
|---|---|
| right, every inference against the bar it was made for | 165/177 |
| lessons (frames where the brain said nothing) | 3 |
| first lap all right | 6 |
| functions at the end | 2 |
| the dictionary last changed | frame 18 |

60 of 60 bars (100.0%) are right over the last 10 laps.

## Three stocks on a lap

KGC, GLD and SPY, each the first 12 daily opens of its history, shown 20 times over; one channel each.

```bash
node apps/stocks/jobs/multi-channel-test.js
```

**Expected output:**
```
CYCLE 20 | neurons 31 | functions 19 | highest call level in the cycle 5 | the dictionary last changed at frame 197 | right KGC 100.00%, GLD 100.00%, SPY 100.00%
inference KGC: right 224 of 239 | every bar right from cycle 9
inference GLD: right 218 of 239 | every bar right from cycle 15
inference SPY: right 204 of 239 | every bar right from cycle 13
```

646 of 717 bars right (90.1%) over the run.

### More laps

`multi-channel-test.js --mode <mode> --laps <n>` runs the other laps:

| command | right | of | every bar right from lap | functions |
|---|---|---|---|---|
| `--mode two --laps 10` (KGC, GLD) | KGC 106, GLD 82 | 118 each | 8, never | 9 |
| `--mode lap --laps 30` (A +1 −2 −3 +2 +3 −1, B +2 +1 −1 −3 +3 −2) | A 176, B 169 | 179 each | 3, 12 | 3 |
| `--mode lap65 --laps 12` (A on six bars, B on five: they repeat together every 30) | A 313, B 324 | 359 each | never, never | 31 |
| `--mode three --laps 100` | KGC 1183, GLD 1175, SPY 1157 | 1199 each | 54, 69, 61 | 17 |
| `--mode three4 --laps 100 --all4` | KGC 1175, GLD 1171, SPY 1149, Q 1183 | 1199 each | 72, 54, 96, 67 | 24 |

---

## Stock Trading

Ten stocks over the first 1,000 trading days (`--max-frames 1000`, ~4 years starting January 2005; capped from the full
5,373-bar history pending the learning performance fixes in [performance.md](performance.md)), a price channel and a
volume channel each, with a trader. At each bar the trader brings its holdings in line with what the brain last said:
each stock is owned or out, at most three owned at once, the value split evenly among them, a cost of 0.02% on every
trade. It starts with $15,000.

```bash
node apps/stocks/jobs/test.js --symbols SO,VALE,STLD,GOOGL,MU,PLTR,UUUU,PFE,CRM,HAL --max-positions 3 --transaction-cost 0.02 --every 100 --max-frames 1000 --volume
```

**Expected output** (the end of the lap):
```
TRADER lap 1 | net profit $6148.03 | ROI +40.99% | +0.034356%/frame | Sharpe 0.09 | transaction cost $5648.34 | trades 4187
CYCLE 1 | neurons 1139 | functions 1079 | highest call level in the cycle 4 | the dictionary last changed at frame 999 | right SO 50.45%, VALE 50.25%, STLD 46.55%, GOOGL 50.65%, MU 50.85%, PLTR 0.00%, UUUU 56.94%, PFE 49.85%, CRM 49.95%, HAL 49.55% | net profit $6148.03, ROI 40.99% (4187 trades)
```

**In one pass, the brain does not predict the next day's move.** Overall accuracy is `50.56%` (every active stock is
around 47–57%; PLTR was not listed during 2005–2008). Net profit climbed to `+$42,961.45` at frame 900 before ending at
`+$6,148.03` (ROI `+40.99%`, Sharpe `0.09`) through the 2008 crash in frames 900–1000. The 1,000-frame run takes about
25 seconds (`25s`, down from `92s` before `Board` fit indexing and `282s` before `Neuron::edge_index`).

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
| one stock at a time, no cost, without volume | $7,819 to $2,625,508 (middle about $68,000) | −0.08 to 0.58 | $435,840, Sharpe 0.20 | 7+ of 10 seeds |
| three stocks, 0.02% cost, with volume | −$6,883 to $915,496 (middle about $15,000) | −0.22 to 0.44 | $2,278,179, Sharpe 0.51 | 10 of 10 seeds |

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
| 1 | 50.97% | 0.20 | +0.063% | 8,573 |
| 2 | 53.78% | 1.46 | +0.333% | 8,450 |
| 3 | 57.58% | 2.60 | +0.637% | 8,227 |
| 4 | 61.62% | 3.86 | +0.945% | 8,046 |
| 5 | 67.03% | 5.06 | +1.315% | 8,086 |

All ten stocks climb together: in lap 5 nine of them are right on 64–67% of their bars, and PLTR (since its listing in 2020) on 79.9%. The trader's return per bar and its Sharpe ratio climb with them, and ahead of the share right: at
53.78% right in lap 2 the Sharpe ratio is already 1.46. The first lap's profit is $435,840 (ROI +2,906%); from there the
profit compounds within each lap past any real figure, so the per-frame return and the Sharpe ratio are the numbers to
read. This is memorization of the history the brain trades on, not a forward return. The run takes about 12 minutes
(`724s`, down from ~4¾ hours; `3,579` functions at the end).

## Stock Sequence Memorization

KGC, GOLD and SPY over their whole history (5,373 moves each), five laps, each stock with its volume channel, one
stock owned at a time, no cost.

```bash
node apps/stocks/jobs/test.js --symbols KGC,GOLD,SPY --episodes 5 --volume
```

| lap | right KGC | right GOLD | right SPY | Sharpe | functions |
|---|---|---|---|---|---|
| 1 | 51.68% | 50.90% | 53.31% | 0.34 | 767 |
| 2 | 54.89% | 57.40% | 56.47% | 1.45 | 1,299 |
| 3 | 61.01% | 65.21% | 61.03% | 3.35 | 1,749 |
| 4 | 66.35% | 70.10% | 67.73% | 4.94 | 2,318 |
| 5 | 71.41% | 74.53% | 71.51% | 6.04 | 2,854 |

All three stocks climb across the five laps to `71.41%` (KGC), `74.53%` (GOLD), and `71.51%` (SPY), reaching `2,854`
functions (`highest call level 5`, Sharpe `6.04` in lap 5). The full 5-lap run takes about 5¼ minutes (`311s`, down
from ~14¾ minutes before `Board` fit indexing and ~50 minutes before `Neuron::edge_index`). GOLD is graded only on its
real bars, 15,233 over the five laps, against 26,864 for KGC and SPY.

Without `--volume` the fifth lap ends at 67.08%, 68.95% and 66.63%, with 1,371 functions, in about 1½ minutes (`93s`). The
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
[Benchmarks](../../README.md#benchmarks)).
