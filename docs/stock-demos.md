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
CYCLE 20 | neurons 25 | functions 13 | highest call level in the cycle 5 | the dictionary last changed at frame 150 | right KGC 100.00%, GLD 100.00%, SPY 100.00%
inference KGC: right 223 of 239 | every bar right from cycle 13
inference GLD: right 225 of 239 | every bar right from cycle 14
inference SPY: right 217 of 239 | every bar right from cycle 19
```

665 of 717 bars right (92.7%) over the run.

### More laps

`multi-channel-test.js --mode <mode> --laps <n>` runs the other laps:

| command | right | of | every bar right from lap | functions |
|---|---|---|---|---|
| `--mode two --laps 10` (KGC, GLD) | KGC 106, GLD 85 | 118 each | 8, never | 9 |
| `--mode lap --laps 30` (A +1 −2 −3 +2 +3 −1, B +2 +1 −1 −3 +3 −2) | A 172, B 168 | 179 each | 29, 5 | 10 |
| `--mode lap65 --laps 12` (A on six bars, B on five: they repeat together every 30) | A 305, B 305 | 359 each | never, never | 32 |
| `--mode three --laps 100` | KGC 1181, GLD 1184, SPY 1167 | 1199 each | 68, 40, 91 | 13 |
| `--mode three4 --laps 100 --all4` | KGC 1186, GLD 1169, SPY 1148, Q 1186 | 1199 each | 86, 81, 95, 53 | 17 |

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
TRADER lap 1 | net profit $-3545.71 | ROI -23.64% | -0.026965%/frame | Sharpe -0.29 | transaction cost $3917.58 | trades 4296
CYCLE 1 | neurons 1207 | functions 1147 | highest call level in the cycle 3 | the dictionary last changed at frame 1000 | right SO 49.75%, VALE 51.25%, STLD 49.15%, GOOGL 50.05%, MU 50.15%, PLTR 0.00%, UUUU 58.37%, PFE 54.45%, CRM 48.95%, HAL 52.95% | net profit $-3545.71, ROI -23.64% (4296 trades)
```

**In one pass, the brain does not predict the next day's move.** Overall accuracy is `51.21%` (every active stock is
around 49–58%; PLTR was not listed during 2005–2008). Net profit climbed to `+$11,219.33` at frame 600 (`+$8,826.77` at
frame 900) before dropping to `-$3,545.71` (ROI `-23.64%`, Sharpe `-0.29`) during the 2008 crash in frames 900–1000. The
1,000-frame run takes about 4½ minutes (`276s`).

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
| one stock at a time, no cost, without volume | $7,819 to $2,625,508 (middle about $68,000) | −0.08 to 0.58 | $126,408, Sharpe 0.11 | 7 of 10 seeds |
| three stocks, 0.02% cost, with volume | −$6,883 to $915,496 (middle about $15,000) | −0.22 to 0.44 | $72,441, Sharpe 0.09 | 8 of 10 seeds |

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
| 1 | 50.61% | 0.11 | +0.042% | 8,670 |
| 2 | 54.35% | 1.50 | +0.357% | 8,595 |
| 3 | 61.36% | 3.98 | +0.963% | 8,178 |
| 4 | 68.91% | 5.79 | +1.461% | 8,107 |
| 5 | 76.21% | 7.29 | +1.966% | 8,016 |

All ten stocks climb together: in lap 5 nine of them are right on 74–77% of their bars, and PLTR (since its listing in
2020) on 85.6%. The trader's return per bar and its Sharpe ratio climb with them, and ahead of the share right: at
54.35% right in lap 2 the Sharpe ratio is already 1.50. The first lap's profit is $126,408 (ROI +843%); from there the
profit compounds within each lap past any real figure, so the per-frame return and the Sharpe ratio are the numbers to
read. This is memorization of the history the brain trades on, not a forward return. The run takes about 4¾ hours
(`4,330` functions at the end; pending the learning performance work in [performance.md](performance.md)).

## Stock Sequence Memorization

KGC, GOLD and SPY over their whole history (5,373 moves each), five laps, each stock with its volume channel, one
stock owned at a time, no cost.

```bash
node apps/stocks/jobs/test.js --symbols KGC,GOLD,SPY --episodes 5 --volume
```

| lap | right KGC | right GOLD | right SPY | Sharpe | functions |
|---|---|---|---|---|---|
| 1 | 52.64% | 50.74% | 53.50% | 0.26 | 799 |
| 2 | 54.94% | 56.65% | 56.37% | 1.64 | 1,257 |
| 3 | 62.44% | 64.72% | 62.42% | 3.95 | 1,655 |
| 4 | 67.09% | 73.22% | 67.73% | 5.46 | 2,320 |
| 5 | 72.38% | 78.40% | 72.19% | 6.51 | 2,824 |

**Note (known regression on current Wavefront core):** This benchmark is still below the previous build
(`83.51% / 86.08% / 81.87%`, Sharpe `8.77`, `4,576` functions in ~6 min). Here the dictionary grows steadily
(`799 → 2,824` functions) and accuracy climbs to `72–78%` by lap 5 (Sharpe `6.51`), with runtime around 50 minutes due
to the open temporal/learning issues tracked in [algorithm-updates.md](algorithm-updates.md), [bugs.md](bugs.md), and
[performance.md](performance.md). GOLD is graded only on its real bars, 15,233 over the five laps, against 26,864 for
KGC and SPY.

Without `--volume` the fifth lap ends at 62.44%, 62.85% and 61.25%, with 1,210 functions, in about 9¼ minutes. The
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
