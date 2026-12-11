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

225 of 238 bars right (94.5%): every bar is right from lap 7 on, and the dictionary settles at frame 57 with two
functions.

## The six-bar lap

One stock on the bars +1% −2% −3% +2% +3% −1%, repeated for 30 laps.

```bash
node apps/stocks/jobs/synthetic-cycle-test.js 30
```

| | |
|---|---|
| right, every inference against the bar it was made for | 166/178 |
| lessons (frames where the brain said nothing) | 3 |
| first lap all right | 6 |
| functions at the end | 2 |
| the dictionary last changed | frame 18 |

All 60 bars are right over the last 10 laps.

## Three stocks on a lap

KGC, GLD and SPY, each the first 12 daily opens of its history, shown 20 times over; one channel each.

```bash
node apps/stocks/jobs/multi-channel-test.js
```

**Expected output:**
```
CYCLE 20 | neurons 25 | functions 13 | highest call level in the cycle 5 | the dictionary last changed at frame 150 | right KGC 100.00%, GLD 100.00%, SPY 100.00%
inference KGC: right 223 of 239 | every bar right from cycle 13
inference GLD: right 224 of 239 | every bar right from cycle 14
inference SPY: right 217 of 239 | every bar right from cycle 16
```

664 of 717 bars right (92.6%) over the run. Every bar of all three stocks is right from lap 16 on, and the dictionary
settles at frame 150 with 13 functions.

### More laps

`multi-channel-test.js --mode <mode> --laps <n>` runs the other laps:

| command | right | of | every bar right from lap | functions |
|---|---|---|---|---|
| `--mode two --laps 10` (KGC, GLD) | KGC 105, GLD 94 | 118 each | 10, never | 9 |
| `--mode lap --laps 30` (A +1 −2 −3 +2 +3 −1, B +2 +1 −1 −3 +3 −2) | A 175, B 168 | 179 each | 14, 5 | 5 |
| `--mode lap65 --laps 12` (A on six bars, B on five: they repeat together every 30) | A 305, B 305 | 359 each | never, never | 32 |
| `--mode three --laps 100` | KGC 1181, GLD 1183, SPY 1167 | 1199 each | 68, 40, 91 | 13 |
| `--mode three4 --laps 100 --all4` | KGC 1180, GLD 1164, SPY 1154, Q 1183 | 1199 each | 60, 81, 95, 75 | 61 |

---

## Stock Trading

Ten stocks over the first 1,000 trading days (`--max-frames 1000`, about 4 years starting January 2005; the whole
5,373-bar history is in the [addendum](#addendum-additional-findings)), a price channel and a volume channel each,
with a trader. At each bar the trader brings its holdings in line with what the brain last said:
each stock is owned or out, at most three owned at once, the value split evenly among them, a cost of 0.02% on every
trade. It starts with $15,000.

```bash
node apps/stocks/jobs/test.js --symbols SO,VALE,STLD,GOOGL,MU,PLTR,UUUU,PFE,CRM,HAL --max-positions 3 --transaction-cost 0.02 --every 100 --max-frames 1000 --volume
```

**Expected output** (the end of the lap):
```
TRADER lap 1 | net profit $11793.94 | ROI +78.63% | +0.058029%/frame | Sharpe 0.23 | transaction cost $4225.56 | trades 4290
CYCLE 1 | neurons 1093 | functions 1033 | highest call level in the cycle 3 | the dictionary last changed at frame 1000 | right SO 50.25%, VALE 51.75%, STLD 49.75%, GOOGL 50.05%, MU 53.15%, PLTR 0.00%, UUUU 55.98%, PFE 50.35%, CRM 47.95%, HAL 52.45% | net profit $11793.94, ROI 78.63% (4290 trades)
```

**In one pass, the brain does not predict the next day's move.** Overall accuracy is `50.98%` (every active stock is
between 48% and 56%; PLTR was not listed during 2005–2008). Net profit climbed to `+$13,918.31` at frame 900 before
dropping to `+$11,793.94` (ROI `+78.63%`, Sharpe `0.23`) during the 2008 crash in frames 900–1000. The 1,000-frame run
takes about 20 seconds.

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
| one stock at a time, no cost, without volume | $7,819 to $2,625,508 (middle about $68,000) | −0.08 to 0.58 | $13,748,013, Sharpe 0.45 | 10 of 10 seeds |
| three stocks, 0.02% cost, with volume | −$6,883 to $915,496 (middle about $15,000) | −0.22 to 0.44 | $848,355, Sharpe 0.39 | 9 of 10 seeds |

The coin owns at most one stock in either row; the settings are the brain's, and the cost is the coin's too. On its
first pass the brain earns more than every coin in the first row and nine of ten in the second. Seed 4's Sharpe ratio
is higher than the brain's in both rows: with daily moves right about half the time, the brain's first pass is not
yet clear of what chance gives. Each random run takes under a second.

## Action Learning in Low Accuracy

The same ten stocks over five laps of their history, without volume, one stock owned at a time, no transaction cost. The brain keeps
what it learned from lap to lap; the trader starts each lap from $15,000.

```bash
node apps/stocks/jobs/test.js --symbols SO,VALE,STLD,GOOGL,MU,PLTR,UUUU,PFE,CRM,HAL --episodes 5
```

| lap | right, average of the ten | Sharpe | per-frame return | trades |
|---|---|---|---|---|
| 1 | 50.60% | 0.45 | +0.127% | 8,474 |
| 2 | 53.11% | 1.06 | +0.240% | 8,588 |
| 3 | 62.22% | 4.37 | +0.999% | 8,351 |
| 4 | 72.18% | 6.84 | +1.695% | 8,170 |
| 5 | 80.59% | 8.30 | +2.240% | 8,247 |

All ten stocks climb together: in lap 5 nine of them are right on 78–81% of their bars, and PLTR, graded only from
its listing in 2020, on 89%. The trader's return per bar and its Sharpe ratio climb with them. The first lap's profit
is $13,748,013 (ROI +91,653%); from there the profit compounds within each lap past any real figure, so the
per-frame return and the Sharpe ratio are the numbers to read. This is memorization of the history the brain trades
on, not a forward return. The run takes about 16 minutes.

## Stock Sequence Memorization

KGC, GOLD and SPY over their whole history (5,373 moves each), five laps, each stock with its volume channel, one
stock owned at a time, no cost.

```bash
node apps/stocks/jobs/test.js --symbols KGC,GOLD,SPY --episodes 5 --volume
```

| lap | right KGC | right GOLD | right SPY | Sharpe | functions |
|---|---|---|---|---|---|
| 1 | 51.64% | 51.13% | 53.50% | 0.53 | 785 |
| 2 | 54.27% | 53.92% | 55.93% | 0.91 | 1,133 |
| 3 | 55.54% | 54.91% | 56.88% | 1.49 | 1,447 |
| 4 | 55.16% | 54.91% | 58.78% | 1.84 | 1,420 |
| 5 | 57.98% | 57.83% | 58.48% | 2.64 | 1,546 |

The share right climbs over the laps, from 51–54% in lap 1 to 58–59% in lap 5. The run takes about 6 minutes. GOLD is
graded only on its real bars, 15,233 over the five laps, against 26,864 for KGC and SPY.

Without `--volume` the fifth lap ends at 54.66%, 53.82% and 53.69%, with 781 functions, in about 3 minutes. The
volume gives the brain more to tell one day from another, and it memorizes the history faster.

---

## Downloading Fresh Stock Data

The included `1D` data covers about 21 years and is enough to reproduce every demo above. Two downloaders fetch new
data; each writes JSON bars into `apps/stocks/data/<timeframe>`, and `setup.js` turns them into the CSV files the
jobs read.

**Daily bars, no account:** `download-yahoo.js` reads Yahoo Finance's public daily history, decades back, adjusted for
splits and dividends.

```bash
node apps/stocks/jobs/download-yahoo.js --timeframe 1D --start 2006-12-11 --end 2026-12-09 --symbols SPY,QQQ,GLD
node apps/stocks/jobs/setup.js --timeframe 1D --start 2006-12-11 --end 2026-12-09 --symbols SPY,QQQ,GLD
```

**Intraday bars:** `download-alpaca.js` needs a free [Alpaca](https://alpaca.markets) account:

1. Sign up at [alpaca.markets](https://alpaca.markets) (free paper trading account)
2. Get your API key and secret from the dashboard
3. Add them to `apps/stocks/.env` (copy `apps/stocks/.env.example`)
4. Run the downloader for the symbols and timeframe you want

The two report volume differently, so a data folder holds bars from one of them only. The jobs do not line dates up
across stocks: download the stocks of one run together, over the same dates.

The six-bar lap, the laps of the table above, the trading run and the sequence memorization are also benchmarks (see
[Benchmarks](../README.md#benchmarks)).

---

## Addendum: Additional Findings

The runs in this addendum are **not part of the standard benchmarks**. They are additional findings: the ten stocks
over their whole history, and 20 years of exchange-traded funds (ETFs) with the trader's settings varied. Each run is
one lap, starts with $15,000, and trades at the next bar's open, as in [Stock Trading](#stock-trading).

Two words are used throughout:
- **Equal hold:** buying every symbol of the set in equal amounts on the first day and holding them to the end.
- **Per year:** the compound yearly return over the run.

### The ten stocks over their whole history

The trading demo's command without `--max-frames`: all 5,373 bars, about 21.4 years.

```bash
node apps/stocks/jobs/test.js --symbols SO,VALE,STLD,GOOGL,MU,PLTR,UUUU,PFE,CRM,HAL --max-positions 3 --transaction-cost 0.02 --every 100 --volume
```

```
TRADER lap 1 | net profit $848355.02 | ROI +5655.70% | +0.075457%/frame | Sharpe 0.39 | transaction cost $218374.72 | trades 24786
```

Each stock is right on 49.2% to 53.6% of its bars. The run takes about 6 minutes.

The ride is rough. The portfolio holds three stocks on 86% of the bars, nearly always fully invested, with no cash
cushion:

| | |
|---|---|
| drawdowns deeper than 10% / 20% / 30% / 50% | 32 / 16 / 6 / 1 |
| the deepest | −56.3%, from July 2014 ($130,395) to February 2016 ($56,950); back above the 2014 peak in January 2017 |
| daily volatility | 2.3% (36.1% a year) |
| days moving more than 5% / 10% | 220 / 26 |
| worst and best day | −16.0% (10 October 2008), +18.4% (8 April 2025) |
| losing years | 2008, 2011, 2012, 2015, 2018, 2022 (the worst 2015, −35.8%) |

### The ETF data

Two folders hold 20 years of daily bars, from 2006-12-11 to 2026-12-09 (5,030 days), downloaded from Yahoo Finance
with `download-yahoo.js` and set up with `setup.js`:

| folder | `--timeframe` | symbols |
|---|---|---|
| `apps/stocks/data/etf` | `etf` | SPY, QQQ, GLD, SLV, GDX, XLE, XLF, XLV, XLU, TLT |
| `apps/stocks/data/sectors` | `sectors` | the nine original sector ETFs XLK, XLF, XLE, XLV, XLI, XLY, XLP, XLU, XLB; GLD (gold), TLT (long Treasury bonds), UUP (the US dollar index) |

UUP's history starts in March 2007, so its first 54 days are filled.

Three flags of `test.js` serve these runs; each is off by default, and the benchmarks leave them off:

| flag | what it does |
|---|---|
| `--values` | prints a `VALUE` line every frame: the trader's value, the cost it has paid, its trades, and the stocks it holds |
| `--move-buckets 4` | splits each stock's move into four buckets: big down, small down, small up, big up |
| `--skip-negative-estimates` | the trader keeps out of a stock whose own has a negative estimate |

After the last frame every run prints a `HOLDINGS` line per stock: its last action, its estimate, and the shares the
trader holds into the next bar.

### Ten and twelve ETFs at 0.02% cost

Three holdings at most, 0.02% per trade, with volume:

```bash
node apps/stocks/jobs/test.js --timeframe sectors --symbols XLK,XLF,XLE,XLV,XLI,XLY,XLP,XLU,XLB,GLD,TLT,UUP --max-positions 3 --transaction-cost 0.02 --every 100 --volume
```

| set | the brain | per year | equal hold | Sharpe | cost paid | trades |
|---|---|---|---|---|---|---|
| `etf`, the ten | +77% | 2.9% | +465% (9.0%) | −0.12 | $25,927 | 22,818 |
| `sectors`, the nine sector ETFs and GLD | +245% | 6.4% | +575% (10.0%) | 0.07 | $28,281 | 22,024 |
| `sectors`, all twelve | +271% | 6.8% | +489% (9.3%) | 0.10 | $28,604 | 23,844 |

Each symbol is right on 49.5% to 54.1% of its bars. The trader makes about 1,200 trades a year, and at 0.02% the cost
takes more than the brain earns over equal hold. A twelve-symbol lap takes about 10 minutes.

### Transaction cost

The twelve `sectors` symbols, three holdings at most, at three costs:

| cost per trade | the brain | per year | Sharpe | cost paid | trades |
|---|---|---|---|---|---|
| 0.02% | +271% | 6.8% | 0.10 | $28,604 | 23,844 |
| 0.01% | +636% | 10.5% | 0.31 | $22,568 | 24,024 |
| none | +1,361% | 14.3% | 0.53 | $0 | 24,227 |
| equal hold | +489% | 9.3% | | | |

The share right is the same at every cost: the brain's actions do not depend on the trader. The trades differ only by
the rounding of shares. Without cost the trading earns about 5 points a year over equal hold; 0.01% keeps about 1 point
of it, and 0.02% loses 2.5 points.

| year | 0.02% | 0.01% | none | equal hold |
|---|---|---|---|---|
| 2006 (3 weeks) | −1.2% | −1.1% | −1.0% | 0.3% |
| 2007 | 12.7% | 15.2% | 17.6% | 11.3% |
| 2008 | −29.5% | −27.2% | −24.9% | −23.8% |
| 2009 | −13.3% | −9.9% | −6.5% | 22.9% |
| 2010 | 9.2% | 13.2% | 17.4% | 13.7% |
| 2011 | 0.0% | 3.4% | 6.9% | 6.2% |
| 2012 | 5.9% | 9.8% | 13.9% | 9.8% |
| 2013 | 21.6% | 25.8% | 30.2% | 21.1% |
| 2014 | 10.7% | 14.6% | 18.8% | 14.5% |
| 2015 | −10.5% | −7.5% | −4.2% | −2.1% |
| 2016 | −0.7% | 3.0% | 6.8% | 11.8% |
| 2017 | 15.7% | 19.7% | 23.9% | 15.4% |
| 2018 | −9.7% | −6.5% | −3.2% | −5.1% |
| 2019 | 22.2% | 26.4% | 30.9% | 23.7% |
| 2020 | 24.0% | 28.0% | 32.3% | 10.7% |
| 2021 | 19.9% | 24.1% | 28.5% | 21.8% |
| 2022 | 2.2% | 5.8% | 9.5% | −4.3% |
| 2023 | 17.9% | 22.3% | 26.8% | 13.0% |
| 2024 | 20.6% | 25.0% | 29.6% | 14.4% |
| 2025 | 27.6% | 32.3% | 37.2% | 15.5% |
| 2026 (to December 9) | 11.9% | 15.8% | 19.8% | 9.2% |

### The number of symbols and of holdings

Nested sets from the twelve, no cost, with three holdings at most and with one:

| set | holdings | the brain | per year | Sharpe | trades | equal hold per year |
|---|---|---|---|---|---|---|
| 3: XLK, XLF, XLE | 3 | +7,833% | 24.4% | 0.80 | 12,600 | 11.0% |
| | 1 | +8,706% | 25.1% | 0.72 | 5,871 | |
| 5: and XLV, TLT | 3 | +1,763% | 15.7% | 0.56 | 18,005 | 10.0% |
| | 1 | +3,374% | 19.4% | 0.56 | 7,324 | |
| 8: and XLI, XLP, GLD | 3 | +2,087% | 16.7% | 0.63 | 22,613 | 9.8% |
| | 1 | +2,193% | 16.9% | 0.48 | 8,387 | |
| 12: all | 3 | +1,361% | 14.3% | 0.53 | 24,227 | 9.3% |
| | 1 | +1,909% | 16.2% | 0.45 | 8,621 | |

Every set earns more than its equal hold. One holding earns as much or more than three, with a Sharpe ratio as high
or lower, on about a third of the trades. The three-symbol set's lead comes mostly from two years: 2008 (+81.5%, while
its equal hold lost 46.5%) and 2020 (+108.1%).

### Which three symbols

Six more sets of three, no cost, three holdings at most. A, B, C and the set above split the twelve symbols four ways;
D, E and F mix them:

| set | the brain | per year | equal hold per year | over equal hold | Sharpe | right, average |
|---|---|---|---|---|---|---|
| XLK, XLF, XLE | +7,833% | 24.4% | 11.0% | +13.4 | 0.80 | 51.9% |
| B: XLI, XLY, XLB | +1,095% | 13.2% | 9.7% | +3.5 | 0.39 | 52.3% |
| D: XLK, XLV, GLD | +831% | 11.8% | 12.4% | −0.6 | 0.39 | 51.8% |
| A: XLV, XLP, XLU | +639% | 10.5% | 9.5% | +1.0 | 0.36 | 51.2% |
| E: XLF, XLE, TLT | +365% | 8.0% | 5.2% | +2.8 | 0.15 | 50.4% |
| F: XLY, XLU, UUP | +206% | 5.7% | 8.0% | −2.3 | 0.04 | 50.0% |
| C: GLD, TLT, UUP | +194% | 5.5% | 5.5% | 0.0 | 0.04 | 50.2% |

The result depends on the symbols far more than on how many there are. XLK, XLF and XLE stand apart; the median of
the seven sets is 10.5% a year. The two sets with the dollar, C and F, are right on about half their bars and earn
no more than their equal hold. A three-symbol lap takes about a minute and a half.

### Four move buckets

With `--move-buckets 4`, a move is big when it is larger than the median size of the stock's moves on the bars before
it; the first bar is small, and a filled bar is left out of the median. The volume, the action, the reward, and the
grading of right and wrong stay as they are. No cost, three holdings at most:

| set | buckets | the brain | per year | Sharpe | right, average |
|---|---|---|---|---|---|
| XLK, XLF, XLE | 4 | +2,144% | 16.8% | 0.52 | 51.7% |
| | 2 | +7,833% | 24.4% | 0.80 | 51.9% |
| all twelve | 4 | +1,147% | 13.4% | 0.49 | 51.3% |
| | 2 | +1,361% | 14.3% | 0.53 | 51.4% |

Four buckets leave the share right where it was and earn less in both sets.

### Keeping out of negative estimates

An action's estimate is the reward the brain expects of it. An own wins when its estimate is higher than out's, so
it can win with a negative estimate when out's is lower still. With `--skip-negative-estimates` the trader keeps out
of such a stock. No cost, three holdings at most:

| set | negative estimates | the brain | per year | Sharpe | trades |
|---|---|---|---|---|---|
| XLK, XLF, XLE | kept out | +6,965% | 23.7% | 0.80 | 12,005 |
| | owned | +7,833% | 24.4% | 0.80 | 12,600 |
| all twelve | kept out | +1,377% | 14.4% | 0.53 | 23,885 |
| | owned | +1,361% | 14.3% | 0.53 | 24,227 |

The share right is the same with and without the flag. The owns with a negative estimate earn about as much as they
lose.
