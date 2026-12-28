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

By default, `apps/stocks/jobs/test.js` runs the **`overnight`** strategy (`--strategy overnight`, selectable among
`overnight`, `open`, `close`, and `intraday`): the brain trains on `Close[t] → Open[t+1]` overnight moves and executes
strictly causally by liquidating the prior night's holdings at the open and buying tonight's picks at the close (zero
daytime exposure, zero look-ahead). The `--strategy open` and `--strategy intraday` modes automatically lag the volume
channel by 1 bar so 9:30 AM decisions never peek at the current day's full-day volume.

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

Ten stocks over the first 1,000 trading days (`--max-frames 1000`, ~4 years starting January 2005), a price channel and
a volume channel each, with a trader running the default `overnight` strategy (`Close[t] → Open[t+1]`). Each day the
trader liquidates the previous night's shares at the open and buys at most three stocks at the close, splitting equity
evenly among them, with a cost of 0.02% on every trade. It starts with $15,000.

```bash
node apps/stocks/jobs/test.js --symbols SO,VALE,STLD,GOOGL,MU,PLTR,UUUU,PFE,CRM,HAL --max-positions 3 --transaction-cost 0.02 --every 100 --max-frames 1000 --volume
```

**Expected output** (the end of the lap):
```
TRADER lap 1 | net profit $16129.71 | ROI +107.53% | +0.073038%/frame | Sharpe 0.59 | transaction cost $13581.46 | trades 5979
CYCLE 1 | neurons 1123 | functions 1063 | highest call level in the cycle 4 | the dictionary last changed at frame 1000 | right SO 50.55%, VALE 57.76%, STLD 50.15%, GOOGL 60.36%, MU 57.56%, PLTR 0.00%, UUUU 59.33%, PFE 57.56%, CRM 51.35%, HAL 58.86% | net profit $16129.71, ROI 107.53% (5979 trades)
```

Overall accuracy over the first 1,000 bars is `55.71%` (PLTR was not listed during 2005–2008). Net profit climbed to
`+$33,106.22` at frame 900 before ending at `+$16,129.71` (ROI `+107.53%`, Sharpe `0.59`) through the 2008 crash in
frames 900–1000. The 1,000-frame run takes about 27 seconds.

Over the full 5,373-bar history (~21 years, 2005–2026) with the same settings (`--max-positions 3 --transaction-cost 0.02 --volume`,
about 6¼ minutes), net profit reaches `+$1,752,963.99` (ROI `+11,686.43%`, Sharpe `0.79`, `3,357` functions, all 10
stocks above 50% accuracy averaging `52.8%`; without `--volume` and without cost: `+$6,457,481.31`, Sharpe `1.05`). The
full 5,373-bar risk profile at 0.02% cost:

| | |
|---|---|
| drawdowns deeper than 10% / 20% / 30% / 50% | 13 / 7 / 2 / 0 |
| the deepest | −49.6%, from March 2008 ($48,794) to November 2009 ($24,601) |
| daily volatility | 1.38% (21.9% a year) |
| days moving more than 5% / 10% | 51 / 4 |
| worst and best day | −10.7% (9 March 2020), +11.0% (13 October 2008) |
| losing years | 2008 (−32.6%), 2009 (−11.5%), 2015 (−19.7%), 2022 (−9.6%) |

### Random Baseline Comparison

To see what the trader earns without the brain, the same job runs with `--random-baseline`: the brain is left out, and
at each bar a coin says all out half the time and, the other half, own one of the stocks picked at random. The trader
sizes and trades on that exactly as it does on the brain's actions. The coin is seeded (`--seed`, 1 by default), so a
run repeats; different seeds are different draws.

```bash
node apps/stocks/jobs/test.js --symbols SO,VALE,STLD,GOOGL,MU,PLTR,UUUU,PFE,CRM,HAL --random-baseline --seed 1
```

Over seeds 1 to 10 (default `overnight` strategy), against the brain's single pass over the same ten stocks with the
same settings:

| settings | random: profit, seeds 1–10 | random: Sharpe | the brain, first pass | beats |
|---|---|---|---|---|
| one stock at a time, no cost, without volume | $8,365 to $369,677 (middle about $61,000) | −0.13 to 0.49 | $23,378,622, Sharpe 0.85 | 10 of 10 seeds |
| three stocks, 0.02% cost, with volume | −$7,080 to $116,506 (middle about $11,000) | −0.37 to 0.25 | $1,752,964, Sharpe 0.79 | 10 of 10 seeds |

The coin owns at most one stock in either row; the settings are the brain's, and the cost is the coin's too. Each random
run takes under a second.

## Action Learning in Low Accuracy

The same ten stocks over five laps of their history, without volume, one stock owned at a time, no transaction cost. The brain keeps
what it learned from lap to lap; the trader starts each lap from $15,000.

```bash
node apps/stocks/jobs/test.js --symbols SO,VALE,STLD,GOOGL,MU,PLTR,UUUU,PFE,CRM,HAL --episodes 5
```

| lap | right, average of the ten | Sharpe | per-frame return | trades |
|---|---|---|---|---|
| 1 | 52.53% | 0.85 | +0.137% | 10,621 |
| 2 | 55.36% | 1.52 | +0.232% | 10,669 |
| 3 | 61.59% | 3.84 | +0.648% | 10,655 |
| 4 | 66.71% | 5.02 | +0.879% | 10,609 |
| 5 | 71.02% | 6.06 | +1.097% | 10,551 |

All ten stocks climb together: in lap 5 nine of them are right on 68.7–70.5% of their bars, and PLTR (since its listing in 2020) on 80.4%. The trader's return per bar and its Sharpe ratio climb with them, and ahead of the share right: at
55.36% right in lap 2 the Sharpe ratio is already 1.52. The first lap's profit is $23,378,622 (ROI +155,857%); from there the
profit compounds within each lap past any real figure, so the per-frame return and the Sharpe ratio are the numbers to
read. This is memorization of the history the brain trades on, not a forward return. The run takes about 15 minutes
(`889s`; `4,389` functions at the end, highest call level `7`).

## Stock Sequence Memorization

KGC, GOLD and SPY over their whole history (5,373 moves each), five laps, each stock with its volume channel, one
stock owned at a time, no cost.

```bash
node apps/stocks/jobs/test.js --symbols KGC,GOLD,SPY --episodes 5 --volume
```

| lap | right KGC | right GOLD | right SPY | Sharpe | functions |
|---|---|---|---|---|---|
| 1 | 52.74% | 55.71% | 51.41% | 1.31 | 838 |
| 2 | 54.90% | 56.35% | 54.81% | 1.95 | 1,335 |
| 3 | 59.48% | 62.00% | 59.39% | 3.27 | 1,865 |
| 4 | 65.51% | 67.67% | 64.97% | 4.72 | 2,386 |
| 5 | 68.94% | 71.97% | 69.09% | 6.06 | 2,947 |

All three stocks climb across the five laps to `68.94%` (KGC), `71.97%` (GOLD), and `69.09%` (SPY), reaching `2,947`
functions (`highest call level 5`, Sharpe `6.06` in lap 5). The full 5-lap run takes about 4½ minutes (`273s`). GOLD is
graded only on its real bars, 15,233 over the five laps, against 26,864 for KGC and SPY.

Without `--volume` the fifth lap ends at 58.07%, 57.93% and 58.05% (peaking at 60.15%, 62.49% and 60.30% in lap 4), with
1,161 functions, in under 2 minutes (`109s`). The volume gives the brain more to tell one day from another, and it
memorizes the history faster.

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
