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

Historical stock data is **not stored in the repository** so clones stay fast. Download the free daily (`1D`) dataset
from Yahoo Finance (**no API key needed**) before running the real-history or 12-bar lap demos — see
[Downloading Stock Data](#downloading-stock-data) below.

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
| right, every inference against the bar it was made for | 166/177 |
| lessons (frames where the brain said nothing) | 3 |
| first lap all right | 5 |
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
inference KGC: right 222 of 239 | every bar right from cycle 9
inference GLD: right 218 of 239 | every bar right from cycle 15
inference SPY: right 193 of 239 | every bar right from cycle 20
```

633 of 717 bars right (88.3%) over the run.

### More laps

`multi-channel-test.js --mode <mode> --laps <n>` runs the other laps:

| command | right | of | every bar right from lap | functions |
|---|---|---|---|---|
| `--mode two --laps 10` (KGC, GLD) | KGC 97, GLD 100 | 118 each | never, never | 9 |
| `--mode lap --laps 30` (A +1 −2 −3 +2 +3 −1, B +2 +1 −1 −3 +3 −2) | A 175, B 167 | 179 each | 4, 14 | 3 |
| `--mode lap65 --laps 12` (A on six bars, B on five: they repeat together every 30) | A 313, B 322 | 359 each | never, never | 26 |
| `--mode three --laps 100` | KGC 1181, GLD 1175, SPY 1151 | 1199 each | 54, 69, 43 | 17 |
| `--mode three4 --laps 100 --all4` | KGC 1178, GLD 1157, SPY 1169, Q 1181 | 1199 each | 53, 92, 41, 54 | 40 |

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
TRADER lap 1 | net profit $20784.48 | ROI +138.56% | +0.086984%/frame | Sharpe 0.75 | transaction cost $14122.04 | trades 5983
CYCLE 1 | neurons 1089 | functions 1029 | highest call level in the cycle 3 | the dictionary last changed at frame 1000 | right SO 48.65%, VALE 58.26%, STLD 54.05%, GOOGL 60.06%, MU 56.06%, PLTR 0.00%, UUUU 59.33%, PFE 54.25%, CRM 50.35%, HAL 58.76% | net profit $20784.48, ROI 138.56% (5983 trades)
```

Overall accuracy over the first 1,000 bars is `55.27%` (PLTR was not listed during 2005–2008). Net profit climbed to
`+$35,854.78` at frame 900 before ending at `+$20,784.48` (ROI `+138.56%`, Sharpe `0.75`) through the 2008 crash in
frames 900–1000. The 1,000-frame run takes about 19 seconds (`--columns 8`).

Over the full 5,373-bar history (~21 years, 2005–2026) with the same settings (`--max-positions 3 --transaction-cost 0.02 --volume`,
about 3¼ minutes with `--columns 8`), net profit reaches `+$7,542,627.74` (ROI `+50,284.18%`, Sharpe `1.05`, `3,284` functions,
`53.1%` overall accuracy / `52.9%` unweighted average across the 10 stocks; without `--volume` and without cost: `+$26,665,799.40`, Sharpe `1.29`). The
full 5,373-bar risk profile at 0.02% cost:

| | |
|---|---|
| drawdowns deeper than 10% / 20% / 30% / 50% | 17 / 5 / 2 / 0 |
| the deepest | −42.9%, from July 2008 ($51,483) to March 2009 ($29,395) |
| daily volatility | 1.45% (23.0% a year) |
| days moving more than 5% / 10% | 70 / 4 |
| worst and best day | −12.1% (16 March 2020), +13.1% (13 March 2020) |
| losing years | 2008 (−26.3%), 2012 (−2.0%), 2015 (−6.3%), 2022 (−26.0%) |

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
| one stock at a time, no cost, without volume | $8,365 to $369,677 (middle about $61,000) | −0.13 to 0.49 | $47,486,764, Sharpe 0.86 | 10 of 10 seeds |
| three stocks, 0.02% cost, with volume | −$7,080 to $116,506 (middle about $11,000) | −0.37 to 0.25 | $7,542,628, Sharpe 1.05 | 10 of 10 seeds |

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
| 1 | 52.80% | 0.86 | +0.150% | 10,655 |
| 2 | 54.44% | 1.55 | +0.261% | 10,683 |
| 3 | 60.80% | 3.13 | +0.575% | 10,639 |
| 4 | 68.19% | 5.21 | +0.921% | 10,569 |
| 5 | 71.55% | 5.87 | +1.076% | 10,551 |

All ten stocks climb together: in lap 5 nine of them are right on 69.2–71.5% of their bars, and PLTR (since its listing in 2020) on 82.3%. The trader's return per bar and its Sharpe ratio climb with them, and ahead of the share right: at
60.80% right in lap 3 the Sharpe ratio is already 3.13. The first lap's profit is $47,486,764 (ROI +316,578%); from there the
profit compounds within each lap past any real figure, so the per-frame return and the Sharpe ratio are the numbers to
read. This is memorization of the history the brain trades on, not a forward return. The run takes about 14½ minutes
(`872s` with `--columns 8`; `4,119` functions at the end, highest call level `5`).

## Stock Sequence Memorization

KGC, GOLD and SPY over their whole history (5,373 moves each), five laps, each stock with its volume channel, one
stock owned at a time, no cost.

```bash
node apps/stocks/jobs/test.js --symbols KGC,GOLD,SPY --episodes 5 --volume
```

| lap | right KGC | right GOLD | right SPY | Sharpe | functions |
|---|---|---|---|---|---|
| 1 | 51.77% | 56.37% | 52.44% | 1.19 | 891 |
| 2 | 54.53% | 55.17% | 53.51% | 1.93 | 1,456 |
| 3 | 58.91% | 62.03% | 59.09% | 3.20 | 1,959 |
| 4 | 61.27% | 65.38% | 62.59% | 4.07 | 2,577 |
| 5 | 64.82% | 64.56% | 63.78% | 4.31 | 3,100 |

All three stocks climb across the five laps to `64.82%` (KGC), `64.56%` (GOLD), and `63.78%` (SPY), reaching `3,100`
functions (`highest call level 4`, Sharpe `4.31` in lap 5). The full 5-lap run takes about 3¾ minutes (`--columns 8`). GOLD is
graded only on its real bars, 15,234 over the five laps, against 26,864 for KGC and SPY.

Without `--volume` the fifth lap ends at 66.22%, 67.05% and 66.03% (Sharpe `5.12`), with 1,384 functions, in about 1½
minutes (`92s` with `--columns 8`).

---

## Downloading Stock Data

Stock datasets are excluded from git (`apps/stocks/data/`). Download them locally before running the real-history or
12-bar stock demos.

### Daily data (`1D`) — free, no API key (Yahoo Finance)

Download ~21 years of split/dividend-adjusted daily bars (98 symbols, 2005–2026) and build the aligned CSV files:

```bash
# 1. Download raw daily JSON bars into apps/stocks/data/1D/
node apps/stocks/jobs/download-yahoo.js --timeframe 1D --start 2005-01-01 --end 2026-05-13

# 2. Build date-aligned per-symbol CSV files from the downloaded JSON bars
node apps/stocks/jobs/setup.js --timeframe 1D --start 2005-01-01 --end 2026-05-13
```

If you only want the symbols needed for the main demos (faster download), pass `--symbols`:

```bash
node apps/stocks/jobs/download-yahoo.js --timeframe 1D --start 2005-01-01 --end 2026-05-13 --symbols SO,VALE,STLD,GOOGL,MU,PLTR,UUUU,PFE,CRM,HAL,KGC,GOLD,SPY,GLD
node apps/stocks/jobs/setup.js --timeframe 1D --start 2005-01-01 --end 2026-05-13 --symbols SO,VALE,STLD,GOOGL,MU,PLTR,UUUU,PFE,CRM,HAL,KGC,GOLD,SPY
```

*(The synthetic 12-bar lap modes `two`, `three`, and `three4` in `multi-channel-test.js` also read `GLD.json`; include `GLD` when downloading if you run those modes.)*

### Intraday timeframes (`5Min`, `15Min`, `1H`, etc.) — Alpaca

Yahoo Finance caps intraday lookback, so for intraday timeframes use [Alpaca](https://alpaca.markets) (free paper account):

1. Sign up at [alpaca.markets](https://alpaca.markets) (free paper trading account)
2. Get your API key and secret from the dashboard
3. Add them to `apps/stocks/.env` (copy `apps/stocks/.env.example`)
4. Download and build CSVs for the timeframe you want:
   ```bash
   node apps/stocks/jobs/download-alpaca.js --timeframe 1H --start 2021-05-13 --end 2026-05-13
   node apps/stocks/jobs/setup.js --timeframe 1H --start 2021-05-13 --end 2026-05-13
   ```

The six-bar lap, the laps of the table above, the trading run and the sequence memorization are also benchmarks (see
[Benchmarks](../../README.md#benchmarks)).
