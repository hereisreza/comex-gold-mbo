# comex-gold-mbo

Replication code for *Does order-level information pay? A locked trading rule on COMEX gold futures market-by-order data* (Madanchi Zaj, Mokhtarbaf and Alavi; manuscript under preparation).

The study reconstructs the CME Globex limit order book for the 100-oz gold contract (GC) from Databento market-by-order messages, trades a frozen intraday rule on it, and replays every fill and stop from the message tape. The study uses daily files from 23 Feb 2024 to 27 Nov 2026. The last 57 days were bought after the rule and its sizing networks were frozen; on them the rule alone earned USD 232,400 per USD 1,000 of risk per trade.

## What is here

| Path | Contents |
|---|---|
| `pipeline/fifo_queue_replay.py` | Counterfactual FIFO queue replay. A hypothetical order joins behind displayed orders 50 ms after the decision; cancellations ahead only shorten its queue; it fills only when an execution reaches an order behind it or a trade prints through its price. |
| `pipeline/paper_exports.py` | Re-runs the cached locked evaluation and writes the derived tables used in the paper: daily account P&L, one row per candidate trade, whole-contract replays (MGC and GC), within-day permutation of order-level (L3) and depth (L2) sizing inputs, and daily intraday price statistics. |
| `analysis/vote_family_tests.py` | White Reality Check, Hansen SPA and Romano-Wolf stepdown for the 22 vote rules, with a stationary bootstrap (mean block 5 days). |
| `analysis/figures.py` | Paper figures. |
| `docs/` | Lock timeline, data statement, method notes. |

## What is not here

- **Market data.** The MBO files are licensed from Databento (GLBX.MDP3) and cannot be redistributed. Nothing in this repository contains raw or reconstructable market data.
- **The full research pipeline** (book reconstruction, decision events, feature construction, network training and the account replay). It currently lives in a separate repository and will be added before the paper is submitted.

## Reproducing the statistics

The vote-family tests need the daily account file produced by the pipeline (`thesis_daily_accounts.csv`, columns `day, cost, policy, pnl`):

```bash
python analysis/vote_family_tests.py
```

Expected output on the 57-day window at base cost: SPA p = 0.61 against the fixed-threshold logistic vote, Reality Check p = 0.43, Romano-Wolf p = 0.66 for the one-unit GRU.

## Requirements

Python 3.11+, numpy, pandas, matplotlib. The pipeline also needs numba, polars, pyarrow and PyTorch (CPU).

## Licence

Code: MIT, see `LICENSE`. The licence does not cover any market data.
