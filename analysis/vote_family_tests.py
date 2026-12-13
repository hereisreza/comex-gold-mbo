"""Multiple-testing checks for the 22 vote rules replayed on the 57-day final window.

Input: data_meta/thesis_daily_accounts.csv (daily P&L averaged over the 24 shared paths).
Benchmark: fixed-threshold logistic vote ("linear").
Tests: White (2000) Reality Check, Hansen (2005) SPA (consistent), Romano-Wolf (2005) stepdown,
all with the Politis-Romano stationary bootstrap (mean block 5 days).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
DATA = Path(__import__("os").environ.get("DAILY_ACCOUNTS", HERE.parent / "data_meta" / "thesis_daily_accounts.csv"))
B, BLOCK = 20000, 5


def boot_idx(n, rng, b, block):
    out = np.empty((b, n), np.int64)
    start = rng.integers(n, size=b)
    new = rng.random((b, n)) < 1 / block
    jumps = rng.integers(n, size=(b, n))
    out[:, 0] = start
    for t in range(1, n):
        out[:, t] = np.where(new[:, t], jumps[:, t], (out[:, t - 1] + 1) % n)
    return out


def tests(d, idx):
    """d: T x K loss differentials (model minus benchmark, positive = better)."""
    T, K = d.shape
    mean = d.mean(0)
    boot = d[idx].mean(1)                      # B x K
    sd = np.sqrt(T) * boot.std(0)
    sd = np.where(sd > 0, sd, 1e-12)
    stat_t = np.sqrt(T) * mean / sd
    centred = boot - mean
    # White RC (non-studentised) and Hansen SPA_c (studentised, recentred where mean is not too negative)
    rc_null = np.sqrt(T) * centred.max(1)
    rc_p = (1 + (rc_null >= np.sqrt(T) * mean.max()).sum()) / (1 + len(boot))
    # Hansen SPA_c: recentre only models whose mean is not far below zero
    keep = np.sqrt(T) * mean / sd >= -np.sqrt(2 * np.log(np.log(T)))
    spa_null = np.sqrt(T) * (boot - np.where(keep, mean, 0.)) / sd
    spa_null = np.maximum(spa_null.max(1), 0.)
    spa_p = (1 + (spa_null >= max(stat_t.max(), 0.)).sum()) / (1 + len(boot))
    # Romano-Wolf stepdown on studentised statistics
    order = np.argsort(-stat_t)
    z = np.sqrt(T) * centred / sd
    rw = np.empty(K)
    prev = 0.
    for j, k in enumerate(order):
        rest = order[j:]
        p = (1 + (z[:, rest].max(1) >= stat_t[k]).sum()) / (1 + len(boot))
        prev = max(prev, p)
        rw[k] = prev
    return dict(mean=mean, t=stat_t, rc_p=rc_p, spa_p=spa_p, rw_p=rw)


def main():
    a = pd.read_csv(DATA)
    out = {}
    rng = np.random.default_rng(20261213)
    for cost in (0, 2):
        f = a[(a.day >= "2026-09-23") & (a.cost == cost)].pivot(index="day", columns="policy", values="pnl")
        idx = boot_idx(len(f), rng, B, BLOCK)
        bench = f["linear"]
        models = [c for c in f.columns if c != "linear"]
        r = tests((f[models].sub(bench, axis=0)).to_numpy(), idx)
        designs = [c for c in f.columns if c not in ("linear", "linear_rolling")]
        # Selection check: is the best of the 20 neural designs better than their own average?
        dd = f[designs].sub(f[designs].mean(axis=1), axis=0).to_numpy()
        r2 = tests(dd, idx)
        totals = f.sum() / 1000
        out[f"cost_{cost}"] = dict(
            days=len(f), benchmark="linear",
            rc_p_vs_logistic=r["rc_p"], spa_p_vs_logistic=r["spa_p"],
            romano_wolf_p={m: round(float(p), 4) for m, p in zip(models, r["rw_p"])},
            total_kusd={k: round(float(v), 1) for k, v in totals.sort_values(ascending=False).items()},
            best_design=f[designs].sum().idxmax(),
            rc_p_best_vs_design_average=r2["rc_p"], spa_p_best_vs_design_average=r2["spa_p"],
            design_mean_kusd=round(float(f[designs].sum().mean() / 1000), 1),
            design_median_kusd=round(float(f[designs].sum().median() / 1000), 1),
            designs_beating_logistic=int((f[designs].sum() > bench.sum()).sum()), n_designs=len(designs))
    Path(HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "vote_family_tests.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: {x: v[x] for x in v if x not in ("romano_wolf_p", "total_kusd")} for k, v in out.items()}, indent=1))
    print("RW p (cost 0):", {k: v for k, v in out["cost_0"]["romano_wolf_p"].items() if v < .9})


if __name__ == "__main__":
    main()
