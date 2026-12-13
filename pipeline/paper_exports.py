"""Export the small derived tables the journal manuscript needs from the local Z1 runs.

Run from the repository root on the machine that holds data/raw and the Z1 caches:
    python -B experiments/mbo_deep_v1/paper_exports.py
Writes data/paper_exports/ and data/paper_exports.zip. No raw MBO message leaves the machine:
the zip holds daily account P&L, one row per candidate trade, daily intraday price statistics,
and the account replays of the robustness variants below.

Variants (all on the locked Z1 candidates, fills and weights; nothing is refit):
  * integer contracts: size rounded to whole MGC (0.1 GC) or whole GC, minimum one contract;
  * order-level knockout: the 48 order-lifecycle (L3) sizing inputs, then the L2 depth/queue
    inputs, permuted within each day before the frozen sizing networks score them.
"""

from pathlib import Path
import shutil
import sys
import traceback
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_unseen as E  # noqa: E402  (pulls in the whole Z1 stack)
import phaseb as PB  # noqa: E402
import phaseh as H  # noqa: E402

np, pd, feat = E.np, E.pd, E.feat
ROOT = feat.prep.ROOT
OUT = ROOT / "data" / "paper_exports"
RESEARCH_DAILY = Path(feat.c.DAILY)  # archive cache, captured before any period rebinds it
L3 = [c for c in H.COLS if c.rstrip("n").rstrip("0123456789") in
      ("wd", "ref", "hid", "refill", "addbig", "tow")] + ["f_hid"]
L2 = ["dimb_near", "d_near", "q5", "q15", "f_lean", "f_deep"]
TRADE_COLS = ["row", "day", "di", "t", "d", "entry", "s2", "pnl", "lots", "u"]


def capture(period):
    """Run the cached Z1 evaluation once and keep what it hands to the account step."""
    seen = {}
    original_cal, original_acc = E.archived_calibration, E.accounts

    def cal(x, p, **kw):
        seen["x"], seen["p"] = np.asarray(x), p.copy()
        return original_cal(x, p, **kw)

    def acc(g, rank, f9, both, days, output):
        seen.update(g=g.copy(), rank=rank, f9=f9, both=both, days=np.asarray(days, dtype=str))
        return original_acc(g, rank, f9, both, days, output)

    E.archived_calibration, E.accounts = cal, acc
    try:
        E.run(period, 3)
    finally:
        E.archived_calibration, E.accounts = original_cal, original_acc
    assert len(seen["g"]) == len(seen["x"]) == len(seen["rank"]), "row order changed after sizing"
    return seen


def replay(g, lots, sizes, rank, days, label):
    """Same 24 paths, reserve rule and daily stop as E.accounts, with per-arm lots."""
    key = pd.util.hash_pandas_object(g.row, index=False).to_numpy()
    draws = np.random.default_rng(3).integers(1 << 62, size=24).astype(np.uint64)
    per_contract = g.pnl.to_numpy() / g.lots.to_numpy()
    rows, daily = [], []
    for cost in (0, 2):
        for name, reserve in (("rules", 0), ("F9", 2), ("F9 + H16b", 2)):
            n = lots[name] if name in lots else g.lots.to_numpy() * sizes[name]
            data = g.assign(u2=(per_contract - 10 * cost) * n, rank=rank, held=n)
            for i, seed in enumerate(draws):
                path = data[(key ^ seed) % np.uint64(1000) >= 200]
                chosen = path[PB.book(path, path["rank"].to_numpy(), R=reserve)]
                metrics, d = E.path_metrics(chosen, days)
                metrics["mean_contracts"] = float(chosen.held.mean()) if len(chosen) else 0.
                daily.append(d.rename(f"{label}|{cost}|{name}|{i}"))
                rows.append(dict(variant=label, cost_ticks=cost, policy=name, draw=i, **metrics))
    return pd.DataFrame(rows), pd.concat(daily, axis=1)


def integer_lots(g, size, unit):
    held = g.lots.to_numpy() * size
    return np.maximum(unit, np.round(held / unit) * unit)


def knockout(cap, columns, seed):
    x, p = cap["x"].copy(), cap["p"]
    ids = [H.COLS.index(c) for c in columns]
    rng = np.random.default_rng(seed)
    for rows in p.groupby("day").indices.values():
        x[np.ix_(rows, ids)] = x[np.ix_(rng.permutation(rows), ids)]
    rank, _, f9, both = E.archived_calibration(x, p)
    return rank, f9, both


def one_day(q, day, tag):
    bid, ask = q[:, 0], q[:, 1]
    good = np.isfinite(bid) & np.isfinite(ask) & (ask > bid) & (bid > 0)
    if good.sum() < 600:
        return pd.DataFrame()
    mid = np.where(good, (bid + ask) / 2, np.nan)
    minute = pd.Series(mid).groupby(np.arange(len(mid)) // 60).last().dropna()
    r = np.diff(np.log(minute.to_numpy()))
    return pd.DataFrame([dict(set=tag, day=day, minutes=len(minute), open=minute.iat[0], close=minute.iat[-1],
                              intraday_ret=float(np.log(minute.iat[-1] / minute.iat[0])),
                              rv=float(np.sqrt((r ** 2).sum())), path=float(np.abs(r).sum()),
                              efficiency=float(abs(r.sum()) / max(np.abs(r).sum(), 1e-12)))])


def regime(folder, tag):
    folder = Path(folder)
    if (folder / "px.npy").exists():  # unseen periods keep per-second bid/ask in one memmap
        days = pd.read_parquet(folder / "days.parquet").date.astype(str).to_numpy()
        tape = np.load(folder / "px.npy", mmap_mode="r")
        return pd.concat([one_day(np.asarray(tape[i, :, :2], np.float64), d, tag) for i, d in enumerate(days)])
    frames = []
    for path in sorted(folder.glob("*.npz")):
        with np.load(path) as cache:
            frames.append(one_day(cache["Q"][:, :2].astype(np.float64), path.stem, tag))
    return pd.concat(frames) if frames else pd.DataFrame()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log = open(OUT / "log.txt", "w", encoding="utf-8")

    def step(name, fn):
        print(f"== {name}", flush=True)
        try:
            fn()
            log.write(f"ok {name}\n")
        except Exception:  # keep going: every section is useful on its own
            log.write(f"FAILED {name}\n{traceback.format_exc()}\n")
            traceback.print_exc()
        log.flush()

    def regimes():
        sets = [(RESEARCH_DAILY, "research")] + [(feat.prep.OUT / p / "daily", p) for p in feat.prep.PERIODS]
        sets += [(feat.prep.OUT / p / "evaluation", p) for p in feat.prep.PERIODS]  # px.npy fallback
        wanted = sys.argv[1:] or ["research", "forward"]
        table = pd.concat([regime(f, t) for f, t in sets if t in wanted and Path(f).is_dir()]).drop_duplicates(["set", "day"])
        table.to_csv(OUT / f"daily_regime{'_' + '_'.join(sys.argv[1:]) if sys.argv[1:] else ''}.csv", index=False)

    periods = sys.argv[1:] or ["forward"]
    step("regime", regimes)

    for period in [p for p in periods if p in feat.prep.PERIODS]:
        target = OUT / period
        target.mkdir(exist_ok=True)
        cap = {}

        def base():
            cap.update(capture(period))
            g = cap["g"]
            cols = [c for c in TRADE_COLS if c in g.columns]
            t = g[cols].assign(rank=cap["rank"], f9=cap["f9"], both=cap["both"])
            t.to_parquet(target / "trades.parquet", index=False)
            pd.DataFrame(dict(day=cap["days"])).to_csv(target / "days.csv", index=False)
            source = feat.prep.OUT / period / "evaluation"
            for name in ("account_daily.parquet", "account_summary.csv", "account_paths.csv",
                         "account_by_period.csv", "model_quality.csv"):
                if (source / name).exists():
                    shutil.copy2(source / name, target / name)

        def variants():
            g, days, rank = cap["g"], cap["days"], cap["rank"]
            sizes = {"rules": np.ones(len(g)), "F9": cap["f9"], "F9 + H16b": cap["both"]}
            tables, dailies = [], []
            for label, unit in (("mgc_integer", .1), ("gc_integer", 1.)):
                lots = {k: integer_lots(g, s, unit) for k, s in sizes.items()}
                a, b = replay(g, lots, sizes, rank, days, label)
                tables.append(a), dailies.append(b)
            for label, columns in (("knockout_L3", L3), ("knockout_L2", L2)):
                for seed in range(5):
                    k_rank, k_f9, k_both = knockout(cap, columns, 11 + seed)
                    a, b = replay(g, {}, {"rules": np.ones(len(g)), "F9": k_f9, "F9 + H16b": k_both},
                                  k_rank, days, f"{label}_s{seed}")
                    tables.append(a), dailies.append(b)
            a, b = replay(g, {}, sizes, rank, days, "parity")  # must equal account_paths.csv
            tables.append(a), dailies.append(b)
            pd.concat(tables).to_csv(target / "variant_paths.csv", index=False)
            pd.concat(dailies, axis=1).astype("float32").to_parquet(target / "variant_daily.parquet")

        step(f"{period} base", base)
        if cap:
            step(f"{period} variants", variants)

    log.close()
    archive = OUT.parent / "paper_exports.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for f in OUT.rglob("*"):
            if f.is_file():
                z.write(f, f.relative_to(OUT.parent))
    print(f"Done. Send this file: {archive}  ({archive.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
