"""Publication figures built only from files in data_meta/ and numbers recorded in the Z1 report."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

P = Path(__file__).resolve().parents[1]
META = P.parent / "data_meta"
OUT = P / "figures"
OUT.mkdir(exist_ok=True)
BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#9a9a9a", "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 600})


def vote_family():
    a = pd.read_csv(META / "thesis_daily_accounts.csv")
    f = a[(a.day >= "2026-09-23") & (a.cost == 0)].groupby("policy").pnl.sum().div(1000).sort_values()
    label = {"gru15": "One-unit GRU (selected)", "linear": "Logistic, fixed threshold",
             "linear_rolling": "Logistic, rolling threshold"}
    fig, ax = plt.subplots(figsize=(6.3, 4.6))
    y = np.arange(len(f))
    colors = [BLUE if k == "gru15" else ORANGE if k.startswith("linear") else GRAY for k in f.index]
    ax.hlines(y, 0, f.values, color="#e3e3e3", lw=1)
    ax.scatter(f.values, y, s=28, c=colors, zorder=3, edgecolor="white", lw=1)
    designs = f.drop(["linear", "linear_rolling"])
    ax.axvline(designs.mean(), color=INK2, lw=1, ls="--")
    ax.text(designs.mean() - 4, -1.2, f"mean of 20 pairwise designs: {designs.mean():.1f}", color=INK2, fontsize=8, ha="right")
    ax.set_yticks(y, [label[k] if k in label else "design " + k.replace("_", " ") for k in f.index], fontsize=7.5)
    ax.set_xlabel("Net profit, 57-day window, thousand USD")
    ax.set_xlim(0, 500); ax.set_ylim(-2, len(f))
    for k in ("gru15", "linear"):
        ax.text(f[k] + 6, list(f.index).index(k), f"{f[k]:.1f}", va="center", fontsize=8, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "fig_vote_family.png"); plt.close(fig)


def gru_learning():
    v = pd.read_csv(META / "thesis_vote_learning.csv")
    v = v[v.model == "15_gru_one_unit_pair"]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.6))
    for seed, c in zip(sorted(v.seed.unique()), (BLUE, ORANGE, "#00b894")):
        s = v[(v.seed == seed) & (v.attempt == v[v.seed == seed].attempt.min())]
        axes[0].plot(s.epoch, s.train_pair_bce, color=c, lw=1.5, label=f"seed {seed}")
        axes[1].plot(s.epoch, 100 * s.val_pair_accuracy, color=c, lw=1.5)
    axes[0].axhline(np.log(2), color=INK2, ls="--", lw=1)
    axes[0].text(33, np.log(2) + .000004, "ln 2", color=INK2, fontsize=8, ha="right", va="bottom")
    axes[0].set_ylabel("Training pairwise loss"); axes[0].set_xlabel("Epoch")
    axes[1].axhline(50, color=INK2, ls="--", lw=1)
    axes[1].set_ylabel("Validation pairwise accuracy (%)"); axes[1].set_xlabel("Epoch")
    axes[0].legend(frameon=False, fontsize=7.5)
    fig.tight_layout(); fig.savefig(OUT / "fig_gru_learning.png"); plt.close(fig)



def timeline():
    rows = [("Burn-in (rolling statistics only)", "2024-02-23", "2024-06-30", "#d9d9d9"),
            ("Fit", "2024-07-01", "2025-06-30", BLUE), ("Validation", "2025-07-01", "2025-12-31", "#7fb2ee"),
            ("Development test", "2026-01-01", "2026-09-22", "#bcd6f6"),
            ("Forward holdout (bought after lock)", "2026-09-23", "2026-11-27", ORANGE)]
    fig, ax = plt.subplots(figsize=(6.3, 2.2))
    for i, (name, a, b, c) in enumerate(rows):
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        ax.barh(i, (b - a).days, left=a, color=c, height=.55)
        ax.text(b + pd.Timedelta(days=25), i, name,
                va="center", fontsize=7.5, color=INK)
    ax.invert_yaxis(); ax.set_yticks([])
    ax.set_xlim(pd.Timestamp("2024-01-01"), pd.Timestamp("2028-01-01"))
    ax.spines["left"].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "fig_timeline.png"); plt.close(fig)


def equations():
    eqs = {"eq_admit": r"$a_k=\mathbf{1}\left[\sum_{j=1}^{5} v_{k,j}\geq 3\ \vee\ h_k=1\right]$",
           "eq_base": r"$L_i^0=\frac{1000}{10\,(D_i+2+s_i+0.5)}$",
           "eq_mult": r"$m_i=\mathrm{clip}\left(\frac{(0.05+2.45\,q_{F,i})(0.5+q_{H,i})}"
                      r"{\overline{(0.05+2.45\,q_F)(0.5+q_H)}},\ 0.05,\ 2.5\right)$"}
    for k, v in eqs.items():
        f = plt.figure(figsize=(.01, .01)); f.text(0, 0, v, fontsize=13, math_fontfamily="stix")
        f.savefig(OUT / f"{k}.png", dpi=300, bbox_inches="tight", pad_inches=.04); plt.close(f)


if __name__ == "__main__":
    vote_family(); gru_learning(); timeline(); equations()
    print(sorted(p.name for p in OUT.glob("*.png")))
